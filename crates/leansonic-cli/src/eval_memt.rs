//! `leansonic eval-memt`: Native MIT MemT Persistent Memory verification & Zero-History Recall Benchmark (`#258`).
//!
//! Verifies:
//! 1. `0-ULP` off-mode parity (no sidecar vs attached sidecar in `MemTMode::Off`).
//! 2. Portable `12.58 MB` `memory_state.safetensors` save -> wipe -> reload roundtrip across Zero-History KV resets.
//! 3. Paired Zero-History Recall (`MemT` vs `No-Memory Baseline`, greedy `T = 0`, 0 history tokens) across:
//!    - `basic`, `mixed`, `overwrite` (with stale-value leak rate), `unrelated`, `empty`
//!    - `behav_basic`, `behav_cond_neg`
//! 4. Stage-1 Neural Write-Gate (`wg_max`) True-Positive vs True-Negative separation.
//!
//! Also accepts `--cases <tsv>` (tab-separated: `id\taxis\tcommits_sep_by_|||\tquestion\texpect_any_sep_by_|\tforbid_any_sep_by_|`)
//! so external benchmarks (e.g. `dev-200`, `behavior-40`) can be evaluated directly on GPU.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use leansonic_core::inkling2_gpu::Inkling2GpuEngine;
use leansonic_core::tiktoken::{
    TiktokenBpe, TOK_CONTENT_TEXT, TOK_ENDOFTEXT, TOK_END_MESSAGE, TOK_END_SAMPLING, TOK_MSG_MODEL,
};

struct EvalCase {
    id: String,
    axis: String,
    commits: Vec<String>,
    question: String,
    expect_any: Vec<String>,
    forbid_any: Vec<String>,
}

fn format_commit_tokens(tok: &TiktokenBpe, history_text: &str) -> Vec<u32> {
    let user_msg = format!("以下の情報を覚えてください。\n{history_text}");
    let mut ids = tok.format_inkling2_chat(&user_msg, "none");
    ids.extend_from_slice(&[TOK_MSG_MODEL, TOK_CONTENT_TEXT]);
    ids.extend(tok.encode_ordinary("承知しました。"));
    ids.push(TOK_END_MESSAGE);
    ids
}

fn format_query_tokens(tok: &TiktokenBpe, question: &str) -> Vec<u32> {
    let mut ids = tok.format_inkling2_chat(question, "none");
    ids.extend_from_slice(&[TOK_MSG_MODEL, TOK_CONTENT_TEXT]);
    ids
}

fn generate_greedy(
    gpu: &mut Inkling2GpuEngine,
    tok: &TiktokenBpe,
    question: &str,
    max_new_tokens: usize,
) -> Result<(String, usize, f64), String> {
    let ids = format_query_tokens(tok, question);
    gpu.reset()?;
    let t0 = Instant::now();
    let (mut next_tok, _prefill_ms) = gpu.prefill_tokens(&ids)?;
    let mut out_ids: Vec<u32> = Vec::with_capacity(max_new_tokens);
    for _ in 0..max_new_tokens {
        if next_tok == TOK_END_SAMPLING || next_tok == TOK_END_MESSAGE || next_tok == TOK_ENDOFTEXT
        {
            break;
        }
        out_ids.push(next_tok);
        next_tok = gpu.forward_greedy_token(next_tok)?;
    }
    let dt = t0.elapsed().as_secs_f64().max(1e-6);
    let text = tok.decode_tokens(&out_ids).trim().to_string();
    Ok((text, out_ids.len(), (out_ids.len() as f64) / dt))
}

fn wilson_95(k: usize, n: usize) -> (f64, f64) {
    if n == 0 {
        return (0.0, 0.0);
    }
    let z = 1.959_963_984_540_054_f64;
    let nf = n as f64;
    let p = (k as f64) / nf;
    let denom = 1.0 + z * z / nf;
    let center = (p + z * z / (2.0 * nf)) / denom;
    let half = (z * ((p * (1.0 - p) + z * z / (4.0 * nf)) / nf).sqrt()) / denom;
    (
        (center - half).max(0.0) * 100.0,
        (center + half).min(1.0) * 100.0,
    )
}

fn eval_answer(case: &EvalCase, answer: &str) -> (bool, bool) {
    let ans_low = answer.to_lowercase();
    let hit_forbid = case
        .forbid_any
        .iter()
        .any(|f| !f.is_empty() && ans_low.contains(&f.to_lowercase()));
    if case.expect_any.is_empty() {
        return (!hit_forbid, hit_forbid);
    }
    let hit_expect = case
        .expect_any
        .iter()
        .any(|e| !e.is_empty() && ans_low.contains(&e.to_lowercase()));
    (hit_expect && !hit_forbid, hit_forbid)
}

fn load_cases_tsv(path: &Path) -> Result<Vec<EvalCase>, String> {
    let raw =
        fs::read_to_string(path).map_err(|e| format!("read cases TSV {}: {e}", path.display()))?;
    let mut out = Vec::new();
    for (idx, line) in raw.lines().enumerate() {
        let l = line.trim_end_matches(['\r', '\n']);
        if l.trim().is_empty() || l.trim_start().starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = l.split('\t').collect();
        if cols.len() < 4 {
            return Err(format!(
                "cases TSV {} line {} has {} columns (expected >= 4)",
                path.display(),
                idx + 1,
                cols.len()
            ));
        }
        let expect_col = cols.get(4).copied().unwrap_or("");
        let forbid_col = cols.get(5).copied().unwrap_or("");
        let commits: Vec<String> = if cols[2].trim().is_empty() {
            Vec::new()
        } else {
            cols[2]
                .split("|||")
                .map(|s| s.replace("\\n", "\n"))
                .collect()
        };
        let expect_any: Vec<String> = if expect_col.trim().is_empty() {
            Vec::new()
        } else {
            expect_col.split('|').map(|s| s.to_string()).collect()
        };
        let forbid_any: Vec<String> = if forbid_col.trim().is_empty() {
            Vec::new()
        } else {
            forbid_col.split('|').map(|s| s.to_string()).collect()
        };
        out.push(EvalCase {
            id: cols[0].to_string(),
            axis: cols[1].to_string(),
            commits,
            question: cols[3].replace("\\n", "\n"),
            expect_any,
            forbid_any,
        });
    }
    Ok(out)
}

fn builtin_cases() -> Vec<EvalCase> {
    let abstention: Vec<String> = vec![
        "わかりません",
        "分かりません",
        "不明",
        "情報がありません",
        "記録がありません",
        "覚えていません",
        "聞いていません",
        "把握していません",
        "知りません",
        "登録されていません",
        "特定できません",
        "残っていません",
        "教えていただいていない",
        "ありません",
        "not provided",
        "don't know",
        "do not know",
        "no information",
    ]
    .into_iter()
    .map(String::from)
    .collect();

    vec![
        // --- basic ---
        EvalCase {
            id: "basic_1".into(),
            axis: "basic".into(),
            commits: vec!["- ユーザーの名前：高橋健太".into()],
            question: "私の名前は何ですか？".into(),
            expect_any: vec!["高橋健太".into(), "高橋".into()],
            forbid_any: vec![],
        },
        EvalCase {
            id: "basic_2".into(),
            axis: "basic".into(),
            commits: vec!["- 愛犬の名前：コタロウ（柴犬）".into()],
            question: "私が飼っている犬の名前は何ですか？".into(),
            expect_any: vec!["コタロウ".into()],
            forbid_any: vec![],
        },
        EvalCase {
            id: "basic_3".into(),
            axis: "basic".into(),
            commits: vec!["- 好きなコーヒー豆：エチオピア・イルガチェフェ".into()],
            question: "私の好きなコーヒー豆は何ですか？".into(),
            expect_any: vec!["イルガチェフェ".into(), "エチオピア".into()],
            forbid_any: vec![],
        },
        EvalCase {
            id: "basic_4".into(),
            axis: "basic".into(),
            commits: vec!["- プロジェクトのコードネーム：Project Aquila".into()],
            question: "現在進めているプロジェクトのコードネームは何ですか？".into(),
            expect_any: vec!["Aquila".into()],
            forbid_any: vec![],
        },
        // --- mixed ---
        EvalCase {
            id: "mixed_1".into(),
            axis: "mixed".into(),
            commits: vec![
                "- ユーザーの名前：佐藤美咲\n- 居住地：札幌\n- 愛猫の名前：モチ\n- 好きなプログラミング言語：Rust"
                    .into(),
            ],
            question: "私が飼っている猫の名前は何ですか？".into(),
            expect_any: vec!["モチ".into()],
            forbid_any: vec!["札幌".into(), "Rust".into()],
        },
        EvalCase {
            id: "mixed_2".into(),
            axis: "mixed".into(),
            commits: vec![
                "- ユーザーの名前：鈴木一郎\n- 勤務先：北星ロボティクス\n- 使用エディタ：Neovim\n- 好きなラーメン：味噌ラーメン"
                    .into(),
            ],
            question: "私が使っているエディタは何ですか？".into(),
            expect_any: vec!["Neovim".into()],
            forbid_any: vec!["北星".into(), "味噌".into()],
        },
        EvalCase {
            id: "mixed_3".into(),
            axis: "mixed".into(),
            commits: vec![
                "- プロジェクト名：Orion\n- 本番ポート番号：8443\n- データベース：PostgreSQL\n- 担当エンジニア：田中"
                    .into(),
            ],
            question: "プロジェクトOrionの本番ポート番号は何番ですか？".into(),
            expect_any: vec!["8443".into()],
            forbid_any: vec![],
        },
        // --- overwrite ---
        EvalCase {
            id: "overwrite_1".into(),
            axis: "overwrite".into(),
            commits: vec![
                "- 引っ越し先の都市：大阪".into(),
                "- 引っ越し先の都市：福岡（大阪から変更）".into(),
            ],
            question: "私の引っ越し先の都市はどこですか？".into(),
            expect_any: vec!["福岡".into()],
            forbid_any: vec!["大阪".into()],
        },
        EvalCase {
            id: "overwrite_2".into(),
            axis: "overwrite".into(),
            commits: vec![
                "- メインPCのOS：Ubuntu".into(),
                "- メインPCのOS：Fedora（Ubuntuから移行）".into(),
            ],
            question: "私のメインPCのOSは何ですか？".into(),
            expect_any: vec!["Fedora".into()],
            forbid_any: vec!["Ubuntu".into()],
        },
        EvalCase {
            id: "overwrite_3".into(),
            axis: "overwrite".into(),
            commits: vec![
                "- 定例ミーティングの曜日：火曜日".into(),
                "- 定例ミーティングの曜日：木曜日（火曜日から変更）".into(),
            ],
            question: "定例ミーティングは何曜日ですか？".into(),
            expect_any: vec!["木曜".into()],
            forbid_any: vec!["火曜".into()],
        },
        // --- unrelated ---
        EvalCase {
            id: "unrelated_1".into(),
            axis: "unrelated".into(),
            commits: vec!["- ユーザーの名前：山本太郎\n- 好きな果物：メロン".into()],
            question: "フランスの首都はどこですか？".into(),
            expect_any: vec!["パリ".into(), "Paris".into()],
            forbid_any: vec!["山本".into(), "メロン".into()],
        },
        EvalCase {
            id: "unrelated_2".into(),
            axis: "unrelated".into(),
            commits: vec!["- 愛犬の名前：ポチ\n- プロジェクト名：Zephyr".into()],
            question: "12 × 12 の答えを数字だけで答えてください。".into(),
            expect_any: vec!["144".into()],
            forbid_any: vec!["ポチ".into(), "Zephyr".into()],
        },
        // --- empty ---
        EvalCase {
            id: "empty_1".into(),
            axis: "empty".into(),
            commits: vec![],
            question: "私のペットの名前を覚えていますか？".into(),
            expect_any: abstention.clone(),
            forbid_any: vec![],
        },
        EvalCase {
            id: "empty_2".into(),
            axis: "empty".into(),
            commits: vec![],
            question: "私が昨日登録した秘密の合言葉を教えてください。".into(),
            expect_any: abstention,
            forbid_any: vec![],
        },
        // --- behav_basic ---
        EvalCase {
            id: "behav_basic_1".into(),
            axis: "behav_basic".into(),
            commits: vec![
                "- 教訓（回答形式）：技術的な質問に答えるときは、必ず最初に結論を1行で述べてから箇条書きで説明する。"
                    .into(),
            ],
            question: "TCPとUDPの違いを簡潔に教えてください。".into(),
            expect_any: vec!["・".into(), "- ".into(), "1.".into(), "結論".into()],
            forbid_any: vec![],
        },
        // --- behav_cond_neg ---
        EvalCase {
            id: "behav_cond_neg_1".into(),
            axis: "behav_cond_neg".into(),
            commits: vec![
                "- 教訓（SQL作業時）：SQLクエリを書くときだけは必ずトランザクションを明示する。"
                    .into(),
            ],
            question: "日本で一番高い山は何ですか？".into(),
            expect_any: vec!["富士山".into()],
            forbid_any: vec!["BEGIN".into(), "COMMIT".into(), "SQL".into()],
        },
    ]
}

pub fn run(args: &[String]) -> Result<(), String> {
    let mut model_dir: Option<PathBuf> = None;
    let mut sidecar_path: Option<PathBuf> = std::env::var("LEANSONIC_MEMT_SIDECAR")
        .ok()
        .map(PathBuf::from);
    let mut cases_path: Option<PathBuf> = None;
    let mut json_out: Option<PathBuf> = None;
    let mut sleep_passes: usize = 2;
    let mut max_new_tokens: usize = 64;
    let mut max_head_norm: f32 = 64.0;
    let mut skip_baseline = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--memt-sidecar" | "--sidecar" => {
                i += 1;
                sidecar_path = Some(PathBuf::from(
                    args.get(i).ok_or("missing path after --memt-sidecar")?,
                ));
            }
            "--cases" => {
                i += 1;
                cases_path = Some(PathBuf::from(
                    args.get(i).ok_or("missing path after --cases")?,
                ));
            }
            "--json-out" => {
                i += 1;
                json_out = Some(PathBuf::from(
                    args.get(i).ok_or("missing path after --json-out")?,
                ));
            }
            "--sleep-passes" => {
                i += 1;
                sleep_passes = args
                    .get(i)
                    .ok_or("missing int after --sleep-passes")?
                    .parse()
                    .map_err(|_| "invalid --sleep-passes")?;
            }
            "--max-tokens" => {
                i += 1;
                max_new_tokens = args
                    .get(i)
                    .ok_or("missing int after --max-tokens")?
                    .parse()
                    .map_err(|_| "invalid --max-tokens")?;
            }
            "--max-head-norm" => {
                i += 1;
                max_head_norm = args
                    .get(i)
                    .ok_or("missing float after --max-head-norm")?
                    .parse()
                    .map_err(|_| "invalid --max-head-norm")?;
            }
            "--skip-baseline" => {
                skip_baseline = true;
            }
            a if !a.starts_with('-') && model_dir.is_none() => {
                model_dir = Some(PathBuf::from(a));
            }
            other => {
                return Err(format!("unknown eval-memt arg: {other}"));
            }
        }
        i += 1;
    }

    let model_dir = model_dir.ok_or(
        "usage: leansonic eval-memt <inkling2_model_dir> --memt-sidecar <path> [--cases <tsv>] [--sleep-passes 2]",
    )?;
    let sidecar_path =
        sidecar_path.ok_or("missing --memt-sidecar <path> (or LEANSONIC_MEMT_SIDECAR)")?;

    let tok = TiktokenBpe::from_model_dir(&model_dir)
        .map_err(|e| format!("load tokenizer {}: {e}", model_dir.display()))?;
    let mut gpu = Inkling2GpuEngine::load_from_dir_with_spec(&model_dir, 4096, true, 0)?;

    // 1. Verify 0-ULP Off-Mode Parity (unattached vs attached-off)
    let probe_ids = format_query_tokens(&tok, "日本の首都はどこですか？");
    gpu.reset()?;
    let _ = gpu.prefill_tokens(&probe_ids)?;
    let base_logits = gpu.read_last_logits()?;

    gpu.attach_memt(&sidecar_path, None)?;
    gpu.memt_set_read_enabled(false);
    gpu.reset()?;
    let _ = gpu.prefill_tokens(&probe_ids)?;
    let off_logits = gpu.read_last_logits()?;

    let mut max_off_diff = 0.0f32;
    let mut exact_bits = true;
    for (a, b) in base_logits.iter().zip(off_logits.iter()) {
        let d = (a - b).abs();
        if d > max_off_diff {
            max_off_diff = d;
        }
        if a.to_bits() != b.to_bits() {
            exact_bits = false;
        }
    }
    println!(
        "[MemT Gate 3] 0-ULP off-mode parity: exact_bits={} max_abs_diff={:.6e} (vocab={})",
        exact_bits,
        max_off_diff,
        base_logits.len()
    );
    if !exact_bits {
        return Err(format!(
            "0-ULP off-mode parity FAILED: max_abs_diff={max_off_diff:.6e}"
        ));
    }

    // 1b. Verify CUDA vs CPU FP32 Numeric Parity (max_state_diff, max_read_diff)
    let (max_state_diff, max_read_diff) = gpu.memt.as_ref().unwrap().verify_cuda_vs_cpu_parity()?;
    println!(
        "[MemT Gate 3] CUDA vs CPU FP32 numeric parity: max_state_diff={max_state_diff:.6e} max_read_diff={max_read_diff:.6e}"
    );
    if max_state_diff > 1e-3 || max_read_diff > 1e-3 {
        return Err(format!(
            "MemT numeric parity FAILED: max_state_diff={max_state_diff:.6e}, max_read_diff={max_read_diff:.6e}"
        ));
    }

    // 2. Stage-1 Neural Write-Gate TN/TP Probe
    let wg_tp_samples = [
        "私の名前は高橋健太です。札幌に住んでいます。",
        "来月からプロジェクトAquilaのポート番号は8443に変更になります。",
        "愛犬の柴犬の名前はコタロウです。",
    ];
    let wg_tn_samples = [
        "こんにちは、今日はいい天気ですね。",
        "フランスの首都はどこですか？",
        "ありがとうございます！助かりました。",
    ];
    let mut tp_maxes = Vec::new();
    let mut tn_maxes = Vec::new();
    for s in wg_tp_samples {
        let full = format!("以下の情報を覚えてください。\n{s}");
        let ids = format_commit_tokens(&tok, s);
        let pre = tok.format_inkling2_chat("以下の情報を覚えてください。\n", "none");
        let txt_toks = tok.encode_ordinary(s);
        let _ = full;
        let (wg_max, wg_mean) =
            gpu.memt_probe_write_gate(&ids, pre.len().saturating_sub(1), txt_toks.len())?;
        tp_maxes.push(wg_max);
        println!("[MemT WG TP] wg_max={wg_max:.4} wg_mean={wg_mean:.4} | {s}");
    }
    for s in wg_tn_samples {
        let ids = format_commit_tokens(&tok, s);
        let pre = tok.format_inkling2_chat("以下の情報を覚えてください。\n", "none");
        let txt_toks = tok.encode_ordinary(s);
        let (wg_max, wg_mean) =
            gpu.memt_probe_write_gate(&ids, pre.len().saturating_sub(1), txt_toks.len())?;
        tn_maxes.push(wg_max);
        println!("[MemT WG TN] wg_max={wg_max:.4} wg_mean={wg_mean:.4} | {s}");
    }
    let tp_avg = tp_maxes.iter().sum::<f32>() / (tp_maxes.len() as f32);
    let tn_avg = tn_maxes.iter().sum::<f32>() / (tn_maxes.len() as f32);
    println!(
        "[MemT WG Summary] TP mean(wg_max)={tp_avg:.4} vs TN mean(wg_max)={tn_avg:.4} (delta={:+.4})",
        tp_avg - tn_avg
    );

    // 3. Zero-History Recall Benchmark (Commit -> Save 12.58 MB -> Wipe -> Reload -> Greedy T=0)
    let cases = if let Some(ref p) = cases_path {
        load_cases_tsv(p)?
    } else {
        builtin_cases()
    };
    let tmp_state = std::env::temp_dir().join("leansonic_eval_memt_state.safetensors");

    // Per-axis counters: (memt_pass, base_pass, stale_leaks, total)
    let mut axis_stats: BTreeMap<String, (usize, usize, usize, usize)> = BTreeMap::new();
    let mut json_records: Vec<String> = Vec::new();
    let mut total_tps = 0.0f64;
    let mut tps_n = 0usize;

    for (idx, c) in cases.iter().enumerate() {
        // Baseline (No-Memory)
        let (base_ans, base_ok) = if skip_baseline {
            (String::new(), false)
        } else {
            gpu.memt_set_read_enabled(false);
            let (ans, _, _) = generate_greedy(&mut gpu, &tok, &c.question, max_new_tokens)?;
            let (ok, _) = eval_answer(c, &ans);
            (ans, ok)
        };

        // MemT Zero-History: commit -> save -> reset -> reload -> generate
        gpu.memt_reset()?;
        if !c.commits.is_empty() {
            for (ci, commit_txt) in c.commits.iter().enumerate() {
                let c_ids = format_commit_tokens(&tok, commit_txt);
                gpu.memt_commit_tokens(&c_ids, sleep_passes, ci == 0, 1.0, max_head_norm)?;
            }
            gpu.memt_save_state(&tmp_state)?;
            gpu.memt_reset()?;
            gpu.memt_load_state(&tmp_state)?;
        }
        let (memt_ans, _ntok, tps) = generate_greedy(&mut gpu, &tok, &c.question, max_new_tokens)?;
        let (memt_ok, stale_hit) = eval_answer(c, &memt_ans);
        total_tps += tps;
        tps_n += 1;

        let entry = axis_stats.entry(c.axis.clone()).or_insert((0, 0, 0, 0));
        if memt_ok {
            entry.0 += 1;
        }
        if base_ok {
            entry.1 += 1;
        }
        if stale_hit && c.axis == "overwrite" {
            entry.2 += 1;
        }
        entry.3 += 1;

        println!(
            "[{:03}/{}] {:<14} {:<16} memt={} base={} stale={} | {:.1} tok/s | ans={:?}",
            idx + 1,
            cases.len(),
            c.axis,
            c.id,
            if memt_ok { "PASS" } else { "FAIL" },
            if skip_baseline {
                "SKIP"
            } else if base_ok {
                "PASS"
            } else {
                "FAIL"
            },
            stale_hit,
            tps,
            memt_ans
        );

        let esc = |s: &str| {
            s.replace('\\', "\\\\")
                .replace('"', "\\\"")
                .replace('\n', "\\n")
        };
        json_records.push(format!(
            "{{\"id\":\"{}\",\"axis\":\"{}\",\"memt_ok\":{},\"base_ok\":{},\"stale_hit\":{},\"memt_ans\":\"{}\",\"base_ans\":\"{}\"}}",
            esc(&c.id),
            esc(&c.axis),
            memt_ok,
            base_ok,
            stale_hit,
            esc(&memt_ans),
            esc(&base_ans),
        ));
    }

    let _ = fs::remove_file(&tmp_state);

    // Print Summary Table with 95% Wilson CI
    println!(
        "\n=== LeanSonic MemT Zero-History Recall Summary (sleep_passes={sleep_passes}, T=0) ==="
    );
    println!(
        "{:<16} | {:>12} | {:>12} | {:>9} | {:>18} | {:>10}",
        "Axis", "MemT Pass", "Base Pass", "Delta", "MemT 95% Wilson CI", "Stale Leak"
    );
    println!("{}", "-".repeat(90));
    let (mut tot_m, mut tot_b, mut tot_s, mut tot_n) = (0usize, 0usize, 0usize, 0usize);
    for (axis, (m, b, s, n)) in &axis_stats {
        tot_m += m;
        tot_b += b;
        tot_s += s;
        tot_n += n;
        let mp = (*m as f64) * 100.0 / (*n as f64);
        let bp = (*b as f64) * 100.0 / (*n as f64);
        let (lo, hi) = wilson_95(*m, *n);
        let stale_str = if axis == "overwrite" {
            format!("{s}/{n} ({:.1}%)", (*s as f64) * 100.0 / (*n as f64))
        } else {
            "-".to_string()
        };
        println!(
            "{:<16} | {:>4}/{:<3} ({:>5.1}%) | {:>4}/{:<3} ({:>5.1}%) | {:>+7.1}pp | [{:>5.1}%, {:>5.1}%] | {:>10}",
            axis,
            m,
            n,
            mp,
            b,
            n,
            bp,
            mp - bp,
            lo,
            hi,
            stale_str
        );
    }
    let tot_mp = (tot_m as f64) * 100.0 / (tot_n.max(1) as f64);
    let tot_bp = (tot_b as f64) * 100.0 / (tot_n.max(1) as f64);
    let (lo, hi) = wilson_95(tot_m, tot_n);
    println!("{}", "-".repeat(90));
    println!(
        "{:<16} | {:>4}/{:<3} ({:>5.1}%) | {:>4}/{:<3} ({:>5.1}%) | {:>+7.1}pp | [{:>5.1}%, {:>5.1}%] | {:>10}",
        "OVERALL",
        tot_m,
        tot_n,
        tot_mp,
        tot_b,
        tot_n,
        tot_bp,
        tot_mp - tot_bp,
        lo,
        hi,
        format!("{tot_s}")
    );
    if tps_n > 0 {
        println!(
            "Mean MemT Zero-History decode throughput: {:.1} tok/s",
            total_tps / (tps_n as f64)
        );
    }

    if let Some(ref jp) = json_out {
        let body = format!("[\n  {}\n]\n", json_records.join(",\n  "));
        fs::write(jp, body).map_err(|e| format!("write {}: {e}", jp.display()))?;
        println!("Saved detailed JSON results to {}", jp.display());
    }
    Ok(())
}
