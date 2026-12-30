//! `leansonic multiseq`: multi-sequence state checks and throughput (#12 / #107).
//!
//! `--mode check` runs every sequence alone (fresh state), then all of them interleaved one
//! token at a time, and requires identical greedy tokens per sequence.

use std::path::Path;
use std::time::Instant;

use leansonic_core::elastic_slot_pool::{BPauseController, ElasticSlotPool};
use leansonic_core::generated_low_ir::{
    ms_cli_accept_match_1403_ir, ms_cli_batch_df2_eligible_1403_ir, ms_cli_curvek_bucket_1403_ir,
    ms_cli_cycle_should_log_1403_ir, ms_cli_tokens_0ulp_eq_1403_ir,
    ms_cli_verify_pack_fits_1403_ir, ms_count_pos_1403_ir, ms_eq_u64_1403_ir, ms_lt_u64_1403_ir,
    ms_multi_slot_active_1403_ir, ms_seq_count_valid_1403_ir,
};
use leansonic_core::generated_spec::{
    MS_BPAUSE_DEFAULT_RESERVE_MIB_1403_SSOT, MS_BPAUSE_POOL_SLOTS_1403_SSOT,
    MS_MAX_BATCH_ROWS_1403_SSOT, MS_Q38_SPEC_MAX_K_1403_SSOT, MS_Q38_SPEC_MIN_K_1403_SSOT,
    MS_Q4_DEFAULT_CTX_1403_SSOT, MS_Q4_DF2_MAX_DRAFT_1403_SSOT, MS_Q4_MTP_MAX_DRAFT_1403_SSOT,
    MS_Q4_PREFILL_CTX_MARGIN_1403_SSOT, MS_Q4_SUFFIX_BURST_MIN_1403_SSOT,
};
use leansonic_core::grammar::AllowBitset;
use leansonic_core::inkling2_gpu::Inkling2GpuEngine;
use leansonic_core::inkling2_mtp::{spec_copy_match, ContextCopyIndex, SuffixDrafter};
use leansonic_core::qwen38_gpu::Qwen38GpuEngine;
use leansonic_core::qwen38_mtp::{
    spec_decode_tokens as q38_spec_decode_tokens, spec_prefill_prompt as q38_spec_prefill_prompt,
    spec_reserve_verify as q38_spec_reserve_verify, Qwen38MtpDrafter, SpecStats as Q38SpecStats,
};
use leansonic_core::qwen4_gpu::{is_qwen4_35b_dir, Qwen4GpuEngine, Q4_VOCAB};
use leansonic_core::qwen_bpe::{
    QwenBpeTokenizer, QWEN_TOK_THINK_CLOSE, QWEN_TOK_THINK_OPEN, QWEN_TOK_TOOL_CALL_CLOSE,
    QWEN_TOK_TOOL_CALL_OPEN,
};
use leansonic_core::sha256::sha256_hex;
use leansonic_core::spec_curvek::CurveKController;
use leansonic_core::tiktoken::TiktokenBpe;

fn is_qwen38_dir(dir: &Path) -> bool {
    if let Ok(cfg) = std::fs::read_to_string(dir.join("config.json")) {
        return cfg.contains("qwen4_exp") || cfg.contains("Qwen4Exp");
    }
    false
}

pub(crate) fn f32_slice_sha256(vals: &[f32]) -> String {
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    sha256_hex(&bytes)
}

fn u32_slice_sha256(vals: &[u32]) -> String {
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    sha256_hex(&bytes)
}

fn read_linux_rss_bytes() -> usize {
    if let Ok(statm) = std::fs::read_to_string("/proc/self/statm") {
        if let Some(rss_pages) = statm.split_whitespace().nth(1) {
            if let Ok(p) = rss_pages.parse::<usize>() {
                return p * 4096;
            }
        }
    }
    0
}

const MIXED_PROMPTS: [&str; 4] = [
    "Implement a zero-dependency Rust ring buffer struct `RingQueue<T, const N: usize>` with `push`, `pop`, `len`, `is_empty`, and unit tests.",
    "Return a strict JSON object with keys `endpoints` (array of 6 REST endpoints with `method`, `path`, `req_schema`, `resp_schema`, and `rate_limit_rpm`). Output JSON only.",
    "Solve step by step: A train leaves Tokyo at 08:15 at 210 km/h and another leaves Osaka (515 km away) at 08:45 at 240 km/h toward Tokyo. At what exact clock time (HH:MM:SS) and distance from Tokyo do they meet?",
    "Write a vivid atmospheric literary opening scene set in an autumn mountain observatory just before a comet's perihelion, using rich sensory imagery without repeating phrases.",
];

fn encode_builtin_prompts(
    dir: &Path,
    is_qwen4: bool,
    seqs: usize,
    mode: &str,
) -> Result<Vec<Vec<u32>>, String> {
    let pick_idx = |s: usize| -> usize {
        match mode {
            "code" => 0,
            "json" => 1,
            "math" => 2,
            "prose" => 3,
            _ => s % MIXED_PROMPTS.len(),
        }
    };
    if is_qwen4 || is_qwen38_dir(dir) {
        let tok_path = if dir.join("tokenizer.json").exists() {
            dir.join("tokenizer.json")
        } else {
            dir.join("tokenizer-compat").join("tokenizer.json")
        };
        let tok = QwenBpeTokenizer::load_from_file(&tok_path)
            .map_err(|e| format!("load tokenizer {}: {e}", tok_path.display()))?;
        let n_reqs = if is_qwen4 && mode == "mixed" {
            seqs.max(MIXED_PROMPTS.len())
        } else {
            seqs
        };
        Ok((0..n_reqs)
            .map(|s| {
                let base_txt = MIXED_PROMPTS[pick_idx(s)];
                let txt = if mode != "mixed" && s > 0 {
                    format!("{base_txt} (Variant #{s})")
                } else {
                    base_txt.to_string()
                };
                if is_qwen4 {
                    tok.encode_qwen4_chat_prompt(&txt, "none")
                } else {
                    tok.encode_chat_prompt(&txt, "none")
                }
            })
            .collect())
    } else {
        let tok = TiktokenBpe::from_model_dir(dir)
            .map_err(|e| format!("load Inkling tokenizer {}: {e}", dir.display()))?;
        let n_reqs = if is_qwen4 && mode == "mixed" {
            seqs.max(MIXED_PROMPTS.len())
        } else {
            seqs
        };
        Ok((0..n_reqs)
            .map(|s| {
                let base_txt = MIXED_PROMPTS[pick_idx(s)];
                let txt = if mode != "mixed" && s > 0 {
                    format!("{base_txt} (Variant #{s})")
                } else {
                    base_txt.to_string()
                };
                tok.format_inkling2_chat(&txt, "none")
            })
            .collect())
    }
}

#[allow(clippy::too_many_arguments)]
fn run_qwen4(
    dir: &Path,
    seqs: usize,
    prompts: &[Vec<u32>],
    gen: usize,
    max_ctx: usize,
    check: bool,
    spec: usize,
    use_curvek: bool,
    mtp_only: bool,
    tool_choice_grammar: bool,
    cycles: usize,
    no_bevy: bool,
    prefix_cache_slots: bool,
) -> Result<(), String> {
    if !ms_seq_count_valid_1403_ir(seqs as u64) {
        return Err(format!("Qwen4 multiseq supports C in 1..=32, got {seqs}"));
    }
    let mut eng = Qwen4GpuEngine::load_from_dir_for_slots(
        dir,
        max_ctx,
        seqs,
        ms_count_pos_1403_ir(spec as u64),
    )?;
    eng.init_slots(seqs)?;
    if no_bevy {
        eng.bevy_enabled = false;
    }
    let has_df2 = if ms_count_pos_1403_ir(spec as u64) && !mtp_only {
        eng.load_dflash2(None)?
    } else {
        false
    };
    if has_df2 {
        // `multiseq` drives `CurveKController` directly when `use_curvek == true`, while keeping calibrated DFlash2 confidence cutoffs active!
        eng.set_dflash2_curvek(use_curvek, false);
    }
    let has_mtp = if ms_count_pos_1403_ir(spec as u64) && !has_df2 {
        eng.load_mtp()?
    } else {
        false
    };
    if mtp_only && ms_count_pos_1403_ir(spec as u64) && !has_mtp {
        return Err("--mtp-only requested on Qwen4 but checkpoint has no mtp.* weights".into());
    }

    let mut masked_vocab_count = 0usize;
    if tool_choice_grammar {
        let tok_path = if dir.join("tokenizer.json").exists() {
            dir.join("tokenizer.json")
        } else {
            dir.join("tokenizer-compat").join("tokenizer.json")
        };
        let tok = QwenBpeTokenizer::load_from_file(&tok_path)
            .map_err(|e| format!("load tokenizer {}: {e}", tok_path.display()))?;
        let mut bitset = AllowBitset::new_all(Q4_VOCAB);
        for &ctrl in &[
            QWEN_TOK_TOOL_CALL_OPEN,
            QWEN_TOK_TOOL_CALL_CLOSE,
            QWEN_TOK_THINK_OPEN,
            QWEN_TOK_THINK_CLOSE,
        ] {
            bitset.disallow(ctrl as usize);
        }
        // Disallow markdown backtick fence tokens so code/JSON prompts actively hit GPU bitset masking!
        let mut tid = 0usize;
        while ms_lt_u64_1403_ir(tid as u64, Q4_VOCAB as u64) {
            if !tok.is_special_token(tid as u32)
                && tok.decode_token_bytes(tid as u32).contains(&b'`')
            {
                bitset.disallow(tid);
            }
            tid += 1;
        }
        masked_vocab_count = Q4_VOCAB - bitset.count_allowed();
        eng.set_allow_bitset(&bitset)?;
        println!(
            "[Qwen4 AllowBitset] tool_choice=none + no-fence grammar active: disallowed {masked_vocab_count}/{Q4_VOCAB} tokens"
        );
    }

    // 1) Optional C=1 solo reference (`MTP + SuffixDrafter OFF`) for 0-ULP parity check (exercises CUDA Graph decode).
    let mut alone: Vec<Vec<u32>> = Vec::new();
    let mut alone_logits_sha: Vec<String> = Vec::new();
    if check {
        for p in prompts {
            eng.reset()?;
            let mut tok = eng.forward_prefill(p, true)?;
            let mut out = vec![tok];
            let mut step = 1usize;
            while ms_lt_u64_1403_ir(step as u64, gen as u64) {
                tok = eng.forward_token(tok, true)?;
                out.push(tok);
                step += 1;
            }
            let _ = eng.forward_token(*out.last().unwrap(), true)?;
            alone_logits_sha.push(f32_slice_sha256(&eng.read_logits()?));
            alone.push(out);
        }
    }

    let n_cycles = cycles.max(1);
    let mut vram_free_c1 = 0usize;
    let mut rss_c1 = 0usize;
    let mut vram_free_last = 0usize;
    let mut rss_last = 0usize;

    let mut cyc = 1usize;
    while ms_lt_u64_1403_ir(cyc as u64, (n_cycles + 1) as u64) {
        let total_pf_toks: usize = prompts.iter().map(|p| p.len()).sum();
        let mut pf_ms = 0.0f64;
        let mut dec_ms = 0.0f64;
        let mut shared_pfx_len = 0usize;
        let mut curvek = CurveKController::for_qwen4_dflash2(seqs, false);
        let (mut drafted, mut accepted, mut suf_steps, mut neural_steps, mut batch0_steps) =
            (0usize, 0usize, 0usize, 0usize, 0usize);
        let mut batched_all: Vec<Vec<u32>> = Vec::with_capacity(prompts.len());
        let mut logits_sha_all: Vec<String> = Vec::with_capacity(prompts.len());

        for req_chunk in prompts.chunks(seqs) {
            let c_active = req_chunk.len();
            let mut cur: Vec<u32> = Vec::with_capacity(c_active);
            let mut batched: Vec<Vec<u32>> = Vec::with_capacity(c_active);
            let t_pf = Instant::now();
            if prefix_cache_slots && ms_multi_slot_active_1403_ir(c_active as u64) {
                let slot_ids: Vec<usize> = (0..c_active).collect();
                let p_refs: Vec<&[u32]> = req_chunk.iter().map(|p| p.as_slice()).collect();
                let (toks, pfx_len) = eng.prefill_slots_shared_prefix(&slot_ids, &p_refs)?;
                shared_pfx_len = pfx_len;
                for tok in toks {
                    cur.push(tok);
                    batched.push(vec![tok]);
                }
            } else {
                for (s, p) in req_chunk.iter().enumerate() {
                    let tok = eng.prefill_slot(s, p)?;
                    cur.push(tok);
                    batched.push(vec![tok]);
                }
            }
            pf_ms += t_pf.elapsed().as_secs_f64() * 1e3;

            let t0 = Instant::now();
            if !ms_count_pos_1403_ir(spec as u64) {
                let mut step = 1usize;
                while ms_lt_u64_1403_ir(step as u64, gen as u64) {
                    let next = eng.forward_batch_decode(&cur)?;
                    let mut s = 0usize;
                    while ms_lt_u64_1403_ir(s as u64, c_active as u64) {
                        cur[s] = next[s];
                        batched[s].push(next[s]);
                        s += 1;
                    }
                    step += 1;
                }
            } else {
                let mut hists: Vec<Vec<u32>> = req_chunk.to_vec();
                let max_draft = if has_df2 {
                    spec.min(MS_Q4_DF2_MAX_DRAFT_1403_SSOT)
                } else {
                    spec.min(MS_Q4_MTP_MAX_DRAFT_1403_SSOT)
                };
                loop {
                    let active: Vec<usize> = (0..c_active)
                        .filter(|&s| ms_lt_u64_1403_ir(batched[s].len() as u64, gen as u64))
                        .collect();
                    if !ms_count_pos_1403_ir(active.len() as u64) {
                        break;
                    }
                    // Issue #531: Multi-Slot Wide-Batch DFlash 2 Speculative Decode (`C = 2..=32`, `B <= 256`, `0-ULP`)
                    if ms_cli_batch_df2_eligible_1403_ir(has_df2, active.len() as u64) {
                        let min_rem = active
                            .iter()
                            .map(|&s| gen - batched[s].len())
                            .min()
                            .unwrap_or(1);
                        let raw_cap_k = max_draft
                            .min(min_rem.saturating_sub(1))
                            .min((MS_MAX_BATCH_ROWS_1403_SSOT / active.len()).saturating_sub(1));
                        let cap_k = leansonic_core::generated_low_ir::ms_spilled_cap_k_draft_1660_ir(
                            eng.spilled_layers as u64,
                            active.len() as u64,
                            raw_cap_k as u64,
                        ) as usize;
                        let batch_k = if use_curvek && ms_count_pos_1403_ir(cap_k as u64) {
                            let raw_k = active
                                .iter()
                                .map(|&s| curvek.recommend_slot_k(s, cap_k))
                                .min()
                                .unwrap_or(cap_k);
                            ms_cli_curvek_bucket_1403_ir(raw_k as u64, cap_k as u64) as usize
                        } else {
                            cap_k
                        };
                        if ms_count_pos_1403_ir(batch_k as u64)
                            && eng.can_verify_batch_slots(&active, 1 + batch_k)
                        {
                            let active_toks: Vec<u32> = active.iter().map(|&s| cur[s]).collect();
                            let active_hists: Vec<&[u32]> =
                                active.iter().map(|&s| hists[s].as_slice()).collect();
                            let ts = Instant::now();
                            let batch_res = eng.spec_decode_batch_slots_with_histories(
                                &active,
                                &active_toks,
                                Some(&active_hists),
                                batch_k,
                            )?;
                            let b_ms = ts.elapsed().as_secs_f64() * 1e3;
                            let mut obs: Vec<(usize, usize, usize)> =
                                Vec::with_capacity(active.len());
                            for (&s, (emitted, d, a)) in active.iter().zip(batch_res) {
                                drafted += d;
                                accepted += a;
                                if ms_count_pos_1403_ir(d as u64) {
                                    neural_steps += 1;
                                    obs.push((s, d, a.min(d)));
                                }
                                hists[s].push(cur[s]);
                                for (ei, &et) in emitted.iter().enumerate() {
                                    if ms_lt_u64_1403_ir(batched[s].len() as u64, gen as u64) {
                                        batched[s].push(et);
                                        if ms_lt_u64_1403_ir((ei + 1) as u64, emitted.len() as u64)
                                            && ms_lt_u64_1403_ir(
                                                batched[s].len() as u64,
                                                gen as u64,
                                            )
                                        {
                                            hists[s].push(et);
                                        }
                                    }
                                }
                                cur[s] = *batched[s].last().unwrap();
                            }
                            if use_curvek && ms_count_pos_1403_ir(obs.len() as u64) {
                                curvek.observe_batch_step(
                                    &obs,
                                    batch_k,
                                    b_ms / (active.len() as f64),
                                );
                            }
                            continue;
                        }
                    }
                    let mut zero_slots = Vec::new();
                    let mut zero_toks = Vec::new();
                    let mut spec_slots = Vec::new();
                    let suffix_burst_on =
                        std::env::var("LEANSONIC_SUFFIX_BURST").ok().as_deref() != Some("0");
                    let single_slot_max_draft = if has_df2 && suffix_burst_on {
                        max_draft.max(MS_Q4_SUFFIX_BURST_MIN_1403_SSOT)
                    } else {
                        max_draft
                    };
                    for &s in &active {
                        let rem = gen - batched[s].len();
                        let cap_s = single_slot_max_draft.min(rem.saturating_sub(1));
                        let k_s = if !ms_count_pos_1403_ir(cap_s as u64)
                            || !ms_lt_u64_1403_ir(active.len() as u64, 4)
                        {
                            0
                        } else if use_curvek && !(ms_eq_u64_1403_ir(seqs as u64, 1) && has_df2) {
                            curvek.recommend_slot_k(s, cap_s)
                        } else {
                            cap_s
                        };
                        if !ms_count_pos_1403_ir(k_s as u64) {
                            zero_slots.push(s);
                            zero_toks.push(cur[s]);
                        } else {
                            spec_slots.push((s, k_s));
                        }
                    }
                    if ms_count_pos_1403_ir(zero_slots.len() as u64) {
                        let tb = Instant::now();
                        let next = eng.forward_batch_decode_slots(&zero_slots, &zero_toks)?;
                        let b_ms = tb.elapsed().as_secs_f64() * 1e3;
                        curvek
                            .cost
                            .observe_step_ms(1, 0, b_ms / (zero_slots.len() as f64));
                        batch0_steps += 1;
                        for (&s, &nt) in zero_slots.iter().zip(&next) {
                            hists[s].push(cur[s]);
                            batched[s].push(nt);
                            cur[s] = nt;
                        }
                    }
                    for (s, k_s) in spec_slots {
                        let ts = Instant::now();
                        let (emitted, d, a, used_suf) =
                            eng.spec_decode_slot(s, &hists[s], cur[s], k_s)?;
                        let s_ms = ts.elapsed().as_secs_f64() * 1e3;
                        if use_curvek && ms_count_pos_1403_ir(d as u64) {
                            curvek.observe_batch_step(&[(s, d, a.min(d))], d, s_ms);
                        }
                        drafted += d;
                        accepted += a;
                        if ms_count_pos_1403_ir(d as u64) {
                            if used_suf {
                                suf_steps += 1;
                            } else {
                                neural_steps += 1;
                            }
                        }
                        hists[s].push(cur[s]);
                        for (ei, &et) in emitted.iter().enumerate() {
                            if ms_lt_u64_1403_ir(batched[s].len() as u64, gen as u64) {
                                batched[s].push(et);
                                if ms_lt_u64_1403_ir((ei + 1) as u64, emitted.len() as u64)
                                    && ms_lt_u64_1403_ir(batched[s].len() as u64, gen as u64)
                                {
                                    hists[s].push(et);
                                }
                            }
                        }
                        cur[s] = *batched[s].last().unwrap();
                    }
                }
            }
            dec_ms += t0.elapsed().as_secs_f64() * 1e3;

            for s in (0..c_active).filter(|_| check) {
                let _ = eng.forward_batch_decode_slots(&[s], &[cur[s]])?;
                logits_sha_all.push(f32_slice_sha256(&eng.read_logits()?));
            }
            batched_all.extend(batched);
        }

        let total_dec_toks = prompts.len() * (gen - 1);
        let agg_tps = total_dec_toks as f64 / (dec_ms / 1e3);
        let e2e_tps = total_dec_toks as f64 / ((pf_ms + dec_ms) / 1e3);
        let per_slot_tps = agg_tps / seqs as f64;
        if ms_cli_cycle_should_log_1403_ir(cyc as u64, n_cycles as u64, false) {
            let pfx_tag = if prefix_cache_slots {
                format!(" shared_prefix={shared_pfx_len}")
            } else {
                String::new()
            };
            println!(
                "[Qwen4 Multi-Slot C={seqs} cyc={cyc}/{n_cycles}{pfx_tag}] prefill: {total_pf_toks} tok in {pf_ms:.1} ms ({:.1} tok/s) | e2e={e2e_tps:.1} tok/s",
                total_pf_toks as f64 / (pf_ms / 1e3)
            );
            if ms_count_pos_1403_ir(spec as u64) {
                let acc_pct = if ms_count_pos_1403_ir(drafted as u64) {
                    100.0 * accepted as f64 / drafted as f64
                } else {
                    0.0
                };
                let ck_str = if use_curvek {
                    format!(
                        ", curvek=[{}], batch0_steps={batch0_steps}",
                        curvek.format_bucket_summary()
                    )
                } else {
                    String::new()
                };
                println!(
                    "[Qwen4 Spec K={spec} C={seqs} df2={has_df2} mtp={has_mtp} grammar_masked={masked_vocab_count} curvek={use_curvek}] decode: {total_dec_toks} tok in {dec_ms:.1} ms ({agg_tps:.1} tok/s total, {per_slot_tps:.1} tok/s/slot) | accepted {accepted}/{drafted} ({acc_pct:.1}%), neural_steps={neural_steps}, suffix_steps={suf_steps}{ck_str}"
                );
            } else {
                let bevy_str = eng
                    .bevy_stats()
                    .filter(|bs| bs.layer_calls > 0)
                    .map(|bs| {
                        let tot = (bs.cache_hits + bs.cache_misses).max(1) as f64;
                        let hit_pct = 100.0 * (bs.cache_hits as f64) / tot;
                        let sched_us = (bs.sched_ns as f64) / (bs.layer_calls as f64) / 1000.0;
                        let h2d_gb = (bs.h2d_bytes as f64) / (1024.0 * 1024.0 * 1024.0);
                        format!(
                            " | bevy[hit={hit_pct:.1}% ready_waves={}/{} sched={sched_us:.1}us/L h2d={h2d_gb:.2}GiB]",
                            bs.ready_waves, bs.total_waves
                        )
                    })
                    .unwrap_or_default();
                println!(
                    "[Qwen4 Multi-Slot C={seqs} grammar_masked={masked_vocab_count}] batched decode: {total_dec_toks} tok in {dec_ms:.1} ms ({agg_tps:.1} tok/s total, {per_slot_tps:.1} tok/s/slot){bevy_str}"
                );
            }
        }

        let mut ok = true;
        for s in (0..prompts.len()).filter(|_| check) {
            let b_logits_sha = &logits_sha_all[s];
            let tok_sha = u32_slice_sha256(&batched_all[s]);
            let first = alone[s]
                .iter()
                .zip(&batched_all[s])
                .position(|(a, b)| a != b);
            let logits_eq = &alone_logits_sha[s] == b_logits_sha;
            let seq_ok = ms_cli_tokens_0ulp_eq_1403_ir(first.is_none(), logits_eq);
            if ms_cli_cycle_should_log_1403_ir(cyc as u64, n_cycles as u64, !seq_ok) {
                println!(
                    "seq {s} [cyc {cyc}]: prompt {} tokens, first_diff={first:?}, logits_0ulp={logits_eq}, tokens_sha256={tok_sha}, logits_sha256={b_logits_sha}",
                    prompts[s].len()
                );
            }
            ok &= seq_ok;
        }
        if !ok {
            return Err(format!("MULTISEQ CHECK FAIL on cycle {cyc}"));
        }
        eng.ctx.sync_compute()?;
        let (free_v, _) = eng.ctx.mem_info().unwrap_or((0, 0));
        let rss = read_linux_rss_bytes();
        if ms_eq_u64_1403_ir(cyc as u64, 1) {
            vram_free_c1 = free_v;
            rss_c1 = rss;
        }
        vram_free_last = free_v;
        rss_last = rss;
        cyc += 1;
    }
    if ms_multi_slot_active_1403_ir(n_cycles as u64) {
        let vram_leak_bytes = vram_free_c1.saturating_sub(vram_free_last);
        let rss_delta_bytes = rss_last as isize - rss_c1 as isize;
        println!(
            "[Qwen4 Leak Check {n_cycles} cycles] vram_free_c1={vram_free_c1} B, vram_free_c{n_cycles}={vram_free_last} B, vram_leak_bytes={vram_leak_bytes} B, rss_delta_bytes={rss_delta_bytes} B"
        );
        if ms_count_pos_1403_ir(vram_leak_bytes as u64) {
            return Err(format!("VRAM leak detected: {vram_leak_bytes} B"));
        }
    }
    println!("MULTISEQ CHECK PASS");
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_qwen38_combo2(
    dir: &Path,
    prompts: &[Vec<u32>],
    gen: usize,
    max_ctx: usize,
    spec: usize,
    use_bpause: bool,
    use_replay_ssm: bool,
    cycles: usize,
) -> Result<(), String> {
    let use_replay_ssm = use_replay_ssm
        || std::env::var("LEANSONIC_REPLAY_SSM")
            .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    let spec_k = spec.clamp(MS_Q38_SPEC_MIN_K_1403_SSOT, MS_Q38_SPEC_MAX_K_1403_SSOT);
    // 1) Baseline (`ElasticSlotPool/BPAUSE + ReplaySSM` OFF: Solo + Spec `FLIST + BasinKV + Looped(T=2)`).
    std::env::set_var("LEANSONIC_REPLAY_SSM", "0");
    let mut eng = Qwen38GpuEngine::load_from_dir_for_spec(dir, max_ctx, true, true)?;
    let mut mtp = Qwen38MtpDrafter::load_for_engine(&eng)?;
    let refs = Qwen38MtpDrafter::target_q4_refs(&eng);

    eng.replay_ssm = false;
    let mut alone_toks = Vec::with_capacity(prompts.len());
    let mut base_spec_logits_sha = Vec::with_capacity(prompts.len());
    for (s, p) in prompts.iter().enumerate() {
        eng.reset()?;
        let (first, _) = eng.prefill_tokens(p)?;
        let out = eng.generate_greedy_tokens(first, gen, &[], |_| {})?;
        alone_toks.push(out);

        eng.reset()?;
        mtp.reset();
        let (next, first_draft, _) = q38_spec_prefill_prompt(&mut eng, &mut mtp, refs, p, true)?;
        let _ = q38_spec_reserve_verify(&mut eng, spec_k, false)?;
        let mut base_stats = Q38SpecStats::default();
        let base_out = q38_spec_decode_tokens(
            &mut eng,
            &mut mtp,
            refs,
            next,
            first_draft,
            gen,
            spec_k,
            &[],
            &mut base_stats,
            |_| {},
        )?;
        let solo_diff = alone_toks[s]
            .iter()
            .zip(&base_out)
            .position(|(a, b)| a != b);
        if solo_diff.is_some() {
            return Err(format!(
                "Qwen3.8 Combo2 Solo vs Spec(ReplaySSM=OFF) diff {solo_diff:?} on seq {s}"
            ));
        }
        let _ = eng.forward_greedy_token(*base_out.last().unwrap())?;
        base_spec_logits_sha.push(f32_slice_sha256(&eng.read_last_logits()?));
    }

    // 2) Enable `ReplaySSM` (`0 B` GDN state snapshot + read-only recurrent verify) + `BPauseController`.
    eng.replay_ssm = use_replay_ssm;
    let bpause = if use_bpause {
        let pool = ElasticSlotPool::new(
            16 * 1024 * 1024 * 1024,
            8 * 1024 * 1024 * 1024,
            512 * 1024 * 1024,
            1024 * 1024 * 1024,
            64 * 1024 * 1024,
            MS_BPAUSE_POOL_SLOTS_1403_SSOT,
        )?;
        Some(BPauseController::new(pool))
    } else {
        None
    };

    let n_cycles = cycles.max(1);
    let mut vram_free_c1 = 0usize;
    let mut rss_c1 = 0usize;
    let mut vram_free_last = 0usize;
    let mut rss_last = 0usize;
    let mut max_bpause_us = 0u64;
    let mut bpause_resizes = 0u64;

    let mut cyc = 1usize;
    while ms_lt_u64_1403_ir(cyc as u64, (n_cycles + 1) as u64) {
        for (s, p) in prompts.iter().enumerate() {
            eng.reset()?;
            mtp.reset();
            let (next, first_draft, _) =
                q38_spec_prefill_prompt(&mut eng, &mut mtp, refs, p, true)?;
            let _ = q38_spec_reserve_verify(&mut eng, spec_k, false)?;
            let mut stats = Q38SpecStats::default();
            let out = if let Some(ref ctrl) = bpause {
                ctrl.set_decode_active(true);
                let mut step_idx = 0usize;
                let res = std::thread::scope(|scope| {
                    let worker = scope.spawn(|| {
                        let r1 =
                            ctrl.request_reserve_mib(MS_BPAUSE_DEFAULT_RESERVE_MIB_1403_SSOT)?;
                        let r2 = ctrl.request_reserve_mib(0)?;
                        Ok::<(u64, u64), String>((
                            r1.pause_latency_us.max(r2.pause_latency_us),
                            r2.resize_count,
                        ))
                    });
                    let dec = q38_spec_decode_tokens(
                        &mut eng,
                        &mut mtp,
                        refs,
                        next,
                        first_draft,
                        gen,
                        spec_k,
                        &[],
                        &mut stats,
                        |_| {
                            step_idx += 1;
                            ctrl.decode_step_barrier();
                        },
                    );
                    ctrl.decode_step_barrier();
                    ctrl.set_decode_active(false);
                    let (lat_us, rcnt) = worker.join().map_err(|_| "bpause worker panicked")??;
                    Ok::<(Vec<u32>, u64, u64), String>((dec?, lat_us, rcnt))
                })?;
                max_bpause_us = max_bpause_us.max(res.1);
                bpause_resizes = res.2;
                res.0
            } else {
                q38_spec_decode_tokens(
                    &mut eng,
                    &mut mtp,
                    refs,
                    next,
                    first_draft,
                    gen,
                    spec_k,
                    &[],
                    &mut stats,
                    |_| {},
                )?
            };
            let _ = eng.forward_greedy_token(*out.last().unwrap())?;
            let on_logits_sha = f32_slice_sha256(&eng.read_last_logits()?);
            let tok_sha = u32_slice_sha256(&out);
            let first = alone_toks[s].iter().zip(&out).position(|(a, b)| a != b);
            let logits_eq = base_spec_logits_sha[s] == on_logits_sha;
            let seq_ok = ms_cli_tokens_0ulp_eq_1403_ir(first.is_none(), logits_eq);
            if ms_cli_cycle_should_log_1403_ir(cyc as u64, n_cycles as u64, !seq_ok) {
                println!(
                    "[Qwen3.8 Combo2 cyc={cyc}/{n_cycles} seq={s}] prompt={} tok, spec={spec_k} acc={}/{}, replay_ssm={use_replay_ssm}, bpause_resizes={bpause_resizes} (max_pause={max_bpause_us} us), first_diff={first:?}, logits_0ulp={logits_eq}, tokens_sha256={tok_sha}, logits_sha256={on_logits_sha}",
                    p.len(),
                    stats.accepted,
                    stats.drafted
                );
            }
            if !seq_ok {
                return Err(format!("Qwen3.8 Combo2 0-ULP FAIL on cycle {cyc} seq {s}"));
            }
        }
        eng.ctx.sync_compute()?;
        let (free_v, _) = eng.ctx.mem_info().unwrap_or((0, 0));
        let rss = read_linux_rss_bytes();
        if ms_eq_u64_1403_ir(cyc as u64, 1) {
            vram_free_c1 = free_v;
            rss_c1 = rss;
        }
        vram_free_last = free_v;
        rss_last = rss;
        cyc += 1;
    }
    if ms_multi_slot_active_1403_ir(n_cycles as u64) {
        let vram_leak_bytes = vram_free_c1.saturating_sub(vram_free_last);
        let rss_delta_bytes = rss_last as isize - rss_c1 as isize;
        println!(
            "[Qwen3.8 Combo2 Leak Check {n_cycles} cycles] vram_free_c1={vram_free_c1} B, vram_free_c{n_cycles}={vram_free_last} B, vram_leak_bytes={vram_leak_bytes} B, rss_delta_bytes={rss_delta_bytes} B"
        );
        if ms_count_pos_1403_ir(vram_leak_bytes as u64) {
            return Err(format!("VRAM leak detected: {vram_leak_bytes} B"));
        }
    }
    println!("MULTISEQ CHECK PASS");
    Ok(())
}

pub fn run(args: &[String]) -> Result<(), String> {
    let mut dir = None;
    let mut tokens = None;
    let mut seqs = 4usize;
    let mut no_bevy = false;
    let mut gen = 32usize;
    let mut round_rows = 8usize;
    let mut check = true;
    let mut spec = 0usize;
    let mut dspark = false;
    let mut use_curvek = false;
    let mut mtp_only = false;
    let mut tool_choice_grammar = false;
    let mut use_bpause = false;
    let mut use_replay_ssm = false;
    let mut cycles = 1usize;
    let mut workload_mode: Option<String> = None;
    let mut same_prompt = false;
    let mut prefix_cache_slots = false;
    let mut ctx_override: Option<usize> = None;
    let mut i = 0;
    while ms_lt_u64_1403_ir(i as u64, args.len() as u64) {
        let v = args.get(i + 1).cloned();
        match args[i].as_str() {
            "--weights" => dir = v,
            "--tokens" => tokens = v,
            "--workload" => workload_mode = v,
            "--seqs" | "--slots" => seqs = v.and_then(|s| s.parse().ok()).ok_or("bad --seqs")?,
            "--gen" => gen = v.and_then(|s| s.parse().ok()).ok_or("bad --gen")?,
            "--ctx" => ctx_override = Some(v.and_then(|s| s.parse().ok()).ok_or("bad --ctx")?),
            "--round" => round_rows = v.and_then(|s| s.parse().ok()).ok_or("bad --round")?,
            "--spec" => spec = v.and_then(|s| s.parse().ok()).ok_or("bad --spec")?,
            "--cycles" => cycles = v.and_then(|s| s.parse().ok()).ok_or("bad --cycles")?,
            "--dspark" => {
                dspark = true;
                i += 1;
                continue;
            }
            "--curvek" => {
                use_curvek = true;
                i += 1;
                continue;
            }
            "--mtp-only" => {
                mtp_only = true;
                i += 1;
                continue;
            }
            "--tool-choice-grammar" => {
                tool_choice_grammar = true;
                i += 1;
                continue;
            }
            "--bpause" => {
                use_bpause = true;
                i += 1;
                continue;
            }
            "--replay-ssm" => {
                use_replay_ssm = true;
                i += 1;
                continue;
            }
            "--mixed" => {
                workload_mode = Some("mixed".to_string());
                i += 1;
                continue;
            }
            "--no-check" => {
                check = false;
                i += 1;
                continue;
            }
            "--sparse-kv" => {
                std::env::set_var("LEANSONIC_SPARSE_KV", "1");
                i += 1;
                continue;
            }
            "--same-prompt" => {
                same_prompt = true;
                i += 1;
                continue;
            }
            "--prefix-cache-slots" | "--prefix-cache" => {
                prefix_cache_slots = true;
                i += 1;
                continue;
            }
            "--no-bevy" => {
                no_bevy = true;
                i += 1;
                continue;
            }
            other => return Err(format!("unknown argument `{other}`")),
        }
        i += 2;
    }
    let dir = dir.ok_or("missing --weights <dir>")?;
    let dir_path = Path::new(&dir);
    let is_q4 = is_qwen4_35b_dir(dir_path);
    let is_q38 = is_qwen38_dir(dir_path);
    let prompts: Vec<Vec<u32>> = if let Some(ref wm) = workload_mode {
        encode_builtin_prompts(dir_path, is_q4, seqs, wm)?
    } else {
        let base = crate::parse_bench_tokens(&tokens.ok_or("missing --tokens or --mixed")?)?;
        if same_prompt {
            vec![base; seqs]
        } else {
            if base.len() < 3 * seqs + 8 {
                return Err("prompt too short for the requested number of sequences".into());
            }
            // Sequence `s` drops its last `3 * s` prompt tokens so the sequences differ.
            (0..seqs)
                .map(|s| base[..base.len() - 3 * s].to_vec())
                .collect()
        }
    };
    let max_prompt_len = prompts
        .iter()
        .map(|p| p.len())
        .max()
        .unwrap_or(MS_Q4_PREFILL_CTX_MARGIN_1403_SSOT);
    let max_ctx = ctx_override
        .or_else(|| {
            std::env::var("LEANSONIC_CTX")
                .ok()
                .and_then(|s| s.parse().ok())
        })
        .unwrap_or(MS_Q4_DEFAULT_CTX_1403_SSOT)
        .max(max_prompt_len + gen + MS_Q4_PREFILL_CTX_MARGIN_1403_SSOT);
    if is_q4 {
        return run_qwen4(
            dir_path,
            seqs,
            &prompts,
            gen,
            max_ctx,
            check,
            spec,
            use_curvek,
            mtp_only,
            tool_choice_grammar,
            cycles,
            no_bevy,
            prefix_cache_slots,
        );
    }
    if is_q38 {
        return run_qwen38_combo2(
            dir_path,
            &prompts,
            gen,
            max_ctx,
            spec,
            use_bpause,
            use_replay_ssm,
            cycles,
        );
    }
    std::env::set_var("LEANSONIC_SEQS", seqs.to_string());
    // `--dspark` loads the MTP drafter (per-sequence contexts) for `--spec K` rounds.
    let spec_k = if dspark { spec.max(1) } else { 0 };
    let mut eng =
        Inkling2GpuEngine::load_from_dir_with_spec(Path::new(&dir), max_ctx, true, spec_k)?;
    if !ms_eq_u64_1403_ir(eng.n_seqs as u64, seqs as u64) {
        return Err(format!("engine has {} sequences", eng.n_seqs));
    }
    if check {
        eng.disable_cert_head_for_dense_logits()?;
    }

    // 1) Each sequence alone (`forward_greedy_token` reference for interleaved `select_seq` check,
    //    and `C=1` non-speculative `decode_round` reference for `0-ULP` batched/spec verify parity).
    let mut alone = Vec::new();
    let mut alone_round = Vec::new();
    let mut alone_logits_sha = Vec::new();
    for (s, p) in prompts.iter().enumerate().filter(|_| check) {
        eng.select_seq(s)?;
        eng.reset()?;
        let (mut tok, _) = eng.prefill_tokens(p)?;
        let mut out = vec![tok];
        let mut step = 1usize;
        while ms_lt_u64_1403_ir(step as u64, gen as u64) {
            tok = eng.forward_greedy_token(tok)?;
            out.push(tok);
            step += 1;
        }
        alone.push(out);

        eng.select_seq(s)?;
        eng.reset()?;
        let (mut rtok, _) = eng.prefill_tokens(p)?;
        let mut rout = vec![rtok];
        let mut step = 1usize;
        while ms_lt_u64_1403_ir(step as u64, gen as u64) {
            rtok = if !ms_count_pos_1403_ir(spec as u64) {
                eng.decode_round(&[s], &[rtok])?[0]
            } else {
                let p0 = eng.verify_round(&[(s, &[rtok])])?[0][0];
                eng.commit_verify_round(&[1])?;
                p0
            };
            rout.push(rtok);
            step += 1;
        }
        let last_rtok = *rout.last().unwrap();
        if !ms_count_pos_1403_ir(spec as u64) {
            let _ = eng.decode_round(&[s], &[last_rtok])?;
        } else {
            let _ = eng.verify_round(&[(s, &[last_rtok])])?;
            eng.commit_verify_round(&[1])?;
        }
        alone_logits_sha.push(f32_slice_sha256(&eng.read_last_spec_logits()?));
        alone_round.push(rout);
    }
    // 2) All sequences interleaved token by token.
    let mut cur: Vec<u32> = Vec::new();
    let mut inter: Vec<Vec<u32>> = Vec::new();
    for (s, p) in prompts.iter().enumerate().filter(|_| check) {
        eng.select_seq(s)?;
        eng.reset()?;
        let (tok, _) = eng.prefill_tokens(p)?;
        cur.push(tok);
        inter.push(vec![tok]);
    }
    let t0 = Instant::now();
    for _ in (1..gen).filter(|_| check) {
        let mut s = 0usize;
        while ms_lt_u64_1403_ir(s as u64, seqs as u64) {
            eng.select_seq(s)?;
            let t = eng.forward_greedy_token(cur[s])?;
            cur[s] = t;
            inter[s].push(t);
            s += 1;
        }
    }
    let ms = t0.elapsed().as_secs_f64() * 1e3;

    let bpause = if use_bpause {
        let pool = ElasticSlotPool::new(
            16 * 1024 * 1024 * 1024,
            8 * 1024 * 1024 * 1024,
            512 * 1024 * 1024,
            1024 * 1024 * 1024,
            64 * 1024 * 1024,
            MS_BPAUSE_POOL_SLOTS_1403_SSOT,
        )?;
        Some(BPauseController::new(pool))
    } else {
        None
    };

    let n_cycles = cycles.max(1);
    let mut vram_free_c1 = 0usize;
    let mut rss_c1 = 0usize;
    let mut vram_free_last = 0usize;
    let mut rss_last = 0usize;

    let mut cyc = 1usize;
    while ms_lt_u64_1403_ir(cyc as u64, (n_cycles + 1) as u64) {
        // 3) All sequences in batched rounds (`decode_round`, up to 8 rows per pass).
        let mut cur3: Vec<u32> = Vec::new();
        let mut round: Vec<Vec<u32>> = Vec::new();
        for (s, p) in prompts.iter().enumerate() {
            eng.select_seq(s)?;
            eng.reset()?;
            let (tok, _) = eng.prefill_tokens(p)?;
            cur3.push(tok);
            round.push(vec![tok]);
        }
        let t1 = Instant::now();
        let (mut drafted, mut accepted, mut verify_rounds) = (0usize, 0usize, 0usize);
        let mut draft_ms = 0f64;
        let serial_drafts = std::env::var("LEANSONIC_SERIAL_DRAFTS").is_ok_and(|v| v == "1");
        if let Some(ref ctrl) = bpause {
            let _ = ctrl.request_reserve_mib(MS_BPAUSE_DEFAULT_RESERVE_MIB_1403_SSOT)?;
        }
        if !ms_count_pos_1403_ir(spec as u64) {
            let mut step = 1usize;
            while ms_lt_u64_1403_ir(step as u64, gen as u64) {
                if let Some(ref ctrl) = bpause {
                    ctrl.decode_step_barrier();
                }
                for chunk in (0..seqs).collect::<Vec<_>>().chunks(round_rows) {
                    let toks: Vec<u32> = chunk.iter().map(|&s| cur3[s]).collect();
                    let next = eng.decode_round(chunk, &toks)?;
                    for (k, &s) in chunk.iter().enumerate() {
                        cur3[s] = next[k];
                        round[s].push(next[k]);
                    }
                }
                step += 1;
            }
        } else {
            let mut copy_hist: Vec<Vec<u32>> = prompts.clone();
            let mut copy_idx: Vec<ContextCopyIndex> = (0..seqs)
                .map(|_| ContextCopyIndex::new(if dspark { spec_copy_match() } else { 0 }))
                .collect();
            let mut copy_rounds = 0usize;
            let mut curvek = CurveKController::for_mtp(seqs, 128, 1.4, false);
            let draft_max = std::env::var("LEANSONIC_MS_DRAFT_MAX")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(usize::MAX);
            loop {
                if let Some(ref ctrl) = bpause {
                    ctrl.decode_step_barrier();
                }
                let active_slots: Vec<usize> = (0..seqs)
                    .filter(|&s| ms_lt_u64_1403_ir(round[s].len() as u64, gen as u64))
                    .collect();
                if !ms_count_pos_1403_ir(active_slots.len() as u64) {
                    break;
                }
                let k_batch = if use_curvek {
                    curvek.recommend_k(&active_slots, spec)
                } else {
                    spec
                };
                let t_step = Instant::now();
                let mut runs: Vec<(usize, Vec<u32>)> = Vec::new();
                let mut rows = 0usize;
                let mut dsp: Vec<Vec<u32>> = vec![Vec::new(); seqs];
                let slot_k = |s: usize, ctrl: &CurveKController| -> usize {
                    let rem_k = k_batch.min(gen - round[s].len() - 1);
                    if !use_curvek || !ms_count_pos_1403_ir(rem_k as u64) {
                        return rem_k;
                    }
                    if ms_lt_u64_1403_ir(s as u64, ctrl.slots.len() as u64)
                        && !ms_lt_u64_1403_ir(ctrl.slots[s].observations, 3)
                        && ctrl.slots[s].survival[0] < 0.22
                    {
                        if ctrl.steps.is_multiple_of(12) {
                            2.min(rem_k)
                        } else {
                            0
                        }
                    } else {
                        rem_k
                    }
                };
                if dspark {
                    for &s in &active_slots {
                        while ms_lt_u64_1403_ir(
                            copy_hist[s].len() as u64,
                            (prompts[s].len() + round[s].len() - 1) as u64,
                        ) {
                            let i = copy_hist[s].len() - prompts[s].len();
                            copy_hist[s].push(round[s][i]);
                        }
                        let busy = ms_lt_u64_1403_ir(draft_max as u64, seqs as u64)
                            && ms_lt_u64_1403_ir(
                                spec as u64,
                                crate::serve_batch::BUSY_COPY_MIN_ROWS as u64,
                            );
                        let k = if busy { 0 } else { slot_k(s, &curvek) };
                        dsp[s] = copy_idx[s].run(&copy_hist[s], cur3[s], k);
                        copy_rounds += usize::from(!dsp[s].is_empty());
                    }
                    let reqs: Vec<(usize, u32, usize)> = active_slots
                        .iter()
                        .copied()
                        .filter_map(|s| {
                            let k = slot_k(s, &curvek);
                            if !ms_lt_u64_1403_ir(draft_max as u64, seqs as u64)
                                && dsp[s].is_empty()
                                && ms_count_pos_1403_ir(k as u64)
                            {
                                Some((s, cur3[s], k))
                            } else {
                                None
                            }
                        })
                        .collect();
                    let td = Instant::now();
                    let drafts = if !ms_count_pos_1403_ir(reqs.len() as u64) {
                        Vec::new()
                    } else if serial_drafts {
                        reqs.iter()
                            .map(|&(s, t, k)| eng.draft_for_seq(s, t, k))
                            .collect::<Result<Vec<_>, _>>()?
                    } else {
                        eng.draft_for_seqs(&reqs)?
                    };
                    draft_ms += td.elapsed().as_secs_f64() * 1e3;
                    for (&(s, _, _), d) in reqs.iter().zip(drafts) {
                        dsp[s] = d;
                    }
                }
                for &s in &active_slots {
                    let rem = gen.saturating_sub(round[s].len());
                    if !ms_count_pos_1403_ir(rem as u64) {
                        continue;
                    }
                    let mut run = vec![cur3[s]];
                    if dspark {
                        run.extend(std::mem::take(&mut dsp[s]));
                    } else {
                        let mut hist = prompts[s].clone();
                        hist.extend_from_slice(&round[s][..round[s].len() - 1]);
                        run.extend(SuffixDrafter::draft_from_history(
                            &hist,
                            cur3[s],
                            slot_k(s, &curvek),
                        ));
                    }
                    if !ms_cli_verify_pack_fits_1403_ir(
                        rows as u64,
                        run.len() as u64,
                        round_rows as u64,
                    ) {
                        if !ms_cli_verify_pack_fits_1403_ir(rows as u64, 1, round_rows as u64) {
                            break;
                        }
                        run.truncate(round_rows - rows);
                    }
                    rows += run.len();
                    runs.push((s, run));
                }
                if !ms_count_pos_1403_ir(runs.len() as u64) {
                    break;
                }
                let refs: Vec<(usize, &[u32])> =
                    runs.iter().map(|(s, r)| (*s, r.as_slice())).collect();
                let preds = eng.verify_round(&refs)?;
                verify_rounds += 1;
                let mut keep = Vec::with_capacity(runs.len());
                let mut outcomes = Vec::with_capacity(runs.len());
                for ((s, run), p) in runs.iter().zip(&preds) {
                    let mut a = 0;
                    while a + 1 < run.len()
                        && ms_cli_accept_match_1403_ir(
                            a as u64,
                            run.len() as u64,
                            p[a] as u64,
                            run[a + 1] as u64,
                        )
                    {
                        a += 1;
                    }
                    let d_s = run.len() - 1;
                    drafted += d_s;
                    accepted += a;
                    outcomes.push((*s, d_s, a));
                    let can_take = gen.saturating_sub(round[*s].len());
                    let take = (a + 1).min(can_take);
                    round[*s].extend_from_slice(&p[..take]);
                    cur3[*s] = *round[*s].last().unwrap();
                    keep.push(take);
                }
                eng.commit_verify_round(&keep)?;
                if use_curvek {
                    let step_ms = t_step.elapsed().as_secs_f64() * 1e3;
                    curvek.observe_batch_step(&outcomes, k_batch, step_ms);
                }
            }
            let ck_msg = if use_curvek {
                format!(", curvek=[{}]", curvek.format_bucket_summary())
            } else {
                String::new()
            };
            if ms_cli_cycle_should_log_1403_ir(cyc as u64, n_cycles as u64, false) {
                println!("spec [cyc {cyc}/{n_cycles}]: {verify_rounds} verify rounds, accepted {accepted}/{drafted} drafts, drafting {draft_ms:.1} ms, {copy_rounds} context copies{ck_msg}");
            }
        }
        if let Some(ref ctrl) = bpause {
            let _ = ctrl.request_reserve_mib(0)?;
        }
        let ms3 = t1.elapsed().as_secs_f64() * 1e3;
        if ms_cli_cycle_should_log_1403_ir(cyc as u64, n_cycles as u64, false) {
            println!(
                "batched rounds [cyc {cyc}/{n_cycles}]: {ms3:.1} ms for {} tokens ({:.1} tok/s total)",
                seqs * (gen - 1),
                (seqs * (gen - 1)) as f64 / (ms3 / 1e3)
            );
        }
        let mut ok = true;
        for s in (0..seqs).filter(|_| check) {
            let last_r = *round[s].last().unwrap();
            if !ms_count_pos_1403_ir(spec as u64) {
                let _ = eng.decode_round(&[s], &[last_r])?;
            } else {
                let _ = eng.verify_round(&[(s, &[last_r])])?;
                eng.commit_verify_round(&[1])?;
            }
            let r_logits_sha = f32_slice_sha256(&eng.read_last_spec_logits()?);
            let logits_eq = alone_logits_sha[s] == r_logits_sha;
            let tok_sha = u32_slice_sha256(&round[s]);
            let first = alone_round[s]
                .iter()
                .zip(&round[s])
                .position(|(a, b)| a != b);
            let seq_ok = ms_cli_tokens_0ulp_eq_1403_ir(first.is_none(), logits_eq);
            if ms_cli_cycle_should_log_1403_ir(cyc as u64, n_cycles as u64, !seq_ok) {
                println!(
                    "seq {s} [cyc {cyc}]: alone vs batched rounds first diff {first:?}, logits_0ulp={logits_eq}, tokens_sha256={tok_sha}, logits_sha256={r_logits_sha}"
                );
            }
            ok &= seq_ok;
        }
        for s in (0..seqs).filter(|_| check && ms_eq_u64_1403_ir(cyc as u64, n_cycles as u64)) {
            let first = alone[s].iter().zip(&inter[s]).position(|(a, b)| a != b);
            let h = alone[s].iter().fold(0xcbf29ce484222325u64, |h, &t| {
                (h ^ t as u64).wrapping_mul(0x100000001b3)
            });
            println!(
                "seq {s}: prompt {} tokens, alone vs interleaved first diff {:?}, hash {h:016x}",
                prompts[s].len(),
                first
            );
            ok &= first.is_none();
        }
        if !ok {
            return Err(format!("MULTISEQ CHECK FAIL on cycle {cyc}"));
        }
        eng.ctx.sync_compute()?;
        let (free_v, _) = eng.ctx.mem_info().unwrap_or((0, 0));
        let rss = read_linux_rss_bytes();
        if ms_eq_u64_1403_ir(cyc as u64, 1) {
            vram_free_c1 = free_v;
            rss_c1 = rss;
        }
        vram_free_last = free_v;
        rss_last = rss;
        cyc += 1;
    }
    if ms_multi_slot_active_1403_ir(n_cycles as u64) {
        let vram_leak_bytes = vram_free_c1.saturating_sub(vram_free_last);
        let rss_delta_bytes = rss_last as isize - rss_c1 as isize;
        println!(
            "[Inkling-2 Leak Check {n_cycles} cycles] vram_free_c1={vram_free_c1} B, vram_free_c{n_cycles}={vram_free_last} B, vram_leak_bytes={vram_leak_bytes} B, rss_delta_bytes={rss_delta_bytes} B"
        );
        if ms_count_pos_1403_ir(vram_leak_bytes as u64) {
            return Err(format!("VRAM leak detected: {vram_leak_bytes} B"));
        }
    }
    println!(
        "interleaved decode: {ms:.1} ms for {} tokens",
        seqs * (gen - 1)
    );
    println!("MULTISEQ CHECK PASS");
    Ok(())
}
