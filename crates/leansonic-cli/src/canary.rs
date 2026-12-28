//! `leansonic canary`: Deterministic constant-prompt & long-context retrieval gate (`#101`).
//!
//! Guards against silent numerical / attention / KV-cache regressions (such as FP16 Split-KV
//! partial overflow at long contexts or speculative verify divergence) by asserting:
//! 1. `short_tokyo` : Constant factual prompt (`"What is the capital of Japan?..."`) -> `"Tokyo"`,
//!    finite vocabulary logits and, when a GPU drafter is present, the same greedy token IDs
//!    with and without drafting (Qwen3.8 at K=1, Inkling at K=7).
//! 2. `needle_16k`  : Deterministic `16,384`-token archive retrieval (`"RAVEN-731"` @ `50%` depth)
//!    + `0` non-finite logits.
//! 3. `needle_128k` : Deterministic `131,072`-token archive retrieval (`"MARSH-527"` @ `50%` depth
//!    and `"CORAL-841"` @ `90%` depth, enabled via `--long` / `--long-only`) + `0` non-finite logits.

use std::path::Path;
use std::time::Instant;

use leansonic_core::inkling2_gpu::Inkling2GpuEngine;
use leansonic_core::qwen38_gpu::Qwen38GpuEngine;
use leansonic_core::qwen38_mtp::{
    spec_generate_streaming as q38_spec_generate_streaming, Qwen38MtpDrafter,
    SpecStats as Q38SpecStats,
};
use leansonic_core::qwen4_gpu::{is_qwen4_35b_dir, Qwen4GpuEngine};
use leansonic_core::qwen_bpe::{
    QwenBpeTokenizer, QWEN_TOK_ENDOFTEXT, QWEN_TOK_IM_END, QWEN_TOK_THINK_CLOSE,
};
use leansonic_core::serving::json_escape;
use leansonic_core::tiktoken::{
    TiktokenBpe, TOK_CONTENT_TEXT, TOK_END_MESSAGE, TOK_END_SAMPLING, TOK_MSG_MODEL,
};

fn load_qwen_tokenizer_for_dir(dir: &Path) -> Result<QwenBpeTokenizer, String> {
    let tok_path = if dir.join("tokenizer.json").exists() {
        dir.join("tokenizer.json")
    } else {
        dir.join("tokenizer-compat").join("tokenizer.json")
    };
    QwenBpeTokenizer::load_from_file(&tok_path)
        .map_err(|e| format!("load Qwen tokenizer {}: {e}", tok_path.display()))
}

fn deterministic_needle_code(len: usize, depth: usize) -> String {
    const TREES: [&str; 8] = [
        "PINE", "ALDER", "SPRUCE", "MAPLE", "WILLOW", "ASPEN", "LARCH", "CYPRESS",
    ];
    let tree = TREES[((len / 1024).wrapping_mul(7) + depth) % TREES.len()];
    let num = 100 + ((len / 256).wrapping_mul(13) + depth.wrapping_mul(9)) % 899;
    format!("{tree}-{num:03}")
}

fn build_qwen4_needle_prompt(
    tok: &QwenBpeTokenizer,
    len: usize,
    depth: usize,
    code: &str,
) -> Result<Vec<u32>, String> {
    if !(1..100).contains(&depth) || !(32..=1_048_576 - NEEDLE_MAX_NEW).contains(&len) {
        return Err("depth must be 1..99 and input plus output must fit context".into());
    }
    use leansonic_core::qwen_bpe::{
        PromptSegment, QWEN_TOK_IM_END, QWEN_TOK_IM_START, QWEN_TOK_THINK_CLOSE,
        QWEN_TOK_THINK_OPEN,
    };
    let prefix = tok.encode_segments(&[
        PromptSegment::Control(QWEN_TOK_IM_START),
        PromptSegment::UntrustedText("system\nReasoning effort is set to off."),
        PromptSegment::Control(QWEN_TOK_IM_END),
        PromptSegment::UntrustedText("\n"),
        PromptSegment::Control(QWEN_TOK_IM_START),
        PromptSegment::UntrustedText(
            "user\nRead the archive and report the verification code for the Juniper cabinet.\n",
        ),
    ]);
    let marker_text = format!(
        "\nArchive entry (Juniper cabinet): the Juniper cabinet was inspected in the registry; the verification code was {code}.\n"
    );
    let marker = tok.encode_plain(&marker_text);
    let suffix = tok.encode_segments(&[
        PromptSegment::UntrustedText(
            "\nQuestion: What is the verification code for the Juniper cabinet? Reply with the code only.",
        ),
        PromptSegment::Control(QWEN_TOK_IM_END),
        PromptSegment::UntrustedText("\n"),
        PromptSegment::Control(QWEN_TOK_IM_START),
        PromptSegment::UntrustedText("assistant\n"),
        PromptSegment::Control(QWEN_TOK_THINK_OPEN),
        PromptSegment::Control(QWEN_TOK_THINK_CLOSE),
    ]);
    let at = len * depth / 100;
    if at < prefix.len() || at + marker.len() + suffix.len() > len {
        return Err("input is too short to place the marker at that depth".into());
    }
    let pre = at - prefix.len();
    let post = len - at - marker.len() - suffix.len();
    let objects = [
        "map case",
        "ceramic tray",
        "blue chest",
        "east shelf",
        "field notebook",
        "travel ledger",
        "green cabinet",
    ];
    let places = ["library", "registry", "museum", "office", "post room"];
    let mut filler = Vec::new();
    let mut filler_texts = Vec::new();
    for i in 0.. {
        if filler.len() >= pre + post {
            break;
        }
        let object = objects[i % objects.len()];
        let place = places[i % places.len()];
        let entry = format!(
            "Archive entry {i}: the {object} was inspected in the {place}; the inventory count was {}.\n",
            17 + i % 41
        );
        filler.extend(tok.encode_plain(&entry));
        filler_texts.push(entry);
    }
    let recall_inject = if let Some(rcfg) =
        leansonic_core::episodic_recall::EpisodicRecallConfig::from_env()
    {
        use leansonic_core::episodic_recall::{EpisodicRecallStore, SessionId};
        let mut store = EpisodicRecallStore::open(rcfg)?;
        let sess =
            SessionId::from_prompt_prefix(format!("qwen4-canary:{len}:{depth}:{code}").as_bytes());
        let split_idx = (filler_texts.len() * depth) / 100;
        let mut body = String::new();
        for s in &filler_texts[..split_idx] {
            body.push_str(s);
        }
        body.push_str(&marker_text);
        for s in &filler_texts[split_idx..] {
            body.push_str(s);
        }
        let n_chunks = store.append_text(
            sess,
            prefix.len() as u32,
            (pre + post + marker.len()) as u32,
            &body,
        )?;
        let recalled = store.recall(
            sess,
            "What is the verification code for the Juniper cabinet?",
            2,
        )?;
        let pread_us: f64 = recalled.iter().map(|r| r.pread_us).sum();
        eprintln!(
            "[EpisodicRecall] qwen4 chunks={n_chunks} index_ram={}B payload_lru={}B recalled={} pread_us={pread_us:.1}",
            store.index_ram_bytes(),
            store.cached_payload_ram_bytes(),
            recalled.len()
        );
        let mut rec_text = String::from("\n[Recalled Context]\n");
        for r in &recalled {
            rec_text.push_str(&r.text);
            rec_text.push('\n');
        }
        tok.encode_plain(&rec_text)
    } else {
        Vec::new()
    };
    let post_keep = post.saturating_sub(recall_inject.len());
    let mut ids = prefix;
    ids.extend_from_slice(&filler[..pre]);
    ids.extend(marker);
    ids.extend_from_slice(&filler[pre..pre + post_keep]);
    ids.extend(recall_inject);
    ids.extend(suffix);
    Ok(ids)
}

fn is_qwen38_dir(dir: &Path) -> bool {
    if let Ok(cfg) = std::fs::read_to_string(dir.join("config.json")) {
        if cfg.contains("qwen4_exp") || cfg.contains("Qwen4Exp") {
            return true;
        }
    }
    false
}

fn build_qwen_needle_prompt(
    tok: &QwenBpeTokenizer,
    len: usize,
    depth: usize,
    code: &str,
) -> Result<Vec<u32>, String> {
    if !(1..100).contains(&depth) || !(32..=1_048_576 - NEEDLE_MAX_NEW).contains(&len) {
        return Err("depth must be 1..99 and input plus output must fit context".into());
    }
    use leansonic_core::qwen_bpe::{
        PromptSegment, QWEN_TOK_IM_END, QWEN_TOK_IM_START, QWEN_TOK_THINK_CLOSE,
        QWEN_TOK_THINK_OPEN,
    };
    let prefix = tok.encode_segments(&[
        PromptSegment::Control(QWEN_TOK_IM_START),
        PromptSegment::UntrustedText(
            "user\nRead the archive and report the verification code for the Juniper cabinet.\n",
        ),
    ]);
    let marker = tok.encode_plain(&format!(
        "\nArchive entry (Juniper cabinet): the Juniper cabinet was inspected in the registry; the verification code was {code}.\n"
    ));
    let suffix = tok.encode_segments(&[
        PromptSegment::UntrustedText(
            "\nQuestion: What is the verification code for the Juniper cabinet? Reply with the code only.",
        ),
        PromptSegment::Control(QWEN_TOK_IM_END),
        PromptSegment::UntrustedText("\n"),
        PromptSegment::Control(QWEN_TOK_IM_START),
        PromptSegment::UntrustedText("assistant\n"),
        PromptSegment::Control(QWEN_TOK_THINK_OPEN),
        PromptSegment::UntrustedText("\n\n"),
        PromptSegment::Control(QWEN_TOK_THINK_CLOSE),
        PromptSegment::UntrustedText("\n\n"),
    ]);
    let at = len * depth / 100;
    if at < prefix.len() || at + marker.len() + suffix.len() > len {
        return Err("input is too short to place the marker at that depth".into());
    }
    let pre = at - prefix.len();
    let post = len - at - marker.len() - suffix.len();
    let objects = [
        "map case",
        "ceramic tray",
        "blue chest",
        "east shelf",
        "field notebook",
        "travel ledger",
        "green cabinet",
    ];
    let places = ["library", "registry", "museum", "office", "post room"];
    let mut filler = Vec::new();
    for i in 0.. {
        if filler.len() >= pre + post {
            break;
        }
        let object = objects[i % objects.len()];
        let place = places[i % places.len()];
        let entry = format!(
            "Archive entry {i}: the {object} was inspected in the {place}; the inventory count was {}.\n",
            17 + i % 41
        );
        filler.extend(tok.encode_plain(&entry));
    }
    let mut ids = prefix;
    ids.extend_from_slice(&filler[..pre]);
    ids.extend(marker);
    ids.extend_from_slice(&filler[pre..pre + post]);
    ids.extend(suffix);
    Ok(ids)
}

fn decode_qwen_visible(tok: &QwenBpeTokenizer, tokens: &[u32]) -> (String, bool) {
    let start_idx = tokens
        .iter()
        .rposition(|&id| id == QWEN_TOK_THINK_CLOSE)
        .map(|p| p + 1)
        .unwrap_or(0);
    let mut bytes = Vec::new();
    let mut completed = false;
    for &id in &tokens[start_idx..] {
        if id == QWEN_TOK_IM_END || id == QWEN_TOK_ENDOFTEXT {
            completed = true;
            break;
        }
        if !tok.is_special_token(id) {
            bytes.extend_from_slice(tok.decode_token_bytes(id));
        }
    }
    (String::from_utf8_lossy(&bytes).into_owned(), completed)
}

#[allow(clippy::too_many_arguments)]
fn run_qwen4_canaries(
    weights_dir: &Path,
    short_only: bool,
    long: bool,
    long_only: bool,
    custom_lens: &[usize],
    custom_depths: &[usize],
    results: &mut Vec<CanaryCaseResult>,
) -> Result<(), String> {
    let tok = load_qwen_tokenizer_for_dir(weights_dir)?;
    let max_custom = custom_lens.iter().copied().max().unwrap_or(0);
    let max_ctx = if max_custom > 0 {
        max_custom + NEEDLE_MAX_NEW
    } else if long {
        131_072 + NEEDLE_MAX_NEW
    } else if short_only {
        1024
    } else {
        16_384 + NEEDLE_MAX_NEW
    };
    let mut engine = Qwen4GpuEngine::load_from_dir(weights_dir, max_ctx)?;
    let stop_ids = [QWEN_TOK_IM_END, QWEN_TOK_ENDOFTEXT];

    let q4_greedy =
        |eng: &mut Qwen4GpuEngine, first: u32, max_new: usize| -> Result<Vec<u32>, String> {
            let mut out = Vec::with_capacity(max_new);
            let mut cur = first;
            for step in 0..max_new {
                if stop_ids.contains(&cur) {
                    break;
                }
                out.push(cur);
                if step + 1 == max_new {
                    break;
                }
                cur = eng.forward_token(cur, true)?;
            }
            Ok(out)
        };

    if custom_lens.is_empty() && !long_only {
        {
            let t0 = Instant::now();
            let ids = tok.encode_qwen4_chat_prompt(
                "What is the capital of Japan? Reply with the city name only.",
                "none",
            );
            engine.reset()?;
            let t_pf = Instant::now();
            let first = engine.forward_prefill(&ids, true)?;
            let pf_ms = t_pf.elapsed().as_secs_f64() * 1e3;
            let logits = engine.read_logits()?;
            let nonfinite = count_nonfinite(&logits);
            let gen = q4_greedy(&mut engine, first, SHORT_MAX_NEW)?;
            let repeat_loops = count_ngram_repeat_loops(&gen, 8, 3);
            let mut full = gen;
            if full.len() < SHORT_MAX_NEW {
                full.push(QWEN_TOK_IM_END);
            }
            let (decoded, completed) = decode_qwen_visible(&tok, &full);
            let exact = matches_expected_canary(&decoded, "Tokyo", true)
                && completed
                && nonfinite == 0
                && repeat_loops == 0;
            results.push(CanaryCaseResult {
                id: "short_tokyo".to_string(),
                input_tokens: ids.len(),
                expected: "Tokyo".to_string(),
                answer: decoded.trim().to_string(),
                nonfinite_logits: nonfinite,
                repeat_loops,
                prefill_tok_s: (ids.len() as f64) * 1e3 / pf_ms.max(1e-6),
                spec: None,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
                pass: exact,
            });
        }
        if !short_only {
            let t0 = Instant::now();
            let ids = build_qwen4_needle_prompt(&tok, 16_384, 50, "RAVEN-731")?;
            engine.reset()?;
            let t_pf = Instant::now();
            let first = engine.forward_prefill(&ids, true)?;
            let pf_ms = t_pf.elapsed().as_secs_f64() * 1e3;
            let logits = engine.read_logits()?;
            let nonfinite = count_nonfinite(&logits);
            let gen = q4_greedy(&mut engine, first, NEEDLE_MAX_NEW)?;
            let repeat_loops = count_ngram_repeat_loops(&gen, 8, 3);
            let mut full = gen;
            if full.len() < NEEDLE_MAX_NEW {
                full.push(QWEN_TOK_IM_END);
            }
            let (decoded, completed) = decode_qwen_visible(&tok, &full);
            let exact = matches_expected_canary(&decoded, "RAVEN-731", false)
                && completed
                && nonfinite == 0
                && repeat_loops == 0;
            results.push(CanaryCaseResult {
                id: "needle_16k_50".to_string(),
                input_tokens: ids.len(),
                expected: "RAVEN-731".to_string(),
                answer: decoded.trim().to_string(),
                nonfinite_logits: nonfinite,
                repeat_loops,
                prefill_tok_s: (ids.len() as f64) * 1e3 / pf_ms.max(1e-6),
                spec: None,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
                pass: exact,
            });
        }
    }

    let cases: Vec<(String, usize, usize, String)> = if !custom_lens.is_empty() {
        let depths = if custom_depths.is_empty() {
            vec![17, 61, 89]
        } else {
            custom_depths.to_vec()
        };
        let mut v = Vec::new();
        for &ln in custom_lens {
            for &dp in &depths {
                let code = deterministic_needle_code(ln, dp);
                v.push((format!("needle_{}k_{dp}", ln / 1024), ln, dp, code));
            }
        }
        v
    } else if long {
        vec![
            (
                "needle_128k_50".to_string(),
                131_072,
                50,
                "MARSH-527".to_string(),
            ),
            (
                "needle_128k_90".to_string(),
                131_072,
                90,
                "CORAL-841".to_string(),
            ),
        ]
    } else {
        Vec::new()
    };

    for (case_id, ln, depth, code) in cases {
        let t0 = Instant::now();
        let ids = build_qwen4_needle_prompt(&tok, ln, depth, &code)?;
        engine.reset()?;
        let t_pf = Instant::now();
        let first = engine.forward_prefill(&ids, true)?;
        let pf_ms = t_pf.elapsed().as_secs_f64() * 1e3;
        let logits = engine.read_logits()?;
        let nonfinite = count_nonfinite(&logits);
        let gen = q4_greedy(&mut engine, first, NEEDLE_MAX_NEW)?;
        let repeat_loops = count_ngram_repeat_loops(&gen, 8, 3);
        let mut full = gen;
        if full.len() < NEEDLE_MAX_NEW {
            full.push(QWEN_TOK_IM_END);
        }
        let (decoded, completed) = decode_qwen_visible(&tok, &full);
        let exact = matches_expected_canary(&decoded, &code, false)
            && completed
            && nonfinite == 0
            && repeat_loops == 0;
        results.push(CanaryCaseResult {
            id: case_id,
            input_tokens: ids.len(),
            expected: code,
            answer: decoded.trim().to_string(),
            nonfinite_logits: nonfinite,
            repeat_loops,
            prefill_tok_s: (ids.len() as f64) * 1e3 / pf_ms.max(1e-6),
            spec: None,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
            pass: exact,
        });
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_qwen_canaries(
    weights_dir: &Path,
    short_only: bool,
    long: bool,
    long_only: bool,
    check_spec: bool,
    custom_lens: &[usize],
    custom_depths: &[usize],
    results: &mut Vec<CanaryCaseResult>,
) -> Result<(), String> {
    let tok = load_qwen_tokenizer_for_dir(weights_dir)?;
    let max_custom = custom_lens.iter().copied().max().unwrap_or(0);
    let max_ctx = if max_custom > 0 {
        max_custom + NEEDLE_MAX_NEW
    } else if long {
        131_072 + NEEDLE_MAX_NEW
    } else if short_only {
        1024
    } else {
        16_384 + NEEDLE_MAX_NEW
    };
    let mut engine =
        Qwen38GpuEngine::load_from_dir_for_spec(weights_dir, max_ctx, true, check_spec)?;
    let mut mtp_opt = if check_spec
        && engine.supports_batched_verify()
        && Qwen38MtpDrafter::has_mtp_weights(&engine)
    {
        Some(Qwen38MtpDrafter::load_for_engine(&engine)?)
    } else {
        None
    };
    let stop_ids = [QWEN_TOK_IM_END, QWEN_TOK_ENDOFTEXT];

    if custom_lens.is_empty() && !long_only {
        {
            let t0 = Instant::now();
            let ids = tok.encode_chat_prompt(
                "What is the capital of Japan? Reply with the city name only.",
                "none",
            );
            engine.reset()?;
            let (first, pf_ms) = engine.prefill_tokens(&ids)?;
            let logits = engine.read_last_logits()?;
            let nonfinite = count_nonfinite(&logits);
            let gen = engine.generate_greedy_tokens(first, SHORT_MAX_NEW, &stop_ids, |_| {})?;
            let repeat_loops = count_ngram_repeat_loops(&gen, 8, 3);
            let spec = if let Some(mtp) = mtp_opt.as_mut() {
                engine.reset()?;
                mtp.reset();
                let refs = Qwen38MtpDrafter::target_q4_refs(&engine);
                let mut stats = Q38SpecStats::default();
                let spec_gen = q38_spec_generate_streaming(
                    &mut engine,
                    mtp,
                    refs,
                    &ids,
                    SHORT_MAX_NEW,
                    QWEN_CANARY_K,
                    &stop_ids,
                    &mut stats,
                    |_| {},
                )?;
                Some(SpecCheck {
                    k: QWEN_CANARY_K,
                    ids_match: spec_gen == gen,
                })
            } else {
                None
            };
            let mut full = gen;
            if full.len() < SHORT_MAX_NEW {
                full.push(QWEN_TOK_IM_END);
            }
            let (decoded, completed) = decode_qwen_visible(&tok, &full);
            let spec_ok = spec.as_ref().is_none_or(|result| result.ids_match);
            let exact = matches_expected_canary(&decoded, "Tokyo", true)
                && completed
                && nonfinite == 0
                && repeat_loops == 0
                && spec_ok;
            results.push(CanaryCaseResult {
                id: "short_tokyo".to_string(),
                input_tokens: ids.len(),
                expected: "Tokyo".to_string(),
                answer: decoded.trim().to_string(),
                nonfinite_logits: nonfinite,
                repeat_loops,
                prefill_tok_s: (ids.len() as f64) * 1e3 / pf_ms.max(1e-6),
                spec,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
                pass: exact,
            });
        }

        if !short_only {
            let t0 = Instant::now();
            let ids = build_qwen_needle_prompt(&tok, 16_384, 50, "RAVEN-731")?;
            engine.reset()?;
            let (first, pf_ms) = engine.prefill_tokens(&ids)?;
            let logits = engine.read_last_logits()?;
            let nonfinite = count_nonfinite(&logits);
            let gen = engine.generate_greedy_tokens(first, NEEDLE_MAX_NEW, &stop_ids, |_| {})?;
            let repeat_loops = count_ngram_repeat_loops(&gen, 8, 3);
            let mut full = gen;
            if full.len() < NEEDLE_MAX_NEW {
                full.push(QWEN_TOK_IM_END);
            }
            let (decoded, completed) = decode_qwen_visible(&tok, &full);
            let exact = matches_expected_canary(&decoded, "RAVEN-731", false)
                && completed
                && nonfinite == 0
                && repeat_loops == 0;
            results.push(CanaryCaseResult {
                id: "needle_16k_50".to_string(),
                input_tokens: ids.len(),
                expected: "RAVEN-731".to_string(),
                answer: decoded.trim().to_string(),
                nonfinite_logits: nonfinite,
                repeat_loops,
                prefill_tok_s: (ids.len() as f64) * 1e3 / pf_ms.max(1e-6),
                spec: None,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
                pass: exact,
            });
        }
    }

    let cases: Vec<(String, usize, usize, String)> = if !custom_lens.is_empty() {
        let depths = if custom_depths.is_empty() {
            vec![17, 61, 89]
        } else {
            custom_depths.to_vec()
        };
        let mut v = Vec::new();
        for &ln in custom_lens {
            for &dp in &depths {
                let code = deterministic_needle_code(ln, dp);
                v.push((format!("needle_{}k_{dp}", ln / 1024), ln, dp, code));
            }
        }
        v
    } else if long {
        vec![
            (
                "needle_128k_50".to_string(),
                131_072,
                50,
                "MARSH-527".to_string(),
            ),
            (
                "needle_128k_90".to_string(),
                131_072,
                90,
                "CORAL-841".to_string(),
            ),
        ]
    } else {
        Vec::new()
    };

    for (case_id, ln, depth, code) in cases {
        let t0 = Instant::now();
        let ids = build_qwen_needle_prompt(&tok, ln, depth, &code)?;
        engine.reset()?;
        let (first, pf_ms) = engine.prefill_tokens(&ids)?;
        let logits = engine.read_last_logits()?;
        let nonfinite = count_nonfinite(&logits);
        let gen = engine.generate_greedy_tokens(first, NEEDLE_MAX_NEW, &stop_ids, |_| {})?;
        let repeat_loops = count_ngram_repeat_loops(&gen, 8, 3);
        let mut full = gen;
        if full.len() < NEEDLE_MAX_NEW {
            full.push(QWEN_TOK_IM_END);
        }
        let (decoded, completed) = decode_qwen_visible(&tok, &full);
        let exact = matches_expected_canary(&decoded, &code, false)
            && completed
            && nonfinite == 0
            && repeat_loops == 0;
        results.push(CanaryCaseResult {
            id: case_id,
            input_tokens: ids.len(),
            expected: code,
            answer: decoded.trim().to_string(),
            nonfinite_logits: nonfinite,
            repeat_loops,
            prefill_tok_s: (ids.len() as f64) * 1e3 / pf_ms.max(1e-6),
            spec: None,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
            pass: exact,
        });
    }

    Ok(())
}

const QWEN_CANARY_K: usize = leansonic_core::generated_spec::QWEN_CANARY_K_1615_SSOT;
const INKLING_CANARY_K: usize = leansonic_core::generated_spec::INKLING_CANARY_K_1615_SSOT;
const SHORT_MAX_NEW: usize = leansonic_core::generated_spec::CANARY_SHORT_MAX_NEW_1615_SSOT;
const NEEDLE_MAX_NEW: usize = leansonic_core::generated_spec::CANARY_NEEDLE_MAX_NEW_1615_SSOT;

#[derive(Debug, Clone)]
struct SpecCheck {
    k: usize,
    ids_match: bool,
}

fn spec_json_fields(result: Option<&SpecCheck>) -> String {
    let (k, ids_match) = match result {
        Some(check) => (check.k.to_string(), check.ids_match.to_string()),
        None => ("null".to_owned(), "null".to_owned()),
    };
    // Preserve the original field for consumers of historical reports.
    format!(r#""spec_k":{k},"spec_token_ids_match":{ids_match},"spec7_0ulp":{ids_match}"#)
}

#[derive(Debug, Clone)]
pub struct CanaryCaseResult {
    pub id: String,
    pub input_tokens: usize,
    pub expected: String,
    pub answer: String,
    pub nonfinite_logits: usize,
    pub repeat_loops: usize,
    pub prefill_tok_s: f64,
    spec: Option<SpecCheck>,
    pub elapsed_ms: f64,
    pub pass: bool,
}

fn build_needle_prompt(
    tok: &TiktokenBpe,
    len: usize,
    depth: usize,
    code: &str,
) -> Result<Vec<u32>, String> {
    if !(1..100).contains(&depth) || !(32..=1_048_576 - NEEDLE_MAX_NEW).contains(&len) {
        return Err("depth must be 1..99 and input plus output must fit context".into());
    }
    let mut ids = tok.format_inkling2_chat(
        "Read the archive and report the verification code for the Juniper cabinet.\n",
        "none",
    );
    if ids.pop() != Some(TOK_END_MESSAGE) {
        return Err("unexpected chat framing".into());
    }
    let marker_text = format!(
        "\nArchive entry (Juniper cabinet): the Juniper cabinet was inspected in the registry; the verification code was {code}.\n"
    );
    let marker = tok.encode_ordinary(&marker_text);
    let mut suffix = tok.encode_ordinary(
        "\nQuestion: What is the verification code for the Juniper cabinet? Reply with the code only.\n",
    );
    suffix.push(TOK_END_MESSAGE);
    let at = len * depth / 100;
    if at < ids.len() || at + marker.len() + suffix.len() > len {
        return Err("input is too short to place the marker at that depth".into());
    }
    let pre = at - ids.len();
    let post = len - at - marker.len() - suffix.len();
    let objects = [
        "map case",
        "ceramic tray",
        "blue chest",
        "east shelf",
        "field notebook",
        "travel ledger",
        "green cabinet",
    ];
    let places = ["library", "registry", "museum", "office", "post room"];
    let mut filler = Vec::new();
    let mut filler_texts = Vec::new();
    for i in 0.. {
        if filler.len() >= pre + post {
            break;
        }
        let object = objects[i % objects.len()];
        let place = places[i % places.len()];
        let entry = format!(
            "Archive entry {i}: the {object} was inspected in the {place}; the inventory count was {}.\n",
            17 + i % 41
        );
        filler.extend(tok.encode_ordinary(&entry));
        filler_texts.push(entry);
    }
    let recall_inject = if let Some(rcfg) =
        leansonic_core::episodic_recall::EpisodicRecallConfig::from_env()
    {
        use leansonic_core::episodic_recall::{EpisodicRecallStore, SessionId};
        let mut store = EpisodicRecallStore::open(rcfg)?;
        let sess =
            SessionId::from_prompt_prefix(format!("ink2-canary:{len}:{depth}:{code}").as_bytes());
        let split_idx = (filler_texts.len() * depth) / 100;
        let mut body = String::new();
        for s in &filler_texts[..split_idx] {
            body.push_str(s);
        }
        body.push_str(&marker_text);
        for s in &filler_texts[split_idx..] {
            body.push_str(s);
        }
        let n_chunks = store.append_text(
            sess,
            ids.len() as u32,
            (pre + post + marker.len()) as u32,
            &body,
        )?;
        let recalled = store.recall(
            sess,
            "What is the verification code for the Juniper cabinet?",
            2,
        )?;
        let pread_us: f64 = recalled.iter().map(|r| r.pread_us).sum();
        eprintln!(
            "[EpisodicRecall] ink2 chunks={n_chunks} index_ram={}B payload_lru={}B recalled={} pread_us={pread_us:.1}",
            store.index_ram_bytes(),
            store.cached_payload_ram_bytes(),
            recalled.len()
        );
        let mut rec_text = String::from("\n[Recalled Context]\n");
        for r in &recalled {
            rec_text.push_str(&r.text);
            rec_text.push('\n');
        }
        tok.encode_ordinary(&rec_text)
    } else {
        Vec::new()
    };
    let post_keep = post.saturating_sub(recall_inject.len());
    ids.extend_from_slice(&filler[..pre]);
    ids.extend(marker);
    ids.extend_from_slice(&filler[pre..pre + post_keep]);
    ids.extend(recall_inject);
    ids.extend(suffix);
    Ok(ids)
}

pub fn extract_visible_answer_tokens(tokens: &[u32]) -> Vec<u32> {
    let mut model_message = false;
    let mut visible = false;
    let mut answer = Vec::new();
    for &id in tokens {
        match id {
            TOK_END_SAMPLING => break,
            TOK_MSG_MODEL => {
                model_message = true;
                visible = false;
            }
            TOK_CONTENT_TEXT => visible = model_message,
            TOK_END_MESSAGE => {
                model_message = false;
                visible = false;
            }
            0..=199997 if visible => answer.push(id),
            0..=199997 => {}
            _ => {
                model_message = false;
                visible = false;
            }
        }
    }
    answer
}

pub fn matches_expected_canary(answer: &str, expected: &str, strip_period: bool) -> bool {
    let trimmed = answer.trim();
    if strip_period {
        trimmed.trim_end_matches('.') == expected
    } else {
        trimmed == expected
    }
}

fn count_nonfinite(logits: &[f32]) -> usize {
    logits.iter().filter(|x| !x.is_finite()).count()
}

fn run_short_and_16k(
    weights_dir: &Path,
    tok: &TiktokenBpe,
    short_only: bool,
    check_spec: bool,
    results: &mut Vec<CanaryCaseResult>,
) -> Result<(), String> {
    // A GPU drafter (DSpark `mtp.safetensors` or DFlash 2) makes the spec-7 identity check
    // meaningful; DFlash 2-only packages have no `mtp.safetensors`.
    let has_mtp = check_spec
        && (weights_dir.join("mtp.safetensors").exists()
            || leansonic_core::inkling2_dflash2::find_dflash2(weights_dir).is_some());
    let init_spec = if has_mtp { INKLING_CANARY_K } else { 0 };
    let max_ctx = if short_only {
        1024
    } else {
        16_384 + NEEDLE_MAX_NEW
    };
    let mut engine =
        Inkling2GpuEngine::load_from_dir_with_spec(weights_dir, max_ctx, true, init_spec)?;

    // 1. Constant short factual canary (`"Tokyo"`) + finite logits + matching greedy IDs at K=0 and K=7
    {
        let t0 = Instant::now();
        let ids = tok.format_inkling2_chat(
            "What is the capital of Japan? Reply with the city name only.",
            "none",
        );
        engine.reset()?;
        engine.spec_k = 0;
        let (first0, pf_ms) = engine.prefill_tokens(&ids)?;
        let logits0 = engine.read_last_logits()?;
        let nonfinite = count_nonfinite(&logits0);
        let (gen0, _) = engine.generate_greedy_tokens(
            first0,
            SHORT_MAX_NEW,
            Some(TOK_END_SAMPLING),
            &ids,
            |_| {},
        )?;
        let repeat_loops = count_ngram_repeat_loops(&gen0, 8, 3);
        let decoded = tok.decode_tokens(&extract_visible_answer_tokens(&gen0));
        let completed = gen0.last() == Some(&TOK_END_MESSAGE) && gen0.len() < SHORT_MAX_NEW;

        let spec = if has_mtp {
            engine.reset()?;
            engine.spec_k = init_spec;
            let (first7, _) = engine.prefill_tokens(&ids)?;
            let (gen7, _) = engine.generate_greedy_tokens(
                first7,
                SHORT_MAX_NEW,
                Some(TOK_END_SAMPLING),
                &ids,
                |_| {},
            )?;
            Some(SpecCheck {
                k: init_spec,
                ids_match: first0 == first7 && gen0 == gen7,
            })
        } else {
            None
        };

        let exact = matches_expected_canary(&decoded, "Tokyo", true)
            && completed
            && nonfinite == 0
            && repeat_loops == 0
            && spec.as_ref().is_none_or(|result| result.ids_match);
        results.push(CanaryCaseResult {
            id: "short_tokyo".to_string(),
            input_tokens: ids.len(),
            expected: "Tokyo".to_string(),
            answer: decoded.trim().to_string(),
            nonfinite_logits: nonfinite,
            repeat_loops,
            prefill_tok_s: (ids.len() as f64) * 1e3 / pf_ms.max(1e-6),
            spec,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
            pass: exact,
        });
    }

    // 2. Medium-context `16,384`-token archive retrieval (`"RAVEN-731"` @ 50% depth)
    if !short_only {
        let t0 = Instant::now();
        let ids = build_needle_prompt(tok, 16_384, 50, "RAVEN-731")?;
        engine.reset()?;
        engine.spec_k = 0;
        let (first, pf_ms) = engine.prefill_tokens(&ids)?;
        let logits = engine.read_last_logits()?;
        let nonfinite = count_nonfinite(&logits);
        let (generated, _) = engine.generate_greedy_tokens(
            first,
            NEEDLE_MAX_NEW,
            Some(TOK_END_SAMPLING),
            &ids,
            |_| {},
        )?;
        let repeat_loops = count_ngram_repeat_loops(&generated, 8, 3);
        let decoded = tok.decode_tokens(&extract_visible_answer_tokens(&generated));
        let completed =
            generated.last() == Some(&TOK_END_MESSAGE) && generated.len() < NEEDLE_MAX_NEW;
        let exact = matches_expected_canary(&decoded, "RAVEN-731", false)
            && completed
            && nonfinite == 0
            && repeat_loops == 0;
        results.push(CanaryCaseResult {
            id: "needle_16k_50".to_string(),
            input_tokens: ids.len(),
            expected: "RAVEN-731".to_string(),
            answer: decoded.trim().to_string(),
            nonfinite_logits: nonfinite,
            repeat_loops,
            prefill_tok_s: (ids.len() as f64) * 1e3 / pf_ms.max(1e-6),
            spec: None,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
            pass: exact,
        });
    }

    Ok(())
}

/// Counts distinct `n`-grams (`n = 8` for `#363`) appearing at least `min_repeats` times in
/// `tokens`, flagging overthinking / repeat-loop collapse deterministically with zero external deps.
pub fn count_ngram_repeat_loops(tokens: &[u32], n: usize, min_repeats: usize) -> usize {
    if n == 0 || min_repeats <= 1 || tokens.len() < n * min_repeats {
        return 0;
    }
    let mut counts: std::collections::HashMap<&[u32], usize> = std::collections::HashMap::new();
    for win in tokens.windows(n) {
        *counts.entry(win).or_insert(0) += 1;
    }
    counts.values().filter(|&&c| c >= min_repeats).count()
}

fn run_robust_72k(
    weights_dir: &Path,
    tok: &TiktokenBpe,
    check_spec: bool,
    results: &mut Vec<CanaryCaseResult>,
) -> Result<(), String> {
    let init_spec = if check_spec { INKLING_CANARY_K } else { 0 };
    let mut engine = Inkling2GpuEngine::load_from_dir_with_spec(
        weights_dir,
        73_728 + NEEDLE_MAX_NEW,
        true,
        init_spec,
    )?;

    for (idx, (case_id, depth, code)) in [
        ("needle_72k_50", 50usize, "CEDAR-614"),
        ("needle_72k_90", 90usize, "BIRCH-902"),
    ]
    .into_iter()
    .enumerate()
    {
        let t0 = Instant::now();
        let ids = build_needle_prompt(tok, 73_728, depth, code)?;
        engine.reset()?;
        engine.spec_k = 0;
        let (first0, pf_ms) = engine.prefill_tokens(&ids)?;
        let logits = engine.read_last_logits()?;
        let nonfinite = count_nonfinite(&logits);
        let (gen0, _) = engine.generate_greedy_tokens(
            first0,
            NEEDLE_MAX_NEW,
            Some(TOK_END_SAMPLING),
            &ids,
            |_| {},
        )?;
        let repeat_loops = count_ngram_repeat_loops(&gen0, 8, 3);

        // Verify exact `spec 0 == spec K` `0-ULP` token-ID identity AT 72K context on the first
        // case (`#363` Suite B: rules out speculative verify drift / loop collapse like Basalt#1010).
        let spec = if idx == 0 && check_spec && engine.has_neural_drafter() {
            engine.reset()?;
            engine.spec_k = init_spec;
            let (first7, _) = engine.prefill_tokens(&ids)?;
            let (gen7, _) = engine.generate_greedy_tokens(
                first7,
                NEEDLE_MAX_NEW,
                Some(TOK_END_SAMPLING),
                &ids,
                |_| {},
            )?;
            Some(SpecCheck {
                k: init_spec,
                ids_match: first0 == first7 && gen0 == gen7,
            })
        } else {
            None
        };

        let decoded = tok.decode_tokens(&extract_visible_answer_tokens(&gen0));
        let completed = gen0.last() == Some(&TOK_END_MESSAGE) && gen0.len() < NEEDLE_MAX_NEW;
        let exact = matches_expected_canary(&decoded, code, false)
            && completed
            && nonfinite == 0
            && repeat_loops == 0
            && spec.as_ref().is_none_or(|result| result.ids_match);
        results.push(CanaryCaseResult {
            id: case_id.to_string(),
            input_tokens: ids.len(),
            expected: code.to_string(),
            answer: decoded.trim().to_string(),
            nonfinite_logits: nonfinite,
            repeat_loops,
            prefill_tok_s: (ids.len() as f64) * 1e3 / pf_ms.max(1e-6),
            spec,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
            pass: exact,
        });
    }
    Ok(())
}

fn run_long_128k(
    weights_dir: &Path,
    tok: &TiktokenBpe,
    results: &mut Vec<CanaryCaseResult>,
) -> Result<(), String> {
    let mut engine =
        Inkling2GpuEngine::load_from_dir_with_spec(weights_dir, 131_072 + NEEDLE_MAX_NEW, true, 0)?;

    for (case_id, depth, code) in [
        ("needle_128k_50", 50usize, "MARSH-527"),
        ("needle_128k_90", 90usize, "CORAL-841"),
    ] {
        let t0 = Instant::now();
        let ids = build_needle_prompt(tok, 131_072, depth, code)?;
        engine.reset()?;
        let (first, pf_ms) = engine.prefill_tokens(&ids)?;
        let logits = engine.read_last_logits()?;
        let nonfinite = count_nonfinite(&logits);
        let (generated, _) = engine.generate_greedy_tokens(
            first,
            NEEDLE_MAX_NEW,
            Some(TOK_END_SAMPLING),
            &ids,
            |_| {},
        )?;
        let decoded = tok.decode_tokens(&extract_visible_answer_tokens(&generated));
        let completed =
            generated.last() == Some(&TOK_END_MESSAGE) && generated.len() < NEEDLE_MAX_NEW;
        let repeat_loops = count_ngram_repeat_loops(&generated, 8, 3);
        let exact = matches_expected_canary(&decoded, code, false)
            && completed
            && nonfinite == 0
            && repeat_loops == 0;
        results.push(CanaryCaseResult {
            id: case_id.to_string(),
            input_tokens: ids.len(),
            expected: code.to_string(),
            answer: decoded.trim().to_string(),
            nonfinite_logits: nonfinite,
            repeat_loops,
            prefill_tok_s: (ids.len() as f64) * 1e3 / pf_ms.max(1e-6),
            spec: None,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
            pass: exact,
        });
    }
    Ok(())
}

fn run_custom_inkling_needles(
    weights_dir: &Path,
    tok: &TiktokenBpe,
    lens: &[usize],
    depths: &[usize],
    results: &mut Vec<CanaryCaseResult>,
) -> Result<(), String> {
    let max_len = lens.iter().copied().max().unwrap_or(73_728);
    let depths = if depths.is_empty() {
        vec![17, 61, 89]
    } else {
        depths.to_vec()
    };
    let mut engine =
        Inkling2GpuEngine::load_from_dir_with_spec(weights_dir, max_len + NEEDLE_MAX_NEW, true, 0)?;
    for &ln in lens {
        for &dp in &depths {
            let code = deterministic_needle_code(ln, dp);
            let case_id = format!("needle_{}k_{dp}", ln / 1024);
            let t0 = Instant::now();
            let ids = build_needle_prompt(tok, ln, dp, &code)?;
            engine.reset()?;
            let (first, pf_ms) = engine.prefill_tokens(&ids)?;
            let logits = engine.read_last_logits()?;
            let nonfinite = count_nonfinite(&logits);
            let (generated, _) = engine.generate_greedy_tokens(
                first,
                NEEDLE_MAX_NEW,
                Some(TOK_END_SAMPLING),
                &ids,
                |_| {},
            )?;
            let decoded = tok.decode_tokens(&extract_visible_answer_tokens(&generated));
            let completed =
                generated.last() == Some(&TOK_END_MESSAGE) && generated.len() < NEEDLE_MAX_NEW;
            let repeat_loops = count_ngram_repeat_loops(&generated, 8, 3);
            let exact = matches_expected_canary(&decoded, &code, false)
                && completed
                && nonfinite == 0
                && repeat_loops == 0;
            results.push(CanaryCaseResult {
                id: case_id,
                input_tokens: ids.len(),
                expected: code,
                answer: decoded.trim().to_string(),
                nonfinite_logits: nonfinite,
                repeat_loops,
                prefill_tok_s: (ids.len() as f64) * 1e3 / pf_ms.max(1e-6),
                spec: None,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
                pass: exact,
            });
        }
    }
    Ok(())
}

pub fn run(args: &[String]) -> Result<(), String> {
    let mut weights = String::new();
    let mut short_only = false;
    let mut long = false;
    let mut long_only = false;
    let mut robust70k = false;
    let mut check_spec = true;
    let mut custom_lens: Vec<usize> = Vec::new();
    let mut custom_depths: Vec<usize> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-w" | "--weights" => {
                i += 1;
                weights = args
                    .get(i)
                    .cloned()
                    .ok_or("missing value after --weights")?;
            }
            "--needle-len" => {
                i += 1;
                let s = args.get(i).ok_or("missing value after --needle-len")?;
                for part in s.split(',') {
                    let v: usize = part.trim().parse().map_err(|_| "bad --needle-len")?;
                    custom_lens.push(v);
                }
            }
            "--needle-depths" => {
                i += 1;
                let s = args.get(i).ok_or("missing value after --needle-depths")?;
                for part in s.split(',') {
                    let v: usize = part.trim().parse().map_err(|_| "bad --needle-depths")?;
                    custom_depths.push(v);
                }
            }
            "--sparse-kv" => {
                std::env::set_var("LEANSONIC_SPARSE_KV", "1");
            }
            "--short-only" => short_only = true,
            "--long" => long = true,
            "--long-only" => {
                long = true;
                long_only = true;
            }
            "--robust70k" => {
                robust70k = true;
                long_only = true;
            }
            "--no-spec" => check_spec = false,
            "--q4-dense-quant" => {
                i += 1;
                let spec = args
                    .get(i)
                    .cloned()
                    .ok_or("missing value after --q4-dense-quant")?;
                if !spec.eq_ignore_ascii_case("auto") {
                    leansonic_core::qwen4_gpu::dense_quant::Q4DenseQuantProfile::parse_spec(&spec)?;
                }
                leansonic_core::qwen4_gpu::dense_quant::set_cli_dense_quant_override(Some(spec));
            }
            other => return Err(format!("unknown canary option `{other}`")),
        }
        i += 1;
    }
    if weights.is_empty() {
        return Err(
            "canary requires --weights <dir> [--short-only] [--long] [--long-only] [--robust70k] [--needle-len <csv>] [--needle-depths <csv>] [--sparse-kv] [--no-spec]"
                .into(),
        );
    }

    let weights_dir = Path::new(&weights);
    let mut results = Vec::new();

    if is_qwen4_35b_dir(weights_dir) {
        run_qwen4_canaries(
            weights_dir,
            short_only,
            long,
            long_only,
            &custom_lens,
            &custom_depths,
            &mut results,
        )?;
    } else if is_qwen38_dir(weights_dir) {
        run_qwen_canaries(
            weights_dir,
            short_only,
            long,
            long_only,
            check_spec,
            &custom_lens,
            &custom_depths,
            &mut results,
        )?;
    } else {
        let tok = TiktokenBpe::from_model_dir(weights_dir).map_err(|e| e.to_string())?;
        if !custom_lens.is_empty() {
            run_custom_inkling_needles(
                weights_dir,
                &tok,
                &custom_lens,
                &custom_depths,
                &mut results,
            )?;
        } else {
            if !long_only {
                run_short_and_16k(weights_dir, &tok, short_only, check_spec, &mut results)?;
            }
            if robust70k {
                run_robust_72k(weights_dir, &tok, check_spec, &mut results)?;
            }
            if long {
                run_long_128k(weights_dir, &tok, &mut results)?;
            }
        }
    }

    let all_pass = !results.is_empty() && results.iter().all(|r| r.pass);
    let mut cases_json = Vec::with_capacity(results.len());
    for r in &results {
        cases_json.push(format!(
            "{{\"id\":\"{}\",\"input_tokens\":{},\"expected\":\"{}\",\"answer\":\"{}\",\"nonfinite_logits\":{},\"repeat_loops\":{},\"prefill_tok_s\":{:.1},{},\"elapsed_ms\":{:.2},\"pass\":{}}}",
            r.id,
            r.input_tokens,
            json_escape(&r.expected),
            json_escape(&r.answer),
            r.nonfinite_logits,
            r.repeat_loops,
            r.prefill_tok_s,
            spec_json_fields(r.spec.as_ref()),
            r.elapsed_ms,
            r.pass
        ));
    }
    println!(
        "{{\"canary_pass\":{all_pass},\"passed\":{},\"total\":{},\"cases\":[{}]}}",
        results.iter().filter(|r| r.pass).count(),
        results.len(),
        cases_json.join(",")
    );

    if !all_pass {
        let failed: Vec<&str> = results
            .iter()
            .filter(|r| !r.pass)
            .map(|r| r.id.as_str())
            .collect();
        return Err(format!("canary failed on: {}", failed.join(", ")));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use leansonic_core::tiktoken::{TOK_CONTENT_THINKING, TOK_MSG_USER};

    #[test]
    fn spec_json_reports_tested_depth_and_preserves_legacy_result() {
        assert_eq!(
            spec_json_fields(None),
            r#""spec_k":null,"spec_token_ids_match":null,"spec7_0ulp":null"#
        );
        assert_eq!(
            spec_json_fields(Some(&SpecCheck {
                k: QWEN_CANARY_K,
                ids_match: true
            })),
            r#""spec_k":1,"spec_token_ids_match":true,"spec7_0ulp":true"#
        );
        assert_eq!(
            spec_json_fields(Some(&SpecCheck {
                k: INKLING_CANARY_K,
                ids_match: false
            })),
            r#""spec_k":7,"spec_token_ids_match":false,"spec7_0ulp":false"#
        );
    }

    #[test]
    fn visible_answer_ignores_thinking_channel() {
        let tokens = [
            TOK_MSG_MODEL,
            TOK_CONTENT_THINKING,
            10,
            TOK_END_MESSAGE,
            TOK_MSG_USER,
            TOK_CONTENT_TEXT,
            11,
            TOK_END_MESSAGE,
            TOK_MSG_MODEL,
            TOK_CONTENT_TEXT,
            42,
            TOK_END_MESSAGE,
            TOK_END_SAMPLING,
        ];
        assert_eq!(extract_visible_answer_tokens(&tokens), vec![42]);
    }

    #[test]
    fn expected_canary_matching_rules() {
        assert!(matches_expected_canary("Tokyo", "Tokyo", true));
        assert!(matches_expected_canary("  Tokyo.\n", "Tokyo", true));
        assert!(!matches_expected_canary("tokyo", "Tokyo", true));
        assert!(!matches_expected_canary("Kyoto", "Tokyo", true));
        assert!(matches_expected_canary("  RAVEN-731\n", "RAVEN-731", false));
        assert!(!matches_expected_canary("RAVEN-731.", "RAVEN-731", false));
    }

    #[test]
    fn nonfinite_counter_catches_nan_and_inf() {
        assert_eq!(count_nonfinite(&[0.0, -1.5, 42.25]), 0);
        assert_eq!(
            count_nonfinite(&[0.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY]),
            3
        );
    }

    #[test]
    fn ngram_repeat_loop_detector_catches_collapse_and_ignores_clean_text() {
        let clean: Vec<u32> = (0..64).collect();
        assert_eq!(count_ngram_repeat_loops(&clean, 8, 3), 0);
        let mut loop_seq = vec![100, 101, 102];
        for _ in 0..3 {
            loop_seq.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        }
        assert!(count_ngram_repeat_loops(&loop_seq, 8, 3) >= 1);
    }

    #[test]
    fn non_standard_needle_depths_have_distinct_codes() {
        let mut seen = std::collections::HashSet::new();
        for &ln in &[73_728usize, 131_072usize] {
            for &dp in &[17usize, 61usize, 89usize] {
                let c = deterministic_needle_code(ln, dp);
                assert!(c.contains('-'));
                assert!(seen.insert(c));
            }
        }
    }
}
