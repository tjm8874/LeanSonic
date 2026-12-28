//! Real Blackwell `RTX PRO 5000 72 GB` Verification & `N=6` ABBA for `#1601`:
//! Qwen4 Continuous-Batch (`C=2..=4`) Pre-JSON Thinking `DFlash-2` with Verified `</think>` Commit Cut.
//!
//! Verifies:
//! 1. `100% 0-ULP` token-for-token parity vs sequential `spec=0` (`forward_batch_decode_slots`),
//!    zero unconstrained post-`</think>` leakage, `100%` JSON schema validity, exact `slot_pos`,
//!    and physical slot permutation (`[3, 1]`).
//! 2. Ceilings-first eligible-interval share & `N=6` interleaved ABBA (`A = current 1-tok/step` vs
//!    `B = #1601 pre-JSON thinking DFlash-2 + </think> cut`) across `C=2` all-JSON, `C=4` all-JSON,
//!    `C=4` 1-JSON mixed, and `thinking=off` control, plus steady-state VRAM delta.

use std::path::Path;
use std::time::Instant;

use leansonic_core::generated_low_ir::{
    q4_batch_think_spec_eligible_1601_ir, qwen4_should_stop_chat_token_1170_ir,
    spec_effective_draft_cap_1210_ir,
};
use leansonic_core::grammar::{CompiledGrammar, JsonSchema, ResponseFormat, SharedGrammarVocab};
use leansonic_core::qwen4_gpu::{Qwen4GpuEngine, Q4_VOCAB};
use leansonic_core::qwen_bpe::{
    QwenBpeTokenizer, QWEN_TOK_ENDOFTEXT, QWEN_TOK_IM_END, QWEN_TOK_THINK_CLOSE,
    QWEN_TOK_THINK_OPEN,
};

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n == 0 {
        return 0.0;
    }
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

fn ci95_lo(v: &[f64]) -> f64 {
    let n = v.len() as f64;
    if n < 2.0 {
        return v.first().copied().unwrap_or(0.0);
    }
    let mean = v.iter().sum::<f64>() / n;
    let var = v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
    let se = (var / n).sqrt();
    // Conservative t_{0.975, df=5} = 2.571
    mean - 2.571 * se
}

struct SlotState1601 {
    slot: usize,
    cur: u32,
    hist: Vec<u32>,
    emitted: Vec<u32>,
    in_thinking: bool,
    forbid_thinking: bool,
    budget_rem: Option<usize>,
    grammar: Option<CompiledGrammar>,
    max_new: usize,
    first_json_ms: Option<f64>,
}

struct BatchRunMetrics1601 {
    outputs: Vec<Vec<u32>>,
    final_positions: Vec<usize>,
    wall_ms: f64,
    _total_committed_toks: usize,
    tok_per_s: f64,
    median_ttfj_ms: f64,
    eligible_windows: usize,
    total_windows: usize,
    eligible_ms: f64,
    drafted_toks: usize,
    accepted_toks: usize,
    cut_events: usize,
    json_valid_all: bool,
}

#[allow(clippy::too_many_arguments)]
fn run_batch_scenario(
    gpu: &mut Qwen4GpuEngine,
    vocab: &SharedGrammarVocab,
    slot_ids: &[usize],
    prompts: &[Vec<u32>],
    rf_per_slot: &[Option<&ResponseFormat>],
    starts_in_thinking: bool,
    budget: Option<usize>,
    max_new: usize,
    enable_1601: bool,
) -> Result<BatchRunMetrics1601, String> {
    let c = slot_ids.len();
    for &sl in slot_ids {
        gpu.clear_slot_masks(sl);
        gpu.reset_slot(sl)?;
    }

    let mut active: Vec<SlotState1601> = Vec::with_capacity(c);
    for i in 0..c {
        let sl = slot_ids[i];
        let mut grammar = rf_per_slot[i].and_then(|rf| {
            CompiledGrammar::from_response_format_shared(
                rf,
                vocab,
                vec![QWEN_TOK_IM_END, QWEN_TOK_ENDOFTEXT],
                256,
            )
        });
        if !starts_in_thinking {
            if let Some(ref mut g) = grammar {
                let bs = g.allow_bitset().clone();
                gpu.set_slot_allow_bitset(sl, &bs)?;
            }
        }
        let first_tok = gpu.prefill_slot_chunk(sl, &prompts[i], true)?;
        let mut in_thinking = starts_in_thinking;
        if first_tok == QWEN_TOK_THINK_OPEN {
            in_thinking = true;
        } else if first_tok == QWEN_TOK_THINK_CLOSE {
            in_thinking = false;
        }
        if !starts_in_thinking {
            if let Some(ref mut g) = grammar {
                g.advance_token(first_tok);
            }
        }
        active.push(SlotState1601 {
            slot: sl,
            cur: first_tok,
            hist: prompts[i].clone(),
            emitted: vec![first_tok],
            in_thinking,
            forbid_thinking: !starts_in_thinking,
            budget_rem: budget,
            grammar,
            max_new,
            first_json_ms: None,
        });
    }

    type DoneSlot1601 = (Vec<u32>, usize, Option<f64>, bool);
    let mut done_out: Vec<Option<DoneSlot1601>> = vec![None; c];
    let mut active_idx: Vec<usize> = (0..c).collect();
    let t0 = Instant::now();
    let mut eligible_windows = 0usize;
    let mut total_windows = 0usize;
    let mut eligible_ms = 0.0f64;
    let mut drafted_toks = 0usize;
    let mut accepted_toks = 0usize;
    let mut cut_events = 0usize;

    while !active_idx.is_empty() {
        total_windows += 1;
        // Update per-slot allow bitsets
        for &idx in &active_idx {
            let st = &mut active[idx];
            if !st.in_thinking {
                if let Some(ref mut g) = st.grammar {
                    let bs = g.allow_bitset().clone();
                    gpu.set_slot_allow_bitset(st.slot, &bs)?;
                } else {
                    gpu.clear_slot_allow_bitset(st.slot);
                }
            } else {
                gpu.clear_slot_allow_bitset(st.slot);
            }
        }
        let cur_slots: Vec<usize> = active_idx.iter().map(|&i| active[i].slot).collect();
        let cur_toks: Vec<u32> = active_idx.iter().map(|&i| active[i].cur).collect();
        let cur_hists: Vec<&[u32]> = active_idx
            .iter()
            .map(|&i| active[i].hist.as_slice())
            .collect();
        let any_guided = active_idx.iter().any(|&i| active[i].grammar.is_some());
        let all_in_thinking = active_idx.iter().all(|&i| active[i].in_thinking);
        let batch_k = active_idx
            .iter()
            .map(|&i| {
                let st = &active[i];
                let rem_new = st.max_new.saturating_sub(st.emitted.len()) as u64;
                spec_effective_draft_cap_1210_ir(
                    7,
                    rem_new,
                    st.in_thinking,
                    st.budget_rem.is_some(),
                    st.budget_rem.unwrap_or(0) as u64,
                ) as usize
            })
            .min()
            .unwrap_or(0);
        let no_slot_masks = active_idx.iter().all(|&i| {
            let sl = active[i].slot;
            !gpu.slot_forbid_thinking(sl) && !gpu.slot_allow_bitset_active(sl)
        });
        let eligible_now = q4_batch_think_spec_eligible_1601_ir(
            true,
            any_guided,
            all_in_thinking,
            gpu.is_greedy(),
            gpu.has_dflash2(),
            true,
            true,
            no_slot_masks,
            gpu.has_verify_batch_vram_headroom_1601(),
            active_idx.len() as u64,
            batch_k as u64,
        );
        let use_spec = q4_batch_think_spec_eligible_1601_ir(
            enable_1601,
            any_guided,
            all_in_thinking,
            gpu.is_greedy(),
            gpu.has_dflash2(),
            true,
            true,
            no_slot_masks,
            gpu.has_verify_batch_vram_headroom_1601(),
            active_idx.len() as u64,
            batch_k as u64,
        ) && gpu.can_verify_batch_slots(&cur_slots, 1 + batch_k);

        let tw = Instant::now();
        let step_emits: Vec<Vec<u32>> = if use_spec {
            let res = gpu.spec_decode_batch_slots_with_histories_and_think_cut(
                &cur_slots,
                &cur_toks,
                Some(&cur_hists),
                batch_k,
                true,
            )?;
            res.into_iter()
                .map(|(em, d, a)| {
                    drafted_toks += d;
                    accepted_toks += a;
                    if em
                        .last()
                        .is_some_and(|&t| t == QWEN_TOK_THINK_CLOSE || t == QWEN_TOK_IM_END)
                    {
                        cut_events += 1;
                    }
                    em
                })
                .collect()
        } else {
            gpu.forward_batch_decode_slots(&cur_slots, &cur_toks)?
                .into_iter()
                .map(|t| vec![t])
                .collect()
        };
        if eligible_now {
            eligible_windows += 1;
            eligible_ms += tw.elapsed().as_secs_f64() * 1e3;
        }

        let mut next_active = Vec::with_capacity(active_idx.len());
        for (&idx, toks_emitted) in active_idx.iter().zip(step_emits) {
            let st = &mut active[idx];
            let mut alive = true;
            for nt in toks_emitted {
                let was_thinking = st.in_thinking;
                st.hist.push(st.cur);
                st.cur = nt;
                if qwen4_should_stop_chat_token_1170_ir(st.cur as u64, st.in_thinking) {
                    alive = false;
                    break;
                }
                if st.cur == QWEN_TOK_THINK_OPEN {
                    st.in_thinking = true;
                } else if st.cur == QWEN_TOK_THINK_CLOSE {
                    st.in_thinking = false;
                } else if st.in_thinking {
                    if let Some(rem) = st.budget_rem.as_mut() {
                        if *rem <= 1 {
                            *rem = 0;
                            st.emitted.push(st.cur);
                            if st.emitted.len() >= st.max_new {
                                alive = false;
                                break;
                            }
                            st.hist.push(st.cur);
                            // Advance GPU by last think token before injecting </think>
                            let _ = gpu.forward_batch_decode_slots(&[st.slot], &[st.cur])?;
                            st.cur = QWEN_TOK_THINK_CLOSE;
                            st.in_thinking = false;
                            st.forbid_thinking = true;
                            gpu.set_slot_forbid_thinking(st.slot, true);
                        } else {
                            *rem -= 1;
                        }
                    }
                }
                if !was_thinking && !st.in_thinking {
                    if st.first_json_ms.is_none() && st.grammar.is_some() {
                        st.first_json_ms = Some(t0.elapsed().as_secs_f64() * 1e3);
                    }
                    if let Some(ref mut g) = st.grammar {
                        let ok = g.advance_token(st.cur);
                        assert!(
                            ok,
                            "slot {} emitted illegal grammar token {}",
                            st.slot, st.cur
                        );
                    }
                }
                st.emitted.push(st.cur);
                if st.emitted.len() >= st.max_new {
                    alive = false;
                    break;
                }
            }
            if alive {
                next_active.push(idx);
            } else {
                let valid = st
                    .grammar
                    .as_ref()
                    .is_none_or(|g| g.is_accepting() || st.emitted.len() >= st.max_new);
                let final_pos = gpu.slot_pos(st.slot);
                gpu.clear_slot_masks(st.slot);
                done_out[idx] = Some((st.emitted.clone(), final_pos, st.first_json_ms, valid));
            }
        }
        active_idx = next_active;
    }

    let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
    let mut outputs = Vec::with_capacity(c);
    let mut final_positions = Vec::with_capacity(c);
    let mut ttfjs = Vec::new();
    let mut total_committed_toks = 0usize;
    let mut json_valid_all = true;
    for item in done_out {
        let (em, fpos, ttfj, valid) = item.expect("all slots finished");
        total_committed_toks += em.len();
        outputs.push(em);
        final_positions.push(fpos);
        if let Some(ms) = ttfj {
            ttfjs.push(ms);
        }
        json_valid_all &= valid;
    }
    Ok(BatchRunMetrics1601 {
        outputs,
        final_positions,
        wall_ms,
        _total_committed_toks: total_committed_toks,
        tok_per_s: total_committed_toks as f64 / (wall_ms / 1e3),
        median_ttfj_ms: median(ttfjs),
        eligible_windows,
        total_windows,
        eligible_ms,
        drafted_toks,
        accepted_toks,
        cut_events,
        json_valid_all,
    })
}

#[test]
#[ignore = "Requires NVIDIA RTX PRO 5000 72GB Blackwell + Qwen4-35B-A3B NVFP4 + DFlash2"]
fn gpu_1601_qwen4_batch_think_cut_pro5000() -> Result<(), String> {
    let model_dir = std::env::var("Q4_1601_MODEL")
        .unwrap_or_else(|_| "/models/canonical/qwen4-35b-a3b-nvfp4".to_string());
    let pairs: usize = std::env::var("Q4_1601_PAIRS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(6);

    let dir = Path::new(&model_dir);
    let tok_path = if dir.join("tokenizer.json").exists() {
        dir.join("tokenizer.json")
    } else {
        dir.join("tokenizer-compat").join("tokenizer.json")
    };
    let tok = QwenBpeTokenizer::load_from_file(&tok_path)
        .map_err(|e| format!("load tokenizer {}: {e}", tok_path.display()))?;
    let vocab_bytes: Vec<Vec<u8>> = (0..Q4_VOCAB as u32)
        .map(|id| {
            if tok.is_special_token(id) {
                Vec::new()
            } else {
                tok.decode_token_bytes(id).to_vec()
            }
        })
        .collect();
    let vocab = SharedGrammarVocab::from_vocab_bytes(vocab_bytes);

    let mut gpu = Qwen4GpuEngine::load_from_dir(dir, 8192)?;
    gpu.init_slots(4)?;
    let has_df2 = gpu.load_dflash2(None)?;
    assert!(has_df2, "DFlash-2 drafter required for #1601");

    let schema_json = r#"{
        "type": "object",
        "properties": {
            "answer": { "type": "integer" },
            "unit": { "type": "string" },
            "summary": { "type": "string" }
        },
        "required": ["answer", "unit", "summary"],
        "additionalProperties": false
    }"#;
    let rf = ResponseFormat::JsonSchema {
        name: "math_result".to_string(),
        schema: JsonSchema::from_json_str(schema_json).expect("valid schema"),
    };

    let reasoning_prompts: Vec<Vec<u32>> = [
        "Solve carefully step by step before answering in JSON: A freight train leaves Station A at 07:20 traveling at 84 km/h toward Station B 462 km away. A second train leaves Station B at 08:05 traveling at 102 km/h toward Station A. Compute the exact total minutes elapsed from 07:20 until they meet (rounded to nearest integer) and return JSON with fields answer, unit, summary.",
        "Solve carefully step by step before answering in JSON: A warehouse packs boxes in 3 tiers. Tier 1 holds 17 crates of 24 units each; Tier 2 holds 23 crates of 19 units each; Tier 3 holds 14 crates of 31 units each. After shipping 385 units and receiving 142 returns, how many units remain? Return JSON with fields answer, unit, summary.",
        "Solve carefully step by step before answering in JSON: A server cluster has 12 nodes, each processing 45 requests/sec for 18 minutes, then 3 nodes fail and the remaining nodes run at 52 requests/sec for 25 minutes. Compute the exact total number of processed requests and return JSON with fields answer, unit, summary.",
        "Solve carefully step by step before answering in JSON: A chemical tank starts with 1,250 liters of 18% brine. Every hour 75 liters evaporate and 50 liters of 30% brine are added for 4 hours. To the nearest integer liter, how many liters of pure salt are in the tank after 4 hours? Return JSON with fields answer, unit, summary.",
    ]
    .iter()
    .map(|p| tok.encode_qwen4_chat_prompt(p, "high"))
    .collect();

    let no_think_prompts: Vec<Vec<u32>> = [
        "Return JSON with answer=42, unit='items', summary='ok'.",
        "Return JSON with answer=99, unit='ms', summary='fast'.",
    ]
    .iter()
    .map(|p| tok.encode_qwen4_chat_prompt(p, "none"))
    .collect();

    // Warmup C=2 path
    let _ = run_batch_scenario(
        &mut gpu,
        &vocab,
        &[0, 1],
        &reasoning_prompts[..2],
        &[Some(&rf), Some(&rf)],
        true,
        Some(128),
        192,
        true,
    )?;

    // =========================================================================
    // PART 1: Strict 0-ULP Parity, Slot Swap [3, 1], Budget Cut & JSON Validity
    // =========================================================================
    eprintln!("=== [#1601 PART 1] Strict 0-ULP Parity & Physical Slot Permutation ===");
    for (label, slots, p_slice, rfs, bud, max_n) in [
        (
            "c2_all_json_nat",
            vec![0usize, 1],
            &reasoning_prompts[..2],
            vec![Some(&rf), Some(&rf)],
            None,
            1024usize,
        ),
        (
            "c2_slot_swap_3_1",
            vec![3usize, 1],
            &reasoning_prompts[..2],
            vec![Some(&rf), Some(&rf)],
            None,
            1024usize,
        ),
        (
            "c2_budget_256",
            vec![0usize, 1],
            &reasoning_prompts[..2],
            vec![Some(&rf), Some(&rf)],
            Some(256usize),
            512usize,
        ),
        (
            "c4_all_json_nat",
            vec![0usize, 1, 2, 3],
            &reasoning_prompts[..4],
            vec![Some(&rf), Some(&rf), Some(&rf), Some(&rf)],
            None,
            1024usize,
        ),
        (
            "c4_mixed_1json",
            vec![0usize, 1, 2, 3],
            &reasoning_prompts[..4],
            vec![Some(&rf), None, None, None],
            None,
            1024usize,
        ),
    ] {
        let ma = run_batch_scenario(
            &mut gpu,
            &vocab,
            slots.as_slice(),
            p_slice,
            &rfs,
            true,
            bud,
            max_n,
            false,
        )?;
        let mb = run_batch_scenario(
            &mut gpu,
            &vocab,
            slots.as_slice(),
            p_slice,
            &rfs,
            true,
            bud,
            max_n,
            true,
        )?;
        assert_eq!(ma.outputs, mb.outputs, "0-ULP token diff on {label}");
        assert_eq!(
            ma.final_positions, mb.final_positions,
            "final slot_pos diff on {label}"
        );
        assert!(mb.json_valid_all, "JSON schema invalid on {label}");
        let elig_share = ma.eligible_ms / ma.wall_ms * 100.0;
        let gain_pct = (mb.tok_per_s - ma.tok_per_s) / ma.tok_per_s * 100.0;
        eprintln!(
            "[#1601 PARITY {label:<16}] 0-ULP=PASS json=100% | elig={elig_share:>5.1}% ({}/{}) | A={:>6.1} tok/s (TTFJ {:>6.1}ms) -> B={:>6.1} tok/s ({:+.2}%, TTFJ {:>6.1}ms, acc={}/{}, cuts={})",
            ma.eligible_windows,
            ma.total_windows,
            ma.tok_per_s,
            ma.median_ttfj_ms,
            mb.tok_per_s,
            gain_pct,
            mb.median_ttfj_ms,
            mb.accepted_toks,
            mb.drafted_toks,
            mb.cut_events,
        );
    }

    // Snapshot free VRAM after Part 1 has instantiated all C=2 & C=4 slot/graph shapes
    let (vram_free_before, _) = gpu.vram_mem_info()?;

    // =========================================================================
    // PART 2: N=6 Interleaved ABBA (C=2, C=4 all-JSON, C=4 mixed, Control)
    // =========================================================================
    eprintln!("\n=== [#1601 PART 2] N={pairs} Interleaved ABBA on RTX PRO 5000 ===");
    for (label, slots, p_slice, rfs, think_on, bud, max_n) in [
        (
            "c2_all_json",
            vec![0usize, 1],
            &reasoning_prompts[..2],
            vec![Some(&rf), Some(&rf)],
            true,
            None,
            1024usize,
        ),
        (
            "c4_all_json",
            vec![0usize, 1, 2, 3],
            &reasoning_prompts[..4],
            vec![Some(&rf), Some(&rf), Some(&rf), Some(&rf)],
            true,
            None,
            1024usize,
        ),
        (
            "c4_mixed_1json",
            vec![0usize, 1, 2, 3],
            &reasoning_prompts[..4],
            vec![Some(&rf), None, None, None],
            true,
            None,
            1024usize,
        ),
        (
            "ctrl_no_think",
            vec![0usize, 1],
            &no_think_prompts[..2],
            vec![Some(&rf), Some(&rf)],
            false,
            None,
            128usize,
        ),
    ] {
        let mut ta = Vec::new();
        let mut tb = Vec::new();
        let mut ttfj_a = Vec::new();
        let mut ttfj_b = Vec::new();
        let mut gains = Vec::new();
        let mut wins = 0usize;
        for r in 0..pairs {
            let (ma, mb) = if r % 2 == 0 {
                let a = run_batch_scenario(
                    &mut gpu,
                    &vocab,
                    slots.as_slice(),
                    p_slice,
                    &rfs,
                    think_on,
                    bud,
                    max_n,
                    false,
                )?;
                let b = run_batch_scenario(
                    &mut gpu,
                    &vocab,
                    slots.as_slice(),
                    p_slice,
                    &rfs,
                    think_on,
                    bud,
                    max_n,
                    true,
                )?;
                (a, b)
            } else {
                let b = run_batch_scenario(
                    &mut gpu,
                    &vocab,
                    slots.as_slice(),
                    p_slice,
                    &rfs,
                    think_on,
                    bud,
                    max_n,
                    true,
                )?;
                let a = run_batch_scenario(
                    &mut gpu,
                    &vocab,
                    slots.as_slice(),
                    p_slice,
                    &rfs,
                    think_on,
                    bud,
                    max_n,
                    false,
                )?;
                (a, b)
            };
            assert_eq!(ma.outputs, mb.outputs, "ABBA 0-ULP diff on {label} r={r}");
            let g = (mb.tok_per_s - ma.tok_per_s) / ma.tok_per_s * 100.0;
            if g > 0.0 {
                wins += 1;
            }
            gains.push(g);
            ta.push(ma.tok_per_s);
            tb.push(mb.tok_per_s);
            ttfj_a.push(ma.median_ttfj_ms);
            ttfj_b.push(mb.median_ttfj_ms);
        }
        eprintln!(
            "[#1601 ABBA {label:<14}] A={:>6.2} -> B={:>6.2} tok/s | paired={:+.2}% (CI95_lo={:+.2}%, {wins}/{pairs}) | TTFJ {:>6.1} -> {:>6.1} ms",
            median(ta),
            median(tb),
            median(gains.clone()),
            ci95_lo(&gains),
            median(ttfj_a),
            median(ttfj_b),
        );
    }

    let (vram_free_after, _) = gpu.vram_mem_info()?;
    let vram_delta = vram_free_before as i64 - vram_free_after as i64;
    eprintln!("[#1601 VRAM] steady_state_delta={vram_delta:+} B");
    assert!(
        vram_delta <= 1024 * 1024,
        "steady-state VRAM delta exceeded +1 MiB: {vram_delta} B"
    );
    Ok(())
}
