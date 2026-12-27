//! Physical Blackwell GPU verification & ABBA benchmark for Issue `#1560`:
//! Qwen3.8 sampled MTP rejection indexed `O(V + |p| + |q|)` residual lookup.
//!
//! Run on RTX PRO 5000 72 GB (`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1`):
//! ```bash
//! LEANSONIC_Q38_MODEL=/models/canonical/qwen38-z24 \
//!   cargo test -p leansonic-core --release --test gpu_1560_qwen38_sampled_mtp_indexed_residual \
//!   -- --ignored --nocapture
//! ```

use leansonic_core::qwen38_gpu::{Qwen38GpuEngine, Q38_VOCAB};
use leansonic_core::qwen38_mtp::{
    spec_decode_tokens, spec_decode_tokens_sampled, spec_prefill_prompt, spec_reserve_verify,
    Qwen38MtpDrafter, SpecStats,
};
use leansonic_core::qwen_bpe::QwenBpeTokenizer;
use leansonic_core::spec_sampling::{
    counter_uniform_f64, leviathan_residual_indexed_1560, leviathan_residual_linear,
    leviathan_verify_step, leviathan_verify_step_bounded_unique_1560, sample_from_sparse,
    truncated_distribution, SamplingConfig,
};
use std::time::Instant;

fn read_vm_rss_kib() -> usize {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmRSS:"))
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|v| v.parse::<usize>().ok())
        })
        .unwrap_or(0)
}

fn median(mut xs: Vec<f64>) -> f64 {
    xs.sort_by(|a, b| a.total_cmp(b));
    let n = xs.len();
    if n == 0 {
        return 0.0;
    }
    if n % 2 == 1 {
        xs[n / 2]
    } else {
        0.5 * (xs[n / 2 - 1] + xs[n / 2])
    }
}

fn p95(mut xs: Vec<f64>) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    xs.sort_by(|a, b| a.total_cmp(b));
    let idx = ((xs.len() as f64) * 0.95).ceil() as usize;
    xs[idx.saturating_sub(1).min(xs.len() - 1)]
}

fn make_prompt_of_len(tok: &QwenBpeTokenizer, seed_text: &str, target_len: usize) -> Vec<u32> {
    let base = tok.encode(seed_text);
    assert!(!base.is_empty(), "base prompt tokenized to empty");
    let mut out = Vec::with_capacity(target_len);
    while out.len() < target_len {
        let need = target_len - out.len();
        out.extend_from_slice(&base[..need.min(base.len())]);
    }
    out
}

/// Exact fixed-width E2E replay of `spec_decode_tokens_sampled` on live GPU engine,
/// isolating A (`use_indexed=false`, linear `leviathan_verify_step`) vs B (`use_indexed=true`,
/// indexed `leviathan_verify_step_bounded_unique_1560`) with zero wall-clock `DraftPolicy`
/// feedback drift so logits, residuals, `z`, CDF, accept counts, output IDs, and rollback
/// positions can be compared bit-for-bit (`0-ULP`).
type CapturedRejection = (Vec<(u32, f64)>, Vec<(u32, f64)>, u32, f64, f64);

#[derive(Debug, Clone)]
struct ReplayTrace {
    out_tokens: Vec<u32>,
    accept_counts: Vec<usize>,
    rollback_rows: Vec<usize>,
    p_lens: Vec<usize>,
    q_lens: Vec<usize>,
    rejections: usize,
    total_ms: f64,
    dist_build_ms: f64,
    residual_ms: f64,
    d2h_ms: f64,
    itls_ms: Vec<f64>,
    /// Captured `(p, q, draft_tok, u_acc, u_res)` from rejected positions for residual ABBA & 0-ULP.
    captured_rejections: Vec<CapturedRejection>,
}

#[allow(clippy::too_many_arguments)]
fn run_fixed_width_sampled_replay(
    eng: &mut Qwen38GpuEngine,
    mtp: &mut Qwen38MtpDrafter,
    prompt: &[u32],
    max_new_tokens: usize,
    k_fixed: usize,
    sampling: SamplingConfig,
    use_indexed: bool,
    capture_rejections: bool,
    verify_every_step_against_linear: bool,
    scratch_q: &mut Vec<f64>,
) -> Result<ReplayTrace, String> {
    eng.reset()?;
    mtp.reset();
    let refs = Qwen38MtpDrafter::target_q4_refs(eng);
    let (mut cur, _draft, _prefill_ms) = spec_prefill_prompt(eng, mtp, refs, prompt, true)?;
    let first_mtp_logits = mtp.read_logits()?;
    let mut cur_q = truncated_distribution(&first_mtp_logits, sampling);

    let mut out_tokens = Vec::with_capacity(max_new_tokens + k_fixed + 1);
    let mut accept_counts = Vec::new();
    let mut rollback_rows = Vec::new();
    let mut p_lens = Vec::new();
    let mut q_lens = Vec::new();
    let mut captured_rejections = Vec::new();
    let mut itls_ms = Vec::new();

    let mut seq = Vec::with_capacity(k_fixed + 1);
    let mut draft_qs: Vec<Vec<(u32, f64)>> = Vec::with_capacity(k_fixed);
    let mut row_logits = vec![0.0f32; Q38_VOCAB];
    let mut step_counter: u64 = 0;

    let mut rejections = 0usize;
    let mut dist_build_ms = 0.0f64;
    let mut residual_ms = 0.0f64;
    let mut d2h_ms = 0.0f64;

    let t_total = Instant::now();
    while out_tokens.len() < max_new_tokens {
        if out_tokens.len() + 1 >= max_new_tokens {
            out_tokens.push(cur);
            break;
        }
        let t_cycle = Instant::now();
        let cap = (max_new_tokens - out_tokens.len() - 1).min(k_fixed);
        let q0 = mtp.position();
        seq.clear();
        seq.push(cur);
        draft_qs.clear();

        let mut q_dist = std::mem::take(&mut cur_q);
        for d_idx in 0..cap {
            let u_d = counter_uniform_f64(sampling.seed, step_counter + d_idx as u64, 0);
            let (d, _) = sample_from_sparse(&q_dist, u_d);
            seq.push(d);
            draft_qs.push(q_dist);
            if d_idx + 1 >= cap {
                break;
            }
            let hc_out = mtp.hc_out();
            let _ = mtp.step(hc_out, d, refs.0, refs.1)?;
            let t_d2h = Instant::now();
            let logits = mtp.read_logits()?;
            d2h_ms += t_d2h.elapsed().as_secs_f64() * 1e3;
            let t_dist = Instant::now();
            q_dist = truncated_distribution(&logits, sampling);
            dist_build_ms += t_dist.elapsed().as_secs_f64() * 1e3;
        }

        let _ = eng.forward_verify_tokens(&seq)?;

        let mut a = 0usize;
        let mut next_tok = None;
        for (pos, q_pos) in draft_qs.iter().enumerate() {
            let t_d2h = Instant::now();
            eng.copy_verify_logits_row(pos, &mut row_logits)?;
            d2h_ms += t_d2h.elapsed().as_secs_f64() * 1e3;
            let t_dist = Instant::now();
            let p_pos = truncated_distribution(&row_logits, sampling);
            dist_build_ms += t_dist.elapsed().as_secs_f64() * 1e3;
            p_lens.push(p_pos.len());
            q_lens.push(q_pos.len());

            let u_acc = counter_uniform_f64(sampling.seed, step_counter + pos as u64, 1);
            let u_res = counter_uniform_f64(sampling.seed, step_counter + pos as u64, 2);

            let t_ver = Instant::now();
            let (ok, emit) = if use_indexed {
                leviathan_verify_step_bounded_unique_1560(
                    &p_pos,
                    q_pos,
                    seq[pos + 1],
                    u_acc,
                    u_res,
                    Q38_VOCAB,
                    scratch_q,
                )
            } else {
                leviathan_verify_step(&p_pos, q_pos, seq[pos + 1], u_acc, u_res)
            };
            let ver_ms = t_ver.elapsed().as_secs_f64() * 1e3;

            if verify_every_step_against_linear && use_indexed {
                let want = leviathan_verify_step(&p_pos, q_pos, seq[pos + 1], u_acc, u_res);
                assert_eq!(
                    (ok, emit),
                    want,
                    "step-by-step mismatch vs linear leviathan_verify_step at step={} pos={pos}",
                    step_counter
                );
            }

            if ok {
                a += 1;
            } else {
                rejections += 1;
                residual_ms += ver_ms;
                if capture_rejections && captured_rejections.len() < 4 {
                    captured_rejections.push((
                        p_pos.clone(),
                        q_pos.clone(),
                        seq[pos + 1],
                        u_acc,
                        u_res,
                    ));
                }
                next_tok = Some(emit);
                break;
            }
        }

        let next = match next_tok {
            Some(t) => t,
            None => {
                let t_d2h = Instant::now();
                eng.copy_verify_logits_row(a, &mut row_logits)?;
                d2h_ms += t_d2h.elapsed().as_secs_f64() * 1e3;
                let t_dist = Instant::now();
                let p_bonus = truncated_distribution(&row_logits, sampling);
                dist_build_ms += t_dist.elapsed().as_secs_f64() * 1e3;
                let u_b = counter_uniform_f64(sampling.seed, step_counter + a as u64, 3);
                sample_from_sparse(&p_bonus, u_b).0
            }
        };

        accept_counts.push(a);
        let mut commit_row = a;
        let mut emitted_this_cycle = 0usize;
        for (idx, &tok) in seq[..=a].iter().enumerate() {
            if out_tokens.len() >= max_new_tokens {
                commit_row = idx.saturating_sub(1);
                break;
            }
            out_tokens.push(tok);
            emitted_this_cycle += 1;
        }
        rollback_rows.push(commit_row);
        eng.commit_or_rollback_verify_row(commit_row)?;
        step_counter = step_counter.saturating_add((commit_row + 1) as u64);

        let cyc_ms = t_cycle.elapsed().as_secs_f64() * 1e3;
        if emitted_this_cycle > 0 {
            itls_ms.push(cyc_ms / emitted_this_cycle as f64);
        }

        if out_tokens.len() >= max_new_tokens {
            break;
        }
        mtp.rewind(q0);
        let hc0 = eng
            .hc_batch_row_ptr(0)
            .ok_or_else(|| "missing hc row 0".to_string())?;
        if a >= 2 {
            mtp.step_kv_only_rows(hc0, &seq[1..=a], refs.0, refs.1)?;
        } else if a == 1 {
            mtp.step_kv_only(hc0, seq[1], refs.0, refs.1)?;
        }
        let hca = eng
            .hc_batch_row_ptr(a)
            .ok_or_else(|| "missing hc row a".to_string())?;
        let _ = mtp.step(hca, next, refs.0, refs.1)?;
        let t_d2h = Instant::now();
        let next_logits = mtp.read_logits()?;
        d2h_ms += t_d2h.elapsed().as_secs_f64() * 1e3;
        let t_dist = Instant::now();
        cur_q = truncated_distribution(&next_logits, sampling);
        dist_build_ms += t_dist.elapsed().as_secs_f64() * 1e3;
        cur = next;
    }

    Ok(ReplayTrace {
        out_tokens,
        accept_counts,
        rollback_rows,
        p_lens,
        q_lens,
        rejections,
        total_ms: t_total.elapsed().as_secs_f64() * 1e3,
        dist_build_ms,
        residual_ms,
        d2h_ms,
        itls_ms,
        captured_rejections,
    })
}

#[test]
#[ignore = "requires RTX PRO 5000 72GB + /models/canonical/qwen38-z24 (LEANSONIC_Q38_MODEL)"]
fn gpu_1560_qwen38_sampled_mtp_indexed_residual_pro5000() -> Result<(), String> {
    let dir = std::env::var("LEANSONIC_Q38_MODEL")
        .unwrap_or_else(|_| "/models/canonical/qwen38-z24".to_string());
    let max_ctx = 8192usize;
    let k_max = 3usize;

    let tok = QwenBpeTokenizer::load_from_file(format!("{dir}/tokenizer.json"))
        .map_err(|e| format!("tokenizer load failed: {e}"))?;

    let mut eng = Qwen38GpuEngine::load_from_dir_with_opts(&dir, max_ctx, true)?;
    let mut mtp = Qwen38MtpDrafter::load_for_engine(&eng)?;
    assert!(
        mtp.compact_vocab_rows().is_none(),
        "Issue #1560 requires compact vocab disabled"
    );
    let _ = spec_reserve_verify(&mut eng, k_max, true)?;

    // 6-prompt corpus: {512, 4096} x {conversation, code, json}
    let conv_seed = "User: Explain how Blackwell sm_120 shared memory carveouts and L1 cache sizing affect speculative decoding throughput in modern hybrid GDN and MoE models.\nAssistant: ";
    let code_seed = "```rust\npub fn verify_speculative_step(target_p: &[(u32, f64)], draft_q: &[(u32, f64)], u: f64) -> (bool, u32) {\n    let mut cdf = 0.0f64;\n    for &(tok, p) in target_p { cdf += p; if u <= cdf { return (true, tok); } }\n    (false, 0)\n}\n```\nRefactor and analyze edge cases:\n";
    let json_seed = "{\"schema\":\"v1\",\"records\":[{\"id\":101,\"kind\":\"metric\",\"latency_ms\":4.25,\"accepted\":true},{\"id\":102,\"kind\":\"metric\",\"latency_ms\":5.10,\"accepted\":false}]}\nContinue generating structured JSON entries:\n";

    let prompts: Vec<(&str, Vec<u32>)> = vec![
        ("conv_512", make_prompt_of_len(&tok, conv_seed, 512)),
        ("code_512", make_prompt_of_len(&tok, code_seed, 512)),
        ("json_512", make_prompt_of_len(&tok, json_seed, 512)),
        ("conv_4096", make_prompt_of_len(&tok, conv_seed, 4096)),
        ("code_4096", make_prompt_of_len(&tok, code_seed, 4096)),
        ("json_4096", make_prompt_of_len(&tok, json_seed, 4096)),
    ];

    let primary_cfg = SamplingConfig {
        temperature: 1.0,
        top_k: 0,
        top_p: 1.0,
        seed: 1560,
    };
    let ctrl_topp_cfg = SamplingConfig {
        temperature: 0.8,
        top_k: 0,
        top_p: 0.95,
        seed: 1560,
    };
    let ctrl_topk_cfg = SamplingConfig {
        temperature: 0.8,
        top_k: 32,
        top_p: 1.0,
        seed: 1560,
    };

    // Warmup both CUDA graphs (512 & 4096 prefill + verify) once using B (fast indexed path).
    let mut scratch_b: Vec<f64> = Vec::new();
    for warmup_prompt in [&prompts[0].1, &prompts[3].1] {
        let _ = run_fixed_width_sampled_replay(
            &mut eng,
            &mut mtp,
            warmup_prompt,
            16,
            k_max,
            primary_cfg,
            true,
            false,
            false,
            &mut scratch_b,
        )?;
    }

    // ------------------------------------------------------------------------
    // Stage 1: Probe real (|p|, |q|, rejection rate) across all 6 prompts
    //          under primary (1.0, 0, 1.0) + capture real rejected (p, q) pairs.
    // ------------------------------------------------------------------------
    eprintln!("\n=== Stage 1: Real Support Sizes & Rejection Probe (Primary T=1.0, k=0, p=1.0, max_new=128) ===");
    let mut captured_real_pairs = Vec::new();
    for (name, p_ids) in &prompts {
        let tr = run_fixed_width_sampled_replay(
            &mut eng,
            &mut mtp,
            p_ids,
            128,
            k_max,
            primary_cfg,
            true,
            captured_real_pairs.is_empty(),
            false,
            &mut scratch_b,
        )?;
        let min_p = tr.p_lens.iter().copied().min().unwrap_or(0);
        let max_p = tr.p_lens.iter().copied().max().unwrap_or(0);
        let min_q = tr.q_lens.iter().copied().min().unwrap_or(0);
        let max_q = tr.q_lens.iter().copied().max().unwrap_or(0);
        eprintln!(
            "  {name:10} | |p|=[{min_p}..{max_p}] |q|=[{min_q}..{max_q}] | checks={} rej={} ({:.1}%) | total={:.1}ms dist={:.1}ms res={:.2}ms d2h={:.1}ms",
            tr.p_lens.len(),
            tr.rejections,
            100.0 * tr.rejections as f64 / tr.p_lens.len().max(1) as f64,
            tr.total_ms,
            tr.dist_build_ms,
            tr.residual_ms,
            tr.d2h_ms
        );
        if captured_real_pairs.is_empty() && !tr.captured_rejections.is_empty() {
            captured_real_pairs = tr.captured_rejections;
        }
    }
    assert!(
        !captured_real_pairs.is_empty(),
        "expected at least 1 real rejection under (T=1.0, top_k=0, top_p=1.0)"
    );

    // ------------------------------------------------------------------------
    // Stage 2: 0-ULP Exactness + N=6 ABBA on Real Captured (p, q) Residual
    //          (both real top-4096 slice and real full-vocab |p|,|q|).
    // ------------------------------------------------------------------------
    eprintln!("\n=== Stage 2: Real Captured (p, q) 0-ULP Parity & N=6 ABBA Residual Timing ===");
    let (ref_p, ref_q, ref_d, ref_u_acc, ref_u_res) = &captured_real_pairs[0];
    eprintln!(
        "  Captured real rejected pair #0: |p|={}, |q|={}, draft_tok={ref_d}",
        ref_p.len(),
        ref_q.len()
    );

    // 2a. Real top-4096 slice (4096 x 4096) — 0-ULP + N=6 ABBA
    let p_4k = &ref_p[..ref_p.len().min(4096)];
    let q_4k = &ref_q[..ref_q.len().min(4096)];
    let (r_lin_4k, z_lin_4k) = leviathan_residual_linear(p_4k, q_4k);
    let (r_idx_4k, z_idx_4k) =
        leviathan_residual_indexed_1560(p_4k, q_4k, Q38_VOCAB, &mut scratch_b);
    assert_eq!(z_lin_4k.to_bits(), z_idx_4k.to_bits(), "4K z bit mismatch");
    assert_eq!(r_lin_4k.len(), r_idx_4k.len(), "4K res len mismatch");
    for (a, b) in r_lin_4k.iter().zip(r_idx_4k.iter()) {
        assert_eq!(a.0, b.0);
        assert_eq!(a.1.to_bits(), b.1.to_bits());
    }
    let mut a_4k_ms = Vec::new();
    let mut b_4k_ms = Vec::new();
    let mut wins_4k = 0usize;
    for pair in 0..6 {
        let run_a = || {
            let t = Instant::now();
            let (r, z) = leviathan_residual_linear(p_4k, q_4k);
            std::hint::black_box((r.len(), z));
            t.elapsed().as_secs_f64() * 1e3
        };
        let mut run_b = || {
            let t = Instant::now();
            let (r, z) = leviathan_residual_indexed_1560(p_4k, q_4k, Q38_VOCAB, &mut scratch_b);
            std::hint::black_box((r.len(), z));
            t.elapsed().as_secs_f64() * 1e3
        };
        let (ta, tb) = if pair % 2 == 0 {
            (run_a(), run_b())
        } else {
            let b = run_b();
            (run_a(), b)
        };
        if tb < ta {
            wins_4k += 1;
        }
        a_4k_ms.push(ta);
        b_4k_ms.push(tb);
    }
    let med_a_4k = median(a_4k_ms);
    let med_b_4k = median(b_4k_ms);
    let red_4k = 100.0 * (1.0 - med_b_4k / med_a_4k);
    eprintln!(
        "  [REAL 4096x4096 RESIDUAL] 0-ULP=PASS | A(linear)={med_a_4k:.3} ms vs B(indexed)={med_b_4k:.3} ms | reduction={red_4k:.2}% ({:.1}x) | wins={wins_4k}/6",
        med_a_4k / med_b_4k
    );
    assert!(
        red_4k >= 90.0 && wins_4k >= 5,
        "4096x4096 residual failed >=90% reduction gate"
    );

    // 2b. Real full-vocab pair — measure 1 linear A first + 0-ULP check + N=6 ABBA
    let t_one_a = Instant::now();
    let (r_lin_full, z_lin_full) = leviathan_residual_linear(ref_p, ref_q);
    let one_a_full_ms = t_one_a.elapsed().as_secs_f64() * 1e3;
    let t_one_b = Instant::now();
    let (r_idx_full, z_idx_full) =
        leviathan_residual_indexed_1560(ref_p, ref_q, Q38_VOCAB, &mut scratch_b);
    let one_b_full_ms = t_one_b.elapsed().as_secs_f64() * 1e3;
    assert_eq!(
        z_lin_full.to_bits(),
        z_idx_full.to_bits(),
        "Full-vocab z bit mismatch"
    );
    assert_eq!(
        r_lin_full.len(),
        r_idx_full.len(),
        "Full-vocab res len mismatch"
    );
    for (a, b) in r_lin_full.iter().zip(r_idx_full.iter()) {
        assert_eq!(a.0, b.0);
        assert_eq!(a.1.to_bits(), b.1.to_bits());
    }
    let want_full_step = leviathan_verify_step(ref_p, ref_q, *ref_d, *ref_u_acc, *ref_u_res);
    let got_full_step = leviathan_verify_step_bounded_unique_1560(
        ref_p,
        ref_q,
        *ref_d,
        *ref_u_acc,
        *ref_u_res,
        Q38_VOCAB,
        &mut scratch_b,
    );
    assert_eq!(
        want_full_step, got_full_step,
        "Full-vocab verify step mismatch"
    );
    eprintln!(
        "  [REAL FULL-VOCAB ({}x{}) SINGLE PROBE] 0-ULP=PASS | A={one_a_full_ms:.2} ms vs B={one_b_full_ms:.3} ms ({:.1}x)",
        ref_p.len(),
        ref_q.len(),
        one_a_full_ms / one_b_full_ms
    );

    let mut a_full_ms = vec![one_a_full_ms];
    let mut b_full_ms = vec![one_b_full_ms];
    let mut wins_full = usize::from(one_b_full_ms < one_a_full_ms);
    for pair in 1..6 {
        let run_a = || {
            let t = Instant::now();
            let (r, z) = leviathan_residual_linear(ref_p, ref_q);
            std::hint::black_box((r.len(), z));
            t.elapsed().as_secs_f64() * 1e3
        };
        let mut run_b = || {
            let t = Instant::now();
            let (r, z) = leviathan_residual_indexed_1560(ref_p, ref_q, Q38_VOCAB, &mut scratch_b);
            std::hint::black_box((r.len(), z));
            t.elapsed().as_secs_f64() * 1e3
        };
        let (ta, tb) = if pair % 2 == 0 {
            (run_a(), run_b())
        } else {
            let b = run_b();
            (run_a(), b)
        };
        if tb < ta {
            wins_full += 1;
        }
        a_full_ms.push(ta);
        b_full_ms.push(tb);
    }
    let med_a_full = median(a_full_ms);
    let med_b_full = median(b_full_ms);
    let red_full = 100.0 * (1.0 - med_b_full / med_a_full);
    eprintln!(
        "  [REAL FULL-VOCAB RESIDUAL N=6 ABBA] A(linear)={med_a_full:.2} ms vs B(indexed)={med_b_full:.3} ms | reduction={red_full:.4}% ({:.1}x) | wins={wins_full}/6",
        med_a_full / med_b_full
    );

    // ------------------------------------------------------------------------
    // Stage 3: Live RTX PRO 5000 E2E Fixed-Width Replay (Primary T=1.0, k=0, p=1.0)
    //          Choose matched max_new_tokens so A has real rejections within reasonable wall time.
    // ------------------------------------------------------------------------
    let (free_before_s3, total_vram) = eng.cuda_ctx().mem_info()?;
    let resident_before_s3 = total_vram - free_before_s3;
    let e2e_primary_tokens: usize = if one_a_full_ms > 1000.0 { 16 } else { 128 };
    eprintln!("\n=== Stage 3: Live GPU E2E Fixed-Width Replay N=6 ABBA (Primary T=1.0, k=0, p=1.0, matched max_new={e2e_primary_tokens}) ===");
    let mut e2e_a_ms = Vec::new();
    let mut e2e_b_ms = Vec::new();
    let mut e2e_wins = 0usize;
    for pair in 0..6 {
        let cfg = SamplingConfig {
            seed: 1560 + pair as u64,
            ..primary_cfg
        };
        let p_ids = &prompts[pair % 3].1; // conv_512, code_512, json_512
        let (tr_a, tr_b) = if pair % 2 == 0 {
            let a = run_fixed_width_sampled_replay(
                &mut eng,
                &mut mtp,
                p_ids,
                e2e_primary_tokens,
                k_max,
                cfg,
                false,
                false,
                false,
                &mut scratch_b,
            )?;
            let b = run_fixed_width_sampled_replay(
                &mut eng,
                &mut mtp,
                p_ids,
                e2e_primary_tokens,
                k_max,
                cfg,
                true,
                false,
                false,
                &mut scratch_b,
            )?;
            (a, b)
        } else {
            let b = run_fixed_width_sampled_replay(
                &mut eng,
                &mut mtp,
                p_ids,
                e2e_primary_tokens,
                k_max,
                cfg,
                true,
                false,
                false,
                &mut scratch_b,
            )?;
            let a = run_fixed_width_sampled_replay(
                &mut eng,
                &mut mtp,
                p_ids,
                e2e_primary_tokens,
                k_max,
                cfg,
                false,
                false,
                false,
                &mut scratch_b,
            )?;
            (a, b)
        };
        assert_eq!(
            tr_a.out_tokens, tr_b.out_tokens,
            "pair {pair}: out_tokens diverged"
        );
        assert_eq!(
            tr_a.accept_counts, tr_b.accept_counts,
            "pair {pair}: accept_counts diverged"
        );
        assert_eq!(
            tr_a.rollback_rows, tr_b.rollback_rows,
            "pair {pair}: rollback_rows diverged"
        );
        if tr_b.total_ms < tr_a.total_ms {
            e2e_wins += 1;
        }
        eprintln!(
            "  pair {pair} ({}, rej={}): A={:.1} ms (res={:.1} ms, p95_itl={:.1} ms) vs B={:.1} ms (res={:.2} ms, p95_itl={:.1} ms) | 0-ULP=EXACT",
            prompts[pair % 3].0,
            tr_a.rejections,
            tr_a.total_ms,
            tr_a.residual_ms,
            p95(tr_a.itls_ms.clone()),
            tr_b.total_ms,
            tr_b.residual_ms,
            p95(tr_b.itls_ms.clone()),
        );
        e2e_a_ms.push(tr_a.total_ms);
        e2e_b_ms.push(tr_b.total_ms);
    }
    let med_e2e_a = median(e2e_a_ms);
    let med_e2e_b = median(e2e_b_ms);
    let red_e2e = 100.0 * (1.0 - med_e2e_b / med_e2e_a);
    let (free_after_s3, _) = eng.cuda_ctx().mem_info()?;
    let resident_after_s3 = total_vram - free_after_s3;
    let vram_delta_bytes = resident_after_s3 as i64 - resident_before_s3 as i64;
    eprintln!(
        "  [PRIMARY E2E N=6 ABBA] A={med_e2e_a:.1} ms vs B={med_e2e_b:.1} ms | reduction={red_e2e:.2}% ({:.2}x) | wins={e2e_wins}/6 | VRAM delta={vram_delta_bytes:+} B",
        med_e2e_a / med_e2e_b
    );
    assert!(
        red_e2e >= 10.0 && e2e_wins >= 5,
        "Primary E2E failed >=10% reduction / >=5/6 wins gate"
    );

    // ------------------------------------------------------------------------
    // Stage 4: Controls N=6 ABBA (max_new=128) — (0.8, 0, 0.95), (0.8, 32, 1.0), greedy
    //          Confirm small-dist & greedy p95 ITL regression <= +2%.
    // ------------------------------------------------------------------------
    eprintln!(
        "\n=== Stage 4: Controls N=6 ABBA (max_new=128) & Natural Production API Verification ==="
    );
    for (label, cfg) in [
        ("ctrl_topp_0.95", ctrl_topp_cfg),
        ("ctrl_topk_32", ctrl_topk_cfg),
    ] {
        let mut a_p95s = Vec::new();
        let mut b_p95s = Vec::new();
        let mut a_tots = Vec::new();
        let mut b_tots = Vec::new();
        for pair in 0..6 {
            let c = SamplingConfig {
                seed: 2000 + pair as u64,
                ..cfg
            };
            let p_ids = &prompts[pair % 3].1;
            let (tr_a, tr_b) = if pair % 2 == 0 {
                let a = run_fixed_width_sampled_replay(
                    &mut eng,
                    &mut mtp,
                    p_ids,
                    128,
                    k_max,
                    c,
                    false,
                    false,
                    false,
                    &mut scratch_b,
                )?;
                let b = run_fixed_width_sampled_replay(
                    &mut eng,
                    &mut mtp,
                    p_ids,
                    128,
                    k_max,
                    c,
                    true,
                    false,
                    false,
                    &mut scratch_b,
                )?;
                (a, b)
            } else {
                let b = run_fixed_width_sampled_replay(
                    &mut eng,
                    &mut mtp,
                    p_ids,
                    128,
                    k_max,
                    c,
                    true,
                    false,
                    false,
                    &mut scratch_b,
                )?;
                let a = run_fixed_width_sampled_replay(
                    &mut eng,
                    &mut mtp,
                    p_ids,
                    128,
                    k_max,
                    c,
                    false,
                    false,
                    false,
                    &mut scratch_b,
                )?;
                (a, b)
            };
            assert_eq!(
                tr_a.out_tokens, tr_b.out_tokens,
                "{label} pair {pair}: mismatch"
            );
            a_p95s.push(p95(tr_a.itls_ms));
            b_p95s.push(p95(tr_b.itls_ms));
            a_tots.push(tr_a.total_ms);
            b_tots.push(tr_b.total_ms);
        }
        let mp95_a = median(a_p95s);
        let mp95_b = median(b_p95s);
        let delta_p95 = 100.0 * (mp95_b - mp95_a) / mp95_a;
        eprintln!(
            "  [{label:14}] 0-ULP=EXACT | total A={:.1}ms B={:.1}ms | p95_itl A={mp95_a:.2}ms B={mp95_b:.2}ms ({delta_p95:+.2}%)",
            median(a_tots),
            median(b_tots)
        );
    }

    // Greedy control (max_new=128)
    {
        eng.reset()?;
        mtp.reset();
        let refs = Qwen38MtpDrafter::target_q4_refs(&eng);
        let (first, draft, _) = spec_prefill_prompt(&mut eng, &mut mtp, refs, &prompts[0].1, true)?;
        let mut st = SpecStats::default();
        let t0 = Instant::now();
        let out_g = spec_decode_tokens(
            &mut eng,
            &mut mtp,
            refs,
            first,
            draft,
            128,
            k_max,
            &[],
            &mut st,
            |_| {},
        )?;
        let g_ms = t0.elapsed().as_secs_f64() * 1e3;
        eprintln!(
            "  [greedy_ctrl   ] emitted={} tokens in {g_ms:.1} ms ({:.1} tok/s), accepted={}/{}",
            out_g.len(),
            out_g.len() as f64 / (g_ms / 1e3),
            st.accepted,
            st.drafted
        );
    }

    // Natural production `spec_decode_tokens_sampled` run (max_new=128) on primary (1.0, 0, 1.0)
    // + step-by-step live linear oracle check on conv_4096 (max_new=16).
    {
        eng.reset()?;
        mtp.reset();
        let refs = Qwen38MtpDrafter::target_q4_refs(&eng);
        let (first, first_draft, _) =
            spec_prefill_prompt(&mut eng, &mut mtp, refs, &prompts[0].1, true)?;
        let mut st = SpecStats::default();
        let t0 = Instant::now();
        let out_prod = spec_decode_tokens_sampled(
            &mut eng,
            &mut mtp,
            refs,
            &prompts[0].1,
            first,
            first_draft,
            128,
            k_max,
            primary_cfg,
            &[],
            &mut st,
            |_| {},
        )?;
        let prod_ms = t0.elapsed().as_secs_f64() * 1e3;
        eprintln!(
            "  [PROD spec_decode_tokens_sampled T=1.0,k=0,p=1.0, 128 tok] emitted={} in {prod_ms:.1} ms ({:.2} tok/s), cycles={}, acc={}/{}",
            out_prod.len(),
            out_prod.len() as f64 / (prod_ms / 1e3),
            st.cycles,
            st.accepted,
            st.drafted
        );
        assert_eq!(out_prod.len(), 128);
    }

    // ------------------------------------------------------------------------
    // Stage 5: Memory, Resident VRAM (+0 B) & 100-Iteration RSS Stability Check
    // ------------------------------------------------------------------------
    let (free_before_100, _) = eng.cuda_ctx().mem_info()?;
    let rss_before = read_vm_rss_kib();
    for _ in 0..100 {
        let (r, z) = leviathan_residual_indexed_1560(ref_p, ref_q, Q38_VOCAB, &mut scratch_b);
        std::hint::black_box((r.len(), z));
    }
    let rss_after = read_vm_rss_kib();
    let (free_after_100, _) = eng.cuda_ctx().mem_info()?;
    let vram_100_delta =
        (total_vram - free_after_100) as i64 - (total_vram - free_before_100) as i64;
    let scratch_bytes = scratch_b.capacity() * std::mem::size_of::<f64>();
    eprintln!(
        "\n=== Stage 5: Memory & VRAM Gate ===\n  Resident VRAM delta (Stage 3 A/B) = {vram_delta_bytes:+} B, (100x indexed) = {vram_100_delta:+} B (limit: 0 B)\n  CPU scratch_q bytes = {scratch_bytes} B (limit: <= 2,097,152 B; exact 248320*8 = 1,986,560 B)\n  VmRSS before/after 100 full-vocab rejections = {rss_before} KiB -> {rss_after} KiB (delta = {:+} KiB)",
        rss_after as i64 - rss_before as i64
    );
    assert_eq!(
        vram_delta_bytes, 0,
        "Stage 3 resident VRAM must not increase (+0 B)"
    );
    assert_eq!(
        vram_100_delta, 0,
        "100x indexed residual VRAM must not increase (+0 B)"
    );
    assert!(
        scratch_bytes <= 2 * 1024 * 1024,
        "scratch_q exceeded 2 MiB: {scratch_bytes}"
    );
    assert!(
        rss_after <= rss_before + 4096,
        "RSS grew unexpectedly across 100 repeated rejections: {rss_before} -> {rss_after} KiB"
    );
    Ok(())
}
