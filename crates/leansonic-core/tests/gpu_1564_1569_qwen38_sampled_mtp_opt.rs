//! Physical Blackwell GPU Verification & N=6 ABBA Benchmark for Issues `#1564` & `#1569`:
//! - `#1564` Path B (`select_nth_unstable_by` + sort prefix `k`, KEPT default ON after
//!   `-91.54%` real-logits sort / `-24.10%` 128-gen E2E / `6/6` wins on `RTX PRO 5000 72 GB`;
//!   Path C honestly reverted after `-8.76% < -20%` sort / `-4.04% < -5%` E2E).
//! - `#1569`: Skip unused `970 KiB` `mtp.read_logits` + `truncated_distribution` when
//!   remaining output budget == 1 (initial `max_new == 1` `-99.83%` `6/6` and tail
//!   `out.len() + 1 == max_new`).
//!
//! Run on RTX PRO 5000 72 GB (`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1`):
//! ```bash
//! LEANSONIC_Q38_MODEL=/models/canonical/qwen38-z24 \
//!   cargo test -p leansonic-core --release --test gpu_1564_1569_qwen38_sampled_mtp_opt \
//!   -- --ignored --nocapture
//! ```

use leansonic_core::generated_low_ir::q38_sampled_skip_next_q_1569_ir;
use leansonic_core::qwen38_gpu::{Qwen38GpuEngine, Q38_VOCAB};
use leansonic_core::qwen38_mtp::{
    spec_decode_tokens_sampled, spec_prefill_prompt, spec_reserve_verify, Qwen38MtpDrafter,
    SpecStats,
};
use leansonic_core::qwen_bpe::QwenBpeTokenizer;
use leansonic_core::spec_sampling::{
    counter_uniform_f64, leviathan_verify_step_bounded_unique_1560, sample_from_sparse,
    truncated_distribution_with_mode, SamplingConfig, TruncatedDistSortMode,
};
use std::time::Instant;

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
    assert!(!base.is_empty());
    let mut out = Vec::with_capacity(target_len);
    while out.len() < target_len {
        let need = target_len - out.len();
        out.extend_from_slice(&base[..need.min(base.len())]);
    }
    out
}

#[derive(Debug, Clone)]
struct ReplayResult {
    out_tokens: Vec<u32>,
    accept_counts: Vec<usize>,
    rollback_rows: Vec<usize>,
    total_ms: f64,
    dist_build_ms: f64,
    read_logits_calls: usize,
    dist_calls: usize,
    itls_ms: Vec<f64>,
    mtp_pos_end: usize,
    mtp_last_conf_bits: u32,
}

#[allow(clippy::too_many_arguments)]
fn run_fixed_width_replay(
    eng: &mut Qwen38GpuEngine,
    mtp: &mut Qwen38MtpDrafter,
    prompt: &[u32],
    max_new_tokens: usize,
    k_fixed: usize,
    sampling: SamplingConfig,
    sort_mode: TruncatedDistSortMode,
    enable_skip_1569: bool,
    scratch_q: &mut Vec<f64>,
) -> Result<ReplayResult, String> {
    eng.reset()?;
    mtp.reset();
    let refs = Qwen38MtpDrafter::target_q4_refs(eng);
    let (mut cur, _draft, _prefill_ms) = spec_prefill_prompt(eng, mtp, refs, prompt, true)?;

    let t_total = Instant::now();
    let mut read_logits_calls = 0usize;
    let mut dist_calls = 0usize;
    let mut dist_build_ms = 0.0f64;

    let mut cur_q = if enable_skip_1569 && q38_sampled_skip_next_q_1569_ir(0, max_new_tokens as u64)
    {
        mtp.sync_compute()?;
        Vec::new()
    } else {
        let first_mtp_logits = mtp.read_logits()?;
        read_logits_calls += 1;
        let t_b = Instant::now();
        let d = truncated_distribution_with_mode(&first_mtp_logits, sampling, sort_mode);
        dist_build_ms += t_b.elapsed().as_secs_f64() * 1e3;
        dist_calls += 1;
        d
    };

    let mut out_tokens = Vec::with_capacity(max_new_tokens + k_fixed + 1);
    let mut accept_counts = Vec::new();
    let mut rollback_rows = Vec::new();
    let mut itls_ms = Vec::new();
    let mut seq = Vec::with_capacity(k_fixed + 1);
    let mut draft_qs: Vec<Vec<(u32, f64)>> = Vec::with_capacity(k_fixed);
    let mut row_logits = vec![0.0f32; Q38_VOCAB];
    let mut step_counter: u64 = 0;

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
            let logits = mtp.read_logits()?;
            read_logits_calls += 1;
            let t_b = Instant::now();
            q_dist = truncated_distribution_with_mode(&logits, sampling, sort_mode);
            dist_build_ms += t_b.elapsed().as_secs_f64() * 1e3;
            dist_calls += 1;
        }

        let _ = eng.forward_verify_tokens(&seq)?;
        let mut a = 0usize;
        let mut next_tok = None;
        for (pos, q_pos) in draft_qs.iter().enumerate() {
            eng.copy_verify_logits_row(pos, &mut row_logits)?;
            let t_b = Instant::now();
            let p_pos = truncated_distribution_with_mode(&row_logits, sampling, sort_mode);
            dist_build_ms += t_b.elapsed().as_secs_f64() * 1e3;
            dist_calls += 1;
            let u_acc = counter_uniform_f64(sampling.seed, step_counter + pos as u64, 1);
            let u_res = counter_uniform_f64(sampling.seed, step_counter + pos as u64, 2);
            let (ok, emit) = leviathan_verify_step_bounded_unique_1560(
                &p_pos,
                q_pos,
                seq[pos + 1],
                u_acc,
                u_res,
                Q38_VOCAB,
                scratch_q,
            );
            if ok {
                a += 1;
            } else {
                next_tok = Some(emit);
                break;
            }
        }
        let next = match next_tok {
            Some(t) => t,
            None => {
                eng.copy_verify_logits_row(a, &mut row_logits)?;
                let t_b = Instant::now();
                let p_bonus = truncated_distribution_with_mode(&row_logits, sampling, sort_mode);
                dist_build_ms += t_b.elapsed().as_secs_f64() * 1e3;
                dist_calls += 1;
                let u_b = counter_uniform_f64(sampling.seed, step_counter + a as u64, 3);
                sample_from_sparse(&p_bonus, u_b).0
            }
        };

        accept_counts.push(a);
        let mut commit_row = a;
        let mut emitted = 0usize;
        for (idx, &tok) in seq[..=a].iter().enumerate() {
            if out_tokens.len() >= max_new_tokens {
                commit_row = idx.saturating_sub(1);
                break;
            }
            out_tokens.push(tok);
            emitted += 1;
        }
        rollback_rows.push(commit_row);
        eng.commit_or_rollback_verify_row(commit_row)?;
        step_counter = step_counter.saturating_add((commit_row + 1) as u64);

        let cyc_ms = t_cycle.elapsed().as_secs_f64() * 1e3;
        if emitted > 0 {
            itls_ms.push(cyc_ms / emitted as f64);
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
        if enable_skip_1569
            && q38_sampled_skip_next_q_1569_ir(out_tokens.len() as u64, max_new_tokens as u64)
        {
            cur_q.clear();
        } else {
            let next_logits = mtp.read_logits()?;
            read_logits_calls += 1;
            let t_b = Instant::now();
            cur_q = truncated_distribution_with_mode(&next_logits, sampling, sort_mode);
            dist_build_ms += t_b.elapsed().as_secs_f64() * 1e3;
            dist_calls += 1;
        }
        cur = next;
    }

    Ok(ReplayResult {
        out_tokens,
        accept_counts,
        rollback_rows,
        total_ms: t_total.elapsed().as_secs_f64() * 1e3,
        dist_build_ms,
        read_logits_calls,
        dist_calls,
        itls_ms,
        mtp_pos_end: mtp.position(),
        mtp_last_conf_bits: mtp.last_conf().to_bits(),
    })
}

#[test]
#[ignore = "requires RTX PRO 5000 72GB + qwen38-z24 (LEANSONIC_Q38_MODEL)"]
fn gpu_1564_1569_qwen38_sampled_mtp_opt_pro5000() -> Result<(), String> {
    let dir = std::env::var("LEANSONIC_Q38_MODEL")
        .unwrap_or_else(|_| "/models/canonical/qwen38-z24".to_string());
    let pairs: usize = std::env::var("Q38_1564_PAIRS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(6);
    let max_ctx = 8192usize;
    let k_max = 3usize;

    let tok = QwenBpeTokenizer::load_from_file(format!("{dir}/tokenizer.json"))
        .map_err(|e| format!("tokenizer load failed: {e}"))?;
    let mut eng = Qwen38GpuEngine::load_from_dir_with_opts(&dir, max_ctx, true)?;
    let mut mtp = Qwen38MtpDrafter::load_for_engine(&eng)?;
    assert!(mtp.compact_vocab_rows().is_none());
    let _ = spec_reserve_verify(&mut eng, k_max, true)?;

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

    let cfg_path_b = SamplingConfig {
        temperature: 0.8,
        top_k: 32,
        top_p: 1.0,
        seed: 1560,
    };
    let cfg_full_vocab = SamplingConfig {
        temperature: 1.0,
        top_k: 0,
        top_p: 1.0,
        seed: 1560,
    };
    let cfg_ctrl_topp = SamplingConfig {
        temperature: 0.8,
        top_k: 0,
        top_p: 0.95,
        seed: 1560,
    };
    let mut scratch_q = Vec::new();

    for p in [&prompts[0].1, &prompts[3].1] {
        let _ = run_fixed_width_replay(
            &mut eng,
            &mut mtp,
            p,
            16,
            k_max,
            cfg_path_b,
            TruncatedDistSortMode::Auto,
            true,
            &mut scratch_q,
        )?;
    }

    for (label, base_cfg) in [
        ("E2E_128_PathB_T0.8_k32_p1", cfg_path_b),
        ("E2E_128_Ctrl_T0.8_k0_p0.95", cfg_ctrl_topp),
    ] {
        let mut a_tot = Vec::new();
        let mut x_tot = Vec::new();
        let mut a_dist = Vec::new();
        let mut x_dist = Vec::new();
        let mut a_p95 = Vec::new();
        let mut x_p95 = Vec::new();
        let mut wins = 0usize;
        for pair in 0..pairs {
            let prompt = &prompts[pair % prompts.len()].1;
            let cfg = SamplingConfig {
                seed: 1560 + pair as u64,
                ..base_cfg
            };
            let (ra, rx) = if pair % 2 == 0 {
                let ra = run_fixed_width_replay(
                    &mut eng,
                    &mut mtp,
                    prompt,
                    128,
                    k_max,
                    cfg,
                    TruncatedDistSortMode::Reference,
                    false,
                    &mut scratch_q,
                )?;
                let rx = run_fixed_width_replay(
                    &mut eng,
                    &mut mtp,
                    prompt,
                    128,
                    k_max,
                    cfg,
                    TruncatedDistSortMode::Auto,
                    false,
                    &mut scratch_q,
                )?;
                (ra, rx)
            } else {
                let rx = run_fixed_width_replay(
                    &mut eng,
                    &mut mtp,
                    prompt,
                    128,
                    k_max,
                    cfg,
                    TruncatedDistSortMode::Auto,
                    false,
                    &mut scratch_q,
                )?;
                let ra = run_fixed_width_replay(
                    &mut eng,
                    &mut mtp,
                    prompt,
                    128,
                    k_max,
                    cfg,
                    TruncatedDistSortMode::Reference,
                    false,
                    &mut scratch_q,
                )?;
                (ra, rx)
            };
            assert_eq!(ra.out_tokens, rx.out_tokens);
            if rx.total_ms < ra.total_ms {
                wins += 1;
            }
            a_tot.push(ra.total_ms);
            x_tot.push(rx.total_ms);
            a_dist.push(ra.dist_build_ms);
            x_dist.push(rx.dist_build_ms);
            a_p95.push(p95(ra.itls_ms));
            x_p95.push(p95(rx.itls_ms));
        }
        let ma = median(a_tot);
        let mx = median(x_tot);
        let mda = median(a_dist);
        let mdx = median(x_dist);
        let mpa = median(a_p95);
        let mpx = median(x_p95);
        eprintln!(
            "[#1564 {label}] total A={ma:.2}ms B={mx:.2}ms ({:+.2}%) | dist A={mda:.2}ms B={mdx:.2}ms ({:+.2}%) | p95 A={mpa:.2}ms B={mpx:.2}ms ({:+.2}%) | wins={wins}/{pairs}",
            (mx - ma) / ma * 100.0,
            (mdx - mda) / mda * 100.0,
            if mpa > 0.0 { (mpx - mpa) / mpa * 100.0 } else { 0.0 },
        );
    }

    for &max_new in &[1usize, 2, 128] {
        let mut a_tot = Vec::new();
        let mut b_tot = Vec::new();
        let mut wins = 0usize;
        for pair in 0..pairs {
            let prompt = &prompts[pair % prompts.len()].1;
            let cfg = SamplingConfig {
                seed: 1560 + pair as u64,
                ..cfg_full_vocab
            };
            let ra = run_fixed_width_replay(
                &mut eng,
                &mut mtp,
                prompt,
                max_new,
                k_max,
                cfg,
                TruncatedDistSortMode::Auto,
                false,
                &mut scratch_q,
            )?;
            let rb = run_fixed_width_replay(
                &mut eng,
                &mut mtp,
                prompt,
                max_new,
                k_max,
                cfg,
                TruncatedDistSortMode::Auto,
                true,
                &mut scratch_q,
            )?;
            assert_eq!(ra.out_tokens, rb.out_tokens);
            assert_eq!(ra.accept_counts, rb.accept_counts);
            assert_eq!(ra.rollback_rows, rb.rollback_rows);
            assert_eq!(ra.mtp_pos_end, rb.mtp_pos_end);
            assert_eq!(ra.mtp_last_conf_bits, rb.mtp_last_conf_bits);
            assert!(
                rb.read_logits_calls == ra.read_logits_calls
                    || rb.read_logits_calls + 1 == ra.read_logits_calls
            );
            assert_eq!(
                ra.read_logits_calls - rb.read_logits_calls,
                ra.dist_calls - rb.dist_calls
            );
            if rb.total_ms < ra.total_ms {
                wins += 1;
            }
            a_tot.push(ra.total_ms);
            b_tot.push(rb.total_ms);
        }
        let ma = median(a_tot);
        let mb = median(b_tot);
        eprintln!(
            "[#1569 max_new={max_new:>3}] A={ma:.3}ms B={mb:.3}ms ({:+.2}%) | wins={wins}/{pairs}",
            (mb - ma) / ma * 100.0
        );
    }

    let refs = Qwen38MtpDrafter::target_q4_refs(&eng);
    eng.reset()?;
    mtp.reset();
    let (cur, draft, _) = spec_prefill_prompt(&mut eng, &mut mtp, refs, &prompts[0].1, true)?;
    let out1 = spec_decode_tokens_sampled(
        &mut eng,
        &mut mtp,
        refs,
        &prompts[0].1,
        cur,
        draft,
        1,
        k_max,
        cfg_full_vocab,
        &[],
        &mut SpecStats::default(),
        |_| {},
    )?;
    assert_eq!(out1, vec![cur]);
    Ok(())
}
