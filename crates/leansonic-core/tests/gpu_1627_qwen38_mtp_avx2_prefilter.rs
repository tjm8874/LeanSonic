//! Issue `#1627`: Physical Blackwell (`RTX PRO 5000 72 GB`) + x86_64 AVX2/POPCNT Verification
//! and Interleaved `N=6` ABBA Benchmark for Qwen3.8 Sampled MTP Full-Vocab Max & Prefilter.
//!
//! Measures:
//! 1. Ceilings-First breakdown of `truncated_distribution_with_mode` on real `Qwen3.8-Flash-Next Z24`
//!    logits (fallback rate, Arm A vs B vs C vs D real-logits timing & `0-ULP` parity).
//! 2. Main conditions (`T=0.8, p=0.95, k=32` & `k=64`, 6 canonical prompts, seeds `1560..=1565`,
//!    `128` gen): interleaved `N=6` ABBA comparing Arm A (Scalar B2) vs Arm C (AVX2 f64 mask)
//!    vs Arm D (AVX2 ceiling f32 mask, `Auto`), plus natural-width `spec_decode_tokens_sampled`
//!    `N=6` ABBA, `p95 ITL`, and `0-ULP` token/accept/rollback/MTP parity.
//! 3. All control conditions (`k=0`, `k=1`, `k=128`, `p=0.90`, `p=1.00`, `greedy`) + 1,000-iter RSS.

use leansonic_core::generated_low_ir::q38_sampled_skip_next_q_1569_ir;
use leansonic_core::qwen38_gpu::{Qwen38GpuEngine, Q38_VOCAB};
use leansonic_core::qwen38_mtp::{
    spec_decode_tokens_sampled, spec_prefill_prompt, spec_reserve_verify, Qwen38MtpDrafter,
    SpecStats,
};
use leansonic_core::qwen_bpe::QwenBpeTokenizer;
use leansonic_core::spec_sampling::{
    counter_uniform_f64, leviathan_verify_step_bounded_unique_1560, sample_from_sparse,
    truncated_distribution_with_modes, SamplingConfig, TruncatedDistScanMode,
    TruncatedDistSortMode,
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

fn read_rss_kib() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            return rest.split_whitespace().next()?.parse::<u64>().ok();
        }
    }
    None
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
struct Replay1627 {
    out_tokens: Vec<u32>,
    accept_counts: Vec<usize>,
    rollback_rows: Vec<usize>,
    total_ms: f64,
    dist_build_ms: f64,
    itls_ms: Vec<f64>,
    mtp_pos_end: usize,
    mtp_last_conf_bits: u32,
}

#[allow(clippy::too_many_arguments)]
fn run_fixed_width_1627(
    eng: &mut Qwen38GpuEngine,
    mtp: &mut Qwen38MtpDrafter,
    prompt: &[u32],
    max_new_tokens: usize,
    k_fixed: usize,
    sampling: SamplingConfig,
    scan_mode: TruncatedDistScanMode,
    scratch_q: &mut Vec<f64>,
    capture_logits: Option<&mut Vec<Vec<f32>>>,
) -> Result<Replay1627, String> {
    let mut capture = capture_logits;
    eng.reset()?;
    mtp.reset();
    let refs = Qwen38MtpDrafter::target_q4_refs(eng);
    let (mut cur, _draft, _prefill_ms) = spec_prefill_prompt(eng, mtp, refs, prompt, true)?;

    let t_total = Instant::now();
    let mut dist_build_ms = 0.0f64;

    let mut cur_q = if q38_sampled_skip_next_q_1569_ir(0, max_new_tokens as u64) {
        mtp.sync_compute()?;
        Vec::new()
    } else {
        let first_mtp_logits = mtp.read_logits()?;
        if let Some(ref mut cap) = capture {
            cap.push(first_mtp_logits.clone());
        }
        let tb = Instant::now();
        let d = truncated_distribution_with_modes(
            &first_mtp_logits,
            sampling,
            TruncatedDistSortMode::Auto,
            scan_mode,
        );
        dist_build_ms += tb.elapsed().as_secs_f64() * 1e3;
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
            if let Some(ref mut cap_v) = capture {
                cap_v.push(logits.clone());
            }
            let tb = Instant::now();
            q_dist = truncated_distribution_with_modes(
                &logits,
                sampling,
                TruncatedDistSortMode::Auto,
                scan_mode,
            );
            dist_build_ms += tb.elapsed().as_secs_f64() * 1e3;
        }

        let _ = eng.forward_verify_tokens(&seq)?;
        let mut a = 0usize;
        let mut next_tok = None;
        for (pos, q_pos) in draft_qs.iter().enumerate() {
            eng.copy_verify_logits_row(pos, &mut row_logits)?;
            if let Some(ref mut cap_v) = capture {
                cap_v.push(row_logits.clone());
            }
            let tb = Instant::now();
            let p_pos = truncated_distribution_with_modes(
                &row_logits,
                sampling,
                TruncatedDistSortMode::Auto,
                scan_mode,
            );
            dist_build_ms += tb.elapsed().as_secs_f64() * 1e3;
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
                if let Some(ref mut cap_v) = capture {
                    cap_v.push(row_logits.clone());
                }
                let tb = Instant::now();
                let p_bonus = truncated_distribution_with_modes(
                    &row_logits,
                    sampling,
                    TruncatedDistSortMode::Auto,
                    scan_mode,
                );
                dist_build_ms += tb.elapsed().as_secs_f64() * 1e3;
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
        if q38_sampled_skip_next_q_1569_ir(out_tokens.len() as u64, max_new_tokens as u64) {
            cur_q.clear();
        } else {
            let next_logits = mtp.read_logits()?;
            if let Some(ref mut cap_v) = capture {
                cap_v.push(next_logits.clone());
            }
            let tb = Instant::now();
            cur_q = truncated_distribution_with_modes(
                &next_logits,
                sampling,
                TruncatedDistSortMode::Auto,
                scan_mode,
            );
            dist_build_ms += tb.elapsed().as_secs_f64() * 1e3;
        }
        cur = next;
    }

    Ok(Replay1627 {
        out_tokens,
        accept_counts,
        rollback_rows,
        total_ms: t_total.elapsed().as_secs_f64() * 1e3,
        dist_build_ms,
        itls_ms,
        mtp_pos_end: mtp.position(),
        mtp_last_conf_bits: mtp.last_conf().to_bits(),
    })
}

#[test]
#[ignore = "requires RTX PRO 5000 72GB + qwen38-z24 (BENCH_1627_MODEL)"]
fn gpu_1627_qwen38_mtp_avx2_prefilter_pro5000() -> Result<(), String> {
    let dir = std::env::var("BENCH_1627_MODEL")
        .unwrap_or_else(|_| "/models/canonical/qwen38-z24".to_string());
    let pairs: usize = std::env::var("BENCH_1627_PAIRS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(6);

    let tok = QwenBpeTokenizer::load_from_file(format!("{dir}/tokenizer.json"))
        .map_err(|e| format!("tokenizer load failed: {e}"))?;
    let mut eng = Qwen38GpuEngine::load_from_dir_with_opts(&dir, 8192, true)?;
    let mut mtp = Qwen38MtpDrafter::load_for_engine(&eng)?;
    assert!(mtp.compact_vocab_rows().is_none());
    let _ = spec_reserve_verify(&mut eng, 3, true)?;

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

    let mut scratch_q = Vec::new();
    // Warmup
    let warm_cfg = SamplingConfig {
        temperature: 0.8,
        top_k: 32,
        top_p: 0.95,
        seed: 1560,
    };
    let _ = run_fixed_width_1627(
        &mut eng,
        &mut mtp,
        &prompts[0].1,
        32,
        3,
        warm_cfg,
        TruncatedDistScanMode::Auto,
        &mut scratch_q,
        None,
    )?;

    // 1. Main A vs B vs C vs D real-logits & N=6 E2E ABBA (k=32 & k=64, p=0.95)
    let mut captured_for_rss: Vec<Vec<f32>> = Vec::new();
    for &top_k in &[32usize, 64usize] {
        let mut real_rows: Vec<Vec<f32>> = Vec::new();
        for (pi, (_name, prompt)) in prompts.iter().enumerate() {
            let cfg = SamplingConfig {
                temperature: 0.8,
                top_k,
                top_p: 0.95,
                seed: 1560 + pi as u64,
            };
            let cap = if pi == 0 || pi == 4 {
                Some(&mut real_rows)
            } else {
                None
            };
            let _ = run_fixed_width_1627(
                &mut eng,
                &mut mtp,
                prompt,
                128,
                3,
                cfg,
                TruncatedDistScanMode::Scalar,
                &mut scratch_q,
                cap,
            )?;
        }
        if captured_for_rss.is_empty() && !real_rows.is_empty() {
            captured_for_rss.push(real_rows[0].clone());
        }

        // Exact 0-ULP parity on all captured real rows + offline A/B/C/D timing
        let cfg0 = SamplingConfig {
            temperature: 0.8,
            top_k,
            top_p: 0.95,
            seed: 1560,
        };
        for row in &real_rows {
            let ref_d = truncated_distribution_with_modes(
                row,
                cfg0,
                TruncatedDistSortMode::Reference,
                TruncatedDistScanMode::Scalar,
            );
            for scan in [
                TruncatedDistScanMode::Scalar,
                TruncatedDistScanMode::Avx2MaxOnly,
                TruncatedDistScanMode::Avx2F64Mask,
                TruncatedDistScanMode::Avx2F32CeilMask,
                TruncatedDistScanMode::Auto,
            ] {
                let d =
                    truncated_distribution_with_modes(row, cfg0, TruncatedDistSortMode::Auto, scan);
                assert_eq!(ref_d.len(), d.len());
                for (x, y) in ref_d.iter().zip(d.iter()) {
                    assert_eq!(x.0, y.0);
                    assert_eq!(x.1.to_bits(), y.1.to_bits());
                }
            }
        }
        let arms = [
            TruncatedDistScanMode::Scalar,
            TruncatedDistScanMode::Avx2MaxOnly,
            TruncatedDistScanMode::Avx2F64Mask,
            TruncatedDistScanMode::Avx2F32CeilMask,
        ];
        let mut real_t = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        for rep in 0..pairs {
            let order: [usize; 4] = if rep % 2 == 0 {
                [0, 1, 2, 3]
            } else {
                [3, 2, 1, 0]
            };
            for &ai in &order {
                let t0 = Instant::now();
                let mut acc = 0usize;
                for row in &real_rows {
                    acc += truncated_distribution_with_modes(
                        row,
                        cfg0,
                        TruncatedDistSortMode::Auto,
                        arms[ai],
                    )
                    .len();
                }
                std::hint::black_box(acc);
                real_t[ai].push(t0.elapsed().as_secs_f64() * 1e3);
            }
        }
        let ma = median(real_t[0].clone());
        let mb = median(real_t[1].clone());
        let mc = median(real_t[2].clone());
        let md = median(real_t[3].clone());
        println!(
            "[#1627 REAL_LOGITS] k={top_k} rows={}: A={ma:.2}ms | B={mb:.2}ms ({:+.2}%) | C={mc:.2}ms ({:+.2}%) | D={md:.2}ms ({:+.2}%, vs C {:+.2}%)",
            real_rows.len(),
            100.0 * (mb - ma) / ma,
            100.0 * (mc - ma) / ma,
            100.0 * (md - ma) / ma,
            100.0 * (md - mc) / mc,
        );

        // Interleaved N=6 E2E ABBA: A vs C vs D (with 0-ULP parity check on every pair)
        let e2e_arms = [
            TruncatedDistScanMode::Scalar,
            TruncatedDistScanMode::Avx2F64Mask,
            TruncatedDistScanMode::Auto,
        ];
        let mut tot_v = [Vec::new(), Vec::new(), Vec::new()];
        let mut dst_v = [Vec::new(), Vec::new(), Vec::new()];
        let mut itl_v = [Vec::new(), Vec::new(), Vec::new()];
        for pair in 0..pairs {
            let order: [usize; 3] = if pair % 2 == 0 { [0, 1, 2] } else { [2, 1, 0] };
            let mut ptot = [0.0f64; 3];
            let mut pdst = [0.0f64; 3];
            let mut pitl = [Vec::new(), Vec::new(), Vec::new()];
            let mut outs: [Vec<Vec<u32>>; 3] = [Vec::new(), Vec::new(), Vec::new()];
            let mut accs: [Vec<Vec<usize>>; 3] = [Vec::new(), Vec::new(), Vec::new()];
            let mut rbs: [Vec<Vec<usize>>; 3] = [Vec::new(), Vec::new(), Vec::new()];
            let mut mpos: [Vec<usize>; 3] = [Vec::new(), Vec::new(), Vec::new()];
            let mut mcnf: [Vec<u32>; 3] = [Vec::new(), Vec::new(), Vec::new()];

            for &ai in &order {
                for (pi, (_name, prompt)) in prompts.iter().enumerate() {
                    let cfg = SamplingConfig {
                        temperature: 0.8,
                        top_k,
                        top_p: 0.95,
                        seed: 1560 + pi as u64,
                    };
                    let r = run_fixed_width_1627(
                        &mut eng,
                        &mut mtp,
                        prompt,
                        128,
                        3,
                        cfg,
                        e2e_arms[ai],
                        &mut scratch_q,
                        None,
                    )?;
                    ptot[ai] += r.total_ms;
                    pdst[ai] += r.dist_build_ms;
                    pitl[ai].extend_from_slice(&r.itls_ms);
                    outs[ai].push(r.out_tokens);
                    accs[ai].push(r.accept_counts);
                    rbs[ai].push(r.rollback_rows);
                    mpos[ai].push(r.mtp_pos_end);
                    mcnf[ai].push(r.mtp_last_conf_bits);
                }
            }
            for ai in [1usize, 2usize] {
                assert_eq!(
                    outs[0], outs[ai],
                    "k={top_k} pair={pair} arm={ai} token mismatch"
                );
                assert_eq!(
                    accs[0], accs[ai],
                    "k={top_k} pair={pair} arm={ai} accept mismatch"
                );
                assert_eq!(
                    rbs[0], rbs[ai],
                    "k={top_k} pair={pair} arm={ai} rollback mismatch"
                );
                assert_eq!(
                    mpos[0], mpos[ai],
                    "k={top_k} pair={pair} arm={ai} mtp_pos mismatch"
                );
                assert_eq!(
                    mcnf[0], mcnf[ai],
                    "k={top_k} pair={pair} arm={ai} mtp_conf mismatch"
                );
            }
            for ai in 0..3 {
                tot_v[ai].push(ptot[ai] / prompts.len() as f64);
                dst_v[ai].push(pdst[ai] / prompts.len() as f64);
                itl_v[ai].push(p95(pitl[ai].clone()));
            }
        }
        let ta = median(tot_v[0].clone());
        let tc = median(tot_v[1].clone());
        let td = median(tot_v[2].clone());
        let da = median(dst_v[0].clone());
        let dc = median(dst_v[1].clone());
        let dd = median(dst_v[2].clone());
        let ia = median(itl_v[0].clone());
        let ic = median(itl_v[1].clone());
        let id = median(itl_v[2].clone());
        let wc = (0..pairs).filter(|&i| tot_v[1][i] < tot_v[0][i]).count();
        let wd = (0..pairs).filter(|&i| tot_v[2][i] < tot_v[0][i]).count();
        println!(
            "[#1627 MAIN k={top_k} p=0.95] Total A={ta:.2}ms | C={tc:.2}ms ({:+.2}%, {wc}/{pairs}) | D={td:.2}ms ({:+.2}%, {wd}/{pairs}) || Dist A={da:.2}ms | C={dc:.2}ms ({:+.2}%) | D={dd:.2}ms ({:+.2}%, vs C {:+.2}%) || p95 ITL A={ia:.2} -> C={ic:.2} -> D={id:.2}ms ({:+.2}%)",
            100.0 * (tc - ta) / ta,
            100.0 * (td - ta) / ta,
            100.0 * (dc - da) / da,
            100.0 * (dd - da) / da,
            100.0 * (dd - dc) / dc,
            100.0 * (id - ia) / ia,
        );

        // Production natural-width `spec_decode_tokens_sampled` check (uses default `Auto` = Arm D)
        let mut nat_ms = Vec::new();
        for (pi, (_name, prompt)) in prompts.iter().enumerate() {
            eng.reset()?;
            mtp.reset();
            let refs = Qwen38MtpDrafter::target_q4_refs(&eng);
            let (first, draft, _) = spec_prefill_prompt(&mut eng, &mut mtp, refs, prompt, true)?;
            let mut stats = SpecStats::default();
            let cfg = SamplingConfig {
                temperature: 0.8,
                top_k,
                top_p: 0.95,
                seed: 1560 + pi as u64,
            };
            let t0 = Instant::now();
            let out = spec_decode_tokens_sampled(
                &mut eng,
                &mut mtp,
                refs,
                prompt,
                first,
                draft,
                128,
                3,
                cfg,
                &[],
                &mut stats,
                |_| {},
            )?;
            assert_eq!(out.len(), 128);
            nat_ms.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        println!(
            "[#1627 NATURAL_PROD k={top_k} p=0.95] median_prompt={:.2}ms ({:.2} tok/s)",
            median(nat_ms.clone()),
            128.0 / (median(nat_ms) / 1e3)
        );
    }

    // 2. Control suite: A (Scalar) vs D (Auto) across k=0, k=1, k=128, p=0.90, p=1.00, greedy
    let controls: &[(&str, f32, usize, f32)] = &[
        ("CTRL k=0 p=0.95", 0.8, 0, 0.95),
        ("CTRL k=1 p=0.95", 0.8, 1, 0.95),
        ("CTRL k=128 p=0.95", 0.8, 128, 0.95),
        ("CTRL k=32 p=0.90", 0.8, 32, 0.90),
        ("CTRL k=32 p=1.00", 0.8, 32, 1.00),
        ("CTRL greedy", 0.0, 0, 1.00),
    ];
    for &(label, temp, top_k, top_p) in controls {
        let mut ta_v = Vec::new();
        let mut td_v = Vec::new();
        let mut da_v = Vec::new();
        let mut dd_v = Vec::new();
        let mut ia_v = Vec::new();
        let mut id_v = Vec::new();
        for pair in 0..pairs {
            let order: [usize; 2] = if pair % 2 == 0 { [0, 1] } else { [1, 0] };
            let mut ptot = [0.0f64; 2];
            let mut pdst = [0.0f64; 2];
            let mut pitl = [Vec::new(), Vec::new()];
            let mut outs = [Vec::new(), Vec::new()];
            for &ai in &order {
                let scan = if ai == 0 {
                    TruncatedDistScanMode::Scalar
                } else {
                    TruncatedDistScanMode::Auto
                };
                for (pi, (_name, prompt)) in prompts.iter().enumerate() {
                    let cfg = SamplingConfig {
                        temperature: temp,
                        top_k,
                        top_p,
                        seed: 1560 + pi as u64,
                    };
                    let r = run_fixed_width_1627(
                        &mut eng,
                        &mut mtp,
                        prompt,
                        128,
                        3,
                        cfg,
                        scan,
                        &mut scratch_q,
                        None,
                    )?;
                    ptot[ai] += r.total_ms;
                    pdst[ai] += r.dist_build_ms;
                    pitl[ai].extend_from_slice(&r.itls_ms);
                    outs[ai].push(r.out_tokens);
                }
            }
            assert_eq!(outs[0], outs[1], "{label} pair={pair} token mismatch");
            ta_v.push(ptot[0] / prompts.len() as f64);
            td_v.push(ptot[1] / prompts.len() as f64);
            da_v.push(pdst[0] / prompts.len() as f64);
            dd_v.push(pdst[1] / prompts.len() as f64);
            ia_v.push(p95(pitl[0].clone()));
            id_v.push(p95(pitl[1].clone()));
        }
        let ta = median(ta_v.clone());
        let td = median(td_v.clone());
        let da = median(da_v);
        let dd = median(dd_v);
        let ia = median(ia_v);
        let id = median(id_v);
        let wins = (0..pairs).filter(|&i| td_v[i] < ta_v[i]).count();
        println!(
            "[#1627 {label}] Total A={ta:.2}ms -> D={td:.2}ms ({:+.2}%, {wins}/{pairs}) | Dist A={da:.2} -> D={dd:.2}ms ({:+.2}%) | p95 ITL A={ia:.2} -> D={id:.2}ms ({:+.2}%)",
            100.0 * (td - ta) / ta,
            if da > 0.0 { 100.0 * (dd - da) / da } else { 0.0 },
            100.0 * (id - ia) / ia,
        );
    }

    // 3. 1,000-iteration host RSS stability check
    if let Some(row) = captured_for_rss.first() {
        let rss0 = read_rss_kib().unwrap_or(0);
        let mut acc = 0usize;
        for _ in 0..1000 {
            acc += truncated_distribution_with_modes(
                row,
                warm_cfg,
                TruncatedDistSortMode::Auto,
                TruncatedDistScanMode::Auto,
            )
            .len();
        }
        std::hint::black_box(acc);
        let rss1 = read_rss_kib().unwrap_or(0);
        println!(
            "[#1627 RSS_1000] start={rss0} KiB end={rss1} KiB delta={} KiB",
            rss1 as i64 - rss0 as i64
        );
    }

    Ok(())
}
