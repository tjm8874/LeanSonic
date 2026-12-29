//! Issue `#1637`: Physical Blackwell (`RTX PRO 5000 72 GB`) + Ryzen 9 9900X Verification,
//! Preceding Gate (Real-Logits Sort + 2-Row Critical Path + Diagnostics + 1,000-iter RSS)
//! and Natural-Width `AdaptiveGated` Interleaved ABBA Harness for Qwen3.8 Full-Vocab
//! Top-32-Bit 8-Bit LSD Radix Sort + Local Repair.

use leansonic_core::generated_low_ir::q38_sampled_skip_next_q_1569_ir;
use leansonic_core::qwen38_gpu::{Qwen38GpuEngine, Q38_VOCAB};
use leansonic_core::qwen38_mtp::{
    spec_decode_tokens_sampled, spec_prefill_prompt, spec_reserve_verify, Qwen38MtpDrafter,
    SpecStats,
};
use leansonic_core::qwen_bpe::QwenBpeTokenizer;
use leansonic_core::sha256::sha256_hex;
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

fn read_rss_kib() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            return rest.split_whitespace().next()?.parse::<u64>().ok();
        }
    }
    None
}

fn logits_sha256_hex(logits: &[f32]) -> String {
    let mut raw = Vec::with_capacity(logits.len() * 4);
    for &x in logits {
        raw.extend_from_slice(&x.to_le_bytes());
    }
    sha256_hex(&raw)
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

fn canonical_prompts(tok: &QwenBpeTokenizer) -> Vec<(&'static str, Vec<u32>)> {
    let conv_seed = "User: Explain how modern GPU memory hierarchies balance L2 cache residency, HBM bandwidth, and register pressure during autoregressive LLM decoding.\nAssistant: ";
    let code_seed = "```rust\npub fn compute_prefix_sums(counts: &[u32; 256]) -> [usize; 256] {\n    let mut out = [0usize; 256];\n    let mut acc = 0usize;\n    for i in 0..256 { out[i] = acc; acc += counts[i] as usize; }\n    out\n}\n```\n// Refactor and optimize the following module:\n";
    let json_seed = "{\"service\":\"inference-router\",\"region\":\"us-west\",\"nodes\":[{\"id\":1,\"gpu\":\"blackwell\",\"mem_gb\":72,\"active\":true},{\"id\":2,\"gpu\":\"blackwell\",\"mem_gb\":32,\"active\":true}],\"metrics\":{\"ttft_ms\":14.2,\"itl_ms\":5.4}}\n";
    vec![
        ("conv_512", make_prompt_of_len(tok, conv_seed, 512)),
        ("code_512", make_prompt_of_len(tok, code_seed, 512)),
        ("json_512", make_prompt_of_len(tok, json_seed, 512)),
        ("conv_4096", make_prompt_of_len(tok, conv_seed, 4096)),
        ("code_4096", make_prompt_of_len(tok, code_seed, 4096)),
        ("json_4096", make_prompt_of_len(tok, json_seed, 4096)),
    ]
}

#[derive(Debug, Clone)]
struct FixedReplay1637 {
    out_tokens: Vec<u32>,
    accept_counts: Vec<usize>,
    rollback_rows: Vec<usize>,
    mtp_pos_end: usize,
    mtp_last_conf_bits: u32,
    final_logits_sha: String,
    total_ms: f64,
    dist_build_ms: f64,
}

#[allow(clippy::too_many_arguments)]
fn run_fixed_width_1637(
    eng: &mut Qwen38GpuEngine,
    mtp: &mut Qwen38MtpDrafter,
    prompt: &[u32],
    max_new_tokens: usize,
    k_fixed: usize,
    sampling: SamplingConfig,
    sort_mode: TruncatedDistSortMode,
    scratch_q: &mut Vec<f64>,
    mut capture_logits: Option<&mut Vec<Vec<f32>>>,
) -> Result<FixedReplay1637, String> {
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
        if let Some(ref mut cap) = capture_logits {
            cap.push(first_mtp_logits.clone());
        }
        let tb = Instant::now();
        let d = truncated_distribution_with_mode(&first_mtp_logits, sampling, sort_mode);
        dist_build_ms += tb.elapsed().as_secs_f64() * 1e3;
        d
    };

    let mut out_tokens = Vec::with_capacity(max_new_tokens + k_fixed + 1);
    let mut accept_counts = Vec::new();
    let mut rollback_rows = Vec::new();
    let mut seq = Vec::with_capacity(k_fixed + 1);
    let mut draft_qs: Vec<Vec<(u32, f64)>> = Vec::with_capacity(k_fixed);
    let mut row_logits = vec![0.0f32; Q38_VOCAB];
    let mut step_counter: u64 = 0;

    while out_tokens.len() < max_new_tokens {
        if out_tokens.len() + 1 >= max_new_tokens {
            out_tokens.push(cur);
            break;
        }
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
            if let Some(ref mut cap_v) = capture_logits {
                cap_v.push(logits.clone());
            }
            let tb = Instant::now();
            q_dist = truncated_distribution_with_mode(&logits, sampling, sort_mode);
            dist_build_ms += tb.elapsed().as_secs_f64() * 1e3;
        }

        let _ = eng.forward_verify_tokens(&seq)?;
        let mut a = 0usize;
        let mut next_tok = None;
        for (pos, q_pos) in draft_qs.iter().enumerate() {
            eng.copy_verify_logits_row(pos, &mut row_logits)?;
            if let Some(ref mut cap_v) = capture_logits {
                cap_v.push(row_logits.clone());
            }
            let tb = Instant::now();
            let p_pos = truncated_distribution_with_mode(&row_logits, sampling, sort_mode);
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
                if let Some(ref mut cap_v) = capture_logits {
                    cap_v.push(row_logits.clone());
                }
                let tb = Instant::now();
                let p_bonus = truncated_distribution_with_mode(&row_logits, sampling, sort_mode);
                dist_build_ms += tb.elapsed().as_secs_f64() * 1e3;
                let u_b = counter_uniform_f64(sampling.seed, step_counter + a as u64, 3);
                sample_from_sparse(&p_bonus, u_b).0
            }
        };

        accept_counts.push(a);
        let mut commit_row = a;
        for (idx, &tok) in seq[..=a].iter().enumerate() {
            if out_tokens.len() >= max_new_tokens {
                commit_row = idx.saturating_sub(1);
                break;
            }
            out_tokens.push(tok);
        }
        rollback_rows.push(commit_row);
        eng.commit_or_rollback_verify_row(commit_row)?;
        step_counter = step_counter.saturating_add((commit_row + 1) as u64);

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
            if let Some(ref mut cap_v) = capture_logits {
                cap_v.push(next_logits.clone());
            }
            let tb = Instant::now();
            cur_q = truncated_distribution_with_mode(&next_logits, sampling, sort_mode);
            dist_build_ms += tb.elapsed().as_secs_f64() * 1e3;
        }
        cur = next;
    }

    let total_ms = t_total.elapsed().as_secs_f64() * 1e3;
    let final_logits_sha = logits_sha256_hex(&row_logits);
    Ok(FixedReplay1637 {
        out_tokens,
        accept_counts,
        rollback_rows,
        mtp_pos_end: mtp.position(),
        mtp_last_conf_bits: mtp.last_conf().to_bits(),
        final_logits_sha,
        total_ms,
        dist_build_ms,
    })
}

fn build_cands_from_logits(logits: &[f32], temp: f32) -> Vec<(u32, f64)> {
    let max_l = logits
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, |a, b| if b > a { b } else { a });
    let max_l_f64 = max_l as f64;
    let inv_t = 1.0 / (temp as f64);
    let mut cands = Vec::with_capacity(logits.len());
    for (i, &v) in logits.iter().enumerate() {
        let v_f64 = v as f64;
        if v_f64.is_finite() {
            let w = ((v_f64 - max_l_f64) * inv_t).exp();
            if w > 0.0 && w.is_finite() {
                cands.push((i as u32, w));
            }
        }
    }
    cands
}

#[test]
#[ignore = "requires RTX PRO 5000 72GB + qwen38-z24"]
fn gpu_1637_preceding_gate_and_fixed_parity() -> Result<(), String> {
    let model_dir = std::env::var("BENCH_1637_MODEL")
        .unwrap_or_else(|_| "/models/canonical/qwen38-z24".to_string());
    let tok = QwenBpeTokenizer::load_from_file(std::path::Path::new(&format!(
        "{model_dir}/tokenizer.json"
    )))
    .map_err(|e| format!("tok load: {e}"))?;

    let mut eng = Qwen38GpuEngine::load_from_dir_with_opts(&model_dir, 8192, true)?;
    let mut mtp = Qwen38MtpDrafter::load_for_engine(&eng)?;
    assert!(mtp.compact_vocab_rows().is_none());
    let _ = spec_reserve_verify(&mut eng, 3, true)?;

    let prompts = canonical_prompts(&tok);
    let cfg = SamplingConfig {
        temperature: 1.0,
        top_k: 0,
        top_p: 1.0,
        seed: 1560,
    };
    let mut scratch_q = Vec::new();
    let mut captured: Vec<Vec<f32>> = Vec::new();

    // 1. Fixed-width k=3 0-ULP parity on conv_512 and code_4096 + real logit row capture (>= 64 rows)
    for idx in [0usize, 4] {
        let (label, ref prompt) = prompts[idx];
        let mut cap_a = Vec::new();
        let ra = run_fixed_width_1637(
            &mut eng,
            &mut mtp,
            prompt,
            32,
            3,
            cfg,
            TruncatedDistSortMode::Reference,
            &mut scratch_q,
            Some(&mut cap_a),
        )?;
        let rb = run_fixed_width_1637(
            &mut eng,
            &mut mtp,
            prompt,
            32,
            3,
            cfg,
            TruncatedDistSortMode::Auto,
            &mut scratch_q,
            None,
        )?;
        assert_eq!(ra.out_tokens, rb.out_tokens, "{label}: out_tokens mismatch");
        assert_eq!(
            ra.accept_counts, rb.accept_counts,
            "{label}: accept_counts mismatch"
        );
        assert_eq!(
            ra.rollback_rows, rb.rollback_rows,
            "{label}: rollback_rows mismatch"
        );
        assert_eq!(
            ra.mtp_pos_end, rb.mtp_pos_end,
            "{label}: mtp_pos_end mismatch"
        );
        assert_eq!(
            ra.mtp_last_conf_bits, rb.mtp_last_conf_bits,
            "{label}: mtp_last_conf_bits mismatch"
        );
        assert_eq!(
            ra.final_logits_sha, rb.final_logits_sha,
            "{label}: final_logits_sha mismatch"
        );
        println!(
            "FIXED_PARITY_1637 wl={label} rows={} total_A={:.2}ms total_B={:.2}ms dist_A={:.2}ms dist_B={:.2}ms 0ULP=PASS",
            cap_a.len(),
            ra.total_ms,
            rb.total_ms,
            ra.dist_build_ms,
            rb.dist_build_ms,
        );
        captured.extend(cap_a.into_iter().take(32));
    }
    assert!(
        captured.len() >= 32,
        "need >= 32 real logit rows, got {}",
        captured.len()
    );
    let n_rows = captured.len();

    // 2. Real-logits distribution diagnostics (passes, fallback rate, conflict runs, repaired items)
    let mut fallbacks = 0usize;
    let mut total_passes = 0usize;
    let mut total_repaired_elems = 0usize;
    let mut max_run_len = 0usize;
    let mut active_rows = 0usize;
    for row in &captured {
        let cands = build_cands_from_logits(row, 1.0);
        if cands.len() != Q38_VOCAB {
            fallbacks += 1;
            continue;
        }
        let mut counts = [[0u32; 256]; 4];
        for &(_, w) in &cands {
            let k = !((w.to_bits() >> 32) as u32);
            counts[0][(k & 0xFF) as usize] += 1;
            counts[1][((k >> 8) & 0xFF) as usize] += 1;
            counts[2][((k >> 16) & 0xFF) as usize] += 1;
            counts[3][((k >> 24) & 0xFF) as usize] += 1;
        }
        let max_lsb = *counts[0].iter().max().unwrap_or(&0) as usize;
        if max_lsb * 2 >= cands.len() {
            fallbacks += 1;
            continue;
        }
        active_rows += 1;
        for hist in &counts {
            let mx = *hist.iter().max().unwrap_or(&0) as usize;
            if mx < cands.len() {
                total_passes += 1;
            }
        }
        // Measure equal-top32-key conflict runs & inversion-triggered repaired elements
        let mut key_sorted = cands.clone();
        key_sorted.sort_by_key(|&(_, w)| !((w.to_bits() >> 32) as u32));
        let mut i = 0usize;
        while i < key_sorted.len() {
            let k = key_sorted[i].1.to_bits() >> 32;
            let mut end = i + 1;
            let mut has_inv = false;
            while end < key_sorted.len() && (key_sorted[end].1.to_bits() >> 32) == k {
                if key_sorted[end].1.to_bits() > key_sorted[end - 1].1.to_bits() {
                    has_inv = true;
                }
                end += 1;
            }
            let rlen = end - i;
            if rlen > max_run_len {
                max_run_len = rlen;
            }
            if has_inv {
                total_repaired_elems += rlen;
            }
            i = end;
        }
    }
    println!(
        "DIAG_1637 rows={n_rows} active={active_rows} fallbacks={fallbacks} avg_passes={:.2} avg_repaired_elems={:.1} max_conflict_run={max_run_len}",
        if active_rows > 0 { total_passes as f64 / active_rows as f64 } else { 0.0 },
        if active_rows > 0 { total_repaired_elems as f64 / active_rows as f64 } else { 0.0 },
    );

    // 3. Verify 0-ULP on ALL captured real logit rows (ID, f64 bits, CDF draws)
    for (ri, row) in captured.iter().enumerate() {
        let da = truncated_distribution_with_mode(row, cfg, TruncatedDistSortMode::Reference);
        let db = truncated_distribution_with_mode(row, cfg, TruncatedDistSortMode::Auto);
        assert_eq!(da.len(), db.len(), "row {ri}: len mismatch");
        for (k, (&(ia, pa), &(ib, pb))) in da.iter().zip(db.iter()).enumerate() {
            assert_eq!(ia, ib, "row {ri} rank {k}: id mismatch");
            assert_eq!(
                pa.to_bits(),
                pb.to_bits(),
                "row {ri} rank {k}: bits mismatch"
            );
        }
        for u in [1e-12, 0.1, 0.5, 0.9, 0.999999] {
            let sa = sample_from_sparse(&da, u);
            let sb = sample_from_sparse(&db, u);
            assert_eq!(sa.0, sb.0);
            assert_eq!(sa.1.to_bits(), sb.1.to_bits());
        }
    }
    println!("REAL_LOGITS_0ULP_1637 rows={n_rows} status=PASS");

    // 4. Preceding Gate: Interleaved N=6 ABBA on real logit rows
    //    (a) Full `truncated_distribution_with_mode` (1-thread sum)
    //    (b) 2-row parallel critical path (`std::thread::scope`, modeling #1596)
    let mut seq_a = Vec::new();
    let mut seq_b = Vec::new();
    let mut par2_a = Vec::new();
    let mut par2_b = Vec::new();
    let n_abba = 6usize;
    for p in 0..n_abba {
        let order = if p % 2 == 0 {
            [
                TruncatedDistSortMode::Reference,
                TruncatedDistSortMode::Auto,
            ]
        } else {
            [
                TruncatedDistSortMode::Auto,
                TruncatedDistSortMode::Reference,
            ]
        };
        for mode in order {
            let t0 = Instant::now();
            let mut acc_id = 0u64;
            for row in &captured {
                let d = truncated_distribution_with_mode(row, cfg, mode);
                acc_id = acc_id.wrapping_add(d[0].0 as u64);
            }
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            std::hint::black_box(acc_id);
            if mode == TruncatedDistSortMode::Reference {
                seq_a.push(ms);
            } else {
                seq_b.push(ms);
            }

            // 2-row parallel critical path across pairs of rows
            let t1 = Instant::now();
            let mut acc2 = 0u64;
            for pair in captured.chunks_exact(2) {
                let (d0, d1) = std::thread::scope(|s| {
                    let h0 = s.spawn(|| truncated_distribution_with_mode(&pair[0], cfg, mode));
                    let d1 = truncated_distribution_with_mode(&pair[1], cfg, mode);
                    let d0 = h0.join().unwrap();
                    (d0, d1)
                });
                acc2 = acc2.wrapping_add(d0[0].0 as u64 ^ d1[0].0 as u64);
            }
            let ms2 = t1.elapsed().as_secs_f64() * 1e3;
            std::hint::black_box(acc2);
            if mode == TruncatedDistSortMode::Reference {
                par2_a.push(ms2);
            } else {
                par2_b.push(ms2);
            }
        }
    }
    let med_seq_a = median(seq_a);
    let med_seq_b = median(seq_b);
    let med_par2_a = median(par2_a);
    let med_par2_b = median(par2_b);
    println!(
        "PRECEDING_GATE_1637 rows={n_rows} seq_A={med_seq_a:.3}ms seq_B={med_seq_b:.3}ms seq_delta={:+.2}% (per_row_A={:.3}ms per_row_B={:.3}ms) par2_crit_A={med_par2_a:.3}ms par2_crit_B={med_par2_b:.3}ms par2_delta={:+.2}%",
        (med_seq_b / med_seq_a - 1.0) * 100.0,
        med_seq_a / n_rows as f64,
        med_seq_b / n_rows as f64,
        (med_par2_b / med_par2_a - 1.0) * 100.0,
    );

    // 5. 1,000-iteration RSS stability check on real full-vocab row
    let rss_before = read_rss_kib().unwrap_or(0);
    let mut rss_mid = rss_before;
    for iter in 0..1000usize {
        let d = truncated_distribution_with_mode(
            &captured[iter % n_rows],
            cfg,
            TruncatedDistSortMode::Auto,
        );
        std::hint::black_box(d[0].0);
        if iter == 100 {
            rss_mid = read_rss_kib().unwrap_or(0);
        }
    }
    let rss_after = read_rss_kib().unwrap_or(0);
    println!(
        "RSS_1000_1637 before_kib={rss_before} after100_kib={rss_mid} after1000_kib={rss_after} delta_100_to_1000_kib={}",
        rss_after as i64 - rss_mid as i64
    );
    Ok(())
}

#[test]
#[ignore = "requires RTX PRO 5000 72GB + qwen38-z24"]
fn gpu_1637_e2e_natural_adaptive_session() -> Result<(), String> {
    let model_dir = std::env::var("BENCH_1637_MODEL")
        .unwrap_or_else(|_| "/models/canonical/qwen38-z24".to_string());
    let tag = std::env::var("BENCH_1637_TAG").unwrap_or_else(|_| "arm".to_string());
    let seed: u64 = std::env::var("BENCH_1637_SEED")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1560);

    let tok = QwenBpeTokenizer::load_from_file(std::path::Path::new(&format!(
        "{model_dir}/tokenizer.json"
    )))
    .map_err(|e| format!("tok load: {e}"))?;

    let mut eng = Qwen38GpuEngine::load_from_dir_with_opts(&model_dir, 8192, true)?;
    let mut mtp = Qwen38MtpDrafter::load_for_engine(&eng)?;
    assert!(mtp.compact_vocab_rows().is_none());
    let _ = spec_reserve_verify(&mut eng, 3, true)?;
    let refs = Qwen38MtpDrafter::target_q4_refs(&eng);
    let prompts = canonical_prompts(&tok);

    // Warmup
    {
        eng.reset()?;
        mtp.reset();
        let (first_tok, first_draft, _) =
            spec_prefill_prompt(&mut eng, &mut mtp, refs, &prompts[0].1, true)?;
        let mut st = SpecStats::default();
        let _ = spec_decode_tokens_sampled(
            &mut eng,
            &mut mtp,
            refs,
            &prompts[0].1,
            first_tok,
            first_draft,
            8,
            3,
            SamplingConfig {
                temperature: 1.0,
                top_k: 0,
                top_p: 1.0,
                seed,
            },
            &[],
            &mut st,
            |_| {},
        )?;
    }

    let mut jobs: Vec<(&str, &[u32], usize, SamplingConfig)> = Vec::new();
    let main_cfg = SamplingConfig {
        temperature: 1.0,
        top_k: 0,
        top_p: 1.0,
        seed,
    };
    for (name, p) in &prompts {
        jobs.push((name, p.as_slice(), 128, main_cfg));
    }
    // Control suite on conv_512
    jobs.push((
        "ctrl_k32_p95",
        prompts[0].1.as_slice(),
        128,
        SamplingConfig {
            temperature: 0.8,
            top_k: 32,
            top_p: 0.95,
            seed,
        },
    ));
    jobs.push((
        "ctrl_k64_p95",
        prompts[0].1.as_slice(),
        128,
        SamplingConfig {
            temperature: 0.8,
            top_k: 64,
            top_p: 0.95,
            seed,
        },
    ));
    jobs.push((
        "ctrl_k0_p95",
        prompts[0].1.as_slice(),
        128,
        SamplingConfig {
            temperature: 1.0,
            top_k: 0,
            top_p: 0.95,
            seed,
        },
    ));
    jobs.push((
        "ctrl_greedy",
        prompts[0].1.as_slice(),
        128,
        SamplingConfig {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            seed,
        },
    ));
    jobs.push(("ctrl_short16", prompts[0].1.as_slice(), 16, main_cfg));

    let mut row_logits = vec![0.0f32; Q38_VOCAB];
    for (label, prompt, max_new, cfg) in jobs {
        eng.reset()?;
        mtp.reset();
        let (first_tok, first_draft, _) =
            spec_prefill_prompt(&mut eng, &mut mtp, refs, prompt, true)?;
        let mut st = SpecStats::default();
        let t0 = Instant::now();
        let mut last_ts = t0;
        let mut itls = Vec::with_capacity(max_new);
        let toks = spec_decode_tokens_sampled(
            &mut eng,
            &mut mtp,
            refs,
            prompt,
            first_tok,
            first_draft,
            max_new,
            3,
            cfg,
            &[],
            &mut st,
            |_| {
                let now = Instant::now();
                itls.push(now.duration_since(last_ts).as_secs_f64() * 1e3);
                last_ts = now;
            },
        )?;
        let e2e_ms = t0.elapsed().as_secs_f64() * 1e3;
        let tps = (toks.len() as f64) / (e2e_ms * 1e-3).max(1e-9);
        let _ = eng.copy_verify_logits_row(0, &mut row_logits);
        let lsha = logits_sha256_hex(&row_logits);
        let toks_csv: String = toks
            .iter()
            .map(|t| t.to_string())
            .collect::<Vec<_>>()
            .join(",");
        println!(
            "RESULT_1637 tag={tag} seed={seed} workload={label} n_tok={} e2e_ms={e2e_ms:.3} tps={tps:.3} p95_ms={:.3} logits_sha={lsha} toks=[{toks_csv}]",
            toks.len(),
            p95(itls),
        );
    }
    Ok(())
}

/// Deterministic natural-width `DraftPolicy` replay (`cycle_ms = NaN`, so adaptive confidence
/// gating varies `k ∈ {1, 2, 3}` naturally without wall-clock `Instant::now()` jitter) to verify
/// `100% 0-ULP` parity of `#1637` radix sort on natural-width paths as well as fixed-width `k=3`.
#[allow(clippy::too_many_arguments)]
fn run_natural_det_width_1637(
    eng: &mut Qwen38GpuEngine,
    mtp: &mut Qwen38MtpDrafter,
    prompt: &[u32],
    max_new_tokens: usize,
    k_max: usize,
    sampling: SamplingConfig,
    sort_mode: TruncatedDistSortMode,
    scratch_q: &mut Vec<f64>,
) -> Result<(FixedReplay1637, Vec<usize>), String> {
    use leansonic_core::qwen38_suffix_drafter::{CycleDrafts, DraftPolicy};
    use leansonic_core::spec_sampling::proposal_only_max_prob;

    eng.reset()?;
    mtp.reset();
    let refs = Qwen38MtpDrafter::target_q4_refs(eng);
    let (mut cur, _draft, _prefill_ms) = spec_prefill_prompt(eng, mtp, refs, prompt, true)?;
    let mut policy = DraftPolicy::new(k_max);

    let t_total = Instant::now();
    let mut dist_build_ms = 0.0f64;
    let first_mtp_logits = mtp.read_logits()?;
    let tb0 = Instant::now();
    let mut cur_q = truncated_distribution_with_mode(&first_mtp_logits, sampling, sort_mode);
    dist_build_ms += tb0.elapsed().as_secs_f64() * 1e3;

    let mut out_tokens = Vec::with_capacity(max_new_tokens + k_max + 1);
    let mut accept_counts = Vec::new();
    let mut rollback_rows = Vec::new();
    let mut widths = Vec::new();
    let mut seq = Vec::with_capacity(k_max + 1);
    let mut draft_qs: Vec<Vec<(u32, f64)>> = Vec::with_capacity(k_max);
    let mut row_logits = vec![0.0f32; Q38_VOCAB];
    let mut step_counter: u64 = 0;

    while out_tokens.len() < max_new_tokens {
        if out_tokens.len() + 1 >= max_new_tokens {
            out_tokens.push(cur);
            break;
        }
        let cap = (max_new_tokens - out_tokens.len() - 1).min(k_max);
        let q0 = mtp.position();
        seq.clear();
        seq.push(cur);
        draft_qs.clear();
        let mut drafts = CycleDrafts::default();

        let (mut tokens, mut p_all) = (1.0f64, 1.0f64);
        let mut q_dist = std::mem::take(&mut cur_q);
        let mut c = proposal_only_max_prob(&q_dist);
        loop {
            let k = drafts.mtp_confs.len() + 1;
            let p = policy.mtp_p(k - 1, c);
            if drafts.mtp_confs.len() >= cap || !policy.keep_mtp_draft(k, tokens, p_all * p) {
                break;
            }
            let u_d = counter_uniform_f64(sampling.seed, step_counter + (k - 1) as u64, 0);
            let (d, _) = sample_from_sparse(&q_dist, u_d);
            p_all *= p;
            tokens += p_all;
            seq.push(d);
            draft_qs.push(q_dist);
            drafts.mtp_confs.push(c);
            if k >= cap || !policy.keep_mtp_draft(k + 1, tokens, p_all * p) {
                break;
            }
            let hc_out = mtp.hc_out();
            let _ = mtp.step(hc_out, d, refs.0, refs.1)?;
            let logits = mtp.read_logits()?;
            let tb = Instant::now();
            q_dist = truncated_distribution_with_mode(&logits, sampling, sort_mode);
            dist_build_ms += tb.elapsed().as_secs_f64() * 1e3;
            c = proposal_only_max_prob(&q_dist);
        }
        widths.push(draft_qs.len());

        let _ = eng.forward_verify_tokens(&seq)?;
        let mut a = 0usize;
        let mut next_tok = None;
        for (pos, q_pos) in draft_qs.iter().enumerate() {
            eng.copy_verify_logits_row(pos, &mut row_logits)?;
            let tb = Instant::now();
            let p_pos = truncated_distribution_with_mode(&row_logits, sampling, sort_mode);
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
                let tb = Instant::now();
                let p_bonus = truncated_distribution_with_mode(&row_logits, sampling, sort_mode);
                dist_build_ms += tb.elapsed().as_secs_f64() * 1e3;
                let u_b = counter_uniform_f64(sampling.seed, step_counter + a as u64, 3);
                sample_from_sparse(&p_bonus, u_b).0
            }
        };

        accept_counts.push(a);
        let mut commit_row = a;
        for (idx, &tok) in seq[..=a].iter().enumerate() {
            if out_tokens.len() >= max_new_tokens {
                commit_row = idx.saturating_sub(1);
                break;
            }
            out_tokens.push(tok);
        }
        rollback_rows.push(commit_row);
        eng.commit_or_rollback_verify_row(commit_row)?;
        step_counter = step_counter.saturating_add((commit_row + 1) as u64);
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
            let tb = Instant::now();
            cur_q = truncated_distribution_with_mode(&next_logits, sampling, sort_mode);
            dist_build_ms += tb.elapsed().as_secs_f64() * 1e3;
        }
        policy.observe(&drafts, a, f64::NAN);
        cur = next;
    }

    let total_ms = t_total.elapsed().as_secs_f64() * 1e3;
    let final_logits_sha = logits_sha256_hex(&row_logits);
    Ok((
        FixedReplay1637 {
            out_tokens,
            accept_counts,
            rollback_rows,
            mtp_pos_end: mtp.position(),
            mtp_last_conf_bits: mtp.last_conf().to_bits(),
            final_logits_sha,
            total_ms,
            dist_build_ms,
        },
        widths,
    ))
}

#[test]
#[ignore = "requires RTX PRO 5000 72GB + qwen38-z24"]
fn gpu_1637_full_0ulp_fixed_and_natural_det() -> Result<(), String> {
    let model_dir = std::env::var("BENCH_1637_MODEL")
        .unwrap_or_else(|_| "/models/canonical/qwen38-z24".to_string());
    let tok = QwenBpeTokenizer::load_from_file(std::path::Path::new(&format!(
        "{model_dir}/tokenizer.json"
    )))
    .map_err(|e| format!("tok load: {e}"))?;
    let mut eng = Qwen38GpuEngine::load_from_dir_with_opts(&model_dir, 8192, true)?;
    let mut mtp = Qwen38MtpDrafter::load_for_engine(&eng)?;
    let _ = spec_reserve_verify(&mut eng, 3, true)?;
    let prompts = canonical_prompts(&tok);
    let mut scratch_q = Vec::new();

    for (pi, (label, prompt)) in prompts.iter().enumerate() {
        let cfg = SamplingConfig {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            seed: 1560 + pi as u64,
        };
        let fa = run_fixed_width_1637(
            &mut eng,
            &mut mtp,
            prompt,
            128,
            3,
            cfg,
            TruncatedDistSortMode::Reference,
            &mut scratch_q,
            None,
        )?;
        let fb = run_fixed_width_1637(
            &mut eng,
            &mut mtp,
            prompt,
            128,
            3,
            cfg,
            TruncatedDistSortMode::Auto,
            &mut scratch_q,
            None,
        )?;
        assert_eq!(fa.out_tokens, fb.out_tokens, "fixed {label}: tokens");
        assert_eq!(fa.accept_counts, fb.accept_counts, "fixed {label}: accept");
        assert_eq!(
            fa.rollback_rows, fb.rollback_rows,
            "fixed {label}: rollback"
        );
        assert_eq!(fa.mtp_pos_end, fb.mtp_pos_end, "fixed {label}: mtp_pos");
        assert_eq!(
            fa.mtp_last_conf_bits, fb.mtp_last_conf_bits,
            "fixed {label}: mtp_conf"
        );
        assert_eq!(
            fa.final_logits_sha, fb.final_logits_sha,
            "fixed {label}: logits_sha"
        );

        let (na, wa) = run_natural_det_width_1637(
            &mut eng,
            &mut mtp,
            prompt,
            128,
            3,
            cfg,
            TruncatedDistSortMode::Reference,
            &mut scratch_q,
        )?;
        let (nb, wb) = run_natural_det_width_1637(
            &mut eng,
            &mut mtp,
            prompt,
            128,
            3,
            cfg,
            TruncatedDistSortMode::Auto,
            &mut scratch_q,
        )?;
        assert_eq!(wa, wb, "nat_det {label}: draft widths");
        assert_eq!(na.out_tokens, nb.out_tokens, "nat_det {label}: tokens");
        assert_eq!(
            na.accept_counts, nb.accept_counts,
            "nat_det {label}: accept"
        );
        assert_eq!(
            na.rollback_rows, nb.rollback_rows,
            "nat_det {label}: rollback"
        );
        assert_eq!(na.mtp_pos_end, nb.mtp_pos_end, "nat_det {label}: mtp_pos");
        assert_eq!(
            na.mtp_last_conf_bits, nb.mtp_last_conf_bits,
            "nat_det {label}: mtp_conf"
        );
        assert_eq!(
            na.final_logits_sha, nb.final_logits_sha,
            "nat_det {label}: logits_sha"
        );
        println!(
            "FULL_0ULP_1637 wl={label} seed={} fixed_A={:.2}ms fixed_B={:.2}ms ({:+.2}%) nat_A={:.2}ms nat_B={:.2}ms ({:+.2}%) widths_min_max={}..{} 0ULP=PASS",
            cfg.seed,
            fa.total_ms,
            fb.total_ms,
            (fb.total_ms / fa.total_ms - 1.0) * 100.0,
            na.total_ms,
            nb.total_ms,
            (nb.total_ms / na.total_ms - 1.0) * 100.0,
            wa.iter().copied().min().unwrap_or(0),
            wa.iter().copied().max().unwrap_or(0),
        );
    }
    Ok(())
}
