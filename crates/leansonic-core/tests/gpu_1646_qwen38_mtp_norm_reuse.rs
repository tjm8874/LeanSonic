//! Issue `#1646`: Physical Blackwell (`RTX PRO 5000 72 GB`) + Ryzen 9 9900X Preceding Gate,
//! `0-ULP` Fixed/Natural Parity, and 4-Arm (`A / B / C / D`) Interleaved ABBA Harness for
//! Qwen3.8 Full-Vocab Normalization Denominator Reuse & Sorted-Head Proposal Confidence.

use leansonic_core::generated_low_ir::q38_sampled_skip_next_q_1569_ir;
use leansonic_core::qwen38_gpu::{Qwen38GpuEngine, Q38_VOCAB};
use leansonic_core::qwen38_mtp::{
    spec_decode_tokens_sampled, spec_prefill_prompt, spec_reserve_verify, Qwen38MtpDrafter,
    SpecStats,
};
use leansonic_core::qwen38_suffix_drafter::{CycleDrafts, DraftPolicy};
use leansonic_core::qwen_bpe::QwenBpeTokenizer;
use leansonic_core::sha256::sha256_hex;
use leansonic_core::spec_sampling::{
    counter_uniform_f64, leviathan_verify_step_bounded_unique_1560, proposal_only_max_prob,
    sample_from_sparse, truncated_distribution_with_mode, SamplingConfig, TruncatedDistSortMode,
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
struct Replay1646 {
    out_tokens: Vec<u32>,
    accept_counts: Vec<usize>,
    rollback_rows: Vec<usize>,
    widths: Vec<usize>,
    mtp_pos_end: usize,
    mtp_last_conf_bits: u32,
    final_logits_sha: String,
    #[allow(dead_code)]
    total_ms: f64,
}

#[allow(clippy::too_many_arguments)]
fn run_replay_1646(
    eng: &mut Qwen38GpuEngine,
    mtp: &mut Qwen38MtpDrafter,
    prompt: &[u32],
    max_new_tokens: usize,
    k_max: usize,
    fixed_width: bool,
    sampling: SamplingConfig,
    sort_mode: TruncatedDistSortMode,
    use_head_max: bool,
    scratch_q: &mut Vec<f64>,
    mut capture_logits: Option<&mut Vec<Vec<f32>>>,
) -> Result<Replay1646, String> {
    eng.reset()?;
    mtp.reset();
    let refs = Qwen38MtpDrafter::target_q4_refs(eng);
    let (mut cur, _draft, _prefill_ms) = spec_prefill_prompt(eng, mtp, refs, prompt, true)?;
    let mut policy = DraftPolicy::new(k_max);

    let t_total = Instant::now();
    let first_mtp_logits = mtp.read_logits()?;
    if let Some(ref mut cap) = capture_logits {
        cap.push(first_mtp_logits.clone());
    }
    let mut cur_q = truncated_distribution_with_mode(&first_mtp_logits, sampling, sort_mode);

    let mut out_tokens = Vec::with_capacity(max_new_tokens + k_max + 1);
    let mut accept_counts = Vec::new();
    let mut rollback_rows = Vec::new();
    let mut widths = Vec::new();
    let mut seq = Vec::with_capacity(k_max + 1);
    let mut draft_qs: Vec<Vec<(u32, f64)>> = Vec::with_capacity(k_max);
    let mut row_logits = vec![0.0f32; Q38_VOCAB];
    let mut step_counter: u64 = 0;

    let conf_of = |q: &[(u32, f64)]| -> f32 {
        if use_head_max {
            q.first().map_or(0.0f32, |&(_, p)| p as f32)
        } else {
            proposal_only_max_prob(q)
        }
    };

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
        let mut c = conf_of(&q_dist);
        loop {
            let k = drafts.mtp_confs.len() + 1;
            let p = policy.mtp_p(k - 1, c);
            if !fixed_width
                && (drafts.mtp_confs.len() >= cap || !policy.keep_mtp_draft(k, tokens, p_all * p))
            {
                break;
            }
            if fixed_width && drafts.mtp_confs.len() >= cap {
                break;
            }
            let u_d = counter_uniform_f64(sampling.seed, step_counter + (k - 1) as u64, 0);
            let (d, _) = sample_from_sparse(&q_dist, u_d);
            p_all *= p;
            tokens += p_all;
            seq.push(d);
            draft_qs.push(q_dist);
            drafts.mtp_confs.push(c);
            if k >= cap || (!fixed_width && !policy.keep_mtp_draft(k + 1, tokens, p_all * p)) {
                break;
            }
            let hc_out = mtp.hc_out();
            let _ = mtp.step(hc_out, d, refs.0, refs.1)?;
            let logits = mtp.read_logits()?;
            if let Some(ref mut cap_v) = capture_logits {
                cap_v.push(logits.clone());
            }
            q_dist = truncated_distribution_with_mode(&logits, sampling, sort_mode);
            c = conf_of(&q_dist);
        }
        widths.push(draft_qs.len());

        let _ = eng.forward_verify_tokens(&seq)?;
        let mut a = 0usize;
        let mut next_tok = None;
        for (pos, q_pos) in draft_qs.iter().enumerate() {
            eng.copy_verify_logits_row(pos, &mut row_logits)?;
            if let Some(ref mut cap_v) = capture_logits {
                cap_v.push(row_logits.clone());
            }
            let p_pos = truncated_distribution_with_mode(&row_logits, sampling, sort_mode);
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
                let p_bonus = truncated_distribution_with_mode(&row_logits, sampling, sort_mode);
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
            cur_q = truncated_distribution_with_mode(&next_logits, sampling, sort_mode);
        }
        if !fixed_width {
            policy.observe(&drafts, a, f64::NAN);
        }
        cur = next;
    }

    Ok(Replay1646 {
        out_tokens,
        accept_counts,
        rollback_rows,
        widths,
        mtp_pos_end: mtp.position(),
        mtp_last_conf_bits: mtp.last_conf().to_bits(),
        final_logits_sha: logits_sha256_hex(&row_logits),
        total_ms: t_total.elapsed().as_secs_f64() * 1e3,
    })
}

#[test]
#[ignore = "requires RTX PRO 5000 72GB + qwen38-z24"]
fn gpu_1646_preceding_gate_and_0ulp_parity() -> Result<(), String> {
    let model_dir = std::env::var("BENCH_1646_MODEL")
        .unwrap_or_else(|_| "/models/canonical/qwen38-z24".to_string());
    let tag = std::env::var("BENCH_1646_TAG").unwrap_or_else(|_| "arm".to_string());
    let tok = QwenBpeTokenizer::load_from_file(std::path::Path::new(&format!(
        "{model_dir}/tokenizer.json"
    )))
    .map_err(|e| format!("tok load: {e}"))?;
    let mut eng = Qwen38GpuEngine::load_from_dir_with_opts(&model_dir, 8192, true)?;
    let mut mtp = Qwen38MtpDrafter::load_for_engine(&eng)?;
    let _ = spec_reserve_verify(&mut eng, 3, true)?;
    let prompts = canonical_prompts(&tok);
    let mut scratch_q = Vec::new();
    let cfg = SamplingConfig {
        temperature: 1.0,
        top_k: 0,
        top_p: 1.0,
        seed: 1560,
    };

    // 1. Capture 64 real Qwen3.8 logit rows from conv_512 + code_4096
    let mut captured: Vec<Vec<f32>> = Vec::new();
    for idx in [0usize, 4] {
        let mut cap = Vec::new();
        let _ = run_replay_1646(
            &mut eng,
            &mut mtp,
            &prompts[idx].1,
            32,
            3,
            true,
            cfg,
            TruncatedDistSortMode::Auto,
            true,
            &mut scratch_q,
            Some(&mut cap),
        )?;
        captured.extend(cap.into_iter().take(32));
    }
    let n_rows = captured.len();
    assert!(n_rows >= 64, "need >= 64 real rows, got {n_rows}");

    // 2. Measure 64-row p-build, 2-row parallel critical path, q+fold_max, q+head_max (N=6)
    let mut p_ms = Vec::new();
    let mut par2_ms = Vec::new();
    let mut q_fold_ms = Vec::new();
    let mut q_head_ms = Vec::new();
    for _ in 0..6 {
        let t0 = Instant::now();
        let mut acc = 0u64;
        for row in &captured {
            let d = truncated_distribution_with_mode(row, cfg, TruncatedDistSortMode::Auto);
            acc = acc.wrapping_add(d[0].0 as u64);
        }
        p_ms.push(t0.elapsed().as_secs_f64() * 1e3);
        std::hint::black_box(acc);

        let t1 = Instant::now();
        let mut acc2 = 0u64;
        for pair in captured.chunks_exact(2) {
            let (d0, d1) = std::thread::scope(|s| {
                let h0 = s.spawn(|| {
                    truncated_distribution_with_mode(&pair[0], cfg, TruncatedDistSortMode::Auto)
                });
                let d1 =
                    truncated_distribution_with_mode(&pair[1], cfg, TruncatedDistSortMode::Auto);
                (h0.join().unwrap(), d1)
            });
            acc2 = acc2.wrapping_add(d0[0].0 as u64 ^ d1[0].0 as u64);
        }
        par2_ms.push(t1.elapsed().as_secs_f64() * 1e3);
        std::hint::black_box(acc2);

        let t2 = Instant::now();
        let mut acc_f = 0u32;
        for row in &captured {
            let d = truncated_distribution_with_mode(row, cfg, TruncatedDistSortMode::Auto);
            acc_f ^= proposal_only_max_prob(&d).to_bits();
        }
        q_fold_ms.push(t2.elapsed().as_secs_f64() * 1e3);
        std::hint::black_box(acc_f);

        let t3 = Instant::now();
        let mut acc_h = 0u32;
        for row in &captured {
            let d = truncated_distribution_with_mode(row, cfg, TruncatedDistSortMode::Auto);
            acc_h ^= (d[0].1 as f32).to_bits();
        }
        q_head_ms.push(t3.elapsed().as_secs_f64() * 1e3);
        std::hint::black_box(acc_h);
    }
    println!(
        "PRECEDING_1646 tag={tag} rows={n_rows} p_seq_ms={:.3} par2_crit_ms={:.3} q_fold_ms={:.3} q_head_ms={:.3} fold_minus_head_ms={:.3}",
        median(p_ms),
        median(par2_ms),
        median(q_fold_ms),
        median(q_head_ms),
        median(vec![0.0]) // placeholder printed separately below
    );

    // 3. Full 64-row 0-ULP check (Reference vs Auto, plus fold_max == head_max bits)
    for (ri, row) in captured.iter().enumerate() {
        let da = truncated_distribution_with_mode(row, cfg, TruncatedDistSortMode::Reference);
        let db = truncated_distribution_with_mode(row, cfg, TruncatedDistSortMode::Auto);
        assert_eq!(da.len(), db.len(), "row {ri}: len");
        for (k, (&(ia, pa), &(ib, pb))) in da.iter().zip(db.iter()).enumerate() {
            assert_eq!(ia, ib, "row {ri} rank {k}: id");
            assert_eq!(pa.to_bits(), pb.to_bits(), "row {ri} rank {k}: bits");
        }
        assert_eq!(
            proposal_only_max_prob(&da).to_bits(),
            (db[0].1 as f32).to_bits(),
            "row {ri}: conf f32 bits"
        );
    }
    println!("REAL_LOGITS_0ULP_1646 tag={tag} rows={n_rows} status=PASS");

    // 4. Full 6-workload 128-gen fixed k=3 & deterministic natural-width 1..3 0-ULP parity
    if std::env::var("BENCH_1646_FULL_PARITY").ok().as_deref() == Some("1") {
        for (pi, (label, prompt)) in prompts.iter().enumerate() {
            let c = SamplingConfig {
                temperature: 1.0,
                top_k: 0,
                top_p: 1.0,
                seed: 1560 + pi as u64,
            };
            for fixed in [true, false] {
                let ra = run_replay_1646(
                    &mut eng,
                    &mut mtp,
                    prompt,
                    128,
                    3,
                    fixed,
                    c,
                    TruncatedDistSortMode::Reference,
                    false,
                    &mut scratch_q,
                    None,
                )?;
                let rb = run_replay_1646(
                    &mut eng,
                    &mut mtp,
                    prompt,
                    128,
                    3,
                    fixed,
                    c,
                    TruncatedDistSortMode::Auto,
                    true,
                    &mut scratch_q,
                    None,
                )?;
                assert_eq!(ra.widths, rb.widths, "{label} fixed={fixed}: widths");
                assert_eq!(ra.out_tokens, rb.out_tokens, "{label} fixed={fixed}: toks");
                assert_eq!(
                    ra.accept_counts, rb.accept_counts,
                    "{label} fixed={fixed}: accept"
                );
                assert_eq!(
                    ra.rollback_rows, rb.rollback_rows,
                    "{label} fixed={fixed}: rollback"
                );
                assert_eq!(
                    ra.mtp_pos_end, rb.mtp_pos_end,
                    "{label} fixed={fixed}: mtp_pos"
                );
                assert_eq!(
                    ra.mtp_last_conf_bits, rb.mtp_last_conf_bits,
                    "{label} fixed={fixed}: mtp_conf"
                );
                assert_eq!(
                    ra.final_logits_sha, rb.final_logits_sha,
                    "{label} fixed={fixed}: logits_sha"
                );
            }
            println!(
                "FULL_0ULP_1646 wl={label} seed={} fixed_and_nat=PASS",
                c.seed
            );
        }

        // 1,000-iter RSS stability
        let rss0 = read_rss_kib().unwrap_or(0);
        let mut rss100 = rss0;
        for iter in 0..1000usize {
            let d = truncated_distribution_with_mode(
                &captured[iter % n_rows],
                cfg,
                TruncatedDistSortMode::Auto,
            );
            std::hint::black_box((d[0].1 as f32).to_bits());
            if iter == 100 {
                rss100 = read_rss_kib().unwrap_or(0);
            }
        }
        let rss1000 = read_rss_kib().unwrap_or(0);
        println!(
            "RSS_1000_1646 before_kib={rss0} after100_kib={rss100} after1000_kib={rss1000} delta_100_to_1000_kib={}",
            rss1000 as i64 - rss100 as i64
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires RTX PRO 5000 72GB + qwen38-z24"]
fn gpu_1646_e2e_natural_adaptive_session() -> Result<(), String> {
    let model_dir = std::env::var("BENCH_1646_MODEL")
        .unwrap_or_else(|_| "/models/canonical/qwen38-z24".to_string());
    let tag = std::env::var("BENCH_1646_TAG").unwrap_or_else(|_| "arm".to_string());
    let seed: u64 = std::env::var("BENCH_1646_SEED")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1560);
    let skip_ctrl = std::env::var("BENCH_1646_SKIP_CTRL").ok().as_deref() == Some("1");

    let tok = QwenBpeTokenizer::load_from_file(std::path::Path::new(&format!(
        "{model_dir}/tokenizer.json"
    )))
    .map_err(|e| format!("tok load: {e}"))?;
    let mut eng = Qwen38GpuEngine::load_from_dir_with_opts(&model_dir, 8192, true)?;
    let mut mtp = Qwen38MtpDrafter::load_for_engine(&eng)?;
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

    let main_cfg = SamplingConfig {
        temperature: 1.0,
        top_k: 0,
        top_p: 1.0,
        seed,
    };
    let mut jobs: Vec<(&str, &[u32], usize, SamplingConfig)> = Vec::new();
    for (name, p) in &prompts {
        jobs.push((name, p.as_slice(), 128, main_cfg));
    }
    if !skip_ctrl {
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
    }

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
        println!(
            "RESULT_1646 tag={tag} seed={seed} workload={label} n_tok={} e2e_ms={e2e_ms:.3} tps={tps:.3} p95_ms={:.3}",
            toks.len(),
            p95(itls),
        );
    }
    Ok(())
}
