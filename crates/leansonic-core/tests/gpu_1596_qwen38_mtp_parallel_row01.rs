//! Issue `#1596` Real Blackwell Verification: Qwen3.8-Flash-Next Z24 Full-Vocab Sampled MTP
//! Row 0 + Row 1 Parallel CPU Distribution Build (Arm A Serial vs Arm B AlwaysParallel vs Arm C Adaptive).
//!
//! Run on `RTX PRO 5000 72 GB` (`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1`):
//! ```bash
//! LEANSONIC_Q38_MODEL=/models/canonical/qwen38-z24 \
//!   cargo test --release -p leansonic-core --test gpu_1596_qwen38_mtp_parallel_row01 -- --ignored --nocapture
//! ```

use leansonic_core::blocks::spec::mtp::{ParallelRow01Mode1596, SpecVerifyRunner};
use leansonic_core::qwen38_gpu::{Qwen38GpuEngine, Q38_VOCAB};
use leansonic_core::qwen38_mtp::{
    spec_decode_tokens_sampled_with_par_mode_1596, spec_prefill_prompt, spec_reserve_verify,
    Qwen38MtpDrafter, SpecStats,
};
use leansonic_core::qwen_bpe::{QwenBpeTokenizer, QWEN_TOK_ENDOFTEXT, QWEN_TOK_IM_END};
use leansonic_core::spec_sampling::{
    counter_uniform_f64, sample_from_sparse, truncated_distribution, SamplingConfig,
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
    let idx = (((xs.len() as f64) * 0.95).ceil() as usize)
        .saturating_sub(1)
        .min(xs.len() - 1);
    xs[idx]
}

fn make_prompt_of_len(tok: &QwenBpeTokenizer, seed: &str, target: usize) -> Vec<u32> {
    let base = tok.encode(seed);
    let mut out = Vec::with_capacity(target);
    while out.len() < target {
        let take = (target - out.len()).min(base.len());
        out.extend_from_slice(&base[..take]);
    }
    out
}

#[test]
#[ignore = "requires RTX PRO 5000 72GB + qwen38-z24 (LEANSONIC_Q38_MODEL)"]
fn gpu_1596_qwen38_mtp_parallel_row01_pro5000() -> Result<(), String> {
    let dir = std::env::var("LEANSONIC_Q38_MODEL")
        .unwrap_or_else(|_| "/models/canonical/qwen38-z24".to_string());
    let pairs: usize = std::env::var("Q38_1596_PAIRS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(6);
    let k_max = 3usize;
    let tok = QwenBpeTokenizer::load_from_file(format!("{dir}/tokenizer.json"))
        .map_err(|e| format!("{e}"))?;
    let mut eng = Qwen38GpuEngine::load_from_dir_with_opts(&dir, 8192, true)?;
    let mut mtp = Qwen38MtpDrafter::load_for_engine(&eng)?;
    let _ = spec_reserve_verify(&mut eng, k_max, true)?;
    let refs = Qwen38MtpDrafter::target_q4_refs(&eng);
    let stops = [QWEN_TOK_IM_END, QWEN_TOK_ENDOFTEXT];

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

    let cfg_full = SamplingConfig {
        temperature: 1.0,
        top_k: 0,
        top_p: 1.0,
        seed: 1560,
    };
    let cfg_k32 = SamplingConfig {
        temperature: 0.8,
        top_k: 32,
        top_p: 1.0,
        seed: 1560,
    };
    let cfg_p95 = SamplingConfig {
        temperature: 0.8,
        top_k: 0,
        top_p: 0.95,
        seed: 1560,
    };

    type NaturalRunOut1596 = (Vec<u32>, f64, f64, SpecStats, usize, u32);
    type FixedRunOut1596 = (Vec<u32>, f64, (u64, u64, u64));

    // Helper: run natural spec_decode_tokens_sampled_with_par_mode_1596
    let run_natural = |eng: &mut Qwen38GpuEngine,
                       mtp: &mut Qwen38MtpDrafter,
                       p: &[u32],
                       max_new: usize,
                       cfg: SamplingConfig,
                       mode: ParallelRow01Mode1596|
     -> Result<NaturalRunOut1596, String> {
        eng.reset()?;
        mtp.reset();
        let (first_tok, first_draft, _) = spec_prefill_prompt(eng, mtp, refs, p, true)?;
        let mut stats = SpecStats::default();
        let mut itls = Vec::with_capacity(max_new);
        let mut prev = Instant::now();
        let t0 = prev;
        let out = spec_decode_tokens_sampled_with_par_mode_1596(
            eng,
            mtp,
            refs,
            p,
            first_tok,
            first_draft,
            max_new,
            k_max,
            cfg,
            &stops,
            mode,
            &mut stats,
            |_| {
                let now = Instant::now();
                itls.push((now - prev).as_secs_f64() * 1e3);
                prev = now;
            },
        )?;
        let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
        Ok((
            out,
            wall_ms,
            p95(itls),
            stats,
            mtp.position(),
            mtp.last_conf().to_bits(),
        ))
    };

    // Helper: fixed-width k=2 replay through real SpecVerifyRunner (deterministic width, tests exact 0-ULP + fixed ABBA)
    let run_fixed_k2 = |eng: &mut Qwen38GpuEngine,
                        mtp: &mut Qwen38MtpDrafter,
                        p: &[u32],
                        max_new: usize,
                        cfg: SamplingConfig,
                        mode: ParallelRow01Mode1596|
     -> Result<FixedRunOut1596, String> {
        eng.reset()?;
        mtp.reset();
        let (first_tok, _, _) = spec_prefill_prompt(eng, mtp, refs, p, true)?;
        let mut cur = first_tok;
        let mut out = vec![cur];
        let mut runner = SpecVerifyRunner::new();
        runner.set_parallel_row01_mode_1596(mode);
        let mut row_logits = vec![0.0f32; Q38_VOCAB];
        let mut step_counter = 1u64;
        let mut cur_q = truncated_distribution(&mtp.read_logits()?, cfg);
        let t0 = Instant::now();
        while out.len() < max_new && !stops.contains(&cur) {
            let k = 2usize.min(max_new - out.len());
            let mut seq = vec![cur];
            let mut draft_qs = Vec::with_capacity(k);
            let q0 = mtp.position();
            for j in 0..k {
                let u_d = counter_uniform_f64(cfg.seed, step_counter + j as u64, 0);
                let dt = sample_from_sparse(&cur_q, u_d).0;
                draft_qs.push(cur_q.clone());
                seq.push(dt);
                if j + 1 < k {
                    let hc_out = mtp.hc_out();
                    let _ = mtp.step(hc_out, dt, refs.0, refs.1)?;
                    cur_q = truncated_distribution(&mtp.read_logits()?, cfg);
                }
            }
            let _ = eng.forward_verify_tokens(&seq)?;
            let (a, next) = runner.verify_sampled_batch(
                eng,
                &seq,
                &draft_qs,
                cfg,
                step_counter,
                &mut row_logits,
            )?;
            let mut commit_row = a;
            for j in 0..a {
                out.push(seq[j + 1]);
                if out.len() >= max_new || stops.contains(&seq[j + 1]) {
                    commit_row = j;
                    break;
                }
            }
            if out.len() < max_new && !stops.contains(&next) {
                out.push(next);
            }
            eng.commit_or_rollback_verify_row(commit_row)?;
            step_counter += (commit_row + 1) as u64;
            mtp.rewind(q0);
            let h0 = eng.hc_batch_row_ptr(0).ok_or("no hc row 0")?;
            if a == 1 {
                mtp.step_kv_only(h0, seq[1], refs.0, refs.1)?;
            } else if a >= 2 {
                for j in 0..a {
                    let hj = eng.hc_batch_row_ptr(j).ok_or("no hc row j")?;
                    mtp.step_kv_only(hj, seq[j + 1], refs.0, refs.1)?;
                }
            }
            let ha = eng.hc_batch_row_ptr(a).ok_or("no hc row a")?;
            let _ = mtp.step(ha, next, refs.0, refs.1)?;
            if out.len() < max_new {
                cur_q = truncated_distribution(&mtp.read_logits()?, cfg);
            }
            cur = next;
        }
        Ok((
            out,
            t0.elapsed().as_secs_f64() * 1e3,
            runner.par1596_stats(),
        ))
    };

    // Warmup
    let _ = run_natural(
        &mut eng,
        &mut mtp,
        &prompts[0].1,
        16,
        cfg_full,
        ParallelRow01Mode1596::Serial,
    )?;

    // =========================================================================
    // PART 1: Fixed-Width k=2 0-ULP Parity & N=6 ABBA (A vs B vs C)
    // =========================================================================
    eprintln!(
        "=== [#1596 PART 1] Fixed-Width k=2 0-ULP Parity & N={pairs} ABBA (T=1, k=0, p=1) ==="
    );
    for (name, p) in &prompts[..3] {
        let (oa, _, _) = run_fixed_k2(
            &mut eng,
            &mut mtp,
            p,
            128,
            cfg_full,
            ParallelRow01Mode1596::Serial,
        )?;
        let (ob, _, sb) = run_fixed_k2(
            &mut eng,
            &mut mtp,
            p,
            128,
            cfg_full,
            ParallelRow01Mode1596::AlwaysParallel,
        )?;
        let (oc, _, sc) = run_fixed_k2(
            &mut eng,
            &mut mtp,
            p,
            128,
            cfg_full,
            ParallelRow01Mode1596::AdaptiveGated,
        )?;
        assert_eq!(oa, ob, "fixed-k2 0-ULP mismatch A vs B on {name}");
        assert_eq!(oa, oc, "fixed-k2 0-ULP mismatch A vs C on {name}");

        let mut ta = Vec::new();
        let mut tb = Vec::new();
        let mut tc = Vec::new();
        let mut rb_pct = Vec::new();
        let mut rc_pct = Vec::new();
        let mut wins_b = 0usize;
        let mut wins_c = 0usize;
        for r in 0..pairs {
            let mut c = cfg_full;
            c.seed = 1560 + r as u64;
            let ((oa_r, ma), (ob_r, mb), (oc_r, mc)) = if r % 2 == 0 {
                let (oa_r, a, _) =
                    run_fixed_k2(&mut eng, &mut mtp, p, 128, c, ParallelRow01Mode1596::Serial)?;
                let (ob_r, b, _) = run_fixed_k2(
                    &mut eng,
                    &mut mtp,
                    p,
                    128,
                    c,
                    ParallelRow01Mode1596::AlwaysParallel,
                )?;
                let (oc_r, x, _) = run_fixed_k2(
                    &mut eng,
                    &mut mtp,
                    p,
                    128,
                    c,
                    ParallelRow01Mode1596::AdaptiveGated,
                )?;
                ((oa_r, a), (ob_r, b), (oc_r, x))
            } else {
                let (oc_r, x, _) = run_fixed_k2(
                    &mut eng,
                    &mut mtp,
                    p,
                    128,
                    c,
                    ParallelRow01Mode1596::AdaptiveGated,
                )?;
                let (ob_r, b, _) = run_fixed_k2(
                    &mut eng,
                    &mut mtp,
                    p,
                    128,
                    c,
                    ParallelRow01Mode1596::AlwaysParallel,
                )?;
                let (oa_r, a, _) =
                    run_fixed_k2(&mut eng, &mut mtp, p, 128, c, ParallelRow01Mode1596::Serial)?;
                ((oa_r, a), (ob_r, b), (oc_r, x))
            };
            assert_eq!(oa_r, ob_r, "fixed-k2 0-ULP mismatch A vs B on {name} r={r}");
            assert_eq!(oa_r, oc_r, "fixed-k2 0-ULP mismatch A vs C on {name} r={r}");
            if mb < ma {
                wins_b += 1;
            }
            if mc < ma {
                wins_c += 1;
            }
            rb_pct.push((mb - ma) / ma * 100.0);
            rc_pct.push((mc - ma) / ma * 100.0);
            ta.push(ma);
            tb.push(mb);
            tc.push(mc);
        }
        let m_a = median(ta);
        let m_b = median(tb);
        let m_c = median(tc);
        let pm_b = median(rb_pct);
        let pm_c = median(rc_pct);
        eprintln!(
            "[#1596 FIXED {name:<10}] A={m_a:>7.1}ms | B={m_b:>7.1}ms (paired={pm_b:+.2}%, {wins_b}/{pairs}, par={:?}) | C={m_c:>7.1}ms (paired={pm_c:+.2}%, {wins_c}/{pairs}, par={:?})",
            sb, sc,
        );
    }

    // =========================================================================
    // PART 2: Natural-Width Production spec_decode_tokens_sampled N=6 ABBA
    // =========================================================================
    if std::env::var("LEANSONIC_1596_SKIP_NAT").ok().as_deref() != Some("1") {
        eprintln!(
        "\n=== [#1596 PART 2] Natural-Width Production Runner N={pairs} ABBA (T=1, k=0, p=1) ==="
    );
        for (name, p) in &prompts {
            let mut ta = Vec::new();
            let mut tb = Vec::new();
            let mut tc = Vec::new();
            let mut pa = Vec::new();
            let mut pb = Vec::new();
            let mut pc = Vec::new();
            let mut wins_b = 0usize;
            let mut wins_c = 0usize;
            let mut exact_nat_b = 0usize;
            let mut exact_nat_c = 0usize;
            for r in 0..pairs {
                let mut c = cfg_full;
                c.seed = 1560 + r as u64;
                let (ra, rb, rc) = if r % 2 == 0 {
                    let a =
                        run_natural(&mut eng, &mut mtp, p, 128, c, ParallelRow01Mode1596::Serial)?;
                    let b = run_natural(
                        &mut eng,
                        &mut mtp,
                        p,
                        128,
                        c,
                        ParallelRow01Mode1596::AlwaysParallel,
                    )?;
                    let x = run_natural(
                        &mut eng,
                        &mut mtp,
                        p,
                        128,
                        c,
                        ParallelRow01Mode1596::AdaptiveGated,
                    )?;
                    (a, b, x)
                } else {
                    let x = run_natural(
                        &mut eng,
                        &mut mtp,
                        p,
                        128,
                        c,
                        ParallelRow01Mode1596::AdaptiveGated,
                    )?;
                    let b = run_natural(
                        &mut eng,
                        &mut mtp,
                        p,
                        128,
                        c,
                        ParallelRow01Mode1596::AlwaysParallel,
                    )?;
                    let a =
                        run_natural(&mut eng, &mut mtp, p, 128, c, ParallelRow01Mode1596::Serial)?;
                    (a, b, x)
                };
                if ra.0 == rb.0 {
                    exact_nat_b += 1;
                }
                if ra.0 == rc.0 {
                    exact_nat_c += 1;
                }
                if rb.1 < ra.1 {
                    wins_b += 1;
                }
                if rc.1 < ra.1 {
                    wins_c += 1;
                }
                ta.push(ra.1);
                tb.push(rb.1);
                tc.push(rc.1);
                pa.push(ra.2);
                pb.push(rb.2);
                pc.push(rc.2);
            }
            let m_a = median(ta);
            let m_b = median(tb);
            let m_c = median(tc);
            eprintln!(
            "[#1596 NATURAL {name:<10}] A={m_a:>7.1}ms (p95={:.1}) | B={m_b:>7.1}ms ({:+.2}%, p95={:.1}, {wins_b}/{pairs}, exact={exact_nat_b}/{pairs}) | C={m_c:>7.1}ms ({:+.2}%, p95={:.1}, {wins_c}/{pairs}, exact={exact_nat_c}/{pairs})",
            median(pa),
            (m_b - m_a) / m_a * 100.0, median(pb),
            (m_c - m_a) / m_a * 100.0, median(pc),
        );
        }
    }

    // =========================================================================
    // PART 3: Controls (T=0.8 k=32 p=1, T=0.8 k=0 p=0.95, max_new=1) + A-vs-A baseline
    // =========================================================================
    eprintln!("\n=== [#1596 PART 3] Controls Non-Regression & Serial Baseline N={pairs} ABBA ===");
    {
        let mut aa_exact = 0usize;
        for r in 0..pairs {
            let mut c = cfg_full;
            c.seed = 1560 + r as u64;
            let a1 = run_natural(
                &mut eng,
                &mut mtp,
                &prompts[0].1,
                128,
                c,
                ParallelRow01Mode1596::Serial,
            )?;
            let a2 = run_natural(
                &mut eng,
                &mut mtp,
                &prompts[0].1,
                128,
                c,
                ParallelRow01Mode1596::Serial,
            )?;
            if a1.0 == a2.0 {
                aa_exact += 1;
            }
        }
        eprintln!("[#1596 A-vs-A serial natural conv_512] exact={aa_exact}/{pairs} (wall-clock SuffixPolicy feedback)");
    }
    for (clbl, cbase, max_n) in [
        ("ctrl_k32_p1", cfg_k32, 128usize),
        ("ctrl_k0_p95", cfg_p95, 128usize),
        ("ctrl_max1", cfg_full, 1usize),
    ] {
        let mut ta = Vec::new();
        let mut tc = Vec::new();
        let mut rc_pct = Vec::new();
        let mut pa = Vec::new();
        let mut pc = Vec::new();
        let mut exact_cnt = 0usize;
        for r in 0..pairs {
            let mut c = cbase;
            c.seed = 1560 + r as u64;
            let (ra, rc) = if r % 2 == 0 {
                let a = run_natural(
                    &mut eng,
                    &mut mtp,
                    &prompts[0].1,
                    max_n,
                    c,
                    ParallelRow01Mode1596::Serial,
                )?;
                let x = run_natural(
                    &mut eng,
                    &mut mtp,
                    &prompts[0].1,
                    max_n,
                    c,
                    ParallelRow01Mode1596::AdaptiveGated,
                )?;
                (a, x)
            } else {
                let x = run_natural(
                    &mut eng,
                    &mut mtp,
                    &prompts[0].1,
                    max_n,
                    c,
                    ParallelRow01Mode1596::AdaptiveGated,
                )?;
                let a = run_natural(
                    &mut eng,
                    &mut mtp,
                    &prompts[0].1,
                    max_n,
                    c,
                    ParallelRow01Mode1596::Serial,
                )?;
                (a, x)
            };
            if max_n == 1 {
                assert_eq!(ra.0, rc.0, "control output diff on {clbl}");
            }
            if ra.0 == rc.0 {
                exact_cnt += 1;
            }
            rc_pct.push((rc.1 - ra.1) / ra.1 * 100.0);
            ta.push(ra.1);
            tc.push(rc.1);
            pa.push(ra.2);
            pc.push(rc.2);
        }
        let m_a = median(ta);
        let m_c = median(tc);
        let pm_c = median(rc_pct);
        eprintln!(
            "[#1596 {clbl:<14}] A={m_a:>7.2}ms (p95={:.2}) -> C={m_c:>7.2}ms (paired={pm_c:+.2}%, p95={:.2}, exact={exact_cnt}/{pairs})",
            median(pa),
            median(pc),
        );
    }

    // PART 4: Adversarial All-Reject Low-Acceptance Control (Arm A vs B vs C) + RSS/VRAM check
    eprintln!("\n=== [#1596 PART 4] All-Reject Control (A vs B vs C) & Memory Check ===");
    {
        let read_rss_kib = || -> u64 {
            std::fs::read_to_string("/proc/self/status")
                .ok()
                .and_then(|s| {
                    s.lines().find(|l| l.starts_with("VmRSS:")).and_then(|l| {
                        l.split_whitespace()
                            .nth(1)
                            .and_then(|v| v.parse::<u64>().ok())
                    })
                })
                .unwrap_or(0)
        };
        let rss0 = read_rss_kib();
        let mut run_all_reject =
            |mode: ParallelRow01Mode1596| -> Result<(f64, (u64, u64, u64)), String> {
                eng.reset()?;
                mtp.reset();
                let (first_tok, _, _) =
                    spec_prefill_prompt(&mut eng, &mut mtp, refs, &prompts[0].1, true)?;
                let mut cur = first_tok;
                let mut runner = SpecVerifyRunner::new();
                runner.set_parallel_row01_mode_1596(mode);
                let mut row_logits = vec![0.0f32; Q38_VOCAB];
                let bogus_q = vec![(0u32, 1.0f64)]; // guaranteed reject (token 0 has ~0 prob)
                let t0 = Instant::now();
                for step in 0..32u64 {
                    let seq = [cur, 0u32, 0u32];
                    let _ = eng.forward_verify_tokens(&seq)?;
                    let (a, next) = runner.verify_sampled_batch(
                        &eng,
                        &seq,
                        &[bogus_q.clone(), bogus_q.clone()],
                        cfg_full,
                        step,
                        &mut row_logits,
                    )?;
                    eng.commit_or_rollback_verify_row(a)?;
                    cur = next;
                }
                Ok((t0.elapsed().as_secs_f64() * 1e3, runner.par1596_stats()))
            };
        let mut ra = Vec::new();
        let mut rb = Vec::new();
        let mut rc = Vec::new();
        let mut sb_last = (0, 0, 0);
        let mut sc_last = (0, 0, 0);
        for r in 0..pairs {
            let (ma, mb, mc) = if r % 2 == 0 {
                let (a, _) = run_all_reject(ParallelRow01Mode1596::Serial)?;
                let (b, sb) = run_all_reject(ParallelRow01Mode1596::AlwaysParallel)?;
                let (c, sc) = run_all_reject(ParallelRow01Mode1596::AdaptiveGated)?;
                sb_last = sb;
                sc_last = sc;
                (a, b, c)
            } else {
                let (c, sc) = run_all_reject(ParallelRow01Mode1596::AdaptiveGated)?;
                let (b, sb) = run_all_reject(ParallelRow01Mode1596::AlwaysParallel)?;
                let (a, _) = run_all_reject(ParallelRow01Mode1596::Serial)?;
                sb_last = sb;
                sc_last = sc;
                (a, b, c)
            };
            ra.push(ma);
            rb.push((mb - ma) / ma * 100.0);
            rc.push((mc - ma) / ma * 100.0);
        }
        let rss1 = read_rss_kib();
        eprintln!(
            "[#1596 ALL-REJECT 32w] A={:.1}ms | B paired={:+.2}% par={:?} | C paired={:+.2}% par={:?} | RSS delta={:+} KiB",
            median(ra),
            median(rb),
            sb_last,
            median(rc),
            sc_last,
            rss1 as i64 - rss0 as i64
        );
    }
    Ok(())
}
