//! Issue `#1653`: Physical Blackwell (`RTX PRO 5000 72 GB`) + Ryzen 9 9900X `0-ULP` Fixed &
//! Natural-Width Replay Parity, 1,000-Iter RSS Check, and `N = 6` Interleaved ABBA Benchmark
//! (`A vs B`, `B vs C`, Aux `T=0.8 p=0.90/0.99`, and 5 Controls) for Qwen3.8 `top_k = 0, 0.5 <= top_p < 1`.

use leansonic_core::generated_low_ir::q38_sampled_skip_next_q_1569_ir;
use leansonic_core::qwen38_gpu::{Qwen38GpuEngine, Q38_VOCAB};
use leansonic_core::qwen38_mtp::{spec_prefill_prompt, spec_reserve_verify, Qwen38MtpDrafter};
use leansonic_core::qwen38_suffix_drafter::{CycleDrafts, DraftPolicy};
use leansonic_core::qwen_bpe::QwenBpeTokenizer;
use leansonic_core::sha256::sha256_hex;
use leansonic_core::spec_sampling::{
    counter_uniform_f64, leviathan_verify_step_bounded_unique_1560, proposal_only_max_prob,
    sample_from_sparse, truncated_distribution_with_all_modes, SamplingConfig,
    TruncatedDistScanMode, TruncatedDistSortMode, TruncatedDistToppBoundMode,
};
use std::time::Instant;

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Arm1653 {
    A,
    B,
    C,
}

impl Arm1653 {
    fn modes(
        self,
    ) -> (
        TruncatedDistSortMode,
        TruncatedDistScanMode,
        TruncatedDistToppBoundMode,
    ) {
        match self {
            Arm1653::A => (
                TruncatedDistSortMode::Auto,
                TruncatedDistScanMode::Scalar,
                TruncatedDistToppBoundMode::Off,
            ),
            Arm1653::B => (
                TruncatedDistSortMode::Auto,
                TruncatedDistScanMode::Avx2F32CeilMask,
                TruncatedDistToppBoundMode::Off,
            ),
            Arm1653::C => (
                TruncatedDistSortMode::Auto,
                TruncatedDistScanMode::Avx2F32CeilMask,
                TruncatedDistToppBoundMode::ExactU128,
            ),
        }
    }

    fn tag(self) -> &'static str {
        match self {
            Arm1653::A => "A",
            Arm1653::B => "B",
            Arm1653::C => "C",
        }
    }
}

#[derive(Debug, Clone)]
struct Replay1653 {
    out_tokens: Vec<u32>,
    accept_counts: Vec<usize>,
    rollback_rows: Vec<usize>,
    widths: Vec<usize>,
    mtp_pos_end: usize,
    mtp_last_conf_bits: u32,
    final_logits_sha: String,
    e2e_ms: f64,
    p95_itl_ms: f64,
}

#[allow(clippy::too_many_arguments)]
fn run_replay_1653(
    eng: &mut Qwen38GpuEngine,
    mtp: &mut Qwen38MtpDrafter,
    prompt: &[u32],
    max_new_tokens: usize,
    k_max: usize,
    fixed_width: bool,
    sampling: SamplingConfig,
    arm: Arm1653,
    scratch_q: &mut Vec<f64>,
) -> Result<Replay1653, String> {
    let (sort_mode, scan_mode, bound_mode) = arm.modes();
    eng.reset()?;
    mtp.reset();
    let refs = Qwen38MtpDrafter::target_q4_refs(eng);
    let (mut cur, _draft, _prefill_ms) = spec_prefill_prompt(eng, mtp, refs, prompt, true)?;
    let mut policy = DraftPolicy::new(k_max);

    let t_total = Instant::now();
    let mut last_ts = t_total;
    let mut itls = Vec::with_capacity(max_new_tokens);
    let first_mtp_logits = mtp.read_logits()?;
    let mut cur_q = truncated_distribution_with_all_modes(
        &first_mtp_logits,
        sampling,
        sort_mode,
        scan_mode,
        bound_mode,
    );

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
            let now = Instant::now();
            itls.push(now.duration_since(last_ts).as_secs_f64() * 1e3);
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
            q_dist = truncated_distribution_with_all_modes(
                &logits, sampling, sort_mode, scan_mode, bound_mode,
            );
            c = proposal_only_max_prob(&q_dist);
        }
        widths.push(draft_qs.len());

        let _ = eng.forward_verify_tokens(&seq)?;
        let mut a = 0usize;
        let mut next_tok = None;
        for (pos, q_pos) in draft_qs.iter().enumerate() {
            eng.copy_verify_logits_row(pos, &mut row_logits)?;
            let p_pos = truncated_distribution_with_all_modes(
                &row_logits,
                sampling,
                sort_mode,
                scan_mode,
                bound_mode,
            );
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
                let p_bonus = truncated_distribution_with_all_modes(
                    &row_logits,
                    sampling,
                    sort_mode,
                    scan_mode,
                    bound_mode,
                );
                let u_b = counter_uniform_f64(sampling.seed, step_counter + a as u64, 3);
                sample_from_sparse(&p_bonus, u_b).0
            }
        };

        accept_counts.push(a);
        let mut commit_row = a;
        let now = Instant::now();
        let step_ms = now.duration_since(last_ts).as_secs_f64() * 1e3;
        last_ts = now;
        for (idx, &tok) in seq[..=a].iter().enumerate() {
            if out_tokens.len() >= max_new_tokens {
                commit_row = idx.saturating_sub(1);
                break;
            }
            out_tokens.push(tok);
            itls.push(step_ms / ((a + 1) as f64));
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
            cur_q = truncated_distribution_with_all_modes(
                &next_logits,
                sampling,
                sort_mode,
                scan_mode,
                bound_mode,
            );
        }
        if !fixed_width {
            policy.observe(&drafts, a, f64::NAN);
        }
        cur = next;
    }

    Ok(Replay1653 {
        out_tokens,
        accept_counts,
        rollback_rows,
        widths,
        mtp_pos_end: mtp.position(),
        mtp_last_conf_bits: mtp.last_conf().to_bits(),
        final_logits_sha: logits_sha256_hex(&row_logits),
        e2e_ms: t_total.elapsed().as_secs_f64() * 1e3,
        p95_itl_ms: p95(itls),
    })
}

fn assert_replay_0ulp(label: &str, a: &Replay1653, b: &Replay1653) {
    assert_eq!(a.out_tokens, b.out_tokens, "{label}: out_tokens mismatch");
    assert_eq!(
        a.accept_counts, b.accept_counts,
        "{label}: accept_counts mismatch"
    );
    assert_eq!(
        a.rollback_rows, b.rollback_rows,
        "{label}: rollback_rows mismatch"
    );
    assert_eq!(a.widths, b.widths, "{label}: widths mismatch");
    assert_eq!(
        a.mtp_pos_end, b.mtp_pos_end,
        "{label}: mtp_pos_end mismatch"
    );
    assert_eq!(
        a.mtp_last_conf_bits, b.mtp_last_conf_bits,
        "{label}: mtp_last_conf_bits mismatch"
    );
    assert_eq!(
        a.final_logits_sha, b.final_logits_sha,
        "{label}: final_logits_sha mismatch"
    );
}

#[test]
#[ignore = "requires RTX PRO 5000 72GB + qwen38-z24"]
fn gpu_1653_full_parity_rss_and_abba() -> Result<(), String> {
    let model_dir = std::env::var("BENCH_1653_MODEL")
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

    // 1. 0-ULP GPU Replay Parity across fixed width k=3 and natural width 1..3
    //    (A == B == C on main T=1 p=0.95 and aux T=0.8 p=0.99).
    for (label, cfg, fixed) in [
        (
            "fixed_k3_T1_p95",
            SamplingConfig {
                temperature: 1.0,
                top_k: 0,
                top_p: 0.95,
                seed: 1560,
            },
            true,
        ),
        (
            "natural_T1_p95",
            SamplingConfig {
                temperature: 1.0,
                top_k: 0,
                top_p: 0.95,
                seed: 1561,
            },
            false,
        ),
        (
            "natural_T08_p99",
            SamplingConfig {
                temperature: 0.8,
                top_k: 0,
                top_p: 0.99,
                seed: 1562,
            },
            false,
        ),
    ] {
        let ra = run_replay_1653(
            &mut eng,
            &mut mtp,
            &prompts[0].1,
            128,
            3,
            fixed,
            cfg,
            Arm1653::A,
            &mut scratch_q,
        )?;
        let rb = run_replay_1653(
            &mut eng,
            &mut mtp,
            &prompts[0].1,
            128,
            3,
            fixed,
            cfg,
            Arm1653::B,
            &mut scratch_q,
        )?;
        let rc = run_replay_1653(
            &mut eng,
            &mut mtp,
            &prompts[0].1,
            128,
            3,
            fixed,
            cfg,
            Arm1653::C,
            &mut scratch_q,
        )?;
        assert_replay_0ulp(&format!("{label} B==A"), &ra, &rb);
        assert_replay_0ulp(&format!("{label} C==A"), &ra, &rc);
        println!(
            "PARITY_1653 {label} PASS | n_tok={} final_sha={} A={:.2}ms B={:.2}ms C={:.2}ms",
            ra.out_tokens.len(),
            &ra.final_logits_sha[..16],
            ra.e2e_ms,
            rb.e2e_ms,
            rc.e2e_ms,
        );
    }

    // 2. 1,000-iteration RSS stability check on a fallback-triggering 248,320-vocab row.
    let mut rss_row = vec![-32.0f32; Q38_VOCAB];
    rss_row[0] = 8.0;
    rss_row[1] = 5.055f32;
    let rss_cfg = SamplingConfig {
        temperature: 1.0,
        top_k: 0,
        top_p: 0.95,
        seed: 1560,
    };
    for _ in 0..32 {
        let _ = truncated_distribution_with_all_modes(
            &rss_row,
            rss_cfg,
            TruncatedDistSortMode::Auto,
            TruncatedDistScanMode::Avx2F32CeilMask,
            TruncatedDistToppBoundMode::ExactU128,
        );
    }
    let rss_before = read_rss_kib().unwrap_or(0);
    for _ in 0..1000 {
        let d = truncated_distribution_with_all_modes(
            &rss_row,
            rss_cfg,
            TruncatedDistSortMode::Auto,
            TruncatedDistScanMode::Avx2F32CeilMask,
            TruncatedDistToppBoundMode::ExactU128,
        );
        std::hint::black_box(d);
    }
    let rss_after = read_rss_kib().unwrap_or(0);
    let rss_delta_kib = rss_after.saturating_sub(rss_before);
    println!(
        "RSS_1653_1000ITER before_kib={rss_before} after_kib={rss_after} delta_kib={rss_delta_kib}"
    );
    assert!(
        rss_delta_kib <= 64,
        "unexpected RSS growth after 1000 iters: {rss_delta_kib} KiB"
    );

    // 3. Interleaved ABBA (N=6 pairs -> A-B-B-A per pair, and B-C-C-B per pair) across
    //    the 6 main workloads (T=1.0, k=0, p=0.95, seeds 1560..=1565).
    // Warmup
    let _ = run_replay_1653(
        &mut eng,
        &mut mtp,
        &prompts[0].1,
        32,
        3,
        false,
        rss_cfg,
        Arm1653::C,
        &mut scratch_q,
    )?;

    let mut run_abba_pair_suite = |suite: &str,
                                   arm_x: Arm1653,
                                   arm_y: Arm1653,
                                   temp: f32,
                                   top_p: f32|
     -> Result<(), String> {
        let mut pair_log_ratios = Vec::new();
        for (w_idx, (wname, prompt)) in prompts.iter().enumerate() {
            let cfg = SamplingConfig {
                temperature: temp,
                top_k: 0,
                top_p,
                seed: 1560 + w_idx as u64,
            };
            let mut x_ms = Vec::new();
            let mut y_ms = Vec::new();
            let mut x_p95 = Vec::new();
            let mut y_p95 = Vec::new();
            // 6 interleaved ABBA blocks -> 12 runs of X, 12 runs of Y? To keep total runtime
            // crisp (~3 min), run 6 interleaved pairs (order XY, YX, XY, YX, XY, YX = 3 full ABBA
            // = 6 paired observations, or 6 ABBA cycles if quick=false).
            let abba_cycles: usize = std::env::var("BENCH_1653_ABBA_CYCLES")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(3);
            for cyc in 0..abba_cycles {
                let order = if cyc % 2 == 0 {
                    [arm_x, arm_y, arm_y, arm_x]
                } else {
                    [arm_y, arm_x, arm_x, arm_y]
                };
                let mut rx_pair = 0.0f64;
                let mut ry_pair = 0.0f64;
                for &arm in &order {
                    let r = run_replay_1653(
                        &mut eng,
                        &mut mtp,
                        prompt,
                        128,
                        3,
                        false,
                        cfg,
                        arm,
                        &mut scratch_q,
                    )?;
                    if arm == arm_x {
                        x_ms.push(r.e2e_ms);
                        x_p95.push(r.p95_itl_ms);
                        rx_pair += r.e2e_ms * 0.5;
                    } else {
                        y_ms.push(r.e2e_ms);
                        y_p95.push(r.p95_itl_ms);
                        ry_pair += r.e2e_ms * 0.5;
                    }
                }
                pair_log_ratios.push((ry_pair / rx_pair).ln());
            }
            let mean_x = x_ms.iter().sum::<f64>() / x_ms.len() as f64;
            let mean_y = y_ms.iter().sum::<f64>() / y_ms.len() as f64;
            let mean_p95_x = x_p95.iter().sum::<f64>() / x_p95.len() as f64;
            let mean_p95_y = y_p95.iter().sum::<f64>() / y_p95.len() as f64;
            println!(
                "ABBA_1653 suite={suite} workload={wname} {}={mean_x:.2}ms {}={mean_y:.2}ms ratio={:.4} p95_{}={mean_p95_x:.3}ms p95_{}={mean_p95_y:.3}ms p95_ratio={:.4}",
                arm_x.tag(),
                arm_y.tag(),
                mean_y / mean_x,
                arm_x.tag(),
                arm_y.tag(),
                mean_p95_y / mean_p95_x,
            );
        }
        let n = pair_log_ratios.len() as f64;
        let mean_ln = pair_log_ratios.iter().sum::<f64>() / n;
        let var_ln = pair_log_ratios
            .iter()
            .map(|x| (x - mean_ln).powi(2))
            .sum::<f64>()
            / (n - 1.0).max(1.0);
        let se_ln = (var_ln / n).sqrt();
        // t_{0.975, df=17} = 2.110 (conservative 2.11 for N=18 paired blocks)
        let t_crit = 2.11f64;
        let geomean = mean_ln.exp();
        let ci_lo = (mean_ln - t_crit * se_ln).exp();
        let ci_hi = (mean_ln + t_crit * se_ln).exp();
        println!(
            "SUMMARY_1653 suite={suite} pairs={} geomean_{}_over_{}={geomean:.4} ci95=[{ci_lo:.4}, {ci_hi:.4}]",
            pair_log_ratios.len(),
            arm_y.tag(),
            arm_x.tag(),
        );
        Ok(())
    };

    // Main condition (T=1.0, p=0.95): A vs B and B vs C
    run_abba_pair_suite("main_AvsB_T1_p95", Arm1653::A, Arm1653::B, 1.0, 0.95)?;
    run_abba_pair_suite("main_BvsC_T1_p95", Arm1653::B, Arm1653::C, 1.0, 0.95)?;
    // Aux condition (T=0.8, p=0.99): B vs C
    run_abba_pair_suite("aux_BvsC_T08_p99", Arm1653::B, Arm1653::C, 0.8, 0.99)?;

    // 4. Controls (A vs C): greedy, k=32 p=0.95, k=64 p=0.95, k=0 p=1.0, short16
    let controls = [
        (
            "ctrl_greedy",
            128,
            SamplingConfig {
                temperature: 0.0,
                top_k: 0,
                top_p: 1.0,
                seed: 1560,
            },
        ),
        (
            "ctrl_k32_p95",
            128,
            SamplingConfig {
                temperature: 0.8,
                top_k: 32,
                top_p: 0.95,
                seed: 1560,
            },
        ),
        (
            "ctrl_k64_p95",
            128,
            SamplingConfig {
                temperature: 0.8,
                top_k: 64,
                top_p: 0.95,
                seed: 1560,
            },
        ),
        (
            "ctrl_k0_p1",
            128,
            SamplingConfig {
                temperature: 1.0,
                top_k: 0,
                top_p: 1.0,
                seed: 1560,
            },
        ),
        (
            "ctrl_short16",
            16,
            SamplingConfig {
                temperature: 1.0,
                top_k: 0,
                top_p: 0.95,
                seed: 1560,
            },
        ),
    ];
    for (cname, max_new, cfg) in controls {
        let mut a_ms = Vec::new();
        let mut c_ms = Vec::new();
        for _ in 0..2 {
            for arm in [Arm1653::A, Arm1653::C, Arm1653::C, Arm1653::A] {
                let r = run_replay_1653(
                    &mut eng,
                    &mut mtp,
                    &prompts[0].1,
                    max_new,
                    3,
                    false,
                    cfg,
                    arm,
                    &mut scratch_q,
                )?;
                if arm == Arm1653::A {
                    a_ms.push(r.e2e_ms);
                } else {
                    c_ms.push(r.e2e_ms);
                }
            }
        }
        let ma = a_ms.iter().sum::<f64>() / a_ms.len() as f64;
        let mc = c_ms.iter().sum::<f64>() / c_ms.len() as f64;
        println!(
            "CTRL_1653 name={cname} A={ma:.2}ms C={mc:.2}ms ratio={:.4}",
            mc / ma
        );
    }

    Ok(())
}
