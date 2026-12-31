//! Gate 3 & Gate 5 unit, `0-ULP` parity, error-join, and adaptive-gate tests for Issue `#1596`
//! (Qwen3.8 Full-Vocab Sampled MTP Row 0 + Row 1 Parallel CPU Distribution Build).

use leansonic_core::blocks::spec::mtp::{ParallelRow01Mode1596, SpecTargetModel, SpecVerifyRunner};
use leansonic_core::generated_low_ir::{
    spec_verify_par_row01_adaptive_allow_1596_ir, spec_verify_par_row01_eligible_1596_ir,
};
use leansonic_core::spec_sampling::{truncated_distribution, SamplingConfig};

struct MockTarget {
    rows: Vec<Vec<f32>>,
    fail_row: Option<usize>,
}

impl SpecTargetModel for MockTarget {
    fn vocab_size(&self) -> usize {
        self.rows[0].len()
    }
    fn max_verify_batch(&self) -> usize {
        self.rows.len()
    }
    fn forward_verify_tokens(&mut self, seq: &[u32]) -> Result<Vec<u32>, String> {
        Ok(vec![0; seq.len()])
    }
    fn copy_verify_logits_row(&self, row: usize, out: &mut [f32]) -> Result<(), String> {
        if self.fail_row == Some(row) {
            return Err(format!("injected GPU error on row {row}"));
        }
        out.copy_from_slice(&self.rows[row]);
        Ok(())
    }
    fn commit_or_rollback_verify_row(&mut self, _commit_row: usize) -> Result<(), String> {
        Ok(())
    }
}

fn make_logits(vocab: usize, seed: u64) -> Vec<f32> {
    let mut x = seed ^ 0x9E37_79B9_7F4A_7C15;
    (0..vocab)
        .map(|i| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let u = ((x & 0xFFFF) as f32) / 65535.0;
            if i == (seed as usize % vocab) {
                6.0
            } else {
                (u - 0.5) * 4.0
            }
        })
        .collect()
}

#[test]
fn mtp_parallel_row01_zero_ulp_parity_all_outcomes_1596() {
    let vocab = 1024usize;
    let cfg = SamplingConfig {
        temperature: 1.0,
        top_k: 0,
        top_p: 1.0,
        seed: 1560,
    };

    // Test k=1 (bonus from row 1), k=2, k=3 across 24 seeds (accept all, reject 0, reject 1, reject 2)
    for k in [1usize, 2, 3] {
        for seed_idx in 0u64..24 {
            let rows: Vec<Vec<f32>> = (0..=k)
                .map(|r| make_logits(vocab, 100 + seed_idx * 17 + r as u64))
                .collect();
            let draft_qs: Vec<Vec<(u32, f64)>> = (0..k)
                .map(|r| {
                    // Mix high-agreement and low-agreement draft distributions
                    let s = if seed_idx % 3 == 0 {
                        100 + seed_idx * 17 + r as u64
                    } else {
                        500 + seed_idx * 31 + r as u64
                    };
                    truncated_distribution(&make_logits(vocab, s), cfg)
                })
                .collect();
            let mut seq = vec![42u32];
            for q in draft_qs.iter().take(k) {
                seq.push(q[0].0);
            }
            let target = MockTarget {
                rows,
                fail_row: None,
            };

            let mut ra = SpecVerifyRunner::new();
            ra.set_parallel_row01_mode_1596(ParallelRow01Mode1596::Serial);
            let mut buf_a = vec![0.0f32; vocab];
            let res_a = ra
                .verify_sampled_batch(&target, &seq, &draft_qs, cfg, seed_idx * 5, &mut buf_a)
                .unwrap();

            let mut rb = SpecVerifyRunner::new();
            rb.set_parallel_row01_mode_1596(ParallelRow01Mode1596::AlwaysParallel);
            let mut buf_b = vec![0.0f32; vocab];
            let res_b = rb
                .verify_sampled_batch(&target, &seq, &draft_qs, cfg, seed_idx * 5, &mut buf_b)
                .unwrap();

            assert_eq!(res_a, res_b, "k={k} seed={seed_idx}: (acc, next) mismatch");
            assert_eq!(
                buf_a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                buf_b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "k={k} seed={seed_idx}: final row_logits bits mismatch"
            );
        }
    }
}

#[test]
fn mtp_parallel_row01_error_propagation_and_adaptive_gate_1596() {
    let vocab = 256usize;
    let cfg = SamplingConfig {
        temperature: 1.0,
        top_k: 0,
        top_p: 1.0,
        seed: 1560,
    };

    // 1. Injected GPU error on row 1 MUST propagate cleanly (worker joined, error never hidden)
    let rows = vec![make_logits(vocab, 1), make_logits(vocab, 2)];
    let q0 = truncated_distribution(&rows[0], cfg);
    let target_err = MockTarget {
        rows: rows.clone(),
        fail_row: Some(1),
    };
    let mut rb = SpecVerifyRunner::new();
    rb.set_parallel_row01_mode_1596(ParallelRow01Mode1596::AlwaysParallel);
    let mut buf = vec![0.0f32; vocab];
    let err = rb
        .verify_sampled_batch(
            &target_err,
            &[1, q0[0].0],
            std::slice::from_ref(&q0),
            cfg,
            0,
            &mut buf,
        )
        .unwrap_err();
    assert!(err.contains("injected GPU error on row 1"));

    // 2. Arm C adaptive gate: first 8 windows serial; all-reject stays serial forever;
    //    all-accept activates parallel on window 9+
    let mut rc_rej = SpecVerifyRunner::new();
    rc_rej.set_parallel_row01_mode_1596(ParallelRow01Mode1596::AdaptiveGated);
    let mut bad_q = vec![(0u32, 1.0f64)];
    let mut high_row0 = vec![-20.0f32; vocab];
    high_row0[1] = 20.0; // p(0) ~= 0 -> guaranteed reject on draft token 0
    let target_rej = MockTarget {
        rows: vec![high_row0, make_logits(vocab, 9)],
        fail_row: None,
    };
    for step in 0..16u64 {
        let (a, _) = rc_rej
            .verify_sampled_batch(&target_rej, &[1, 0], &[bad_q.clone()], cfg, step, &mut buf)
            .unwrap();
        assert_eq!(a, 0);
    }
    let (elig, par_launches, discarded) = rc_rej.par1596_stats();
    assert_eq!(elig, 16);
    assert_eq!(
        par_launches, 0,
        "all-reject must never launch parallel under Arm C"
    );
    assert_eq!(discarded, 0);

    let mut rc_acc = SpecVerifyRunner::new();
    rc_acc.set_parallel_row01_mode_1596(ParallelRow01Mode1596::AdaptiveGated);
    bad_q[0] = (1, 1.0); // p(1) ~= 1 -> guaranteed accept on draft token 1
    for step in 0..12u64 {
        let (a, _) = rc_acc
            .verify_sampled_batch(&target_rej, &[1, 1], &[bad_q.clone()], cfg, step, &mut buf)
            .unwrap();
        assert_eq!(a, 1);
    }
    let (elig2, par_launches2, _) = rc_acc.par1596_stats();
    assert_eq!(elig2, 12);
    assert_eq!(
        par_launches2, 4,
        "first 8 warmup serial, windows 9..=12 parallel"
    );

    // 3. Single-core override suppresses parallel launch cleanly
    let mut rb_1core = SpecVerifyRunner::new();
    rb_1core.set_parallel_row01_mode_1596(ParallelRow01Mode1596::AlwaysParallel);
    rb_1core.set_avail_cores_override_1596(Some(1));
    let _ = rb_1core
        .verify_sampled_batch(&target_rej, &[1, 1], &[bad_q], cfg, 0, &mut buf)
        .unwrap();
    assert_eq!(rb_1core.par1596_stats().1, 0);

    // 4. Lean LowRustIR guards
    assert!(spec_verify_par_row01_eligible_1596_ir(1, 2, 4, true, 2));
    assert!(!spec_verify_par_row01_eligible_1596_ir(0, 2, 4, true, 2));
    assert!(!spec_verify_par_row01_eligible_1596_ir(1, 1, 4, true, 2));
    assert!(!spec_verify_par_row01_eligible_1596_ir(1, 2, 4, false, 2));
    assert!(!spec_verify_par_row01_eligible_1596_ir(1, 2, 4, true, 1));
    assert!(!spec_verify_par_row01_adaptive_allow_1596_ir(7, 7));
    assert!(!spec_verify_par_row01_adaptive_allow_1596_ir(8, 3));
    assert!(spec_verify_par_row01_adaptive_allow_1596_ir(8, 4));
}
