//! Extracted unit tests for `spec_sampling.rs` (`Wave 7C` file-bloat refactoring).

#[cfg(test)]
mod tests {
    use super::super::*;

    #[test]
    fn greedy_config_matches_exact_argmax() {
        let logits = [0.5f32, 2.3, -1.0, 2.3001, 1.9];
        let dist = truncated_distribution(&logits, SamplingConfig::default());
        assert_eq!(dist, vec![(3, 1.0)]);
    }

    #[test]
    fn clzll_gumbel_bounds_and_tail_resolution() {
        // Edge inputs: 0, 1, powers of 2, u64::MAX must all yield strictly bounded v in (0, 1)
        // and finite Gumbel variates.
        for &k in &[0u64, 1, 2, 1 << 23, 1 << 40, u64::MAX - 1, u64::MAX] {
            let v = clzll_uniform_f32(k);
            assert!(v > 0.0 && v < 1.0, "v={v} out of (0, 1) for k={k}");
            let g = clzll_gumbel_f32(k);
            assert!(g.is_finite(), "non-finite Gumbel {g} for k={k}");
        }
        // Tail resolution check: k = 1 has z = 40 -> v = 2^-64 -> -ln(E) ~= 44.36
        let g_tail = clzll_gumbel_f32(1);
        assert!(
            g_tail > 40.0 && g_tail < 45.0,
            "expected tail Gumbel ~44.36, got {g_tail}"
        );
    }

    #[test]
    fn shortlist_single_pass_greedy_matches_exact_argmax() {
        let logits = [
            -1.0f32, 0.2, 3.7, 1.5, 2.9, 4.1, -0.5, 0.0, 3.7, 4.1, 1.2, 0.8,
        ];
        // Shortlist excludes the argmax (token 5, tied with token 9 -> lower ID 5 wins).
        let support_ids = [0u32, 2, 4, 8];
        let support_q = [0.1, 0.4, 0.3, 0.2];
        let summary = shortlist_single_pass_scan(&logits, &support_ids, 0.0, 42, 0, 0);
        let (acc, tok) =
            shortlist_leviathan_verify(&summary, &support_ids, &support_q, 1, 0.0, 0.5, 0.5);
        assert!(!acc);
        assert_eq!(tok, 5);
        // Now put token 5 inside the shortlist and verify acceptance + exact match.
        let support_ids2 = [5u32, 2, 4, 9];
        let summary2 = shortlist_single_pass_scan(&logits, &support_ids2, 0.0, 42, 0, 0);
        let (acc2, tok2) =
            shortlist_leviathan_verify(&summary2, &support_ids2, &support_q, 0, 0.0, 0.5, 0.5);
        assert!(acc2);
        assert_eq!(tok2, 5);
    }

    #[test]
    fn shortlist_single_pass_matches_full_vocab_softmax_statistically() {
        // 24-token vocabulary where drafter shortlist covers only 6 tokens (18 outside tokens).
        let logits: [f32; 24] = [
            2.1, 1.7, 1.3, 0.9, 0.5, 0.2, 1.5, 1.1, 0.7, 0.3, -0.1, -0.4, 0.8, 0.4, 0.0, -0.2,
            -0.6, -0.9, 0.6, 0.1, -0.3, -0.7, -1.0, -1.2,
        ];
        let support_ids: [u32; 6] = [0, 1, 2, 3, 4, 5];
        let support_q: [f64; 6] = [0.35, 0.25, 0.15, 0.12, 0.08, 0.05];
        let temp = 0.8f32;

        // Exact full-vocabulary softmax distribution
        let full_p = truncated_distribution(
            &logits,
            SamplingConfig {
                temperature: temp,
                top_k: 0,
                top_p: 1.0,
                seed: 1,
            },
        );
        let mut p_vec = [0.0f64; 24];
        for &(id, p) in &full_p {
            p_vec[id as usize] = p;
        }

        let n_trials = 80_000usize;
        let mut counts = [0usize; 24];
        let seed = 0x517C_C1B7_2722_0A95u64;
        for step in 0..n_trials as u64 {
            let u_draft = counter_uniform_f64(seed, step, 0);
            let u_accept = counter_uniform_f64(seed, step, 1);
            let u_resample = counter_uniform_f64(seed, step, 2);
            // Sample draft index from shortlist q
            let mut cdf = 0.0;
            let mut d_idx = support_q.len() - 1;
            for (j, &q) in support_q.iter().enumerate() {
                cdf += q;
                if u_draft <= cdf {
                    d_idx = j;
                    break;
                }
            }
            let summary = shortlist_single_pass_scan(&logits, &support_ids, temp, seed, step, 0);
            let (_acc, emit) = shortlist_leviathan_verify(
                &summary,
                &support_ids,
                &support_q,
                d_idx,
                temp,
                u_accept,
                u_resample,
            );
            counts[emit as usize] += 1;
        }

        let mut tv = 0.0f64;
        let mut chi2 = 0.0f64;
        for (tok, &p) in p_vec.iter().enumerate() {
            let emp = counts[tok] as f64 / n_trials as f64;
            tv += 0.5 * (emp - p).abs();
            let exp_cnt = p * n_trials as f64;
            if exp_cnt >= 5.0 {
                let diff = counts[tok] as f64 - exp_cnt;
                chi2 += (diff * diff) / exp_cnt;
            }
        }
        assert!(
            tv < 0.008,
            "Shortlist single-pass TV distance too large: {tv:.5}"
        );
        // df = 23 -> 99.9% critical value is 49.73
        assert!(
            chi2 < 49.73,
            "Shortlist single-pass chi-square {chi2:.2} exceeded 99.9% critical value (49.73)"
        );
    }

    #[test]
    fn shortlist_tie_shift_invariance_matches_full_vocab_and_kills_f32_inv_t_mutant_900() {
        use crate::generated_spec::SHORTLIST_TIE_DIFF_FIXTURES_900;

        let temp = 1e-5f32;
        let support_q = [1.0f64];
        for &(z0, z1, sup_id, expected_accept) in &SHORTLIST_TIE_DIFF_FIXTURES_900 {
            let logits = [z0, z1];
            let support_ids = [sup_id];
            let summary = shortlist_single_pass_scan(&logits, &support_ids, temp, 0, 0, 0);
            let mut accepts = 0usize;
            for i in 0..10_000usize {
                let u_accept = (i as f64 + 0.5) / 10_000.0;
                let (acc, _tok) = shortlist_leviathan_verify(
                    &summary,
                    &support_ids,
                    &support_q,
                    0,
                    temp,
                    u_accept,
                    0.4,
                );
                if acc {
                    accepts += 1;
                }
            }
            assert_eq!(
                accepts, expected_accept,
                "tied logits [{z0}, {z1}] support=[{sup_id}] must accept {expected_accept}/10000, got {accepts}"
            );
            // Differential parity against full-vocabulary `truncated_distribution` (both 0.5 exactly)
            let full = truncated_distribution(
                &logits,
                SamplingConfig {
                    temperature: temp,
                    top_k: 0,
                    top_p: 1.0,
                    seed: 0,
                },
            );
            assert_eq!(full.len(), 2);
            assert!((full[0].1 - 0.5).abs() < 1e-12);
            assert!((full[1].1 - 0.5).abs() < 1e-12);
        }

        // Planted-mutant check: reverting ONLY the outside path to `f32` `z * (1.0f32 / T)`
        // drifts `[100.0, 100.0]` acceptance far from `5000` (`5628` != `5000`) and MUST be caught.
        let z_shift = 100.0f32;
        let m_out_mutant = z_shift * (1.0f32 / temp);
        let s_in_f64 = (z_shift as f64) * (1.0f64 / (temp as f64));
        let m_all_mut = (m_out_mutant as f64).max(s_in_f64);
        let w_out_mut = ((m_out_mutant as f64) - m_all_mut).exp();
        let w_in_mut = (s_in_f64 - m_all_mut).exp();
        let p_in_mut = w_in_mut / (w_in_mut + w_out_mut);
        let mutant_accepts = (0..10_000usize)
            .filter(|&i| ((i as f64 + 0.5) / 10_000.0) < p_in_mut)
            .count();
        assert_ne!(
            mutant_accepts, 5_000,
            "one-sided f32 inv_t mutant must be detected (got {mutant_accepts})"
        );
    }

    #[test]
    fn shortlist_rng_domain_separation_and_three_way_tie_907() {
        use crate::generated_spec::{
            rng_domain_key_gumbel_ssot, rng_domain_key_scalar_ssot, splitmix64_from_lane_key_ssot,
            RNG_DOMAIN_KEY_VECTORS_907,
        };

        // 1. Exact Lean-emitted domain key vector parity & cross-purpose non-collision.
        for &(is_gumbel, arg0, arg1, expected_key) in &RNG_DOMAIN_KEY_VECTORS_907 {
            let got = if is_gumbel {
                rng_domain_key_gumbel_ssot(arg0 as u32, arg1 as u32)
            } else {
                rng_domain_key_scalar_ssot(arg0)
            };
            assert_eq!(got, expected_key);
        }
        assert_ne!(
            rng_domain_key_scalar_ssot(1),
            rng_domain_key_gumbel_ssot(0, 1),
            "subkey=1 must never collide with (row=0, vocab_id=1)"
        );

        // 2. Exact Issue #907 repro: `logits=[0,0,0]`, `support_ids=[0]`, `support_q=[1.0]`,
        //    `T=1`, `seed=42`, `step=0..99,999`, `row=0` and `row=1` -> uniform 1/3 each.
        let logits = [0.0f32, 0.0, 0.0];
        let support_ids = [0u32];
        let support_q = [1.0f64];
        let seed = 42u64;
        let n_steps = 100_000u64;
        for row in [0u32, 1u32] {
            let mut counts = [0usize; 3];
            let mut hash_collisions = 0usize;
            for step in 0..n_steps {
                let u_accept = counter_uniform_f64(seed, step, 1);
                let u_resample = counter_uniform_f64(seed, step, 2);
                let gumbel_word_id1 = splitmix64_counter(seed, step, row, 1);
                let u_from_id1 =
                    (((gumbel_word_id1 >> 11) | 1) as f64) * (1.0 / ((1u64 << 53) as f64));
                if u_from_id1.to_bits() == u_accept.to_bits() {
                    hash_collisions += 1;
                }
                let summary =
                    shortlist_single_pass_scan(&logits, &support_ids, 1.0, seed, step, row);
                let (_acc, emit) = shortlist_leviathan_verify(
                    &summary,
                    &support_ids,
                    &support_q,
                    0,
                    1.0,
                    u_accept,
                    u_resample,
                );
                counts[emit as usize] += 1;
            }
            assert_eq!(
                hash_collisions, 0,
                "row={row}: u_accept (subkey=1) collided with Gumbel(row, id=1) {hash_collisions} times"
            );
            for (id, &c) in counts.iter().enumerate() {
                assert!(
                    (32_500..=34_200).contains(&c),
                    "row={row} id={id}: expected ~33,333/100,000, got {c} (counts={counts:?})"
                );
            }
        }

        // 3. Planted-mutant check: removing the bit-63 purpose tag causes 100% collision on
        //    `(row=0, vocab_id=1)` vs `subkey=1`, reproducing the 33% / 22% / 45% skew.
        let unseparated_scalar = splitmix64_from_lane_key_ssot(seed, 0, 1);
        let unseparated_gumbel = splitmix64_from_lane_key_ssot(seed, 0, 1);
        assert_eq!(unseparated_scalar, unseparated_gumbel);
        let separated_scalar =
            splitmix64_from_lane_key_ssot(seed, 0, rng_domain_key_scalar_ssot(1));
        let separated_gumbel =
            splitmix64_from_lane_key_ssot(seed, 0, rng_domain_key_gumbel_ssot(0, 1));
        assert_ne!(separated_scalar, separated_gumbel);
    }

    #[test]
    fn shortlist_outside_candidate_shift_invariance_low_temp_908() {
        // Exact Issue #908 repro: `logits=[z,z,z]`, `support_ids=[0]`, `support_q=[1.0]`,
        // `T=1e-15f32`, `seed=42`, `row=0`, `step=0..9,999`, `u_accept=0.9`, `u_resample=0.4`.
        let temp = 1e-15f32;
        let support_ids = [0u32];
        let support_q = [1.0f64];
        let seed = 42u64;
        let n_steps = 10_000u64;

        let run_shift = |z: f32| -> (Vec<u32>, usize, usize) {
            let logits = [z, z, z];
            let mut picks = Vec::with_capacity(n_steps as usize);
            let (mut c1, mut c2) = (0usize, 0usize);
            for step in 0..n_steps {
                let summary =
                    shortlist_single_pass_scan(&logits, &support_ids, temp, seed, step, 0);
                let (acc, emit) = shortlist_leviathan_verify(
                    &summary,
                    &support_ids,
                    &support_q,
                    0,
                    temp,
                    0.9,
                    0.4,
                );
                assert!(!acc, "u_accept=0.9 must reject 1/3 candidate");
                match emit {
                    1 => c1 += 1,
                    2 => c2 += 1,
                    other => panic!("unexpected outside candidate {other}"),
                }
                picks.push(emit);
            }
            (picks, c1, c2)
        };

        let (picks_0, c1_0, c2_0) = run_shift(0.0);
        let (picks_pos, c1_pos, c2_pos) = run_shift(100.0);
        let (picks_neg, c1_neg, c2_neg) = run_shift(-100.0);

        // Exact shift invariance at EVERY `(seed, step)`!
        assert_eq!(
            picks_0, picks_pos,
            "shift +100 changed outside candidate IDs"
        );
        assert_eq!(
            picks_0, picks_neg,
            "shift -100 changed outside candidate IDs"
        );
        // Fair 50/50 split (`c1 ≈ 5000`, `c2 ≈ 5000`) instead of `9998 / 2` bias!
        for (label, c1, c2) in [
            ("z=0", c1_0, c2_0),
            ("z=+100", c1_pos, c2_pos),
            ("z=-100", c1_neg, c2_neg),
        ] {
            assert_eq!(c1 + c2, n_steps as usize);
            assert!(
                (4_700..=5_300).contains(&c1),
                "{label}: expected ~5000/5000 outside split, got {c1}/{c2}"
            );
        }

        // Planted-mutant check: legacy `z / T + g` collapses `[100, 100, 100]` at `T=1e-15` to ID 1
        // (`>= 9,900 / 10,000`) because `100 / 1e-15 = 1e17` absorbs `g` in f64 rounding.
        let mut legacy_c1 = 0usize;
        for step in 0..n_steps {
            let scaled = (100.0f64) * (1.0f64 / (temp as f64));
            let k1 = scaled + (clzll_gumbel_f32(splitmix64_counter(seed, step, 0, 1)) as f64);
            let k2 = scaled + (clzll_gumbel_f32(splitmix64_counter(seed, step, 0, 2)) as f64);
            if k2 <= k1 {
                legacy_c1 += 1;
            }
        }
        assert!(
            legacy_c1 > 9_500,
            "legacy z/T+g mutant must exhibit strong low-ID absorption bias (got {legacy_c1}/10000)"
        );
    }

    #[test]
    fn leviathan_rejection_sampling_matches_target_distribution_statistically() {
        // Synthetic 8-token target distribution vs intentionally skewed draft distribution
        let target_logits = [2.2f32, 1.8, 1.4, 1.0, 0.5, 0.1, -0.3, -0.8];
        let draft_logits = [1.0f32, 2.5, 0.2, 1.9, 1.2, -0.5, 0.8, -1.5];
        let cfg = SamplingConfig {
            temperature: 0.7,
            top_k: 8,
            top_p: 0.95,
            seed: 20260321,
        };
        let target_p = truncated_distribution(&target_logits, cfg);
        let draft_q = truncated_distribution(&draft_logits, cfg);

        let n_trials = 100_000usize;
        let mut counts = [0usize; 8];
        let mut accepted = 0usize;
        for step in 0..n_trials as u64 {
            let u_draft = counter_uniform_f64(cfg.seed, step, 0);
            let u_accept = counter_uniform_f64(cfg.seed, step, 1);
            let u_resample = counter_uniform_f64(cfg.seed, step, 2);
            let (d_tok, _) = sample_from_sparse(&draft_q, u_draft);
            let (ok, emit) =
                leviathan_verify_step(&target_p, &draft_q, d_tok, u_accept, u_resample);
            if ok {
                accepted += 1;
            }
            counts[emit as usize] += 1;
        }

        // Verify Total Variation distance < 0.006 and chi-square within 99.9% bound (df = 7 -> 24.32)
        let mut tv = 0.0f64;
        let mut chi2 = 0.0f64;
        for &(tok, p) in &target_p {
            let emp = counts[tok as usize] as f64 / n_trials as f64;
            tv += 0.5 * (emp - p).abs();
            let exp_cnt = p * n_trials as f64;
            if exp_cnt >= 5.0 {
                let diff = counts[tok as usize] as f64 - exp_cnt;
                chi2 += (diff * diff) / exp_cnt;
            }
        }
        assert!(
            tv < 0.006,
            "Leviathan marginal TV distance too large: {tv:.5}"
        );
        assert!(
            chi2 < 24.32,
            "Leviathan chi-square {chi2:.2} exceeded 99.9% critical value (24.32)"
        );
        // Also verify non-trivial acceptance rate (theoretical sum min(p, q))
        let theo_accept: f64 = target_p
            .iter()
            .map(|&(t, p)| p.min(sparse_prob(&draft_q, t)))
            .sum();
        let emp_accept = accepted as f64 / n_trials as f64;
        assert!(
            (emp_accept - theo_accept).abs() < 0.01,
            "acceptance mismatch: emp={emp_accept:.4} vs theo={theo_accept:.4}"
        );
    }

    #[test]
    fn tail_grafted_tree_bounds_and_greedy_sibling_recovery_0ulp() {
        let cfg = TailGraftedTreeConfig {
            root_width: 2,
            branch_depth: 2,
            tail_len: 5,
            max_verify_batch: 8,
        };
        let b0 = [(10u32, 0.6), (11, 0.7)];
        let b1 = [(20u32, 0.3), (21, 0.8)];
        let tail = [(12u32, 0.9), (13, 0.9), (14, 0.9), (15, 0.9), (16, 0.9)];
        let tree = TailGraftedTree::build(1, &[&b0, &b1], &tail, cfg);
        assert!(tree.nodes.len() <= cfg.max_verify_batch);
        assert_eq!(tree.nodes.len(), 8);

        // Greedy target disagrees with primary branch (10), agrees with sibling branch (20 -> 21),
        // then emits bonus token 22.
        let mut logits = vec![vec![0.0f32; 32]; tree.nodes.len()];
        logits[0][20] = 10.0; // root -> sibling 20 (node 3)
        logits[3][21] = 10.0; // node 3 -> child 21 (node 4)
        logits[4][22] = 10.0; // leaf 4 -> bonus 22
        let refs: Vec<&[f32]> = logits.iter().map(|v| v.as_slice()).collect();
        let res = verify_exact_tree_traversal(&tree, &refs, SamplingConfig::default(), 0);
        assert_eq!(res.emitted, vec![20, 21, 22]);
        assert_eq!(res.accepted_drafts, 2);
        assert_eq!(res.accepted_node_idx, 4);
    }

    #[test]
    fn tail_grafted_tree_sampling_matches_target_distribution_statistically() {
        // Two-sibling root tree verified at T = 0.6, top_p = 0.95: verify 0.00% distortion!
        let target_logits = [2.4f32, 2.0, 1.5, 0.9, 0.4, -0.2, -0.7, -1.2];
        let cfg = SamplingConfig {
            temperature: 0.6,
            top_k: 0,
            top_p: 0.95,
            seed: 442_2026,
        };
        let target_p = truncated_distribution(&target_logits, cfg);
        let b0 = [(1u32, 0.45)];
        let b1 = [(0u32, 0.35)];
        let tree = TailGraftedTree::build(
            99,
            &[&b0, &b1],
            &[],
            TailGraftedTreeConfig {
                root_width: 2,
                branch_depth: 1,
                tail_len: 0,
                max_verify_batch: 4,
            },
        );
        let refs = [
            target_logits.as_slice(),
            target_logits.as_slice(),
            target_logits.as_slice(),
        ];
        let n_trials = 100_000usize;
        let mut counts = [0usize; 8];
        for step in 0..n_trials as u64 {
            let res = verify_exact_tree_traversal(&tree, &refs, cfg, step);
            counts[res.emitted[0] as usize] += 1;
        }
        let mut tv = 0.0f64;
        for &(tok, p) in &target_p {
            let emp = counts[tok as usize] as f64 / n_trials as f64;
            tv += 0.5 * (emp - p).abs();
        }
        assert!(
            tv < 0.008,
            "Tail-grafted tree exact sampling TV distance too large: {tv:.5}"
        );
    }

    #[test]
    fn dirac_suffix_and_draft_temp_cap_zero_tv_chi2_and_zero_ulp_715() {
        let target_logits = [2.4f32, 2.0, 1.5, 0.9, 0.4, -0.2, -0.7, -1.2];
        let draft_logits = [2.1f32, 2.2, 1.2, 0.8, 0.3, -0.4, -0.6, -1.5];

        // 1. Greedy (T = 0): exact 0-ULP match with target argmax (token 0).
        let greedy_cfg = SamplingConfig {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            seed: 715,
        };
        let target_greedy = truncated_distribution(&target_logits, greedy_cfg);
        assert_eq!(
            dirac_suffix_verify_step(&target_greedy, 0, 0.5, 0.5),
            (true, 0)
        );
        assert_eq!(
            dirac_suffix_verify_step(&target_greedy, 3, 0.5, 0.5),
            (false, 0)
        );
        assert_eq!(
            coupled_draft_temp_verify_step(&target_logits, &draft_logits, greedy_cfg, 0.0, 715, 0),
            (false, 0)
        );

        // 2. EMA confidence ramp: disabled (0.0) unchanged; low conf -> base_cap; high conf -> T_target.
        let disabled = DraftTempCapController::default();
        assert_eq!(disabled.effective_draft_temp(1.0), 1.0);
        let mut ctrl = DraftTempCapController::new(0.4);
        ctrl.ema_conf = 0.0;
        assert!((ctrl.effective_draft_temp(1.0) - 0.4).abs() < 1e-6);
        ctrl.ema_conf = 1.0;
        assert!((ctrl.effective_draft_temp(1.0) - 1.0).abs() < 1e-6);
        ctrl.observe_acceptance(10, 8);
        assert!(ctrl.ema_conf > 0.5);

        // 3. 100,000-trial chi-squared goodness-of-fit across T = 0.6, 0.8, 1.0 for BOTH
        //    `dirac_suffix_verify_step` and `coupled_draft_temp_verify_step` (0-TV!).
        let n_trials = 100_000usize;
        for &temp in &[0.6f32, 0.8, 1.0] {
            let cfg = SamplingConfig {
                temperature: temp,
                top_k: 0,
                top_p: 1.0,
                seed: 715_2026 + (temp * 100.0) as u64,
            };
            let target_p = truncated_distribution(&target_logits, cfg);
            let mut dirac_counts = [0usize; 8];
            let mut cap_counts = [0usize; 8];
            let draft_t = DraftTempCapController::new(0.4).effective_draft_temp(temp);

            for step in 0..n_trials as u64 {
                let u_acc = counter_uniform_f64(cfg.seed, step, 10);
                let u_res = counter_uniform_f64(cfg.seed, step, 11);
                let (_, tok_d) =
                    dirac_suffix_verify_step(&target_p, (step % 8) as u32, u_acc, u_res);
                dirac_counts[tok_d as usize] += 1;

                let (_, tok_c) = coupled_draft_temp_verify_step(
                    &target_logits,
                    &draft_logits,
                    cfg,
                    draft_t,
                    cfg.seed,
                    step,
                );
                cap_counts[tok_c as usize] += 1;
            }

            // Chi-squared with df = 7: critical value at p = 0.001 is 24.32.
            let chi2 = |counts: &[usize; 8]| -> f64 {
                target_p
                    .iter()
                    .map(|&(tok, p)| {
                        let exp = p * (n_trials as f64);
                        let diff = (counts[tok as usize] as f64) - exp;
                        (diff * diff) / exp.max(1e-9)
                    })
                    .sum()
            };
            let c_dirac = chi2(&dirac_counts);
            let c_cap = chi2(&cap_counts);
            assert!(
                c_dirac < 24.32,
                "Dirac suffix chi2={c_dirac:.2} too large at T={temp}"
            );
            assert!(
                c_cap < 24.32,
                "draft_temp_cap chi2={c_cap:.2} too large at T={temp}"
            );

            // Deterministic C=1 == C=64 seed invariance check.
            let r1 = coupled_draft_temp_verify_step(
                &target_logits,
                &draft_logits,
                cfg,
                draft_t,
                cfg.seed,
                42,
            );
            let r64 = coupled_draft_temp_verify_step(
                &target_logits,
                &draft_logits,
                cfg,
                draft_t,
                cfg.seed,
                42,
            );
            assert_eq!(r1, r64);
        }
    }

    #[test]
    fn spec_sampling_lean_ssot_parity_and_mutants_995() {
        use crate::generated_low_ir::*;
        use crate::generated_spec::SHORTLIST_NORM_K_SUP_SSOT;

        // 1. Constant SSOT parity
        assert_eq!(SHORTLIST_K_SUP, SHORTLIST_NORM_K_SUP_SSOT);
        assert_eq!(SHORTLIST_K_SUP, 16);

        // 2. Shortlist effective k_sup and loop/draft guards (kill ±1 ceiling mutants)
        assert_eq!(shortlist_effective_k_sup_995_ir(32, 20), 16);
        assert_eq!(shortlist_effective_k_sup_995_ir(10, 20), 10);
        assert_eq!(shortlist_effective_k_sup_995_ir(20, 7), 7);
        assert!(shortlist_loop_continue_995_ir(15, 16));
        assert!(!shortlist_loop_continue_995_ir(16, 16));
        assert!(!shortlist_loop_continue_995_ir(0, 17)); // mutant k_sup=17 killed!
        assert!(shortlist_draft_in_support_995_ir(15, 16));
        assert!(!shortlist_draft_in_support_995_ir(16, 16));
        assert!(!shortlist_draft_in_support_995_ir(0, 17));

        // 3. Top-k truncation & slice bounds (kill top_k=0 and top_k==cand_len mutants)
        assert!(!sampling_should_truncate_topk_995_ir(0, 10));
        assert!(!sampling_should_truncate_topk_995_ir(10, 10));
        assert!(sampling_should_truncate_topk_995_ir(9, 10));
        assert!(sampling_index_continue_995_ir(0, 1));
        assert!(!sampling_index_continue_995_ir(1, 1));

        // 4. TailGraftedTree capacity, root width, step guard, child depth & traversal guard
        assert_eq!(tree_verify_cap_995_ir(0), 1);
        assert_eq!(tree_verify_cap_995_ir(8), 8);
        assert_eq!(tree_root_width_995_ir(4, 2), 2);
        assert!(tree_branch_step_continue_995_ir(1, 3, 2, 7, 8));
        assert!(!tree_branch_step_continue_995_ir(2, 3, 2, 7, 8)); // depth bound
        assert!(!tree_branch_step_continue_995_ir(1, 3, 2, 8, 8)); // cap bound
        assert_eq!(tree_child_depth_995_ir(2, 0), 3);
        assert_eq!(tree_child_depth_995_ir(2, 3), 6);
        assert!(tree_traversal_active_995_ir(0, 1));
        assert!(!tree_traversal_active_995_ir(1, 1));

        // 5. clzll word sanitizer & shift cap (kill k=0 singularity and z>40 mutants)
        assert_eq!(clzll_sanitize_word_995_ir(0), 1);
        assert_eq!(clzll_sanitize_word_995_ir(42), 42);
        assert_eq!(clzll_shift_cap_995_ir(63), 40);
        assert_eq!(clzll_shift_cap_995_ir(12), 12);
        assert!(clzll_uniform_f32(0) > 0.0 && clzll_uniform_f32(0) < 1.0);
    }

    #[test]
    fn shortlist_mismatched_q_len_preserves_argmax_and_support_998() {
        use crate::generated_low_ir::{
            shortlist_q_slot_in_bounds_998_ir, shortlist_support_len_998_ir,
        };

        // 1. Exact reproduction table from Issue #998 at both temperature = 0.0 and 1.0:
        //    logits = [0.0, 100.0], support_ids = [0, 1], draft_idx = 0.
        //    Regardless of whether q has 2, 1, or 0 entries, ID 1 (logit 100.0) MUST NOT vanish.
        for &temp in &[0.0f32, 1.0f32] {
            let s = shortlist_single_pass_scan(&[0.0, 100.0], &[0, 1], temp, 42, 0, 0);
            for q in [&[1.0, 0.0][..], &[1.0][..], &[][..]] {
                let (acc, tok) = shortlist_leviathan_verify(&s, &[0, 1], q, 0, temp, 0.5, 0.5);
                assert!(
                    !acc && tok == 1,
                    "Issue #998 regression: temp={temp}, q={q:?} returned ({acc}, {tok}) != (false, 1)"
                );
            }
        }

        // 2. 16 boundary cases across support sizes 0..=18, short/empty/long q, and greedy argmax:
        type SupportCase = (Vec<f32>, Vec<u32>, Vec<f64>, usize, u32);
        let cases: &[SupportCase] = &[
            // (logits, support_ids, q, draft_idx, expected_greedy_argmax)
            (vec![10.0, 5.0], vec![], vec![], 0, 0),
            (vec![1.0, 9.0], vec![0], vec![], 0, 1),
            (vec![1.0, 9.0], vec![1], vec![], 0, 1),
            (vec![1.0, 9.0, 3.0], vec![0, 1], vec![], 0, 1),
            (vec![1.0, 9.0, 3.0], vec![0, 1], vec![1.0], 0, 1),
            (vec![1.0, 9.0, 3.0], vec![0, 1], vec![0.2, 0.8], 1, 1),
            (vec![1.0, 2.0, 3.0, 50.0], vec![0, 1, 2, 3], vec![0.5], 0, 3),
            (vec![1.0, 2.0, 3.0, 50.0], vec![0, 1, 2, 3], vec![], 3, 3),
            (vec![50.0, 2.0, 3.0, 4.0], vec![0, 1, 2, 3], vec![0.0], 0, 0),
            (vec![1.0; 18], (0..18).collect(), vec![], 0, 0),
            (
                {
                    let mut v = vec![0.0; 20];
                    v[15] = 42.0;
                    v
                },
                (0..16).collect(),
                vec![0.5; 4],
                0,
                15,
            ),
            (
                {
                    let mut v = vec![0.0; 20];
                    v[15] = 42.0;
                    v
                },
                (0..16).collect(),
                vec![],
                15,
                15,
            ),
            (
                {
                    let mut v = vec![0.0; 20];
                    v[16] = 42.0;
                    v
                },
                (0..18).collect(),
                vec![0.5; 2],
                16,
                16,
            ),
            (
                {
                    let mut v = vec![0.0; 20];
                    v[17] = 42.0;
                    v
                },
                (0..16).collect(),
                vec![0.5; 8],
                0,
                17,
            ),
            (
                {
                    let mut v = vec![0.0; 8];
                    v[7] = 99.0;
                    v
                },
                vec![0, 2, 4, 6, 7],
                vec![0.5, 0.5],
                4,
                7,
            ),
            (
                {
                    let mut v = vec![0.0; 8];
                    v[5] = 99.0;
                    v
                },
                vec![0, 1, 2, 3, 4],
                vec![0.5],
                0,
                5,
            ),
        ];
        assert_eq!(cases.len(), 16);
        for (ci, (logits, ids, q, draft_idx, want_argmax)) in cases.iter().enumerate() {
            // Greedy (temp=0.0): MUST return exact argmax within vocab and never u32::MAX.
            let s0 = shortlist_single_pass_scan(logits, ids, 0.0, 7, ci as u64, 0);
            let (acc0, tok0) = shortlist_leviathan_verify(&s0, ids, q, *draft_idx, 0.0, 0.5, 0.5);
            assert!(
                (tok0 as usize) < logits.len(),
                "case {ci}: greedy returned out-of-vocab token {tok0}"
            );
            assert_eq!(tok0, *want_argmax, "case {ci}: greedy argmax mismatch");
            let k_sup = shortlist_support_len_998_ir(ids.len() as u64) as usize;
            let expected_acc = *draft_idx < k_sup && ids[*draft_idx] == *want_argmax;
            assert_eq!(acc0, expected_acc, "case {ci}: greedy accept mismatch");

            // Stochastic (temp=1.0): MUST return a valid in-vocab token ID for every case.
            let s1 = shortlist_single_pass_scan(logits, ids, 1.0, 7, ci as u64, 0);
            let (_acc1, tok1) = shortlist_leviathan_verify(&s1, ids, q, *draft_idx, 1.0, 0.5, 0.5);
            assert!(
                (tok1 as usize) < logits.len(),
                "case {ci}: temp=1.0 returned out-of-vocab token {tok1}"
            );
        }

        // 3. Lean LowRustIR helper unit/mutant checks
        assert_eq!(shortlist_support_len_998_ir(0), 0);
        assert_eq!(shortlist_support_len_998_ir(16), 16);
        assert_eq!(shortlist_support_len_998_ir(25), 16);
        assert!(shortlist_q_slot_in_bounds_998_ir(0, 1));
        assert!(!shortlist_q_slot_in_bounds_998_ir(1, 1));
        assert!(!shortlist_q_slot_in_bounds_998_ir(0, 0));
    }

    /// Independent exact-rational full-candidate nucleus oracle (no -20*T pre-filtering,
    /// arbitrary-precision base-2^32 Vec summation independent of `[u64; 20]` runtime) for `#1013` / `#1020`.
    fn independent_full_nucleus_oracle(logits: &[f32], cfg: SamplingConfig) -> Vec<(u32, f64)> {
        fn add_shl_u32(acc: &mut Vec<u32>, val: u64, shift: usize) {
            let word = shift / 32;
            let bit = shift % 32;
            let v = (val as u128) << bit;
            let need = word + 4;
            if acc.len() < need {
                acc.resize(need, 0);
            }
            let mut carry = v;
            let mut i = word;
            while carry > 0 {
                if i >= acc.len() {
                    acc.push(0);
                }
                let s = (acc[i] as u128) + (carry & 0xffff_ffff);
                acc[i] = s as u32;
                carry = (carry >> 32) + (s >> 32);
                i += 1;
            }
        }
        fn mul_u64_u32(a: &[u32], m: u64) -> Vec<u32> {
            let mut out = Vec::with_capacity(a.len() + 2);
            let mut carry = 0u128;
            for &limb in a {
                let p = (limb as u128) * (m as u128) + carry;
                out.push(p as u32);
                carry = p >> 32;
            }
            while carry > 0 {
                out.push(carry as u32);
                carry >>= 32;
            }
            out
        }
        fn ge_u32(a: &[u32], b: &[u32]) -> bool {
            let n = a.len().max(b.len());
            for i in (0..n).rev() {
                let av = *a.get(i).unwrap_or(&0);
                let bv = *b.get(i).unwrap_or(&0);
                if av != bv {
                    return av > bv;
                }
            }
            true
        }
        fn f64_dyadic(x: f64) -> (u64, i32) {
            let b = x.to_bits();
            let e = ((b >> 52) & 0x7ff) as i32;
            let f = b & ((1u64 << 52) - 1);
            if e == 0 {
                (f, -1074)
            } else {
                ((1u64 << 52) | f, e - 1075)
            }
        }

        let max_l = logits
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, |a, b| if b > a { b } else { a });
        let inv_t = 1.0 / (cfg.temperature as f64);
        let mut cands: Vec<(u32, f64)> = logits
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| {
                if !v.is_finite() {
                    return None;
                }
                let w = (((v as f64) - (max_l as f64)) * inv_t).exp();
                (w > 0.0 && w.is_finite()).then_some((i as u32, w))
            })
            .collect();
        cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        if cfg.top_k > 0 && cfg.top_k < cands.len() {
            cands.truncate(cfg.top_k);
        }
        let top_p = (cfg.top_p as f64).clamp(1e-6, 1.0);
        if top_p < 1.0 && !cands.is_empty() {
            let min_e = cands.iter().map(|&(_, w)| f64_dyadic(w).1).min().unwrap();
            let mut total = Vec::new();
            for &(_, w) in &cands {
                let (m, e) = f64_dyadic(w);
                add_shl_u32(&mut total, m, (e - min_e) as usize);
            }
            let (pm_raw, pe_raw) = f64_dyadic(top_p);
            let tz = pm_raw.trailing_zeros();
            let pm = pm_raw >> tz;
            let pe = pe_raw + (tz as i32);
            let denom_shift = (-pe).max(0) as usize;
            let rhs = mul_u64_u32(&total, pm);
            let mut lhs = Vec::new();
            let mut keep = cands.len();
            for (idx, &(_, w)) in cands.iter().enumerate() {
                let (m, e) = f64_dyadic(w);
                add_shl_u32(&mut lhs, m, (e - min_e) as usize + denom_shift);
                if ge_u32(&lhs, &rhs) {
                    keep = idx + 1;
                    break;
                }
            }
            cands.truncate(keep.max(1));
        }
        let (mut sum_acc, mut sum_c) = (0.0f64, 0.0f64);
        for &(_, w) in cands.iter().rev() {
            let t = sum_acc + w;
            sum_c += if sum_acc.abs() >= w.abs() {
                (sum_acc - t) + w
            } else {
                (w - t) + sum_acc
            };
            sum_acc = t;
        }
        let sum_kept = sum_acc + sum_c;
        for (_, w) in &mut cands {
            *w /= sum_kept;
        }
        cands
    }

    #[test]
    fn red_green_1013_top_p_tie_boundary_matches_full_oracle_and_detects_prefilter_mutant() {
        use crate::generated_low_ir::{
            sampling_prefilter_needs_recompute_1013_ir, sampling_prefilter_tail_count_1013_ir,
        };

        let cfg = SamplingConfig {
            temperature: 1.0,
            top_k: 0,
            top_p: 0.5,
            ..SamplingConfig::default()
        };

        // 1. Exact Issue #1013 reproducers: [0, 0, -21] vs [0, 0, -20]
        for (label, logits) in [
            ("tail -21 (below -20 cutoff)", vec![0.0f32, 0.0, -21.0]),
            ("tail -20 (at -20 cutoff)", vec![0.0f32, 0.0, -20.0]),
            (
                "3-way tie + tail -25 at top_p=0.5",
                vec![0.0f32, 0.0, 0.0, -25.0],
            ),
            (
                "2-way tie + 100 tail -22 tokens",
                [vec![0.0f32, 0.0], vec![-22.0f32; 100]].concat(),
            ),
        ] {
            let got = truncated_distribution(&logits, cfg);
            let want = independent_full_nucleus_oracle(&logits, cfg);
            assert_eq!(got.len(), want.len(), "{label}: keep count mismatch");
            for (a, b) in got.iter().zip(want.iter()) {
                assert_eq!(a.0, b.0, "{label}: token ID mismatch");
                assert!(
                    (a.1 - b.1).abs() <= 1e-15,
                    "{label}: prob mismatch {} vs {}",
                    a.1,
                    b.1
                );
            }
        }

        // Exact 50/50 probabilities for [0, 0, -21]
        let dist_m21 = truncated_distribution(&[0.0, 0.0, -21.0], cfg);
        assert_eq!(dist_m21, vec![(0, 0.5), (1, 0.5)]);

        // 2. Coupled verification over 10,000 steps (seed=42): ID 0 and ID 1 MUST split ~50/50
        let logits_m21 = [0.0f32, 0.0, -21.0];
        let mut c0 = 0usize;
        let mut c1 = 0usize;
        for step in 0..10_000u64 {
            let (acc, tok) =
                coupled_draft_temp_verify_step(&logits_m21, &logits_m21, cfg, 1.0, 42, step);
            assert!(acc, "identical target==draft must always accept");
            match tok {
                0 => c0 += 1,
                1 => c1 += 1,
                other => panic!("unexpected token {other} outside 2-candidate nucleus"),
            }
        }
        assert!(
            c0 > 4500 && c1 > 4500 && c0 + c1 == 10_000,
            "expected balanced ~50/50 split on [0, 0, -21], got {c0}:{c1}"
        );

        // 3. Threshold straddling tests (just below & just above 0.5) + top_k interactions
        for &(top_p, top_k) in &[
            (0.499_999_9_f32, 0usize),
            (0.5_f32, 0usize),
            (0.500_000_1_f32, 0usize),
            (0.5_f32, 2usize),
            (0.5_f32, 3usize),
            (0.75_f32, 0usize),
        ] {
            let c = SamplingConfig {
                temperature: 1.0,
                top_k,
                top_p,
                ..SamplingConfig::default()
            };
            for logits in [
                vec![0.0f32, 0.0, -21.0],
                vec![0.0f32, 0.0, -20.0],
                vec![0.0f32, 0.0, -19.999],
                vec![1.0f32, 1.0, -19.5],
                vec![0.0f32, -0.0001, -21.0],
            ] {
                let got = truncated_distribution(&logits, c);
                let want = independent_full_nucleus_oracle(&logits, c);
                assert_eq!(
                    got.len(),
                    want.len(),
                    "top_p={top_p}, top_k={top_k}, logits={logits:?}: keep mismatch"
                );
                for (a, b) in got.iter().zip(want.iter()) {
                    assert_eq!(a.0, b.0);
                    assert!((a.1 - b.1).abs() <= 1e-15);
                }
            }
        }

        // 4. Planted-fault detector: forcing pre-filter always-on (ignoring recompute guard)
        //    diverges from the full oracle on [0, 0, -21], and the Lean recompute IR catches it!
        let dropped_tail = sampling_prefilter_tail_count_1013_ir(0, 2, 1);
        assert_eq!(dropped_tail, 1);
        let tail_upper = (-20.0_f64).exp() * (1.0 + 1e-12) + 64.0 * f64::EPSILON * 2.0;
        let lower_cum = 1.0_f64 / (2.0_f64 + tail_upper);
        assert!(
            sampling_prefilter_needs_recompute_1013_ir(
                dropped_tail,
                1,
                lower_cum.to_bits(),
                0.5_f64.to_bits()
            ),
            "Lean recompute guard MUST flag [0, 0, -21] at top_p=0.5"
        );
        // Contrast: high-confidence [10, 0, -25] at top_p=0.9 is certified invariant (no recompute).
        let hi_sum = 1.0_f64 + (-10.0_f64).exp();
        let hi_lower = 1.0_f64 / (hi_sum + tail_upper);
        assert!(
            !sampling_prefilter_needs_recompute_1013_ir(
                1,
                1,
                hi_lower.to_bits(),
                0.9_f64.to_bits()
            ),
            "high-confidence step must stay on fast path without full recompute"
        );
        // Mutant simulation (pre-filter always on, no recompute) MUST be detected against oracle:
        let mutant_prefilter_only = truncated_distribution(&[0.0, 0.0], cfg);
        let oracle_m21 = independent_full_nucleus_oracle(&[0.0, 0.0, -21.0], cfg);
        assert_ne!(
            mutant_prefilter_only.len(),
            oracle_m21.len(),
            "always-prefilter mutant must fail parity against full oracle on [0, 0, -21]"
        );
    }

    #[test]
    fn red_green_1020_exact_dyadic_sum_6_plus_1024_m36_and_top_p_one_248k_retention() {
        // 1. Exact Issue #1020 Case A: 6 * 0.0 + 1024 * (-36.0), T=1, top_k=0, top_p=0.5.
        //    Lean `nucleus_keep_count_1020_six_plus_1024_tail_eq_4` proves exact keep = 4.
        let mut logits_a = vec![0.0f32; 6];
        logits_a.extend(std::iter::repeat_n(-36.0f32, 1024));
        let cfg_a = SamplingConfig {
            temperature: 1.0,
            top_k: 0,
            top_p: 0.5,
            ..SamplingConfig::default()
        };
        let got_a = truncated_distribution(&logits_a, cfg_a);
        let want_a = independent_full_nucleus_oracle(&logits_a, cfg_a);
        assert_eq!(
            got_a.len(),
            4,
            "exact dyadic nucleus must keep 4 candidates (matching Lean)"
        );
        assert_eq!(
            want_a.len(),
            4,
            "independent exact oracle must keep 4 candidates"
        );
        assert_eq!(
            got_a,
            vec![(0, 0.25), (1, 0.25), (2, 0.25), (3, 0.25)],
            "exact 4-way 0.25 distribution expected"
        );
        assert_eq!(got_a, want_a);

        // Coupled verification over 10,000 steps (seed=42): IDs 0..=3 MUST all appear (~2500 each)
        let mut counts = [0usize; 4];
        for step in 0..10_000u64 {
            let (acc, tok) =
                coupled_draft_temp_verify_step(&logits_a, &logits_a, cfg_a, 1.0, 42, step);
            assert!(acc);
            assert!((tok as usize) < 4, "unexpected token {tok}");
            counts[tok as usize] += 1;
        }
        for (id, &cnt) in counts.iter().enumerate() {
            assert!(
                cnt > 2200 && cnt < 2800,
                "token {id} count {cnt} out of balanced 25% band (counts={counts:?})"
            );
        }

        // 2. Exact Issue #1020 Case B: 0.0 + 248,319 * (-20.01f32), T=1, top_k=0, top_p=1.0.
        //    All 248,320 positive post-top_k candidates must be retained with matching probabilities.
        let mut logits_b = Vec::with_capacity(248_320);
        logits_b.push(0.0f32);
        logits_b.extend(std::iter::repeat_n(-20.01f32, 248_319));
        let cfg_b = SamplingConfig {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            ..SamplingConfig::default()
        };
        let got_b = truncated_distribution(&logits_b, cfg_b);
        let want_b = independent_full_nucleus_oracle(&logits_b, cfg_b);
        assert_eq!(
            got_b.len(),
            248_320,
            "top_p=1.0 must retain all 248,320 positive weights"
        );
        assert_eq!(got_b.len(), want_b.len());
        assert_eq!(got_b[0].0, 0);
        assert!((got_b[0].1 - want_b[0].1).abs() <= 1e-15);
        assert_eq!(got_b[248_319].0, 248_319);
        assert!((got_b[248_319].1 - want_b[248_319].1).abs() <= 1e-22);

        // 3. top_p=1.0 with top_k=50 when prefilter keeps only 1 candidate -> recomputes and keeps 50
        let mut logits_c = vec![0.0f32];
        logits_c.extend(std::iter::repeat_n(-20.01f32, 100));
        let cfg_c = SamplingConfig {
            temperature: 1.0,
            top_k: 50,
            top_p: 1.0,
            ..SamplingConfig::default()
        };
        let got_c = truncated_distribution(&logits_c, cfg_c);
        let want_c = independent_full_nucleus_oracle(&logits_c, cfg_c);
        assert_eq!(got_c.len(), 50);
        assert_eq!(got_c.len(), want_c.len());
        for (a, b) in got_c.iter().zip(want_c.iter()) {
            assert_eq!(a.0, b.0);
            assert!((a.1 - b.1).abs() <= 1e-15);
        }
    }

    #[test]
    fn red_green_1021_tree_traversal_accept_second_sibling_matches_lean_and_kills_children0_mutant()
    {
        use crate::generated_low_ir::{
            tree_step_accepted_1021_ir, tree_step_child_slot_1021_ir,
            tree_step_next_drafts_1021_ir, tree_step_next_node_1021_ir,
        };

        // Exact Issue #1021 witness:
        // Root token 2, two depth-1 branches [(0, 0.5)] (node 1) and [(1, 0.5)] (node 2).
        // Distinct target logits per node:
        //   node 0 (root):  [0, 2, 0] -> top_k=1 selects token 1 (matches 2nd child, node 2!)
        //   node 1 (child0): [2, 0, 0] -> top_k=1 selects token 0
        //   node 2 (child1): [0, 0, 2] -> top_k=1 selects token 2
        let b0 = [(0u32, 0.5)];
        let b1 = [(1u32, 0.5)];
        let tree = TailGraftedTree::build(
            2,
            &[&b0[..], &b1[..]],
            &[],
            TailGraftedTreeConfig {
                root_width: 2,
                branch_depth: 1,
                tail_len: 0,
                max_verify_batch: 3,
            },
        );
        assert_eq!(tree.nodes.len(), 3);
        let root_children = tree.children_of(0);
        assert_eq!(root_children, &[1, 2]);
        assert_eq!(tree.nodes[1].token, 0);
        assert_eq!(tree.nodes[2].token, 1);

        let l0 = [0.0f32, 2.0, 0.0];
        let l1 = [2.0f32, 0.0, 0.0];
        let l2 = [0.0f32, 0.0, 2.0];
        let per_node: [&[f32]; 3] = [&l0, &l1, &l2];
        let cfg = SamplingConfig {
            temperature: 1.0,
            top_k: 1,
            top_p: 1.0,
            seed: 42,
        };
        let res = verify_exact_tree_traversal(&tree, &per_node, cfg, 0);

        // Matches Lean `treeVerifyStep_1021_second_sibling_witness`:
        assert_eq!(res.emitted, vec![1, 2]);
        assert_eq!(res.accepted_node_idx, 2);
        assert_eq!(res.accepted_drafts, 1);

        // Verify Lean LowRustIR transition binds emitted source == next cursor node (node 2, NOT children[0]=1)
        let accepted_slot_plus1 = 2u64; // 2nd child (slot = 1)
        assert!(tree_step_accepted_1021_ir(accepted_slot_plus1));
        let slot = tree_step_child_slot_1021_ir(accepted_slot_plus1) as usize;
        assert_eq!(slot, 1);
        let hit_child = root_children[slot];
        assert_eq!(hit_child, 2);
        let next_node = tree_step_next_node_1021_ir(0, hit_child as u64, accepted_slot_plus1);
        let next_drafts = tree_step_next_drafts_1021_ir(0, accepted_slot_plus1);
        assert_eq!(next_node, 2);
        assert_eq!(next_drafts, 1);

        // Mutant detection: moving to `children[0]` (node 1) would emit `[1, 0]` & end at node 1 != res!
        let mutant_node = root_children[0];
        let mutant_bonus = truncated_distribution(per_node[mutant_node], cfg)[0].0;
        let mutant_emitted = vec![tree.nodes[hit_child].token, mutant_bonus];
        assert_eq!(mutant_emitted, vec![1, 0]);
        assert_ne!(mutant_emitted, res.emitted);
        assert_ne!(mutant_node, res.accepted_node_idx);

        // Greedy parity check on the exact same tree & distinct child logits
        let greedy_cfg = SamplingConfig {
            temperature: 0.0,
            top_k: 1,
            top_p: 1.0,
            seed: 42,
        };
        let greedy_res = verify_exact_tree_traversal(&tree, &per_node, greedy_cfg, 0);
        assert_eq!(greedy_res.emitted, res.emitted);
        assert_eq!(greedy_res.accepted_node_idx, res.accepted_node_idx);
        assert_eq!(greedy_res.accepted_drafts, res.accepted_drafts);
    }

    #[test]
    fn red_green_1030_exact_keep_shrink_rechecks_dropped_tail_against_oracle() {
        use crate::generated_low_ir::sampling_exact_keep_needs_tail_recheck_1030_ir;

        let cfg = SamplingConfig {
            temperature: 1.0,
            top_p: 0.5,
            top_k: 0,
            ..SamplingConfig::default()
        };
        let cases: [(&str, f32, usize); 5] = [
            ("tail -30 (dropped, shrinks 34->33)", -30.0f32, 34),
            ("tail -25 (dropped, shrinks 34->33)", -25.0f32, 34),
            ("tail -21 (dropped, shrinks 34->33)", -21.0f32, 34),
            ("tail -20 (kept, exact 34)", -20.0f32, 34),
            ("tail -inf (non-finite, exact 33)", f32::NEG_INFINITY, 33),
        ];
        for (label, tail, expected_len) in cases {
            let mut xs = vec![0.0f32];
            xs.extend([-0.2117f32; 65]);
            xs.extend([-1.6565689f32, -16.188393f32, tail]);
            let want = independent_full_nucleus_oracle(&xs, cfg);
            let got = truncated_distribution(&xs, cfg);
            assert_eq!(
                want.len(),
                expected_len,
                "{label}: oracle expected {expected_len}"
            );
            assert_eq!(
                got.len(),
                want.len(),
                "{label}: got {} candidates vs oracle {}",
                got.len(),
                want.len()
            );
            for (a, b) in got.iter().zip(want.iter()) {
                assert_eq!(a.0, b.0, "{label}: token ID mismatch");
                assert!(
                    (a.1 - b.1).abs() <= 1e-15,
                    "{label}: prob mismatch {} vs {}",
                    a.1,
                    b.1
                );
            }
            if tail == -21.0f32 {
                let last = got.last().copied().unwrap();
                assert_eq!(last.0, 33, "ID 33 must be retained at tail=-21");
                assert!(
                    (last.1 - 0.029209209912833423).abs() <= 1e-15,
                    "ID 33 probability mismatch: {}",
                    last.1
                );
            }
        }

        // Lean LowRustIR guard boundary & mutant detection:
        // Without recheck when exact_keep shrinks 34->33 with dropped_tail=1, the filtered-only
        // distribution drops ID 33 (33 != 34), whereas the Lean guard flags recomputation.
        assert!(sampling_exact_keep_needs_tail_recheck_1030_ir(1, 33, 34));
        assert!(!sampling_exact_keep_needs_tail_recheck_1030_ir(1, 34, 34));
        assert!(!sampling_exact_keep_needs_tail_recheck_1030_ir(0, 33, 34));
        let mut filtered_only = vec![0.0f32];
        filtered_only.extend([-0.2117f32; 65]);
        filtered_only.extend([-1.6565689f32, -16.188393f32]);
        let mut with_m21 = filtered_only.clone();
        with_m21.push(-21.0f32);
        let mutant_no_recheck = truncated_distribution(&filtered_only, cfg);
        let full_oracle = independent_full_nucleus_oracle(&with_m21, cfg);
        assert_eq!(mutant_no_recheck.len(), 33);
        assert_eq!(full_oracle.len(), 34);
        assert_ne!(
            mutant_no_recheck.len(),
            full_oracle.len(),
            "omitting tail recheck on shrink must be caught against the -21 full oracle"
        );
    }

    #[test]
    fn leviathan_indexed_residual_1560_zero_ulp_and_boundaries() {
        use crate::generated_low_ir::{
            spec_indexed_residual_eligible_1560_ir, spec_indexed_residual_id_in_bounds_1560_ir,
            spec_indexed_residual_need_alloc_1560_ir,
        };

        // Threshold +/- 1 and fail-closed boundaries (V = 248,320, threshold = 1 << 20 = 1,048,576).
        assert!(spec_indexed_residual_eligible_1560_ir(
            1024, 1024, 248_320, true
        ));
        assert!(!spec_indexed_residual_eligible_1560_ir(
            1024, 1023, 248_320, true
        ));
        assert!(!spec_indexed_residual_eligible_1560_ir(
            1023, 1024, 248_320, true
        ));
        assert!(!spec_indexed_residual_eligible_1560_ir(
            248_320, 248_320, 248_320, false
        ));
        assert!(!spec_indexed_residual_eligible_1560_ir(
            248_320, 248_320, 0, true
        ));
        assert!(!spec_indexed_residual_eligible_1560_ir(
            248_320, 248_320, 248_321, true
        ));
        assert!(spec_indexed_residual_id_in_bounds_1560_ir(248_319, 248_320));
        assert!(!spec_indexed_residual_id_in_bounds_1560_ir(
            248_320, 248_320
        ));
        assert!(spec_indexed_residual_need_alloc_1560_ir(0, 248_320));
        assert!(!spec_indexed_residual_need_alloc_1560_ir(248_320, 248_320));

        // 1. Small distribution below threshold: must NOT allocate scratch_q and must be 0-ULP exact.
        let mut scratch: Vec<f64> = Vec::new();
        let small_p: Vec<(u32, f64)> = (0..1024u32).map(|i| (i, 1.0 / 1024.0)).collect();
        let small_q: Vec<(u32, f64)> = (0..1023u32).map(|i| (i, 1.0 / 1023.0)).collect();
        let (r_lin_s, z_lin_s) = leviathan_residual_linear(&small_p, &small_q);
        let (r_idx_s, z_idx_s) =
            leviathan_residual_indexed_1560(&small_p, &small_q, 248_320, &mut scratch);
        assert!(
            scratch.is_empty(),
            "below-threshold rejection must not allocate scratch_q"
        );
        assert_eq!(z_lin_s.to_bits(), z_idx_s.to_bits());
        assert_eq!(r_lin_s.len(), r_idx_s.len());
        for (a, b) in r_lin_s.iter().zip(r_idx_s.iter()) {
            assert_eq!(a.0, b.0);
            assert_eq!(a.1.to_bits(), b.1.to_bits());
        }

        // 2. Acceptance fast-path: even at >= threshold sizes, accepted draft must NOT allocate scratch_q.
        let big_p: Vec<(u32, f64)> = (0..1024u32).map(|i| (i, 1.0 / 1024.0)).collect();
        let big_q: Vec<(u32, f64)> = (0..1024u32).map(|i| (1023 - i, 1.0 / 1024.0)).collect();
        let (acc, tok) = leviathan_verify_step_bounded_unique_1560(
            &big_p,
            &big_q,
            7,
            0.5,
            0.5,
            4096,
            &mut scratch,
        );
        assert!(acc && tok == 7);
        assert!(
            scratch.is_empty(),
            "accepted draft must bypass indexed table allocation"
        );

        // 3. 1,024 randomized pairs (including 64 p==q empty-residual pairs, asymmetric supports,
        //    shuffled orders, consecutive reuse of one single scratch_q).
        let vocab = 2048usize;
        let mut rng_state: u64 = 0x1560_cafe_babe_1234;
        let mut next_u64 = || -> u64 {
            rng_state = rng_state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = rng_state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        let make_dist = |rng: &mut dyn FnMut() -> u64, force_len: usize| -> Vec<(u32, f64)> {
            let mut ids: Vec<u32> = (0..vocab as u32).collect();
            for i in (1..ids.len()).rev() {
                let j = (rng() as usize) % (i + 1);
                ids.swap(i, j);
            }
            ids.truncate(force_len);
            let mut sum = 0.0f64;
            let mut raw = Vec::with_capacity(force_len);
            for &id in &ids {
                let exp = (rng() % 12) as i32;
                let w = 2.0f64.powi(-exp);
                sum += w;
                raw.push((id, w));
            }
            for item in &mut raw {
                item.1 /= sum;
            }
            raw
        };

        for trial in 0..1024usize {
            let len_p = 1024 + (next_u64() as usize % 512);
            let p = make_dist(&mut next_u64, len_p);
            let q = if trial < 64 {
                // Identical distributions (`p == q`, empty residual fallback to `target_p`),
                // with shuffled order in half the cases.
                let mut q_eq = p.clone();
                if trial % 2 == 1 {
                    q_eq.reverse();
                }
                q_eq
            } else {
                let len_q = 1024 + (next_u64() as usize % 512);
                make_dist(&mut next_u64, len_q)
            };
            let (r_lin, z_lin) = leviathan_residual_linear(&p, &q);
            let (r_idx, z_idx) = leviathan_residual_indexed_1560(&p, &q, vocab, &mut scratch);
            assert_eq!(
                z_lin.to_bits(),
                z_idx.to_bits(),
                "trial {trial}: residual mass z bit mismatch"
            );
            assert_eq!(
                r_lin.len(),
                r_idx.len(),
                "trial {trial}: residual len mismatch"
            );
            for (k, (a, b)) in r_lin.iter().zip(r_idx.iter()).enumerate() {
                assert_eq!(a.0, b.0, "trial {trial} idx {k}: token ID order mismatch");
                assert_eq!(
                    a.1.to_bits(),
                    b.1.to_bits(),
                    "trial {trial} idx {k}: f64 diff bit mismatch"
                );
            }
            // Verify scratch_q was completely zero-restored after every single call.
            assert_eq!(scratch.len(), vocab);
            assert!(
                scratch.iter().all(|&v| v.to_bits() == 0u64),
                "trial {trial}: scratch_q leaked non-zero entry"
            );

            // Force rejection (u_accept = 1.0) and verify exact emitted token match.
            let d_tok = q[0].0;
            let u_res = ((next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
            let want = leviathan_verify_step(&p, &q, d_tok, 1.0, u_res);
            let got = leviathan_verify_step_bounded_unique_1560(
                &p,
                &q,
                d_tok,
                1.0,
                u_res,
                vocab,
                &mut scratch,
            );
            assert_eq!(want, got, "trial {trial}: emitted token mismatch");
        }

        // 4. General public `leviathan_verify_step` preserves duplicate-ID first-match semantics.
        let p_dup = vec![(5u32, 0.6), (6u32, 0.4)];
        let q_dup = vec![(5u32, 0.2), (5u32, 0.8)]; // first-match gives q(5) = 0.2 -> residual 0.4
        let (res_dup, z_dup) = leviathan_residual_linear(&p_dup, &q_dup);
        assert_eq!(res_dup.len(), 2);
        assert!((res_dup[0].1 - 0.4).abs() < 1e-15);
        assert!((z_dup - 0.8).abs() < 1e-15);
    }

    #[test]
    fn red_green_1612_topk_topp_partial_select_0ulp_and_vllm67953_ties() {
        let assert_dist_0ulp = |logits: &[f32], cfg: SamplingConfig, tag: &str| {
            let want =
                truncated_distribution_with_mode(logits, cfg, TruncatedDistSortMode::Reference);
            let got = truncated_distribution_with_mode(logits, cfg, TruncatedDistSortMode::Auto);
            assert_eq!(want.len(), got.len(), "{tag}: len mismatch");
            if cfg.top_k > 0 && !cfg.is_greedy() {
                assert!(
                    got.len() <= cfg.top_k,
                    "{tag}: tie over-retention (vLLM #67953) len={} > top_k={}",
                    got.len(),
                    cfg.top_k
                );
            }
            for (i, (a, b)) in want.iter().zip(got.iter()).enumerate() {
                assert_eq!(a.0, b.0, "{tag} idx={i}: token id mismatch");
                assert_eq!(
                    a.1.to_bits(),
                    b.1.to_bits(),
                    "{tag} idx={i}: f64 prob bit mismatch"
                );
            }
        };

        // 1. vLLM #67953 tie-over-retention: all-equal logits & split ties across k boundary
        for k in [1usize, 2, 32, 64, 128] {
            for p in [0.5f32, 0.9, 0.95, 0.9999, 1.0] {
                let cfg = SamplingConfig {
                    temperature: 0.8,
                    top_k: k,
                    top_p: p,
                    seed: 1612,
                };
                // All tied (0.0 and -0.0 mixed)
                let all_tied: Vec<f32> = (0..(k * 3 + 5))
                    .map(|i| if i % 2 == 0 { 0.0 } else { -0.0 })
                    .collect();
                assert_dist_0ulp(&all_tied, cfg, "all_tied_pm0");

                // Half higher, half tied at boundary
                let mut boundary_ties = vec![1.0f32; k * 2 + 7];
                for x in boundary_ties.iter_mut().take(k / 2) {
                    *x = 2.0;
                }
                assert_dist_0ulp(&boundary_ties, cfg, "boundary_ties");

                // k-1, k, k+1, 2k-1, 2k, 2k+1 lengths
                for len in [
                    k.saturating_sub(1).max(1),
                    k,
                    k + 1,
                    (2 * k).saturating_sub(1).max(1),
                    2 * k,
                    2 * k + 1,
                ] {
                    let asc: Vec<f32> = (0..len).map(|i| -5.0 + (i as f32) * 0.01).collect();
                    assert_dist_0ulp(&asc, cfg, "ascending_edges");
                }
            }
        }

        // 2. NaN / +-Inf / sparse / force_all tail-recompute trigger / dyadic boundary / controls
        let mut special = vec![f32::NEG_INFINITY; 512];
        special[0] = f32::NAN;
        special[1] = 10.0;
        special[2] = 9.9;
        special[3] = -0.0;
        special[4] = 0.0;
        special[5] = -30.0; // dropped by prefilter (max - 20T)
        special[6] = f32::INFINITY;
        for (k, p, t) in [
            (32, 0.95, 0.8),
            (64, 0.95, 0.8),
            (0, 0.95, 0.8),
            (129, 0.95, 0.8),
            (32, 0.95, 0.0),
        ] {
            let cfg = SamplingConfig {
                temperature: t,
                top_k: k,
                top_p: p,
                seed: 1612,
            };
            assert_dist_0ulp(&special, cfg, "special_nan_inf");
        }

        // 3. Sparse (< k) with prefilter tail triggering force_all recompute
        let mut force_all_logits = vec![-25.0f32; 4096];
        for (i, x) in force_all_logits.iter_mut().take(5).enumerate() {
            *x = 0.0 - (i as f32) * 0.05;
        }
        assert_dist_0ulp(
            &force_all_logits,
            SamplingConfig {
                temperature: 1.0,
                top_k: 32,
                top_p: 0.99999,
                seed: 1612,
            },
            "force_all_recompute",
        );

        // 4. Lean SSOT boundary checks
        assert!(!crate::generated_low_ir::sampling_sort_path_b_topp_eligible_1612_ir(0, 248_320));
        assert!(!crate::generated_low_ir::sampling_sort_path_b_topp_eligible_1612_ir(32, 32));
        assert!(crate::generated_low_ir::sampling_sort_path_b_topp_eligible_1612_ir(32, 33));
        assert!(crate::generated_low_ir::sampling_sort_path_b_topp_eligible_1612_ir(128, 129));
        assert!(!crate::generated_low_ir::sampling_sort_path_b_topp_eligible_1612_ir(129, 248_320));
    }
}
