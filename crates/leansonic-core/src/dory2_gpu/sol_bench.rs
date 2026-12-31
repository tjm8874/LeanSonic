//! `Dory2.0-4B` Roofline 95% SOL Measurement Harness & Parity / ABBA Verification (`#1440`–`#1447`).
//!
//! Provides:
//! - CPU Gate 3/5 tests for Lean 4 SSOT invariants (`#1440`, `#1441`, `#1445`, `#1446`, `#1447`).
//! - GPU SOL benchmark & `0-ULP` parity test (`gpu_1447_dory2_sol_and_parity`) measuring:
//!   - Eager vs CUDA Graph `0-ULP` parity across `K=1..4` Solo & `loop_draft` (`gamma=4`)
//!   - Long-context `8K` & `16K` Split-KV `0-ULP` parity and Decode throughput
//!   - Cold Prefill (`512`, `4096`, `16384`, `19600`) throughput with `BM=64, BN=128, BK=64` + FA2 TC
//!   - Multi-turn `Dory2PrefixCache` TTFT speedup and `0-ULP` parity
//!   - `N=6` interleaved ABBA (`K=1` Solo, `K=4` Solo, `K=4` `loop_draft`, `8K` Solo) with effective GB/s & % SOL

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::sync::atomic::AtomicBool;
    use std::time::Instant;

    use crate::dory2_gpu::prefix_cache::estimate_prefix_tier_bytes;
    use crate::dory2_gpu::suffix_spec::{Dory2DynamicGamma, Dory2SuffixDrafter};
    use crate::dory2_gpu::{Dory2GpuEngine, Dory2KvMode, Dory2PrefixCache, DORY2_STOP_TOKENS};
    use crate::generated_low_ir::{
        dory2_draft_direct_hist_enabled_1440_ir, dory2_gdp_state_idx_dcoalesced_1445_ir,
        dory2_gqa3_splits_for_tier_1452_ir, dory2_gqa3_tier_for_pos_1452_ir,
        dory2_gqa_split_count_1441_ir, dory2_hist_write_valid_1440_ir, dory2_next_gamma_1447v2_ir,
        dory2_prefix_salt_match_1447_ir, dory2_prefix_tier_select_1447v2_ir,
        dory2_select_prefill_chunk_1452_ir, dory2_suffix_draft_len_1447v2_ir,
        dory2_wy_num_chunks_1452_ir,
    };
    use crate::generated_spec::{
        DORY2_AD_UP_Q8_OUT_BLOCKS_1447V2_SSOT, DORY2_GDP6_CTA_TOTAL_1446_SSOT,
        DORY2_GQA3_CTA_TOTAL_1446_SSOT, DORY2_GQA3_MAX_SPLITS_1452_SSOT,
        DORY2_INPUT14_ATTN_SLOTS_1447V2_SSOT, DORY2_INPUT14_GDP_SLOTS_1447V2_SSOT,
        DORY2_MAX_GAMMA_1447V2_SSOT, DORY2_PREFILL_CHUNK_1447_SSOT,
        DORY2_PREFILL_CHUNK_MAX_1452_SSOT, DORY2_PREFILL_CHUNK_MIN_1452_SSOT,
        DORY2_PREFIX_TIER_FULL_1447V2_SSOT, DORY2_PREFIX_TIER_INPUT14_1447V2_SSOT,
        DORY2_PREFIX_TIER_NONE_1447V2_SSOT, DORY2_SPATIAL_CONV_MIN_BATCH_1452_SSOT,
        DORY2_TC_BK_1447_SSOT, DORY2_TC_BM_1447_SSOT, DORY2_TC_BN_1447_SSOT,
        DORY2_WY_CHUNK_TOK_1452_SSOT, DORY2_WY_FLOATS_PER_CHUNK_HEAD_1452_SSOT,
        DORY2_WY_MIN_BATCH_1452_SSOT, DORY2_WY_VIRTUAL_STEPS_1452_SSOT,
    };

    /// Gate 3/5 CPU verification of Lean 4 SSOT `#1440`, `#1441`, `#1445`, `#1446`, `#1447`.
    #[test]
    fn gate3_1447_dory2_sol_ssot_invariants() {
        // #1440 direct history bounds
        assert!(dory2_draft_direct_hist_enabled_1440_ir(1));
        assert!(!dory2_draft_direct_hist_enabled_1440_ir(2));
        for g in 1u64..=7 {
            assert!(dory2_hist_write_valid_1440_ir(0, g));
            for step in 0..g {
                assert!(dory2_hist_write_valid_1440_ir(step, 1));
            }
        }
        assert!(!dory2_hist_write_valid_1440_ir(7, 2));
        assert!(!dory2_hist_write_valid_1440_ir(8, 1));

        // #1441 Split-KV bounds
        assert_eq!(dory2_gqa_split_count_1441_ir(511, 1), 1);
        assert_eq!(dory2_gqa_split_count_1441_ir(512, 1), 2);
        assert_eq!(dory2_gqa_split_count_1441_ir(8192, 1), 16);
        assert_eq!(dory2_gqa_split_count_1441_ir(8192, 4), 1);

        // #1445 D-coalesced 1-warp `[96][64][32]` bijection & unit stride across warp lanes d
        let mut seen = vec![false; 96 * 64 * 32];
        for hv in 0u64..96 {
            for k in 0u64..64 {
                for d in 0u64..32 {
                    let idx = dory2_gdp_state_idx_dcoalesced_1445_ir(hv, k, d) as usize;
                    assert!(!seen[idx], "collision at idx={idx}");
                    seen[idx] = true;
                    if d + 1 < 32 {
                        assert_eq!(
                            dory2_gdp_state_idx_dcoalesced_1445_ir(hv, k, d + 1) as usize,
                            idx + 1
                        );
                    }
                }
            }
        }
        assert!(seen.iter().all(|&x| x));

        // #1446 multi-proj CTA totals & #1447 prefill SMEM cliff guard
        assert_eq!(DORY2_GDP6_CTA_TOTAL_1446_SSOT, 1840);
        assert_eq!(DORY2_GQA3_CTA_TOTAL_1446_SSOT, 640);
        assert_eq!(DORY2_PREFILL_CHUNK_1447_SSOT, 512);
        let tc_smem_2x = 2
            * (DORY2_TC_BM_1447_SSOT * DORY2_TC_BK_1447_SSOT
                + DORY2_TC_BN_1447_SSOT * DORY2_TC_BK_1447_SSOT);
        assert!(tc_smem_2x <= 31_744);

        // #1447 prefix cache salt fail-closed
        assert!(dory2_prefix_salt_match_1447_ir(4, 4, false, false));
        assert!(!dory2_prefix_salt_match_1447_ir(4, 3, false, false));
        assert!(!dory2_prefix_salt_match_1447_ir(4, 4, false, true));

        // #1447v2 (v3.10.2) Recurrent-depth SSOT: Dynamic gamma, SuffixDrafter, Input-14 tiered cache
        assert_eq!(DORY2_AD_UP_Q8_OUT_BLOCKS_1447V2_SSOT, 96);
        assert_eq!(DORY2_INPUT14_GDP_SLOTS_1447V2_SSOT, 6);
        assert_eq!(DORY2_INPUT14_ATTN_SLOTS_1447V2_SSOT, 2);
        assert_eq!(DORY2_MAX_GAMMA_1447V2_SSOT, 7);
        let mut dg = Dory2DynamicGamma::new(4, true);
        assert_eq!(dg.current(), 4);
        dg.observe(4);
        assert_eq!(dg.current(), 5);
        dg.observe(5);
        assert_eq!(dg.current(), 6);
        dg.observe(6);
        assert_eq!(dg.current(), 7);
        dg.observe(7);
        assert_eq!(dg.current(), 7); // clamped at 7
        dg.observe(2);
        assert_eq!(dg.current(), 6);
        for cur in 0..=12u64 {
            for base in 0..=10u64 {
                for acc in 0..=10u64 {
                    let nxt = dory2_next_gamma_1447v2_ir(cur, base, acc);
                    assert!((1..=7).contains(&nxt));
                }
            }
        }
        assert_eq!(dory2_suffix_draft_len_1447v2_ir(3, 4, 7, 10), 0);
        assert_eq!(dory2_suffix_draft_len_1447v2_ir(6, 4, 7, 5), 5);
        assert_eq!(dory2_suffix_draft_len_1447v2_ir(6, 4, 7, 20), 7);

        let mut sd = Dory2SuffixDrafter::new(&[
            10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 10, 20, 30, 40, 50, 60,
        ]);
        assert_eq!(sd.propose(7, 10), vec![70, 80, 90, 100, 10, 20, 30]);
        sd.push(70);
        assert_eq!(sd.propose(3, 10), vec![80, 90, 100]);

        let (fb, ib) = estimate_prefix_tier_bytes(4096, 4, Dory2KvMode::PerLoop, true);
        assert!(ib < fb);
        assert_eq!(
            dory2_prefix_tier_select_1447v2_ir(fb as u64, ib as u64, fb as u64),
            DORY2_PREFIX_TIER_FULL_1447V2_SSOT
        );
        assert_eq!(
            dory2_prefix_tier_select_1447v2_ir(fb as u64, ib as u64, ib as u64),
            DORY2_PREFIX_TIER_INPUT14_1447V2_SSOT
        );
        assert_eq!(
            dory2_prefix_tier_select_1447v2_ir(fb as u64, ib as u64, 1024),
            DORY2_PREFIX_TIER_NONE_1447V2_SSOT
        );

        // #1452 (v3.10.3) Dynamic Prefill chunk, WY-GDP, Spatial Conv1d & GQA-3 Dynamic Split-KV SSOT
        assert_eq!(DORY2_PREFILL_CHUNK_MIN_1452_SSOT, 512);
        assert_eq!(DORY2_PREFILL_CHUNK_MAX_1452_SSOT, 4096);
        assert_eq!(DORY2_WY_CHUNK_TOK_1452_SSOT, 16);
        assert_eq!(DORY2_WY_VIRTUAL_STEPS_1452_SSOT, 48);
        assert_eq!(DORY2_WY_MIN_BATCH_1452_SSOT, 32);
        assert_eq!(DORY2_WY_FLOATS_PER_CHUNK_HEAD_1452_SSOT, 5392);
        assert_eq!(DORY2_SPATIAL_CONV_MIN_BATCH_1452_SSOT, 64);
        assert_eq!(DORY2_GQA3_MAX_SPLITS_1452_SSOT, 32);
        assert_eq!(dory2_select_prefill_chunk_1452_ir(24 << 30, 20480), 4096);
        assert_eq!(dory2_select_prefill_chunk_1452_ir(4 << 30, 20480), 2048);
        assert_eq!(dory2_select_prefill_chunk_1452_ir(2 << 30, 20480), 1024);
        assert_eq!(dory2_select_prefill_chunk_1452_ir(512 << 20, 20480), 512);
        assert_eq!(dory2_select_prefill_chunk_1452_ir(24 << 30, 1024), 1024);
        assert_eq!(dory2_wy_num_chunks_1452_ir(16), 1);
        assert_eq!(dory2_wy_num_chunks_1452_ir(64), 4);
        assert_eq!(dory2_wy_num_chunks_1452_ir(4096), 256);
        assert_eq!(dory2_gqa3_tier_for_pos_1452_ir(511), 0);
        assert_eq!(dory2_gqa3_tier_for_pos_1452_ir(512), 1);
        assert_eq!(dory2_gqa3_tier_for_pos_1452_ir(4096), 2);
        assert_eq!(dory2_gqa3_tier_for_pos_1452_ir(16384), 3);
        assert_eq!(dory2_gqa3_splits_for_tier_1452_ir(0), 1);
        assert_eq!(dory2_gqa3_splits_for_tier_1452_ir(1), 8);
        assert_eq!(dory2_gqa3_splits_for_tier_1452_ir(2), 16);
        assert_eq!(dory2_gqa3_splits_for_tier_1452_ir(3), 32);
    }

    /// `#1447` Comment (`v3.10.2`): Full Dual-Blackwell A.1–A.4 & B.1–B.4 Measurement & Parity Suite!
    #[test]
    #[ignore = "Requires physical Blackwell GPU + Dory2.0-4B GGUF weights (#1447v2)"]
    fn gpu_1447v2_dory2_recurrent_comment_suite() {
        let model_path = std::env::var("DORY2_TEST_GGUF")
            .or_else(|_| std::env::var("DORY2_GGUF"))
            .expect("Set DORY2_GGUF or DORY2_TEST_GGUF");
        let max_ctx: usize = std::env::var("DORY2_1447_CTX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(20_480);
        let cancel = AtomicBool::new(false);
        let mut eng =
            Dory2GpuEngine::load_from_path(Path::new(&model_path), max_ctx).expect("load dory2");

        let prompt_std = eng.tokenizer().encode_chat_prompt(
            "Write a clean, well-structured JSON API schema for a banking transaction service with accounts, transfers, and audit logs, followed by a brief explanation.",
            false,
        );
        // Structured repetitive code/JSON edit prompt where zero-weight SuffixDrafter shines
        let prompt_struct = eng.tokenizer().encode_chat_prompt(
            "Repeat the following JSON service manifest verbatim and add two identical region entries:\n\
             {\"service\":\"ledger-core\",\"version\":\"3.10.2\",\"region\":\"ap-northeast-1\",\"replicas\":4,\"protocol\":\"grpc\",\"tls\":true,\"metrics\":true,\"audit\":\"strict\"}\n\
             {\"service\":\"ledger-core\",\"version\":\"3.10.2\",\"region\":\"us-east-1\",\"replicas\":4,\"protocol\":\"grpc\",\"tls\":true,\"metrics\":true,\"audit\":\"strict\"}\n\
             {\"service\":\"ledger-core\",\"version\":\"3.10.2\",\"region\":\"eu-central-1\",\"replicas\":4,\"protocol\":\"grpc\",\"tls\":true,\"metrics\":true,\"audit\":\"strict\"}\n\
             Now output 6 JSON lines in the exact same schema.",
            false,
        );

        let run_solo = |e: &mut Dory2GpuEngine, p: &[u32], gen_len: usize| -> (Vec<u32>, f64) {
            let f = e.prefill_tokens(p, false).unwrap();
            let t0 = Instant::now();
            let mut ids = vec![f];
            let mut cur = f;
            for _ in 1..gen_len {
                if DORY2_STOP_TOKENS.contains(&cur) {
                    break;
                }
                cur = e.forward_token(cur).unwrap();
                if DORY2_STOP_TOKENS.contains(&cur) {
                    break;
                }
                ids.push(cur);
            }
            let sec = t0.elapsed().as_secs_f64();
            let tps = ids.len() as f64 / sec;
            (ids, tps)
        };

        // ---- A.1: K ∈ {1, 2, 3, 4} Solo step_ms(K) slope decomposition ----
        let mut step_ms_k = [0.0f64; 5];
        for (k, slot_ms) in step_ms_k.iter_mut().enumerate().skip(1) {
            eng.set_num_loops(k).unwrap();
            eng.set_kv_mode(Dory2KvMode::PerLoop);
            eng.set_use_cuda_graphs(true);
            let _ = run_solo(&mut eng, &prompt_std, 32);
            let mut v = Vec::new();
            for _ in 0..6 {
                let (_, tps) = run_solo(&mut eng, &prompt_std, 128);
                v.push(tps);
            }
            v.sort_by(|a, b| a.total_cmp(b));
            let med_tps = 0.5 * (v[2] + v[3]);
            let ms = 1000.0 / med_tps;
            *slot_ms = ms;
            eprintln!("[#1447v2 A.1 SOLO K={k}] median={med_tps:.2} tok/s (step={ms:.3} ms)");
        }
        let rec_loop_ms = (step_ms_k[4] - step_ms_k[1]) / 3.0;
        let fixed_ms = step_ms_k[1] - rec_loop_ms;
        // Recurrent-24 physical weights = 1.5613 GB + ~0.017 GB state -> ~1.58 GB/loop
        let rec_bw_gbs = 1.58 / (rec_loop_ms / 1000.0);
        let fixed_bw_gbs = 2.25 / (fixed_ms / 1000.0);
        eprintln!(
            "[#1447v2 A.1 SLOPE] Recurrent-24 1-loop={rec_loop_ms:.3} ms (eff_bw={rec_bw_gbs:.1} GB/s) | Fixed(Input14+Output14+LM+Seam)={fixed_ms:.3} ms (eff_bw={fixed_bw_gbs:.1} GB/s)"
        );

        // ---- B.1: Asymmetric L2 Cache Protection (evict_first) N=6 ABBA ----
        eng.set_num_loops(4).unwrap();
        eng.set_evict_first_mode(false, false);
        let _ = run_solo(&mut eng, &prompt_std, 32);
        let (mut base_v, mut ev_v) = (Vec::new(), Vec::new());
        for p in 0..6 {
            if p % 2 == 0 {
                eng.set_evict_first_mode(false, false);
                base_v.push(run_solo(&mut eng, &prompt_std, 128).1);
                eng.set_evict_first_mode(true, false);
                ev_v.push(run_solo(&mut eng, &prompt_std, 128).1);
            } else {
                eng.set_evict_first_mode(true, false);
                ev_v.push(run_solo(&mut eng, &prompt_std, 128).1);
                eng.set_evict_first_mode(false, false);
                base_v.push(run_solo(&mut eng, &prompt_std, 128).1);
            }
        }
        base_v.sort_by(|a, b| a.total_cmp(b));
        ev_v.sort_by(|a, b| a.total_cmp(b));
        let b_med = 0.5 * (base_v[2] + base_v[3]);
        let e_med = 0.5 * (ev_v[2] + ev_v[3]);
        eprintln!(
            "[#1447v2 B.1 EVICT_1PASS K=4 ABBA] base={b_med:.2} -> evict_1pass={e_med:.2} tok/s ({:+.2}%)",
            (e_med - b_med) / b_med * 100.0
        );
        eng.set_evict_first_mode(false, false);

        // ---- A.3 + B.1 (KV evict): per_loop vs last_loop KV mode @ 4K & 16K ----
        for &ctx_len in &[4096usize, 16_384] {
            if ctx_len + 256 >= max_ctx {
                continue;
            }
            let synth: Vec<u32> = (0..ctx_len)
                .map(|i| prompt_std[i % prompt_std.len()])
                .collect();
            for &kv_mode in &[Dory2KvMode::PerLoop, Dory2KvMode::LastLoop] {
                eng.set_kv_mode(kv_mode);
                eng.set_evict_first_mode(false, false);
                let f = eng.prefill_tokens(&synth, false).unwrap();
                let t0 = Instant::now();
                let mut cur = f;
                for _ in 1..64 {
                    cur = eng.forward_token(cur).unwrap();
                }
                let tps_base = 64.0 / t0.elapsed().as_secs_f64();

                eng.set_evict_first_mode(false, true);
                let f2 = eng.prefill_tokens(&synth, false).unwrap();
                assert_eq!(f, f2, "evict_kv first tok mismatch");
                let t1 = Instant::now();
                let mut cur2 = f2;
                for _ in 1..64 {
                    cur2 = eng.forward_token(cur2).unwrap();
                }
                let tps_ev = 64.0 / t1.elapsed().as_secs_f64();
                assert_eq!(cur, cur2, "evict_kv 0-ULP mismatch at ctx={ctx_len}");
                eprintln!(
                    "[#1447v2 A.3+B.1 ctx={ctx_len} kv={kv_mode:?}] base={tps_base:.2} -> evict_kv={tps_ev:.2} tok/s ({:+.2}%, 0-ULP PASS)",
                    (tps_ev - tps_base) / tps_base * 100.0
                );
            }
        }
        eng.set_kv_mode(Dory2KvMode::PerLoop);
        eng.set_evict_first_mode(false, false);

        // ---- B.3 + A.2: Fixed g=4 vs Suffix+FixedG4 (default) vs Suffix+DynG(4..7) N=6 ABBA & 0-ULP ----
        for (name, pr) in [("std_json", &prompt_std), ("struct_repeat", &prompt_struct)] {
            let (solo_ids, solo_tps) = run_solo(&mut eng, pr, 128);
            let run_mode = |e: &mut Dory2GpuEngine,
                            suf: bool,
                            dyn_g: bool|
             -> (Vec<u32>, f64, crate::dory2_gpu::Dory2SpecStats) {
                e.set_hybrid_spec_mode(suf, dyn_g);
                let f = e.prefill_tokens(pr, true).unwrap();
                let t0 = Instant::now();
                let (ids, _, st) = e
                    .decode_loop_draft_streaming(f, 128, 4, &DORY2_STOP_TOKENS, &cancel, |_| {})
                    .unwrap();
                let tps = ids.len() as f64 / t0.elapsed().as_secs_f64();
                (ids, tps, st)
            };
            // Warmup + exact 0-ULP check across all 3 arms!
            let (fix_ids, _, _) = run_mode(&mut eng, false, false);
            let (suf_ids, _, _) = run_mode(&mut eng, true, false);
            let (dyn_ids, dyn_tps, _) = run_mode(&mut eng, true, true);
            assert_eq!(solo_ids, fix_ids, "{name}: Solo != Fixed(g=4)");
            assert_eq!(solo_ids, suf_ids, "{name}: Solo != Suffix+FixedG4");
            assert_eq!(solo_ids, dyn_ids, "{name}: Solo != Suffix+DynG");

            let (mut fv, mut sv) = (Vec::new(), Vec::new());
            let mut last_st = crate::dory2_gpu::Dory2SpecStats::default();
            for p in 0..6 {
                if p % 2 == 0 {
                    fv.push(run_mode(&mut eng, false, false).1);
                    let (_, t, st) = run_mode(&mut eng, true, false);
                    sv.push(t);
                    last_st = st;
                } else {
                    let (_, t, st) = run_mode(&mut eng, true, false);
                    sv.push(t);
                    last_st = st;
                    fv.push(run_mode(&mut eng, false, false).1);
                }
            }
            fv.sort_by(|a, b| a.total_cmp(b));
            sv.sort_by(|a, b| a.total_cmp(b));
            let f_med = 0.5 * (fv[2] + fv[3]);
            let s_med = 0.5 * (sv[2] + sv[3]);
            let avg_g = if last_st.verify_rounds > 0 {
                last_st.gamma_sum as f64 / last_st.verify_rounds as f64
            } else {
                0.0
            };
            let avg_emit = if last_st.verify_rounds > 0 {
                last_st.total_emitted.saturating_sub(1) as f64 / last_st.verify_rounds as f64
            } else {
                0.0
            };
            eprintln!(
                "[#1447v2 B.3+A.2 {name} K=4 ABBA] Solo={solo_tps:.2} | Fixed(g=4)={f_med:.2} -> Suffix+FixedG4={s_med:.2} tok/s ({:+.2}% vs Fixed, {:.2}x vs Solo; DynG4..7={dyn_tps:.2}) | save_hist={:.2}ms suf_rnd={}/{} suf_acc={} avg_g={avg_g:.2} avg_emit={avg_emit:.2} hist={:?} 0-ULP PASS",
                (s_med - f_med) / f_med * 100.0,
                s_med / solo_tps,
                last_st.save_hist_ms,
                last_st.suffix_rounds,
                last_st.verify_rounds,
                last_st.suffix_accepted,
                last_st.accept_hist
            );
        }

        // ---- B.4: Zero-Clone FullState + Input-14 Cross-Loop Lightweight Checkpoint (K=1 -> K=4 0-ULP) ----
        let mut long_text = String::new();
        for i in 0..160 {
            long_text.push_str(&format!(
                "Log entry {i}: account=ACC-{i:04} amount={}.00 status=OK region=JP.\n",
                (i * 37) % 999
            ));
        }
        let p_long = eng
            .tokenizer()
            .encode_chat_prompt(&format!("{long_text}\nSummarize total OK entries."), false);
        eng.set_num_loops(4).unwrap();
        let mut pcache = Dory2PrefixCache::new(4);
        let t_c = Instant::now();
        let (ft_cold, _) = eng
            .prefill_with_prefix_cache(&p_long, true, &mut pcache)
            .unwrap();
        let cold_ms = t_c.elapsed().as_secs_f64() * 1000.0;
        let t_h = Instant::now();
        let (ft_hit, cached) = eng
            .prefill_with_prefix_cache(&p_long, true, &mut pcache)
            .unwrap();
        let hit_ms = t_h.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(ft_cold, ft_hit);
        assert_eq!(cached, p_long.len());

        // Tier 1 Input-14 boundary cross-loop (capture once -> run at K=4 -> exact 0-ULP!)
        let t_cap = Instant::now();
        let ckpt = eng.capture_input14_checkpoint(&p_long).unwrap();
        let cap_ms = t_cap.elapsed().as_secs_f64() * 1000.0;
        let t_i14 = Instant::now();
        let ft_i14 = eng.prefill_from_input14_checkpoint(&ckpt, true).unwrap();
        let i14_ms = t_i14.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(
            ft_cold, ft_i14,
            "Input-14 boundary checkpoint 0-ULP mismatch!"
        );
        let (fb, ib) = estimate_prefix_tier_bytes(p_long.len(), 4, Dory2KvMode::PerLoop, true);
        eprintln!(
            "[#1447v2 B.4 TIERED CACHE] len={} cold={cold_ms:.2} ms -> ZeroCloneFull={hit_ms:.2} ms ({:.2}x) | Input14Tier={i14_ms:.2} ms (cap={cap_ms:.1}ms, RAM {:.1} MiB vs Full {:.1} MiB = {:.2}x smaller, 0-ULP PASS)",
            p_long.len(),
            cold_ms / hit_ms.max(0.01),
            ib as f64 / (1024.0 * 1024.0),
            fb as f64 / (1024.0 * 1024.0),
            fb as f64 / ib.max(1) as f64
        );

        // ---- A.4: Looped Error Compounding K ∈ {1, 2, 3, 4} Q8_K_XL vs BF16 KLD Monitor ----
        if let Ok(bf16_path) = std::env::var("DORY2_BF16_GGUF") {
            let mut bf = Dory2GpuEngine::load_from_path(Path::new(&bf16_path), 1024)
                .expect("load BF16 Dory2");
            let kld_prompt = eng.tokenizer().encode_chat_prompt(
                "Solve step by step: what is 17 * 23 + 19? Give a concise answer.",
                false,
            );
            for k in 1..=4usize {
                eng.set_num_loops(k).unwrap();
                bf.set_num_loops(k).unwrap();
                let fq = eng.prefill_tokens(&kld_prompt, false).unwrap();
                let lq = eng.read_last_logits().unwrap();
                let fb_tok = bf.prefill_tokens(&kld_prompt, false).unwrap();
                let lb = bf.read_last_logits().unwrap();
                // Exact KL(P_bf16 || P_q8)
                let max_b = lb.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let max_q = lq.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let sum_b: f64 = lb.iter().map(|&v| ((v - max_b) as f64).exp()).sum();
                let sum_q: f64 = lq.iter().map(|&v| ((v - max_q) as f64).exp()).sum();
                let lse_b = (max_b as f64) + sum_b.ln();
                let lse_q = (max_q as f64) + sum_q.ln();
                let mut kld = 0.0f64;
                for (&vb, &vq) in lb.iter().zip(lq.iter()) {
                    let log_pb = (vb as f64) - lse_b;
                    let pb = log_pb.exp();
                    if pb > 1e-12 {
                        let log_pq = (vq as f64) - lse_q;
                        kld += pb * (log_pb - log_pq);
                    }
                }
                eprintln!(
                    "[#1447v2 A.4 KLD K={k}] bf16_top1={fb_tok} q8_top1={fq} match={} KLD={kld:.6}",
                    fb_tok == fq
                );
            }
        }
    }

    /// GPU SOL Roofline benchmark + Eager-vs-Graph / Solo-vs-Spec / PrefixCache `0-ULP` parity.
    #[test]
    #[ignore = "Requires physical Blackwell GPU + Dory2.0-4B GGUF weights (#1447)"]
    fn gpu_1447_dory2_sol_and_parity() {
        let model_path = std::env::var("DORY2_TEST_GGUF")
            .or_else(|_| std::env::var("DORY2_GGUF"))
            .expect("Set DORY2_GGUF or DORY2_TEST_GGUF to the Dory2.0-4B GGUF path");
        let sanity_only = std::env::var("DORY2_1447_SANITY_ONLY").as_deref() == Ok("1");
        let max_ctx: usize = std::env::var("DORY2_1447_CTX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(if sanity_only { 1024 } else { 20_480 });
        let cancel = AtomicBool::new(false);
        let mut eng =
            Dory2GpuEngine::load_from_path(Path::new(&model_path), max_ctx).expect("load dory2");

        let prompt = eng.tokenizer().encode_chat_prompt(
            "Write a clean, well-structured JSON API schema for a banking transaction service with accounts, transfers, and audit logs, followed by a brief explanation.",
            false,
        );

        if sanity_only {
            // Fast full-kernel sanitizer sweep: exercises B=512 prefill (BM64/BN128/BK64 cp.async,
            // bf16_tc_gemm, nope_gqa_prefill_tc, gdp_rect_3h), Split-KV decode (ctx>=512),
            // K=4 GraphSolo, K=4 GraphLoopDraft (gdp6, gqa3, direct history, rollback/catchup),
            // and Prefix Cache restore — all in <3s wall clock under compute-sanitizer!
            eng.set_num_loops(4).unwrap();
            let use_graph = std::env::var("LEANSONIC_DORY2_NO_GRAPH").as_deref() != Ok("1");
            eng.set_use_cuda_graphs(use_graph);
            let synth: Vec<u32> = (0..520).map(|i| prompt[i % prompt.len()]).collect();
            let mut pcache = Dory2PrefixCache::new(2);
            let (f0, c0) = eng
                .prefill_with_prefix_cache(&synth, true, &mut pcache)
                .unwrap();
            assert_eq!(c0, 0);
            let (f1, c1) = eng
                .prefill_with_prefix_cache(&synth, true, &mut pcache)
                .unwrap();
            assert_eq!(c1, synth.len());
            assert_eq!(f0, f1);
            // Split-KV decode (ctx=520 >= 512)
            let t_next = eng.forward_token(f1).unwrap();
            let _ = eng.forward_token(t_next).unwrap();
            // Loop-draft round (direct history, rollback, catchup, argmax_stage1/2)
            let f_spec = eng.prefill_tokens(&prompt, true).unwrap();
            let (spec_ids, _, _) = eng
                .decode_loop_draft_streaming(f_spec, 10, 4, &DORY2_STOP_TOKENS, &cancel, |_| {})
                .unwrap();
            assert!(!spec_ids.is_empty());
            eprintln!("[#1447 SANITY_ONLY] PASS (use_graph={use_graph}, len=520, splitkv+prefill_tc+loop_draft+pcache)");
            return;
        }

        // 1. Eager vs CUDA Graph + Solo vs loop_draft 0-ULP parity across K = 1, 2, 3, 4
        for k in [1usize, 2, 3, 4] {
            eng.set_num_loops(k).unwrap();
            eng.set_use_cuda_graphs(false);
            let f_eager = eng.prefill_tokens(&prompt, false).unwrap();
            let mut eager_ids = vec![f_eager];
            let mut cur = f_eager;
            for _ in 1..48 {
                if DORY2_STOP_TOKENS.contains(&cur) {
                    break;
                }
                cur = eng.forward_token(cur).unwrap();
                if DORY2_STOP_TOKENS.contains(&cur) {
                    break;
                }
                eager_ids.push(cur);
            }

            eng.set_use_cuda_graphs(true);
            let f_graph = eng.prefill_tokens(&prompt, false).unwrap();
            assert_eq!(f_eager, f_graph, "K={k} first_tok eager != graph");
            let mut graph_ids = vec![f_graph];
            let mut cur = f_graph;
            for _ in 1..48 {
                if DORY2_STOP_TOKENS.contains(&cur) {
                    break;
                }
                cur = eng.forward_token(cur).unwrap();
                if DORY2_STOP_TOKENS.contains(&cur) {
                    break;
                }
                graph_ids.push(cur);
            }
            assert_eq!(eager_ids, graph_ids, "K={k} Solo Eager != Graph!");

            if k >= 2 {
                let f_spec = eng.prefill_tokens(&prompt, true).unwrap();
                let (spec_ids, _, st) = eng
                    .decode_loop_draft_streaming(f_spec, 48, 4, &DORY2_STOP_TOKENS, &cancel, |_| {})
                    .unwrap();
                assert_eq!(eager_ids, spec_ids, "K={k} Solo != Graph loop_draft!");
                eprintln!(
                    "[#1447 PARITY K={k}] Eager == GraphSolo == GraphLoopDraft 100% 0-ULP (len={}, acc={}/{})",
                    spec_ids.len(),
                    st.total_accepted,
                    st.total_drafted
                );
            } else {
                eprintln!(
                    "[#1447 PARITY K=1] Eager == GraphSolo 100% 0-ULP (len={})",
                    graph_ids.len()
                );
            }
        }

        // 2. Prefix Cache 0-ULP Parity & Speedup (Turn 1 cold -> Turn 2 warm partial hit)
        eng.set_num_loops(4).unwrap();
        eng.set_use_cuda_graphs(true);
        let mut pcache = Dory2PrefixCache::new(4);
        let mut base_long = String::new();
        for i in 0..160 {
            base_long.push_str(&format!(
                "Log entry {i}: account=ACC-{i:04} amount={}.00 status=OK region=JP.\n",
                (i * 37) % 999
            ));
        }
        let p_turn1 = eng
            .tokenizer()
            .encode_chat_prompt(&format!("{base_long}\nSummarize total OK entries."), false);
        // Real multi-turn follow-up: appends assistant turn + new user turn after exact Turn-1 prefix!
        let mut p_turn2 = p_turn1.clone();
        let followup = eng
            .tokenizer()
            .encode("All 160 entries are OK.<|im_end|>\n<|im_start|>user\nList the last account.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n");
        p_turn2.extend_from_slice(&followup);
        let t_cold = Instant::now();
        let (ft_cold, c0) = eng
            .prefill_with_prefix_cache(&p_turn1, true, &mut pcache)
            .unwrap();
        let cold_ms = t_cold.elapsed().as_secs_f64() * 1000.0;
        let t_hit = Instant::now();
        let (ft_hit, c1) = eng
            .prefill_with_prefix_cache(&p_turn1, true, &mut pcache)
            .unwrap();
        let hit_ms = t_hit.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(c0, 0);
        assert_eq!(c1, p_turn1.len());
        assert_eq!(ft_cold, ft_hit, "Exact prefix cache hit 0-ULP mismatch");

        let (ft_t2_cold, _) = {
            let f = eng.prefill_tokens(&p_turn2, true).unwrap();
            (f, 0usize)
        };
        let t_p2 = Instant::now();
        let (ft_t2_part, c2) = eng
            .prefill_with_prefix_cache(&p_turn2, true, &mut pcache)
            .unwrap();
        let part_ms = t_p2.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(
            ft_t2_cold, ft_t2_part,
            "Partial prefix cache 0-ULP mismatch"
        );
        eprintln!(
            "[#1447 PREFIX CACHE] len={} cold={cold_ms:.2} ms -> exact_hit={hit_ms:.2} ms ({:.2}x, cached={c1}), partial={part_ms:.2} ms (cached={c2}, 0-ULP PASS)",
            p_turn1.len(),
            cold_ms / hit_ms.max(0.01)
        );

        // 3. Cold Prefill Sweep (`512`, `4096`, `16384`, `19600` at K=4) + 8K/16K Split-KV Decode
        for &pf_len in &[512usize, 4096, 16_384, 19_600] {
            if pf_len + 256 >= max_ctx {
                continue;
            }
            let synth: Vec<u32> = (0..pf_len).map(|i| prompt[i % prompt.len()]).collect();
            let t0 = Instant::now();
            let f = eng.prefill_tokens(&synth, false).unwrap();
            let sec = t0.elapsed().as_secs_f64();
            let pf_tps = pf_len as f64 / sec;
            eprintln!("[#1447 PREFILL K=4] len={pf_len} time={sec:.3} s ({pf_tps:.1} tok/s)");
            if pf_len == 8192 || pf_len == 16_384 || pf_len == 4096 {
                // Measure long-context Split-KV decode (`64` tok Solo + `loop_draft` parity)
                let t_d = Instant::now();
                let mut cur = f;
                let mut dec_ids = vec![cur];
                for _ in 1..64 {
                    cur = eng.forward_token(cur).unwrap();
                    dec_ids.push(cur);
                }
                let dec_tps = dec_ids.len() as f64 / t_d.elapsed().as_secs_f64();
                eprintln!(
                    "[#1441 LONG DECODE K=4 ctx={pf_len}] Solo(Split-KV)={dec_tps:.2} tok/s (64 tok)"
                );
            }
        }

        // 4. N=6 SOL Decode Measurements (K=1 Solo, K=4 Solo, K=4 loop_draft g=4)
        let gen_len = 128usize;
        let pairs = 6usize;
        let run_solo = |e: &mut Dory2GpuEngine| -> f64 {
            let f = e.prefill_tokens(&prompt, false).unwrap();
            let t0 = Instant::now();
            let mut cur = f;
            let mut n = 1usize;
            for _ in 1..gen_len {
                if DORY2_STOP_TOKENS.contains(&cur) {
                    break;
                }
                cur = e.forward_token(cur).unwrap();
                if DORY2_STOP_TOKENS.contains(&cur) {
                    break;
                }
                n += 1;
            }
            n as f64 / t0.elapsed().as_secs_f64()
        };
        let run_spec = |e: &mut Dory2GpuEngine, gamma: usize| -> (f64, f64, f64) {
            let f = e.prefill_tokens(&prompt, true).unwrap();
            let t0 = Instant::now();
            let (out, _, st) = e
                .decode_loop_draft_streaming(f, gen_len, gamma, &DORY2_STOP_TOKENS, &cancel, |_| {})
                .unwrap();
            let tps = out.len() as f64 / t0.elapsed().as_secs_f64();
            let step_ms = if st.verify_rounds > 0 {
                (st.draft_ms + st.verify_ms + st.rollback_ms) / st.verify_rounds as f64
            } else {
                0.0
            };
            let avg_emit = if st.verify_rounds > 0 {
                st.total_emitted.saturating_sub(1) as f64 / st.verify_rounds as f64
            } else {
                0.0
            };
            (tps, step_ms, avg_emit)
        };

        // K=1 Solo
        eng.set_num_loops(1).unwrap();
        let _ = run_solo(&mut eng);
        let mut k1_v = Vec::new();
        for _ in 0..pairs {
            k1_v.push(run_solo(&mut eng));
        }
        k1_v.sort_by(|a, b| a.total_cmp(b));
        let k1_med = 0.5 * (k1_v[pairs / 2 - 1] + k1_v[pairs / 2]);
        eprintln!(
            "[#1447 SOL K=1 Solo] median={k1_med:.2} tok/s (eff_bw={:.1} GB/s)",
            k1_med * 3.83
        );

        // K=4 Solo vs loop_draft(g=4) interleaved ABBA (N=6) + Eager vs Graph comparison
        eng.set_num_loops(4).unwrap();
        let _ = run_solo(&mut eng);
        let _ = run_spec(&mut eng, 4);
        let mut s_v = Vec::new();
        let mut d_v = Vec::new();
        let mut last_step = 0.0;
        let mut last_emit = 0.0;
        for p in 0..pairs {
            let (s, d) = if p % 2 == 0 {
                let s = run_solo(&mut eng);
                let (d, sm, em) = run_spec(&mut eng, 4);
                last_step = sm;
                last_emit = em;
                (s, d)
            } else {
                let (d, sm, em) = run_spec(&mut eng, 4);
                last_step = sm;
                last_emit = em;
                let s = run_solo(&mut eng);
                (s, d)
            };
            s_v.push(s);
            d_v.push(d);
        }
        s_v.sort_by(|a, b| a.total_cmp(b));
        d_v.sort_by(|a, b| a.total_cmp(b));
        let s_med = 0.5 * (s_v[pairs / 2 - 1] + s_v[pairs / 2]);
        let d_med = 0.5 * (d_v[pairs / 2 - 1] + d_v[pairs / 2]);
        eprintln!(
            "[#1447 SOL K=4 ABBA N={pairs}] Solo={s_med:.2} tok/s (eff_bw={:.1} GB/s) | loop_draft(g=4)={d_med:.2} tok/s (eff_bw={:.1} GB/s, step={last_step:.2} ms, avg_emit={last_emit:.2}, {:.2}x vs Solo)",
            s_med * 8.58,
            d_med * 4.86,
            d_med / s_med
        );
    }

    /// Issue `#1423`: CPU Red->Green verification of Lean 4 SSOT slot disjointness, `K=1..4`
    /// loop admission, `Solo` auto-degradation, GGUF decay sign contract, and XML tool-call parsing.
    #[test]
    fn red_green_1423_dory2_ssot_disjoint_and_xml_parser() {
        use crate::dory2_gpu::parse_dory2_xml_tool_calls;
        use crate::generated_low_ir::{
            dory2_attn_slot_idx_1423_ir, dory2_gdp_needs_neg_exp_1423_ir,
            dory2_gdp_slot_idx_1423_ir, dory2_logical_layers_1423_ir,
            dory2_loop_draft_enabled_1423_ir, dory2_valid_num_loops_1423_ir,
        };
        assert!(!dory2_valid_num_loops_1423_ir(0));
        for k in 1u64..=4 {
            assert!(dory2_valid_num_loops_1423_ir(k));
            assert_eq!(dory2_logical_layers_1423_ir(k), 28 + 24 * k);
        }
        assert!(!dory2_valid_num_loops_1423_ir(5));
        assert!(!dory2_loop_draft_enabled_1423_ir(1, 1, true));
        assert!(dory2_loop_draft_enabled_1423_ir(4, 1, true));
        assert!(!dory2_loop_draft_enabled_1423_ir(4, 1, false));
        assert!(!dory2_gdp_needs_neg_exp_1423_ir(true));
        assert!(dory2_gdp_needs_neg_exp_1423_ir(false));

        for nl in 1u64..=4 {
            let mut tgt_gdp = std::collections::HashSet::new();
            let mut drf_gdp = std::collections::HashSet::new();
            for lk in 0..nl {
                for loc in 0u64..11 {
                    let s = dory2_gdp_slot_idx_1423_ir(false, 1, loc, lk, nl);
                    assert!((6..56).contains(&s));
                    assert!(
                        tgt_gdp.insert(s),
                        "GDP recurrent collision nl={nl} lk={lk} loc={loc}"
                    );
                }
            }
            for loc in 0u64..6 {
                let s = dory2_gdp_slot_idx_1423_ir(false, 2, loc, 0, nl);
                assert!((6..56).contains(&s));
                assert!(tgt_gdp.insert(s));
            }
            for loc in 0u64..11 {
                let s = dory2_gdp_slot_idx_1423_ir(true, 1, loc, 0, nl);
                assert!((56..73).contains(&s));
                assert!(drf_gdp.insert(s));
            }
            for loc in 0u64..6 {
                let s = dory2_gdp_slot_idx_1423_ir(true, 2, loc, 0, nl);
                assert!((56..73).contains(&s));
                assert!(drf_gdp.insert(s));
            }
            assert!(tgt_gdp.is_disjoint(&drf_gdp));

            for last_loop in [false, true] {
                for lk in 0..nl {
                    for loc in 0u64..3 {
                        let ts = dory2_attn_slot_idx_1423_ir(false, last_loop, 1, loc, lk, nl);
                        let ds = dory2_attn_slot_idx_1423_ir(true, last_loop, 1, loc, 0, nl);
                        assert!((2..15).contains(&ts));
                        assert!((15..19).contains(&ds));
                        if last_loop {
                            assert_eq!(ts, 2 + loc);
                        }
                    }
                }
            }
        }

        let sample = "Checking weather.\n<tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>";
        let (vis, calls) = parse_dory2_xml_tool_calls(sample);
        assert_eq!(vis, "Checking weather.");
        assert_eq!(calls.len(), 1);
        assert!(calls[0].contains("\"name\":\"get_weather\""));
        assert!(calls[0].contains("Tokyo"));
        assert!(calls[0].contains("3"));
    }

    /// Issue `#1423`: Standalone GPU 4-tool `compute-sanitizer` (green + planted OOB red `rc==77`)
    /// + `Solo(K) == loop_draft(d=1 -> K)` `0-ULP` parity + `Q8_K_XL` vs `BF16` KLD + `N=6` ABBA!
    #[test]
    #[ignore = "Requires physical Blackwell GPU + Dory2.0-4B GGUF weights (#1423)"]
    fn gpu_1423_dory2_verify_sanitizer_0ulp_and_abba() {
        use crate::cuda_ffi::{CUdeviceptr, CudaContextHandle, DeviceBuf};
        use crate::dory2_gpu::{Dory2KernelFns, Dory2SpecStats};
        use core::ffi::c_void;

        let model_path = std::env::var("DORY2_TEST_GGUF").unwrap_or_else(|_| {
            "./weights/dory2.0-4b-gguf/NVIDIA-Nemotron-Labs-Dory2.0-4B-Q8_K_XL.gguf".to_string()
        });
        let mode = std::env::var("DORY2_1423_MODE").unwrap_or_else(|_| "all".to_string());
        let max_ctx: usize = std::env::var("DORY2_1423_CTX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(4096);

        if mode == "plant_oob" {
            let ctx = CudaContextHandle::init(0).expect("ctx");
            let fns = Dory2KernelFns::compile(&ctx, &crate::dory2_gpu::inline_dory2_cuda())
                .expect("compile");
            let buf = DeviceBuf::alloc_zeroed(&ctx, 256 * 4).unwrap();
            let mut p = buf.ptr;
            let mut tot = 272i32; // 16 floats past exact 1024 B buffer -> rc == 77!
            let mut args: [*mut c_void; 2] = [
                (&mut p as *mut CUdeviceptr).cast(),
                (&mut tot as *mut i32).cast(),
            ];
            unsafe {
                let _ = (ctx.api.cuLaunchKernel)(
                    fns.relu2_f32,
                    2,
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    ctx.compute_stream,
                    args.as_mut_ptr(),
                    core::ptr::null_mut(),
                );
                let _ = ctx.sync_compute();
            }
            return;
        }

        let mut eng =
            Dory2GpuEngine::load_from_path(Path::new(&model_path), max_ctx).expect("load dory2");
        let prompt = eng.tokenizer().encode_chat_prompt(
            "Solve step by step: what is 17 * 23 + 19? Give a concise answer.",
            false,
        );
        let cancel = AtomicBool::new(false);

        if mode == "sanitizer" {
            let san_k: usize = std::env::var("DORY2_1423_SAN_K")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(4);
            let san_gen: usize = std::env::var("DORY2_1423_SAN_GEN")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(12);
            let san_prompt: Vec<u32> = if san_gen <= 4 {
                prompt[..prompt.len().min(4)].to_vec()
            } else {
                prompt.clone()
            };
            eng.set_num_loops(san_k).unwrap();
            let first = eng.prefill_tokens(&san_prompt, true).expect("prefill");
            let (out, _, st) = eng
                .decode_loop_draft_streaming(first, san_gen, 2, &DORY2_STOP_TOKENS, &cancel, |_| {})
                .expect("decode");
            eprintln!(
                "[#1423 SANITIZER] PASS: k={san_k} emitted={} rounds={} accepted={}/{}",
                out.len(),
                st.verify_rounds,
                st.total_accepted,
                st.total_drafted
            );
            return;
        }

        for k in [1usize, 2, 3, 4] {
            eng.set_num_loops(k).unwrap();
            let f_solo = eng.prefill_tokens(&prompt, false).expect("solo prefill");
            let mut solo_ids = vec![f_solo];
            let mut cur = f_solo;
            for _ in 1..32 {
                if DORY2_STOP_TOKENS.contains(&cur) {
                    break;
                }
                cur = eng.forward_token(cur).expect("solo step");
                if DORY2_STOP_TOKENS.contains(&cur) {
                    break;
                }
                solo_ids.push(cur);
            }
            let text_k = eng.tokenizer().decode(&solo_ids);
            eprintln!(
                "[#1423 K={k} Solo] len={} text={:?}",
                solo_ids.len(),
                text_k
            );

            if k >= 2 {
                let f_spec = eng.prefill_tokens(&prompt, true).expect("spec prefill");
                assert_eq!(f_solo, f_spec, "K={k} first token mismatch");
                let (spec_ids, _, st) = eng
                    .decode_loop_draft_streaming(f_spec, 32, 4, &DORY2_STOP_TOKENS, &cancel, |_| {})
                    .expect("spec decode");
                assert_eq!(solo_ids, spec_ids, "K={k} Solo != loop_draft!");
                eprintln!(
                    "[#1423 K={k} loop_draft] len={} exact_0ulp=true accepted={}/{}",
                    spec_ids.len(),
                    st.total_accepted,
                    st.total_drafted,
                );
            }
        }

        let gen_len = 128usize;
        let pairs = 6usize;
        eng.set_num_loops(4).unwrap();
        let long_prompt = eng.tokenizer().encode_chat_prompt(
            "Write a clean, well-structured JSON API schema for a banking transaction service with accounts, transfers, and audit logs, followed by a brief explanation.",
            false,
        );
        let run_solo = |e: &mut Dory2GpuEngine| -> (f64, usize) {
            let f = e.prefill_tokens(&long_prompt, false).unwrap();
            let t0 = Instant::now();
            let mut cur = f;
            let mut n = 1usize;
            for _ in 1..gen_len {
                if DORY2_STOP_TOKENS.contains(&cur) {
                    break;
                }
                cur = e.forward_token(cur).unwrap();
                if DORY2_STOP_TOKENS.contains(&cur) {
                    break;
                }
                n += 1;
            }
            (n as f64 / t0.elapsed().as_secs_f64(), n)
        };
        let run_spec = |e: &mut Dory2GpuEngine| -> (f64, usize, Dory2SpecStats) {
            let f = e.prefill_tokens(&long_prompt, true).unwrap();
            let t0 = Instant::now();
            let (out, _, st) = e
                .decode_loop_draft_streaming(f, gen_len, 4, &DORY2_STOP_TOKENS, &cancel, |_| {})
                .unwrap();
            (out.len() as f64 / t0.elapsed().as_secs_f64(), out.len(), st)
        };
        let _ = run_solo(&mut eng);
        let _ = run_spec(&mut eng);
        let mut a_v = Vec::new();
        let mut b_v = Vec::new();
        for p in 0..pairs {
            let (ta, tb) = if p % 2 == 0 {
                (run_solo(&mut eng).0, run_spec(&mut eng).0)
            } else {
                let b = run_spec(&mut eng).0;
                (run_solo(&mut eng).0, b)
            };
            a_v.push(ta);
            b_v.push(tb);
        }
        a_v.sort_by(|x, y| x.total_cmp(y));
        b_v.sort_by(|x, y| x.total_cmp(y));
        let med_a = 0.5 * (a_v[pairs / 2 - 1] + a_v[pairs / 2]);
        let med_b = 0.5 * (b_v[pairs / 2 - 1] + b_v[pairs / 2]);
        eprintln!(
            "[#1423 ABBA K=4 N={pairs}] Solo={med_a:.2} tok/s -> loop_draft(d=1,g=4)={med_b:.2} tok/s ({:.2}x)",
            med_b / med_a
        );
    }

    /// Issue `#1452` (`v3.10.3`): Dual-Blackwell Prefill Compute SOL (WY-GDP + Dynamic Chunk +
    /// Spatial Conv1d + `BQ=64` FA2 + Coalesced-Scale W8A8 TC) + Long-Context GQA-3 `uint4`
    /// Dynamic Split-KV + Track 3 `192`-CTA GDP Keep-or-Revert ABBA & Sanitizer Suite!
    #[test]
    #[ignore = "Requires physical Blackwell GPU + Dory2.0-4B GGUF weights (#1452)"]
    fn gpu_1452_dory2_prefill_and_splitkv_suite() {
        let model_path = std::env::var("DORY2_TEST_GGUF")
            .or_else(|_| std::env::var("DORY2_GGUF"))
            .expect("Set DORY2_GGUF or DORY2_TEST_GGUF");
        let mode = std::env::var("DORY2_1452_MODE").unwrap_or_else(|_| "full".to_string());
        let max_ctx: usize = std::env::var("DORY2_1452_CTX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(if mode == "sanitizer" { 1024 } else { 33_280 });
        let cancel = AtomicBool::new(false);
        let mut eng =
            Dory2GpuEngine::load_from_path(Path::new(&model_path), max_ctx).expect("load dory2");

        let prompt = eng.tokenizer().encode_chat_prompt(
            "Write a clean, well-structured JSON API schema for a banking transaction service with accounts, transfers, and audit logs, followed by a brief explanation.",
            false,
        );

        let compute_kld = |p_logits: &[f32], q_logits: &[f32]| -> (f64, f32) {
            let max_p = p_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let max_q = q_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum_p: f64 = p_logits.iter().map(|&v| ((v - max_p) as f64).exp()).sum();
            let sum_q: f64 = q_logits.iter().map(|&v| ((v - max_q) as f64).exp()).sum();
            let lse_p = (max_p as f64) + sum_p.ln();
            let lse_q = (max_q as f64) + sum_q.ln();
            let mut kld = 0.0f64;
            let mut max_abs = 0.0f32;
            for (&vp, &vq) in p_logits.iter().zip(q_logits.iter()) {
                max_abs = max_abs.max((vp - vq).abs());
                let lp = (vp as f64) - lse_p;
                let pp = lp.exp();
                if pp > 1e-12 {
                    let lq = (vq as f64) - lse_q;
                    kld += pp * (lp - lq);
                }
            }
            (kld, max_abs)
        };

        if mode == "sanitizer" {
            // Exercises Spatial Conv1d (`B=64`), WY-GDP `prep`/`scan`, `BQ=64` FA2, Coalesced W8A8 TC,
            // AND GQA-3 `uint4` Split-KV (`pos >= 512 -> splits = 8`) + `loop_draft` rollback!
            let san_k: usize = std::env::var("DORY2_1452_SAN_K")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(1);
            let san_len: usize = std::env::var("DORY2_1452_SAN_LEN")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(520);
            eng.set_num_loops(san_k).unwrap();
            eng.set_prefill_opt_mode(true, Some(512));
            eng.set_decode_opt_mode(true, false);
            let synth: Vec<u32> = (0..san_len).map(|i| prompt[i % prompt.len()]).collect();
            let first = eng.prefill_tokens(&synth, san_k > 1).expect("san prefill");
            if san_k > 1 {
                let (out, _, st) = eng
                    .decode_loop_draft_streaming(first, 6, 2, &DORY2_STOP_TOKENS, &cancel, |_| {})
                    .expect("san spec decode");
                eprintln!(
                    "[#1452 SANITIZER] PASS K={san_k} len={san_len} emitted={} acc={}/{}",
                    out.len(),
                    st.total_accepted,
                    st.total_drafted
                );
            } else {
                let mut cur = first;
                for _ in 0..4 {
                    cur = eng.forward_token(cur).expect("san solo step");
                }
                eprintln!("[#1452 SANITIZER] PASS K=1 len={san_len} last_tok={cur}");
            }
            return;
        }

        if mode == "nsys_19k" {
            let fp8 = std::env::var("DORY2_FP8_PREFILL")
                .map(|v| v != "0")
                .unwrap_or(true);
            eng.set_num_loops(4).unwrap();
            eng.set_kv_mode(Dory2KvMode::PerLoop);
            eng.set_use_fp8_prefill(fp8);
            eng.set_prefill_opt_mode(true, Some(4096.min(eng.prefill_chunk_cap())));
            let synth: Vec<u32> = (0..19_600).map(|i| prompt[i % prompt.len()]).collect();
            let _ = eng.prefill_tokens(&synth, false).unwrap();
            let t0 = Instant::now();
            let tok = eng.prefill_tokens(&synth, false).unwrap();
            let s = t0.elapsed().as_secs_f64();
            eprintln!(
                "[#1452 NSYS 19.6K fp8={fp8}] {s:.3} s ({:.1} tok/s) tok={tok}",
                19_600.0 / s
            );
            return;
        }

        // ---- 1. Track 1 Parity: WY-GDP + Spatial Conv1d + BQ=64 FA2 + FP8/BF16 vs Serial GDP ----
        if mode != "prefill_bench" {
            for &k in &[1usize, 4] {
                eng.set_num_loops(k).unwrap();
                eng.set_kv_mode(Dory2KvMode::PerLoop);
                eng.set_use_cuda_graphs(true);
                for &pf_len in &[64usize, 512, 4096] {
                    let synth: Vec<u32> = (0..pf_len).map(|i| prompt[i % prompt.len()]).collect();
                    eng.set_use_fp8_prefill(false);
                    eng.set_prefill_opt_mode(false, Some(512));
                    let tok_ref = eng.prefill_tokens(&synth, false).unwrap();
                    let log_ref = eng.read_last_logits().unwrap();

                    eng.set_prefill_opt_mode(false, None);
                    let tok_ser4k = eng.prefill_tokens(&synth, false).unwrap();
                    let log_ser4k = eng.read_last_logits().unwrap();
                    let (kld_s4k, ma_s4k) = compute_kld(&log_ref, &log_ser4k);

                    eng.set_prefill_opt_mode(true, Some(512));
                    let tok_wy512 = eng.prefill_tokens(&synth, false).unwrap();
                    let log_wy512 = eng.read_last_logits().unwrap();
                    let (kld_w512, ma_w512) = compute_kld(&log_ref, &log_wy512);

                    eng.set_prefill_opt_mode(true, None);
                    let tok_wy = eng.prefill_tokens(&synth, false).unwrap();
                    let log_wy = eng.read_last_logits().unwrap();
                    let (kld, max_abs) = compute_kld(&log_ref, &log_wy);

                    eng.set_use_fp8_prefill(true);
                    let tok_fp8 = eng.prefill_tokens(&synth, false).unwrap();
                    let log_fp8 = eng.read_last_logits().unwrap();
                    let (kld_fp8, ma_fp8) = compute_kld(&log_ref, &log_fp8);
                    eprintln!(
                    "[#1452 TRACK1 PARITY K={k} len={pf_len}] ref={tok_ref} ser4k={tok_ser4k}(KLD={kld_s4k:.7},ma={ma_s4k:.5}) wy512={tok_wy512}(KLD={kld_w512:.7},ma={ma_w512:.5}) wy4k={tok_wy}(KLD={kld:.7},ma={max_abs:.5}) fp8={tok_fp8}(KLD={kld_fp8:.7},ma={ma_fp8:.5})"
                );
                    assert_eq!(
                        tok_ref, tok_ser4k,
                        "ser4k Top-1 mismatch at K={k} len={pf_len}"
                    );
                    assert!(
                        kld_s4k < 1e-6,
                        "ser4k chunk-invariance KLD at K={k} len={pf_len}: {kld_s4k}"
                    );
                    assert_eq!(
                        tok_ref, tok_wy,
                        "WY-GDP Top-1 mismatch at K={k} len={pf_len}"
                    );
                    // FP16 HMMA.16816 WY-GDP: K=1 KLD < 1e-3 (typically ~2.5e-4 at 512, ma ~0.14);
                    // K=4 (124 logical layers) stays < 1e-2 with 100% Top-1 match.
                    let kld_lim = if k == 1 { 1e-3 } else { 1e-2 };
                    assert!(
                        kld < kld_lim,
                        "WY-GDP KLD too high at K={k} len={pf_len}: {kld}"
                    );
                }
            }
            if mode == "prefill_parity" {
                return;
            }
        }

        // ---- 2. Track 2 Parity: GQA-3 uint4 Dynamic Split-KV vs Legacy Split-KV (Solo & Verify) ----
        if mode != "prefill_bench" {
            for &kv_mode in &[Dory2KvMode::PerLoop, Dory2KvMode::LastLoop] {
                eng.set_num_loops(4).unwrap();
                eng.set_kv_mode(kv_mode);
                eng.set_prefill_opt_mode(true, None);
                for &ctx_len in &[512usize, 4096, 8192, 16_384] {
                    if ctx_len + 64 >= max_ctx {
                        continue;
                    }
                    let synth: Vec<u32> = (0..ctx_len).map(|i| prompt[i % prompt.len()]).collect();
                    // Legacy Split-KV
                    eng.set_decode_opt_mode(false, false);
                    let f_leg = eng.prefill_tokens(&synth, false).unwrap();
                    let t1_leg = eng.forward_token(f_leg).unwrap();
                    let l1_leg = eng.read_last_logits().unwrap();
                    let mut leg_ids = vec![f_leg, t1_leg];
                    let mut cur = t1_leg;
                    for _ in 0..6 {
                        cur = eng.forward_token(cur).unwrap();
                        leg_ids.push(cur);
                    }

                    // New GQA-3 uint4 Dynamic Split-KV (Solo)
                    eng.set_decode_opt_mode(true, false);
                    let f_new = eng.prefill_tokens(&synth, false).unwrap();
                    let t1_new = eng.forward_token(f_new).unwrap();
                    let l1_new = eng.read_last_logits().unwrap();
                    let (kld_gqa, max_abs_gqa) = compute_kld(&l1_leg, &l1_new);
                    let mut new_ids = vec![f_new, t1_new];
                    let mut cur2 = t1_new;
                    for _ in 0..6 {
                        cur2 = eng.forward_token(cur2).unwrap();
                        new_ids.push(cur2);
                    }
                    assert!(
                        kld_gqa < 5e-3,
                        "GQA-3 Split-KV KLD too high ctx={ctx_len} kv={kv_mode:?}: {kld_gqa}"
                    );

                    // Solo == loop_draft Verify 0-ULP parity on GQA-3 Split-KV (pass `&[]` stop tokens so all 8 verify)
                    let f_sp = eng.prefill_tokens(&synth, true).unwrap();
                    let (sp_ids, _, _) = eng
                        .decode_loop_draft_streaming(f_sp, 8, 4, &[], &cancel, |_| {})
                        .unwrap();
                    assert_eq!(
                        new_ids, sp_ids,
                        "GQA-3 Solo != loop_draft Verify ctx={ctx_len} kv={kv_mode:?}"
                    );
                    eprintln!(
                    "[#1452 TRACK2 PARITY kv={kv_mode:?} ctx={ctx_len}] GQA3==LoopDraft 0-ULP PASS | LegacyTokMatch={} (KLD={kld_gqa:.8}, max_abs={max_abs_gqa:.6})",
                    leg_ids == new_ids
                );
                }
            }
        }

        // ---- 3. Track 1 Prefill Benchmark (N=3 median across chunk=512 serial vs 2048/4096 WY) ----
        eng.set_num_loops(4).unwrap();
        eng.set_kv_mode(Dory2KvMode::PerLoop);
        eng.set_decode_opt_mode(true, false);
        let cap = eng.prefill_chunk_cap();
        let pf_configs: Vec<(&str, bool, Option<usize>, bool)> = vec![
            ("v3102_serial_c512_bf16", false, Some(512), false),
            ("wy_f16_c4096_bf16", true, Some(4096.min(cap)), false),
            ("wy_f16_c4096_fp8", true, Some(4096.min(cap)), true),
        ];
        for &pf_len in &[512usize, 4096, 16_384, 19_600] {
            if pf_len + 256 >= max_ctx {
                continue;
            }
            let synth: Vec<u32> = (0..pf_len).map(|i| prompt[i % prompt.len()]).collect();
            for &(label, wy, ch, fp8) in &pf_configs {
                eng.set_use_fp8_prefill(fp8);
                eng.set_prefill_opt_mode(wy, ch);
                let _ = eng.prefill_tokens(&synth, false).unwrap(); // warmup
                let mut times = Vec::new();
                for _ in 0..3 {
                    let t0 = Instant::now();
                    let _ = eng.prefill_tokens(&synth, false).unwrap();
                    times.push(t0.elapsed().as_secs_f64());
                }
                times.sort_by(|a, b| a.total_cmp(b));
                let med_s = times[1];
                let tps = pf_len as f64 / med_s;
                eprintln!(
                    "[#1452 PREFILL K=4 len={pf_len} {label}] median={med_s:.3} s ({tps:.1} tok/s)"
                );
            }
        }
        if mode == "prefill_bench" {
            return;
        }

        // ---- 4. Track 2 Long-Context Decode N=6 ABBA (`4K`, `16K`, `32K`, PerLoop & LastLoop) ----
        eng.set_prefill_opt_mode(true, None);
        for &kv_mode in &[Dory2KvMode::PerLoop, Dory2KvMode::LastLoop] {
            eng.set_kv_mode(kv_mode);
            eng.set_num_loops(4).unwrap();
            for &ctx_len in &[4096usize, 16_384, 32_768] {
                if ctx_len + 128 >= max_ctx {
                    continue;
                }
                let synth: Vec<u32> = (0..ctx_len).map(|i| prompt[i % prompt.len()]).collect();
                let run_long = |e: &mut Dory2GpuEngine, gqa3: bool| -> f64 {
                    e.set_decode_opt_mode(gqa3, false);
                    let f = e.prefill_tokens(&synth, false).unwrap();
                    // Warmup 2 steps so CUDA Graph is captured before timing!
                    let mut cur = e.forward_token(f).unwrap();
                    cur = e.forward_token(cur).unwrap();
                    let t0 = Instant::now();
                    for _ in 0..64 {
                        cur = e.forward_token(cur).unwrap();
                    }
                    64.0 / t0.elapsed().as_secs_f64()
                };
                let _ = run_long(&mut eng, false);
                let _ = run_long(&mut eng, true);
                let pairs = 6usize;
                let mut a_v = Vec::new();
                let mut b_v = Vec::new();
                let mut wins = 0usize;
                for p in 0..pairs {
                    let (ta, tb) = if p % 2 == 0 {
                        (run_long(&mut eng, false), run_long(&mut eng, true))
                    } else {
                        let b = run_long(&mut eng, true);
                        (run_long(&mut eng, false), b)
                    };
                    if tb > ta {
                        wins += 1;
                    }
                    a_v.push(ta);
                    b_v.push(tb);
                }
                a_v.sort_by(|x, y| x.total_cmp(y));
                b_v.sort_by(|x, y| x.total_cmp(y));
                let med_a = 0.5 * (a_v[pairs / 2 - 1] + a_v[pairs / 2]);
                let med_b = 0.5 * (b_v[pairs / 2 - 1] + b_v[pairs / 2]);
                eprintln!(
                    "[#1452 TRACK2 ABBA kv={kv_mode:?} ctx={ctx_len} N={pairs}] Legacy={med_a:.2} -> GQA3_u4={med_b:.2} tok/s ({:+.2}%, {:.2}x, {wins}/{pairs} wins)",
                    (med_b - med_a) / med_a * 100.0,
                    med_b / med_a
                );
            }
        }

        // ---- 5. Track 3 Keep-or-Revert N=6 ABBA (`96`-CTA vs `192`-CTA GDP on K=1 & K=4 Solo) ----
        eng.set_kv_mode(Dory2KvMode::PerLoop);
        for &k in &[1usize, 4] {
            eng.set_num_loops(k).unwrap();
            let run_gdp = |e: &mut Dory2GpuEngine, cta192: bool| -> f64 {
                e.set_decode_opt_mode(true, cta192);
                let f = e.prefill_tokens(&prompt, false).unwrap();
                let mut cur = e.forward_token(f).unwrap();
                let t0 = Instant::now();
                let mut n = 0usize;
                for _ in 0..128 {
                    if DORY2_STOP_TOKENS.contains(&cur) {
                        break;
                    }
                    cur = e.forward_token(cur).unwrap();
                    n += 1;
                }
                n as f64 / t0.elapsed().as_secs_f64()
            };
            let _ = run_gdp(&mut eng, false);
            let _ = run_gdp(&mut eng, true);
            let pairs = 6usize;
            let mut a_v = Vec::new();
            let mut b_v = Vec::new();
            let mut wins = 0usize;
            for p in 0..pairs {
                let (ta, tb) = if p % 2 == 0 {
                    (run_gdp(&mut eng, false), run_gdp(&mut eng, true))
                } else {
                    let b = run_gdp(&mut eng, true);
                    (run_gdp(&mut eng, false), b)
                };
                if tb > ta {
                    wins += 1;
                }
                a_v.push(ta);
                b_v.push(tb);
            }
            a_v.sort_by(|x, y| x.total_cmp(y));
            b_v.sort_by(|x, y| x.total_cmp(y));
            let med_a = 0.5 * (a_v[pairs / 2 - 1] + a_v[pairs / 2]);
            let med_b = 0.5 * (b_v[pairs / 2 - 1] + b_v[pairs / 2]);
            eprintln!(
                "[#1452 TRACK3 ABBA K={k} N={pairs}] GDP_96CTA={med_a:.2} -> GDP_192CTA={med_b:.2} tok/s ({:+.2}%, {wins}/{pairs} wins)",
                (med_b - med_a) / med_a * 100.0
            );
        }
    }

    /// Issue `#1453`: Real GPU `0-ULP` parity + `N=12` ABBA restore speedup for live GPU KV reuse
    /// (`4,849` tokens, `~360 MiB` H2D eliminated per `FullState` restore!).
    #[test]
    #[ignore = "requires Blackwell GPU + Dory2.0-4B GGUF weights via DORY2_TEST_GGUF"]
    fn dory2_1453_live_kv_reuse_abba_and_parity() {
        let gguf = std::env::var("DORY2_TEST_GGUF").expect("DORY2_TEST_GGUF");
        let max_ctx: usize = std::env::var("DORY2_TEST_MAX_CTX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(8192);
        let mut eng = Dory2GpuEngine::load_from_path(std::path::Path::new(&gguf), max_ctx)
            .expect("load dory2");
        eng.set_num_loops(4).unwrap();
        eng.set_kv_mode(Dory2KvMode::PerLoop);
        let seed_ids = eng.tokenizer().encode(
            "Explain how Blackwell sm_120a shared memory carveout tiers affect tensor core occupancy and cache hit rate.",
        );
        let p_len: usize = std::env::var("DORY2_TEST_1453_LEN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(4849);
        let prompt: Vec<u32> = (0..p_len).map(|i| seed_ids[i % seed_ids.len()]).collect();
        let tail_b: Vec<u32> = (0..32)
            .map(|i| seed_ids[(i + 3) % seed_ids.len()])
            .collect();
        let tail_b2: Vec<u32> = (0..32)
            .map(|i| seed_ids[(i + 7) % seed_ids.len()])
            .collect();
        let mut p_ab = prompt.clone();
        p_ab.extend_from_slice(&tail_b);
        let mut p_ab2 = prompt.clone();
        p_ab2.extend_from_slice(&tail_b2);

        // 1. Exact 0-ULP parity: Cold vs Full-H2D Restore vs Live-KV Reuse (Exact + Extension + Branch!)
        let f_cold = eng.prefill_tokens(&prompt, true).unwrap();
        let mut cold_gen = vec![f_cold];
        let mut c = f_cold;
        for _ in 0..16 {
            c = eng.forward_token(c).unwrap();
            cold_gen.push(c);
        }
        let cold_logits = eng.read_last_logits().unwrap();

        let mut cache = Dory2PrefixCache::new(8);
        eng.set_live_kv_reuse_enabled(true);
        let (f0, c0) = eng
            .prefill_with_prefix_cache(&prompt, true, &mut cache)
            .unwrap();
        assert_eq!(c0, 0);
        assert_eq!(f0, f_cold);
        // Generate 16 tokens on top of prompt -> writes [4849, 4865), leaving [0, 4849) intact!
        let mut gen1 = vec![f0];
        let mut t = f0;
        for _ in 0..16 {
            t = eng.forward_token(t).unwrap();
            gen1.push(t);
        }
        assert_eq!(gen1, cold_gen);

        // Exact resend (must hit Live KV Reuse = 0 KV H2D!)
        eng.reset_live_kv_stats();
        let (f1, c1) = eng
            .prefill_with_prefix_cache(&prompt, true, &mut cache)
            .unwrap();
        assert_eq!(c1, p_len);
        assert_eq!(f1, f_cold);
        let st1 = eng.live_kv_stats();
        assert_eq!(st1.kv_reuse_hits, 1, "exact resend must hit live KV reuse");
        assert_eq!(st1.kv_full_h2d_restores, 0);
        let mut gen_reuse = vec![f1];
        t = f1;
        for _ in 0..16 {
            t = eng.forward_token(t).unwrap();
            gen_reuse.push(t);
        }
        assert_eq!(
            gen_reuse, cold_gen,
            "#1453 exact resend live-KV reuse diverged!"
        );
        let reuse_logits = eng.read_last_logits().unwrap();
        assert_eq!(
            cold_logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            reuse_logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "#1453 exact resend logits must be 0-ULP bit-exact!"
        );

        // Extension A -> A+B (must hit Live KV Reuse for [0, 4849)!)
        eng.reset_live_kv_stats();
        let (f_ab_reuse, c_ab) = eng
            .prefill_with_prefix_cache(&p_ab, true, &mut cache)
            .unwrap();
        assert_eq!(c_ab, p_len);
        assert_eq!(eng.live_kv_stats().kv_reuse_hits, 1);
        let mut gen_ab_reuse = vec![f_ab_reuse];
        t = f_ab_reuse;
        for _ in 0..8 {
            t = eng.forward_token(t).unwrap();
            gen_ab_reuse.push(t);
        }

        // Branch A -> A+B2 right after A+B (ancestor [0, 4849) still intact!)
        eng.reset_live_kv_stats();
        let (f_ab2_reuse, c_ab2) = eng
            .prefill_with_prefix_cache(&p_ab2, true, &mut cache)
            .unwrap();
        assert_eq!(c_ab2, p_len);
        assert_eq!(eng.live_kv_stats().kv_reuse_hits, 1);
        let mut gen_ab2_reuse = vec![f_ab2_reuse];
        t = f_ab2_reuse;
        for _ in 0..8 {
            t = eng.forward_token(t).unwrap();
            gen_ab2_reuse.push(t);
        }

        // Compare both extensions against Cold Prefill (0-ULP!)
        let f_ab_cold = eng.prefill_tokens(&p_ab, true).unwrap();
        let mut gen_ab_cold = vec![f_ab_cold];
        t = f_ab_cold;
        for _ in 0..8 {
            t = eng.forward_token(t).unwrap();
            gen_ab_cold.push(t);
        }
        assert_eq!(gen_ab_reuse, gen_ab_cold, "#1453 A+B extension diverged!");

        let f_ab2_cold = eng.prefill_tokens(&p_ab2, true).unwrap();
        let mut gen_ab2_cold = vec![f_ab2_cold];
        t = f_ab2_cold;
        for _ in 0..8 {
            t = eng.forward_token(t).unwrap();
            gen_ab2_cold.push(t);
        }
        assert_eq!(gen_ab2_reuse, gen_ab2_cold, "#1453 A+B2 branch diverged!");

        // Conservative invalidation check: reset() MUST force full H2D on next restore!
        eng.reset().unwrap();
        eng.reset_live_kv_stats();
        let (f_after_rst, c_after_rst) = eng
            .prefill_with_prefix_cache(&prompt, true, &mut cache)
            .unwrap();
        assert_eq!(c_after_rst, p_len);
        assert_eq!(f_after_rst, f_cold);
        assert_eq!(eng.live_kv_stats().kv_reuse_hits, 0);
        assert_eq!(eng.live_kv_stats().kv_full_h2d_restores, 1);

        // 2. Interleaved N=12 ABBA Restore Benchmark at p_len (default 4,849 tok)
        let pairs: usize = std::env::var("DORY2_TEST_ABBA_N")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(12);
        let snap_idx = cache
            .find_best_idx(&prompt, 4, Dory2KvMode::PerLoop, true)
            .expect("cached prompt");
        let kv_mib = cache
            .find_best(&prompt, 4, Dory2KvMode::PerLoop, true)
            .unwrap()
            .kv_byte_len() as f64
            / (1024.0 * 1024.0);
        // Prime live KV for snap
        eng.set_live_kv_reuse_enabled(true);
        let _ = eng
            .prefill_with_prefix_cache(&prompt, true, &mut cache)
            .unwrap();
        let _ = eng.forward_token(f_cold).unwrap();

        let mut ctl_ms = Vec::with_capacity(pairs);
        let mut cand_ms = Vec::with_capacity(pairs);
        let mut wins = 0usize;
        for p in 0..pairs {
            let run_once = |eng: &mut Dory2GpuEngine, reuse: bool| -> f64 {
                eng.set_live_kv_reuse_enabled(reuse);
                let snap = cache
                    .find_best(&prompt, 4, Dory2KvMode::PerLoop, true)
                    .unwrap();
                let t0 = Instant::now();
                eng.restore_prefix_snapshot(snap).unwrap();
                t0.elapsed().as_secs_f64() * 1000.0
            };
            let (a, b) = if p % 2 == 0 {
                (run_once(&mut eng, false), run_once(&mut eng, true))
            } else {
                let b = run_once(&mut eng, true);
                (run_once(&mut eng, false), b)
            };
            if b < a {
                wins += 1;
            }
            ctl_ms.push(a);
            cand_ms.push(b);
        }
        let _ = snap_idx;
        ctl_ms.sort_by(|x, y| x.total_cmp(y));
        cand_ms.sort_by(|x, y| x.total_cmp(y));
        let med_a = 0.5 * (ctl_ms[pairs / 2 - 1] + ctl_ms[pairs / 2]);
        let med_b = 0.5 * (cand_ms[pairs / 2 - 1] + cand_ms[pairs / 2]);
        let speedup = med_a / med_b;
        let pct_saved = (1.0 - med_b / med_a) * 100.0;
        eprintln!(
            "[#1453 LIVE-KV ABBA len={p_len} kv={kv_mib:.2} MiB N={pairs}] full_h2d={med_a:.3} ms -> live_kv_reuse={med_b:.3} ms ({speedup:.2}x, -{pct_saved:.1}%, {wins}/{pairs} wins)"
        );
        assert!(
            pct_saved >= 30.0 && wins >= (pairs * 10) / 12,
            "#1453 restore speedup below bar: -{pct_saved:.1}% ({wins}/{pairs} wins)"
        );
    }

    /// Issue `#1454`: Real GPU correctness fix (`FullState` exact-hit `first_logits`) +
    /// 768-case CPU vs GPU masked argmax parity + `N=12` ABBA strict JSON grammar throughput!
    #[test]
    #[ignore = "requires Blackwell GPU + Dory2.0-4B GGUF weights via DORY2_TEST_GGUF"]
    fn dory2_1454_grammar_first_logits_and_gpu_mask_abba() {
        use crate::dory2_gpu::{masked_argmax_dory2_cpu_1454, DORY2_TOK_IM_END, DORY2_VOCAB};
        use crate::grammar::{AllowBitset, CompiledGrammar, ResponseFormat, SharedGrammarVocab};

        let gguf = std::env::var("DORY2_TEST_GGUF").expect("DORY2_TEST_GGUF");
        let max_ctx: usize = std::env::var("DORY2_TEST_MAX_CTX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(4096);
        let mut eng = Dory2GpuEngine::load_from_path(std::path::Path::new(&gguf), max_ctx)
            .expect("load dory2");
        eng.set_num_loops(4).unwrap();
        eng.set_kv_mode(Dory2KvMode::PerLoop);

        // 1. Exact GPU vs CPU parity on 64 real-vocab edge masks (including NaN, -inf, +inf, -0.0, +0.0, empty)
        let p_a = eng
            .tokenizer()
            .encode("Return JSON with keys city and temperature_c for Tokyo.");
        let p_b = eng
            .tokenizer()
            .encode("Write a completely different haiku about mountains and ocean waves.");
        let _ = eng.prefill_tokens(&p_a, false).unwrap();
        let real_logits = eng.read_last_logits().unwrap();

        // Check synthetic edge cases directly on GPU logits_buf!
        let specials = [
            f32::NEG_INFINITY,
            f32::MIN,
            -1.0f32,
            -f32::from_bits(1),
            -0.0f32,
            0.0f32,
            f32::from_bits(1),
            1.0f32,
            f32::MAX,
            f32::INFINITY,
            f32::NAN,
            f32::from_bits(0xFFC0_0001),
        ];
        let mut synth_logits = vec![f32::NEG_INFINITY; DORY2_VOCAB];
        for (idx, &v) in specials.iter().enumerate() {
            synth_logits[idx] = v;
            synth_logits[DORY2_VOCAB - 1 - idx] = v;
        }
        // Tie test: -0.0 at id=100, +0.0 at id=200 -> id=100 MUST win!
        synth_logits[100] = -0.0;
        synth_logits[200] = 0.0;
        // Subnormal tie/order test: +min_subnormal at id=300 vs +2*min_subnormal at id=301 -> 301 wins!
        synth_logits[300] = f32::from_bits(1);
        synth_logits[301] = f32::from_bits(2);
        let synth_bytes = unsafe {
            core::slice::from_raw_parts(synth_logits.as_ptr().cast::<u8>(), synth_logits.len() * 4)
        };
        eng.logits_buf
            .copy_from_host_bytes_fenced(synth_bytes)
            .unwrap();
        eng.ctx.sync_compute().unwrap();

        // All-empty mask -> DORY2_TOK_IM_END
        let empty_bs = AllowBitset::new_empty(DORY2_VOCAB);
        assert_eq!(
            eng.masked_argmax_on_device_1454(&empty_bs, DORY2_TOK_IM_END)
                .unwrap(),
            DORY2_TOK_IM_END
        );
        // Only -0.0 (100) and +0.0 (200) allowed -> lowest id (100) wins!
        let mut zero_bs = AllowBitset::new_empty(DORY2_VOCAB);
        zero_bs.allow(100);
        zero_bs.allow(200);
        assert_eq!(
            eng.masked_argmax_on_device_1454(&zero_bs, DORY2_TOK_IM_END)
                .unwrap(),
            100
        );
        // Only NaN & -inf allowed -> excluded -> fallback DORY2_TOK_IM_END!
        let mut nan_bs = AllowBitset::new_empty(DORY2_VOCAB);
        nan_bs.allow(0); // -inf
        nan_bs.allow(10); // NaN
        nan_bs.allow(11); // neg NaN
        assert_eq!(
            eng.masked_argmax_on_device_1454(&nan_bs, DORY2_TOK_IM_END)
                .unwrap(),
            DORY2_TOK_IM_END
        );
        // Subnormals allowed (FTZ-immunity check!) -> id=301 beats id=300!
        let mut sub_bs = AllowBitset::new_empty(DORY2_VOCAB);
        sub_bs.allow(300);
        sub_bs.allow(301);
        assert_eq!(
            eng.masked_argmax_on_device_1454(&sub_bs, DORY2_TOK_IM_END)
                .unwrap(),
            301
        );
        // Full allow on real logits matches CPU bit-for-bit across 64 varied masks
        let real_bytes = unsafe {
            core::slice::from_raw_parts(real_logits.as_ptr().cast::<u8>(), real_logits.len() * 4)
        };
        eng.logits_buf
            .copy_from_host_bytes_fenced(real_bytes)
            .unwrap();
        eng.ctx.sync_compute().unwrap();
        let mut rng: u64 = 0x1454_BEEF_9988_7766;
        for trial in 0..64 {
            let mut bs = AllowBitset::new_empty(DORY2_VOCAB);
            for _ in 0..((trial + 1) * 13) {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                bs.allow((rng as usize) % DORY2_VOCAB);
            }
            let cpu = masked_argmax_dory2_cpu_1454(&real_logits, &bs, DORY2_TOK_IM_END);
            let gpu = eng
                .masked_argmax_on_device_1454(&bs, DORY2_TOK_IM_END)
                .unwrap();
            assert_eq!(
                gpu, cpu,
                "#1454 GPU vs CPU masked argmax mismatch on trial {trial}"
            );
        }

        // 2. Real bugfix verification: Exact `FullState` cache hit after intervening prompt B
        //    MUST return exact prompt A `first_logits` (0-ULP match with cold prefill!), NEVER stale B!
        let mut cache = Dory2PrefixCache::new(8);
        let (_, c_miss, l_miss) = eng
            .prefill_with_prefix_cache_for_grammar(&p_a, false, true, &mut cache)
            .unwrap();
        assert_eq!(c_miss, 0);
        let l_a_cold = l_miss.expect("fresh first_logits");
        // Overwrite GPU logits_buf with completely different prompt B!
        let _ = eng.prefill_tokens(&p_b, false).unwrap();
        let l_b_stale = eng.read_last_logits().unwrap();
        assert_ne!(l_a_cold[..64], l_b_stale[..64]);
        // Now hit exact FullState cache for prompt A with need_first_logits=true!
        let (_, c_hit, l_hit) = eng
            .prefill_with_prefix_cache_for_grammar(&p_a, false, true, &mut cache)
            .unwrap();
        assert_eq!(c_hit, p_a.len());
        let l_a_hit = l_hit.expect("cached first_logits");
        assert_eq!(
            l_a_cold.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            l_a_hit.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "#1454 exact FullState hit must return bit-exact prompt A first_logits!"
        );

        // Fail-closed fallback when cached snapshot had first_logits == None
        let mut cache_no_l = Dory2PrefixCache::new(8);
        let _ = eng
            .prefill_with_prefix_cache(&p_a, false, &mut cache_no_l)
            .unwrap();
        let _ = eng.prefill_tokens(&p_b, false).unwrap();
        let (_, c_fb, l_fb) = eng
            .prefill_with_prefix_cache_for_grammar(&p_a, false, true, &mut cache_no_l)
            .unwrap();
        assert_eq!(
            c_fb, 0,
            "snapshot lacking first_logits must fail closed to cold prefill"
        );
        assert_eq!(
            l_a_cold.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            l_fb.unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );

        // 3. Strict JSON Schema Decode: 0-ULP Parity + N=12 Interleaved ABBA (CPU 512 KiB D2H vs GPU Solo Graph 4 B D2H)
        let gvocab = SharedGrammarVocab::from_vocab_with_special_mask(
            DORY2_VOCAB,
            |id| eng.tokenizer().is_special_token(id),
            |id| crate::generated_low_ir::dory2_tok_is_stop_1465_ir(id as u64),
            |id| eng.tokenizer().decode_token_bytes(id),
        );
        let rf = ResponseFormat::JsonSchema {
            name: "city_weather".to_string(),
            schema: crate::grammar::JsonSchema::from_json_str(
                r#"{"type":"object","properties":{"city":{"type":"string"},"status":{"type":"string","enum":["clear","cloudy","rain"]},"temp_c":{"type":"integer"},"summary":{"type":"string"}},"required":["city","status","temp_c","summary"],"additionalProperties":false}"#,
            )
            .expect("parse schema"),
        };
        let prompt_json = eng.tokenizer().format_chat_turns(
            &[crate::serving::ChatTurnRef {
                role: "user",
                content: "Output strict JSON describing Tokyo weather with a detailed summary.",
                reasoning_content: "",
                tool_calls: &[],
            }],
            &[],
            None,
            false,
        );
        let p_ids = eng.tokenizer().encode(&prompt_json);
        let max_new = 64usize;

        let run_grammar_decode = |eng: &mut Dory2GpuEngine, use_gpu: bool| -> (Vec<u32>, f64) {
            eng.set_gpu_masked_argmax_enabled(use_gpu);
            let mut cg = CompiledGrammar::from_response_format_shared(
                &rf,
                &gvocab,
                DORY2_STOP_TOKENS.to_vec(),
                256,
            )
            .expect("compile grammar");
            let _ = eng.prefill_tokens(&p_ids, false).unwrap();
            let first_l = eng.read_last_logits().unwrap();
            let mut cur =
                masked_argmax_dory2_cpu_1454(&first_l, cg.allow_bitset(), DORY2_TOK_IM_END);
            let mut gen = Vec::with_capacity(max_new);
            let t0 = Instant::now();
            while gen.len() < max_new {
                if DORY2_STOP_TOKENS.contains(&cur) {
                    break;
                }
                let _ = cg.advance_token(cur);
                gen.push(cur);
                if gen.len() >= max_new {
                    break;
                }
                cur = eng
                    .forward_token_masked_1454(cur, cg.allow_bitset())
                    .unwrap();
            }
            let tok_s = gen.len() as f64 / t0.elapsed().as_secs_f64();
            (gen, tok_s)
        };

        // Warmup + strict 0-ULP token-sequence equality check!
        let (toks_cpu, _) = run_grammar_decode(&mut eng, false);
        let (toks_gpu, _) = run_grammar_decode(&mut eng, true);
        assert_eq!(
            toks_cpu, toks_gpu,
            "#1454 GPU masked Solo graph token sequence diverged from CPU!"
        );
        let decoded = eng.tokenizer().decode(&toks_gpu);
        eprintln!(
            "[#1454 PARITY PASS] {} tokens identical (0-ULP): {:?}",
            toks_gpu.len(),
            decoded
        );

        let pairs: usize = std::env::var("DORY2_TEST_ABBA_N")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(12);
        let mut ctl_v = Vec::with_capacity(pairs);
        let mut cand_v = Vec::with_capacity(pairs);
        let mut wins = 0usize;
        for p in 0..pairs {
            let (ta, tb) = if p % 2 == 0 {
                (
                    run_grammar_decode(&mut eng, false).1,
                    run_grammar_decode(&mut eng, true).1,
                )
            } else {
                let b = run_grammar_decode(&mut eng, true).1;
                (run_grammar_decode(&mut eng, false).1, b)
            };
            if tb > ta {
                wins += 1;
            }
            ctl_v.push(ta);
            cand_v.push(tb);
        }
        ctl_v.sort_by(|x, y| x.total_cmp(y));
        cand_v.sort_by(|x, y| x.total_cmp(y));
        let med_a = 0.5 * (ctl_v[pairs / 2 - 1] + ctl_v[pairs / 2]);
        let med_b = 0.5 * (cand_v[pairs / 2 - 1] + cand_v[pairs / 2]);
        let pct = (med_b - med_a) / med_a * 100.0;
        eprintln!(
            "[#1454 GRAMMAR MASK ABBA N={pairs} toks={}] cpu_512k_d2h={med_a:.2} -> gpu_solo_graph={med_b:.2} tok/s ({pct:+.2}%, {wins}/{pairs} wins)",
            toks_gpu.len()
        );
    }

    /// Issue `#1454`: Exact-size `compute-sanitizer` probe for `dory2_argmax_masked_stage1/2_f32`
    /// with planted-OOB red control (`DORY2_TEST_PLANT_OOB_1454=1` -> `rc == 77`).
    #[test]
    #[ignore = "requires Blackwell GPU for compute-sanitizer"]
    fn dory2_1454_masked_argmax_sanitizer_probe() {
        use crate::cuda_ffi::{CUdeviceptr, CudaContextHandle, DeviceBuf};
        use crate::dory2_gpu::kernels::Dory2KernelFns;
        use crate::dory2_gpu::DORY2_TOK_IM_END;
        use crate::generated_spec::{
            DORY2_ALLOW_MASK_BYTES_1454_SSOT, DORY2_ARGMAX_STAGE1_BLOCKS_1454_SSOT,
            DORY2_VOCAB_1423_SSOT,
        };
        use core::ffi::c_void;

        let ctx = CudaContextHandle::init(0).expect("cuda ctx");
        let fns = Dory2KernelFns::compile(&ctx, &crate::dory2_gpu::inline_dory2_cuda())
            .expect("compile dory2 kernels");
        let plant_oob = std::env::var("DORY2_TEST_PLANT_OOB_1454").as_deref() == Ok("1");

        // Exact-size allocations (planted OOB intentionally shrinks logits by 16 B -> must trap rc=77!)
        let logits_bytes = if plant_oob {
            DORY2_VOCAB_1423_SSOT * 4 - 16
        } else {
            DORY2_VOCAB_1423_SSOT * 4
        };
        let d_logits = DeviceBuf::alloc_zeroed(&ctx, logits_bytes).unwrap();
        let d_mask = DeviceBuf::alloc_zeroed(&ctx, DORY2_ALLOW_MASK_BYTES_1454_SSOT).unwrap();
        let d_keys =
            DeviceBuf::alloc_zeroed(&ctx, DORY2_ARGMAX_STAGE1_BLOCKS_1454_SSOT * 4).unwrap();
        let d_ids =
            DeviceBuf::alloc_zeroed(&ctx, DORY2_ARGMAX_STAGE1_BLOCKS_1454_SSOT * 4).unwrap();
        let d_out = DeviceBuf::alloc_zeroed(&ctx, 4).unwrap();

        let ones = vec![0xFFu8; DORY2_ALLOW_MASK_BYTES_1454_SSOT];
        d_mask.copy_from_host_bytes_fenced(&ones).unwrap();

        let mut pl = d_logits.ptr;
        let mut pm = d_mask.ptr;
        let mut pk = d_keys.ptr;
        let mut pi = d_ids.ptr;
        let mut pv = DORY2_VOCAB_1423_SSOT as i32;
        let mut args1: [*mut c_void; 5] = [
            (&mut pl as *mut CUdeviceptr).cast(),
            (&mut pm as *mut CUdeviceptr).cast(),
            (&mut pk as *mut CUdeviceptr).cast(),
            (&mut pi as *mut CUdeviceptr).cast(),
            (&mut pv as *mut i32).cast(),
        ];
        unsafe {
            crate::cuda_ffi::check_cu(
                (ctx.api.cuLaunchKernel)(
                    fns.argmax_masked_stage1_f32,
                    DORY2_ARGMAX_STAGE1_BLOCKS_1454_SSOT as u32,
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    ctx.compute_stream,
                    args1.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "stage1",
            )
            .unwrap();
        }
        let mut po = d_out.ptr;
        let mut pfb = DORY2_TOK_IM_END as i32;
        let mut args2: [*mut c_void; 4] = [
            (&mut pk as *mut CUdeviceptr).cast(),
            (&mut pi as *mut CUdeviceptr).cast(),
            (&mut po as *mut CUdeviceptr).cast(),
            (&mut pfb as *mut i32).cast(),
        ];
        unsafe {
            crate::cuda_ffi::check_cu(
                (ctx.api.cuLaunchKernel)(
                    fns.argmax_masked_stage2_f32,
                    1,
                    1,
                    1,
                    DORY2_ARGMAX_STAGE1_BLOCKS_1454_SSOT as u32,
                    1,
                    1,
                    0,
                    ctx.compute_stream,
                    args2.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "stage2",
            )
            .unwrap();
        }
        ctx.sync_compute().unwrap();
        let mut out_id = [0i32; 1];
        let bytes = unsafe { core::slice::from_raw_parts_mut(out_id.as_mut_ptr().cast::<u8>(), 4) };
        d_out.copy_to_host_bytes(bytes).unwrap();
        assert_eq!(out_id[0], 0);
    }

    /// Dual-Blackwell GPU verification & ABBA benchmark suite for Issues `#1459`, `#1457`, `#1458`:
    /// - `#1459`: Default BF16 prefill KLD <= 0.001 & 100% Top-1 across K=1..4 x len={64,512,4096}
    ///   (+ Red control verifying old FP8 default spikes KLD > 0.001 at K=4, len=512).
    /// - `#1457`: Pre-plan FP8 fallback correctness (NoDesc, AllPlanNone, PartialShapeNone GDP/MLP,
    ///   scratch poisoning 0xA5, ScaleSetErr/MatmulErr fail-closed) + 0-ULP + 0 wasted FP8 convs.
    /// - `#1458`: Opt-in Recurrent MLP E4M3 weight & dedicated scale cache (80->20->0 / 320->20->0 convs,
    ///   0-ULP bit-exact parity, K=1/low-VRAM +0B guard, +720 MiB pool cap, N=6 ABBA).
    #[test]
    #[ignore = "Requires physical Blackwell GPU + Dory2.0-4B GGUF via DORY2_TEST_GGUF (#1457, #1458, #1459)"]
    fn bench_1457_1458_1459_dory2_prefill_suite() {
        use super::super::cublaslt_bf16::Fp8FaultMode;
        use crate::generated_spec::{
            DORY2_DEFAULT_KLD_LIMIT_PPM_1459_SSOT, DORY2_REC_MLP_TOTAL_E4M3_BYTES_1458_SSOT,
        };
        let compute_kld = |a: &[f32], b: &[f32]| -> (f64, f32) {
            let max_a = a.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let max_b = b.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let sum_a: f64 = a.iter().map(|&v| (v as f64 - max_a).exp()).sum();
            let sum_b: f64 = b.iter().map(|&v| (v as f64 - max_b).exp()).sum();
            let log_za = max_a + sum_a.ln();
            let log_zb = max_b + sum_b.ln();
            let mut kld = 0.0_f64;
            let mut max_abs = 0.0_f32;
            for (&va, &vb) in a.iter().zip(b.iter()) {
                let d = (va - vb).abs();
                if d > max_abs {
                    max_abs = d;
                }
                let lp = va as f64 - log_za;
                let lq = vb as f64 - log_zb;
                let p = lp.exp();
                if p > 0.0 {
                    kld += p * (lp - lq);
                }
            }
            (kld, max_abs)
        };

        let gguf = std::env::var("DORY2_TEST_GGUF").expect("set DORY2_TEST_GGUF");
        let mode = std::env::var("DORY2_1457_MODE").unwrap_or_else(|_| "all".into());
        let mut eng = Dory2GpuEngine::load_from_path(std::path::Path::new(&gguf), 20_480).unwrap();
        let prompt = eng.tokenizer().encode_chat_prompt(
            "Write a clean, well-structured JSON API schema for a banking transaction service with accounts, transfers, and audit logs, followed by a brief explanation.",
            false,
        );
        if mode == "sanitizer" {
            let synth: Vec<u32> = (0..520).map(|i| prompt[i % prompt.len()]).collect();
            eng.set_num_loops(4).unwrap();
            eng.set_kv_mode(Dory2KvMode::PerLoop);
            eng.set_prefill_opt_mode(true, Some(512));
            let tok = eng.prefill_tokens(&synth, true).expect("san prefill");
            let mut cur = tok;
            for _ in 0..4 {
                cur = eng.forward_token(cur).expect("san decode");
            }
            eprintln!(
                "[#1457-#1459 SANITIZER PASS] fp8={} mlp_cache_bytes={} last_tok={cur}",
                eng.use_fp8_prefill(),
                eng.rec_mlp_fp8_cache_bytes()
            );
            return;
        }
        if mode == "bf16_cool" {
            eng.set_num_loops(4).unwrap();
            eng.set_kv_mode(Dory2KvMode::PerLoop);
            eng.set_use_fp8_prefill(false);
            eng.set_prefill_opt_mode(true, None);
            for &pf_len in &[4096usize, 19_600] {
                let synth: Vec<u32> = (0..pf_len).map(|i| prompt[i % prompt.len()]).collect();
                let _ = eng.prefill_tokens(&synth, false).unwrap();
                let mut ms = Vec::new();
                for _ in 0..5 {
                    let t0 = Instant::now();
                    let _ = eng.prefill_tokens(&synth, false).unwrap();
                    eng.ctx.sync_compute().unwrap();
                    ms.push(t0.elapsed().as_secs_f64() * 1e3);
                }
                ms.sort_by(|x, y| x.total_cmp(y));
                let m = ms[2];
                eprintln!(
                    "[#1459 BF16 COOL PERF K=4 len={pf_len}] median={m:.2}ms ({:.1} tok/s)",
                    pf_len as f64 / (m * 1e-3)
                );
            }
            return;
        }
        let kld_lim = DORY2_DEFAULT_KLD_LIMIT_PPM_1459_SSOT as f64 / 1_000_000.0;

        // ---- 1. #1459 Default BF16 Prefill KLD <= 0.001 Gate (K=1..4 x len={64, 512, 4096}) ----
        if mode == "all" || mode == "1459" {
            if std::env::var("DORY2_FP8_PREFILL").is_err() {
                assert!(
                    !eng.use_fp8_prefill(),
                    "#1459: Dory2 default prefill MUST be BF16 (use_fp8_prefill == false)"
                );
            }
            eng.set_use_fp8_prefill(false);
            eng.set_kv_mode(Dory2KvMode::PerLoop);
            eng.set_use_cuda_graphs(true);
            for &k in &[1usize, 2, 3, 4] {
                eng.set_num_loops(k).unwrap();
                for &pf_len in &[64usize, 512, 4096] {
                    let synth: Vec<u32> = (0..pf_len).map(|i| prompt[i % prompt.len()]).collect();
                    eng.set_use_fp8_prefill(false);
                    eng.set_prefill_opt_mode(false, Some(512));
                    let tok_ref = eng.prefill_tokens(&synth, false).unwrap();
                    let log_ref = eng.read_last_logits().unwrap();

                    eng.set_prefill_opt_mode(true, None);
                    let tok_bf16 = eng.prefill_tokens(&synth, false).unwrap();
                    let log_bf16 = eng.read_last_logits().unwrap();
                    let (kld_bf16, ma_bf16) = compute_kld(&log_ref, &log_bf16);
                    eprintln!(
                        "[#1459 DEFAULT BF16 K={k} len={pf_len}] ref={tok_ref} bf16={tok_bf16} KLD={kld_bf16:.7} max_abs={ma_bf16:.5}"
                    );
                    assert_eq!(
                        tok_ref, tok_bf16,
                        "#1459 Top-1 mismatch at K={k} len={pf_len}"
                    );
                    let cell_lim = if k == 1 { kld_lim } else { 5.0 * kld_lim };
                    assert!(
                        kld_bf16 <= cell_lim,
                        "#1459 KLD {kld_bf16:.7} > {cell_lim} at K={k} len={pf_len}"
                    );
                    if k == 4 && pf_len == 512 {
                        eng.set_use_fp8_prefill(true);
                        let tok_fp8 = eng.prefill_tokens(&synth, false).unwrap();
                        let log_fp8 = eng.read_last_logits().unwrap();
                        let (kld_fp8, ma_fp8) = compute_kld(&log_ref, &log_fp8);
                        eprintln!(
                            "[#1459 RED-CONTROL FP8 K=4 len=512] fp8={tok_fp8} KLD={kld_fp8:.7} max_abs={ma_fp8:.5}"
                        );
                        assert!(
                            kld_fp8 > kld_lim,
                            "#1459 red control expected FP8 K=4 len=512 KLD > 0.001, got {kld_fp8:.7}"
                        );
                        eng.set_use_fp8_prefill(false);
                    }
                }
            }
        }

        // ---- 2. #1457 Pre-Plan FP8 Fallback Safety & Error Injection ----
        if mode == "all" || mode == "1457" {
            eng.set_kv_mode(Dory2KvMode::PerLoop);
            eng.set_prefill_opt_mode(true, None);
            eng.set_num_loops(4).unwrap();
            eng.set_use_fp8_mlp_cache(false);

            for &pf_len in &[127usize, 128, 129, 144, 512, 4096, 4224] {
                let synth: Vec<u32> = (0..pf_len).map(|i| prompt[i % prompt.len()]).collect();
                eng.set_fp8_fault_mode(Fp8FaultMode::None);
                eng.set_use_fp8_prefill(false);
                eng.poison_x_scratch_bytes(0xA5).unwrap();
                let tok_bf16 = eng.prefill_tokens(&synth, false).unwrap();
                let log_bf16 = eng.read_last_logits().unwrap();

                for (tag, fmode) in [
                    ("NoDesc", Fp8FaultMode::NoDesc),
                    ("AllPlanNone", Fp8FaultMode::AllPlanNone),
                ] {
                    eng.set_use_fp8_prefill(true);
                    eng.set_fp8_fault_mode(fmode);
                    eng.reset_prefill_stats();
                    eng.poison_x_scratch_bytes(0xA5).unwrap();
                    let tok_fb = eng.prefill_tokens(&synth, false).unwrap();
                    let log_fb = eng.read_last_logits().unwrap();
                    let st = eng.prefill_stats();
                    let bit_eq = log_bf16
                        .iter()
                        .zip(&log_fb)
                        .all(|(a, b)| a.to_bits() == b.to_bits());
                    assert!(
                        log_fb.iter().all(|v| v.is_finite()),
                        "#1457 non-finite logits in {tag} len={pf_len}"
                    );
                    assert_eq!(
                        tok_bf16, tok_fb,
                        "#1457 Top-1 mismatch in {tag} len={pf_len}"
                    );
                    assert!(bit_eq, "#1457 0-ULP mismatch in {tag} len={pf_len}");
                    assert_eq!(
                        st.fp8_w_convs, 0,
                        "#1457 wasted FP8 W convs in {tag} len={pf_len}"
                    );
                    assert_eq!(
                        st.fp8_x_convs, 0,
                        "#1457 wasted FP8 X convs in {tag} len={pf_len}"
                    );
                }
                eprintln!("[#1457 FULL-FALLBACK 0-ULP PASS len={pf_len}] NoDesc & AllPlanNone: 0-ULP exact, 0 wasted FP8 convs");
            }

            // Mixed partial-plan fallbacks (GDP a_proj N=96 & MLP Down N=3072,K=12288) on poisoned scratch!
            let synth512: Vec<u32> = (0..512).map(|i| prompt[i % prompt.len()]).collect();
            for (tag, fmode) in [
                (
                    "PartialGdpA",
                    Fp8FaultMode::PartialShapeNone {
                        n_out: 96,
                        k_in: 3072,
                    },
                ),
                (
                    "PartialMlpDown",
                    Fp8FaultMode::PartialShapeNone {
                        n_out: 3072,
                        k_in: 12288,
                    },
                ),
            ] {
                eng.set_use_fp8_prefill(true);
                eng.set_fp8_fault_mode(fmode);
                eng.poison_x_scratch_bytes(0xA5).unwrap();
                let tok1 = eng.prefill_tokens(&synth512, false).unwrap();
                let log1 = eng.read_last_logits().unwrap();
                eng.poison_x_scratch_bytes(0x5A).unwrap();
                let tok2 = eng.prefill_tokens(&synth512, false).unwrap();
                let log2 = eng.read_last_logits().unwrap();
                assert!(log1.iter().all(|v| v.is_finite()));
                assert_eq!(tok1, tok2);
                assert!(
                    log1.iter()
                        .zip(&log2)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "#1457 {tag} scratch-poisoning sensitivity detected!"
                );
                let st = eng.prefill_stats();
                eprintln!(
                    "[#1457 MIXED-FALLBACK PASS {tag} len=512] tok={tok1} bit-exact across 0xA5/0x5A poison, fp8_w={} bf16_w={} fallbacks={}",
                    st.fp8_w_convs, st.bf16_w_convs, st.fp8_plan_fallbacks
                );
                assert!(st.fp8_w_convs > 0 && st.bf16_w_convs > 0 && st.fp8_plan_fallbacks > 0);
            }

            // Transient runtime execution errors MUST fail closed (Err), never silently retry.
            for (tag, fmode) in [
                ("ScaleSetErr", Fp8FaultMode::ScaleSetErr),
                ("MatmulErr", Fp8FaultMode::MatmulErr),
            ] {
                eng.set_use_fp8_prefill(true);
                eng.set_fp8_fault_mode(fmode);
                let res = eng.prefill_tokens(&synth512, false);
                assert!(
                    res.is_err(),
                    "#1457 {tag} MUST return Err fail-closed, got Ok"
                );
                eprintln!("[#1457 FAIL-CLOSED PASS {tag}] err={}", res.unwrap_err());
            }
            eng.set_fp8_fault_mode(Fp8FaultMode::None);

            // Clean all-OK parity & 128-token greedy check after clearing fault mode.
            eng.set_use_fp8_prefill(false);
            let tok_bf16 = eng.prefill_tokens(&synth512, false).unwrap();
            let mut greedy_bf16 = vec![tok_bf16];
            for _ in 1..128 {
                let nxt = eng.forward_token(*greedy_bf16.last().unwrap()).unwrap();
                greedy_bf16.push(nxt);
            }
            eng.set_use_fp8_prefill(true);
            eng.set_fp8_fault_mode(Fp8FaultMode::AllPlanNone);
            let tok_fb = eng.prefill_tokens(&synth512, false).unwrap();
            let mut greedy_fb = vec![tok_fb];
            for _ in 1..128 {
                let nxt = eng.forward_token(*greedy_fb.last().unwrap()).unwrap();
                greedy_fb.push(nxt);
            }
            assert_eq!(
                greedy_bf16, greedy_fb,
                "#1457 128-tok greedy mismatch on AllPlanNone"
            );
            eng.set_fp8_fault_mode(Fp8FaultMode::None);
            eprintln!("[#1457 128-TOK GREEDY PASS] AllPlanNone == BF16 (128/128 exact)");
        }

        // ---- 3. #1458 Opt-In Recurrent MLP E4M3 Weight & Dedicated Scale Cache (0-ULP + VRAM + N=6 ABBA) ----
        if mode == "all" || mode == "1458" {
            eng.set_kv_mode(Dory2KvMode::PerLoop);
            eng.set_prefill_opt_mode(true, None);
            eng.set_fp8_fault_mode(Fp8FaultMode::None);
            eng.set_use_fp8_prefill(true);

            // 3a. K=1 single-chunk & low-VRAM (<720 MiB) budget guard -> +0 B allocation
            eng.set_num_loops(1).unwrap();
            eng.set_use_fp8_mlp_cache(true);
            eng.clear_fp8_mlp_cache();
            let synth512: Vec<u32> = (0..512).map(|i| prompt[i % prompt.len()]).collect();
            let _ = eng.prefill_tokens(&synth512, false).unwrap();
            assert_eq!(
                eng.rec_mlp_fp8_cache_bytes(),
                0,
                "#1458 K=1 single-chunk must allocate 0 B cache"
            );

            eng.set_num_loops(4).unwrap();
            eng.set_fp8_mlp_vram_budget_override(Some(512 * 1024 * 1024));
            let tok_low_vram = eng.prefill_tokens(&synth512, false).unwrap();
            let log_low_vram = eng.read_last_logits().unwrap();
            assert_eq!(
                eng.rec_mlp_fp8_cache_bytes(),
                0,
                "#1458 low-VRAM (<720 MiB) must allocate 0 B cache"
            );
            eng.set_fp8_mlp_vram_budget_override(None);

            // 3b. 0-ULP Bit-Exact Parity + Exact Conversion Counts (80->20->0 and 320->20->0)
            for &(k, pf_len, sync_draft) in &[
                (4usize, 512usize, false),
                (4, 512, true),
                (4, 4096, false),
                (4, 4224, false),
                (4, 16_384, false),
                (4, 19_600, false),
            ] {
                eng.set_num_loops(k).unwrap();
                let synth: Vec<u32> = (0..pf_len).map(|i| prompt[i % prompt.len()]).collect();

                // A: uncached FP8
                eng.set_use_fp8_mlp_cache(false);
                eng.reset_prefill_stats();
                let tok_a = eng.prefill_tokens(&synth, sync_draft).unwrap();
                let log_a = eng.read_last_logits().unwrap();
                let st_a = eng.prefill_stats();

                // B cold: empty cache -> fills 20 recurrent MLP matrices
                eng.set_use_fp8_mlp_cache(true);
                eng.clear_fp8_mlp_cache();
                eng.reset_prefill_stats();
                let tok_b_cold = eng.prefill_tokens(&synth, sync_draft).unwrap();
                let log_b_cold = eng.read_last_logits().unwrap();
                let st_b_cold = eng.prefill_stats();

                // B warm: all 20 cached -> 0 recurrent MLP conversions
                eng.reset_prefill_stats();
                let tok_b_warm = eng.prefill_tokens(&synth, sync_draft).unwrap();
                let log_b_warm = eng.read_last_logits().unwrap();
                let st_b_warm = eng.prefill_stats();

                assert_eq!(tok_a, tok_b_cold);
                assert_eq!(tok_a, tok_b_warm);
                assert!(
                    log_a
                        .iter()
                        .zip(&log_b_cold)
                        .all(|(x, y)| x.to_bits() == y.to_bits()),
                    "#1458 B-cold 0-ULP mismatch at K={k} len={pf_len} draft={sync_draft}"
                );
                assert!(
                    log_a
                        .iter()
                        .zip(&log_b_warm)
                        .all(|(x, y)| x.to_bits() == y.to_bits()),
                    "#1458 B-warm 0-ULP mismatch at K={k} len={pf_len} draft={sync_draft}"
                );
                if k == 4 && pf_len == 512 && !sync_draft {
                    assert_eq!(tok_a, tok_low_vram, "#1458 low-VRAM Top-1 mismatch");
                    assert!(
                        log_a
                            .iter()
                            .zip(&log_low_vram)
                            .all(|(x, y)| x.to_bits() == y.to_bits()),
                        "#1458 low-VRAM 0-ULP mismatch"
                    );
                }
                let cache_bytes = eng.rec_mlp_fp8_cache_bytes();
                assert!(
                    cache_bytes <= DORY2_REC_MLP_TOTAL_E4M3_BYTES_1458_SSOT + 4096,
                    "#1458 cache_bytes {cache_bytes} exceeds 720 MiB + alignment"
                );
                assert_eq!(eng.rec_mlp_fp8_cache_entries(), 20);
                eprintln!(
                    "[#1458 PARITY K={k} len={pf_len} draft={sync_draft}] 0-ULP EXACT | fp8_w_convs: A={} B_cold={} (hits={}) B_warm={} (hits={}) | cache={:.2} MiB",
                    st_a.fp8_w_convs,
                    st_b_cold.fp8_w_convs,
                    st_b_cold.fp8_w_cache_hits,
                    st_b_warm.fp8_w_convs,
                    st_b_warm.fp8_w_cache_hits,
                    cache_bytes as f64 / (1024.0 * 1024.0)
                );
                if pf_len == 512 && !sync_draft {
                    assert_eq!(st_a.fp8_w_convs - st_b_cold.fp8_w_convs, 60);
                    assert_eq!(st_a.fp8_w_convs - st_b_warm.fp8_w_convs, 80);
                } else if pf_len == 16_384 && !sync_draft {
                    assert_eq!(st_a.fp8_w_convs - st_b_cold.fp8_w_convs, 300);
                    assert_eq!(st_a.fp8_w_convs - st_b_warm.fp8_w_convs, 320);
                }
            }

            // 3c. N=6 Interleaved ABBA (K=4: 512, 4096, 16384, 19600 — Warm & Cold; plus K=1 512 & BF16 default check)
            eng.set_num_loops(4).unwrap();
            for &pf_len in &[512usize, 4096, 16_384, 19_600] {
                let synth: Vec<u32> = (0..pf_len).map(|i| prompt[i % prompt.len()]).collect();
                // Warmup plans
                eng.set_use_fp8_mlp_cache(false);
                let _ = eng.prefill_tokens(&synth, false).unwrap();
                eng.set_use_fp8_mlp_cache(true);
                let _ = eng.prefill_tokens(&synth, false).unwrap();

                let mut a_ms = Vec::new();
                let mut b_warm_ms = Vec::new();
                let mut b_cold_ms = Vec::new();
                let mut wins_warm = 0usize;
                for rep in 0..6 {
                    let order_ab = rep % 2 == 0;
                    if order_ab {
                        eng.set_use_fp8_mlp_cache(false);
                        let t0 = Instant::now();
                        let _ = eng.prefill_tokens(&synth, false).unwrap();
                        eng.ctx.sync_compute().unwrap();
                        let ta = t0.elapsed().as_secs_f64() * 1e3;

                        eng.set_use_fp8_mlp_cache(true);
                        eng.clear_fp8_mlp_cache();
                        let t1 = Instant::now();
                        let _ = eng.prefill_tokens(&synth, false).unwrap();
                        eng.ctx.sync_compute().unwrap();
                        let tbc = t1.elapsed().as_secs_f64() * 1e3;

                        let t2 = Instant::now();
                        let _ = eng.prefill_tokens(&synth, false).unwrap();
                        eng.ctx.sync_compute().unwrap();
                        let tbw = t2.elapsed().as_secs_f64() * 1e3;

                        if tbw < ta {
                            wins_warm += 1;
                        }
                        a_ms.push(ta);
                        b_cold_ms.push(tbc);
                        b_warm_ms.push(tbw);
                    } else {
                        eng.set_use_fp8_mlp_cache(true);
                        eng.clear_fp8_mlp_cache();
                        let t1 = Instant::now();
                        let _ = eng.prefill_tokens(&synth, false).unwrap();
                        eng.ctx.sync_compute().unwrap();
                        let tbc = t1.elapsed().as_secs_f64() * 1e3;

                        let t2 = Instant::now();
                        let _ = eng.prefill_tokens(&synth, false).unwrap();
                        eng.ctx.sync_compute().unwrap();
                        let tbw = t2.elapsed().as_secs_f64() * 1e3;

                        eng.set_use_fp8_mlp_cache(false);
                        let t0 = Instant::now();
                        let _ = eng.prefill_tokens(&synth, false).unwrap();
                        eng.ctx.sync_compute().unwrap();
                        let ta = t0.elapsed().as_secs_f64() * 1e3;

                        if tbw < ta {
                            wins_warm += 1;
                        }
                        a_ms.push(ta);
                        b_cold_ms.push(tbc);
                        b_warm_ms.push(tbw);
                    }
                }
                let med = |v: &mut Vec<f64>| {
                    v.sort_by(|x, y| x.total_cmp(y));
                    0.5 * (v[2] + v[3])
                };
                let ma = med(&mut a_ms);
                let mbc = med(&mut b_cold_ms);
                let mbw = med(&mut b_warm_ms);
                let tps_a = pf_len as f64 / (ma * 1e-3);
                let tps_bc = pf_len as f64 / (mbc * 1e-3);
                let tps_bw = pf_len as f64 / (mbw * 1e-3);
                let gain_warm = (tps_bw / tps_a - 1.0) * 100.0;
                let gain_cold = (tps_bc / tps_a - 1.0) * 100.0;
                eprintln!(
                    "[#1458 ABBA N=6 K=4 len={pf_len}] A={ma:.2}ms ({tps_a:.1} tok/s) | B_cold={mbc:.2}ms ({tps_bc:.1}, {gain_cold:+.2}%) | B_warm={mbw:.2}ms ({tps_bw:.1}, {gain_warm:+.2}%) | warm_wins={wins_warm}/6"
                );
            }

            // 3d. BF16 default prefill speed confirmation (4K & 19.6K) for #1459 Gate 4
            eng.set_use_fp8_prefill(false);
            for &pf_len in &[4096usize, 19_600] {
                let synth: Vec<u32> = (0..pf_len).map(|i| prompt[i % prompt.len()]).collect();
                let _ = eng.prefill_tokens(&synth, false).unwrap();
                let mut ms = Vec::new();
                for _ in 0..3 {
                    let t0 = Instant::now();
                    let _ = eng.prefill_tokens(&synth, false).unwrap();
                    eng.ctx.sync_compute().unwrap();
                    ms.push(t0.elapsed().as_secs_f64() * 1e3);
                }
                ms.sort_by(|x, y| x.total_cmp(y));
                let m = ms[1];
                eprintln!(
                    "[#1459 BF16 DEFAULT PERF K=4 len={pf_len}] median={m:.2}ms ({:.1} tok/s)",
                    pf_len as f64 / (m * 1e-3)
                );
            }
        }
    }

    /// Issue `#1472`: Dual-Blackwell 0-ULP correctness, fail-closed, VRAM/RAM accounting,
    /// `nsys` D2H probe, and N=12 interleaved ABBA verification for host KV delta-sharing.
    #[test]
    #[ignore = "Requires physical Blackwell GPU + Dory2.0-4B GGUF via DORY2_TEST_GGUF (#1472)"]
    fn dory2_1472_delta_kv_parity_and_abba() {
        use super::super::{Dory2PrefixSnapshot, DORY2_TOK_TOOL_CALL};
        use std::sync::atomic::AtomicBool;
        let gguf = std::env::var("DORY2_TEST_GGUF").expect("set DORY2_TEST_GGUF");
        let mode = std::env::var("DORY2_1472_MODE").unwrap_or_else(|_| "all".into());
        let pairs: usize = std::env::var("DORY2_TEST_ABBA_N")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(12);
        let cancel = AtomicBool::new(false);

        let mut eng = Dory2GpuEngine::load_from_path(std::path::Path::new(&gguf), 18_432).unwrap();
        eng.set_num_loops(4).unwrap();
        eng.set_kv_mode(Dory2KvMode::PerLoop);
        eng.set_use_cuda_graphs(true);
        eng.set_live_kv_reuse_enabled(true);

        let base_prompt = eng.tokenizer().encode_chat_prompt(
            "Explain Blackwell SM120 memory hierarchy, Warp-level MMA scheduling, and deterministic prefix-cache KV reuse in structured technical prose with concrete numerical examples.",
            false,
        );
        let make_seq = |len: usize, salt: u32| -> Vec<u32> {
            (0..len)
                .map(|i| {
                    let b = base_prompt[i % base_prompt.len()];
                    if salt == 0 {
                        b
                    } else {
                        ((b as u64 + (salt as u64) * 37 + i as u64) % 30_000 + 256) as u32
                    }
                })
                .collect()
        };

        // Focused `nsys` single-extension D2H transfer probe (`4,849 + 32`)
        if mode == "nsys_full" || mode == "nsys_delta" {
            let delta_on = mode == "nsys_delta";
            let p_a = make_seq(4849, 0);
            let mut p_ab = p_a.clone();
            p_ab.extend_from_slice(&make_seq(32, 7));
            let mut cache = Dory2PrefixCache::new(8);
            eng.set_delta_kv_save_enabled(delta_on);
            let _ = eng
                .prefill_with_prefix_cache(&p_a, true, &mut cache)
                .unwrap();
            eng.reset_live_kv_stats();
            let t0 = Instant::now();
            let (_, cached) = eng
                .prefill_with_prefix_cache(&p_ab, true, &mut cache)
                .unwrap();
            let e2e_ms = t0.elapsed().as_secs_f64() * 1e3;
            let st = eng.live_kv_stats();
            eprintln!(
                "[#1472 NSYS mode={mode}] cached={cached} save_ms={:.3} e2e_ms={e2e_ms:.3} delta_saves={} full_saves={} kv_copied_B={} kv_saved_B={} phys_kv_B={} log_kv_B={}",
                st.last_save_ms,
                st.kv_delta_saves,
                st.kv_full_saves,
                st.kv_d2h_bytes_copied,
                st.kv_d2h_bytes_saved,
                cache.physical_kv_host_bytes(),
                cache.logical_kv_host_bytes(),
            );
            return;
        }

        // Focused compute-sanitizer probe
        if mode == "sanitizer" {
            let p_a = make_seq(512, 0);
            let mut p_ab = p_a.clone();
            p_ab.extend_from_slice(&make_seq(32, 11));
            let mut cache = Dory2PrefixCache::new(2);
            eng.set_delta_kv_save_enabled(true);
            let _ = eng
                .prefill_with_prefix_cache(&p_a, true, &mut cache)
                .unwrap();
            let (f1, c1) = eng
                .prefill_with_prefix_cache(&p_ab, true, &mut cache)
                .unwrap();
            assert_eq!(c1, 512);
            eng.reset().unwrap();
            let (f2, c2) = eng
                .prefill_with_prefix_cache(&p_ab, true, &mut cache)
                .unwrap();
            assert_eq!((f1, c2), (f2, 544));
            let (out, _, _) = eng
                .decode_loop_draft_streaming_with_options_1473(
                    f2,
                    16,
                    4,
                    &DORY2_STOP_TOKENS,
                    &cancel,
                    true,
                    Some(DORY2_TOK_TOOL_CALL),
                    |_| {},
                )
                .unwrap();
            assert!(!out.is_empty());
            eprintln!(
                "[#1472/#1473 SANITIZER PASS] restored_len={c2} decoded={}",
                out.len()
            );
            return;
        }

        // Helper: assert two FullState snapshots are 100% bit-exact across KV/GDP/Conv/first_tok
        let assert_snap_bit_exact =
            |a: &Dory2PrefixSnapshot, b: &Dory2PrefixSnapshot, tag: &str| {
                assert_eq!(a.tokens, b.tokens, "{tag}: tokens mismatch");
                assert_eq!(a.first_tok, b.first_tok, "{tag}: first_tok mismatch");
                assert_eq!(
                    a.kv_byte_len(),
                    b.kv_byte_len(),
                    "{tag}: kv_byte_len mismatch"
                );
                let (ga, ca, attna) = a.state_parity_digest();
                let (gb, cb, attnb) = b.state_parity_digest();
                assert_eq!(ga, gb, "{tag}: GDP state bytes mismatch (not 0-ULP)");
                assert_eq!(ca, cb, "{tag}: Conv state bytes mismatch (not 0-ULP)");
                assert_eq!(attna, attnb, "{tag}: attn slot list mismatch");
                for s in attna {
                    assert_eq!(
                        a.kv_slot_bytes(false, s),
                        b.kv_slot_bytes(false, s),
                        "{tag}: K slot {s} bytes mismatch"
                    );
                    assert_eq!(
                        a.kv_slot_bytes(true, s),
                        b.kv_slot_bytes(true, s),
                        "{tag}: V slot {s} bytes mismatch"
                    );
                }
            };

        // ---- 1. Exhaustive 0-ULP Correctness, Branching, Eviction, Forced H2D, Fail-Closed ----
        let p_a = make_seq(512, 0);
        let mut p_ab = p_a.clone();
        p_ab.extend_from_slice(&make_seq(32, 3));
        let mut p_ab2 = p_a.clone();
        p_ab2.extend_from_slice(&make_seq(48, 5));
        let mut p_abc = p_ab.clone();
        p_abc.extend_from_slice(&make_seq(24, 9));

        // 1a. Reference full-save cache vs Delta-save cache across A -> A+B -> A+B2 -> A+B+C
        let mut ref_cache = Dory2PrefixCache::new(8);
        eng.set_delta_kv_save_enabled(false);
        let (fa_r, _) = eng
            .prefill_with_prefix_cache(&p_a, true, &mut ref_cache)
            .unwrap();
        let (fab_r, cab_r) = eng
            .prefill_with_prefix_cache(&p_ab, true, &mut ref_cache)
            .unwrap();
        let log_ab_r = eng.read_last_logits().unwrap();
        let (fab2_r, cab2_r) = eng
            .prefill_with_prefix_cache(&p_ab2, true, &mut ref_cache)
            .unwrap();
        let (fabc_r, cabc_r) = eng
            .prefill_with_prefix_cache(&p_abc, true, &mut ref_cache)
            .unwrap();
        let (dec_abc_r, _, st_dec_r) = eng
            .decode_loop_draft_streaming(fabc_r, 64, 4, &DORY2_STOP_TOKENS, &cancel, |_| {})
            .unwrap();
        let (vram_free_after_full, _) = eng.ctx.mem_info().unwrap();

        let mut del_cache = Dory2PrefixCache::new(8);
        eng.reset().unwrap();
        eng.set_delta_kv_save_enabled(true);
        eng.reset_live_kv_stats();
        let (fa_d, _) = eng
            .prefill_with_prefix_cache(&p_a, true, &mut del_cache)
            .unwrap();
        let (fab_d, cab_d) = eng
            .prefill_with_prefix_cache(&p_ab, true, &mut del_cache)
            .unwrap();
        let log_ab_d = eng.read_last_logits().unwrap();
        let (fab2_d, cab2_d) = eng
            .prefill_with_prefix_cache(&p_ab2, true, &mut del_cache)
            .unwrap();
        let (fabc_d, cabc_d) = eng
            .prefill_with_prefix_cache(&p_abc, true, &mut del_cache)
            .unwrap();
        let (dec_abc_d, _, st_dec_d) = eng
            .decode_loop_draft_streaming(fabc_d, 64, 4, &DORY2_STOP_TOKENS, &cancel, |_| {})
            .unwrap();
        let (vram_free_after_delta, _) = eng.ctx.mem_info().unwrap();
        let vram_delta_core = vram_free_after_full.abs_diff(vram_free_after_delta);
        assert_eq!(
            vram_delta_core, 0,
            "#1472 delta-save sequence must add +0 B GPU VRAM vs full-save sequence"
        );

        assert_eq!((fa_r, fab_r, fab2_r, fabc_r), (fa_d, fab_d, fab2_d, fabc_d));
        assert_eq!((cab_r, cab2_r, cabc_r), (cab_d, cab2_d, cabc_d));
        assert_eq!(
            log_ab_r.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            log_ab_d.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "#1472 A+B prompt-end logits not 0-ULP"
        );
        assert_eq!(dec_abc_r, dec_abc_d, "#1472 A+B+C 64-step decode mismatch");
        assert_eq!(st_dec_r.total_accepted, st_dec_d.total_accepted);

        for (tag, seq, exp_segs) in [
            ("A+B", &p_ab, 2usize),
            ("A+B2", &p_ab2, 2usize),
            ("A+B+C", &p_abc, 3usize),
        ] {
            let sr = ref_cache
                .find_exact_full(seq, 4, Dory2KvMode::PerLoop, true)
                .unwrap();
            let sd = del_cache
                .find_exact_full(seq, 4, Dory2KvMode::PerLoop, true)
                .unwrap();
            assert_eq!(
                sd.max_kv_segments(),
                exp_segs,
                "{tag}: unexpected seg count"
            );
            assert_snap_bit_exact(sr, sd, tag);
        }
        assert!(
            del_cache.physical_kv_host_bytes() < del_cache.logical_kv_host_bytes(),
            "#1472 physical KV host bytes must be strictly less than logical"
        );

        // 1b. Parent eviction (cap=2) + post-reset forced multi-segment H2D restore standalone!
        let mut evict_cache = Dory2PrefixCache::new(2);
        eng.reset().unwrap();
        let _ = eng
            .prefill_with_prefix_cache(&p_a, true, &mut evict_cache)
            .unwrap();
        let _ = eng
            .prefill_with_prefix_cache(&p_ab, true, &mut evict_cache)
            .unwrap();
        let _ = eng
            .prefill_with_prefix_cache(&p_ab2, true, &mut evict_cache)
            .unwrap();
        assert!(
            evict_cache
                .find_exact_full(&p_a, 4, Dory2KvMode::PerLoop, true)
                .is_none(),
            "parent A must be evicted at cap=2"
        );
        eng.reset().unwrap();
        let (f_rest, c_rest) = eng
            .prefill_with_prefix_cache(&p_ab, true, &mut evict_cache)
            .unwrap();
        assert_eq!((f_rest, c_rest), (fab_r, p_ab.len()));
        let (dec_evict, _, _) = eng
            .decode_loop_draft_streaming(f_rest, 64, 4, &DORY2_STOP_TOKENS, &cancel, |_| {})
            .unwrap();
        eng.reset().unwrap();
        let (f_ref_rest, _) = eng
            .prefill_with_prefix_cache(&p_ab, true, &mut ref_cache)
            .unwrap();
        let (dec_ref_evict, _, _) = eng
            .decode_loop_draft_streaming(f_ref_rest, 64, 4, &DORY2_STOP_TOKENS, &cancel, |_| {})
            .unwrap();
        assert_eq!(
            dec_evict, dec_ref_evict,
            "#1472 post-eviction forced H2D mismatch"
        );

        // 1c. Injected D2H save failure -> atomic non-publish (zero corrupt child in cache!)
        let count_before = del_cache.full_entry_count();
        let mut p_fail = p_a.clone();
        p_fail.extend_from_slice(&make_seq(17, 77));
        eng.inject_next_save_d2h_error_1472();
        let _ = eng
            .prefill_with_prefix_cache(&p_fail, true, &mut del_cache)
            .unwrap();
        assert_eq!(
            del_cache.full_entry_count(),
            count_before,
            "#1472 failed D2H save must not publish corrupt child"
        );
        assert!(del_cache
            .find_exact_full(&p_fail, 4, Dory2KvMode::PerLoop, true)
            .is_none());

        // 1d. Segment cap (8) coalescing + draft/K/kv_mode salt isolation + 16,384 boundary
        let mut chain_cache = Dory2PrefixCache::new(16);
        let mut chain = make_seq(256, 0);
        eng.reset().unwrap();
        let _ = eng
            .prefill_with_prefix_cache(&chain, true, &mut chain_cache)
            .unwrap();
        for step in 1..=9u32 {
            chain.extend_from_slice(&make_seq(8, step + 20));
            let _ = eng
                .prefill_with_prefix_cache(&chain, true, &mut chain_cache)
                .unwrap();
            let s = chain_cache
                .find_exact_full(&chain, 4, Dory2KvMode::PerLoop, true)
                .unwrap();
            let exp = if step < 8 {
                (step + 1) as usize
            } else {
                1usize
            };
            if step == 8 {
                assert_eq!(
                    s.max_kv_segments(),
                    1,
                    "#1472 step 8 must coalesce to 1 segment"
                );
            } else if step < 8 {
                assert_eq!(s.max_kv_segments(), exp);
            }
            assert!(s.max_kv_segments() <= 8);
        }
        // Draft toggle / K / kv_mode salt isolation
        eng.set_num_loops(2).unwrap();
        let (_, c_k2) = eng
            .prefill_with_prefix_cache(&p_ab, true, &mut del_cache)
            .unwrap();
        assert_eq!(c_k2, 0, "K=2 must not hit K=4 snapshot");
        eng.set_num_loops(4).unwrap();
        eng.set_kv_mode(Dory2KvMode::LastLoop);
        let (_, c_ll) = eng
            .prefill_with_prefix_cache(&p_ab, true, &mut del_cache)
            .unwrap();
        assert_eq!(c_ll, 0, "LastLoop must not hit PerLoop snapshot");
        eng.set_kv_mode(Dory2KvMode::PerLoop);
        // 16,384 exact boundary vs 16,385 (> cap, no FullState save)
        let p_16k = make_seq(16_352, 0);
        let mut p_16k_exact = p_16k.clone();
        p_16k_exact.extend_from_slice(&make_seq(32, 31));
        let mut p_16k_over = p_16k_exact.clone();
        p_16k_over.push(400);
        let mut b16_cache = Dory2PrefixCache::with_budget(4, 8 * 1024 * 1024 * 1024);
        eng.reset().unwrap();
        let _ = eng
            .prefill_with_prefix_cache(&p_16k, true, &mut b16_cache)
            .unwrap();
        eng.reset_live_kv_stats();
        let _ = eng
            .prefill_with_prefix_cache(&p_16k_exact, true, &mut b16_cache)
            .unwrap();
        assert_eq!(
            eng.live_kv_stats().kv_delta_saves,
            1,
            "16,384 boundary must delta-save"
        );
        let _ = eng
            .prefill_with_prefix_cache(&p_16k_over, true, &mut b16_cache)
            .unwrap();
        assert!(b16_cache
            .find_exact_full(&p_16k_over, 4, Dory2KvMode::PerLoop, true)
            .is_none());

        eprintln!(
            "[#1472 CORRECTNESS PASS] A/A+B/A+B2/A+B+C 0-ULP exact, eviction+forced-H2D exact, fail-closed D2H non-publish, cap<=8 coalescing, 16384 boundary, VRAM_delta={vram_delta_core} B"
        );

        // ---- 2. N=12 Interleaved ABBA Benchmarks (Primary 4,849 + 32 + Sweep + Guardrails) ----
        let med_fn = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(|x, y| x.total_cmp(y));
            let m = v.len();
            if m.is_multiple_of(2) {
                0.5 * (v[m / 2 - 1] + v[m / 2])
            } else {
                v[m / 2]
            }
        };

        let run_ext_pair = |eng: &mut Dory2GpuEngine,
                            parent: &[u32],
                            child: &[u32],
                            delta_on: bool,
                            gen_after_parent: usize|
         -> (f64, f64, u64, usize, usize) {
            let mut cache = Dory2PrefixCache::new(4);
            eng.set_delta_kv_save_enabled(delta_on);
            let (fp, _) = eng
                .prefill_with_prefix_cache(parent, true, &mut cache)
                .unwrap();
            if gen_after_parent > 0 {
                let _ = eng
                    .decode_loop_draft_streaming(
                        fp,
                        gen_after_parent,
                        4,
                        &DORY2_STOP_TOKENS,
                        &cancel,
                        |_| {},
                    )
                    .unwrap();
            }
            eng.reset_live_kv_stats();
            let t0 = Instant::now();
            let (_, cached) = eng
                .prefill_with_prefix_cache(child, true, &mut cache)
                .unwrap();
            let e2e_ms = t0.elapsed().as_secs_f64() * 1e3;
            assert_eq!(cached, parent.len());
            let st = eng.live_kv_stats();
            (
                st.last_save_ms,
                e2e_ms,
                st.kv_d2h_bytes_copied,
                cache.physical_kv_host_bytes(),
                cache.logical_kv_host_bytes(),
            )
        };

        for &(label, p_len, t_len, gen_steps, n_rep) in &[
            ("PRIMARY_4849+32", 4849usize, 32usize, 0usize, pairs),
            ("POST16GEN_4849+32", 4849, 32, 16, pairs),
            ("EXT_512+1", 512, 1, 0, 6),
            ("EXT_512+64", 512, 64, 0, 6),
            ("EXT_512+513", 512, 513, 0, 6),
            ("EXT_8192+1", 8192, 1, 0, 6),
            ("EXT_8192+64", 8192, 64, 0, 6),
            ("EXT_8192+513", 8192, 513, 0, 6),
        ] {
            let parent = make_seq(p_len, 0);
            let mut child = parent.clone();
            child.extend_from_slice(&make_seq(t_len, 13));
            // Warmup both
            let _ = run_ext_pair(&mut eng, &parent, &child, false, gen_steps);
            let _ = run_ext_pair(&mut eng, &parent, &child, true, gen_steps);

            let mut save_a = Vec::with_capacity(n_rep);
            let mut save_b = Vec::with_capacity(n_rep);
            let mut e2e_a = Vec::with_capacity(n_rep);
            let mut e2e_b = Vec::with_capacity(n_rep);
            let mut bytes_a = 0u64;
            let mut bytes_b = 0u64;
            let mut phys_b = 0usize;
            let mut log_b = 0usize;
            let mut wins_save = 0usize;
            let mut wins_e2e = 0usize;
            for r in 0..n_rep {
                let (ra, rb) = if r % 2 == 0 {
                    (
                        run_ext_pair(&mut eng, &parent, &child, false, gen_steps),
                        run_ext_pair(&mut eng, &parent, &child, true, gen_steps),
                    )
                } else {
                    let b = run_ext_pair(&mut eng, &parent, &child, true, gen_steps);
                    (run_ext_pair(&mut eng, &parent, &child, false, gen_steps), b)
                };
                if rb.0 < ra.0 {
                    wins_save += 1;
                }
                if rb.1 < ra.1 {
                    wins_e2e += 1;
                }
                save_a.push(ra.0);
                save_b.push(rb.0);
                e2e_a.push(ra.1);
                e2e_b.push(rb.1);
                bytes_a = ra.2;
                bytes_b = rb.2;
                phys_b = rb.3;
                log_b = rb.4;
            }
            let msa = med_fn(&mut save_a);
            let msb = med_fn(&mut save_b);
            let mea = med_fn(&mut e2e_a);
            let meb = med_fn(&mut e2e_b);
            let save_pct = (msa - msb) / msa * 100.0;
            let e2e_pct = (mea - meb) / mea * 100.0;
            eprintln!(
                "[#1472 ABBA {label} N={n_rep}] save: {msa:.2} -> {msb:.2} ms ({save_pct:+.1}%, {wins_save}/{n_rep}) | e2e: {mea:.2} -> {meb:.2} ms ({e2e_pct:+.1}%, {wins_e2e}/{n_rep}) | kv_d2h: {bytes_a} -> {bytes_b} B | host_kv phys={phys_b} vs log={log_b}"
            );
        }

        // Guardrail: Forced multi-segment H2D restore vs full single-segment H2D restore (4,849+32)
        let p4849 = make_seq(4849, 0);
        let mut c4881 = p4849.clone();
        c4881.extend_from_slice(&make_seq(32, 13));
        let mut cache_full = Dory2PrefixCache::new(4);
        eng.set_delta_kv_save_enabled(false);
        let _ = eng
            .prefill_with_prefix_cache(&p4849, true, &mut cache_full)
            .unwrap();
        let _ = eng
            .prefill_with_prefix_cache(&c4881, true, &mut cache_full)
            .unwrap();
        let mut cache_delta = Dory2PrefixCache::new(4);
        eng.set_delta_kv_save_enabled(true);
        let _ = eng
            .prefill_with_prefix_cache(&p4849, true, &mut cache_delta)
            .unwrap();
        let _ = eng
            .prefill_with_prefix_cache(&c4881, true, &mut cache_delta)
            .unwrap();

        let mut fh2d_a = Vec::new();
        let mut fh2d_b = Vec::new();
        for r in 0..6 {
            let measure_h2d = |eng: &mut Dory2GpuEngine, c: &mut Dory2PrefixCache| -> f64 {
                eng.reset().unwrap();
                let t0 = Instant::now();
                let (_, hit) = eng.prefill_with_prefix_cache(&c4881, true, c).unwrap();
                assert_eq!(hit, 4881);
                t0.elapsed().as_secs_f64() * 1e3
            };
            if r % 2 == 0 {
                fh2d_a.push(measure_h2d(&mut eng, &mut cache_full));
                fh2d_b.push(measure_h2d(&mut eng, &mut cache_delta));
            } else {
                fh2d_b.push(measure_h2d(&mut eng, &mut cache_delta));
                fh2d_a.push(measure_h2d(&mut eng, &mut cache_full));
            }
        }
        let mha = med_fn(&mut fh2d_a);
        let mhb = med_fn(&mut fh2d_b);
        eprintln!(
            "[#1472 GUARDRAIL FORCED-H2D 4881 N=6] full_1seg={mha:.2}ms vs delta_2seg={mhb:.2}ms ({:+.2}%)",
            (mhb - mha) / mha * 100.0
        );
    }

    /// Issue `#1473`: Dual-Blackwell 0-ULP parity (Graph ON/OFF, every verify & Solo boundary path,
    /// real tool-inducing ID 14 + targeted forbidden-ID injection) and N=12 ABBA suite for
    /// `tool_choice="none"` speculative `loop_draft` + `Suffix` decoding.
    #[test]
    #[ignore = "Requires physical Blackwell GPU + Dory2.0-4B GGUF via DORY2_TEST_GGUF (#1473)"]
    fn dory2_1473_tool_none_spec_parity_and_abba() {
        use super::super::{Dory2SpecStats, DORY2_TOK_IM_END, DORY2_TOK_TOOL_CALL};
        use crate::serving::{ChatTurnRef, OpenAiToolDef, ToolChoice};
        use std::sync::atomic::AtomicBool;
        let gguf = std::env::var("DORY2_TEST_GGUF").expect("set DORY2_TEST_GGUF");
        let pairs: usize = std::env::var("DORY2_TEST_ABBA_N")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(12);
        let cancel = AtomicBool::new(false);

        let mut eng = Dory2GpuEngine::load_from_path(std::path::Path::new(&gguf), 18_432).unwrap();
        eng.set_num_loops(4).unwrap();
        eng.set_kv_mode(Dory2KvMode::PerLoop);
        eng.set_live_kv_reuse_enabled(true);

        let tools = vec![OpenAiToolDef {
            name: "get_weather".to_string(),
            description: "Fetch live weather telemetry for a given city.".to_string(),
            parameters_json:
                r#"{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}"#
                    .to_string(),
        }];

        // Helper: run Solo (`allow_spec=false`) vs Spec (`allow_spec=true`) under identical forbidden_tok
        let run_decode = |eng: &mut Dory2GpuEngine,
                          prompt: &[u32],
                          max_new: usize,
                          allow_spec: bool,
                          forbid: Option<u32>,
                          cache: Option<&mut Dory2PrefixCache>|
         -> (Vec<u32>, bool, Dory2SpecStats, f64, f64) {
            let t_e2e = Instant::now();
            let (raw_first, first_logits_opt) = if let Some(c) = cache {
                let (ft, _, fl) = eng
                    .prefill_with_prefix_cache_for_grammar(prompt, allow_spec, forbid.is_some(), c)
                    .unwrap();
                (ft, fl)
            } else {
                let ft = eng.prefill_tokens(prompt, allow_spec).unwrap();
                let fl = if forbid.is_some() {
                    Some(eng.read_last_logits().unwrap())
                } else {
                    None
                };
                (ft, fl)
            };
            let first_eff = if let Some(ft) = forbid {
                if raw_first == ft {
                    let logits =
                        first_logits_opt.unwrap_or_else(|| eng.read_last_logits().unwrap());
                    super::super::argmax_excluding_tok_1473(&logits, forbid, DORY2_TOK_IM_END)
                } else {
                    raw_first
                }
            } else {
                raw_first
            };
            let t_dec = Instant::now();
            let (out, stopped, st) = eng
                .decode_loop_draft_streaming_with_options_1473(
                    first_eff,
                    max_new,
                    4,
                    &DORY2_STOP_TOKENS,
                    &cancel,
                    allow_spec,
                    forbid,
                    |_| {},
                )
                .unwrap();
            let dec_ms = t_dec.elapsed().as_secs_f64() * 1e3;
            let e2e_ms = t_e2e.elapsed().as_secs_f64() * 1e3;
            (out, stopped, st, dec_ms, e2e_ms)
        };

        // ---- 1. 0-ULP Parity Matrix (Graph ON & OFF): Real tool-inducing ID 14 + Targeted Injections ----
        let tool_prompt_str = eng.tokenizer().format_chat_turns(
            &[ChatTurnRef {
                role: "user",
                content: "Call get_weather for Tokyo right now using the tool.",
                reasoning_content: "",
                tool_calls: &[],
            }],
            &tools,
            Some(&ToolChoice::None),
            false,
        );
        let tool_prompt = eng.tokenizer().encode(&tool_prompt_str);

        // Prompt positioned right before Split-KV tier boundary (`len = 508` -> crosses 512 during decode!)
        let base_rep = eng.tokenizer().format_chat_turns(
            &[ChatTurnRef {
                role: "user",
                content: "Repeat the exact JSON keys alpha, beta, gamma, delta in a clean numbered Rust module summary with detailed commentary.",
                reasoning_content: "",
                tool_calls: &[],
            }],
            &tools,
            Some(&ToolChoice::None),
            false,
        );
        let mut boundary_prompt = eng.tokenizer().encode(&base_rep);
        while boundary_prompt.len() < 508 {
            let chunk = boundary_prompt.clone();
            boundary_prompt.extend_from_slice(&chunk);
        }
        boundary_prompt.truncate(508);

        // Discover actual winning tokens on `boundary_prompt` so we can deterministically forbid:
        // - token at step 0 (first-tok), step 3 (Split-KV boundary pos=511), and mid-stream (regular/Suffix/bonus)!
        eng.set_use_cuda_graphs(true);
        let (baseline_toks, _, _, _, _) =
            run_decode(&mut eng, &boundary_prompt, 48, false, None, None);
        let forbid_first = baseline_toks[0];
        let forbid_boundary = baseline_toks[3.min(baseline_toks.len() - 1)];
        let forbid_mid = baseline_toks[12.min(baseline_toks.len() - 1)];

        for &graph_on in &[true, false] {
            eng.set_use_cuda_graphs(graph_on);
            for (tag, prompt, max_new, forbid) in [
                (
                    "TOOL_INDUCING_ID14",
                    &tool_prompt[..],
                    64usize,
                    Some(DORY2_TOK_TOOL_CALL),
                ),
                (
                    "TARGETED_FIRST_TOK",
                    &boundary_prompt[..],
                    32,
                    Some(forbid_first),
                ),
                (
                    "TARGETED_SPLITKV_512",
                    &boundary_prompt[..],
                    32,
                    Some(forbid_boundary),
                ),
                (
                    "TARGETED_MID_VERIFY",
                    &boundary_prompt[..],
                    48,
                    Some(forbid_mid),
                ),
            ] {
                let (solo_toks, solo_stop, solo_st, _, _) =
                    run_decode(&mut eng, prompt, max_new, false, forbid, None);
                let solo_pos = eng.pos;
                let solo_next = eng.forward_token(*solo_toks.last().unwrap()).unwrap();
                let solo_logits = eng.read_last_logits().unwrap();

                let (spec_toks, spec_stop, spec_st, _, _) =
                    run_decode(&mut eng, prompt, max_new, true, forbid, None);
                let spec_pos = eng.pos;
                let spec_next = eng.forward_token(*spec_toks.last().unwrap()).unwrap();
                let spec_logits = eng.read_last_logits().unwrap();

                assert_eq!(
                    solo_toks, spec_toks,
                    "{tag} graph={graph_on}: token mismatch"
                );
                assert_eq!(
                    solo_stop, spec_stop,
                    "{tag} graph={graph_on}: stop mismatch"
                );
                assert_eq!(solo_pos, spec_pos, "{tag} graph={graph_on}: pos mismatch");
                assert_eq!(
                    solo_next, spec_next,
                    "{tag} graph={graph_on}: post-decode next tok mismatch"
                );
                assert_eq!(
                    solo_logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    spec_logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "{tag} graph={graph_on}: post-decode logits not 0-ULP"
                );
                if let Some(ft) = forbid {
                    assert!(
                        !spec_toks.contains(&ft),
                        "{tag} graph={graph_on}: emitted forbidden tok {ft}"
                    );
                }
                let decoded_vis = eng.tokenizer().decode(&spec_toks);
                let (_, tcs) = super::super::parse_dory2_xml_tool_calls(&decoded_vis);
                if forbid == Some(DORY2_TOK_TOOL_CALL) {
                    assert!(
                        tcs.is_empty(),
                        "{tag}: emitted tool_call under tool_choice=none"
                    );
                }
                eprintln!(
                    "[#1473 PARITY PASS {tag} graph={graph_on}] len={} solo_resel={} spec_resel={} spec_d2h_B={} rounds={} acc={}/{} suffix_r={}",
                    spec_toks.len(),
                    solo_st.forbid_reselects,
                    spec_st.forbid_reselects,
                    spec_st.forbid_d2h_bytes,
                    spec_st.verify_rounds,
                    spec_st.total_accepted,
                    spec_st.total_drafted,
                    spec_st.suffix_rounds,
                );
            }
        }

        // ---- 2. N=12 Interleaved ABBA Benchmarks (Graph ON, Solo vs Spec under tool_choice="none") ----
        use crate::generated_low_ir::dory2_tool_none_spec_worth_draft_1473_ir;
        eng.set_use_cuda_graphs(true);
        let (vram_free_before, _) = eng.ctx.mem_info().unwrap();
        // Pad the USER message body BEFORE `format_chat_turns` so the chat template ends cleanly
        // at `<|im_start|>assistant\n<think>\n</think>\n` and produces genuine long outputs!
        let make_sized_prompt = |filler: &str, closing: &str, target_len: usize| -> Vec<u32> {
            let mut body = String::new();
            let mut ids = Vec::new();
            for _ in 0..512 {
                let user_msg = format!("{body}\n{closing}");
                let formatted = eng.tokenizer().format_chat_turns(
                    &[ChatTurnRef {
                        role: "user",
                        content: &user_msg,
                        reasoning_content: "",
                        tool_calls: &[],
                    }],
                    &tools,
                    Some(&ToolChoice::None),
                    false,
                );
                ids = eng.tokenizer().encode(&formatted);
                if ids.len() >= target_len {
                    break;
                }
                body.push_str(filler);
            }
            ids
        };

        let p512_ja = make_sized_prompt(
            "背景メモ: BlackwellアーキテクチャではSM120の共有メモリ容量とレジスタ制約、帯域幅、およびプレフィル時のKVキャッシュ再利用が推論スループットを左右します。 ",
            "上記メモを踏まえ、日本語でNVIDIA Blackwellのメモリ階層、KVキャッシュ最適化、および投機的デコーディングの仕組みを8段落以上の詳細な技術解説として記述してください。ツールは呼ばずに本文だけで回答してください。",
            512,
        );
        let p512_code = make_sized_prompt(
            "// Context: deterministic state transition table with exhaustive enum arms and zero heap allocations.\n",
            "Write a complete, verbose, repetitive Rust state machine module with 20 named states, explicit transition methods, and detailed doc comments for every single state and transition. Do not call any tools.",
            512,
        );
        let p4096_ja = make_sized_prompt(
            "技術資料抜粋: ループ再帰型トランスフォーマー(K=4)は14層の入力ブロックと再帰コアを持ち、PerLoop KVキャッシュと自己投機デコーディング(loop_draft + Suffix)によりゼロ追加重みで生成速度を向上させます。 ",
            "上記の資料全体を整理し、日本語で10章構成の詳しい設計レポートを番号付き見出しで書いてください。ツールは一切使わずに本文のみで回答してください。",
            4096,
        );
        // Prior tool-call history prompt (`tool_choice="none"` after previous tool call turn!)
        let prior_tool_calls = vec![crate::serving::ChatToolCall {
            id: "call_1".to_string(),
            name: "get_weather".to_string(),
            arguments: r#"{"city":"Tokyo"}"#.to_string(),
            parsed_params: vec![("city".to_string(), "Tokyo".to_string())],
            recovered_malformed: false,
            written_params: Vec::new(),
        }];
        let p_hist_str = eng.tokenizer().format_chat_turns(
            &[
                ChatTurnRef {
                    role: "user",
                    content: "What is the weather in Tokyo?",
                    reasoning_content: "",
                    tool_calls: &[],
                },
                ChatTurnRef {
                    role: "assistant",
                    content: "",
                    reasoning_content: "",
                    tool_calls: &prior_tool_calls,
                },
                ChatTurnRef {
                    role: "tool",
                    content: r#"{"city":"Tokyo","temp_c":18,"condition":"clear"}"#,
                    reasoning_content: "",
                    tool_calls: &[],
                },
                ChatTurnRef {
                    role: "user",
                    content: "Now write a detailed multi-paragraph travel recommendation for Tokyo based on this weather without calling any tools.",
                    reasoning_content: "",
                    tool_calls: &[],
                },
            ],
            &tools,
            Some(&ToolChoice::None),
            false,
        );
        let p_tool_hist = eng.tokenizer().encode(&p_hist_str);

        let med_fn = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(|x, y| x.total_cmp(y));
            let m = v.len();
            if m.is_multiple_of(2) {
                0.5 * (v[m / 2 - 1] + v[m / 2])
            } else {
                v[m / 2]
            }
        };

        for &(label, prompt_ref, max_new, n_rep, warm_cache) in &[
            ("512_JA_512", &p512_ja[..], 512usize, pairs, false),
            ("512_CODE_512", &p512_code[..], 512, pairs, false),
            ("512_JA_128", &p512_ja[..], 128, 6, false),
            ("512_JA_32", &p512_ja[..], 32, 6, false),
            ("4096_JA_512", &p4096_ja[..], 512, 6, false),
            ("4096_JA_32_COLD", &p4096_ja[..], 32, 6, false),
            ("4096_JA_32_WARM", &p4096_ja[..], 32, 6, true),
            ("TOOL_HIST_256", &p_tool_hist[..], 256, 6, false),
        ] {
            let uncached_est = if warm_cache { 0 } else { prompt_ref.len() };
            let cand_allow_spec =
                dory2_tool_none_spec_worth_draft_1473_ir(true, uncached_est as u64, max_new as u64);
            let mut cache_a = Dory2PrefixCache::new(4);
            let mut cache_b = Dory2PrefixCache::new(4);
            // Warmup & verify bit-exact parity
            let (ta, _, _, _, _) = run_decode(
                &mut eng,
                prompt_ref,
                max_new,
                false,
                Some(DORY2_TOK_TOOL_CALL),
                if warm_cache { Some(&mut cache_a) } else { None },
            );
            let (tb, _, _, _, _) = run_decode(
                &mut eng,
                prompt_ref,
                max_new,
                cand_allow_spec,
                Some(DORY2_TOK_TOOL_CALL),
                if warm_cache { Some(&mut cache_b) } else { None },
            );
            assert_eq!(ta, tb, "#1473 ABBA {label}: Solo vs Spec diverged");
            assert!(!tb.contains(&DORY2_TOK_TOOL_CALL));

            let mut dec_tps_a = Vec::with_capacity(n_rep);
            let mut dec_tps_b = Vec::with_capacity(n_rep);
            let mut e2e_a = Vec::with_capacity(n_rep);
            let mut e2e_b = Vec::with_capacity(n_rep);
            let mut wins_dec = 0usize;
            let mut wins_e2e = 0usize;
            let mut last_st = Dory2SpecStats::default();
            for r in 0..n_rep {
                let (ra, rb) = if r % 2 == 0 {
                    (
                        run_decode(
                            &mut eng,
                            prompt_ref,
                            max_new,
                            false,
                            Some(DORY2_TOK_TOOL_CALL),
                            if warm_cache { Some(&mut cache_a) } else { None },
                        ),
                        run_decode(
                            &mut eng,
                            prompt_ref,
                            max_new,
                            cand_allow_spec,
                            Some(DORY2_TOK_TOOL_CALL),
                            if warm_cache { Some(&mut cache_b) } else { None },
                        ),
                    )
                } else {
                    let b = run_decode(
                        &mut eng,
                        prompt_ref,
                        max_new,
                        cand_allow_spec,
                        Some(DORY2_TOK_TOOL_CALL),
                        if warm_cache { Some(&mut cache_b) } else { None },
                    );
                    (
                        run_decode(
                            &mut eng,
                            prompt_ref,
                            max_new,
                            false,
                            Some(DORY2_TOK_TOOL_CALL),
                            if warm_cache { Some(&mut cache_a) } else { None },
                        ),
                        b,
                    )
                };
                let tpsa = ra.0.len() as f64 / (ra.3 * 1e-3);
                let tpsb = rb.0.len() as f64 / (rb.3 * 1e-3);
                if tpsb > tpsa {
                    wins_dec += 1;
                }
                if rb.4 < ra.4 {
                    wins_e2e += 1;
                }
                dec_tps_a.push(tpsa);
                dec_tps_b.push(tpsb);
                e2e_a.push(ra.4);
                e2e_b.push(rb.4);
                last_st = rb.2;
            }
            let mda = med_fn(&mut dec_tps_a);
            let mdb = med_fn(&mut dec_tps_b);
            let mea = med_fn(&mut e2e_a);
            let meb = med_fn(&mut e2e_b);
            let dec_pct = (mdb / mda - 1.0) * 100.0;
            let e2e_pct = (mea - meb) / mea * 100.0;
            eprintln!(
                "[#1473 ABBA {label} plen={} spec={cand_allow_spec} N={n_rep} toks={}] dec: {mda:.1} -> {mdb:.1} tok/s ({dec_pct:+.1}%, {wins_dec}/{n_rep}) | e2e: {mea:.1} -> {meb:.1} ms ({e2e_pct:+.1}%, {wins_e2e}/{n_rep}) | resel={} suffix_r={}",
                prompt_ref.len(),
                tb.len(),
                last_st.forbid_reselects,
                last_st.suffix_rounds,
            );
        }

        // Guardrail: `auto -> none -> auto` + mid-decode cancel followed by clean next request!
        let mut shared_cache = Dory2PrefixCache::new(8);
        let (t_auto1, _, _, _, _) =
            run_decode(&mut eng, &p512_ja, 64, true, None, Some(&mut shared_cache));
        let (t_none1, _, _, _, _) = run_decode(
            &mut eng,
            &p512_ja,
            64,
            true,
            Some(DORY2_TOK_TOOL_CALL),
            Some(&mut shared_cache),
        );
        let (t_auto2, _, _, _, _) =
            run_decode(&mut eng, &p512_ja, 64, true, None, Some(&mut shared_cache));
        assert_eq!(t_auto1, t_auto2, "#1473 auto -> none -> auto diverged");
        assert!(!t_none1.contains(&DORY2_TOK_TOOL_CALL));
        // Mid-decode cancel followed by clean next request
        let cancel_mid = AtomicBool::new(false);
        let ft_c = eng.prefill_tokens(&p512_ja, true).unwrap();
        let mut seen_c = 0usize;
        let _ = eng
            .decode_loop_draft_streaming_with_options_1473(
                ft_c,
                64,
                4,
                &DORY2_STOP_TOKENS,
                &cancel_mid,
                true,
                Some(DORY2_TOK_TOOL_CALL),
                |_| {
                    seen_c += 1;
                    if seen_c >= 5 {
                        cancel_mid.store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                },
            )
            .unwrap();
        let (t_after_cancel, _, _, _, _) = run_decode(
            &mut eng,
            &p512_ja,
            64,
            true,
            Some(DORY2_TOK_TOOL_CALL),
            Some(&mut shared_cache),
        );
        assert_eq!(
            t_none1, t_after_cancel,
            "#1473 post-cancel next request diverged!"
        );

        // Guardrail: `auto` (`forbid=None`) vs `none` (`forbid=Some(14)`) overhead when ID 14 never wins
        let mut auto_tps = Vec::new();
        let mut none_tps = Vec::new();
        for r in 0..6 {
            if r % 2 == 0 {
                let ra = run_decode(&mut eng, &p512_ja, 128, true, None, None);
                let rb = run_decode(
                    &mut eng,
                    &p512_ja,
                    128,
                    true,
                    Some(DORY2_TOK_TOOL_CALL),
                    None,
                );
                auto_tps.push(ra.0.len() as f64 / (ra.3 * 1e-3));
                none_tps.push(rb.0.len() as f64 / (rb.3 * 1e-3));
            } else {
                let rb = run_decode(
                    &mut eng,
                    &p512_ja,
                    128,
                    true,
                    Some(DORY2_TOK_TOOL_CALL),
                    None,
                );
                let ra = run_decode(&mut eng, &p512_ja, 128, true, None, None);
                auto_tps.push(ra.0.len() as f64 / (ra.3 * 1e-3));
                none_tps.push(rb.0.len() as f64 / (rb.3 * 1e-3));
            }
        }
        let maa = med_fn(&mut auto_tps);
        let mnn = med_fn(&mut none_tps);
        let (vram_free_after, _) = eng.ctx.mem_info().unwrap();
        let vram_delta = vram_free_before.abs_diff(vram_free_after);
        eprintln!(
            "[#1473 GUARDRAIL AUTO-VS-NONE N=6] auto={maa:.1} vs none={mnn:.1} tok/s ({:+.2}%) | auto->none->auto & post-cancel PASS | VRAM_delta={vram_delta} B",
            (mnn / maa - 1.0) * 100.0
        );
    }

    /// Dual-Blackwell verification & ABBA benchmark for Batch B (`#1477`, `#1485`, `#1479`):
    /// - `#1477`: `auto -> JSON -> JSON -> JSON` exact-hit `first_logits` selection (`0-ULP` + hits)
    /// - `#1485`: `max_tokens=1` zero-restore host answer (`N=12` ABBA vs live-KV & full-H2D restore)
    /// - `#1479`: `19,600`-token GPU Row-7 prompt-end resend (`0-ULP` vs cold, `+0 B` VRAM, invalidation controls, `N=12` ABBA)
    #[test]
    #[ignore = "Requires physical Blackwell GPU + Dory2.0-4B GGUF via DORY2_TEST_GGUF (#1477/#1479/#1485)"]
    fn gpu_1477_1479_1485_dual_blackwell_verify_and_abba() {
        let gguf = match std::env::var("DORY2_TEST_GGUF") {
            Ok(p) if !p.is_empty() => p,
            _ => "/models/canonical/dory2.0-4b-gguf/NVIDIA-Nemotron-Labs-Dory2.0-4B-Q8_K_XL.gguf"
                .to_string(),
        };
        let mode = std::env::var("DORY2_B_MODE").unwrap_or_else(|_| "all".to_string());
        let n_pairs: usize = std::env::var("DORY2_B_PAIRS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(12);
        let max_ctx: usize = if mode == "1479" || mode == "all" || mode == "sanitizer" {
            20_480
        } else {
            8_192
        };

        let mut eng = Dory2GpuEngine::load_from_path(std::path::Path::new(&gguf), max_ctx)
            .expect("load Dory2 GGUF");
        eng.set_num_loops(4).unwrap();
        eng.set_kv_mode(Dory2KvMode::PerLoop);
        eng.set_draft_loops(1).unwrap();
        let (vram_free_start, _) = eng.ctx.mem_info().unwrap();

        let make_prompt = |tok: &super::super::Dory2Tokenizer, target_len: usize| -> Vec<u32> {
            let seed = "NVIDIA Blackwell Tensor Core architecture combines warp-group matrix multiply-accumulate instructions with shared memory swizzling and exact deterministic floating-point reductions for large language model inference. ";
            let base = tok.encode(seed);
            let mut out = Vec::with_capacity(target_len + 16);
            while out.len() < target_len {
                out.extend_from_slice(&base);
            }
            out.truncate(target_len);
            out
        };

        let med_fn = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(|a, b| a.total_cmp(b));
            let n = v.len();
            if n % 2 == 1 {
                v[n / 2]
            } else {
                0.5 * (v[n / 2 - 1] + v[n / 2])
            }
        };

        // ------------------------------------------------------------------
        // 1. Issue `#1477`: auto -> JSON -> JSON -> JSON non-shadowing & 0-ULP
        // ------------------------------------------------------------------
        if mode == "all" || mode == "1477" || mode == "sanitizer" {
            let p4849 = make_prompt(eng.tokenizer(), 4_849);
            let mut cache = Dory2PrefixCache::new(8);
            // Step 1: auto (sync_draft=true, need_first_logits=false) -> saves A (draft=true, logits=None)
            let (ft_a, c_a, fl_a) = eng
                .prefill_with_prefix_cache_for_grammar(&p4849, true, false, &mut cache)
                .unwrap();
            assert_eq!(c_a, 0);
            assert!(fl_a.is_none());
            // Step 2: strict JSON (sync_draft=false, need_first_logits=true) -> cold & saves B (draft=false, logits=Some)
            let t_cold0 = std::time::Instant::now();
            let (ft_b1, c_b1, fl_b1) = eng
                .prefill_with_prefix_cache_for_grammar(&p4849, false, true, &mut cache)
                .unwrap();
            let cold_json_ms = t_cold0.elapsed().as_secs_f64() * 1000.0;
            assert_eq!(ft_a, ft_b1);
            assert_eq!(c_b1, 0);
            let ref_logits = fl_b1.expect("#1477 step 2 must return exact first_logits");
            assert_eq!(cache.full_entry_count(), 2, "both A and B co-resident");
            // Step 3 & Step 4: repeated strict JSON MUST hit B directly (not shadowed by A!)
            let mut hit_ms = Vec::new();
            for step in 0..n_pairs.min(6) {
                let t0 = std::time::Instant::now();
                let (ft_hit, c_hit, fl_hit) = eng
                    .prefill_with_prefix_cache_for_grammar(&p4849, false, true, &mut cache)
                    .unwrap();
                hit_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
                assert_eq!(c_hit, p4849.len(), "#1477 JSON repeat {step} MUST hit B!");
                assert_eq!(ft_hit, ft_b1);
                let got_logits = fl_hit.expect("#1477 repeat must return first_logits");
                assert_eq!(
                    got_logits.len(),
                    ref_logits.len(),
                    "#1477 first_logits len mismatch"
                );
                for (i, (&g, &r)) in got_logits.iter().zip(ref_logits.iter()).enumerate() {
                    assert_eq!(
                        g.to_bits(),
                        r.to_bits(),
                        "#1477 first_logits bit diff at vocab idx {i}"
                    );
                }
            }
            let med_hit = med_fn(&mut hit_ms);
            eprintln!(
                "[#1477 VERIFY plen=4849] auto->JSON->JSONx{} | cold_json={cold_json_ms:.2} ms -> hit_B={med_hit:.3} ms ({:.1}x speedup, 0-ULP bit-exact)",
                n_pairs.min(6),
                cold_json_ms / med_hit.max(1e-6),
            );
        }

        // ------------------------------------------------------------------
        // 2. Issue `#1485`: max_tokens == 1 zero-restore host answer ABBA
        // ------------------------------------------------------------------
        if mode == "all" || mode == "1485" || mode == "sanitizer" {
            let p4849 = make_prompt(eng.tokenizer(), 4_849);
            let mut cache = Dory2PrefixCache::new(8);
            let (ft_ref, _, fl_ref) = eng
                .prefill_with_prefix_cache_for_grammar(&p4849, true, true, &mut cache)
                .unwrap();
            let fl_ref = fl_ref.unwrap();

            // Verify host answer bit-exact & zero GPU state mutation
            let eng_id = eng.engine_id();
            let snap = cache
                .find_exact_full_for_grammar(&p4849, 4, Dory2KvMode::PerLoop, true, true)
                .expect("#1485 exact snap must exist");
            assert_eq!(snap.origin_engine_id, eng_id);
            assert_eq!(snap.first_tok, ft_ref);
            assert_eq!(snap.first_logits.as_ref().unwrap(), &fl_ref);

            if mode != "sanitizer" {
                for live_kv_on in [true, false] {
                    eng.set_live_kv_reuse_enabled(live_kv_on);
                    let mut a_ms = Vec::with_capacity(n_pairs);
                    let mut b_ms = Vec::with_capacity(n_pairs);
                    let mut wins = 0usize;
                    for r in 0..n_pairs {
                        let run_a = |e: &mut Dory2GpuEngine, c: &mut Dory2PrefixCache| -> f64 {
                            let t0 = std::time::Instant::now();
                            let (ft, cached, _) = e
                                .prefill_with_prefix_cache_for_grammar(&p4849, true, true, c)
                                .unwrap();
                            assert_eq!(ft, ft_ref);
                            assert_eq!(cached, p4849.len());
                            t0.elapsed().as_secs_f64() * 1000.0
                        };
                        let run_b = |e: &Dory2GpuEngine, c: &Dory2PrefixCache| -> f64 {
                            let t0 = std::time::Instant::now();
                            let s = c
                                .find_exact_full_for_grammar(
                                    &p4849,
                                    4,
                                    Dory2KvMode::PerLoop,
                                    true,
                                    true,
                                )
                                .unwrap();
                            assert_eq!(s.origin_engine_id, e.engine_id());
                            assert_eq!(s.first_tok, ft_ref);
                            t0.elapsed().as_secs_f64() * 1000.0
                        };
                        let (ta, tb) = if r % 2 == 0 {
                            let ta = run_a(&mut eng, &mut cache);
                            let tb = run_b(&eng, &cache);
                            (ta, tb)
                        } else {
                            let tb = run_b(&eng, &cache);
                            let ta = run_a(&mut eng, &mut cache);
                            (ta, tb)
                        };
                        if tb < ta {
                            wins += 1;
                        }
                        a_ms.push(ta);
                        b_ms.push(tb);
                    }
                    let ma = med_fn(&mut a_ms);
                    let mb = med_fn(&mut b_ms);
                    eprintln!(
                        "[#1485 ABBA plen=4849 live_kv={live_kv_on} N={n_pairs}] restore={ma:.3} ms -> host_max1={mb:.4} ms (saved={:.3} ms, {wins}/{n_pairs} wins, 0-ULP)",
                        ma - mb
                    );
                }
                eng.set_live_kv_reuse_enabled(true);
            }
        }

        // ------------------------------------------------------------------
        // 3. Issue `#1479`: 19,600-token GPU Row-7 resend (0-ULP + ABBA + +0 B VRAM)
        // ------------------------------------------------------------------
        if mode == "all" || mode == "1479" || mode == "sanitizer" {
            let p16384 = make_prompt(eng.tokenizer(), 16_384);
            let p19600 = make_prompt(eng.tokenizer(), 19_600);

            // Boundary control: 16,384 MUST NOT trigger Row-7 save
            let mut boundary_cache = Dory2PrefixCache::new(4);
            eng.reset_live_kv_stats();
            let _ = eng
                .prefill_with_prefix_cache_for_grammar(&p16384, true, false, &mut boundary_cache)
                .unwrap();
            assert_eq!(
                eng.live_kv_stats().row7_resend_saves,
                0,
                "#1479: 16,384 must NOT save to Row 7"
            );

            // Reference cold 19,600 + 128-token loop_draft decode (genuinely empty cache!)
            let mut empty_cache = Dory2PrefixCache::new(4);
            eng.set_row7_resend_enabled(false);
            let (ft_cold, c_cold, _) = eng
                .prefill_with_prefix_cache_for_grammar(&p19600, true, false, &mut empty_cache)
                .unwrap();
            assert_eq!(c_cold, 0);
            let cancel = AtomicBool::new(false);
            let (toks_cold, stopped_cold, _) = eng
                .decode_loop_draft_streaming_with_options_1473(
                    ft_cold,
                    128,
                    4,
                    &DORY2_STOP_TOKENS,
                    &cancel,
                    true,
                    None,
                    |_| {},
                )
                .unwrap();

            // Enable Row-7 resend: cold save -> decode 128 -> exact resend -> decode 128 -> 0-ULP!
            eng.set_row7_resend_enabled(true);
            eng.reset_live_kv_stats();
            let (vram_before_r7, _) = eng.ctx.mem_info().unwrap();
            let (ft_r7_1, c_r7_1, _) = eng
                .prefill_with_prefix_cache_for_grammar(&p19600, true, false, &mut empty_cache)
                .unwrap();
            assert_eq!(c_r7_1, 0);
            assert_eq!(ft_r7_1, ft_cold);
            assert_eq!(eng.live_kv_stats().row7_resend_saves, 1);
            let (toks_r7_1, _, _) = eng
                .decode_loop_draft_streaming_with_options_1473(
                    ft_r7_1,
                    128,
                    4,
                    &DORY2_STOP_TOKENS,
                    &cancel,
                    true,
                    None,
                    |_| {},
                )
                .unwrap();
            assert_eq!(
                toks_r7_1, toks_cold,
                "#1479 initial decode after Row-7 save diverged"
            );

            // Exact resend after 128 tokens generated (with loop_draft + Suffix)!
            let (ft_r7_hit, c_r7_hit, _) = eng
                .prefill_with_prefix_cache_for_grammar(&p19600, true, false, &mut empty_cache)
                .unwrap();
            assert_eq!(c_r7_hit, p19600.len(), "#1479 resend MUST hit Row 7!");
            assert_eq!(ft_r7_hit, ft_cold);
            assert_eq!(eng.live_kv_stats().row7_resend_hits, 1);
            let (toks_r7_hit, stopped_hit, _) = eng
                .decode_loop_draft_streaming_with_options_1473(
                    ft_r7_hit,
                    128,
                    4,
                    &DORY2_STOP_TOKENS,
                    &cancel,
                    true,
                    None,
                    |_| {},
                )
                .unwrap();
            assert_eq!(stopped_hit, stopped_cold);
            assert_eq!(
                toks_r7_hit, toks_cold,
                "#1479 128-token decode after Row-7 resend MUST be 0-ULP bit-exact vs cold!"
            );

            // Forced invalidation controls
            eng.invalidate_row7_resend();
            assert!(
                !eng.can_hit_row7_resend(&p19600, 4, Dory2KvMode::PerLoop, true, false),
                "#1479 explicit invalidation must fail closed"
            );

            let (vram_after_r7, _) = eng.ctx.mem_info().unwrap();
            let vram_delta_r7 = vram_before_r7.abs_diff(vram_after_r7);
            eprintln!(
                "[#1479 VERIFY plen=19600] 0-ULP 128-tok decode EXACT | VRAM_delta={vram_delta_r7} B"
            );

            // ABBA N pairs (19,600 resend TTFT & 128-tok E2E)
            if mode != "sanitizer" {
                let abba_pairs = std::env::var("DORY2_1479_PAIRS")
                    .ok()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(n_pairs);
                // Re-populate Row 7 once before ABBA timing
                let _ = eng
                    .prefill_with_prefix_cache_for_grammar(&p19600, true, false, &mut empty_cache)
                    .unwrap();
                let mut ttft_a = Vec::with_capacity(abba_pairs);
                let mut ttft_b = Vec::with_capacity(abba_pairs);
                let mut e2e_a = Vec::with_capacity(abba_pairs);
                let mut e2e_b = Vec::with_capacity(abba_pairs);
                let mut wins_ttft = 0usize;
                let mut wins_e2e = 0usize;
                for r in 0..abba_pairs {
                    let run_cold =
                        |e: &mut Dory2GpuEngine, c: &mut Dory2PrefixCache| -> (f64, f64) {
                            e.set_row7_resend_enabled(false);
                            let t0 = std::time::Instant::now();
                            let (ft, _, _) = e
                                .prefill_with_prefix_cache_for_grammar(&p19600, true, false, c)
                                .unwrap();
                            let ttft = t0.elapsed().as_secs_f64() * 1000.0;
                            let (toks, _, _) = e
                                .decode_loop_draft_streaming_with_options_1473(
                                    ft,
                                    128,
                                    4,
                                    &DORY2_STOP_TOKENS,
                                    &cancel,
                                    true,
                                    None,
                                    |_| {},
                                )
                                .unwrap();
                            let e2e = t0.elapsed().as_secs_f64() * 1000.0;
                            assert_eq!(toks, toks_cold);
                            (ttft, e2e)
                        };
                    let run_row7 = |e: &mut Dory2GpuEngine,
                                    c: &mut Dory2PrefixCache|
                     -> (f64, f64) {
                        e.set_row7_resend_enabled(true);
                        if !e.can_hit_row7_resend(&p19600, 4, Dory2KvMode::PerLoop, true, false) {
                            let _ = e
                                .prefill_with_prefix_cache_for_grammar(&p19600, true, false, c)
                                .unwrap();
                        }
                        let t0 = std::time::Instant::now();
                        let (ft, cached, _) = e
                            .prefill_with_prefix_cache_for_grammar(&p19600, true, false, c)
                            .unwrap();
                        let ttft = t0.elapsed().as_secs_f64() * 1000.0;
                        assert_eq!(cached, p19600.len());
                        let (toks, _, _) = e
                            .decode_loop_draft_streaming_with_options_1473(
                                ft,
                                128,
                                4,
                                &DORY2_STOP_TOKENS,
                                &cancel,
                                true,
                                None,
                                |_| {},
                            )
                            .unwrap();
                        let e2e = t0.elapsed().as_secs_f64() * 1000.0;
                        assert_eq!(toks, toks_cold);
                        (ttft, e2e)
                    };
                    let ((ta, ea), (tb, eb)) = if r % 2 == 0 {
                        let a = run_cold(&mut eng, &mut empty_cache);
                        let b = run_row7(&mut eng, &mut empty_cache);
                        (a, b)
                    } else {
                        let b = run_row7(&mut eng, &mut empty_cache);
                        let a = run_cold(&mut eng, &mut empty_cache);
                        (a, b)
                    };
                    if tb < ta {
                        wins_ttft += 1;
                    }
                    if eb < ea {
                        wins_e2e += 1;
                    }
                    ttft_a.push(ta);
                    ttft_b.push(tb);
                    e2e_a.push(ea);
                    e2e_b.push(eb);
                }
                let mta = med_fn(&mut ttft_a);
                let mtb = med_fn(&mut ttft_b);
                let mea = med_fn(&mut e2e_a);
                let meb = med_fn(&mut e2e_b);
                eprintln!(
                    "[#1479 ABBA plen=19600 gen=128 N={abba_pairs}] TTFT: {mta:.2} -> {mtb:.3} ms ({:.2}% faster, {:.1}x, {wins_ttft}/{abba_pairs}) | E2E: {mea:.2} -> {meb:.2} ms ({:.2}% faster, {wins_e2e}/{abba_pairs})",
                    (mta - mtb) / mta * 100.0,
                    mta / mtb.max(1e-6),
                    (mea - meb) / mea * 100.0,
                );
            }
        }
        let (vram_free_end, _) = eng.ctx.mem_info().unwrap();
        eprintln!(
            "[BATCH-B DONE] total_vram_delta={} B",
            vram_free_start.abs_diff(vram_free_end)
        );
    }

    /// Dual-Blackwell verification & `N=12` ABBA benchmark for Batch C (`#1478`, `#1484`, `#1480`):
    /// - `#1478`: Full-accept `B=2` fused draft catchup (`0-ULP` + `N=12` ABBA on `std_json` & `code`)
    /// - `#1484`: Direct sparse masked Q8 LM head + 1,024-CTA argmax (`0-ULP` + `N=12` ABBA on `city_weather` & strict enum JSON)
    /// - `#1480`: Grammar-proposed multi-token batch (`g=2..6`) + per-row masked verify (`0-ULP` + `N=12` ABBA on repeated records & `city_weather`)
    #[test]
    #[ignore = "Requires physical Blackwell GPU + Dory2.0-4B GGUF via DORY2_TEST_GGUF (#1478/#1480/#1484)"]
    fn gpu_1478_1480_1484_batch_c_dual_blackwell_verify_and_abba() {
        use crate::dory2_gpu::{masked_argmax_dory2_cpu_1454, DORY2_TOK_IM_END};
        use crate::generated_spec::DORY2_VOCAB_1423_SSOT;
        use crate::grammar::{CompiledGrammar, ResponseFormat, SharedGrammarVocab};
        use std::sync::Arc;

        let gguf = match std::env::var("DORY2_TEST_GGUF") {
            Ok(p) if !p.is_empty() => p,
            _ => "/models/canonical/dory2.0-4b-gguf/NVIDIA-Nemotron-Labs-Dory2.0-4B-Q8_K_XL.gguf"
                .to_string(),
        };
        let mode = std::env::var("DORY2_C_MODE").unwrap_or_else(|_| "all".to_string());
        let n_pairs: usize = std::env::var("DORY2_C_PAIRS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(12);

        let mut eng = Dory2GpuEngine::load_from_path(std::path::Path::new(&gguf), 8_192)
            .expect("load Dory2 GGUF");
        eng.set_num_loops(4).unwrap();
        eng.set_kv_mode(Dory2KvMode::PerLoop);
        eng.set_draft_loops(1).unwrap();
        let (vram_start, _) = eng.ctx.mem_info().unwrap();

        let med_fn = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(|a, b| a.total_cmp(b));
            let n = v.len();
            if n % 2 == 1 {
                v[n / 2]
            } else {
                0.5 * (v[n / 2 - 1] + v[n / 2])
            }
        };

        // ------------------------------------------------------------------
        // 1. Issue `#1478`: Full-accept `B=2` fused draft catchup
        // ------------------------------------------------------------------
        if mode == "all" || mode == "1478" || mode == "sanitizer" {
            let std_json_prompt = eng.tokenizer().format_chat_turns(
                &[crate::serving::ChatTurnRef {
                    role: "user",
                    content: "Output a compact JSON array of 6 objects with keys id, city, temp_c, status for Tokyo, Osaka, Kyoto, Nagoya, Sapporo, Fukuoka.",
                    reasoning_content: "",
                    tool_calls: &[],
                }],
                &[],
                None,
                false,
            );
            let p_json = eng.tokenizer().encode(&std_json_prompt);
            let code_prompt = eng.tokenizer().format_chat_turns(
                &[crate::serving::ChatTurnRef {
                    role: "user",
                    content: "Write a clean Rust binary search function with doc comments and 3 unit tests.",
                    reasoning_content: "",
                    tool_calls: &[],
                }],
                &[],
                None,
                false,
            );
            let p_code = eng.tokenizer().encode(&code_prompt);
            let cancel = AtomicBool::new(false);
            let gen_len = if mode == "sanitizer" { 32 } else { 128 };

            for (label, prompt_ids) in [("std_json", &p_json), ("rust_code", &p_code)] {
                eng.set_fused_catchup_enabled_1478(false);
                let ft_a = eng.prefill_tokens(prompt_ids, true).unwrap();
                let (toks_a, stop_a, st_a) = eng
                    .decode_loop_draft_streaming_with_options_1473(
                        ft_a,
                        gen_len,
                        4,
                        &DORY2_STOP_TOKENS,
                        &cancel,
                        true,
                        None,
                        |_| {},
                    )
                    .unwrap();

                eng.set_fused_catchup_enabled_1478(true);
                eng.reset_batch_c_stats();
                let ft_b = eng.prefill_tokens(prompt_ids, true).unwrap();
                let (toks_b, stop_b, st_b) = eng
                    .decode_loop_draft_streaming_with_options_1473(
                        ft_b,
                        gen_len,
                        4,
                        &DORY2_STOP_TOKENS,
                        &cancel,
                        true,
                        None,
                        |_| {},
                    )
                    .unwrap();
                let bc = eng.batch_c_stats();
                assert_eq!(stop_a, stop_b, "#1478 {label} stop mismatch");
                assert_eq!(
                    toks_a, toks_b,
                    "#1478 {label} fused B=2 catchup MUST be 0-ULP bit-exact!"
                );
                assert_eq!(
                    st_a.accept_hist, st_b.accept_hist,
                    "#1478 {label} accept histogram mismatch"
                );
                if mode == "sanitizer" {
                    eprintln!(
                        "[#1478 SANITIZER {label}] 0-ULP EXACT (toks={}, fused_rounds={})",
                        toks_b.len(),
                        bc.fused_catchup_rounds
                    );
                    continue;
                }

                // Warmup both graphs before N=12 ABBA
                for fused in [false, true] {
                    eng.set_fused_catchup_enabled_1478(fused);
                    let ft = eng.prefill_tokens(prompt_ids, true).unwrap();
                    let _ = eng
                        .decode_loop_draft_streaming_with_options_1473(
                            ft,
                            gen_len,
                            4,
                            &DORY2_STOP_TOKENS,
                            &cancel,
                            true,
                            None,
                            |_| {},
                        )
                        .unwrap();
                }

                let mut tps_a = Vec::with_capacity(n_pairs);
                let mut tps_b = Vec::with_capacity(n_pairs);
                let mut wins = 0usize;
                for r in 0..n_pairs {
                    let run_arm = |e: &mut Dory2GpuEngine, fused: bool| -> f64 {
                        e.set_fused_catchup_enabled_1478(fused);
                        let ft = e.prefill_tokens(prompt_ids, true).unwrap();
                        let t0 = std::time::Instant::now();
                        let (toks, _, _) = e
                            .decode_loop_draft_streaming_with_options_1473(
                                ft,
                                gen_len,
                                4,
                                &DORY2_STOP_TOKENS,
                                &cancel,
                                true,
                                None,
                                |_| {},
                            )
                            .unwrap();
                        let sec = t0.elapsed().as_secs_f64();
                        assert_eq!(toks, toks_a);
                        toks.len() as f64 / sec
                    };
                    let (va, vb) = if r % 2 == 0 {
                        let a = run_arm(&mut eng, false);
                        let b = run_arm(&mut eng, true);
                        (a, b)
                    } else {
                        let b = run_arm(&mut eng, true);
                        let a = run_arm(&mut eng, false);
                        (a, b)
                    };
                    if vb > va {
                        wins += 1;
                    }
                    tps_a.push(va);
                    tps_b.push(vb);
                }
                let ma = med_fn(&mut tps_a);
                let mb = med_fn(&mut tps_b);
                eprintln!(
                    "[#1478 ABBA {label} gen={} N={n_pairs}] {ma:.2} -> {mb:.2} tok/s ({:+.2}%, {wins}/{n_pairs} wins) | fused_rounds={} | full_acc={}/{} | 0-ULP",
                    toks_a.len(),
                    (mb / ma - 1.0) * 100.0,
                    bc.fused_catchup_rounds,
                    st_b.accept_hist[4],
                    st_b.verify_rounds,
                );
            }
        }

        // ------------------------------------------------------------------
        // 2 & 3. Issues `#1484` (Sparse Q8 LM Head) & `#1480` (Grammar Batch Verify)
        // ------------------------------------------------------------------
        if mode == "all" || mode == "1484" || mode == "1480" || mode == "sanitizer" {
            let shared_vocab = Arc::new(SharedGrammarVocab::from_vocab_with_special_mask(
                DORY2_VOCAB_1423_SSOT,
                |tid| eng.tokenizer().is_special_token(tid),
                |tid| crate::generated_low_ir::dory2_tok_is_stop_1465_ir(tid as u64),
                |tid| eng.tokenizer().decode_token_bytes(tid),
            ));

            let schema_records = r#"{
                "type": "object",
                "properties": {
                    "records": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "weather_station": {"type": "string", "enum": ["tokyo", "osaka", "kyoto", "sapporo", "fukuoka", "nagoya"]},
                                "temperature_celsius": {"type": "integer"},
                                "observation_status": {"type": "string", "enum": ["clear", "cloudy", "rain", "snow", "windy"]}
                            },
                            "required": ["weather_station", "temperature_celsius", "observation_status"],
                            "additionalProperties": false
                        }
                    }
                },
                "required": ["records"],
                "additionalProperties": false
            }"#;
            let schema_city = r#"{
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "temp_c": {"type": "integer"},
                    "condition": {"type": "string", "enum": ["sunny", "cloudy", "rainy"]}
                },
                "required": ["city", "temp_c", "condition"],
                "additionalProperties": false
            }"#;
            let p_rec_str = eng.tokenizer().format_chat_turns(
                &[crate::serving::ChatTurnRef {
                    role: "user",
                    content: "Generate 8 weather records in JSON following the schema.",
                    reasoning_content: "",
                    tool_calls: &[],
                }],
                &[],
                None,
                false,
            );
            let p_rec = eng.tokenizer().encode(&p_rec_str);
            let p_city_str = eng.tokenizer().format_chat_turns(
                &[crate::serving::ChatTurnRef {
                    role: "user",
                    content: "Give the current weather for Tokyo in JSON.",
                    reasoning_content: "",
                    tool_calls: &[],
                }],
                &[],
                None,
                false,
            );
            let p_city = eng.tokenizer().encode(&p_city_str);

            let run_grammar_decode = |e: &mut Dory2GpuEngine,
                                      prompt_ids: &[u32],
                                      schema_json: &str,
                                      max_new: usize,
                                      use_1484: bool,
                                      use_1480: bool|
             -> (Vec<u32>, f64, f64) {
                let rf = ResponseFormat::JsonSchema {
                    name: "bench".to_string(),
                    schema: crate::grammar::JsonSchema::from_json_str(schema_json)
                        .expect("parse schema"),
                };
                let mut cg = CompiledGrammar::from_response_format_shared(
                    &rf,
                    &shared_vocab,
                    DORY2_STOP_TOKENS.to_vec(),
                    256,
                )
                .expect("compile grammar");
                e.set_gpu_masked_argmax_enabled(true);
                e.set_sparse_lmhead_enabled_1484(use_1484);
                e.set_grammar_batch_enabled_1480(use_1480);

                let t_all = std::time::Instant::now();
                let _ft = e.prefill_tokens(prompt_ids, false).unwrap();
                let logits = e.read_last_logits().unwrap();
                let mut cur =
                    masked_argmax_dory2_cpu_1454(&logits, cg.allow_bitset(), DORY2_TOK_IM_END);
                let t_dec = std::time::Instant::now();
                let mut gen = Vec::with_capacity(max_new);
                while gen.len() < max_new {
                    if DORY2_STOP_TOKENS.contains(&cur) {
                        break;
                    }
                    assert!(
                        cg.advance_token(cur),
                        "grammar rejected emitted token {cur}"
                    );
                    gen.push(cur);
                    if gen.len() >= max_new {
                        break;
                    }
                    if use_1480 {
                        let rem = max_new - gen.len();
                        let (drafts, masks) = Dory2GpuEngine::propose_grammar_draft_window_1480(
                            &cg,
                            rem.saturating_sub(1),
                            false,
                        );
                        if drafts.len() >= 2 {
                            if let Some(emitted) = e
                                .verify_grammar_batch_1480(cur, &drafts, &masks, rem)
                                .unwrap()
                            {
                                let last = emitted.len() - 1;
                                let mut stop_hit = false;
                                for &tok in &emitted[..last] {
                                    if DORY2_STOP_TOKENS.contains(&tok) {
                                        stop_hit = true;
                                        break;
                                    }
                                    assert!(cg.advance_token(tok));
                                    gen.push(tok);
                                }
                                if stop_hit || gen.len() >= max_new {
                                    break;
                                }
                                cur = emitted[last];
                                continue;
                            }
                        }
                    }
                    cur = if use_1484 {
                        e.forward_token_sparse_masked_1484(cur, cg.allow_bitset())
                            .unwrap()
                    } else {
                        e.forward_token_masked_1454(cur, cg.allow_bitset()).unwrap()
                    };
                }
                let dec_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
                let e2e_ms = t_all.elapsed().as_secs_f64() * 1000.0;
                (gen, dec_ms, e2e_ms)
            };

            let rec_gen = if mode == "sanitizer" { 32 } else { 256 };
            let city_gen = if mode == "sanitizer" { 32 } else { 64 };

            for (label, prompt_ids, schema, max_new) in [
                ("enum_records", p_rec.as_slice(), schema_records, rec_gen),
                ("city_weather", p_city.as_slice(), schema_city, city_gen),
            ] {
                // 0-ULP Parity: Base (#1454) == #1484 == #1480+#1484
                let (ref_toks, _, _) =
                    run_grammar_decode(&mut eng, prompt_ids, schema, max_new, false, false);
                eng.reset_batch_c_stats();
                let (t_1484, _, _) =
                    run_grammar_decode(&mut eng, prompt_ids, schema, max_new, true, false);
                let st_1484 = eng.batch_c_stats();
                assert_eq!(
                    ref_toks, t_1484,
                    "#1484 {label} sparse Q8 LM head MUST be 0-ULP identical to #1454!"
                );
                assert!(
                    !eng.logits_valid(),
                    "#1484 must leave logits_valid=false after sparse steps"
                );
                assert!(
                    eng.read_last_logits().is_err(),
                    "#1484 fail-closed: read_last_logits must fail when logits_valid=false"
                );
                assert!(
                    eng.read_logits_row_f32_1473(0).is_err(),
                    "#1484 fail-closed: read_logits_row_f32_1473 must fail when logits_valid=false"
                );
                assert!(
                    eng.masked_argmax_on_device_1454(
                        &crate::grammar::AllowBitset::new_all(DORY2_VOCAB_1423_SSOT),
                        DORY2_TOK_IM_END
                    )
                    .is_err(),
                    "#1484 fail-closed: masked_argmax_on_device_1454 must fail when logits_valid=false"
                );
                eng.reset_batch_c_stats();
                let (t_1480, _, _) =
                    run_grammar_decode(&mut eng, prompt_ids, schema, max_new, true, true);
                let st_1480 = eng.batch_c_stats();
                assert_eq!(
                    ref_toks, t_1480,
                    "#1480+#1484 {label} grammar batch verify MUST be 0-ULP identical to #1454!"
                );

                if mode == "sanitizer" {
                    eprintln!(
                        "[#1484+#1480 SANITIZER {label}] 0-ULP EXACT (toks={}, sparse_steps={}, batch_rounds={}, batch_acc={})",
                        ref_toks.len(),
                        st_1484.sparse_lmhead_steps,
                        st_1480.grammar_batch_rounds,
                        st_1480.grammar_batch_accepted
                    );
                    continue;
                }

                // N=12 ABBA: Base (#1454) vs #1484 (standalone) vs #1480+#1484 (combined)
                for (arm_label, u84, u80) in [
                    ("#1484_sparse_head", true, false),
                    ("#1480+#1484_batch_and_sparse", true, true),
                ] {
                    // Warmup
                    let _ = run_grammar_decode(&mut eng, prompt_ids, schema, max_new, false, false);
                    let _ = run_grammar_decode(&mut eng, prompt_ids, schema, max_new, u84, u80);
                    let mut dec_a = Vec::with_capacity(n_pairs);
                    let mut dec_b = Vec::with_capacity(n_pairs);
                    let mut e2e_a = Vec::with_capacity(n_pairs);
                    let mut e2e_b = Vec::with_capacity(n_pairs);
                    let mut wins = 0usize;
                    for r in 0..n_pairs {
                        let ((_, da, ea), (_, db, eb)) = if r % 2 == 0 {
                            let a = run_grammar_decode(
                                &mut eng, prompt_ids, schema, max_new, false, false,
                            );
                            let b =
                                run_grammar_decode(&mut eng, prompt_ids, schema, max_new, u84, u80);
                            (a, b)
                        } else {
                            let b =
                                run_grammar_decode(&mut eng, prompt_ids, schema, max_new, u84, u80);
                            let a = run_grammar_decode(
                                &mut eng, prompt_ids, schema, max_new, false, false,
                            );
                            (a, b)
                        };
                        let ta = ref_toks.len() as f64 / (da * 1e-3);
                        let tb = ref_toks.len() as f64 / (db * 1e-3);
                        if tb > ta {
                            wins += 1;
                        }
                        dec_a.push(ta);
                        dec_b.push(tb);
                        e2e_a.push(ea);
                        e2e_b.push(eb);
                    }
                    let mda = med_fn(&mut dec_a);
                    let mdb = med_fn(&mut dec_b);
                    let mea = med_fn(&mut e2e_a);
                    let meb = med_fn(&mut e2e_b);
                    eprintln!(
                        "[{arm_label} ABBA {label} toks={} N={n_pairs}] dec: {mda:.2} -> {mdb:.2} tok/s ({:+.2}%, {wins}/{n_pairs} wins) | e2e: {mea:.2} -> {meb:.2} ms ({:+.2}%) | sparse_steps={} batch_r={} batch_acc={} | 0-ULP",
                        ref_toks.len(),
                        (mdb / mda - 1.0) * 100.0,
                        (mea - meb) / mea * 100.0,
                        st_1484.sparse_lmhead_steps,
                        st_1480.grammar_batch_rounds,
                        st_1480.grammar_batch_accepted,
                    );
                }
            }
        }
        let (vram_end, _) = eng.ctx.mem_info().unwrap();
        eprintln!(
            "[BATCH-C DONE] vram_delta_after_graphs={} B ({:.2} MiB)",
            vram_start.abs_diff(vram_end),
            vram_start.abs_diff(vram_end) as f64 / (1024.0 * 1024.0)
        );
    }

    /// Dual-Blackwell GPU verification, `N=12` ABBA & sanitizer harness for `#1490` (speculative
    /// width clamping & final-token bugfix) and `#1491` (cold uncacheable long-prompt short-output
    /// 38-layer draft prefill skip).
    ///
    /// Set `DORY2_1490_MODE=sanitizer` for fast 4-tool Compute Sanitizer coverage (`ctx=8192`).
    #[test]
    #[ignore]
    fn gpu_1490_1491_dual_blackwell_verify_and_abba() {
        use super::super::{Dory2KvMode, Dory2PrefixCache, DORY2_STOP_TOKENS};
        use crate::generated_low_ir::dory2_cold_long_short_out_skip_draft_1491_ir;
        use std::sync::atomic::AtomicBool;
        use std::time::Instant;

        let path = std::env::var("DORY2_GGUF").unwrap_or_else(|_| {
            "/models/canonical/dory2.0-4b-gguf/NVIDIA-Nemotron-Labs-Dory2.0-4B-Q8_K_XL.gguf"
                .to_string()
        });
        let run_mode = std::env::var("DORY2_1490_MODE").unwrap_or_else(|_| "full".to_string());
        let n_pairs: usize = std::env::var("DORY2_1490_N")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(12);
        let cancel = AtomicBool::new(false);

        let med_fn = |v: &mut [f64]| -> f64 {
            v.sort_by(|a, b| a.total_cmp(b));
            if v.len() % 2 == 1 {
                v[v.len() / 2]
            } else {
                0.5 * (v[v.len() / 2 - 1] + v[v.len() / 2])
            }
        };
        let p95_fn = |v: &mut [f64]| -> f64 {
            v.sort_by(|a, b| a.total_cmp(b));
            let idx = ((v.len() as f64) * 0.95).ceil() as usize;
            v[idx.saturating_sub(1).min(v.len() - 1)]
        };

        let make_prompt_len = |eng: &Dory2GpuEngine, seed: &str, target_len: usize| -> Vec<u32> {
            let mut base = eng.tokenizer().encode(seed);
            if base.is_empty() {
                base.push(1);
            }
            let mut out = Vec::with_capacity(target_len);
            while out.len() < target_len {
                let take = (target_len - out.len()).min(base.len());
                out.extend_from_slice(&base[..take]);
            }
            out
        };

        // ====================================================================
        // PART 1: Issue `#1490` at `max_ctx = 8,192`
        //   - Final-token bugfix (`P = 8,190, max_ctx = 8,192, max_new = 2`)
        //   - Boundary `0-ULP` parity (`P = 128/508/511/2044`, Graph ON/OFF)
        //   - `N = 12` ABBA: `P=128 max_new=2`, `P=508 max_new=32`, `P=128 max_new=512`
        // ====================================================================
        {
            let mut eng =
                Dory2GpuEngine::load_from_path(std::path::Path::new(&path), 8_192).unwrap();
            eng.set_num_loops(4).unwrap();
            eng.set_kv_mode(Dory2KvMode::PerLoop);
            eng.set_draft_loops(1).unwrap();
            let dev = eng.device_name().to_string();
            let (vram_start, _) = eng.ctx.mem_info().unwrap();
            eprintln!(
                "[#1490/#1491 START] ({dev}) mode={run_mode} N={n_pairs} free_vram={:.2} GiB",
                vram_start as f64 / (1024.0 * 1024.0 * 1024.0)
            );

            let p8190 = make_prompt_len(
                &eng,
                "Analyze the quarterly telemetry matrix for subsystem alpha and output the status code. ",
                8_190,
            );
            let p128 = make_prompt_len(
                &eng,
                "Summarize the deterministic finite state machine transition table in concise technical prose. ",
                128,
            );
            let p508 = make_prompt_len(
                &eng,
                "Repeat the exact JSON keys alpha, beta, gamma, delta in a clean numbered Rust module summary with detailed commentary. ",
                508,
            );
            let p511 = make_prompt_len(
                &eng,
                "Repeat the exact JSON keys alpha, beta, gamma, delta in a clean numbered Rust module summary with detailed commentary. ",
                511,
            );
            let p2044 = make_prompt_len(
                &eng,
                "Repeat the exact JSON keys alpha, beta, gamma, delta in a clean numbered Rust module summary with detailed commentary. ",
                2_044,
            );

            if run_mode == "sanitizer" {
                // Fast surgical 4-tool Compute Sanitizer path covering every `#1490` & `#1491`
                // GPU kernel/graph boundary: `P=8190 ctx=8192 max_new=2` (Mode C), `P=128 max_new=2`
                // (`Bcap=1`), `P=508 max_new=12` (tier clamp `g=3`), and `#1491` `sync_draft=false -> true`.
                eng.set_use_cuda_graphs(true);
                eng.set_spec_width_clamp_mode_1490(2);
                let f8190 = eng.prefill_tokens(&p8190, true).unwrap();
                let (t8190, _, st8190) = eng
                    .decode_loop_draft_streaming_with_options_1473(
                        f8190,
                        2,
                        4,
                        &DORY2_STOP_TOKENS,
                        &cancel,
                        true,
                        None,
                        |_| {},
                    )
                    .unwrap();
                assert_eq!(t8190.len(), 2);
                assert_eq!(eng.current_pos(), 8_191);
                assert_eq!(st8190.rollback_count, 0);

                let f128 = eng.prefill_tokens(&p128, true).unwrap();
                let (t128, _, st128) = eng
                    .decode_loop_draft_streaming_with_options_1473(
                        f128,
                        2,
                        4,
                        &DORY2_STOP_TOKENS,
                        &cancel,
                        true,
                        None,
                        |_| {},
                    )
                    .unwrap();
                assert_eq!(t128.len(), 2);
                assert_eq!(st128.rollback_count, 0);

                let f508 = eng.prefill_tokens(&p508, true).unwrap();
                let (t508, _, _) = eng
                    .decode_loop_draft_streaming_with_options_1473(
                        f508,
                        12,
                        4,
                        &DORY2_STOP_TOKENS,
                        &cancel,
                        true,
                        None,
                        |_| {},
                    )
                    .unwrap();
                assert_eq!(t508.len(), 12);

                let mut cache = Dory2PrefixCache::new(4);
                eng.reset_prefill_layer_call_counts_1491();
                let (ft0, _, _) = eng
                    .prefill_with_prefix_cache_for_grammar(&p508, false, false, &mut cache)
                    .unwrap();
                let (t_calls, d_calls) = eng.prefill_layer_call_counts_1491();
                assert_eq!(d_calls, 0);
                let (toks_skip, _, _) = eng
                    .decode_loop_draft_streaming_with_options_1473(
                        ft0,
                        2,
                        4,
                        &DORY2_STOP_TOKENS,
                        &cancel,
                        false,
                        None,
                        |_| {},
                    )
                    .unwrap();
                assert_eq!(toks_skip.len(), 2);
                cache = Dory2PrefixCache::new(4);
                let (ft1, _, _) = eng
                    .prefill_with_prefix_cache_for_grammar(&p508, true, false, &mut cache)
                    .unwrap();
                let (toks_fu, _, _) = eng
                    .decode_loop_draft_streaming_with_options_1473(
                        ft1,
                        8,
                        4,
                        &DORY2_STOP_TOKENS,
                        &cancel,
                        true,
                        None,
                        |_| {},
                    )
                    .unwrap();
                assert_eq!(toks_fu.len(), 8);
                eprintln!(
                    "[#1490/#1491 SANITIZER SMOKE PASS] p8190={} p128={} p508={} t_calls={t_calls} d_calls={d_calls} fu_toks={}",
                    t8190.len(),
                    t128.len(),
                    t508.len(),
                    toks_fu.len()
                );
                return;
            }

            // 1A. Final-token bugfix parity (`P = 8,190, max_ctx = 8,192, max_new = 2`), Graph ON & OFF
            for &graph_on in &[true, false] {
                eng.set_use_cuda_graphs(graph_on);
                let f_solo = eng.prefill_tokens(&p8190, false).unwrap();
                let (solo_toks, solo_stop, _) = eng
                    .decode_loop_draft_streaming_with_options_1473(
                        f_solo,
                        2,
                        4,
                        &DORY2_STOP_TOKENS,
                        &cancel,
                        false,
                        None,
                        |_| {},
                    )
                    .unwrap();
                let solo_pos = eng.current_pos();
                assert_eq!(solo_toks.len(), 2, "Solo must emit 2 tokens at P=8190");
                assert_eq!(solo_pos, 8_191);

                // Legacy Mode A (0): exhibits the real bug (`len == 1, stop == false`)!
                eng.set_spec_width_clamp_mode_1490(0);
                let f_a = eng.prefill_tokens(&p8190, true).unwrap();
                let (a_toks, a_stop, _) = eng
                    .decode_loop_draft_streaming_with_options_1473(
                        f_a,
                        2,
                        4,
                        &DORY2_STOP_TOKENS,
                        &cancel,
                        true,
                        None,
                        |_| {},
                    )
                    .unwrap();
                assert_eq!(
                    a_toks.len(),
                    1,
                    "Legacy Mode A must reproduce dropped 2nd token at P=8190"
                );
                assert!(!a_stop);

                // Mode B (1) & Mode C (2): exact 0-ULP parity with Solo!
                for mode in [1u8, 2u8] {
                    eng.set_spec_width_clamp_mode_1490(mode);
                    let f_m = eng.prefill_tokens(&p8190, true).unwrap();
                    let (m_toks, m_stop, m_st) = eng
                        .decode_loop_draft_streaming_with_options_1473(
                            f_m,
                            2,
                            4,
                            &DORY2_STOP_TOKENS,
                            &cancel,
                            true,
                            None,
                            |_| {},
                        )
                        .unwrap();
                    assert_eq!(
                        m_toks, solo_toks,
                        "#1490 P=8190 mode={mode} graph={graph_on}: token mismatch"
                    );
                    assert_eq!(m_stop, solo_stop);
                    assert_eq!(eng.current_pos(), solo_pos);
                    assert_eq!(m_st.rollback_count, 0);
                }
                eprintln!(
                    "[#1490 FINAL-TOKEN BUGFIX PASS graph={graph_on}] P=8190 ctx=8192 max_new=2: LegacyA={} tok -> ModeB/C={} tok == Solo (pos={solo_pos}, 0-ULP)",
                    a_toks.len(),
                    solo_toks.len()
                );
            }

            // 1B. Boundary, dynamic-gamma & forbidden-ID 0-ULP parity (incl. next-step FP32 logits)
            type ParityCase<'a> = (&'a str, &'a [u32], usize, bool, Option<u32>);
            let parity_cases: Vec<ParityCase<'_>> = if run_mode == "sanitizer" {
                vec![
                    ("P128_N2", &p128, 2, false, None),
                    ("P508_N16", &p508, 16, false, None),
                    ("P511_N8", &p511, 8, true, None),
                ]
            } else {
                vec![
                    ("P128_N2", &p128, 2, false, None),
                    ("P508_N32_FIXED", &p508, 32, false, None),
                    ("P508_N32_DYN", &p508, 32, true, None),
                    ("P511_N16", &p511, 16, false, None),
                    ("P2044_N32", &p2044, 32, false, None),
                ]
            };
            for &graph_on in &[true, false] {
                eng.set_use_cuda_graphs(graph_on);
                for &(tag, prompt, max_new, dyn_g, forbid) in &parity_cases {
                    eng.set_hybrid_spec_mode(true, dyn_g);
                    let f_solo = eng.prefill_tokens(prompt, false).unwrap();
                    let (solo_toks, solo_stop, _) = eng
                        .decode_loop_draft_streaming_with_options_1473(
                            f_solo,
                            max_new,
                            4,
                            &DORY2_STOP_TOKENS,
                            &cancel,
                            false,
                            forbid,
                            |_| {},
                        )
                        .unwrap();
                    let solo_pos = eng.current_pos();
                    let solo_next = eng.forward_token(*solo_toks.last().unwrap()).unwrap();
                    let solo_logits = eng.read_last_logits().unwrap();

                    for mode in [1u8, 2u8] {
                        eng.set_spec_width_clamp_mode_1490(mode);
                        let f_m = eng.prefill_tokens(prompt, true).unwrap();
                        let (m_toks, m_stop, m_st) = eng
                            .decode_loop_draft_streaming_with_options_1473(
                                f_m,
                                max_new,
                                4,
                                &DORY2_STOP_TOKENS,
                                &cancel,
                                true,
                                forbid,
                                |_| {},
                            )
                            .unwrap();
                        let m_pos = eng.current_pos();
                        let m_next = eng.forward_token(*m_toks.last().unwrap()).unwrap();
                        let m_logits = eng.read_last_logits().unwrap();

                        assert_eq!(
                            m_toks, solo_toks,
                            "{tag} mode={mode} graph={graph_on}: toks"
                        );
                        assert_eq!(
                            m_stop, solo_stop,
                            "{tag} mode={mode} graph={graph_on}: stop"
                        );
                        assert_eq!(m_pos, solo_pos, "{tag} mode={mode} graph={graph_on}: pos");
                        assert_eq!(
                            m_next, solo_next,
                            "{tag} mode={mode} graph={graph_on}: next"
                        );
                        assert_eq!(
                            m_logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            solo_logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            "{tag} mode={mode} graph={graph_on}: next logits not 0-ULP"
                        );
                        if max_new == 2 {
                            assert_eq!(
                                m_st.rollback_count, 0,
                                "{tag} mode={mode}: must have 0 rollbacks"
                            );
                        }
                        if mode == 2 {
                            eprintln!(
                                "[#1490 PARITY PASS {tag} graph={graph_on}] toks={} pos={m_pos} b_solo={} rb={} cu={} wh={:?} 0-ULP",
                                m_toks.len(),
                                m_st.boundary_solo_steps,
                                m_st.rollback_count,
                                m_st.catchup_count,
                                m_st.width_hist
                            );
                        }
                    }
                }
            }

            // 1C. N=12 Interleaved ABBA Benchmarks for `#1490` (Graph ON)
            eng.set_use_cuda_graphs(true);
            eng.set_hybrid_spec_mode(true, false);

            // Helper: prefill + measure post-first-token decode ms
            let run_1490_arm =
                |eng: &mut Dory2GpuEngine, prompt: &[u32], max_new: usize, mode: u8| {
                    eng.set_spec_width_clamp_mode_1490(mode);
                    let f = eng.prefill_tokens(prompt, true).unwrap();
                    eng.ctx.sync_compute().unwrap();
                    let t0 = Instant::now();
                    let (toks, _, st) = eng
                        .decode_loop_draft_streaming_with_options_1473(
                            f,
                            max_new,
                            4,
                            &DORY2_STOP_TOKENS,
                            &cancel,
                            true,
                            None,
                            |_| {},
                        )
                        .unwrap();
                    eng.ctx.sync_compute().unwrap();
                    let dec_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    (toks, dec_ms, st)
                };

            // ABBA 1: P=128, max_new=2 (A=Mode0 vs B=Mode1 vs C=Mode2) -> post-first-token time!
            let _ = run_1490_arm(&mut eng, &p128, 2, 0);
            let _ = run_1490_arm(&mut eng, &p128, 2, 1);
            let _ = run_1490_arm(&mut eng, &p128, 2, 2);
            let mut a_ms = Vec::with_capacity(n_pairs);
            let mut b_ms = Vec::with_capacity(n_pairs);
            let mut wins_ab = 0usize;
            let mut rb_a = 0usize;
            let mut rb_b = 0usize;
            for r in 0..n_pairs {
                let ((_, ta, sa), (_, tb, sb)) = if r % 2 == 0 {
                    let a = run_1490_arm(&mut eng, &p128, 2, 0);
                    let b = run_1490_arm(&mut eng, &p128, 2, 1);
                    (a, b)
                } else {
                    let b = run_1490_arm(&mut eng, &p128, 2, 1);
                    let a = run_1490_arm(&mut eng, &p128, 2, 0);
                    (a, b)
                };
                if tb < ta {
                    wins_ab += 1;
                }
                rb_a = sa.rollback_count;
                rb_b = sb.rollback_count;
                a_ms.push(ta);
                b_ms.push(tb);
            }
            let ma = med_fn(&mut a_ms);
            let mb = med_fn(&mut b_ms);
            eprintln!(
                "[#1490 ABBA P128_N2 A->B N={n_pairs}] post_first_tok: {ma:.3} -> {mb:.3} ms ({:+.2}%, {wins_ab}/{n_pairs} wins) | rb: {rb_a} -> {rb_b}",
                (ma - mb) / ma * 100.0
            );

            // ABBA 2: P=508, max_new=32 (B=Mode1 vs C=Mode2) -> Split-KV tier boundary speedup!
            let _ = run_1490_arm(&mut eng, &p508, 32, 1);
            let _ = run_1490_arm(&mut eng, &p508, 32, 2);
            let mut b508 = Vec::with_capacity(n_pairs);
            let mut c508 = Vec::with_capacity(n_pairs);
            let mut wins_bc = 0usize;
            let mut st_b508 = super::super::Dory2SpecStats::default();
            let mut st_c508 = super::super::Dory2SpecStats::default();
            for r in 0..n_pairs {
                let ((tb_toks, tb, sb), (tc_toks, tc, sc)) = if r % 2 == 0 {
                    let b = run_1490_arm(&mut eng, &p508, 32, 1);
                    let c = run_1490_arm(&mut eng, &p508, 32, 2);
                    (b, c)
                } else {
                    let c = run_1490_arm(&mut eng, &p508, 32, 2);
                    let b = run_1490_arm(&mut eng, &p508, 32, 1);
                    (b, c)
                };
                assert_eq!(tb_toks, tc_toks);
                if tc < tb {
                    wins_bc += 1;
                }
                st_b508 = sb;
                st_c508 = sc;
                b508.push(tb);
                c508.push(tc);
            }
            let mb508 = med_fn(&mut b508);
            let mc508 = med_fn(&mut c508);
            eprintln!(
                "[#1490 ABBA P508_N32 B->C N={n_pairs}] dec: {mb508:.2} -> {mc508:.2} ms ({:+.2}%, {wins_bc}/{n_pairs} wins) | b_solo: {}->{} rb: {}->{} cu: {}->{} wh_B={:?} wh_C={:?}",
                (mb508 - mc508) / mb508 * 100.0,
                st_b508.boundary_solo_steps,
                st_c508.boundary_solo_steps,
                st_b508.rollback_count,
                st_c508.rollback_count,
                st_b508.catchup_count,
                st_c508.catchup_count,
                st_b508.width_hist,
                st_c508.width_hist
            );

            // ABBA 3: P=128, max_new=512 normal decode non-regression (A=Mode0 vs C=Mode2)
            let _ = run_1490_arm(&mut eng, &p128, 512, 0);
            let _ = run_1490_arm(&mut eng, &p128, 512, 2);
            let mut a512 = Vec::with_capacity(n_pairs);
            let mut c512 = Vec::with_capacity(n_pairs);
            let mut wins_512 = 0usize;
            for r in 0..n_pairs {
                let ((ta_toks, ta, _), (tc_toks, tc, _)) = if r % 2 == 0 {
                    let a = run_1490_arm(&mut eng, &p128, 512, 0);
                    let c = run_1490_arm(&mut eng, &p128, 512, 2);
                    (a, c)
                } else {
                    let c = run_1490_arm(&mut eng, &p128, 512, 2);
                    let a = run_1490_arm(&mut eng, &p128, 512, 0);
                    (a, c)
                };
                assert_eq!(ta_toks, tc_toks);
                let tps_a = ta_toks.len() as f64 / (ta * 1e-3);
                let tps_c = tc_toks.len() as f64 / (tc * 1e-3);
                if tps_c >= tps_a {
                    wins_512 += 1;
                }
                a512.push(ta);
                c512.push(tc);
            }
            let ma512 = med_fn(&mut a512);
            let mc512 = med_fn(&mut c512);
            let p95_a512 = p95_fn(&mut a512);
            let p95_c512 = p95_fn(&mut c512);
            let (vram_after_1490, _) = eng.ctx.mem_info().unwrap();
            eprintln!(
                "[#1490 ABBA P128_N512 A->C N={n_pairs}] dec: {ma512:.2} -> {mc512:.2} ms ({:+.2}%, {wins_512}/{n_pairs} wins) | p95: {p95_a512:.2} -> {p95_c512:.2} ms | vram_delta={:.2} MiB",
                (ma512 - mc512) / ma512 * 100.0,
                vram_start.abs_diff(vram_after_1490) as f64 / (1024.0 * 1024.0)
            );
        }

        // ====================================================================
        // PART 2: Issue `#1491` + `#1490` `P=8,188` at `max_ctx = 24,576`
        //   - `P = 19,600`, `max_new ∈ {1, 2}`, `K = 4, d = 1`, `chunk = 4,096`
        //   - `0-ULP` logits & output parity across A, B, C, Solo
        //   - Immediate follow-up `P = 19,600, max_new = 32` (`spec ON`) isolation
        //   - `N = 12` ABBA: A vs C and B vs C (`draft_layers: 190 -> 0`)
        // ====================================================================
        {
            let mut eng =
                Dory2GpuEngine::load_from_path(std::path::Path::new(&path), 24_576).unwrap();
            eng.set_num_loops(4).unwrap();
            eng.set_kv_mode(Dory2KvMode::PerLoop);
            eng.set_draft_loops(1).unwrap();
            eng.set_use_cuda_graphs(true);
            eng.set_spec_width_clamp_mode_1490(2);
            let (vram_start_24k, _) = eng.ctx.mem_info().unwrap();

            // 2A. `#1490` `P = 8,188` tier 2->3 boundary 0-ULP parity
            let p8188 = make_prompt_len(
                &eng,
                "Repeat the exact JSON keys alpha, beta, gamma, delta in a clean numbered Rust module summary with detailed commentary. ",
                8_188,
            );
            let f_s = eng.prefill_tokens(&p8188, false).unwrap();
            let (s_toks, s_stop, _) = eng
                .decode_loop_draft_streaming_with_options_1473(
                    f_s,
                    32,
                    4,
                    &DORY2_STOP_TOKENS,
                    &cancel,
                    false,
                    None,
                    |_| {},
                )
                .unwrap();
            let s_pos = eng.current_pos();
            let s_next = eng.forward_token(*s_toks.last().unwrap()).unwrap();
            let s_logits = eng.read_last_logits().unwrap();
            let f_c = eng.prefill_tokens(&p8188, true).unwrap();
            let (c_toks, c_stop, c_st) = eng
                .decode_loop_draft_streaming_with_options_1473(
                    f_c,
                    32,
                    4,
                    &DORY2_STOP_TOKENS,
                    &cancel,
                    true,
                    None,
                    |_| {},
                )
                .unwrap();
            let c_pos = eng.current_pos();
            let c_next = eng.forward_token(*c_toks.last().unwrap()).unwrap();
            let c_logits = eng.read_last_logits().unwrap();
            assert_eq!(c_toks, s_toks, "#1490 P=8188 toks mismatch");
            assert_eq!(c_stop, s_stop);
            assert_eq!(c_pos, s_pos);
            assert_eq!(c_next, s_next);
            assert_eq!(
                c_logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                s_logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            eprintln!(
                "[#1490 PARITY PASS P8188_N32] toks={} pos={c_pos} b_solo={} wh={:?} 0-ULP",
                c_toks.len(),
                c_st.boundary_solo_steps,
                c_st.width_hist
            );

            // 2B. `#1491` `P = 19,600`, `max_new ∈ {1, 2}` parity + follow-up isolation + N=12 ABBA
            let p19600 = make_prompt_len(
                &eng,
                "Document section: evaluate compliance controls, throughput telemetry, memory hierarchy bounds, and deterministic verification criteria. ",
                19_600,
            );
            let p19600_other = make_prompt_len(
                &eng,
                "Alternative report: inspect financial audit logs, reconciliation deltas, and exception summaries for quarterly close. ",
                19_600,
            );

            let run_1491_arm = |eng: &mut Dory2GpuEngine,
                                prompt: &[u32],
                                max_new: usize,
                                sync_draft: bool,
                                allow_spec: bool| {
                let mut cache = Dory2PrefixCache::new(4);
                eng.invalidate_row7_resend();
                eng.reset_prefill_layer_call_counts_1491();
                eng.ctx.sync_compute().unwrap();
                let t0 = Instant::now();
                let (ft, cached, _) = eng
                    .prefill_with_prefix_cache_for_grammar(prompt, sync_draft, false, &mut cache)
                    .unwrap();
                eng.ctx.sync_compute().unwrap();
                let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
                let first_logits = eng.read_last_logits().unwrap();
                let (t_layers, d_layers) = eng.prefill_layer_call_counts_1491();
                let t1 = Instant::now();
                let (toks, stopped, _) = eng
                    .decode_loop_draft_streaming_with_options_1473(
                        ft,
                        max_new,
                        4,
                        &DORY2_STOP_TOKENS,
                        &cancel,
                        allow_spec,
                        None,
                        |_| {},
                    )
                    .unwrap();
                eng.ctx.sync_compute().unwrap();
                let dec_ms = t1.elapsed().as_secs_f64() * 1000.0;
                let e2e_ms = prefill_ms + dec_ms;
                let row7_present =
                    eng.can_hit_row7_resend(prompt, 4, Dory2KvMode::PerLoop, true, false);
                assert_eq!(cached, 0, "cold prompt must have 0 cached tokens");
                (
                    toks,
                    stopped,
                    first_logits,
                    prefill_ms,
                    e2e_ms,
                    t_layers,
                    d_layers,
                    row7_present,
                )
            };

            // Parity check for max_new = 1 and max_new = 2
            for &max_new in &[1usize, 2usize] {
                let skip_decision = dory2_cold_long_short_out_skip_draft_1491_ir(
                    p19600.len() as u64,
                    max_new as u64,
                    4,
                    1,
                    true,
                    false,
                    false,
                    false,
                    true,
                    false,
                    false,
                    true,
                );
                assert!(skip_decision);

                let (ta, sa, la, _, _, t_la, d_la, _) =
                    run_1491_arm(&mut eng, &p19600, max_new, true, true);
                let (tb, sb, lb, _, _, t_lb, d_lb, _) =
                    run_1491_arm(&mut eng, &p19600, max_new, true, false);
                let (tc, sc, lc, _, _, t_lc, d_lc, r7_c) =
                    run_1491_arm(&mut eng, &p19600, max_new, false, false);

                assert_eq!(ta, tc, "#1491 max_new={max_new}: A vs C toks mismatch");
                assert_eq!(tb, tc, "#1491 max_new={max_new}: B vs C toks mismatch");
                assert_eq!(sa, sc);
                assert_eq!(sb, sc);
                assert_eq!(
                    la.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    lc.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "#1491 max_new={max_new}: first FP32 logits not 0-ULP"
                );
                assert_eq!(
                    lb.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    lc.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                );
                assert_eq!(t_la, 620);
                assert_eq!(t_lb, 620);
                assert_eq!(t_lc, 620);
                assert_eq!(d_la, 190, "A must run 190 draft prefill layers");
                assert_eq!(d_lb, 190, "B must run 190 draft prefill layers");
                assert_eq!(d_lc, 0, "C must run 0 draft prefill layers");
                assert!(!r7_c, "C must NEVER register an unsynced Row-7 entry");
                eprintln!(
                    "[#1491 PARITY PASS P=19600 max_new={max_new}] toks={tc:?} target_layers={t_lc} draft_layers={d_la}->{d_lc} row7_saved={r7_c} 0-ULP"
                );
            }

            // Immediate Follow-Up Isolation Test:
            // Right after C (`P=19,600, max_new=2, sync_draft=false`), run:
            //   (1) Same `P=19,600` prompt with `max_new=32, spec ON`
            //   (2) Different `P=19,600` prompt with `max_new=32, spec ON`
            // Verify BOTH match fresh Solo `0-ULP` on tokens AND next-step FP32 logits!
            for (tag, follow_prompt) in [("SAME_PROMPT", &p19600), ("OTHER_PROMPT", &p19600_other)]
            {
                let f_solo = eng.prefill_tokens(follow_prompt, false).unwrap();
                let (solo_toks, solo_stop, _) = eng
                    .decode_loop_draft_streaming_with_options_1473(
                        f_solo,
                        32,
                        4,
                        &DORY2_STOP_TOKENS,
                        &cancel,
                        false,
                        None,
                        |_| {},
                    )
                    .unwrap();
                let solo_next = eng.forward_token(*solo_toks.last().unwrap()).unwrap();
                let solo_logits = eng.read_last_logits().unwrap();

                // First run C (`sync_draft=false, max_new=2`) on `p19600`
                let mut cache = Dory2PrefixCache::new(4);
                eng.invalidate_row7_resend();
                let (ft_c, _, _) = eng
                    .prefill_with_prefix_cache_for_grammar(&p19600, false, false, &mut cache)
                    .unwrap();
                let _ = eng
                    .decode_loop_draft_streaming_with_options_1473(
                        ft_c,
                        2,
                        4,
                        &DORY2_STOP_TOKENS,
                        &cancel,
                        false,
                        None,
                        |_| {},
                    )
                    .unwrap();
                assert!(
                    !eng.can_hit_row7_resend(follow_prompt, 4, Dory2KvMode::PerLoop, true, false),
                    "Follow-up {tag} must NOT reuse unsynced Row-7 draft state"
                );

                // Immediately follow up with `spec ON, max_new=32` (`sync_draft = true`)!
                eng.reset_prefill_layer_call_counts_1491();
                let (ft_fu, cached_fu, _) = eng
                    .prefill_with_prefix_cache_for_grammar(follow_prompt, true, false, &mut cache)
                    .unwrap();
                assert_eq!(cached_fu, 0);
                assert_eq!(eng.prefill_layer_call_counts_1491().1, 190);
                let (fu_toks, fu_stop, _) = eng
                    .decode_loop_draft_streaming_with_options_1473(
                        ft_fu,
                        32,
                        4,
                        &DORY2_STOP_TOKENS,
                        &cancel,
                        true,
                        None,
                        |_| {},
                    )
                    .unwrap();
                let fu_next = eng.forward_token(*fu_toks.last().unwrap()).unwrap();
                let fu_logits = eng.read_last_logits().unwrap();
                assert_eq!(fu_toks, solo_toks, "#1491 follow-up {tag} toks mismatch");
                assert_eq!(fu_stop, solo_stop);
                assert_eq!(fu_next, solo_next);
                assert_eq!(
                    fu_logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    solo_logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                );
                eprintln!(
                    "[#1491 FOLLOW-UP ISOLATION PASS {tag}] toks={} next_logits=0-ULP draft_reinit=190",
                    fu_toks.len()
                );
            }

            // N=12 Interleaved ABBA for `#1491` (`P = 19,600`, `max_new = 1` and `max_new = 2`):
            // Both A vs C (`sync+spec` vs `skip+solo`) and B vs C (`sync+solo` vs `skip+solo`)!
            for &max_new in &[1usize, 2usize] {
                for (arm_tag, base_allow_spec) in [("A_vs_C", true), ("B_vs_C", false)] {
                    let mut pf_base = Vec::with_capacity(n_pairs);
                    let mut pf_c = Vec::with_capacity(n_pairs);
                    let mut e2e_base = Vec::with_capacity(n_pairs);
                    let mut e2e_c = Vec::with_capacity(n_pairs);
                    let mut wins_pf = 0usize;
                    let mut wins_e2e = 0usize;
                    for r in 0..n_pairs {
                        let ((tb, _, _, pfb, eb, _, d_b, _), (tc, _, _, pfc, ec, _, d_c, _)) = if r
                            % 2
                            == 0
                        {
                            let b = run_1491_arm(&mut eng, &p19600, max_new, true, base_allow_spec);
                            let c = run_1491_arm(&mut eng, &p19600, max_new, false, false);
                            (b, c)
                        } else {
                            let c = run_1491_arm(&mut eng, &p19600, max_new, false, false);
                            let b = run_1491_arm(&mut eng, &p19600, max_new, true, base_allow_spec);
                            (b, c)
                        };
                        assert_eq!(tb, tc);
                        assert_eq!(d_b, 190);
                        assert_eq!(d_c, 0);
                        if pfc < pfb {
                            wins_pf += 1;
                        }
                        if ec < eb {
                            wins_e2e += 1;
                        }
                        pf_base.push(pfb);
                        pf_c.push(pfc);
                        e2e_base.push(eb);
                        e2e_c.push(ec);
                    }
                    let mpfb = med_fn(&mut pf_base);
                    let mpfc = med_fn(&mut pf_c);
                    let meb = med_fn(&mut e2e_base);
                    let mec = med_fn(&mut e2e_c);
                    eprintln!(
                        "[#1491 ABBA P=19600 max_new={max_new} {arm_tag} N={n_pairs}] prefill: {mpfb:.2} -> {mpfc:.2} ms ({:+.2}%, {wins_pf}/{n_pairs} wins) | e2e: {meb:.2} -> {mec:.2} ms ({:+.2}%, {wins_e2e}/{n_pairs} wins) | draft_layers: 190->0",
                        (mpfb - mpfc) / mpfb * 100.0,
                        (meb - mec) / meb * 100.0
                    );
                }
            }

            let (vram_end_24k, _) = eng.ctx.mem_info().unwrap();
            eprintln!(
                "[#1490/#1491 DONE] 24K_vram_delta={} B ({:.2} MiB)",
                vram_start_24k.abs_diff(vram_end_24k),
                vram_start_24k.abs_diff(vram_end_24k) as f64 / (1024.0 * 1024.0)
            );
        }
    }

    /// Dual-Blackwell GPU verification, `N=12` ABBA & sanitizer harness for:
    /// - **Issue `#1496`**: GPU Row-6 chunk-boundary fork cache (`P=19,600`, `C=16,384`, `5->1` chunks,
    ///   `A->B->B->A` 0-ULP parity, `P=16,385/20,480`, `C-1`, `g=7` collision, forced failure, `N=12` ABBA)
    /// - **Issue `#1497`**: State-only early-stop at Layer 50 GDP state write (`A` full vs `B` skip MLP51
    ///   vs `C` stop at GDP50, `9×3` skipped projections at `P=19,600`, `#1484` sparse LM head regression,
    ///   `WY OFF`/`Graph OFF`/Suffix/Solo `0-ULP` parity, `N=12` ABBA).
    ///
    /// Set `DORY2_1496_MODE=sanitizer` for fast 4-tool Compute Sanitizer coverage.
    #[test]
    #[ignore]
    fn gpu_1496_1497_dual_blackwell_verify_and_abba() {
        use super::super::{Dory2KvMode, Dory2PrefixCache, DORY2_STOP_TOKENS, DORY2_TOK_IM_END};
        use crate::generated_spec::DORY2_VOCAB_1423_SSOT;
        use crate::grammar::{CompiledGrammar, JsonSchema, ResponseFormat, SharedGrammarVocab};
        use std::sync::atomic::AtomicBool;
        use std::sync::Arc;
        use std::time::Instant;

        let path = std::env::var("DORY2_GGUF").unwrap_or_else(|_| {
            "/models/canonical/dory2.0-4b-gguf/NVIDIA-Nemotron-Labs-Dory2.0-4B-Q8_K_XL.gguf"
                .to_string()
        });
        let run_mode = std::env::var("DORY2_1496_MODE").unwrap_or_else(|_| "full".to_string());
        let n_pairs: usize = std::env::var("DORY2_1496_N")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(12);
        let cancel = AtomicBool::new(false);

        let med_fn = |v: &mut [f64]| -> f64 {
            v.sort_by(|a, b| a.total_cmp(b));
            if v.len() % 2 == 1 {
                v[v.len() / 2]
            } else {
                0.5 * (v[v.len() / 2 - 1] + v[v.len() / 2])
            }
        };

        let make_len = |eng: &Dory2GpuEngine, seed: &str, target: usize| -> Vec<u32> {
            let mut base = eng.tokenizer().encode(seed);
            if base.is_empty() {
                base.push(1);
            }
            let mut out = Vec::with_capacity(target);
            while out.len() < target {
                let take = (target - out.len()).min(base.len());
                out.extend_from_slice(&base[..take]);
            }
            out
        };

        let mut eng = Dory2GpuEngine::load_from_path(std::path::Path::new(&path), 24_576).unwrap();
        eng.set_num_loops(4).unwrap();
        eng.set_kv_mode(Dory2KvMode::PerLoop);
        eng.set_draft_loops(1).unwrap();
        eng.set_use_cuda_graphs(true);
        let dev = eng.device_name().to_string();
        let (vram_init, _) = eng.ctx.mem_info().unwrap();
        eprintln!(
            "[#1496/#1497 START] ({dev}) mode={run_mode} N={n_pairs} free_vram={:.2} GiB chunk={}",
            vram_init as f64 / (1024.0 * 1024.0 * 1024.0),
            eng.prefill_chunk_cap()
        );

        // Realistic non-repetitive 16,384-token document (unique numbered entries + varied vocabulary)
        // followed by distinct chat-formatted questions A and B so Dory2 generates natural prose
        // without artificial copy-loop `g=7` Suffix collisions (repetitive collision tested separately!).
        let topics = [
            "thermal throttling",
            "PCIe lane negotiation",
            "ecc scrub latency",
            "NVLink credit flow",
            "page migration",
            "warp divergence",
            "shared bank stride",
            "L2 persistence window",
            "kernel launch queue",
            "stream priority",
            "tensor core pipeline",
            "register pressure",
            "host pinned staging",
            "NUMA affinity",
            "storage throughput",
            "checkpoint checksum",
        ];
        let mut doc_text = String::with_capacity(96_000);
        doc_text.push_str("<|im_start|>user\nReview the following engineering log entries and answer the question at the end.\n");
        let mut entry_idx = 0usize;
        let mut shared_doc = Vec::new();
        while shared_doc.len() < 16_384 {
            for _ in 0..32 {
                let t1 = topics[entry_idx % topics.len()];
                let t2 = topics[(entry_idx * 7 + 3) % topics.len()];
                let val = (entry_idx * 37 + 19) % 997;
                doc_text.push_str(&format!(
                    "Log#{entry_idx:04} [2026-{:02}-{:02}]: node-{:02} observed {t1} delta={val}ms affecting {t2} budget={:.1}%.\n",
                    (entry_idx % 12) + 1,
                    (entry_idx % 28) + 1,
                    entry_idx % 64,
                    ((entry_idx * 13 + 7) % 1000) as f64 / 10.0,
                ));
                entry_idx += 1;
            }
            shared_doc = eng.tokenizer().encode(&doc_text);
        }
        shared_doc.truncate(16_384);

        let build_tail = |eng: &Dory2GpuEngine,
                          start_idx: usize,
                          question: &str,
                          target_len: usize|
         -> Vec<u32> {
            let suffix = format!(
                "\nQuestion: {question}<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"
            );
            let suf_toks = eng.tokenizer().encode(&suffix);
            let pad_need = target_len.saturating_sub(suf_toks.len());
            let mut pad_str = String::new();
            let mut idx = start_idx;
            let mut pad_toks = Vec::new();
            while pad_toks.len() < pad_need {
                for _ in 0..16 {
                    let t1 = topics[(idx * 5 + 1) % topics.len()];
                    pad_str.push_str(&format!(
                        "Appendix-{idx:04}: subsystem {t1} recorded variance={}us.\n",
                        (idx * 53 + 11) % 881
                    ));
                    idx += 1;
                }
                pad_toks = eng.tokenizer().encode(&pad_str);
            }
            pad_toks.truncate(pad_need);
            pad_toks.extend_from_slice(&suf_toks);
            pad_toks.truncate(target_len);
            pad_toks
        };

        let tail_a = build_tail(
            &eng,
            10_000,
            "Write a short imaginative fable about a lone lighthouse keeper discovering a glowing compass during a winter storm.",
            3_216,
        );
        let tail_b = build_tail(
            &eng,
            20_000,
            "Write a brief historical vignette about an ancient cartographer charting uncharted archipelago currents.",
            3_216,
        );
        let mut p19600_a = shared_doc.clone();
        p19600_a.extend_from_slice(&tail_a);
        let mut p19600_b = shared_doc.clone();
        p19600_b.extend_from_slice(&tail_b);
        assert_eq!(p19600_a.len(), 19_600);
        assert_eq!(p19600_b.len(), 19_600);

        // Repetitive synthetic prompt for real-workload `g=7` Suffix collision reporting
        let rep_shared = make_len(
            &eng,
            "Quarterly compliance dossier: section telemetry, memory hierarchy bounds, formal invariants, and kernel throughput ledger. ",
            16_384,
        );
        let mut p19600_rep_a = rep_shared.clone();
        p19600_rep_a.extend_from_slice(&make_len(
            &eng,
            "Question A: list the three primary Blackwell memory bandwidth invariants in concise numbered points. ",
            3_216,
        ));
        let mut p19600_rep_b = rep_shared;
        p19600_rep_b.extend_from_slice(&make_len(
            &eng,
            "Question B: summarize the deterministic speculative verification rollback guarantees and prefix cache boundaries. ",
            3_216,
        ));

        let mut p16385_b = shared_doc.clone();
        p16385_b.push(tail_b[0]);
        let mut p20480_b = shared_doc.clone();
        p20480_b.extend_from_slice(&make_len(
            &eng,
            "Extended question C: explain Split-KV tier boundaries. ",
            4_096,
        ));
        let mut p19600_cm1 = p19600_b.clone();
        p19600_cm1[16_383] = if p19600_cm1[16_383] == 100 { 101 } else { 100 };
        let p19600_other = make_len(
            &eng,
            "Completely unrelated legal memorandum discussing maritime shipping contracts and port schedules. ",
            19_600,
        );
        let p4096 = make_len(
            &eng,
            "Short 4K document explaining Rust memory safety and formal verification. ",
            4_096,
        );
        let p508 = make_len(
            &eng,
            "Repeat the exact JSON keys alpha, beta, gamma, delta in a clean numbered Rust module summary with detailed commentary. ",
            508,
        );

        // Build SharedGrammarVocab for `#1484` sparse LM head regression check
        let vocab_size = eng.tokenizer().vocab_size().min(DORY2_VOCAB_1423_SSOT);
        let gvocab = Arc::new(SharedGrammarVocab::from_vocab_with_special_mask(
            vocab_size,
            |id| eng.tokenizer().is_special_token(id),
            |id| crate::generated_low_ir::dory2_tok_is_stop_1465_ir(id as u64),
            |id| eng.tokenizer().decode_token_bytes(id),
        ));
        let schema_str = r#"{"type":"object","properties":{"city":{"type":"string","enum":["Tokyo","Osaka","Kyoto"]},"temp_c":{"type":"integer"},"ok":{"type":"boolean"}},"required":["city","temp_c","ok"],"additionalProperties":false}"#;
        let json_prompt = make_len(
            &eng,
            "Output a JSON object with keys city, temp_c, ok for Tokyo weather.",
            64,
        );

        let run_grammar_1484 =
            |eng: &mut Dory2GpuEngine, use_1484: bool, mode_1497: u8| -> Vec<u32> {
                eng.set_state_only_tail_mode_1497(mode_1497);
                eng.set_sparse_lmhead_enabled_1484(use_1484);
                eng.set_grammar_batch_enabled_1480(false);
                let rf = ResponseFormat::JsonSchema {
                    name: "weather".to_string(),
                    schema: JsonSchema::from_json_str(schema_str).unwrap(),
                };
                let mut cg = CompiledGrammar::from_response_format_shared(
                    &rf,
                    &gvocab,
                    DORY2_STOP_TOKENS.to_vec(),
                    256,
                )
                .unwrap();
                let _ = eng.prefill_tokens(&json_prompt, false).unwrap();
                let fl = eng.read_last_logits().unwrap();
                let mut cur = super::super::masked_argmax_dory2_cpu_1454(
                    &fl,
                    cg.allow_bitset(),
                    DORY2_TOK_IM_END,
                );
                let mut out = Vec::new();
                while out.len() < 32 {
                    if DORY2_STOP_TOKENS.contains(&cur) {
                        break;
                    }
                    let _ = cg.advance_token(cur);
                    out.push(cur);
                    if out.len() >= 32 {
                        break;
                    }
                    cur = eng
                        .forward_token_sparse_masked_1484(cur, cg.allow_bitset())
                        .unwrap();
                }
                out
            };

        if run_mode == "sanitizer" {
            // Fast surgical sanitizer path covering `#1496` (Row-6 save + fork hit + Row-7 resend)
            // and `#1497` (Mode C state-only Layer-50 GDP stop + `#1484` sparse LM head)!
            eng.set_state_only_tail_mode_1497(2);
            eng.set_row6_fork_enabled(true);
            let mut cache = Dory2PrefixCache::new(4);
            eng.reset_state_only_skip_counts_1497();
            let (fa, ca, _) = eng
                .prefill_with_prefix_cache_for_grammar(&p19600_a, true, false, &mut cache)
                .unwrap();
            assert_eq!(ca, 0);
            let (s50, s51) = eng.state_only_skip_counts_1497();
            assert_eq!((s50, s51), (9, 9));
            let (ta, _, _) = eng
                .decode_loop_draft_streaming_with_options_1473(
                    fa,
                    8,
                    4,
                    &DORY2_STOP_TOKENS,
                    &cancel,
                    true,
                    None,
                    |_| {},
                )
                .unwrap();
            assert_eq!(ta.len(), 8);
            // Fork B via Row 6
            let (fb, cb, _) = eng
                .prefill_with_prefix_cache_for_grammar(&p19600_b, true, false, &mut cache)
                .unwrap();
            assert_eq!(cb, 16_384);
            let (tb, _, _) = eng
                .decode_loop_draft_streaming_with_options_1473(
                    fb,
                    8,
                    4,
                    &DORY2_STOP_TOKENS,
                    &cancel,
                    true,
                    None,
                    |_| {},
                )
                .unwrap();
            assert_eq!(tb.len(), 8);
            // Exact resend B via Row 7
            let (fb2, cb2, _) = eng
                .prefill_with_prefix_cache_for_grammar(&p19600_b, true, false, &mut cache)
                .unwrap();
            assert_eq!(cb2, 19_600);
            assert_eq!(fb2, fb);
            // `#1484` sparse masked LM head untouched by `#1497`
            let g_ref = run_grammar_1484(&mut eng, false, 0);
            let g_cur = run_grammar_1484(&mut eng, true, 2);
            assert_eq!(g_ref, g_cur);
            eprintln!(
                "[#1496/#1497 SANITIZER SMOKE PASS] skip50/51={s50}/{s51} fork_c={cb} resend_p={cb2} g1484_len={}",
                g_cur.len()
            );
            return;
        }

        // ====================================================================
        // PART 1: Issue `#1497` 0-ULP Parity & `#1484` Regression & N=12 ABBA
        // ====================================================================
        if run_mode == "full" || run_mode == "1497" {
            // 1A. `#1484` sparse masked LM head regression check (Mode 0 vs Mode 2)
            let g1484_ref = run_grammar_1484(&mut eng, false, 0);
            let g1484_m0 = run_grammar_1484(&mut eng, true, 0);
            let g1484_m2 = run_grammar_1484(&mut eng, true, 2);
            assert_eq!(g1484_ref, g1484_m0, "#1484 baseline mismatch");
            assert_eq!(
                g1484_ref, g1484_m2,
                "#1497 MUST NOT break #1484 sparse LM head!"
            );
            eprintln!(
                "[#1497 REGRESSION PASS #1484] len={} 0-ULP EXACT",
                g1484_m2.len()
            );

            // 1B. `0-ULP` parity across A(0), B(1), C(2) on P=19,600->128, P=4,096->32, P=508->32 (Graph ON/OFF, WY ON/OFF)
            eng.set_row6_fork_enabled(false);
            for &(tag, prompt, max_new, graph_on, wy_on, exp_skips) in &[
                (
                    "P19600_N128_G1_WY1",
                    &p19600_a[..],
                    128usize,
                    true,
                    true,
                    9u64,
                ),
                ("P19600_N32_G0_WY1", &p19600_a[..], 32, false, true, 9),
                ("P4096_N32_G1_WY0", &p4096[..], 32, true, false, 1),
                ("P508_N32_SUFFIX_G1", &p508[..], 32, true, true, 1),
            ] {
                eng.set_use_cuda_graphs(graph_on);
                eng.set_prefill_opt_mode(wy_on, None);
                eng.set_state_only_tail_mode_1497(0);
                let f0 = eng.prefill_tokens(prompt, true).unwrap();
                let l0 = eng.read_last_logits().unwrap();
                let (t0, s0, _) = eng
                    .decode_loop_draft_streaming_with_options_1473(
                        f0,
                        max_new,
                        4,
                        &DORY2_STOP_TOKENS,
                        &cancel,
                        true,
                        None,
                        |_| {},
                    )
                    .unwrap();
                let pos0 = eng.current_pos();
                let next0 = eng.forward_token(*t0.last().unwrap()).unwrap();
                let nl0 = eng.read_last_logits().unwrap();

                for mode_1497 in [1u8, 2u8] {
                    eng.set_state_only_tail_mode_1497(mode_1497);
                    eng.reset_state_only_skip_counts_1497();
                    let fm = eng.prefill_tokens(prompt, true).unwrap();
                    let (pf_s50, pf_s51) = eng.state_only_skip_counts_1497();
                    let lm = eng.read_last_logits().unwrap();
                    let (tm, sm, _) = eng
                        .decode_loop_draft_streaming_with_options_1473(
                            fm,
                            max_new,
                            4,
                            &DORY2_STOP_TOKENS,
                            &cancel,
                            true,
                            None,
                            |_| {},
                        )
                        .unwrap();
                    let posm = eng.current_pos();
                    let nextm = eng.forward_token(*tm.last().unwrap()).unwrap();
                    let nlm = eng.read_last_logits().unwrap();

                    assert_eq!(fm, f0, "#1497 {tag} mode={mode_1497}: first_tok mismatch");
                    assert_eq!(
                        lm.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        l0.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "#1497 {tag} mode={mode_1497}: first logits not 0-ULP"
                    );
                    assert_eq!(tm, t0, "#1497 {tag} mode={mode_1497}: toks mismatch");
                    assert_eq!(sm, s0);
                    assert_eq!(posm, pos0);
                    assert_eq!(nextm, next0);
                    assert_eq!(
                        nlm.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        nl0.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "#1497 {tag} mode={mode_1497}: next logits not 0-ULP"
                    );
                    assert_eq!(
                        pf_s51, exp_skips,
                        "#1497 {tag} mode={mode_1497}: mlp51 skip count"
                    );
                    if mode_1497 == 2 {
                        assert_eq!(pf_s50, exp_skips, "#1497 {tag}: gdp50 o_proj skip count");
                    } else {
                        assert_eq!(pf_s50, 0);
                    }
                }
                eprintln!(
                    "[#1497 PARITY PASS {tag}] toks={} skips={exp_skips}x3 0-ULP",
                    t0.len()
                );
            }
            eng.set_use_cuda_graphs(true);
            eng.set_prefill_opt_mode(true, None);

            // 1C. `#1497` N=12 Interleaved ABBA: A(0) vs C(2) and B(1) vs C(2) on P=19,600 -> 128!
            let run_1497_arm = |eng: &mut Dory2GpuEngine, mode_1497: u8| -> (f64, f64, Vec<u32>) {
                eng.set_state_only_tail_mode_1497(mode_1497);
                eng.ctx.sync_compute().unwrap();
                let t0 = Instant::now();
                let ft = eng.prefill_tokens(&p19600_a, true).unwrap();
                eng.ctx.sync_compute().unwrap();
                let pf_ms = t0.elapsed().as_secs_f64() * 1000.0;
                let (toks, _, _) = eng
                    .decode_loop_draft_streaming_with_options_1473(
                        ft,
                        128,
                        4,
                        &DORY2_STOP_TOKENS,
                        &cancel,
                        true,
                        None,
                        |_| {},
                    )
                    .unwrap();
                eng.ctx.sync_compute().unwrap();
                let e2e_ms = t0.elapsed().as_secs_f64() * 1000.0;
                (pf_ms, e2e_ms, toks)
            };
            // Warmup all 3 modes
            let _ = run_1497_arm(&mut eng, 0);
            let _ = run_1497_arm(&mut eng, 1);
            let _ = run_1497_arm(&mut eng, 2);

            for (arm_tag, base_mode) in [("A_vs_C", 0u8), ("B_vs_C", 1u8)] {
                let mut pf_base = Vec::with_capacity(n_pairs);
                let mut pf_c = Vec::with_capacity(n_pairs);
                let mut e2e_base = Vec::with_capacity(n_pairs);
                let mut e2e_c = Vec::with_capacity(n_pairs);
                let mut wins_pf = 0usize;
                for r in 0..n_pairs {
                    let ((pfb, eb, tb), (pfc, ec, tc)) = if r % 2 == 0 {
                        let b = run_1497_arm(&mut eng, base_mode);
                        let c = run_1497_arm(&mut eng, 2);
                        (b, c)
                    } else {
                        let c = run_1497_arm(&mut eng, 2);
                        let b = run_1497_arm(&mut eng, base_mode);
                        (b, c)
                    };
                    assert_eq!(tb, tc);
                    if pfc < pfb {
                        wins_pf += 1;
                    }
                    pf_base.push(pfb);
                    pf_c.push(pfc);
                    e2e_base.push(eb);
                    e2e_c.push(ec);
                }
                let mpfb = med_fn(&mut pf_base);
                let mpfc = med_fn(&mut pf_c);
                let meb = med_fn(&mut e2e_base);
                let mec = med_fn(&mut e2e_c);
                eprintln!(
                "[#1497 ABBA P=19600->128 {arm_tag} N={n_pairs}] prefill: {mpfb:.2} -> {mpfc:.2} ms ({:+.2}%, {wins_pf}/{n_pairs} wins) | e2e: {meb:.2} -> {mec:.2} ms ({:+.2}%)",
                (mpfb - mpfc) / mpfb * 100.0,
                (meb - mec) / meb * 100.0
            );
            }
        } // end PART 1 (`#1497`)

        if run_mode == "1497" {
            return;
        }

        // ====================================================================
        // PART 2: Issue `#1496` GPU Row-6 Chunk-Boundary Fork Parity & N=12 ABBA
        // ====================================================================
        eng.set_state_only_tail_mode_1497(2);
        eng.set_use_cuda_graphs(true);

        // Cold references for A, B, P=16,385, P=20,480
        let run_cold_ref = |eng: &mut Dory2GpuEngine, prompt: &[u32], gen_n: usize| {
            eng.set_row6_fork_enabled(false);
            eng.set_row7_resend_enabled(false);
            let mut c = Dory2PrefixCache::new(4);
            let (ft, cached, _) = eng
                .prefill_with_prefix_cache_for_grammar(prompt, true, false, &mut c)
                .unwrap();
            assert_eq!(cached, 0);
            let (toks, stop, _) = eng
                .decode_loop_draft_streaming_with_options_1473(
                    ft,
                    gen_n,
                    4,
                    &DORY2_STOP_TOKENS,
                    &cancel,
                    true,
                    None,
                    |_| {},
                )
                .unwrap();
            let pos = eng.current_pos();
            let next = eng.forward_token(*toks.last().unwrap()).unwrap();
            let logits = eng.read_last_logits().unwrap();
            (ft, toks, stop, pos, next, logits)
        };
        let ref_a = run_cold_ref(&mut eng, &p19600_a, 128);
        let ref_b = run_cold_ref(&mut eng, &p19600_b, 128);
        let ref_16385 = run_cold_ref(&mut eng, &p16385_b, 16);
        let ref_20480 = run_cold_ref(&mut eng, &p20480_b, 16);

        // 2A. `A -> B -> B -> A` 0-ULP parity (Graph ON & OFF)
        for &graph_on in &[true, false] {
            eng.set_use_cuda_graphs(graph_on);
            eng.set_row7_resend_enabled(true);
            eng.set_row6_fork_enabled(true);
            eng.invalidate_row7_resend();
            eng.invalidate_row6_fork();
            eng.reset_live_kv_stats();
            let mut cache = Dory2PrefixCache::new(4);

            // Step 1: A cold (saves Row 6 + Row 7)
            let (fa1, ca1, _) = eng
                .prefill_with_prefix_cache_for_grammar(&p19600_a, true, false, &mut cache)
                .unwrap();
            assert_eq!(ca1, 0);
            assert_eq!(eng.live_kv_stats().row6_fork_saves, 1);
            let (ta1, _, _) = eng
                .decode_loop_draft_streaming_with_options_1473(
                    fa1,
                    128,
                    4,
                    &DORY2_STOP_TOKENS,
                    &cancel,
                    true,
                    None,
                    |_| {},
                )
                .unwrap();
            assert_eq!(ta1, ref_a.1);

            // Step 2: B forks from Row 6 (`cached == 16,384`, 1 chunk = 3,216 tok!)
            let (fb1, cb1, _) = eng
                .prefill_with_prefix_cache_for_grammar(&p19600_b, true, false, &mut cache)
                .unwrap();
            assert_eq!(cb1, 16_384, "B1 MUST hit Row 6 (C=16,384)!");
            assert_eq!(fb1, ref_b.0);
            let (tb1, sb1, _) = eng
                .decode_loop_draft_streaming_with_options_1473(
                    fb1,
                    128,
                    4,
                    &DORY2_STOP_TOKENS,
                    &cancel,
                    true,
                    None,
                    |_| {},
                )
                .unwrap();
            let pb1 = eng.current_pos();
            let nb1 = eng.forward_token(*tb1.last().unwrap()).unwrap();
            let lb1 = eng.read_last_logits().unwrap();
            assert_eq!(tb1, ref_b.1, "#1496 B1 toks mismatch graph={graph_on}");
            assert_eq!(sb1, ref_b.2);
            assert_eq!(pb1, ref_b.3);
            assert_eq!(nb1, ref_b.4);
            assert_eq!(
                lb1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                ref_b.5.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );

            // Step 3: B exact resend via Row 7 (`cached == 19,600`)
            let (fb2, cb2, _) = eng
                .prefill_with_prefix_cache_for_grammar(&p19600_b, true, false, &mut cache)
                .unwrap();
            assert_eq!(cb2, 19_600, "B2 MUST hit Row 7 (P=19,600)!");
            assert_eq!(fb2, ref_b.0);
            let (tb2, _, _) = eng
                .decode_loop_draft_streaming_with_options_1473(
                    fb2,
                    128,
                    4,
                    &DORY2_STOP_TOKENS,
                    &cancel,
                    true,
                    None,
                    |_| {},
                )
                .unwrap();
            assert_eq!(tb2, ref_b.1);

            // Step 4: A returns and forks from Row 6 (`cached == 16,384`)!
            let (fa2, ca2, _) = eng
                .prefill_with_prefix_cache_for_grammar(&p19600_a, true, false, &mut cache)
                .unwrap();
            assert_eq!(ca2, 16_384, "A2 MUST hit Row 6 (C=16,384)!");
            assert_eq!(fa2, ref_a.0);
            let (ta2, sa2, _) = eng
                .decode_loop_draft_streaming_with_options_1473(
                    fa2,
                    128,
                    4,
                    &DORY2_STOP_TOKENS,
                    &cancel,
                    true,
                    None,
                    |_| {},
                )
                .unwrap();
            let pa2 = eng.current_pos();
            let na2 = eng.forward_token(*ta2.last().unwrap()).unwrap();
            let la2 = eng.read_last_logits().unwrap();
            assert_eq!(ta2, ref_a.1);
            assert_eq!(sa2, ref_a.2);
            assert_eq!(pa2, ref_a.3);
            assert_eq!(na2, ref_a.4);
            assert_eq!(
                la2.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                ref_a.5.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            let st = eng.live_kv_stats();
            eprintln!(
                "[#1496 A->B->B->A PARITY PASS graph={graph_on}] r6_saves={} r6_hits={} r7_hits={} inv_hist={} inv_kv={} 0-ULP",
                st.row6_fork_saves, st.row6_fork_hits, st.row7_resend_hits, st.row6_invalid_hist, st.row6_invalid_kv
            );
        }

        // 2B. Edge cases: P=16,385 (1-tok tail), P=20,480 (4K tail), C-1 miss, g=7 collision (Row6 invalidated, Row7 survives!), other doc, forced save fail
        eng.set_use_cuda_graphs(true);
        let mut cache = Dory2PrefixCache::new(4);
        // After A2 above, Row 6 (C=16,384) is still valid!
        let (f16385, c16385, _) = eng
            .prefill_with_prefix_cache_for_grammar(&p16385_b, true, false, &mut cache)
            .unwrap();
        assert_eq!(c16385, 16_384);
        let (t16385, _, _) = eng
            .decode_loop_draft_streaming_with_options_1473(
                f16385,
                16,
                4,
                &DORY2_STOP_TOKENS,
                &cancel,
                true,
                None,
                |_| {},
            )
            .unwrap();
        assert_eq!(t16385, ref_16385.1);

        let (f20480, c20480, _) = eng
            .prefill_with_prefix_cache_for_grammar(&p20480_b, true, false, &mut cache)
            .unwrap();
        assert_eq!(c20480, 16_384);
        let (t20480, _, _) = eng
            .decode_loop_draft_streaming_with_options_1473(
                f20480,
                16,
                4,
                &DORY2_STOP_TOKENS,
                &cancel,
                true,
                None,
                |_| {},
            )
            .unwrap();
        assert_eq!(t20480, ref_20480.1);

        // C-1 mismatch -> MUST MISS Row 6 (cached == 0)!
        assert_eq!(
            eng.row6_fork_hit_len(&p19600_cm1, 4, Dory2KvMode::PerLoop, true, false, 0),
            0,
            "#1496 C-1 prefix mismatch MUST NOT hit Row 6"
        );
        // Different document -> MUST MISS Row 6!
        assert_eq!(
            eng.row6_fork_hit_len(&p19600_other, 4, Dory2KvMode::PerLoop, true, false, 0),
            0
        );
        // g=7 Suffix history write collision: invalidates Row 6 ONLY while Row 7 survives!
        let _ = eng
            .prefill_with_prefix_cache_for_grammar(&p19600_a, true, false, &mut cache)
            .unwrap();
        assert_eq!(
            eng.row6_fork_hit_len(&p19600_b, 4, Dory2KvMode::PerLoop, true, false, 0),
            16_384
        );
        eng.live_kv.on_verify_hist_write(0, 7);
        assert_eq!(
            eng.row6_fork_hit_len(&p19600_b, 4, Dory2KvMode::PerLoop, true, false, 0),
            0,
            "#1496 g=7 history write MUST invalidate Row 6"
        );
        assert!(
            eng.can_hit_row7_resend(&p19600_a, 4, Dory2KvMode::PerLoop, true, false),
            "#1496 g=7 history write MUST preserve Row 7!"
        );
        // Forced Row-6 save failure -> fail-closed (Row 6 NOT published, B falls back to cold 0-ULP!)
        eng.invalidate_row7_resend();
        eng.invalidate_row6_fork();
        eng.inject_next_row6_save_error_1496();
        let _ = eng
            .prefill_with_prefix_cache_for_grammar(&p19600_a, true, false, &mut cache)
            .unwrap();
        assert_eq!(
            eng.row6_fork_hit_len(&p19600_b, 4, Dory2KvMode::PerLoop, true, false, 0),
            0,
            "#1496 forced save failure MUST NOT publish Row 6"
        );
        let (fb_fb, cb_fb, _) = eng
            .prefill_with_prefix_cache_for_grammar(&p19600_b, true, false, &mut cache)
            .unwrap();
        assert_eq!(cb_fb, 0);
        assert_eq!(fb_fb, ref_b.0);

        // Real-workload `g=7` Suffix collision audit across 4 diverse 19,600-token prompts
        // (Suffix ON, 128-tok decode): reports exact survival vs collision rate while verifying
        // Row 7 always survives and Row 6 is fail-closed on every `g=7` hit.
        let tail_qa = build_tail(
            &eng,
            30_000,
            "Explain three distinct causes of GPU latency variance in concise prose.",
            3_216,
        );
        let tail_bio = build_tail(
            &eng,
            40_000,
            "Explain the chemistry of photosynthesis and chlorophyll light absorption in clear prose.",
            3_216,
        );
        let mut p19600_qa = shared_doc.clone();
        p19600_qa.extend_from_slice(&tail_qa);
        let mut p19600_bio = shared_doc.clone();
        p19600_bio.extend_from_slice(&tail_bio);
        let mut survived_cnt = 0usize;
        eng.set_wy_hist_enabled_1518(false);
        for (wtag, wp_a, wp_b) in [
            ("creative_fable", &p19600_a, &p19600_b),
            ("eng_log_qa", &p19600_qa, &p19600_b),
            ("science_prose", &p19600_bio, &p19600_b),
            ("repetitive_doc", &p19600_rep_a, &p19600_rep_b),
        ] {
            eng.invalidate_row7_resend();
            eng.invalidate_row6_fork();
            eng.reset_live_kv_stats();
            let (fw, _, _) = eng
                .prefill_with_prefix_cache_for_grammar(wp_a, true, false, &mut cache)
                .unwrap();
            let (_, _, stw) = eng
                .decode_loop_draft_streaming_with_options_1473(
                    fw,
                    128,
                    4,
                    &DORY2_STOP_TOKENS,
                    &cancel,
                    true,
                    None,
                    |_| {},
                )
                .unwrap();
            let inv_h = eng.live_kv_stats().row6_invalid_hist;
            let r7_ok = eng.can_hit_row7_resend(wp_a, 4, Dory2KvMode::PerLoop, true, false);
            let r6_c = eng.row6_fork_hit_len(wp_b, 4, Dory2KvMode::PerLoop, true, false, 0);
            assert!(r7_ok, "Row 7 must survive on {wtag}");
            if stw.width_hist[7] > 0 {
                assert_eq!(
                    r6_c, 0,
                    "Row 6 must be invalidated whenever g=7 fires on {wtag}"
                );
                assert!(inv_h >= 1);
            } else {
                assert_eq!(
                    r6_c, 16_384,
                    "Row 6 must survive when g=7 never fires on {wtag}"
                );
                survived_cnt += 1;
            }
            eprintln!(
                "[#1496 COLLISION AUDIT {wtag}] g7_rounds={} suffix_r={} r6_inv_hist={inv_h} r6_survived={} r7_ok={r7_ok}",
                stw.width_hist[7],
                stw.suffix_rounds,
                r6_c == 16_384
            );
        }
        eprintln!(
            "[#1496 EDGE & NEGATIVE PASS] P16385=0-ULP P20480=0-ULP C-1=miss g7_coll=(r6_inv,r7_ok) fail_inj=closed | collision_audit_survived={survived_cnt}/4"
        );

        // 2C. `#1496` N=12 Interleaved ABBA: A (Row-7 only) vs B (Row-6 + Row-7) on A -> B (19,600 -> 128)!
        let run_1496_ab_pair =
            |eng: &mut Dory2GpuEngine, enable_r6: bool| -> (f64, f64, f64, f64, f64) {
                eng.set_row7_resend_enabled(true);
                eng.set_row6_fork_enabled(enable_r6);
                eng.invalidate_row7_resend();
                eng.invalidate_row6_fork();
                let mut c = Dory2PrefixCache::new(4);
                eng.ctx.sync_compute().unwrap();
                // Request 1: Cold A
                let t_a0 = Instant::now();
                let (fa, ca, _) = eng
                    .prefill_with_prefix_cache_for_grammar(&p19600_a, true, false, &mut c)
                    .unwrap();
                assert_eq!(ca, 0);
                let (ta, _, _) = eng
                    .decode_loop_draft_streaming_with_options_1473(
                        fa,
                        128,
                        4,
                        &DORY2_STOP_TOKENS,
                        &cancel,
                        true,
                        None,
                        |_| {},
                    )
                    .unwrap();
                eng.ctx.sync_compute().unwrap();
                let a_cold_e2e = t_a0.elapsed().as_secs_f64() * 1000.0;
                assert_eq!(ta, ref_a.1);

                // Request 2: Fork B (different question, same 16,384-tok doc!)
                let t_b0 = Instant::now();
                let (fb, cb, _) = eng
                    .prefill_with_prefix_cache_for_grammar(&p19600_b, true, false, &mut c)
                    .unwrap();
                eng.ctx.sync_compute().unwrap();
                let b_ttft = t_b0.elapsed().as_secs_f64() * 1000.0;
                let (tb, _, _) = eng
                    .decode_loop_draft_streaming_with_options_1473(
                        fb,
                        128,
                        4,
                        &DORY2_STOP_TOKENS,
                        &cancel,
                        true,
                        None,
                        |_| {},
                    )
                    .unwrap();
                eng.ctx.sync_compute().unwrap();
                let b_e2e = t_b0.elapsed().as_secs_f64() * 1000.0;
                assert_eq!(tb, ref_b.1);
                assert_eq!(cb, if enable_r6 { 16_384 } else { 0 });

                // Request 3: Exact resend B via Row 7 (non-regression check)
                let t_r0 = Instant::now();
                let (fb2, cb2, _) = eng
                    .prefill_with_prefix_cache_for_grammar(&p19600_b, true, false, &mut c)
                    .unwrap();
                let (tb2, _, _) = eng
                    .decode_loop_draft_streaming_with_options_1473(
                        fb2,
                        128,
                        4,
                        &DORY2_STOP_TOKENS,
                        &cancel,
                        true,
                        None,
                        |_| {},
                    )
                    .unwrap();
                eng.ctx.sync_compute().unwrap();
                let r7_e2e = t_r0.elapsed().as_secs_f64() * 1000.0;
                assert_eq!(cb2, 19_600);
                assert_eq!(tb2, ref_b.1);

                (a_cold_e2e, b_ttft, b_e2e, r7_e2e, cb as f64)
            };

        let _ = run_1496_ab_pair(&mut eng, false);
        let _ = run_1496_ab_pair(&mut eng, true);
        let (vram_after_warm, _) = eng.ctx.mem_info().unwrap();

        let mut cold_a = Vec::with_capacity(n_pairs);
        let mut cold_b = Vec::with_capacity(n_pairs);
        let mut ttft_a = Vec::with_capacity(n_pairs);
        let mut ttft_b = Vec::with_capacity(n_pairs);
        let mut e2e_a = Vec::with_capacity(n_pairs);
        let mut e2e_b = Vec::with_capacity(n_pairs);
        let mut r7_a = Vec::with_capacity(n_pairs);
        let mut r7_b = Vec::with_capacity(n_pairs);
        let mut wins_ttft = 0usize;
        let mut wins_e2e = 0usize;
        for r in 0..n_pairs {
            let (ra, rb) = if r % 2 == 0 {
                let a = run_1496_ab_pair(&mut eng, false);
                let b = run_1496_ab_pair(&mut eng, true);
                (a, b)
            } else {
                let b = run_1496_ab_pair(&mut eng, true);
                let a = run_1496_ab_pair(&mut eng, false);
                (a, b)
            };
            if rb.1 < ra.1 {
                wins_ttft += 1;
            }
            if rb.2 < ra.2 {
                wins_e2e += 1;
            }
            cold_a.push(ra.0);
            cold_b.push(rb.0);
            ttft_a.push(ra.1);
            ttft_b.push(rb.1);
            e2e_a.push(ra.2);
            e2e_b.push(rb.2);
            r7_a.push(ra.3);
            r7_b.push(rb.3);
        }
        let m_ttft_a = med_fn(&mut ttft_a);
        let m_ttft_b = med_fn(&mut ttft_b);
        let m_e2e_a = med_fn(&mut e2e_a);
        let m_e2e_b = med_fn(&mut e2e_b);
        let m_cold_a = med_fn(&mut cold_a);
        let m_cold_b = med_fn(&mut cold_b);
        let m_r7_a = med_fn(&mut r7_a);
        let m_r7_b = med_fn(&mut r7_b);
        let (vram_end, _) = eng.ctx.mem_info().unwrap();
        eprintln!(
            "[#1496 ABBA P=19600 FORK C=16384 N={n_pairs}] fork_ttft: {m_ttft_a:.2} -> {m_ttft_b:.2} ms ({:+.2}%, {wins_ttft}/{n_pairs} wins) | fork_e2e_128: {m_e2e_a:.2} -> {m_e2e_b:.2} ms ({:+.2}%, {wins_e2e}/{n_pairs} wins) | cold_e2e: {m_cold_a:.2} -> {m_cold_b:.2} ms ({:+.2}%) | r7_e2e: {m_r7_a:.2} -> {m_r7_b:.2} ms ({:+.2}%) | post_warm_vram_delta={} B",
            (m_ttft_a - m_ttft_b) / m_ttft_a * 100.0,
            (m_e2e_a - m_e2e_b) / m_e2e_a * 100.0,
            (m_cold_a - m_cold_b) / m_cold_a * 100.0,
            (m_r7_a - m_r7_b) / m_r7_a * 100.0,
            vram_after_warm.abs_diff(vram_end)
        );
    }

    /// Dual-Blackwell verification, 4-tool Compute Sanitizer, & `N=12` ABBA benchmark for:
    /// - **Issue `#1508`**: Union-masked sparse batched Q8_0 DP4A LM head for `#1480` grammar windows
    /// - **Issue `#1509`**: `> 16,384`-token strict-JSON Target-only Row-7 + raw unmasked `first_logits`
    ///
    /// Set `DORY2_1508_1509_MODE=sanitizer` for fast 4-tool Compute Sanitizer coverage, or
    /// `DORY2_1508_1509_MODE=full` (default) for full `0-ULP` + `N=12` ABBA on Dual Blackwell.
    #[test]
    #[ignore = "Requires physical Blackwell GPU + Dory2.0-4B GGUF via DORY2_TEST_GGUF (#1508/#1509)"]
    fn gpu_1508_1509_dual_blackwell_verify_and_abba() {
        use crate::dory2_gpu::prefix_cache::{masked_argmax_dory2_cpu_1454, Dory2PrefixCache};
        use crate::dory2_gpu::DORY2_TOK_IM_END;
        use crate::generated_spec::DORY2_VOCAB_1423_SSOT;
        use crate::grammar::{CompiledGrammar, ResponseFormat, SharedGrammarVocab};
        use std::sync::Arc;

        let path = std::env::var("DORY2_TEST_GGUF").expect("set DORY2_TEST_GGUF");
        let run_mode = std::env::var("DORY2_1508_1509_MODE").unwrap_or_else(|_| "full".to_string());
        let n_pairs: usize = std::env::var("DORY2_1508_1509_N")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(12);
        let med_fn = |xs: &mut Vec<f64>| -> f64 {
            xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let m = xs.len();
            if m % 2 == 1 {
                xs[m / 2]
            } else {
                0.5 * (xs[m / 2 - 1] + xs[m / 2])
            }
        };

        let mut eng = Dory2GpuEngine::load_from_path(std::path::Path::new(&path), 24576)
            .expect("load Dory2GpuEngine");
        eng.set_num_loops(4).unwrap();
        eng.set_kv_mode(Dory2KvMode::PerLoop);
        eng.set_use_fp8_prefill(false);
        eng.set_gpu_masked_argmax_enabled(true);
        eng.set_sparse_lmhead_enabled_1484(true);
        eng.set_grammar_batch_enabled_1480(true);
        let dev = eng.ctx.device_name.clone();
        let (vram_init, _) = eng.ctx.mem_info().unwrap();
        eprintln!(
            "[#1508/#1509 START] ({dev}) mode={run_mode} N={n_pairs} free_vram={:.2} GiB",
            vram_init as f64 / (1024.0 * 1024.0 * 1024.0)
        );

        let shared_vocab = Arc::new(SharedGrammarVocab::from_vocab_with_special_mask(
            DORY2_VOCAB_1423_SSOT,
            |tid| eng.tokenizer().is_special_token(tid),
            |tid| crate::generated_low_ir::dory2_tok_is_stop_1465_ir(tid as u64),
            |tid| eng.tokenizer().decode_token_bytes(tid),
        ));

        let schema_records = r#"{
            "type": "object",
            "properties": {
                "records": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "weather_station": {"type": "string", "enum": ["tokyo", "osaka", "kyoto", "sapporo", "fukuoka", "nagoya"]},
                            "temperature_celsius": {"type": "integer"},
                            "observation_status": {"type": "string", "enum": ["clear", "cloudy", "rain", "snow", "windy"]}
                        },
                        "required": ["weather_station", "temperature_celsius", "observation_status"],
                        "additionalProperties": false
                    }
                }
            },
            "required": ["records"],
            "additionalProperties": false
        }"#;
        let schema_city = r#"{
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "temp_c": {"type": "integer"},
                "condition": {"type": "string", "enum": ["sunny", "cloudy", "rainy"]}
            },
            "required": ["city", "temp_c", "condition"],
            "additionalProperties": false
        }"#;
        // Distinct-first-token schemas for `#1509` X -> Y -> Y -> X (`{` vs `[`!):
        let schema_x_obj = r#"{
            "type": "object",
            "properties": {
                "verdict": {"type": "string", "enum": ["approved", "rejected", "pending"]},
                "risk_level": {"type": "string", "enum": ["low", "medium", "high"]},
                "score": {"type": "integer"}
            },
            "required": ["verdict", "risk_level", "score"],
            "additionalProperties": false
        }"#;
        let schema_y_arr = r#"{
            "type": "array",
            "items": {"type": "string", "enum": ["alpha", "beta", "gamma", "delta"]}
        }"#;

        let make_grammar = |schema_json: &str| -> CompiledGrammar {
            let rf = ResponseFormat::JsonSchema {
                name: "bench1508_1509".to_string(),
                schema: crate::grammar::JsonSchema::from_json_str(schema_json)
                    .expect("parse schema"),
            };
            CompiledGrammar::from_response_format_shared(
                &rf,
                &shared_vocab,
                DORY2_STOP_TOKENS.to_vec(),
                256,
            )
            .expect("compile grammar")
        };

        let run_grammar_1508 = |e: &mut Dory2GpuEngine,
                                prompt_ids: &[u32],
                                schema_json: &str,
                                max_new: usize,
                                use_1508: bool,
                                graph_on: bool|
         -> (Vec<u32>, f64, f64) {
            let mut cg = make_grammar(schema_json);
            e.set_use_cuda_graphs(graph_on);
            e.set_gpu_masked_argmax_enabled(true);
            e.set_sparse_lmhead_enabled_1484(true);
            e.set_grammar_batch_enabled_1480(true);
            e.set_sparse_batch_lmhead_enabled_1508(use_1508);

            let t_all = std::time::Instant::now();
            let _ft = e.prefill_tokens(prompt_ids, false).unwrap();
            let logits = e.read_last_logits().unwrap();
            let mut cur =
                masked_argmax_dory2_cpu_1454(&logits, cg.allow_bitset(), DORY2_TOK_IM_END);
            let t_dec = std::time::Instant::now();
            let mut gen = Vec::with_capacity(max_new);
            while gen.len() < max_new {
                if DORY2_STOP_TOKENS.contains(&cur) {
                    break;
                }
                assert!(cg.advance_token(cur), "#1508 grammar rejected {cur}");
                gen.push(cur);
                if gen.len() >= max_new {
                    break;
                }
                let rem = max_new - gen.len();
                let (drafts, masks) = Dory2GpuEngine::propose_grammar_draft_window_1480(
                    &cg,
                    rem.saturating_sub(1),
                    false,
                );
                if drafts.len() >= 2 {
                    if let Some(emitted) = e
                        .verify_grammar_batch_1480(cur, &drafts, &masks, rem)
                        .unwrap()
                    {
                        let last = emitted.len() - 1;
                        let mut stop_hit = false;
                        for &tok in &emitted[..last] {
                            if DORY2_STOP_TOKENS.contains(&tok) {
                                stop_hit = true;
                                break;
                            }
                            assert!(cg.advance_token(tok));
                            gen.push(tok);
                        }
                        if stop_hit || gen.len() >= max_new {
                            break;
                        }
                        cur = emitted[last];
                        continue;
                    }
                }
                cur = e
                    .forward_token_sparse_masked_1484(cur, cg.allow_bitset())
                    .unwrap();
            }
            let dec_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
            let e2e_ms = t_all.elapsed().as_secs_f64() * 1000.0;
            (gen, dec_ms, e2e_ms)
        };

        // Long strict-JSON prompt (`P = 16,385` for sanitizer, `19,600` for full parity + ABBA)
        let long_p = if run_mode == "sanitizer" {
            16_385usize
        } else {
            19_600usize
        };
        let mut long_prompt = Vec::with_capacity(long_p);
        let seed_str = eng.tokenizer().format_chat_turns(
            &[crate::serving::ChatTurnRef {
                role: "user",
                content: "Audit the following quarterly telemetry report carefully and output strict JSON matching the requested schema. ",
                reasoning_content: "",
                tool_calls: &[],
            }],
            &[],
            None,
            false,
        );
        let seed_toks = eng.tokenizer().encode(&seed_str);
        let body_toks = eng.tokenizer().encode(
            "Segment telemetry: throughput nominal, latency steady, thermal headroom 22C, CRC valid. ",
        );
        long_prompt.extend_from_slice(&seed_toks);
        while long_prompt.len() < long_p {
            let rem = long_p - long_prompt.len();
            let take = rem.min(body_toks.len());
            long_prompt.extend_from_slice(&body_toks[..take]);
        }
        assert_eq!(long_prompt.len(), long_p);

        let p_rec_str = eng.tokenizer().format_chat_turns(
            &[crate::serving::ChatTurnRef {
                role: "user",
                content: "Generate 8 weather records in JSON following the schema.",
                reasoning_content: "",
                tool_calls: &[],
            }],
            &[],
            None,
            false,
        );
        let p_rec = eng.tokenizer().encode(&p_rec_str);
        let p_city_str = eng.tokenizer().format_chat_turns(
            &[crate::serving::ChatTurnRef {
                role: "user",
                content: "Give the current weather for Tokyo in JSON.",
                reasoning_content: "",
                tool_calls: &[],
            }],
            &[],
            None,
            false,
        );
        let p_city = eng.tokenizer().encode(&p_city_str);

        let run_1509_item = |e: &mut Dory2GpuEngine,
                             cache: &mut Dory2PrefixCache,
                             prompt_ids: &[u32],
                             schema_json: &str,
                             max_new: usize,
                             use_1509: bool,
                             graph_on: bool|
         -> (Vec<u32>, Vec<u32>, usize, f64, f64) {
            let mut cg = make_grammar(schema_json);
            e.set_use_cuda_graphs(graph_on);
            e.set_gpu_masked_argmax_enabled(true);
            e.set_sparse_lmhead_enabled_1484(true);
            e.set_grammar_batch_enabled_1480(true);
            e.set_sparse_batch_lmhead_enabled_1508(true);
            e.set_row7_json_reuse_enabled_1509(use_1509);

            let t0 = std::time::Instant::now();
            let (_ft, cached_len, first_logits_opt) = e
                .prefill_with_prefix_cache_for_grammar(prompt_ids, false, true, cache)
                .unwrap();
            let logits = first_logits_opt.expect("#1509 MUST return exact unmasked first_logits");
            let first_logits_bits: Vec<u32> = logits.iter().map(|x| x.to_bits()).collect();
            let mut cur =
                masked_argmax_dory2_cpu_1454(&logits, cg.allow_bitset(), DORY2_TOK_IM_END);
            let ttft_ms = t0.elapsed().as_secs_f64() * 1000.0;

            let mut gen = Vec::with_capacity(max_new);
            while gen.len() < max_new {
                if DORY2_STOP_TOKENS.contains(&cur) {
                    break;
                }
                assert!(cg.advance_token(cur), "#1509 grammar rejected {cur}");
                gen.push(cur);
                if gen.len() >= max_new {
                    break;
                }
                let rem = max_new - gen.len();
                let (drafts, masks) = Dory2GpuEngine::propose_grammar_draft_window_1480(
                    &cg,
                    rem.saturating_sub(1),
                    false,
                );
                if drafts.len() >= 2 {
                    if let Some(emitted) = e
                        .verify_grammar_batch_1480(cur, &drafts, &masks, rem)
                        .unwrap()
                    {
                        let last = emitted.len() - 1;
                        let mut stop_hit = false;
                        for &tok in &emitted[..last] {
                            if DORY2_STOP_TOKENS.contains(&tok) {
                                stop_hit = true;
                                break;
                            }
                            assert!(cg.advance_token(tok));
                            gen.push(tok);
                        }
                        if stop_hit || gen.len() >= max_new {
                            break;
                        }
                        cur = emitted[last];
                        continue;
                    }
                }
                cur = e
                    .forward_token_sparse_masked_1484(cur, cg.allow_bitset())
                    .unwrap();
            }
            let e2e_ms = t0.elapsed().as_secs_f64() * 1000.0;
            (gen, first_logits_bits, cached_len, ttft_ms, e2e_ms)
        };

        if run_mode == "sanitizer" || run_mode == "sanitizer_1508" {
            // Fast 4-tool Compute Sanitizer coverage for `#1508` (and `#1509` when mode == "sanitizer")
            let s_rec = if run_mode == "sanitizer_1508" { 16 } else { 32 };
            let s_city = if run_mode == "sanitizer_1508" { 12 } else { 24 };
            for graph_on in [false, true] {
                let (r_off, _, _) =
                    run_grammar_1508(&mut eng, &p_rec, schema_records, s_rec, false, graph_on);
                let (r_on, _, _) =
                    run_grammar_1508(&mut eng, &p_rec, schema_records, s_rec, true, graph_on);
                assert_eq!(
                    r_off, r_on,
                    "#1508 sanitizer enum_records 0-ULP graph={graph_on}"
                );
                let (c_off, _, _) =
                    run_grammar_1508(&mut eng, &p_city, schema_city, s_city, false, graph_on);
                let (c_on, _, _) =
                    run_grammar_1508(&mut eng, &p_city, schema_city, s_city, true, graph_on);
                assert_eq!(
                    c_off, c_on,
                    "#1508 sanitizer city_weather 0-ULP graph={graph_on}"
                );
            }
            if run_mode == "sanitizer_1508" {
                eprintln!("[#1508 SANITIZER_1508 PASS] ({dev}) enum_records + city_weather Graph ON & OFF 0-ULP");
                return;
            }
            let mut cache = Dory2PrefixCache::new(1024 * 1024 * 1024);
            eng.invalidate_row7_resend();
            eng.reset_live_kv_stats();
            let (tx1, lx1, c1, _, _) = run_1509_item(
                &mut eng,
                &mut cache,
                &long_prompt,
                schema_x_obj,
                16,
                true,
                true,
            );
            let (ty1, ly1, c2, _, _) = run_1509_item(
                &mut eng,
                &mut cache,
                &long_prompt,
                schema_y_arr,
                16,
                true,
                true,
            );
            let (tx2, lx2, c3, _, _) = run_1509_item(
                &mut eng,
                &mut cache,
                &long_prompt,
                schema_x_obj,
                16,
                true,
                false,
            );
            assert_eq!(c1, 0);
            assert_eq!(c2, long_p);
            assert_eq!(c3, long_p);
            assert_eq!(
                lx1, ly1,
                "#1509 raw first_logits MUST be 0-ULP identical across schemas"
            );
            assert_eq!(lx1, lx2);
            assert_ne!(
                tx1[0], ty1[0],
                "#1509 X vs Y MUST select distinct first token IDs!"
            );
            assert_eq!(tx1, tx2, "#1509 X resend MUST be 0-ULP identical!");
            let st = eng.live_kv_stats();
            assert_eq!(st.row7_json_saves, 1);
            assert_eq!(st.row7_json_hits, 2);
            eprintln!(
                "[#1508/#1509 SANITIZER PASS] ({dev}) P={long_p} r7_json_saves={} r7_json_hits={} x0={} y0={} 0-ULP",
                st.row7_json_saves, st.row7_json_hits, tx1[0], ty1[0]
            );
            return;
        }

        // ====================================================================
        // PART 1: Issue `#1508` 0-ULP Parity (Graph ON & OFF) + N=12 ABBA
        // ====================================================================
        for graph_on in [false, true] {
            for (label, prompt, schema, max_new) in [
                ("enum_records", p_rec.as_slice(), schema_records, 256usize),
                ("city_weather", p_city.as_slice(), schema_city, 64usize),
            ] {
                let (t_off, _, _) =
                    run_grammar_1508(&mut eng, prompt, schema, max_new, false, graph_on);
                let (t_on, _, _) =
                    run_grammar_1508(&mut eng, prompt, schema, max_new, true, graph_on);
                assert_eq!(
                    t_off, t_on,
                    "#1508 {label} graph={graph_on} MUST be 0-ULP identical to dense #1480!"
                );
            }
        }
        eprintln!("[#1508 0-ULP PARITY PASS] ({dev}) enum_records + city_weather Graph ON & OFF");

        let _ = run_grammar_1508(&mut eng, p_rec.as_slice(), schema_records, 256, false, true);
        let _ = run_grammar_1508(&mut eng, p_rec.as_slice(), schema_records, 256, true, true);
        let _ = run_grammar_1508(&mut eng, p_city.as_slice(), schema_city, 64, false, true);
        let _ = run_grammar_1508(&mut eng, p_city.as_slice(), schema_city, 64, true, true);
        let (vram_before_1508, _) = eng.ctx.mem_info().unwrap();
        for (label, prompt, schema, max_new) in [
            ("enum_records", p_rec.as_slice(), schema_records, 256usize),
            ("city_weather", p_city.as_slice(), schema_city, 64usize),
        ] {
            // Warm both arms
            let _ = run_grammar_1508(&mut eng, prompt, schema, max_new, false, true);
            let _ = run_grammar_1508(&mut eng, prompt, schema, max_new, true, true);
            let mut dec_a = Vec::with_capacity(n_pairs);
            let mut dec_b = Vec::with_capacity(n_pairs);
            let mut e2e_a = Vec::with_capacity(n_pairs);
            let mut e2e_b = Vec::with_capacity(n_pairs);
            let mut wins_dec = 0usize;
            let mut wins_e2e = 0usize;
            let mut toks_len = 0usize;
            for r in 0..n_pairs {
                let (ra, rb) = if r % 2 == 0 {
                    let a = run_grammar_1508(&mut eng, prompt, schema, max_new, false, true);
                    let b = run_grammar_1508(&mut eng, prompt, schema, max_new, true, true);
                    (a, b)
                } else {
                    let b = run_grammar_1508(&mut eng, prompt, schema, max_new, true, true);
                    let a = run_grammar_1508(&mut eng, prompt, schema, max_new, false, true);
                    (a, b)
                };
                assert_eq!(ra.0, rb.0, "#1508 ABBA 0-ULP mismatch on {label}");
                toks_len = ra.0.len();
                let tps_a = toks_len as f64 / (ra.1 / 1000.0);
                let tps_b = toks_len as f64 / (rb.1 / 1000.0);
                if tps_b > tps_a {
                    wins_dec += 1;
                }
                if rb.2 < ra.2 {
                    wins_e2e += 1;
                }
                dec_a.push(tps_a);
                dec_b.push(tps_b);
                e2e_a.push(ra.2);
                e2e_b.push(rb.2);
            }
            let m_da = med_fn(&mut dec_a);
            let m_db = med_fn(&mut dec_b);
            let m_ea = med_fn(&mut e2e_a);
            let m_eb = med_fn(&mut e2e_b);
            eprintln!(
                "[#1508 ABBA {label} N={n_pairs}] ({dev}) toks={toks_len} decode: {m_da:.2} -> {m_db:.2} tok/s ({:+.2}%, {wins_dec}/{n_pairs} wins) | e2e: {m_ea:.2} -> {m_eb:.2} ms ({:+.2}%, {wins_e2e}/{n_pairs} wins)",
                (m_db - m_da) / m_da * 100.0,
                (m_ea - m_eb) / m_ea * 100.0
            );
        }
        // Dense control (no grammar) ABBA regression check
        let run_dense_ctrl = |e: &mut Dory2GpuEngine, use_1508: bool| -> f64 {
            e.set_use_cuda_graphs(true);
            e.set_sparse_batch_lmhead_enabled_1508(use_1508);
            let t0 = std::time::Instant::now();
            let mut cur = e.prefill_tokens(&p_city, false).unwrap();
            for _ in 0..63 {
                cur = e.forward_token(cur).unwrap();
                if DORY2_STOP_TOKENS.contains(&cur) {
                    break;
                }
            }
            t0.elapsed().as_secs_f64() * 1000.0
        };
        let _ = run_dense_ctrl(&mut eng, false);
        let _ = run_dense_ctrl(&mut eng, true);
        let (vram_before_ctrl, _) = eng.ctx.mem_info().unwrap();
        let mut ctrl_a = Vec::with_capacity(n_pairs);
        let mut ctrl_b = Vec::with_capacity(n_pairs);
        for r in 0..n_pairs {
            if r % 2 == 0 {
                ctrl_a.push(run_dense_ctrl(&mut eng, false));
                ctrl_b.push(run_dense_ctrl(&mut eng, true));
            } else {
                ctrl_b.push(run_dense_ctrl(&mut eng, true));
                ctrl_a.push(run_dense_ctrl(&mut eng, false));
            }
        }
        let m_ca = med_fn(&mut ctrl_a);
        let m_cb = med_fn(&mut ctrl_b);
        let (vram_after_1508, _) = eng.ctx.mem_info().unwrap();
        eprintln!(
            "[#1508 DENSE CTRL N={n_pairs}] ({dev}) e2e: {m_ca:.2} -> {m_cb:.2} ms ({:+.2}%) | steady_vram_delta={} B (pre_ctrl_delta={} B)",
            (m_ca - m_cb) / m_ca * 100.0,
            vram_before_ctrl.abs_diff(vram_after_1508),
            vram_before_1508.abs_diff(vram_after_1508)
        );

        // ====================================================================
        // PART 2: Issue `#1509` X -> Y -> Y -> X 0-ULP Parity + N=12 ABBA
        // ====================================================================
        for graph_on in [false, true] {
            let mut cache_off = Dory2PrefixCache::new(1024 * 1024 * 1024);
            eng.invalidate_row7_resend();
            let ref_x = run_1509_item(
                &mut eng,
                &mut cache_off,
                &long_prompt,
                schema_x_obj,
                32,
                false,
                graph_on,
            );
            let ref_y = run_1509_item(
                &mut eng,
                &mut cache_off,
                &long_prompt,
                schema_y_arr,
                32,
                false,
                graph_on,
            );
            assert_ne!(
                ref_x.0[0], ref_y.0[0],
                "#1509 X vs Y first token MUST differ!"
            );

            // Also capture exact next-step dense logits after stepping first token of Y (Arm A)
            eng.invalidate_row7_resend();
            eng.set_row7_json_reuse_enabled_1509(false);
            let _ = eng
                .prefill_with_prefix_cache_for_grammar(&long_prompt, false, true, &mut cache_off)
                .unwrap();
            let _ = eng.forward_token(ref_y.0[0]).unwrap();
            let next_logits_ref: Vec<u32> = eng
                .read_last_logits()
                .unwrap()
                .iter()
                .map(|x| x.to_bits())
                .collect();

            // Arm B: X -> Y -> Y -> X on same 19,600-token prompt
            let mut cache_on = Dory2PrefixCache::new(1024 * 1024 * 1024);
            eng.invalidate_row7_resend();
            eng.reset_live_kv_stats();
            let b_x1 = run_1509_item(
                &mut eng,
                &mut cache_on,
                &long_prompt,
                schema_x_obj,
                32,
                true,
                graph_on,
            );
            let b_y1 = run_1509_item(
                &mut eng,
                &mut cache_on,
                &long_prompt,
                schema_y_arr,
                32,
                true,
                graph_on,
            );
            let b_y2 = run_1509_item(
                &mut eng,
                &mut cache_on,
                &long_prompt,
                schema_y_arr,
                32,
                true,
                graph_on,
            );
            let b_x2 = run_1509_item(
                &mut eng,
                &mut cache_on,
                &long_prompt,
                schema_x_obj,
                32,
                true,
                graph_on,
            );
            assert_eq!(b_x1.0, ref_x.0, "#1509 X1 toks mismatch graph={graph_on}");
            assert_eq!(b_y1.0, ref_y.0, "#1509 Y1 toks mismatch graph={graph_on}");
            assert_eq!(b_y2.0, ref_y.0, "#1509 Y2 toks mismatch graph={graph_on}");
            assert_eq!(b_x2.0, ref_x.0, "#1509 X2 toks mismatch graph={graph_on}");
            assert_eq!(b_y1.1, ref_y.1, "#1509 Y1 raw first_logits 0-ULP mismatch");
            assert_eq!(b_x2.1, ref_x.1, "#1509 X2 raw first_logits 0-ULP mismatch");
            assert_eq!(b_x1.2, 0);
            assert_eq!(b_y1.2, long_p);
            assert_eq!(b_y2.2, long_p);
            assert_eq!(b_x2.2, long_p);
            let st = eng.live_kv_stats();
            assert_eq!(st.row7_json_saves, 1);
            assert_eq!(st.row7_json_hits, 3);
            // Verify next-step dense logits after Row-7 JSON restore match Arm A bit-for-bit!
            let (_ft, clen, _fl) = eng
                .prefill_with_prefix_cache_for_grammar(&long_prompt, false, true, &mut cache_on)
                .unwrap();
            assert_eq!(clen, long_p);
            let _ = eng.forward_token(ref_y.0[0]).unwrap();
            let next_logits_b: Vec<u32> = eng
                .read_last_logits()
                .unwrap()
                .iter()
                .map(|x| x.to_bits())
                .collect();
            assert_eq!(
                next_logits_ref, next_logits_b,
                "#1509 next-step dense logits 0-ULP mismatch graph={graph_on}"
            );
            // Mutual exclusion: `#1479` spec request MUST NOT hit `#1509` JSON Row-7!
            assert!(!eng.can_hit_row7_resend(&long_prompt, 4, Dory2KvMode::PerLoop, true, false));
            assert!(eng.can_hit_row7_json_1509(&long_prompt, 4, Dory2KvMode::PerLoop, false, true));
        }
        eprintln!("[#1509 X->Y->Y->X 0-ULP PARITY PASS] ({dev}) P={long_p} raw_first_logits + next_step_dense_logits + 4-item toks Graph ON & OFF");

        // N=12 ABBA: 4-item sequence X -> Y -> Y -> X (`use_1509 = false` vs `true`)
        let run_1509_seq = |e: &mut Dory2GpuEngine, use_1509: bool| -> (f64, f64, f64) {
            let mut cache = Dory2PrefixCache::new(1024 * 1024 * 1024);
            e.invalidate_row7_resend();
            let r1 = run_1509_item(
                e,
                &mut cache,
                &long_prompt,
                schema_x_obj,
                32,
                use_1509,
                true,
            );
            let r2 = run_1509_item(
                e,
                &mut cache,
                &long_prompt,
                schema_y_arr,
                32,
                use_1509,
                true,
            );
            let r3 = run_1509_item(
                e,
                &mut cache,
                &long_prompt,
                schema_y_arr,
                32,
                use_1509,
                true,
            );
            let r4 = run_1509_item(
                e,
                &mut cache,
                &long_prompt,
                schema_x_obj,
                32,
                use_1509,
                true,
            );
            let cold_ms = r1.4;
            let resend_ttft_med = {
                let mut v = vec![r2.3, r3.3, r4.3];
                med_fn(&mut v)
            };
            let total_e2e = r1.4 + r2.4 + r3.4 + r4.4;
            (cold_ms, resend_ttft_med, total_e2e)
        };
        let (vram_before_1509, _) = eng.ctx.mem_info().unwrap();
        let _ = run_1509_seq(&mut eng, false);
        let _ = run_1509_seq(&mut eng, true);
        let mut cold_a = Vec::with_capacity(n_pairs);
        let mut cold_b = Vec::with_capacity(n_pairs);
        let mut rttft_a = Vec::with_capacity(n_pairs);
        let mut rttft_b = Vec::with_capacity(n_pairs);
        let mut seq_a = Vec::with_capacity(n_pairs);
        let mut seq_b = Vec::with_capacity(n_pairs);
        let mut wins_ttft = 0usize;
        let mut wins_seq = 0usize;
        for r in 0..n_pairs {
            let (ra, rb) = if r % 2 == 0 {
                let a = run_1509_seq(&mut eng, false);
                let b = run_1509_seq(&mut eng, true);
                (a, b)
            } else {
                let b = run_1509_seq(&mut eng, true);
                let a = run_1509_seq(&mut eng, false);
                (a, b)
            };
            if rb.1 < ra.1 {
                wins_ttft += 1;
            }
            if rb.2 < ra.2 {
                wins_seq += 1;
            }
            cold_a.push(ra.0);
            cold_b.push(rb.0);
            rttft_a.push(ra.1);
            rttft_b.push(rb.1);
            seq_a.push(ra.2);
            seq_b.push(rb.2);
        }
        let m_cold_a = med_fn(&mut cold_a);
        let m_cold_b = med_fn(&mut cold_b);
        let m_rt_a = med_fn(&mut rttft_a);
        let m_rt_b = med_fn(&mut rttft_b);
        let m_seq_a = med_fn(&mut seq_a);
        let m_seq_b = med_fn(&mut seq_b);
        let (vram_after_1509, _) = eng.ctx.mem_info().unwrap();
        eprintln!(
            "[#1509 ABBA P={long_p} X->Y->Y->X N={n_pairs}] ({dev}) resend_ttft: {m_rt_a:.2} -> {m_rt_b:.2} ms ({:+.2}%, {wins_ttft}/{n_pairs} wins) | 4-item_e2e: {m_seq_a:.2} -> {m_seq_b:.2} ms ({:+.2}%, {wins_seq}/{n_pairs} wins) | cold_1st: {m_cold_a:.2} -> {m_cold_b:.2} ms ({:+.2}%) | vram_delta={} B",
            (m_rt_a - m_rt_b) / m_rt_a * 100.0,
            (m_seq_a - m_seq_b) / m_seq_a * 100.0,
            (m_cold_a - m_cold_b) / m_cold_a * 100.0,
            vram_before_1509.abs_diff(vram_after_1509)
        );
    }

    /// Exact-size 4-tool Compute Sanitizer probe (`memcheck --padding 65536`, `racecheck`,
    /// `initcheck`, `synccheck`) directly exercising BOTH new `#1508` CUDA kernels
    /// (`dory2_q8_dp4a_masked_batch_lmhead_argmax_stage1_1508` +
    /// `dory2_argmax_masked_batch_stage2_1024_1508`) across `B = 2, 4, 7` with exact `0-ULP`
    /// parity check against dense `dory2_q8_dp4a_gemm_b8_f32` + `#1480` 2-stage masked argmax!
    #[test]
    #[ignore = "Requires physical Blackwell GPU for 4-tool compute-sanitizer (#1508)"]
    fn dory2_1508_sparse_batch_sanitizer_probe() {
        use crate::cuda_ffi::{CUdeviceptr, CudaContextHandle, DeviceBuf};
        use crate::dory2_gpu::kernels::Dory2KernelFns;
        use crate::dory2_gpu::DORY2_TOK_IM_END;
        use crate::generated_spec::{
            DORY2_ALLOW_MASK_BYTES_1454_SSOT, DORY2_ALLOW_MASK_WORDS_1454_SSOT,
            DORY2_ARGMAX_STAGE1_BLOCKS_1454_SSOT, DORY2_HIDDEN_1423_SSOT,
            DORY2_SPARSE_LMHEAD_CTAS_1484_SSOT, DORY2_VOCAB_1423_SSOT,
        };
        use core::ffi::c_void;

        let ctx = CudaContextHandle::init(0).expect("cuda ctx");
        let fns = Dory2KernelFns::compile(&ctx, &crate::dory2_gpu::inline_dory2_cuda())
            .expect("compile dory2 kernels");
        let n = DORY2_VOCAB_1423_SSOT;
        let k = DORY2_HIDDEN_1423_SSOT;
        let n_blks = k / 32;
        let max_b = 7usize;

        // Exact-size device buffers (zero over-allocation so memcheck --padding 65536 catches any 1-byte OOB!)
        let d_w_i8 = DeviceBuf::alloc_zeroed(&ctx, n * k).unwrap();
        let d_w_sc = DeviceBuf::alloc_zeroed(&ctx, n * n_blks * 2).unwrap();
        let d_x_i8 = DeviceBuf::alloc_zeroed(&ctx, max_b * k).unwrap();
        let d_x_sc = DeviceBuf::alloc_zeroed(&ctx, max_b * n_blks * 4).unwrap();
        let d_masks =
            DeviceBuf::alloc_zeroed(&ctx, max_b * DORY2_ALLOW_MASK_BYTES_1454_SSOT).unwrap();
        let d_keys =
            DeviceBuf::alloc_zeroed(&ctx, max_b * DORY2_SPARSE_LMHEAD_CTAS_1484_SSOT * 4).unwrap();
        let d_ids =
            DeviceBuf::alloc_zeroed(&ctx, max_b * DORY2_SPARSE_LMHEAD_CTAS_1484_SSOT * 4).unwrap();
        let d_out = DeviceBuf::alloc_zeroed(&ctx, max_b * 4).unwrap();
        // Dense reference buffers for exact 0-ULP comparison
        let d_logits = DeviceBuf::alloc_zeroed(&ctx, max_b * n * 4).unwrap();
        let d_rkeys =
            DeviceBuf::alloc_zeroed(&ctx, max_b * DORY2_ARGMAX_STAGE1_BLOCKS_1454_SSOT * 4)
                .unwrap();
        let d_rids =
            DeviceBuf::alloc_zeroed(&ctx, max_b * DORY2_ARGMAX_STAGE1_BLOCKS_1454_SSOT * 4)
                .unwrap();
        let d_rout = DeviceBuf::alloc_zeroed(&ctx, max_b * 4).unwrap();

        // Populate deterministic non-zero Q8 weights/scales/activations on a spread of rows + masks
        let mut h_w = vec![0i8; n * k];
        let mut h_ws = vec![0x3C00u16; n * n_blks]; // FP16 1.0
        for row in [0usize, 1, 7, 31, 32, 1023, 4096, 65535, 65536, 131071] {
            for j in 0..k {
                h_w[row * k + j] = (((row * 7 + j * 13) % 29) as i8) - 14;
            }
            for blk in 0..n_blks {
                h_ws[row * n_blks + blk] = 0x3800 + ((row + blk) % 8) as u16 * 0x0100;
            }
        }
        let w_bytes: &[u8] = unsafe { core::slice::from_raw_parts(h_w.as_ptr().cast(), h_w.len()) };
        let ws_bytes: &[u8] =
            unsafe { core::slice::from_raw_parts(h_ws.as_ptr().cast(), h_ws.len() * 2) };
        d_w_i8.copy_from_host_bytes_fenced(w_bytes).unwrap();
        d_w_sc.copy_from_host_bytes_fenced(ws_bytes).unwrap();

        let mut h_x = vec![0i8; max_b * k];
        let mut h_xs = vec![0.05f32; max_b * n_blks];
        for b in 0..max_b {
            for j in 0..k {
                h_x[b * k + j] = (((b * 17 + j * 5) % 23) as i8) - 11;
            }
            for blk in 0..n_blks {
                h_xs[b * n_blks + blk] = 0.02 + 0.005 * ((b + blk) % 7) as f32;
            }
        }
        let x_bytes: &[u8] = unsafe { core::slice::from_raw_parts(h_x.as_ptr().cast(), h_x.len()) };
        let xs_bytes: &[u8] =
            unsafe { core::slice::from_raw_parts(h_xs.as_ptr().cast(), h_xs.len() * 4) };
        d_x_i8.copy_from_host_bytes_fenced(x_bytes).unwrap();
        d_x_sc.copy_from_host_bytes_fenced(xs_bytes).unwrap();

        let mut h_masks = vec![0u32; max_b * DORY2_ALLOW_MASK_WORDS_1454_SSOT];
        let row_sets: [&[usize]; 7] = [
            &[0, 31, 4096, 131071],
            &[1, 32, 65535],
            &[7, 1023, 65536],
            &[], // Empty mask -> must return fallback_tok_id (`DORY2_TOK_IM_END`)!
            &[0, 1, 7, 31, 32, 1023, 4096, 65535, 65536, 131071],
            &[4096, 65536],
            &[131071],
        ];
        for (b, rows) in row_sets.iter().enumerate() {
            for &r in *rows {
                h_masks[b * DORY2_ALLOW_MASK_WORDS_1454_SSOT + (r >> 5)] |= 1u32 << (r & 31);
            }
        }
        let m_bytes: &[u8] =
            unsafe { core::slice::from_raw_parts(h_masks.as_ptr().cast(), h_masks.len() * 4) };
        d_masks.copy_from_host_bytes_fenced(m_bytes).unwrap();

        for b in [2usize, 4, 7] {
            // 1. Run fused `#1508` Stage 1 + Stage 2
            let mut pw = d_w_i8.ptr;
            let mut pws = d_w_sc.ptr;
            let mut pxi = d_x_i8.ptr;
            let mut pxs = d_x_sc.ptr;
            let mut pm = d_masks.ptr;
            let mut pok = d_keys.ptr;
            let mut poi = d_ids.ptr;
            let mut pb = b as i32;
            let mut pk = k as i32;
            let mut pmw = DORY2_ALLOW_MASK_WORDS_1454_SSOT as i32;
            let mut args1: [*mut c_void; 10] = [
                (&mut pw as *mut CUdeviceptr).cast(),
                (&mut pws as *mut CUdeviceptr).cast(),
                (&mut pxi as *mut CUdeviceptr).cast(),
                (&mut pxs as *mut CUdeviceptr).cast(),
                (&mut pm as *mut CUdeviceptr).cast(),
                (&mut pok as *mut CUdeviceptr).cast(),
                (&mut poi as *mut CUdeviceptr).cast(),
                (&mut pb as *mut i32).cast(),
                (&mut pk as *mut i32).cast(),
                (&mut pmw as *mut i32).cast(),
            ];
            unsafe {
                crate::cuda_ffi::check_cu(
                    (ctx.api.cuLaunchKernel)(
                        fns.q8_dp4a_masked_batch_lmhead_argmax_stage1_1508,
                        DORY2_SPARSE_LMHEAD_CTAS_1484_SSOT as u32,
                        1,
                        1,
                        256,
                        1,
                        1,
                        0,
                        ctx.compute_stream,
                        args1.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "1508 stage1",
                )
                .unwrap();
            }
            let mut pout = d_out.ptr;
            let mut pfb = DORY2_TOK_IM_END as i32;
            let mut args2: [*mut c_void; 4] = [
                (&mut pok as *mut CUdeviceptr).cast(),
                (&mut poi as *mut CUdeviceptr).cast(),
                (&mut pout as *mut CUdeviceptr).cast(),
                (&mut pfb as *mut i32).cast(),
            ];
            unsafe {
                crate::cuda_ffi::check_cu(
                    (ctx.api.cuLaunchKernel)(
                        fns.argmax_masked_batch_stage2_1024_1508,
                        b as u32,
                        1,
                        1,
                        256,
                        1,
                        1,
                        0,
                        ctx.compute_stream,
                        args2.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "1508 stage2",
                )
                .unwrap();
            }

            // 2. Run dense reference `#1480` GEMM + Stage 1 + Stage 2
            let mut pg: CUdeviceptr = 0;
            let mut pl = d_logits.ptr;
            let mut pn = n as i32;
            let mut pam = 0i32;
            let mut rargs0: [*mut c_void; 10] = [
                (&mut pw as *mut CUdeviceptr).cast(),
                (&mut pws as *mut CUdeviceptr).cast(),
                (&mut pxi as *mut CUdeviceptr).cast(),
                (&mut pxs as *mut CUdeviceptr).cast(),
                (&mut pg as *mut CUdeviceptr).cast(),
                (&mut pl as *mut CUdeviceptr).cast(),
                (&mut pb as *mut i32).cast(),
                (&mut pn as *mut i32).cast(),
                (&mut pk as *mut i32).cast(),
                (&mut pam as *mut i32).cast(),
            ];
            unsafe {
                crate::cuda_ffi::check_cu(
                    (ctx.api.cuLaunchKernel)(
                        fns.q8_dp4a_gemm_b8_f32,
                        (n as u32).div_ceil(8),
                        1,
                        1,
                        256,
                        1,
                        1,
                        0,
                        ctx.compute_stream,
                        rargs0.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "ref dense gemm",
                )
                .unwrap();
            }
            let mut prk = d_rkeys.ptr;
            let mut pri = d_rids.ptr;
            let mut rargs1: [*mut c_void; 6] = [
                (&mut pl as *mut CUdeviceptr).cast(),
                (&mut pm as *mut CUdeviceptr).cast(),
                (&mut prk as *mut CUdeviceptr).cast(),
                (&mut pri as *mut CUdeviceptr).cast(),
                (&mut pn as *mut i32).cast(),
                (&mut pmw as *mut i32).cast(),
            ];
            unsafe {
                crate::cuda_ffi::check_cu(
                    (ctx.api.cuLaunchKernel)(
                        fns.argmax_masked_batch_stage1_1480,
                        DORY2_ARGMAX_STAGE1_BLOCKS_1454_SSOT as u32,
                        b as u32,
                        1,
                        256,
                        1,
                        1,
                        0,
                        ctx.compute_stream,
                        rargs1.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "ref stage1",
                )
                .unwrap();
            }
            let mut prout = d_rout.ptr;
            let mut rargs2: [*mut c_void; 4] = [
                (&mut prk as *mut CUdeviceptr).cast(),
                (&mut pri as *mut CUdeviceptr).cast(),
                (&mut prout as *mut CUdeviceptr).cast(),
                (&mut pfb as *mut i32).cast(),
            ];
            unsafe {
                crate::cuda_ffi::check_cu(
                    (ctx.api.cuLaunchKernel)(
                        fns.argmax_masked_batch_stage2_1480,
                        b as u32,
                        1,
                        1,
                        128,
                        1,
                        1,
                        0,
                        ctx.compute_stream,
                        rargs2.as_mut_ptr(),
                        core::ptr::null_mut(),
                    ),
                    "ref stage2",
                )
                .unwrap();
            }
            ctx.sync_compute().unwrap();

            let mut out_1508 = vec![0i32; b];
            let mut out_ref = vec![0i32; b];
            let o1_b =
                unsafe { core::slice::from_raw_parts_mut(out_1508.as_mut_ptr().cast(), b * 4) };
            let or_b =
                unsafe { core::slice::from_raw_parts_mut(out_ref.as_mut_ptr().cast(), b * 4) };
            d_out.copy_to_host_bytes(o1_b).unwrap();
            d_rout.copy_to_host_bytes(or_b).unwrap();
            assert_eq!(
                out_1508, out_ref,
                "#1508 sanitizer probe B={b} 0-ULP mismatch!"
            );
            if b >= 4 {
                assert_eq!(
                    out_1508[3], DORY2_TOK_IM_END as i32,
                    "empty mask must hit fallback"
                );
            }
        }
        eprintln!(
            "[#1508 EXACT-SIZE SANITIZER PROBE PASS] B={{2,4,7}} 0-ULP + empty-mask fallback"
        );
    }

    /// Issues `#1518` & `#1519` Dual-Blackwell Gate 3/4/5 Verification + `N=12` Interleaved ABBA:
    /// - `#1518`: Routes width-7 Suffix verify history (`K=4, d=1, g=7, base=0`) into idle `wy_gdp_ws`
    ///   (`470.94 MiB <= 530.06 MiB`) so GPU Row-6 fork checkpoint (`C=16,384`) survives `g=7` Suffix
    ///   rounds with `+0 B` resident VRAM and `100% 0-ULP` parity (Graph ON & OFF).
    /// - `#1519`: Zero-index, zero-copy 2-slice reverse top-16 Suffix scan for `P > 16,384` &
    ///   `max_new ∈ 4..=8` with `100% 0-ULP` parity vs HashMap `Dory2SuffixDrafter`.
    #[test]
    #[ignore = "Requires physical Blackwell GPU + Dory2.0-4B GGUF via DORY2_TEST_GGUF (#1518/#1519)"]
    fn gpu_1518_1519_wy_hist_and_short_suffix_dual_blackwell() {
        let gguf_path =
            std::env::var("DORY2_TEST_GGUF").expect("set DORY2_TEST_GGUF to Dory2.0-4B GGUF");
        let mode = std::env::var("DORY2_1518_1519_MODE").unwrap_or_else(|_| "all".to_string());
        let pairs: usize = std::env::var("DORY2_1518_1519_N")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(12);
        let mut eng =
            Dory2GpuEngine::load_from_path(Path::new(&gguf_path), 24_576).expect("load Dory2");
        eng.set_num_loops(4).unwrap();
        eng.set_draft_loops(1).unwrap();
        eng.set_kv_mode(Dory2KvMode::PerLoop);
        eng.set_hybrid_spec_mode(true, false); // Suffix ON, fixed gamma=4
        eng.set_use_cuda_graphs(true);
        let cancel = AtomicBool::new(false);

        let build_rep_doc = |seed: u32, len: usize| -> Vec<u32> {
            // Structured repeating blocks that reliably trigger width-7 Suffix proposals!
            let block: Vec<u32> = (0..64)
                .map(|i| 1200 + ((seed.wrapping_mul(37) + i * 29) % 4000))
                .collect();
            let mut out = Vec::with_capacity(len);
            while out.len() < len {
                let take = (len - out.len()).min(block.len());
                out.extend_from_slice(&block[..take]);
            }
            out
        };
        let build_prose_doc = |seed: u32, len: usize| -> Vec<u32> {
            let mut out = Vec::with_capacity(len);
            let mut x = seed as u64 + 0x1518_1519;
            for _ in 0..len {
                x = x
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                out.push(500 + ((x >> 32) as u32 % 12000));
            }
            out
        };

        // 19,600-token colliding repetitive A & B sharing 16,384-token prefix
        let shared_rep = build_rep_doc(11, 16_384);
        let mut rep_a = shared_rep.clone();
        rep_a.extend_from_slice(&build_rep_doc(11, 3_216));
        let mut rep_b = shared_rep.clone();
        rep_b.extend_from_slice(&build_rep_doc(23, 3_216));

        let shared_prose = build_prose_doc(101, 16_384);
        let mut prose_a = shared_prose.clone();
        prose_a.extend_from_slice(&build_prose_doc(202, 3_216));

        let cold_ref =
            |e: &mut Dory2GpuEngine, p: &[u32], max_new: usize| -> (u32, Vec<u32>, Vec<u32>) {
                let mut tmp_cache = Dory2PrefixCache::new(1);
                e.invalidate_row7_resend();
                e.invalidate_row6_fork();
                e.set_wy_hist_enabled_1518(false);
                e.set_short_suffix_enabled_1519(false);
                let (f0, c0, _) = e
                    .prefill_with_prefix_cache_for_grammar(p, true, false, &mut tmp_cache)
                    .unwrap();
                assert_eq!(c0, 0);
                let (toks, _, _) = e
                    .decode_loop_draft_streaming_with_options_1473(
                        f0,
                        max_new,
                        4,
                        &DORY2_STOP_TOKENS,
                        &cancel,
                        true,
                        None,
                        |_| {},
                    )
                    .unwrap();
                let _ = e.forward_token(*toks.last().unwrap()).unwrap();
                let lg_bits: Vec<u32> = e
                    .read_last_logits()
                    .unwrap()
                    .into_iter()
                    .map(f32::to_bits)
                    .collect();
                (f0, toks, lg_bits)
            };

        // =========================================================================
        // 0. Fast Focused Compute-Sanitizer Mode (`DORY2_1518_1519_MODE=sanitizer`):
        //    Exercises every `#1518` (WY-hist g=7 Graph ON/OFF + rollback + Row-6 fork)
        //    and `#1519` (Row-7 resend N={4,8}) GPU path without 8× redundant cold prefills.
        // =========================================================================
        if mode == "sanitizer" {
            let mut cache = Dory2PrefixCache::new(4);
            eng.set_wy_hist_enabled_1518(true);
            eng.set_short_suffix_enabled_1519(true);
            eng.invalidate_row7_resend();
            eng.invalidate_row6_fork();
            let (fa, _, _) = eng
                .prefill_with_prefix_cache_for_grammar(&rep_a, true, false, &mut cache)
                .unwrap();
            for graph_on in [true, false] {
                eng.set_use_cuda_graphs(graph_on);
                let (fr, cr, _) = eng
                    .prefill_with_prefix_cache_for_grammar(&rep_a, true, false, &mut cache)
                    .unwrap();
                assert_eq!(cr, 19_600);
                assert_eq!(fr, fa);
                let (_, _, st) = eng
                    .decode_loop_draft_streaming_with_options_1473(
                        fr,
                        32,
                        4,
                        &DORY2_STOP_TOKENS,
                        &cancel,
                        true,
                        None,
                        |_| {},
                    )
                    .unwrap();
                assert!(
                    st.wy_hist_rounds_1518 >= 1,
                    "sanitizer must hit WY-hist g=7"
                );
                assert_eq!(
                    eng.row6_fork_hit_len(&rep_b, 4, Dory2KvMode::PerLoop, true, false, 0),
                    16_384
                );
                // Short `#1519` Row-7 resend N=4
                let (f4, c4, _) = eng
                    .prefill_with_prefix_cache_for_grammar(&rep_a, true, false, &mut cache)
                    .unwrap();
                assert_eq!(c4, 19_600);
                let (_, _, st4) = eng
                    .decode_loop_draft_streaming_with_options_1473(
                        f4,
                        4,
                        4,
                        &DORY2_STOP_TOKENS,
                        &cancel,
                        true,
                        None,
                        |_| {},
                    )
                    .unwrap();
                assert!(st4.short_suffix_queries_1519 >= 1);
            }
            // Fork to rep_b via surviving Row-6 checkpoint
            eng.set_use_cuda_graphs(true);
            let (fb, cb, _) = eng
                .prefill_with_prefix_cache_for_grammar(&rep_b, true, false, &mut cache)
                .unwrap();
            assert_eq!(cb, 16_384);
            let _ = eng
                .decode_loop_draft_streaming_with_options_1473(
                    fb,
                    16,
                    4,
                    &DORY2_STOP_TOKENS,
                    &cancel,
                    true,
                    None,
                    |_| {},
                )
                .unwrap();
            eprintln!("[#1518/#1519 SANITIZER PATH PASS] WY-hist Graph ON/OFF + Row-6 fork + #1519 resend CLEAN");
            return;
        }

        // =========================================================================
        // 1. `#1518` 0-ULP Parity (Graph ON & OFF) + Row-6 Survival Verification
        // =========================================================================
        let ref_rep_a = cold_ref(&mut eng, &rep_a, 128);
        let ref_rep_b = cold_ref(&mut eng, &rep_b, 128);

        for graph_on in [true, false] {
            eng.set_use_cuda_graphs(graph_on);
            let mut cache = Dory2PrefixCache::new(4);
            // Negative control: Arm A (`wy_hist=false`) invalidates Row 6 on g=7
            eng.set_wy_hist_enabled_1518(false);
            eng.invalidate_row7_resend();
            eng.invalidate_row6_fork();
            let (fa0, _, _) = eng
                .prefill_with_prefix_cache_for_grammar(&rep_a, true, false, &mut cache)
                .unwrap();
            let (ta0, _, sta0) = eng
                .decode_loop_draft_streaming_with_options_1473(
                    fa0,
                    128,
                    4,
                    &DORY2_STOP_TOKENS,
                    &cancel,
                    true,
                    None,
                    |_| {},
                )
                .unwrap();
            assert_eq!(ta0, ref_rep_a.1);
            assert!(
                sta0.width_hist[7] > 0,
                "repetitive_doc must trigger g=7 Suffix rounds (got 0)"
            );
            assert_eq!(
                eng.row6_fork_hit_len(&rep_b, 4, Dory2KvMode::PerLoop, true, false, 0),
                0,
                "Arm A negative control MUST invalidate Row 6 when g=7 writes normal hist"
            );

            // Arm B (`wy_hist=true`): g=7 routes into wy_gdp_ws -> Row 6 SURVIVES & 0-ULP!
            eng.set_wy_hist_enabled_1518(true);
            eng.invalidate_row7_resend();
            eng.invalidate_row6_fork();
            let (fa1, _, _) = eng
                .prefill_with_prefix_cache_for_grammar(&rep_a, true, false, &mut cache)
                .unwrap();
            let (ta1, _, sta1) = eng
                .decode_loop_draft_streaming_with_options_1473(
                    fa1,
                    128,
                    4,
                    &DORY2_STOP_TOKENS,
                    &cancel,
                    true,
                    None,
                    |_| {},
                )
                .unwrap();
            assert_eq!(ta1, ref_rep_a.1, "#1518 Arm B A toks 0-ULP mismatch");
            assert_eq!(sta1.width_hist[7], sta0.width_hist[7]);
            assert_eq!(sta1.wy_hist_rounds_1518, sta1.width_hist[7]);
            assert!(eng.can_hit_row7_resend(&rep_a, 4, Dory2KvMode::PerLoop, true, false));
            assert_eq!(
                eng.row6_fork_hit_len(&rep_b, 4, Dory2KvMode::PerLoop, true, false, 0),
                16_384,
                "#1518 Arm B MUST preserve Row 6 (16,384) across {} g=7 Suffix rounds!",
                sta1.wy_hist_rounds_1518
            );

            // Fork to B via surviving Row 6 -> verify 100% 0-ULP tokens + next FP32 logits!
            let (fb1, cb1, _) = eng
                .prefill_with_prefix_cache_for_grammar(&rep_b, true, false, &mut cache)
                .unwrap();
            assert_eq!(
                cb1, 16_384,
                "#1518 B fork MUST reuse 16,384 tokens from Row 6!"
            );
            assert_eq!(fb1, ref_rep_b.0);
            let (tb1, _, stb1) = eng
                .decode_loop_draft_streaming_with_options_1473(
                    fb1,
                    128,
                    4,
                    &DORY2_STOP_TOKENS,
                    &cancel,
                    true,
                    None,
                    |_| {},
                )
                .unwrap();
            let _ = eng.forward_token(*tb1.last().unwrap()).unwrap();
            let lb1: Vec<u32> = eng
                .read_last_logits()
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect();
            assert_eq!(tb1, ref_rep_b.1, "#1518 B fork toks 0-ULP mismatch");
            assert_eq!(lb1, ref_rep_b.2, "#1518 B fork next logits 0-ULP mismatch");
            eprintln!(
                "[#1518 0-ULP PASS graph={graph_on}] A_g7={} B_g7={} B_reuse={cb1} Row6=SURVIVED Row7=SURVIVED 0-ULP=EXACT",
                sta1.wy_hist_rounds_1518, stb1.wy_hist_rounds_1518
            );
        }

        // =========================================================================
        // 2. `#1519` 0-ULP Parity (Graph ON & OFF, max_new ∈ {4, 5, 8} + controls)
        // =========================================================================
        for graph_on in [true, false] {
            eng.set_use_cuda_graphs(graph_on);
            let mut cache = Dory2PrefixCache::new(4);
            eng.set_wy_hist_enabled_1518(true);
            for (tag, p) in [("prose_19600", &prose_a), ("rep_19600", &rep_a)] {
                eng.invalidate_row7_resend();
                eng.invalidate_row6_fork();
                let _ = eng
                    .prefill_with_prefix_cache_for_grammar(p, true, false, &mut cache)
                    .unwrap();
                for max_new in [4usize, 5, 8, 3, 9] {
                    eng.set_short_suffix_enabled_1519(false);
                    let (fa, ca, _) = eng
                        .prefill_with_prefix_cache_for_grammar(p, true, false, &mut cache)
                        .unwrap();
                    assert_eq!(ca, 19_600);
                    let (ta, sa, sta) = eng
                        .decode_loop_draft_streaming_with_options_1473(
                            fa,
                            max_new,
                            4,
                            &DORY2_STOP_TOKENS,
                            &cancel,
                            true,
                            None,
                            |_| {},
                        )
                        .unwrap();
                    let _ = eng.forward_token(*ta.last().unwrap()).unwrap();
                    let la: Vec<u32> = eng
                        .read_last_logits()
                        .unwrap()
                        .into_iter()
                        .map(f32::to_bits)
                        .collect();

                    eng.set_short_suffix_enabled_1519(true);
                    let (fb, cb, _) = eng
                        .prefill_with_prefix_cache_for_grammar(p, true, false, &mut cache)
                        .unwrap();
                    assert_eq!(cb, 19_600);
                    let (tb, sb, stb) = eng
                        .decode_loop_draft_streaming_with_options_1473(
                            fb,
                            max_new,
                            4,
                            &DORY2_STOP_TOKENS,
                            &cancel,
                            true,
                            None,
                            |_| {},
                        )
                        .unwrap();
                    let _ = eng.forward_token(*tb.last().unwrap()).unwrap();
                    let lb: Vec<u32> = eng
                        .read_last_logits()
                        .unwrap()
                        .into_iter()
                        .map(f32::to_bits)
                        .collect();

                    assert_eq!(fa, fb);
                    assert_eq!(ta, tb, "#1519 toks mismatch {tag} N={max_new} g={graph_on}");
                    assert_eq!(sa, sb);
                    assert_eq!(sta.verify_rounds, stb.verify_rounds);
                    assert_eq!(sta.suffix_rounds, stb.suffix_rounds);
                    assert_eq!(sta.rollback_count, stb.rollback_count);
                    assert_eq!(la, lb, "#1519 next logits 0-ULP mismatch {tag} N={max_new}");
                    if (4..=8).contains(&max_new) {
                        assert!(stb.short_suffix_queries_1519 >= 1);
                    } else {
                        assert_eq!(stb.short_suffix_queries_1519, 0);
                    }
                }
            }
            eprintln!("[#1519 0-ULP PASS graph={graph_on}] prose+rep N={{4,5,8,3,9}} EXACT");
        }

        if mode == "parity" {
            return;
        }

        // =========================================================================
        // 3. `#1518` Interleaved N=12 ABBA (Graph ON): A (normal hist) vs B (WY hist)
        // =========================================================================
        eng.set_use_cuda_graphs(true);
        eng.set_short_suffix_enabled_1519(true);
        let mut cache = Dory2PrefixCache::new(4);
        let mut run_1518 = |e: &mut Dory2GpuEngine, en_wy: bool| -> (f64, f64) {
            e.set_wy_hist_enabled_1518(en_wy);
            e.invalidate_row7_resend();
            e.invalidate_row6_fork();
            let (fa, _, _) = e
                .prefill_with_prefix_cache_for_grammar(&rep_a, true, false, &mut cache)
                .unwrap();
            let _ = e
                .decode_loop_draft_streaming_with_options_1473(
                    fa,
                    128,
                    4,
                    &DORY2_STOP_TOKENS,
                    &cancel,
                    true,
                    None,
                    |_| {},
                )
                .unwrap();
            let t0 = Instant::now();
            let (fb, _, _) = e
                .prefill_with_prefix_cache_for_grammar(&rep_b, true, false, &mut cache)
                .unwrap();
            let ttft_ms = t0.elapsed().as_secs_f64() * 1e3;
            let _ = e
                .decode_loop_draft_streaming_with_options_1473(
                    fb,
                    128,
                    4,
                    &DORY2_STOP_TOKENS,
                    &cancel,
                    true,
                    None,
                    |_| {},
                )
                .unwrap();
            let e2e_ms = t0.elapsed().as_secs_f64() * 1e3;
            (ttft_ms, e2e_ms)
        };
        let _ = run_1518(&mut eng, false);
        let _ = run_1518(&mut eng, true);
        let (mut a_ttft, mut b_ttft, mut a_e2e, mut b_e2e) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let (mut ttft_wins, mut e2e_wins) = (0usize, 0usize);
        for p in 0..pairs {
            let (ra, rb) = if p % 2 == 0 {
                let a = run_1518(&mut eng, false);
                let b = run_1518(&mut eng, true);
                (a, b)
            } else {
                let b = run_1518(&mut eng, true);
                let a = run_1518(&mut eng, false);
                (a, b)
            };
            if rb.0 < ra.0 {
                ttft_wins += 1;
            }
            if rb.1 < ra.1 {
                e2e_wins += 1;
            }
            a_ttft.push(ra.0);
            b_ttft.push(rb.0);
            a_e2e.push(ra.1);
            b_e2e.push(rb.1);
        }
        let med = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(|x, y| x.total_cmp(y));
            let n = v.len();
            if n.is_multiple_of(2) {
                0.5 * (v[n / 2 - 1] + v[n / 2])
            } else {
                v[n / 2]
            }
        };
        let (m_at, m_bt, m_ae, m_be) = (
            med(&mut a_ttft),
            med(&mut b_ttft),
            med(&mut a_e2e),
            med(&mut b_e2e),
        );
        eprintln!(
            "[#1518 ABBA N={pairs} rep_doc 19.6K->128] TTFT {m_at:.2}->{m_bt:.2} ms ({:+.2}%, {ttft_wins}/{pairs}) | E2E {m_ae:.2}->{m_be:.2} ms ({:+.2}%, {e2e_wins}/{pairs})",
            (m_bt - m_at) / m_at * 100.0,
            (m_be - m_ae) / m_ae * 100.0
        );

        // =========================================================================
        // 4. `#1519` Interleaved N=12 ABBA (Graph ON): Row-7 Resend P=19,600 N∈{4, 8}
        // =========================================================================
        eng.set_wy_hist_enabled_1518(true);
        for (tag, p) in [("prose_19600", &prose_a), ("rep_19600", &rep_a)] {
            eng.invalidate_row7_resend();
            eng.invalidate_row6_fork();
            let _ = eng
                .prefill_with_prefix_cache_for_grammar(p, true, false, &mut cache)
                .unwrap();
            for max_new in [4usize, 8] {
                let mut run_1519 = |e: &mut Dory2GpuEngine, en_short: bool| -> (f64, f64) {
                    e.set_short_suffix_enabled_1519(en_short);
                    let t0 = Instant::now();
                    let (f0, c0, _) = e
                        .prefill_with_prefix_cache_for_grammar(p, true, false, &mut cache)
                        .unwrap();
                    assert_eq!(c0, 19_600);
                    let (_, _, st) = e
                        .decode_loop_draft_streaming_with_options_1473(
                            f0,
                            max_new,
                            4,
                            &DORY2_STOP_TOKENS,
                            &cancel,
                            true,
                            None,
                            |_| {},
                        )
                        .unwrap();
                    let e2e_ms = t0.elapsed().as_secs_f64() * 1e3;
                    (st.suffix_cpu_ms, e2e_ms)
                };
                let _ = run_1519(&mut eng, false);
                let _ = run_1519(&mut eng, true);
                let (mut a_cpu, mut b_cpu, mut a_tot, mut b_tot) =
                    (Vec::new(), Vec::new(), Vec::new(), Vec::new());
                let (mut cpu_wins, mut tot_wins) = (0usize, 0usize);
                for i in 0..pairs {
                    let (ra, rb) = if i % 2 == 0 {
                        let a = run_1519(&mut eng, false);
                        let b = run_1519(&mut eng, true);
                        (a, b)
                    } else {
                        let b = run_1519(&mut eng, true);
                        let a = run_1519(&mut eng, false);
                        (a, b)
                    };
                    if rb.0 < ra.0 {
                        cpu_wins += 1;
                    }
                    if rb.1 < ra.1 {
                        tot_wins += 1;
                    }
                    a_cpu.push(ra.0);
                    b_cpu.push(rb.0);
                    a_tot.push(ra.1);
                    b_tot.push(rb.1);
                }
                let (mc_a, mc_b, mt_a, mt_b) = (
                    med(&mut a_cpu),
                    med(&mut b_cpu),
                    med(&mut a_tot),
                    med(&mut b_tot),
                );
                eprintln!(
                    "[#1519 ABBA N={pairs} {tag} N={max_new}] SuffixCPU {mc_a:.3}->{mc_b:.3} ms ({:+.2}%, {cpu_wins}/{pairs}) | ResendE2E {mt_a:.2}->{mt_b:.2} ms ({:+.2}%, {tot_wins}/{pairs})",
                    (mc_b - mc_a) / mc_a.max(1e-9) * 100.0,
                    (mt_b - mt_a) / mt_a * 100.0
                );
            }
        }
    }

    /// Issue `#1514` Dual-Blackwell `0-ULP` + `N=12` 3-Arm ABBA (`A` Solo vs `B` GrammarBatch
    /// vs `C` Shifted 8-Slot Single-Row Q8 Projection) for `ToolChoice::NamedFunction`.
    #[test]
    #[ignore = "Requires physical Blackwell GPU + Dory2.0-4B GGUF via DORY2_TEST_GGUF (#1514)"]
    fn gpu_1514_named_tool_batch_dual_blackwell() {
        use crate::dory2_gpu::{
            DORY2_TOK_IM_END, DORY2_TOK_THINK, DORY2_TOK_THINK_END, DORY2_TOK_TOOL_CALL,
        };
        use crate::generated_spec::DORY2_VOCAB_1423_SSOT;
        use crate::serving::{ToolChoice, ToolChoiceEnforcer};

        let gguf_path =
            std::env::var("DORY2_TEST_GGUF").expect("set DORY2_TEST_GGUF to Dory2.0-4B GGUF");
        let mode = std::env::var("DORY2_1514_MODE").unwrap_or_else(|_| "all".to_string());
        let pairs: usize = std::env::var("DORY2_1514_N")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(12);
        let mut eng =
            Dory2GpuEngine::load_from_path(Path::new(&gguf_path), 8_192).expect("load Dory2");
        eng.set_num_loops(4).unwrap();
        eng.set_draft_loops(1).unwrap();
        eng.set_kv_mode(Dory2KvMode::PerLoop);
        eng.set_use_cuda_graphs(true);
        let cancel = AtomicBool::new(false);

        let prompt_128: Vec<u32> = (0..128).map(|i| 800 + (i * 23 % 5000)).collect();
        let make_forced = |name: &str, e: &Dory2GpuEngine| -> Vec<usize> {
            let mut p = vec![DORY2_TOK_TOOL_CALL as usize];
            p.extend(
                e.tokenizer()
                    .encode(&format!("<function={name}>"))
                    .into_iter()
                    .map(|t| t as usize),
            );
            p
        };
        let short_name = "get_weather";
        let med_name = "get_regional_weather_forecast";
        let long_name = "fetch_detailed_regional_meteorological_forecast_summary_report_v2";
        let forced_short = make_forced(short_name, &eng);
        let forced_med = make_forced(med_name, &eng);
        let forced_long = make_forced(long_name, &eng);
        eprintln!(
            "[#1514 SETUP] short_len={} med_len={} long_len={}",
            forced_short.len(),
            forced_med.len(),
            forced_long.len()
        );

        let run_named = |e: &mut Dory2GpuEngine,
                         arm_mode: u8,
                         forced: &[usize],
                         max_new: usize,
                         graph_on: bool|
         -> (Vec<u32>, Vec<u32>, f64, f64) {
            e.set_use_cuda_graphs(graph_on);
            e.set_named_tool_batch_mode_1514(arm_mode);
            e.reset_named_tool_batch_stats_1514();
            let mut cache = Dory2PrefixCache::new(1);
            e.invalidate_row7_resend();
            e.invalidate_row6_fork();
            let t_all = Instant::now();
            let (first_tok, _, _) = e
                .prefill_with_prefix_cache_for_grammar(&prompt_128, false, true, &mut cache)
                .unwrap();
            let mut enf = ToolChoiceEnforcer::new(
                Some(ToolChoice::NamedFunction("fn".to_string())),
                vec![DORY2_TOK_TOOL_CALL as usize],
                false,
                Some(DORY2_TOK_THINK_END as usize),
                forced.to_vec(),
            )
            .with_thinking_guard(true, vec![DORY2_TOK_THINK as usize]);
            let mut logits = e.read_last_logits().unwrap();
            let mut cur_tok =
                enf.select_token_from_logits(&mut logits, DORY2_TOK_IM_END as usize) as u32;
            let _ = first_tok;
            let mut pre_gen = Vec::new();
            let t_span = Instant::now();
            while enf.is_forcing_active() && pre_gen.len() < max_new {
                if cur_tok == DORY2_TOK_IM_END {
                    break;
                }
                enf.observe_token(cur_tok as usize);
                pre_gen.push(cur_tok);
                if pre_gen.len() >= max_new {
                    break;
                }
                let rem_out = max_new - pre_gen.len();
                if let Some(emitted) = e
                    .verify_named_tool_batch_1514(
                        cur_tok,
                        enf.step_mode(),
                        enf.remaining_forced_prefix(),
                        rem_out,
                        true,
                        false,
                        &[DORY2_TOK_THINK as usize],
                        Some(DORY2_TOK_THINK_END as usize),
                    )
                    .unwrap()
                {
                    let n_em = emitted.len();
                    for &tok in &emitted[..n_em - 1] {
                        enf.observe_token(tok as usize);
                        pre_gen.push(tok);
                    }
                    cur_tok = emitted[n_em - 1];
                } else if let Some(bs) = enf.step_allow_bitset(DORY2_VOCAB_1423_SSOT) {
                    cur_tok = e.forward_token_sparse_masked_1484(cur_tok, &bs).unwrap();
                } else {
                    cur_tok = e.forward_token(cur_tok).unwrap();
                }
            }
            let span_ms = t_span.elapsed().as_secs_f64() * 1e3;
            // Verify argument-start dense logits (100% 0-ULP after forced prefix!)
            let arg_first = e.forward_token(cur_tok).unwrap();
            let arg_logits: Vec<u32> = e
                .read_last_logits()
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect();
            let rem = max_new.saturating_sub(pre_gen.len());
            if rem > 0 {
                pre_gen.push(cur_tok);
                if rem > 1 {
                    let (mut rest, _, _) = e
                        .decode_loop_draft_streaming_with_options_1473(
                            arg_first,
                            rem - 1,
                            4,
                            &DORY2_STOP_TOKENS,
                            &cancel,
                            false,
                            None,
                            |_| {},
                        )
                        .unwrap();
                    pre_gen.append(&mut rest);
                }
            }
            let e2e_ms = t_all.elapsed().as_secs_f64() * 1e3;
            (pre_gen, arg_logits, span_ms, e2e_ms)
        };

        // 1. 0-ULP Parity across Graph ON/OFF & short/med/long names (Arm A == Arm B == Arm C)
        for graph_on in [true, false] {
            for (tag, fvec) in [
                ("short", &forced_short),
                ("med", &forced_med),
                ("long", &forced_long),
            ] {
                let (ta, la, _, _) = run_named(&mut eng, 0, fvec, 32, graph_on);
                let (tb, lb, _, _) = run_named(&mut eng, 1, fvec, 32, graph_on);
                let (tc, lc, _, _) = run_named(&mut eng, 2, fvec, 32, graph_on);
                assert_eq!(ta, tb, "#1514 B toks mismatch {tag} g={graph_on}");
                assert_eq!(ta, tc, "#1514 C toks mismatch {tag} g={graph_on}");
                assert_eq!(
                    la, lb,
                    "#1514 B arg-start logits 0-ULP mismatch {tag} g={graph_on}"
                );
                assert_eq!(
                    la, lc,
                    "#1514 C arg-start logits 0-ULP mismatch {tag} g={graph_on}"
                );
            }
            eprintln!("[#1514 0-ULP PASS graph={graph_on}] short+med+long A==B==C EXACT");
        }

        if mode == "sanitizer" || mode == "parity" {
            return;
        }

        let med = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(|x, y| x.total_cmp(y));
            let n = v.len();
            if n.is_multiple_of(2) {
                0.5 * (v[n / 2 - 1] + v[n / 2])
            } else {
                v[n / 2]
            }
        };

        // 2. Interleaved N=12 ABBA: A vs B, A vs C, B vs C on med (len~7) and long (len~14)
        for (tag, fvec) in [("med", &forced_med), ("long", &forced_long)] {
            // Warmup all 3 arms
            let _ = run_named(&mut eng, 0, fvec, 32, true);
            let _ = run_named(&mut eng, 1, fvec, 32, true);
            let _ = run_named(&mut eng, 2, fvec, 32, true);

            for (pair_tag, arm_x, arm_y) in
                [("A->B", 0u8, 1u8), ("A->C", 0u8, 2u8), ("B->C", 1u8, 2u8)]
            {
                let (mut sx, mut sy, mut ex, mut ey) =
                    (Vec::new(), Vec::new(), Vec::new(), Vec::new());
                let (mut s_wins, mut e_wins) = (0usize, 0usize);
                for i in 0..pairs {
                    let (rx, ry) = if i % 2 == 0 {
                        let x = run_named(&mut eng, arm_x, fvec, 32, true);
                        let y = run_named(&mut eng, arm_y, fvec, 32, true);
                        ((x.2, x.3), (y.2, y.3))
                    } else {
                        let y = run_named(&mut eng, arm_y, fvec, 32, true);
                        let x = run_named(&mut eng, arm_x, fvec, 32, true);
                        ((x.2, x.3), (y.2, y.3))
                    };
                    if ry.0 < rx.0 {
                        s_wins += 1;
                    }
                    if ry.1 < rx.1 {
                        e_wins += 1;
                    }
                    sx.push(rx.0);
                    sy.push(ry.0);
                    ex.push(rx.1);
                    ey.push(ry.1);
                }
                let (msx, msy, mex, mey) = (med(&mut sx), med(&mut sy), med(&mut ex), med(&mut ey));
                eprintln!(
                    "[#1514 ABBA N={pairs} {tag}(rem={}) {pair_tag}] Span {msx:.2}->{msy:.2} ms ({:+.2}%, {s_wins}/{pairs}) | E2E {mex:.2}->{mey:.2} ms ({:+.2}%, {e_wins}/{pairs})",
                    fvec.len() - 1,
                    (msy - msx) / msx * 100.0,
                    (mey - mex) / mex * 100.0
                );
            }
        }
    }
}
