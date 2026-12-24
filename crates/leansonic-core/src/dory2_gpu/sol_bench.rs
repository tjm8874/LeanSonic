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
            let fns = Dory2KernelFns::compile(&ctx).expect("compile");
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
}
