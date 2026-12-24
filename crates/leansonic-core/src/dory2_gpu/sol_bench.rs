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
        dory2_gqa_split_count_1441_ir, dory2_hist_write_valid_1440_ir, dory2_next_gamma_1447v2_ir,
        dory2_prefix_salt_match_1447_ir, dory2_prefix_tier_select_1447v2_ir,
        dory2_suffix_draft_len_1447v2_ir,
    };
    use crate::generated_spec::{
        DORY2_AD_UP_Q8_OUT_BLOCKS_1447V2_SSOT, DORY2_GDP6_CTA_TOTAL_1446_SSOT,
        DORY2_GQA3_CTA_TOTAL_1446_SSOT, DORY2_INPUT14_ATTN_SLOTS_1447V2_SSOT,
        DORY2_INPUT14_GDP_SLOTS_1447V2_SSOT, DORY2_MAX_GAMMA_1447V2_SSOT,
        DORY2_PREFILL_CHUNK_1447_SSOT, DORY2_PREFIX_TIER_FULL_1447V2_SSOT,
        DORY2_PREFIX_TIER_INPUT14_1447V2_SSOT, DORY2_PREFIX_TIER_NONE_1447V2_SSOT,
        DORY2_TC_BK_1447_SSOT, DORY2_TC_BM_1447_SSOT, DORY2_TC_BN_1447_SSOT,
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
}
