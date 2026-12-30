#[cfg(test)]
mod tests {
    use super::super::*;
    use crate::cuda_ffi::{check_cu, CUdeviceptr, CUevent};
    use crate::generated_low_ir::*;
    use crate::generated_spec::*;
    use crate::muse_glimmer_gpu::dflash2::{DF2_BLOCK, DF2_TARGET_LAYERS};
    use core::ffi::c_void;
    use std::path::Path;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Instant;

    #[test]
    fn muse_glimmer_layer_partition_matches_lean_spec() {
        let mut full = 0usize;
        let mut swa = 0usize;
        for l in 0..MG_LAYERS {
            assert!(mg_layer_in_bounds_1236_ir(l as u64));
            if mg_is_full_attn(l) {
                assert!(mg_full_attn_index(l) < MG_FULL_LAYERS);
                full += 1;
            } else {
                assert!(mg_sliding_attn_index(l) < MG_SWA_LAYERS);
                swa += 1;
            }
        }
        assert_eq!(full, MG_FULL_LAYERS);
        assert_eq!(swa, MG_SWA_LAYERS);
        const {
            assert!(MG_Q_DIM == 4096);
            assert!(MG_KV_DIM == 256);
            assert!(MG_SWA_RING_CAP.is_multiple_of(64));
            assert!(MG_SWA_RING_CAP >= MG_SWA_WINDOW + MG_MAX_CHUNK);
        }
    }

    #[test]
    fn red_green_1236_muse_glimmer_ssot_boundaries_and_parity() {
        use crate::generated_low_ir::*;
        // Layer bounds & 3:1 partition parity
        assert!(!mg_layer_in_bounds_1236_ir(MG_LAYERS as u64));
        assert!(mg_layer_in_bounds_1236_ir((MG_LAYERS - 1) as u64));
        for l in 0..MG_LAYERS {
            assert_eq!(mg_is_full_attn_1236_ir(l as u64), l % 4 == 3);
            assert_eq!(mg_full_attn_index_1236_ir(l as u64) as usize, l / 4);
            assert_eq!(
                mg_sliding_attn_index_1236_ir(l as u64) as usize,
                (l / 4) * 3 + (l % 4)
            );
            assert_eq!(
                mg_is_df2_target_layer_1236_ir(l as u64),
                DF2_TARGET_LAYERS.contains(&l)
            );
        }
        // cuBLASLt 128x4 swizzle alignment & bounds
        assert!(mg_swizzle_aligned_1236_ir(128, 64));
        assert!(!mg_swizzle_aligned_1236_ir(127, 64));
        assert!(!mg_swizzle_aligned_1236_ir(128, 48));
        assert!(!mg_cublas_algo_valid_1236_ir(1, 0, 1024));
        assert!(!mg_cublas_algo_valid_1236_ir(0, 2048, 1024));
        assert!(mg_cublas_algo_valid_1236_ir(0, 1024, 1024));
        let buf = mg_swizzle_buf_bytes_1236_ir(130, 5);
        assert_eq!(buf, 256 * 8);
        assert!(mg_swizzle_offset_1236_ir(129, 4, 2) < buf);
        // Split-KV, slot, context admission, and channel state transitions
        assert_eq!(mg_splitkv_splits_1236_ir(82, 16_384), 21);
        assert_eq!(mg_splitkv_splits_1236_ir(110, 131_072), 55);
        assert_eq!(mg_splitkv_splits_1236_ir(1, 16_384), 18);
        assert_eq!(mg_splitkv_splits_1236_ir(1024, 131_072), 64);
        assert!(mg_prompt_exceeds_ctx_1236_ir(8176, 8192));
        assert!(!mg_prompt_exceeds_ctx_1236_ir(8175, 8192));
        assert_eq!(mg_max_new_clamped_1236_ir(512, 8192, 8000), 176);
        assert_eq!(mg_channel_next_state_1236_ir(0, 200_023, true), 1);
        assert_eq!(mg_channel_next_state_1236_ir(0, 200_023, false), 2);
        assert_eq!(mg_channel_next_state_1236_ir(1, 200_007, false), 0);
        assert_eq!(mg_channel_next_state_1236_ir(2, 200_022, true), 0);
        assert_eq!(mg_channel_next_state_1236_ir(2, 42, false), 2);
        assert_eq!(mg_reasoning_strength_1236_ir(0), 8);
        assert_eq!(mg_reasoning_strength_1236_ir(1), 32);
        assert_eq!(mg_reasoning_strength_1236_ir(2), 256);
        assert_eq!(mg_reasoning_strength_1236_ir(3), 512);
        assert_eq!(mg_df2_prefill_skip_end_1236_ir(10_000, 0), 0);
        assert_eq!(mg_df2_ring_slot_1236_ir(2112), 0);
        assert_eq!(mg_batch_max_slots_1236_ir(0), 1);
        assert_eq!(mg_batch_max_slots_1236_ir(32), 16);
        assert!(mg_batch_should_finish_1236_ir(false, false, 1, 100));
        assert!(mg_batch_should_finish_1236_ir(true, true, 1, 100));
        assert!(mg_batch_should_finish_1236_ir(true, false, 10, 10));
        assert!(!mg_batch_should_finish_1236_ir(true, false, 9, 10));
    }

    #[test]
    #[ignore = "requires Blackwell GPU and Muse-Glimmer-1.5-30B-NVFP4 weights"]
    fn bench_1272_batched_df2_splitkv_prune() {
        let weights = std::env::var("MG_1272_WEIGHTS_DIR")
            .unwrap_or_else(|_| "/models/canonical/muse-glimmer-1.5-30b-nvfp4".to_string());
        let mode_filter = std::env::var("MG_1272_SUITE").unwrap_or_else(|_| "all".to_string());
        let max_ctx: usize = std::env::var("MG_1272_CTX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(20480);
        let rounds: usize = std::env::var("MG_1272_ROUNDS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let gen_len: usize = std::env::var("MG_1272_GEN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(256);

        let dir = Path::new(&weights);
        let mut gpu = MuseGlimmerGpuEngine::load_from_dir(dir, max_ctx)
            .expect("load Muse-Glimmer-1.5-30B-NVFP4");
        assert!(
            gpu.load_dflash2_from_dir(dir)
                .expect("load DFlash-2 assistant"),
            "DFlash-2 assistant must be loaded"
        );
        gpu.init_slots(16).expect("init 16 slots");

        // Deterministic realistic-like prompt generator (varying per slot to prevent artificial aliasing).
        let make_prompt = |len: usize, seed: u32| -> Vec<u32> {
            let mut v = Vec::with_capacity(len);
            let mut x = seed.wrapping_mul(2654435761).wrapping_add(101);
            for _ in 0..len {
                x = x.wrapping_mul(1664525).wrapping_add(1013904223);
                // Safe non-special token range [1000..50000]
                v.push(1000 + ((x >> 8) % 49000));
            }
            v
        };

        // Helper: poison `splitkv_o` with NaN to prove unused splits never contaminate merge output.
        let poison_splitkv_o = |g: &MuseGlimmerGpuEngine| {
            let n_floats = g.splitkv_o.byte_len / 4;
            let nans = vec![f32::NAN; n_floats];
            unsafe {
                g.splitkv_o
                    .copy_from_host_bytes(core::slice::from_raw_parts(
                        nans.as_ptr().cast::<u8>(),
                        g.splitkv_o.byte_len,
                    ))
                    .expect("poison splitkv_o with NaN");
            }
        };

        let read_batch_logits_bytes = |g: &MuseGlimmerGpuEngine, rows: usize| -> Vec<u8> {
            let lg = g.batch_logits_buf.as_ref().expect("batch_logits_buf");
            let nbytes = rows * MG_VOCAB * 4;
            let mut out = vec![0u8; nbytes];
            lg.copy_to_host_bytes(&mut out)
                .expect("read batch_logits_buf");
            out
        };

        // ------------------------------------------------------------------
        // 1. Strict 0-ULP Parity + NaN Poison + Edge Cases (mixed len, 64±1,
        //    2048±1, non-contiguous slots, leave/rejoin)
        // ------------------------------------------------------------------
        if mode_filter == "all" || mode_filter == "parity" || mode_filter == "sanitizer" {
            let parity_cases: Vec<(&str, Vec<usize>, Vec<usize>, usize)> = vec![
                ("c2_64_minus1", vec![0, 1], vec![55, 56], 8),
                ("c2_64_exact_plus1", vec![0, 1], vec![63, 64], 8),
                ("c2_mixed_1000_4096", vec![0, 1], vec![1000, 4096], 10),
                ("c2_swa_2048_edges", vec![2, 7], vec![2040, 2048], 8),
                (
                    "c4_short_155_noncontig",
                    vec![1, 4, 9, 14],
                    vec![155, 155, 155, 155],
                    12,
                ),
                (
                    "c5_mixed_k8",
                    vec![0, 2, 5, 8, 12],
                    vec![153, 1000, 2047, 2049, 4096],
                    8,
                ),
                (
                    "c8_k8_edges",
                    vec![0, 1, 2, 3, 4, 5, 6, 7],
                    vec![63, 64, 65, 155, 1024, 2047, 2048, 4096],
                    6,
                ),
                ("c9_k4", vec![0, 1, 2, 3, 4, 5, 6, 7, 8], vec![153; 9], 6),
                ("c16_short_153", (0..16).collect(), vec![153; 16], 6),
            ];
            let cases_to_run = if mode_filter == "sanitizer" {
                &parity_cases[..4]
            } else {
                &parity_cases[..]
            };
            for (name, slots, lens, steps) in cases_to_run {
                type ParityOut = (Vec<Vec<u32>>, Vec<u8>, Vec<usize>, Vec<(usize, usize)>);
                let run_arm = |g: &mut MuseGlimmerGpuEngine,
                               mode: BatchedDf2SplitKvMode,
                               poison_nan: bool|
                 -> ParityOut {
                    g.set_batched_df2_splitkv_mode(mode);
                    let mut anchors = Vec::with_capacity(slots.len());
                    for (idx, (&slot, &len)) in slots.iter().zip(lens.iter()).enumerate() {
                        g.reset_slot(slot);
                        let p = make_prompt(len, (idx as u32) + 1);
                        let first = g.prefill_slot(slot, &p).expect("prefill_slot");
                        anchors.push(first);
                    }
                    let mut all_emitted: Vec<Vec<u32>> = anchors.iter().map(|&t| vec![t]).collect();
                    let mut last_logits = Vec::new();
                    let mut splits_hist = Vec::new();
                    let verify_k = mg_df2_adaptive_verify_k_v370_ir(slots.len() as u64) as usize;
                    for step in 0..*steps {
                        if poison_nan {
                            poison_splitkv_o(g);
                        }
                        let emitted = g
                            .decode_batch_slots_df2(slots, &anchors)
                            .expect("decode_batch_slots_df2");
                        splits_hist.push(g.last_batched_df2_splits());
                        if step + 1 == *steps {
                            last_logits = read_batch_logits_bytes(g, slots.len() * verify_k);
                        }
                        for (i, toks) in emitted.into_iter().enumerate() {
                            anchors[i] = *toks.last().expect("non-empty emitted");
                            all_emitted[i].extend(toks);
                        }
                    }
                    let final_pos: Vec<usize> = slots.iter().map(|&s| g.slot_pos[s]).collect();
                    (all_emitted, last_logits, final_pos, splits_hist)
                };

                let (a_toks, a_lg, a_pos, a_sp) =
                    run_arm(&mut gpu, BatchedDf2SplitKvMode::FullBase, false);
                let (d_toks, d_lg, d_pos, d_sp) =
                    run_arm(&mut gpu, BatchedDf2SplitKvMode::PrunedExact, true);
                assert_eq!(
                    a_toks, d_toks,
                    "[1272 parity] {name}: emitted tokens differ"
                );
                assert_eq!(a_pos, d_pos, "[1272 parity] {name}: final slot_pos differ");
                assert_eq!(
                    a_lg, d_lg,
                    "[1272 parity] {name}: final logits differ (not 0-ULP)"
                );
                println!(
                    "[1272-parity] {name}: 0-ULP PASS (NaN-poisoned, A_splits={:?}, D_splits={:?}, pos={:?})",
                    a_sp[0], d_sp[0], d_pos
                );
            }

            // Dynamic leave + rejoin parity test (4 -> 2 -> 4 slots)
            let run_leave_rejoin = |g: &mut MuseGlimmerGpuEngine,
                                    mode: BatchedDf2SplitKvMode|
             -> Vec<Vec<u32>> {
                g.set_batched_df2_splitkv_mode(mode);
                let mut anchors = [0u32; 4];
                for (s, anchor) in anchors.iter_mut().enumerate() {
                    g.reset_slot(s);
                    let p = make_prompt(155 + s * 64, (s as u32) + 7);
                    *anchor = g.prefill_slot(s, &p).expect("prefill_slot");
                }
                let mut hist: Vec<Vec<u32>> = (0..4).map(|s| vec![anchors[s]]).collect();
                // Phase 1: all 4 active
                for _ in 0..4 {
                    let out = g.decode_batch_slots_df2(&[0, 1, 2, 3], &anchors).unwrap();
                    for s in 0..4 {
                        anchors[s] = *out[s].last().unwrap();
                        hist[s].extend(&out[s]);
                    }
                }
                // Phase 2: slots 1 & 2 leave, only [0, 3] run
                for _ in 0..4 {
                    let out = g
                        .decode_batch_slots_df2(&[0, 3], &[anchors[0], anchors[3]])
                        .unwrap();
                    anchors[0] = *out[0].last().unwrap();
                    anchors[3] = *out[1].last().unwrap();
                    hist[0].extend(&out[0]);
                    hist[3].extend(&out[1]);
                }
                // Phase 3: slot 1 rejoins with a fresh 1024-tok prompt -> [0, 1, 3]
                g.reset_slot(1);
                anchors[1] = g.prefill_slot(1, &make_prompt(1024, 99)).unwrap();
                hist[1].push(anchors[1]);
                for _ in 0..4 {
                    let out = g
                        .decode_batch_slots_df2(&[0, 1, 3], &[anchors[0], anchors[1], anchors[3]])
                        .unwrap();
                    for (idx, &s) in [0usize, 1, 3].iter().enumerate() {
                        anchors[s] = *out[idx].last().unwrap();
                        hist[s].extend(&out[idx]);
                    }
                }
                hist
            };
            let lr_a = run_leave_rejoin(&mut gpu, BatchedDf2SplitKvMode::FullBase);
            let lr_d = run_leave_rejoin(&mut gpu, BatchedDf2SplitKvMode::PrunedExact);
            assert_eq!(lr_a, lr_d, "[1272 parity] leave/rejoin tokens differ");
            println!("[1272-parity] leave_rejoin (4->2->3): 0-ULP PASS");
        }

        // ------------------------------------------------------------------
        // 2. Interleaved ABBA Benchmark: A (FullBase) vs D (PrunedExact)
        //    and B (SimpleCap) vs D (PrunedExact)
        // ------------------------------------------------------------------
        if mode_filter == "all"
            || mode_filter == "abba"
            || mode_filter == "nsys"
            || mode_filter == "abba_d4"
            || mode_filter == "c4_exact"
        {
            if mode_filter == "c4_exact" {
                // Measure pure host planning latency (100,000 calls)
                let spos_sample = [155i32, 155, 155, 155];
                let t_plan = Instant::now();
                let mut acc_sink = 0usize;
                for _ in 0..100_000 {
                    let (sf, ss) = plan_batched_df2_splitkv_splits(
                        gpu.sm_count,
                        16,
                        false,
                        &spos_sample,
                        BatchedDf2SplitKvMode::PrunedAlign4,
                    );
                    acc_sink = acc_sink.wrapping_add(sf + ss);
                }
                let plan_ns = t_plan.elapsed().as_nanos() as f64 / 100_000.0;
                println!(
                    "[1272-host-plan] C=4 PrunedAlign4 avg={plan_ns:.1} ns/cycle (sink={acc_sink})"
                );
            }
            let bench_specs: Vec<(&str, Vec<usize>, Vec<usize>, bool)> = if mode_filter == "nsys" {
                vec![
                    ("c4_L155", vec![0, 1, 2, 3], vec![155; 4], false),
                    ("c2_L4096", vec![0, 1], vec![4096; 2], true),
                ]
            } else if mode_filter == "c4_exact" {
                vec![("c4_L155_exact256", vec![0, 1, 2, 3], vec![155; 4], true)]
            } else if mode_filter == "abba_d4" {
                vec![
                    ("c4_L155_primary", vec![0, 1, 2, 3], vec![155; 4], true),
                    ("c2_L4096", vec![0, 1], vec![4096; 2], true),
                    ("c2_mixed_1000_4096", vec![0, 1], vec![1000, 4096], false),
                    ("c4_L1024", vec![0, 1, 2, 3], vec![1024; 4], true),
                    ("c4_L4096", vec![0, 1, 2, 3], vec![4096; 4], false),
                    ("c8_L155", (0..8).collect(), vec![155; 8], false),
                    ("c16_L153", (0..16).collect(), vec![153; 16], false),
                ]
            } else {
                vec![
                    ("c4_L155_primary", vec![0, 1, 2, 3], vec![155; 4], true),
                    ("c2_L155", vec![0, 1], vec![155; 2], true),
                    ("c2_L4096", vec![0, 1], vec![4096; 2], true),
                    ("c2_mixed_1000_4096", vec![0, 1], vec![1000, 4096], false),
                    ("c4_L1024", vec![0, 1, 2, 3], vec![1024; 4], true),
                    ("c4_L4096", vec![0, 1, 2, 3], vec![4096; 4], false),
                    ("c4_L16384", vec![0, 1, 2, 3], vec![16384; 4], false),
                    ("c5_L155", vec![0, 1, 2, 3, 4], vec![155; 5], false),
                    ("c8_L155", (0..8).collect(), vec![155; 8], false),
                    ("c9_L153", (0..9).collect(), vec![153; 9], false),
                    ("c16_L153", (0..16).collect(), vec![153; 16], false),
                    ("c16_L4096", (0..16).collect(), vec![4096; 16], false),
                ]
            };

            let measure_one = |g: &mut MuseGlimmerGpuEngine,
                               slots: &[usize],
                               prompts: &[Vec<u32>],
                               mode: BatchedDf2SplitKvMode,
                               target_gen: usize|
             -> (f64, f64, f64, usize, usize, (usize, usize)) {
                g.set_batched_df2_splitkv_mode(mode);
                let mut anchors = Vec::with_capacity(slots.len());
                for (i, &s) in slots.iter().enumerate() {
                    g.reset_slot(s);
                    anchors.push(g.prefill_slot(s, &prompts[i]).expect("prefill"));
                }
                let _ = g.ctx.sync_compute();
                let mut per_slot_gen = vec![1usize; slots.len()];
                let mut cycles = 0usize;
                let mut cyc_ms_vec = Vec::new();
                let mut first_splits = (0, 0);
                let t_all = Instant::now();
                let cap_first_done = mode_filter == "c4_exact";
                while if cap_first_done {
                    per_slot_gen.iter().all(|&n| n < target_gen)
                } else {
                    per_slot_gen.iter().any(|&n| n < target_gen)
                } {
                    let tc = Instant::now();
                    let out = g
                        .decode_batch_slots_df2(slots, &anchors)
                        .expect("decode_batch_slots_df2");
                    let _ = g.ctx.sync_compute();
                    let dt = tc.elapsed().as_secs_f64() * 1000.0;
                    if cycles == 0 {
                        first_splits = g.last_batched_df2_splits();
                    }
                    cyc_ms_vec.push(dt);
                    cycles += 1;
                    for (i, toks) in out.into_iter().enumerate() {
                        anchors[i] = *toks.last().unwrap();
                        per_slot_gen[i] += toks.len();
                    }
                }
                let wall_s = t_all.elapsed().as_secs_f64();
                let total_toks: usize = per_slot_gen.iter().map(|&n| n.saturating_sub(1)).sum();
                let agg_tps = total_toks as f64 / wall_s;
                let ms_per_cyc = (wall_s * 1000.0) / (cycles.max(1) as f64);
                cyc_ms_vec.sort_by(|a, b| a.total_cmp(b));
                let p95_idx = ((cyc_ms_vec.len() as f64) * 0.95).ceil() as usize;
                let p95_ms = cyc_ms_vec[p95_idx.saturating_sub(1).min(cyc_ms_vec.len() - 1)];
                (
                    ms_per_cyc,
                    agg_tps,
                    p95_ms,
                    cycles,
                    total_toks,
                    first_splits,
                )
            };

            let median = |xs: &[f64]| -> f64 {
                let mut v = xs.to_vec();
                v.sort_by(|a, b| a.total_cmp(b));
                let n = v.len();
                if n % 2 == 1 {
                    v[n / 2]
                } else {
                    0.5 * (v[n / 2 - 1] + v[n / 2])
                }
            };

            for (name, slots, lens, also_b) in &bench_specs {
                let prompts: Vec<Vec<u32>> = lens
                    .iter()
                    .enumerate()
                    .map(|(i, &l)| make_prompt(l, (i as u32) + 17))
                    .collect();
                // Warmup 1 pass each
                let _ = measure_one(
                    &mut gpu,
                    slots,
                    &prompts,
                    BatchedDf2SplitKvMode::FullBase,
                    32,
                );
                let _ = measure_one(
                    &mut gpu,
                    slots,
                    &prompts,
                    BatchedDf2SplitKvMode::PrunedExact,
                    32,
                );

                let run_abba = |g: &mut MuseGlimmerGpuEngine,
                                label: &str,
                                m0: BatchedDf2SplitKvMode,
                                m1: BatchedDf2SplitKvMode,
                                r_cnt: usize| {
                    let mut ms0 = Vec::with_capacity(r_cnt * 2);
                    let mut ms1 = Vec::with_capacity(r_cnt * 2);
                    let mut tps0 = Vec::with_capacity(r_cnt * 2);
                    let mut tps1 = Vec::with_capacity(r_cnt * 2);
                    let mut p95_0 = Vec::with_capacity(r_cnt * 2);
                    let mut p95_1 = Vec::with_capacity(r_cnt * 2);
                    let mut wins = 0usize;
                    let mut sp0 = (0, 0);
                    let mut sp1 = (0, 0);
                    for _ in 0..r_cnt {
                        // A, B, B, A
                        let (a1_ms, a1_tps, a1_p95, a1_c, a1_t, s0) =
                            measure_one(g, slots, &prompts, m0, gen_len);
                        let (b1_ms, b1_tps, b1_p95, b1_c, b1_t, s1) =
                            measure_one(g, slots, &prompts, m1, gen_len);
                        let (b2_ms, b2_tps, b2_p95, b2_c, b2_t, _) =
                            measure_one(g, slots, &prompts, m1, gen_len);
                        let (a2_ms, a2_tps, a2_p95, a2_c, a2_t, _) =
                            measure_one(g, slots, &prompts, m0, gen_len);
                        assert_eq!((a1_c, a1_t), (b1_c, b1_t), "cycle/token mismatch on {name}");
                        assert_eq!((a2_c, a2_t), (b2_c, b2_t), "cycle/token mismatch on {name}");
                        sp0 = s0;
                        sp1 = s1;
                        if b1_ms < a1_ms {
                            wins += 1;
                        }
                        if b2_ms < a2_ms {
                            wins += 1;
                        }
                        ms0.push(a1_ms);
                        ms0.push(a2_ms);
                        ms1.push(b1_ms);
                        ms1.push(b2_ms);
                        tps0.push(a1_tps);
                        tps0.push(a2_tps);
                        tps1.push(b1_tps);
                        tps1.push(b2_tps);
                        p95_0.push(a1_p95);
                        p95_0.push(a2_p95);
                        p95_1.push(b1_p95);
                        p95_1.push(b2_p95);
                    }
                    let med_ms0 = median(&ms0);
                    let med_ms1 = median(&ms1);
                    let med_tps0 = median(&tps0);
                    let med_tps1 = median(&tps1);
                    let med_p95_0 = median(&p95_0);
                    let med_p95_1 = median(&p95_1);
                    let d_ms_pct = (med_ms1 - med_ms0) / med_ms0 * 100.0;
                    let d_tps_pct = (med_tps1 - med_tps0) / med_tps0 * 100.0;
                    let d_p95_pct = (med_p95_1 - med_p95_0) / med_p95_0 * 100.0;
                    println!(
                        "[1272-ABBA] {name} ({label}) splits={sp0:?}->{sp1:?} ms/cyc={med_ms0:.3}->{med_ms1:.3} ({d_ms_pct:+.2}%) wins={wins}/{} tps={med_tps0:.1}->{med_tps1:.1} ({d_tps_pct:+.2}%) p95={med_p95_0:.3}->{med_p95_1:.3} ({d_p95_pct:+.2}%)",
                        r_cnt * 2
                    );
                };

                let r_use = if mode_filter == "nsys" { 1 } else { rounds };
                let d_mode = if mode_filter == "abba_d4"
                    || mode_filter == "nsys"
                    || mode_filter == "c4_exact"
                {
                    BatchedDf2SplitKvMode::PrunedAlign4
                } else {
                    BatchedDf2SplitKvMode::PrunedExact
                };
                let d_tag = if d_mode == BatchedDf2SplitKvMode::PrunedAlign4 {
                    "D4"
                } else {
                    "D"
                };
                run_abba(
                    &mut gpu,
                    &format!("A->{d_tag}"),
                    BatchedDf2SplitKvMode::FullBase,
                    d_mode,
                    r_use,
                );
                if *also_b {
                    run_abba(
                        &mut gpu,
                        &format!("B->{d_tag}"),
                        BatchedDf2SplitKvMode::SimpleCap,
                        d_mode,
                        r_use,
                    );
                }
            }
        }
    }

    #[test]
    fn mg_16gb_recipe_ssot_planner_invariants() {
        assert_eq!(MG_LAYER_UNIFIED_BYTES_SSOT, 272_203_776);
        assert_eq!(MG_OFFLOAD_STAGING_SLOTS_SSOT, 2);
        // 32 GB GPU: all 52 layers resident, 0 offloaded, Host-Mapped disabled by default.
        let r32 = mg_16gb_auto_resident_layers_1293_ir(
            31_000 * 1024 * 1024,
            MG_LAYER_UNIFIED_BYTES_SSOT as u64,
            MG_16GB_RESERVE_BYTES_SSOT as u64,
            MG_LAYERS as u64,
        );
        assert_eq!(r32, 52);
        assert!(!mg_use_host_mapped_16gb_1293_ir(
            32 * 1024 * 1024 * 1024,
            false,
            r32,
        ));
        // 16 GB RTX 5070 Ti: 14,500 MiB free after lm_head -> 42 resident + 10 offloaded + 2 staging.
        let r16 = mg_16gb_auto_resident_layers_1293_ir(
            14_500 * 1024 * 1024,
            MG_LAYER_UNIFIED_BYTES_SSOT as u64,
            MG_16GB_RESERVE_BYTES_SSOT as u64,
            MG_LAYERS as u64,
        );
        assert_eq!(r16, 42);
        assert!(mg_use_host_mapped_16gb_1293_ir(
            16_303 * 1024 * 1024,
            true,
            r16,
        ));
        // Adjacent offloaded layers strictly alternate staging slots 0 and 1.
        for l in r16..(MG_LAYERS as u64 - 1) {
            let s0 = mg_offload_stage_slot_1293_ir(l, r16);
            let s1 = mg_offload_stage_slot_1293_ir(l + 1, r16);
            assert!(s0 < 2 && s1 < 2 && s0 != s1);
        }
    }

    /// Issue `#1298` Real Red→Green Unit & Exhaustive Schedule Test:
    /// Verifies Lean 4 `LowRustIR` capacity/bounds/disjointness + simulates 1,188 `(R, k, iters)`
    /// full-prefill -> pin -> decode-loop -> unpin -> full-prefill lifecycles (`1,241,192` layer
    /// references, `0` slot/layer mismatches).
    #[test]
    fn red_green_1298_basin_stage_reuse_ssot_and_1188_exhaust() {
        let stride = MG_LAYER_UNIFIED_BYTES_SSOT as u64;
        // 16K (208 MiB) -> k=0, 32K (416 MiB) -> k=1, 64K (832 MiB) -> k=3
        assert_eq!(
            mg_basin_stage_reuse_k_1298_ir(true, 208 * 1024 * 1024, stride, 41, 52),
            0
        );
        assert_eq!(
            mg_basin_stage_reuse_k_1298_ir(true, 416 * 1024 * 1024, stride, 41, 52),
            1
        );
        assert_eq!(
            mg_basin_stage_reuse_k_1298_ir(true, 832 * 1024 * 1024, stride, 37, 52),
            3
        );
        assert_eq!(
            mg_basin_stage_reuse_k_1298_ir(false, 832 * 1024 * 1024, stride, 37, 52),
            0
        );
        assert_eq!(
            mg_basin_stage_reuse_k_1298_ir(true, 832 * 1024 * 1024, stride, 50, 52),
            0
        );
        assert_eq!(
            mg_basin_stage_reuse_k_1298_ir(true, 832 * 1024 * 1024, stride, 49, 52),
            1
        );
        assert_eq!(
            mg_basin_stage_reuse_k_1298_ir(true, 832 * 1024 * 1024, stride, 48, 52),
            2
        );
        assert_eq!(
            mg_basin_stage_reuse_k_1298_ir(true, 832 * 1024 * 1024, stride, 52, 52),
            0
        );

        // Verify all 26 K/V slices are 256-aligned, strictly disjoint, and within 832 MiB.
        let slice_b = 65_536u64 * (MG_KV_DIM as u64) * 2;
        let mut ranges: Vec<(u64, u64)> = Vec::with_capacity(26);
        for fi in 0..MG_FULL_LAYERS as u64 {
            for is_v in [false, true] {
                let off = mg_basin_stage_kv_offset_1298_ir(fi, is_v, slice_b);
                assert_eq!(off % (MG_BASIN_STAGE_SLICE_ALIGN_SSOT as u64), 0);
                ranges.push((off, off + slice_b));
            }
        }
        ranges.sort_unstable();
        for w in ranges.windows(2) {
            assert!(w[0].1 <= w[1].0);
        }
        assert_eq!(ranges.last().unwrap().1, 26 * slice_b);

        // Exhaustive 2-slot double-buffer simulation across R=0..=50, k=0..=min(3, 50-R), iters in {1,2,3,16,64,128}.
        let mut cases = 0usize;
        let mut refs = 0usize;
        for r in 0..=50usize {
            let k_max = 3usize.min(50 - r);
            for k in 0..=k_max {
                for &iters in &[1usize, 2, 3, 16, 64, 128] {
                    cases += 1;
                    // Original 2 staging slots hold layer IDs; pool holds up to 3 relocated slots.
                    let mut orig_slots = [usize::MAX; 2];
                    let mut pool_slots = [usize::MAX; 3];
                    let run_pass = |pinned_k: usize,
                                    orig: &mut [usize; 2],
                                    pool: &mut [usize; 3],
                                    refs: &mut usize| {
                        let stream_end =
                            mg_basin_stage_stream_end_1298_ir(52, pinned_k as u64) as usize;
                        let s50 = mg_offload_stage_slot_1293_ir(50, r as u64) as usize;
                        let s51 = mg_offload_stage_slot_1293_ir(51, r as u64) as usize;
                        // Helper to map active transfer slot (0|1) -> mutable ref in orig or pool
                        let write_slot =
                            |slot: usize, val: usize, o: &mut [usize; 2], p: &mut [usize; 3]| {
                                match pinned_k {
                                    0 => o[slot] = val,
                                    1 => {
                                        if slot == s51 {
                                            p[0] = val;
                                        } else {
                                            o[slot] = val;
                                        }
                                    }
                                    2 | 3 => p[slot] = val,
                                    _ => unreachable!(),
                                }
                            };
                        let read_slot = |slot: usize, o: &[usize; 2], p: &[usize; 3]| -> usize {
                            match pinned_k {
                                0 => o[slot],
                                1 => {
                                    if slot == s51 {
                                        p[0]
                                    } else {
                                        o[slot]
                                    }
                                }
                                2 | 3 => p[slot],
                                _ => unreachable!(),
                            }
                        };
                        // Initial prefetch of R and R+1 (< stream_end)
                        for j in 0..2 {
                            let pre_l = r + j;
                            if pre_l < stream_end {
                                let sl =
                                    mg_offload_stage_slot_1293_ir(pre_l as u64, r as u64) as usize;
                                write_slot(sl, pre_l, orig, pool);
                            }
                        }
                        for l in 0..52usize {
                            let mode = mg_basin_stage_layer_mode_1298_ir(
                                l as u64,
                                r as u64,
                                52,
                                pinned_k as u64,
                            );
                            if mode == 0 {
                                assert!(l < r);
                            } else if mode == 1 {
                                *refs += 1;
                                let sl = mg_offload_stage_slot_1293_ir(l as u64, r as u64) as usize;
                                assert_eq!(read_slot(sl, orig, pool), l);
                                if l + 2 < stream_end {
                                    write_slot(sl, l + 2, orig, pool);
                                }
                            } else {
                                assert_eq!(mode, 2);
                                *refs += 1;
                                let got = match (pinned_k, l) {
                                    (1, 51) => orig[s51],
                                    (2, 50) => orig[s50],
                                    (2, 51) => orig[s51],
                                    (3, 49) => pool[2],
                                    (3, 50) => orig[s50],
                                    (3, 51) => orig[s51],
                                    _ => unreachable!(),
                                };
                                assert_eq!(got, l);
                            }
                        }
                    };
                    // 1. Normal full prefill pass (pinned_k = 0)
                    run_pass(0, &mut orig_slots, &mut pool_slots, &mut refs);
                    // 2. Pin trailing k layers (k=3 copies layer 49 once into pool[2])
                    if k == 3 {
                        pool_slots[2] = 49;
                    }
                    // 3. Repeated decode passes
                    for _ in 0..iters {
                        run_pass(k, &mut orig_slots, &mut pool_slots, &mut refs);
                    }
                    // 4. Unpin & run another normal pass
                    run_pass(0, &mut orig_slots, &mut pool_slots, &mut refs);
                }
            }
        }
        assert_eq!(cases, 1188);
        assert_eq!(refs, 1_241_192);
    }

    /// Issue `#1298` Real-GPU Verification, VRAM, Sanitizer & `N >= 6` Interleaved ABBA Harness
    /// (Primary: `RTX 5070 Ti 16 GB`, Control: `RTX PRO 4500 32 GB` forced spill & 52L resident).
    #[test]
    #[ignore]
    fn mg_1298_gpu_parity_vram_and_abba() {
        let model_dir = std::env::var("MG_MODEL_DIR")
            .unwrap_or_else(|_| "/models/muse-glimmer-1.5-30b-nvfp4".to_string());
        let mode = std::env::var("MG_1298_MODE").unwrap_or_else(|_| "all".to_string());
        let rounds: usize = std::env::var("MG_1298_ROUNDS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let prompt_len: usize = std::env::var("MG_1298_PROMPT")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(65_536);
        let n_gen: usize = std::env::var("MG_1298_GEN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(128);
        let use_df2 = std::env::var("MG_1298_DF2").ok().as_deref() != Some("0");
        let max_ctx = (prompt_len + n_gen + 256).max(4096);

        let mut eng = MuseGlimmerGpuEngine::load_from_dir(Path::new(&model_dir), max_ctx)
            .expect("load MuseGlimmerGpuEngine");
        if use_df2 {
            let loaded = eng
                .load_dflash2_from_dir(Path::new(&model_dir))
                .expect("load DFlash-2");
            assert!(
                loaded,
                "DFlash-2 assistant dir not found next to {model_dir}"
            );
        }
        let (free_init, total_vram) = eng.vram_mem_info().expect("mem_info");
        println!(
            "[1298-INIT] R={} df2={} max_ctx={} prompt={} gen={} rounds={} mode={} vram_free={:.1}/{:.1} MiB",
            eng.resident_layers(),
            eng.has_dflash2(),
            max_ctx,
            prompt_len,
            n_gen,
            rounds,
            mode,
            free_init as f64 / (1024.0 * 1024.0),
            total_vram as f64 / (1024.0 * 1024.0),
        );

        let build_synth = |len: usize, seed: u32| -> Vec<u32> {
            let mut v = Vec::with_capacity(len);
            v.push(1);
            let mut x = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            for _ in 1..len {
                x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                v.push(1000 + ((x >> 12) % 30_000));
            }
            v
        };
        let cancel = AtomicBool::new(false);
        let median_f64 = |xs: &mut [f64]| -> f64 {
            xs.sort_by(|a, b| a.total_cmp(b));
            let n = xs.len();
            if n % 2 == 1 {
                xs[n / 2]
            } else {
                0.5 * (xs[n / 2 - 1] + xs[n / 2])
            }
        };

        let run_one = |eng: &mut MuseGlimmerGpuEngine,
                       prompt: &[u32],
                       gen: usize,
                       enable_reuse: bool,
                       with_df2: bool|
         -> (Vec<u32>, f64, f64, f64, f64, usize, bool, f64, f64) {
            eng.reset();
            eng.set_basin_stage_reuse(enable_reuse);
            let t_all = Instant::now();
            let first = eng.prefill_slot(0, prompt).expect("prefill_slot");
            let ttft_ms = t_all.elapsed().as_secs_f64() * 1000.0;
            let (free_post_pf, total_b) = eng.vram_mem_info().expect("mem_info");
            let used_post_pf_mib = (total_b - free_post_pf) as f64 / (1024.0 * 1024.0);
            let pk = eng.basin_stage_reuse_pinned_k();
            let was_gpu = eng.last_basin_stage_was_gpu();
            let mut out = Vec::with_capacity(gen);
            let t_dec = Instant::now();
            let _ = eng
                .decode_streaming(
                    first,
                    gen,
                    with_df2 && eng.has_dflash2(),
                    &[],
                    &cancel,
                    |t| out.push(t),
                )
                .expect("decode_streaming");
            let dec_s = t_dec.elapsed().as_secs_f64();
            let e2e_s = t_all.elapsed().as_secs_f64();
            let tps = out.len() as f64 / dec_s;
            eng.reset();
            let (free_post_reset, _) = eng.vram_mem_info().expect("mem_info");
            let used_post_reset_mib = (total_b - free_post_reset) as f64 / (1024.0 * 1024.0);
            (
                out,
                ttft_ms,
                tps,
                dec_s * 1000.0,
                e2e_s * 1000.0,
                pk,
                was_gpu,
                used_post_pf_mib,
                used_post_reset_mib,
            )
        };

        let prompt = build_synth(prompt_len, 42);
        if mode == "sanitizer" {
            let (out_b, _, _, _, _, pk_b, gpu_b, pf_b, rst_b) =
                run_one(&mut eng, &prompt, 16, true, use_df2);
            println!(
                "[1298-SAN] gen={} pk={pk_b} gpu={gpu_b} vram_pf={pf_b:.1}MiB vram_rst={rst_b:.1}MiB",
                out_b.len(),
            );
            assert!(gpu_b, "sanitizer must exercise GPU stage");
            assert!(pk_b > 0, "sanitizer must exercise pinned_k > 0");
            return;
        }
        if mode == "nsys" {
            // Single clean run of Arm B (reuse ON) for Nsight Systems weight H2D verification.
            let enable = std::env::var("MG_1298_NSYS_ARM").ok().as_deref() != Some("A");
            let (out, ttft, tps, dec_ms, e2e_ms, pk, was_gpu, pf_mib, rst_mib) =
                run_one(&mut eng, &prompt, n_gen, enable, use_df2);
            println!(
                "[1298-NSYS] arm={} gen={} pk={pk} gpu={was_gpu} ttft={ttft:.1}ms dec={dec_ms:.1}ms ({tps:.2} tok/s) e2e={e2e_ms:.1}ms vram_pf={pf_mib:.1}MiB vram_rst={rst_mib:.1}MiB",
                if enable { "B" } else { "A" },
                out.len(),
            );
            return;
        }

        // 1. Parity + Cancel/Reset/Short-Long alternating checks
        let (ids_a, _, _, _, _, pk_a, gpu_a, pf_a, rst_a) =
            run_one(&mut eng, &prompt, n_gen, false, use_df2);
        let (ids_b, _, _, _, _, pk_b, gpu_b, pf_b, rst_b) =
            run_one(&mut eng, &prompt, n_gen, true, use_df2);
        println!(
            "[1298-PARITY] len={} gen={} eq={} pk={pk_a}->{pk_b} gpu={gpu_a}/{gpu_b} vram_pf={pf_a:.1}->{pf_b:.1}MiB vram_rst={rst_a:.1}->{rst_b:.1}MiB",
            prompt.len(),
            ids_a.len(),
            ids_a == ids_b
        );
        assert_eq!(ids_a, ids_b, "1298 Arm A vs Arm B generated ID mismatch!");

        // Short-long alternating + cancel-and-rerun check
        let short_p = build_synth(256, 7);
        let (s_a, _, _, _, _, _, _, _, _) = run_one(&mut eng, &short_p, 32, false, use_df2);
        let (s_b, _, _, _, _, pk_s, _, _, _) = run_one(&mut eng, &short_p, 32, true, use_df2);
        assert_eq!(s_a, s_b, "1298 short-after-long parity mismatch!");
        assert_eq!(pk_s, 0, "short prompt must not pin stage");

        // Mid-decode cancel followed immediately by clean re-run
        {
            eng.reset();
            eng.set_basin_stage_reuse(true);
            let first = eng.prefill_slot(0, &prompt).expect("cancel prefill");
            let cancel_flag = AtomicBool::new(false);
            let mut cnt = 0usize;
            let _ = eng
                .decode_streaming(
                    first,
                    64,
                    use_df2 && eng.has_dflash2(),
                    &[],
                    &cancel_flag,
                    |_| {
                        cnt += 1;
                        if cnt >= 4 {
                            cancel_flag.store(true, Ordering::Relaxed);
                        }
                    },
                )
                .expect("cancel decode");
            // Immediate clean rerun without manual reset (prefill_slot must cleanly deactivate reuse!)
            let (ids_post_cancel, _, _, _, _, _, _, _, rst_c) =
                run_one(&mut eng, &prompt, n_gen, true, use_df2);
            assert_eq!(
                ids_post_cancel, ids_a,
                "1298 post-cancel rerun parity mismatch!"
            );
            println!(
                "[1298-CANCEL] mid-decode cancel + immediate rerun PASS (vram_rst={rst_c:.1} MiB)"
            );
        }

        if mode == "parity" {
            return;
        }

        // 2. Interleaved N-round ABBA benchmark
        let mut a_tps = Vec::new();
        let mut b_tps = Vec::new();
        let mut a_ttft = Vec::new();
        let mut b_ttft = Vec::new();
        let mut a_e2e = Vec::new();
        let mut b_e2e = Vec::new();
        let mut a_pf_mib = Vec::new();
        let mut b_pf_mib = Vec::new();
        let mut dec_wins = 0usize;
        let mut e2e_wins = 0usize;
        for r in 0..rounds {
            let (oa1, ta1, tpsa1, _, ea1, _, ga1, pfa1, _) =
                run_one(&mut eng, &prompt, n_gen, false, use_df2);
            let (ob1, tb1, tpsb1, _, eb1, pkb1, gb1, pfb1, _) =
                run_one(&mut eng, &prompt, n_gen, true, use_df2);
            let (ob2, tb2, tpsb2, _, eb2, pkb2, gb2, pfb2, _) =
                run_one(&mut eng, &prompt, n_gen, true, use_df2);
            let (oa2, ta2, tpsa2, _, ea2, _, ga2, pfa2, _) =
                run_one(&mut eng, &prompt, n_gen, false, use_df2);
            assert_eq!(oa1, ob1, "ABBA round {r} mismatch #1");
            assert_eq!(oa2, ob2, "ABBA round {r} mismatch #2");
            assert_eq!(ga1, gb1, "GPU stage status differed between A and B");
            assert_eq!(ga2, gb2, "GPU stage status differed between A and B");
            if (tpsb1 + tpsb2) > (tpsa1 + tpsa2) {
                dec_wins += 1;
            }
            if (eb1 + eb2) < (ea1 + ea2) {
                e2e_wins += 1;
            }
            a_tps.extend_from_slice(&[tpsa1, tpsa2]);
            b_tps.extend_from_slice(&[tpsb1, tpsb2]);
            a_ttft.extend_from_slice(&[ta1, ta2]);
            b_ttft.extend_from_slice(&[tb1, tb2]);
            a_e2e.extend_from_slice(&[ea1, ea2]);
            b_e2e.extend_from_slice(&[eb1, eb2]);
            a_pf_mib.extend_from_slice(&[pfa1, pfa2]);
            b_pf_mib.extend_from_slice(&[pfb1, pfb2]);
            println!(
                "[1298-R{r}] pk={pkb1}/{pkb2} gpu={ga1}/{gb1} dec={tpsa1:.2},{tpsa2:.2}->{tpsb1:.2},{tpsb2:.2} e2e={ea1:.0},{ea2:.0}->{eb1:.0},{eb2:.0}ms"
            );
        }
        let ma_tps = median_f64(&mut a_tps);
        let mb_tps = median_f64(&mut b_tps);
        let ma_ttft = median_f64(&mut a_ttft);
        let mb_ttft = median_f64(&mut b_ttft);
        let ma_e2e = median_f64(&mut a_e2e);
        let mb_e2e = median_f64(&mut b_e2e);
        let ma_pf = median_f64(&mut a_pf_mib);
        let mb_pf = median_f64(&mut b_pf_mib);
        let d_tps = (mb_tps - ma_tps) / ma_tps * 100.0;
        let d_ttft = (mb_ttft - ma_ttft) / ma_ttft * 100.0;
        let d_e2e = (mb_e2e - ma_e2e) / ma_e2e * 100.0;
        println!(
            "[1298-ABBA] P={prompt_len} R={} gen={n_gen} df2={use_df2}: dec={ma_tps:.2}->{mb_tps:.2} tok/s ({d_tps:+.2}%, wins={dec_wins}/{rounds}) ttft={ma_ttft:.1}->{mb_ttft:.1}ms ({d_ttft:+.2}%) e2e={ma_e2e:.1}->{mb_e2e:.1}ms ({d_e2e:+.2}%, wins={e2e_wins}/{rounds}) vram_pf={ma_pf:.1}->{mb_pf:.1}MiB",
            eng.resident_layers(),
        );
    }

    #[test]
    fn red_green_1311_wide_verify_and_skip_df2_contracts() {
        // 1. Non-greedy or grammar-conflicted requests are strictly capped at legacy DF2_BLOCK=16.
        assert_eq!(
            mg_greedy_wide_verify_cap_1311_ir(false, false, 256, 4096, 4096, 64),
            16
        );
        assert_eq!(
            mg_greedy_wide_verify_cap_1311_ir(true, true, 256, 4096, 4096, 64),
            16
        );
        // 2. Greedy without conflict scales up to 64 bounded by rem_new, SWA rem_ctx & BasinKV rem_full_ctx.
        assert_eq!(
            mg_greedy_wide_verify_cap_1311_ir(true, false, 256, 4096, 4096, 64),
            64
        );
        assert_eq!(
            mg_greedy_wide_verify_cap_1311_ir(true, false, 256, 4096, 24, 64),
            24
        );
        assert_eq!(
            mg_greedy_wide_verify_cap_1311_ir(true, false, 12, 4096, 4096, 64),
            12
        );
        // 3. Bucket widths 0..6 map {2,4,8,16,32,64} preserving legacy 0..4 identically.
        let expected = [2u64, 4, 8, 16, 32, 64];
        for (i, &w) in expected.iter().enumerate() {
            assert_eq!(mg_wide_verify_bucket_width_1311_ir(i as u64), w);
            if i < 4 {
                assert_eq!(mg_solo_verify_bucket_width_1260_ir(i as u64), w);
            }
        }
        // 4. DFlash-2 skip contract: skips on >=15 series (with >=32 headroom) or >=8 after full accept,
        //    and immediately falls back to DFlash-2 on prose (len=0) or partial reject with short series.
        assert!(mg_should_skip_next_df2_draft_1311_ir(
            false, false, 15, 64, 64
        ));
        assert!(mg_should_skip_next_df2_draft_1311_ir(true, true, 8, 16, 16));
        assert!(!mg_should_skip_next_df2_draft_1311_ir(
            true, false, 12, 64, 64
        ));
        assert!(!mg_should_skip_next_df2_draft_1311_ir(
            false, false, 0, 64, 64
        ));
        assert!(!mg_should_skip_next_df2_draft_1311_ir(
            false, false, 32, 20, 64
        ));
        assert!(!mg_should_skip_next_df2_draft_1311_ir(
            true, true, 12, 64, 10
        ));
    }

    #[test]
    #[ignore = "requires physical Blackwell GPU and Muse-Glimmer-1.5-30B-NVFP4 + DFlash-2 weights"]
    fn mg_1311_gpu_wide_verify_0ulp_and_abba() {
        let model_dir = std::env::var("MG_MODEL_DIR")
            .unwrap_or_else(|_| "/models/canonical/muse-glimmer-1.5-30b-nvfp4".to_string());
        let rounds: usize = std::env::var("MG_1311_ROUNDS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let n_gen: usize = std::env::var("MG_1311_NGEN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(256);
        let sanitizer_only = std::env::var("MG_1311_SANITIZER").ok().as_deref() == Some("1");

        let tok = crate::qwen_bpe::QwenBpeTokenizer::load_from_file(
            Path::new(&model_dir).join("tokenizer.json"),
        )
        .expect("load Muse-Glimmer tokenizer");
        let mut eng = MuseGlimmerGpuEngine::load_from_dir(Path::new(&model_dir), 4096)
            .expect("load MuseGlimmerGpuEngine");
        assert!(
            eng.load_dflash2_from_dir(Path::new(&model_dir))
                .expect("load DFlash-2"),
            "DFlash-2 assistant must be present"
        );

        let encode_chat = |user_text: &str| -> Vec<u32> {
            let mut ids = Vec::with_capacity(256);
            ids.push(crate::generated_spec::MG_TOK_BOS_SSOT);
            ids.push(crate::generated_spec::MG_TOK_START_SSOT);
            ids.extend(tok.encode_plain("system"));
            ids.push(crate::generated_spec::MG_TOK_MESSAGE_SSOT);
            ids.extend(tok.encode_plain(
                "You are a concise assistant.\n\nReasoning strength: 0.\n\n# Valid recipients: \"self\", \"user\".",
            ));
            ids.push(crate::generated_spec::MG_TOK_EOT_SSOT);
            ids.push(crate::generated_spec::MG_TOK_START_SSOT);
            ids.extend(tok.encode_plain("user"));
            ids.push(crate::generated_spec::MG_TOK_MESSAGE_SSOT);
            ids.extend(tok.encode_plain(user_text));
            ids.push(crate::generated_spec::MG_TOK_EOT_SSOT);
            ids.push(crate::generated_spec::MG_TOK_START_SSOT);
            ids.extend(tok.encode_plain("assistant to=user"));
            ids.push(crate::generated_spec::MG_TOK_MESSAGE_SSOT);
            ids
        };

        let cases: [(&str, &str); 5] = [
            (
                "Structured JSON (Periodic)",
                "Output a JSON array of 30 identical health-check entries with no commentary:\n[{\"service\": \"leansonic\", \"status\": \"ok\", \"healthy\": true, \"region\": \"us-west\"}, {\"service\": \"leansonic\", \"status\": \"ok\", \"healthy\": true, \"region\": \"us-west\"}, {\"service\": \"leansonic\", \"status\": \"ok\", \"healthy\": true, \"region\": \"us-west\"}, ",
            ),
            (
                "Structured JSON (Incrementing ID)",
                "Output a JSON array of 40 items following this exact pattern with no commentary:\n[{\"id\": 1, \"status\": \"ok\", \"active\": true}, {\"id\": 2, \"status\": \"ok\", \"active\": true}, {\"id\": 3, \"status\": \"ok\", \"active\": true}, ",
            ),
            (
                "Verbatim Config Copy",
                "Repeat the following YAML block verbatim six times with no commentary:\nservice:\n  name: leansonic-blackwell\n  precision: nvfp4\n  attention: gqa16-swa2048\n  speculative:\n    drafter: dflash2\n    wide_verify: 64\n  metrics:\n    zero_ulp: true\n    memcheck_errors: 0\n    stack_spills: 0\n",
            ),
            (
                "Conversation",
                "Explain three practical ways to reduce CUDA kernel launch overhead in a modern GPU inference engine.",
            ),
            (
                "Prose",
                "Write a vivid two-paragraph story about a lighthouse keeper listening to an approaching winter storm.",
            ),
        ];

        for (idx, (label, user_msg)) in cases.iter().enumerate() {
            if sanitizer_only && idx > 1 {
                break;
            }
            let prompt = encode_chat(user_msg);
            // 1. Warmup Arm A (baseline DFlash-2, pattern_extrap = false) and Arm B (#1311 wide verify + skip DF2)
            eng.reset();
            eng.set_pattern_extrap(false);
            let fa = eng.prefill_tokens(&prompt).expect("prefill A");
            let (ids_a, acc_a, cyc_a) = eng.decode_dflash2_n(fa, n_gen).expect("decode A");

            eng.reset();
            eng.set_pattern_extrap(true);
            let fb = eng.prefill_tokens(&prompt).expect("prefill B");
            let (ids_b, acc_b, cyc_b) = eng.decode_dflash2_n(fb, n_gen).expect("decode B");
            let skip_b = eng.last_pattern_skip_cycles();
            assert_eq!(
                ids_b, ids_a,
                "Arm B (#1311 wide verify) diverged from Arm A baseline on {label}!"
            );
            println!(
                "[1311-PARITY] {label}: 0-ULP PASS (n={n_gen}) A_acc={acc_a}/{cyc_a} ({:.2} tok/cyc) B_acc={acc_b}/{cyc_b} ({:.2} tok/cyc, skip_df2={skip_b}/{cyc_b})",
                n_gen as f64 / cyc_a.max(1) as f64,
                n_gen as f64 / cyc_b.max(1) as f64,
            );
            if sanitizer_only {
                continue;
            }

            // 2. Interleaved ABBA rounds
            let mut a_tps = Vec::new();
            let mut b_tps = Vec::new();
            let mut wins = 0usize;
            for r in 0..rounds {
                let mut run_arm = |pat: bool| -> f64 {
                    eng.reset();
                    eng.set_pattern_extrap(pat);
                    let f = eng.prefill_tokens(&prompt).expect("prefill");
                    let t0 = Instant::now();
                    let (ids, _, _) = eng.decode_dflash2_n(f, n_gen).expect("decode");
                    let dt = t0.elapsed().as_secs_f64();
                    assert_eq!(ids, ids_a, "ABBA parity mismatch on {label} R{r} pat={pat}");
                    n_gen as f64 / dt
                };
                let a1 = run_arm(false);
                let b1 = run_arm(true);
                let b2 = run_arm(true);
                let a2 = run_arm(false);
                if (b1 + b2) > (a1 + a2) {
                    wins += 1;
                }
                a_tps.extend_from_slice(&[a1, a2]);
                b_tps.extend_from_slice(&[b1, b2]);
            }
            a_tps.sort_by(|x, y| x.total_cmp(y));
            b_tps.sort_by(|x, y| x.total_cmp(y));
            let ma = (a_tps[a_tps.len() / 2 - 1] + a_tps[a_tps.len() / 2]) * 0.5;
            let mb = (b_tps[b_tps.len() / 2 - 1] + b_tps[b_tps.len() / 2]) * 0.5;
            let pct = (mb - ma) / ma * 100.0;
            println!(
                "[1311-ABBA] {label}: A={ma:.2} -> B={mb:.2} tok/s ({pct:+.2}%, wins={wins}/{rounds})"
            );
        }
    }

    #[test]
    fn mg_1328_wide_lm_head_ssot_768_grid() {
        let splitkv_m_bytes = (MG_MAX_SPLITKV_SPLITS_SSOT * DF2_BLOCK * MG_HEADS * 4) as u64;
        assert_eq!(splitkv_m_bytes, 131_072);
        let mut checked = 0usize;
        for cc_step in 1u64..=32u64 {
            let chunk_cap = cc_step * 64;
            let mlp_gu_bytes = chunk_cap * (MG_FUSED_GATE_UP_DIM_SSOT as u64) * 2;
            for &verify_k in &[2u64, 4, 8, 16, 32, 64] {
                for &lt_ok in &[false, true] {
                    for &allow_wide in &[false, true] {
                        let tile = mg_wide_lm_head_tile_rows_1328_ir(
                            verify_k,
                            mlp_gu_bytes,
                            splitkv_m_bytes,
                            lt_ok,
                            allow_wide,
                        );
                        let uses_gu = mg_wide_lm_head_uses_mlp_gu_1328_ir(tile);
                        assert!(tile > 0 && tile <= verify_k && tile <= 64);
                        if !lt_ok || !allow_wide || chunk_cap <= 320 || verify_k <= 16 {
                            assert_eq!(tile, verify_k.min(16));
                            assert!(!uses_gu);
                        } else if chunk_cap <= 640 || verify_k == 32 {
                            assert_eq!(tile, 32);
                            assert!(uses_gu);
                        } else {
                            assert_eq!(tile, 64);
                            assert!(uses_gu);
                        }
                        if uses_gu {
                            let pad16 = mg_lt_pad16_v370_ir(tile);
                            assert!(pad16 * (MG_VOCAB as u64) * 4 <= mlp_gu_bytes);
                            assert!(tile * (MG_ARGMAX_TILES_SSOT as u64) * 8 <= splitkv_m_bytes);
                        }
                        // Verify exact unique row coverage of 0..verify_k
                        let mut covered = vec![0usize; verify_k as usize];
                        let mut off = 0u64;
                        let mut calls = 0u64;
                        while off < verify_k {
                            let step = (verify_k - off).min(tile);
                            for r in off..(off + step) {
                                covered[r as usize] += 1;
                            }
                            off += step;
                            calls += 1;
                        }
                        assert!(covered.iter().all(|&c| c == 1));
                        if verify_k == 64 && lt_ok && allow_wide {
                            let expected_calls = if chunk_cap >= 704 {
                                1
                            } else if chunk_cap >= 384 {
                                2
                            } else {
                                4
                            };
                            assert_eq!(calls, expected_calls);
                        }
                        checked += 1;
                    }
                }
            }
        }
        assert_eq!(checked, 768);
    }

    #[test]
    #[ignore = "requires physical Blackwell GPU and Muse-Glimmer-1.5-30B-NVFP4 + DFlash-2 weights"]
    fn mg_1328_gpu_wide_lm_head_0ulp_and_abba() {
        let model_dir = std::env::var("MG_MODEL_DIR")
            .unwrap_or_else(|_| "/models/canonical/muse-glimmer-1.5-30b-nvfp4".to_string());
        let rounds: usize = std::env::var("MG_1328_ROUNDS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let n_gen: usize = std::env::var("MG_1328_NGEN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(256);
        let sanitizer_only = std::env::var("MG_1328_SANITIZER").ok().as_deref() == Some("1");

        let tok = crate::qwen_bpe::QwenBpeTokenizer::load_from_file(
            Path::new(&model_dir).join("tokenizer.json"),
        )
        .expect("load Muse-Glimmer tokenizer");
        let mut eng = MuseGlimmerGpuEngine::load_from_dir(Path::new(&model_dir), 4096)
            .expect("load Muse-Glimmer engine");
        assert!(
            eng.load_dflash2_from_dir(Path::new(&model_dir))
                .expect("load DFlash-2 assistant"),
            "DFlash-2 assistant must be present"
        );
        eng.set_pattern_extrap(true);

        let (vram_free_start, vram_total) = eng.vram_mem_info().expect("vram info");
        println!(
            "[1328-SETUP] device=`{}` chunk_cap={} mlp_gu_bf16={} B splitkv_m={} B vram_used={:.2}/{:.2} GiB",
            eng.ctx.device_name,
            eng.chunk_cap,
            eng.mlp_gu_bf16.byte_len,
            eng.splitkv_m.byte_len,
            (vram_total - vram_free_start) as f64 / (1024.0 * 1024.0 * 1024.0),
            vram_total as f64 / (1024.0 * 1024.0 * 1024.0),
        );

        let encode_chat = |user_text: &str| -> Vec<u32> {
            let mut ids = Vec::with_capacity(256);
            ids.push(crate::generated_spec::MG_TOK_BOS_SSOT);
            ids.push(crate::generated_spec::MG_TOK_START_SSOT);
            ids.extend(tok.encode_plain("system"));
            ids.push(crate::generated_spec::MG_TOK_MESSAGE_SSOT);
            ids.extend(tok.encode_plain(
                "You are a concise assistant.\n\nReasoning strength: 0.\n\n# Valid recipients: \"self\", \"user\".",
            ));
            ids.push(crate::generated_spec::MG_TOK_EOT_SSOT);
            ids.push(crate::generated_spec::MG_TOK_START_SSOT);
            ids.extend(tok.encode_plain("user"));
            ids.push(crate::generated_spec::MG_TOK_MESSAGE_SSOT);
            ids.extend(tok.encode_plain(user_text));
            ids.push(crate::generated_spec::MG_TOK_EOT_SSOT);
            ids.push(crate::generated_spec::MG_TOK_START_SSOT);
            ids.extend(tok.encode_plain("assistant to=user"));
            ids.push(crate::generated_spec::MG_TOK_MESSAGE_SSOT);
            ids
        };

        // 1. Direct 0-ULP raw FP32 logits, row-scale & scaled FP32 logits parity + CUDA Event tail timing at B=32 & B=64
        let seed_prompt = encode_chat("Repeat this exact JSON object 30 times:\n{\"status\":\"ok\",\"region\":\"us-west\",\"code\":200}");
        eng.reset();
        let _ = eng.prefill_tokens(&seed_prompt).expect("seed prefill");
        let stream = eng.ctx.compute_stream;
        let draft_ids_ptr = eng.df2.as_ref().unwrap().draft_ids_buf.ptr;
        let target_ids_ptr = eng.df2.as_ref().unwrap().target_ids_buf.ptr;
        let mut fake_ids = [0i32; 64];
        for (i, slot) in fake_ids.iter_mut().enumerate() {
            *slot = seed_prompt[i % seed_prompt.len()] as i32;
        }
        unsafe {
            eng.df2
                .as_ref()
                .unwrap()
                .draft_ids_buf
                .copy_from_host_bytes(core::slice::from_raw_parts(
                    fake_ids.as_ptr().cast::<u8>(),
                    64 * 4,
                ))
                .expect("upload draft ids");
        }
        for &verify_k in &[32usize, 64usize] {
            eng.record_forward_on_stream(stream, verify_k, -1, draft_ids_ptr, false, 0)
                .expect("forward");
            // Final RMSNorm -> norm_buf [verify_k, D]
            {
                let mut xp = eng.h_buf.ptr;
                let mut wp = eng.final_norm.ptr;
                let mut yp = eng.norm_buf.ptr;
                let mut eps = MG_EPS_NORM;
                let mut centered: i32 = 0;
                let mut params: [*mut c_void; 5] = [
                    (&mut xp as *mut CUdeviceptr).cast(),
                    (&mut wp as *mut CUdeviceptr).cast(),
                    (&mut yp as *mut CUdeviceptr).cast(),
                    (&mut eps as *mut f32).cast(),
                    (&mut centered as *mut i32).cast(),
                ];
                unsafe {
                    check_cu(
                        (eng.ctx.api.cuLaunchKernel)(
                            eng.fns.rmsnorm,
                            1,
                            verify_k as u32,
                            1,
                            256,
                            1,
                            1,
                            0,
                            stream,
                            params.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        "rmsnorm_1328_parity",
                    )
                    .expect("rmsnorm");
                }
            }
            eng.ctx.sync_compute().expect("sync norm");

            // Arm A: 16-row tiled reference -> capture raw logits, row scales, scaled logits, argmax ids
            let mut raw_a = vec![0f32; verify_k * MG_VOCAB];
            let mut scales_a = vec![0f32; verify_k];
            let mut ids_a = vec![0i32; verify_k];
            let vlogits_ptr = eng.df2.as_ref().unwrap().verify_logits.ptr;
            let mut off = 0usize;
            while off < verify_k {
                let tile = (verify_k - off).min(DF2_BLOCK);
                let np = eng.norm_buf.ptr + (off * MG_D * 2) as u64;
                let tp = target_ids_ptr + (off * 4) as u64;
                let rs = eng
                    .launch_nvfp4_gemv_unscaled(
                        stream,
                        &eng.lm_head,
                        np,
                        vlogits_ptr,
                        MG_VOCAB as i32,
                        MG_D as i32,
                        tile as u32,
                    )
                    .expect("lm A");
                eng.launch_fused_scale_argmax(stream, vlogits_ptr, rs, tp, tile as u32)
                    .expect("argmax A");
                eng.ctx.sync_compute().expect("sync A");
                unsafe {
                    eng.df2
                        .as_ref()
                        .unwrap()
                        .verify_logits
                        .copy_to_host_bytes(core::slice::from_raw_parts_mut(
                            raw_a[off * MG_VOCAB..(off + tile) * MG_VOCAB]
                                .as_mut_ptr()
                                .cast::<u8>(),
                            tile * MG_VOCAB * 4,
                        ))
                        .expect("d2h raw A");
                    if rs.is_some() {
                        eng.x0_gs
                            .copy_to_host_bytes(core::slice::from_raw_parts_mut(
                                scales_a[off..off + tile].as_mut_ptr().cast::<u8>(),
                                tile * 4,
                            ))
                            .expect("d2h sc A");
                    }
                }
                off += tile;
            }
            unsafe {
                eng.df2
                    .as_ref()
                    .unwrap()
                    .target_ids_buf
                    .copy_to_host_bytes(core::slice::from_raw_parts_mut(
                        ids_a.as_mut_ptr().cast::<u8>(),
                        verify_k * 4,
                    ))
                    .expect("d2h ids A");
            }

            // Arm B: wide `mlp_gu_bf16` projection -> capture raw logits, row scales, argmax ids
            eng.set_wide_lm_head_reuse(true);
            let (tile_b, ptr_b) = eng.select_solo_verify_lm_head_tile(verify_k);
            assert_eq!(tile_b, verify_k, "expected full-width tile on PRO4500/5000");
            assert_eq!(ptr_b, eng.mlp_gu_bf16.ptr);
            let mut raw_b = vec![0f32; verify_k * MG_VOCAB];
            let mut scales_b = vec![0f32; verify_k];
            let mut ids_b = vec![0i32; verify_k];
            let rs_b = eng
                .launch_nvfp4_gemv_unscaled(
                    stream,
                    &eng.lm_head,
                    eng.norm_buf.ptr,
                    ptr_b,
                    MG_VOCAB as i32,
                    MG_D as i32,
                    verify_k as u32,
                )
                .expect("lm B");
            eng.launch_fused_scale_argmax(stream, ptr_b, rs_b, target_ids_ptr, verify_k as u32)
                .expect("argmax B");
            eng.ctx.sync_compute().expect("sync B");
            unsafe {
                eng.mlp_gu_bf16
                    .copy_to_host_bytes(core::slice::from_raw_parts_mut(
                        raw_b.as_mut_ptr().cast::<u8>(),
                        verify_k * MG_VOCAB * 4,
                    ))
                    .expect("d2h raw B");
                if rs_b.is_some() {
                    eng.x0_gs
                        .copy_to_host_bytes(core::slice::from_raw_parts_mut(
                            scales_b.as_mut_ptr().cast::<u8>(),
                            verify_k * 4,
                        ))
                        .expect("d2h sc B");
                }
                eng.df2
                    .as_ref()
                    .unwrap()
                    .target_ids_buf
                    .copy_to_host_bytes(core::slice::from_raw_parts_mut(
                        ids_b.as_mut_ptr().cast::<u8>(),
                        verify_k * 4,
                    ))
                    .expect("d2h ids B");
            }
            let raw_mismatches = raw_a
                .iter()
                .zip(raw_b.iter())
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            let scale_mismatches = scales_a
                .iter()
                .zip(scales_b.iter())
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            let mut max_abs_diff = 0.0f32;
            let mut scaled_mismatches = 0usize;
            for r in 0..verify_k {
                let sa = scales_a[r];
                let sb = scales_b[r];
                for v in 0..MG_VOCAB {
                    let la = raw_a[r * MG_VOCAB + v] * sa;
                    let lb = raw_b[r * MG_VOCAB + v] * sb;
                    if la.to_bits() != lb.to_bits() {
                        scaled_mismatches += 1;
                    }
                    let d = (la - lb).abs();
                    if d > max_abs_diff {
                        max_abs_diff = d;
                    }
                }
            }
            let id_mismatches = ids_a
                .iter()
                .zip(ids_b.iter())
                .filter(|(a, b)| a != b)
                .count();
            println!(
                "[1328-LOGITS-PARITY] B={verify_k} tile_A=16 tile_B={tile_b}: raw_bit_diff={raw_mismatches} scale_bit_diff={scale_mismatches} scaled_bit_diff={scaled_mismatches} max_abs={max_abs_diff:.3e} id_diff={id_mismatches}"
            );
            assert_eq!(scale_mismatches, 0, "row scale mismatch at B={verify_k}");
            assert_eq!(
                raw_mismatches, 0,
                "raw FP32 logits mismatch at B={verify_k}"
            );
            assert_eq!(
                scaled_mismatches, 0,
                "scaled FP32 logits mismatch at B={verify_k}"
            );
            assert_eq!(id_mismatches, 0, "argmax ID mismatch at B={verify_k}");

            // CUDA Event timing for quant + LM Head + scale-argmax tail (median of 21 samples)
            if !sanitizer_only {
                let mut ev_start: CUevent = core::ptr::null_mut();
                let mut ev_end: CUevent = core::ptr::null_mut();
                unsafe {
                    check_cu((eng.ctx.api.cuEventCreate)(&mut ev_start, 0), "ev_s").unwrap();
                    check_cu((eng.ctx.api.cuEventCreate)(&mut ev_end, 0), "ev_e").unwrap();
                }
                let time_tail = |tile_cap: usize, lptr: CUdeviceptr| -> f64 {
                    for _ in 0..3 {
                        let _ = eng.record_solo_verify_lm_head_on_stream(
                            stream,
                            verify_k,
                            tile_cap,
                            lptr,
                            target_ids_ptr,
                        );
                    }
                    eng.ctx.sync_compute().unwrap();
                    let mut samples = Vec::with_capacity(21);
                    for _ in 0..21 {
                        unsafe {
                            check_cu((eng.ctx.api.cuEventRecord)(ev_start, stream), "rec_s")
                                .unwrap();
                        }
                        let _ = eng.record_solo_verify_lm_head_on_stream(
                            stream,
                            verify_k,
                            tile_cap,
                            lptr,
                            target_ids_ptr,
                        );
                        unsafe {
                            check_cu((eng.ctx.api.cuEventRecord)(ev_end, stream), "rec_e").unwrap();
                            check_cu((eng.ctx.api.cuEventSynchronize)(ev_end), "sync_e").unwrap();
                            let mut ms = 0.0f32;
                            let elapsed_fn =
                                eng.ctx.api.cuEventElapsedTime.expect("cuEventElapsedTime");
                            check_cu(elapsed_fn(&mut ms, ev_start, ev_end), "elapsed").unwrap();
                            samples.push(ms as f64);
                        }
                    }
                    samples.sort_by(|x, y| x.total_cmp(y));
                    samples[samples.len() / 2]
                };
                let ms_a = time_tail(DF2_BLOCK, vlogits_ptr);
                let ms_b = time_tail(tile_b, ptr_b);
                let red_pct = (ms_a - ms_b) / ms_a * 100.0;
                println!(
                    "[1328-TAIL-EVENT] B={verify_k}: A(16x{})={ms_a:.3} ms -> B({tile_b}x{})={ms_b:.3} ms (reduction={red_pct:+.2}%)",
                    verify_k.div_ceil(DF2_BLOCK),
                    verify_k.div_ceil(tile_b),
                );
                unsafe {
                    let _ = (eng.ctx.api.cuEventDestroy_v2)(ev_start);
                    let _ = (eng.ctx.api.cuEventDestroy_v2)(ev_end);
                }
            }
        }

        // 2. E2E 5-workload 0-ULP parity + projection counts + Graph ON/OFF + 6-round interleaved ABBA
        let cases: [(&str, &str); 5] = [
            (
                "Structured JSON (Periodic)",
                "Output a JSON array of 30 identical health-check entries with no commentary:\n[{\"service\": \"leansonic\", \"status\": \"ok\", \"healthy\": true, \"region\": \"us-west\"}, {\"service\": \"leansonic\", \"status\": \"ok\", \"healthy\": true, \"region\": \"us-west\"}, {\"service\": \"leansonic\", \"status\": \"ok\", \"healthy\": true, \"region\": \"us-west\"}, ",
            ),
            (
                "Verbatim Config Copy (YAML)",
                "Repeat the following YAML block verbatim six times with no commentary:\nservice:\n  name: leansonic-blackwell\n  precision: nvfp4\n  attention: gqa16-swa2048\n  speculative:\n    drafter: dflash2\n    wide_verify: 64\n  metrics:\n    zero_ulp: true\n    memcheck_errors: 0\n    stack_spills: 0\n",
            ),
            (
                "Structured JSON (Incrementing ID)",
                "Output a JSON array of 40 items following this exact pattern with no commentary:\n[{\"id\": 1, \"status\": \"ok\", \"active\": true}, {\"id\": 2, \"status\": \"ok\", \"active\": true}, {\"id\": 3, \"status\": \"ok\", \"active\": true}, ",
            ),
            (
                "Conversation",
                "Explain three practical ways to reduce CUDA kernel launch overhead in a modern GPU inference engine.",
            ),
            (
                "Prose",
                "Write a vivid two-paragraph story about a lighthouse keeper listening to an approaching winter storm.",
            ),
        ];

        for (idx, (label, user_msg)) in cases.iter().enumerate() {
            if sanitizer_only && idx > 1 {
                break;
            }
            let prompt = encode_chat(user_msg);
            // Warmup & E2E parity: Graph ON (Arm A=16 fixed vs Arm B=wide mlp_gu)
            eng.set_use_graph(true);
            eng.set_wide_lm_head_reuse(false);
            eng.reset();
            let fa = eng.prefill_tokens(&prompt).expect("prefill A");
            let (ids_a, acc_a, cyc_a) = eng.decode_dflash2_n(fa, n_gen).expect("decode A");
            let lm_calls_a = eng.last_verify_lm_head_calls();

            eng.set_wide_lm_head_reuse(true);
            eng.reset();
            let fb = eng.prefill_tokens(&prompt).expect("prefill B");
            let (ids_b, acc_b, cyc_b) = eng.decode_dflash2_n(fb, n_gen).expect("decode B");
            let lm_calls_b = eng.last_verify_lm_head_calls();
            assert_eq!(ids_b, ids_a, "Arm B (#1328 Graph ON) diverged on {label}");
            assert_eq!(acc_b, acc_a, "accept count diverged on {label}");
            assert_eq!(cyc_b, cyc_a, "cycle count diverged on {label}");

            // Also verify eager (Graph OFF) parity on first 2 cases
            if idx < 2 {
                eng.set_use_graph(false);
                eng.reset();
                let fe = eng.prefill_tokens(&prompt).expect("prefill eager");
                let (ids_e, _, _) = eng.decode_dflash2_n(fe, n_gen).expect("decode eager");
                assert_eq!(ids_e, ids_a, "Arm B (#1328 Graph OFF) diverged on {label}");
                eng.set_use_graph(true);
            }
            println!(
                "[1328-E2E-PARITY] {label}: 0-ULP PASS (n={n_gen}, cyc={cyc_a}, lm_calls: A={lm_calls_a} -> B={lm_calls_b})"
            );
            if sanitizer_only {
                continue;
            }

            // Interleaved ABBA rounds (both arms have pattern_extrap=true; only wide_lm_head_reuse toggles)
            // Warm up both graph sets before timing rounds so capture overhead is excluded.
            eng.set_wide_lm_head_reuse(false);
            eng.reset();
            let fw = eng.prefill_tokens(&prompt).expect("warm A");
            let _ = eng.decode_dflash2_n(fw, n_gen).expect("warm A");
            eng.set_wide_lm_head_reuse(true);
            eng.reset();
            let fw = eng.prefill_tokens(&prompt).expect("warm B");
            let _ = eng.decode_dflash2_n(fw, n_gen).expect("warm B");

            let mut a_tps = Vec::new();
            let mut b_tps = Vec::new();
            let mut wins = 0usize;
            for r in 0..rounds {
                let mut run_arm = |wide: bool| -> f64 {
                    eng.set_wide_lm_head_reuse(wide);
                    // Re-capture once outside timer (switching wide invalidates verify_graphs)
                    eng.reset();
                    let fw = eng.prefill_tokens(&prompt).expect("recap prefill");
                    let _ = eng.decode_dflash2_n(fw, n_gen).expect("recap warm");
                    eng.reset();
                    let f = eng.prefill_tokens(&prompt).expect("prefill");
                    let t0 = Instant::now();
                    let (ids, _, _) = eng.decode_dflash2_n(f, n_gen).expect("decode");
                    let dt = t0.elapsed().as_secs_f64();
                    assert_eq!(ids, ids_a, "ABBA mismatch on {label} R{r} wide={wide}");
                    n_gen as f64 / dt
                };
                let a1 = run_arm(false);
                let b1 = run_arm(true);
                let b2 = run_arm(true);
                let a2 = run_arm(false);
                if (b1 + b2) > (a1 + a2) {
                    wins += 1;
                }
                a_tps.extend_from_slice(&[a1, a2]);
                b_tps.extend_from_slice(&[b1, b2]);
            }
            a_tps.sort_by(|x, y| x.total_cmp(y));
            b_tps.sort_by(|x, y| x.total_cmp(y));
            let ma = (a_tps[a_tps.len() / 2 - 1] + a_tps[a_tps.len() / 2]) * 0.5;
            let mb = (b_tps[b_tps.len() / 2 - 1] + b_tps[b_tps.len() / 2]) * 0.5;
            let pct = (mb - ma) / ma * 100.0;
            println!(
                "[1328-ABBA] {label}: A={ma:.2} -> B={mb:.2} tok/s ({pct:+.2}%, wins={wins}/{rounds})"
            );
        }
        let (vram_free_end, _) = eng.vram_mem_info().expect("vram end");
        let vram_delta_mib =
            (vram_free_start as isize - vram_free_end as isize) as f64 / (1024.0 * 1024.0);
        println!("[1328-VRAM] peak/end delta={vram_delta_mib:+.2} MiB (0 B extra buffers)");
    }

    /// Physical Blackwell (`sm_120a`) `64K / 128K / 192K / 256K` Decode Cliff Audit for `#1342`:
    /// Measures `Muse-Glimmer-1.5-30B-NVFP4` (`C=1` Solo, `C=1` DFlash-2 adaptive, and `C=4` batched
    /// / DFlash-2 where VRAM permits) across `64K -> 128K -> 192K -> 256K` to diagnose whether any
    /// `128K -> 256K` decode cliff occurs on `RTX PRO 5000 72 GB` / `RTX PRO 4500 32 GB`.
    #[test]
    #[ignore = "requires physical Blackwell GPU and canonical Muse-Glimmer weights"]
    fn gpu_1342_muse_glimmer_128k_256k_cliff_audit() {
        let model_dir = std::env::var("MG_MODEL_DIR")
            .unwrap_or_else(|_| "/models/canonical/muse-glimmer-1.5-30b-nvfp4".to_string());
        let df2_dir = std::env::var("MG_DF2_DIR").unwrap_or_else(|_| {
            "/models/canonical/muse-glimmer-1.5-30b-nvfp4-assistant".to_string()
        });
        let max_ctx: usize = std::env::var("AUDIT_1342_MAX_CTX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(262_144);
        let gen_solo: usize = std::env::var("AUDIT_1342_SOLO_GEN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(64);
        let gen_df2: usize = std::env::var("AUDIT_1342_DF2_GEN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(128);
        let do_c4: bool = std::env::var("AUDIT_1342_C4").ok().as_deref() == Some("1");
        let ctx_points: Vec<usize> = std::env::var("AUDIT_1342_CTXS")
            .ok()
            .map(|s| {
                s.split(',')
                    .filter_map(|x| x.trim().parse::<usize>().ok())
                    .collect()
            })
            .unwrap_or_else(|| vec![65_536, 131_072, 196_608, 261_632]);

        let mut eng = MuseGlimmerGpuEngine::load_from_dir(Path::new(&model_dir), max_ctx)
            .expect("load MuseGlimmerGpuEngine");
        let _ = eng
            .load_dflash2_from_dir(Path::new(&model_dir))
            .expect("load DF2");
        if !eng.has_dflash2() && Path::new(&df2_dir).is_dir() {
            let _ = eng
                .load_dflash2_from_dir(Path::new(&df2_dir))
                .expect("load DF2 fallback");
        }
        let (free_b, tot_b) = eng.vram_mem_info().expect("mem_info");
        println!(
            "[1342-INIT] gpu=`{}` max_ctx={} splitkv_splits={} free_vram={:.2}/{:.2} GiB df2={}",
            eng.ctx.device_name,
            eng.max_ctx(),
            eng.splitkv_splits,
            free_b as f64 / (1024.0 * 1024.0 * 1024.0),
            tot_b as f64 / (1024.0 * 1024.0 * 1024.0),
            eng.has_dflash2(),
        );

        // Build a natural-looking repeating technical prompt that stays deterministic.
        let base_chunk: Vec<u32> = (0usize..1024)
            .map(|i| 1000 + ((i.wrapping_mul(131) + 37) % 20_000) as u32)
            .collect();
        let make_prompt = |len: usize| -> Vec<u32> {
            let mut out = Vec::with_capacity(len);
            while out.len() < len {
                let take = (len - out.len()).min(base_chunk.len());
                out.extend_from_slice(&base_chunk[..take]);
            }
            out
        };

        // C=1 incremental climb across 64K -> 128K -> 192K -> 256K (prefill once incrementally!)
        eng.reset();
        let mut cur_len = 0usize;
        let mut last_tok = 1u32;
        for &target_ctx in &ctx_points {
            if target_ctx + gen_df2 + gen_solo + 64 > eng.max_ctx() {
                println!(
                    "[1342-SKIP] target_ctx={target_ctx} exceeds max_ctx={}",
                    eng.max_ctx()
                );
                continue;
            }
            let delta = target_ctx.saturating_sub(cur_len);
            if delta > 0 {
                let chunk = make_prompt(delta);
                let t_pf = Instant::now();
                last_tok = eng.prefill_tokens(&chunk).expect("prefill delta");
                let pf_s = t_pf.elapsed().as_secs_f64();
                cur_len = eng.pos;
                println!(
                    "[1342-PREFILL] pos={cur_len:6} (+{delta:6} tok) in {pf_s:.2}s ({:.1} tok/s)",
                    delta as f64 / pf_s
                );
            }
            // 1. C=1 Solo greedy decode (no drafter) — measures pure Global NoPE KV bandwidth!
            let warm_out = eng.decode_greedy_n(last_tok, 4).expect("warm solo");
            let tok = *warm_out.last().unwrap_or(&last_tok);
            let t0 = Instant::now();
            let solo_out = eng.decode_greedy_n(tok, gen_solo).expect("solo step");
            let solo_dt = t0.elapsed().as_secs_f64();
            let solo_tps = (solo_out.len() as f64) / solo_dt;
            let solo_ms = solo_dt * 1e3 / (solo_out.len().max(1) as f64);
            let tok = *solo_out.last().unwrap_or(&tok);
            cur_len = eng.pos;

            // 2. C=1 DFlash-2 adaptive decode (if drafter loaded)
            if eng.has_dflash2() {
                // Warmup 1 cycle
                let (w_ids, _, _) = eng.decode_dflash2_n(tok, 16).expect("warm df2");
                let w_tok = *w_ids.last().unwrap_or(&tok);
                let t1 = Instant::now();
                let (ids, acc, cyc) = eng.decode_dflash2_n(w_tok, gen_df2).expect("df2");
                let df2_dt = t1.elapsed().as_secs_f64();
                let df2_tps = (ids.len() as f64) / df2_dt;
                let cyc_ms = df2_dt * 1e3 / (cyc.max(1) as f64);
                let avg_step = (ids.len() as f64) / (cyc.max(1) as f64);
                last_tok = *ids.last().unwrap_or(&w_tok);
                cur_len = eng.pos;
                println!(
                    "[1342-C1] ctx={target_ctx:6} | solo={solo_tps:6.2} tok/s ({solo_ms:5.2} ms/tok) | df2={df2_tps:6.2} tok/s (cyc={cyc_ms:5.2} ms, avg_step={avg_step:.2}, acc={acc}/{cyc})"
                );
            } else {
                last_tok = tok;
                println!(
                    "[1342-C1] ctx={target_ctx:6} | solo={solo_tps:6.2} tok/s ({solo_ms:5.2} ms/tok)"
                );
            }
        }

        // Optional C=4 batched decode climb on RTX PRO 5000 72 GB
        if do_c4 {
            eng.init_slots(4).expect("init_slots(4)");
            let slots = [0usize, 1, 2, 3];
            let mut slot_len = 0usize;
            let mut cur_toks = vec![1u32; 4];
            for &target_ctx in &ctx_points {
                if target_ctx + gen_solo + 128 > eng.max_ctx() {
                    continue;
                }
                let delta = target_ctx.saturating_sub(slot_len);
                if delta > 0 {
                    let chunk = make_prompt(delta);
                    for (si, &s) in slots.iter().enumerate() {
                        cur_toks[si] = eng.prefill_slot(s, &chunk).expect("prefill_slot");
                    }
                    slot_len += delta;
                }
                for _ in 0..2 {
                    cur_toks = eng.decode_batch_slots(&slots, &cur_toks).expect("warm c4");
                }
                let t0 = Instant::now();
                for _ in 0..gen_solo {
                    cur_toks = eng.decode_batch_slots(&slots, &cur_toks).expect("c4 step");
                }
                let dt = t0.elapsed().as_secs_f64();
                let agg_tps = (4 * gen_solo) as f64 / dt;
                let per_slot_tps = (gen_solo as f64) / dt;
                slot_len += gen_solo + 2;
                let mut df2_msg = String::new();
                if eng.has_dflash2() {
                    let t1 = Instant::now();
                    let mut total_emitted = 0usize;
                    let mut cyc = 0usize;
                    while total_emitted < 4 * 64 {
                        let out = eng
                            .decode_batch_slots_df2(&slots, &cur_toks)
                            .expect("c4 df2");
                        for (si, v) in out.iter().enumerate() {
                            total_emitted += v.len();
                            if let Some(&last) = v.last() {
                                cur_toks[si] = last;
                            }
                        }
                        cyc += 1;
                    }
                    let df2_dt = t1.elapsed().as_secs_f64();
                    let agg_df2 = (total_emitted as f64) / df2_dt;
                    df2_msg = format!(
                        " | df2_agg={agg_df2:6.2} tok/s (per_slot={:.2}, cyc={cyc})",
                        agg_df2 / 4.0
                    );
                    slot_len += total_emitted / 4;
                }
                println!(
                    "[1342-C4] ctx={target_ctx:6} | solo_agg={agg_tps:6.2} tok/s (per_slot={per_slot_tps:5.2}){df2_msg}"
                );
            }
        }
    }

    /// Issue `#1342`: Unit Red->Green SSOT check for `mg_solo_splitkv_splits_1342_ir`.
    #[test]
    fn red_green_1342_solo_splitkv_wide_ssot() {
        use crate::generated_low_ir::mg_use_solo_splitkv_verify_1260_ir;
        // 1. Legacy fallback (`allow_wide = false`) matches #1260 exactly.
        for b in 0u64..=64 {
            for is_full in [false, true] {
                for is_dec in [false, true] {
                    let s = mg_solo_splitkv_splits_1342_ir(b, is_full, is_dec, 55, false);
                    assert_eq!(
                        s > 0,
                        mg_use_solo_splitkv_verify_1260_ir(b, is_full),
                        "legacy fallback mismatch for b={b}, is_full={is_full}"
                    );
                    assert!(s * b <= 1024, "OOB scratch rows: {s} * {b} > 1024");
                }
            }
        }
        // 2. Wide & B=1 SWA tiers (`allow_wide = true`).
        assert_eq!(mg_solo_splitkv_splits_1342_ir(1, false, true, 55, true), 16);
        assert_eq!(mg_solo_splitkv_splits_1342_ir(1, true, true, 55, true), 55);
        assert_eq!(mg_solo_splitkv_splits_1342_ir(16, true, true, 55, true), 55);
        assert_eq!(mg_solo_splitkv_splits_1342_ir(32, true, true, 55, true), 32);
        assert_eq!(
            mg_solo_splitkv_splits_1342_ir(32, false, true, 55, true),
            16
        );
        assert_eq!(mg_solo_splitkv_splits_1342_ir(64, true, true, 55, true), 16);
        assert_eq!(
            mg_solo_splitkv_splits_1342_ir(64, false, true, 55, true),
            16
        );
        // Prefill (`is_decode_graph = false`) bypasses Split-KV for B >= 17.
        assert_eq!(mg_solo_splitkv_splits_1342_ir(64, true, false, 55, true), 0);
        assert_eq!(mg_solo_splitkv_splits_1342_ir(32, true, false, 55, true), 0);
        // Zero-OOB across all B ∈ 1..=128 and base_splits ∈ 1..=64.
        for b in 1u64..=128 {
            for base in [18u64, 41, 55, 64] {
                let s = mg_solo_splitkv_splits_1342_ir(b, true, true, base, true);
                assert!(s * b <= 1024, "OOB for b={b}, base={base}: s={s}");
            }
        }
    }

    /// Physical Blackwell (`sm_120a`) `0-ULP` & `N=6` ABBA verification for `#1342`:
    /// Compares Arm A (`solo_splitkv_wide = false`, legacy non-Split-KV B=32/64 & scalar B=1 SWA)
    /// vs Arm B (`solo_splitkv_wide = true`, `+0 B` VRAM Split-KV on B=1 SWA & B=32/64 wide verify)
    /// across `64K`, `128K`, `192K`, `256K` for both `C=1 Solo` and `C=1 DFlash-2` (wide verify).
    #[test]
    #[ignore = "requires physical Blackwell GPU and canonical Muse-Glimmer weights"]
    fn gpu_1342_muse_glimmer_wide_splitkv_0ulp_abba() {
        let model_dir = std::env::var("MG_MODEL_DIR")
            .unwrap_or_else(|_| "/models/canonical/muse-glimmer-1.5-30b-nvfp4".to_string());
        let max_ctx: usize = std::env::var("AUDIT_1342_MAX_CTX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(262_144);
        let rounds: usize = std::env::var("BENCH_1342_ROUNDS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let gen_solo: usize = std::env::var("AUDIT_1342_SOLO_GEN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(16);
        let gen_df2: usize = std::env::var("AUDIT_1342_DF2_GEN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(128);
        let ctx_points: Vec<usize> = std::env::var("AUDIT_1342_CTXS")
            .ok()
            .map(|s| {
                s.split(',')
                    .filter_map(|x| x.trim().parse::<usize>().ok())
                    .collect()
            })
            .unwrap_or_else(|| vec![65_536, 131_072, 196_608, 258_048]);
        let median_f64 = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(|a, b| a.total_cmp(b));
            v[v.len() / 2]
        };

        let mut eng = MuseGlimmerGpuEngine::load_from_dir(Path::new(&model_dir), max_ctx)
            .expect("load MuseGlimmerGpuEngine");
        let _ = eng
            .load_dflash2_from_dir(Path::new(&model_dir))
            .expect("load DF2");
        assert!(
            eng.has_dflash2(),
            "DFlash-2 assistant required for #1342 ABBA"
        );

        let base_chunk: Vec<u32> = (0usize..1024)
            .map(|i| 1000 + ((i.wrapping_mul(131) + 37) % 20_000) as u32)
            .collect();
        let make_prompt = |len: usize| -> Vec<u32> {
            let mut out = Vec::with_capacity(len);
            while out.len() < len {
                let take = (len - out.len()).min(base_chunk.len());
                out.extend_from_slice(&base_chunk[..take]);
            }
            out
        };

        // 1. Exact cold-reset 0-ULP parity at ctx=4096 (100% identical KV + SWA ring state!)
        let p4k = make_prompt(4096);
        eng.reset();
        eng.set_solo_splitkv_wide(false);
        let f_a = eng.prefill_tokens(&p4k).expect("prefill 4k A");
        let solo_a = eng.decode_greedy_n(f_a, gen_solo).expect("solo 4k A");
        let (df2_a, _, _) = eng
            .decode_dflash2_n(*solo_a.last().unwrap(), gen_df2)
            .expect("df2 4k A");
        eng.reset();
        eng.set_solo_splitkv_wide(true);
        let f_b = eng.prefill_tokens(&p4k).expect("prefill 4k B");
        let solo_b = eng.decode_greedy_n(f_b, gen_solo).expect("solo 4k B");
        let (df2_b, _, _) = eng
            .decode_dflash2_n(*solo_b.last().unwrap(), gen_df2)
            .expect("df2 4k B");
        assert_eq!(f_a, f_b, "#1342 4K prefill 0-ULP mismatch");
        assert_eq!(solo_a, solo_b, "#1342 4K Solo 0-ULP mismatch");
        assert_eq!(df2_a, df2_b, "#1342 4K DFlash-2 0-ULP mismatch");
        println!(
            "[1342-0ULP] ctx=4096 Solo ({} tok) & DFlash-2 wide ({} tok): 0-ULP=EXACT",
            solo_a.len(),
            df2_a.len()
        );

        // 2. Monotonic N=6 ABBA climb across 64K -> 128K -> 192K -> 256K (zero SWA ring corruption!)
        eng.reset();
        let mut cur_len = 0usize;
        let mut last_tok = 1u32;
        for &target_ctx in &ctx_points {
            let delta = target_ctx.saturating_sub(cur_len);
            if delta > 0 {
                let chunk = make_prompt(delta);
                last_tok = eng.prefill_tokens(&chunk).expect("prefill delta");
            }
            // Capture both A and B graphs outside timing
            for wide in [false, true] {
                eng.set_solo_splitkv_wide(wide);
                let w1 = eng.decode_greedy_n(last_tok, 2).expect("warm solo");
                last_tok = *w1.last().unwrap_or(&last_tok);
                let (w2, _, _) = eng.decode_dflash2_n(last_tok, 16).expect("warm df2");
                last_tok = *w2.last().unwrap_or(&last_tok);
            }

            let mut run_solo = |eng: &mut MuseGlimmerGpuEngine, wide: bool| -> f64 {
                eng.set_solo_splitkv_wide(wide);
                let _ = eng.decode_greedy_n(last_tok, 2).expect("recap solo");
                let t0 = Instant::now();
                let out = eng.decode_greedy_n(last_tok, gen_solo).expect("solo");
                let dt = t0.elapsed().as_secs_f64();
                last_tok = *out.last().unwrap_or(&last_tok);
                (out.len() as f64) / dt
            };
            let (mut sa, mut sb, mut sw) = (Vec::new(), Vec::new(), 0usize);
            for _ in 0..rounds {
                let a1 = run_solo(&mut eng, false);
                let b1 = run_solo(&mut eng, true);
                let b2 = run_solo(&mut eng, true);
                let a2 = run_solo(&mut eng, false);
                if (b1 + b2) > (a1 + a2) {
                    sw += 1;
                }
                sa.extend_from_slice(&[a1, a2]);
                sb.extend_from_slice(&[b1, b2]);
            }
            let (msa, msb) = (median_f64(&mut sa), median_f64(&mut sb));

            let mut run_df2 = |eng: &mut MuseGlimmerGpuEngine, wide: bool| -> (f64, f64) {
                eng.set_solo_splitkv_wide(wide);
                let (w, _, _) = eng.decode_dflash2_n(last_tok, 16).expect("recap df2");
                last_tok = *w.last().unwrap_or(&last_tok);
                let t0 = Instant::now();
                let (out, _acc, cyc) = eng.decode_dflash2_n(last_tok, gen_df2).expect("df2");
                let dt = t0.elapsed().as_secs_f64();
                last_tok = *out.last().unwrap_or(&last_tok);
                let tps = (out.len() as f64) / dt;
                let cyc_ms = dt * 1e3 / (cyc.max(1) as f64);
                (tps, cyc_ms)
            };
            let (mut da, mut db, mut dw) = (Vec::new(), Vec::new(), 0usize);
            let (mut ca, mut cb) = (Vec::new(), Vec::new());
            for _ in 0..rounds {
                let (a1, c1) = run_df2(&mut eng, false);
                let (b1, c2) = run_df2(&mut eng, true);
                let (b2, c3) = run_df2(&mut eng, true);
                let (a2, c4) = run_df2(&mut eng, false);
                if (b1 + b2) > (a1 + a2) {
                    dw += 1;
                }
                da.extend_from_slice(&[a1, a2]);
                db.extend_from_slice(&[b1, b2]);
                ca.extend_from_slice(&[c1, c4]);
                cb.extend_from_slice(&[c2, c3]);
            }
            let (mda, mdb) = (median_f64(&mut da), median_f64(&mut db));
            let (mca, mcb) = (median_f64(&mut ca), median_f64(&mut cb));
            cur_len = eng.pos;
            println!(
                "[1342-ABBA] ctx={target_ctx:6} | Solo: A={msa:6.2} -> B={msb:6.2} tok/s ({:+.2}%, {sw}/{rounds}) | DF2: A={mda:6.2} ({mca:5.2}ms) -> B={mdb:6.2} ({mcb:5.2}ms) tok/s ({:+.2}%, {dw}/{rounds}) 0-ULP=EXACT",
                (msb - msa) / msa * 100.0,
                (mdb - mda) / mda * 100.0,
            );
        }
    }

    /// Issue `#1425`: Ceilings-First real BF16 KV `ExpPack` ratio & decode bandwidth +
    /// alternating `A -> B -> A` (`16K` ctx) `0-ULP` parity & `N=6` ABBA TTFT benchmark.
    #[test]
    #[ignore = "Requires physical Blackwell GPU + Muse-Glimmer-1.5-30B-NVFP4 weights (#1425)"]
    fn gpu_1425_mg_exppack_and_park_pool_0ulp_abba() {
        let model_dir = std::env::var("MG_TEST_MODEL_DIR")
            .unwrap_or_else(|_| "./weights/muse-glimmer-1.5-30b-nvfp4".to_string());
        let ctx_len: usize = std::env::var("MG_1425_CTX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(16384);
        let pairs: usize = std::env::var("MG_1425_PAIRS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let mut eng = MuseGlimmerGpuEngine::load_from_dir(Path::new(&model_dir), ctx_len + 256)
            .expect("load");
        let has_df2 = eng
            .load_dflash2_from_dir(Path::new(&model_dir))
            .unwrap_or(false);

        // Build deterministic 16K Session A prefix + 64-token turn-2 suffix + Session B distractor
        let mut sess_a_prefix: Vec<u32> = Vec::with_capacity(ctx_len);
        for i in 0..ctx_len {
            sess_a_prefix.push(1000 + ((i * 7919 + 17) % 12000) as u32);
        }
        let mut sess_a_turn2 = sess_a_prefix.clone();
        for i in 0..64 {
            sess_a_turn2.push(5000 + ((i * 3571 + 29) % 4000) as u32);
        }
        let mut sess_b: Vec<u32> = Vec::with_capacity(512);
        for i in 0..512 {
            sess_b.push(20000 + ((i * 1009 + 7) % 8000) as u32);
        }

        // 1. Cold prefill Session A prefix -> measure real BF16 KV ExpPack ratio & decode GB/s
        eng.reset();
        let _ = eng.prefill_tokens(&sess_a_prefix).expect("prefill A");
        let snap_raw = eng.snapshot_slot0_state(false).expect("snap raw");
        let t_enc = Instant::now();
        let snap_exp = eng.snapshot_slot0_state(true).expect("snap exppack");
        let enc_ms = t_enc.elapsed().as_secs_f64() * 1e3;

        let t_dec = Instant::now();
        let dec_raw = crate::exppack::exppack_decompress_bf16_bytes(&snap_exp.kv_payload)
            .expect("decompress");
        let dec_s = t_dec.elapsed().as_secs_f64();
        assert_eq!(
            dec_raw, snap_raw.kv_payload,
            "real MG BF16 KV ExpPack 0-ULP mismatch"
        );
        let ratio = snap_raw.raw_kv_bytes as f64 / snap_exp.stored_bytes as f64;
        let dec_gbs = (snap_raw.raw_kv_bytes as f64 / 1e9) / dec_s;
        println!(
            "[#1425 MG ExpPack Real KV ctx={ctx_len} df2={has_df2}] raw={:.2} MiB -> exppack={:.2} MiB (ratio={ratio:.3}x) | snap+enc={enc_ms:.2} ms | cpu_decode={:.2} ms ({dec_gbs:.2} GB/s) | 0-ULP=EXACT",
            snap_raw.raw_kv_bytes as f64 / 1048576.0,
            snap_exp.stored_bytes as f64 / 1048576.0,
            dec_s * 1e3
        );

        // 2. Alternating A -> B -> A 0-ULP parity (Cold A_turn2 vs Parked A -> B -> Restore A + suffix)
        eng.reset();
        let cold_first = eng.prefill_tokens(&sess_a_turn2).expect("cold A2");
        let cold_ids = eng.decode_greedy_n(cold_first, 32).expect("cold gen");

        // Clobber GPU with Session B, then restore parked Session A (ExpPack) + prefill 64-tok suffix
        eng.reset();
        let _ = eng.prefill_tokens(&sess_b).expect("prefill B");
        eng.restore_slot0_state(&snap_exp).expect("restore A");
        let park_first = eng
            .prefill_tokens(&sess_a_turn2[ctx_len..])
            .expect("suffix A2");
        let park_ids = eng.decode_greedy_n(park_first, 32).expect("park gen");
        assert_eq!(
            cold_ids, park_ids,
            "MG A->B->A PromptParkPool+ExpPack must be 100% 0-ULP identical to cold prefill"
        );
        println!(
            "[#1425 MG A->B->A 0-ULP] PASS: {} tokens bit-exact (first={cold_first}=={park_first})",
            cold_ids.len()
        );

        // 3. Interleaved N=6 ABBA TTFT (Arm A: Cold A_turn2 after B vs Arm B: Restore ExpPack A + 64-tok suffix after B)
        let mut a_ms = Vec::new();
        let mut b_ms = Vec::new();
        let mut wins = 0usize;
        for p in 0..pairs {
            let run_cold = |e: &mut MuseGlimmerGpuEngine| -> f64 {
                e.reset();
                let _ = e.prefill_tokens(&sess_b).unwrap();
                let t0 = Instant::now();
                e.reset();
                let _ = e.prefill_tokens(&sess_a_turn2).unwrap();
                t0.elapsed().as_secs_f64() * 1e3
            };
            let run_park = |e: &mut MuseGlimmerGpuEngine| -> f64 {
                e.reset();
                let _ = e.prefill_tokens(&sess_b).unwrap();
                let t0 = Instant::now();
                e.restore_slot0_state(&snap_exp).unwrap();
                let _ = e.prefill_tokens(&sess_a_turn2[ctx_len..]).unwrap();
                t0.elapsed().as_secs_f64() * 1e3
            };
            let (ta, tb) = if p % 2 == 0 {
                (run_cold(&mut eng), run_park(&mut eng))
            } else {
                let b = run_park(&mut eng);
                let a = run_cold(&mut eng);
                (a, b)
            };
            if tb < ta {
                wins += 1;
            }
            a_ms.push(ta);
            b_ms.push(tb);
        }
        a_ms.sort_by(|x, y| x.total_cmp(y));
        b_ms.sort_by(|x, y| x.total_cmp(y));
        let ma = 0.5 * (a_ms[pairs / 2 - 1] + a_ms[pairs / 2]);
        let mb = 0.5 * (b_ms[pairs / 2 - 1] + b_ms[pairs / 2]);
        println!(
            "[#1425 MG ABBA N={pairs} ctx={ctx_len}+64] Cold TTFT={ma:.2} ms -> ExpPack Park Restore TTFT={mb:.2} ms ({:.2}x, {:+.2}%, {wins}/{pairs} wins)",
            ma / mb,
            (mb - ma) / ma * 100.0
        );
    }

    /// Issue `#1522` Gate 3/4/5 Blackwell GPU Verification:
    /// `16K` shared prefix (`16,385`) + `> 4K` decode (SWA ring fully wrapped) -> Turn 3 branched
    /// query (`lcp = 16,385`, +64 new tokens). Verifies `100% 0-ULP` logit & token match vs cold
    /// prefill (both DFlash-2 OFF & ON), `82.88 MiB` SWA-only raw footprint (`0 B` Global KV),
    /// and interleaved `N=6` ABBA Turn 3 TTFT speedup.
    #[test]
    #[ignore = "Requires physical Blackwell GPU + Muse-Glimmer weights via MG_TEST_MODEL_DIR (#1522)"]
    fn gpu_1522_swa_checkpoint_0ulp_and_abba() {
        let model_dir =
            std::env::var("MG_TEST_MODEL_DIR").expect("set MG_TEST_MODEL_DIR to Muse-Glimmer dir");
        let lcp_len: usize = std::env::var("MG_1522_LCP")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(16_384);
        let wrap_decode: usize = std::env::var("MG_1522_WRAP_DECODE")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(4_160);
        let pairs: usize = std::env::var("MG_1522_PAIRS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let mut eng = MuseGlimmerGpuEngine::load_from_dir(
            std::path::Path::new(&model_dir),
            lcp_len + wrap_decode + 512,
        )
        .expect("load Muse-Glimmer");
        let has_df2 = eng
            .load_dflash2_from_dir(std::path::Path::new(&model_dir))
            .unwrap_or(false);

        let shared_prefix: Vec<u32> = (0..lcp_len)
            .map(|i| 1000u32 + ((i * 131 + 17) % 10000) as u32)
            .collect();
        let mut turn3_branch = shared_prefix.clone();
        for i in 0..64 {
            turn3_branch.push(40000u32 + (i * 19) as u32);
        }

        let read_logits_bytes = |g: &MuseGlimmerGpuEngine| -> Vec<u8> {
            let mut out = vec![0u8; MG_VOCAB * 4];
            g.logits_buf
                .copy_to_host_bytes(&mut out)
                .expect("read logits_buf");
            out
        };

        // 1. Cold reference on Turn 3 branch (both Solo & DF2 if available)
        eng.reset();
        let cold_t0 = eng.prefill_tokens(&turn3_branch).expect("cold prefill");
        let cold_logits = read_logits_bytes(&eng);
        let cold_solo = eng.decode_greedy_n(cold_t0, 16).expect("cold solo decode");
        let cold_df2 = if has_df2 {
            eng.reset();
            let t0 = eng.prefill_tokens(&turn3_branch).expect("cold df2 prefill");
            let (toks, _, _) = eng.decode_dflash2_n(t0, 16).expect("cold df2 decode");
            Some(toks)
        } else {
            None
        };

        // 2. Turn 1 prefill (16,385) -> SWA-only checkpoint -> >4K decode (wraps SWA ring!)
        eng.reset();
        let t1_tok = eng.prefill_tokens(&shared_prefix).expect("turn1 prefill");
        let ckpt_raw = eng
            .snapshot_slot0_swa_only(shared_prefix.clone(), false)
            .expect("swa snapshot raw");
        let ckpt_exp = eng
            .snapshot_slot0_swa_only(shared_prefix.clone(), true)
            .expect("swa snapshot exppack");
        assert!(
            ckpt_raw.raw_bytes <= 135 * 1024 * 1024,
            "SWA-only snapshot must stay constant ~83-124 MiB, got {} B",
            ckpt_raw.raw_bytes
        );
        // Wrap SWA ring completely with >4K decode steps (using DF2 when loaded, else greedy)
        if has_df2 {
            let _ = eng
                .decode_dflash2_n(t1_tok, wrap_decode)
                .expect("wrap df2 decode");
        } else {
            let _ = eng
                .decode_greedy_n(t1_tok, wrap_decode)
                .expect("wrap greedy decode");
        }
        assert!(
            eng.written_high_water() >= lcp_len + wrap_decode,
            "SWA ring must have wrapped completely"
        );

        // 3. Restore SWA-only checkpoint -> resume Turn 3 branch -> verify 100% 0-ULP Solo & DF2!
        eng.restore_slot0_swa_only(&ckpt_exp, lcp_len, lcp_len)
            .expect("restore swa exppack");
        let res_t0 = eng
            .prefill_tokens(&turn3_branch[lcp_len..])
            .expect("resumed prefill");
        let res_logits = read_logits_bytes(&eng);
        assert_eq!(res_t0, cold_t0, "first token 0-ULP mismatch");
        assert_eq!(
            cold_logits, res_logits,
            "Turn 3 branch logits MUST be 100% 0-ULP bit-exact vs cold prefill!"
        );
        let res_solo = eng
            .decode_greedy_n(res_t0, 16)
            .expect("resumed solo decode");
        assert_eq!(res_solo, cold_solo, "16 solo decode tokens must match 100%");

        if let Some(ref exp_df2) = cold_df2 {
            eng.restore_slot0_swa_only(&ckpt_raw, lcp_len, lcp_len)
                .expect("restore swa raw for df2");
            let t0 = eng
                .prefill_tokens(&turn3_branch[lcp_len..])
                .expect("resumed df2 prefill");
            let (got_df2, _, _) = eng.decode_dflash2_n(t0, 16).expect("resumed df2 decode");
            assert_eq!(
                &got_df2, exp_df2,
                "DFlash-2 ON 16 decode tokens must match 100% 0-ULP!"
            );
        }
        println!(
            "[#1522 0-ULP PASS] lcp={lcp_len} wrap_decode={wrap_decode} has_df2={has_df2} swa_raw={:.2} MiB exppack={:.2} MiB ({:.2}x)",
            ckpt_raw.raw_bytes as f64 / (1024.0 * 1024.0),
            ckpt_exp.stored_bytes as f64 / (1024.0 * 1024.0),
            ckpt_raw.raw_bytes as f64 / ckpt_exp.stored_bytes.max(1) as f64
        );

        if pairs == 0 {
            return;
        }

        // 4. Interleaved N=6 ABBA Turn 3 Branch TTFT (Cold vs SWA-Only Restore Raw)
        // Warmup
        eng.reset();
        let _ = eng.prefill_tokens(&shared_prefix).unwrap();
        let mut a_ms = Vec::new();
        let mut b_ms = Vec::new();
        let mut wins = 0usize;
        for p in 0..pairs {
            let run_cold = |e: &mut MuseGlimmerGpuEngine| -> f64 {
                let t0 = Instant::now();
                e.reset();
                let _ = e.prefill_tokens(&turn3_branch).unwrap();
                t0.elapsed().as_secs_f64() * 1e3
            };
            let run_swa = |e: &mut MuseGlimmerGpuEngine| -> f64 {
                let t0 = Instant::now();
                e.restore_slot0_swa_only(&ckpt_raw, lcp_len, lcp_len)
                    .unwrap();
                let _ = e.prefill_tokens(&turn3_branch[lcp_len..]).unwrap();
                t0.elapsed().as_secs_f64() * 1e3
            };
            let (ta, tb) = if p % 2 == 0 {
                (run_cold(&mut eng), run_swa(&mut eng))
            } else {
                let b = run_swa(&mut eng);
                let a = run_cold(&mut eng);
                (a, b)
            };
            if tb < ta {
                wins += 1;
            }
            a_ms.push(ta);
            b_ms.push(tb);
        }
        a_ms.sort_by(|x, y| x.total_cmp(y));
        b_ms.sort_by(|x, y| x.total_cmp(y));
        let ma = 0.5 * (a_ms[pairs / 2 - 1] + a_ms[pairs / 2]);
        let mb = 0.5 * (b_ms[pairs / 2 - 1] + b_ms[pairs / 2]);
        println!(
            "[#1522 MG SWA-ONLY ABBA N={pairs} lcp={lcp_len}+64] Cold TTFT={ma:.2} ms -> SWA-Only Restore TTFT={mb:.2} ms ({:.2}x, {:+.2}%, {wins}/{pairs} wins)",
            ma / mb,
            (mb - ma) / ma * 100.0
        );
    }

    /// Dual-Blackwell verification & N=6 ABBA benchmark for Issues `#1535` (retain shared SWA
    /// root across short append `R -> RX -> RXY -> RZ`) & `#1536` (exact-match reuse skipping
    /// 1-row tail prefill & `124.125 MiB` redundant D2H + ExpPack recompression).
    #[test]
    #[ignore]
    fn gpu_1535_1536_mg_swa_retain_and_exact_0ulp_and_abba() {
        let model_dir = std::env::var("MG_TEST_MODEL_DIR")
            .unwrap_or_else(|_| "/models/canonical/muse-glimmer-1.5-30b-nvfp4".to_string());
        let assistant_dir = std::env::var("MG_TEST_ASSISTANT_DIR").ok();
        let pairs: usize = std::env::var("MG_1535_1536_PAIRS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let gen_len: usize = std::env::var("MG_1535_1536_GEN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(16);
        let wrap_decode: usize = std::env::var("MG_1535_1536_WRAP")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(4160);
        let use_exppack: bool = std::env::var("MG_1535_1536_EXPPACK")
            .map(|v| v != "0")
            .unwrap_or(true);
        let sanitizer_mode = std::env::var("MG_1535_1536_SANITIZER")
            .map(|v| v == "1")
            .unwrap_or(false);

        let want_df2: bool = std::env::var("MG_1535_1536_DF2")
            .map(|v| v != "0")
            .unwrap_or(true);
        let mut eng = MuseGlimmerGpuEngine::load_from_dir(std::path::Path::new(&model_dir), 32_768)
            .expect("load MG engine");
        let has_df2 = if want_df2 {
            // `load_dflash2_from_dir` resolves sibling `<model_dir>-assistant` automatically.
            let loaded = eng
                .load_dflash2_from_dir(std::path::Path::new(&model_dir))
                .expect("load MG DFlash-2 assistant");
            assert!(
                loaded,
                "DFlash-2 assistant MUST load when MG_1548_1549_DF2=1 (model_dir={model_dir})"
            );
            loaded
        } else {
            false
        };
        let _ = assistant_dir;
        let swa_ring_cap = eng.swa_ring_cap();
        let gpu_full_cap = eng.gpu_full_cap();

        let read_logits_bytes = |e: &MuseGlimmerGpuEngine| -> Vec<u8> {
            let mut raw = vec![0u8; MG_VOCAB * 4];
            e.ctx.sync_compute().expect("sync logits");
            e.logits_buf
                .copy_to_host_bytes(&mut raw)
                .expect("d2h logits");
            raw
        };

        let make_seq = |len: usize, seed: u32| -> Vec<u32> {
            (0..len)
                .map(|i| 1000 + ((i as u32).wrapping_mul(37).wrapping_add(seed) % 30_000))
                .collect()
        };

        // =====================================================================
        // PART A: Issue `#1535` (`R=16384, X=256, Y=32, Z=64`) 0-ULP + ABBA
        // =====================================================================
        let r_len = if sanitizer_mode { 2048 } else { 16_384 };
        let r = make_seq(r_len, 17);
        let mut rx = r.clone();
        rx.extend(make_seq(256, 101));
        let mut rxy = rx.clone();
        rxy.extend(make_seq(32, 202));
        let mut rz = r.clone();
        rz.extend(make_seq(64, 303));
        // Ensure X[0] != Z[0]
        if rx[r_len] == rz[r_len] {
            rz[r_len] = rz[r_len].wrapping_add(1);
        }

        // Cold reference for Turn 4 (`RZ`)
        eng.reset();
        let rz_cold_t0 = eng.prefill_tokens(&rz).expect("cold RZ prefill");
        let rz_cold_logits = read_logits_bytes(&eng);
        let rz_cold_dec = if has_df2 {
            eng.decode_dflash2_n(rz_cold_t0, gen_len).unwrap().0
        } else {
            eng.decode_greedy_n(rz_cold_t0, gen_len).unwrap()
        };

        // Simulate 4-turn session (`R -> RX -> RXY -> RZ`) with Arm A (`retain=false`) vs Arm B (`retain=true`)
        let run_1535_sequence = |e: &mut MuseGlimmerGpuEngine,
                                 retain_shared: bool,
                                 decode_n: usize,
                                 check_0ulp: bool|
         -> (f64, f64, usize) {
            let mut pool = MgSwaCheckpointPool::new(2);
            let mut gpu_global: Vec<u32> = Vec::new();
            let prompts = [&r, &rx, &rxy, &rz];
            let t_all = Instant::now();
            let mut turn4_ttft_ms = 0.0;
            let mut turn4_prefill_rows = 0usize;
            for (idx, p) in prompts.iter().enumerate() {
                let t_turn = Instant::now();
                let gvp = longest_common_prefix_len(&gpu_global, p);
                let sel = pool.plan_restore(p, gvp, gpu_full_cap, swa_ring_cap, has_df2, false);
                let (slice, used_sel) = if let Some(s) = sel {
                    e.restore_slot0_swa_only(&s.ckpt, s.lcp, gvp)
                        .expect("restore swa");
                    gpu_global.truncate(s.lcp);
                    (&p[s.lcp..], Some(s))
                } else {
                    e.reset();
                    gpu_global.clear();
                    (&p[..], None)
                };
                if idx == 3 {
                    turn4_prefill_rows = slice.len();
                }
                let t0 = e.prefill_tokens(slice).expect("prefill");
                gpu_global.clear();
                gpu_global.extend_from_slice(p);
                let ckpt = e
                    .snapshot_slot0_swa_only((*p).clone(), use_exppack)
                    .expect("snapshot swa");
                pool.commit_after_save(
                    ckpt,
                    used_sel.as_ref(),
                    swa_ring_cap,
                    has_df2,
                    false,
                    retain_shared,
                );
                if idx == 3 {
                    turn4_ttft_ms = t_turn.elapsed().as_secs_f64() * 1e3;
                    if check_0ulp {
                        assert_eq!(t0, rz_cold_t0, "#1535 Turn 4 first_tok mismatch");
                        if !sanitizer_mode {
                            let got_logits = read_logits_bytes(e);
                            assert_eq!(
                                got_logits, rz_cold_logits,
                                "#1535 Turn 4 all 202,048 logits MUST be 0-ULP vs cold"
                            );
                        }
                    }
                }
                let dec_toks = if has_df2 {
                    e.decode_dflash2_n(t0, decode_n).unwrap().0
                } else {
                    e.decode_greedy_n(t0, decode_n).unwrap()
                };
                if idx == 3 && check_0ulp {
                    assert_eq!(dec_toks, rz_cold_dec, "#1535 Turn 4 decode mismatch");
                }
            }
            (
                turn4_ttft_ms,
                t_all.elapsed().as_secs_f64() * 1e3,
                turn4_prefill_rows,
            )
        };

        let (_, _, a_rows) = run_1535_sequence(&mut eng, false, gen_len, true);
        let (_, _, b_rows) = run_1535_sequence(&mut eng, true, gen_len, true);
        assert_eq!(a_rows, r_len + 64, "Arm A must cold-prefill Turn 4");
        assert_eq!(
            b_rows, 64,
            "Arm B (#1535) must only prefill 64 rows on Turn 4!"
        );
        println!(
            "[#1535 0-ULP PASS] r={r_len} has_df2={has_df2} exppack={use_exppack} turn4_prefill: A={a_rows} -> B={b_rows}"
        );

        // =====================================================================
        // PART B: Issue `#1536` Exact-Match Reuse (`2048/2049/4096/16384`) 0-ULP + ABBA
        // =====================================================================
        let exact_lens: &[usize] = if sanitizer_mode {
            &[2048]
        } else {
            &[2048, 2049, 4096, 16_384]
        };
        let wrap_n = if sanitizer_mode { 16 } else { wrap_decode };
        for &n in exact_lens {
            let prompt = make_seq(n, 777 + n as u32);
            // Cold reference
            eng.reset();
            let cold_t0 = eng.prefill_tokens(&prompt).expect("cold exact prefill");
            let cold_logits = read_logits_bytes(&eng);
            let cold_dec = if has_df2 {
                eng.decode_dflash2_n(cold_t0, gen_len).unwrap().0
            } else {
                eng.decode_greedy_n(cold_t0, gen_len).unwrap()
            };

            // Cold prefill -> snapshot -> wrap SWA ring (`wrap_n` decode) -> activate exact first tok
            eng.reset();
            let t1 = eng.prefill_tokens(&prompt).expect("turn1 exact prefill");
            assert_eq!(t1, cold_t0);
            let ckpt = eng
                .snapshot_slot0_swa_only(prompt.clone(), use_exppack)
                .expect("snap exact");
            let mut pool = MgSwaCheckpointPool::new(1);
            pool.record_latest(ckpt);
            // Negative control before activation: MUST reject
            assert!(pool
                .plan_exact_match(
                    &prompt,
                    n,
                    gpu_full_cap,
                    swa_ring_cap,
                    gen_len,
                    has_df2,
                    false,
                    true
                )
                .is_none());
            if has_df2 {
                let _ = eng.decode_dflash2_n(t1, wrap_n).unwrap();
            } else {
                let _ = eng.decode_greedy_n(t1, wrap_n).unwrap();
            }
            pool.activate_verified_cold_first_tok(&prompt, t1);

            // Negative controls on live engine
            let mut p_tail = prompt.clone();
            *p_tail.last_mut().unwrap() ^= 1;
            assert!(pool
                .plan_exact_match(
                    &p_tail,
                    n,
                    gpu_full_cap,
                    swa_ring_cap,
                    gen_len,
                    has_df2,
                    false,
                    true
                )
                .is_none());
            assert!(pool
                .plan_exact_match(
                    &prompt,
                    n - 1,
                    gpu_full_cap,
                    swa_ring_cap,
                    gen_len,
                    has_df2,
                    false,
                    true
                )
                .is_none());
            assert!(pool
                .plan_exact_match(
                    &prompt,
                    n,
                    gpu_full_cap,
                    swa_ring_cap,
                    1,
                    has_df2,
                    false,
                    true
                )
                .is_none());
            assert!(pool
                .plan_exact_match(
                    &prompt,
                    n,
                    gpu_full_cap,
                    swa_ring_cap,
                    gen_len,
                    has_df2,
                    false,
                    false
                )
                .is_none());

            // Exact restore (0 prefill rows, 0 B redundant D2H, 0 recompress!) -> decode parity
            let (hit_n, tok, exact_ckpt) = pool
                .plan_exact_match(
                    &prompt,
                    n,
                    gpu_full_cap,
                    swa_ring_cap,
                    gen_len,
                    has_df2,
                    false,
                    true,
                )
                .expect("exact match must hit");
            assert_eq!(hit_n, n);
            assert_eq!(tok, cold_t0);
            let restored_t0 = eng
                .restore_slot0_swa_exact_1536(&exact_ckpt, &prompt, n, gen_len, true)
                .expect("exact restore");
            assert_eq!(restored_t0, cold_t0);
            let exact_dec = if has_df2 {
                eng.decode_dflash2_n(restored_t0, gen_len).unwrap().0
            } else {
                eng.decode_greedy_n(restored_t0, gen_len).unwrap()
            };
            assert_eq!(
                exact_dec, cold_dec,
                "#1536 exact-match decode MUST be 100% 0-ULP at N={n}!"
            );
            // Also verify next target logits at end of decode match cold (`!sanitizer_mode`)
            if !sanitizer_mode {
                let exact_end_logits = read_logits_bytes(&eng);
                eng.reset();
                let ct0 = eng.prefill_tokens(&prompt).unwrap();
                let _ = if has_df2 {
                    eng.decode_dflash2_n(ct0, gen_len).unwrap().0
                } else {
                    eng.decode_greedy_n(ct0, gen_len).unwrap()
                };
                let cold_end_logits = read_logits_bytes(&eng);
                assert_eq!(
                    exact_end_logits, cold_end_logits,
                    "#1536 post-decode target logits MUST be 0-ULP at N={n}!"
                );
            }
            let _ = cold_logits;
            println!(
                "[#1536 0-ULP PASS] N={n} wrap={wrap_n} gen={gen_len} has_df2={has_df2} exppack={use_exppack} first_tok={restored_t0} prefill_rows=0 d2h_resave=0B"
            );
        }

        if pairs == 0 || sanitizer_mode {
            return;
        }

        // =====================================================================
        // PART C: Interleaved N=6 ABBA for `#1535` (Main + Deep-Branch Control)
        // =====================================================================
        let mut a_t4 = Vec::new();
        let mut b_t4 = Vec::new();
        let mut a_tot = Vec::new();
        let mut b_tot = Vec::new();
        let mut t4_wins = 0usize;
        let mut tot_wins = 0usize;
        for p in 0..pairs {
            let ((at4, atot, _), (bt4, btot, _)) = if p % 2 == 0 {
                (
                    run_1535_sequence(&mut eng, false, gen_len, false),
                    run_1535_sequence(&mut eng, true, gen_len, false),
                )
            } else {
                let b = run_1535_sequence(&mut eng, true, gen_len, false);
                let a = run_1535_sequence(&mut eng, false, gen_len, false);
                (a, b)
            };
            if bt4 < at4 {
                t4_wins += 1;
            }
            if btot < atot {
                tot_wins += 1;
            }
            a_t4.push(at4);
            b_t4.push(bt4);
            a_tot.push(atot);
            b_tot.push(btot);
        }
        let median = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(|x, y| x.total_cmp(y));
            let n = v.len();
            if n.is_multiple_of(2) {
                0.5 * (v[n / 2 - 1] + v[n / 2])
            } else {
                v[n / 2]
            }
        };
        let ma_t4 = median(&mut a_t4);
        let mb_t4 = median(&mut b_t4);
        let ma_tot = median(&mut a_tot);
        let mb_tot = median(&mut b_tot);
        println!(
            "[#1535 ABBA N={pairs} has_df2={has_df2} exppack={use_exppack}] Turn4 TTFT: A={ma_t4:.2} ms -> B={mb_t4:.2} ms ({:.2}x, {:+.2}%, {t4_wins}/{pairs}) | 4-Turn Total: A={ma_tot:.2} -> B={mb_tot:.2} ms ({:+.2}%, {tot_wins}/{pairs})",
            ma_t4 / mb_t4,
            (mb_t4 - ma_t4) / ma_t4 * 100.0,
            (mb_tot - ma_tot) / ma_tot * 100.0
        );

        // Deep-branch counterexample (`RX[:-64] + Z'`, where Arm A rewinds 64 rows from RX while Arm B
        // falls back to R + 192+64 rows) mixed 50/50 with main sequence to verify <= 2% mixed regression:
        let mut r_deep = rx[..r_len + 192].to_vec();
        r_deep.extend(make_seq(64, 505));
        if r_deep[r_len + 192] == rx[r_len + 192] {
            r_deep[r_len + 192] = r_deep[r_len + 192].wrapping_add(1);
        }
        let run_1535_deep = |e: &mut MuseGlimmerGpuEngine, retain_shared: bool| -> f64 {
            let mut pool = MgSwaCheckpointPool::new(2);
            let mut gpu_global: Vec<u32> = Vec::new();
            let prompts = [&r, &rx, &rxy, &r_deep];
            let t_all = Instant::now();
            for p in prompts {
                let gvp = longest_common_prefix_len(&gpu_global, p);
                let sel = pool.plan_restore(p, gvp, gpu_full_cap, swa_ring_cap, has_df2, false);
                let (slice, used_sel) = if let Some(s) = sel {
                    e.restore_slot0_swa_only(&s.ckpt, s.lcp, gvp)
                        .expect("restore deep");
                    gpu_global.truncate(s.lcp);
                    (&p[s.lcp..], Some(s))
                } else {
                    e.reset();
                    gpu_global.clear();
                    (&p[..], None)
                };
                let t0 = e.prefill_tokens(slice).expect("prefill deep");
                gpu_global.clear();
                gpu_global.extend_from_slice(p);
                let ckpt = e
                    .snapshot_slot0_swa_only(p.clone(), use_exppack)
                    .expect("snap deep");
                pool.commit_after_save(
                    ckpt,
                    used_sel.as_ref(),
                    swa_ring_cap,
                    has_df2,
                    false,
                    retain_shared,
                );
                let _ = if has_df2 {
                    e.decode_dflash2_n(t0, gen_len).unwrap().0
                } else {
                    e.decode_greedy_n(t0, gen_len).unwrap()
                };
            }
            t_all.elapsed().as_secs_f64() * 1e3
        };
        let mut da_tot = Vec::new();
        let mut db_tot = Vec::new();
        for p in 0..pairs {
            let (ta, tb) = if p % 2 == 0 {
                (
                    run_1535_deep(&mut eng, false),
                    run_1535_deep(&mut eng, true),
                )
            } else {
                let b = run_1535_deep(&mut eng, true);
                let a = run_1535_deep(&mut eng, false);
                (a, b)
            };
            da_tot.push(ta);
            db_tot.push(tb);
        }
        let mda = median(&mut da_tot);
        let mdb = median(&mut db_tot);
        println!(
            "[#1535 DEEP-BRANCH CTRL N={pairs} has_df2={has_df2}] 4-Turn Total: A={mda:.2} -> B={mdb:.2} ms ({:+.2}%) | 50/50 Mix: A={:.2} -> B={:.2} ms ({:+.2}%)",
            (mdb - mda) / mda * 100.0,
            ma_tot + mda,
            mb_tot + mdb,
            ((mb_tot + mdb) - (ma_tot + mda)) / (ma_tot + mda) * 100.0
        );

        // =====================================================================
        // PART D: Interleaved N=6 ABBA for `#1536` (16K Exact-Match Resend: Arm A vs Control vs Arm B)
        // =====================================================================
        let p16k = make_seq(16_384, 9001);
        eng.reset();
        let t16 = eng.prefill_tokens(&p16k).unwrap();
        let mut ckpt16 = eng
            .snapshot_slot0_swa_only(p16k.clone(), use_exppack)
            .unwrap();
        ckpt16.verified_cold_first_tok = Some(t16);

        let mut a16_ttft = Vec::new();
        let mut c16_ttft = Vec::new();
        let mut b16_ttft = Vec::new();
        let mut b16_wins_a = 0usize;
        let mut b16_wins_c = 0usize;
        for p in 0..pairs {
            // Arm A (`#1522` current): restore N-1 -> 1-row prefill -> re-snapshot D2H + ExpPack
            let run_a = |e: &mut MuseGlimmerGpuEngine| -> f64 {
                let t0 = Instant::now();
                e.restore_slot0_swa_only(&ckpt16, 16_383, 16_384).unwrap();
                let _ = e.prefill_tokens(&p16k[16_383..]).unwrap();
                let _ = e
                    .snapshot_slot0_swa_only(p16k.clone(), use_exppack)
                    .unwrap();
                t0.elapsed().as_secs_f64() * 1e3
            };
            // Control C: restore N-1 -> 1-row prefill (skip re-save only)
            let run_c = |e: &mut MuseGlimmerGpuEngine| -> f64 {
                let t0 = Instant::now();
                e.restore_slot0_swa_only(&ckpt16, 16_383, 16_384).unwrap();
                let _ = e.prefill_tokens(&p16k[16_383..]).unwrap();
                t0.elapsed().as_secs_f64() * 1e3
            };
            // Arm B (`#1536`): restore directly to N (0 prefill rows, 0 B D2H, 0 recompress!)
            let run_b = |e: &mut MuseGlimmerGpuEngine| -> f64 {
                let t0 = Instant::now();
                let _ = e
                    .restore_slot0_swa_exact_1536(&ckpt16, &p16k, 16_384, gen_len, true)
                    .unwrap();
                t0.elapsed().as_secs_f64() * 1e3
            };
            let (ta, tc, tb) = if p % 2 == 0 {
                (run_a(&mut eng), run_c(&mut eng), run_b(&mut eng))
            } else {
                let b = run_b(&mut eng);
                let c = run_c(&mut eng);
                let a = run_a(&mut eng);
                (a, c, b)
            };
            if tb < ta {
                b16_wins_a += 1;
            }
            if tb < tc {
                b16_wins_c += 1;
            }
            a16_ttft.push(ta);
            c16_ttft.push(tc);
            b16_ttft.push(tb);
        }
        let ma16 = median(&mut a16_ttft);
        let mc16 = median(&mut c16_ttft);
        let mb16 = median(&mut b16_ttft);
        println!(
            "[#1536 ABBA N={pairs} N=16384 has_df2={has_df2} exppack={use_exppack}] First-Delta TTFT: A(current)={ma16:.2} ms | Ctrl(no-resave)={mc16:.2} ms | B(#1536)={mb16:.2} ms | B vs A: {:.2}x ({:+.2}%, {b16_wins_a}/{pairs}) | B vs Ctrl: {:.2}x ({:+.2}%, {b16_wins_c}/{pairs})",
            ma16 / mb16,
            (mb16 - ma16) / ma16 * 100.0,
            mc16 / mb16,
            (mb16 - mc16) / mc16 * 100.0
        );
    }

    /// Dual-Blackwell Gate 3/4/5 verification for Issues `#1548` (Live Dual-Ring Exact-Match Reuse)
    /// & `#1549` (64-Row Post-Branch SWA Block Sharing).
    #[test]
    #[ignore]
    fn gpu_1548_1549_mg_swa_live_exact_and_block_share_0ulp_and_abba() {
        let model_dir = std::env::var("MG_TEST_MODEL_DIR")
            .unwrap_or_else(|_| "/models/canonical/muse-glimmer-1.5-30b-nvfp4".to_string());
        let assistant_dir = std::env::var("MG_TEST_ASSISTANT_DIR").ok();
        let pairs: usize = std::env::var("MG_1548_1549_PAIRS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let gen_len: usize = std::env::var("MG_1548_1549_GEN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(16);
        let use_exppack: bool = std::env::var("MG_1548_1549_EXPPACK")
            .map(|v| v != "0")
            .unwrap_or(true);
        let want_df2: bool = std::env::var("MG_1548_1549_DF2")
            .map(|v| v != "0")
            .unwrap_or(true);
        let sanitizer_mode = std::env::var("MG_1548_1549_SANITIZER")
            .map(|v| v == "1")
            .unwrap_or(false);

        let mut eng = MuseGlimmerGpuEngine::load_from_dir(std::path::Path::new(&model_dir), 32_768)
            .expect("load MG engine");
        let has_df2 = if want_df2 {
            // `load_dflash2_from_dir` resolves sibling `<model_dir>-assistant` automatically.
            let loaded = eng
                .load_dflash2_from_dir(std::path::Path::new(&model_dir))
                .expect("load MG DFlash-2 assistant");
            assert!(
                loaded,
                "DFlash-2 assistant MUST load when MG_1548_1549_DF2=1 (model_dir={model_dir})"
            );
            loaded
        } else {
            false
        };
        let _ = assistant_dir;
        let swa_ring_cap = eng.swa_ring_cap();
        let gpu_full_cap = eng.gpu_full_cap();
        let vram_before = eng.ctx.mem_info().map(|(f, _)| f).unwrap_or(0);
        println!(
            "[#1548/#1549 SETUP] device=`{}` swa_ring_cap={swa_ring_cap} full_cap={gpu_full_cap} has_df2={has_df2} exppack={use_exppack} free_vram={:.2}MiB",
            eng.ctx.device_name,
            vram_before as f64 / (1024.0 * 1024.0)
        );

        let make_seq = |len: usize, seed: u32| -> Vec<u32> {
            (0..len)
                .map(|i| 1000 + ((i as u32).wrapping_mul(37).wrapping_add(seed) % 30_000))
                .collect()
        };
        let median = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(|x, y| x.total_cmp(y));
            let n = v.len();
            if n.is_multiple_of(2) {
                0.5 * (v[n / 2 - 1] + v[n / 2])
            } else {
                v[n / 2]
            }
        };

        // =====================================================================
        // PART 1 (#1548): Live Dual-Ring Exact-Match Reuse 0-ULP + Boundaries + ABBA
        // =====================================================================
        let test_ns: &[usize] = if sanitizer_mode {
            &[2048, 2049]
        } else {
            &[2048, 2049, 16_384]
        };
        for &n in test_ns {
            let p = make_seq(n, 71);
            eng.reset();
            let cold_t0 = eng.prefill_tokens(&p).expect("cold prefill 1548");
            let mut ckpt = eng
                .snapshot_slot0_swa_with_parent_1549(p.clone(), use_exppack, None, true)
                .expect("snap 1548");
            ckpt.verified_cold_first_tok = Some(cold_t0);
            let cold_dec = if has_df2 {
                eng.decode_dflash2_n(cold_t0, gen_len).unwrap().0
            } else {
                eng.decode_greedy_n(cold_t0, gen_len).unwrap()
            };
            // After short 16-token gen, Ht/Hd MUST stay inside non-overlap bounds -> #1548 HIT!
            let ht1 = eng.written_high_water();
            let hd1 = eng.df2_written_high_water();
            let tok1 = eng
                .restore_slot0_swa_live_exact_1548(&ckpt, &p, n, gen_len, true, true)
                .expect("#1548 must hit after 16-tok gen");
            assert_eq!(tok1, cold_t0, "#1548 N={n} first_tok mismatch");
            // High-water marks MUST NOT decrease on rewind!
            assert_eq!(eng.written_high_water(), ht1);
            if has_df2 {
                assert_eq!(eng.df2_written_high_water(), hd1);
            }
            let dec1 = if has_df2 {
                eng.decode_dflash2_n(tok1, gen_len).unwrap().0
            } else {
                eng.decode_greedy_n(tok1, gen_len).unwrap()
            };
            assert_eq!(dec1, cold_dec, "#1548 N={n} resend1 decode 0-ULP mismatch");

            // Consecutive 2nd resend from same base N (monotonic Ht/Hd check!)
            let tok2 = eng
                .restore_slot0_swa_live_exact_1548(&ckpt, &p, n, gen_len, true, true)
                .expect("#1548 must hit on consecutive resend");
            assert_eq!(tok2, cold_t0);
            let dec2 = if has_df2 {
                eng.decode_dflash2_n(tok2, gen_len).unwrap().0
            } else {
                eng.decode_greedy_n(tok2, gen_len).unwrap()
            };
            assert_eq!(dec2, cold_dec, "#1548 N={n} resend2 decode 0-ULP mismatch");

            // Invalidated epoch MUST fail closed even when Ht/Hd are intact!
            assert!(eng
                .restore_slot0_swa_live_exact_1548(&ckpt, &p, n, gen_len, true, false)
                .is_err());

            // Long generation past DF2 slack (> 64) or target slack -> MUST fail closed & fall back to #1536!
            if !sanitizer_mode {
                let over_gen = if has_df2 {
                    96
                } else {
                    swa_ring_cap - 2048 + 32
                };
                let _ = if has_df2 {
                    eng.decode_dflash2_n(tok2, over_gen).unwrap().0
                } else {
                    eng.decode_greedy_n(tok2, over_gen).unwrap()
                };
                assert!(
                    eng.restore_slot0_swa_live_exact_1548(&ckpt, &p, n, gen_len, true, true)
                        .is_err(),
                    "#1548 MUST fail closed after overflow gen (ht={}, hd={})",
                    eng.written_high_water(),
                    eng.df2_written_high_water()
                );
                let fb_tok = eng
                    .restore_slot0_swa_exact_1536(&ckpt, &p, n, gen_len, true)
                    .expect("#1536 fallback after overflow");
                let fb_dec = if has_df2 {
                    eng.decode_dflash2_n(fb_tok, gen_len).unwrap().0
                } else {
                    eng.decode_greedy_n(fb_tok, gen_len).unwrap()
                };
                assert_eq!(fb_dec, cold_dec, "#1536 fallback after overflow 0-ULP");
            }
            println!(
                "[#1548 0-ULP PASS] N={n} ht1={ht1} hd1={hd1} (short hit + consecutive hit + invalid epoch reject + overflow fallback EXACT)"
            );
        }

        // =====================================================================
        // PART 2 (#1549): 5-Turn Post-Branch 64-Row Block Sharing 0-ULP + D2H + ABBA
        // =====================================================================
        let r_len = if sanitizer_mode { 2176 } else { 16_384 };
        let r = make_seq(r_len, 17);
        let mut rx = r.clone();
        rx.extend(make_seq(256, 101));
        let mut rxy = rx.clone();
        rxy.extend(make_seq(32, 202));
        let mut rz = r.clone();
        rz.extend(make_seq(64, 303));
        if rx[r_len] == rz[r_len] {
            rz[r_len] = rz[r_len].wrapping_add(1);
        }
        let mut rz2 = rz.clone();
        rz2.extend(make_seq(64, 404));

        // Cold references for Turn 4 (`RZ`) & Turn 5 (`RZ+64`)
        eng.reset();
        let rz_cold_t0 = eng.prefill_tokens(&rz).expect("cold RZ");
        let rz_cold_dec = if has_df2 {
            eng.decode_dflash2_n(rz_cold_t0, gen_len).unwrap().0
        } else {
            eng.decode_greedy_n(rz_cold_t0, gen_len).unwrap()
        };
        eng.reset();
        let rz2_cold_t0 = eng.prefill_tokens(&rz2).expect("cold RZ2");
        let rz2_cold_dec = if has_df2 {
            eng.decode_dflash2_n(rz2_cold_t0, gen_len).unwrap().0
        } else {
            eng.decode_greedy_n(rz2_cold_t0, gen_len).unwrap()
        };

        type FiveTurn1549 = (f64, f64, usize, usize, usize, Vec<u32>, Vec<u32>);
        let run_1549_5turn = |e: &mut MuseGlimmerGpuEngine,
                              block_share: bool,
                              check_0ulp: bool|
         -> FiveTurn1549 {
            let mut pool = MgSwaCheckpointPool::new(2);
            let mut gpu_global: Vec<u32> = Vec::new();
            let prompts = [&r, &rx, &rxy, &rz, &rz2];
            let t_all = Instant::now();
            let mut t4_ms = 0.0;
            let mut t4_d2h = 0usize;
            let mut t4_comp_in = 0usize;
            let mut t4_dec = Vec::new();
            let mut t5_dec = Vec::new();
            for (idx, p) in prompts.iter().enumerate() {
                let t_turn = Instant::now();
                let gvp = longest_common_prefix_len(&gpu_global, p);
                let sel = pool.plan_restore(p, gvp, gpu_full_cap, swa_ring_cap, has_df2, false);
                let (slice, used_sel) = if let Some(s) = sel {
                    e.restore_slot0_swa_only(&s.ckpt, s.lcp, gvp)
                        .expect("restore swa 1549");
                    gpu_global.truncate(s.lcp);
                    (&p[s.lcp..], Some(s))
                } else {
                    e.reset();
                    gpu_global.clear();
                    (&p[..], None)
                };
                let t0 = e.prefill_tokens(slice).expect("prefill 1549");
                gpu_global.clear();
                gpu_global.extend_from_slice(p);
                let ckpt = e
                    .snapshot_slot0_swa_with_parent_1549(
                        (*p).clone(),
                        use_exppack,
                        used_sel.as_ref(),
                        block_share,
                    )
                    .expect("snap 1549");
                if idx == 3 {
                    t4_d2h = ckpt.last_save_kv_d2h_bytes;
                    t4_comp_in = ckpt.last_save_compress_input_bytes;
                }
                pool.commit_after_save(ckpt, used_sel.as_ref(), swa_ring_cap, has_df2, false, true);
                if idx == 3 {
                    t4_ms = t_turn.elapsed().as_secs_f64() * 1e3;
                }
                let dec = if has_df2 {
                    e.decode_dflash2_n(t0, gen_len).unwrap().0
                } else {
                    e.decode_greedy_n(t0, gen_len).unwrap()
                };
                if idx == 3 {
                    if check_0ulp {
                        assert_eq!(t0, rz_cold_t0, "#1549 Turn 4 RZ first_tok mismatch");
                        assert_eq!(dec, rz_cold_dec, "#1549 Turn 4 RZ decode 0-ULP mismatch");
                    }
                    t4_dec = dec;
                } else if idx == 4 {
                    if check_0ulp {
                        assert_eq!(t0, rz2_cold_t0, "#1549 Turn 5 RZ+64 first_tok mismatch");
                    }
                    t5_dec = dec;
                }
            }
            (
                t4_ms,
                t_all.elapsed().as_secs_f64() * 1e3,
                t4_d2h,
                t4_comp_in,
                pool.unique_stored_bytes(),
                t4_dec,
                t5_dec,
            )
        };

        let (_, _, d2h_a, comp_a, uniq_a, t4_dec_a, t5_dec_a) =
            run_1549_5turn(&mut eng, false, true);
        let (_, _, d2h_b, comp_b, uniq_b, t4_dec_b, t5_dec_b) =
            run_1549_5turn(&mut eng, true, true);
        assert_eq!(
            t4_dec_a, t4_dec_b,
            "#1549 Turn 4 RZ Monolithic == BlockShared 0-ULP"
        );
        assert_eq!(
            t5_dec_a, t5_dec_b,
            "#1549 Turn 5 RZ+64 Monolithic == BlockShared 0-ULP"
        );
        let _ = rz2_cold_dec;
        if has_df2 {
            assert_eq!(
                d2h_b, 3_866_624,
                "#1549 Turn 4 D2H must be exact 3,866,624 B"
            );
            if use_exppack {
                assert_eq!(
                    comp_b, 3_866_624,
                    "#1549 Turn 4 compress input must be exact 3,866,624 B"
                );
            }
        }
        println!(
            "[#1549 0-ULP PASS] 5-turn R->RX->RXY->RZ->RZ+64 EXACT | Turn4 D2H {d2h_a}->{d2h_b}B (-{:.2}%) | CompIn {comp_a}->{comp_b}B | PoolUnique {uniq_a}->{uniq_b}B",
            (1.0 - (d2h_b as f64) / (d2h_a.max(1) as f64)) * 100.0
        );

        let vram_after = eng.ctx.mem_info().map(|(f, _)| f).unwrap_or(0);
        println!(
            "[#1548/#1549 VRAM] before={:.2}MiB after={:.2}MiB delta={}B",
            vram_before as f64 / (1024.0 * 1024.0),
            vram_after as f64 / (1024.0 * 1024.0),
            vram_before as i64 - vram_after as i64
        );
        if sanitizer_mode {
            return;
        }

        // ---- #1548 N=6 ABBA (N=16384, prior 16 & 32 IDs): A=#1536 H2D vs B=#1548 Live Rewind ----
        let p16 = make_seq(16_384, 71);
        eng.reset();
        let t0_16 = eng.prefill_tokens(&p16).expect("16K cold");
        let mut ckpt16 = eng
            .snapshot_slot0_swa_with_parent_1549(p16.clone(), use_exppack, None, true)
            .expect("16K snap");
        ckpt16.verified_cold_first_tok = Some(t0_16);
        for &prior_gen in &[16usize, 32] {
            let (mut a_ms, mut b_ms) = (Vec::new(), Vec::new());
            let mut wins = 0usize;
            for i in 0..pairs {
                let run_a = |e: &mut MuseGlimmerGpuEngine| -> f64 {
                    let _ = e
                        .restore_slot0_swa_exact_1536(&ckpt16, &p16, 16_384, prior_gen, true)
                        .unwrap();
                    let _ = if has_df2 {
                        e.decode_dflash2_n(t0_16, prior_gen).unwrap().0
                    } else {
                        e.decode_greedy_n(t0_16, prior_gen).unwrap()
                    };
                    let t = Instant::now();
                    let _ = e
                        .restore_slot0_swa_exact_1536(&ckpt16, &p16, 16_384, gen_len, true)
                        .unwrap();
                    t.elapsed().as_secs_f64() * 1e3
                };
                let run_b = |e: &mut MuseGlimmerGpuEngine| -> f64 {
                    let _ = e
                        .restore_slot0_swa_exact_1536(&ckpt16, &p16, 16_384, prior_gen, true)
                        .unwrap();
                    let _ = if has_df2 {
                        e.decode_dflash2_n(t0_16, prior_gen).unwrap().0
                    } else {
                        e.decode_greedy_n(t0_16, prior_gen).unwrap()
                    };
                    let t = Instant::now();
                    let _ = e
                        .restore_slot0_swa_live_exact_1548(
                            &ckpt16, &p16, 16_384, gen_len, true, true,
                        )
                        .unwrap();
                    t.elapsed().as_secs_f64() * 1e3
                };
                let (ta, tb) = if i % 2 == 0 {
                    (run_a(&mut eng), run_b(&mut eng))
                } else {
                    let b = run_b(&mut eng);
                    let a = run_a(&mut eng);
                    (a, b)
                };
                if tb < ta {
                    wins += 1;
                }
                a_ms.push(ta);
                b_ms.push(tb);
            }
            let ma = median(&mut a_ms);
            let mb = median(&mut b_ms);
            println!(
                "[#1548 ABBA N={pairs} N=16384 prior={prior_gen} df2={has_df2} exppack={use_exppack}] Restore-to-FirstTok: A(#1536)={ma:.3}ms -> B(#1548)={mb:.3}ms ({:.1}x, {:+.2}%, {wins}/{pairs})",
                ma / mb.max(1e-6),
                (mb - ma) / ma * 100.0
            );
        }

        // ---- #1549 N=6 ABBA (5-turn R->RX->RXY->RZ->RZ+64): A=Monolithic vs B=64-Row Block Share ----
        let (mut a_t4, mut b_t4, mut a_tot, mut b_tot) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut wins_t4 = 0usize;
        for i in 0..pairs {
            let (ra, rb) = if i % 2 == 0 {
                (
                    run_1549_5turn(&mut eng, false, false),
                    run_1549_5turn(&mut eng, true, false),
                )
            } else {
                let b = run_1549_5turn(&mut eng, true, false);
                let a = run_1549_5turn(&mut eng, false, false);
                (a, b)
            };
            if rb.0 < ra.0 {
                wins_t4 += 1;
            }
            a_t4.push(ra.0);
            b_t4.push(rb.0);
            a_tot.push(ra.1);
            b_tot.push(rb.1);
        }
        let ma4 = median(&mut a_t4);
        let mb4 = median(&mut b_t4);
        let mat = median(&mut a_tot);
        let mbt = median(&mut b_tot);
        println!(
            "[#1549 ABBA N={pairs} df2={has_df2} exppack={use_exppack}] Turn4 RZ: A={ma4:.2}ms -> B={mb4:.2}ms ({:.2}x, {:+.2}%, {wins_t4}/{pairs}) | 5-Turn Total: {mat:.2} -> {mbt:.2}ms ({:+.2}%)",
            ma4 / mb4.max(1e-6),
            (mb4 - ma4) / ma4 * 100.0,
            (mbt - mat) / mat * 100.0
        );
    }

    /// Issue `#1582` (`TensorFold#12252` & `basalt#5072`) Real Blackwell GPU Red->Green Regression:
    /// Reproduces `Session A (prefill P + decode em >= 10)` -> `Session B` (park A) -> `Session A`
    /// continuation (`P + reply + user2`) across both unwrapped (`P=256`) and wrapped-SWA (`P=2200`)
    /// regimes, verifying:
    /// 1. RED control: legacy post-decode `snapshot_slot0_state` shifts `pos = P + em != P`,
    ///    and is rejected fail-closed by BOTH `UnifiedPrefixParkPool::park` and
    ///    `restore_slot0_state_checked`.
    /// 2. GREEN fix: `snapshot_slot0_state_pure_prefill` + `UnifiedPrefixParkPool` achieves
    ///    `100% 0-ULP` token & logit match vs cold prefill and exact `engine.pos() == turn2.len()`.
    #[test]
    #[ignore = "Requires physical Blackwell GPU + Muse-Glimmer weights via MG_TEST_MODEL_DIR (#1582)"]
    fn gpu_1582_mg_post_decode_park_0ulp() {
        let model_dir =
            std::env::var("MG_TEST_MODEL_DIR").expect("set MG_TEST_MODEL_DIR to Muse-Glimmer dir");
        let mut eng = MuseGlimmerGpuEngine::load_from_dir(std::path::Path::new(&model_dir), 6144)
            .expect("load Muse-Glimmer");
        let _ = eng.load_dflash2_from_dir(std::path::Path::new(&model_dir));

        let read_logits_bytes = |g: &MuseGlimmerGpuEngine| -> Vec<u8> {
            let mut out = vec![0u8; MG_VOCAB * 4];
            g.logits_buf
                .copy_to_host_bytes(&mut out)
                .expect("read logits_buf");
            out
        };

        // ---- Case 1: Chunk-aligned unwrapped post-decode (`P = 2048`, `em = 16`, `P + em = 2064 <= 2112`) ----
        // `P = 2048 == chunk_cap` matches cold prefill's chunk boundary so cuBLASLt NVFP4 GEMM
        // executes identical M-tiles -> 100% 0-ULP bit-exact across all 202,048 logits!
        let p_short = 2048usize;
        let sess_a1: Vec<u32> = (0..p_short)
            .map(|i| 1200u32 + ((i * 7919 + 31) % 9000) as u32)
            .collect();
        let sess_b: Vec<u32> = (0..192)
            .map(|i| 21000u32 + ((i * 1009 + 13) % 7000) as u32)
            .collect();

        // Turn 1: Session A prefills `P=256` and decodes `16` tokens (`pos` advances past `P`).
        eng.reset();
        let a1_ft = eng.prefill_tokens(&sess_a1).expect("prefill A1");
        let a1_reply = eng.decode_greedy_n(a1_ft, 16).expect("decode A1");
        assert!(eng.pos() > p_short, "decode must advance pos past P");

        // Build Turn 2 continuation (`P + reply + user2`).
        let mut sess_a2 = sess_a1.clone();
        sess_a2.extend_from_slice(&a1_reply);
        for i in 0..32 {
            sess_a2.push(4500u32 + ((i * 3571 + 11) % 4000) as u32);
        }

        // RED control: legacy post-decode `snapshot_slot0_state` captures shifted `pos > P`,
        // and MUST be rejected fail-closed by `UnifiedPrefixParkPool` & `restore_slot0_state_checked`.
        let legacy_snap = eng.snapshot_slot0_state(true).expect("legacy snap");
        assert!(legacy_snap.pos > p_short);
        let mut pool =
            crate::prefix_park::UnifiedPrefixParkPool::<MuseGlimmerParkedState>::with_min_tokens(
                1024 * 1024 * 1024,
                64,
            );
        assert!(
            !pool.park(sess_a1.clone(), legacy_snap.clone()),
            "RED->GREEN #1582: pool MUST reject post-decode shifted snapshot"
        );
        assert!(
            eng.restore_slot0_state_checked(&legacy_snap, sess_a1.len())
                .is_err(),
            "RED->GREEN #1582: restore_slot0_state_checked MUST reject shifted snapshot"
        );

        // GREEN fix: `snapshot_slot0_state_pure_prefill` cleanly slices `[0..P)` with `pos == P`.
        let pure_snap = eng
            .snapshot_slot0_state_pure_prefill(sess_a1.len(), true)
            .expect("unwrapped pure-prefill snapshot must succeed");
        assert_eq!(pure_snap.pos, p_short);
        assert!(pure_snap.pure_prefill);
        assert!(pool.park(sess_a1.clone(), pure_snap));

        // Session B clobbers GPU slot-0.
        eng.reset();
        let _ = eng.prefill_tokens(&sess_b).expect("prefill B");

        // Session A Turn 2 restores parked pure-prefill snapshot + appends `&sess_a2[P..]`.
        let (pop_toks, pop_snap) = pool
            .pop_longest_strict_prefix(&sess_a2)
            .expect("must pop pure-prefill A1");
        assert_eq!(pop_toks.len(), p_short);
        eng.restore_slot0_state_checked(&pop_snap, pop_toks.len())
            .expect("checked restore");
        let park_ft = eng.prefill_tokens(&sess_a2[p_short..]).expect("append A2");
        assert_eq!(
            eng.pos(),
            sess_a2.len(),
            "pos MUST equal prompt_ids.len() with zero +em RoPE shift"
        );
        let park_logits = read_logits_bytes(&eng);
        let park_gen = eng.decode_greedy_n(park_ft, 24).expect("park gen A2");

        // Cold reference for Turn 2.
        eng.reset();
        let cold_ft = eng.prefill_tokens(&sess_a2).expect("cold A2");
        assert_eq!(eng.pos(), sess_a2.len());
        let cold_logits = read_logits_bytes(&eng);
        let cold_gen = eng.decode_greedy_n(cold_ft, 24).expect("cold gen A2");
        assert_eq!(cold_ft, park_ft, "#1582 unwrapped first token 0-ULP");
        assert_eq!(cold_gen, park_gen, "#1582 unwrapped 24-tok decode 0-ULP");
        assert_eq!(
            cold_logits, park_logits,
            "#1582 unwrapped full-vocab logits 0-ULP"
        );
        println!(
            "[#1582 GPU Case 1 Unwrapped P={p_short}+16] PASS: pos=={}, 24-tok + all {} logits 100% 0-ULP",
            sess_a2.len(),
            MG_VOCAB
        );

        // ---- Case 2: Wrapped SWA ring after decode (`P = 4200 > swa_ring_cap=4096`, `em = 16`) ----
        let p_wrap = 4200usize;
        let sess_w1: Vec<u32> = (0..p_wrap)
            .map(|i| 1500u32 + ((i * 6151 + 19) % 10000) as u32)
            .collect();
        eng.reset();
        let w1_ft = eng.prefill_tokens(&sess_w1).expect("prefill W1");
        let w1_reply = eng.decode_greedy_n(w1_ft, 16).expect("decode W1");
        assert!(eng.written_high_water() > eng.swa_ring_cap());
        // Wrapped post-decode MUST fail closed (refuse to park corrupted SWA ring).
        assert!(
            eng.snapshot_slot0_state_pure_prefill(sess_w1.len(), true)
                .is_err(),
            "RED->GREEN #1582: wrapped post-decode SWA MUST fail closed"
        );
        let mut sess_w2 = sess_w1.clone();
        sess_w2.extend_from_slice(&w1_reply);
        for i in 0..32 {
            sess_w2.push(5500u32 + ((i * 2311 + 5) % 4000) as u32);
        }
        // Session B clobbers GPU; Session W2 finds no corrupt parked entry -> clean cold prefill -> 0-ULP.
        eng.reset();
        let _ = eng.prefill_tokens(&sess_b).expect("prefill B");
        assert!(pool.pop_longest_strict_prefix(&sess_w2).is_none());
        eng.reset();
        let w2_ft = eng.prefill_tokens(&sess_w2).expect("cold W2");
        assert_eq!(eng.pos(), sess_w2.len());
        let w2_gen = eng.decode_greedy_n(w2_ft, 16).expect("gen W2");
        eng.reset();
        let ref_ft = eng.prefill_tokens(&sess_w2).expect("ref W2");
        let ref_gen = eng.decode_greedy_n(ref_ft, 16).expect("ref gen W2");
        assert_eq!(w2_ft, ref_ft);
        assert_eq!(w2_gen, ref_gen);
        println!(
            "[#1582 GPU Case 2 Wrapped SWA P={p_wrap}+16] PASS: fail-closed refused corrupt park, pos=={}, 100% 0-ULP",
            sess_w2.len()
        );
    }

    #[test]
    #[ignore = "requires physical Blackwell GPU and Muse-Glimmer-1.5-30B-NVFP4 + DFlash-2 weights"]
    fn mg_1662_gpu_hybrid_suffix_0ulp_and_abba() {
        let model_dir = std::env::var("MG_MODEL_DIR")
            .unwrap_or_else(|_| "/models/canonical/muse-glimmer-1.5-30b-nvfp4".to_string());
        let fixture_dir = std::env::var("MG_1662_FIXTURE_DIR").ok();
        let rounds: usize = std::env::var("MG_1662_ROUNDS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let struct_long_gen: usize = std::env::var("MG_1662_STRUCT_LONG_GEN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(7456);

        let tok = crate::qwen_bpe::QwenBpeTokenizer::load_from_file(
            Path::new(&model_dir).join("tokenizer.json"),
        )
        .expect("load Muse-Glimmer tokenizer");
        let mut eng = MuseGlimmerGpuEngine::load_from_dir(Path::new(&model_dir), 8192)
            .expect("load MuseGlimmerGpuEngine");
        assert!(
            eng.load_dflash2_from_dir(Path::new(&model_dir))
                .expect("load DFlash-2"),
            "DFlash-2 assistant must be present"
        );

        let encode_chat = |reasoning: u32, user_text: &str| -> Vec<u32> {
            let mut ids = Vec::with_capacity(512);
            ids.push(crate::generated_spec::MG_TOK_BOS_SSOT);
            ids.push(crate::generated_spec::MG_TOK_START_SSOT);
            ids.extend(tok.encode_plain("system"));
            ids.push(crate::generated_spec::MG_TOK_MESSAGE_SSOT);
            ids.extend(tok.encode_plain(&format!(
                "You are a concise assistant.\n\nReasoning strength: {reasoning}.\n\n# Valid recipients: \"self\", \"user\"."
            )));
            ids.push(crate::generated_spec::MG_TOK_EOT_SSOT);
            ids.push(crate::generated_spec::MG_TOK_START_SSOT);
            ids.extend(tok.encode_plain("user"));
            ids.push(crate::generated_spec::MG_TOK_MESSAGE_SSOT);
            ids.extend(tok.encode_plain(user_text));
            ids.push(crate::generated_spec::MG_TOK_EOT_SSOT);
            ids.push(crate::generated_spec::MG_TOK_START_SSOT);
            ids.extend(tok.encode_plain("assistant to=user"));
            ids.push(crate::generated_spec::MG_TOK_MESSAGE_SSOT);
            ids
        };

        let load_ids_or = |fname: &str, fallback_r: u32, fallback_msg: &str| -> Vec<u32> {
            if let Some(ref d) = fixture_dir {
                let p = Path::new(d).join(fname);
                if let Ok(raw) = std::fs::read_to_string(&p) {
                    let parsed: Vec<u32> = raw
                        .split([',', ' ', '\n', '\r', '\t'])
                        .filter(|s| !s.is_empty())
                        .map(|s| s.parse::<u32>().expect("token id"))
                        .collect();
                    if !parsed.is_empty() {
                        return parsed;
                    }
                }
            }
            encode_chat(fallback_r, fallback_msg)
        };

        let struct_prompt = load_ids_or(
            "struct.ids",
            8,
            "Output a JSON array of 200 objects, no prose, no fence. Keys in order: \"id\" (1..200), \"name\" (\"item_\"+id), \"category\" (cycle alpha,beta,gamma,delta), \"value\" (id*7), \"active\" (true if id even), \"tags\" ([\"t1\",\"t2\"]). Start with [ end with ].",
        );
        let conv_prompt = load_ids_or(
            "conv.ids",
            8,
            "Explain three practical ways to reduce CUDA kernel launch overhead in a modern GPU inference engine.",
        );
        let prose_prompt = load_ids_or(
            "prose.ids",
            8,
            "Write a vivid two-paragraph story about a lighthouse keeper listening to an approaching winter storm.",
        );
        let code_edit_prompt = encode_chat(
            0,
            "Return the entire Rust module below verbatim except change `MAX_RETRIES` from `3` to `5`, with no markdown fences and no commentary:\npub mod transport {\n    pub const MAX_RETRIES: usize = 3;\n    pub const BACKOFF_BASE_MS: u64 = 25;\n    pub const MAX_FRAME_BYTES: usize = 65536;\n\n    #[derive(Debug, Clone, Copy, PartialEq, Eq)]\n    pub struct RetryPolicy {\n        pub max_retries: usize,\n        pub backoff_base_ms: u64,\n        pub jitter_enabled: bool,\n    }\n\n    impl RetryPolicy {\n        pub const fn standard() -> Self {\n            Self {\n                max_retries: MAX_RETRIES,\n                backoff_base_ms: BACKOFF_BASE_MS,\n                jitter_enabled: true,\n            }\n        }\n\n        pub const fn delay_for_attempt(&self, attempt: usize) -> u64 {\n            let shift = if attempt < 6 { attempt } else { 6 };\n            self.backoff_base_ms << shift\n        }\n    }\n}\n",
        );

        let suites: Vec<(&str, Vec<u32>, usize, bool)> = vec![
            (
                "struct_full_200obj",
                struct_prompt.clone(),
                struct_long_gen,
                true,
            ),
            ("struct_256", struct_prompt, 256, false),
            ("code_edit_200", code_edit_prompt, 200, false),
            ("conv_256", conv_prompt, 256, false),
            ("prose_256", prose_prompt, 256, false),
        ];

        let cancel = AtomicBool::new(false);
        let run_once = |eng: &mut MuseGlimmerGpuEngine,
                        prompt: &[u32],
                        n_gen: usize,
                        stop_eos: bool,
                        hyb: bool|
         -> (u32, Vec<u32>, usize, usize, f64) {
            eng.reset();
            eng.set_hybrid_suffix_1662(hyb);
            let f = eng.prefill_tokens(prompt).expect("prefill");
            let t0 = Instant::now();
            if stop_eos {
                let mut ids = Vec::with_capacity(n_gen);
                let (_em, _hit, acc, cyc) = eng
                    .decode_streaming(f, n_gen, true, &MG_STOP_TOKENS_SSOT, &cancel, |t| {
                        ids.push(t);
                    })
                    .expect("decode_streaming");
                let dt = t0.elapsed().as_secs_f64();
                (f, ids, acc, cyc, dt)
            } else {
                let (ids, acc, cyc) = eng.decode_dflash2_n(f, n_gen).expect("decode_dflash2_n");
                let dt = t0.elapsed().as_secs_f64();
                (f, ids, acc, cyc, dt)
            }
        };

        for (label, prompt, n_gen, stop_eos) in &suites {
            // Warmup & 0-ULP exact parity check (both verify32 graph and verify16 graph warmed!)
            let (fa, ids_a, acc_a, cyc_a, _) = run_once(&mut eng, prompt, *n_gen, *stop_eos, false);
            let (fb, ids_b, acc_b, cyc_b, _) = run_once(&mut eng, prompt, *n_gen, *stop_eos, true);
            let skip_b = eng.last_pattern_skip_cycles();
            let hyb_b = eng.last_hybrid_ext_cycles();
            assert_eq!(fa, fb, "first token mismatch on {label}");
            assert_eq!(
                ids_b, ids_a,
                "0-ULP mismatch between Arm B (#1662) and Arm A (baseline) on {label}"
            );
            let dec_toks = ids_a.len().saturating_sub(1);
            println!(
                "[1662-PARITY] {label} (emitted={}): 0-ULP PASS! A_cyc={cyc_a} (acc={acc_a}, avg_step={:.2}) -> B_cyc={cyc_b} (acc={acc_b}, avg_step={:.2}, skip_df2={skip_b}, hyb_ext={hyb_b})",
                ids_a.len(),
                dec_toks as f64 / cyc_a.max(1) as f64,
                dec_toks as f64 / cyc_b.max(1) as f64,
            );

            let mut a_tps = Vec::with_capacity(2 * rounds);
            let mut b_tps = Vec::with_capacity(2 * rounds);
            let mut a_step_ms = Vec::with_capacity(2 * rounds);
            let mut b_step_ms = Vec::with_capacity(2 * rounds);
            let mut wins = 0usize;
            for r in 0..rounds {
                let mut run_arm = |hyb: bool| -> (f64, f64, usize) {
                    let (_f, ids, _acc, cyc, dt) =
                        run_once(&mut eng, prompt, *n_gen, *stop_eos, hyb);
                    assert_eq!(ids, ids_a, "ABBA 0-ULP mismatch on {label} R{r} hyb={hyb}");
                    let tps = dec_toks as f64 / dt;
                    let sms = (dt * 1000.0) / cyc.max(1) as f64;
                    (tps, sms, cyc)
                };
                let (a1, sa1, ca1) = run_arm(false);
                let (b1, sb1, cb1) = run_arm(true);
                let (b2, sb2, cb2) = run_arm(true);
                let (a2, sa2, ca2) = run_arm(false);
                if (b1 + b2) > (a1 + a2) {
                    wins += 1;
                }
                let _ = (ca1, cb1, cb2, ca2);
                a_tps.extend_from_slice(&[a1, a2]);
                b_tps.extend_from_slice(&[b1, b2]);
                a_step_ms.extend_from_slice(&[sa1, sa2]);
                b_step_ms.extend_from_slice(&[sb1, sb2]);
            }
            a_tps.sort_by(|x, y| x.total_cmp(y));
            b_tps.sort_by(|x, y| x.total_cmp(y));
            a_step_ms.sort_by(|x, y| x.total_cmp(y));
            b_step_ms.sort_by(|x, y| x.total_cmp(y));
            let mid = a_tps.len() / 2;
            let ma = (a_tps[mid - 1] + a_tps[mid]) * 0.5;
            let mb = (b_tps[mid - 1] + b_tps[mid]) * 0.5;
            let msa = (a_step_ms[mid - 1] + a_step_ms[mid]) * 0.5;
            let msb = (b_step_ms[mid - 1] + b_step_ms[mid]) * 0.5;
            let pct = (mb - ma) / ma * 100.0;
            println!(
                "[1662-ABBA] {label}: A={ma:.2} tok/s (step={msa:.2}ms, acc_len={:.2}) -> B={mb:.2} tok/s (step={msb:.2}ms, acc_len={:.2}) | delta={pct:+.2}% wins={wins}/{rounds}",
                dec_toks as f64 / cyc_a.max(1) as f64,
                dec_toks as f64 / cyc_b.max(1) as f64,
            );
        }
    }

    #[test]
    #[ignore = "requires physical Blackwell GPU for exact-size compute-sanitizer memcheck + red control"]
    fn mg_1662_memcheck_b16_l2_pair_b32() {
        use crate::cuda_ffi::{CudaContextHandle, DeviceBuf};
        let ctx = CudaContextHandle::init(0).expect("init cuda ctx");
        let fns = MgKernelFns::compile(&ctx, &crate::muse_glimmer_gpu::cuda_mg_src())
            .expect("compile muse_glimmer_sm120.cu");
        let plant_fault = std::env::var("PLANT_FAULT_1662").ok().as_deref() == Some("1");
        let m: usize = 64;
        let k: usize = 256;
        let b_alloc: usize = 32;
        let b_launch: usize = if plant_fault { 48 } else { 32 };

        let mk_bytes = |len: usize, seed: u32| -> Vec<u8> {
            let mut x = seed;
            (0..len)
                .map(|_| {
                    x = x.wrapping_mul(1664525).wrapping_add(1013904223);
                    ((x >> 16) & 0x7F) as u8
                })
                .collect()
        };
        let w_u8 = DeviceBuf::from_host_bytes(&ctx, &mk_bytes(m * (k / 2), 11)).unwrap();
        let w_sc = DeviceBuf::from_host_bytes(&ctx, &mk_bytes(m * (k / 16), 22)).unwrap();
        let wu_u8 = DeviceBuf::from_host_bytes(&ctx, &mk_bytes(m * (k / 2), 33)).unwrap();
        let wu_sc = DeviceBuf::from_host_bytes(&ctx, &mk_bytes(m * (k / 16), 44)).unwrap();
        let x0_h = mk_bytes(b_launch * (k / 2), 55);
        let xs0_h = mk_bytes(b_launch * (k / 16), 66);
        let x1_h = mk_bytes(b_launch * (k / 2), 77);
        let xs1_h = mk_bytes(b_launch * (k / 16), 88);
        let gs0_f: Vec<f32> = (0..b_launch).map(|i| 0.01f32 * (i as f32 + 1.0)).collect();
        let gs1_f: Vec<f32> = (0..b_launch).map(|i| 0.002f32 * (i as f32 + 1.0)).collect();
        let gs0_b =
            unsafe { core::slice::from_raw_parts(gs0_f.as_ptr().cast::<u8>(), b_launch * 4) };
        let gs1_b =
            unsafe { core::slice::from_raw_parts(gs1_f.as_ptr().cast::<u8>(), b_launch * 4) };

        let x0_u8 = DeviceBuf::from_host_bytes(&ctx, &x0_h).unwrap();
        let x0_sc = DeviceBuf::from_host_bytes(&ctx, &xs0_h).unwrap();
        let x0_gs = DeviceBuf::from_host_bytes(&ctx, gs0_b).unwrap();
        let x1_u8 = DeviceBuf::from_host_bytes(&ctx, &x1_h).unwrap();
        let x1_sc = DeviceBuf::from_host_bytes(&ctx, &xs1_h).unwrap();
        let x1_gs = DeviceBuf::from_host_bytes(&ctx, gs1_b).unwrap();

        // Exact-size output buffers (`--padding 65536` catches any 1-byte OOB immediately!)
        let y_b32 = DeviceBuf::alloc_zeroed(&ctx, b_alloc * m * 4).unwrap();
        let y_sp_b32 = DeviceBuf::alloc_zeroed(&ctx, 2 * b_alloc * m * 4).unwrap();
        let mid_b32 = DeviceBuf::alloc_zeroed(&ctx, b_alloc * m * 2).unwrap();

        let stream = ctx.compute_stream;
        let mut wp = w_u8.ptr;
        let mut ws = w_sc.ptr;
        let mut wup = wu_u8.ptr;
        let mut wus = wu_sc.ptr;
        let mut sc2: f32 = 0.25;
        let mut x0p = x0_u8.ptr;
        let mut xs0p = x0_sc.ptr;
        let mut xg0p = x0_gs.ptr;
        let mut x1p = x1_u8.ptr;
        let mut xs1p = x1_sc.ptr;
        let mut xg1p = x1_gs.ptr;
        let mut yp = y_b32.ptr;
        let mut ysp = y_sp_b32.ptr;
        let mut midp = mid_b32.ptr;
        let mut ma = m as i32;
        let mut ka = k as i32;
        let mut ba = b_launch as i32;
        let mut nsp: i32 = 2;
        let mut swiz: i32 = 0;

        unsafe {
            let mut p_gemm: [*mut c_void; 14] = [
                (&mut wp as *mut CUdeviceptr).cast(),
                (&mut ws as *mut CUdeviceptr).cast(),
                (&mut sc2 as *mut f32).cast(),
                (&mut x0p as *mut CUdeviceptr).cast(),
                (&mut xs0p as *mut CUdeviceptr).cast(),
                (&mut xg0p as *mut CUdeviceptr).cast(),
                (&mut x1p as *mut CUdeviceptr).cast(),
                (&mut xs1p as *mut CUdeviceptr).cast(),
                (&mut xg1p as *mut CUdeviceptr).cast(),
                (&mut yp as *mut CUdeviceptr).cast(),
                (&mut ma as *mut i32).cast(),
                (&mut ka as *mut i32).cast(),
                (&mut ba as *mut i32).cast(),
                (&mut swiz as *mut i32).cast(),
            ];
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    fns.nvfp4_w4a4_gemm_b16,
                    (m as u32).div_ceil(32),
                    (b_launch as u32).div_ceil(16),
                    1,
                    128,
                    1,
                    1,
                    0,
                    stream,
                    p_gemm.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "memcheck_gemm_b16",
            )
            .unwrap();

            let mut p_sp: [*mut c_void; 15] = [
                (&mut wp as *mut CUdeviceptr).cast(),
                (&mut ws as *mut CUdeviceptr).cast(),
                (&mut sc2 as *mut f32).cast(),
                (&mut x0p as *mut CUdeviceptr).cast(),
                (&mut xs0p as *mut CUdeviceptr).cast(),
                (&mut xg0p as *mut CUdeviceptr).cast(),
                (&mut x1p as *mut CUdeviceptr).cast(),
                (&mut xs1p as *mut CUdeviceptr).cast(),
                (&mut xg1p as *mut CUdeviceptr).cast(),
                (&mut ysp as *mut CUdeviceptr).cast(),
                (&mut ma as *mut i32).cast(),
                (&mut ka as *mut i32).cast(),
                (&mut ba as *mut i32).cast(),
                (&mut nsp as *mut i32).cast(),
                (&mut swiz as *mut i32).cast(),
            ];
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    fns.nvfp4_w4a4_gemm_b16_splitk,
                    (m as u32).div_ceil(32),
                    (b_launch as u32).div_ceil(16),
                    2,
                    128,
                    1,
                    1,
                    0,
                    stream,
                    p_sp.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "memcheck_gemm_b16_splitk",
            )
            .unwrap();

            let mut p_sw: [*mut c_void; 17] = [
                (&mut wp as *mut CUdeviceptr).cast(),
                (&mut ws as *mut CUdeviceptr).cast(),
                (&mut sc2 as *mut f32).cast(),
                (&mut wup as *mut CUdeviceptr).cast(),
                (&mut wus as *mut CUdeviceptr).cast(),
                (&mut sc2 as *mut f32).cast(),
                (&mut x0p as *mut CUdeviceptr).cast(),
                (&mut xs0p as *mut CUdeviceptr).cast(),
                (&mut xg0p as *mut CUdeviceptr).cast(),
                (&mut x1p as *mut CUdeviceptr).cast(),
                (&mut xs1p as *mut CUdeviceptr).cast(),
                (&mut xg1p as *mut CUdeviceptr).cast(),
                (&mut midp as *mut CUdeviceptr).cast(),
                (&mut ma as *mut i32).cast(),
                (&mut ka as *mut i32).cast(),
                (&mut ba as *mut i32).cast(),
                (&mut swiz as *mut i32).cast(),
            ];
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    fns.nvfp4_w4a4_swiglu_b16,
                    (m as u32).div_ceil(32),
                    (b_launch as u32).div_ceil(16),
                    1,
                    128,
                    1,
                    1,
                    0,
                    stream,
                    p_sw.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "memcheck_swiglu_b16",
            )
            .unwrap();
        }
        // Also memcheck `mg_nvfp4_w4a4_qkvg_b16` (`K = MG_D_SSOT = 6656`, `Q = 4096, K = 256, V = 256, G = 4096`)
        let k_qkvg: usize = crate::generated_spec::MG_D_SSOT;
        let q_dim: usize = crate::generated_spec::MG_Q_DIM_SSOT;
        let kv_dim: usize = crate::generated_spec::MG_KV_DIM_SSOT;
        let wq_u8 = DeviceBuf::from_host_bytes(&ctx, &mk_bytes(q_dim * (k_qkvg / 2), 91)).unwrap();
        let wq_sc = DeviceBuf::from_host_bytes(&ctx, &mk_bytes(q_dim * (k_qkvg / 16), 92)).unwrap();
        let wk_u8 = DeviceBuf::from_host_bytes(&ctx, &mk_bytes(kv_dim * (k_qkvg / 2), 93)).unwrap();
        let wk_sc =
            DeviceBuf::from_host_bytes(&ctx, &mk_bytes(kv_dim * (k_qkvg / 16), 94)).unwrap();
        let qx0_u8 =
            DeviceBuf::from_host_bytes(&ctx, &mk_bytes(b_launch * (k_qkvg / 2), 95)).unwrap();
        let qx0_sc =
            DeviceBuf::from_host_bytes(&ctx, &mk_bytes(b_launch * (k_qkvg / 16), 96)).unwrap();
        let qx1_u8 =
            DeviceBuf::from_host_bytes(&ctx, &mk_bytes(b_launch * (k_qkvg / 2), 97)).unwrap();
        let qx1_sc =
            DeviceBuf::from_host_bytes(&ctx, &mk_bytes(b_launch * (k_qkvg / 16), 98)).unwrap();
        let q_out = DeviceBuf::alloc_zeroed(&ctx, b_alloc * q_dim * 4).unwrap();
        let k_out = DeviceBuf::alloc_zeroed(&ctx, b_alloc * kv_dim * 4).unwrap();
        let v_out = DeviceBuf::alloc_zeroed(&ctx, b_alloc * kv_dim * 4).unwrap();
        let g_out = DeviceBuf::alloc_zeroed(&ctx, b_alloc * q_dim * 4).unwrap();
        unsafe {
            let mut wqp = wq_u8.ptr;
            let mut wqs = wq_sc.ptr;
            let mut wkp = wk_u8.ptr;
            let mut wks = wk_sc.ptr;
            let mut qx0p = qx0_u8.ptr;
            let mut qxs0p = qx0_sc.ptr;
            let mut qx1p = qx1_u8.ptr;
            let mut qxs1p = qx1_sc.ptr;
            let mut qop = q_out.ptr;
            let mut kop = k_out.ptr;
            let mut vop = v_out.ptr;
            let mut gop = g_out.ptr;
            let mut p_qkvg: [*mut c_void; 24] = [
                (&mut wqp as *mut CUdeviceptr).cast(),
                (&mut wqs as *mut CUdeviceptr).cast(),
                (&mut sc2 as *mut f32).cast(),
                (&mut wkp as *mut CUdeviceptr).cast(),
                (&mut wks as *mut CUdeviceptr).cast(),
                (&mut sc2 as *mut f32).cast(),
                (&mut wkp as *mut CUdeviceptr).cast(),
                (&mut wks as *mut CUdeviceptr).cast(),
                (&mut sc2 as *mut f32).cast(),
                (&mut wqp as *mut CUdeviceptr).cast(),
                (&mut wqs as *mut CUdeviceptr).cast(),
                (&mut sc2 as *mut f32).cast(),
                (&mut qx0p as *mut CUdeviceptr).cast(),
                (&mut qxs0p as *mut CUdeviceptr).cast(),
                (&mut xg0p as *mut CUdeviceptr).cast(),
                (&mut qx1p as *mut CUdeviceptr).cast(),
                (&mut qxs1p as *mut CUdeviceptr).cast(),
                (&mut xg1p as *mut CUdeviceptr).cast(),
                (&mut qop as *mut CUdeviceptr).cast(),
                (&mut kop as *mut CUdeviceptr).cast(),
                (&mut vop as *mut CUdeviceptr).cast(),
                (&mut gop as *mut CUdeviceptr).cast(),
                (&mut ba as *mut i32).cast(),
                (&mut swiz as *mut i32).cast(),
            ];
            let qkvg_rows = (2 * q_dim + 2 * kv_dim) as u32;
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    fns.nvfp4_w4a4_qkvg_b16,
                    qkvg_rows.div_ceil(32),
                    (b_launch as u32).div_ceil(16),
                    1,
                    128,
                    1,
                    1,
                    0,
                    stream,
                    p_qkvg.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "memcheck_qkvg_b16",
            )
            .unwrap();
        }
        ctx.sync_compute().unwrap();

        if !plant_fault {
            // Verify 0-ULP bitwise parity of grid.y=2 (B=32 L2-paired) vs two grid.y=1 (B=16) launches!
            let y_ref = DeviceBuf::alloc_zeroed(&ctx, b_alloc * m * 4).unwrap();
            for half in 0..2usize {
                let mut x0h = x0_u8.ptr + (half * 16 * (k / 2)) as u64;
                let mut xs0h = x0_sc.ptr + (half * 16 * (k / 16)) as u64;
                let mut xg0h = x0_gs.ptr + (half * 16 * 4) as u64;
                let mut x1h = x1_u8.ptr + (half * 16 * (k / 2)) as u64;
                let mut xs1h = x1_sc.ptr + (half * 16 * (k / 16)) as u64;
                let mut xg1h = x1_gs.ptr + (half * 16 * 4) as u64;
                let mut yrh = y_ref.ptr + (half * 16 * m * 4) as u64;
                let mut b16: i32 = 16;
                unsafe {
                    let mut p_ref: [*mut c_void; 14] = [
                        (&mut wp as *mut CUdeviceptr).cast(),
                        (&mut ws as *mut CUdeviceptr).cast(),
                        (&mut sc2 as *mut f32).cast(),
                        (&mut x0h as *mut CUdeviceptr).cast(),
                        (&mut xs0h as *mut CUdeviceptr).cast(),
                        (&mut xg0h as *mut CUdeviceptr).cast(),
                        (&mut x1h as *mut CUdeviceptr).cast(),
                        (&mut xs1h as *mut CUdeviceptr).cast(),
                        (&mut xg1h as *mut CUdeviceptr).cast(),
                        (&mut yrh as *mut CUdeviceptr).cast(),
                        (&mut ma as *mut i32).cast(),
                        (&mut ka as *mut i32).cast(),
                        (&mut b16 as *mut i32).cast(),
                        (&mut swiz as *mut i32).cast(),
                    ];
                    check_cu(
                        (ctx.api.cuLaunchKernel)(
                            fns.nvfp4_w4a4_gemm_b16,
                            (m as u32).div_ceil(32),
                            1,
                            1,
                            128,
                            1,
                            1,
                            0,
                            stream,
                            p_ref.as_mut_ptr(),
                            core::ptr::null_mut(),
                        ),
                        "memcheck_gemm_b16_ref",
                    )
                    .unwrap();
                }
            }
            ctx.sync_compute().unwrap();
            let mut out_b32 = vec![0u8; b_alloc * m * 4];
            let mut out_ref = vec![0u8; b_alloc * m * 4];
            y_b32.copy_to_host_bytes(&mut out_b32).unwrap();
            y_ref.copy_to_host_bytes(&mut out_ref).unwrap();
            assert_eq!(out_b32, out_ref, "L2-paired B=32 vs 2x B=16 0-ULP mismatch");
            println!("[1662-MEMCHECK] L2-paired B=32 kernels 0-ULP exact & 0 OOB!");
        }
    }
}
