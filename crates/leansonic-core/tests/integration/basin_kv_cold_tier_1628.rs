//! Gate 3 / Gate 4 / Gate 5 verification & physical NVMe+GPU ABBA harness for Issue `#1628`:
//! `BasinKV` Opt-In NVMe Cold Tier + Layer-Ahead `L=1..2` Prefetcher.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use leansonic_core::basin_kv::{
    f32_to_bf16_bits, f32_to_f16_bits, BasinKvConfig, BasinKvHostSlot, BasinKvPrefetchCoordinator,
    BasinKvTier, ColdBlockLayout, HostKvFormat,
};
use leansonic_core::generated_low_ir::{
    basin_cold_align_up_4k_1628_ir, basin_cold_block_offset_1628_ir,
    basin_cold_clamp_lookahead_1628_ir, basin_cold_post_append_fits_1638_ir,
    basin_cold_prefetch_target_1628_ir, basin_cold_ram_cache_cap_1628_ir,
    basin_cold_ring_slot_1628_ir, basin_cold_ring_slots_1628_ir, basin_cold_tier_is_nvme_1628_ir,
};
use leansonic_core::generated_spec::{Q38_QSA_HD_SSOT, Q38_QSA_N_KV_SSOT, Q38_QSA_ROPE_DIM_SSOT};
use leansonic_core::sha256::sha256_hex;

#[test]
fn ssot_ir_and_ring_disjointness_and_tier_parse_1628() {
    // Default tier is inert (`0 = HostRam`), opt-in NVMe is `1 = NvmeCold`.
    assert!(!basin_cold_tier_is_nvme_1628_ir(0));
    assert!(basin_cold_tier_is_nvme_1628_ir(1));
    assert!(!basin_cold_tier_is_nvme_1628_ir(2));
    assert_eq!(BasinKvTier::default(), BasinKvTier::HostRam);
    assert!(!BasinKvTier::HostRam.is_nvme());
    assert!(BasinKvTier::NvmeCold.is_nvme());

    assert_eq!(BasinKvTier::parse("ram").unwrap(), BasinKvTier::HostRam);
    assert_eq!(BasinKvTier::parse("off").unwrap(), BasinKvTier::HostRam);
    assert_eq!(BasinKvTier::parse("nvme").unwrap(), BasinKvTier::NvmeCold);
    assert_eq!(BasinKvTier::parse("cold").unwrap(), BasinKvTier::NvmeCold);
    assert!(BasinKvTier::parse("bogus").is_err());

    // Lookahead clamp and ring slot count.
    assert_eq!(basin_cold_clamp_lookahead_1628_ir(0), 0);
    assert_eq!(basin_cold_clamp_lookahead_1628_ir(1), 1);
    assert_eq!(basin_cold_clamp_lookahead_1628_ir(2), 2);
    assert_eq!(basin_cold_clamp_lookahead_1628_ir(99), 2);
    assert_eq!(basin_cold_ring_slots_1628_ir(0), 1);
    assert_eq!(basin_cold_ring_slots_1628_ir(1), 2);
    assert_eq!(basin_cold_ring_slots_1628_ir(2), 3);

    // Ring disjointness across active lookahead windows (Theorem 2).
    for l in [1u64, 2] {
        let slots = basin_cold_ring_slots_1628_ir(l);
        for l1 in 0..24u64 {
            for l2 in (l1 + 1)..=(l1 + l) {
                assert_ne!(
                    basin_cold_ring_slot_1628_ir(l1, slots),
                    basin_cold_ring_slot_1628_ir(l2, slots),
                    "active layers {l1} and {l2} aliased for L={l}"
                );
            }
        }
    }

    // 4 KiB O_DIRECT alignment and block offsets derived from Qwen3.8 SSOT (`#1639`).
    assert_eq!(basin_cold_align_up_4k_1628_ir(1), 4096);
    assert_eq!(basin_cold_align_up_4k_1628_ir(4096), 4096);
    assert_eq!(basin_cold_align_up_4k_1628_ir(4097), 8192);
    let q38_int8 = ColdBlockLayout::new(32, Q38_QSA_N_KV_SSOT, Q38_QSA_HD_SSOT);
    let q38_int8_cap =
        basin_cold_ram_cache_cap_1628_ir(8 * 1024 * 1024, q38_int8.payload_bytes as u64);
    assert_eq!(
        (q38_int8.payload_bytes, q38_int8.record_stride, q38_int8_cap),
        (33280, 36864, 252)
    );
    let q38_wht4 = ColdBlockLayout::new(32, Q38_QSA_N_KV_SSOT, Q38_QSA_HD_SSOT / 2);
    let q38_wht4_cap =
        basin_cold_ram_cache_cap_1628_ir(8 * 1024 * 1024, q38_wht4.payload_bytes as u64);
    assert_eq!(
        (q38_wht4.payload_bytes, q38_wht4.record_stride, q38_wht4_cap),
        (16896, 20480, 496)
    );
    assert_eq!(
        basin_cold_block_offset_1628_ir(10, q38_int8.record_stride as u64),
        368640
    );

    // Layer-ahead target, RAM cache cap, and #1638 post-append budget IR.
    assert_eq!(basin_cold_prefetch_target_1628_ir(0, 2, 12), 2);
    assert_eq!(basin_cold_prefetch_target_1628_ir(10, 2, 12), 12);
    assert_eq!(
        basin_cold_ram_cache_cap_1628_ir(8 * 1024 * 1024, 0),
        8 * 1024 * 1024
    );
    assert!(basin_cold_post_append_fits_1638_ir(
        8680,
        1_031_680,
        0,
        1 << 20
    ));
    assert!(!basin_cold_post_append_fits_1638_ir(
        8960,
        1_064_960,
        0,
        1 << 20
    ));
    assert!(!basin_cold_post_append_fits_1638_ir(0, 0, 1040, 64));
}

#[test]
fn nvme_cold_tier_enforces_host_budget_fail_closed_1638() {
    let mut tmp_dir = std::env::temp_dir();
    tmp_dir.push(format!("leansonic_test_1638_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&tmp_dir);

    let row_elems = Q38_QSA_N_KV_SSOT * Q38_QSA_HD_SSOT;
    for use_bf16 in [false, true] {
        // Case 1: 992 tokens with 1 MiB budget and 8 MiB cache fits (1,040,360 <= 1,048,576).
        let mut c = BasinKvConfig::q38_default(true);
        c.tier = BasinKvTier::NvmeCold;
        c.host_budget_bytes = 1 << 20;
        c.cold_ram_cache_mib = 8;
        let mut s = BasinKvHostSlot::with_cold_dir(
            c,
            Q38_QSA_N_KV_SSOT,
            Q38_QSA_HD_SSOT,
            Q38_QSA_ROPE_DIM_SSOT,
            Some(&tmp_dir),
        );
        assert!(s.cold_backing().is_some());
        let x992 = vec![f32_to_f16_bits(0.5); 992 * row_elems];
        let res992 = if use_bf16 {
            s.append_bf16_rows(&x992, &x992, 992)
        } else {
            s.append_f16_rows(&x992, &x992, 992)
        };
        assert!(res992.is_ok());
        assert_eq!(s.host_bytes_used(), 1_040_360);
        assert!(s.host_bytes_used() <= c.host_budget_bytes);

        // Appending 32 more tokens would push to 1,073,920 > 1 MiB -> MUST fail closed with 0 state mutation!
        let x32 = vec![f32_to_f16_bits(1.25); 32 * row_elems];
        let before_tokens = s.total_tokens;
        let before_bytes = s.host_bytes_used();
        let mut ref_k = vec![0u16; c.working_set * row_elems];
        let mut ref_v = vec![0u16; c.working_set * row_elems];
        let ref_eff = if use_bf16 {
            s.materialize_working_set_bf16(&[], before_tokens, &mut ref_k, &mut ref_v)
        } else {
            s.materialize_working_set_f16(&[], before_tokens, &mut ref_k, &mut ref_v)
        };
        let res_over = if use_bf16 {
            s.append_bf16_rows(&x32, &x32, 32)
        } else {
            s.append_f16_rows(&x32, &x32, 32)
        };
        assert!(
            res_over.is_err(),
            "expected budget rejection on 992+32 (bf16={use_bf16})"
        );
        assert_eq!(s.total_tokens, before_tokens);
        assert_eq!(s.host_bytes_used(), before_bytes);
        let mut after_k = vec![0u16; c.working_set * row_elems];
        let mut after_v = vec![0u16; c.working_set * row_elems];
        let after_eff = if use_bf16 {
            s.materialize_working_set_bf16(&[], s.total_tokens, &mut after_k, &mut after_v)
        } else {
            s.materialize_working_set_f16(&[], s.total_tokens, &mut after_k, &mut after_v)
        };
        assert_eq!(after_eff, ref_eff);
        assert_eq!(after_k[..ref_eff * row_elems], ref_k[..ref_eff * row_elems]);
        assert_eq!(after_v[..ref_eff * row_elems], ref_v[..ref_eff * row_elems]);

        // Case 2: Single 1,024-token append and 4x256 incremental append both reject at 1 MiB budget.
        let mut s_one = BasinKvHostSlot::with_cold_dir(
            c,
            Q38_QSA_N_KV_SSOT,
            Q38_QSA_HD_SSOT,
            Q38_QSA_ROPE_DIM_SSOT,
            Some(&tmp_dir),
        );
        let x1024 = vec![0u16; 1024 * row_elems];
        let res1024 = if use_bf16 {
            s_one.append_bf16_rows(&x1024, &x1024, 1024)
        } else {
            s_one.append_f16_rows(&x1024, &x1024, 1024)
        };
        assert!(res1024.is_err());
        assert_eq!(s_one.total_tokens, 0);
        assert_eq!(s_one.host_bytes_used(), 0);

        let mut s_inc = BasinKvHostSlot::with_cold_dir(
            c,
            Q38_QSA_N_KV_SSOT,
            Q38_QSA_HD_SSOT,
            Q38_QSA_ROPE_DIM_SSOT,
            Some(&tmp_dir),
        );
        let x256 = vec![0u16; 256 * row_elems];
        for i in 0..4 {
            let r = if use_bf16 {
                s_inc.append_bf16_rows(&x256, &x256, 256)
            } else {
                s_inc.append_f16_rows(&x256, &x256, 256)
            };
            if i < 3 {
                assert!(r.is_ok());
                assert!(s_inc.host_bytes_used() <= c.host_budget_bytes);
            } else {
                assert!(
                    r.is_err(),
                    "4th 256-tok chunk must fail closed at 1 MiB budget"
                );
                assert_eq!(s_inc.total_tokens, 768);
                assert!(s_inc.host_bytes_used() <= c.host_budget_bytes);
            }
        }

        // Case 3: 1,024 tokens with 0 MiB cache succeeds (8,960 <= 1 MiB).
        let mut c0 = c;
        c0.cold_ram_cache_mib = 0;
        let mut s0 = BasinKvHostSlot::with_cold_dir(
            c0,
            Q38_QSA_N_KV_SSOT,
            Q38_QSA_HD_SSOT,
            Q38_QSA_ROPE_DIM_SSOT,
            Some(&tmp_dir),
        );
        let r0 = if use_bf16 {
            s0.append_bf16_rows(&x1024, &x1024, 1024)
        } else {
            s0.append_f16_rows(&x1024, &x1024, 1024)
        };
        assert!(r0.is_ok());
        assert_eq!(s0.host_bytes_used(), 8960);

        // Case 4: 1 token with 0 MiB cache and 64 B host budget fails closed (tail 1,040 B > 64 B).
        let mut c_tiny = c0;
        c_tiny.host_budget_bytes = 64;
        let mut s_tiny = BasinKvHostSlot::with_cold_dir(
            c_tiny,
            Q38_QSA_N_KV_SSOT,
            Q38_QSA_HD_SSOT,
            Q38_QSA_ROPE_DIM_SSOT,
            Some(&tmp_dir),
        );
        let x1 = vec![0u16; row_elems];
        let r_tiny = if use_bf16 {
            s_tiny.append_bf16_rows(&x1, &x1, 1)
        } else {
            s_tiny.append_f16_rows(&x1, &x1, 1)
        };
        assert!(r_tiny.is_err());
        assert_eq!(s_tiny.total_tokens, 0);
        assert_eq!(s_tiny.host_bytes_used(), 0);
    }
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn differential_0ulp_parity_ram_vs_nvme_l0_l1_l2_and_fallback_soundness_1628() {
    let n_layers = 6usize;
    let n_kv = 2usize;
    let head_dim = 64usize;
    let rope_dim = 16usize;
    let row_elems = n_kv * head_dim;
    // Deliberately non-block-aligned (128 full blocks + 17 tail tokens = 4113 tokens)
    // so both NVMe cold blocks and the in-RAM partial tail are exercised together!
    let total_tokens = 4113usize;

    let mut tmp_dir = std::env::temp_dir();
    tmp_dir.push(format!("leansonic_test_1628_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&tmp_dir);

    for fmt in [HostKvFormat::Int8, HostKvFormat::WhtInt4] {
        for use_bf16 in [false, true] {
            let mut ram_cfg = BasinKvConfig::q38_default(true);
            ram_cfg.working_set = 1024;
            ram_cfg.sinks = 64;
            ram_cfg.local_window = 256;
            ram_cfg.block_size = 32;
            ram_cfg.host_format = fmt;
            ram_cfg.tier = BasinKvTier::HostRam;

            let mut nvme_cfg = ram_cfg;
            nvme_cfg.tier = BasinKvTier::NvmeCold;
            // Small bounded RAM cache (32 KiB) forces cold eviction & NVMe reads on sparse blocks!
            nvme_cfg.cold_ram_cache_mib = 0;

            let mut ram_slots: Vec<BasinKvHostSlot> = (0..n_layers)
                .map(|_| BasinKvHostSlot::new(ram_cfg, n_kv, head_dim, rope_dim))
                .collect();
            let mut nvme_slots: Vec<BasinKvHostSlot> = (0..n_layers)
                .map(|_| {
                    BasinKvHostSlot::with_cold_dir(
                        nvme_cfg,
                        n_kv,
                        head_dim,
                        rope_dim,
                        Some(&tmp_dir),
                    )
                })
                .collect();

            // Populate deterministic K/V rows across all 6 layers (in realistic 512-token chunks + tail).
            let mut k_buf = vec![0u16; 512 * row_elems];
            let mut v_buf = vec![0u16; 512 * row_elems];
            for l in 0..n_layers {
                let mut done = 0usize;
                while done < total_tokens {
                    let take = (total_tokens - done).min(512);
                    for t in 0..take {
                        let abs_t = done + t;
                        for i in 0..row_elems {
                            let kf = (((abs_t * 31 + l * 17 + i * 7) % 113) as f32 - 56.0) * 0.025;
                            let vf = (((abs_t * 19 + l * 29 + i * 11) % 97) as f32 - 48.0) * 0.02;
                            k_buf[t * row_elems + i] = if use_bf16 {
                                f32_to_bf16_bits(kf)
                            } else {
                                f32_to_f16_bits(kf)
                            };
                            v_buf[t * row_elems + i] = if use_bf16 {
                                f32_to_bf16_bits(vf)
                            } else {
                                f32_to_f16_bits(vf)
                            };
                        }
                    }
                    let slice_len = take * row_elems;
                    if use_bf16 {
                        ram_slots[l]
                            .append_bf16_rows(&k_buf[..slice_len], &v_buf[..slice_len], take)
                            .unwrap();
                        nvme_slots[l]
                            .append_bf16_rows(&k_buf[..slice_len], &v_buf[..slice_len], take)
                            .unwrap();
                    } else {
                        ram_slots[l]
                            .append_f16_rows(&k_buf[..slice_len], &v_buf[..slice_len], take)
                            .unwrap();
                        nvme_slots[l]
                            .append_f16_rows(&k_buf[..slice_len], &v_buf[..slice_len], take)
                            .unwrap();
                    }
                    done += take;
                }

                // O(1) Host RAM bound check: NvmeCold uses drastically less Host RAM than HostRam!
                let ram_bytes = ram_slots[l].host_bytes_used();
                let nvme_bytes = nvme_slots[l].host_bytes_used();
                assert!(
                    nvme_bytes * 5 < ram_bytes,
                    "expected >=5x Host RAM reduction in NvmeCold (ram={ram_bytes}, nvme={nvme_bytes})"
                );
            }

            // Build per-layer queries and reference selections + materialized outputs.
            let queries: Vec<Vec<Vec<f32>>> = (0..n_layers)
                .map(|l| {
                    (0..n_kv)
                        .map(|h| {
                            (0..head_dim)
                                .map(|d| (((l * 13 + h * 7 + d * 5) % 29) as f32 - 14.0) * 0.1)
                                .collect()
                        })
                        .collect()
                })
                .collect();

            let mut ref_sel = vec![Vec::new(); n_layers];
            let mut ref_k = vec![vec![0u16; ram_cfg.working_set * row_elems]; n_layers];
            let mut ref_v = vec![vec![0u16; ram_cfg.working_set * row_elems]; n_layers];
            let mut ref_eff = vec![0usize; n_layers];
            for l in 0..n_layers {
                ram_slots[l].select_top_k_blocks(&queries[l], total_tokens, &mut ref_sel[l]);
                ref_eff[l] = if use_bf16 {
                    ram_slots[l].materialize_working_set_bf16(
                        &ref_sel[l],
                        total_tokens,
                        &mut ref_k[l],
                        &mut ref_v[l],
                    )
                } else {
                    ram_slots[l].materialize_working_set_f16(
                        &ref_sel[l],
                        total_tokens,
                        &mut ref_k[l],
                        &mut ref_v[l],
                    )
                };
            }

            // Verify 0-ULP bit-exact parity across L=0 (sync), L=1, and L=2 layer-ahead prefetch!
            for lookahead in [0usize, 1, 2] {
                let pf = BasinKvPrefetchCoordinator::new(lookahead, 2);
                // Prime initial L layers.
                for init_l in 0..lookahead.min(n_layers) {
                    let mut sel = Vec::new();
                    nvme_slots[init_l].select_top_k_blocks(
                        &queries[init_l],
                        total_tokens,
                        &mut sel,
                    );
                    pf.enqueue_layer_prefetch(
                        init_l,
                        nvme_slots[init_l].cold_backing().unwrap(),
                        &sel,
                    );
                }

                let mut out_k = vec![0u16; nvme_cfg.working_set * row_elems];
                let mut out_v = vec![0u16; nvme_cfg.working_set * row_elems];
                for l in 0..n_layers {
                    let mut sel = Vec::new();
                    nvme_slots[l].select_top_k_blocks(&queries[l], total_tokens, &mut sel);
                    assert_eq!(
                        sel, ref_sel[l],
                        "SphereIndex selection must be 0-ULP identical"
                    );

                    if let Some(target_l) = pf.prefetch_target_layer(l, n_layers) {
                        let mut p_sel = Vec::new();
                        nvme_slots[target_l].select_top_k_blocks(
                            &queries[target_l],
                            total_tokens,
                            &mut p_sel,
                        );
                        pf.enqueue_layer_prefetch(
                            target_l,
                            nvme_slots[target_l].cold_backing().unwrap(),
                            &p_sel,
                        );
                    }

                    let (pf_map, _) = pf.take_layer_prefetch(l, true);
                    let eff = if use_bf16 {
                        nvme_slots[l].materialize_working_set_bf16_with_prefetch(
                            &sel,
                            total_tokens,
                            Some(&pf_map),
                            &mut out_k,
                            &mut out_v,
                        )
                    } else {
                        nvme_slots[l].materialize_working_set_f16_with_prefetch(
                            &sel,
                            total_tokens,
                            Some(&pf_map),
                            &mut out_k,
                            &mut out_v,
                        )
                    };
                    assert_eq!(eff, ref_eff[l]);
                    assert_eq!(
                        out_k[..eff * row_elems],
                        ref_k[l][..eff * row_elems],
                        "0-ULP K mismatch (fmt={fmt:?}, bf16={use_bf16}, L={lookahead}, layer={l})"
                    );
                    assert_eq!(
                        out_v[..eff * row_elems],
                        ref_v[l][..eff * row_elems],
                        "0-ULP V mismatch (fmt={fmt:?}, bf16={use_bf16}, L={lookahead}, layer={l})"
                    );
                }

                if lookahead >= 1 {
                    let total_hits: u64 = nvme_slots
                        .iter()
                        .map(|s| s.cold_stats().unwrap().prefetch_hits)
                        .sum();
                    assert!(
                        total_hits > 0,
                        "expected >0 prefetch hits for L={lookahead}"
                    );
                }
            }

            // Planted-fault Gate 5 test: partial/mispredicted prefetch + non-blocking fallback -> STILL 0-ULP!
            let pf_partial = BasinKvPrefetchCoordinator::new(1, 2);
            let partial_blocks: Vec<usize> = ref_sel[0].iter().copied().take(5).collect();
            pf_partial.enqueue_layer_prefetch(
                0,
                nvme_slots[0].cold_backing().unwrap(),
                &partial_blocks,
            );
            let (pf_map, _) = pf_partial.take_layer_prefetch(0, true);
            let before_fallbacks = nvme_slots[0].cold_stats().unwrap().sync_fallbacks;
            let mut fb_k = vec![0u16; nvme_cfg.working_set * row_elems];
            let mut fb_v = vec![0u16; nvme_cfg.working_set * row_elems];
            let eff = if use_bf16 {
                nvme_slots[0].materialize_working_set_bf16_with_prefetch(
                    &ref_sel[0],
                    total_tokens,
                    Some(&pf_map),
                    &mut fb_k,
                    &mut fb_v,
                )
            } else {
                nvme_slots[0].materialize_working_set_f16_with_prefetch(
                    &ref_sel[0],
                    total_tokens,
                    Some(&pf_map),
                    &mut fb_k,
                    &mut fb_v,
                )
            };
            let after_fallbacks = nvme_slots[0].cold_stats().unwrap().sync_fallbacks;
            assert!(
                after_fallbacks > before_fallbacks,
                "expected synchronous fallback on unprefetched blocks"
            );
            assert_eq!(eff, ref_eff[0]);
            assert_eq!(fb_k[..eff * row_elems], ref_k[0][..eff * row_elems]);
            assert_eq!(fb_v[..eff * row_elems], ref_v[0][..eff * row_elems]);

            // Verify clean temp-file removal on Drop!
            let paths: Vec<PathBuf> = nvme_slots
                .iter()
                .map(|s| s.cold_backing().unwrap().path().to_path_buf())
                .collect();
            for p in &paths {
                assert!(p.exists(), "cold backing file should exist before drop");
            }
            drop(nvme_slots);
            for p in &paths {
                assert!(!p.exists(), "cold backing file must be unlinked on drop");
            }
        }
    }
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

/// Physical NVMe `O_DIRECT` + GPU H2D/Compute overlap benchmark for Issue `#1628`.
///
/// Evaluates Qwen3.8-Flash-Next 12-QSA-layer geometry (`D=256, n_kv=4, rope=64, W=1920, bs=32`)
/// at both `128K` (`131,072` tokens) and `256K` (`262,144` tokens) across 4 arms:
/// - Arm A: `HostRam` (legacy BasinKV baseline)
/// - Arm B: `NvmeCold L=0` (sync cold `O_DIRECT` NVMe reads, no prefetch)
/// - Arm C: `NvmeCold L=1` (1-layer-ahead async NVMe prefetch overlapped with QSA-stride compute + H2D)
/// - Arm D: `NvmeCold L=2` (2-layer-ahead async NVMe prefetch overlapped with QSA-stride compute + H2D)
///
/// Run on a Blackwell host with NVMe SSD:
/// `cargo test -p leansonic-core --release --test basin_kv_cold_tier_1628 bench_1628_basinkv_nvme_cold_tier_128k_256k_abba -- --ignored --nocapture`
#[test]
#[ignore]
fn bench_1628_basinkv_nvme_cold_tier_128k_256k_abba() {
    use leansonic_core::cuda_ffi::{check_cu, CudaContextHandle, DeviceBuf};

    let n_layers = 12usize; // Qwen3.8 12 QSA layers (48L total, 1 QSA every 4 layers)
    let n_kv = Q38_QSA_N_KV_SSOT;
    let head_dim = Q38_QSA_HD_SSOT;
    let rope_dim = Q38_QSA_ROPE_DIM_SSOT;
    let row_elems = n_kv * head_dim; // 512 u16 = 1024 B/tok (n_kv=2, head_dim=256)
    let row_bytes = row_elems * std::mem::size_of::<u16>();
    let n_trials: usize = std::env::var("BENCH_1628_TRIALS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(6);
    // Simulated QSA-to-QSA GPU compute stride (3 GDN + 4 MoE layers ≈ 2.2 ms on Blackwell).
    let layer_compute_us: u64 = std::env::var("BENCH_1628_STRIDE_US")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2200);
    let io_threads: usize = leansonic_core::basin_kv_nvme::resolve_cold_io_threads();
    let nvme_dir = leansonic_core::basin_kv_nvme::resolve_cold_nvme_dir(None);
    let gpu_id: i32 = std::env::var("LEANSONIC_GPU")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1);

    let ctx = CudaContextHandle::init(gpu_id).expect("init CUDA context for #1628 bench");
    let dev_name = ctx.device_name.clone();
    let (vram_free_0, vram_total) = ctx.mem_info().unwrap_or((0, 0));

    let mut base_cfg = BasinKvConfig::q38_default(true);
    base_cfg.host_format = HostKvFormat::Int8;
    // Allow 128K/256K HostRam baseline comparison inside a single process.
    base_cfg.host_budget_bytes = 12 * 1024 * 1024 * 1024;
    let w = base_cfg.working_set; // 1920
    let max_h2d_bytes = w * row_bytes;

    // Allocate exact O(1) GPU KV buffers for 12 QSA layers (shared identically across all 4 arms!).
    let gpu_k_bufs: Vec<DeviceBuf> = (0..n_layers)
        .map(|_| DeviceBuf::alloc_uninit(&ctx, max_h2d_bytes).expect("alloc gpu_k"))
        .collect();
    let gpu_v_bufs: Vec<DeviceBuf> = (0..n_layers)
        .map(|_| DeviceBuf::alloc_uninit(&ctx, max_h2d_bytes).expect("alloc gpu_v"))
        .collect();
    let (vram_free_1, _) = ctx.mem_info().unwrap_or((0, 0));
    let kv_vram_mib = (vram_free_0.saturating_sub(vram_free_1)) as f64 / (1024.0 * 1024.0);

    println!(
        "[#1628] GPU={} (total={:.2} GiB, O(1) 12-layer QSA KV VRAM={:.2} MiB) | NVMe_dir={} | io_threads={} | stride_us={} | N={}",
        dev_name,
        vram_total as f64 / (1024.0 * 1024.0 * 1024.0),
        kv_vram_mib,
        nvme_dir.display(),
        io_threads,
        layer_compute_us,
        n_trials
    );

    let ctx_lengths: Vec<usize> = match std::env::var("BENCH_1628_CTXS") {
        Ok(s) => s
            .split(',')
            .filter_map(|p| p.trim().parse::<usize>().ok())
            .collect(),
        Err(_) => vec![131_072, 262_144],
    };

    for &ctx_len in &ctx_lengths {
        println!(
            "\n=== Context Length: {} tokens ({} blocks/layer x {} QSA layers) ===",
            ctx_len,
            ctx_len / 32,
            n_layers
        );

        let mut ram_cfg = base_cfg;
        ram_cfg.tier = BasinKvTier::HostRam;
        let mut nvme_cfg = base_cfg;
        nvme_cfg.tier = BasinKvTier::NvmeCold;
        // 8 MiB/layer (~126 blocks: pins 4 sink blocks + 122 recent local blocks; forces cold NVMe reads on sparse blocks!)
        nvme_cfg.cold_ram_cache_mib = 8;

        let mut ram_slots: Vec<BasinKvHostSlot> = (0..n_layers)
            .map(|_| BasinKvHostSlot::new(ram_cfg, n_kv, head_dim, rope_dim))
            .collect();
        let mut nvme_slots: Vec<BasinKvHostSlot> = (0..n_layers)
            .map(|_| {
                BasinKvHostSlot::with_cold_dir(nvme_cfg, n_kv, head_dim, rope_dim, Some(&nvme_dir))
            })
            .collect();

        // Populate 12 layers identically in 4096-token chunks.
        let chunk = 4096usize;
        let mut k_chunk = vec![0u16; chunk * row_elems];
        let mut v_chunk = vec![0u16; chunk * row_elems];
        let t_pop = Instant::now();
        for l in 0..n_layers {
            // Generate deterministic per-layer variation.
            for t in 0..chunk {
                for i in 0..row_elems {
                    let kf = (((t * 23 + l * 41 + i * 13) % 127) as f32 - 63.0) * 0.02;
                    let vf = (((t * 17 + l * 37 + i * 7) % 113) as f32 - 56.0) * 0.02;
                    k_chunk[t * row_elems + i] = f32_to_f16_bits(kf);
                    v_chunk[t * row_elems + i] = f32_to_f16_bits(vf);
                }
            }
            let mut done = 0usize;
            while done < ctx_len {
                let take = (ctx_len - done).min(chunk);
                let elems = take * row_elems;
                ram_slots[l]
                    .append_f16_rows(&k_chunk[..elems], &v_chunk[..elems], take)
                    .expect("append ram");
                nvme_slots[l]
                    .append_f16_rows(&k_chunk[..elems], &v_chunk[..elems], take)
                    .expect("append nvme");
                done += take;
            }
        }
        let pop_s = t_pop.elapsed().as_secs_f64();
        let ram_total_mib: f64 = ram_slots
            .iter()
            .map(|s| s.host_bytes_used() as f64)
            .sum::<f64>()
            / (1024.0 * 1024.0);
        let nvme_ram_mib: f64 = nvme_slots
            .iter()
            .map(|s| s.host_bytes_used() as f64)
            .sum::<f64>()
            / (1024.0 * 1024.0);
        let nvme_disk_mib: f64 = nvme_slots
            .iter()
            .map(|s| s.cold_stats().unwrap().nvme_bytes_written as f64)
            .sum::<f64>()
            / (1024.0 * 1024.0);
        let direct_io = nvme_slots[0].cold_stats().unwrap().direct_io_active;
        println!(
            "Populated in {:.2}s | HostRAM_tier={:.2} MiB | NvmeCold_RAM={:.2} MiB ({:+.2}%) | NVMe_disk={:.2} MiB | O_DIRECT={}",
            pop_s,
            ram_total_mib,
            nvme_ram_mib,
            (nvme_ram_mib - ram_total_mib) / ram_total_mib * 100.0,
            nvme_disk_mib,
            direct_io
        );

        // Precompute realistic cold-region sparse block selections (44 blocks per layer, strictly outside
        // the 8 MiB hot RAM cache so EVERY sparse block MUST come from NVMe SSD!).
        let max_cold_blk = (ctx_len / 32).saturating_sub(256);
        let mut step_selections: Vec<Vec<Vec<usize>>> = Vec::new();
        for step in 0..n_trials {
            let mut layer_sels = Vec::with_capacity(n_layers);
            for l in 0..n_layers {
                let mut blocks = Vec::with_capacity(base_cfg.sparse_blocks());
                let stride = (max_cold_blk / (base_cfg.sparse_blocks() + 2)).max(1);
                for k in 0..base_cfg.sparse_blocks() {
                    let b = 8 + ((k * stride + step * 37 + l * 53) % (max_cold_blk - 16));
                    blocks.push(b);
                }
                blocks.sort_unstable();
                blocks.dedup();
                layer_sels.push(blocks);
            }
            step_selections.push(layer_sels);
        }

        let mut stage_k = vec![0u16; w * row_elems];
        let mut stage_v = vec![0u16; w * row_elems];

        // Compute exact 0-ULP reference SHA-256 per (step, layer) from HostRam arm.
        let mut ref_hashes: Vec<Vec<String>> = vec![vec![String::new(); n_layers]; n_trials];
        for step in 0..n_trials {
            for l in 0..n_layers {
                let eff = ram_slots[l].materialize_working_set_f16(
                    &step_selections[step][l],
                    ctx_len,
                    &mut stage_k,
                    &mut stage_v,
                );
                let mut bytes = Vec::with_capacity(eff * row_bytes * 2);
                for &u in &stage_k[..eff * row_elems] {
                    bytes.extend_from_slice(&u.to_le_bytes());
                }
                for &u in &stage_v[..eff * row_elems] {
                    bytes.extend_from_slice(&u.to_le_bytes());
                }
                ref_hashes[step][l] = sha256_hex(&bytes);
            }
        }

        // Helper: run one full 12-layer step (pure I/O+materialize+H2D OR overlapped with real GPU stride compute).
        let run_step = |arm: usize,
                        step: usize,
                        with_overlap: bool,
                        stage_k: &mut [u16],
                        stage_v: &mut [u16]|
         -> (f64, u64, u64) {
            let pf = if arm >= 2 {
                let l_depth = if arm == 2 { 1 } else { 2 };
                Some(BasinKvPrefetchCoordinator::new(l_depth, io_threads))
            } else {
                None
            };
            let before_hits: u64 = nvme_slots
                .iter()
                .map(|s| s.cold_stats().unwrap().prefetch_hits)
                .sum();
            let before_fb: u64 = nvme_slots
                .iter()
                .map(|s| s.cold_stats().unwrap().sync_fallbacks)
                .sum();

            let t0 = Instant::now();
            if let Some(ref p) = pf {
                for init_l in 0..p.lookahead().min(n_layers) {
                    p.enqueue_layer_prefetch(
                        init_l,
                        nvme_slots[init_l].cold_backing().unwrap(),
                        &step_selections[step][init_l],
                    );
                }
            }
            for l in 0..n_layers {
                if let Some(ref p) = pf {
                    if let Some(target_l) = p.prefetch_target_layer(l, n_layers) {
                        p.enqueue_layer_prefetch(
                            target_l,
                            nvme_slots[target_l].cold_backing().unwrap(),
                            &step_selections[step][target_l],
                        );
                    }
                }
                let eff = if arm == 0 {
                    ram_slots[l].materialize_working_set_f16(
                        &step_selections[step][l],
                        ctx_len,
                        stage_k,
                        stage_v,
                    )
                } else if let Some(ref p) = pf {
                    let (pf_map, wait_ns) = p.take_layer_prefetch(l, true);
                    nvme_slots[l]
                        .cold_backing()
                        .unwrap()
                        .record_prefetch_wait_ns(wait_ns);
                    nvme_slots[l].materialize_working_set_f16_with_prefetch(
                        &step_selections[step][l],
                        ctx_len,
                        Some(&pf_map),
                        stage_k,
                        stage_v,
                    )
                } else {
                    nvme_slots[l].materialize_working_set_f16(
                        &step_selections[step][l],
                        ctx_len,
                        stage_k,
                        stage_v,
                    )
                };

                // Verify exact 0-ULP SHA-256 on first trial of every arm!
                if step == 0 && !with_overlap {
                    let mut bytes = Vec::with_capacity(eff * row_bytes * 2);
                    for &u in &stage_k[..eff * row_elems] {
                        bytes.extend_from_slice(&u.to_le_bytes());
                    }
                    for &u in &stage_v[..eff * row_elems] {
                        bytes.extend_from_slice(&u.to_le_bytes());
                    }
                    assert_eq!(
                        sha256_hex(&bytes),
                        ref_hashes[step][l],
                        "0-ULP SHA-256 mismatch arm={arm} layer={l} ctx={ctx_len}"
                    );
                }

                // Async H2D into real RTX PRO 5000 GPU KV buffers!
                let bytes = eff * row_bytes;
                unsafe {
                    check_cu(
                        (ctx.api.cuMemcpyHtoDAsync_v2)(
                            gpu_k_bufs[l].ptr,
                            stage_k.as_ptr().cast(),
                            bytes,
                            ctx.compute_stream,
                        ),
                        "HtoD(1628_k)",
                    )
                    .unwrap();
                    check_cu(
                        (ctx.api.cuMemcpyHtoDAsync_v2)(
                            gpu_v_bufs[l].ptr,
                            stage_v.as_ptr().cast(),
                            bytes,
                            ctx.compute_stream,
                        ),
                        "HtoD(1628_v)",
                    )
                    .unwrap();
                }
                ctx.sync_compute().unwrap();

                // Inter-QSA GPU compute stride (3 GDN + 4 MoE layers), allowing NVMe workers to
                // overlap layer `l + L` reads concurrently with GPU execution!
                if with_overlap && layer_compute_us > 0 {
                    let spin_start = Instant::now();
                    let target = Duration::from_micros(layer_compute_us);
                    while spin_start.elapsed() < target {
                        std::hint::spin_loop();
                    }
                }
            }
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let after_hits: u64 = nvme_slots
                .iter()
                .map(|s| s.cold_stats().unwrap().prefetch_hits)
                .sum();
            let after_fb: u64 = nvme_slots
                .iter()
                .map(|s| s.cold_stats().unwrap().sync_fallbacks)
                .sum();
            (elapsed_ms, after_hits - before_hits, after_fb - before_fb)
        };

        for with_overlap in [false, true] {
            let mode_name = if with_overlap {
                format!("Overlapped (+{layer_compute_us}us/QSA-stride)")
            } else {
                "Pure Materialize+NVMe+H2D (no stride)".to_string()
            };
            let mut times: [Vec<f64>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
            let mut hits_sum = [0u64; 4];
            let mut fb_sum = [0u64; 4];

            // Interleaved A-B-C-D / D-C-B-A balanced schedule across N trials!
            for trial in 0..n_trials {
                let order: [usize; 4] = if trial % 2 == 0 {
                    [0, 1, 2, 3]
                } else {
                    [3, 2, 1, 0]
                };
                for arm in order {
                    let (ms, hits, fb) =
                        run_step(arm, trial, with_overlap, &mut stage_k, &mut stage_v);
                    times[arm].push(ms);
                    hits_sum[arm] += hits;
                    fb_sum[arm] += fb;
                }
            }

            let labels = [
                "Arm A HostRam (baseline)",
                "Arm B NvmeCold L=0 (sync)",
                "Arm C NvmeCold L=1 (prefetch)",
                "Arm D NvmeCold L=2 (prefetch)",
            ];
            let mean = |v: &[f64]| v.iter().sum::<f64>() / (v.len() as f64);
            let a_mean = mean(&times[0]);
            let b_mean = mean(&times[1]);
            println!("  -- {mode_name} --");
            for arm in 0..4 {
                let mut sorted = times[arm].clone();
                sorted.sort_by(|x, y| x.total_cmp(y));
                let m = mean(&times[arm]);
                let p50 = sorted[sorted.len() / 2];
                let p95 = sorted[((sorted.len() as f64 * 0.95) as usize).min(sorted.len() - 1)];
                let vs_ram = (m - a_mean) / a_mean * 100.0;
                let vs_l0 = (m - b_mean) / b_mean * 100.0;
                let hit_pct = if hits_sum[arm] + fb_sum[arm] > 0 {
                    100.0 * hits_sum[arm] as f64 / (hits_sum[arm] + fb_sum[arm]) as f64
                } else {
                    0.0
                };
                println!(
                    "    {:30} | mean={:7.2} ms | p50={:7.2} | p95={:7.2} | vs_RAM={:+6.2}% | vs_L0={:+6.2}% | pf_hits={:4} fb={:4} ({:5.1}%)",
                    labels[arm], m, p50, p95, vs_ram, vs_l0, hits_sum[arm], fb_sum[arm], hit_pct
                );
            }
        }
    }
}

#[test]
fn red_green_1683_host_ram_budget_accounts_for_new_sphere_index_blocks() {
    let row_elems = Q38_QSA_N_KV_SSOT * Q38_QSA_HD_SSOT;
    for use_bf16 in [false, true] {
        // 1. 999 tokens -> 1,038,960 B codes/scales + 31 * 2 * 140 = 8,680 B SphereIndex = 1,047,640 B <= 1 MiB.
        let mut c999 = BasinKvConfig::q38_default(true);
        c999.tier = BasinKvTier::HostRam;
        c999.host_budget_bytes = 1 << 20;
        let mut s999 = BasinKvHostSlot::new(
            c999,
            Q38_QSA_N_KV_SSOT,
            Q38_QSA_HD_SSOT,
            Q38_QSA_ROPE_DIM_SSOT,
        );
        let x999 = vec![0u16; 999 * row_elems];
        let r999 = if use_bf16 {
            s999.append_bf16_rows(&x999, &x999, 999)
        } else {
            s999.append_f16_rows(&x999, &x999, 999)
        };
        assert!(r999.is_ok(), "999 tokens must succeed (bf16={use_bf16})");
        assert_eq!(s999.host_bytes_used(), 1_047_640);
        assert!(s999.host_bytes_used() <= c999.host_budget_bytes);

        // 2. 1,000 tokens -> 1,048,680 B (+104 B over 1 MiB) -> MUST fail closed with 0 state mutation!
        for n_over in [1000usize, 1008usize] {
            let mut c = BasinKvConfig::q38_default(true);
            c.tier = BasinKvTier::HostRam;
            c.host_budget_bytes = 1 << 20;
            let mut s =
                BasinKvHostSlot::new(c, Q38_QSA_N_KV_SSOT, Q38_QSA_HD_SSOT, Q38_QSA_ROPE_DIM_SSOT);
            let x = vec![0u16; n_over * row_elems];
            let res = if use_bf16 {
                s.append_bf16_rows(&x, &x, n_over)
            } else {
                s.append_f16_rows(&x, &x, n_over)
            };
            assert!(
                res.is_err(),
                "n_over={n_over} must be rejected under 1 MiB HostRam budget (bf16={use_bf16})"
            );
            assert_eq!(s.total_tokens, 0);
            assert_eq!(s.host_bytes_used(), 0);
        }

        // 3. Incremental append crossing block boundary (999 accepted, +1 -> 1,000 rejected with 999 intact!).
        let x1 = vec![f32_to_f16_bits(0.75); row_elems];
        let mut ref_k = vec![0u16; c999.working_set * row_elems];
        let mut ref_v = vec![0u16; c999.working_set * row_elems];
        let ref_eff = if use_bf16 {
            s999.materialize_working_set_bf16(&[], s999.total_tokens, &mut ref_k, &mut ref_v)
        } else {
            s999.materialize_working_set_f16(&[], s999.total_tokens, &mut ref_k, &mut ref_v)
        };
        let r_plus1 = if use_bf16 {
            s999.append_bf16_rows(&x1, &x1, 1)
        } else {
            s999.append_f16_rows(&x1, &x1, 1)
        };
        assert!(
            r_plus1.is_err(),
            "999 + 1 must fail closed (bf16={use_bf16})"
        );
        assert_eq!(s999.total_tokens, 999);
        assert_eq!(s999.host_bytes_used(), 1_047_640);
        let mut after_k = vec![0u16; c999.working_set * row_elems];
        let mut after_v = vec![0u16; c999.working_set * row_elems];
        let after_eff = if use_bf16 {
            s999.materialize_working_set_bf16(&[], s999.total_tokens, &mut after_k, &mut after_v)
        } else {
            s999.materialize_working_set_f16(&[], s999.total_tokens, &mut after_k, &mut after_v)
        };
        assert_eq!(after_eff, ref_eff);
        assert_eq!(after_k[..ref_eff * row_elems], ref_k[..ref_eff * row_elems]);
        assert_eq!(after_v[..ref_eff * row_elems], ref_v[..ref_eff * row_elems]);
    }
}

#[test]
fn red_green_1684_nvme_cold_init_failure_never_silently_retains_ram_blocks() {
    let mut base_dir = std::env::temp_dir();
    base_dir.push(format!("leansonic_test_1684_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&base_dir);
    let regular_file = base_dir.join("not_a_directory.bin");
    std::fs::write(&regular_file, b"file-blocking-mkdir").unwrap();

    let row_elems = Q38_QSA_N_KV_SSOT * Q38_QSA_HD_SSOT;
    let zeros = vec![0u16; 1024 * row_elems];

    for use_bf16 in [false, true] {
        let mut c = BasinKvConfig::q38_default(true);
        c.tier = BasinKvTier::NvmeCold;
        c.cold_ram_cache_mib = 0;
        c.host_budget_bytes = 10 << 20;

        // Condition 1: Valid writable directory -> cold_backing is Some, append succeeds, only SphereIndex (8,960 B) in RAM.
        let mut s_ok = BasinKvHostSlot::try_with_cold_dir(
            c,
            Q38_QSA_N_KV_SSOT,
            Q38_QSA_HD_SSOT,
            Q38_QSA_ROPE_DIM_SSOT,
            Some(&base_dir),
        )
        .expect("valid NVMe directory must initialize");
        assert!(s_ok.cold_backing().is_some());
        assert!(s_ok.cold_init_error().is_none());
        let r_ok = if use_bf16 {
            s_ok.append_bf16_rows(&zeros, &zeros, 1024)
        } else {
            s_ok.append_f16_rows(&zeros, &zeros, 1024)
        };
        assert!(r_ok.is_ok());
        assert_eq!(s_ok.host_bytes_used(), 8_960);

        // Condition 2a: Fallible constructor `try_with_cold_dir` fails immediately with reason on regular file path.
        let try_err = BasinKvHostSlot::try_with_cold_dir(
            c,
            Q38_QSA_N_KV_SSOT,
            Q38_QSA_HD_SSOT,
            Q38_QSA_ROPE_DIM_SSOT,
            Some(&regular_file),
        );
        assert!(
            try_err.is_err(),
            "try_with_cold_dir must surface NVMe init error"
        );

        // Condition 2b: `with_cold_dir` also refuses append fail-closed with 0 bytes retained in RAM!
        let mut s_bad = BasinKvHostSlot::with_cold_dir(
            c,
            Q38_QSA_N_KV_SSOT,
            Q38_QSA_HD_SSOT,
            Q38_QSA_ROPE_DIM_SSOT,
            Some(&regular_file),
        );
        assert!(s_bad.cold_backing().is_none());
        assert!(s_bad.cold_init_error().is_some());
        let r_bad = if use_bf16 {
            s_bad.append_bf16_rows(&zeros, &zeros, 1024)
        } else {
            s_bad.append_f16_rows(&zeros, &zeros, 1024)
        };
        assert!(
            r_bad.is_err(),
            "append must fail closed when NvmeCold backing failed to initialize (bf16={use_bf16})"
        );
        assert_eq!(s_bad.total_tokens, 0);
        assert_eq!(s_bad.host_bytes_used(), 0);
    }

    let _ = std::fs::remove_dir_all(&base_dir);
}
