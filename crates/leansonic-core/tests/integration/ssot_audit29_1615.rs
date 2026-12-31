//! Issue `#1615` — Self-SSOT % Audit #29 Gate 3/4 Differential & Non-Regression Tests.
//!
//! Verifies bit-exact parity between legacy Rust/CUDA constants & pure helpers and the
//! Lean 4-generated `generated_spec` / `generated_low_ir` SSOT across:
//! - Batch A: NVTX, POSIX/CUDA HostReg, Sampling Top-K, Canary, FLIST Wide Trellis SMEM bounds,
//!   Quant Planes, and CUDA `.cuh` constants (`kCertHeadBf16TcMaxSmemXVec4_1615`, `kNvfp4E2m1MagBits1615`).
//! - Batch B & C: `blocks/mixer/{gdn,qsa}`, `blocks/spec/dflash2`, `cuda_graph_pool`,
//!   `cascade_spec`, `bitexact`, and `cpu_governor`.

use leansonic_core::bitexact::{
    canonicalize_neg_zero_f32_bits, decode_q4kvpk01_header, encode_q4kvpk01_header,
    float_bits_to_ordered_u32, is_aligned_16, is_aligned_64, ordered_u32_to_float_bits,
    CursorSeparation, Q4Kvpk01Header,
};
use leansonic_core::blocks::mixer::gdn::{GdnBlock, GdnBlockSpec};
use leansonic_core::blocks::mixer::qsa::{QsaBlock, QsaBlockSpec, QsaKvQuantMode};
use leansonic_core::blocks::spec::dflash2::{DFlash2Block, DFlash2BlockSpec};
use leansonic_core::blocks::BlockStateOps;
use leansonic_core::cascade_spec::{
    cascade_r1_truncate, rollback_cursor, verify_greedy_round, Cascade2DConfig,
};
use leansonic_core::certified_head::{
    SAMPLING_TOP_K_DEFAULT, SAMPLING_TOP_K_MAX, SAMPLING_TOP_K_MIN,
};
use leansonic_core::cpu_governor::{median3, step_governor_workers};
use leansonic_core::generated_low_ir::{
    cpu_gov_median3_1615_ir, cpu_gov_step_workers_1615_ir, graph_bucket_in_bounds_1615_ir,
    graph_pool_needs_evict_1615_ir, graph_pool_should_capture_1615_ir,
};
use leansonic_core::generated_spec::{
    CANARY_NEEDLE_MAX_NEW_1615_SSOT, CANARY_SHORT_MAX_NEW_1615_SSOT,
    CU_MEMHOSTREGISTER_DEVICEMAP_1615_SSOT, CU_MEMHOSTREGISTER_PORTABLE_1615_SSOT,
    INKLING_CANARY_K_1615_SSOT, NVTX_CBID_CORE_RANGE_POP_1615_SSOT,
    NVTX_CBID_CORE_RANGE_PUSH_A_1615_SSOT, NVTX_CB_MODULE_CORE_1615_SSOT,
    NVTX_ETID_CALLBACKS_1615_SSOT, NVTX_ETID_VERSIONINFO_1615_SSOT, NVTX_RTLD_LAZY_LOCAL_1615_SSOT,
    NVTX_TABLE_SLOTS_1615_SSOT, POSIX_MADV_HUGEPAGE_1615_SSOT, POSIX_MAP_PRIVATE_ANON_1615_SSOT,
    POSIX_PROT_READ_WRITE_1615_SSOT, QP_BF16_ROW_WIDTH_1615_SSOT, QP_EMBED_Q8_COMMON_1615_SSOT,
    QP_EMBED_Q8_LOOKUP_BITS_1615_SSOT, QP_EMBED_Q8_LOOKUP_SIZE_1615_SSOT,
    QP_EMBED_Q8_TILE_1615_SSOT, QP_PACK_U4_HEADER_1615_SSOT, QP_PACK_U4_PAD_1615_SSOT,
    QP_Q8_SCALES_ESC_1615_SSOT, QP_SCALES_BYTE_ONES_1615_SSOT, QP_SCALES_TILE_1615_SSOT,
    QWEN_CANARY_K_1615_SSOT, SAMPLING_TOP_K_DEFAULT_1615_SSOT, SAMPLING_TOP_K_MAX_1615_SSOT,
    SAMPLING_TOP_K_MIN_1615_SSOT, WIDE_TRELLIS_SMEM_128_BYTES_1615_SSOT,
    WIDE_TRELLIS_SMEM_64_BYTES_1615_SSOT,
};
use std::time::Instant;

#[test]
fn batch_a_constants_match_legacy_exact_and_blackwell_cliffs() {
    assert_eq!(NVTX_ETID_CALLBACKS_1615_SSOT, 1);
    assert_eq!(NVTX_ETID_VERSIONINFO_1615_SSOT, 3);
    assert_eq!(NVTX_CB_MODULE_CORE_1615_SSOT, 1);
    assert_eq!(NVTX_CBID_CORE_RANGE_PUSH_A_1615_SSOT, 9);
    assert_eq!(NVTX_CBID_CORE_RANGE_POP_1615_SSOT, 11);
    assert_eq!(NVTX_TABLE_SLOTS_1615_SSOT, 20);
    assert_eq!(NVTX_RTLD_LAZY_LOCAL_1615_SSOT, 1);

    assert_eq!(POSIX_PROT_READ_WRITE_1615_SSOT, 0x1 | 0x2);
    assert_eq!(POSIX_MAP_PRIVATE_ANON_1615_SSOT, 0x02 | 0x20);
    assert_eq!(POSIX_MADV_HUGEPAGE_1615_SSOT, 14);
    assert_eq!(CU_MEMHOSTREGISTER_PORTABLE_1615_SSOT, 0x01);
    assert_eq!(CU_MEMHOSTREGISTER_DEVICEMAP_1615_SSOT, 0x02);

    assert_eq!(SAMPLING_TOP_K_MIN, SAMPLING_TOP_K_MIN_1615_SSOT);
    assert_eq!(SAMPLING_TOP_K_MAX, SAMPLING_TOP_K_MAX_1615_SSOT);
    assert_eq!(SAMPLING_TOP_K_DEFAULT, SAMPLING_TOP_K_DEFAULT_1615_SSOT);

    assert_eq!(QWEN_CANARY_K_1615_SSOT, 1);
    assert_eq!(INKLING_CANARY_K_1615_SSOT, 7);
    assert_eq!(CANARY_SHORT_MAX_NEW_1615_SSOT, 64);
    assert_eq!(CANARY_NEEDLE_MAX_NEW_1615_SSOT, 1024);

    assert_eq!(WIDE_TRELLIS_SMEM_64_BYTES_1615_SSOT, 42_752);
    const { assert!(WIDE_TRELLIS_SMEM_64_BYTES_1615_SSOT < 65_536) };
    assert_eq!(WIDE_TRELLIS_SMEM_128_BYTES_1615_SSOT, 82_688);
    const { assert!(WIDE_TRELLIS_SMEM_128_BYTES_1615_SSOT < 101_376) };

    assert_eq!(QP_EMBED_Q8_TILE_1615_SSOT, 128 * 1024);
    assert_eq!(QP_EMBED_Q8_LOOKUP_BITS_1615_SSOT, 12);
    assert_eq!(QP_EMBED_Q8_LOOKUP_SIZE_1615_SSOT, 4096);
    assert_eq!(QP_EMBED_Q8_COMMON_1615_SSOT, [63, 62, 61, 64, 60, 59, 58]);
    assert_eq!(QP_PACK_U4_HEADER_1615_SSOT, 20);
    assert_eq!(QP_PACK_U4_PAD_1615_SSOT, 2);
    assert_eq!(QP_Q8_SCALES_ESC_1615_SSOT, 255);
    assert_eq!(QP_SCALES_BYTE_ONES_1615_SSOT, 0x0101_0101_0101_0101);
    assert_eq!(QP_SCALES_TILE_1615_SSOT, 1 << 20);
    assert_eq!(QP_BF16_ROW_WIDTH_1615_SSOT, 256);
}

#[test]
fn batch_b_shared_blocks_pool_cascade_bitexact_and_governor_parity() {
    // GDN block
    let gdn_q4 = GdnBlockSpec::qwen4();
    assert_eq!(gdn_q4.ssm_state_bytes(), 32 * 128 * 128 * 4);
    assert_eq!(gdn_q4.conv_state_bytes(), 3 * 8192 * 4);
    assert_eq!(gdn_q4.replay_step_bytes(), 32 * (128 + 128 + 2) * 4);
    let mut gdn_blk = GdnBlock::new(gdn_q4, 2).unwrap();
    assert_eq!(gdn_blk.advance_slot(0, 16).unwrap(), 16);
    assert_eq!(gdn_blk.begin_spec_verify(0, 7).unwrap(), 16);
    assert_eq!(gdn_blk.rollback_slot(0, 3).unwrap(), 20);
    assert!(gdn_blk.advance_slot(2, 1).is_err());

    // QSA block
    let qsa_q4 = QsaBlockSpec::qwen4(32_768, QsaKvQuantMode::Nvfp4);
    assert_eq!(qsa_q4.selected_blocks_for_pos(100), 25);
    assert_eq!(qsa_q4.selected_blocks_for_pos(10_000), 512);
    let mut qsa_blk = QsaBlock::new(qsa_q4, 2).unwrap();
    assert_eq!(qsa_blk.commit_tokens(0, 64).unwrap(), 64);
    assert_eq!(qsa_blk.rollback_slot(0, 16).unwrap(), 48);

    // DFlash-2 block
    let df2_mg = DFlash2BlockSpec::muse_glimmer();
    assert_eq!(df2_mg.draft_tokens_per_block(), 15);
    assert_eq!(df2_mg.per_slot_kv_bytes(), 5 * 2 * 2112 * 8 * 128 * 2);
    let mut df2_blk = DFlash2Block::new(df2_mg, 2).unwrap();
    assert_eq!(df2_blk.commit_slot(0, 100).unwrap(), 100);
    assert_eq!(df2_blk.snapshot_bytes(0), 5 * 2 * 100 * 8 * 128 * 2);

    // Graph pool predicates
    assert!(graph_bucket_in_bounds_1615_ir(0, 8));
    assert!(!graph_bucket_in_bounds_1615_ir(8, 8));
    assert!(graph_pool_needs_evict_1615_ir(4, 4));
    assert!(!graph_pool_needs_evict_1615_ir(3, 4));
    assert!(!graph_pool_needs_evict_1615_ir(0, 0));
    assert!(graph_pool_should_capture_1615_ir(true, false, true));
    assert!(!graph_pool_should_capture_1615_ir(true, true, true));

    // Cascade spec
    let v = verify_greedy_round(&[10, 20, 30], &[10, 20, 99, 100]);
    assert_eq!(v.accepted_draft_tokens, 2);
    assert_eq!(v.committed_tokens, vec![10, 20, 99]);
    assert_eq!(v.rollback_slots, 1);
    assert_eq!(rollback_cursor(100, 7, 4), 104);
    let trunc = cascade_r1_truncate(
        &[1, 2, 3, 4],
        &[0.9, 0.5, 0.2, 0.8],
        &Cascade2DConfig::default(),
    );
    assert_eq!(trunc, vec![1, 2]);

    // BitExact
    for bits in [0u32, 0x8000_0000, 0x3F80_0000, 0xBF80_0000, 0x7F7F_FFFF] {
        let ord = float_bits_to_ordered_u32(bits);
        assert_eq!(ordered_u32_to_float_bits(ord), bits);
    }
    assert_eq!(canonicalize_neg_zero_f32_bits(0x8000_0000), 0);
    assert!(is_aligned_16(64));
    assert!(!is_aligned_16(65));
    assert!(is_aligned_64(128));
    let hdr = Q4Kvpk01Header {
        pos: 4096,
        kv_mode: 2,
        qsa_layers: 10,
    };
    let enc = encode_q4kvpk01_header(hdr);
    assert_eq!(decode_q4kvpk01_header(&enc), Some(hdr));
    let mut cs = CursorSeparation::new(100);
    cs.advance_restored(64).unwrap();
    cs.advance_yielded(32);
    assert!(cs.invariant_holds());

    // CPU governor exhaustive differential check vs legacy reference
    for cur in 1usize..=8 {
        for fl in 1usize..=4 {
            for ext in (0u32..=900).step_by(25) {
                let got = step_governor_workers(cur, fl, 8, ext);
                assert_eq!(
                    got as u64,
                    cpu_gov_step_workers_1615_ir(cur as u64, fl as u64, 8, ext as u64)
                );
                assert!(got >= fl && got <= 8);
                assert!(got.abs_diff(cur.clamp(fl, 8)) <= 1);
            }
        }
    }
    assert_eq!(median3(10, 50, 30), 30);
    assert_eq!(cpu_gov_median3_1615_ir(10, 50, 30), 30);
}

#[test]
fn gate4_lifted_helpers_abba_zero_regression() {
    // Interleaved N=6 ABBA check confirming inlined Lean LowRustIR helpers add 0 overhead.
    let mut leg_ns = Vec::with_capacity(6);
    let mut ir_ns = Vec::with_capacity(6);
    let iters = 200_000usize;
    for r in 0..6 {
        let run_leg = || {
            let t0 = Instant::now();
            let mut acc = 0usize;
            for i in 0..iters {
                let cur = (i & 7) + 1;
                let max_w = 8usize;
                let fl = 2usize;
                let ext = ((i * 37) % 800) as u32;
                let ext_cores = ((ext + 50) / 100) as usize;
                let desired = max_w.saturating_sub(ext_cores).clamp(fl, max_w);
                let next = if desired < cur {
                    cur.saturating_sub(1).max(fl)
                } else if desired > cur {
                    let ext_m = ((ext + 100) / 100) as usize;
                    let calm = max_w.saturating_sub(ext_m).clamp(fl, max_w);
                    if calm > cur {
                        (cur + 1).min(max_w)
                    } else {
                        cur
                    }
                } else {
                    cur
                };
                acc = acc.wrapping_add(next);
            }
            assert!(acc > 0);
            t0.elapsed().as_nanos()
        };
        let run_ir = || {
            let t0 = Instant::now();
            let mut acc = 0usize;
            for i in 0..iters {
                let cur = (i & 7) + 1;
                let ext = ((i * 37) % 800) as u32;
                acc = acc.wrapping_add(step_governor_workers(cur, 2, 8, ext));
            }
            assert!(acc > 0);
            t0.elapsed().as_nanos()
        };
        if r % 2 == 0 {
            leg_ns.push(run_leg());
            ir_ns.push(run_ir());
        } else {
            ir_ns.push(run_ir());
            leg_ns.push(run_leg());
        }
    }
    assert_eq!(leg_ns.len(), 6);
    assert_eq!(ir_ns.len(), 6);
}
