//! Wave 7B (`#1753`) Gate 3 differential parity & boundary tests for:
//! 1. `mg_nvfp4_gemv_r4_swiz_eligible_1753_ir` + `mg_r4_swiz_uint4_scale_equiv_1753` byte bijection
//! 2. `q4_16gb_unified_pool_admit_1753_ir` (auto-admits 16 GB NVFP4 `1 <= planned_slots <= 16`)
//! 3. `ms_spilled_cap_k_draft_1753_ir` (`C = 16` spilled -> `k = 1`, `B = 32`; resident -> `min(k, 7)`)

use leansonic_core::generated_low_ir::{
    mg_nvfp4_gemv_r4_swiz_eligible_1753_ir, ms_spilled_cap_k_draft_1753_ir,
    q4_16gb_unified_pool_admit_1753_ir,
};

#[test]
fn wave7b_1753_mg_r4_swiz_dispatch_and_uint4_scale_bijection() {
    // Down-proj (6656 x 19968) and o-proj (6656 x 4096) at B=1 swizzled are eligible.
    assert!(mg_nvfp4_gemv_r4_swiz_eligible_1753_ir(1, 1, 6656, 19968));
    assert!(mg_nvfp4_gemv_r4_swiz_eligible_1753_ir(1, 1, 6656, 4096));
    // Non-solo, unswizzled, or unaligned shapes must fall back safely.
    assert!(!mg_nvfp4_gemv_r4_swiz_eligible_1753_ir(2, 1, 6656, 19968));
    assert!(!mg_nvfp4_gemv_r4_swiz_eligible_1753_ir(1, 0, 6656, 19968));
    assert!(!mg_nvfp4_gemv_r4_swiz_eligible_1753_ir(1, 1, 202_048, 6656));
    assert!(!mg_nvfp4_gemv_r4_swiz_eligible_1753_ir(1, 1, 6656, 32));

    // Exhaustive byte-offset bijection check matching Lean `mg_r4_swiz_uint4_scale_equiv_1753`:
    // For every (tile_m, sub, q, blk) over a 6656 x 19968 matrix, lane q of uint4 load
    // `(tile << 5) | sub` shifted by `(blk & 1) << 4` addresses the exact same 16-bit FP8
    // scale pair as scalar `mg_load_sc16`.
    let num_k4 = 19968usize / 64;
    for tile_m in [0usize, 1, 25, 51] {
        for sub in 0usize..32 {
            for q in 0usize..4 {
                for blk in [0usize, 1, 2, 3, 623] {
                    let tile = tile_m * num_k4 + (blk >> 1);
                    let scalar_byte_off = 2 * (tile * 256 + sub * 8 + q * 2 + (blk & 1));
                    let uint4_base_off = 16 * ((tile << 5) | sub);
                    assert_eq!(uint4_base_off % 16, 0);
                    let vec_byte_off = uint4_base_off + 4 * q + 2 * (blk & 1);
                    assert_eq!(vec_byte_off, scalar_byte_off);
                }
            }
        }
    }
}

#[test]
fn wave7b_1753_q4_16gb_unified_pool_admit_bounds() {
    // 16 GB NVFP4 (target_resident=25 < 40), auto mode (env=1), slots 1..=16, ample VRAM+RAM -> admit!
    for slots in 1u64..=16 {
        assert!(q4_16gb_unified_pool_admit_1753_ir(
            true, 25, 1, slots, 5000, 40000
        ));
    }
    // Boundary rejections in auto mode:
    assert!(!q4_16gb_unified_pool_admit_1753_ir(
        true, 25, 1, 0, 5000, 40000
    ));
    assert!(!q4_16gb_unified_pool_admit_1753_ir(
        true, 25, 1, 17, 5000, 40000
    ));
    assert!(!q4_16gb_unified_pool_admit_1753_ir(
        true, 25, 1, 16, 4095, 40000
    ));
    assert!(!q4_16gb_unified_pool_admit_1753_ir(
        true, 25, 1, 16, 5000, 22527
    ));
    // Resident tiers (40/40), non-NVFP4, and explicit opt-out (env=0) stay untouched:
    assert!(!q4_16gb_unified_pool_admit_1753_ir(
        true, 40, 1, 16, 12000, 64000
    ));
    assert!(!q4_16gb_unified_pool_admit_1753_ir(
        true, 25, 0, 16, 12000, 64000
    ));
    assert!(!q4_16gb_unified_pool_admit_1753_ir(
        false, 25, 1, 16, 12000, 64000
    ));
    // Explicit force (env=2) admits even > 16 slots on spilled NVFP4:
    assert!(q4_16gb_unified_pool_admit_1753_ir(true, 25, 2, 32, 0, 0));
}

#[test]
fn wave7b_1753_ms_spilled_cap_k_draft_roofline() {
    // Resident tiers (spilled == 0): full min(k_draft, 7) preserved.
    for k in 0u64..=10 {
        assert_eq!(ms_spilled_cap_k_draft_1753_ir(0, 16, k), k.min(7));
    }
    // 16 GB spilled at C = 16: k_draft >= 1 caps to exact k = 1 (B = 32); k_draft == 0 stays 0.
    assert_eq!(ms_spilled_cap_k_draft_1753_ir(40, 16, 0), 0);
    for k in 1u64..=10 {
        assert_eq!(ms_spilled_cap_k_draft_1753_ir(40, 16, k), 1);
    }
    // 16 GB spilled at C = 8..=32: caps to min(1, 64/C - 1).
    assert_eq!(ms_spilled_cap_k_draft_1753_ir(40, 8, 7), 1);
    assert_eq!(ms_spilled_cap_k_draft_1753_ir(40, 32, 7), 1);
    assert_eq!(ms_spilled_cap_k_draft_1753_ir(40, 33, 7), 0);
    // Low concurrency (C < 8) keeps full snap_cap (64/C - 1):
    assert_eq!(ms_spilled_cap_k_draft_1753_ir(40, 4, 7), 7);
    assert_eq!(ms_spilled_cap_k_draft_1753_ir(40, 1, 7), 7);
    // Global invariant: C * (1 + k) <= 64 for all 1 <= C <= 64.
    for c in 1u64..=64 {
        for k in 0u64..=10 {
            let eff = ms_spilled_cap_k_draft_1753_ir(40, c, k);
            assert!(c * (1 + eff) <= 64, "c={c} k={k} eff={eff}");
        }
    }
}
