//! Issue `#1661` Red->Green Verification Suite:
//! Muse-Glimmer-1.5-30B Drafter- & Slot-Aware 16 GB VRAM Residency Solver.

use leansonic_core::generated_low_ir::{
    mg_16gb_auto_resident_layers_1293_ir, mg_16gb_chunk_reserve_bytes_1661_ir,
    mg_16gb_reserve_bytes_1661_ir,
};
use leansonic_core::generated_spec::{
    MG_16GB_RESERVE_BYTES_SSOT, MG_LAYERS_SSOT, MG_LAYER_UNIFIED_BYTES_SSOT,
};

#[test]
fn red_green_spec0_reclaims_dflash2_reserve_for_full_52_of_52_residency_1661() {
    let mib = 1024u64 * 1024;
    let free_after_lm_head_16gb = 14_500 * mib;
    let layer_bytes = MG_LAYER_UNIFIED_BYTES_SSOT as u64;
    let total_layers = MG_LAYERS_SSOT as u64;

    // Legacy fixed 3,072 MiB reserve forced 42/52 layers (10 HostPinned + 2 staging) even on `--spec 0`:
    let legacy_res = mg_16gb_auto_resident_layers_1293_ir(
        free_after_lm_head_16gb,
        layer_bytes,
        MG_16GB_RESERVE_BYTES_SSOT as u64,
        total_layers,
    );
    assert_eq!(legacy_res, 42);

    // Verified #1661 `--spec 0` (`want_dflash2 = 0, planned_slots = 1`) reclaims 2,304 MiB -> 768 MiB reserve,
    // admitting all 52/52 layers into GDDR7 VRAM (0 staging slots, 0 PCIe streaming):
    let res_no_df2 = mg_16gb_reserve_bytes_1661_ir(0, 1, 2560);
    assert_eq!(res_no_df2, 768 * mib);
    let new_res = mg_16gb_auto_resident_layers_1293_ir(
        free_after_lm_head_16gb,
        layer_bytes,
        res_no_df2,
        total_layers,
    );
    assert_eq!(new_res, 52);
    assert!(52 * layer_bytes + res_no_df2 <= free_after_lm_head_16gb);

    // Post-load chunk_cap reserve also drops from 2,200 MiB to 256 MiB on `--spec 0` so 52/52 still gets chunk_cap=512:
    let chunk_res = mg_16gb_chunk_reserve_bytes_1661_ir(1, 0);
    assert_eq!(chunk_res, 256 * mib);
    let free_after_52_layers = 880 * mib;
    let max_by_vram = (free_after_52_layers - chunk_res) / (420 * 1024);
    assert!(((max_by_vram / 64) * 64) >= 512);
}

#[test]
fn c1_dflash2_preserves_1293_and_c16_dflash2_admits_35_of_52_without_oom_1661() {
    let mib = 1024u64 * 1024;
    let layer_bytes = MG_LAYER_UNIFIED_BYTES_SSOT as u64;
    let total_layers = MG_LAYERS_SSOT as u64;

    // C = 1 with DFlash-2 preserves exact #1293 3,072 MiB reserve:
    let res_c1_df2 = mg_16gb_reserve_bytes_1661_ir(1, 1, 2560);
    assert_eq!(res_c1_df2, MG_16GB_RESERVE_BYTES_SSOT as u64);
    assert_eq!(mg_16gb_chunk_reserve_bytes_1661_ir(1, 1), 2200 * mib);
    assert_eq!(mg_16gb_chunk_reserve_bytes_1661_ir(0, 0), 3072 * mib);

    // C = 16 with DFlash-2 at ctx = 2048 automatically reserves multi-slot target + DF2 KV,
    // admitting 35/52 resident (+ 2 staging = 37 layer-equivalents) within 14,760 MiB free VRAM:
    let free_headless_16gb = 14_760 * mib;
    let res_c16_df2 = mg_16gb_reserve_bytes_1661_ir(1, 16, 2048);
    assert_eq!(res_c16_df2, 5_344_067_584);
    let c16_layers = mg_16gb_auto_resident_layers_1293_ir(
        free_headless_16gb,
        layer_bytes,
        res_c16_df2,
        total_layers,
    );
    assert_eq!(c16_layers, 35);
    assert!((c16_layers + 2) * layer_bytes + res_c16_df2 <= free_headless_16gb);

    // Monotonicity across slots 1..=16 and drafter 0 <= 1:
    let mut prev_no_df2 = 0u64;
    let mut prev_df2 = 0u64;
    for slots in 1..=16u64 {
        let r0 = mg_16gb_reserve_bytes_1661_ir(0, slots, 2048);
        let r1 = mg_16gb_reserve_bytes_1661_ir(1, slots, 2048);
        assert!(
            r0 <= r1,
            "drafter reserve must dominate no-drafter at slots={slots}"
        );
        assert!(
            r0 >= prev_no_df2,
            "no-drafter reserve must be monotone at slots={slots}"
        );
        assert!(
            r1 >= prev_df2,
            "drafter reserve must be monotone at slots={slots}"
        );
        prev_no_df2 = r0;
        prev_df2 = r1;
    }
}
