//! Issue `#1650`: Self-SSOT % Audit #31 Differential & Red->Green Verification Tests.

use leansonic_core::generated_low_ir::{
    gdn_qsa_dense_q8_enabled_1650_ir, gdn_qsa_weight_loop_continue_1650_ir,
    gdn_qsa_weight_plane_has_bytes_1650_ir, gdp_dsa_kv_compress_enabled_1650_ir,
    gdp_dsa_kv_elem_bytes_1650_ir, gdp_dsa_kv_pos_clamped_1650_ir, gdp_dsa_mtp_active_pos_1650_ir,
    swa_slot0_snap_eligible_1650_ir, swa_splitkv_clamp_splits_1650_ir,
    swa_splitkv_has_second_half_1650_ir,
};
use leansonic_core::generated_spec::{
    HIVE_CONTRACT_REV_1498_1650_SSOT, HIVE_LEDGER_FILE_1650_SSOT, HIVE_LEDGER_SHA_FILE_1650_SSOT,
    HIVE_STOP_SENTINEL_FILE_1650_SSOT, NC_DIM_SSOT, NC_HIDDEN_DIM_1650_SSOT, NC_NUM_RESIDUALS_SSOT,
    POSIX_RTLD_NOW_1650_SSOT, Q38_BASIN_SLOTS_CAP_1650_SSOT, Q38_EXPERT_WEIGHT_HDR_END_1650_SSOT,
    Q38_LOOP_CORE_LEN_SSOT, Q38_MIXED_EXPERT_BYTES_1650_SSOT, Q38_MIXED_TABLE_BYTES_1650_SSOT,
    Q38_SW_Z24_PROJ_BYTES_SSOT, REASONING_HISTORY_ROOT_SIG_1650_SSOT,
    SHA256_MAX_TAIL_BYTES_1650_SSOT,
};

#[test]
fn batch_a_ssot_constants_exact_identities_1650() {
    assert_eq!(
        Q38_MIXED_EXPERT_BYTES_1650_SSOT * 512,
        Q38_SW_Z24_PROJ_BYTES_SSOT
    );
    assert_eq!(Q38_MIXED_TABLE_BYTES_1650_SSOT, 512 * 8);
    assert_eq!(Q38_BASIN_SLOTS_CAP_1650_SSOT, 48 + Q38_LOOP_CORE_LEN_SSOT);
    assert_eq!(Q38_EXPERT_WEIGHT_HDR_END_1650_SSOT, 16 + 4 * (512 + 1));
    assert_eq!(NC_HIDDEN_DIM_1650_SSOT, NC_DIM_SSOT * NC_NUM_RESIDUALS_SSOT);
    assert_eq!(POSIX_RTLD_NOW_1650_SSOT, 2);
    assert_eq!(SHA256_MAX_TAIL_BYTES_1650_SSOT, 128);
    assert_eq!(
        leansonic_core::sha256::SHA256_MAX_TAIL_BYTES,
        SHA256_MAX_TAIL_BYTES_1650_SSOT
    );
    assert_eq!(
        leansonic_core::serving::REASONING_HISTORY_ROOT_SIG,
        REASONING_HISTORY_ROOT_SIG_1650_SSOT
    );
    assert_eq!(HIVE_LEDGER_FILE_1650_SSOT, "ledger.json");
    assert_eq!(HIVE_LEDGER_SHA_FILE_1650_SSOT, "ledger.json.sha256");
    assert_eq!(HIVE_STOP_SENTINEL_FILE_1650_SSOT, "STOP");
    assert_eq!(HIVE_CONTRACT_REV_1498_1650_SSOT, "leansonic-hive-v1-1498");
}

#[test]
fn batch_b_shared_blocks_low_ir_guards_and_boundaries_1650() {
    // SWA Split-KV & snapshot guards
    assert!(!swa_splitkv_has_second_half_1650_ir(4));
    assert!(!swa_splitkv_has_second_half_1650_ir(8));
    assert!(swa_splitkv_has_second_half_1650_ir(16));
    assert_eq!(swa_splitkv_clamp_splits_1650_ir(0, 8), 1);
    assert_eq!(swa_splitkv_clamp_splits_1650_ir(5, 8), 5);
    assert_eq!(swa_splitkv_clamp_splits_1650_ir(32, 8), 8);
    assert!(!swa_slot0_snap_eligible_1650_ir(true, 4096));
    assert!(!swa_slot0_snap_eligible_1650_ir(false, 0));
    assert!(swa_slot0_snap_eligible_1650_ir(false, 4096));

    // GDN-QSA weight guards
    assert!(gdn_qsa_dense_q8_enabled_1650_ir(true));
    assert!(!gdn_qsa_dense_q8_enabled_1650_ir(false));
    assert!(gdn_qsa_weight_loop_continue_1650_ir(0, 64));
    assert!(!gdn_qsa_weight_loop_continue_1650_ir(64, 64));
    assert!(!gdn_qsa_weight_plane_has_bytes_1650_ir(0));
    assert!(gdn_qsa_weight_plane_has_bytes_1650_ir(1024));

    // GDP-DSA snapshot guards
    assert_eq!(gdp_dsa_kv_elem_bytes_1650_ir(true), 1);
    assert_eq!(gdp_dsa_kv_elem_bytes_1650_ir(false), 2);
    assert_eq!(gdp_dsa_kv_pos_clamped_1650_ir(9000, 8192), 8192);
    assert_eq!(gdp_dsa_kv_pos_clamped_1650_ir(2048, 8192), 2048);
    assert!(!gdp_dsa_kv_compress_enabled_1650_ir(true, true));
    assert!(gdp_dsa_kv_compress_enabled_1650_ir(false, true));
    assert!(!gdp_dsa_kv_compress_enabled_1650_ir(false, false));
    assert_eq!(gdp_dsa_mtp_active_pos_1650_ir(false, 4096, 8192), 0);
    assert_eq!(gdp_dsa_mtp_active_pos_1650_ir(true, 9999, 8192), 8192);
}

#[test]
fn batch_c_tiered_engram_shared_reexport_parity_1650() {
    // Verify `qwen38_engram` thin re-export resolves to the exact same types in `blocks::memory::tiered_engram`.
    assert_eq!(
        core::any::TypeId::of::<leansonic_core::qwen38_engram::ThpAnonBuf>(),
        core::any::TypeId::of::<leansonic_core::blocks::memory::tiered_engram::ThpAnonBuf>()
    );
    assert_eq!(
        core::any::TypeId::of::<leansonic_core::qwen38_engram::DirectIoEngramCache>(),
        core::any::TypeId::of::<leansonic_core::blocks::memory::tiered_engram::DirectIoEngramCache>(
        )
    );
}
