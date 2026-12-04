//! Gate 2 integration tests for Issue #479 (Cross-GPU Blackwell Portability Formal Guarantee).

use leansonic_core::cuda_ffi::resolve_nvrtc_blackwell_targets;
use leansonic_core::generated_sku_portability::{
    BlackwellArch, BLACKWELL_DEFAULT_DYNAMIC_SMEM_BYTES, BLACKWELL_MAX_OPTIN_SMEM_BYTES,
    DYNAMIC_SMEM_OPTIN_TABLE, SKU_PORTABILITY_THEOREM_COUNT,
};
use leansonic_core::sku_portability::run_sku_portability_audit;

#[test]
fn dynamic_smem_optin_table_is_unique_and_within_blackwell_envelope() {
    assert_eq!(SKU_PORTABILITY_THEOREM_COUNT, 6);
    assert!(
        DYNAMIC_SMEM_OPTIN_TABLE.len() >= 30,
        "expected full production >48 KiB dynamic SMEM opt-in catalog"
    );
    let mut seen = std::collections::BTreeSet::new();
    for entry in DYNAMIC_SMEM_OPTIN_TABLE {
        assert!(!entry.kernel_name.is_empty());
        assert!(
            seen.insert(entry.kernel_name),
            "duplicate kernel in DYNAMIC_SMEM_OPTIN_TABLE: {}",
            entry.kernel_name
        );
        assert!(
            entry.opt_in_bytes >= BLACKWELL_DEFAULT_DYNAMIC_SMEM_BYTES
                && entry.opt_in_bytes <= BLACKWELL_MAX_OPTIN_SMEM_BYTES,
            "kernel {} opt_in_bytes={} outside [{}..={}]",
            entry.kernel_name,
            entry.opt_in_bytes,
            BLACKWELL_DEFAULT_DYNAMIC_SMEM_BYTES,
            BLACKWELL_MAX_OPTIN_SMEM_BYTES
        );
    }
}

#[test]
fn arch_dispatch_covers_sm120a_and_sm121a_without_cross_arch_cubin_mismatch() {
    assert_eq!(
        BlackwellArch::from_compute_capability(12, 0),
        Some(BlackwellArch::Sm120a)
    );
    assert_eq!(
        BlackwellArch::from_compute_capability(12, 1),
        Some(BlackwellArch::Sm121a)
    );
    assert_eq!(BlackwellArch::from_compute_capability(8, 9), None);

    let (c120, p120) =
        resolve_nvrtc_blackwell_targets("compute_120", BlackwellArch::Sm120a).unwrap();
    let (c121, p121) =
        resolve_nvrtc_blackwell_targets("compute_120", BlackwellArch::Sm121a).unwrap();
    assert_eq!((c120, p120), ("sm_120a", "compute_120"));
    assert_eq!((c121, p121), ("sm_121a", "compute_121"));
    assert_ne!(
        c120, c121,
        "sm_120a CUBIN must never be dispatched to sm_121a"
    );
}

#[test]
fn production_smem_optin_kernels_are_covered_by_lean_table() {
    let table_names: std::collections::BTreeSet<&str> = DYNAMIC_SMEM_OPTIN_TABLE
        .iter()
        .map(|e| e.kernel_name)
        .collect();
    for required in [
        "ink2_flash_attn_tc_split80_b",
        "ink2_flash_attn_tc_q8_b",
        "ink2_q8_tc_gemm_b",
        "flist_q38_predecoded_grouped_tc_i8",
        "flist_ink2_predecoded_grouped_tc_i8",
        "ink2_memt_write_update_f32",
        "q38_prefill_packed_gemm_128",
        "q38_prefill_i8_gemm_128",
        "q38_moe_prefill_i8_z24_up_tile96",
        "q38_prefill_mxfp8_gemm_128",
        "q38_qsa_attn_sparse4_tc_i8",
        "flist_quant_trellis_group128_wide",
    ] {
        assert!(
            table_names.contains(required),
            "production >48 KiB SMEM kernel {required} missing from Lean DYNAMIC_SMEM_OPTIN_TABLE"
        );
    }
}

#[test]
fn sku_portability_self_audit_passes() {
    let report = run_sku_portability_audit().expect("SKU portability audit must pass");
    assert!(report.contains("Lean 4 universal theorems: 6/6"));
    assert!(report.contains("[PASS] Dynamic SMEM opt-in table"));
    assert!(report.contains("[PASS] Arch dispatch"));
    assert!(report.contains("[PASS] VramAdmission (16GB-Discrete-Display"));
    assert!(report.contains("[PASS] VramAdmission (128GB-Unified-GB10"));
}
