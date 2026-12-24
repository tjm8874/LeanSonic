//! CPU unit & boundary tests for Dory2.0-4B Prefill Hardening (`#1457`, `#1458`, `#1459`).

use leansonic_core::generated_low_ir::{
    dory2_fp8_plan_permanent_fail_1457_ir, dory2_fp8_shape_eligible_1457_ir,
    dory2_prefill_use_fp8_1459_ir, dory2_rec_mlp_fp8_cache_admit_1458_ir,
    dory2_shared_input_cache_hit_1457_ir,
};
use leansonic_core::generated_spec::{
    DORY2_DEFAULT_KLD_LIMIT_PPM_1459_SSOT, DORY2_PREFILL_MODE_BF16_DEFAULT_1459_SSOT,
    DORY2_PREFILL_MODE_FP8_OPTIN_1459_SSOT, DORY2_REC_MLP_BUDGET_MARGIN_BYTES_1458_SSOT,
    DORY2_REC_MLP_MATRIX_BYTES_1458_SSOT, DORY2_REC_MLP_MATRIX_COUNT_1458_SSOT,
    DORY2_REC_MLP_SCALE_POOL_BYTES_1458_SSOT, DORY2_REC_MLP_TOTAL_E4M3_BYTES_1458_SSOT,
    DORY2_SCRATCH_FMT_BF16_1457_SSOT, DORY2_SCRATCH_FMT_FP8_1457_SSOT,
    DORY2_SCRATCH_FMT_NONE_1457_SSOT,
};

#[test]
fn dory2_1459_bf16_default_and_kld_limit_ssot() {
    assert_eq!(DORY2_PREFILL_MODE_BF16_DEFAULT_1459_SSOT, 0);
    assert_eq!(DORY2_PREFILL_MODE_FP8_OPTIN_1459_SSOT, 1);
    assert_eq!(DORY2_DEFAULT_KLD_LIMIT_PPM_1459_SSOT, 1000);

    // Unset or 0 -> BF16 default (false); only explicit "1" opts into FP8.
    assert!(!dory2_prefill_use_fp8_1459_ir(false, false));
    assert!(!dory2_prefill_use_fp8_1459_ir(false, true));
    assert!(!dory2_prefill_use_fp8_1459_ir(true, false));
    assert!(dory2_prefill_use_fp8_1459_ir(true, true));
}

#[test]
fn dory2_1457_preplan_eligibility_and_scratch_format_safety() {
    // Shared scratch format never confuses FP8 vs BF16, relu2 vs plain, or stale generation.
    let src = 0x1000_0000u64;
    let elems = 512 * 3072u64;
    assert!(dory2_shared_input_cache_hit_1457_ir(
        DORY2_SCRATCH_FMT_FP8_1457_SSOT,
        DORY2_SCRATCH_FMT_FP8_1457_SSOT,
        src,
        src,
        elems,
        elems,
        false,
        false,
        7,
        7,
    ));
    // FP8 stored, BF16 requested -> MUST miss (prevents reading E4M3 bytes as BF16!).
    assert!(!dory2_shared_input_cache_hit_1457_ir(
        DORY2_SCRATCH_FMT_FP8_1457_SSOT,
        DORY2_SCRATCH_FMT_BF16_1457_SSOT,
        src,
        src,
        elems,
        elems,
        false,
        false,
        7,
        7,
    ));
    // ReLU^2 flag mismatch -> MUST miss.
    assert!(!dory2_shared_input_cache_hit_1457_ir(
        DORY2_SCRATCH_FMT_BF16_1457_SSOT,
        DORY2_SCRATCH_FMT_BF16_1457_SSOT,
        src,
        src,
        elems,
        elems,
        true,
        false,
        7,
        7,
    ));
    // None format -> NEVER hits.
    assert!(!dory2_shared_input_cache_hit_1457_ir(
        DORY2_SCRATCH_FMT_NONE_1457_SSOT,
        DORY2_SCRATCH_FMT_NONE_1457_SSOT,
        src,
        src,
        elems,
        elems,
        false,
        false,
        7,
        7,
    ));

    // Permanent vs transient cuBLASLt status classification.
    assert!(dory2_fp8_plan_permanent_fail_1457_ir(7)); // INVALID_VALUE
    assert!(dory2_fp8_plan_permanent_fail_1457_ir(15)); // NOT_SUPPORTED
    assert!(!dory2_fp8_plan_permanent_fail_1457_ir(3)); // ALLOC_FAILED (transient)
    assert!(!dory2_fp8_plan_permanent_fail_1457_ir(13)); // EXECUTION_FAILED (transient)
    assert!(!dory2_fp8_plan_permanent_fail_1457_ir(14)); // INTERNAL_ERROR (transient)

    // Shape eligibility boundaries: B >= 128 and 16-aligned; shared_input allows GDP a_proj (N=96).
    let max_w = (12288 * 3072) as u64;
    assert!(!dory2_fp8_shape_eligible_1457_ir(
        true, 127, 3072, 3072, max_w, 512, true
    ));
    assert!(!dory2_fp8_shape_eligible_1457_ir(
        true, 129, 3072, 3072, max_w, 512, true
    ));
    assert!(dory2_fp8_shape_eligible_1457_ir(
        true, 128, 96, 3072, max_w, 512, true
    ));
    assert!(!dory2_fp8_shape_eligible_1457_ir(
        true, 128, 96, 3072, max_w, 512, false
    ));
    assert!(!dory2_fp8_shape_eligible_1457_ir(
        false, 128, 3072, 3072, max_w, 512, true
    ));
}

#[test]
fn dory2_1458_rec_mlp_fp8_cache_admission_and_budget() {
    assert_eq!(DORY2_REC_MLP_MATRIX_COUNT_1458_SSOT, 20);
    assert_eq!(DORY2_REC_MLP_MATRIX_BYTES_1458_SSOT, 3072 * 12288);
    assert_eq!(DORY2_REC_MLP_TOTAL_E4M3_BYTES_1458_SSOT, 720 * 1024 * 1024);
    const {
        assert!(DORY2_REC_MLP_SCALE_POOL_BYTES_1458_SSOT >= 20 * 4);
    }
    let needed = (DORY2_REC_MLP_TOTAL_E4M3_BYTES_1458_SSOT
        + DORY2_REC_MLP_SCALE_POOL_BYTES_1458_SSOT) as u64;
    let enough = needed + DORY2_REC_MLP_BUDGET_MARGIN_BYTES_1458_SSOT as u64;

    // K=4 with sufficient VRAM & opt-in -> admitted.
    assert!(dory2_rec_mlp_fp8_cache_admit_1458_ir(
        true, true, true, 4, 512, 4096, enough, needed
    ));
    // K=1 single-chunk -> skipped (+0 B).
    assert!(!dory2_rec_mlp_fp8_cache_admit_1458_ir(
        true, true, true, 1, 512, 4096, enough, needed
    ));
    // K=1 multi-chunk (16384 > 4096) -> admitted.
    assert!(dory2_rec_mlp_fp8_cache_admit_1458_ir(
        true, true, true, 1, 16384, 4096, enough, needed
    ));
    // Low VRAM (< needed + 256 MiB margin) -> skipped (+0 B).
    assert!(!dory2_rec_mlp_fp8_cache_admit_1458_ir(
        true,
        true,
        true,
        4,
        512,
        4096,
        enough - 1,
        needed
    ));
    // Opt-in disabled or BF16 prefill -> skipped.
    assert!(!dory2_rec_mlp_fp8_cache_admit_1458_ir(
        false, true, true, 4, 512, 4096, enough, needed
    ));
    assert!(!dory2_rec_mlp_fp8_cache_admit_1458_ir(
        true, false, true, 4, 512, 4096, enough, needed
    ));
}
