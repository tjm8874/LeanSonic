//! Differential & planted-fault tests for Issue `#1450`:
//! - Lachesis adaptation: `ContractLint` premise purity tags, `Realizable` witness count,
//!   `DepartureDir` (`stricter`/`looser`/`both`) ledger validation.
//! - `lean-hardware-float` adaptation: bit-exact IEEE 754 `binary32` / `binary16` / `bf16`
//!   verification for `-0.0`, NaN canonicalization, RNE tie-to-even rounding, `fma` vs
//!   `mul + add` double-rounding separation, and `Outcome.Permitted` equivalence.

use leansonic_core::generated_low_ir::{
    f32_is_nan_bits_1450_ir, f32_is_neg_zero_bits_1450_ir, f32_outcome_permitted_1450_ir,
    f32_to_bf16_rne_bits_1450_ir, ptx_contract_lint_premise_pure_1450_ir,
    ptx_departure_dir_valid_1450_ir,
};
use leansonic_core::generated_spec::{
    BF16_CANON_QNAN_BITS_1450_SSOT, BF16_NEG_ZERO_BITS_1450_SSOT, F16_CANON_QNAN_BITS_1450_SSOT,
    F32_CANON_QNAN_BITS_1450_SSOT, F32_NEG_ZERO_BITS_1450_SSOT, F32_POS_ZERO_BITS_1450_SSOT,
    FMA_WITNESS_A_BITS_1450_SSOT, FMA_WITNESS_B_BITS_1450_SSOT, FMA_WITNESS_C_BITS_1450_SSOT,
    FMA_WITNESS_FMA_RESULT_BITS_1450_SSOT, FMA_WITNESS_MUL_ADD_RESULT_BITS_1450_SSOT,
    PTX_DEPARTURE_LEDGER_COUNT_1450_SSOT, PTX_REALIZABLE_WITNESS_COUNT_1450_SSOT,
};

#[test]
fn lachesis_1450_contract_lint_and_departure_dir_ssot() {
    const {
        assert!(PTX_DEPARTURE_LEDGER_COUNT_1450_SSOT >= 7);
        assert!(PTX_REALIZABLE_WITNESS_COUNT_1450_SSOT >= 4);
    }

    // Pure host launch-premise tags (0..=9) pass ContractLint; impure state tags (>= 10) fail.
    for tag in 0..10u64 {
        assert!(ptx_contract_lint_premise_pure_1450_ir(tag));
    }
    for impure_tag in [10u64, 11, 12, 99] {
        assert!(!ptx_contract_lint_premise_pure_1450_ir(impure_tag));
    }

    // DepartureDir codes: 0=stricter, 1=looser, 2=both; >= 3 invalid.
    assert!(ptx_departure_dir_valid_1450_ir(0));
    assert!(ptx_departure_dir_valid_1450_ir(1));
    assert!(ptx_departure_dir_valid_1450_ir(2));
    assert!(!ptx_departure_dir_valid_1450_ir(3));
}

#[test]
fn hwfloat_1450_signed_zero_and_nan_bit_exact_parity() {
    let pos_zero = 0.0_f32;
    let neg_zero = -0.0_f32;
    assert_eq!(pos_zero.to_bits(), F32_POS_ZERO_BITS_1450_SSOT);
    assert_eq!(neg_zero.to_bits(), F32_NEG_ZERO_BITS_1450_SSOT);
    assert_ne!(pos_zero.to_bits(), neg_zero.to_bits());
    assert!(!f32_is_neg_zero_bits_1450_ir(pos_zero.to_bits() as u64));
    assert!(f32_is_neg_zero_bits_1450_ir(neg_zero.to_bits() as u64));
    assert_eq!((-pos_zero).to_bits(), F32_NEG_ZERO_BITS_1450_SSOT);
    assert_eq!((-neg_zero).to_bits(), F32_POS_ZERO_BITS_1450_SSOT);
    assert_eq!((neg_zero + neg_zero).to_bits(), F32_NEG_ZERO_BITS_1450_SSOT);
    assert_eq!((neg_zero + pos_zero).to_bits(), F32_POS_ZERO_BITS_1450_SSOT);

    // Canonical NaN constants & bit classification.
    assert_eq!(F32_CANON_QNAN_BITS_1450_SSOT, 0x7FC0_0000);
    assert_eq!(F16_CANON_QNAN_BITS_1450_SSOT, 0x7E00);
    assert_eq!(BF16_CANON_QNAN_BITS_1450_SSOT, 0x7FC0);
    assert_eq!(BF16_NEG_ZERO_BITS_1450_SSOT, 0x8000);

    assert!(f32_is_nan_bits_1450_ir(0x7FC0_0000));
    assert!(f32_is_nan_bits_1450_ir(0x7F80_0001)); // signaling NaN
    assert!(f32_is_nan_bits_1450_ir(0xFFFF_FFFF)); // negative payload NaN
    assert!(!f32_is_nan_bits_1450_ir(0x7F80_0000)); // +Inf
    assert!(!f32_is_nan_bits_1450_ir(0xFF80_0000)); // -Inf
    assert!(!f32_is_nan_bits_1450_ir(0x0000_0000));
}

#[test]
fn hwfloat_1450_fma_single_round_vs_mul_add_double_round_exact() {
    let a = f32::from_bits(FMA_WITNESS_A_BITS_1450_SSOT);
    let b = f32::from_bits(FMA_WITNESS_B_BITS_1450_SSOT);
    let c = f32::from_bits(FMA_WITNESS_C_BITS_1450_SSOT);

    // Single-rounded FMA preserves exact 2^-46 residual (`0x28800000`).
    let fma_res = a.mul_add(b, c);
    assert_eq!(fma_res.to_bits(), FMA_WITNESS_FMA_RESULT_BITS_1450_SSOT);

    // Separate mul + add rounds a * b first to 1 + 2^-22, cancelling c exactly to +0.0 (`0x00000000`).
    let prod = core::hint::black_box(a) * core::hint::black_box(b);
    let mul_add_res = core::hint::black_box(prod) + core::hint::black_box(c);
    assert_eq!(
        mul_add_res.to_bits(),
        FMA_WITNESS_MUL_ADD_RESULT_BITS_1450_SSOT
    );
    assert_ne!(fma_res.to_bits(), mul_add_res.to_bits());
}

#[test]
fn hwfloat_1450_bf16_rne_and_outcome_permitted_parity() {
    // Ties-to-even boundaries matching Lean `f32ToBf16RneBits1450`
    assert_eq!(f32_to_bf16_rne_bits_1450_ir(0x3F80_8000), 0x3F80); // tie -> even (down)
    assert_eq!(f32_to_bf16_rne_bits_1450_ir(0x3F81_8000), 0x3F82); // tie -> even (up)
    assert_eq!(f32_to_bf16_rne_bits_1450_ir(0x3F80_8001), 0x3F81); // > half -> up
    assert_eq!(f32_to_bf16_rne_bits_1450_ir(0x3F80_7FFF), 0x3F80); // < half -> down
    assert_eq!(
        f32_to_bf16_rne_bits_1450_ir(F32_NEG_ZERO_BITS_1450_SSOT as u64),
        BF16_NEG_ZERO_BITS_1450_SSOT as u64
    );
    assert_eq!(
        f32_to_bf16_rne_bits_1450_ir(0x7F80_0001),
        BF16_CANON_QNAN_BITS_1450_SSOT as u64
    );
    assert_eq!(
        f32_to_bf16_rne_bits_1450_ir(0xFF80_0001),
        BF16_CANON_QNAN_BITS_1450_SSOT as u64
    );
    assert_eq!(f32_to_bf16_rne_bits_1450_ir(0x7F80_0000), 0x7F80); // +Inf preserved

    // Outcome.Permitted: strict bit identity, NaN canonical equivalence, FTZ subnormal policy
    assert!(f32_outcome_permitted_1450_ir(
        0x3F80_0000,
        0x3F80_0000,
        false
    ));
    assert!(!f32_outcome_permitted_1450_ir(
        F32_POS_ZERO_BITS_1450_SSOT as u64,
        F32_NEG_ZERO_BITS_1450_SSOT as u64,
        false
    ));
    assert!(!f32_outcome_permitted_1450_ir(
        F32_POS_ZERO_BITS_1450_SSOT as u64,
        F32_NEG_ZERO_BITS_1450_SSOT as u64,
        true
    ));
    assert!(f32_outcome_permitted_1450_ir(
        0x7FC0_1234,
        F32_CANON_QNAN_BITS_1450_SSOT as u64,
        false
    ));
    assert!(!f32_outcome_permitted_1450_ir(
        0x7FC0_1234,
        0x0000_0000,
        false
    ));
    // Subnormal `0x0000_0001`: rejected when allow_ftz=false, permitted to flush to 0 when allow_ftz=true
    assert!(!f32_outcome_permitted_1450_ir(
        0x0000_0001,
        0x0000_0000,
        false
    ));
    assert!(f32_outcome_permitted_1450_ir(
        0x0000_0001,
        0x0000_0000,
        true
    ));
}
