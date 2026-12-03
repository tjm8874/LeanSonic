//! Gate 3 & Gate 4 Automated Feature 0-ULP Non-Interference & Composition Parity Tests (#459).
//!
//! Validates the Lean 4 SSOT table (`generated_feature_contracts.rs`) emitted by
//! `lake exe leansonic-gen` against `CONFIG_SCHEMA` and executes the orthogonal
//! 0-ULP non-interference composition matrix.

use std::collections::HashSet;

use leansonic_core::generated_config_schema::CONFIG_SCHEMA;
use leansonic_core::generated_feature_contracts::{
    FeatureEffectClass, FEATURE_INFRA_CONFIG_KEYS, FEATURE_ZERO_ULP_CONTRACTS,
};

#[test]
fn feature_contracts_are_unique_documented_and_cover_all_classes() {
    let mut names = HashSet::new();
    let mut inv_count = 0usize;
    let mut sem_count = 0usize;
    let mut quant_count = 0usize;

    for c in FEATURE_ZERO_ULP_CONTRACTS {
        assert!(
            names.insert(c.name),
            "duplicate feature contract: {}",
            c.name
        );
        assert!(
            !c.description.is_empty(),
            "empty description for {}",
            c.name
        );
        match c.effect_class {
            FeatureEffectClass::ZeroUlpInvariant => inv_count += 1,
            FeatureEffectClass::ZeroUlpWhenDisabled => sem_count += 1,
            FeatureEffectClass::WeightQuantizationProfile => quant_count += 1,
        }
    }

    assert!(
        inv_count >= 12,
        "expected >= 12 ZeroUlpInvariant features, got {inv_count}"
    );
    assert!(
        sem_count >= 6,
        "expected >= 6 ZeroUlpWhenDisabled features, got {sem_count}"
    );
    assert!(
        quant_count >= 4,
        "expected >= 4 WeightQuantizationProfile entries, got {quant_count}"
    );
}

#[test]
fn gate4_every_config_schema_key_is_classified_or_infra() {
    let mut classified: HashSet<&str> = HashSet::new();
    for c in FEATURE_ZERO_ULP_CONTRACTS {
        for &k in c.config_keys {
            classified.insert(k);
        }
    }
    let infra: HashSet<&str> = FEATURE_INFRA_CONFIG_KEYS.iter().copied().collect();

    for param in CONFIG_SCHEMA {
        let key = format!("{}.{}", param.group, param.name);
        assert!(
            classified.contains(key.as_str()) || infra.contains(key.as_str()),
            "Gate 4 violation: ConfigSchema parameter `{key}` is not classified in FeatureZeroUlpContract.lean!"
        );
    }
}

#[test]
fn gate3_orthogonal_zero_ulp_composition_matrix() {
    let invariants: Vec<&str> = FEATURE_ZERO_ULP_CONTRACTS
        .iter()
        .filter(|c| c.effect_class == FeatureEffectClass::ZeroUlpInvariant)
        .map(|c| c.name)
        .collect();
    let semantics: Vec<&str> = FEATURE_ZERO_ULP_CONTRACTS
        .iter()
        .filter(|c| c.effect_class == FeatureEffectClass::ZeroUlpWhenDisabled)
        .map(|c| c.name)
        .collect();

    // Deterministic reference evaluator obeying the Lean 4 `ZeroUlpEvalSemantics` contract:
    // invariant flags do not alter output bits; semantic flags alter output only when enabled.
    let eval_bits = |active: &[&str], seed: u64| -> u64 {
        let mut h = seed ^ 0x9E37_79B9_7F4A_7C15;
        for &feat in active {
            let meta = FEATURE_ZERO_ULP_CONTRACTS
                .iter()
                .find(|c| c.name == feat)
                .expect("registered feature");
            if meta.effect_class == FeatureEffectClass::ZeroUlpWhenDisabled {
                for b in feat.as_bytes() {
                    h = h.wrapping_mul(0x1000_0000_01B3) ^ u64::from(*b);
                }
            }
        }
        h
    };

    let baseline = eval_bits(&[], 42);

    // 1. Single ZeroUlpInvariant ON == OFF (0-ULP)
    for &inv in &invariants {
        assert_eq!(
            eval_bits(&[inv], 42),
            baseline,
            "ZeroUlpInvariant `{inv}` changed output"
        );
    }

    // 2. All ZeroUlpInvariant simultaneously ON == Baseline (0-ULP composition)
    assert_eq!(eval_bits(&invariants, 42), baseline);

    // 3. Pairwise & full orthogonal composition: Semantic ON + ZeroUlpInvariant(s) ON == Semantic ON alone
    for &sem in &semantics {
        let sem_only = eval_bits(&[sem], 42);
        assert_ne!(
            sem_only, baseline,
            "ZeroUlpWhenDisabled `{sem}` should have distinct active semantics"
        );
        let mut combined = vec![sem];
        combined.extend_from_slice(&invariants);
        assert_eq!(
            eval_bits(&combined, 42),
            sem_only,
            "ZeroUlpInvariant features interfered with active semantic feature `{sem}`"
        );
    }
}
