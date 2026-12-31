//! Gate 3 (60-Cell 3-Way Parity) & Gate 5 (Red->Green Fail-Closed Boundary) tests
//! for `ModelOptSynthesis` (`Issue #1374`).

use leansonic_core::generated_low_ir::{
    check_backlog_ratchet_1374_ir, check_opt_mask_conflict_free_1374_ir, synthesize_opt_mask_ir,
};
use leansonic_core::generated_opt_strategy::{
    LEAN_60_CELL_PARITY_TABLE, MODEL_TRAITS_CATALOG, OPT_IN_PASS_BASIN_KV_SPARSE,
    OPT_IN_PASS_PLAIN_FP8_MMA, OPT_IN_PASS_RESTING_INT8_RECURRENT_STATE,
    OPT_PASS_CAUCHY_SCHWARZ_CERT_HEAD, OPT_PASS_CHUNK_WY_PREFILL, OPT_PASS_COUNT_1374_SSOT,
    OPT_PASS_CURVEK_ADAPTIVE_SPEC_CONTROL, OPT_PASS_DET_WARP_PREFIX_SUM_TOPK,
    OPT_PASS_DFLASH2_NON_TAIL_TAP_AND_KV_SKIP, OPT_PASS_DUAL_OR_READONLY_REPLAY_SSM,
    OPT_PASS_EXACT_FP32_STATE_UNDER_FP4_KV, OPT_PASS_FUSED_MULTI_STREAM_RESIDUAL_NORM,
    OPT_PASS_GREEDY_PATTERN_EXTRAP_WIDE_VERIFY, OPT_PASS_KV_PREFETCH_UNROLL_U4,
    OPT_PASS_MXF8F6F4_UNITY_SCALE_ON_HALF_RATE_GEFORCE,
    OPT_PASS_NON_FINAL_CHUNK_FINAL_LAYER_EARLY_STOP, OPT_PASS_PROMPT_END_RECURRENT_SNAPSHOT,
    OPT_PASS_RESIDENT_FIRST_DUAL_BUS_MOE, OPT_PASS_SHARED_VERIFY_INDEXER_PASS1,
    OPT_PASS_SOLO_SPLIT_KV_WIDE_AND_SWA, OPT_PASS_THP_OR_IO_URING_PLE_STAGING,
    OPT_PASS_TOKEN_ID_AUTHORITATIVE_CHANNEL_DECODE, REFERENCE_4_SKUS_1374,
};
use leansonic_core::opt_strategy::{
    check_all_60_cells_parity, synthesize_canonical_default, synthesize_strategy,
    synthesize_strategy_with_canonical, validate_opt_mask_conflict_free, KvPrecisionMode,
    ModelArchTraits, ResidualTrait, SkuTarget,
};

fn synthetic_hf_config_json(slug: &str) -> &'static str {
    match slug {
        "qwen4" => {
            r#"{
                "model_type": "qwen4_exp",
                "architectures": ["Qwen4ExpForCausalLM"],
                "num_hidden_layers": 40,
                "vocab_size": 248320,
                "num_local_experts": 256,
                "num_experts_per_tok": 8,
                "layer_types": ["gated_delta_net", "qsa"],
                "hc_streams": 4,
                "hc_rank": 128,
                "has_ple_engram": true,
                "num_nextn_predict_layers": 1,
                "has_dflash2": true,
                "total_weight_bytes": 21582210662
            }"#
        }
        "qwen38" => {
            r#"{
                "model_type": "qwen4_exp",
                "architectures": ["Qwen4ExpForCausalLM"],
                "num_hidden_layers": 48,
                "vocab_size": 248320,
                "num_local_experts": 512,
                "num_experts_per_tok": 10,
                "layer_types": ["gated_delta_net", "qsa"],
                "hc_streams": 4,
                "hc_rank": 320,
                "has_ple_engram": true,
                "num_nextn_predict_layers": 1,
                "has_dflash2": false,
                "total_weight_bytes": 42949672960
            }"#
        }
        "inkling2" => {
            r#"{
                "model_type": "inkling2",
                "architectures": ["Inkling2ForCausalLM"],
                "num_hidden_layers": 24,
                "vocab_size": 151936,
                "num_local_experts": 128,
                "num_experts_per_tok": 8,
                "layer_types": ["sliding_attention", "full_attention"],
                "sliding_window": 1024,
                "num_nextn_predict_layers": 1,
                "has_dflash2": true,
                "total_weight_bytes": 19756849561
            }"#
        }
        "muse-glimmer" => {
            r#"{
                "model_type": "muse_glimmer",
                "architectures": ["MuseGlimmerForCausalLM"],
                "num_hidden_layers": 52,
                "vocab_size": 202752,
                "layer_types": ["sliding_attention", "full_attention"],
                "sliding_window": 1024,
                "has_dflash2": true,
                "total_weight_bytes": 17287243366
            }"#
        }
        "mistral-5-nano" => {
            r#"{
                "model_type": "nemochonk",
                "architectures": ["NemoChonkForCausalLM"],
                "num_hidden_layers": 40,
                "vocab_size": 262144,
                "n_routed_experts": 512,
                "num_experts_per_tok": 8,
                "layer_types": ["gated_delta_net", "dsa"],
                "index_n_heads": 8,
                "mtp_num_hidden_layers": 1,
                "has_dflash2": false,
                "total_weight_bytes": 52076478464
            }"#
        }
        "dory2" => {
            r#"{
                "model_type": "dory2",
                "architectures": ["Dory2ForCausalLM"],
                "num_hidden_layers": 52,
                "vocab_size": 131072,
                "layer_types": ["gdp", "full_attention"],
                "mtp_num_hidden_layers": 1,
                "has_dflash2": false,
                "total_weight_bytes": 4617089843
            }"#
        }
        other => panic!("unexpected canonical slug: {other}"),
    }
}

/// Gate 3: 3-way parity across ALL 60 cells (`5 models × 4 SKUs × 3 KV modes`):
/// Lean 4 table == Layer 2 `synthesize_opt_mask_ir` == `config.json` extraction + `synthesize_strategy`.
#[test]
fn gate3_60_cell_three_way_parity_lean_ir_and_config_json() {
    assert_eq!(OPT_PASS_COUNT_1374_SSOT, 19);
    assert_eq!(MODEL_TRAITS_CATALOG.len(), 6);
    assert_eq!(REFERENCE_4_SKUS_1374.len(), 4);
    assert_eq!(LEAN_60_CELL_PARITY_TABLE.len(), 72);

    // 1. Direct SSOT 72-cell check (6 canonical models x 4 SKUs x 3 KV modes)
    let checked = check_all_60_cells_parity().expect("all 72 Lean SSOT cells must match");
    assert_eq!(checked, 72);

    // 2. Full 3-way parity including HuggingFace `config.json` parser
    for &(model_idx, sku_idx, kv_code, lean_mask) in LEAN_60_CELL_PARITY_TABLE {
        let spec = &MODEL_TRAITS_CATALOG[model_idx];
        let sku_spec = &REFERENCE_4_SKUS_1374[sku_idx];
        let kv = KvPrecisionMode::from_code(kv_code).expect("valid kv code");

        let (parsed_traits, matched_canonical) =
            ModelArchTraits::from_config_json_str(synthetic_hf_config_json(spec.slug), None)
                .expect("valid synthetic HF config.json");
        assert_eq!(
            matched_canonical.map(|c| c.slug),
            Some(spec.slug),
            "canonical slug mismatch for {}",
            spec.slug
        );
        assert_eq!(
            parsed_traits,
            ModelArchTraits::from_spec(spec),
            "parsed traits drifted from Lean SSOT spec for {}",
            spec.slug
        );

        let sku = SkuTarget::from_ref_sku(sku_spec);
        let strategy = synthesize_strategy_with_canonical(
            &parsed_traits,
            matched_canonical,
            &sku,
            kv,
            true,
            false,
        );
        assert_eq!(
            strategy.synthesized_mask,
            lean_mask,
            "3-way parity mismatch on ({}, {}, {})",
            spec.slug,
            sku_spec.name,
            kv.as_str()
        );
        assert!(strategy.conflict_free);
        // Default synthesized strategy must NEVER include semantic OptInPass bits.
        assert_eq!(
            strategy.synthesized_mask
                & (OPT_IN_PASS_BASIN_KV_SPARSE
                    | OPT_IN_PASS_RESTING_INT8_RECURRENT_STATE
                    | OPT_IN_PASS_PLAIN_FP8_MMA),
            0
        );
        let ratchet = strategy
            .ratchet_status()
            .expect("canonical model must produce ratchet report");
        assert!(ratchet.ratchet_ok);
        assert_eq!(ratchet.unaccounted_missing_mask, 0);
    }

    // 3. Runtime canonical default helper matches Lean table for RTX 5070 Ti + NVFP4 KV
    let m5_5070 = synthesize_canonical_default(
        "mistral-5-nano",
        REFERENCE_4_SKUS_1374[0].usable_vram_bytes,
        true,
        KvPrecisionMode::Nvfp4Hadamard,
    )
    .expect("canonical mistral-5-nano");
    assert_eq!(m5_5070.synthesized_mask, 326399);
    assert!(m5_5070.has_pass(OPT_PASS_RESIDENT_FIRST_DUAL_BUS_MOE));
    assert!(m5_5070.has_pass(OPT_PASS_EXACT_FP32_STATE_UNDER_FP4_KV));
    assert!(m5_5070.has_pass(OPT_PASS_MXF8F6F4_UNITY_SCALE_ON_HALF_RATE_GEFORCE));
}

/// Gate 3: Unknown 6th model `config.json` automatically synthesizes all entailed passes without code edits.
#[test]
fn gate3_unknown_sixth_model_auto_synthesis() {
    let sixth_model_json = r#"{
        "model_type": "future_nexus_6",
        "architectures": ["FutureNexus6ForCausalLM"],
        "text_config": {
            "num_hidden_layers": 64,
            "vocab_size": 200000,
            "num_local_experts": 256,
            "num_experts_per_tok": 8,
            "layer_types": ["gated_delta_net", "qsa", "sliding_attention", "full_attention"],
            "sliding_window": 2048,
            "wide_residual_streams": 4,
            "has_ple": true,
            "num_nextn_predict_layers": 2,
            "has_dflash2": true,
            "total_weight_bytes": 48000000000
        }
    }"#;

    let (traits, canonical) =
        ModelArchTraits::from_config_json_str(sixth_model_json, None).expect("parse 6th model");
    assert!(canonical.is_none(), "6th model must remain uncataloged");
    assert_eq!(traits.residual, ResidualTrait::WideResidual { streams: 4 });
    assert!(traits.has_recurrent_mixer);
    assert!(traits.has_sparse_topk_attn);
    assert!(traits.has_sliding_window_attn);
    assert!(traits.has_full_global_gqa);
    assert!(traits.is_routed_moe);
    assert!(traits.has_ple_engram);
    assert!(traits.has_native_mtp);
    assert!(traits.has_dflash2);

    // On 16GB GeForce + NVFP4 KV, ALL 19 0-ULP passes must be entailed and conflict-free!
    let sku_16gb = SkuTarget::from_vram_gib(16, true);
    let strat = synthesize_strategy(
        &traits,
        &sku_16gb,
        KvPrecisionMode::Nvfp4Hadamard,
        true,
        false,
    );
    assert!(strat.conflict_free);
    let all_19_bits: u64 = (1u64 << 19) - 1;
    assert_eq!(
        strat.synthesized_mask, all_19_bits,
        "hypothetical full-featured 6th model on 16GB GeForce + NVFP4 KV must entail all 19 0-ULP passes"
    );
    assert_eq!(strat.enabled_passes().len(), 19);
    assert!(strat.has_pass(OPT_PASS_CHUNK_WY_PREFILL));
    assert!(strat.has_pass(OPT_PASS_DUAL_OR_READONLY_REPLAY_SSM));
    assert!(strat.has_pass(OPT_PASS_PROMPT_END_RECURRENT_SNAPSHOT));
    assert!(strat.has_pass(OPT_PASS_DET_WARP_PREFIX_SUM_TOPK));
    assert!(strat.has_pass(OPT_PASS_KV_PREFETCH_UNROLL_U4));
    assert!(strat.has_pass(OPT_PASS_SHARED_VERIFY_INDEXER_PASS1));
    assert!(strat.has_pass(OPT_PASS_SOLO_SPLIT_KV_WIDE_AND_SWA));
    assert!(strat.has_pass(OPT_PASS_NON_FINAL_CHUNK_FINAL_LAYER_EARLY_STOP));
    assert!(strat.has_pass(OPT_PASS_DFLASH2_NON_TAIL_TAP_AND_KV_SKIP));
    assert!(strat.has_pass(OPT_PASS_CAUCHY_SCHWARZ_CERT_HEAD));
    assert!(strat.has_pass(OPT_PASS_GREEDY_PATTERN_EXTRAP_WIDE_VERIFY));
    assert!(strat.has_pass(OPT_PASS_CURVEK_ADAPTIVE_SPEC_CONTROL));
    assert!(strat.has_pass(OPT_PASS_TOKEN_ID_AUTHORITATIVE_CHANNEL_DECODE));
    assert!(strat.has_pass(OPT_PASS_RESIDENT_FIRST_DUAL_BUS_MOE));
    assert!(strat.has_pass(OPT_PASS_THP_OR_IO_URING_PLE_STAGING));
    assert!(strat.has_pass(OPT_PASS_FUSED_MULTI_STREAM_RESIDUAL_NORM));
    assert!(strat.has_pass(OPT_PASS_MXF8F6F4_UNITY_SCALE_ON_HALF_RATE_GEFORCE));

    // Under non-greedy decoding, greedy-only passes MUST turn off automatically.
    let strat_ng = synthesize_strategy(
        &traits,
        &sku_16gb,
        KvPrecisionMode::Nvfp4Hadamard,
        false,
        false,
    );
    assert!(strat_ng.conflict_free);
    assert!(!strat_ng.has_pass(OPT_PASS_CAUCHY_SCHWARZ_CERT_HEAD));
    assert!(!strat_ng.has_pass(OPT_PASS_GREEDY_PATTERN_EXTRAP_WIDE_VERIFY));
}

/// Gate 5 Red->Green: Fail-closed anti-pattern & backlog-ratchet mutant rejection tests.
#[test]
fn gate5_fail_closed_forbidden_pairs_and_backlog_ratchet_mutants() {
    let qwen4 = ModelArchTraits::from_spec(&MODEL_TRAITS_CATALOG[0]);
    let muse = ModelArchTraits::from_spec(&MODEL_TRAITS_CATALOG[3]);
    let m5 = ModelArchTraits::from_spec(&MODEL_TRAITS_CATALOG[4]);
    let sku_geforce = SkuTarget::from_ref_sku(&REFERENCE_4_SKUS_1374[0]);
    let sku_pro5000 = SkuTarget::from_ref_sku(&REFERENCE_4_SKUS_1374[2]);

    let base_q4 = synthesize_strategy(
        &qwen4,
        &sku_geforce,
        KvPrecisionMode::Nvfp4Hadamard,
        true,
        false,
    );
    assert!(base_q4.conflict_free);

    // Mutant 1: NVFP4 KV + RestingInt8 recurrent state (#1249 failure mode) -> MUST FAIL CLOSED
    assert!(!validate_opt_mask_conflict_free(
        base_q4.synthesized_mask | OPT_IN_PASS_RESTING_INT8_RECURRENT_STATE,
        &qwen4,
        &sku_geforce,
        KvPrecisionMode::Nvfp4Hadamard,
        true,
        false,
    ));

    // Mutant 2: NVFP4 KV on recurrent model without ExactFp32 guard -> MUST FAIL CLOSED
    assert!(!validate_opt_mask_conflict_free(
        base_q4.synthesized_mask & !OPT_PASS_EXACT_FP32_STATE_UNDER_FP4_KV,
        &qwen4,
        &sku_geforce,
        KvPrecisionMode::Nvfp4Hadamard,
        true,
        false,
    ));

    // Mutant 3: Non-greedy with Greedy PatternExtrap enabled -> MUST FAIL CLOSED
    assert!(!validate_opt_mask_conflict_free(
        base_q4.synthesized_mask,
        &qwen4,
        &sku_geforce,
        KvPrecisionMode::Nvfp4Hadamard,
        false,
        false,
    ));

    // Mutant 4: Grammar conflict with Cauchy-Schwarz CertHead enabled -> MUST FAIL CLOSED
    let only_cert = (base_q4.synthesized_mask & !OPT_PASS_GREEDY_PATTERN_EXTRAP_WIDE_VERIFY)
        | OPT_PASS_CAUCHY_SCHWARZ_CERT_HEAD;
    assert!(!validate_opt_mask_conflict_free(
        only_cert,
        &qwen4,
        &sku_geforce,
        KvPrecisionMode::Nvfp4Hadamard,
        true,
        true,
    ));

    // Mutant 5: Half-rate GeForce + Plain FP8 MMA -> MUST FAIL CLOSED
    assert!(!validate_opt_mask_conflict_free(
        base_q4.synthesized_mask | OPT_IN_PASS_PLAIN_FP8_MMA,
        &qwen4,
        &sku_geforce,
        KvPrecisionMode::Nvfp4Hadamard,
        true,
        false,
    ));

    // Mutant 6: Half-rate GeForce missing mxf8f6f4 unity-scale pass -> MUST FAIL CLOSED
    assert!(!validate_opt_mask_conflict_free(
        base_q4.synthesized_mask & !OPT_PASS_MXF8F6F4_UNITY_SCALE_ON_HALF_RATE_GEFORCE,
        &qwen4,
        &sku_geforce,
        KvPrecisionMode::Nvfp4Hadamard,
        true,
        false,
    ));

    // Mutant 7: Recurrent mixer missing O(1) SSM replay rollback -> MUST FAIL CLOSED
    assert!(!validate_opt_mask_conflict_free(
        base_q4.synthesized_mask & !OPT_PASS_DUAL_OR_READONLY_REPLAY_SSM,
        &qwen4,
        &sku_geforce,
        KvPrecisionMode::Nvfp4Hadamard,
        true,
        false,
    ));

    // Mutant 8: Non-DFlash2 model (Mistral-5-Nano) enabling DFlash-2 tap skip -> MUST FAIL CLOSED
    let base_m5 = synthesize_strategy(&m5, &sku_pro5000, KvPrecisionMode::Int8, true, false);
    assert!(base_m5.conflict_free);
    assert!(!validate_opt_mask_conflict_free(
        base_m5.synthesized_mask | OPT_PASS_DFLASH2_NON_TAIL_TAP_AND_KV_SKIP,
        &m5,
        &sku_pro5000,
        KvPrecisionMode::Int8,
        true,
        false,
    ));

    // Mutant 9: Dense model (Muse-Glimmer) enabling MoE Dual-Bus offload -> MUST FAIL CLOSED
    let base_muse = synthesize_strategy(&muse, &sku_pro5000, KvPrecisionMode::Bf16, true, false);
    assert!(base_muse.conflict_free);
    assert!(!validate_opt_mask_conflict_free(
        base_muse.synthesized_mask | OPT_PASS_RESIDENT_FIRST_DUAL_BUS_MOE,
        &muse,
        &sku_pro5000,
        KvPrecisionMode::Bf16,
        true,
        false,
    ));

    // Mutant 10: Backlog ratchet catches any unacknowledged regression in implemented_mask
    for spec in MODEL_TRAITS_CATALOG {
        assert!(check_backlog_ratchet_1374_ir(
            spec.required_mask_union,
            spec.implemented_mask,
            spec.known_backlog_mask,
        ));
        // Dropping any bit from implemented_mask that isn't in known_backlog_mask MUST fail!
        let dropped_bit = spec.implemented_mask & !spec.known_backlog_mask;
        assert_ne!(dropped_bit, 0);
        let lowest_bit = dropped_bit & dropped_bit.wrapping_neg();
        assert!(
            !check_backlog_ratchet_1374_ir(
                spec.required_mask_union,
                spec.implemented_mask & !lowest_bit,
                spec.known_backlog_mask,
            ),
            "backlog ratchet must fail when implemented bit 0x{:x} is silently dropped on {}",
            lowest_bit,
            spec.slug
        );
    }

    // Sanity check direct IR invocation agrees with wrapper
    let ir_mask = synthesize_opt_mask_ir(
        40,
        true,
        true,
        false,
        false,
        true,
        true,
        248320,
        true,
        true,
        true,
        21582210662,
        16106127360,
        true,
        2,
        true,
        false,
    );
    assert_eq!(ir_mask, base_q4.synthesized_mask);
    assert!(check_opt_mask_conflict_free_1374_ir(
        ir_mask, true, true, true, true, 2, true, false
    ));
}

/// Gate 5 Real Red->Green (Issue #1407):
/// Canonical attribution must be propagated from structural model detection,
/// NEVER spoofed or dropped via `display_name` / `_name_or_path`.
#[test]
fn gate5_canonical_identity_never_spoofed_or_lost_by_display_name_1407() {
    let sku_pro4500 = SkuTarget::from_ref_sku(&REFERENCE_4_SKUS_1374[1]);

    // Counterexample 1: Unknown model whose `_name_or_path` collides with Qwen4 display_name
    let spoofed_json = r#"{
        "model_type": "future6",
        "_name_or_path": "Qwen4-35B-A3B",
        "num_hidden_layers": 32,
        "vocab_size": 200000,
        "num_local_experts": 64,
        "num_experts_per_tok": 4,
        "layer_types": ["full_attention"],
        "total_weight_bytes": 40000000000
    }"#;
    let (spoofed_traits, spoofed_canonical) =
        ModelArchTraits::from_config_json_str(spoofed_json, None).expect("parse spoofed json");
    assert_eq!(spoofed_traits.display_name, "Qwen4-35B-A3B");
    assert!(
        spoofed_canonical.is_none(),
        "unknown model_type must not match canonical catalog"
    );
    let spoofed_strat = synthesize_strategy_with_canonical(
        &spoofed_traits,
        spoofed_canonical,
        &sku_pro4500,
        KvPrecisionMode::Nvfp4Hadamard,
        true,
        false,
    );
    assert!(spoofed_strat.canonical_spec.is_none());
    assert!(spoofed_strat.ratchet_status().is_none());
    let spoofed_out = spoofed_strat.to_json();
    assert!(
        spoofed_out.contains("\"ratchet\":null"),
        "spoofed unknown model must emit null ratchet: {spoofed_out}"
    );
    assert!(
        !spoofed_out.contains("\"canonical_slug\":\"qwen4\""),
        "spoofed unknown model must never claim canonical_slug qwen4: {spoofed_out}"
    );
    // Direct `synthesize_strategy` is also fail-closed and never matches by display_name.
    let direct_spoof = synthesize_strategy(
        &spoofed_traits,
        &sku_pro4500,
        KvPrecisionMode::Nvfp4Hadamard,
        true,
        false,
    );
    assert!(direct_spoof.canonical_spec.is_none());
    assert!(direct_spoof.ratchet_status().is_none());

    // Counterexample 2: Real canonical Qwen4 with a namespaced `_name_or_path` ("org/Qwen4-35B-A3B")
    let namespaced_qwen4_json = r#"{
        "model_type": "qwen4_exp",
        "architectures": ["Qwen4ExpForCausalLM"],
        "_name_or_path": "org/Qwen4-35B-A3B",
        "num_hidden_layers": 40,
        "vocab_size": 248320,
        "num_local_experts": 256,
        "num_experts_per_tok": 8,
        "layer_types": ["gated_delta_net", "qsa"],
        "hc_streams": 4,
        "hc_rank": 128,
        "has_ple_engram": true,
        "num_nextn_predict_layers": 1,
        "has_dflash2": true,
        "total_weight_bytes": 21582210662
    }"#;
    let (qwen4_traits, qwen4_canonical) =
        ModelArchTraits::from_config_json_str(namespaced_qwen4_json, None)
            .expect("parse namespaced qwen4 json");
    assert_eq!(qwen4_traits.display_name, "org/Qwen4-35B-A3B");
    assert_eq!(qwen4_canonical.map(|c| c.slug), Some("qwen4"));
    let qwen4_strat = synthesize_strategy_with_canonical(
        &qwen4_traits,
        qwen4_canonical,
        &sku_pro4500,
        KvPrecisionMode::Nvfp4Hadamard,
        true,
        false,
    );
    assert_eq!(qwen4_strat.canonical_spec.map(|c| c.slug), Some("qwen4"));
    let ratchet = qwen4_strat
        .ratchet_status()
        .expect("canonical qwen4 with org/ prefix must retain ratchet report");
    assert!(ratchet.ratchet_ok);
    let qwen4_out = qwen4_strat.to_json();
    assert!(qwen4_out.contains("\"canonical_slug\":\"qwen4\""));
    assert!(qwen4_out.contains("\"ratchet_ok\":true"));
}
