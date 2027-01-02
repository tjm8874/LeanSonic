//! Unit tests for `Agnes-3.1-Flash-NVFP4` (`48L` `qwen4_exp` / `agnes_moe`, `compressed-tensors`
//! NVFP4, Host-RAM Layer-1 PLE/Engram, and bundled `mtp.layers.0`) support.

use leansonic_core::blocks::dense_quant_block::dequant_compressed_nvfp4_to_bf16;
use leansonic_core::generated_low_ir::{
    agnes31_is_flash_dims_ir, can_alias_layer_weights_1773_ir, compressed_nvfp4_dims_valid_ir,
    dedup_effective_moe_layers_1773_ir, gdn_qsa_layer_partition_valid_ir, gdn_qsa_rb_meta_len_ir,
    gdn_qsa_slot_ptr_qsa_base_ir, gdn_qsa_slot_ptr_rows_ir,
};
use leansonic_core::generated_spec::{
    AGNES31_GDN_LAYERS_SSOT, AGNES31_LAYERS_SSOT, AGNES31_MAX_LAYERS_SSOT, AGNES31_MTP_LAYERS_SSOT,
    AGNES31_NVFP4_GROUP_SIZE_SSOT, AGNES31_PLE_LAYER_ID_SSOT, AGNES31_QSA_LAYERS_SSOT,
};
use leansonic_core::qwen4_gpu::{
    compute_canonical_weight_layers_from_slices, detect_q4_family_num_layers,
    is_agnes_31_flash_dir, is_qwen4_35b_dir, LayerTensorSlice, Q4_LAYERS,
};

#[test]
fn agnes31_lean_ssot_constants_and_layout_ir() {
    assert_eq!(AGNES31_LAYERS_SSOT, 48);
    assert_eq!(AGNES31_GDN_LAYERS_SSOT, 36);
    assert_eq!(AGNES31_QSA_LAYERS_SSOT, 12);
    assert_eq!(AGNES31_MAX_LAYERS_SSOT, 48);
    assert_eq!(AGNES31_PLE_LAYER_ID_SSOT, 2);
    assert_eq!(AGNES31_MTP_LAYERS_SSOT, 1);
    assert_eq!(AGNES31_NVFP4_GROUP_SIZE_SSOT, 16);

    assert!(agnes31_is_flash_dims_ir(2048, 48, 256, 2));
    assert!(!agnes31_is_flash_dims_ir(2048, 40, 256, 2));
    assert!(!agnes31_is_flash_dims_ir(2048, 48, 256, 0));
    assert!(gdn_qsa_layer_partition_valid_ir(40, 30, 10));
    assert!(gdn_qsa_layer_partition_valid_ir(48, 36, 12));
    assert!(!gdn_qsa_layer_partition_valid_ir(48, 30, 12));

    // Slot pointer table layout: 40L -> 121 rows (QSA base 61), 48L -> 145 rows (QSA base 73).
    assert_eq!(gdn_qsa_slot_ptr_rows_ir(30, 10), 121);
    assert_eq!(gdn_qsa_slot_ptr_qsa_base_ir(30), 61);
    assert_eq!(gdn_qsa_slot_ptr_rows_ir(36, 12), 145);
    assert_eq!(gdn_qsa_slot_ptr_qsa_base_ir(36), 73);

    // Verify rollback metadata table: 40L -> 240 u64s, 48L -> 284 u64s.
    assert_eq!(gdn_qsa_rb_meta_len_ir(40, 10), 240);
    assert_eq!(gdn_qsa_rb_meta_len_ir(48, 12), 284);

    assert!(compressed_nvfp4_dims_valid_ir(
        8192,
        2048,
        8192 * 1024,
        8192 * 128
    ));
    assert!(!compressed_nvfp4_dims_valid_ir(
        8192,
        2048,
        8192 * 1024,
        8192 * 64
    ));
}

#[test]
fn agnes31_config_detection_and_layer_count() {
    let tmp =
        std::env::temp_dir().join(format!("leansonic_agnes31_cfg_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    // 1. Agnes-3.1-Flash (`model_type: agnes_moe`, `num_hidden_layers: 48`, `ple_layer_ids: [2]`).
    std::fs::write(
        tmp.join("config.json"),
        r#"{
  "model_type": "agnes_moe",
  "text_config": {
    "hidden_size": 2048,
    "num_hidden_layers": 48,
    "num_experts": 256,
    "ple_layer_ids": [2],
    "vocab_size": 248320
  }
}"#,
    )
    .unwrap();
    assert!(is_agnes_31_flash_dir(&tmp));
    assert!(is_qwen4_35b_dir(&tmp));
    assert_eq!(detect_q4_family_num_layers(&tmp), 48);

    // 2. Qwen4-35B-A3B (`40` layers, `model_type: qwen4_moe`) must NOT misclassify as Agnes-3.1-Flash.
    std::fs::write(
        tmp.join("config.json"),
        r#"{
  "model_type": "qwen4_moe",
  "text_config": {
    "hidden_size": 2048,
    "num_hidden_layers": 40,
    "num_experts": 256,
    "vocab_size": 248320
  }
}"#,
    )
    .unwrap();
    assert!(!is_agnes_31_flash_dir(&tmp));
    assert!(is_qwen4_35b_dir(&tmp));
    assert_eq!(detect_q4_family_num_layers(&tmp), Q4_LAYERS);

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn compressed_nvfp4_reciprocal_global_scale_dequant() {
    // 1 row x 16 cols (1 NVFP4 block):
    // FP4 E2M1 nibble 0x2 = +1.0, nibble 0xC = -2.0; packed byte = (hi << 4) | lo = 0xC2.
    let packed = [0xC2u8; 8];
    // FP8 E4M3 0x38 = 1.0 (exp=7, bias=7, mant=0).
    let scale_f8 = [0x38u8; 1];
    // compressed-tensors global_scale = 2.0 -> effective scale_2 = 1.0 / 2.0 = 0.5.
    let bf16 = dequant_compressed_nvfp4_to_bf16(1, 16, &packed, &scale_f8, 2.0)
        .expect("dequant 1x16 NVFP4 block");
    assert_eq!(bf16.len(), 16);
    for (col, &bits) in bf16.iter().enumerate() {
        let v = f32::from_bits((bits as u32) << 16);
        let expected = if col % 2 == 0 { 0.5f32 } else { -1.0f32 };
        assert!(
            (v - expected).abs() < 1e-6,
            "col={col}: got {v}, expected {expected}"
        );
    }
}

#[test]
fn agnes31_cloned_layer_dedup_1773_contracts_and_mutation_guards() {
    // 1. Lean 4 LowRustIR guard checks.
    assert!(can_alias_layer_weights_1773_ir(
        true, 20, 16, false, false, false, true
    ));
    assert!(can_alias_layer_weights_1773_ir(
        true, 27, 19, true, true, false, true
    ));
    // Must reject: dedup disabled, canon >= layer, GDN/QSA mismatch, PLE layer, non-exact bytes.
    assert!(!can_alias_layer_weights_1773_ir(
        false, 20, 16, false, false, false, true
    ));
    assert!(!can_alias_layer_weights_1773_ir(
        true, 16, 16, false, false, false, true
    ));
    assert!(!can_alias_layer_weights_1773_ir(
        true, 20, 19, false, true, false, true
    ));
    assert!(!can_alias_layer_weights_1773_ir(
        true, 1, 0, false, false, true, true
    ));
    assert!(!can_alias_layer_weights_1773_ir(
        true, 20, 16, false, false, false, false
    ));
    assert_eq!(dedup_effective_moe_layers_1773_ir(48, 40), 40);
    assert_eq!(dedup_effective_moe_layers_1773_ir(40, 40), 40);
    assert_eq!(dedup_effective_moe_layers_1773_ir(48, 0), 48);
    assert_eq!(dedup_effective_moe_layers_1773_ir(48, 99), 48);

    // 2. Synthetic 48L Agnes topology where layers 20..23 and 24..27 clone 16..19.
    let shape = [1024usize];
    let mut backing: Vec<Vec<u8>> = (0..48)
        .map(|l| {
            let src = if (20..28).contains(&l) {
                16 + (l - 16) % 4
            } else {
                l
            };
            vec![(src as u8).wrapping_mul(7).wrapping_add(3); 1024]
        })
        .collect();

    fn build_slices<'a>(bufs: &'a [Vec<u8>], shape: &'a [usize]) -> Vec<Vec<LayerTensorSlice<'a>>> {
        bufs.iter()
            .map(|b| {
                vec![(
                    "mlp.experts.down_proj.weight_packed",
                    "U8",
                    shape,
                    b.as_slice(),
                )]
            })
            .collect()
    }

    let slices = build_slices(&backing, &shape);
    let canon = compute_canonical_weight_layers_from_slices(&slices, Some(1), true);
    let unique = (0..48).filter(|&l| canon[l] == l).count();
    assert_eq!(unique, 40);
    assert_eq!(
        &canon[16..28],
        &[16, 17, 18, 19, 16, 17, 18, 19, 16, 17, 18, 19]
    );
    assert_eq!(canon[28], 28);
    assert_eq!(canon[47], 47);

    // 3. Disabled toggle must return strict identity 0..48.
    let canon_off = compute_canonical_weight_layers_from_slices(&slices, Some(1), false);
    assert_eq!(canon_off, (0..48).collect::<Vec<_>>());

    // 4. Planted 1-byte mutation in an interior byte (not covered by first/mid/last 64B Stage-1 sample!)
    //    MUST fail Stage-2 full byte comparison and NOT deduplicate layer 20.
    backing[20][200] ^= 0x01;
    let slices_mut = build_slices(&backing, &shape);
    let canon_mut = compute_canonical_weight_layers_from_slices(&slices_mut, Some(1), true);
    assert_eq!(canon_mut[20], 20, "1-byte interior mutation must not alias");
    assert_eq!(
        canon_mut[24], 16,
        "unmutated clone layer 24 still aliases 16"
    );
    let unique_mut = (0..48).filter(|&l| canon_mut[l] == l).count();
    assert_eq!(unique_mut, 41);

    // 5. PLE layer (l=1) must NEVER alias even if its payload matches layer 0.
    backing[1] = backing[0].clone();
    let slices_ple = build_slices(&backing, &shape);
    let canon_ple = compute_canonical_weight_layers_from_slices(&slices_ple, Some(1), true);
    assert_eq!(canon_ple[1], 1, "PLE layer must never be aliased");
}
