//! Issue `#1529` Milestone B: Full Composable Block Catalog, Lean 4 `ModelBlueprint` IR
//! Soundness, NVRTC Block Header Expansion & Negative Controls.

use leansonic_core::blueprint_engine::{
    dory2_blueprint_descriptor, muse_glimmer_blueprint_descriptor, BlueprintEngine,
};
use leansonic_core::common_cuda::inline_common_cuda;
use leansonic_core::generated_low_ir::{
    blueprint_cliff_admit_1529_ir, blueprint_layer_dim_ok_1529_ir, blueprint_rollback_pos_1529_ir,
    blueprint_vram_admit_1529_ir,
};

#[test]
fn milestone_b_all_13_block_cuda_headers_expand_cleanly() {
    let sample = r#"
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
typedef int int32_t;
#include "blocks/mixer/gdn_sm120.cuh"
#include "blocks/mixer/gdp_sm120.cuh"
#include "blocks/mixer/qsa_sm120.cuh"
#include "blocks/mixer/dsa_sm120.cuh"
#include "blocks/mixer/swa_sm120.cuh"
#include "blocks/mixer/gqa_full_sm120.cuh"
#include "blocks/ffn/routed_moe_sm120.cuh"
#include "blocks/ffn/dense_swiglu_sm120.cuh"
#include "blocks/residual/hc_sm120.cuh"
#include "blocks/residual/wide_res_sm120.cuh"
#include "blocks/residual/loop_sm120.cuh"
#include "blocks/spec/mtp_sm120.cuh"
"#;
    let expanded = inline_common_cuda(sample);
    assert!(!expanded.contains("#include \""));
    for ns in [
        "namespace leansonic::blocks::gdn",
        "namespace leansonic::blocks::gdp",
        "namespace leansonic::blocks::qsa",
        "namespace leansonic::blocks::dsa",
        "namespace leansonic::blocks::swa",
        "namespace leansonic::blocks::gqa_full",
        "namespace leansonic::blocks::moe",
        "namespace leansonic::blocks::dense",
        "namespace leansonic::blocks::residual::hc",
        "namespace leansonic::blocks::residual::wide_res",
        "namespace leansonic::blocks::residual::loop",
        "namespace leansonic::blocks::mtp",
    ] {
        assert!(
            expanded.contains(ns),
            "missing {ns} after inline_common_cuda"
        );
    }
}

#[test]
fn milestone_b_lean_ir_validators_and_negative_controls() {
    // Blackwell SMEM & grid.y cliff boundaries
    assert!(blueprint_cliff_admit_1529_ir(31_744, 64));
    assert!(blueprint_cliff_admit_1529_ir(65_536, 65_535));
    assert!(!blueprint_cliff_admit_1529_ir(65_537, 64));
    assert!(!blueprint_cliff_admit_1529_ir(16_384, 65_536));

    // Layer dim & rollback inverse
    assert!(blueprint_layer_dim_ok_1529_ir(6656, 6656, 6656));
    assert!(!blueprint_layer_dim_ok_1529_ir(4096, 6656, 6656));
    assert!(!blueprint_layer_dim_ok_1529_ir(0, 0, 0));
    assert_eq!(blueprint_rollback_pos_1529_ir(100 + 16, 16), 100);
    assert_eq!(blueprint_rollback_pos_1529_ir(10, 99), 0);

    // VRAM admission
    assert!(blueprint_vram_admit_1529_ir(
        4_617_089_843,
        64 * 1024 * 1024,
        4,
        16 * 1024 * 1024 * 1024
    ));
    assert!(!blueprint_vram_admit_1529_ir(
        17_287_243_366,
        1024 * 1024,
        1,
        1024
    ));

    // BlueprintEngine construction for both Plan A (Muse-Glimmer) and Plan B (Dory2)
    let mg = BlueprintEngine::<usize>::new(
        muse_glimmer_blueprint_descriptor(1, 4096, true).unwrap(),
        32 * 1024 * 1024 * 1024,
        8,
    )
    .unwrap();
    assert_eq!(mg.layers.len(), 52);

    let dory = BlueprintEngine::<usize>::new(
        dory2_blueprint_descriptor(4, 4096).unwrap(),
        16 * 1024 * 1024 * 1024,
        8,
    )
    .unwrap();
    assert_eq!(dory.layers.len(), 52);
}
