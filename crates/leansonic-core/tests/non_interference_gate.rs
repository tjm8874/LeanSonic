//! CI Gate 2 & Gate 3 Enforcement for `Issue #499`:
//! Cross-Model Non-Interference (`0` unclassified files, `0` cross-model edges) & Sound Regression Test Selection.

use std::path::PathBuf;

use leansonic_core::generated_non_interference::{
    ComponentId, ModelDomain, TestObligation, ALL_TEST_OBLIGATIONS,
};
use leansonic_core::non_interference::{
    audit_single_file_content, audit_workspace_non_interference, select_tests_for_paths,
};

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root")
        .to_path_buf()
}

#[test]
fn repo_has_zero_unclassified_files_and_zero_cross_model_edges() {
    let root = workspace_root();
    let report = audit_workspace_non_interference(&root).expect("scan workspace");
    assert!(
        report.scanned_files >= 170,
        "expected >= 170 audited source files, got {}",
        report.scanned_files
    );
    assert!(
        report.unclassified_files.is_empty(),
        "unclassified files found (add rule in ChangeImpactAndNonInterference.lean): {:?}",
        report.unclassified_files
    );
    assert!(
        report.unresolved_includes.is_empty(),
        "unresolved #include / import targets: {:?}",
        report.unresolved_includes
    );
    assert!(
        report.violations.is_empty(),
        "undeclared or cross-model dependency violations detected: {:#?}",
        report.violations
    );
    assert!(
        report.is_clean(),
        "workspace non-interference audit must be 100% clean"
    );
}

#[test]
fn counterexamples_rust_cuda_and_lean_cross_model_edges_fail_closed() {
    let root = workspace_root();

    // 1. Rust counterexample: `qwen4` importing `inkling2_gpu` MUST fail!
    let viol_rs_q4_ink2 = audit_single_file_content(
        &root,
        "crates/leansonic-core/src/qwen4_gpu.rs",
        "use crate::inkling2_gpu::Inkling2GpuEngine;\npub fn bad() {}\n",
    )
    .violations;
    assert_eq!(viol_rs_q4_ink2.len(), 1);
    assert_eq!(viol_rs_q4_ink2[0].from_domain, ModelDomain::Qwen4);
    assert_eq!(viol_rs_q4_ink2[0].to_domain, ModelDomain::Inkling2);

    // 2. Rust counterexample: `inkling2` importing `qwen38_engram` MUST fail!
    let viol_rs_ink2_q38 = audit_single_file_content(
        &root,
        "crates/leansonic-core/src/inkling2_mtp.rs",
        "use crate::qwen38_engram::GpuEngramEngine;\n",
    )
    .violations;
    assert_eq!(viol_rs_ink2_q38.len(), 1);
    assert_eq!(viol_rs_ink2_q38[0].from_domain, ModelDomain::Inkling2);
    assert_eq!(viol_rs_ink2_q38[0].to_domain, ModelDomain::Qwen38);

    // 3. Upward leak counterexample: `common` (`cuda_ffi.rs`) importing `qwen4_gpu` MUST fail!
    let viol_common_upward = audit_single_file_content(
        &root,
        "crates/leansonic-core/src/cuda_ffi.rs",
        "use crate::qwen4_gpu::Qwen4GpuEngine;\n",
    )
    .violations;
    assert_eq!(viol_common_upward.len(), 1);
    assert_eq!(
        viol_common_upward[0].from_component,
        ComponentId::CommonCore
    );
    assert_eq!(viol_common_upward[0].to_component, ComponentId::Qwen4Engine);

    // 4. CUDA `#include` counterexample: `kernels/qwen4_sm120.cu` including `include/ink2/01_helpers_and_decode.cuh` MUST fail!
    let viol_cu = audit_single_file_content(
        &root,
        "kernels/qwen4_sm120.cu",
        "#include \"include/leansonic_verified.cuh\"\n#include \"include/ink2/01_helpers_and_decode.cuh\"\n",
    )
    .violations;
    assert_eq!(viol_cu.len(), 1);
    assert_eq!(viol_cu[0].from_domain, ModelDomain::Qwen4);
    assert_eq!(viol_cu[0].to_domain, ModelDomain::Inkling2);

    // 5. Lean `import` counterexample: `Qwen4Dflash2Qsa.lean` importing `Ink2PrefillArena` MUST fail!
    let viol_lean = audit_single_file_content(
        &root,
        "spec/LeanSonic/Proofs/Qwen4Dflash2Qsa.lean",
        "import LeanSonic.Axioms\nimport LeanSonic.Proofs.Ink2PrefillArena\n",
    )
    .violations;
    assert_eq!(viol_lean.len(), 1);
    assert_eq!(viol_lean[0].from_domain, ModelDomain::Qwen4);
    assert_eq!(viol_lean[0].to_domain, ModelDomain::Inkling2);
}

#[test]
fn sound_test_selection_minimal_on_single_model_and_complete_on_common() {
    // 1. `Inkling-2`-only diff -> selects ONLY Inkling-2 + base obligations; Qwen3.8 & Qwen4 are 0-ULP non-interfering!
    let ink_plan = select_tests_for_paths(&[
        "kernels/include/ink2/03_moe_and_multiseq.cuh",
        "crates/leansonic-core/src/inkling2_gpu/decode.rs",
    ]);
    assert!(!ink_plan.fallback_all_models);
    assert_eq!(ink_plan.touched_domains, vec![ModelDomain::Inkling2]);
    assert_eq!(
        ink_plan.non_interfering_models,
        vec![ModelDomain::Qwen38, ModelDomain::Qwen4]
    );
    assert_eq!(
        ink_plan.selected_obligations,
        vec![
            TestObligation::LeanLakeBuild,
            TestObligation::EmitHeaderSync,
            TestObligation::CargoWorkspaceTest,
            TestObligation::Inkling2SassPtxas,
            TestObligation::Inkling2ZeroUlpMemcheck,
        ]
    );

    // 2. `Qwen4`-only diff -> selects ONLY Qwen4 + base obligations; Inkling-2 & Qwen3.8 are 0-ULP non-interfering!
    let q4_plan = select_tests_for_paths(&[
        "kernels/qwen4_sm120.cu",
        "crates/leansonic-core/src/qwen4_mtp.rs",
        "spec/LeanSonic/Proofs/Qwen4Dflash2Qsa.lean",
    ]);
    assert!(!q4_plan.fallback_all_models);
    assert_eq!(q4_plan.touched_domains, vec![ModelDomain::Qwen4]);
    assert_eq!(
        q4_plan.non_interfering_models,
        vec![ModelDomain::Inkling2, ModelDomain::Qwen38]
    );
    assert_eq!(
        q4_plan.selected_obligations,
        vec![
            TestObligation::LeanLakeBuild,
            TestObligation::EmitHeaderSync,
            TestObligation::CargoWorkspaceTest,
            TestObligation::Qwen4SassPtxas,
            TestObligation::Qwen4ZeroUlpMemcheck,
        ]
    );

    // 3. `Common` diff (`serving/mod.rs` or `cuda_ffi.rs`) -> falls back to ALL_TEST_OBLIGATIONS (`0` false negatives)!
    let common_plan = select_tests_for_paths(&[
        "crates/leansonic-core/src/qwen4_gpu.rs",
        "crates/leansonic-core/src/serving/mod.rs",
    ]);
    assert!(common_plan.fallback_all_models);
    assert!(common_plan.non_interfering_models.is_empty());
    assert_eq!(common_plan.selected_obligations, ALL_TEST_OBLIGATIONS);

    // 4. Unknown non-doc path (`ci/audit_sass.py`) -> fail-closed fallback to ALL_TEST_OBLIGATIONS!
    let ci_plan = select_tests_for_paths(&["ci/audit_sass.py"]);
    assert!(ci_plan.fallback_all_models);
    assert_eq!(ci_plan.selected_obligations, ALL_TEST_OBLIGATIONS);
}
