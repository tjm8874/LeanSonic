//! Issue `#1529` Milestone C: Plan A (`Muse-Glimmer-1.5`) & Plan B (`Dory2.0-4B`)
//! Composable `ModelBlueprint` Adapter LOC Budget (`<= 1,500 LOC`) & Zero-Cost Dispatch Verification.

use core::mem::size_of;
use std::path::PathBuf;

use leansonic_core::blocks::loop_gdp_gqa::LoopGdpGqaEngine;
use leansonic_core::blocks::swa_gqa_dense_nvfp4::SwaGqaDenseNvfp4Engine;
use leansonic_core::dory2_gpu::Dory2GpuEngine;
use leansonic_core::muse_glimmer_gpu::MuseGlimmerGpuEngine;

fn count_prod_loc_in_dir(dir: &std::path::Path) -> usize {
    let mut total = 0usize;
    for entry in std::fs::read_dir(dir).expect("read_dir") {
        let p = entry.expect("entry").path();
        if p.extension().and_then(|e| e.to_str()) != Some("rs") {
            continue;
        }
        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if name.ends_with("_tests.rs") || name == "sol_bench.rs" {
            continue;
        }
        let text = std::fs::read_to_string(&p).expect("read");
        for line in text.lines() {
            if line.trim() == "#[cfg(test)]" {
                break;
            }
            total += 1;
        }
    }
    total
}

#[test]
fn milestone_c_both_plan_a_and_plan_b_adapters_fit_under_1500_loc_and_zero_cost_layout() {
    // 1. Zero-cost `#[repr(transparent)]` static dispatch layout proof (+0 B struct overhead!)
    assert_eq!(
        size_of::<MuseGlimmerGpuEngine>(),
        size_of::<SwaGqaDenseNvfp4Engine>(),
        "Plan A MuseGlimmerGpuEngine must add 0 B over SwaGqaDenseNvfp4Engine"
    );
    assert_eq!(
        size_of::<Dory2GpuEngine>(),
        size_of::<LoopGdpGqaEngine>(),
        "Plan B Dory2GpuEngine must add 0 B over LoopGdpGqaEngine"
    );

    // 2. Model-specific production adapter LOC <= 1,500 LOC for BOTH Plan A & Plan B
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mg_prod_loc = count_prod_loc_in_dir(&root.join("src/muse_glimmer_gpu"));
    let dory2_prod_loc = count_prod_loc_in_dir(&root.join("src/dory2_gpu"));
    assert!(
        mg_prod_loc <= 1_500,
        "Plan A muse_glimmer_gpu prod LOC {mg_prod_loc} exceeds <= 1,500 LOC budget!"
    );
    assert!(
        dory2_prod_loc <= 1_500,
        "Plan B dory2_gpu prod LOC {dory2_prod_loc} exceeds <= 1,500 LOC budget!"
    );
}
