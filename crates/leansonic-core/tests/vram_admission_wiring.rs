//! Gate 2 integration tests for Issue #468 (Phase-2 VramAdmission runtime wiring).
//!
//! Verifies both:
//! 1. Static Proof–Runtime Gap guard: `solve_vram_plan`, `VramBudgetLedger`, and `grow_kv_step`
//!    are wired into production runtime paths (`inkling2_gpu/` and `qwen38_gpu/`).
//! 2. Serving glue & logit mask pipeline wiring guard (`serving/mod.rs` wires `GlueStageCursor`
//!    and `LogitMaskPipeline` in production).
//! 3. End-to-end admission & dynamic KV growth scenarios from #464 / #468:
//!    - 16 GB Display-occupied `multiseq C=16` Inkling-2 (no OOM)
//!    - 16 GB FLIST 3.5bpw Inkling-2 preserving `unembed_q8 = Vram` (`flist_headroom_preserves_vram_unembed`)
//!    - 32 GB RTX PRO 4500 Qwen3.8 FLIST 3.5bpw joint VRAM + HostPinned admission
//!    - Dynamic dense KV growth triggering elastic expert demotion and deterministic `ContextLimitReached`

use leansonic_core::vram_admission::{
    grow_kv_step, solve_vram_plan, AdmissionResult, GrowResult, KvMode, ModelFootprint,
    UnembedTier, VramBudgetLedger, VramState, FLIST_Q38_VRAM_RESERVE_BYTES,
};

const MIB: usize = leansonic_core::generated_spec::BYTES_PER_MIB;
const GIB: usize = 1024 * leansonic_core::generated_spec::BYTES_PER_MIB;

#[test]
fn runtime_files_wire_vram_admission_primitives_without_proof_runtime_gap() {
    let ink2 = concat!(
        include_str!("../src/inkling2_gpu/mod.rs"),
        include_str!("../src/inkling2_gpu/load.rs"),
    );
    let q38 = concat!(
        include_str!("../src/qwen38_gpu/mod.rs"),
        include_str!("../src/qwen38_gpu/load.rs"),
    );

    assert!(
        ink2.contains("vram_admission::solve_vram_plan"),
        "inkling2_gpu must call vram_admission::solve_vram_plan"
    );
    assert!(
        ink2.contains("vram_admission::VramBudgetLedger::new"),
        "inkling2_gpu must track expert allocations with VramBudgetLedger"
    );
    assert!(
        q38.contains("vram_admission::solve_vram_plan"),
        "qwen38_gpu must call vram_admission::solve_vram_plan"
    );
    assert!(
        q38.contains("vram_admission::VramBudgetLedger::new"),
        "qwen38_gpu must track expert allocations with VramBudgetLedger"
    );
    assert!(
        q38.contains("vram_admission::grow_kv_step"),
        "qwen38_gpu must call vram_admission::grow_kv_step on dynamic KV growth"
    );
    assert!(
        q38.contains("ContextLimitReached"),
        "qwen38_gpu must surface deterministic ContextLimitReached before CUDA OOM"
    );
}

#[test]
fn serving_runtime_wires_glue_stage_cursor_and_logit_mask_pipeline() {
    let serving_mod = include_str!("../src/serving/mod.rs");
    assert!(
        serving_mod.contains("GlueStageCursor::new()"),
        "serving/mod.rs must execute GlueStageCursor in production serving paths"
    );
    assert!(
        serving_mod.contains("LogitMaskPipeline {"),
        "serving/mod.rs must construct LogitMaskPipeline in production serving paths"
    );
    assert!(
        serving_mod.contains("LogitMaskPipeline::on_token_emitted("),
        "serving/mod.rs must advance LogitMaskPipeline state on emitted tokens"
    );
}

#[test]
fn refactored_gpu_submodules_stay_within_150kib_budget() {
    let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    for subdir in ["src/inkling2_gpu", "src/qwen38_gpu", "src/qwen4_gpu"] {
        let dir = manifest_dir.join(subdir);
        let mut count = 0usize;
        for entry in std::fs::read_dir(&dir).expect("read split gpu subdir") {
            let path = entry.expect("dir entry").path();
            if path.extension().and_then(|s| s.to_str()) == Some("rs") {
                count += 1;
                let len = std::fs::metadata(&path).expect("metadata").len();
                assert!(
                    len <= 150 * 1024,
                    "{} is {} bytes (> 150 KiB monolith budget)",
                    path.display(),
                    len
                );
            }
        }
        assert!(count >= 5, "{subdir} must contain split submodules");
    }
}

#[test]
fn scenario_16gb_display_occupied_multiseq_c16_admitted_within_free_vram() {
    // 16 GB GPU with ~459 MiB display/compositor occupancy -> ~15.1 GiB free
    let free_vram = 15 * GIB + 100 * MIB;
    let fp = ModelFootprint {
        fixed_weights_bytes: 2_600 * MIB,
        expert_layers: 24,
        bytes_per_expert_layer: 580 * MIB,
        unembed_bytes: 467 * MIB,
        cert_head_proxy_bytes: 257 * MIB,
        kv_bytes_per_token_fp16: 8 * 8 * 128 * 4,
        kv_bytes_per_token_int8: 8 * 8 * 128 * 2,
        kv_bytes_per_token_nvfp4: 0,
        basin_kv_bytes_per_seq: 128 * MIB,
        peak_scratch_bytes: 256 * MIB,
        reserve_bytes: 128 * MIB,
        is_flist: false,
    };
    match solve_vram_plan(free_vram, &fp, 512, 16, KvMode::DenseFp16) {
        AdmissionResult::Admitted(plan) => {
            assert_eq!(plan.resident_layers + plan.spilled_layers, fp.expert_layers);
            assert!(
                plan.total_used_bytes <= free_vram,
                "admitted plan {} must not exceed display-adjusted free VRAM {}",
                plan.total_used_bytes,
                free_vram
            );
            assert!(plan.resident_layers > 0 && plan.resident_layers < 24);
        }
        AdmissionResult::Rejected {
            min_required_bytes,
            free_vram_bytes,
        } => panic!(
            "16GB C=16 multiseq should be admitted with partial spill, got rejected: {min_required_bytes} > {free_vram_bytes}"
        ),
        AdmissionResult::UnsupportedKvMode(mode) => panic!("unexpected unsupported KV mode: {mode:?}"),
    }
}

#[test]
fn scenario_16gb_flist_preserves_vram_unembed_and_full_residency() {
    // 16 GB GPU with display occupancy -> ~15.1 GiB free, FLIST 16GB 3.5bpw @ 128K BasinKV
    let free_vram = 15 * GIB + 100 * MIB;
    let fp = ModelFootprint {
        fixed_weights_bytes: 2_600 * MIB,
        expert_layers: 24,
        bytes_per_expert_layer: 390 * MIB,
        unembed_bytes: 467 * MIB,
        cert_head_proxy_bytes: 257 * MIB,
        kv_bytes_per_token_fp16: 8 * 8 * 128 * 4,
        kv_bytes_per_token_int8: 8 * 8 * 128 * 2,
        kv_bytes_per_token_nvfp4: 0,
        basin_kv_bytes_per_seq: 128 * MIB,
        peak_scratch_bytes: 256 * MIB,
        reserve_bytes: 128 * MIB,
        is_flist: true,
    };
    match solve_vram_plan(free_vram, &fp, 131_072, 1, KvMode::BasinKv) {
        AdmissionResult::Admitted(plan) => {
            assert_eq!(plan.resident_layers, 24);
            assert_eq!(plan.spilled_layers, 0);
            assert_eq!(plan.unembed_tier, UnembedTier::Vram);
            assert!(plan.total_used_bytes <= free_vram);
        }
        AdmissionResult::Rejected { .. } | AdmissionResult::UnsupportedKvMode(_) => {
            panic!("16GB FLIST 128K BasinKV must be admitted with 24/24 VRAM and VRAM unembed")
        }
    }
}

#[test]
fn scenario_32gb_pro4500_qwen38_flist_admits_split_and_ledger_enforces_bound() {
    // 32 GB RTX PRO 4500 after dense weights: ~22 GiB free before 48 FLIST expert layers (~645 MiB/layer)
    let free_before_experts = 22 * GIB;
    let layer_bytes = 645 * MIB;
    let fp = ModelFootprint {
        fixed_weights_bytes: 0,
        expert_layers: 48,
        bytes_per_expert_layer: layer_bytes,
        unembed_bytes: 0,
        cert_head_proxy_bytes: 0,
        kv_bytes_per_token_fp16: 0,
        kv_bytes_per_token_int8: 0,
        kv_bytes_per_token_nvfp4: 0,
        basin_kv_bytes_per_seq: 0,
        peak_scratch_bytes: 0,
        reserve_bytes: FLIST_Q38_VRAM_RESERVE_BYTES,
        is_flist: true,
    };
    let plan = match solve_vram_plan(free_before_experts, &fp, 0, 1, KvMode::DenseFp16) {
        AdmissionResult::Admitted(p) => p,
        AdmissionResult::Rejected { .. } | AdmissionResult::UnsupportedKvMode(_) => {
            panic!("32GB PRO 4500 Qwen3.8 FLIST must be admitted with HostPinned spill")
        }
    };
    assert!(plan.resident_layers > 0 && plan.resident_layers < 48);
    assert_eq!(plan.resident_layers + plan.spilled_layers, 48);
    assert!(plan.total_used_bytes <= free_before_experts);

    let mut ledger =
        VramBudgetLedger::new(free_before_experts.saturating_sub(FLIST_Q38_VRAM_RESERVE_BYTES));
    let mut placed = 0usize;
    for _ in 0..48 {
        if placed < plan.resident_layers
            && ledger.try_reserve("q38_flist_layer", layer_bytes).is_ok()
        {
            placed += 1;
        }
    }
    assert_eq!(placed, plan.resident_layers);
    assert_eq!(
        ledger.budget_bytes(),
        free_before_experts.saturating_sub(FLIST_Q38_VRAM_RESERVE_BYTES)
    );
    assert_eq!(ledger.committed_bytes(), placed * layer_bytes);
    assert_eq!(
        ledger.remaining_bytes(),
        ledger.budget_bytes() - ledger.committed_bytes()
    );
    assert!(ledger.committed_bytes() <= ledger.budget_bytes());
}

#[test]
fn vram_budget_ledger_exact_getters_and_boundaries_1014() {
    // Gate 3 (#1014): Exact equality for initial budgets 0, 8, usize::MAX — catches any +1
    // budget/committed/remaining return-value drift even if extractor checks were bypassed.
    for &initial_budget in &[0usize, 8usize, usize::MAX] {
        let ledger = VramBudgetLedger::new(initial_budget);
        assert_eq!(ledger.budget_bytes(), initial_budget);
        assert_eq!(ledger.committed_bytes(), 0);
        assert_eq!(ledger.remaining_bytes(), initial_budget);
    }

    // Reserve / release exactness on budget = 8
    let mut l8 = VramBudgetLedger::new(8);
    assert!(l8.try_reserve("a", 3).is_ok());
    assert_eq!(l8.budget_bytes(), 8);
    assert_eq!(l8.committed_bytes(), 3);
    assert_eq!(l8.remaining_bytes(), 5);
    assert!(l8.try_reserve("overflow_budget", 6).is_err());
    assert_eq!(l8.committed_bytes(), 3);
    l8.release(2);
    assert_eq!(l8.committed_bytes(), 1);
    assert_eq!(l8.remaining_bytes(), 7);
    l8.release(10);
    assert_eq!(l8.committed_bytes(), 0);
    assert_eq!(l8.remaining_bytes(), 8);

    // Boundary exactness on budget = usize::MAX (checked_add overflow rejection)
    let mut lmax = VramBudgetLedger::new(usize::MAX);
    assert!(lmax.try_reserve("full", usize::MAX).is_ok());
    assert_eq!(lmax.budget_bytes(), usize::MAX);
    assert_eq!(lmax.committed_bytes(), usize::MAX);
    assert_eq!(lmax.remaining_bytes(), 0);
    assert!(lmax.try_reserve("plus_one", 1).is_err());
    lmax.release(1);
    assert_eq!(lmax.committed_bytes(), usize::MAX - 1);
    assert_eq!(lmax.remaining_bytes(), 1);
}

#[test]
fn scenario_dynamic_dense_kv_growth_demotes_elastically_then_returns_context_limit() {
    let mut state = VramState {
        resident_layers: 4,
        kv_cap_tokens: 4096,
        base_used_bytes: 128 * MIB,
        bytes_per_expert_layer: 645 * MIB,
        kv_bytes_per_token: 64 * 1024, // 64 KiB/tok -> 4096 tok = 256 MiB
        budget_bytes: 128 * MIB + 4 * 645 * MIB + 4096 * 64 * 1024,
    };

    // Growing by 8192 tokens (+512 MiB) demotes 1 resident layer (645 MiB freed) and succeeds.
    match grow_kv_step(state, 8192) {
        GrowResult::Ok {
            next,
            demoted_layers,
        } => {
            assert_eq!(demoted_layers, 1);
            assert_eq!(next.resident_layers, 3);
            assert_eq!(next.kv_cap_tokens, 12_288);
            assert!(next.used_bytes() <= next.budget_bytes);
            state = next;
        }
        GrowResult::ContextLimitReached { .. } => {
            panic!("first dense KV growth step should succeed via elastic expert demotion")
        }
    }

    // Requesting an impossible 1M-token jump must return deterministic ContextLimitReached.
    match grow_kv_step(state, 1_000_000) {
        GrowResult::ContextLimitReached { max_safe_ctx } => {
            assert!(max_safe_ctx >= state.kv_cap_tokens);
            assert!(
                state.base_used_bytes + max_safe_ctx * state.kv_bytes_per_token
                    <= state.budget_bytes
            );
        }
        GrowResult::Ok { .. } => {
            panic!("1M-token dense KV growth must be rejected deterministically")
        }
    }
}

#[test]
fn rust_to_lean_vram_refinement_extractor_and_saturation_boundaries_hold() {
    // Gate 2/3 (#637): verify deterministic Rust->Lean extractor self-test (planted wrapping_mul)
    // and zero-drift sync with `spec/LeanSonic/Generated/VramAdmissionRustModel.lean`.
    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();
    for flag in ["--self-test", "--check"] {
        let out = std::process::Command::new("python3")
            .arg(root.join("tools/extract_vram_refinement.py"))
            .arg(flag)
            .output()
            .expect("failed to execute tools/extract_vram_refinement.py");
        assert!(
            out.status.success(),
            "extract_vram_refinement.py {flag} failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    // Gate 3 (#637 I1 & I2): 3-way boundary differential test (Rust execution vs u64 saturating
    // lowered model vs unbounded u128 mathematical Nat spec).
    let fp = ModelFootprint {
        fixed_weights_bytes: 2 * GIB,
        expert_layers: 40,
        bytes_per_expert_layer: 256 * MIB,
        unembed_bytes: 512 * MIB,
        cert_head_proxy_bytes: 64 * MIB,
        kv_bytes_per_token_fp16: 65_536,
        kv_bytes_per_token_int8: 32_768,
        kv_bytes_per_token_nvfp4: 5_760,
        basin_kv_bytes_per_seq: 128 * MIB,
        peak_scratch_bytes: 512 * MIB,
        reserve_bytes: leansonic_core::vram_admission::DEFAULT_VRAM_RESERVE_BYTES,
        is_flist: false,
    };

    let test_cases: &[(usize, usize, KvMode)] = &[
        (0, 0, KvMode::DenseInt8),
        (1, 1, KvMode::DenseFp16),
        (131_072, 32, KvMode::DenseNvfp4),
        (1 << 24, 1 << 24, KvMode::DenseInt8), // exact 2^48 * 2^15 = 2^63 (< 2^64, I1)
        (1 << 25, 1 << 24, KvMode::DenseInt8), // exact 2^49 * 2^15 = 2^64 (overflow boundary, I2)
        (usize::MAX, 2, KvMode::DenseFp16),    // extreme saturation (I2)
        (1, usize::MAX, KvMode::BasinKv),      // BasinKv saturation (I2)
    ];

    for &(ctx, n_seqs, mode) in test_cases {
        let rust_val = fp.kv_footprint_bytes(ctx, n_seqs, mode);
        let nat_val: u128 = match mode {
            KvMode::DenseFp16 => {
                (ctx as u128) * (n_seqs as u128) * (fp.kv_bytes_per_token_fp16 as u128)
            }
            KvMode::DenseInt8 => {
                (ctx as u128) * (n_seqs as u128) * (fp.kv_bytes_per_token_int8 as u128)
            }
            KvMode::DenseNvfp4 => {
                (ctx as u128) * (n_seqs as u128) * (fp.kv_bytes_per_token_nvfp4 as u128)
            }
            KvMode::BasinKv => (n_seqs as u128) * (fp.basin_kv_bytes_per_seq as u128),
        };
        if nat_val <= usize::MAX as u128 {
            // I1: exact equality below 2^64
            assert_eq!(rust_val as u128, nat_val);
        } else {
            // I2a: deterministic saturation to usize::MAX
            assert_eq!(rust_val, usize::MAX);
            // I2b: physical GPU free VRAM (< usize::MAX) must NEVER admit a saturated KV plan
            let res = solve_vram_plan(72 * GIB, &fp, ctx, n_seqs, mode);
            assert!(
                matches!(res, AdmissionResult::Rejected { .. }),
                "saturated KV plan ({ctx}, {n_seqs}, {mode:?}) must be Rejected, got {res:?}"
            );
        }
    }
}
