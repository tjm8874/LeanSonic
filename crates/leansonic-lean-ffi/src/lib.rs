//! LeanSonic v3.0.0 Layer 1 — Static C-FFI Bridge to Lean 4.36.0 Verified Planners.
//!
//! - Default build (no features): delegates to Layer 2 (`leansonic_core::generated_low_ir`)
//!   with zero Lean toolchain requirement.
//! - `--features lean-ffi`: statically links `LeanSonic.Export.PlanFfi` and Lean 4.36.0's
//!   runtime archives (`libInit.a`, `libleanrt.a`, `libcadical.a`, `libgmp.a`, `libuv.a`,
//!   plus bundled `libc++.a` + `libc++abi.a` on Linux x86_64) with zero shared Lean libraries.

#[cfg(feature = "lean-ffi")]
use std::sync::OnceLock;

#[cfg(feature = "lean-ffi")]
extern "C" {
    fn leansonic_v3_ffi_init() -> i32;
    fn leansonic_v3_memory_plan_fits(
        free_vram: u64,
        free_ram: u64,
        vram_needed: u64,
        host_needed: u64,
        vram_reserve: u64,
        host_reserve: u64,
        is_unified: u8,
    ) -> u8;
    fn leansonic_v3_sm120_carveout_kib(total_smem_bytes: u64) -> u64;
    fn leansonic_v3_check_rtx_pro_5000_kernel(
        threads_per_cta: u64,
        raw_regs: u64,
        user_smem: u64,
        align_pad: u64,
        ctas_per_sm: u64,
        cluster_ctas: u64,
        min_l1_kib: u64,
    ) -> u8;
    fn leansonic_v3_check_rtx_pro_4500_kernel(
        threads_per_cta: u64,
        raw_regs: u64,
        user_smem: u64,
        align_pad: u64,
        ctas_per_sm: u64,
        cluster_ctas: u64,
        min_l1_kib: u64,
    ) -> u8;
    fn leansonic_v3_plan_q4_gemv_2560_packed(rows: u64, has_r2: u8) -> u64;
    fn leansonic_v3_plan_prefill_i8_gemm_packed(rows: u64, tokens: u64, min_tokens_128: u64)
        -> u64;
    fn leansonic_v3_select_moe_regime_packed(token_pairs: u64, min_mma_pairs: u64) -> u64;
    fn leansonic_v3_check_visit_op(
        visit_index: u64,
        expected_index: u64,
        physical_layer_id: u64,
        physical_layers: u64,
        top_k_experts: u64,
        num_experts: u64,
    ) -> u8;
    fn leansonic_v3_check_hybrid_state_pool(
        max_slots: u64,
        spec_win: u64,
        max_batch: u64,
        kv_align: u64,
        swa_win: u64,
        swa_ring: u64,
        rec_slots: u64,
        margin: u64,
    ) -> u8;
    fn leansonic_v3_vram_ledger_can_reserve(current_used: u64, delta: u64, budget: u64) -> u8;
    fn leansonic_v3_plan_q4_nvfp4_streamk_packed(m: u64, n_tot: u64, sm_count: u64) -> u64;
    fn leansonic_v3_plan_q4_bf16_tc_packed(m: u64, n: u64, min_tiles_128x128: u64) -> u64;
    fn leansonic_v3_rng_domain_key_scalar(subkey: u64) -> u64;
    fn leansonic_v3_rng_domain_key_gumbel(row: u64, vocab_id: u64) -> u64;
    fn leansonic_v3_splitmix64_from_lane_key(seed: u64, step: u64, lane_key: u64) -> u64;
    fn leansonic_v3_compile_plan_op_packed(model_id: u64, sm_count: u64, op_idx: u64) -> u64;
    fn leansonic_v3_verify_model_plan(model_id: u64, sm_count: u64) -> u8;
    fn leansonic_v3_verify_fault_injected_plan(fault_kind: u64) -> u8;
}

/// Initialize the statically-linked Lean 4.36.0 runtime once (no-op when `lean-ffi` is disabled).
pub fn init_lean_runtime() -> Result<(), &'static str> {
    #[cfg(feature = "lean-ffi")]
    {
        static INIT: OnceLock<i32> = OnceLock::new();
        let rc = *INIT.get_or_init(|| unsafe { leansonic_v3_ffi_init() });
        if rc == 0 {
            Ok(())
        } else {
            Err("leansonic_v3_ffi_init failed")
        }
    }
    #[cfg(not(feature = "lean-ffi"))]
    {
        Ok(())
    }
}

pub fn memory_plan_fits_layer1(
    free_vram: u64,
    free_ram: u64,
    vram_needed: u64,
    host_needed: u64,
    vram_reserve: u64,
    host_reserve: u64,
    is_unified: bool,
) -> bool {
    #[cfg(feature = "lean-ffi")]
    {
        init_lean_runtime().expect("Lean 4 runtime init");
        unsafe {
            leansonic_v3_memory_plan_fits(
                free_vram,
                free_ram,
                vram_needed,
                host_needed,
                vram_reserve,
                host_reserve,
                is_unified as u8,
            ) != 0
        }
    }
    #[cfg(not(feature = "lean-ffi"))]
    {
        leansonic_core::generated_low_ir::memory_plan_fits_ir(
            free_vram,
            free_ram,
            vram_needed,
            host_needed,
            vram_reserve,
            host_reserve,
            is_unified,
        )
    }
}

pub fn sm120_carveout_kib_layer1(total_smem_bytes: u64) -> u64 {
    #[cfg(feature = "lean-ffi")]
    {
        init_lean_runtime().expect("Lean 4 runtime init");
        unsafe { leansonic_v3_sm120_carveout_kib(total_smem_bytes) }
    }
    #[cfg(not(feature = "lean-ffi"))]
    {
        leansonic_core::generated_low_ir::sm120_carveout_kib_ir(total_smem_bytes)
    }
}

pub fn check_rtx_pro_5000_kernel_layer1(
    threads_per_cta: u64,
    raw_regs: u64,
    user_smem: u64,
    align_pad: u64,
    ctas_per_sm: u64,
    cluster_ctas: u64,
    min_l1_kib: u64,
) -> bool {
    #[cfg(feature = "lean-ffi")]
    {
        init_lean_runtime().expect("Lean 4 runtime init");
        unsafe {
            leansonic_v3_check_rtx_pro_5000_kernel(
                threads_per_cta,
                raw_regs,
                user_smem,
                align_pad,
                ctas_per_sm,
                cluster_ctas,
                min_l1_kib,
            ) != 0
        }
    }
    #[cfg(not(feature = "lean-ffi"))]
    {
        leansonic_core::generated_low_ir::check_rtx_pro_5000_kernel_ir(
            threads_per_cta,
            raw_regs,
            user_smem,
            align_pad,
            ctas_per_sm,
            cluster_ctas,
            min_l1_kib,
        )
    }
}

pub fn check_rtx_pro_4500_kernel_layer1(
    threads_per_cta: u64,
    raw_regs: u64,
    user_smem: u64,
    align_pad: u64,
    ctas_per_sm: u64,
    cluster_ctas: u64,
    min_l1_kib: u64,
) -> bool {
    #[cfg(feature = "lean-ffi")]
    {
        init_lean_runtime().expect("Lean 4 runtime init");
        unsafe {
            leansonic_v3_check_rtx_pro_4500_kernel(
                threads_per_cta,
                raw_regs,
                user_smem,
                align_pad,
                ctas_per_sm,
                cluster_ctas,
                min_l1_kib,
            ) != 0
        }
    }
    #[cfg(not(feature = "lean-ffi"))]
    {
        leansonic_core::generated_low_ir::check_rtx_pro_4500_kernel_ir(
            threads_per_cta,
            raw_regs,
            user_smem,
            align_pad,
            ctas_per_sm,
            cluster_ctas,
            min_l1_kib,
        )
    }
}

pub fn plan_q4_gemv_2560_packed_layer1(rows: u64, has_r2: bool) -> u64 {
    #[cfg(feature = "lean-ffi")]
    {
        init_lean_runtime().expect("Lean 4 runtime init");
        unsafe { leansonic_v3_plan_q4_gemv_2560_packed(rows, has_r2 as u8) }
    }
    #[cfg(not(feature = "lean-ffi"))]
    {
        leansonic_core::generated_low_ir::plan_q4_gemv_2560_packed_ir(rows, has_r2)
    }
}

pub fn plan_prefill_i8_gemm_packed_layer1(rows: u64, tokens: u64, min_tokens_128: u64) -> u64 {
    #[cfg(feature = "lean-ffi")]
    {
        init_lean_runtime().expect("Lean 4 runtime init");
        unsafe { leansonic_v3_plan_prefill_i8_gemm_packed(rows, tokens, min_tokens_128) }
    }
    #[cfg(not(feature = "lean-ffi"))]
    {
        leansonic_core::generated_low_ir::plan_prefill_i8_gemm_packed_ir(
            rows,
            tokens,
            min_tokens_128,
        )
    }
}

pub fn select_moe_regime_packed_layer1(token_pairs: u64, min_mma_pairs: u64) -> u64 {
    #[cfg(feature = "lean-ffi")]
    {
        init_lean_runtime().expect("Lean 4 runtime init");
        unsafe { leansonic_v3_select_moe_regime_packed(token_pairs, min_mma_pairs) }
    }
    #[cfg(not(feature = "lean-ffi"))]
    {
        leansonic_core::generated_low_ir::select_moe_regime_packed_ir(token_pairs, min_mma_pairs)
    }
}

pub fn check_visit_op_layer1(
    visit_index: u64,
    expected_index: u64,
    physical_layer_id: u64,
    physical_layers: u64,
    top_k_experts: u64,
    num_experts: u64,
) -> bool {
    #[cfg(feature = "lean-ffi")]
    {
        init_lean_runtime().expect("Lean 4 runtime init");
        unsafe {
            leansonic_v3_check_visit_op(
                visit_index,
                expected_index,
                physical_layer_id,
                physical_layers,
                top_k_experts,
                num_experts,
            ) != 0
        }
    }
    #[cfg(not(feature = "lean-ffi"))]
    {
        leansonic_core::generated_low_ir::check_visit_op_ir(
            visit_index,
            expected_index,
            physical_layer_id,
            physical_layers,
            top_k_experts,
            num_experts,
        )
    }
}

#[allow(clippy::too_many_arguments)]
pub fn check_hybrid_state_pool_layer1(
    max_slots: u64,
    spec_win: u64,
    max_batch: u64,
    kv_align: u64,
    swa_win: u64,
    swa_ring: u64,
    rec_slots: u64,
    margin: u64,
) -> bool {
    #[cfg(feature = "lean-ffi")]
    {
        init_lean_runtime().expect("Lean 4 runtime init");
        unsafe {
            leansonic_v3_check_hybrid_state_pool(
                max_slots, spec_win, max_batch, kv_align, swa_win, swa_ring, rec_slots, margin,
            ) != 0
        }
    }
    #[cfg(not(feature = "lean-ffi"))]
    {
        leansonic_core::generated_low_ir::check_hybrid_state_pool_ir(
            max_slots, spec_win, max_batch, kv_align, swa_win, swa_ring, rec_slots, margin,
        )
    }
}

pub fn vram_ledger_can_reserve_layer1(current_used: u64, delta: u64, budget: u64) -> bool {
    #[cfg(feature = "lean-ffi")]
    {
        init_lean_runtime().expect("Lean 4 runtime init");
        unsafe { leansonic_v3_vram_ledger_can_reserve(current_used, delta, budget) != 0 }
    }
    #[cfg(not(feature = "lean-ffi"))]
    {
        leansonic_core::generated_low_ir::vram_ledger_can_reserve_ir(current_used, delta, budget)
    }
}

pub fn plan_q4_nvfp4_streamk_packed_layer1(m: u64, n_tot: u64, sm_count: u64) -> u64 {
    #[cfg(feature = "lean-ffi")]
    {
        init_lean_runtime().expect("Lean 4 runtime init");
        unsafe { leansonic_v3_plan_q4_nvfp4_streamk_packed(m, n_tot, sm_count) }
    }
    #[cfg(not(feature = "lean-ffi"))]
    {
        leansonic_core::generated_low_ir::plan_q4_nvfp4_streamk_packed_ir(m, n_tot, sm_count)
    }
}

pub fn plan_q4_bf16_tc_packed_layer1(m: u64, n: u64, min_tiles_128x128: u64) -> u64 {
    #[cfg(feature = "lean-ffi")]
    {
        init_lean_runtime().expect("Lean 4 runtime init");
        unsafe { leansonic_v3_plan_q4_bf16_tc_packed(m, n, min_tiles_128x128) }
    }
    #[cfg(not(feature = "lean-ffi"))]
    {
        leansonic_core::generated_low_ir::plan_q4_bf16_tc_packed_ir(m, n, min_tiles_128x128)
    }
}

pub fn rng_domain_key_scalar_layer1(subkey: u64) -> u64 {
    #[cfg(feature = "lean-ffi")]
    {
        init_lean_runtime().expect("Lean 4 runtime init");
        unsafe { leansonic_v3_rng_domain_key_scalar(subkey) }
    }
    #[cfg(not(feature = "lean-ffi"))]
    {
        leansonic_core::generated_low_ir::rng_domain_key_scalar_ir(subkey)
    }
}

pub fn rng_domain_key_gumbel_layer1(row: u64, vocab_id: u64) -> u64 {
    #[cfg(feature = "lean-ffi")]
    {
        init_lean_runtime().expect("Lean 4 runtime init");
        unsafe { leansonic_v3_rng_domain_key_gumbel(row, vocab_id) }
    }
    #[cfg(not(feature = "lean-ffi"))]
    {
        leansonic_core::generated_low_ir::rng_domain_key_gumbel_ir(row, vocab_id)
    }
}

pub fn splitmix64_from_lane_key_layer1(seed: u64, step: u64, lane_key: u64) -> u64 {
    #[cfg(feature = "lean-ffi")]
    {
        init_lean_runtime().expect("Lean 4 runtime init");
        unsafe { leansonic_v3_splitmix64_from_lane_key(seed, step, lane_key) }
    }
    #[cfg(not(feature = "lean-ffi"))]
    {
        leansonic_core::generated_low_ir::splitmix64_from_lane_key_ir(seed, step, lane_key)
    }
}

/// Layer 1 `Core/PlanIR.lean` bytecode instruction fetch (`0` = invalid or EOF).
/// Requires `--features lean-ffi` to invoke Lean directly; returns `None` when disabled.
pub fn compile_plan_op_packed_layer1(model_id: u64, sm_count: u64, op_idx: u64) -> Option<u64> {
    #[cfg(feature = "lean-ffi")]
    {
        init_lean_runtime().expect("Lean 4 runtime init");
        let w = unsafe { leansonic_v3_compile_plan_op_packed(model_id, sm_count, op_idx) };
        if w == 0 {
            None
        } else {
            Some(w)
        }
    }
    #[cfg(not(feature = "lean-ffi"))]
    {
        let _ = (model_id, sm_count, op_idx);
        None
    }
}

/// Layer 1 `Core/PlanIR.lean` causal DAG + launch-bounds verifier for compiled model plans.
pub fn verify_model_plan_layer1(model_id: u64, sm_count: u64) -> Option<bool> {
    #[cfg(feature = "lean-ffi")]
    {
        init_lean_runtime().expect("Lean 4 runtime init");
        Some(unsafe { leansonic_v3_verify_model_plan(model_id, sm_count) != 0 })
    }
    #[cfg(not(feature = "lean-ffi"))]
    {
        let _ = (model_id, sm_count);
        None
    }
}

/// Layer 1 Red-Control verifier: executes Lean's `verifyFaultInjectedPlan(fault_kind)` directly.
pub fn verify_fault_injected_plan_layer1(fault_kind: u64) -> Option<bool> {
    #[cfg(feature = "lean-ffi")]
    {
        init_lean_runtime().expect("Lean 4 runtime init");
        Some(unsafe { leansonic_v3_verify_fault_injected_plan(fault_kind) != 0 })
    }
    #[cfg(not(feature = "lean-ffi"))]
    {
        let _ = fault_kind;
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use leansonic_core::generated_low_ir::{
        check_hybrid_state_pool_ir, check_rtx_pro_4500_kernel_ir, check_rtx_pro_5000_kernel_ir,
        check_visit_op_ir, memory_plan_fits_ir, plan_prefill_i8_gemm_packed_ir,
        plan_q4_bf16_tc_packed_ir, plan_q4_gemv_2560_packed_ir, plan_q4_nvfp4_streamk_packed_ir,
        rng_domain_key_gumbel_ir, rng_domain_key_scalar_ir, select_moe_regime_packed_ir,
        sm120_carveout_kib_ir, splitmix64_from_lane_key_ir, vram_ledger_can_reserve_ir,
    };
    use leansonic_core::generated_sku_portability::MemoryTopology;
    use leansonic_core::generated_spec::{
        rng_domain_key_gumbel_ssot, rng_domain_key_scalar_ssot, splitmix64_from_lane_key_ssot,
        RNG_DOMAIN_KEY_VECTORS_907,
    };
    use leansonic_core::vram_admission::{memory_plan_fits, VramBudgetLedger};

    #[test]
    fn layer1_matches_layer2_and_legacy_rust_across_all_10_v3_functions() {
        init_lean_runtime().expect("init ok");

        // 1. 3-way parity: Layer 1 Lean == Layer 2 LowRustIR == vram_admission::memory_plan_fits
        let vals = [0u64, 1, 2, 1 << 32, 1 << 63, u64::MAX - 1, u64::MAX];
        for &fv in &vals {
            for &fr in &vals {
                for &vn in &[0u64, 1, u64::MAX - 1, u64::MAX] {
                    for &hn in &[0u64, 1, u64::MAX] {
                        for &uni in &[false, true] {
                            let l1 = memory_plan_fits_layer1(fv, fr, vn, hn, 512, 512, uni);
                            let l2 = memory_plan_fits_ir(fv, fr, vn, hn, 512, 512, uni);
                            let topo = if uni {
                                MemoryTopology::UnifiedMemory
                            } else {
                                MemoryTopology::DiscreteVram
                            };
                            let legacy = memory_plan_fits(
                                fv as usize,
                                fr as usize,
                                vn as usize,
                                hn as usize,
                                512,
                                512,
                                topo,
                            );
                            assert_eq!(l1, l2);
                            assert_eq!(l2, legacy);
                        }
                    }
                }
            }
        }

        // 2. sm120_carveout_kib
        for &b in &[
            0u64,
            1,
            8192,
            8193,
            16384,
            32768,
            65536,
            65537,
            102400,
            102401,
            u64::MAX,
        ] {
            assert_eq!(sm120_carveout_kib_layer1(b), sm120_carveout_kib_ir(b));
        }

        // 3 & 4. RTX PRO 5000 & RTX PRO 4500 kernel checks (24 allowed, 25/32 rejected, Prefill TC valid)
        for &c in &[0u64, 1, 5, 6, 24, 25, 32, 33] {
            for &t in &[0u64, 32, 256, 512, 1024, 1056] {
                for &l1_req in &[0u64, 28, 64] {
                    assert_eq!(
                        check_rtx_pro_5000_kernel_layer1(t, 48, 11520, 0, c, 1, l1_req),
                        check_rtx_pro_5000_kernel_ir(t, 48, 11520, 0, c, 1, l1_req)
                    );
                    assert_eq!(
                        check_rtx_pro_4500_kernel_layer1(t, 120, 52224, 0, c, 1, l1_req),
                        check_rtx_pro_4500_kernel_ir(t, 120, 52224, 0, c, 1, l1_req)
                    );
                }
            }
        }
        assert!(check_rtx_pro_5000_kernel_layer1(
            512, 120, 52224, 0, 1, 1, 64
        ));
        assert!(check_rtx_pro_4500_kernel_layer1(
            512, 120, 52224, 0, 1, 1, 64
        ));
        assert!(check_rtx_pro_4500_kernel_layer1(32, 8, 0, 0, 24, 1, 0));
        assert!(!check_rtx_pro_4500_kernel_layer1(32, 8, 0, 0, 25, 1, 0));

        // 5. Q4 GEMV launch plan
        for &rows in &[
            0u64,
            1,
            8,
            16,
            53,
            16480,
            524280,
            524281,
            1048560,
            1048561,
            u64::MAX,
        ] {
            for &r2 in &[false, true] {
                assert_eq!(
                    plan_q4_gemv_2560_packed_layer1(rows, r2),
                    plan_q4_gemv_2560_packed_ir(rows, r2)
                );
            }
        }

        // 6. Prefill INT8 Tensor Core 2D launch plan (128x128 vs 64x128 + SMEM opt-in)
        for &rows in &[0u64, 1, 320, 324, 4096, 16480, 65535 * 128 + 1] {
            for &tokens in &[0u64, 1, 64, 1024, 2559, 2560, 4096, 65535 * 128 + 1] {
                assert_eq!(
                    plan_prefill_i8_gemm_packed_layer1(rows, tokens, 2560),
                    plan_prefill_i8_gemm_packed_ir(rows, tokens, 2560)
                );
            }
        }

        // 7. MoE dual-regime selector
        for &pairs in &[0u64, 1, 127, 128, 129, 2048] {
            assert_eq!(
                select_moe_regime_packed_layer1(pairs, 128),
                select_moe_regime_packed_ir(pairs, 128)
            );
        }

        // 8. VisitOp schedule check
        for &vi in &[0u64, 1, 47] {
            for &ei in &[0u64, 1] {
                for &pl in &[0u64, 23, 24] {
                    for &tk in &[0u64, 8, 129] {
                        assert_eq!(
                            check_visit_op_layer1(vi, ei, pl, 24, tk, 128),
                            check_visit_op_ir(vi, ei, pl, 24, tk, 128)
                        );
                    }
                }
            }
        }

        // 9. HybridStatePool policy check
        assert!(check_hybrid_state_pool_layer1(
            64, 16, 64, 64, 1024, 1088, 1088, 5
        ));
        assert_eq!(
            check_hybrid_state_pool_layer1(64, 16, 64, 64, 1024, 1088, 1088, 5),
            check_hybrid_state_pool_ir(64, 16, 64, 64, 1024, 1088, 1088, 5)
        );
        assert!(!check_hybrid_state_pool_layer1(
            64, 8, 64, 64, 1024, 1088, 1088, 5
        ));
        assert_eq!(
            check_hybrid_state_pool_layer1(64, 8, 64, 64, 1024, 1088, 1088, 5),
            check_hybrid_state_pool_ir(64, 8, 64, 64, 1024, 1088, 1088, 5)
        );

        // 10. 3-way parity: VRAM ledger reservation (kills u64::MAX saturation bug #761)
        for &budget in &[0u64, 1024, u64::MAX] {
            for &used in &[0u64, 512, 1024, u64::MAX] {
                for &delta in &[0u64, 1, 512, 513, u64::MAX] {
                    let l1 = vram_ledger_can_reserve_layer1(used, delta, budget);
                    let l2 = vram_ledger_can_reserve_ir(used, delta, budget);
                    assert_eq!(l1, l2);
                    if used <= budget {
                        let mut ledger = VramBudgetLedger::new(budget as usize);
                        if used > 0 {
                            ledger.try_reserve("init", used as usize).unwrap();
                        }
                        assert_eq!(l2, ledger.try_reserve("probe", delta as usize).is_ok());
                    }
                }
            }
        }

        // 11. Qwen4 NVFP4 Stream-K planner (Pro 5000 = 110 SMs, Pro 4500 = 82 SMs, faults = 0)
        for &m in &[0u64, 1, 64, 128, 4096] {
            for &n_tot in &[0u64, 100, 128, 256, 4096] {
                for &sm in &[0u64, 82, 110, 65_536] {
                    assert_eq!(
                        plan_q4_nvfp4_streamk_packed_layer1(m, n_tot, sm),
                        plan_q4_nvfp4_streamk_packed_ir(m, n_tot, sm)
                    );
                }
            }
        }

        // 12. Qwen4 BF16 TC 2D planner (128x128 vs 64x128)
        for &m in &[0u64, 1, 64, 95, 96, 128, 4096, 65_536 * 128] {
            for &n in &[0u64, 100, 128, 4096] {
                assert_eq!(
                    plan_q4_bf16_tc_packed_layer1(m, n, 110),
                    plan_q4_bf16_tc_packed_ir(m, n, 110)
                );
            }
        }

        // 13-15. 3-way parity: Layer 1 Lean == Layer 2 LowRustIR == generated_spec RNG (#907)
        for &(is_gumbel, arg0, arg1, expected) in &RNG_DOMAIN_KEY_VECTORS_907 {
            if is_gumbel {
                let l1 = rng_domain_key_gumbel_layer1(arg0, arg1);
                let l2 = rng_domain_key_gumbel_ir(arg0, arg1);
                let ssot = rng_domain_key_gumbel_ssot(arg0 as u32, arg1 as u32);
                assert_eq!(l1, expected);
                assert_eq!(l2, expected);
                assert_eq!(ssot, expected);
            } else {
                let l1 = rng_domain_key_scalar_layer1(arg0);
                let l2 = rng_domain_key_scalar_ir(arg0);
                let ssot = rng_domain_key_scalar_ssot(arg0);
                assert_eq!(l1, expected);
                assert_eq!(l2, expected);
                assert_eq!(ssot, expected);
            }
        }
        for &seed in &[0u64, 42, 0xDEAD_BEEF_CAFE_BABE, u64::MAX] {
            for &step in &[0u64, 1, 17, u64::MAX] {
                let k_scalar = rng_domain_key_scalar_layer1(1);
                let k_gumbel = rng_domain_key_gumbel_layer1(0, 1);
                assert_ne!(k_scalar, k_gumbel);
                let s1 = splitmix64_from_lane_key_layer1(seed, step, k_scalar);
                let s2 = splitmix64_from_lane_key_ir(seed, step, k_scalar);
                let s3 = splitmix64_from_lane_key_ssot(seed, step, k_scalar);
                assert_eq!(s1, s2);
                assert_eq!(s2, s3);
                let g1 = splitmix64_from_lane_key_layer1(seed, step, k_gumbel);
                let g2 = splitmix64_from_lane_key_ir(seed, step, k_gumbel);
                let g3 = splitmix64_from_lane_key_ssot(seed, step, k_gumbel);
                assert_eq!(g1, g2);
                assert_eq!(g2, g3);
                assert_ne!(s1, g1);
            }
        }

        // 16-18. Layer 1 PlanIR compiled schedule verification + Red-Control planted faults
        #[cfg(feature = "lean-ffi")]
        {
            assert_eq!(verify_model_plan_layer1(0, 110), Some(true));
            assert_eq!(verify_model_plan_layer1(0, 82), Some(true));
            assert_eq!(verify_model_plan_layer1(1, 110), Some(true));
            assert_eq!(verify_model_plan_layer1(1, 82), Some(true));
            assert_eq!(verify_model_plan_layer1(0, 0), Some(false));
            assert_eq!(verify_model_plan_layer1(2, 110), Some(false));

            // Fetch compiled Qwen4 Stream-K op (index 2) for Pro 5000 & Pro 4500
            let op5000 = compile_plan_op_packed_layer1(1, 110, 2).expect("op 2 exists");
            assert_eq!(op5000 & 0xF, 2); // PlanOpKind::prefillNvfp4StreamK
            assert_eq!((op5000 >> 24) & 0xFFFF, 110);
            assert_eq!((op5000 >> 40) & 0x3FF, 256);
            assert_eq!((op5000 >> 50) & 1, 1);

            let op4500 = compile_plan_op_packed_layer1(1, 82, 2).expect("op 2 exists");
            assert_eq!(op4500 & 0xF, 2);
            assert_eq!((op4500 >> 24) & 0xFFFF, 82);
            assert_eq!(compile_plan_op_packed_layer1(1, 110, 99), None);

            // Red-Control: all 4 planted-fault plans rejected by Lean's causal verifier
            for fault_kind in 0..4 {
                assert_eq!(verify_fault_injected_plan_layer1(fault_kind), Some(false));
            }
        }
    }
}
