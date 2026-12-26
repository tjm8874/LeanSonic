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
    fn leansonic_v3_plan_q4_w8a8_fp8_streamk_packed(
        m: u64,
        n_tot: u64,
        split_k: u64,
        sm_count: u64,
        is_fp8: u8,
    ) -> u64;
    fn leansonic_v3_plan_q4_qsa_flash_attn_packed(b_tokens: u64) -> u64;
    fn leansonic_v3_shortlist_bound_k_sup(k_sup: u64, support_len: u64) -> u64;
    fn leansonic_v3_classify_batch_slot_masks_924(
        any_bitset: u8,
        forbid_count: u64,
        active_count: u64,
    ) -> u64;
    fn leansonic_v3_forbid_chunk_row_slot_idx_924(
        chunk_off: u64,
        local_row: u64,
        m_per: u64,
    ) -> u64;
    fn leansonic_v3_cert_head_chunk_full_mask_924(sub_rows: u64) -> u64;
    fn leansonic_v3_cert_head_mixed_chunk_dispatch_924(row_mask: u64, sub_rows: u64) -> u64;
    fn leansonic_v3_forbid_mask_row_active_924(row_mask: u64, local_row: u64, sub_rows: u64) -> u8;
    fn leansonic_v3_dflash2_partial_suffix_dispatch_923(
        c_active: u64,
        u_miss: u64,
        max_u_compact: u64,
    ) -> u64;
    fn leansonic_v3_adaptive_suffix_burst_k_928(
        match_len: u64,
        min_match: u64,
        max_burst_k: u64,
        c_slots: u64,
        max_c: u64,
    ) -> u64;
    fn leansonic_v3_q4_suffix_arm_valid_928(
        enabled: u8,
        slot: u64,
        src_pos: u64,
        anchored_n: u64,
    ) -> u8;
    fn leansonic_v3_q4_suffix_peek_bounds_928(
        enabled: u8,
        slot: u64,
        src_pos: u64,
        match_len: u64,
        anchored_n: u64,
        history_len: u64,
        max_k: u64,
    ) -> u64;
    fn leansonic_v3_plan_q4_bf16_dense_qsa_931(
        kv_mode: u64,
        sel_ptr: u64,
        start_pos: u64,
        b_tokens: u64,
        sm_maj: u64,
    ) -> u64;
    fn leansonic_v3_plan_df2_wide_gemm_929(
        rows: u64,
        cols: u64,
        c: u64,
        slices: u64,
        min_wide_c: u64,
    ) -> u64;
    fn leansonic_v3_plan_q4_gdn_wy_scan_v310(sm_count: u64) -> u64;
    fn leansonic_v3_kernel_lower_bound_ns_v320(
        bytes_moved: u64,
        flops: u64,
        bw_mbps: u64,
        tc_gflops: u64,
        fixed_launch_ns: u64,
    ) -> u64;
    fn leansonic_v3_eval_perf_verdict_v320(
        measured_ns: u64,
        lb_ns: u64,
        e2e_total_ns: u64,
        sol_thresh_bps: u64,
        amdahl_floor_bps: u64,
        grid_ctas: u64,
        ctas_per_sm: u64,
        sm_count: u64,
        flags: u64,
    ) -> u64;
    fn leansonic_v3_plan_q4_bq_multi4_v320(
        tot_rows: u64,
        cols: u64,
        b: u64,
        xq_non_null: u64,
        fmt: u64,
        rows_aligned8: u64,
        sm_count: u64,
    ) -> u64;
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

pub fn plan_q4_w8a8_fp8_streamk_packed_layer1(
    m: u64,
    n_tot: u64,
    split_k: u64,
    sm_count: u64,
    is_fp8: bool,
) -> u64 {
    #[cfg(feature = "lean-ffi")]
    {
        init_lean_runtime().expect("Lean 4 runtime init");
        unsafe {
            leansonic_v3_plan_q4_w8a8_fp8_streamk_packed(m, n_tot, split_k, sm_count, is_fp8 as u8)
        }
    }
    #[cfg(not(feature = "lean-ffi"))]
    {
        leansonic_core::generated_low_ir::plan_q4_w8a8_fp8_streamk_packed_ir(
            m, n_tot, split_k, sm_count, is_fp8,
        )
    }
}

pub fn plan_q4_qsa_flash_attn_packed_layer1(b_tokens: u64) -> u64 {
    #[cfg(feature = "lean-ffi")]
    {
        init_lean_runtime().expect("Lean 4 runtime init");
        unsafe { leansonic_v3_plan_q4_qsa_flash_attn_packed(b_tokens) }
    }
    #[cfg(not(feature = "lean-ffi"))]
    {
        leansonic_core::generated_low_ir::plan_q4_qsa_flash_attn_packed_ir(b_tokens)
    }
}

pub fn shortlist_bound_k_sup_layer1(k_sup: u64, support_len: u64) -> u64 {
    #[cfg(feature = "lean-ffi")]
    {
        init_lean_runtime().expect("Lean 4 runtime init");
        unsafe { leansonic_v3_shortlist_bound_k_sup(k_sup, support_len) }
    }
    #[cfg(not(feature = "lean-ffi"))]
    {
        leansonic_core::generated_low_ir::shortlist_bound_k_sup_ir(k_sup, support_len)
    }
}

pub fn classify_batch_slot_masks_924_layer1(
    any_bitset: bool,
    forbid_count: u64,
    active_count: u64,
) -> u64 {
    #[cfg(feature = "lean-ffi")]
    {
        init_lean_runtime().expect("Lean 4 runtime init");
        unsafe {
            leansonic_v3_classify_batch_slot_masks_924(
                u8::from(any_bitset),
                forbid_count,
                active_count,
            )
        }
    }
    #[cfg(not(feature = "lean-ffi"))]
    {
        leansonic_core::generated_low_ir::classify_batch_slot_masks_924_ir(
            any_bitset,
            forbid_count,
            active_count,
        )
    }
}

pub fn forbid_chunk_row_slot_idx_924_layer1(chunk_off: u64, local_row: u64, m_per: u64) -> u64 {
    #[cfg(feature = "lean-ffi")]
    {
        init_lean_runtime().expect("Lean 4 runtime init");
        unsafe { leansonic_v3_forbid_chunk_row_slot_idx_924(chunk_off, local_row, m_per) }
    }
    #[cfg(not(feature = "lean-ffi"))]
    {
        leansonic_core::generated_low_ir::forbid_chunk_row_slot_idx_924_ir(
            chunk_off, local_row, m_per,
        )
    }
}

pub fn cert_head_chunk_full_mask_924_layer1(sub_rows: u64) -> u64 {
    #[cfg(feature = "lean-ffi")]
    {
        init_lean_runtime().expect("Lean 4 runtime init");
        unsafe { leansonic_v3_cert_head_chunk_full_mask_924(sub_rows) }
    }
    #[cfg(not(feature = "lean-ffi"))]
    {
        leansonic_core::generated_low_ir::cert_head_chunk_full_mask_924_ir(sub_rows)
    }
}

pub fn cert_head_mixed_chunk_dispatch_924_layer1(row_mask: u64, sub_rows: u64) -> u64 {
    #[cfg(feature = "lean-ffi")]
    {
        init_lean_runtime().expect("Lean 4 runtime init");
        unsafe { leansonic_v3_cert_head_mixed_chunk_dispatch_924(row_mask, sub_rows) }
    }
    #[cfg(not(feature = "lean-ffi"))]
    {
        leansonic_core::generated_low_ir::cert_head_mixed_chunk_dispatch_924_ir(row_mask, sub_rows)
    }
}

pub fn forbid_mask_row_active_924_layer1(row_mask: u64, local_row: u64, sub_rows: u64) -> bool {
    #[cfg(feature = "lean-ffi")]
    {
        init_lean_runtime().expect("Lean 4 runtime init");
        unsafe { leansonic_v3_forbid_mask_row_active_924(row_mask, local_row, sub_rows) != 0 }
    }
    #[cfg(not(feature = "lean-ffi"))]
    {
        leansonic_core::generated_low_ir::forbid_mask_row_active_924_ir(
            row_mask, local_row, sub_rows,
        )
    }
}

pub fn dflash2_partial_suffix_dispatch_923_layer1(
    c_active: u64,
    u_miss: u64,
    max_u_compact: u64,
) -> u64 {
    #[cfg(feature = "lean-ffi")]
    {
        init_lean_runtime().expect("Lean 4 runtime init");
        unsafe { leansonic_v3_dflash2_partial_suffix_dispatch_923(c_active, u_miss, max_u_compact) }
    }
    #[cfg(not(feature = "lean-ffi"))]
    {
        leansonic_core::generated_low_ir::dflash2_partial_suffix_dispatch_923_ir(
            c_active,
            u_miss,
            max_u_compact,
        )
    }
}

pub fn adaptive_suffix_burst_k_928_layer1(
    match_len: u64,
    min_match: u64,
    max_burst_k: u64,
    c_slots: u64,
    max_c: u64,
) -> u64 {
    #[cfg(feature = "lean-ffi")]
    {
        init_lean_runtime().expect("Lean 4 runtime init");
        unsafe {
            leansonic_v3_adaptive_suffix_burst_k_928(
                match_len,
                min_match,
                max_burst_k,
                c_slots,
                max_c,
            )
        }
    }
    #[cfg(not(feature = "lean-ffi"))]
    {
        leansonic_core::generated_low_ir::adaptive_suffix_burst_k_928_ir(
            match_len,
            min_match,
            max_burst_k,
            c_slots,
            max_c,
        )
    }
}

pub fn q4_suffix_arm_valid_928_layer1(
    enabled: bool,
    slot: u64,
    src_pos: u64,
    anchored_n: u64,
) -> bool {
    #[cfg(feature = "lean-ffi")]
    {
        init_lean_runtime().expect("Lean 4 runtime init");
        unsafe {
            leansonic_v3_q4_suffix_arm_valid_928(u8::from(enabled), slot, src_pos, anchored_n) != 0
        }
    }
    #[cfg(not(feature = "lean-ffi"))]
    {
        leansonic_core::generated_low_ir::q4_suffix_arm_valid_928_ir(
            enabled, slot, src_pos, anchored_n,
        )
    }
}

pub fn q4_suffix_peek_bounds_928_layer1(
    enabled: bool,
    slot: u64,
    src_pos: u64,
    match_len: u64,
    anchored_n: u64,
    history_len: u64,
    max_k: u64,
) -> u64 {
    #[cfg(feature = "lean-ffi")]
    {
        init_lean_runtime().expect("Lean 4 runtime init");
        unsafe {
            leansonic_v3_q4_suffix_peek_bounds_928(
                u8::from(enabled),
                slot,
                src_pos,
                match_len,
                anchored_n,
                history_len,
                max_k,
            )
        }
    }
    #[cfg(not(feature = "lean-ffi"))]
    {
        leansonic_core::generated_low_ir::q4_suffix_peek_bounds_928_ir(
            enabled,
            slot,
            src_pos,
            match_len,
            anchored_n,
            history_len,
            max_k,
        )
    }
}

pub fn plan_q4_bf16_dense_qsa_931_packed_layer1(
    kv_mode: u64,
    sel_ptr: u64,
    start_pos: u64,
    b_tokens: u64,
    sm_maj: u64,
) -> u64 {
    #[cfg(feature = "lean-ffi")]
    {
        init_lean_runtime().expect("Lean 4 runtime init");
        unsafe {
            leansonic_v3_plan_q4_bf16_dense_qsa_931(kv_mode, sel_ptr, start_pos, b_tokens, sm_maj)
        }
    }
    #[cfg(not(feature = "lean-ffi"))]
    {
        leansonic_core::generated_low_ir::plan_q4_bf16_dense_qsa_931_packed_ir(
            kv_mode, sel_ptr, start_pos, b_tokens, sm_maj,
        )
    }
}

pub fn plan_df2_wide_gemm_929_packed_layer1(
    rows: u64,
    cols: u64,
    c: u64,
    slices: u64,
    min_wide_c: u64,
) -> u64 {
    #[cfg(feature = "lean-ffi")]
    {
        init_lean_runtime().expect("Lean 4 runtime init");
        unsafe { leansonic_v3_plan_df2_wide_gemm_929(rows, cols, c, slices, min_wide_c) }
    }
    #[cfg(not(feature = "lean-ffi"))]
    {
        leansonic_core::generated_low_ir::plan_df2_wide_gemm_929_packed_ir(
            rows, cols, c, slices, min_wide_c,
        )
    }
}

pub fn plan_q4_gdn_wy_scan_v310_packed_layer1(sm_count: u64) -> u64 {
    #[cfg(feature = "lean-ffi")]
    {
        init_lean_runtime().expect("Lean 4 runtime init");
        unsafe { leansonic_v3_plan_q4_gdn_wy_scan_v310(sm_count) }
    }
    #[cfg(not(feature = "lean-ffi"))]
    {
        leansonic_core::generated_low_ir::plan_q4_gdn_wy_scan_v310_packed_ir(sm_count)
    }
}

pub fn kernel_lower_bound_ns_v320_layer1(
    bytes_moved: u64,
    flops: u64,
    bw_mbps: u64,
    tc_gflops: u64,
    fixed_launch_ns: u64,
) -> u64 {
    #[cfg(feature = "lean-ffi")]
    {
        init_lean_runtime().expect("Lean 4 runtime init");
        unsafe {
            leansonic_v3_kernel_lower_bound_ns_v320(
                bytes_moved,
                flops,
                bw_mbps,
                tc_gflops,
                fixed_launch_ns,
            )
        }
    }
    #[cfg(not(feature = "lean-ffi"))]
    {
        leansonic_core::generated_low_ir::kernel_lower_bound_ns_v320_ir(
            bytes_moved,
            flops,
            bw_mbps,
            tc_gflops,
            fixed_launch_ns,
        )
    }
}

#[allow(clippy::too_many_arguments)]
pub fn eval_perf_verdict_v320_packed_layer1(
    measured_ns: u64,
    lb_ns: u64,
    e2e_total_ns: u64,
    sol_thresh_bps: u64,
    amdahl_floor_bps: u64,
    grid_ctas: u64,
    ctas_per_sm: u64,
    sm_count: u64,
    flags: u64,
) -> u64 {
    #[cfg(feature = "lean-ffi")]
    {
        init_lean_runtime().expect("Lean 4 runtime init");
        unsafe {
            leansonic_v3_eval_perf_verdict_v320(
                measured_ns,
                lb_ns,
                e2e_total_ns,
                sol_thresh_bps,
                amdahl_floor_bps,
                grid_ctas,
                ctas_per_sm,
                sm_count,
                flags,
            )
        }
    }
    #[cfg(not(feature = "lean-ffi"))]
    {
        leansonic_core::generated_low_ir::eval_perf_verdict_v320_packed_ir(
            measured_ns,
            lb_ns,
            e2e_total_ns,
            sol_thresh_bps,
            amdahl_floor_bps,
            grid_ctas,
            ctas_per_sm,
            sm_count,
            flags,
        )
    }
}

#[allow(clippy::too_many_arguments)]
pub fn plan_q4_bq_multi4_v320_packed_layer1(
    tot_rows: u64,
    cols: u64,
    b: u64,
    xq_non_null: u64,
    fmt: u64,
    rows_aligned8: u64,
    sm_count: u64,
) -> u64 {
    #[cfg(feature = "lean-ffi")]
    {
        init_lean_runtime().expect("Lean 4 runtime init");
        unsafe {
            leansonic_v3_plan_q4_bq_multi4_v320(
                tot_rows,
                cols,
                b,
                xq_non_null,
                fmt,
                rows_aligned8,
                sm_count,
            )
        }
    }
    #[cfg(not(feature = "lean-ffi"))]
    {
        leansonic_core::generated_low_ir::plan_q4_bq_multi4_v320_packed_ir(
            tot_rows,
            cols,
            b,
            xq_non_null,
            fmt,
            rows_aligned8,
            sm_count,
        )
    }
}

/// Fetch the entire compiled Layer 1 `Core/PlanIR.lean` bytecode vector for `(model_id, sm_count)`.
pub fn compile_full_model_plan_layer1(model_id: u64, sm_count: u64) -> Vec<u64> {
    let mut ops = Vec::new();
    for idx in 0..256u64 {
        let Some(w) = compile_plan_op_packed_layer1(model_id, sm_count, idx) else {
            break;
        };
        ops.push(w);
    }
    ops
}

#[cfg(test)]
mod tests {
    use super::*;
    use leansonic_core::generated_low_ir::{
        check_hybrid_state_pool_ir, check_rtx_pro_4500_kernel_ir, check_rtx_pro_5000_kernel_ir,
        check_visit_op_ir, memory_plan_fits_ir, plan_prefill_i8_gemm_packed_ir,
        plan_q4_bf16_tc_packed_ir, plan_q4_gemv_2560_packed_ir, plan_q4_nvfp4_streamk_packed_ir,
        plan_q4_qsa_flash_attn_packed_ir, plan_q4_w8a8_fp8_streamk_packed_ir,
        rng_domain_key_gumbel_ir, rng_domain_key_scalar_ir, select_moe_regime_packed_ir,
        shortlist_bound_k_sup_ir, sm120_carveout_kib_ir, splitmix64_from_lane_key_ir,
        vram_ledger_can_reserve_ir,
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
            assert_eq!((op5000 >> 40) & 0x7FF, 256);
            assert_eq!((op5000 >> 51) & 1, 1);

            let op4500 = compile_plan_op_packed_layer1(1, 82, 2).expect("op 2 exists");
            assert_eq!(op4500 & 0xF, 2);
            assert_eq!((op4500 >> 24) & 0xFFFF, 82);
            assert_eq!(compile_plan_op_packed_layer1(1, 110, 99), None);

            // Red-Control: all 4 planted-fault plans rejected by Lean's causal verifier
            for fault_kind in 0..4 {
                assert_eq!(verify_fault_injected_plan_layer1(fault_kind), Some(false));
            }

            // End-to-end Layer 1 (Lean 4) -> Layer 3 (PlanExecutor) bytecode execution!
            use leansonic_core::plan_executor::{PlanExecutor, PlanIrOpcode, RecordingPlanBackend};
            for &sm in &[82u64, 110u64] {
                let ink_words = compile_full_model_plan_layer1(0, sm);
                assert_eq!(ink_words.len(), 8);
                let mut exec0 = PlanExecutor::new(RecordingPlanBackend::default());
                let tr0 = exec0.execute_words(&ink_words).expect("Inkling-2 plan ok");
                assert_eq!(tr0.compute_launches, 4);
                assert_eq!(tr0.events_recorded, vec![1, 2]);
                assert_eq!(tr0.events_waited, vec![1, 2]);

                let q4_words = compile_full_model_plan_layer1(1, sm);
                assert_eq!(q4_words.len(), 7);
                let mut exec1 = PlanExecutor::new(RecordingPlanBackend::default());
                let tr1 = exec1.execute_words(&q4_words).expect("Qwen4 plan ok");
                assert_eq!(tr1.compute_launches, 3);
                assert!(tr1.engram_prefetched && tr1.engram_injected);
                assert_eq!(
                    tr1.executed_ops[2].opcode,
                    PlanIrOpcode::PrefillNvfp4StreamK
                );
                assert_eq!(tr1.executed_ops[2].grid_x, sm as u16);
                assert!(tr1.executed_ops[2].smem_opt_in);
            }
        }

        // 19-21. W8A8/FP8 Stream-K (#773), QSA FlashAttn & Shortlist bound 3-way parity
        for &m in &[0u64, 128, 4096, 16_384] {
            for &n_tot in &[0u64, 100, 4096] {
                for &sk in &[0u64, 1, 4] {
                    for &sm in &[0u64, 82, 110] {
                        for &fp8 in &[false, true] {
                            assert_eq!(
                                plan_q4_w8a8_fp8_streamk_packed_layer1(m, n_tot, sk, sm, fp8),
                                plan_q4_w8a8_fp8_streamk_packed_ir(m, n_tot, sk, sm, fp8)
                            );
                        }
                    }
                }
            }
        }
        for &b in &[0u64, 1, 4, 4096, 65_535 * 4, 65_535 * 4 + 1] {
            assert_eq!(
                plan_q4_qsa_flash_attn_packed_layer1(b),
                plan_q4_qsa_flash_attn_packed_ir(b)
            );
        }
        for &k in &[0u64, 1, 8, 16, 32, u64::MAX] {
            for &len in &[0u64, 4, 16, 64] {
                assert_eq!(
                    shortlist_bound_k_sup_layer1(k, len),
                    shortlist_bound_k_sup_ir(k, len)
                );
            }
        }
    }

    /// Live Blackwell GPU E2E test: compiles Qwen4+Engram 64-bit bytecode directly inside
    /// statically-linked Lean 4.36.0 (`Core/PlanIR.lean`) and executes real CUDA Driver API
    /// `cuEventRecord` / `cuStreamWaitEvent` / `cuLaunchKernel` (`q4_pf_nvfp4_streamk_gemm` &
    /// `q4_pf_bf16_gemm_tc_128x128`) through Layer 3 `PlanExecutor`.
    /// Invoke on a Blackwell host with:
    /// `LEANSONIC_V3_CUBIN=/path/to/qwen4_sm120a.cubin cargo test -p leansonic-lean-ffi --features lean-ffi live_gpu_layer1_to_layer3_plan_executor -- --ignored --nocapture`
    #[test]
    #[ignore = "requires physical Blackwell GPU and LEANSONIC_V3_CUBIN"]
    #[cfg(feature = "lean-ffi")]
    fn live_gpu_layer1_to_layer3_plan_executor() {
        use core::ffi::c_void;
        use leansonic_core::cuda_ffi::{
            check_cu, CUdeviceptr, CUevent, CUfunction, CUmodule, CudaContextHandle,
        };
        use leansonic_core::plan_executor::{
            DecodedPlanOp, PlanBackend, PlanExecutor, PlanIrOpcode,
        };
        use std::collections::BTreeMap;
        use std::ffi::CString;

        const CU_DEVICE_ATTR_SM_COUNT: i32 = 16;
        const CU_FUNC_ATTR_MAX_DYNAMIC_SHARED_SIZE_BYTES: i32 = 8;

        let cubin_path = std::env::var("LEANSONIC_V3_CUBIN")
            .expect("set LEANSONIC_V3_CUBIN to qwen4_sm120a.cubin");
        let cubin_bytes = std::fs::read(&cubin_path).expect("read cubin");
        let ctx = CudaContextHandle::init(0).expect("CudaContextHandle::init(0)");
        let sm_count = ctx
            .device_attr(CU_DEVICE_ATTR_SM_COUNT)
            .expect("SM count attr") as u64;
        assert!(sm_count > 0, "valid GPU SM count");
        assert_eq!(verify_model_plan_layer1(1, sm_count), Some(true));

        let words = compile_full_model_plan_layer1(1, sm_count);
        assert_eq!(words.len(), 7);

        let mut module: CUmodule = core::ptr::null_mut();
        let mut fn_nvfp4: CUfunction = core::ptr::null_mut();
        let mut fn_bf16: CUfunction = core::ptr::null_mut();
        unsafe {
            check_cu(
                (ctx.api.cuModuleLoadData)(&mut module, cubin_bytes.as_ptr().cast()),
                "cuModuleLoadData",
            )
            .unwrap();
            let n1 = CString::new("q4_pf_nvfp4_streamk_gemm").unwrap();
            let n2 = CString::new("q4_pf_bf16_gemm_tc_128x128").unwrap();
            check_cu(
                (ctx.api.cuModuleGetFunction)(&mut fn_nvfp4, module, n1.as_ptr()),
                "get nvfp4",
            )
            .unwrap();
            check_cu(
                (ctx.api.cuModuleGetFunction)(&mut fn_bf16, module, n2.as_ptr()),
                "get bf16",
            )
            .unwrap();
            check_cu(
                (ctx.api.cuFuncSetAttribute)(
                    fn_nvfp4,
                    CU_FUNC_ATTR_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    55_296,
                ),
                "opt-in 55296B SMEM",
            )
            .unwrap();
        }

        // Allocate valid device buffers (M=4096, N=4096, K=4096 for BF16/NVFP4)
        let alloc_zero = |bytes: usize| -> CUdeviceptr {
            let mut ptr: CUdeviceptr = 0;
            unsafe {
                check_cu((ctx.api.cuMemAlloc_v2)(&mut ptr, bytes), "cuMemAlloc").unwrap();
                check_cu(
                    (ctx.api.cuMemsetD8Async)(ptr, 0, bytes, ctx.compute_stream),
                    "cuMemsetAsync",
                )
                .unwrap();
            }
            ptr
        };
        let m: i32 = 4096;
        let n: i32 = 4096;
        let k: i32 = 4096;
        let d_wc = alloc_zero((n as usize) * (k as usize) / 2);
        let d_wsc = alloc_zero((n as usize) * (k as usize) / 16);
        let d_wgs = alloc_zero((n as usize) * 4);
        let d_xc = alloc_zero((m as usize) * (k as usize) / 2);
        let d_xsc = alloc_zero((m as usize) * (k as usize) / 16);
        let d_xgs = alloc_zero((m as usize) * 4);
        let d_wbf = alloc_zero((n as usize) * (k as usize) * 2);
        let d_xbf = alloc_zero((m as usize) * (k as usize) * 2);
        let d_y = alloc_zero((m as usize) * (n as usize) * 4);

        struct LiveCudaBackend<'a> {
            ctx: &'a CudaContextHandle,
            fn_nvfp4: CUfunction,
            fn_bf16: CUfunction,
            events: BTreeMap<u8, CUevent>,
            d_wc: CUdeviceptr,
            d_wsc: CUdeviceptr,
            d_wgs: CUdeviceptr,
            d_xc: CUdeviceptr,
            d_xsc: CUdeviceptr,
            d_xgs: CUdeviceptr,
            d_wbf: CUdeviceptr,
            d_xbf: CUdeviceptr,
            d_y: CUdeviceptr,
            launched_gpu_kernels: usize,
        }

        impl<'a> PlanBackend for LiveCudaBackend<'a> {
            fn on_record_event(&mut self, op: DecodedPlanOp) -> Result<(), String> {
                let ev = *self.events.entry(op.event_or_param).or_insert_with(|| {
                    let mut e: CUevent = core::ptr::null_mut();
                    unsafe {
                        check_cu((self.ctx.api.cuEventCreate)(&mut e, 0x2), "cuEventCreate")
                            .unwrap();
                    }
                    e
                });
                unsafe {
                    check_cu(
                        (self.ctx.api.cuEventRecord)(ev, self.ctx.compute_stream),
                        "cuEventRecord",
                    )
                }
            }
            fn on_wait_event(&mut self, op: DecodedPlanOp) -> Result<(), String> {
                let ev = *self
                    .events
                    .get(&op.event_or_param)
                    .ok_or_else(|| format!("missing CUevent {}", op.event_or_param))?;
                unsafe {
                    check_cu(
                        (self.ctx.api.cuStreamWaitEvent)(self.ctx.compute_stream, ev, 0),
                        "cuStreamWaitEvent",
                    )
                }
            }
            fn on_engram_prefetch(&mut self, _op: DecodedPlanOp) -> Result<(), String> {
                Ok(())
            }
            fn on_engram_inject(&mut self, _op: DecodedPlanOp) -> Result<(), String> {
                Ok(())
            }
            fn on_launch_compute(&mut self, op: DecodedPlanOp) -> Result<(), String> {
                match op.opcode {
                    PlanIrOpcode::PrefillNvfp4StreamK => {
                        let mut wc = self.d_wc;
                        let mut wsc = self.d_wsc;
                        let mut wgs = self.d_wgs;
                        let mut xc = self.d_xc;
                        let mut xsc = self.d_xsc;
                        let mut xgs = self.d_xgs;
                        let mut y0 = self.d_y;
                        let mut y1: CUdeviceptr = 0;
                        let mut mv: i32 = 4096;
                        let mut kv: i32 = 4096;
                        let mut d0: i32 = 4096;
                        let mut ys: i32 = 4096;
                        let mut yc: i32 = 0;
                        let mut d1: i32 = 0;
                        let mut po: i32 = 0;
                        let mut args: [*mut c_void; 15] = [
                            (&mut wc as *mut CUdeviceptr).cast(),
                            (&mut wsc as *mut CUdeviceptr).cast(),
                            (&mut wgs as *mut CUdeviceptr).cast(),
                            (&mut xc as *mut CUdeviceptr).cast(),
                            (&mut xsc as *mut CUdeviceptr).cast(),
                            (&mut xgs as *mut CUdeviceptr).cast(),
                            (&mut y0 as *mut CUdeviceptr).cast(),
                            (&mut y1 as *mut CUdeviceptr).cast(),
                            (&mut mv as *mut i32).cast(),
                            (&mut kv as *mut i32).cast(),
                            (&mut d0 as *mut i32).cast(),
                            (&mut ys as *mut i32).cast(),
                            (&mut yc as *mut i32).cast(),
                            (&mut d1 as *mut i32).cast(),
                            (&mut po as *mut i32).cast(),
                        ];
                        let smem = if op.smem_opt_in { 55_296 } else { 0 };
                        unsafe {
                            check_cu(
                                (self.ctx.api.cuLaunchKernel)(
                                    self.fn_nvfp4,
                                    op.grid_x as u32,
                                    1,
                                    1,
                                    op.block_x as u32,
                                    1,
                                    1,
                                    smem,
                                    self.ctx.compute_stream,
                                    args.as_mut_ptr(),
                                    core::ptr::null_mut(),
                                ),
                                "launch q4_pf_nvfp4_streamk_gemm",
                            )?;
                        }
                        self.launched_gpu_kernels += 1;
                        Ok(())
                    }
                    PlanIrOpcode::PrefillBf16Tc => {
                        let mut w = self.d_wbf;
                        let mut xb = self.d_xbf;
                        let mut y = self.d_y;
                        let mut yb: CUdeviceptr = 0;
                        let mut mv: i32 = 4096;
                        let mut nv: i32 = 4096;
                        let mut kv: i32 = 4096;
                        let mut po: i32 = 0;
                        let mut args: [*mut c_void; 8] = [
                            (&mut w as *mut CUdeviceptr).cast(),
                            (&mut xb as *mut CUdeviceptr).cast(),
                            (&mut y as *mut CUdeviceptr).cast(),
                            (&mut yb as *mut CUdeviceptr).cast(),
                            (&mut mv as *mut i32).cast(),
                            (&mut nv as *mut i32).cast(),
                            (&mut kv as *mut i32).cast(),
                            (&mut po as *mut i32).cast(),
                        ];
                        unsafe {
                            check_cu(
                                (self.ctx.api.cuLaunchKernel)(
                                    self.fn_bf16,
                                    op.grid_x as u32,
                                    32,
                                    1,
                                    op.block_x as u32,
                                    1,
                                    1,
                                    0,
                                    self.ctx.compute_stream,
                                    args.as_mut_ptr(),
                                    core::ptr::null_mut(),
                                ),
                                "launch q4_pf_bf16_gemm_tc_128x128",
                            )?;
                        }
                        self.launched_gpu_kernels += 1;
                        Ok(())
                    }
                    _ => Ok(()),
                }
            }
        }

        let backend = LiveCudaBackend {
            ctx: &ctx,
            fn_nvfp4,
            fn_bf16,
            events: BTreeMap::new(),
            d_wc,
            d_wsc,
            d_wgs,
            d_xc,
            d_xsc,
            d_xgs,
            d_wbf,
            d_xbf,
            d_y,
            launched_gpu_kernels: 0,
        };
        let mut exec = PlanExecutor::new(backend);
        let trace = exec.execute_words(&words).expect("live GPU plan execution");
        ctx.sync_compute().expect("cuStreamSynchronize");

        println!(
            "[LIVE GPU PLAN EXECUTOR] device={} SMs={} executed_ops={} gpu_kernels={} events_recorded={:?} events_waited={:?} engram_prefetch={} engram_inject={}",
            ctx.device_name,
            sm_count,
            trace.executed_ops.len(),
            exec.backend.launched_gpu_kernels,
            trace.events_recorded,
            trace.events_waited,
            trace.engram_prefetched,
            trace.engram_injected
        );
        assert_eq!(trace.executed_ops.len(), 7);
        assert_eq!(exec.backend.launched_gpu_kernels, 2);
        assert!(trace.engram_prefetched && trace.engram_injected);

        unsafe {
            for &ev in exec.backend.events.values() {
                let _ = (ctx.api.cuEventDestroy_v2)(ev);
            }
            for ptr in [d_wc, d_wsc, d_wgs, d_xc, d_xsc, d_xgs, d_wbf, d_xbf, d_y] {
                let _ = (ctx.api.cuMemFree_v2)(ptr);
            }
        }
    }

    #[test]
    fn layer1_matches_layer2_for_923_and_924_lean_controlled_dispatchers() {
        use leansonic_core::generated_low_ir::{
            cert_head_chunk_full_mask_924_ir, cert_head_mixed_chunk_dispatch_924_ir,
            classify_batch_slot_masks_924_ir, dflash2_partial_suffix_dispatch_923_ir,
            forbid_chunk_row_slot_idx_924_ir, forbid_mask_row_active_924_ir,
        };
        init_lean_runtime().expect("init ok");

        for any_bs in [false, true] {
            for active in [0u64, 1, 4, 16, 32] {
                for forbid in [0u64, 1, 2, active.saturating_sub(1), active, active + 1] {
                    assert_eq!(
                        classify_batch_slot_masks_924_layer1(any_bs, forbid, active),
                        classify_batch_slot_masks_924_ir(any_bs, forbid, active),
                    );
                }
            }
        }
        for off in [0u64, 16, 48, 64, 128] {
            for j in [0u64, 1, 5, 31, 32, 63] {
                for m_per in [0u64, 1, 3, 5, 6, 7, 8] {
                    assert_eq!(
                        forbid_chunk_row_slot_idx_924_layer1(off, j, m_per),
                        forbid_chunk_row_slot_idx_924_ir(off, j, m_per),
                    );
                }
            }
        }
        for sub in [0u64, 1, 8, 16, 31, 32, 63, 64, 65] {
            assert_eq!(
                cert_head_chunk_full_mask_924_layer1(sub),
                cert_head_chunk_full_mask_924_ir(sub),
            );
            for mask in [
                0u64,
                1,
                0xFFFF,
                1u64 << 31,
                1u64 << 32,
                1u64 << 63,
                u64::MAX,
                0xAAAA_AAAA_AAAA_AAAA,
            ] {
                assert_eq!(
                    cert_head_mixed_chunk_dispatch_924_layer1(mask, sub),
                    cert_head_mixed_chunk_dispatch_924_ir(mask, sub),
                );
                for row in [0u64, 1, 15, 31, 32, 62, 63, 64] {
                    assert_eq!(
                        forbid_mask_row_active_924_layer1(mask, row, sub),
                        forbid_mask_row_active_924_ir(mask, row, sub),
                    );
                }
            }
        }
        for c in [0u64, 1, 2, 4, 8, 16, 32] {
            for u in [0u64, 1, 2, c / 2, c.saturating_sub(1), c, c + 1] {
                for max_u in [0u64, 1, c / 2, c.saturating_sub(1), c] {
                    assert_eq!(
                        dflash2_partial_suffix_dispatch_923_layer1(c, u, max_u),
                        dflash2_partial_suffix_dispatch_923_ir(c, u, max_u),
                    );
                }
            }
        }
    }

    #[test]
    fn layer1_matches_layer2_and_spec_curvek_with_planted_faults_928() {
        use leansonic_core::generated_low_ir::{
            adaptive_suffix_burst_k_928_ir, q4_suffix_arm_valid_928_ir,
            q4_suffix_peek_bounds_928_ir,
        };
        use leansonic_core::spec_curvek::{Q4SlotSuffixBank, SuffixDrafter};

        init_lean_runtime().expect("init ok");

        // 1. 3-way parity: Lean Layer 1 == LowRustIR Layer 2 == SuffixDrafter::adaptive_burst_k
        for ml in [0u64, 3, 4, 7, 8, 11, 12, 15, 16, 32] {
            for mm in [1u64, 4, 8] {
                for mb in [0u64, 7, 12, 15, 32] {
                    for cs in [1u64, 16, 32, 33] {
                        let l1 = adaptive_suffix_burst_k_928_layer1(ml, mm, mb, cs, 32);
                        let l2 = adaptive_suffix_burst_k_928_ir(ml, mm, mb, cs, 32);
                        let rt = SuffixDrafter::adaptive_burst_k(
                            ml as usize,
                            mm as usize,
                            mb as usize,
                            cs as usize,
                            32,
                        ) as u64;
                        assert_eq!(l1, l2);
                        assert_eq!(l2, rt);
                    }
                }
            }
        }

        // 2. 3-way parity + planted faults for Q4SlotSuffixBank::arm & peek_continuation
        for en in [false, true] {
            for sl in [0u64, 15, 31, 32] {
                for sp in [0u64, 10, 20, 45] {
                    for an in [0u64, 10, 20] {
                        let l1 = q4_suffix_arm_valid_928_layer1(en, sl, sp, an);
                        let l2 = q4_suffix_arm_valid_928_ir(en, sl, sp, an);
                        assert_eq!(l1, l2);
                    }
                }
            }
        }
        for en in [false, true] {
            for sl in [0u64, 31, 32] {
                for sp in [0u64, 10, 45] {
                    for hl in [0u64, 19, 23, 50, 52] {
                        for mk in [0u64, 1, 7, 15] {
                            let l1 = q4_suffix_peek_bounds_928_layer1(en, sl, sp, 4, 20, hl, mk);
                            let l2 = q4_suffix_peek_bounds_928_ir(en, sl, sp, 4, 20, hl, mk);
                            assert_eq!(l1, l2);
                        }
                    }
                }
            }
        }

        // Planted faults must all be rejected cleanly:
        // - match_len < min_match
        assert_eq!(SuffixDrafter::adaptive_burst_k(3, 4, 15, 1, 32), 0);
        // - src_pos >= anchored_n
        let mut bank = Q4SlotSuffixBank::new();
        bank.arm(0, 20, 4, 20);
        assert!(bank.get(0).is_none());
        // - delta = 33 (> 32)
        bank.arm(0, 10, 4, 20);
        let hist52: Vec<u32> = (0..52).map(|x| x as u32).collect();
        assert!(bank.peek_continuation(0, &hist52, 52, 7).is_none());
        // - new_src >= history.len()
        bank.arm(1, 18, 4, 20);
        let hist22: Vec<u32> = (0..22).map(|x| x as u32).collect();
        assert!(bank.peek_continuation(1, &hist22, 22, 7).is_none());

        // 3. Issue #931: Layer 1 (Lean 4 FFI) == Layer 2 (LowRustIR) parity across boundaries
        use leansonic_core::generated_low_ir::plan_q4_bf16_dense_qsa_931_packed_ir;
        for kv in [0u64, 1, 2] {
            for sel in [0u64, 1] {
                for sp in [0u64, 512, 1024, 2048, u64::MAX] {
                    for b in [0u64, 1, 33, 513, 1024, 2048, 2049] {
                        for sm in [0u64, 9, 12] {
                            assert_eq!(
                                plan_q4_bf16_dense_qsa_931_packed_layer1(kv, sel, sp, b, sm),
                                plan_q4_bf16_dense_qsa_931_packed_ir(kv, sel, sp, b, sm)
                            );
                        }
                    }
                }
            }
        }

        // 4. Issue #929 / #947: Layer 1 (Lean 4 FFI) == Layer 2 (LowRustIR) parity for DFlash 2 wide GEMM
        use leansonic_core::generated_low_ir::plan_df2_wide_gemm_929_packed_ir;
        for (rows, cols, slices) in [
            (0u64, 2048u64, 2u64),
            (100, 2048, 2),
            (2048, 10240, 4),
            (2560, 2048, 2),
            (12288, 2048, 1),
            (2048, 6144, 3),
            (2048, 2048, 0),
            (2048, 2048, 3),
            (2048, 2048, 32),
            (2048, 2048, 64),
            (2048, 2048, 128),
            (2048, 2560, 32),
        ] {
            for c in [0u64, 1, 4, 5, 8, 16, 32, 64, 65] {
                for min_w in [1u64, 5, 65] {
                    assert_eq!(
                        plan_df2_wide_gemm_929_packed_layer1(rows, cols, c, slices, min_w),
                        plan_df2_wide_gemm_929_packed_ir(rows, cols, c, slices, min_w)
                    );
                }
            }
        }
        // Issue #947 counterexamples must be rejected (0) in both Layer 1 and Layer 2!
        assert_eq!(
            plan_df2_wide_gemm_929_packed_layer1(2048, 2048, 8, 64, 1),
            0
        );
        assert_eq!(
            plan_df2_wide_gemm_929_packed_layer1(2048, 2560, 8, 32, 1),
            0
        );
        assert_eq!(plan_df2_wide_gemm_929_packed_ir(2048, 2048, 8, 64, 1), 0);
        assert_eq!(plan_df2_wide_gemm_929_packed_ir(2048, 2560, 8, 32, 1), 0);
        assert_ne!(
            plan_df2_wide_gemm_929_packed_layer1(2048, 2048, 8, 32, 1),
            0
        );

        // 5. v3.1.0 (`Nsys -> cuda-xray -> LowRustIR`): Layer 1 == Layer 2 parity for GDN WY scan
        use leansonic_core::generated_low_ir::plan_q4_gdn_wy_scan_v310_packed_ir;
        for sm in [
            0u64, 1, 36, 48, 63, 64, 70, 82, 84, 95, 96, 110, 170, 188, 65535, 65536,
        ] {
            assert_eq!(
                plan_q4_gdn_wy_scan_v310_packed_layer1(sm),
                plan_q4_gdn_wy_scan_v310_packed_ir(sm),
                "Layer 1 == Layer 2 mismatch for sm={sm}"
            );
        }
        // Fail-closed on invalid sm_count
        assert_eq!(plan_q4_gdn_wy_scan_v310_packed_layer1(0), 0);
        assert_eq!(plan_q4_gdn_wy_scan_v310_packed_layer1(65536), 0);
        // RTX PRO 4500 (82 SMs), RTX 5070 Ti (70 SMs), RTX 5060 Ti (36 SMs) -> kid=1 (128x128)
        for sm in [36u64, 70, 82, 84, 95] {
            let p = plan_q4_gdn_wy_scan_v310_packed_ir(sm);
            assert_eq!(p & 0xFFFF, 128);
            assert_eq!((p >> 16) & 0xFFFF, 128);
            assert_eq!((p >> 32) & 0xFF, 1);
        }
        // RTX PRO 5000 (110 SMs), RTX 5090 (170 SMs), sm=96 -> kid=0 (96x192, 64 KiB L1 intact)
        for sm in [96u64, 110, 170, 188] {
            let p = plan_q4_gdn_wy_scan_v310_packed_ir(sm);
            assert_eq!(p & 0xFFFF, 96);
            assert_eq!((p >> 16) & 0xFFFF, 192);
            assert_eq!((p >> 32) & 0xFF, 0);
        }

        // 6. v3.2.0 (`Core/PerfBound.lean`): Layer 1 (Lean 4 FFI) == Layer 2 (LowRustIR) parity
        //    for Roofline lower-bound floor and deterministic SOL Stop-Certificate / Attack Classifier
        use leansonic_core::generated_low_ir::{
            eval_perf_verdict_v320_packed_ir, kernel_lower_bound_ns_v320_ir,
        };
        for &(bytes, flops, bw, tc, launch) in &[
            (0u64, 0u64, 1_117_200u64, 360_000u64, 6600u64),
            (26_444_160, 0, 1_117_200, 360_000, 6600),
            (100_000_000, 116_500_000_000_000, 1_117_200, 360_000, 6600),
            (500_000_000, 0, 741_200, 265_000, 6600),
            (1_000_000, 1_000_000, 0, 0, 6600),
        ] {
            assert_eq!(
                kernel_lower_bound_ns_v320_layer1(bytes, flops, bw, tc, launch),
                kernel_lower_bound_ns_v320_ir(bytes, flops, bw, tc, launch),
                "Layer 1 == Layer 2 lower-bound mismatch for ({bytes}, {flops})"
            );
        }
        let verdict_cases: [[u64; 10]; 5] = [
            // FP8 Stream-K on RTX PRO 5000 -> STOP_CERTIFIED_SOL_SATURATED (0)
            [
                352_350_000,
                323_600_000,
                1_186_000_000,
                9150,
                25,
                110,
                1,
                110,
                1 << 12,
                0,
            ],
            // Pre-v3.1.0 GDN WY scan on RTX PRO 4500 -> ATTACK_WAVE_QUANTIZATION (3)
            [2_102_800, 1_250_000, 914_000_000, 9200, 5, 96, 1, 82, 1, 3],
            // Post-v3.1.0 GDN WY scan on RTX PRO 4500 -> STOP_CERTIFIED_SOL_SATURATED (0)
            [1_275_400, 1_250_000, 893_000_000, 9200, 5, 128, 2, 82, 1, 0],
            // Retracted compute/stall class -> STOP_RETRACTED_CLASS (2)
            [
                10_000_000,
                6_000_000,
                100_000_000,
                9200,
                25,
                110,
                1,
                110,
                1 << 14,
                2,
            ],
            // Amdahl negligible (< 0.25% E2E) -> STOP_AMDAHL_NEGLIGIBLE (1)
            [100_000, 50_000, 1_000_000_000, 9200, 25, 110, 1, 110, 1, 1],
        ];
        for [meas, lb, e2e, sol_th, amd_fl, grid, cta_sm, sms, flags, exp_code] in verdict_cases {
            let l1 = eval_perf_verdict_v320_packed_layer1(
                meas, lb, e2e, sol_th, amd_fl, grid, cta_sm, sms, flags,
            );
            let l2 = eval_perf_verdict_v320_packed_ir(
                meas, lb, e2e, sol_th, amd_fl, grid, cta_sm, sms, flags,
            );
            assert_eq!(l1, l2, "Layer 1 == Layer 2 perf verdict mismatch");
            assert_eq!(l1 & 0xFF, exp_code, "unexpected verdict code");
            assert_eq!((l1 >> 48) & 0xFF, u64::from(exp_code <= 2));
        }

        // 7. v3.2.0 (`plan_q4_bq_multi4_v320_packed_ir`): Layer 1 == Layer 2 parity
        use leansonic_core::generated_low_ir::plan_q4_bq_multi4_v320_packed_ir;
        for &(tot_rows, cols, b, xq, fmt, al8, sm, exp_kid) in &[
            (12288u64, 2048u64, 1u64, 1u64, 1u64, 1u64, 110u64, 1u64),
            (12288, 2048, 1, 1, 1, 1, 82, 1),
            (12288, 2048, 8, 1, 1, 1, 82, 2),
            (9856, 2048, 8, 1, 1, 1, 70, 2),
            (12288, 2048, 8, 1, 1, 1, 110, 3),
            (9856, 2048, 8, 1, 1, 1, 170, 3),
            (12288, 2048, 1, 0, 1, 1, 110, 1),
            (12288, 2048, 8, 0, 1, 1, 110, 0),
            (12288, 2048, 8, 1, 3, 1, 110, 0),
            (12288, 2048, 16, 1, 1, 1, 110, 0),
            (0, 2048, 1, 1, 1, 1, 110, 0),
        ] {
            let l1 = plan_q4_bq_multi4_v320_packed_layer1(tot_rows, cols, b, xq, fmt, al8, sm);
            let l2 = plan_q4_bq_multi4_v320_packed_ir(tot_rows, cols, b, xq, fmt, al8, sm);
            assert_eq!(l1, l2, "Layer 1 == Layer 2 mismatch for bq_multi4_v320");
            assert_eq!((l1 >> 32) & 0xFF, exp_kid);
        }
    }
}
