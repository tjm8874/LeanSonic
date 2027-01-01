//! Thin `Qwen3.8-Flash-Next` model loader & VRAM admission preflight (`#468`, `#1668`, `#1694`).

use std::path::Path;

use super::*;

/// Validates a `Qwen3.8-Flash-Next` VRAM admission plan, constructs its `VramBudgetLedger`,
/// and checks dynamic KV growth (`ContextLimitReached` fail-closed before CUDA OOM).
pub fn preflight_qwen38_vram_admission(
    free_vram: usize,
    footprint: &crate::vram_admission::ModelFootprint,
    max_ctx: usize,
    delta_tokens: usize,
) -> Result<crate::vram_admission::VramBudgetLedger, String> {
    let plan = match crate::vram_admission::solve_vram_plan(
        free_vram,
        footprint,
        max_ctx,
        1,
        crate::vram_admission::KvMode::DenseFp16,
    ) {
        crate::vram_admission::AdmissionResult::Admitted(p) => p,
        crate::vram_admission::AdmissionResult::Rejected {
            min_required_bytes,
            free_vram_bytes,
        } => {
            return Err(format!(
                "Qwen3.8 VRAM admission rejected: need {min_required_bytes} B, have {free_vram_bytes} B"
            ));
        }
        crate::vram_admission::AdmissionResult::UnsupportedKvMode(mode) => {
            return Err(format!("Qwen3.8 unsupported KV mode: {mode:?}"));
        }
    };
    if delta_tokens > 0 {
        let state = crate::vram_admission::VramState {
            resident_layers: plan.resident_layers,
            kv_cap_tokens: max_ctx,
            base_used_bytes: footprint.reserve_bytes,
            bytes_per_expert_layer: footprint.bytes_per_expert_layer,
            kv_bytes_per_token: footprint.kv_bytes_per_token_fp16,
            budget_bytes: free_vram,
        };
        if let crate::vram_admission::GrowResult::ContextLimitReached { max_safe_ctx } =
            crate::vram_admission::grow_kv_step(state, delta_tokens)
        {
            return Err(format!("ContextLimitReached at {max_safe_ctx} tokens"));
        }
    }
    Ok(crate::vram_admission::VramBudgetLedger::new(
        free_vram.saturating_sub(footprint.reserve_bytes),
    ))
}

impl Qwen38GpuEngine {
    pub fn load_from_dir(dir: impl AsRef<Path>, max_ctx: usize) -> Result<Self, String> {
        Self::load_from_dir_for_spec(dir, max_ctx, true, false)
    }

    pub fn load_from_dir_with_opts(
        dir: impl AsRef<Path>,
        max_ctx: usize,
        enable_cuda_graph: bool,
    ) -> Result<Self, String> {
        Self::load_from_dir_for_spec(dir, max_ctx, enable_cuda_graph, false)
    }

    pub fn load_from_dir_for_spec(
        dir: impl AsRef<Path>,
        max_ctx: usize,
        enable_cuda_graph: bool,
        reserve_for_mtp: bool,
    ) -> Result<Self, String> {
        Self::load_from_dir_for_spec_and_dmtp(
            dir,
            max_ctx,
            enable_cuda_graph,
            reserve_for_mtp,
            false,
        )
    }

    pub fn load_from_dir_for_spec_and_dmtp(
        dir: impl AsRef<Path>,
        max_ctx: usize,
        enable_cuda_graph: bool,
        reserve_for_mtp: bool,
        reserve_for_dmtp: bool,
    ) -> Result<Self, String> {
        let q38_src = super::cuda_qwen38_src_nvrtc();
        Self::load_from_dir_for_spec_and_dmtp_with_cuda(
            dir,
            max_ctx,
            enable_cuda_graph,
            reserve_for_mtp,
            reserve_for_dmtp,
            &q38_src,
            crate::qwen38_engram::CUDA_ENGRAM_SRC,
        )
    }
}
