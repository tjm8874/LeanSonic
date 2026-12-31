//! Thin `Inkling-2-Mini` model loader & VRAM admission preflight (`#468`, `#1668`, `#1694`).

use std::path::Path;

use super::*;

/// Validates an `Inkling-2-Mini` VRAM admission plan and constructs its expert `VramBudgetLedger`.
pub fn preflight_inkling2_vram_admission(
    free_vram: usize,
    footprint: &crate::vram_admission::ModelFootprint,
    max_ctx: usize,
    n_seqs: usize,
    kv_mode: crate::vram_admission::KvMode,
) -> (
    crate::vram_admission::AdmissionResult,
    crate::vram_admission::VramBudgetLedger,
) {
    let res =
        crate::vram_admission::solve_vram_plan(free_vram, footprint, max_ctx, n_seqs, kv_mode);
    let ledger = crate::vram_admission::VramBudgetLedger::new(
        free_vram.saturating_sub(footprint.reserve_bytes),
    );
    (res, ledger)
}

impl Inkling2GpuEngine {
    pub fn load_from_dir(
        model_dir: impl AsRef<Path>,
        max_ctx: usize,
        enable_cuda_graph: bool,
    ) -> Result<Self, String> {
        let default_spec_k = std::env::var("LEANSONIC_SPEC_K")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(0);
        Self::load_from_dir_with_spec(model_dir, max_ctx, enable_cuda_graph, default_spec_k)
    }

    pub fn load_from_dir_with_spec(
        model_dir: impl AsRef<Path>,
        max_ctx: usize,
        enable_cuda_graph: bool,
        spec_k: usize,
    ) -> Result<Self, String> {
        let bp_desc =
            crate::blueprint_engine::inkling2_blueprint_descriptor(1, max_ctx.max(1), spec_k > 0)?;
        let _bp_validated =
            crate::blueprint_engine::BlueprintEngine::<usize>::new(bp_desc, usize::MAX, 16)?;
        Self::load_model_path(
            model_dir.as_ref(),
            max_ctx,
            enable_cuda_graph,
            spec_k,
            MAX_BATCH_TOKENS,
        )
    }

    /// Size the prefill workspace for a prompt already tokenized by the caller.
    pub fn load_for_prompt(
        model_dir: impl AsRef<Path>,
        max_ctx: usize,
        enable_cuda_graph: bool,
        spec_k: usize,
        prompt_tokens: usize,
    ) -> Result<Self, String> {
        Self::load_model_path(
            model_dir.as_ref(),
            max_ctx,
            enable_cuda_graph,
            spec_k,
            known_prompt_limit(prompt_tokens),
        )
    }

    pub(crate) fn load_model_path(
        model_dir: &Path,
        max_ctx: usize,
        enable_cuda_graph: bool,
        spec_k: usize,
        prompt_limit: usize,
    ) -> Result<Self, String> {
        let ink2_src = super::cuda_ink2_src_nvrtc();
        let df2_src = crate::inkling2_dflash2::ink2_df2_kernel_src_nvrtc();
        Self::load_model_path_with_cuda(
            model_dir,
            max_ctx,
            enable_cuda_graph,
            spec_k,
            prompt_limit,
            &ink2_src,
            &df2_src,
        )
    }

    /// Attach a Native MIT MemT Persistent Memory Sidecar (`inkling2-memt-*.safetensors`)
    /// and optionally load a portable `12.58 MB` `memory_state.safetensors` (`#258`, `v2.2.0`).
    pub fn attach_memt(
        &mut self,
        sidecar_path: &Path,
        state_path: Option<&Path>,
    ) -> Result<(), String> {
        let memt_src = crate::inkling2_memt::ink2_memt_kernel_src_nvrtc();
        self.attach_memt_with_cuda(sidecar_path, state_path, &memt_src)
    }
}
