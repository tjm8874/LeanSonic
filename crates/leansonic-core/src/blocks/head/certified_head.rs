//! Verified `blocks/head/certified_head` — Unified Cauchy-Schwarz Certified LM Head
//! (`#1529` Milestone B + `#1602` 4-bit/5-bit `GS=64` BF16-TC `m16n8k16` cross-model driver).
//!
//! Model-agnostic certified LM head shared across `NemoChonk`, `Qwen4`, `Qwen3.8`, `Inkling-2`,
//! and `Muse-Glimmer`, supporting:
//! - `CertHeadProxyMode::Nvfp4Mxf4`: Blackwell `sm_120a`/`sm_121a` 4-bit E2M1 2-pass `mxf4nvf4`
//! - `CertHeadProxyMode::Bf16TcQ4Gs64`: `sm_80..sm_121` 4-bit (`0..15`) `GS=64` BF16-TC `m16n8k16`
//! - `CertHeadProxyMode::Bf16TcQ5Gs64`: `sm_80..sm_121` 5-bit (`0..31`) `GS=64` BF16-TC `m16n8k16`
//!   (slack halving for `min_p` / high-entropy / multi-row verification `M = 1..=16`).

use core::ffi::c_void;
use std::ffi::CString;
use std::sync::Arc;

use crate::blocks::head::nc_cert_head::compute_min_p_gap_ru;
use crate::blocks::{BlockStateKind, BlockStateLayout, QuantFormat};
use crate::cuda_ffi::{
    check_cu, compile_cuda_to_ptx_nvrtc, CUdeviceptr, CUfunction, CUmodule, CUstream,
    CudaContextHandle, DeviceBuf,
};
use crate::generated_low_ir::cert_head_mode_select_1602_ir;
use crate::generated_spec::{
    CERT_HEAD_BF16TC_GS_1602_SSOT, CERT_HEAD_BF16TC_MAX_M_1602_SSOT,
    CERT_HEAD_BF16TC_TILE_V_1602_SSOT, CERT_HEAD_BF16TC_VEC_K_1602_SSOT,
    CERT_HEAD_MAX_SUSPECT_ROWS,
};

/// Closed proxy-mode enum matching Lean 4 `CertifiedHeadBf16Tc1602.lean::CertHeadProxyMode1602`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u64)]
pub enum CertHeadProxyMode {
    /// Blackwell `sm_120a`/`sm_121a` 4-bit E2M1 2-pass `mxf4nvf4.m16n8k64`.
    Nvfp4Mxf4 = 0,
    /// Cross-architecture `sm_80..sm_121` 4-bit (`0..15`) `GS=64` BF16-TC `m16n8k16` (`||x_err||=0`).
    Bf16TcQ4Gs64 = 1,
    /// Cross-architecture `sm_80..sm_121` 5-bit (`0..31`) `GS=64` BF16-TC `m16n8k16` (`||x_err||=0`).
    Bf16TcQ5Gs64 = 2,
}

impl CertHeadProxyMode {
    /// Deterministic Lean 4 SSOT mode selection (`cert_head_mode_select_1602_ir`).
    #[inline]
    pub const fn select_ssot(
        sm_arch: u64,
        use_min_p: bool,
        batch_m: u64,
        free_vram_mib: u64,
        q5_extra_mib: u64,
    ) -> Self {
        match cert_head_mode_select_1602_ir(
            sm_arch,
            use_min_p,
            batch_m,
            free_vram_mib,
            q5_extra_mib,
        ) {
            2 => Self::Bf16TcQ5Gs64,
            1 => Self::Bf16TcQ4Gs64,
            _ => Self::Nvfp4Mxf4,
        }
    }

    #[inline]
    pub const fn bits(self) -> Option<i32> {
        match self {
            Self::Bf16TcQ4Gs64 => Some(4),
            Self::Bf16TcQ5Gs64 => Some(5),
            Self::Nvfp4Mxf4 => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CertifiedHeadSpec {
    pub hidden_dim: usize,
    pub vocab_size: usize,
    pub weight_format: QuantFormat,
    pub use_cauchy_schwarz_cert: bool,
}

impl CertifiedHeadSpec {
    pub const fn muse_glimmer() -> Self {
        Self {
            hidden_dim: 6656,
            vocab_size: 202_752,
            weight_format: QuantFormat::Nvfp4,
            use_cauchy_schwarz_cert: true,
        }
    }

    pub const fn qwen4() -> Self {
        Self {
            hidden_dim: crate::generated_spec::BLUEPRINT_Q4_HIDDEN_DIM_1555_SSOT,
            vocab_size: crate::generated_spec::BLUEPRINT_Q4_VOCAB_1555_SSOT,
            weight_format: QuantFormat::Bf16,
            use_cauchy_schwarz_cert: true,
        }
    }

    pub const fn qwen38() -> Self {
        Self {
            hidden_dim: crate::generated_spec::BLUEPRINT_Q38_HIDDEN_DIM_1555_SSOT,
            vocab_size: crate::generated_spec::BLUEPRINT_Q38_VOCAB_1555_SSOT,
            weight_format: QuantFormat::Flist,
            use_cauchy_schwarz_cert: true,
        }
    }

    pub const fn inkling2() -> Self {
        Self {
            hidden_dim: crate::generated_spec::BLUEPRINT_INK2_HIDDEN_DIM_1555_SSOT,
            vocab_size: crate::generated_spec::BLUEPRINT_INK2_VOCAB_1555_SSOT,
            weight_format: QuantFormat::W8A8,
            use_cauchy_schwarz_cert: true,
        }
    }

    pub const fn nemochonk() -> Self {
        Self {
            hidden_dim: crate::generated_spec::BLUEPRINT_NC_HIDDEN_DIM_1555_SSOT,
            vocab_size: crate::generated_spec::BLUEPRINT_NC_VOCAB_1555_SSOT,
            weight_format: QuantFormat::Nvfp4,
            use_cauchy_schwarz_cert: true,
        }
    }

    /// Extra VRAM in MiB required for the 5th bit plane (`ceil(V/8) * (K/64) * 32 * 2 B`).
    #[inline]
    pub const fn q5_extra_vram_mib(&self) -> u64 {
        let v_tiles8 = self.vocab_size.div_ceil(CERT_HEAD_BF16TC_TILE_V_1602_SSOT);
        let n_grp = self.hidden_dim / CERT_HEAD_BF16TC_GS_1602_SSOT;
        let bytes = v_tiles8 * n_grp * CERT_HEAD_BF16TC_VEC_K_1602_SSOT * 2;
        bytes.div_ceil(1024 * 1024) as u64
    }

    /// Selects the verified `CertHeadProxyMode` via Lean 4 `cert_head_mode_select_1602_ir`.
    #[inline]
    pub const fn select_proxy_mode(
        &self,
        sm_arch: u64,
        use_min_p: bool,
        batch_m: u64,
        free_vram_mib: u64,
    ) -> CertHeadProxyMode {
        CertHeadProxyMode::select_ssot(
            sm_arch,
            use_min_p,
            batch_m,
            free_vram_mib,
            self.q5_extra_vram_mib(),
        )
    }

    #[inline]
    pub const fn layout(&self) -> BlockStateLayout {
        BlockStateLayout {
            state_kind: BlockStateKind::None,
            per_slot_bytes: 0,
            rollback_reversible: true,
            smem_bytes: 16_384,
            max_grid_y: 64,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CertifiedHeadBlock {
    pub spec: CertifiedHeadSpec,
}

/// Per-token certified shortlist output: `(suspect_count, exact_sorted_id_score_pairs, overflowed)`.
pub type Bf16TcShortlistResult = (usize, Vec<(u32, f32)>, bool);

#[derive(Clone, Copy)]
struct Bf16TcFns {
    pack_calibrate: CUfunction,
    act_stats: CUfunction,
    proxy_scan_q4: CUfunction,
    proxy_scan_q5: CUfunction,
    seed_cutoff: CUfunction,
    topk_seed_cutoff: CUfunction,
    prune_ballot: CUfunction,
    exact_verify_greedy: CUfunction,
    exact_verify_shortlist: CUfunction,
    full_exact_ref: CUfunction,
}

/// Model-agnostic GPU driver for `CertHeadProxyMode::{Bf16TcQ4Gs64, Bf16TcQ5Gs64}` (`#1602`).
/// Operates on any BF16 `[V, K]` LM head (`V >= 1` including non-32-aligned `V`, `K % 64 == 0`,
/// `M in 1..=16`) across `sm_80..sm_121`.
pub struct Bf16TcCertHeadGpu {
    ctx: Arc<CudaContextHandle>,
    _module: CUmodule,
    fns: Bf16TcFns,
    mode: CertHeadProxyMode,
    vocab: usize,
    cols: usize,
    v_tiles8: usize,
    w_bf16: CUdeviceptr,
    d_lo4: DeviceBuf,
    d_hi1: Option<DeviceBuf>,
    d_sz: DeviceBuf,
    d_row_err: DeviceBuf,
    d_x_norm: DeviceBuf,
    d_x_gsum: DeviceBuf,
    d_hat_d: DeviceBuf,
    d_proxy_best: DeviceBuf,
    d_seed_base: DeviceBuf,
    d_tau: DeviceBuf,
    d_final_best: DeviceBuf,
    d_suspect_rows: DeviceBuf,
    d_suspect_count: DeviceBuf,
    d_retired_ctas: DeviceBuf,
    d_out_tokens: DeviceBuf,
    d_shortlist_scores: DeviceBuf,
    d_ref_logits: Option<DeviceBuf>,
}

impl Bf16TcCertHeadGpu {
    /// Returns resident packed proxy VRAM bytes (excluding per-call scratch).
    pub const fn proxy_weight_vram_bytes(vocab: usize, cols: usize, bits: usize) -> usize {
        let v_tiles8 = vocab.div_ceil(CERT_HEAD_BF16TC_TILE_V_1602_SSOT);
        let n_grp = cols / CERT_HEAD_BF16TC_GS_1602_SSOT;
        let lo4 = v_tiles8 * n_grp * CERT_HEAD_BF16TC_VEC_K_1602_SSOT * 8;
        let hi1 = if bits == 5 {
            v_tiles8 * n_grp * CERT_HEAD_BF16TC_VEC_K_1602_SSOT * 2
        } else {
            0
        };
        let sz = v_tiles8 * n_grp * CERT_HEAD_BF16TC_TILE_V_1602_SSOT * 4;
        let err = vocab * 4;
        lo4 + hi1 + sz + err
    }

    pub fn try_new(
        ctx: &Arc<CudaContextHandle>,
        w_bf16: CUdeviceptr,
        vocab: usize,
        cols: usize,
        mode: CertHeadProxyMode,
        arch: &str,
        fault_mode: i32,
    ) -> Result<Self, String> {
        let bits = mode
            .bits()
            .ok_or_else(|| "Bf16TcCertHeadGpu requires Bf16TcQ4Gs64 or Bf16TcQ5Gs64".to_string())?;
        if vocab == 0 {
            return Err("Bf16TcCertHeadGpu: vocab must be >= 1".to_string());
        }
        if cols == 0 || !cols.is_multiple_of(CERT_HEAD_BF16TC_GS_1602_SSOT) {
            return Err(format!(
                "Bf16TcCertHeadGpu: cols={cols} must be a positive multiple of {}",
                CERT_HEAD_BF16TC_GS_1602_SSOT
            ));
        }
        let v_tiles8 = vocab.div_ceil(CERT_HEAD_BF16TC_TILE_V_1602_SSOT);
        let n_grp = cols / CERT_HEAD_BF16TC_GS_1602_SSOT;

        let raw_src = "#include \"include/common/cert_head_bf16tc_sm80.cuh\"\n";
        let inlined = crate::common_cuda::inline_common_cuda(raw_src);
        let ptx = compile_cuda_to_ptx_nvrtc(&inlined, arch)?;

        let mut module: CUmodule = core::ptr::null_mut();
        unsafe {
            check_cu(
                (ctx.api.cuModuleLoadData)(&mut module, ptx.as_ptr().cast()),
                "cuModuleLoadData(cert_head_bf16tc)",
            )?;
        }
        let get_fn = |name: &str| -> Result<CUfunction, String> {
            let cstr = CString::new(name).unwrap();
            let mut f: CUfunction = core::ptr::null_mut();
            unsafe {
                check_cu(
                    (ctx.api.cuModuleGetFunction)(&mut f, module, cstr.as_ptr()),
                    name,
                )?;
            }
            Ok(f)
        };
        let fns = Bf16TcFns {
            pack_calibrate: get_fn("cert_head_bf16tc_pack_calibrate")?,
            act_stats: get_fn("cert_head_bf16tc_act_stats")?,
            proxy_scan_q4: get_fn("cert_head_bf16tc_proxy_scan_q4")?,
            proxy_scan_q5: get_fn("cert_head_bf16tc_proxy_scan_q5")?,
            seed_cutoff: get_fn("cert_head_bf16tc_seed_cutoff")?,
            topk_seed_cutoff: get_fn("cert_head_bf16tc_topk_seed_cutoff")?,
            prune_ballot: get_fn("cert_head_bf16tc_prune_ballot")?,
            exact_verify_greedy: get_fn("cert_head_bf16tc_exact_verify_greedy")?,
            exact_verify_shortlist: get_fn("cert_head_bf16tc_exact_verify_shortlist")?,
            full_exact_ref: get_fn("cert_head_bf16tc_full_exact_ref")?,
        };

        let max_m = CERT_HEAD_BF16TC_MAX_M_1602_SSOT;
        let d_lo4 = DeviceBuf::alloc_zeroed(ctx, v_tiles8 * n_grp * 32 * 8)?;
        let d_hi1 = if bits == 5 {
            Some(DeviceBuf::alloc_zeroed(ctx, v_tiles8 * n_grp * 32 * 2)?)
        } else {
            None
        };
        let d_sz = DeviceBuf::alloc_zeroed(ctx, v_tiles8 * n_grp * 8 * 4)?;
        let d_row_err = DeviceBuf::alloc_zeroed(ctx, vocab * 4)?;

        let d_x_norm = DeviceBuf::alloc_zeroed(ctx, max_m * 4)?;
        let d_x_gsum = DeviceBuf::alloc_zeroed(ctx, max_m * n_grp * 4)?;
        let d_hat_d = DeviceBuf::alloc_zeroed(ctx, max_m * vocab * 4)?;
        let d_proxy_best = DeviceBuf::alloc_zeroed(ctx, max_m * 8)?;
        let d_seed_base = DeviceBuf::alloc_zeroed(ctx, max_m * 4)?;
        let d_tau = DeviceBuf::alloc_zeroed(ctx, max_m * 4)?;
        let d_final_best = DeviceBuf::alloc_zeroed(ctx, max_m * 8)?;
        let d_suspect_rows = DeviceBuf::alloc_zeroed(ctx, max_m * CERT_HEAD_MAX_SUSPECT_ROWS * 4)?;
        let d_suspect_count = DeviceBuf::alloc_zeroed(ctx, max_m * 4)?;
        let d_retired_ctas = DeviceBuf::alloc_zeroed(ctx, max_m * 4)?;
        let d_out_tokens = DeviceBuf::alloc_zeroed(ctx, max_m * 4)?;
        let d_shortlist_scores =
            DeviceBuf::alloc_zeroed(ctx, max_m * CERT_HEAD_MAX_SUSPECT_ROWS * 4)?;

        let ch = Self {
            ctx: Arc::clone(ctx),
            _module: module,
            fns,
            mode,
            vocab,
            cols,
            v_tiles8,
            w_bf16,
            d_lo4,
            d_hi1,
            d_sz,
            d_row_err,
            d_x_norm,
            d_x_gsum,
            d_hat_d,
            d_proxy_best,
            d_seed_base,
            d_tau,
            d_final_best,
            d_suspect_rows,
            d_suspect_count,
            d_retired_ctas,
            d_out_tokens,
            d_shortlist_scores,
            d_ref_logits: None,
        };
        ch.calibrate_on_gpu(fault_mode)?;
        ctx.sync_compute()?;
        Ok(ch)
    }

    #[inline]
    pub fn mode(&self) -> CertHeadProxyMode {
        self.mode
    }

    #[inline]
    pub fn vocab(&self) -> usize {
        self.vocab
    }

    #[inline]
    pub fn cols(&self) -> usize {
        self.cols
    }

    fn launch_raw(
        &self,
        func: CUfunction,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        args: &mut [*mut c_void],
        stream: CUstream,
    ) -> Result<(), String> {
        unsafe {
            check_cu(
                (self.ctx.api.cuLaunchKernel)(
                    func,
                    grid.0,
                    grid.1,
                    grid.2,
                    block.0,
                    block.1,
                    block.2,
                    0,
                    stream,
                    args.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "cuLaunchKernel(cert_head_bf16tc)",
            )
        }
    }

    pub fn calibrate_on_gpu(&self, fault_mode: i32) -> Result<(), String> {
        let mut w = self.w_bf16;
        let mut v_i32 = self.vocab as i32;
        let mut k_i32 = self.cols as i32;
        let mut bits = self.mode.bits().unwrap_or(4);
        let mut lo4 = self.d_lo4.ptr;
        let mut hi1: CUdeviceptr = self.d_hi1.as_ref().map_or(0, |b| b.ptr);
        let mut sz = self.d_sz.ptr;
        let mut rerr = self.d_row_err.ptr;
        let mut fm = fault_mode;
        let mut args: [*mut c_void; 9] = [
            (&mut w as *mut CUdeviceptr).cast(),
            (&mut v_i32 as *mut i32).cast(),
            (&mut k_i32 as *mut i32).cast(),
            (&mut bits as *mut i32).cast(),
            (&mut lo4 as *mut CUdeviceptr).cast(),
            (&mut hi1 as *mut CUdeviceptr).cast(),
            (&mut sz as *mut CUdeviceptr).cast(),
            (&mut rerr as *mut CUdeviceptr).cast(),
            (&mut fm as *mut i32).cast(),
        ];
        self.launch_raw(
            self.fns.pack_calibrate,
            (self.v_tiles8 as u32, 1, 1),
            (256, 1, 1),
            &mut args,
            self.ctx.compute_stream,
        )
    }

    fn enqueue_stats_and_scan(
        &self,
        x_bf16: CUdeviceptr,
        m: usize,
        stream: CUstream,
    ) -> Result<(), String> {
        if m == 0 || m > CERT_HEAD_BF16TC_MAX_M_1602_SSOT {
            return Err(format!(
                "cert_head_bf16tc invalid M={m} (max={})",
                CERT_HEAD_BF16TC_MAX_M_1602_SSOT
            ));
        }
        let mut m_i32 = m as i32;
        let mut v_i32 = self.vocab as i32;
        let mut k_i32 = self.cols as i32;
        // Stage 0: act_stats (no activation quantization!)
        {
            let mut px = x_bf16;
            let mut xn = self.d_x_norm.ptr;
            let mut xg = self.d_x_gsum.ptr;
            let mut pb = self.d_proxy_best.ptr;
            let mut sc = self.d_suspect_count.ptr;
            let mut rc = self.d_retired_ctas.ptr;
            let mut args: [*mut c_void; 8] = [
                (&mut px as *mut CUdeviceptr).cast(),
                (&mut m_i32 as *mut i32).cast(),
                (&mut k_i32 as *mut i32).cast(),
                (&mut xn as *mut CUdeviceptr).cast(),
                (&mut xg as *mut CUdeviceptr).cast(),
                (&mut pb as *mut CUdeviceptr).cast(),
                (&mut sc as *mut CUdeviceptr).cast(),
                (&mut rc as *mut CUdeviceptr).cast(),
            ];
            self.launch_raw(
                self.fns.act_stats,
                (m as u32, 1, 1),
                (256, 1, 1),
                &mut args,
                stream,
            )?;
        }
        // Stage 1: m16n8k16 BF16-TC proxy scan (4-bit or 5-bit)
        let grid_x = self.v_tiles8.div_ceil(8) as u32;
        if let Some(ref hi1_buf) = self.d_hi1 {
            let mut lo4 = self.d_lo4.ptr;
            let mut hi1 = hi1_buf.ptr;
            let mut sz = self.d_sz.ptr;
            let mut px = x_bf16;
            let mut xg = self.d_x_gsum.ptr;
            let mut hd = self.d_hat_d.ptr;
            let mut pb = self.d_proxy_best.ptr;
            let mut args: [*mut c_void; 10] = [
                (&mut lo4 as *mut CUdeviceptr).cast(),
                (&mut hi1 as *mut CUdeviceptr).cast(),
                (&mut sz as *mut CUdeviceptr).cast(),
                (&mut px as *mut CUdeviceptr).cast(),
                (&mut xg as *mut CUdeviceptr).cast(),
                (&mut hd as *mut CUdeviceptr).cast(),
                (&mut pb as *mut CUdeviceptr).cast(),
                (&mut v_i32 as *mut i32).cast(),
                (&mut k_i32 as *mut i32).cast(),
                (&mut m_i32 as *mut i32).cast(),
            ];
            self.launch_raw(
                self.fns.proxy_scan_q5,
                (grid_x, 1, 1),
                (256, 1, 1),
                &mut args,
                stream,
            )?;
        } else {
            let mut lo4 = self.d_lo4.ptr;
            let mut sz = self.d_sz.ptr;
            let mut px = x_bf16;
            let mut xg = self.d_x_gsum.ptr;
            let mut hd = self.d_hat_d.ptr;
            let mut pb = self.d_proxy_best.ptr;
            let mut args: [*mut c_void; 9] = [
                (&mut lo4 as *mut CUdeviceptr).cast(),
                (&mut sz as *mut CUdeviceptr).cast(),
                (&mut px as *mut CUdeviceptr).cast(),
                (&mut xg as *mut CUdeviceptr).cast(),
                (&mut hd as *mut CUdeviceptr).cast(),
                (&mut pb as *mut CUdeviceptr).cast(),
                (&mut v_i32 as *mut i32).cast(),
                (&mut k_i32 as *mut i32).cast(),
                (&mut m_i32 as *mut i32).cast(),
            ];
            self.launch_raw(
                self.fns.proxy_scan_q4,
                (grid_x, 1, 1),
                (256, 1, 1),
                &mut args,
                stream,
            )?;
        }
        Ok(())
    }

    fn enqueue_prune(&self, m: usize, keep_seeds: i32, stream: CUstream) -> Result<(), String> {
        let mut hd = self.d_hat_d.ptr;
        let mut rerr = self.d_row_err.ptr;
        let mut xn = self.d_x_norm.ptr;
        let mut tau = self.d_tau.ptr;
        let mut sb = self.d_seed_base.ptr;
        let mut sr = self.d_suspect_rows.ptr;
        let mut sc = self.d_suspect_count.ptr;
        let mut v_i32 = self.vocab as i32;
        let mut k_i32 = self.cols as i32;
        let mut ks = keep_seeds;
        let mut args: [*mut c_void; 10] = [
            (&mut hd as *mut CUdeviceptr).cast(),
            (&mut rerr as *mut CUdeviceptr).cast(),
            (&mut xn as *mut CUdeviceptr).cast(),
            (&mut tau as *mut CUdeviceptr).cast(),
            (&mut sb as *mut CUdeviceptr).cast(),
            (&mut sr as *mut CUdeviceptr).cast(),
            (&mut sc as *mut CUdeviceptr).cast(),
            (&mut v_i32 as *mut i32).cast(),
            (&mut k_i32 as *mut i32).cast(),
            (&mut ks as *mut i32).cast(),
        ];
        self.launch_raw(
            self.fns.prune_ballot,
            (self.vocab.div_ceil(1024) as u32, m as u32, 1),
            (256, 1, 1),
            &mut args,
            stream,
        )
    }

    /// Runs certified greedy argmax for `M in 1..=16` rows. Returns `(tokens, suspect_counts)`.
    pub fn greedy_argmax_batch(
        &self,
        x_bf16: CUdeviceptr,
        m: usize,
        fault_mode: i32,
    ) -> Result<(Vec<u32>, Vec<usize>), String> {
        let stream = self.ctx.compute_stream;
        self.enqueue_stats_and_scan(x_bf16, m, stream)?;
        // Seed cutoff (Greedy: mode_flag = 0)
        {
            let mut w = self.w_bf16;
            let mut px = x_bf16;
            let mut pb = self.d_proxy_best.ptr;
            let mut sb = self.d_seed_base.ptr;
            let mut tau = self.d_tau.ptr;
            let mut fb = self.d_final_best.ptr;
            let mut v_i32 = self.vocab as i32;
            let mut k_i32 = self.cols as i32;
            let mut mf = 0i32;
            let mut gap = 0.0f32;
            let mut args: [*mut c_void; 10] = [
                (&mut w as *mut CUdeviceptr).cast(),
                (&mut px as *mut CUdeviceptr).cast(),
                (&mut pb as *mut CUdeviceptr).cast(),
                (&mut sb as *mut CUdeviceptr).cast(),
                (&mut tau as *mut CUdeviceptr).cast(),
                (&mut fb as *mut CUdeviceptr).cast(),
                (&mut v_i32 as *mut i32).cast(),
                (&mut k_i32 as *mut i32).cast(),
                (&mut mf as *mut i32).cast(),
                (&mut gap as *mut f32).cast(),
            ];
            self.launch_raw(
                self.fns.seed_cutoff,
                (1, m as u32, 1),
                (256, 1, 1),
                &mut args,
                stream,
            )?;
        }
        self.enqueue_prune(m, 0, stream)?;
        // Exact verify greedy
        {
            let mut w = self.w_bf16;
            let mut px = x_bf16;
            let mut sr = self.d_suspect_rows.ptr;
            let mut sc = self.d_suspect_count.ptr;
            let mut pb = self.d_proxy_best.ptr;
            let mut fb = self.d_final_best.ptr;
            let mut rc = self.d_retired_ctas.ptr;
            let mut ot = self.d_out_tokens.ptr;
            let mut v_i32 = self.vocab as i32;
            let mut k_i32 = self.cols as i32;
            let mut fm = fault_mode;
            let mut args: [*mut c_void; 11] = [
                (&mut w as *mut CUdeviceptr).cast(),
                (&mut px as *mut CUdeviceptr).cast(),
                (&mut sr as *mut CUdeviceptr).cast(),
                (&mut sc as *mut CUdeviceptr).cast(),
                (&mut pb as *mut CUdeviceptr).cast(),
                (&mut fb as *mut CUdeviceptr).cast(),
                (&mut rc as *mut CUdeviceptr).cast(),
                (&mut ot as *mut CUdeviceptr).cast(),
                (&mut v_i32 as *mut i32).cast(),
                (&mut k_i32 as *mut i32).cast(),
                (&mut fm as *mut i32).cast(),
            ];
            self.launch_raw(
                self.fns.exact_verify_greedy,
                (32, m as u32, 1),
                (256, 1, 1),
                &mut args,
                stream,
            )?;
        }
        self.ctx.sync_compute()?;
        let mut toks = vec![0u32; m];
        let mut cnts_i32 = vec![0i32; m];
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyDtoH_v2)(
                    toks.as_mut_ptr().cast(),
                    self.d_out_tokens.ptr,
                    m * 4,
                ),
                "DtoH(bf16tc_out_tokens)",
            )?;
            check_cu(
                (self.ctx.api.cuMemcpyDtoH_v2)(
                    cnts_i32.as_mut_ptr().cast(),
                    self.d_suspect_count.ptr,
                    m * 4,
                ),
                "DtoH(bf16tc_suspect_count)",
            )?;
        }
        Ok((
            toks,
            cnts_i32.into_iter().map(|c| c.max(0) as usize).collect(),
        ))
    }

    /// Runs certified analytical `min_p` or `Top-K` shortlist for `M in 1..=16` rows.
    /// When `min_p_temp` is `Some((temp, min_p))`, uses analytical `min_p` cutoff; otherwise uses `top_k`.
    pub fn shortlist_batch(
        &self,
        x_bf16: CUdeviceptr,
        m: usize,
        min_p_temp: Option<(f32, f32)>,
        top_k: usize,
        fault_mode: i32,
    ) -> Result<Vec<Bf16TcShortlistResult>, String> {
        let stream = self.ctx.compute_stream;
        self.enqueue_stats_and_scan(x_bf16, m, stream)?;
        if let Some((temp, min_p)) = min_p_temp {
            let mut gap = compute_min_p_gap_ru(temp, min_p)?;
            let mut w = self.w_bf16;
            let mut px = x_bf16;
            let mut pb = self.d_proxy_best.ptr;
            let mut sb = self.d_seed_base.ptr;
            let mut tau = self.d_tau.ptr;
            let mut fb = self.d_final_best.ptr;
            let mut v_i32 = self.vocab as i32;
            let mut k_i32 = self.cols as i32;
            let mut mf = 2i32;
            let mut args: [*mut c_void; 10] = [
                (&mut w as *mut CUdeviceptr).cast(),
                (&mut px as *mut CUdeviceptr).cast(),
                (&mut pb as *mut CUdeviceptr).cast(),
                (&mut sb as *mut CUdeviceptr).cast(),
                (&mut tau as *mut CUdeviceptr).cast(),
                (&mut fb as *mut CUdeviceptr).cast(),
                (&mut v_i32 as *mut i32).cast(),
                (&mut k_i32 as *mut i32).cast(),
                (&mut mf as *mut i32).cast(),
                (&mut gap as *mut f32).cast(),
            ];
            self.launch_raw(
                self.fns.seed_cutoff,
                (1, m as u32, 1),
                (256, 1, 1),
                &mut args,
                stream,
            )?;
        } else {
            let mut w = self.w_bf16;
            let mut px = x_bf16;
            let mut hd = self.d_hat_d.ptr;
            let mut sb = self.d_seed_base.ptr;
            let mut tau = self.d_tau.ptr;
            let mut v_i32 = self.vocab as i32;
            let mut k_i32 = self.cols as i32;
            let mut tk = top_k.clamp(1, 64) as i32;
            let mut args: [*mut c_void; 8] = [
                (&mut w as *mut CUdeviceptr).cast(),
                (&mut px as *mut CUdeviceptr).cast(),
                (&mut hd as *mut CUdeviceptr).cast(),
                (&mut sb as *mut CUdeviceptr).cast(),
                (&mut tau as *mut CUdeviceptr).cast(),
                (&mut v_i32 as *mut i32).cast(),
                (&mut k_i32 as *mut i32).cast(),
                (&mut tk as *mut i32).cast(),
            ];
            self.launch_raw(
                self.fns.topk_seed_cutoff,
                (1, m as u32, 1),
                (256, 1, 1),
                &mut args,
                stream,
            )?;
        }
        self.enqueue_prune(m, 1, stream)?;
        // Exact verify shortlist
        {
            let mut w = self.w_bf16;
            let mut px = x_bf16;
            let mut sr = self.d_suspect_rows.ptr;
            let mut sc = self.d_suspect_count.ptr;
            let mut hd = self.d_hat_d.ptr;
            let mut os = self.d_shortlist_scores.ptr;
            let mut v_i32 = self.vocab as i32;
            let mut k_i32 = self.cols as i32;
            let mut fm = fault_mode;
            let mut args: [*mut c_void; 9] = [
                (&mut w as *mut CUdeviceptr).cast(),
                (&mut px as *mut CUdeviceptr).cast(),
                (&mut sr as *mut CUdeviceptr).cast(),
                (&mut sc as *mut CUdeviceptr).cast(),
                (&mut hd as *mut CUdeviceptr).cast(),
                (&mut os as *mut CUdeviceptr).cast(),
                (&mut v_i32 as *mut i32).cast(),
                (&mut k_i32 as *mut i32).cast(),
                (&mut fm as *mut i32).cast(),
            ];
            self.launch_raw(
                self.fns.exact_verify_shortlist,
                (32, m as u32, 1),
                (256, 1, 1),
                &mut args,
                stream,
            )?;
        }
        self.ctx.sync_compute()?;
        let mut cnts = vec![0i32; m];
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyDtoH_v2)(
                    cnts.as_mut_ptr().cast(),
                    self.d_suspect_count.ptr,
                    m * 4,
                ),
                "DtoH(bf16tc_shortlist_cnt)",
            )?;
        }
        let mut out = Vec::with_capacity(m);
        for (mi, &cnt_raw) in cnts.iter().enumerate() {
            let cnt = cnt_raw.max(0) as usize;
            if cnt > CERT_HEAD_MAX_SUSPECT_ROWS {
                out.push((cnt, Vec::new(), true));
                continue;
            }
            let mut rows = vec![0i32; cnt];
            let mut scores = vec![0.0f32; cnt];
            if cnt > 0 {
                let off = (mi * CERT_HEAD_MAX_SUSPECT_ROWS * 4) as u64;
                unsafe {
                    check_cu(
                        (self.ctx.api.cuMemcpyDtoH_v2)(
                            rows.as_mut_ptr().cast(),
                            self.d_suspect_rows.ptr + off,
                            cnt * 4,
                        ),
                        "DtoH(bf16tc_sus_rows)",
                    )?;
                    check_cu(
                        (self.ctx.api.cuMemcpyDtoH_v2)(
                            scores.as_mut_ptr().cast(),
                            self.d_shortlist_scores.ptr + off,
                            cnt * 4,
                        ),
                        "DtoH(bf16tc_sus_scores)",
                    )?;
                }
            }
            let mut pairs: Vec<(u32, f32)> = rows
                .into_iter()
                .zip(scores)
                .map(|(r, s)| (r as u32, s))
                .collect();
            pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            out.push((cnt, pairs, false));
        }
        Ok(out)
    }

    /// Runs the full-vocab exact BF16 reference LM head (golden oracle & ABBA baseline).
    pub fn full_exact_ref_batch(
        &mut self,
        x_bf16: CUdeviceptr,
        m: usize,
    ) -> Result<Vec<Vec<f32>>, String> {
        let need_bytes = m * self.vocab * 4;
        if self
            .d_ref_logits
            .as_ref()
            .is_none_or(|b| b.byte_len < need_bytes)
        {
            self.d_ref_logits = Some(DeviceBuf::alloc_zeroed(&self.ctx, need_bytes)?);
        }
        let ref_ptr = self.d_ref_logits.as_ref().unwrap().ptr;
        let mut w = self.w_bf16;
        let mut px = x_bf16;
        let mut ol = ref_ptr;
        let mut v_i32 = self.vocab as i32;
        let mut k_i32 = self.cols as i32;
        let mut args: [*mut c_void; 5] = [
            (&mut w as *mut CUdeviceptr).cast(),
            (&mut px as *mut CUdeviceptr).cast(),
            (&mut ol as *mut CUdeviceptr).cast(),
            (&mut v_i32 as *mut i32).cast(),
            (&mut k_i32 as *mut i32).cast(),
        ];
        self.launch_raw(
            self.fns.full_exact_ref,
            (self.v_tiles8 as u32, m as u32, 1),
            (256, 1, 1),
            &mut args,
            self.ctx.compute_stream,
        )?;
        self.ctx.sync_compute()?;
        let mut flat = vec![0.0f32; m * self.vocab];
        unsafe {
            check_cu(
                (self.ctx.api.cuMemcpyDtoH_v2)(flat.as_mut_ptr().cast(), ref_ptr, need_bytes),
                "DtoH(bf16tc_full_ref)",
            )?;
        }
        Ok(flat.chunks(self.vocab).map(|c| c.to_vec()).collect())
    }
}
