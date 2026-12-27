//! Helper routines factored out of `prefill.rs` to stay within the 150 KiB module budget.
use core::ffi::c_void;

use crate::cuda_ffi::CUdeviceptr;

use super::*;

/// Issue `#768` Track 1: Exact `md_is_fp8` / `md_is_bf16` flag selector for the `BlockQuant`
/// `q4_pf_hc_norm4_fused_inj` path (`100%` consistent with the `Q4HcPfW8` path at `prefill.rs:1039`).
/// Whenever `pf_moe_nvfp4_down_w4a4_bm64` emits FP8 block-32 (`!loop_on`), `0x800` MUST be passed
/// instead of `0x100` (BF16).
#[inline]
pub(crate) fn pf_hc_bq_md_flags(md_is_bf16: bool, md_is_flist_fp8: bool, loop_on: bool) -> i32 {
    if (md_is_bf16 && !loop_on) || md_is_flist_fp8 {
        0x800
    } else if md_is_bf16 {
        0x100
    } else {
        0
    }
}

/// The Down kernel writes block-32 FP8 only when given a scale buffer.
/// Keep that pointer and the format consumed before PLE in sync.
#[inline]
pub(super) fn pf_down_storage(
    down: CUdeviceptr,
    b: usize,
    loop_on: bool,
    next_hc_fuses_norm: bool,
    fallback_flags: i32,
) -> (CUdeviceptr, i32) {
    if !loop_on && b >= 32 && next_hc_fuses_norm {
        (down + (b * Q4_TOP_K * Q4_D) as u64, 0x800)
    } else {
        (0, fallback_flags)
    }
}

impl Qwen4GpuEngine {
    // Fold the pending MoE output exactly once. Keep the same rounding, layout and
    // packed MoE formats as prefill, without computing RMS, mixing or new gates.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn fold_before_ple(
        &self,
        mut state: CUdeviceptr,
        mut branch: CUdeviceptr,
        mut down: CUdeviceptr,
        mut shared: CUdeviceptr,
        mut gate: CUdeviceptr,
        mut inj: CUdeviceptr,
        mut flags: i32,
        mut rows: i32,
    ) -> Result<(), String> {
        debug_assert!(rows > 0 && inj != 0 && (branch != 0 || down != 0));
        let mut null: CUdeviceptr = 0;
        let empty = (&mut null as *mut CUdeviceptr).cast();
        let mut fmt = -1i32;
        let mut args: [*mut c_void; 16] = [
            (&mut state as *mut CUdeviceptr).cast(),
            (&mut branch as *mut CUdeviceptr).cast(),
            (&mut down as *mut CUdeviceptr).cast(),
            (&mut shared as *mut CUdeviceptr).cast(),
            (&mut gate as *mut CUdeviceptr).cast(),
            (&mut inj as *mut CUdeviceptr).cast(),
            empty,
            empty,
            empty,
            empty,
            empty,
            empty,
            empty,
            (&mut fmt as *mut i32).cast(),
            (&mut flags as *mut i32).cast(),
            (&mut rows as *mut i32).cast(),
        ];
        self.launch(
            self.fns.pf_hc_norm4_fused_inj,
            (rows as u32).div_ceil(4),
            1,
            256,
            &mut args,
        )
    }
}
