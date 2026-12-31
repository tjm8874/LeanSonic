//! Issue `#1686`: NaN-Sentinel OOB Guard Margins, Non-Contiguous Strided `0-ULP` GPU Parity,
//! and Event-Synchronized ABBA Timing-Integrity Harness (`robust-kbench`, `arXiv:2509.14279`).
//!
//! Clean-room GPU verification primitives backed by
//! `spec/LeanSonic/Proofs/CudaFfiUnsafeContracts.lean`:
//!   1. `SentinelStridedBufferF32` / `SentinelStridedBufferU32`: wraps a logical `[rows, cols]`
//!      tensor with non-contiguous `row_stride >= cols` inside head (`[0..guard_elems)`),
//!      inter-row gap (`[cols..row_stride)`), and tail (`[end..total_elems)`) sentinel margins
//!      poisoned with IEEE-754 quiet-NaN `0x7FC0_1686` (`f32`) or `0xDEAD_BEEF` (`u32`).
//!   2. `verify_sentinels_intact` & `verify_zero_ulp_strided_f32`: detects any 1-element OOB
//!      over-write into head/inter-row/tail padding AND any silent OOB read of sentinel NaNs
//!      propagating into output lanes (`to_bits()` bit-exact `0-ULP` check).
//!   3. `measure_event_synced_kernel_ms_1686`: isolates warmup launches and enforces explicit
//!      `cuEventSynchronize` + `cuEventQuery == CUDA_SUCCESS` before `cuEventElapsedTime` so
//!      incomplete-stream timing cheats are structurally impossible.

use std::sync::Arc;

use crate::cuda_ffi::{check_cu, CUdeviceptr, CUevent, CudaContextHandle, DeviceBuf, CUDA_SUCCESS};
use crate::generated_low_ir::{
    cuda_ffi_strided_span_valid_1686_ir, cuda_ffi_strided_total_elems_1686_ir,
};
use crate::generated_spec::{
    CUDA_FFI_DEFAULT_GUARD_ELEMS_1686_SSOT, CUDA_FFI_INT_SENTINEL_U32_BITS_1686_SSOT,
    CUDA_FFI_NAN_SENTINEL_F32_BITS_1686_SSOT,
};

/// Canonical IEEE-754 quiet-NaN bit pattern (`0x7FC0_1686`) certified in
/// `CudaFfiUnsafeContracts.lean::cuda_ffi_nan_and_int_sentinels_certified_1686`.
pub const NAN_SENTINEL_F32_BITS_1686: u32 = CUDA_FFI_NAN_SENTINEL_F32_BITS_1686_SSOT;
/// Canonical 32-bit integer/packed-word canary (`0xDEAD_BEEF`).
pub const INT_SENTINEL_U32_BITS_1686: u32 = CUDA_FFI_INT_SENTINEL_U32_BITS_1686_SSOT;
/// Default head/tail guard margin in 32-bit elements (`64` elems = `256 B`).
pub const DEFAULT_GUARD_ELEMS_1686: usize = CUDA_FFI_DEFAULT_GUARD_ELEMS_1686_SSOT;

#[inline]
pub fn nan_sentinel_f32_1686() -> f32 {
    f32::from_bits(NAN_SENTINEL_F32_BITS_1686)
}

/// Location of a corrupted sentinel word inside a guarded strided buffer (`#1686`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SentinelViolation1686 {
    HeadGuard {
        elem_idx: usize,
        expected_bits: u32,
        actual_bits: u32,
    },
    InterRowGap {
        row: usize,
        col: usize,
        expected_bits: u32,
        actual_bits: u32,
    },
    TailGuard {
        elem_idx: usize,
        expected_bits: u32,
        actual_bits: u32,
    },
}

/// Host + GPU strided 32-bit word buffer with head, inter-row gap, and tail sentinel canaries.
pub struct SentinelStridedWords1686 {
    pub rows: usize,
    pub cols: usize,
    pub row_stride: usize,
    pub guard_elems: usize,
    pub sentinel_bits: u32,
    pub total_elems: usize,
    pub d_buf: DeviceBuf,
}

impl SentinelStridedWords1686 {
    /// Allocates a sentinel-poisoned strided buffer on `ctx` and populates `[rows, cols]` payload
    /// words from `init_word(row, col)` while poisoning head, inter-row gap, and tail words with
    /// `sentinel_bits`.
    pub fn alloc_with_init<F>(
        ctx: &Arc<CudaContextHandle>,
        rows: usize,
        cols: usize,
        row_stride: usize,
        guard_elems: usize,
        sentinel_bits: u32,
        mut init_word: F,
    ) -> Result<Self, String>
    where
        F: FnMut(usize, usize) -> u32,
    {
        if !cuda_ffi_strided_span_valid_1686_ir(
            rows as u64,
            cols as u64,
            row_stride as u64,
            guard_elems as u64,
            4,
        ) {
            return Err(format!(
                "SentinelStridedWords1686 rejected dimensions: rows={rows}, cols={cols}, row_stride={row_stride}, guard_elems={guard_elems}"
            ));
        }
        let total_elems = cuda_ffi_strided_total_elems_1686_ir(
            rows as u64,
            cols as u64,
            row_stride as u64,
            guard_elems as u64,
        ) as usize;
        let mut host_words = vec![sentinel_bits; total_elems];
        for r in 0..rows {
            let base = guard_elems + r * row_stride;
            for c in 0..cols {
                host_words[base + c] = init_word(r, c);
            }
        }
        let host_bytes: Vec<u8> = host_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let d_buf = DeviceBuf::from_host_bytes(ctx, &host_bytes)?;
        ctx.sync_compute()?;
        Ok(Self {
            rows,
            cols,
            row_stride,
            guard_elems,
            sentinel_bits,
            total_elems,
            d_buf,
        })
    }

    /// Allocates an `f32` strided buffer poisoned with quiet-NaN `0x7FC0_1686` sentinels.
    pub fn alloc_f32<F>(
        ctx: &Arc<CudaContextHandle>,
        rows: usize,
        cols: usize,
        row_stride: usize,
        guard_elems: usize,
        mut init_f32: F,
    ) -> Result<Self, String>
    where
        F: FnMut(usize, usize) -> f32,
    {
        Self::alloc_with_init(
            ctx,
            rows,
            cols,
            row_stride,
            guard_elems,
            NAN_SENTINEL_F32_BITS_1686,
            |r, c| init_f32(r, c).to_bits(),
        )
    }

    /// Allocates a `u32` strided buffer poisoned with `0xDEAD_BEEF` sentinels.
    pub fn alloc_u32<F>(
        ctx: &Arc<CudaContextHandle>,
        rows: usize,
        cols: usize,
        row_stride: usize,
        guard_elems: usize,
        init_u32: F,
    ) -> Result<Self, String>
    where
        F: FnMut(usize, usize) -> u32,
    {
        Self::alloc_with_init(
            ctx,
            rows,
            cols,
            row_stride,
            guard_elems,
            INT_SENTINEL_U32_BITS_1686,
            init_u32,
        )
    }

    /// Device pointer to logical element `(0, 0)` (immediately after the head guard margin).
    #[inline]
    pub fn payload_ptr(&self) -> CUdeviceptr {
        self.d_buf.ptr + (self.guard_elems * 4) as u64
    }

    /// Reads the entire guarded buffer back to host words and checks head, inter-row gap, and
    /// tail sentinel integrity, returning all active `[rows * cols]` payload words on success.
    pub fn readback_and_verify_sentinels(&self) -> Result<Vec<u32>, SentinelViolation1686> {
        let mut raw_bytes = vec![0u8; self.total_elems * 4];
        self.d_buf
            .copy_to_host_bytes(&mut raw_bytes)
            .expect("D2H sentinel readback");
        let words: Vec<u32> = raw_bytes
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        verify_host_strided_sentinels_1686(
            &words,
            self.rows,
            self.cols,
            self.row_stride,
            self.guard_elems,
            self.sentinel_bits,
        )
    }

    /// Verifies both 100% sentinel preservation AND bit-exact `0-ULP` `f32` parity against
    /// `expected_row_major` (`rows * cols` elements).
    pub fn verify_zero_ulp_f32(&self, expected_row_major: &[f32]) -> Result<(), String> {
        if expected_row_major.len() != self.rows * self.cols {
            return Err(format!(
                "expected_row_major length {} != rows*cols {}",
                expected_row_major.len(),
                self.rows * self.cols
            ));
        }
        let payload_bits = self
            .readback_and_verify_sentinels()
            .map_err(|v| format!("sentinel OOB corruption detected: {v:?}"))?;
        for (idx, (&got_bits, &exp_val)) in payload_bits
            .iter()
            .zip(expected_row_major.iter())
            .enumerate()
        {
            let exp_bits = exp_val.to_bits();
            if got_bits != exp_bits {
                let r = idx / self.cols.max(1);
                let c = idx % self.cols.max(1);
                return Err(format!(
                    "0-ULP strided parity mismatch at (row={r}, col={c}): got={} (0x{got_bits:08x}), expected={exp_val} (0x{exp_bits:08x})",
                    f32::from_bits(got_bits)
                ));
            }
        }
        Ok(())
    }
}

/// Pure host verifier checking head guard, inter-row padding gaps, and tail guard (`#1686`).
pub fn verify_host_strided_sentinels_1686(
    words: &[u32],
    rows: usize,
    cols: usize,
    row_stride: usize,
    guard_elems: usize,
    sentinel_bits: u32,
) -> Result<Vec<u32>, SentinelViolation1686> {
    for (i, &w) in words[..guard_elems].iter().enumerate() {
        if w != sentinel_bits {
            return Err(SentinelViolation1686::HeadGuard {
                elem_idx: i,
                expected_bits: sentinel_bits,
                actual_bits: w,
            });
        }
    }
    let mut payload = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        let row_base = guard_elems + r * row_stride;
        payload.extend_from_slice(&words[row_base..row_base + cols]);
        if r + 1 < rows && cols < row_stride {
            for c in cols..row_stride {
                let w = words[row_base + c];
                if w != sentinel_bits {
                    return Err(SentinelViolation1686::InterRowGap {
                        row: r,
                        col: c,
                        expected_bits: sentinel_bits,
                        actual_bits: w,
                    });
                }
            }
        }
    }
    let tail_start = if rows == 0 {
        guard_elems
    } else {
        guard_elems + (rows - 1) * row_stride + cols
    };
    for (off, &w) in words[tail_start..].iter().enumerate() {
        if w != sentinel_bits {
            return Err(SentinelViolation1686::TailGuard {
                elem_idx: tail_start + off,
                expected_bits: sentinel_bits,
                actual_bits: w,
            });
        }
    }
    Ok(payload)
}

/// Warmup-isolated, `cuEventSynchronize` + `cuEventQuery`-verified GPU timing helper (`#1686`,
/// `robust-kbench` `arXiv:2509.14279`): guarantees warmup launches complete and finish draining
/// before start-event recording, and verifies end-event completion before `cuEventElapsedTime`.
pub fn measure_event_synced_kernel_ms_1686<F>(
    ctx: &CudaContextHandle,
    warmup_iters: usize,
    timed_iters: usize,
    mut launch_once: F,
) -> Result<f64, String>
where
    F: FnMut() -> Result<(), String>,
{
    if timed_iters == 0 {
        return Err("measure_event_synced_kernel_ms_1686 requires timed_iters >= 1".into());
    }
    let elapsed_fn = ctx
        .api
        .cuEventElapsedTime
        .ok_or_else(|| "cuEventElapsedTime unavailable on active CUDA driver".to_string())?;
    for _ in 0..warmup_iters {
        launch_once()?;
    }
    ctx.sync_compute()?;

    let mut ev_start: CUevent = core::ptr::null_mut();
    let mut ev_end: CUevent = core::ptr::null_mut();
    unsafe {
        check_cu(
            (ctx.api.cuEventCreate)(&mut ev_start, 0),
            "cuEventCreate(start_1686)",
        )?;
    }
    let create_end = unsafe {
        check_cu(
            (ctx.api.cuEventCreate)(&mut ev_end, 0),
            "cuEventCreate(end_1686)",
        )
    };
    if let Err(e) = create_end {
        unsafe {
            let _ = (ctx.api.cuEventDestroy_v2)(ev_start);
        }
        return Err(e);
    }

    let res = (|| -> Result<f64, String> {
        unsafe {
            check_cu(
                (ctx.api.cuEventRecord)(ev_start, ctx.compute_stream),
                "cuEventRecord(start_1686)",
            )?;
        }
        for _ in 0..timed_iters {
            launch_once()?;
        }
        unsafe {
            check_cu(
                (ctx.api.cuEventRecord)(ev_end, ctx.compute_stream),
                "cuEventRecord(end_1686)",
            )?;
            check_cu(
                (ctx.api.cuEventSynchronize)(ev_end),
                "cuEventSynchronize(end_1686)",
            )?;
            let q_start = (ctx.api.cuEventQuery)(ev_start);
            let q_end = (ctx.api.cuEventQuery)(ev_end);
            if q_start != CUDA_SUCCESS || q_end != CUDA_SUCCESS {
                return Err(format!(
                    "event completion integrity failure: query(start)={q_start}, query(end)={q_end}"
                ));
            }
            let mut ms: f32 = 0.0;
            check_cu(
                elapsed_fn(&mut ms, ev_start, ev_end),
                "cuEventElapsedTime(1686)",
            )?;
            if !ms.is_finite() || ms < 0.0 {
                return Err(format!(
                    "non-finite or negative CUDA event elapsed ms: {ms}"
                ));
            }
            Ok((ms as f64) / (timed_iters as f64))
        }
    })();

    unsafe {
        let _ = (ctx.api.cuEventDestroy_v2)(ev_end);
        let _ = (ctx.api.cuEventDestroy_v2)(ev_start);
    }
    res
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn red_green_1686_nan_sentinel_and_strided_host_verifier_catches_1elem_oob() {
        let nan_v = nan_sentinel_f32_1686();
        assert!(nan_v.is_nan(), "0x7FC01686 must decode to an IEEE-754 NaN");

        let (rows, cols, stride, guard) = (5usize, 7usize, 11usize, 16usize);
        assert!(cuda_ffi_strided_span_valid_1686_ir(
            rows as u64,
            cols as u64,
            stride as u64,
            guard as u64,
            4
        ));
        // Reject stride < cols!
        assert!(!cuda_ffi_strided_span_valid_1686_ir(5, 8, 7, 16, 4));

        let total = cuda_ffi_strided_total_elems_1686_ir(
            rows as u64,
            cols as u64,
            stride as u64,
            guard as u64,
        ) as usize;
        assert_eq!(total, 2 * 16 + 4 * 11 + 7);

        let mut clean = vec![NAN_SENTINEL_F32_BITS_1686; total];
        for r in 0..rows {
            for c in 0..cols {
                clean[guard + r * stride + c] = ((r * 100 + c) as f32).to_bits();
            }
        }
        let extracted = verify_host_strided_sentinels_1686(
            &clean,
            rows,
            cols,
            stride,
            guard,
            NAN_SENTINEL_F32_BITS_1686,
        )
        .expect("clean strided buffer must pass");
        assert_eq!(extracted.len(), rows * cols);

        // Planted 1-element OOB write into head guard (`guard - 1`):
        let mut bad_head = clean.clone();
        bad_head[guard - 1] = 0;
        assert!(matches!(
            verify_host_strided_sentinels_1686(
                &bad_head,
                rows,
                cols,
                stride,
                guard,
                NAN_SENTINEL_F32_BITS_1686,
            ),
            Err(SentinelViolation1686::HeadGuard { elem_idx: 15, .. })
        ));

        // Planted 1-element OOB write into inter-row gap (`row = 2, col = cols`):
        let mut bad_gap = clean.clone();
        bad_gap[guard + 2 * stride + cols] = 0x3F80_0000;
        assert!(matches!(
            verify_host_strided_sentinels_1686(
                &bad_gap,
                rows,
                cols,
                stride,
                guard,
                NAN_SENTINEL_F32_BITS_1686,
            ),
            Err(SentinelViolation1686::InterRowGap { row: 2, col: 7, .. })
        ));

        // Planted 1-element OOB write into tail guard (`last_row_end`):
        let mut bad_tail = clean.clone();
        let tail0 = guard + (rows - 1) * stride + cols;
        bad_tail[tail0] = 0;
        assert!(matches!(
            verify_host_strided_sentinels_1686(
                &bad_tail,
                rows,
                cols,
                stride,
                guard,
                NAN_SENTINEL_F32_BITS_1686,
            ),
            Err(SentinelViolation1686::TailGuard { elem_idx, .. }) if elem_idx == tail0
        ));
    }
}
