//! Lean 4 SSOT Rust ⇄ CUDA/C FFI Pointer Provenance, Tree Borrows Non-Aliasing (`#1318`),
//! and Complete CUDA Driver FFI Boundary Safety Contracts (`#1686`, `KaPilot` `arXiv:2607.21957`).
//!
//! Clean-room runtime contracts backed by `spec/LeanSonic/Proofs/FfiBorrowContract.lean` and
//! `spec/LeanSonic/Proofs/CudaFfiUnsafeContracts.lean` (`generated_low_ir.rs` & `generated_spec.rs`):
//!   - Production path: zero-allocation `#[inline(always)]` host/device FFI boundary guards covering
//!     `cuMemcpy(HtoD|DtoH)*`, `cuMemsetD8*`, `cuMemsetD32Async`, `cuMemcpyDtoDAsync_v2`,
//!     `cuMemcpyBatchAsync*`, `cuMemHostRegister_v2`, `cuMemAddressReserve`, `cuMemMap`, and
//!     `cuLaunchKernel` / `cuLaunchKernelEx`.
//!   - Audit / test path: `FfiProvenanceTracker` enforces Tree Borrows pointer-tag permissions
//!     (`Reserved` / `Active` / `Frozen` / `Disabled`), concurrent DMA span disjointness, and
//!     in-flight reborrow rejection before stream synchronization.

use core::ffi::c_void;
use std::collections::BTreeMap;

use crate::generated_low_ir::{
    cuda_ffi_batch_entry_valid_1686_ir, cuda_ffi_batch_header_valid_1686_ir,
    cuda_ffi_dtod_valid_1686_ir, cuda_ffi_host_register_valid_1686_ir,
    cuda_ffi_launch_valid_1686_ir, cuda_ffi_memset_d32_valid_1686_ir,
    cuda_ffi_memset_d8_valid_1686_ir, cuda_ffi_vmm_map_valid_1686_ir,
    cuda_ffi_vmm_reserve_valid_1686_ir, ffi_reborrow_allowed_1318_ir, ffi_span_valid_1318_ir,
    ffi_spans_non_aliasing_1318_ir, ffi_tree_borrow_step_1318_ir,
};
use crate::generated_spec::{
    FFI_BORROW_MAX_INFLIGHT_SPANS_1318_SSOT, FFI_BORROW_PERM_ACTIVE_1318_SSOT,
    FFI_BORROW_PERM_DISABLED_1318_SSOT, FFI_BORROW_PERM_FROZEN_1318_SSOT,
    FFI_BORROW_PERM_RESERVED_1318_SSOT,
};

/// Tree Borrows pointer-tag permission state mirrored from `FfiBorrowContract.lean`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BorrowPerm {
    Reserved,
    Active,
    Frozen,
    Disabled,
}

impl BorrowPerm {
    #[inline(always)]
    pub const fn to_code(self) -> u64 {
        match self {
            Self::Reserved => FFI_BORROW_PERM_RESERVED_1318_SSOT,
            Self::Active => FFI_BORROW_PERM_ACTIVE_1318_SSOT,
            Self::Frozen => FFI_BORROW_PERM_FROZEN_1318_SSOT,
            Self::Disabled => FFI_BORROW_PERM_DISABLED_1318_SSOT,
        }
    }

    #[inline(always)]
    pub const fn from_code(code: u64) -> Self {
        if code == FFI_BORROW_PERM_RESERVED_1318_SSOT {
            Self::Reserved
        } else if code == FFI_BORROW_PERM_ACTIVE_1318_SSOT {
            Self::Active
        } else if code == FFI_BORROW_PERM_FROZEN_1318_SSOT {
            Self::Frozen
        } else {
            Self::Disabled
        }
    }

    /// Lean-verified single-step Tree Borrows transition (`ffi_tree_borrow_step_1318_ir`).
    #[inline(always)]
    pub const fn step(self, is_write: bool, is_foreign: bool, is_protected: bool) -> Self {
        Self::from_code(ffi_tree_borrow_step_1318_ir(
            self.to_code(),
            is_write,
            is_foreign,
            is_protected,
        ))
    }
}

/// Validates a read-only host slice (`&[T]`) before passing its raw pointer across CUDA/C FFI.
#[inline(always)]
pub fn checked_host_ro_ffi_ptr<T>(slice: &[T], op: &str) -> Result<(*const c_void, usize), String> {
    let byte_len = core::mem::size_of_val(slice);
    let ptr = slice.as_ptr();
    let addr = ptr as usize as u64;
    if !ffi_span_valid_1318_ir(addr, byte_len as u64) {
        return Err(format!(
            "{op}: invalid RO host FFI span (addr=0x{addr:x}, byte_len={byte_len})"
        ));
    }
    Ok((ptr.cast::<c_void>(), byte_len))
}

/// Validates a mutable host slice (`&mut [T]`) before passing its raw pointer across CUDA/C FFI.
#[inline(always)]
pub fn checked_host_rw_ffi_ptr<T>(
    slice: &mut [T],
    op: &str,
) -> Result<(*mut c_void, usize), String> {
    let byte_len = core::mem::size_of_val(slice);
    let ptr = slice.as_mut_ptr();
    let addr = ptr as usize as u64;
    if !ffi_span_valid_1318_ir(addr, byte_len as u64) {
        return Err(format!(
            "{op}: invalid RW host FFI span (addr=0x{addr:x}, byte_len={byte_len})"
        ));
    }
    Ok((ptr.cast::<c_void>(), byte_len))
}

/// Validates `(dst_ptr, byte_len)` before `cuMemsetD8_v2` / `cuMemsetD8Async` (`#1686`).
#[inline(always)]
pub fn checked_memset_d8_ffi_args(
    dst_ptr: u64,
    byte_len: usize,
    op: &str,
) -> Result<(u64, usize), String> {
    if !cuda_ffi_memset_d8_valid_1686_ir(dst_ptr, byte_len as u64) {
        return Err(format!(
            "{op}: invalid cuMemsetD8 FFI span (dst_ptr=0x{dst_ptr:x}, byte_len={byte_len})"
        ));
    }
    Ok((dst_ptr, byte_len))
}

/// Validates `(dst_ptr, elem_count)` (4-byte aligned, overflow-free `4 * elem_count`) before
/// `cuMemsetD32Async` (`#1686`).
#[inline(always)]
pub fn checked_memset_d32_ffi_args(
    dst_ptr: u64,
    elem_count: usize,
    op: &str,
) -> Result<(u64, usize), String> {
    if !cuda_ffi_memset_d32_valid_1686_ir(dst_ptr, elem_count as u64) {
        return Err(format!(
            "{op}: invalid cuMemsetD32 FFI span (dst_ptr=0x{dst_ptr:x}, elem_count={elem_count})"
        ));
    }
    Ok((dst_ptr, elem_count))
}

/// Validates non-null, non-wrapping, non-overlapping `(dst_ptr, src_ptr, byte_len)` before
/// `cuMemcpyDtoDAsync_v2` (`#1686`).
#[inline(always)]
pub fn checked_dtod_ffi_args(
    dst_ptr: u64,
    src_ptr: u64,
    byte_len: usize,
    op: &str,
) -> Result<(u64, u64, usize), String> {
    if !cuda_ffi_dtod_valid_1686_ir(dst_ptr, src_ptr, byte_len as u64) {
        return Err(format!(
            "{op}: invalid or overlapping cuMemcpyDtoD FFI spans (dst=0x{dst_ptr:x}, src=0x{src_ptr:x}, byte_len={byte_len})"
        ));
    }
    Ok((dst_ptr, src_ptr, byte_len))
}

/// Validates `cuMemcpyBatchAsync(_v2)` slice headers and per-entry disjoint spans (`#1686`).
#[inline(always)]
pub fn checked_batch_memcpy_ffi_args(
    dsts: &[u64],
    srcs: &[u64],
    sizes: &[usize],
    num_attrs: usize,
    op: &str,
) -> Result<usize, String> {
    if !cuda_ffi_batch_header_valid_1686_ir(
        dsts.len() as u64,
        srcs.len() as u64,
        sizes.len() as u64,
        num_attrs as u64,
    ) {
        return Err(format!(
            "{op}: invalid cuMemcpyBatchAsync header (dsts={}, srcs={}, sizes={}, num_attrs={num_attrs})",
            dsts.len(),
            srcs.len(),
            sizes.len()
        ));
    }
    let count = dsts.len();
    for i in 0..count {
        if !cuda_ffi_batch_entry_valid_1686_ir(dsts[i], srcs[i], sizes[i] as u64) {
            return Err(format!(
                "{op}: invalid cuMemcpyBatchAsync entry[{i}] (dst=0x{:x}, src=0x{:x}, size={})",
                dsts[i], srcs[i], sizes[i]
            ));
        }
    }
    Ok(count)
}

/// Validates a non-empty mutable host slice before `cuMemHostRegister_v2` (`#1686`).
#[inline(always)]
pub fn checked_host_register_ffi_ptr<T>(
    slice: &mut [T],
    op: &str,
) -> Result<(*mut c_void, usize), String> {
    let byte_len = core::mem::size_of_val(slice);
    let ptr = slice.as_mut_ptr();
    let addr = ptr as usize as u64;
    if !cuda_ffi_host_register_valid_1686_ir(addr, byte_len as u64) {
        return Err(format!(
            "{op}: invalid cuMemHostRegister FFI span (addr=0x{addr:x}, byte_len={byte_len})"
        ));
    }
    Ok((ptr.cast::<c_void>(), byte_len))
}

/// Validates `(size_bytes, align_bytes)` before `cuMemAddressReserve` (`#1686`).
#[inline(always)]
pub fn checked_vmm_reserve_ffi_args(
    size_bytes: usize,
    align_bytes: usize,
    op: &str,
) -> Result<(usize, usize), String> {
    if !cuda_ffi_vmm_reserve_valid_1686_ir(size_bytes as u64, align_bytes as u64) {
        return Err(format!(
            "{op}: invalid cuMemAddressReserve args (size_bytes={size_bytes}, align_bytes={align_bytes})"
        ));
    }
    Ok((size_bytes, align_bytes))
}

/// Validates `(va_ptr, size_bytes, gran_bytes, handle)` before `cuMemMap` (`#1686`).
#[inline(always)]
pub fn checked_vmm_map_ffi_args(
    va_ptr: u64,
    size_bytes: usize,
    gran_bytes: usize,
    handle: u64,
    op: &str,
) -> Result<(u64, usize, u64), String> {
    if !cuda_ffi_vmm_map_valid_1686_ir(va_ptr, size_bytes as u64, gran_bytes as u64, handle) {
        return Err(format!(
            "{op}: invalid cuMemMap args (va=0x{va_ptr:x}, size={size_bytes}, gran={gran_bytes}, handle={handle})"
        ));
    }
    Ok((va_ptr, size_bytes, handle))
}

/// Validates non-null `CUfunction`, positive grid/block dimensions, `grid_y/z <= 65,535`,
/// `block_x * block_y * block_z <= 1,024`, and `smem_bytes <= 101,376` before
/// `cuLaunchKernel` / `cuLaunchKernelEx` (`#1686`).
#[inline(always)]
pub fn checked_launch_kernel_ffi_args(
    func_ptr: usize,
    grid: (u32, u32, u32),
    block: (u32, u32, u32),
    smem_bytes: u32,
    op: &str,
) -> Result<(), String> {
    if !cuda_ffi_launch_valid_1686_ir(
        func_ptr as u64,
        grid.0 as u64,
        grid.1 as u64,
        grid.2 as u64,
        block.0 as u64,
        block.1 as u64,
        block.2 as u64,
        smem_bytes as u64,
    ) {
        return Err(format!(
            "{op}: invalid cuLaunchKernel FFI args (func=0x{func_ptr:x}, grid={grid:?}, block={block:?}, smem={smem_bytes})"
        ));
    }
    Ok(())
}

/// Tracked in-flight FFI DMA or cross-language SIMD buffer span (`#1318`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InFlightFfiSpan {
    pub tag_id: u64,
    pub base_addr: u64,
    pub byte_len: u64,
    pub is_mut: bool,
    pub stream_id: u64,
}

/// Lightweight BorrowSanitizer-inspired shadow provenance & non-aliasing tracker for Gate 3
/// CPU/FFI boundary verification (`#1318`). Never allocated on production inference hot paths.
#[derive(Debug, Default)]
pub struct FfiProvenanceTracker {
    next_tag: u64,
    tag_perms: BTreeMap<u64, BorrowPerm>,
    inflight: Vec<InFlightFfiSpan>,
}

impl FfiProvenanceTracker {
    pub fn new() -> Self {
        Self {
            next_tag: 1,
            tag_perms: BTreeMap::new(),
            inflight: Vec::new(),
        }
    }

    /// Allocates a new Tree Borrows provenance tag with the given initial permission.
    pub fn register_tag(&mut self, initial: BorrowPerm) -> u64 {
        let id = self.next_tag;
        self.next_tag = self.next_tag.saturating_add(1);
        self.tag_perms.insert(id, initial);
        id
    }

    /// Queries the current Tree Borrows permission for `tag_id`.
    pub fn tag_perm(&self, tag_id: u64) -> Option<BorrowPerm> {
        self.tag_perms.get(&tag_id).copied()
    }

    /// Returns the number of currently tracked in-flight async FFI spans.
    pub fn active_span_count(&self) -> usize {
        self.inflight.len()
    }

    /// Records the launch of an async FFI DMA / C-boundary operation over `[base_addr, base_addr + byte_len)`.
    pub fn begin_async_dma(
        &mut self,
        tag_id: u64,
        base_addr: u64,
        byte_len: u64,
        is_mut: bool,
        stream_id: u64,
    ) -> Result<(), String> {
        if self.inflight.len() >= FFI_BORROW_MAX_INFLIGHT_SPANS_1318_SSOT {
            return Err(format!(
                "FFI provenance tracker saturated ({} in-flight spans)",
                self.inflight.len()
            ));
        }
        if !ffi_span_valid_1318_ir(base_addr, byte_len) {
            return Err(format!(
                "invalid FFI DMA span (tag={tag_id}, base=0x{base_addr:x}, len={byte_len})"
            ));
        }
        let cur_perm = self
            .tag_perms
            .get(&tag_id)
            .copied()
            .ok_or_else(|| format!("unregistered FFI provenance tag {tag_id}"))?;
        let next_perm = cur_perm.step(is_mut, false, true);
        if next_perm == BorrowPerm::Disabled {
            self.tag_perms.insert(tag_id, BorrowPerm::Disabled);
            return Err(format!(
                "Tree Borrows violation on tag {tag_id}: local is_mut={is_mut} from {cur_perm:?} -> Disabled"
            ));
        }
        for existing in &self.inflight {
            if !ffi_spans_non_aliasing_1318_ir(
                existing.base_addr,
                existing.byte_len,
                existing.is_mut,
                base_addr,
                byte_len,
                is_mut,
            ) {
                self.tag_perms.insert(tag_id, BorrowPerm::Disabled);
                return Err(format!(
                    "FFI aliasing violation: new span [0x{base_addr:x}, +0x{byte_len:x}) mut={is_mut} overlaps in-flight tag {} [0x{:x}, +0x{:x}) mut={} on stream {}",
                    existing.tag_id, existing.base_addr, existing.byte_len, existing.is_mut, existing.stream_id
                ));
            }
        }
        self.tag_perms.insert(tag_id, next_perm);
        self.inflight.push(InFlightFfiSpan {
            tag_id,
            base_addr,
            byte_len,
            is_mut,
            stream_id,
        });
        Ok(())
    }

    /// Audits a Rust-side reborrow (shared or mutable) under `tag_id` against all in-flight
    /// async FFI spans and Tree Borrows protection rules (`ffi_reborrow_allowed_1318_ir`).
    pub fn reborrow_host(&mut self, tag_id: u64, reborrow_is_mut: bool) -> Result<(), String> {
        let cur_perm = self
            .tag_perms
            .get(&tag_id)
            .copied()
            .ok_or_else(|| format!("unregistered FFI provenance tag {tag_id}"))?;
        let (in_flight, span_is_mut) = self
            .inflight
            .iter()
            .filter(|s| s.tag_id == tag_id)
            .fold((false, false), |(_, any_mut), s| {
                (true, any_mut || s.is_mut)
            });
        if !ffi_reborrow_allowed_1318_ir(
            cur_perm.to_code(),
            in_flight,
            span_is_mut,
            reborrow_is_mut,
        ) {
            let next_perm = cur_perm.step(reborrow_is_mut, in_flight, in_flight);
            self.tag_perms.insert(
                tag_id,
                if in_flight {
                    BorrowPerm::Disabled
                } else {
                    next_perm
                },
            );
            return Err(format!(
                "FFI reborrow violation on tag {tag_id}: perm={cur_perm:?}, in_flight={in_flight}, span_is_mut={span_is_mut}, reborrow_is_mut={reborrow_is_mut}"
            ));
        }
        let next_perm = cur_perm.step(reborrow_is_mut, false, false);
        self.tag_perms.insert(tag_id, next_perm);
        Ok(())
    }

    /// Records a foreign access and applies the Lean-verified Tree Borrows transition.
    pub fn foreign_access(&mut self, tag_id: u64, is_write: bool) -> Result<BorrowPerm, String> {
        let cur_perm = self
            .tag_perms
            .get(&tag_id)
            .copied()
            .ok_or_else(|| format!("unregistered FFI provenance tag {tag_id}"))?;
        let is_protected = self.inflight.iter().any(|s| s.tag_id == tag_id);
        let next_perm = cur_perm.step(is_write, true, is_protected);
        self.tag_perms.insert(tag_id, next_perm);
        if next_perm == BorrowPerm::Disabled {
            return Err(format!(
                "Tree Borrows foreign-access UB on tag {tag_id}: perm={cur_perm:?}, is_write={is_write}, protected={is_protected} -> Disabled"
            ));
        }
        Ok(next_perm)
    }

    /// Synchronizes `stream_id`, retiring all in-flight FFI spans completed on that stream.
    pub fn sync_stream(&mut self, stream_id: u64) -> usize {
        let before = self.inflight.len();
        self.inflight.retain(|s| s.stream_id != stream_id);
        before - self.inflight.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn red_green_1686_cuda_driver_ffi_boundary_contracts_match_lean_oracle() {
        // 1. memsetD8: 0-len ok even on null; non-empty rejects null and u64 wrap.
        assert!(checked_memset_d8_ffi_args(0, 0, "d8_zero").is_ok());
        assert!(checked_memset_d8_ffi_args(0x1000, 4096, "d8_ok").is_ok());
        assert!(checked_memset_d8_ffi_args(0, 16, "d8_null").is_err());
        assert!(checked_memset_d8_ffi_args(u64::MAX - 7, 8, "d8_wrap").is_err());

        // 2. memsetD32: requires 4-byte alignment and non-wrapping 4 * count.
        assert!(checked_memset_d32_ffi_args(0, 0, "d32_zero").is_ok());
        assert!(checked_memset_d32_ffi_args(0x2000, 256, "d32_ok").is_ok());
        assert!(checked_memset_d32_ffi_args(0, 1, "d32_null").is_err());
        assert!(checked_memset_d32_ffi_args(0x2002, 4, "d32_unaligned").is_err());
        assert!(checked_memset_d32_ffi_args((u64::MAX - 15) & !3, 5, "d32_wrap").is_err());

        // 3. dtoD: rejects overlap, null, and u64 wrap; accepts disjoint & empty.
        assert!(checked_dtod_ffi_args(0, 0, 0, "dtod_zero").is_ok());
        assert!(checked_dtod_ffi_args(0x1000, 0x2000, 0x1000, "dtod_adj").is_ok());
        assert!(checked_dtod_ffi_args(0x1000, 0x1800, 0x1000, "dtod_overlap").is_err());
        assert!(checked_dtod_ffi_args(0, 0x2000, 16, "dtod_null_dst").is_err());
        assert!(checked_dtod_ffi_args(0x1000, 0, 16, "dtod_null_src").is_err());
        assert!(checked_dtod_ffi_args(u64::MAX - 3, 0x1000, 8, "dtod_wrap").is_err());

        // 4. batchMemcpy: rejects empty, mismatched lengths, zero attrs, and overlapping entries.
        assert!(checked_batch_memcpy_ffi_args(
            &[0x1000, 0x4000],
            &[0x2000, 0x5000],
            &[256, 512],
            1,
            "b"
        )
        .is_ok());
        assert!(checked_batch_memcpy_ffi_args(&[], &[], &[], 1, "b_empty").is_err());
        assert!(
            checked_batch_memcpy_ffi_args(&[0x1000], &[0x2000, 0x3000], &[16], 1, "b_mis").is_err()
        );
        assert!(checked_batch_memcpy_ffi_args(&[0x1000], &[0x2000], &[16], 0, "b_noattr").is_err());
        assert!(checked_batch_memcpy_ffi_args(&[0x1000], &[0x1008], &[16], 1, "b_ov").is_err());
        assert!(checked_batch_memcpy_ffi_args(&[0x1000], &[0x2000], &[0], 1, "b_zlen").is_err());

        // 5. hostRegister: rejects empty slice, accepts non-empty mutable slice.
        let mut empty: [u8; 0] = [];
        let mut buf = [0u8; 64];
        assert!(checked_host_register_ffi_ptr(&mut empty, "hr_empty").is_err());
        assert!(checked_host_register_ffi_ptr(&mut buf, "hr_ok").is_ok());

        // 6. VMM reserve & map: enforces power-of-two >= 4096 granule alignment and non-zero handle.
        let g = 2 * 1024 * 1024usize;
        assert!(checked_vmm_reserve_ffi_args(4 * g, g, "vmm_res_ok").is_ok());
        assert!(checked_vmm_reserve_ffi_args(0, g, "vmm_res_zero").is_err());
        assert!(checked_vmm_reserve_ffi_args(4096, 3000, "vmm_res_nonpow2").is_err());
        assert!(checked_vmm_reserve_ffi_args(g + 4096, g, "vmm_res_unaligned").is_err());
        assert!(checked_vmm_map_ffi_args(0x40_0000, g, g, 7, "vmm_map_ok").is_ok());
        assert!(checked_vmm_map_ffi_args(0, g, g, 7, "vmm_map_null_va").is_err());
        assert!(checked_vmm_map_ffi_args(0x40_0000, g, g, 0, "vmm_map_zero_h").is_err());
        assert!(checked_vmm_map_ffi_args(0x40_1000, g, g, 7, "vmm_map_bad_va").is_err());

        // 7. launchKernel: enforces non-null CUfunction, grid YZ <= 65535, threads <= 1024, smem <= 101376.
        assert!(checked_launch_kernel_ffi_args(
            0x1234,
            (128, 65_535, 1),
            (256, 1, 1),
            31_744,
            "lk_ok"
        )
        .is_ok());
        assert!(checked_launch_kernel_ffi_args(0, (1, 1, 1), (128, 1, 1), 0, "lk_null").is_err());
        assert!(
            checked_launch_kernel_ffi_args(0x1234, (1, 65_536, 1), (128, 1, 1), 0, "lk_gy")
                .is_err()
        );
        assert!(
            checked_launch_kernel_ffi_args(0x1234, (1, 1, 65_536), (128, 1, 1), 0, "lk_gz")
                .is_err()
        );
        assert!(
            checked_launch_kernel_ffi_args(0x1234, (1, 1, 1), (512, 4, 1), 0, "lk_thr").is_err()
        );
        assert!(
            checked_launch_kernel_ffi_args(0x1234, (1, 1, 1), (128, 1, 1), 101_377, "lk_smem")
                .is_err()
        );
    }
}
