//! Lean 4 SSOT Rust ⇄ CUDA/C FFI Pointer Provenance & Tree Borrows Non-Aliasing Guard (`#1318`).
//!
//! Clean-room runtime contract and BorrowSanitizer-inspired shadow provenance tracker backed by
//! `spec/LeanSonic/Proofs/FfiBorrowContract.lean` (`generated_low_ir.rs` & `generated_spec.rs`):
//!   - Production path: zero-allocation `#[inline(always)]` host slice span guards
//!     (`checked_host_ro_ffi_ptr` / `checked_host_rw_ffi_ptr`) calling Lean `ffi_span_valid_1318_ir`.
//!   - Audit / test path: `FfiProvenanceTracker` enforces Tree Borrows pointer-tag permissions
//!     (`Reserved` / `Active` / `Frozen` / `Disabled`), concurrent DMA span disjointness
//!     (`ffi_spans_non_aliasing_1318_ir`), and in-flight reborrow rejection before stream sync
//!     (`ffi_reborrow_allowed_1318_ir` + `ffi_tree_borrow_step_1318_ir`).

use core::ffi::c_void;
use std::collections::BTreeMap;

use crate::generated_low_ir::{
    ffi_reborrow_allowed_1318_ir, ffi_span_valid_1318_ir, ffi_spans_non_aliasing_1318_ir,
    ffi_tree_borrow_step_1318_ir,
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
    ///
    /// Enforces:
    /// 1. `ffi_span_valid_1318_ir` (non-null, non-wrapping span),
    /// 2. `tag_id` is registered and not `Disabled` (and not `Frozen` for a mutable target),
    /// 3. `ffi_spans_non_aliasing_1318_ir` against every currently in-flight span,
    /// 4. Tree Borrows local transition (`Reserved -> Active` on mutable target).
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
            // Foreign access against a protected in-flight tag transitions to Disabled.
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

    /// Records a foreign access (e.g. concurrent C/DMA worker touching the same allocation
    /// without owning `tag_id`) and applies the Lean-verified Tree Borrows transition.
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
