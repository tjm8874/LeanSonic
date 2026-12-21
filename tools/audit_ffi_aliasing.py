#!/usr/bin/env python3
"""
LeanSonic Gate 2 — Rust ⇄ CUDA/C FFI Pointer Provenance & Non-Aliasing Static Auditor (#1318)
=============================================================================================
Clean-room static audit enforcing that:
  1. Host-slice `cuMemcpyHtoD*` / `cuMemcpyDtoH*` call sites in `cuda_ffi.rs` pass pointers
     validated through the Lean-SSOT FFI span guards (`checked_host_ro_ffi_ptr` /
     `checked_host_rw_ffi_ptr`) rather than raw `slice.as_ptr().cast()` / `as_mut_ptr().cast()`.
  2. `crates/leansonic-core/src/ffi_borrow.rs` delegates all Tree Borrows permission codes
     and non-aliasing / reborrow decisions to Lean-generated `generated_spec.rs` constants
     and `generated_low_ir.rs` (`*_1318_ir`) functions without hardcoded magic integers.
  3. Includes `--self-test` planted-fault mutants verifying 100% kill rate.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

RE_RAW_CUMEMCPY_SLICE_CAST = re.compile(
    r'\bcuMemcpy(?:HtoD|DtoH)(?:Async)?_v2\s*\)\s*\([^;]*?'
    r'\.(?:as_ptr|as_mut_ptr)\s*\(\s*\)\s*(?:\.cast\b|\s+as\s+\*(?:const|mut)\s+c_void)',
    re.DOTALL,
)

REQUIRED_FFI_BORROW_TOKENS = (
    "ffi_span_valid_1318_ir",
    "ffi_spans_non_aliasing_1318_ir",
    "ffi_tree_borrow_step_1318_ir",
    "ffi_reborrow_allowed_1318_ir",
    "FFI_BORROW_PERM_RESERVED_1318_SSOT",
    "FFI_BORROW_PERM_ACTIVE_1318_SSOT",
    "FFI_BORROW_PERM_FROZEN_1318_SSOT",
    "FFI_BORROW_PERM_DISABLED_1318_SSOT",
)

RE_HARDCODED_PERM_MATCH = re.compile(
    r'Self::(?:Reserved|Active|Frozen|Disabled)\s*=>\s*[0-3]\b'
    r'|\bcode\s*==\s*[0-3]\b'
)


def strip_rust_comments(src: str) -> str:
    out = re.sub(r'/\*.*?\*/', '', src, flags=re.DOTALL)
    out = re.sub(r'//[^\n]*', '', out)
    return out


def audit_cuda_ffi_source(label: str, raw_src: str) -> list[str]:
    """Reject unguarded raw slice `.as_ptr().cast()` / `.as_mut_ptr().cast()` inside `cuMemcpy(HtoD|DtoH)*`."""
    violations: list[str] = []
    src = strip_rust_comments(raw_src)
    for m in RE_RAW_CUMEMCPY_SLICE_CAST.finditer(src):
        line_no = src[: m.start()].count("\n") + 1
        snippet = " ".join(m.group(0).split())[:120]
        violations.append(
            f"{label}:{line_no}: unguarded raw host slice cast passed to cuMemcpy* (`{snippet}`); "
            f"must route through checked_host_ro_ffi_ptr / checked_host_rw_ffi_ptr (#1318)"
        )
    return violations


def audit_ffi_borrow_module(label: str, raw_src: str) -> list[str]:
    """Verify `ffi_borrow.rs` delegates to Lean 4 SSOT constants and `*_1318_ir` functions."""
    violations: list[str] = []
    src = strip_rust_comments(raw_src)
    for tok in REQUIRED_FFI_BORROW_TOKENS:
        if tok not in src:
            violations.append(
                f"{label}: missing required Lean 4 SSOT FFI borrow binding `{tok}` (#1318)"
            )
    for m in RE_HARDCODED_PERM_MATCH.finditer(src):
        line_no = src[: m.start()].count("\n") + 1
        violations.append(
            f"{label}:{line_no}: hardcoded Tree Borrows permission literal `{m.group(0)}`; "
            f"use FFI_BORROW_PERM_*_1318_SSOT (#1318)"
        )
    return violations


def run_self_test() -> int:
    clean_cuda_ffi = """
    pub fn copy_ok(&self, dst_ptr: CUdeviceptr, src: &[u8]) -> Result<(), String> {
        let (src_ptr, byte_len) = crate::ffi_borrow::checked_host_ro_ffi_ptr(src, "copy_ok")?;
        unsafe { check_cu((self.ctx.api.cuMemcpyHtoD_v2)(dst_ptr, src_ptr, byte_len), "cuMemcpyHtoD_v2") }
    }
    """
    if v := audit_cuda_ffi_source("clean_cuda_ffi.rs", clean_cuda_ffi):
        print(f"[FAIL] #1318 FFI audit self-test rejected clean cuda_ffi: {v}", file=sys.stderr)
        return 1

    bad_htod = """
    pub fn bad_htod(&self, dst_ptr: CUdeviceptr, src: &[u8]) -> Result<(), String> {
        unsafe { check_cu((self.ctx.api.cuMemcpyHtoD_v2)(dst_ptr, src.as_ptr().cast(), src.len()), "cuMemcpyHtoD_v2") }
    }
    """
    bad_dtoh = """
    pub fn bad_dtoh(&self, src_ptr: CUdeviceptr, dst: &mut [f32]) -> Result<(), String> {
        unsafe { check_cu((self.ctx.api.cuMemcpyDtoH_v2)(dst.as_mut_ptr().cast(), src_ptr, 16), "cuMemcpyDtoH_v2") }
    }
    """
    bad_async = """
    pub fn bad_async(&self, dst_ptr: CUdeviceptr, src: &[u8], s: CUstream) -> Result<(), String> {
        unsafe { check_cu((self.ctx.api.cuMemcpyHtoDAsync_v2)(dst_ptr, src.as_ptr() as *const c_void, src.len(), s), "async") }
    }
    """
    for name, snippet in [
        ("unguarded_htod", bad_htod),
        ("unguarded_dtoh", bad_dtoh),
        ("unguarded_htod_async", bad_async),
    ]:
        if not audit_cuda_ffi_source(name, snippet):
            print(f"[FAIL] #1318 FFI audit mutant `{name}` was NOT caught!", file=sys.stderr)
            return 1

    clean_borrow = """
    use crate::generated_low_ir::{
        ffi_span_valid_1318_ir, ffi_spans_non_aliasing_1318_ir,
        ffi_tree_borrow_step_1318_ir, ffi_reborrow_allowed_1318_ir,
    };
    use crate::generated_spec::{
        FFI_BORROW_PERM_RESERVED_1318_SSOT, FFI_BORROW_PERM_ACTIVE_1318_SSOT,
        FFI_BORROW_PERM_FROZEN_1318_SSOT, FFI_BORROW_PERM_DISABLED_1318_SSOT,
    };
    pub fn code(p: BorrowPerm) -> u64 {
        match p {
            Self::Reserved => FFI_BORROW_PERM_RESERVED_1318_SSOT,
            Self::Active => FFI_BORROW_PERM_ACTIVE_1318_SSOT,
            Self::Frozen => FFI_BORROW_PERM_FROZEN_1318_SSOT,
            Self::Disabled => FFI_BORROW_PERM_DISABLED_1318_SSOT,
        }
    }
    """
    if v := audit_ffi_borrow_module("clean_ffi_borrow.rs", clean_borrow):
        print(f"[FAIL] #1318 FFI audit self-test rejected clean ffi_borrow: {v}", file=sys.stderr)
        return 1

    bad_magic = clean_borrow.replace("FFI_BORROW_PERM_ACTIVE_1318_SSOT,", "1,")
    bad_missing_ir = clean_borrow.replace("ffi_reborrow_allowed_1318_ir,", "")
    for name, snippet in [
        ("hardcoded_perm_literal", bad_magic),
        ("missing_lean_ir_guard", bad_missing_ir),
    ]:
        if not audit_ffi_borrow_module(name, snippet):
            print(f"[FAIL] #1318 FFI audit mutant `{name}` was NOT caught!", file=sys.stderr)
            return 1

    print("[PASS] FFI pointer-provenance & non-aliasing static audit self-test (#1318): 2 clean + 5 mutants verified (100% kill rate).")
    return 0


def run_repo_audit(root: Path) -> int:
    cuda_ffi_path = root / "crates/leansonic-core/src/cuda_ffi.rs"
    ffi_borrow_path = root / "crates/leansonic-core/src/ffi_borrow.rs"
    violations: list[str] = []
    violations.extend(
        audit_cuda_ffi_source(
            "crates/leansonic-core/src/cuda_ffi.rs",
            cuda_ffi_path.read_text(encoding="utf-8"),
        )
    )
    violations.extend(
        audit_ffi_borrow_module(
            "crates/leansonic-core/src/ffi_borrow.rs",
            ffi_borrow_path.read_text(encoding="utf-8"),
        )
    )
    if violations:
        for v in violations:
            print(f"[FAIL] {v}", file=sys.stderr)
        return 1
    print("[PASS] FFI pointer-provenance & non-aliasing static audit clean (cuda_ffi.rs + ffi_borrow.rs, #1318).")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="LeanSonic FFI pointer-provenance & non-aliasing auditor (#1318)")
    parser.add_argument("--self-test", action="store_true", help="Run mutation-killing self-test suite")
    parser.add_argument("--root", type=Path, default=ROOT, help="Repository root")
    args = parser.parse_args()
    if args.self_test:
        return run_self_test()
    return run_repo_audit(args.root)


if __name__ == "__main__":
    raise SystemExit(main())
