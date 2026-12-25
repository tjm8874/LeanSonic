#!/usr/bin/env python3
"""
LeanSonic Gate 2 — Rust ⇄ CUDA/C FFI Pointer Provenance & Non-Aliasing Static Auditor (#1318, #1370)
====================================================================================================
Clean-room static audit enforcing that:
  1. Every `cuMemcpyHtoD*` / `cuMemcpyDtoH*` call site in `cuda_ffi.rs` passes a `(ptr, len)`
     variable pair bound directly by the matching Lean-SSOT FFI span guard
     (`checked_host_ro_ffi_ptr` for HtoD, `checked_host_rw_ffi_ptr` for DtoH) in the same
     enclosing function without intervening shadowing/reassignment — catching both inline
     raw casts (`src.as_ptr().cast()`) AND variable-indirected casts (`let src_ptr = ...`)
     or mismatched pointer/length pairs (#1370).
  2. `crates/leansonic-core/src/ffi_borrow.rs` delegates all Tree Borrows permission codes
     and non-aliasing / reborrow decisions to Lean-generated `generated_spec.rs` constants
     and `generated_low_ir.rs` (`*_1318_ir`) functions without hardcoded magic integers.
  3. Local Gate 2 (`tools/check_all_gates.sh`) and CI Gate 2 (`.github/workflows/ci_gates.yml`)
     both enforce `audit_ffi_aliasing.py --self-test` and `audit_ffi_aliasing.py` (#1370).
  4. Includes `--self-test` planted-fault mutants verifying 100% kill rate.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

RE_CUMEMCPY_CALL = re.compile(
    r'\b(cuMemcpy(?:HtoD|DtoH)(?:Async)?_v2)\s*\)?\s*\(',
)

RE_IDENT = re.compile(r'^[A-Za-z_][A-Za-z0-9_]*$')

RE_GUARD_TUPLE_BIND = re.compile(
    r'\blet\s*\(\s*(?:mut\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*,\s*(?:mut\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*\)\s*='
    r'[^;]*?\b(checked_host_(?:ro|rw)_ffi_ptr)\s*\(',
    re.DOTALL,
)

RE_LET_SINGLE_BIND = re.compile(
    r'\blet\s+(?:mut\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*(?::[^=;]+)?=',
)

RE_LET_TUPLE_ANY = re.compile(
    r'\blet\s*\(([^)]+)\)\s*(?::[^=;]+)?=',
)

RE_ASSIGN = re.compile(
    r'(?<![=!<>])(?<!\blet\s)\b([A-Za-z_][A-Za-z0-9_]*)\s*=(?!=)',
)

RE_FN_HEADER = re.compile(
    r'\b(?:pub(?:\s*\([^)]*\))?\s+)?(?:async\s+)?(?:unsafe\s+)?(?:const\s+)?fn\s+[A-Za-z_][A-Za-z0-9_]*\b',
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

REQUIRED_CI_COMMANDS = (
    "python3 tools/audit_ffi_aliasing.py --self-test",
    "python3 tools/audit_ffi_aliasing.py",
)


def strip_rust_comments(src: str) -> str:
    """Replace comments with spaces/newlines to preserve line numbers."""
    def _keep_newlines(m: re.Match[str]) -> str:
        return "\n" * m.group(0).count("\n")

    out = re.sub(r'/\*.*?\*/', _keep_newlines, src, flags=re.DOTALL)
    out = re.sub(r'//[^\n]*', '', out)
    return out


def _mask_rust_strings(src: str) -> str:
    """Replace double-quoted string literal contents with spaces while preserving line numbers
    so diagnostic labels like `"cuMemcpyDtoH_v2(ctx)"` are never matched as FFI calls."""
    out: list[str] = []
    i = 0
    n = len(src)
    in_str = False
    escape = False
    while i < n:
        ch = src[i]
        if in_str:
            if escape:
                escape = False
                out.append("\n" if ch == "\n" else " ")
            elif ch == "\\":
                escape = True
                out.append(" ")
            elif ch == '"':
                in_str = False
                out.append('"')
            else:
                out.append("\n" if ch == "\n" else " ")
        else:
            if ch == '"':
                in_str = True
            out.append(ch)
        i += 1
    return "".join(out)


def _extract_balanced_call_args(src: str, open_paren_idx: int) -> list[str] | None:
    """Extract top-level comma-separated argument strings from `(` at `open_paren_idx`."""
    if open_paren_idx >= len(src) or src[open_paren_idx] != "(":
        return None
    depth = 0
    in_str = False
    escape = False
    args: list[str] = []
    cur_start = open_paren_idx + 1
    i = open_paren_idx
    while i < len(src):
        ch = src[i]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch in "([{":
                depth += 1
            elif ch in ")]}":
                depth -= 1
                if depth == 0:
                    tail = src[cur_start:i].strip()
                    if tail or args:
                        args.append(tail)
                    return args
            elif ch == "," and depth == 1:
                args.append(src[cur_start:i].strip())
                cur_start = i + 1
        i += 1
    return None


def _find_enclosing_fn_body_prefix(src: str, call_pos: int) -> str:
    """Return the source text from the opening `{` of the enclosing `fn` up to `call_pos`."""
    # Find the latest `fn <name>` header before `call_pos` whose body `{ ... }` encloses `call_pos`.
    fn_starts = [m.start() for m in RE_FN_HEADER.finditer(src, 0, call_pos)]
    for start in reversed(fn_starts):
        brace_idx = src.find("{", start, call_pos)
        if brace_idx == -1:
            continue
        # Verify the `{` belongs to this `fn` (no `;` at brace depth 0 between header and `{`).
        paren_depth = 0
        semi_before_brace = False
        for ch in src[start:brace_idx]:
            if ch in "([<":
                paren_depth += 1
            elif ch in ")]>":
                paren_depth = max(0, paren_depth - 1)
            elif ch == ";" and paren_depth == 0:
                semi_before_brace = True
                break
        if semi_before_brace:
            continue
        # Walk braces from brace_idx to call_pos; if depth stays >= 1, call_pos is inside this fn.
        depth = 0
        in_str = False
        escape = False
        closed_early = False
        for idx in range(brace_idx, call_pos):
            ch = src[idx]
            if in_str:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        closed_early = True
                        break
        if not closed_early and depth >= 1:
            return src[brace_idx + 1 : call_pos]
    return src[:call_pos]


def _active_guarded_pairs(prefix: str) -> dict[tuple[str, str], str]:
    """Track live `(ptr_ident, len_ident) -> guard_fn` pairs in statement order,
    invalidating any binding that is later shadowed or reassigned before the FFI call."""
    events: list[tuple[int, str, object]] = []
    guard_spans: list[tuple[int, int]] = []
    for m in RE_GUARD_TUPLE_BIND.finditer(prefix):
        ptr_var, len_var, guard_fn = m.group(1), m.group(2), m.group(3)
        events.append((m.start(), "guard", (ptr_var, len_var, guard_fn)))
        guard_spans.append((m.start(), m.end()))

    def _inside_guard(pos: int) -> bool:
        return any(s <= pos < e for s, e in guard_spans)

    for m in RE_LET_SINGLE_BIND.finditer(prefix):
        if not _inside_guard(m.start()):
            events.append((m.start(), "kill", (m.group(1),)))

    for m in RE_LET_TUPLE_ANY.finditer(prefix):
        if not _inside_guard(m.start()):
            idents = re.findall(r'\b[A-Za-z_][A-Za-z0-9_]*\b', m.group(1))
            idents = [x for x in idents if x != "mut"]
            events.append((m.start(), "kill", tuple(idents)))

    for m in RE_ASSIGN.finditer(prefix):
        if not _inside_guard(m.start()):
            events.append((m.start(), "kill", (m.group(1),)))

    events.sort(key=lambda e: e[0])
    live: dict[tuple[str, str], str] = {}
    for _, kind, payload in events:
        if kind == "guard":
            ptr_var, len_var, guard_fn = payload  # type: ignore[misc]
            # Invalidate any prior pair mentioning either identifier.
            for k in list(live.keys()):
                if ptr_var in k or len_var in k:
                    del live[k]
            live[(ptr_var, len_var)] = guard_fn
        else:
            killed = set(payload)  # type: ignore[arg-type]
            for k in list(live.keys()):
                if k[0] in killed or k[1] in killed:
                    del live[k]
    return live


def audit_cuda_ffi_source(label: str, raw_src: str) -> list[str]:
    """Verify every `cuMemcpy(HtoD|DtoH)*` call passes a live `(ptr, len)` pair returned by
    the matching Lean-SSOT host slice guard (`checked_host_ro_ffi_ptr` / `checked_host_rw_ffi_ptr`)."""
    violations: list[str] = []
    src = _mask_rust_strings(strip_rust_comments(raw_src))
    for m in RE_CUMEMCPY_CALL.finditer(src):
        api_name = m.group(1)
        open_paren = m.end() - 1
        args = _extract_balanced_call_args(src, open_paren)
        line_no = src[: m.start()].count("\n") + 1
        if args is None:
            violations.append(
                f"{label}:{line_no}: could not parse arguments for `{api_name}` (#1370)"
            )
            continue

        is_htod = "HtoD" in api_name
        is_async = "Async" in api_name
        expected_arity = 4 if is_async else 3
        if len(args) != expected_arity:
            violations.append(
                f"{label}:{line_no}: unexpected arity {len(args)} for `{api_name}` (expected {expected_arity}, #1370)"
            )
            continue

        host_ptr_arg = args[1] if is_htod else args[0]
        len_arg = args[2]
        expected_guard = "checked_host_ro_ffi_ptr" if is_htod else "checked_host_rw_ffi_ptr"

        if not RE_IDENT.match(host_ptr_arg) or not RE_IDENT.match(len_arg):
            violations.append(
                f"{label}:{line_no}: `{api_name}` passes non-identifier host span "
                f"(ptr=`{host_ptr_arg}`, len=`{len_arg}`); must bind `(ptr, len)` via "
                f"`{expected_guard}` (#1318/#1370)"
            )
            continue

        prefix = _find_enclosing_fn_body_prefix(src, m.start())
        live_pairs = _active_guarded_pairs(prefix)
        bound_guard = live_pairs.get((host_ptr_arg, len_arg))
        if bound_guard != expected_guard:
            violations.append(
                f"{label}:{line_no}: `{api_name}` passes unverified or mismatched host span "
                f"(`{host_ptr_arg}`, `{len_arg}`; bound_guard={bound_guard!r}, expected `{expected_guard}`); "
                f"must pass the exact `(ptr, len)` pair returned by `{expected_guard}` without shadowing (#1318/#1370)"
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


def audit_ci_parity(
    local_label: str,
    local_gate_src: str,
    ci_label: str,
    ci_workflow_src: str,
) -> list[str]:
    """Verify both local Gate 2 (`tools/check_all_gates.sh`) and CI Gate 2
    (`.github/workflows/ci_gates.yml`) invoke the FFI static auditor and its self-test (#1370)."""
    violations: list[str] = []
    local_lines = {ln.strip() for ln in local_gate_src.splitlines()}
    ci_lines = {ln.strip() for ln in ci_workflow_src.splitlines()}
    for cmd in REQUIRED_CI_COMMANDS:
        if cmd not in local_lines:
            violations.append(f"{local_label}: missing required Gate 2 command `{cmd}` (#1370)")
        if cmd not in ci_lines:
            violations.append(
                f"{ci_label}: missing required CI Gate 2 command `{cmd}` (local/CI drift, #1370)"
            )
    return violations


SAFEFFI_PURE_HOTPATH_MODULES_1488 = (
    "crates/leansonic-core/src/exppack.rs",
    "crates/leansonic-core/src/tile_partition.rs",
    "crates/leansonic-core/src/sha256.rs",
    "crates/leansonic-core/src/generated_low_ir.rs",
)

RE_EXTERN_C_BLOCK_1488 = re.compile(r'\bextern\s+"[^"]*"\s*\{')


def audit_safeffi_boundary_concentration_1488(
    label: str, raw_src: str, *, is_safe_hotpath: bool
) -> list[str]:
    """Issue #1488 (SafeFFI, arXiv:2510.20688): verify `safe` hot-path compute modules stay
    100% free of raw `extern \"C\"` / `cuMemcpy*` FFI boundaries (0 sanitizer overhead on safe
    hot paths), concentrating FFI spatial/provenance checks strictly at FFI adapter modules."""
    violations: list[str] = []
    if not is_safe_hotpath:
        return violations
    src = _mask_rust_strings(strip_rust_comments(raw_src))
    for m in RE_EXTERN_C_BLOCK_1488.finditer(src):
        line_no = src[: m.start()].count("\n") + 1
        violations.append(
            f"{label}:{line_no}: SafeFFI boundary violation — raw `extern \"C\"` block inside "
            f"safe hot-path module (move to FFI boundary adapter layer, #1488)"
        )
    for m in RE_CUMEMCPY_CALL.finditer(src):
        line_no = src[: m.start()].count("\n") + 1
        violations.append(
            f"{label}:{line_no}: SafeFFI boundary violation — raw `{m.group(1)}` call inside "
            f"safe hot-path module (route through guarded `cuda_ffi.rs` boundary, #1488)"
        )
    return violations


def run_self_test() -> int:
    clean_cuda_ffi = """
    pub fn copy_ok(&self, dst_ptr: CUdeviceptr, src: &[u8]) -> Result<(), String> {
        let (src_ptr, byte_len) = crate::ffi_borrow::checked_host_ro_ffi_ptr(src, "copy_ok")?;
        unsafe { check_cu((self.ctx.api.cuMemcpyHtoD_v2)(dst_ptr, src_ptr, byte_len), "cuMemcpyHtoD_v2") }
    }
    pub fn read_ok(&self, src_ptr: CUdeviceptr, dst: &mut [f32]) -> Result<(), String> {
        let (dst_ptr, byte_len) = crate::ffi_borrow::checked_host_rw_ffi_ptr(dst, "read_ok")?;
        unsafe { check_cu((self.ctx.api.cuMemcpyDtoH_v2)(dst_ptr, src_ptr, byte_len), "cuMemcpyDtoH_v2") }
    }
    """
    if v := audit_cuda_ffi_source("clean_cuda_ffi.rs", clean_cuda_ffi):
        print(f"[FAIL] #1318/#1370 FFI audit self-test rejected clean cuda_ffi: {v}", file=sys.stderr)
        return 1

    bad_htod = """
    pub fn bad_htod(&self, dst_ptr: CUdeviceptr, src: &[u8]) -> Result<(), String> {
        unsafe { check_cu((self.ctx.api.cuMemcpyHtoD_v2)(dst_ptr, src.as_ptr().cast(), src.len()), "cuMemcpyHtoD_v2") }
    }
    """
    bad_htod_var = """
    pub fn bad_htod_var(&self, dst_ptr: CUdeviceptr, src: &[u8]) -> Result<(), String> {
        let src_ptr = src.as_ptr().cast();
        unsafe { check_cu((self.ctx.api.cuMemcpyHtoD_v2)(dst_ptr, src_ptr, src.len()), "cuMemcpyHtoD_v2") }
    }
    """
    bad_htod_var_both = """
    pub fn bad_htod_var_both(&self, dst_ptr: CUdeviceptr, src: &[u8]) -> Result<(), String> {
        let src_ptr = src.as_ptr().cast();
        let byte_len = src.len();
        unsafe { check_cu((self.ctx.api.cuMemcpyHtoD_v2)(dst_ptr, src_ptr, byte_len), "cuMemcpyHtoD_v2") }
    }
    """
    bad_htod_mismatched_len = """
    pub fn bad_htod_mismatched_len(&self, dst_ptr: CUdeviceptr, src: &[u8], other: &[u8]) -> Result<(), String> {
        let (src_ptr, _byte_len) = crate::ffi_borrow::checked_host_ro_ffi_ptr(src, "mismatched")?;
        let (_other_ptr, other_len) = crate::ffi_borrow::checked_host_ro_ffi_ptr(other, "other")?;
        unsafe { check_cu((self.ctx.api.cuMemcpyHtoD_v2)(dst_ptr, src_ptr, other_len), "cuMemcpyHtoD_v2") }
    }
    """
    bad_htod_shadowed = """
    pub fn bad_htod_shadowed(&self, dst_ptr: CUdeviceptr, src: &[u8]) -> Result<(), String> {
        let (src_ptr, byte_len) = crate::ffi_borrow::checked_host_ro_ffi_ptr(src, "shadow")?;
        let src_ptr = src.as_ptr().cast();
        unsafe { check_cu((self.ctx.api.cuMemcpyHtoD_v2)(dst_ptr, src_ptr, byte_len), "cuMemcpyHtoD_v2") }
    }
    """
    bad_dtoh = """
    pub fn bad_dtoh(&self, src_ptr: CUdeviceptr, dst: &mut [f32]) -> Result<(), String> {
        unsafe { check_cu((self.ctx.api.cuMemcpyDtoH_v2)(dst.as_mut_ptr().cast(), src_ptr, 16), "cuMemcpyDtoH_v2") }
    }
    """
    bad_dtoh_ro_guard = """
    pub fn bad_dtoh_ro_guard(&self, src_ptr: CUdeviceptr, dst: &mut [f32]) -> Result<(), String> {
        let (dst_ptr, byte_len) = crate::ffi_borrow::checked_host_ro_ffi_ptr(dst, "wrong_dir")?;
        unsafe { check_cu((self.ctx.api.cuMemcpyDtoH_v2)(dst_ptr as *mut _, src_ptr, byte_len), "cuMemcpyDtoH_v2") }
    }
    """
    bad_async = """
    pub fn bad_async(&self, dst_ptr: CUdeviceptr, src: &[u8], s: CUstream) -> Result<(), String> {
        unsafe { check_cu((self.ctx.api.cuMemcpyHtoDAsync_v2)(dst_ptr, src.as_ptr() as *const c_void, src.len(), s), "async") }
    }
    """
    for name, snippet in [
        ("unguarded_htod_inline", bad_htod),
        ("unguarded_htod_via_var", bad_htod_var),
        ("unguarded_htod_via_two_vars", bad_htod_var_both),
        ("mismatched_ptr_len_pair", bad_htod_mismatched_len),
        ("shadowed_checked_ptr", bad_htod_shadowed),
        ("unguarded_dtoh_inline", bad_dtoh),
        ("dtoh_with_ro_guard", bad_dtoh_ro_guard),
        ("unguarded_htod_async", bad_async),
    ]:
        if not audit_cuda_ffi_source(name, snippet):
            print(f"[FAIL] #1318/#1370 FFI audit mutant `{name}` was NOT caught!", file=sys.stderr)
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
        print(f"[FAIL] #1318/#1370 FFI audit self-test rejected clean ffi_borrow: {v}", file=sys.stderr)
        return 1

    bad_magic = clean_borrow.replace("FFI_BORROW_PERM_ACTIVE_1318_SSOT,", "1,")
    bad_missing_ir = clean_borrow.replace("ffi_reborrow_allowed_1318_ir,", "")
    for name, snippet in [
        ("hardcoded_perm_literal", bad_magic),
        ("missing_lean_ir_guard", bad_missing_ir),
    ]:
        if not audit_ffi_borrow_module(name, snippet):
            print(f"[FAIL] #1318/#1370 FFI audit mutant `{name}` was NOT caught!", file=sys.stderr)
            return 1

    clean_gate_script = (
        "python3 tools/audit_ffi_aliasing.py --self-test\n"
        "python3 tools/audit_ffi_aliasing.py\n"
    )
    if v := audit_ci_parity("local.sh", clean_gate_script, "ci.yml", clean_gate_script):
        print(f"[FAIL] #1370 CI parity self-test rejected clean config: {v}", file=sys.stderr)
        return 1
    if not audit_ci_parity("local.sh", clean_gate_script, "ci.yml", "python3 tools/audit_ptx_lean.py\n"):
        print("[FAIL] #1370 CI parity mutant (missing CI FFI audit) was NOT caught!", file=sys.stderr)
        return 1

    clean_safe_hotpath = "pub fn compute(xs: &[u16]) -> usize { xs.len() * 2 }\n"
    if v := audit_safeffi_boundary_concentration_1488("clean_hot.rs", clean_safe_hotpath, is_safe_hotpath=True):
        print(f"[FAIL] #1488 SafeFFI self-test rejected clean safe hotpath: {v}", file=sys.stderr)
        return 1
    for name, snippet in [
        ("safeffi_extern_c_in_hotpath", 'extern "C" { fn raw_c_op(p: *mut u8, n: usize); }'),
        ("safeffi_cumemcpy_in_hotpath", "unsafe { cuMemcpyHtoD_v2(dst, ptr, len); }"),
    ]:
        if not audit_safeffi_boundary_concentration_1488(name, snippet, is_safe_hotpath=True):
            print(f"[FAIL] #1488 SafeFFI mutant `{name}` was NOT caught!", file=sys.stderr)
            return 1

    print(
        "[PASS] FFI pointer-provenance & SafeFFI boundary static audit self-test (#1318/#1370/#1488): "
        "4 clean + 13 mutants verified (100% kill rate)."
    )
    return 0


def run_repo_audit(root: Path) -> int:
    cuda_ffi_path = root / "crates/leansonic-core/src/cuda_ffi.rs"
    ffi_borrow_path = root / "crates/leansonic-core/src/ffi_borrow.rs"
    local_gate_path = root / "tools/check_all_gates.sh"
    ci_gate_path = root / ".github/workflows/ci_gates.yml"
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
    if local_gate_path.is_file() and ci_gate_path.is_file():
        violations.extend(
            audit_ci_parity(
                "tools/check_all_gates.sh",
                local_gate_path.read_text(encoding="utf-8"),
                ".github/workflows/ci_gates.yml",
                ci_gate_path.read_text(encoding="utf-8"),
            )
        )
    for hot_rel in SAFEFFI_PURE_HOTPATH_MODULES_1488:
        hot_path = root / hot_rel
        if hot_path.is_file():
            violations.extend(
                audit_safeffi_boundary_concentration_1488(
                    hot_rel,
                    hot_path.read_text(encoding="utf-8"),
                    is_safe_hotpath=True,
                )
            )
    if violations:
        for v in violations:
            print(f"[FAIL] {v}", file=sys.stderr)
        return 1
    print(
        "[PASS] FFI pointer-provenance & non-aliasing static audit clean "
        "(cuda_ffi.rs + ffi_borrow.rs + local/CI Gate 2 parity, #1318/#1370)."
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="LeanSonic FFI pointer-provenance & non-aliasing auditor (#1318/#1370)"
    )
    parser.add_argument("--self-test", action="store_true", help="Run mutation-killing self-test suite")
    parser.add_argument("--root", type=Path, default=ROOT, help="Repository root")
    args = parser.parse_args()
    if args.self_test:
        return run_self_test()
    return run_repo_audit(args.root)


if __name__ == "__main__":
    raise SystemExit(main())
