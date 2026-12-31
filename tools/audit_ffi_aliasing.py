#!/usr/bin/env python3
"""
LeanSonic Gate 2 — Complete Rust ⇄ CUDA Driver FFI Safety & Pointer Provenance Auditor
(`#1318`, `#1370`, `#1488`, `#1686`, `#1722`)
======================================================================================
Clean-room static audit enforcing that:
  1. Every `cuMemcpyHtoD*` / `cuMemcpyDtoH*` call site in `cuda_ffi.rs` passes a `(ptr, len)`
     variable pair bound directly by the matching Lean-SSOT FFI span guard
     (`checked_host_ro_ffi_ptr` for HtoD, `checked_host_rw_ffi_ptr` for DtoH) in the same
     enclosing function without intervening shadowing/reassignment (#1318, #1370).
  2. Every remaining CUDA Driver `unsafe extern "C"` boundary call in `cuda_ffi.rs`
     (`cuMemsetD8_v2`, `cuMemsetD8Async`, `cuMemsetD32Async`, `cuMemcpyDtoDAsync_v2`,
     `cuMemcpyBatchAsync`, `cuMemcpyBatchAsync_v2`, `cuMemHostRegister_v2`,
     `cuMemAddressReserve`, `cuMemMap`, `cuLaunchKernel`, `cuLaunchKernelEx`) — whether
     invoked directly or via an `Option`-unwrapped function-pointer binding — executes the
     matching Lean-SSOT `checked_*_ffi_*` precondition guard in its enclosing function (#1686,
     `KaPilot` `arXiv:2607.21957`), AND every `cuMemsetD32Async` call passes the exact live
     `(d_ptr, n_elems)` pair returned by `checked_memset_d32_ffi_args` without intervening
     reassignment, shadowing, or count mutation (#1722).
  3. `crates/leansonic-core/src/ffi_borrow.rs` delegates all Tree Borrows permission codes,
     non-aliasing / reborrow decisions, and CUDA Driver boundary predicates to Lean-generated
     `generated_spec.rs` and `generated_low_ir.rs` (`*_1318_ir` & `cuda_ffi_*_1686_ir`).
  4. Local Gate 2 (`tools/check_all_gates.sh`) and CI Gate 2 (`.github/workflows/ci_gates.yml`)
     both enforce `audit_ffi_aliasing.py --self-test` and `audit_ffi_aliasing.py`.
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

DRIVER_EXTENDED_APIS_1686: dict[str, str] = {
    "cuMemsetD8_v2": "checked_memset_d8_ffi_args",
    "cuMemsetD8Async": "checked_memset_d8_ffi_args",
    "cuMemsetD32Async": "checked_memset_d32_ffi_args",
    "cuMemcpyDtoDAsync_v2": "checked_dtod_ffi_args",
    "cuMemcpyBatchAsync_v2": "checked_batch_memcpy_ffi_args",
    "cuMemcpyBatchAsync": "checked_batch_memcpy_ffi_args",
    "cuMemHostRegister_v2": "checked_host_register_ffi_ptr",
    "cuMemAddressReserve": "checked_vmm_reserve_ffi_args",
    "cuMemMap": "checked_vmm_map_ffi_args",
    "cuLaunchKernel": "checked_launch_kernel_ffi_args",
    "cuLaunchKernelEx": "checked_launch_kernel_ffi_args",
}

_EXT_API_ALT_1686 = "|".join(
    sorted(DRIVER_EXTENDED_APIS_1686.keys(), key=len, reverse=True)
)

RE_EXTENDED_DIRECT_CALL_1686 = re.compile(
    rf'\b({_EXT_API_ALT_1686})\s*\)*\s*\(',
)

RE_EXTENDED_ALIAS_BIND_1686 = re.compile(
    rf'\blet\s+(?:Some\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)|([A-Za-z_][A-Za-z0-9_]*))\s*='
    rf'[^;{{]*?\.\s*({_EXT_API_ALT_1686})\b',
    re.DOTALL,
)

RE_IDENT = re.compile(r'^[A-Za-z_][A-Za-z0-9_]*$')

RE_GUARD_TUPLE_BIND = re.compile(
    r'\blet\s*\(\s*(?:mut\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*,\s*(?:mut\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*\)\s*='
    r'[^;]*?\b(checked_host_(?:ro|rw)_ffi_ptr|checked_memset_d32_ffi_args)\s*\(',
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
    "cuda_ffi_memset_d8_valid_1686_ir",
    "cuda_ffi_memset_d32_valid_1686_ir",
    "cuda_ffi_dtod_valid_1686_ir",
    "cuda_ffi_batch_header_valid_1686_ir",
    "cuda_ffi_batch_entry_valid_1686_ir",
    "cuda_ffi_host_register_valid_1686_ir",
    "cuda_ffi_vmm_reserve_valid_1686_ir",
    "cuda_ffi_vmm_map_valid_1686_ir",
    "cuda_ffi_launch_valid_1686_ir",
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
    """Replace double-quoted string literal contents with spaces while preserving line numbers."""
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


def _find_enclosing_fn_bounds(src: str, call_pos: int) -> tuple[int, int]:
    """Return `(open_brace_idx + 1, close_brace_idx)` of the innermost `fn` enclosing `call_pos`."""
    fn_starts = [m.start() for m in RE_FN_HEADER.finditer(src, 0, call_pos)]
    for start in reversed(fn_starts):
        brace_idx = src.find("{", start, call_pos)
        if brace_idx == -1:
            continue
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
        depth = 0
        in_str = False
        escape = False
        close_idx = -1
        for idx in range(brace_idx, len(src)):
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
                        close_idx = idx
                        break
        if close_idx != -1 and brace_idx < call_pos < close_idx:
            return (brace_idx + 1, close_idx)
    return (0, len(src))


def _find_enclosing_fn_body_prefix(src: str, call_pos: int) -> str:
    body_start, _ = _find_enclosing_fn_bounds(src, call_pos)
    return src[body_start:call_pos]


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


def _verify_memset_d32_live_pair_1722(
    label: str,
    src: str,
    call_start: int,
    open_paren_idx: int,
    prefix: str,
    call_desc: str,
) -> list[str]:
    """Issue #1722: enforce that `cuMemsetD32Async(dst_ptr, ui, elem_count, stream)` passes
    the exact live `(d_ptr, n_elems)` identifier pair returned by `checked_memset_d32_ffi_args`
    with zero post-guard shadowing, reassignment, or expression substitution."""
    line_no = src[:call_start].count("\n") + 1
    args = _extract_balanced_call_args(src, open_paren_idx)
    if args is None:
        return [f"{label}:{line_no}: could not parse arguments for `{call_desc}` (#1722)"]
    if len(args) != 4:
        return [
            f"{label}:{line_no}: unexpected arity {len(args)} for `{call_desc}` "
            f"(expected 4, #1722)"
        ]
    dst_arg, count_arg = args[0], args[2]
    if not RE_IDENT.match(dst_arg) or not RE_IDENT.match(count_arg):
        return [
            f"{label}:{line_no}: `{call_desc}` passes non-identifier `(dst, count)` "
            f"(dst=`{dst_arg}`, count=`{count_arg}`); must bind `(d_ptr, n_elems)` via "
            f"`checked_memset_d32_ffi_args` (#1722)"
        ]
    live_pairs = _active_guarded_pairs(prefix)
    bound_guard = live_pairs.get((dst_arg, count_arg))
    if bound_guard != "checked_memset_d32_ffi_args":
        return [
            f"{label}:{line_no}: `{call_desc}` passes unverified, shadowed, or mismatched "
            f"`(dst, count)` (`{dst_arg}`, `{count_arg}`; bound_guard={bound_guard!r}, expected "
            f"`checked_memset_d32_ffi_args`) (#1722)"
        ]
    return []


def _audit_extended_driver_calls_1686(label: str, src: str) -> list[str]:
    """Issue #1686 (`KaPilot` `arXiv:2607.21957`) & Issue #1722: verify every direct or
    Option-aliased call to `cuMemset*`, `cuMemcpyDtoD*`, `cuMemcpyBatch*`, `cuMemHostRegister*`,
    `cuMemAddressReserve`, `cuMemMap`, and `cuLaunchKernel*` is preceded in its enclosing
    function by the matching Lean-SSOT `checked_*_ffi_*` guard, and `cuMemsetD32Async` binds
    and passes its exact live `(d_ptr, n_elems)` pair."""
    violations: list[str] = []

    # 1. Direct `(*.cuApi)(...)` or `cuApi(...)` invocations.
    for m in RE_EXTENDED_DIRECT_CALL_1686.finditer(src):
        api_name = m.group(1)
        expected_guard = DRIVER_EXTENDED_APIS_1686[api_name]
        line_no = src[: m.start()].count("\n") + 1
        prefix = _find_enclosing_fn_body_prefix(src, m.start())
        if re.search(rf'\b{re.escape(expected_guard)}\s*\(', prefix) is None:
            violations.append(
                f"{label}:{line_no}: `{api_name}` invoked without preceding Lean-SSOT "
                f"`{expected_guard}(...)` boundary guard in enclosing function (#1686)"
            )
            continue
        if api_name == "cuMemsetD32Async":
            violations.extend(
                _verify_memset_d32_live_pair_1722(
                    label, src, m.start(), m.end() - 1, prefix, api_name
                )
            )

    # 2. Aliased function-pointer bindings (`let f = ctx.api.cuLaunchKernelEx...` / `if let Some(f) = ...`).
    for bm in RE_EXTENDED_ALIAS_BIND_1686.finditer(src):
        alias_var = bm.group(1) or bm.group(2)
        api_name = bm.group(3)
        if not alias_var:
            continue
        expected_guard = DRIVER_EXTENDED_APIS_1686[api_name]
        body_start, body_end = _find_enclosing_fn_bounds(src, bm.start())
        search_region = src[bm.end() : body_end]
        for cm in re.finditer(rf'\b{re.escape(alias_var)}\s*\(', search_region):
            abs_call_pos = bm.end() + cm.start()
            abs_open_paren = bm.end() + cm.end() - 1
            line_no = src[:abs_call_pos].count("\n") + 1
            prefix = src[body_start:abs_call_pos]
            if re.search(rf'\b{re.escape(expected_guard)}\s*\(', prefix) is None:
                violations.append(
                    f"{label}:{line_no}: aliased `{api_name}` (`{alias_var}(...)`) invoked without "
                    f"preceding Lean-SSOT `{expected_guard}(...)` boundary guard (#1686)"
                )
                continue
            if api_name == "cuMemsetD32Async":
                violations.extend(
                    _verify_memset_d32_live_pair_1722(
                        label,
                        src,
                        abs_call_pos,
                        abs_open_paren,
                        prefix,
                        f"{api_name} via {alias_var}",
                    )
                )
    return violations


def audit_cuda_ffi_source(label: str, raw_src: str) -> list[str]:
    """Verify every `cuMemcpy(HtoD|DtoH)*` call passes a live `(ptr, len)` pair returned by
    the matching Lean-SSOT host slice guard, and every extended CUDA Driver FFI boundary call
    is preceded by its matching Lean-SSOT `checked_*_ffi_*` precondition guard (#1318/#1370/#1686)."""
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

    violations.extend(_audit_extended_driver_calls_1686(label, src))
    return violations


def audit_ffi_borrow_module(label: str, raw_src: str) -> list[str]:
    """Verify `ffi_borrow.rs` delegates to Lean 4 SSOT constants and `*_1318_ir` / `*_1686_ir` functions."""
    violations: list[str] = []
    src = strip_rust_comments(raw_src)
    for tok in REQUIRED_FFI_BORROW_TOKENS:
        if tok not in src:
            violations.append(
                f"{label}: missing required Lean 4 SSOT FFI contract binding `{tok}` (#1318/#1686)"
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
    100% free of raw `extern \"C\"` / CUDA Driver FFI boundaries."""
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
    for m in RE_EXTENDED_DIRECT_CALL_1686.finditer(src):
        line_no = src[: m.start()].count("\n") + 1
        violations.append(
            f"{label}:{line_no}: SafeFFI boundary violation — raw `{m.group(1)}` call inside "
            f"safe hot-path module (#1488/#1686)"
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
    pub fn ext_ok(&self, f: CUfunction, s: CUstream, params: &mut [*mut c_void]) -> Result<(), String> {
        let (d, n) = crate::ffi_borrow::checked_memset_d8_ffi_args(0x1000, 64, "d8")?;
        unsafe { check_cu((self.ctx.api.cuMemsetD8Async)(d, 0, n, s), "cuMemsetD8Async")?; }
        let (d32, n32) = crate::ffi_borrow::checked_memset_d32_ffi_args(0x1000, 16, "d32")?;
        unsafe { check_cu((self.ctx.api.cuMemsetD32Async)(d32, 0x7FC0_0000, n32, s), "cuMemsetD32Async")?; }
        let (dd, ss, nb) = crate::ffi_borrow::checked_dtod_ffi_args(0x1000, 0x2000, 64, "dtod")?;
        unsafe { check_cu((self.ctx.api.cuMemcpyDtoDAsync_v2)(dd, ss, nb, s), "dtod")?; }
        let (va, sz, h) = crate::ffi_borrow::checked_vmm_map_ffi_args(0x20_0000, 0x20_0000, 0x20_0000, 1, "map")?;
        let map_fn = self.ctx.api.cuMemMap.ok_or("no vmm")?;
        unsafe { check_cu(map_fn(va, sz, 0, h, 0), "cuMemMap")?; }
        crate::ffi_borrow::checked_launch_kernel_ffi_args(f as usize, (1, 1, 1), (128, 1, 1), 0, "lk")?;
        if let Some(launch_ex) = self.ctx.api.cuLaunchKernelEx {
            unsafe { check_cu(launch_ex(core::ptr::null(), f, params.as_mut_ptr(), core::ptr::null_mut()), "ex")?; }
        }
        unsafe { check_cu((self.ctx.api.cuLaunchKernel)(f, 1, 1, 1, 128, 1, 1, 0, s, params.as_mut_ptr(), core::ptr::null_mut()), "lk") }
    }
    """
    if v := audit_cuda_ffi_source("clean_cuda_ffi.rs", clean_cuda_ffi):
        print(f"[FAIL] FFI audit self-test rejected clean cuda_ffi: {v}", file=sys.stderr)
        return 1

    mutants_cuda_ffi = [
        (
            "unguarded_htod_inline",
            """
            pub fn bad(&self, dst_ptr: CUdeviceptr, src: &[u8]) -> Result<(), String> {
                unsafe { check_cu((self.ctx.api.cuMemcpyHtoD_v2)(dst_ptr, src.as_ptr().cast(), src.len()), "htod") }
            }
            """,
        ),
        (
            "unguarded_htod_via_var",
            """
            pub fn bad(&self, dst_ptr: CUdeviceptr, src: &[u8]) -> Result<(), String> {
                let src_ptr = src.as_ptr().cast();
                let byte_len = src.len();
                unsafe { check_cu((self.ctx.api.cuMemcpyHtoD_v2)(dst_ptr, src_ptr, byte_len), "htod") }
            }
            """,
        ),
        (
            "mismatched_ptr_len_pair",
            """
            pub fn bad(&self, dst_ptr: CUdeviceptr, src: &[u8], other: &[u8]) -> Result<(), String> {
                let (src_ptr, _byte_len) = crate::ffi_borrow::checked_host_ro_ffi_ptr(src, "mismatched")?;
                let (_other_ptr, other_len) = crate::ffi_borrow::checked_host_ro_ffi_ptr(other, "other")?;
                unsafe { check_cu((self.ctx.api.cuMemcpyHtoD_v2)(dst_ptr, src_ptr, other_len), "htod") }
            }
            """,
        ),
        (
            "shadowed_checked_ptr",
            """
            pub fn bad(&self, dst_ptr: CUdeviceptr, src: &[u8]) -> Result<(), String> {
                let (src_ptr, byte_len) = crate::ffi_borrow::checked_host_ro_ffi_ptr(src, "shadow")?;
                let src_ptr = src.as_ptr().cast();
                unsafe { check_cu((self.ctx.api.cuMemcpyHtoD_v2)(dst_ptr, src_ptr, byte_len), "htod") }
            }
            """,
        ),
        (
            "unguarded_dtoh_inline",
            """
            pub fn bad(&self, src_ptr: CUdeviceptr, dst: &mut [f32]) -> Result<(), String> {
                unsafe { check_cu((self.ctx.api.cuMemcpyDtoH_v2)(dst.as_mut_ptr().cast(), src_ptr, 16), "dtoh") }
            }
            """,
        ),
        (
            "dtoh_with_ro_guard",
            """
            pub fn bad(&self, src_ptr: CUdeviceptr, dst: &mut [f32]) -> Result<(), String> {
                let (dst_ptr, byte_len) = crate::ffi_borrow::checked_host_ro_ffi_ptr(dst, "wrong_dir")?;
                unsafe { check_cu((self.ctx.api.cuMemcpyDtoH_v2)(dst_ptr as *mut _, src_ptr, byte_len), "dtoh") }
            }
            """,
        ),
        (
            "unguarded_htod_async",
            """
            pub fn bad(&self, dst_ptr: CUdeviceptr, src: &[u8], s: CUstream) -> Result<(), String> {
                unsafe { check_cu((self.ctx.api.cuMemcpyHtoDAsync_v2)(dst_ptr, src.as_ptr() as *const c_void, src.len(), s), "async") }
            }
            """,
        ),
        (
            "unguarded_memset_d8_1686",
            """
            pub fn bad(&self, p: CUdeviceptr) -> Result<(), String> {
                unsafe { check_cu((self.ctx.api.cuMemsetD8_v2)(p, 0, 64), "d8") }
            }
            """,
        ),
        (
            "unguarded_memset_d8_async_1686",
            """
            pub fn bad(&self, p: CUdeviceptr, s: CUstream) -> Result<(), String> {
                unsafe { check_cu((self.ctx.api.cuMemsetD8Async)(p, 0, 64, s), "d8a") }
            }
            """,
        ),
        (
            "unguarded_memset_d32_async_1686",
            """
            pub fn bad(&self, p: CUdeviceptr, s: CUstream) -> Result<(), String> {
                unsafe { check_cu((self.ctx.api.cuMemsetD32Async)(p, 0, 16, s), "d32a") }
            }
            """,
        ),
        (
            "memset_d32_mutated_count_expr_1722",
            """
            pub fn bad(&self, p: CUdeviceptr, cnt: usize, s: CUstream) -> Result<(), String> {
                let (d_ptr, n_elems) = crate::ffi_borrow::checked_memset_d32_ffi_args(p, cnt, "d32a")?;
                unsafe { check_cu((self.ctx.api.cuMemsetD32Async)(d_ptr, 0, n_elems.saturating_sub(1), s), "d32a") }
            }
            """,
        ),
        (
            "memset_d32_raw_count_var_1722",
            """
            pub fn bad(&self, p: CUdeviceptr, cnt: usize, s: CUstream) -> Result<(), String> {
                let (d_ptr, _n_elems) = crate::ffi_borrow::checked_memset_d32_ffi_args(p, cnt, "d32a")?;
                unsafe { check_cu((self.ctx.api.cuMemsetD32Async)(d_ptr, 0, cnt, s), "d32a") }
            }
            """,
        ),
        (
            "memset_d32_reassigned_count_1722",
            """
            pub fn bad(&self, p: CUdeviceptr, cnt: usize, s: CUstream) -> Result<(), String> {
                let (d_ptr, mut n_elems) = crate::ffi_borrow::checked_memset_d32_ffi_args(p, cnt, "d32a")?;
                n_elems = 0;
                unsafe { check_cu((self.ctx.api.cuMemsetD32Async)(d_ptr, 0, n_elems, s), "d32a") }
            }
            """,
        ),
        (
            "memset_d32_shadowed_ptr_1722",
            """
            pub fn bad(&self, p: CUdeviceptr, cnt: usize, s: CUstream) -> Result<(), String> {
                let (d_ptr, n_elems) = crate::ffi_borrow::checked_memset_d32_ffi_args(p, cnt, "d32a")?;
                let d_ptr = p + 4;
                unsafe { check_cu((self.ctx.api.cuMemsetD32Async)(d_ptr, 0, n_elems, s), "d32a") }
            }
            """,
        ),
        (
            "memset_d32_aliased_mutated_count_1722",
            """
            pub fn bad(&self, p: CUdeviceptr, cnt: usize, s: CUstream) -> Result<(), String> {
                let (d_ptr, n_elems) = crate::ffi_borrow::checked_memset_d32_ffi_args(p, cnt, "d32a")?;
                let f = self.ctx.api.cuMemsetD32Async;
                unsafe { check_cu(f(d_ptr, 0, n_elems - 1, s), "d32a") }
            }
            """,
        ),
        (
            "unguarded_dtod_async_1686",
            """
            pub fn bad(&self, d: CUdeviceptr, src: CUdeviceptr, s: CUstream) -> Result<(), String> {
                unsafe { check_cu((self.ctx.api.cuMemcpyDtoDAsync_v2)(d, src, 64, s), "dtod") }
            }
            """,
        ),
        (
            "unguarded_batch_memcpy_alias_1686",
            """
            pub fn bad(&self, d: &mut [u64], s: &mut [u64], z: &mut [usize]) -> Result<(), String> {
                if let Some(f_v2) = self.api.cuMemcpyBatchAsync_v2 {
                    return unsafe { check_cu(f_v2(d.as_mut_ptr(), s.as_mut_ptr(), z.as_mut_ptr(), 1, core::ptr::null_mut(), core::ptr::null_mut(), 0, self.compute_stream), "batch") };
                }
                Ok(())
            }
            """,
        ),
        (
            "unguarded_host_register_alias_1686",
            """
            pub fn bad(&self, buf: &mut [u8]) -> Result<(), String> {
                let reg_fn = self.api.cuMemHostRegister_v2.ok_or("no reg")?;
                unsafe { check_cu(reg_fn(buf.as_mut_ptr().cast(), buf.len(), 0), "reg") }
            }
            """,
        ),
        (
            "unguarded_vmm_reserve_alias_1686",
            """
            pub fn bad(&self) -> Result<u64, String> {
                let reserve_fn = self.api.cuMemAddressReserve.ok_or("no res")?;
                let mut ptr = 0u64;
                unsafe { check_cu(reserve_fn(&mut ptr, 4096, 4096, 0, 0), "res")?; }
                Ok(ptr)
            }
            """,
        ),
        (
            "unguarded_vmm_map_alias_1686",
            """
            pub fn bad(&self, va: u64, h: u64) -> Result<(), String> {
                let map_fn = self.api.cuMemMap.ok_or("no map")?;
                unsafe { check_cu(map_fn(va, 4096, 0, h, 0), "map") }
            }
            """,
        ),
        (
            "unguarded_launch_kernel_1686",
            """
            pub fn bad(&self, f: CUfunction, s: CUstream, p: &mut [*mut c_void]) -> Result<(), String> {
                unsafe { check_cu((self.api.cuLaunchKernel)(f, 1, 1, 1, 128, 1, 1, 0, s, p.as_mut_ptr(), core::ptr::null_mut()), "lk") }
            }
            """,
        ),
        (
            "unguarded_launch_kernel_ex_alias_1686",
            """
            pub fn bad(&self, f: CUfunction, p: &mut [*mut c_void]) -> Result<(), String> {
                let launch_ex = self.api.cuLaunchKernelEx.ok_or("no ex")?;
                unsafe { check_cu(launch_ex(core::ptr::null(), f, p.as_mut_ptr(), core::ptr::null_mut()), "ex") }
            }
            """,
        ),
    ]
    for name, snippet in mutants_cuda_ffi:
        if not audit_cuda_ffi_source(name, snippet):
            print(f"[FAIL] FFI audit mutant `{name}` was NOT caught!", file=sys.stderr)
            return 1

    clean_borrow = "\n".join(f"use crate::generated_low_ir::{t};" for t in REQUIRED_FFI_BORROW_TOKENS if t.endswith("_ir")) + "\n" + """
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
        print(f"[FAIL] FFI audit self-test rejected clean ffi_borrow: {v}", file=sys.stderr)
        return 1

    bad_magic = clean_borrow.replace("FFI_BORROW_PERM_ACTIVE_1318_SSOT,", "1,")
    bad_missing_ir = clean_borrow.replace("cuda_ffi_launch_valid_1686_ir", "other_fn")
    for name, snippet in [
        ("hardcoded_perm_literal", bad_magic),
        ("missing_lean_1686_ir_guard", bad_missing_ir),
    ]:
        if not audit_ffi_borrow_module(name, snippet):
            print(f"[FAIL] FFI audit mutant `{name}` was NOT caught!", file=sys.stderr)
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
        ("safeffi_culanch_in_hotpath_1686", "unsafe { cuLaunchKernel(f, 1, 1, 1, 32, 1, 1, 0, s, p, e); }"),
    ]:
        if not audit_safeffi_boundary_concentration_1488(name, snippet, is_safe_hotpath=True):
            print(f"[FAIL] #1488/#1686 SafeFFI mutant `{name}` was NOT caught!", file=sys.stderr)
            return 1

    total_mutants = len(mutants_cuda_ffi) + 2 + 1 + 3
    print(
        f"[PASS] Complete CUDA Driver FFI safety & pointer-provenance static audit self-test "
        f"(#1318/#1370/#1488/#1686): 4 clean + {total_mutants} mutants verified (100% kill rate)."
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
        "[PASS] Complete CUDA Driver FFI safety & pointer-provenance static audit clean "
        "(cuda_ffi.rs + ffi_borrow.rs + local/CI Gate 2 parity, #1318/#1370/#1488/#1686)."
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="LeanSonic FFI pointer-provenance & CUDA Driver boundary auditor (#1318/#1370/#1686)"
    )
    parser.add_argument("--self-test", action="store_true", help="Run mutation-killing self-test suite")
    parser.add_argument("--root", type=Path, default=ROOT, help="Repository root")
    args = parser.parse_args()
    if args.self_test:
        return run_self_test()
    return run_repo_audit(args.root)


if __name__ == "__main__":
    raise SystemExit(main())
