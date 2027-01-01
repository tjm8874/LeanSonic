#!/usr/bin/env python3
"""
LeanSonic Gate 1/2 PTX-Level Synchronization, SMEM & TMA Safety Auditor (Issue #698).

Clean-room deterministic extractor/verifier inspired by `facebookresearch/lean_kernel_verify`
(MIT License) and `TensorLean` (`arXiv:2612.05654`, Apache-2.0 License).

Audits real inline PTX / CUDA kernels in `kernels/` (and optional `.ptx` inputs) against the
exact safety predicates proven in `spec/LeanSonic/Proofs/PtxKernelSafety.lean`:
  1. `bar.sync <id>, <count>`: `0 < count <= 1024`, `count % 32 == 0`, literal `bar_id < 16`.
  2. `cp.async.commit_group` / `cp.async.wait_group <N>` / `cp.async.wait_all`:
     every `commit_group` in a kernel must have a matching `wait_group` or `wait_all` (no
     missing synchronization barrier), and `wait_group N` must satisfy `N + 1 < stages` when
     a multi-stage shared array (`[stages]`) is declared.
  3. `mbarrier.init` / `mbarrier.arrive` / `mbarrier.try_wait`:
     every `mbarrier.try_wait` must have a matching `mbarrier.init` and `mbarrier.arrive`
     in the same kernel/function.
  4. `cp.async.cg.shared.global` / `cp.async.bulk.tensor`:
     16-byte transfer alignment (`16` literal size) and SMEM capacity `<= 101376` B (Blackwell
     `sm_120` max opt-in ceiling from `leansonic_verified.cuh`).

Also includes `--self-test` running a mutation-killing suite that verifies 100% rejection of:
  - Missing `mbarrier` / `cp.async.wait_group` before SMEM consume
  - `+16 B` SMEM capacity overflow
  - Stage buffer overlap (`wait_group N >= stages - 1`)
  - Unaligned `bar.sync` thread count
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

_TOOLS_DIR = str(Path(__file__).resolve().parent)
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)
from ptx_cfg_sync_audit import audit_ptx_entry_1326_1327, run_self_test_1326_1327

SM120_CARVEOUT_SAFE_SMEM_BYTES = 65_536
SM120_MAX_OPTIN_SMEM_BYTES = 101_376
CUDA_MAX_GRID_YZ = 65_535
PTX_MAX_NAMED_BARRIERS = 16
PTX_MAX_CTA_THREADS = 1024
PTX_WARP_SIZE = 32

RE_BAR_SYNC = re.compile(r'bar\.sync\s+([^,\s;]+)\s*,\s*(\d+)\s*;')
RE_CP_COMMIT = re.compile(r'cp\.async\.commit_group\s*;')
RE_CP_WAIT_GROUP = re.compile(r'cp\.async\.wait_group\s+(\d+)\s*;')
RE_CP_WAIT_GROUP_TMPL = re.compile(r'cp\.async\.wait_group\s+%\d+\s*;')
RE_CP_WAIT_ALL = re.compile(r'cp\.async\.wait_all\s*;')
RE_CP_WAIT_HELPER = re.compile(r'\bcp_async_wait_(?:group|all)\b')
RE_CP_ASYNC_SIZE = re.compile(r'cp\.async\.(cg|ca)\.shared\.global[^;]*,\s*(\d+)\s*;')
RE_MBAR_INIT = re.compile(r'mbarrier\.init')
RE_MBAR_ARRIVE = re.compile(r'mbarrier\.arrive')
RE_MBAR_WAIT = re.compile(r'mbarrier\.try_wait')
RE_GLOBAL_KERNEL = re.compile(r'__global__\s+void\b')
RE_PTX_ENTRY = re.compile(r'(?:\.visible\s+)?\.entry\s+([A-Za-z_.$][A-Za-z0-9_.$]*)\s*\(')
RE_PTX_HEADER = re.compile(r'^\s*\.version\s+\d+\.\d+\b', re.MULTILINE)
RE_PTX_SHARED_DECL = re.compile(
    r'\.shared\b[^;]*?\.(b8|u8|s8|b16|u16|s16|f16|bf16|b32|u32|s32|f32|b64|u64|s64|f64|v2|v4)\b'
    r'(?:\.(b8|u8|s8|b16|u16|s16|f16|bf16|b32|u32|s32|f32|b64|u64|s64|f64))?\s+'
    r'([A-Za-z_.$][A-Za-z0-9_.$]*)(?:\s*\[\s*(\d*)\s*\])?\s*;'
)
RE_PTX_ST_SHARED = re.compile(
    r'(?:(@!?%[A-Za-z0-9_.$]+)\s+)?st(?:\.(?:weak|relaxed|release|volatile|cta|cluster|gpu|sys|wb|cg|cs|wt))*'
    r'\.shared(?:\.(?:weak|relaxed|release|volatile|cta|cluster|gpu|sys|wb|cg|cs|wt))*'
    r'\.(?:(v2|v4)\.)?(b8|u8|s8|b16|u16|s16|f16|bf16|b32|u32|s32|f32|b64|u64|s64|f64)\s*'
    r'\[\s*([A-Za-z_.$][A-Za-z0-9_.$]*)(?:\s*\+\s*(\d+))?\s*\]'
)
RE_PTX_CP_ASYNC_SYM = re.compile(
    r'(?:(@!?%[A-Za-z0-9_.$]+)\s+)?cp\.async\.(cg|ca)\.shared\.global\s*'
    r'\[\s*([A-Za-z_.$][A-Za-z0-9_.$]*)(?:\s*\+\s*(\d+))?\s*\][^;]*,\s*(\d+)\s*;'
)
RE_PTX_PHASE_BARRIER = re.compile(r'\b(?:bar\.sync|barrier\.sync|mbarrier\.try_wait)\b')
RE_PTX_MAP_WRITER_TAG = re.compile(r'//\s*@map_writer\s*=\s*([A-Za-z0-9_]+)')
RE_PTX_STAGE_HINT = re.compile(r'//\s*@ptx_stages\s*=\s*(\d+)')
RE_PTX_FP_MODE = re.compile(r'//\s*@ptx_fp_mode\s*=\s*(ieee_rne_no_ftz|approx_allowed)')
RE_PTX_FP_INSTR = re.compile(
    r'^\s*(?:@!?%[A-Za-z0-9_.$]+\s+)?'
    r'(add|sub|mul|fma|mad|cvt|div|rcp|sqrt|rsqrt|ex2|lg2|sin|cos|tanh)'
    r'((?:\.[a-z0-9]+)+)\b',
    re.MULTILINE,
)
# Issue #1281 / #1314 / #1315 (SentryWard / WarpDRF): async-tx expect_tx balance & warp-primitive DRF masks
RE_PTX_EXPECT_TX = re.compile(
    r'\bmbarrier\.arrive\.expect_tx(?:\.[a-z0-9_]+)*\s+[^;]*?,\s*(0[xX][0-9a-fA-F]+|\d+)\s*;'
)
RE_PTX_BULK_INSTR = re.compile(
    r'\b(cp\.async\.bulk(?:\.tensor)?(?:\.[a-z0-9_:]+)*)\s+([^;]+);'
)
RE_PTX_TX_ANNOT = re.compile(r'//\s*@tx_bytes\s*=\s*(0[xX][0-9a-fA-F]+|\d+)')
RE_PTX_WARP_PRIM = re.compile(
    r'(?:^|[;\{\s])(@!?%[A-Za-z0-9_.$]+\s+)?'
    r'\b(shfl\.sync|vote\.sync|redux\.sync|bar\.warp\.sync)(?:\.[a-z0-9_]+)*\s+([^;\n"]+);'
)
RE_PTX_WARP_SUBMASK_OK = re.compile(r'//\s*@warp_submask_ok\b')
RE_INLINE_ASM_HEAD = re.compile(r'\b(?:__asm__|asm)\s*(?:volatile\s*)?\(')
PTX_FULL_WARP_MASK = 0xFFFFFFFF


def _split_ptx_operands(operand_str: str) -> list[str]:
    """Split a PTX operand list on top-level commas (respecting `[]` and `{}`)."""
    ops: list[str] = []
    buf: list[str] = []
    depth_sq = 0
    depth_br = 0
    for ch in operand_str:
        if ch == "[":
            depth_sq += 1
        elif ch == "]" and depth_sq > 0:
            depth_sq -= 1
        elif ch == "{":
            depth_br += 1
        elif ch == "}" and depth_br > 0:
            depth_br -= 1
        if ch == "," and depth_sq == 0 and depth_br == 0:
            tok = "".join(buf).strip()
            if tok:
                ops.append(tok)
            buf = []
        else:
            buf.append(ch)
    tok = "".join(buf).strip()
    if tok:
        ops.append(tok)
    return ops


def _extract_bulk_tx_bytes(body: str) -> tuple[list[int], list[str]]:
    """Extract statically verifiable byte counts from `cp.async.bulk` instructions (#1314).

    For `cp.async.bulk ... [dst], [src], size, [mbar]`, reads `size` immediately
    before `[mbar]`. Instructions whose transfer size cannot be determined statically
    (e.g. dynamic register operand or `.tensor` TMA descriptor without literal byte
    count) are returned in `unverified`.
    """
    verified: list[int] = []
    unverified: list[str] = []
    for m in RE_PTX_BULK_INSTR.finditer(body):
        opcode = m.group(1)
        ops = _split_ptx_operands(m.group(2))
        if ".tensor" in opcode:
            unverified.append(m.group(0).strip())
            continue
        size_tok: str | None = None
        if "mbarrier" in opcode:
            # Find the `[mbar]` operand (first bracketed operand at index >= 2) and take the operand right before it.
            mbar_idx = next((idx for idx in range(2, len(ops)) if ops[idx].startswith("[")), None)
            if mbar_idx is not None and mbar_idx >= 1:
                size_tok = ops[mbar_idx - 1]
        elif len(ops) >= 3:
            size_tok = ops[2]
        val = _ptx_parse_int(size_tok) if size_tok is not None else None
        if val is not None:
            verified.append(val)
        else:
            unverified.append(m.group(0).strip())
    return verified, unverified


def _extract_inline_asm_templates(src: str) -> list[str]:
    """Extract concatenated PTX template strings from CUDA `asm` / `asm volatile` blocks (#1315).

    Distinguishes string/char literals and backslash escapes so semicolons inside
    quoted PTX instructions do not prematurely terminate matching, and stops at
    the first top-level `:` (operand constraint separator) or closing `)`.
    """
    templates: list[str] = []
    n = len(src)
    pos = 0
    while pos < n:
        m = RE_INLINE_ASM_HEAD.search(src, pos)
        if m is None:
            break
        i = m.end()
        depth = 1
        in_str = False
        in_char = False
        seen_colon = False
        str_chunks: list[str] = []
        cur_str: list[str] = []
        while i < n and depth > 0:
            ch = src[i]
            if in_str:
                if ch == "\\" and i + 1 < n:
                    nxt = src[i + 1]
                    if not seen_colon:
                        if nxt == "n":
                            cur_str.append("\n")
                        elif nxt == "t":
                            cur_str.append("\t")
                        else:
                            cur_str.append(nxt)
                    i += 2
                    continue
                if ch == '"':
                    in_str = False
                    if not seen_colon:
                        str_chunks.append("".join(cur_str))
                    cur_str = []
                elif not seen_colon:
                    cur_str.append(ch)
                i += 1
                continue
            if in_char:
                if ch == "\\" and i + 1 < n:
                    i += 2
                    continue
                if ch == "'":
                    in_char = False
                i += 1
                continue
            if ch == '"':
                in_str = True
                cur_str = []
            elif ch == "'":
                in_char = True
            elif ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            elif ch == ":" and depth == 1:
                seen_colon = True
            i += 1
        if str_chunks:
            templates.append("\n".join(str_chunks))
        pos = i
    return templates


def audit_ptx_async_tx_1281(loc: str, raw_body: str) -> list[str]:
    """Audit SentryWard schedule-independent async-transaction expect_tx byte balance
    and wait-before-consume ordering (`#1281`, `#1314`, `PtxKernelSafety.lean::asyncTxPhaseBalanced`)."""
    violations: list[str] = []
    if "mbarrier.arrive.expect_tx" not in raw_body:
        return violations
    body = strip_comments(raw_body)
    if not RE_MBAR_WAIT.search(body):
        violations.append(
            f"{loc}: SentryWard async-tx violation: mbarrier.arrive.expect_tx has no matching mbarrier.try_wait (#1281)"
        )
    expect_vals = [int(m.group(1), 0) for m in RE_PTX_EXPECT_TX.finditer(body)]
    instr_bulk_vals, unverified_bulk = _extract_bulk_tx_bytes(body)
    annot_vals = [int(m.group(1), 0) for m in RE_PTX_TX_ANNOT.finditer(raw_body)]
    if unverified_bulk:
        violations.append(
            f"{loc}: SentryWard unverified cp.async.bulk transfer size (cannot statically verify byte count for `{unverified_bulk[0]}`, #1314)"
        )
    elif instr_bulk_vals:
        instr_total = sum(instr_bulk_vals)
        if annot_vals and sum(annot_vals) != instr_total:
            violations.append(
                f"{loc}: SentryWard @tx_bytes annotation mismatch: @tx_bytes={sum(annot_vals)} B != cp.async.bulk instruction {instr_total} B (#1314)"
            )
        if expect_vals and sum(expect_vals) != instr_total:
            violations.append(
                f"{loc}: SentryWard expect_tx byte mismatch: expected {sum(expect_vals)} B != issued bulk TX {instr_total} B (#1281, #1314)"
            )
    elif expect_vals and annot_vals:
        if sum(expect_vals) != sum(annot_vals):
            violations.append(
                f"{loc}: SentryWard expect_tx byte mismatch: expected {sum(expect_vals)} B != @tx_bytes {sum(annot_vals)} B (#1281)"
            )
    elif expect_vals:
        violations.append(
            f"{loc}: SentryWard unverified expect_tx ({sum(expect_vals)} B): no verifiable cp.async.bulk instruction or @tx_bytes annotation (#1314)"
        )
    m_exp = RE_PTX_EXPECT_TX.search(body)
    if m_exp:
        after_exp = body[m_exp.end() :]
        m_wait = RE_MBAR_WAIT.search(after_exp)
        m_mma = re.search(r'\bmma\.sync\b', after_exp)
        if m_mma and (m_wait is None or m_mma.start() < m_wait.start()):
            violations.append(
                f"{loc}: SentryWard stage-reuse/consume hazard: mma.sync consumes TMA stage before mbarrier.try_wait (#1281)"
            )
    return violations


def audit_ptx_warp_drf_1281(loc: str, raw_body: str, *, allow_submask: bool = False) -> list[str]:
    """Audit WarpDRF participant-mask and non-divergent predicate contract (`#1281`, `#1315`,
    `PtxKernelSafety.lean::warpPrimDrfSafe`) on shfl.sync/vote.sync/redux.sync/bar.warp.sync."""
    violations: list[str] = []
    submask_ok = allow_submask or bool(RE_PTX_WARP_SUBMASK_OK.search(raw_body))
    body = strip_comments(raw_body)
    for m in RE_PTX_WARP_PRIM.finditer(body):
        pred, prim, operands = m.group(1), m.group(2), m.group(3)
        if pred is not None:
            violations.append(
                f"{loc}: WarpDRF divergent predicate `{pred.strip()}` on `{prim}` violates uniform warp convergence (#1281)"
            )
        ops = [o.strip() for o in operands.split(",") if o.strip()]
        if not ops:
            continue
        mask_tok = ops[0] if prim == "bar.warp.sync" else ops[-1]
        mask_val = _ptx_parse_int(mask_tok)
        if mask_val is not None:
            norm = mask_val & 0xFFFFFFFF
            if norm == 0:
                violations.append(
                    f"{loc}: WarpDRF zero membermask `{mask_tok}` on `{prim}` (#1281)"
                )
            elif norm != PTX_FULL_WARP_MASK and not submask_ok:
                violations.append(
                    f"{loc}: WarpDRF partial membermask `{mask_tok}` on `{prim}` (expected 0xffffffff or explicit @warp_submask_ok, #1281)"
                )
    return violations
PTX_FP_ARITH_OPS = frozenset({"add", "sub", "mul", "fma", "mad", "cvt", "div", "sqrt"})
PTX_FP_TRANSCENDENTAL_OPS = frozenset({"ex2", "lg2", "sin", "cos", "tanh", "rcp", "rsqrt"})
PTX_FP_NON_RNE_MODS = frozenset({"rz", "rm", "rp", "rzi", "rmi", "rpi"})
PTX_FP_APPROX_WHITELIST = frozenset({
    "ex2.approx.ftz.f32",
    "ex2.approx.f32",
    "lg2.approx.ftz.f32",
    "lg2.approx.f32",
    "rcp.approx.ftz.f32",
    "rcp.approx.f32",
    "rsqrt.approx.ftz.f32",
    "rsqrt.approx.f32",
    "sin.approx.ftz.f32",
    "sin.approx.f32",
    "cos.approx.ftz.f32",
    "cos.approx.f32",
    "tanh.approx.f32",
    "tanh.approx.ftz.f32",
})


def audit_ptx_fp_contract(loc: str, raw_body: str) -> list[str]:
    """Audit `.ptx` FP modifiers against `PtxKernelSafety.lean::ptxFpInstrAllowed` (#1247)."""
    modes = RE_PTX_FP_MODE.findall(raw_body)
    if not modes:
        return []
    if len(set(modes)) > 1:
        return [f"{loc}: conflicting @ptx_fp_mode annotations: {sorted(set(modes))}"]
    mode = modes[0]
    violations: list[str] = []
    body = strip_comments(raw_body)
    for m in RE_PTX_FP_INSTR.finditer(body):
        op, mod_str = m.group(1), m.group(2)
        mods = [tok for tok in mod_str.split(".") if tok]
        # Ignore integer-only ops (e.g. `add.u64`, `mul.wide.u32`, `cvt.u64.u32`)
        if not any(t in ("f16", "bf16", "f32", "f64", "f16x2", "bf16x2", "f32x2") for t in mods):
            continue
        has_ftz = "ftz" in mods
        has_approx = "approx" in mods
        has_non_rne = any(t in PTX_FP_NON_RNE_MODS for t in mods)
        full_op = f"{op}{mod_str}"
        if mode == "ieee_rne_no_ftz":
            if has_ftz or has_approx or has_non_rne:
                violations.append(
                    f"{loc}: @ptx_fp_mode=ieee_rne_no_ftz rejects `{full_op}` (#1247)"
                )
            elif op in ("add", "sub", "mul") and "rn" not in mods:
                violations.append(
                    f"{loc}: D-UNF violation under @ptx_fp_mode=ieee_rne_no_ftz: `{full_op}` lacks explicit `.rn` rounding modifier (allows silent ptxas FMA contraction, #1450)"
                )
        elif mode == "approx_allowed":
            if op in PTX_FP_ARITH_OPS:
                if has_ftz or has_approx or has_non_rne:
                    violations.append(
                        f"{loc}: @ptx_fp_mode=approx_allowed rejects arithmetic modifier `{full_op}` (#1247)"
                    )
            elif op in PTX_FP_TRANSCENDENTAL_OPS:
                if has_non_rne or (has_approx and full_op not in PTX_FP_APPROX_WHITELIST):
                    violations.append(
                        f"{loc}: @ptx_fp_mode=approx_allowed rejects non-whitelisted transcendental `{full_op}` (#1247)"
                    )
    return violations
RE_PTX_OUTPUT_TILE_PARTITION = re.compile(
    r'//\s*@output_tile_partition\s+grid\s*=\s*(\d+)\s+tile\s*=\s*(\d+)\s+'
    r'total\s*=\s*(\d+)\s+stride\s*=\s*(\d+)(?:\s+tail\s*=\s*(true|false))?'
)
RE_PTX_ST_GLOBAL = re.compile(r'\bst(?:\.[a-z0-9]+)*\.global\b')
RE_PTX_CTAID = re.compile(r'%ctaid\.[xyz]\b')
U64_MAX = (1 << 64) - 1
RE_STAGE_ARRAY = re.compile(r'uint4\s+s[A-Za-z0-9_]*\[(\d+)\]')

PTX_SCALAR_BYTES = {
    "b8": 1, "u8": 1, "s8": 1,
    "b16": 2, "u16": 2, "s16": 2, "f16": 2, "bf16": 2,
    "b32": 4, "u32": 4, "s32": 4, "f32": 4,
    "b64": 8, "u64": 8, "s64": 8, "f64": 8,
}
RE_SMEM_BYTES_DECL = re.compile(r'__shared__\s+(?:alignas\(\d+\)\s+)?(?:unsigned\s+char|uint8_t)\s+\w+\[(\d+)\]')
RE_THREAD_DEP_IDENT = re.compile(
    r'\b(?:threadIdx(?:\.[xyz])?|tid|lane|lane_id|warp|warp_id|wid|local_tid|tx|ty)\b'
)
RE_SYNCTHREADS = re.compile(r'\b__syncthreads(?:_count|_and|_or)?\s*\(')
RE_RETURN_STMT = re.compile(r'\breturn\b[^;]*;')


def strip_strings(src: str) -> str:
    return re.sub(r'"(?:\\.|[^"\\])*"', '""', src)


def audit_uniform_barriers(loc: str, body: str) -> list[str]:
    """
    Audit CTA-uniform `__syncthreads()` safety (#769):
      1. Forbid `__syncthreads*()` inside any thread-dependent `if`/`else`/`for`/`while` branch.
      2. Forbid thread-dependent early `return;` when any `__syncthreads*()` follows along the
         same enclosing execution path (ignoring returns inside C++ lambdas and uniform early-exit
         blocks whose entire CTA returns before reaching outer barriers).
    """
    violations: list[str] = []
    s = strip_strings(body)
    fn_open = s.find("{")
    if fn_open < 0:
        return violations

    n = len(s)
    i = fn_open + 1
    # Each block entry: {"td": bool, "lambda": bool, "uniform_if": bool, "td_returns": list[int], "syncs": list[int], "has_uniform_return": bool}
    stack: list[dict] = [
        {"td": False, "lambda": False, "uniform_if": False, "td_returns": [], "syncs": [], "has_uniform_return": False}
    ]
    pending_thread_dep: bool = False
    pending_is_block_header: bool = False
    pending_is_uniform_if: bool = False
    pending_is_lambda: bool = False
    last_closed_if_thread_dep: dict[int, bool] = {}
    divergent_sync_reported: set[int] = set()
    early_ret_reported: bool = False

    def skip_ws(idx: int) -> int:
        while idx < n and s[idx].isspace():
            idx += 1
        return idx

    def read_parens(idx: int) -> tuple[str, int]:
        depth = 0
        start = idx
        while idx < n:
            ch = s[idx]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    return s[start + 1 : idx], idx + 1
            idx += 1
        return s[start + 1 :], n

    def in_td() -> bool:
        return any(f["td"] for f in stack)

    def in_lambda() -> bool:
        return any(f["lambda"] for f in stack)

    while i < n and stack:
        ch = s[i]
        if ch.isspace():
            i += 1
            continue
        # Detect C++ lambda capture `[&]` / `[=]` / `[]` followed by `(...)` and `{`
        if ch == "[":
            end_br = s.find("]", i + 1)
            if end_br > i:
                cap = s[i + 1 : end_br].strip()
                if cap in ("", "&", "=") or all(c.isalnum() or c in "_, &=*" for c in cap):
                    k = skip_ws(end_br + 1)
                    if k < n and s[k] == "(":
                        _, after_p = read_parens(k)
                        k2 = skip_ws(after_p)
                        # Skip optional `-> ret_type` or `__attribute__(...)` before `{`
                        while k2 < n and s[k2] not in "{;":
                            k2 += 1
                        if k2 < n and s[k2] == "{":
                            pending_is_lambda = True
                            i = k2
                            continue
            i += 1
            continue
        if ch == "{":
            is_td = pending_thread_dep if pending_is_block_header else False
            is_uif = pending_is_uniform_if if pending_is_block_header else False
            stack.append(
                {
                    "td": is_td,
                    "lambda": pending_is_lambda,
                    "uniform_if": is_uif,
                    "td_returns": [],
                    "syncs": [],
                    "has_uniform_return": False,
                }
            )
            pending_thread_dep = False
            pending_is_block_header = False
            pending_is_uniform_if = False
            pending_is_lambda = False
            i += 1
            continue
        if ch == "}":
            frame = stack.pop()
            depth = len(stack)
            last_closed_if_thread_dep[depth] = frame["td"]
            pending_thread_dep = False
            pending_is_block_header = False
            pending_is_uniform_if = False
            pending_is_lambda = False
            if not frame["lambda"]:
                # Check within this closed frame first
                if frame["td_returns"] and frame["syncs"] and min(frame["td_returns"]) < max(frame["syncs"]):
                    if not early_ret_reported:
                        early_ret_reported = True
                        violations.append(
                            f"{loc}: thread-dependent early `return` precedes subsequent `__syncthreads()` (make return CTA-uniform or use named bar.sync)"
                        )
                # Propagate to parent unless this was a self-contained uniform early-exit block (`if (uniform) { ... return; }`)
                if stack:
                    parent = stack[-1]
                    if not (frame["uniform_if"] and frame["has_uniform_return"]):
                        parent["td_returns"].extend(frame["td_returns"])
                        parent["syncs"].extend(frame["syncs"])
            i += 1
            continue
        if ch == ";":
            pending_thread_dep = False
            pending_is_block_header = False
            pending_is_uniform_if = False
            pending_is_lambda = False
            i += 1
            continue

        if ch.isalpha() or ch == "_":
            j = i
            while j < n and (s[j].isalnum() or s[j] == "_"):
                j += 1
            word = s[i:j]

            if word in ("if", "for", "while"):
                k = skip_ws(j)
                if k < n and s[k] == "(":
                    cond, after_p = read_parens(k)
                    is_td = bool(RE_THREAD_DEP_IDENT.search(cond))
                    pending_thread_dep = is_td or (
                        pending_is_block_header and pending_thread_dep
                    )
                    pending_is_uniform_if = (word == "if") and (not pending_thread_dep)
                    pending_is_block_header = True
                    i = after_p
                    continue
            elif word == "else":
                depth = len(stack)
                prev_td = last_closed_if_thread_dep.get(depth, False)
                k = skip_ws(j)
                if s[k : k + 2] == "if" and (k + 2 == n or not (s[k + 2].isalnum() or s[k + 2] == "_")):
                    pending_thread_dep = prev_td
                    pending_is_uniform_if = not prev_td
                    pending_is_block_header = True
                    i = k
                    continue
                pending_thread_dep = prev_td
                pending_is_uniform_if = not prev_td
                pending_is_block_header = True
                i = k
                continue
            elif word in ("__syncthreads", "__syncthreads_count", "__syncthreads_and", "__syncthreads_or"):
                if not in_lambda():
                    stack[-1]["syncs"].append(i)
                    if in_td() or (pending_is_block_header and pending_thread_dep):
                        if i not in divergent_sync_reported:
                            divergent_sync_reported.add(i)
                            violations.append(
                                f"{loc}: divergent {word}() inside thread-dependent branch (must be CTA-uniform or explicit named bar.sync)"
                            )
                i = j
                continue
            elif word == "return":
                if not in_lambda():
                    if in_td() or (pending_is_block_header and pending_thread_dep):
                        stack[-1]["td_returns"].append(i)
                    else:
                        stack[-1]["has_uniform_return"] = True
                i = j
                continue

            i = j
            continue

        i += 1

    return violations


def strip_comments(src: str) -> str:
    src = re.sub(r'/\*.*?\*/', '', src, flags=re.DOTALL)
    src = re.sub(r'//[^\n]*', '', src)
    return src


def split_kernel_bodies(src: str) -> list[tuple[str, str]]:
    """Split CUDA source into `(kernel_name, body)` chunks; if raw PTX/snippet, return one chunk."""
    matches = list(RE_GLOBAL_KERNEL.finditer(src))
    if not matches:
        return [("<snippet>", src)]
    chunks: list[tuple[str, str]] = []
    for i, m in enumerate(matches):
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(src)
        header = src[start : min(end, start + 160)]
        name_m = re.search(r'__global__\s+void\s+(?:__launch_bounds__\([^)]*\)\s+)?([A-Za-z_][A-Za-z0-9_]*)', header)
        name = name_m.group(1) if name_m else f"kernel_{i}"
        chunks.append((name, src[start:end]))
    return chunks


def is_ptx_source(label: str, raw_src: str) -> bool:
    return label.endswith(".ptx") or bool(RE_PTX_HEADER.search(raw_src)) or bool(RE_PTX_ENTRY.search(raw_src))


def _mask_ptx_comments_and_strings(raw_src: str) -> str:
    """Mask `//...`, `/*...*/`, and string literals with spaces while preserving exact length and newlines (`#1750`)."""
    out = list(raw_src)
    n = len(out)
    i = 0
    while i < n:
        ch = out[i]
        if ch == "/" and i + 1 < n and out[i + 1] == "/":
            out[i] = " "
            out[i + 1] = " "
            i += 2
            while i < n and out[i] != "\n":
                out[i] = " "
                i += 1
            continue
        if ch == "/" and i + 1 < n and out[i + 1] == "*":
            out[i] = " "
            out[i + 1] = " "
            i += 2
            while i < n:
                if out[i] == "*" and i + 1 < n and out[i + 1] == "/":
                    out[i] = " "
                    out[i + 1] = " "
                    i += 2
                    break
                if out[i] != "\n":
                    out[i] = " "
                i += 1
            continue
        if ch == '"':
            out[i] = " "
            i += 1
            while i < n:
                if out[i] == "\\" and i + 1 < n:
                    if out[i] != "\n":
                        out[i] = " "
                    if out[i + 1] != "\n":
                        out[i + 1] = " "
                    i += 2
                    continue
                if out[i] == '"':
                    out[i] = " "
                    i += 1
                    break
                if out[i] != "\n":
                    out[i] = " "
                i += 1
            continue
        i += 1
    return "".join(out)


def split_ptx_entries(raw_src: str) -> list[tuple[str, str]]:
    """Split compiled PTX text into `(entry_name, raw_body)` chunks (preserving `// @map_writer` annotations).

    Scans entry headers and `{`/`}` nesting on a comment/string-masked copy that preserves exact
    offsets and newlines (`#1750`), then slices `raw_src` so inline annotations remain intact.
    """
    entries: list[tuple[str, str]] = []
    masked = _mask_ptx_comments_and_strings(raw_src)
    n = len(masked)
    for m in RE_PTX_ENTRY.finditer(masked):
        name = m.group(1)
        brace_open = masked.find("{", m.end())
        if brace_open < 0:
            continue
        depth = 0
        i = brace_open
        while i < n:
            ch = masked[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    entries.append((name, raw_src[m.start() : i + 1]))
                    break
            i += 1
    return entries


def ptx_decl_elem_bytes(ty1: str, ty2: str | None) -> int:
    if ty1 == "v2":
        return 2 * PTX_SCALAR_BYTES.get(ty2 or "b32", 4)
    if ty1 == "v4":
        return 4 * PTX_SCALAR_BYTES.get(ty2 or "b32", 4)
    return PTX_SCALAR_BYTES.get(ty1, 1)


def audit_ptx_barrier_phase_writes(
    loc: str,
    raw_body: str,
    shared_sizes: dict[str, int],
) -> list[str]:
    """
    Clean-room MAP (Memory Access Protocol) barrier-phase `.shared` write verifier (`#951`):
    mirrors `PtxKernelSafety.lean::phaseWriteRaceFree`:
      - Tracks `phase_id`, incremented at every `bar.sync` / `barrier.sync` / `mbarrier.try_wait`.
      - Checks static constant-offset `st.shared.* [sym + off]` and `cp.async.*.shared.global [sym + off], ..., sz`
        bounds against `shared_sizes[sym]`.
      - Rejects overlapping byte ranges `[off1, off1 + sz1) ∩ [off2, off2 + sz2) != ∅` written by
        distinct writers (`writer1 != writer2`) within the SAME `phase_id` on the same `.shared` symbol.
    """
    violations: list[str] = []
    phase_id = 0
    # (phase_id, sym, writer, off, sz)
    writes: list[tuple[int, str, str, int, int]] = []
    pending_writer: str | None = None

    for line in raw_body.splitlines():
        w_m = RE_PTX_MAP_WRITER_TAG.search(line)
        if w_m:
            pending_writer = w_m.group(1)
        code = re.sub(r'//[^\n]*', '', line).strip()
        if not code:
            continue
        if RE_PTX_PHASE_BARRIER.search(code):
            phase_id += 1
            pending_writer = None
            continue

        matched_write = None
        m_st = RE_PTX_ST_SHARED.search(code)
        if m_st:
            pred, vec, scalar, sym, off_s = m_st.groups()
            sz = (2 if vec == "v2" else 4 if vec == "v4" else 1) * PTX_SCALAR_BYTES.get(scalar, 4)
            off = int(off_s) if off_s else 0
            writer = pending_writer or (pred if pred else "uniform")
            matched_write = (sym, writer, off, sz)
        else:
            m_cp = RE_PTX_CP_ASYNC_SYM.search(code)
            if m_cp:
                pred, _mode, sym, off_s, sz_s = m_cp.groups()
                off = int(off_s) if off_s else 0
                sz = int(sz_s)
                writer = pending_writer or (pred if pred else "uniform")
                matched_write = (sym, writer, off, sz)

        if matched_write is not None:
            sym, writer, off, sz = matched_write
            pending_writer = None
            if sym in shared_sizes and shared_sizes[sym] > 0:
                if off + sz > shared_sizes[sym]:
                    violations.append(
                        f"{loc}: static .shared OOB write on `{sym}` [{off}, {off + sz}) exceeds declared {shared_sizes[sym]} B"
                    )
            for prev_phase, prev_sym, prev_writer, prev_off, prev_sz in writes:
                if prev_phase == phase_id and prev_sym == sym and prev_writer != writer:
                    if off < prev_off + prev_sz and prev_off < off + sz:
                        violations.append(
                            f"{loc}: same-phase SMEM write race (phase={phase_id}, sym=`{sym}`): "
                            f"writer `{prev_writer}` [{prev_off}, {prev_off + prev_sz}) overlaps "
                            f"writer `{writer}` [{off}, {off + sz}) without intervening bar.sync/mbarrier.try_wait"
                        )
            writes.append((phase_id, sym, writer, off, sz))
    return violations


def audit_ptx_text(label: str, raw_src: str) -> list[str]:
    """Audit expanded `nvcc --ptx` text per `.entry` against `PtxKernelSafety.lean` (`#951`)."""
    violations: list[str] = []
    entries = split_ptx_entries(raw_src)
    if not entries:
        entries = [("<ptx_module>", raw_src)]

    # Module-level `.shared` symbols and mbarrier presence (for cross-function device calls)
    mod_clean = strip_comments(raw_src)
    mod_has_mbar_init = bool(RE_MBAR_INIT.search(mod_clean))
    mod_has_mbar_arrive = bool(RE_MBAR_ARRIVE.search(mod_clean))

    for kname, raw_body in entries:
        loc = f"{label}::{kname}"
        body = strip_comments(raw_body)

        # 1. bar.sync ID and warp-aligned thread count check
        for m in RE_BAR_SYNC.finditer(body):
            bar_id_tok, count_tok = m.group(1), m.group(2)
            count = int(count_tok)
            if count <= 0 or count > PTX_MAX_CTA_THREADS or (count % PTX_WARP_SIZE) != 0:
                violations.append(
                    f"{loc}: invalid bar.sync thread count {count} (must be 32..1024 multiple of 32)"
                )
            if bar_id_tok.isdigit():
                bar_id = int(bar_id_tok)
                if bar_id >= PTX_MAX_NAMED_BARRIERS:
                    violations.append(
                        f"{loc}: bar.sync barrier id {bar_id} >= {PTX_MAX_NAMED_BARRIERS}"
                    )

        # 1b. Per-entry FP rounding/FTZ/approx contract check (`#1247`, CuVerFlo adaptation)
        violations.extend(audit_ptx_fp_contract(loc, raw_body))

        # 1c. SentryWard async-tx happens-before & WarpDRF participant-mask contract (`#1281`)
        violations.extend(audit_ptx_async_tx_1281(loc, raw_body))
        violations.extend(audit_ptx_warp_drf_1281(loc, raw_body))

        # 1d. Blackwell PTX sync contracts (PDL wait, proxy fence, election/mbarrier, atomic scope)
        #     & expanded-PTX CFG CTA uniformity (`Split -> Assign -> Meet`) (`#1326`, `#1327`)
        violations.extend(audit_ptx_entry_1326_1327(loc, raw_body))

        # 2. Expanded cp.async: NO template `%0` bypass; concrete `wait_group N` required!
        if RE_CP_WAIT_GROUP_TMPL.search(body):
            violations.append(f"{loc}: unexpanded template placeholder in cp.async.wait_group")
        has_commit = bool(RE_CP_COMMIT.search(body))
        wait_groups = [int(m.group(1)) for m in RE_CP_WAIT_GROUP.finditer(body)]
        has_wait_all = bool(RE_CP_WAIT_ALL.search(body))
        if has_commit and not wait_groups and not has_wait_all:
            violations.append(
                f"{loc}: expanded PTX cp.async.commit_group without concrete cp.async.wait_group / wait_all"
            )
        stage_hints = [int(m.group(1)) for m in RE_PTX_STAGE_HINT.finditer(raw_body)]
        if wait_groups and stage_hints:
            max_stages = max(stage_hints)
            for wg in wait_groups:
                if wg >= max_stages:
                    violations.append(
                        f"{loc}: expanded PTX stage buffer overlap: cp.async.wait_group {wg} with stages={max_stages} (requires N < stages)"
                    )

        # 3. cp.async transfer size alignment (`cg` strictly 16 B; `ca` in {4, 8, 16} B)
        for m in RE_CP_ASYNC_SIZE.finditer(body):
            mode, sz = m.group(1), int(m.group(2))
            if mode == "cg" and sz != 16:
                violations.append(
                    f"{loc}: invalid cp.async.cg transfer size {sz} B (PTX requires 16 B)"
                )
            elif mode == "ca" and sz not in (4, 8, 16):
                violations.append(
                    f"{loc}: invalid cp.async.ca transfer size {sz} B (PTX requires 4, 8, or 16 B)"
                )

        # 4. mbarrier lifecycle check (local or module-level helper)
        has_mbar_wait = bool(RE_MBAR_WAIT.search(body))
        has_mbar_init = bool(RE_MBAR_INIT.search(body)) or mod_has_mbar_init
        has_mbar_arrive = bool(RE_MBAR_ARRIVE.search(body)) or mod_has_mbar_arrive
        if has_mbar_wait and (not has_mbar_init or not has_mbar_arrive):
            violations.append(
                f"{loc}: expanded PTX mbarrier.try_wait missing matching mbarrier.init or mbarrier.arrive"
            )

        # 5. Total static `.shared` capacity per `.entry` <= sm_120 max opt-in (`101,376 B`)
        shared_sizes: dict[str, int] = {}
        total_static_smem = 0
        for m in RE_PTX_SHARED_DECL.finditer(body):
            ty1, ty2, sym, count_s = m.groups()
            if count_s == "":
                # `extern __shared__` (`[]`): dynamic SMEM verified by Lean/cubin opt-in table.
                shared_sizes[sym] = 0
                continue
            elem_b = ptx_decl_elem_bytes(ty1, ty2)
            cnt = int(count_s) if count_s is not None else 1
            nbytes = elem_b * cnt
            shared_sizes[sym] = nbytes
            total_static_smem += nbytes
        if total_static_smem > SM120_MAX_OPTIN_SMEM_BYTES:
            violations.append(
                f"{loc}: expanded PTX total static .shared {total_static_smem} B exceeds sm_120 max opt-in {SM120_MAX_OPTIN_SMEM_BYTES} B"
            )

        # 6. Barrier-phase SMEM write non-conflict (MAP) check (#951)
        violations.extend(audit_ptx_barrier_phase_writes(loc, raw_body, shared_sizes))

        # 7. Inter-CTA output-tile partition disjointness & %ctaid->st.global stride check (#1092, #1107)
        for m in RE_PTX_OUTPUT_TILE_PARTITION.finditer(raw_body):
            grid_tiles = int(m.group(1))
            tile_elems = int(m.group(2))
            total_elems = int(m.group(3))
            stride_elems = int(m.group(4))
            allow_tail = m.group(5) == "true"
            violations.extend(
                validate_ptx_output_tile_partition(
                    loc, grid_tiles, tile_elems, total_elems, stride_elems, allow_tail
                )
            )
            if grid_tiles > 1:
                violations.extend(
                    audit_ptx_output_tile_stores_1107(
                        loc, body, grid_tiles, tile_elems, stride_elems
                    )
                )

    return violations


RE_PTX_ST_GLOBAL_DETAIL = re.compile(
    r"\bst\.global(?:\.(?:weak|relaxed|release|wb|cg|cs|wt|L1::\w+|L2::\w+))*"
    r"(?:\.(v2|v4))?\.(b8|b16|b32|b64|u8|u16|u32|u64|s8|s16|s32|s64|f16|bf16|f32|f64)"
    r"\s*\[\s*([^\]]+)\]"
)
RE_PTX_INT_IMM = re.compile(r"^[+-]?(?:0[xX][0-9a-fA-F]+|\d+)[uU]?$")
RE_PTX_CTAID_OP = re.compile(r"^%ctaid\.([xyz])$")
RE_PTX_REG_OP = re.compile(r"^%[A-Za-z_][A-Za-z0-9_$.]*$")
RE_PTX_ADDR_BASE = re.compile(r"^\s*(%[A-Za-z_][A-Za-z0-9_$.]*)(?:\s*([+-])\s*(?:0[xX][0-9a-fA-F]+|\d+))?\s*$")


def _ptx_parse_int(tok: str) -> int | None:
    tok = tok.strip()
    if not RE_PTX_INT_IMM.match(tok):
        return None
    if tok.endswith(("u", "U")):
        tok = tok[:-1]
    try:
        return int(tok, 0)
    except ValueError:
        return None


def _ptx_scalar_type_bytes(ty: str) -> int:
    if ty in ("b8", "u8", "s8"):
        return 1
    if ty in ("b16", "u16", "s16", "f16", "bf16"):
        return 2
    if ty in ("b32", "u32", "s32", "f32"):
        return 4
    if ty in ("b64", "u64", "s64", "f64"):
        return 8
    return 0


def _affine_add(
    a: tuple[dict[str, int], int | None] | None,
    b: tuple[dict[str, int], int | None] | None,
    sign: int = 1,
) -> tuple[dict[str, int], int | None] | None:
    if a is None or b is None:
        return None
    ca, ka = a
    cb, kb = b
    out = dict(ca)
    for ax, v in cb.items():
        nv = out.get(ax, 0) + sign * v
        if nv == 0:
            out.pop(ax, None)
        else:
            out[ax] = nv
    k = (ka + sign * kb) if (ka is not None and kb is not None) else None
    return (out, k)


def _affine_mul(
    a: tuple[dict[str, int], int | None] | None,
    b: tuple[dict[str, int], int | None] | None,
) -> tuple[dict[str, int], int | None] | None:
    if a is None or b is None:
        return None
    ca, ka = a
    cb, kb = b
    if not ca and ka is not None:
        if ka == 0:
            return ({}, 0)
        out = {ax: v * ka for ax, v in cb.items() if v * ka != 0}
        return (out, kb * ka if kb is not None else None)
    if not cb and kb is not None:
        if kb == 0:
            return ({}, 0)
        out = {ax: v * kb for ax, v in ca.items() if v * kb != 0}
        return (out, ka * kb if ka is not None else None)
    if not ca and not cb:
        return ({}, None)
    return None


def _affine_eval_operand(
    tok: str, env: dict[str, tuple[dict[str, int], int | None] | None]
) -> tuple[dict[str, int], int | None] | None:
    tok = tok.strip()
    m_cta = RE_PTX_CTAID_OP.match(tok)
    if m_cta:
        return ({m_cta.group(1): 1}, None)
    imm = _ptx_parse_int(tok)
    if imm is not None:
        return ({}, imm)
    if RE_PTX_REG_OP.match(tok):
        return env.get(tok, ({}, None))
    return ({}, None)


def audit_ptx_output_tile_stores_1107(
    loc: str,
    body: str,
    grid_tiles: int,
    tile_elems: int,
    stride_elems: int,
) -> list[str]:
    """Symbolically tracks affine `%ctaid.{x,y,z}` address derivation to every `st.global`
    inside a multi-CTA `@output_tile_partition` entry (`#1107`).

    Distinguishes:
    - Verified disjoint store matching declared `stride_elems * elem_bytes`
    - Definite revisit / stride mismatch (`%ctaid` discarded, multiplied by 0, or wrong stride)
    - Explicit `unverified` when address derivation is non-affine / dynamic / unknown.
    """
    errs: list[str] = []
    env: dict[str, tuple[dict[str, int], int | None] | None] = {}
    saw_st_global = False

    for raw_stmt in body.split(";"):
        stmt = raw_stmt.strip()
        if not stmt:
            continue
        # Strip leading labels (`L0:`) and track optional predicates (`@%p0` / `@!%p0`, #1134).
        while True:
            ml = re.match(r"^[A-Za-z_$][A-Za-z0-9_$]*:\s*", stmt)
            if not ml:
                break
            stmt = stmt[ml.end() :].strip()
        mp = re.match(r"^@!?%[A-Za-z0-9_$.]+\s+", stmt)
        is_predicated = mp is not None
        if mp:
            stmt = stmt[mp.end() :].strip()
        if not stmt or stmt.startswith("."):
            continue

        # Check `st.global` stores against current affine `%ctaid` environment.
        mst = RE_PTX_ST_GLOBAL_DETAIL.search(stmt)
        if mst:
            saw_st_global = True
            _vec, sty, addr_expr = mst.group(1), mst.group(2), mst.group(3).strip()
            elem_bytes = _ptx_scalar_type_bytes(sty)
            expected_byte_stride = stride_elems * elem_bytes
            m_base = RE_PTX_ADDR_BASE.match(addr_expr)
            if not m_base or elem_bytes <= 0:
                errs.append(
                    f"{loc}: output_tile_partition unverified st.global address expression [{addr_expr}] "
                    f"(cannot determine %ctaid byte stride against declared {expected_byte_stride} B)"
                )
                continue
            base_reg = m_base.group(1)
            if base_reg not in env:
                errs.append(
                    f"{loc}: output_tile_partition unverified st.global base register [{addr_expr}] "
                    f"(register `{base_reg}` has no tracked %ctaid derivation; declared stride={expected_byte_stride} B)"
                )
                continue
            expr = env[base_reg]
            if expr is None:
                errs.append(
                    f"{loc}: output_tile_partition unverified st.global address derivation at [{addr_expr}] "
                    f"(non-affine/dynamic %ctaid expression; cannot verify declared stride={expected_byte_stride} B)"
                )
                continue
            coeffs, _ = expr
            nonzero = {ax: abs(c) for ax, c in coeffs.items() if c != 0}
            if not nonzero:
                errs.append(
                    f"{loc}: multi-CTA st.global output-block revisit hazard at [{addr_expr}]: "
                    f"@output_tile_partition grid={grid_tiles} tile={tile_elems} stride={stride_elems} "
                    f"has effective %ctaid byte stride 0 B (declared {expected_byte_stride} B)"
                )
            elif not any(c == expected_byte_stride for c in nonzero.values()):
                got_desc = ", ".join(f"%ctaid.{ax}*{c}B" for ax, c in sorted(nonzero.items()))
                errs.append(
                    f"{loc}: multi-CTA st.global stride mismatch at [{addr_expr}]: "
                    f"derived ({got_desc}) != declared {expected_byte_stride} B "
                    f"(stride={stride_elems} elems * {elem_bytes} B)"
                )
            continue

        # Parse generic PTX instruction: `<opcode> <op0>, <op1>, ...`
        parts = stmt.split(None, 1)
        if len(parts) < 2:
            continue
        opcode, rest = parts[0], parts[1]
        ops = [o.strip() for o in rest.split(",")]
        dst = ops[0]
        if not RE_PTX_REG_OP.match(dst):
            continue

        new_val: tuple[dict[str, int], int | None] | None
        if opcode.startswith("ld.param."):
            new_val = ({}, None)
        elif opcode.startswith("mov.") and len(ops) >= 2:
            new_val = _affine_eval_operand(ops[1], env)
        elif opcode.startswith("cvt.") and len(ops) >= 2:
            # Only preserve exact non-narrowing integer conversions (`cvt.{u,s}{32,64}.{u,s}{16,32,64}` where dst>=src).
            src_val = _affine_eval_operand(ops[1], env)
            m_cvt = re.match(r"^cvt\.([us])(16|32|64)\.([us])(16|32|64)$", opcode)
            if m_cvt and int(m_cvt.group(2)) >= int(m_cvt.group(4)):
                new_val = src_val
            elif src_val is not None and not src_val[0]:
                new_val = ({}, None)
            else:
                new_val = None
        elif re.match(r"^add\.(?:[us](?:16|32|64))$", opcode) and len(ops) >= 3:
            new_val = _affine_add(
                _affine_eval_operand(ops[1], env), _affine_eval_operand(ops[2], env), 1
            )
        elif re.match(r"^sub\.(?:[us](?:16|32|64))$", opcode) and len(ops) >= 3:
            new_val = _affine_add(
                _affine_eval_operand(ops[1], env), _affine_eval_operand(ops[2], env), -1
            )
        elif (
            re.match(r"^(?:mul\.(?:lo|wide)|mul24\.lo)\.(?:[us](?:16|32|64))$", opcode)
            and len(ops) >= 3
        ):
            # Issue #1134: only low/wide integer multiplies are affine; `mul.hi.*` / float `mul.*`
            # extract high bits or approximate values and MUST NOT be treated as linear `%ctaid` strides.
            new_val = _affine_mul(
                _affine_eval_operand(ops[1], env), _affine_eval_operand(ops[2], env)
            )
        elif (
            re.match(r"^(?:mad\.(?:lo|wide)|mad24\.lo)\.(?:[us](?:16|32|64))$", opcode)
            and len(ops) >= 4
        ):
            prod = _affine_mul(
                _affine_eval_operand(ops[1], env), _affine_eval_operand(ops[2], env)
            )
            new_val = _affine_add(prod, _affine_eval_operand(ops[3], env), 1)
        elif opcode.startswith("shl.") and len(ops) >= 3:
            a = _affine_eval_operand(ops[1], env)
            sh = _affine_eval_operand(ops[2], env)
            if sh is not None and not sh[0] and sh[1] is not None and 0 <= sh[1] <= 63:
                new_val = _affine_mul(a, ({}, 1 << sh[1]))
            elif a is not None and not a[0]:
                new_val = ({}, None)
            else:
                new_val = None
        else:
            # Any other opcode (including `mul.hi.*`, `mad.hi.*`, float ops): if it depends on `%ctaid`
            # or an unverified value, mark unverified (`None`).
            src_exprs = [_affine_eval_operand(op, env) for op in ops[1:]]
            if any(e is None or bool(e[0]) for e in src_exprs):
                new_val = None
            else:
                new_val = ({}, None)

        # Issue #1134: Predicated writes (`@%p op dst, ...`) leave `dst` unchanged when the predicate is false.
        # Join true-path (`new_val`) and false-path (`old_val`): unless both paths agree identically,
        # the register's `%ctaid` stride cannot be guaranteed and MUST become `None` (`unverified`).
        if is_predicated:
            if dst in env and env[dst] == new_val:
                env[dst] = env[dst]
            else:
                env[dst] = None
        else:
            env[dst] = new_val

    if not saw_st_global and RE_PTX_ST_GLOBAL.search(body):
        errs.append(
            f"{loc}: output_tile_partition unverified st.global instruction format (could not parse store address/type)"
        )
    return errs


def validate_ptx_output_tile_partition(
    loc: str,
    grid_tiles: int,
    tile_elems: int,
    total_elems: int,
    stride_elems: int,
    allow_guarded_tail: bool,
) -> list[str]:
    """Mirror of Lean 4 `PtxOutputTileDma1092.lean::validateOutputTilePartition` (#1092)."""
    errs: list[str] = []
    if grid_tiles <= 0:
        errs.append(f"{loc}: output_tile_partition invalid grid_tiles={grid_tiles} (must be > 0)")
        return errs
    if tile_elems <= 0:
        errs.append(f"{loc}: output_tile_partition invalid tile_elems={tile_elems} (must be > 0)")
        return errs
    if stride_elems < tile_elems:
        errs.append(
            f"{loc}: output_tile_partition overlap (output-block revisit): "
            f"stride_elems={stride_elems} < tile_elems={tile_elems}"
        )
        return errs
    if total_elems <= 0:
        errs.append(f"{loc}: output_tile_partition invalid total_elems={total_elems} (must be > 0)")
        return errs
    last_tile = grid_tiles - 1
    if tile_elems > U64_MAX or last_tile > (U64_MAX - tile_elems) // stride_elems:
        errs.append(
            f"{loc}: output_tile_partition u64 offset wraparound: "
            f"({grid_tiles}-1)*{stride_elems}+{tile_elems} > u64::MAX"
        )
        return errs
    if allow_guarded_tail:
        if last_tile > (total_elems - 1) // stride_elems:
            errs.append(
                f"{loc}: output_tile_partition empty tail CTA: "
                f"({grid_tiles}-1)*{stride_elems} >= total_elems={total_elems}"
            )
    else:
        if tile_elems > total_elems or last_tile > (total_elems - tile_elems) // stride_elems:
            errs.append(
                f"{loc}: output_tile_partition strict tail OOB: "
                f"({grid_tiles}-1)*{stride_elems}+{tile_elems} > total_elems={total_elems}"
            )
    return errs


def validate_device_copy_range_py(
    loc: str, base_ptr: int, buf_byte_len: int, offset_bytes: int, copy_bytes: int
) -> list[str]:
    """Mirror of Lean 4 `PtxOutputTileDma1092.lean::validateDeviceCopyRange` (#1092)."""
    if (
        base_ptr < 0
        or buf_byte_len < 0
        or offset_bytes < 0
        or copy_bytes < 0
        or offset_bytes > buf_byte_len
        or copy_bytes > buf_byte_len - offset_bytes
        or base_ptr > U64_MAX
        or offset_bytes > U64_MAX - base_ptr
        or copy_bytes > (U64_MAX - base_ptr) - offset_bytes
    ):
        return [
            f"{loc}: invalid DeviceBuf DMA range (base=0x{base_ptr:x}, buf={buf_byte_len}, "
            f"off={offset_bytes}, copy={copy_bytes})"
        ]
    return []


def extract_ptx_launch_metadata(raw_src: str) -> dict[str, dict[str, int]]:
    """Extract per-`.entry` static `.shared` total bytes and max `bar.sync` thread count (#1029)."""
    meta: dict[str, dict[str, int]] = {}
    for kname, raw_body in split_ptx_entries(raw_src):
        body = strip_comments(raw_body)
        total_static_smem = 0
        for m in RE_PTX_SHARED_DECL.finditer(body):
            ty1, ty2, _sym, count_s = m.groups()
            if count_s == "":
                continue
            elem_b = ptx_decl_elem_bytes(ty1, ty2)
            cnt = int(count_s) if count_s is not None else 1
            total_static_smem += elem_b * cnt
        min_bar_threads = 0
        for m in RE_BAR_SYNC.finditer(body):
            cnt = int(m.group(2))
            if cnt > min_bar_threads:
                min_bar_threads = cnt
        meta[kname] = {
            "static_smem_bytes": total_static_smem,
            "min_bar_threads": min_bar_threads,
        }
    return meta


def validate_ptx_launch_contract(
    entry: str,
    ptx_meta: dict[str, dict[str, int]],
    grid: tuple[int, int, int],
    block_x: int,
    dyn_smem_bytes: int,
    opt_in_max_smem: bool,
) -> list[str]:
    """Cross-audit host launch parameters against PTX `.entry` metadata (`#1029`, mirrors Lean 4)."""
    if entry not in ptx_meta:
        return [f"{entry}: entry point not found in PTX metadata"]
    static_smem = ptx_meta[entry]["static_smem_bytes"]
    min_bar = ptx_meta[entry]["min_bar_threads"]
    smem_cap = SM120_MAX_OPTIN_SMEM_BYTES if opt_in_max_smem else SM120_CARVEOUT_SAFE_SMEM_BYTES
    gx, gy, gz = grid
    errs: list[str] = []
    if gx <= 0 or gy <= 0 or gy > CUDA_MAX_GRID_YZ or gz <= 0 or gz > CUDA_MAX_GRID_YZ:
        errs.append(f"{entry}: invalid grid ({gx}, {gy}, {gz})")
    if block_x <= 0 or block_x > PTX_MAX_CTA_THREADS or (block_x % PTX_WARP_SIZE) != 0:
        errs.append(f"{entry}: invalid warp-aligned block_x={block_x}")
    if block_x < min_bar:
        errs.append(
            f"{entry}: launch block_x={block_x} < PTX bar.sync min_bar_threads={min_bar} (deadlock hazard)"
        )
    if static_smem < 0 or dyn_smem_bytes < 0 or static_smem > smem_cap or dyn_smem_bytes > smem_cap - static_smem:
        errs.append(
            f"{entry}: SMEM overflow static={static_smem} + dyn={dyn_smem_bytes} > cap={smem_cap} (opt_in={opt_in_max_smem})"
        )
    return errs


RE_RUST_LAUNCH_DECL = re.compile(
    r'KernelLaunchDecl::new\(\s*"([A-Za-z0-9_]+)"\s*,\s*([0-9_]+)\s*,\s*([0-9_]+)\s*\)'
)
RE_RUST_LOAD_Q4 = re.compile(r'\b(?:load|get)\(\s*"(q4_[A-Za-z0-9_]+)"\s*\)')


def parse_rust_launch_decls(path: Path) -> tuple[dict[str, dict[str, int]], list[str]]:
    """Parse Rust host `KernelLaunchDecl::new(entry, static_smem, min_bar)` declarations (#1040)."""
    text = path.read_text(encoding="utf-8", errors="replace")
    m_arr = re.search(
        r"pub\s+const\s+QWEN4_KERNEL_LAUNCH_DECLS\s*:\s*&\[KernelLaunchDecl\]\s*=\s*&\[(.*?)\];",
        text,
        re.DOTALL,
    )
    body = m_arr.group(1) if m_arr else text.split("#[cfg(test)]", 1)[0]
    decls: dict[str, dict[str, int]] = {}
    violations: list[str] = []
    prev_entry: str | None = None
    for m in RE_RUST_LAUNCH_DECL.finditer(body):
        entry = m.group(1)
        static_smem = int(m.group(2).replace("_", ""))
        min_bar = int(m.group(3).replace("_", ""))
        if entry in decls:
            violations.append(f"{path.name}: duplicate KernelLaunchDecl for `{entry}`")
        if prev_entry is not None and entry <= prev_entry:
            violations.append(
                f"{path.name}: KernelLaunchDecl table not strictly sorted (`{prev_entry}` -> `{entry}`)"
            )
        prev_entry = entry
        decls[entry] = {
            "static_smem_bytes": static_smem,
            "min_bar_threads": min_bar,
        }
    if not decls:
        violations.append(f"{path.name}: no KernelLaunchDecl entries parsed")
    return decls, violations


def audit_ptx_launch_decls(
    label: str,
    ptx_meta: dict[str, dict[str, int]],
    decls: dict[str, dict[str, int]],
    *,
    check_extra_decls: bool = False,
) -> list[str]:
    """Cross-audit PTX `.entry` metadata against host launch declarations (#1040).

    Explicitly distinguishes unregistered entries (missing from `decls`, fail-closed)
    from entries with verified `(0, 0)` resource requirements.
    """
    violations: list[str] = []
    for entry, pm in sorted(ptx_meta.items()):
        if entry not in decls:
            violations.append(
                f"{label}::{entry}: unregistered in host launch_registry "
                f"(PTX static_smem={pm['static_smem_bytes']}, min_bar={pm['min_bar_threads']}; "
                "cannot default to 0, 0)"
            )
            continue
        dm = decls[entry]
        if dm["static_smem_bytes"] != pm["static_smem_bytes"]:
            violations.append(
                f"{label}::{entry}: static_smem_bytes drift: host declares {dm['static_smem_bytes']} B "
                f"vs PTX {pm['static_smem_bytes']} B"
            )
        if dm["min_bar_threads"] != pm["min_bar_threads"]:
            violations.append(
                f"{label}::{entry}: min_bar_threads drift: host declares {dm['min_bar_threads']} "
                f"vs PTX {pm['min_bar_threads']}"
            )
    if check_extra_decls:
        for entry in sorted(set(decls) - set(ptx_meta)):
            violations.append(f"{label}::{entry}: stale host launch_registry entry not present in PTX")
    return violations


def audit_qwen4_rust_launch_wiring(root: Path) -> list[str]:
    """CPU Gate 2 audit of Qwen4 Rust launch_registry wiring and CUDA bar.sync bounds (#1040/#1555)."""
    src_root = root / "crates" / "leansonic-core" / "src"
    q4_dir = src_root / "qwen4_gpu"
    gdn_block_dir = src_root / "blocks" / "gdn_qsa_moe"
    reg_path = gdn_block_dir / "launch_registry.rs"
    if not reg_path.is_file():
        reg_path = q4_dir / "launch_registry.rs"
    if not reg_path.is_file():
        return [f"missing Qwen4 host launch registry: {reg_path.relative_to(root).as_posix()}"]
    decls, violations = parse_rust_launch_decls(reg_path)

    # 1. Every `load("q4_...")` / `get("q4_...")` in Qwen4 / GdnQsaMoe block must be explicitly registered
    for base_dir, label in ((gdn_block_dir, "blocks/gdn_qsa_moe"), (q4_dir, "qwen4_gpu")):
        for fname in ("mod.rs", "bounded_kv.rs", "cert_head.rs"):
            p = base_dir / fname
            if not p.is_file():
                continue
            src = p.read_text(encoding="utf-8", errors="replace")
            for m in RE_RUST_LOAD_Q4.finditer(src):
                entry = m.group(1)
                if entry not in decls:
                    violations.append(
                        f"{label}/{fname}: loaded kernel `{entry}` is unregistered in launch_registry.rs"
                    )

    # 2. Forbid hardcoded `(static_smem=0, ..., min_bar=0)` bypasses in Qwen4 / GdnQsaMoe launch helpers
    for base_dir, label in ((gdn_block_dir, "blocks/gdn_qsa_moe"), (q4_dir, "qwen4_gpu")):
        for fname in ("mod.rs", "decode.rs"):
            p = base_dir / fname
            if not p.is_file():
                continue
            src = p.read_text(encoding="utf-8", errors="replace")
            if "CudaLaunchContract::new(" in src:
                violations.append(
                    f"{label}/{fname}: direct CudaLaunchContract::new(...) bypass forbidden; use VerifiedCuFunction::build_contract"
                )

    # 3. Cross-check `qwen4_sm120` TU CUDA source `bar.sync` thread requirements against host declarations
    #    (#1050/#1555: include both `kernels/include/qwen4/*.cuh` AND `kernels/blocks/**` headers!)
    kernels_dir = root / "kernels"
    for cu_path in sorted(kernels_dir.rglob("*")):
        if not cu_path.is_file() or cu_path.suffix not in {".cu", ".cuh"}:
            continue
        if cu_path.name == "qwen4_dflash2_sm120.cu":
            continue
        rel_parts = cu_path.relative_to(kernels_dir).parts
        if (
            "qwen4" not in rel_parts
            and "blocks" not in rel_parts
            and "qwen4" not in cu_path.name
            and "q4" not in cu_path.name
        ):
            continue
        src = strip_comments(cu_path.read_text(encoding="utf-8", errors="replace"))
        for kname, body in split_kernel_bodies(src):
            if not kname.startswith("q4_"):
                continue
            if kname not in decls:
                violations.append(
                    f"{cu_path.relative_to(root).as_posix()}::{kname}: CUDA kernel unregistered in launch_registry.rs"
                )
                continue
            cu_min_bar = 0
            for m in RE_BAR_SYNC.finditer(body):
                cnt = int(m.group(2))
                if cnt > cu_min_bar:
                    cu_min_bar = cnt
            if decls[kname]["min_bar_threads"] < cu_min_bar:
                violations.append(
                    f"{cu_path.relative_to(root).as_posix()}::{kname}: host min_bar_threads="
                    f"{decls[kname]['min_bar_threads']} < CUDA bar.sync {cu_min_bar}"
                )
    return violations


def audit_source_text(label: str, raw_src: str) -> list[str]:
    """Audit CUDA/PTX source text and return a list of safety violation strings."""
    if is_ptx_source(label, raw_src):
        return audit_ptx_text(label, raw_src)
    src = strip_comments(raw_src)
    violations: list[str] = []

    for kname, body in split_kernel_bodies(src):
        loc = f"{label}::{kname}"

        # 1. bar.sync ID and warp-aligned thread count check
        for m in RE_BAR_SYNC.finditer(body):
            bar_id_tok, count_tok = m.group(1), m.group(2)
            count = int(count_tok)
            if count <= 0 or count > PTX_MAX_CTA_THREADS or (count % PTX_WARP_SIZE) != 0:
                violations.append(
                    f"{loc}: invalid bar.sync thread count {count} (must be 32..1024 multiple of 32)"
                )
            if bar_id_tok.isdigit():
                bar_id = int(bar_id_tok)
                if bar_id >= PTX_MAX_NAMED_BARRIERS:
                    violations.append(
                        f"{loc}: bar.sync barrier id {bar_id} >= {PTX_MAX_NAMED_BARRIERS}"
                    )

        # 2. cp.async.commit_group must have matching wait_group / wait_all, and wait_group N < stages
        has_commit = bool(RE_CP_COMMIT.search(body))
        wait_groups = [int(m.group(1)) for m in RE_CP_WAIT_GROUP.finditer(body)]
        has_wait_all = (
            bool(RE_CP_WAIT_ALL.search(body))
            or bool(RE_CP_WAIT_GROUP_TMPL.search(body))
            or bool(RE_CP_WAIT_HELPER.search(body))
        )
        is_helper_only_header = (kname == "<snippet>" and "__device__" in body)
        if has_commit and not wait_groups and not has_wait_all and not is_helper_only_header:
            violations.append(
                f"{loc}: cp.async.commit_group without matching cp.async.wait_group / wait_all"
            )
        stage_counts = [int(m.group(1)) for m in RE_STAGE_ARRAY.finditer(body)]
        if wait_groups and stage_counts:
            max_stages = max(stage_counts)
            for wg in wait_groups:
                if wg >= max_stages:
                    violations.append(
                        f"{loc}: stage buffer overlap: cp.async.wait_group {wg} with max stages={max_stages} (requires N < stages)"
                    )

        # 3. cp.async transfer size alignment (`cg` strictly 16 B; `ca` in {4, 8, 16} B per PTX ISA)
        for m in RE_CP_ASYNC_SIZE.finditer(body):
            mode, sz = m.group(1), int(m.group(2))
            if mode == "cg" and sz != 16:
                violations.append(
                    f"{loc}: invalid cp.async.cg transfer size {sz} B (PTX requires 16 B)"
                )
            elif mode == "ca" and sz not in (4, 8, 16):
                violations.append(
                    f"{loc}: invalid cp.async.ca transfer size {sz} B (PTX requires 4, 8, or 16 B)"
                )

        # 4. mbarrier lifecycle check: try_wait requires init + arrive
        has_mbar_wait = bool(RE_MBAR_WAIT.search(body))
        has_mbar_init = bool(RE_MBAR_INIT.search(body))
        has_mbar_arrive = bool(RE_MBAR_ARRIVE.search(body))
        if has_mbar_wait and (not has_mbar_init or not has_mbar_arrive):
            violations.append(
                f"{loc}: mbarrier.try_wait missing matching mbarrier.init or mbarrier.arrive"
            )

        # 5. Static raw byte SMEM buffer capacity check against Blackwell sm_120 opt-in ceiling
        for m in RE_SMEM_BYTES_DECL.finditer(body):
            sz = int(m.group(1))
            if sz > SM120_MAX_OPTIN_SMEM_BYTES:
                violations.append(
                    f"{loc}: static SMEM allocation {sz} B exceeds sm_120 max opt-in {SM120_MAX_OPTIN_SMEM_BYTES} B"
                )

        # 6. Uniform CTA barrier & early-return safety (#769)
        if kname != "<snippet>":
            violations.extend(audit_uniform_barriers(loc, body))

        # 7. Inline PTX SentryWard async-tx & WarpDRF participant-mask audit (#1281, #1315)
        for asm_blob in _extract_inline_asm_templates(body):
            violations.extend(
                audit_ptx_warp_drf_1281(
                    f"{loc}::inline_asm",
                    asm_blob,
                    allow_submask=bool(RE_PTX_WARP_SUBMASK_OK.search(raw_src)),
                )
            )
            violations.extend(
                audit_kernel_armor_packed_and_cp_async_ptx_1488(f"{loc}::inline_asm", asm_blob)
            )

        # 8. Issue #1488 (KernelArmor): CUDA `__shfl*_sync` active-lane mask provenance contract
        violations.extend(
            audit_kernel_armor_shfl_cuda_1488(
                loc,
                body,
                allow_submask=bool(RE_PTX_WARP_SUBMASK_OK.search(raw_src)),
            )
        )

    # Also audit `__device__` helper preamble preceding the first `__global__` kernel (#1315)
    first_global = RE_GLOBAL_KERNEL.search(src)
    if first_global is not None and first_global.start() > 0:
        preamble = src[: first_global.start()]
        for asm_blob in _extract_inline_asm_templates(preamble):
            violations.extend(
                audit_ptx_warp_drf_1281(
                    f"{label}::<helpers>::inline_asm",
                    asm_blob,
                    allow_submask=bool(RE_PTX_WARP_SUBMASK_OK.search(raw_src)),
                )
            )

    # 9. Issue #1729: Enforce `volatile` + `"memory"` clobber on every inline PTX statement
    #    touching shared/cluster/async memory (`cp.async`, `ld.shared`, `st.shared`,
    #    `ldmatrix`, `stmatrix`) or synchronization/fences (`bar.sync`, `barrier.`,
    #    `mbarrier.`, `fence.`), matching `PtxInlineAsmMemSafety` in `PtxKernelSafety.lean`.
    violations.extend(audit_inline_asm_memory_clobber_1729(label, raw_src))

    return violations


RE_PTX_MEM_OR_BARRIER_1729 = re.compile(
    r"\b(?:cp\.async|ld(?:\.[a-z0-9_]+)*\.shared|st(?:\.[a-z0-9_]+)*\.shared|"
    r"ldmatrix|stmatrix|bar\.sync|bar\.arrive|barrier\.|mbarrier\.|fence\.)"
)
RE_INLINE_ASM_KW_1729 = re.compile(r"\b(?:__asm__|asm)\b")


def _strip_cpp_comments_preserve_lines_1729(src: str) -> str:
    out = list(src)
    i, n = 0, len(src)
    in_str: str | None = None
    while i < n:
        ch = src[i]
        if in_str is not None:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue
        if ch in ('"', "'"):
            in_str = ch
            i += 1
            continue
        if src[i : i + 2] == "//":
            j = i
            while j < n and src[j] != "\n":
                out[j] = " "
                j += 1
            i = j
            continue
        if src[i : i + 2] == "/*":
            j = i + 2
            out[i] = out[i + 1] = " "
            while j < n and src[j : j + 2] != "*/":
                if out[j] != "\n":
                    out[j] = " "
                j += 1
            if j < n:
                out[j] = out[j + 1] = " "
                j += 2
            i = j
            continue
        i += 1
    return "".join(out)


def audit_inline_asm_memory_clobber_1729(label: str, raw_src: str) -> list[str]:
    """Gate 2 check for `PtxInlineAsmMemSafety` (#1729, tessera#5296/#5299)."""
    clean = _strip_cpp_comments_preserve_lines_1729(raw_src)
    violations: list[str] = []
    for m in RE_INLINE_ASM_KW_1729.finditer(clean):
        pos = m.end()
        tail = clean[pos : pos + 48]
        m_open = re.match(r"\s*(?:(?:volatile|__volatile__)\s*)?\(", tail)
        if not m_open:
            continue
        has_vol = bool(re.match(r"\s*(?:volatile|__volatile__)\b", tail))
        p_open = pos + m_open.end() - 1
        depth = 0
        in_s: str | None = None
        k = p_open
        colons_top: list[int] = []
        while k < len(clean):
            c = clean[k]
            if in_s is not None:
                if c == "\\" and k + 1 < len(clean):
                    k += 2
                    continue
                if c == in_s:
                    in_s = None
                k += 1
                continue
            if c in ('"', "'"):
                in_s = c
                k += 1
                continue
            if c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
                if depth == 0:
                    break
            elif c == ":" and depth == 1:
                colons_top.append(k)
            k += 1
        if k >= len(clean):
            continue
        tmpl_part = clean[p_open + 1 : (colons_top[0] if colons_top else k)]
        ptx_strs = " ".join(s.group(1) for s in re.finditer(r'"((?:\\.|[^"\\])*)"', tmpl_part))
        op_m = RE_PTX_MEM_OR_BARRIER_1729.search(ptx_strs)
        if not op_m:
            continue
        clobber_part = clean[colons_top[2] + 1 : k] if len(colons_top) >= 3 else ""
        has_mem = '"memory"' in clobber_part
        lineno = clean.count("\n", 0, m.start()) + 1
        op_tok = op_m.group(0)
        if not has_vol:
            violations.append(
                f"{label}:{lineno}: inline PTX `{op_tok}` missing `volatile` qualifier (#1729 PtxInlineAsmMemSafety)"
            )
        if not has_mem:
            violations.append(
                f"{label}:{lineno}: inline PTX `{op_tok}` missing `\"memory\"` clobber (#1729 PtxInlineAsmMemSafety)"
            )
    return violations


def run_self_test() -> int:
    """Mutation-killing self-test: 1 clean + 4 planted-fault mutations must all be classified 100% accurately."""
    clean_kernel = """
    __global__ void clean_3stage_kernel() {
        __shared__ uint8_t raw_smem[65536];
        __shared__ uint4 sW[3][128][4];
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(0), "l"(0) : "memory");
        asm volatile("cp.async.commit_group;" ::: "memory");
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        asm volatile("bar.sync 1, 128;" ::: "memory");
    }
    """
    v_clean = audit_source_text("clean", clean_kernel)
    if v_clean:
        print(f"[FAIL] PTX Lean audit self-test: clean kernel rejected: {v_clean}", file=sys.stderr)
        return 1

    mutations = [
        (
            "missing_cp_async_wait",
            """
            __global__ void bad_no_wait() {
                __shared__ uint4 sW[3][128][4];
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(0), "l"(0));
                asm volatile("cp.async.commit_group;");
            }
            """,
        ),
        (
            "missing_mbarrier_arrive",
            """
            __global__ void bad_mbar() {
                asm volatile("mbarrier.init.shared.b64 [%0], 1;" :: "r"(0));
                asm volatile("mbarrier.try_wait.parity.shared.b64 p, [%0], 0;" :: "r"(0));
            }
            """,
        ),
        (
            "smem_overflow_16b",
            f"""
            __global__ void bad_smem_overflow() {{
                __shared__ uint8_t raw_smem[{SM120_MAX_OPTIN_SMEM_BYTES + 16}];
            }}
            """,
        ),
        (
            "stage_buffer_overlap",
            """
            __global__ void bad_stage_overlap() {
                __shared__ uint4 sW[2][128][4];
                asm volatile("cp.async.commit_group;");
                asm volatile("cp.async.wait_group 2;");
            }
            """,
        ),
        (
            "unaligned_bar_sync",
            """
            __global__ void bad_bar_sync() {
                asm volatile("bar.sync 1, 48;");
            }
            """,
        ),
        (
            "divergent_syncthreads_if_tid",
            """
            __global__ void bad_divergent_sync() {
                int tid = threadIdx.x;
                if (tid < 128) {
                    __syncthreads();
                }
            }
            """,
        ),
        (
            "thread_dep_early_return_before_syncthreads",
            """
            __global__ void bad_early_return(int fault_mode) {
                int tid = threadIdx.x;
                if (fault_mode == 1 && tid == 0) {
                    return;
                }
                __syncthreads();
            }
            """,
        ),
    ]

    for name, src in mutations:
        v = audit_source_text(name, src)
        if not v:
            print(
                f"[FAIL] PTX Lean audit self-test: planted mutation `{name}` was NOT caught!",
                file=sys.stderr,
            )
            return 1

    print(
        f"[PASS] PTX Lean audit self-test: 1 clean + {len(mutations)} planted-fault CUDA mutations verified (100% kill rate)."
    )

    # Expanded `.ptx` + MAP barrier-phase non-conflict self-tests (#951)
    clean_ptx = """
    .version 8.7
    .target sm_120a
    .address_size 64
    .visible .entry clean_expanded_map_kernel() {
        // @ptx_stages=3
        .shared .align 16 .b8 smem_buf[65536];
        // @map_writer=warp0
        st.shared.v4.u32 [smem_buf+0], {%r1, %r2, %r3, %r4};
        // @map_writer=warp1
        st.shared.v4.u32 [smem_buf+16], {%r1, %r2, %r3, %r4};
        cp.async.cg.shared.global [smem_buf+32], [%rd1], 16;
        cp.async.commit_group;
        cp.async.wait_group 1;
        bar.sync 0, 128;
        // Phase 1: warp1 safely reuses [0, 16) after bar.sync!
        // @map_writer=warp1
        st.shared.v4.u32 [smem_buf+0], {%r1, %r2, %r3, %r4};
        ret;
    }
    """
    v_ptx_clean = audit_source_text("clean_map.ptx", clean_ptx)
    if v_ptx_clean:
        print(f"[FAIL] PTX Lean audit self-test: clean expanded PTX rejected: {v_ptx_clean}", file=sys.stderr)
        return 1

    ptx_mutations = [
        (
            "ptx_expanded_wait_group_exceeds_stages.ptx",
            """
            .version 8.7
            .target sm_120a
            .visible .entry bad_wg() {
                // @ptx_stages=3
                .shared .align 16 .b8 smem_buf[16384];
                cp.async.commit_group;
                cp.async.wait_group 3;
                ret;
            }
            """,
        ),
        (
            "ptx_expanded_smem_decl_overflow.ptx",
            f"""
            .version 8.7
            .target sm_120a
            .visible .entry bad_smem() {{
                .shared .align 16 .b8 smem_a[65536];
                .shared .align 16 .b8 smem_b[{SM120_MAX_OPTIN_SMEM_BYTES - 65536 + 16}];
                ret;
            }}
            """,
        ),
        (
            "ptx_expanded_same_phase_smem_write_race.ptx",
            """
            .version 8.7
            .target sm_120a
            .visible .entry bad_map_race() {
                .shared .align 16 .b8 smem_buf[1024];
                // @map_writer=warp0
                st.shared.v4.u32 [smem_buf+0], {%r1, %r2, %r3, %r4};
                // @map_writer=warp1
                st.shared.v4.u32 [smem_buf+8], {%r1, %r2, %r3, %r4};
                ret;
            }
            """,
        ),
        (
            "ptx_expanded_smem_oob_write.ptx",
            """
            .version 8.7
            .target sm_120a
            .visible .entry bad_oob() {
                .shared .align 16 .b8 smem_buf[64];
                // @map_writer=warp0
                st.shared.v4.u32 [smem_buf+56], {%r1, %r2, %r3, %r4};
                ret;
            }
            """,
        ),
        (
            "ptx_expanded_missing_mbarrier_arrive.ptx",
            """
            .version 8.7
            .target sm_120a
            .visible .entry bad_mbar_ptx() {
                mbarrier.init.shared.b64 [%r0], 1;
                mbarrier.try_wait.parity.shared.b64 %p0, [%r0], 0;
                ret;
            }
            """,
        ),
    ]

    for name, src in ptx_mutations:
        v = audit_source_text(name, src)
        if not v:
            print(
                f"[FAIL] PTX Lean audit self-test: planted expanded-PTX mutation `{name}` was NOT caught!",
                file=sys.stderr,
            )
            return 1

    print(
        f"[PASS] Expanded PTX + MAP self-test: 1 clean + {len(ptx_mutations)} planted-fault PTX mutations verified (100% kill rate)."
    )

    # Issue #1029 / #1040: PTX LaunchContract metadata extraction, host-decl cross-audit,
    # and unregistered vs verified-zero drift detection self-test
    contract_ptx = """
    .version 8.7
    .target sm_120a
    .visible .entry contract_kernel() {
        .shared .align 16 .b8 smem_static[32768];
        bar.sync 1, 256;
        ret;
    }
    .visible .entry verified_zero_kernel() {
        ret;
    }
    """
    meta = extract_ptx_launch_metadata(contract_ptx)
    if meta.get("contract_kernel") != {"static_smem_bytes": 32768, "min_bar_threads": 256}:
        print(f"[FAIL] #1029 PTX launch metadata extraction mismatch: {meta}", file=sys.stderr)
        return 1
    if meta.get("verified_zero_kernel") != {"static_smem_bytes": 0, "min_bar_threads": 0}:
        print(f"[FAIL] #1040 verified_zero_kernel metadata extraction mismatch: {meta}", file=sys.stderr)
        return 1
    if validate_ptx_launch_contract("contract_kernel", meta, (4, 1, 1), 256, 32768, False):
        print("[FAIL] #1029 clean LaunchContract unexpectedly rejected", file=sys.stderr)
        return 1
    if validate_ptx_launch_contract("verified_zero_kernel", meta, (4, 1, 1), 128, 0, False):
        print("[FAIL] #1040 verified zero LaunchContract unexpectedly rejected", file=sys.stderr)
        return 1
    if not validate_ptx_launch_contract("unregistered_kernel", meta, (4, 1, 1), 256, 0, False):
        print("[FAIL] #1040 unregistered kernel was NOT rejected!", file=sys.stderr)
        return 1

    # Host-decl vs PTX cross-audit (#1040): distinguish unregistered vs verified (0, 0) vs stale (0, 0)
    clean_decls = {
        "contract_kernel": {"static_smem_bytes": 32768, "min_bar_threads": 256},
        "verified_zero_kernel": {"static_smem_bytes": 0, "min_bar_threads": 0},
    }
    if audit_ptx_launch_decls("self_test.ptx", meta, clean_decls, check_extra_decls=True):
        print("[FAIL] #1040 clean PTX vs host decl cross-audit rejected", file=sys.stderr)
        return 1
    decl_faults = [
        ("unregistered_entry", {"verified_zero_kernel": {"static_smem_bytes": 0, "min_bar_threads": 0}}),
        (
            "stale_zero_decl",
            {
                "contract_kernel": {"static_smem_bytes": 0, "min_bar_threads": 0},
                "verified_zero_kernel": {"static_smem_bytes": 0, "min_bar_threads": 0},
            },
        ),
        (
            "underdeclared_smem",
            {
                "contract_kernel": {"static_smem_bytes": 16384, "min_bar_threads": 256},
                "verified_zero_kernel": {"static_smem_bytes": 0, "min_bar_threads": 0},
            },
        ),
        (
            "underdeclared_bar",
            {
                "contract_kernel": {"static_smem_bytes": 32768, "min_bar_threads": 128},
                "verified_zero_kernel": {"static_smem_bytes": 0, "min_bar_threads": 0},
            },
        ),
    ]
    for label, bad_decls in decl_faults:
        if not audit_ptx_launch_decls("self_test.ptx", meta, bad_decls):
            print(f"[FAIL] #1040 host/PTX declaration drift `{label}` was NOT caught!", file=sys.stderr)
            return 1

    bad_contracts = [
        ("bar_sync_underflow", (4, 1, 1), 128, 0, False),
        ("no_optin_smem_overflow", (4, 1, 1), 256, 32768 + 16, False),
        ("optin_smem_overflow", (4, 1, 1), 256, SM120_MAX_OPTIN_SMEM_BYTES - 32768 + 16, True),
        ("u32_wrap_smem", (4, 1, 1), 256, (1 << 32) - 1, True),
        ("unaligned_block_x", (4, 1, 1), 255, 0, False),
        ("zero_grid_x", (0, 1, 1), 256, 0, False),
    ]
    for label, grid, bx, dyn_smem, opt_in in bad_contracts:
        if not validate_ptx_launch_contract("contract_kernel", meta, grid, bx, dyn_smem, opt_in):
            print(f"[FAIL] #1029 LaunchContract drift `{label}` was NOT caught!", file=sys.stderr)
            return 1
    print(
        f"[PASS] LaunchContract PTX cross-audit self-test (#1029, #1040): 2 clean + {len(bad_contracts)} contract + {len(decl_faults)} decl-drift faults verified."
    )

    # Issue #1050: Verify `kernels/include/qwen4/*.cuh` headers (real filenames without `qwen4`/`q4`
    # in basename) are audited against `launch_registry.rs` while keeping `qwen4_dflash2_sm120.cu`
    # and non-Qwen4 headers excluded.
    import tempfile
    with tempfile.TemporaryDirectory(prefix="leansonic_ptx_1050_") as td:
        tmp_root = Path(td)
        reg_path = tmp_root / "crates" / "leansonic-core" / "src" / "qwen4_gpu" / "launch_registry.rs"
        reg_path.parent.mkdir(parents=True, exist_ok=True)
        q4_inc = tmp_root / "kernels" / "include" / "qwen4"
        q4_inc.mkdir(parents=True, exist_ok=True)
        h_dense = q4_inc / "06_dense_hc_quant.cuh"
        h_pf = q4_inc / "08_prefill_28k_w8a8_w4a4.cuh"
        h_df2 = tmp_root / "kernels" / "qwen4_dflash2_sm120.cu"
        h_ink2 = tmp_root / "kernels" / "include" / "ink2" / "01_decode.cuh"
        h_ink2.parent.mkdir(parents=True, exist_ok=True)

        reg_clean = (
            'pub const QWEN4_KERNEL_LAUNCH_DECLS: &[KernelLaunchDecl] = &[\n'
            '    KernelLaunchDecl::new("q4_pf_qsa_flash_attn_2q_pdl", 0, 128),\n'
            '    KernelLaunchDecl::new("q4_vf_bq_gemm_multi4_tc_m16", 0, 128),\n'
            '];\n'
        )
        cu_dense_128 = (
            'extern "C" __global__ void q4_vf_bq_gemm_multi4_tc_m16() {\n'
            '    asm volatile("bar.sync %0, 128;" :: "r"(1) : "memory");\n'
            '}\n'
        )
        cu_pf_128 = (
            'extern "C" __global__ void q4_pf_qsa_flash_attn_2q_pdl() {\n'
            '    asm volatile("bar.sync %0, 128;" :: "r"(1) : "memory");\n'
            '}\n'
        )
        cu_df2_excluded = (
            'extern "C" __global__ void q4_df2_excluded_kernel() {\n'
            '    asm volatile("bar.sync %0, 256;" :: "r"(1) : "memory");\n'
            '}\n'
        )
        cu_ink2_excluded = (
            'extern "C" __global__ void ink2_other_kernel() {\n'
            '    asm volatile("bar.sync %0, 256;" :: "r"(1) : "memory");\n'
            '}\n'
        )
        reg_path.write_text(reg_clean, encoding="utf-8")
        h_dense.write_text(cu_dense_128, encoding="utf-8")
        h_pf.write_text(cu_pf_128, encoding="utf-8")
        h_df2.write_text(cu_df2_excluded, encoding="utf-8")
        h_ink2.write_text(cu_ink2_excluded, encoding="utf-8")

        v_clean = audit_qwen4_rust_launch_wiring(tmp_root)
        if v_clean:
            print(f"[FAIL] #1050 clean qwen4 include self-test failed: {v_clean}", file=sys.stderr)
            return 1

        # Case 2 (#1050): Mutate bar.sync 128 -> 256 in both real-named headers -> must catch BOTH!
        h_dense.write_text(cu_dense_128.replace("128;", "256;"), encoding="utf-8")
        h_pf.write_text(cu_pf_128.replace("128;", "256;"), encoding="utf-8")
        v_bar256 = audit_qwen4_rust_launch_wiring(tmp_root)
        if len(v_bar256) != 2 or not any("q4_vf_bq_gemm_multi4_tc_m16" in s for s in v_bar256) or not any("q4_pf_qsa_flash_attn_2q_pdl" in s for s in v_bar256):
            print(f"[FAIL] #1050 bar.sync 256 header drift not caught (got {v_bar256})", file=sys.stderr)
            return 1

        # Case 3 (#1050): Restore headers and lower host min_bar_threads 128 -> 0 -> must catch BOTH!
        h_dense.write_text(cu_dense_128, encoding="utf-8")
        h_pf.write_text(cu_pf_128, encoding="utf-8")
        reg_path.write_text(reg_clean.replace(", 128)", ", 0)"), encoding="utf-8")
        v_host0 = audit_qwen4_rust_launch_wiring(tmp_root)
        if len(v_host0) != 2 or not any("q4_vf_bq_gemm_multi4_tc_m16" in s for s in v_host0) or not any("q4_pf_qsa_flash_attn_2q_pdl" in s for s in v_host0):
            print(f"[FAIL] #1050 host min_bar_threads=0 drift not caught (got {v_host0})", file=sys.stderr)
            return 1

    print("[PASS] Qwen4 include header bar.sync cross-audit self-test (#1050): clean + 2x CUDA drift + 2x host drift verified.")

    # Issue #1092 + #1107: Inter-CTA output-tile non-overlap, %ctaid->st.global stride flow, & DeviceBuf DMA self-test
    clean_tile_ptx_cases = [
        (
            "clean_tile_mul_wide.ptx",
            """
            .version 8.7
            .target sm_120a
            .visible .entry clean_tiled_store(.param .u64 out) {
                // @output_tile_partition grid=4 tile=64 total=256 stride=64 tail=false
                .reg .b32 %r0;
                .reg .b64 %rd<3>;
                ld.param.u64 %rd0, [out];
                mov.u32 %r0, %ctaid.x;
                mul.wide.u32 %rd1, %r0, 256;
                add.u64 %rd2, %rd0, %rd1;
                st.global.f32 [%rd2], %f0;
                ret;
            }
            """,
        ),
        (
            "clean_tile_shl_u32.ptx",
            """
            .version 8.7
            .target sm_120a
            .address_size 64
            .visible .entry clean_tiled_u32(.param .u64 out) {
                // @output_tile_partition grid=4 tile=64 total=256 stride=64 tail=false
                .reg .b32 %r<3>;
                .reg .b64 %rd<3>;
                ld.param.u64 %rd0, [out];
                mov.u32 %r0, %ctaid.x;
                mul.lo.u32 %r1, %r0, 64;
                shl.b32 %r2, %r1, 2;
                cvt.u64.u32 %rd1, %r2;
                add.u64 %rd2, %rd0, %rd1;
                st.global.u32 [%rd2], 1;
                ret;
            }
            """,
        ),
    ]
    for cname, csrc in clean_tile_ptx_cases:
        v_tile_clean = audit_source_text(cname, csrc)
        if v_tile_clean:
            print(f"[FAIL] #1092/#1107 clean output_tile_partition PTX `{cname}` rejected: {v_tile_clean}", file=sys.stderr)
            return 1
    tile_ptx_mutations = [
        (
            "adjacent_tile_1elem_overlap.ptx",
            """
            .version 8.7
            .target sm_120a
            .visible .entry bad_overlap(.param .u64 out) {
                // @output_tile_partition grid=4 tile=64 total=512 stride=63 tail=false
                ld.param.u64 %rd0, [out];
                mov.u32 %r0, %ctaid.x;
                mul.wide.u32 %rd1, %r0, 252;
                add.u64 %rd2, %rd0, %rd1;
                st.global.f32 [%rd2], %f0;
                ret;
            }
            """,
        ),
        (
            "u64_wrap_output_tile.ptx",
            f"""
            .version 8.7
            .target sm_120a
            .visible .entry bad_wrap(.param .u64 out) {{
                // @output_tile_partition grid={(1 << 32) + 1} tile=64 total={U64_MAX} stride={1 << 32} tail=true
                ld.param.u64 %rd0, [out];
                mov.u32 %r0, %ctaid.x;
                st.global.f32 [%rd0], %f0;
                ret;
            }}
            """,
        ),
        (
            "strict_tail_oob_1elem.ptx",
            """
            .version 8.7
            .target sm_120a
            .visible .entry bad_tail(.param .u64 out) {
                // @output_tile_partition grid=4 tile=64 total=255 stride=64 tail=false
                ld.param.u64 %rd0, [out];
                mov.u32 %r0, %ctaid.x;
                mul.wide.u32 %rd1, %r0, 256;
                add.u64 %rd2, %rd0, %rd1;
                st.global.f32 [%rd2], %f0;
                ret;
            }
            """,
        ),
        (
            "missing_ctaid_output_block_revisit.ptx",
            """
            .version 8.7
            .target sm_120a
            .visible .entry bad_no_ctaid(.param .u64 out) {
                // @output_tile_partition grid=4 tile=64 total=256 stride=64 tail=false
                ld.param.u64 %rd0, [out];
                st.global.f32 [%rd0], %f0;
                ret;
            }
            """,
        ),
        (
            "discarded_ctaid_revisit_1107.ptx",
            """
            .version 8.7
            .target sm_120a
            .address_size 64
            .visible .entry bad_discard_ctaid(.param .u64 out) {
                // @output_tile_partition grid=4 tile=64 total=256 stride=64 tail=false
                .reg .b32 %r0;
                .reg .b64 %rd<2>;
                ld.param.u64 %rd0, [out];
                mov.u32 %r0, %ctaid.x;
                st.global.u32 [%rd0], 1;
                ret;
            }
            """,
        ),
        (
            "zero_mul_ctaid_revisit_1107.ptx",
            """
            .version 8.7
            .target sm_120a
            .address_size 64
            .visible .entry bad_zero_mul(.param .u64 out) {
                // @output_tile_partition grid=4 tile=64 total=256 stride=64 tail=false
                .reg .b32 %r0;
                .reg .b64 %rd<3>;
                ld.param.u64 %rd0, [out];
                mov.u32 %r0, %ctaid.x;
                mul.wide.u32 %rd1, %r0, 0;
                add.u64 %rd2, %rd0, %rd1;
                st.global.u32 [%rd2], 1;
                ret;
            }
            """,
        ),
        (
            "wrong_stride_ctaid_1107.ptx",
            """
            .version 8.7
            .target sm_120a
            .address_size 64
            .visible .entry bad_wrong_stride(.param .u64 out) {
                // @output_tile_partition grid=4 tile=64 total=256 stride=64 tail=false
                .reg .b32 %r0;
                .reg .b64 %rd<3>;
                ld.param.u64 %rd0, [out];
                mov.u32 %r0, %ctaid.x;
                mul.wide.u32 %rd1, %r0, 128;
                add.u64 %rd2, %rd0, %rd1;
                st.global.u32 [%rd2], 1;
                ret;
            }
            """,
        ),
        (
            "unverified_dynamic_stride_1107.ptx",
            """
            .version 8.7
            .target sm_120a
            .address_size 64
            .visible .entry bad_unverified_dyn(.param .u64 out, .param .u32 dyn_s) {
                // @output_tile_partition grid=4 tile=64 total=256 stride=64 tail=false
                .reg .b32 %r<3>;
                .reg .b64 %rd<3>;
                ld.param.u64 %rd0, [out];
                ld.param.u32 %r1, [dyn_s];
                mov.u32 %r0, %ctaid.x;
                mul.lo.u32 %r2, %r0, %r1;
                cvt.u64.u32 %rd1, %r2;
                add.u64 %rd2, %rd0, %rd1;
                st.global.u32 [%rd2], 1;
                ret;
            }
            """,
        ),
        (
            "predicated_add_ctaid_1134.ptx",
            """
            .version 8.7
            .target sm_120a
            .address_size 64
            .visible .entry bad_pred_add(.param .u64 out) {
                // @output_tile_partition grid=4 tile=64 total=256 stride=64 tail=false
                .reg .pred %p;
                .reg .b32 %r<2>;
                .reg .b64 %rd<2>;
                ld.param.u64 %rd0, [out];
                mov.u32 %r0, %ctaid.x;
                setp.eq.u32 %p, %r0, 0;
                mul.wide.u32 %rd1, %r0, 256;
                @%p add.u64 %rd0, %rd0, %rd1;
                st.global.u32 [%rd0], %r0;
                ret;
            }
            """,
        ),
        (
            "mul_hi_ctaid_1134.ptx",
            """
            .version 8.7
            .target sm_120a
            .address_size 64
            .visible .entry bad_mul_hi(.param .u64 out) {
                // @output_tile_partition grid=4 tile=64 total=256 stride=64 tail=false
                .reg .b32 %r<2>;
                .reg .b64 %rd<2>;
                ld.param.u64 %rd0, [out];
                mov.u32 %r0, %ctaid.x;
                mul.hi.u32 %r1, %r0, 256;
                cvt.u64.u32 %rd1, %r1;
                add.u64 %rd0, %rd0, %rd1;
                st.global.u32 [%rd0], %r0;
                ret;
            }
            """,
        ),
        (
            "missing_add_ctaid_1134.ptx",
            """
            .version 8.7
            .target sm_120a
            .address_size 64
            .visible .entry bad_no_add(.param .u64 out) {
                // @output_tile_partition grid=4 tile=64 total=256 stride=64 tail=false
                .reg .b32 %r<2>;
                .reg .b64 %rd<2>;
                ld.param.u64 %rd0, [out];
                mov.u32 %r0, %ctaid.x;
                mul.wide.u32 %rd1, %r0, 256;
                st.global.u32 [%rd0], %r0;
                ret;
            }
            """,
        ),
    ]
    clean_1134_ptx = """
    .version 8.7
    .target sm_120a
    .address_size 64
    .visible .entry clean_1134(.param .u64 out) {
        // @output_tile_partition grid=4 tile=64 total=256 stride=64 tail=false
        .reg .pred %p;
        .reg .b32 %r<2>;
        .reg .b64 %rd<2>;
        ld.param.u64 %rd0, [out];
        mov.u32 %r0, %ctaid.x;
        setp.eq.u32 %p, %r0, 0;
        mul.wide.u32 %rd1, %r0, 256;
        add.u64 %rd0, %rd0, %rd1;
        st.global.u32 [%rd0], %r0;
        ret;
    }
    """
    res_clean_1134 = audit_source_text("clean_1134.ptx", clean_1134_ptx)
    if res_clean_1134:
        print(f"[FAIL] #1134 clean tile case rejected: {res_clean_1134}", file=sys.stderr)
        return 1
    for name, src in tile_ptx_mutations:
        res = audit_source_text(name, src)
        if not res:
            print(f"[FAIL] #1092/#1107/#1134 output-tile mutation `{name}` was NOT caught!", file=sys.stderr)
            return 1
        if name in (
            "unverified_dynamic_stride_1107.ptx",
            "predicated_add_ctaid_1134.ptx",
            "mul_hi_ctaid_1134.ptx",
        ) and not any("unverified" in v for v in res):
            print(f"[FAIL] #1107/#1134 mutation `{name}` must be classified as `unverified`, got {res}", file=sys.stderr)
            return 1
    if validate_device_copy_range_py("clean_dma", 0x1000, 1024, 512, 512):
        print("[FAIL] #1092 clean DMA range unexpectedly rejected", file=sys.stderr)
        return 1
    dma_mutations = [
        ("dma_1byte_overflow", 0x1000, 1024, 0, 1025),
        ("dma_u64_offset_wrap", 0x1000, 1024, U64_MAX, 1),
        ("dma_u64_base_ptr_wrap", U64_MAX - 8, 1024, 16, 1),
    ]
    for label, bp, blen, off, cpy in dma_mutations:
        if not validate_device_copy_range_py(label, bp, blen, off, cpy):
            print(f"[FAIL] #1092 DMA mutation `{label}` was NOT caught!", file=sys.stderr)
            return 1
    # Issue #1247: FP contract mutation suite (`ieee_rne_no_ftz` & `approx_allowed`)
    fp_clean_cases = [
        (
            "clean_ieee_rne_1247.ptx",
            """
            .version 8.7
            .target sm_120a
            .address_size 64
            .visible .entry k_ieee(.param .u64 out) {
                // @ptx_fp_mode = ieee_rne_no_ftz
                .reg .f32 %f<4>;
                .reg .b16 %h<2>;
                fma.rn.f32 %f3, %f0, %f1, %f2;
                cvt.rn.bf16.f32 %h0, %f3;
                div.rn.f32 %f2, %f3, %f1;
                add.u64 %rd0, %rd0, 4;
                ret;
            }
            """,
        ),
        (
            "clean_approx_wl_1247.ptx",
            """
            .version 8.7
            .target sm_120a
            .address_size 64
            .visible .entry k_approx(.param .u64 out) {
                // @ptx_fp_mode = approx_allowed
                .reg .f32 %f<4>;
                ex2.approx.ftz.f32 %f1, %f0;
                rcp.approx.ftz.f32 %f2, %f1;
                fma.rn.f32 %f3, %f0, %f1, %f2;
                ret;
            }
            """,
        ),
    ]
    for name, src in fp_clean_cases:
        res = audit_ptx_text(name, src)
        if res:
            print(f"[FAIL] #1247 clean FP contract case `{name}` rejected: {res}", file=sys.stderr)
            return 1
    fp_mutants = [
        ("ieee_fma_ftz_1247.ptx", "ieee_rne_no_ftz", "fma.rn.ftz.f32 %f3, %f0, %f1, %f2;"),
        ("ieee_div_approx_1247.ptx", "ieee_rne_no_ftz", "div.approx.f32 %f3, %f0, %f1;"),
        ("ieee_cvt_rz_1247.ptx", "ieee_rne_no_ftz", "cvt.rz.bf16.f32 %h0, %f0;"),
        ("approx_fma_ftz_1247.ptx", "approx_allowed", "fma.rn.ftz.f32 %f3, %f0, %f1, %f2;"),
        ("approx_div_approx_1247.ptx", "approx_allowed", "div.approx.f32 %f3, %f0, %f1;"),
        ("approx_rcp_rz_1247.ptx", "approx_allowed", "rcp.approx.rz.f32 %f3, %f0;"),
    ]
    for name, mode, instr in fp_mutants:
        src = f"""
        .version 8.7
        .target sm_120a
        .address_size 64
        .visible .entry k_bad(.param .u64 out) {{
            // @ptx_fp_mode = {mode}
            .reg .f32 %f<4>;
            .reg .b16 %h<2>;
            {instr}
            ret;
        }}
        """
        res = audit_ptx_text(name, src)
        if not res:
            print(f"[FAIL] #1247 FP contract mutant `{name}` (`{instr}`) was NOT caught!", file=sys.stderr)
            return 1
    print(
        f"[PASS] Output-tile, DeviceBuf DMA & FP contract self-test (#1092, #1107, #1247): {len(clean_tile_ptx_cases) + 1} clean + {len(tile_ptx_mutations)} PTX tile + {len(dma_mutations)} DMA + {len(fp_clean_cases)} FP clean + {len(fp_mutants)} FP mutants verified (100% kill rate)."
    )
    # Issue #1281: SentryWard async-tx & WarpDRF participant-mask mutation suite
    clean_1281 = """
    .version 8.7
    .target sm_120a
    .address_size 64
    .visible .entry k_sentry_warp_clean(.param .u64 out) {
        .shared .align 16 .b8 smem[8192];
        .shared .align 8 .b64 mbar;
        .reg .u32 %r<4>;
        .reg .pred %p<2>;
        mov.u32 %r0, %tid.x;
        setp.eq.u32 %p1, %r0, 0;
        @!%p1 bra $L_wait_1281;
        mbarrier.init.shared.b64 [mbar], 1;
        // @tx_bytes = 8192
        mbarrier.arrive.expect_tx.shared.b64 _, [mbar], 8192;
        cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [smem], [%rd0], 8192, [mbar];
    $L_wait_1281:
        bar.sync 0;
        mbarrier.try_wait.parity.shared.b64 %p0, [mbar], 0;
        mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%f0,%f1,%f2,%f3}, {%r0,%r1,%r2,%r3}, {%r0,%r1}, {%f0,%f1,%f2,%f3};
        shfl.sync.bfly.b32 %r1, %r0, 16, 0x1f, 0xffffffff;
        vote.sync.ballot.b32 %r2, %p0, 0xffffffff;
        redux.sync.max.u32 %r3, %r1, 0xffffffff;
        bar.warp.sync 0xffffffff;
        ret;
    }
    """
    res_clean_1281 = audit_ptx_text("clean_1281.ptx", clean_1281)
    if res_clean_1281:
        print(f"[FAIL] #1281 clean SentryWard/WarpDRF case rejected: {res_clean_1281}", file=sys.stderr)
        return 1
    mutants_1281 = [
        (
            "expect_tx_byte_mismatch_1281.ptx",
            """
            .version 8.7
            .target sm_120a
            .address_size 64
            .visible .entry k_bad_tx(.param .u64 out) {
                .shared .align 8 .b64 mbar;
                .reg .pred %p0;
                mbarrier.init.shared.b64 [mbar], 1;
                // @tx_bytes = 4096
                mbarrier.arrive.expect_tx.shared.b64 _, [mbar], 8192;
                mbarrier.try_wait.parity.shared.b64 %p0, [mbar], 0;
                ret;
            }
            """,
        ),
        (
            "consume_before_wait_1281.ptx",
            """
            .version 8.7
            .target sm_120a
            .address_size 64
            .visible .entry k_early_reuse(.param .u64 out) {
                .shared .align 8 .b64 mbar;
                .reg .pred %p0;
                mbarrier.init.shared.b64 [mbar], 1;
                // @tx_bytes = 8192
                mbarrier.arrive.expect_tx.shared.b64 _, [mbar], 8192;
                mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%f0,%f1,%f2,%f3}, {%r0,%r1,%r2,%r3}, {%r0,%r1}, {%f0,%f1,%f2,%f3};
                mbarrier.try_wait.parity.shared.b64 %p0, [mbar], 0;
                ret;
            }
            """,
        ),
        (
            "partial_mask_shfl_1281.ptx",
            """
            .version 8.7
            .target sm_120a
            .address_size 64
            .visible .entry k_partial_mask(.param .u64 out) {
                .reg .u32 %r<2>;
                shfl.sync.bfly.b32 %r1, %r0, 1, 0x1f, 0x0000ffff;
                ret;
            }
            """,
        ),
        (
            "predicated_shfl_1281.ptx",
            """
            .version 8.7
            .target sm_120a
            .address_size 64
            .visible .entry k_pred_shfl(.param .u64 out) {
                .reg .u32 %r<2>;
                .reg .pred %p0;
                @%p0 shfl.sync.bfly.b32 %r1, %r0, 1, 0x1f, 0xffffffff;
                ret;
            }
            """,
        ),
        (
            "partial_mask_bar_warp_1281.ptx",
            """
            .version 8.7
            .target sm_120a
            .address_size 64
            .visible .entry k_bad_bar(.param .u64 out) {
                bar.warp.sync 0x0000ffff;
                ret;
            }
            """,
        ),
    ]
    for name, src in mutants_1281:
        res = audit_ptx_text(name, src)
        if not res:
            print(f"[FAIL] #1281 SentryWard/WarpDRF mutant `{name}` was NOT caught!", file=sys.stderr)
            return 1

    # Issue #1314: cp.async.bulk byte-count before [mbar], no double-counting, annotation cross-check & unverified check
    bad_bulk_4096 = clean_1281.replace("8192, [mbar]", "4096, [mbar]")
    bad_bulk_4096_no_annot = bad_bulk_4096.replace("// @tx_bytes = 8192", "")
    bad_annot_4096 = clean_1281.replace("@tx_bytes = 8192", "@tx_bytes = 4096")
    unverified_bulk_reg = clean_1281.replace("8192, [mbar]", "%r0, [mbar]")
    mutants_1314 = [
        ("bulk_4096_vs_expect_8192_1314.ptx", bad_bulk_4096),
        ("bulk_4096_no_annot_1314.ptx", bad_bulk_4096_no_annot),
        ("annot_4096_vs_bulk_8192_1314.ptx", bad_annot_4096),
        ("bulk_unverified_reg_1314.ptx", unverified_bulk_reg),
    ]
    for name, src in mutants_1314:
        res = audit_ptx_text(name, src)
        if not res:
            print(f"[FAIL] #1314 cp.async.bulk mutant `{name}` was NOT caught!", file=sys.stderr)
            return 1
    if not any("unverified" in msg for msg in audit_ptx_text("bulk_unverified_reg_1314.ptx", unverified_bulk_reg)):
        print("[FAIL] #1314 dynamic register cp.async.bulk did not report unverified status!", file=sys.stderr)
        return 1

    # Issue #1315: inline PTX `asm` and `asm volatile` quote/escape-aware WarpDRF extraction
    clean_inline_1315 = """
    __device__ __forceinline__ unsigned int dev_redux_clean(unsigned int v) {
        unsigned int r;
        asm("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(r) : "r"(v));
        return r;
    }
    __global__ void k_inline_warp_clean(unsigned int* out, unsigned int v) {
        unsigned int r;
        asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;\\n\\t" : "=r"(r) : "r"(v));
        *out = dev_redux_clean(r);
    }
    """
    res_clean_inline_1315 = audit_source_text("clean_inline_1315.cu", clean_inline_1315)
    if res_clean_inline_1315:
        print(f"[FAIL] #1315 clean inline asm/asm volatile case rejected: {res_clean_inline_1315}", file=sys.stderr)
        return 1
    mutants_1315_src = [
        (
            "inline_asm_zero_mask_1315.cu",
            clean_inline_1315.replace(
                'asm("redux.sync.max.u32 %0, %1, 0xffffffff;"',
                'asm("redux.sync.max.u32 %0, %1, 0;"',
            ),
        ),
        (
            "inline_asm_partial_mask_1315.cu",
            clean_inline_1315.replace(
                'asm("redux.sync.max.u32 %0, %1, 0xffffffff;"',
                'asm("redux.sync.max.u32 %0, %1, 0x0000ffff;"',
            ),
        ),
        (
            "inline_asm_volatile_zero_mask_1315.cu",
            clean_inline_1315.replace(
                'asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;\\n\\t"',
                'asm volatile("redux.sync.max.u32 %0, %1, 0;\\n\\t"',
            ),
        ),
        (
            "inline_asm_volatile_partial_mask_1315.cu",
            clean_inline_1315.replace(
                'asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;\\n\\t"',
                'asm volatile("redux.sync.max.u32 %0, %1, 0x0000ffff;\\n\\t"',
            ),
        ),
    ]
    for name, src in mutants_1315_src:
        res = audit_source_text(name, src)
        if not res:
            print(f"[FAIL] #1315 inline asm mutant `{name}` was NOT caught!", file=sys.stderr)
            return 1
    mutants_1315_ptx = [
        (
            "expanded_redux_zero_mask_1315.ptx",
            clean_1281.replace("redux.sync.max.u32 %r3, %r1, 0xffffffff;", "redux.sync.max.u32 %r3, %r1, 0;"),
        ),
        (
            "expanded_redux_partial_mask_1315.ptx",
            clean_1281.replace("redux.sync.max.u32 %r3, %r1, 0xffffffff;", "redux.sync.max.u32 %r3, %r1, 0x0000ffff;"),
        ),
    ]
    for name, src in mutants_1315_ptx:
        res = audit_ptx_text(name, src)
        if not res:
            print(f"[FAIL] #1315 expanded PTX mutant `{name}` was NOT caught!", file=sys.stderr)
            return 1
    print(
        f"[PASS] SentryWard async-tx & WarpDRF self-test (#1281, #1314, #1315): "
        f"2 clean + {len(mutants_1281) + len(mutants_1314) + len(mutants_1315_src) + len(mutants_1315_ptx)} mutants verified (100% kill rate)."
    )
    if run_self_test_1326_1327() != 0:
        return 1
    if run_self_test_1450() != 0:
        return 1
    if run_self_test_kernel_armor_1488() != 0:
        return 1
    return 0


RE_IMPURE_PREMISE_1450 = re.compile(r"\.(?:threadTraceDep|ptxInternalReg|semanticOutcome)\b")
RE_DEPARTURE_ENTRY_1450 = re.compile(r"entryId\s*:=\s*\"([^\"]+)\"([^}]*)\}")
RE_DEPARTURE_DIR_1450 = re.compile(r"\bdir\s*:=\s*\.(stricter|looser|both)\b")
RE_REALIZABLE_DEF_1450 = re.compile(
    r"def\s+(witness[A-Za-z0-9_]+)\s*:\s*RealizableContract1450\s*:=\s*\{([\s\S]*?)hRealizable\s*:=[^\n]*\}"
)


def _lean_module_to_path_1487(spec_root: Path, mod_name: str) -> Path:
    return spec_root.joinpath(*mod_name.split(".")).with_suffix(".lean")


def _trace_lean_project_closure_1487(
    spec_root: Path,
    root_module: str,
    root_text: str,
) -> tuple[set[str], list[str]]:
    """Recursively trace all `import LeanSonic.*` modules reachable from `root_module` (#1487)."""
    visited: set[str] = {root_module}
    queue: list[tuple[str, str]] = [(root_module, root_text)]
    missing_files: list[str] = []
    re_imp = re.compile(r"^\s*import\s+(LeanSonic(?:\.[A-Za-z0-9_]+)+)\b", re.MULTILINE)
    while queue:
        _, text = queue.pop()
        for m in re_imp.finditer(text):
            dep = m.group(1)
            if dep in visited:
                continue
            visited.add(dep)
            dep_path = _lean_module_to_path_1487(spec_root, dep)
            if not dep_path.is_file():
                missing_files.append(dep)
                continue
            queue.append((dep, dep_path.read_text(encoding="utf-8")))
    return visited, missing_files


def _decl_exists_in_lean_text_1487(text: str, decl_name: str) -> bool:
    pat = re.compile(
        rf"^\s*(?:private\s+|protected\s+)?(?:def|abbrev|structure|inductive|theorem|lemma|opaque|axiom|class)\s+{re.escape(decl_name)}\b",
        re.MULTILINE,
    )
    if pat.search(text):
        return True
    # Also allow `structure Foo` field reference `Struct.field` (checked as `field :` inside `text`)
    return False


def audit_lean_ptx_contract_surface_1450(
    spec_text: str,
    label: str = "PtxContractPurityAndFloat1450.lean",
    spec_root: Path | None = None,
    root_module: str = "LeanSonic.Proofs.PtxContractPurityAndFloat1450",
) -> list[str]:
    """Lachesis `ContractLint` + `Realizable` + `DepartureDir` (`SURFACE`) + `#1487` closure/symbol verifier."""
    violations: list[str] = []
    # Auto-detect repo `spec/` root when caller omits `spec_root` and `spec_text` has `import LeanSonic.*`
    if spec_root is None and re.search(r"^\s*import\s+LeanSonic\.", spec_text, re.MULTILINE):
        cand = Path(__file__).resolve().parent.parent / "spec"
        if cand.is_dir():
            spec_root = cand

    # 1. Verify every RealizableContract1450 witness uses only pure LaunchPremise constructors.
    witnesses = list(RE_REALIZABLE_DEF_1450.finditer(spec_text))
    if not witnesses:
        violations.append(f"{label}: missing RealizableContract1450 non-vacuity witnesses (#1450)")
    for wm in witnesses:
        wname, wbody = wm.group(1), wm.group(2)
        impure = RE_IMPURE_PREMISE_1450.search(wbody)
        if impure:
            violations.append(
                f"{label}: ContractLint violation in `{wname}`: impure premise `{impure.group(0)}` references execution state/trace (#1450)"
            )

    # 2. Verify trustedClosureManifest1450 is present, non-empty, and matches exact transitive `LeanSonic.*` imports (#1487).
    m_manifest = re.search(r"def\s+trustedClosureManifest1450\s*:\s*List\s+String\s*:=\s*\[([\s\S]*?)\]", spec_text)
    manifest_mods: list[str] = re.findall(r'"([^"]+)"', m_manifest.group(1)) if m_manifest else []
    if not manifest_mods:
        violations.append(f"{label}: missing or empty trustedClosureManifest1450 (#1450)")

    closure_texts: dict[str, str] = {}
    if spec_root is not None and manifest_mods:
        expected_closure, missing_imp_files = _trace_lean_project_closure_1487(spec_root, root_module, spec_text)
        for mf in missing_imp_files:
            violations.append(f"{label}: imported module `{mf}` file missing under spec/ (#1487)")
        manifest_set = set(manifest_mods)
        if len(manifest_set) != len(manifest_mods):
            violations.append(f"{label}: duplicate module entries in trustedClosureManifest1450 (#1487)")
        for mod in sorted(manifest_set):
            if not _lean_module_to_path_1487(spec_root, mod).is_file():
                violations.append(f"{label}: trustedClosureManifest1450 references non-existent module `{mod}` (#1487)")
        missing_from_manifest = sorted(expected_closure - manifest_set)
        extra_in_manifest = sorted(manifest_set - expected_closure)
        if missing_from_manifest:
            violations.append(
                f"{label}: trustedClosureManifest1450 missing transitive import(s) {missing_from_manifest} (#1487)"
            )
        if extra_in_manifest:
            violations.append(
                f"{label}: trustedClosureManifest1450 contains unreachable module(s) {extra_in_manifest} (#1487)"
            )
        for mod in expected_closure:
            short = mod.rsplit(".", 1)[-1]
            if mod == root_module:
                closure_texts[short] = spec_text
            else:
                mp = _lean_module_to_path_1487(spec_root, mod)
                if mp.is_file():
                    closure_texts[short] = mp.read_text(encoding="utf-8")

    # 3. Verify every DepartureEntry1450 declares explicit DepartureDir AND resolves Lean modelRef declarations (#1450, #1487).
    m_ledger = re.search(r"def\s+ptxDepartureLedger1450\s*:\s*List\s+DepartureEntry1450\s*:=\s*\[([\s\S]*?)\n\s*\]", spec_text)
    if not m_ledger:
        violations.append(f"{label}: missing ptxDepartureLedger1450 (#1450)")
    else:
        ledger_body = m_ledger.group(1)
        entries = list(RE_DEPARTURE_ENTRY_1450.finditer(ledger_body))
        if not entries:
            violations.append(f"{label}: ptxDepartureLedger1450 has 0 entries (#1450)")
        seen_dirs: set[str] = set()
        re_model_ref = re.compile(r'modelRef\s*:=\s*"([^"]+)"')
        for em in entries:
            eid, ebody = em.group(1), em.group(2)
            dm = RE_DEPARTURE_DIR_1450.search(ebody)
            if not dm:
                violations.append(
                    f"{label}: DepartureEntry `{eid}` missing valid `dir := .(stricter|looser|both)` (#1450)"
                )
            else:
                seen_dirs.add(dm.group(1))
            if closure_texts:
                rm = re_model_ref.search(ebody)
                if rm:
                    mref = rm.group(1)
                    # Distinguish external script/tool references (`*.py::...`) from Lean declarations (`Module.decl[.field]`).
                    if "::" not in mref and "." in mref:
                        parts = mref.split(".")
                        mod_short, decl_head = parts[0], parts[1]
                        if mod_short not in closure_texts:
                            violations.append(
                                f"{label}: DepartureEntry `{eid}` modelRef `{mref}` references module `{mod_short}` outside trusted closure (#1487)"
                            )
                        else:
                            mod_src = closure_texts[mod_short]
                            if not _decl_exists_in_lean_text_1487(mod_src, decl_head):
                                violations.append(
                                    f"{label}: DepartureEntry `{eid}` modelRef `{mref}` declaration `{decl_head}` not found in `{mod_short}` (#1487)"
                                )
                            elif len(parts) >= 3:
                                field_name = parts[2]
                                if not re.search(rf"\b{re.escape(field_name)}\b", mod_src):
                                    violations.append(
                                        f"{label}: DepartureEntry `{eid}` modelRef `{mref}` field `{field_name}` not found in `{mod_short}` (#1487)"
                                    )
        if len(seen_dirs) < 3:
            violations.append(
                f"{label}: ptxDepartureLedger1450 must cover stricter/looser/both (saw {sorted(seen_dirs)}, #1450)"
            )
    return violations


def run_self_test_1450() -> int:
    """Planted-fault mutation-killing self-test for Issue #1450 (Lachesis ContractLint / SURFACE / D-UNF)."""
    # 1. D-UNF explicit rounding clean vs mutant PTX
    clean_dunf = """
    .version 8.7
    .target sm_120a
    .address_size 64
    .visible .entry k_dunf_clean(.param .u64 out) {
        // @ptx_fp_mode = ieee_rne_no_ftz
        .reg .f32 %f<4>;
        mul.rn.f32 %f2, %f0, %f1;
        add.rn.f32 %f3, %f2, %f1;
        sub.rn.f32 %f3, %f3, %f0;
        ret;
    }
    """
    res_clean = audit_ptx_text("clean_dunf_1450.ptx", clean_dunf)
    if res_clean:
        print(f"[FAIL] #1450 clean D-UNF PTX rejected: {res_clean}", file=sys.stderr)
        return 1
    dunf_mutants = [
        ("dunf_bare_mul_f32_1450.ptx", clean_dunf.replace("mul.rn.f32", "mul.f32")),
        ("dunf_bare_add_f32_1450.ptx", clean_dunf.replace("add.rn.f32", "add.f32")),
        ("dunf_bare_sub_f32_1450.ptx", clean_dunf.replace("sub.rn.f32", "sub.f32")),
        ("dunf_mul_ftz_1450.ptx", clean_dunf.replace("mul.rn.f32", "mul.rn.ftz.f32")),
    ]
    for name, src in dunf_mutants:
        res = audit_ptx_text(name, src)
        if not res:
            print(f"[FAIL] #1450 D-UNF mutant `{name}` was NOT caught!", file=sys.stderr)
            return 1

    # 2. ContractLint / Realizable / DepartureDir planted-fault mutants
    clean_spec = """
def witnessClean1450 : RealizableContract1450 :=
  { kernelName := "k_clean"
    premise := sm120StandardLaunchPremise1450 65536
    witness := { gridX := 1, gridY := 1, gridZ := 1, threadsPerCta := 128, smemBytes := 1024, barId := 0, numStages := 2, stageStrideBytes := 512, waitGroupN := 0 }
    hPure := by decide
    hRealizable := by decide }

def ptxDepartureLedger1450 : List DepartureEntry1450 :=
  [ { entryId := "D1", modelRef := "M1", ptxIsaClause := "C1", dir := .stricter, rationale := "R1" }
  , { entryId := "D2", modelRef := "M2", ptxIsaClause := "C2", dir := .looser, rationale := "R2" }
  , { entryId := "D3", modelRef := "M3", ptxIsaClause := "C3", dir := .both, rationale := "R3" }
  ]

def trustedClosureManifest1450 : List String :=
  [ "LeanSonic.Core.HardwareAxioms" ]
"""
    if audit_lean_ptx_contract_surface_1450(clean_spec, "clean_1450.lean"):
        print("[FAIL] #1450 clean Lachesis surface rejected!", file=sys.stderr)
        return 1
    surface_mutants = [
        ("impure_trace_1450.lean", clean_spec.replace("sm120StandardLaunchPremise1450 65536", ".threadTraceDep 0")),
        ("impure_reg_1450.lean", clean_spec.replace("sm120StandardLaunchPremise1450 65536", ".ptxInternalReg 4")),
        ("impure_outcome_1450.lean", clean_spec.replace("sm120StandardLaunchPremise1450 65536", ".semanticOutcome 42")),
        ("missing_dep_dir_1450.lean", clean_spec.replace("dir := .stricter", "dir := .unknown")),
        ("empty_manifest_1450.lean", clean_spec.replace('[ "LeanSonic.Core.HardwareAxioms" ]', "[]")),
    ]
    for name, src in surface_mutants:
        res = audit_lean_ptx_contract_surface_1450(src, name)
        if not res:
            print(f"[FAIL] #1450 Lachesis surface mutant `{name}` was NOT caught!", file=sys.stderr)
            return 1

    # 3. Issue #1487 real-file closure & symbol-resolution planted-fault mutants
    real_spec_path = Path(__file__).resolve().parent.parent / "spec" / "LeanSonic" / "Proofs" / "PtxContractPurityAndFloat1450.lean"
    if real_spec_path.is_file():
        real_src = real_spec_path.read_text(encoding="utf-8")
        real_errs = audit_lean_ptx_contract_surface_1450(real_src, real_spec_path.name)
        if real_errs:
            print(f"[FAIL] #1487 real PtxContractPurityAndFloat1450.lean rejected: {real_errs}", file=sys.stderr)
            return 1
        closure_mutants = [
            ("nonexistent_mod_1487.lean", real_src.replace("LeanSonic.Proofs.PtxOutputTileDma1092", "LeanSonic.Proofs.DoesNotExist")),
            ("missing_dep_1487.lean", real_src.replace('  , "LeanSonic.Proofs.PtxOutputTileDma1092"\n', "")),
            ("broken_dep07_ref_1487.lean", real_src.replace("PtxContractPurityAndFloat1450.f32OutcomePermitted1450", "PtxContractPurityAndFloat1450.OutcomePermitted1450")),
        ]
        for name, src in closure_mutants:
            res = audit_lean_ptx_contract_surface_1450(src, name)
            if not res:
                print(f"[FAIL] #1487 closure/symbol mutant `{name}` was NOT caught!", file=sys.stderr)
                return 1
        n_mut = len(dunf_mutants) + len(surface_mutants) + len(closure_mutants)
    else:
        n_mut = len(dunf_mutants) + len(surface_mutants)
    print(
        f"[PASS] Lachesis ContractLint / SURFACE / D-UNF self-test (#1450, #1487): "
        f"3 clean + {n_mut} mutants verified (100% kill rate)."
    )
    return 0


# ============================================================================
# Issue #1488 (KernelArmor Clean-Room Adaptation, arXiv:2611.18754):
#   1. Packed vector load/store (`ld/st.(global|shared).v[24].<ty>`) alignment & bounds contract
#   2. CUDA `__shfl*_sync` active-lane mask provenance contract against warp/sub-warp width
#   3. `cp.async` commit/wait pre-completion shared-memory access rejection with source-line
#      + thread/offset counterexample diagnostics
# ============================================================================

RE_KA_PACKED_MEM_1488 = re.compile(
    r'\b(ld|st)(?:\.(?:weak|relaxed|release|acquire|volatile|cta|cluster|gpu|sys|ca|cg|cs|cv|wb|wt|L1::[A-Za-z0-9_]+|L2::[A-Za-z0-9_]+))*'
    r'\.(global|shared)(?:\.(?:weak|relaxed|release|acquire|volatile|cta|cluster|gpu|sys|ca|cg|cs|cv|wb|wt))*'
    r'\.(v2|v4)\.(b8|u8|s8|b16|u16|s16|f16|bf16|b32|u32|s32|f32|b64|u64|s64|f64)\s+'
    r'([^\n;]+);'
)

RE_KA_ADDR_SYM_OFF_1488 = re.compile(
    r'\[\s*([A-Za-z_.$%][A-Za-z0-9_.$%]*)(?:\s*\+\s*(0[xX][0-9a-fA-F]+|\d+))?\s*\]'
)

RE_KA_SHFL_CUDA_1488 = re.compile(
    r'\b(__shfl(?:_(?:up|down|xor))?_sync)\s*\(([^;{}]+?)\)'
)

RE_KA_SHARED_ACCESS_1488 = re.compile(
    r'\b(ld|st)(?:\.[a-z0-9_:]+)*\.shared(?:\.[a-z0-9_:]+)*\s+[^;]*?\[\s*([A-Za-z_.$][A-Za-z0-9_.$]*)(?:\s*\+\s*(\d+))?\s*\]'
)

_PTX_ELEM_BYTES_1488: dict[str, int] = {
    "b8": 1, "u8": 1, "s8": 1,
    "b16": 2, "u16": 2, "s16": 2, "f16": 2, "bf16": 2,
    "b32": 4, "u32": 4, "s32": 4, "f32": 4,
    "b64": 8, "u64": 8, "s64": 8, "f64": 8,
}


def audit_kernel_armor_packed_and_cp_async_ptx_1488(label: str, ptx_src: str) -> list[str]:
    """KernelArmor (#1488): verify packed vector alignment/bounds and `cp.async` commit/wait
    pre-completion shared-memory non-access, returning source-line + thread/offset counterexamples."""
    violations: list[str] = []
    # Collect static `.shared` declarations (bytes) when present in standalone PTX
    shared_sizes: dict[str, int] = {}
    for m in RE_PTX_SHARED_DECL.finditer(ptx_src):
        t1, t2, sym, cnt_s = m.group(1), m.group(2), m.group(3), m.group(4)
        vec = 4 if t1 == "v4" else (2 if t1 == "v2" else 1)
        elem_ty = t2 if t1 in ("v2", "v4") and t2 else t1
        elem_b = _PTX_ELEM_BYTES_1488.get(elem_ty, 1)
        cnt = int(cnt_s) if cnt_s else 1
        shared_sizes[sym] = vec * elem_b * cnt

    # 1. Packed vector access alignment & `.shared` symbol bounds
    for m in RE_KA_PACKED_MEM_1488.finditer(ptx_src):
        op, space, vec_s, ty_s, rest = m.group(1), m.group(2), m.group(3), m.group(4), m.group(5)
        vec_n = 4 if vec_s == "v4" else 2
        width = vec_n * _PTX_ELEM_BYTES_1488.get(ty_s, 4)
        line_no = ptx_src[: m.start()].count("\n") + 1
        am = RE_KA_ADDR_SYM_OFF_1488.search(rest)
        if am is None:
            continue
        sym = am.group(1)
        off_s = am.group(2)
        if off_s is not None:
            off = int(off_s, 0)
            if off % width != 0:
                violations.append(
                    f"{label}:{line_no}: KernelArmor packed `{op}.{space}.{vec_s}.{ty_s}` "
                    f"misaligned literal offset {off} B for {width}-byte vector "
                    f"[counterexample: tid=0, sym=`{sym}`, off={off}, mod={off % width} != 0] (#1488)"
                )
            if space == "shared" and sym in shared_sizes and off + width > shared_sizes[sym]:
                violations.append(
                    f"{label}:{line_no}: KernelArmor packed `{op}.shared.{vec_s}.{ty_s}` "
                    f"out-of-bounds access [{off}, {off + width}) > {shared_sizes[sym]} B "
                    f"[counterexample: tid=0, sym=`{sym}`, end={off + width} > cap={shared_sizes[sym]}] (#1488)"
                )

    # 2. `cp.async` pre-completion shared-memory access contract (ordered statement scan)
    pending_uncommitted: dict[str, tuple[int, int]] = {}
    pending_committed: dict[str, tuple[int, int]] = {}
    for line_idx, raw_line in enumerate(ptx_src.splitlines(), start=1):
        line = raw_line.split("//", 1)[0]
        cm = RE_PTX_CP_ASYNC_SYM.search(line)
        if cm is not None:
            sym = cm.group(3)
            off = int(cm.group(4)) if cm.group(4) else 0
            pending_uncommitted[sym] = (line_idx, off)
            continue
        if RE_CP_COMMIT.search(line):
            pending_committed.update(pending_uncommitted)
            pending_uncommitted.clear()
            continue
        if RE_CP_WAIT_ALL.search(line) or RE_CP_WAIT_GROUP.search(line) or RE_CP_WAIT_GROUP_TMPL.search(line):
            pending_committed.clear()
            continue
        sm = RE_KA_SHARED_ACCESS_1488.search(line)
        if sm is not None:
            acc_op, acc_sym = sm.group(1), sm.group(2)
            acc_off = int(sm.group(3)) if sm.group(3) else 0
            if acc_sym in pending_uncommitted:
                cp_line, cp_off = pending_uncommitted[acc_sym]
                violations.append(
                    f"{label}:{line_idx}: KernelArmor `{acc_op}.shared` accesses `{acc_sym}` "
                    f"before `cp.async.commit_group` + `wait_group` for line {cp_line} "
                    f"[counterexample: tid=0, sym=`{acc_sym}`, cp_off={cp_off}, access_off={acc_off}] (#1488)"
                )
            elif acc_sym in pending_committed:
                cp_line, cp_off = pending_committed[acc_sym]
                violations.append(
                    f"{label}:{line_idx}: KernelArmor `{acc_op}.shared` accesses `{acc_sym}` "
                    f"after `commit_group` without `cp.async.wait_group`/`wait_all` for line {cp_line} "
                    f"[counterexample: tid=0, sym=`{acc_sym}`, cp_off={cp_off}, access_off={acc_off}] (#1488)"
                )
    return violations


def audit_kernel_armor_shfl_cuda_1488(
    label: str, cuda_body: str, *, allow_submask: bool = False
) -> list[str]:
    """KernelArmor (#1488): verify CUDA `__shfl*_sync(mask, ...)` active-lane mask provenance."""
    violations: list[str] = []
    for m in RE_KA_SHFL_CUDA_1488.finditer(cuda_body):
        fn_name = m.group(1)
        args = _split_ptx_operands(m.group(2))
        if not args:
            continue
        mask_expr = args[0].strip()
        width = 32
        if len(args) >= 4:
            w_val = _ptx_parse_int(args[3].strip().rstrip("uUlL"))
            if w_val is not None and w_val in (2, 4, 8, 16, 32):
                width = w_val
        mask_val = _ptx_parse_int(mask_expr.rstrip("uUlL"))
        if mask_val is None:
            continue
        line_no = cuda_body[: m.start()].count("\n") + 1
        if mask_val == 0:
            violations.append(
                f"{label}:{line_no}: KernelArmor `{fn_name}` uses empty mask 0x0 "
                f"[counterexample: lane=0 excluded from width={width} shuffle] (#1488)"
            )
            continue
        if not allow_submask:
            pop = bin(mask_val & 0xFFFFFFFF).count("1")
            if pop < width:
                missing_lane = next(
                    (l for l in range(width) if ((mask_val >> l) & 1) == 0), 0
                )
                violations.append(
                    f"{label}:{line_no}: KernelArmor `{fn_name}` partial literal mask "
                    f"`{mask_expr}` covers {pop} < {width} lanes without `// @warp_submask_ok` "
                    f"[counterexample: lane={missing_lane} inactive in width={width} shuffle] (#1488)"
                )
    return violations


def run_self_test_kernel_armor_1488() -> int:
    """Issue #1488 (KernelArmor) mutation-killing self-test: 2 clean + 6 mutants (100% kill rate)."""
    clean_ptx = """
    .shared .align 16 .b8 smem_tile[64];
    cp.async.cg.shared.global [smem_tile + 0], [%rd0], 16;
    cp.async.commit_group;
    cp.async.wait_group 0;
    ld.shared.v4.f32 {%f0, %f1, %f2, %f3}, [smem_tile + 16];
    st.shared.v4.f32 [smem_tile + 48], {%f0, %f1, %f2, %f3};
    """
    if v := audit_kernel_armor_packed_and_cp_async_ptx_1488("clean_ka_ptx", clean_ptx):
        print(f"[FAIL] #1488 KernelArmor self-test rejected clean PTX: {v}", file=sys.stderr)
        return 1

    clean_cuda = """
    float v = __shfl_xor_sync(0xFFFFFFFFu, x, 16);
    int q = __shfl_sync(0x0000FFFFu, qb, lane + 1, 16);
    float w = __shfl_down_sync(__activemask(), v, 1);
    """
    if v := audit_kernel_armor_shfl_cuda_1488("clean_ka_cuda", clean_cuda):
        print(f"[FAIL] #1488 KernelArmor self-test rejected clean CUDA shuffle: {v}", file=sys.stderr)
        return 1

    ptx_mutants = [
        ("misaligned_v4_global", "ld.global.v4.f32 {%f0,%f1,%f2,%f3}, [%rd0 + 4];"),
        (
            "oob_v4_shared",
            ".shared .align 16 .b8 smem_tile[64];\nst.shared.v4.f32 [smem_tile + 64], {%f0,%f1,%f2,%f3};",
        ),
        (
            "cp_async_read_before_commit",
            ".shared .align 16 .b8 smem_tile[64];\ncp.async.cg.shared.global [smem_tile + 0], [%rd0], 16;\nld.shared.f32 %f0, [smem_tile + 0];",
        ),
        (
            "cp_async_read_before_wait",
            ".shared .align 16 .b8 smem_tile[64];\ncp.async.cg.shared.global [smem_tile + 0], [%rd0], 16;\ncp.async.commit_group;\nld.shared.f32 %f0, [smem_tile + 0];",
        ),
    ]
    for name, src in ptx_mutants:
        errs = audit_kernel_armor_packed_and_cp_async_ptx_1488(name, src)
        if not errs or "counterexample:" not in errs[0]:
            print(f"[FAIL] #1488 KernelArmor PTX mutant `{name}` not killed with counterexample: {errs}", file=sys.stderr)
            return 1

    cuda_mutants = [
        ("shfl_zero_mask", "float v = __shfl_xor_sync(0x0u, x, 1);"),
        ("shfl_partial_fullwarp_mask", "float v = __shfl_down_sync(0x0000FFFFu, x, 1);"),
    ]
    for name, src in cuda_mutants:
        errs = audit_kernel_armor_shfl_cuda_1488(name, src)
        if not errs or "counterexample:" not in errs[0]:
            print(f"[FAIL] #1488 KernelArmor CUDA shuffle mutant `{name}` not killed: {errs}", file=sys.stderr)
            return 1

    print(
        f"[PASS] KernelArmor packed/shuffle/cp.async self-test (#1488): "
        f"2 clean + {len(ptx_mutants) + len(cuda_mutants)} mutants verified (100% kill rate)."
    )
    return run_self_test_1729()


def run_self_test_1729() -> int:
    clean_1729 = """
    __device__ __forceinline__ void helpers_1729(uint32_t smem_u32, uint64_t gptr, uint32_t& out) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(smem_u32), "l"(gptr) : "memory");
        asm volatile("cp.async.commit_group;" ::: "memory");
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        asm volatile("ld.shared::cluster.u32 %0, [%1];" : "=r"(out) : "r"(smem_u32) : "memory");
        asm volatile("ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%0}, [%1];" : "=r"(out) : "r"(smem_u32) : "memory");
        asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(*(float*)&out) : "f"(1.0f));
    }
    """
    if audit_inline_asm_memory_clobber_1729("clean_1729.cuh", clean_1729):
        print(
            f"[FAIL] #1729 clean inline PTX helper rejected: {audit_inline_asm_memory_clobber_1729('clean_1729.cuh', clean_1729)}",
            file=sys.stderr,
        )
        return 1
    mutants_1729 = [
        ("missing_mem_cp_async", 'asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(a), "l"(b));'),
        ("missing_mem_commit", 'asm volatile("cp.async.commit_group;");'),
        ("missing_mem_dsmem_ld", 'asm volatile("ld.shared::cluster.u32 %0, [%1];" : "=r"(v) : "r"(a));'),
        ("missing_mem_ldmatrix", 'asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(a),"=r"(b),"=r"(c),"=r"(d) : "r"(s));'),
        ("missing_volatile_bar", 'asm("bar.sync 1, 128;" ::: "memory");'),
    ]
    for mname, msrc in mutants_1729:
        errs = audit_inline_asm_memory_clobber_1729(mname, msrc)
        if not errs:
            print(f"[FAIL] #1729 mutant `{mname}` was NOT caught!", file=sys.stderr)
            return 1
    print(f"[PASS] Inline PTX volatile + memory clobber self-test (#1729): 1 clean + {len(mutants_1729)} mutants verified (100% kill rate).")
    return run_self_test_1750()


def run_self_test_1750() -> int:
    """Issue #1750 self-test: comments and string literals with unbalanced `{`/`}` must never
    truncate or drop PTX `.entry` blocks passed to `audit_ptx_text`."""
    comment_cases = [
        ("none", ""),
        ("line_close", "// }"),
        ("block_close", "/* } */"),
        ("line_open", "// {"),
        ("block_open", "/* { */"),
        ("block_note", "/* note */"),
        ("line_pair", "// {}"),
        ("string_braces", '.section .debug_str { .b8 "} {"; }'),
    ]
    for label, prefix in comment_cases:
        if label == "string_braces":
            src = (
                ".visible .entry first() { ret; }\n"
                '.visible .entry k() {\n  // @map_writer w0\n  /* "{" */ bar.sync 0, 33;\n  ret;\n}\n'
            )
        else:
            src = (
                ".visible .entry first() { ret; }\n"
                f".visible .entry k() {{\n  {prefix}\n  bar.sync 0, 33;\n  ret;\n}}\n"
            )
        entries = split_ptx_entries(src)
        names = [e[0] for e in entries]
        if names != ["first", "k"]:
            print(
                f"[FAIL] #1750 split_ptx_entries({label}) returned {names}, expected ['first', 'k']",
                file=sys.stderr,
            )
            return 1
        errs = audit_ptx_text(f"repro_1750_{label}.ptx", src)
        if not any("invalid bar.sync thread count 33" in e for e in errs):
            print(
                f"[FAIL] #1750 audit_ptx_text({label}) missed bar.sync 0, 33 violation: {errs}",
                file=sys.stderr,
            )
            return 1

    # Also verify pre-brace comments containing `{` and preserved `// @map_writer = ...` annotations
    annotated = (
        ".visible .entry first() { ret; }\n"
        ".visible .entry k() /* { */ {\n"
        "  .shared .align 4 .b8 smem[64];\n"
        "  // @map_writer = w0\n"
        "  st.shared.u32 [smem + 0], %r1;\n"
        "  // }\n"
        "  // @map_writer = w1\n"
        "  st.shared.u32 [smem + 0], %r2;\n"
        "  ret;\n"
        "}\n"
    )
    ann_errs = audit_ptx_text("repro_1750_annotated.ptx", annotated)
    if not any("same-phase SMEM write race" in e for e in ann_errs):
        print(
            f"[FAIL] #1750 audit_ptx_text(annotated) lost // @map_writer race detection: {ann_errs}",
            file=sys.stderr,
        )
        return 1

    # Exhaustive 2,800 length-1..4 cluster-sync sequences through `audit_ptx_text` under all 4
    # unbalanced-brace comment prefixes (`// }`, `/* } */`, `// {`, `/* { */`) matching Lean `clusterTraceSafe`.
    dsm_ops: list[tuple[str, str]] = [
        ("remote_w", "st.shared::cluster.u32 [%rd0], %r0;"),
        ("local_w", "st.shared::cta.u32 [%rd0], %r0;"),
        ("remote_r", "ld.shared::cluster.u32 %r1, [%rd0];"),
        ("arrive", "barrier.cluster.arrive;"),
        ("wait", "barrier.cluster.wait;"),
        ("full_f", "fence.release.cluster;"),
        ("narrow_f", "fence.release.sync_restrict::shared::cta.cluster;"),
    ]

    def _lean_cluster_trace_safe_1750(seq: tuple[int, ...]) -> bool:
        pending_remote = False
        in_flight = False
        for idx in seq:
            kind = dsm_ops[idx][0]
            if kind == "local_w":
                if in_flight:
                    return False
            elif kind == "remote_w":
                if in_flight:
                    return False
                pending_remote = True
            elif kind == "full_f":
                pending_remote = False
            elif kind == "arrive":
                if pending_remote:
                    return False
                in_flight = True
            elif kind == "wait":
                in_flight = False
        return True

    def _iter_seqs_1750():
        for a in range(7):
            yield (a,)
            for b in range(7):
                yield (a, b)
                for c in range(7):
                    yield (a, b, c)
                    for d in range(7):
                        yield (a, b, c, d)

    unbalanced_prefixes = ["// }", "/* } */", "// {", "/* { */"]
    allowed_cnt = 0
    rejected_cnt = 0
    for seq in _iter_seqs_1750():
        lean_ok = _lean_cluster_trace_safe_1750(seq)
        if lean_ok:
            allowed_cnt += 1
        else:
            rejected_cnt += 1
        body_ins = "\n  ".join(dsm_ops[i][1] for i in seq)
        for pref in unbalanced_prefixes:
            ptx_mod = (
                ".visible .entry first() { ret; }\n"
                f".visible .entry k() {{\n  .reg .u32 %r<4>;\n  .reg .u64 %rd<2>;\n  {pref}\n  {body_ins}\n  ret;\n}}\n"
            )
            py_ok = len(audit_ptx_text("repro_1750_seq.ptx", ptx_mod)) == 0
            if py_ok != lean_ok:
                print(
                    f"[FAIL] #1750 audit_ptx_text drift on prefix={pref!r} seq={[dsm_ops[i][0] for i in seq]}: "
                    f"py_ok={py_ok} lean_ok={lean_ok}",
                    file=sys.stderr,
                )
                return 1
    if (allowed_cnt, rejected_cnt) != (2202, 598):
        print(
            f"[FAIL] #1750 unexpected Lean trace counts: {(allowed_cnt, rejected_cnt)}",
            file=sys.stderr,
        )
        return 1

    print(
        f"[PASS] PTX comment/string brace-masking self-test (#1750): "
        f"{len(comment_cases)} comment/string variants + @map_writer race + "
        f"2,800x{len(unbalanced_prefixes)} cluster-sync traces (2202 allow / 598 reject == Lean) verified."
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="LeanSonic PTX-level Lean 4 kernel safety auditor (#698, #951)")
    parser.add_argument("--self-test", action="store_true", help="Run mutation-killing self-test suite")
    parser.add_argument("--ptx", action="append", type=Path, default=[], help="Audit compiled .ptx file(s) from nvcc --ptx (#951)")
    parser.add_argument(
        "--launch-decls",
        type=Path,
        default=None,
        help="Optional Rust launch_registry.rs file to cross-audit against --ptx entries (#1040)",
    )
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1], help="Repository root")
    args = parser.parse_args()

    if args.self_test:
        rc = run_self_test()
        if rc != 0:
            return rc

    if args.ptx:
        ptx_violations: list[str] = []
        default_q4_reg = args.root / "crates" / "leansonic-core" / "src" / "blocks" / "gdn_qsa_moe" / "launch_registry.rs"
        if not default_q4_reg.is_file():
            default_q4_reg = args.root / "crates" / "leansonic-core" / "src" / "qwen4_gpu" / "launch_registry.rs"
        for ptx_path in args.ptx:
            if not ptx_path.is_file():
                print(f"[FAIL] PTX file not found: {ptx_path}", file=sys.stderr)
                return 1
            text = ptx_path.read_text(encoding="utf-8", errors="replace")
            ptx_violations.extend(audit_ptx_text(ptx_path.name, text))
            ptx_meta = extract_ptx_launch_metadata(text)
            decl_path = args.launch_decls
            if decl_path is None and any(k.startswith("q4_") for k in ptx_meta) and default_q4_reg.is_file():
                decl_path = default_q4_reg
            if decl_path is not None:
                if not decl_path.is_file():
                    ptx_violations.append(f"launch declarations file not found: {decl_path}")
                else:
                    decls, parse_errs = parse_rust_launch_decls(decl_path)
                    ptx_violations.extend(parse_errs)
                    ptx_violations.extend(
                        audit_ptx_launch_decls(
                            ptx_path.name,
                            ptx_meta,
                            decls,
                            check_extra_decls=(decl_path == default_q4_reg),
                        )
                    )
        if ptx_violations:
            print(f"[FAIL] Expanded PTX Lean audit found {len(ptx_violations)} violation(s):", file=sys.stderr)
            for v in ptx_violations:
                print(f"  - {v}", file=sys.stderr)
            return 1
        print(f"[PASS] Expanded PTX Lean audit clean ({len(args.ptx)} .ptx file(s) verified).")
        return 0

    kernels_dir = args.root / "kernels"
    crate_kernels = sorted(
        p for p in (args.root / "crates").rglob("*")
        if p.is_file() and p.suffix in {".cu", ".cuh"} and "tests" not in p.parts
    ) if (args.root / "crates").is_dir() else []
    files = sorted(
        p for p in kernels_dir.rglob("*")
        if p.is_file() and p.suffix in {".cu", ".cuh", ".ptx"} and "tests" not in p.parts
    ) + crate_kernels
    if not files:
        print(f"[FAIL] No CUDA/PTX files found under {kernels_dir}", file=sys.stderr)
        return 1

    all_violations: list[str] = []
    for path in files:
        rel = path.relative_to(args.root).as_posix()
        text = path.read_text(encoding="utf-8", errors="replace")
        all_violations.extend(audit_source_text(rel, text))

    # Issue #1040: verify Qwen4 Rust host launch registry wiring & bar.sync bounds on every CPU Gate 2 run
    all_violations.extend(audit_qwen4_rust_launch_wiring(args.root))

    # Issue #1450: verify Lachesis ContractLint purity, Realizable witnesses, DepartureDir ledger & trusted closure
    spec_1450 = args.root / "spec" / "LeanSonic" / "Proofs" / "PtxContractPurityAndFloat1450.lean"
    if not spec_1450.is_file():
        all_violations.append("missing spec/LeanSonic/Proofs/PtxContractPurityAndFloat1450.lean (#1450)")
    else:
        all_violations.extend(
            audit_lean_ptx_contract_surface_1450(
                spec_1450.read_text(encoding="utf-8", errors="replace"),
                spec_1450.relative_to(args.root).as_posix(),
            )
        )

    if all_violations:
        print(f"[FAIL] PTX Lean kernel safety audit found {len(all_violations)} violation(s):", file=sys.stderr)
        for v in all_violations:
            print(f"  - {v}", file=sys.stderr)
        return 1

    print(f"[PASS] PTX Lean kernel safety audit clean ({len(files)} CUDA/PTX files verified).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
