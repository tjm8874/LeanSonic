#!/usr/bin/env python3
"""
LeanSonic Gate 1/2 Blackwell PTX Synchronization Contracts (#1326) &
Expanded-PTX CFG CTA Uniformity (`Split -> Assign -> Meet`, #1327) Auditor.

Clean-room deterministic verifier inspired conceptually by `NVIDIA/cuda-rust`
(`cuda-oxide`, Apache-2.0 License), authored completely from scratch for
LeanSonic. Mirrors the formal predicates proven in:
  - `spec/LeanSonic/Proofs/PtxSyncContracts1326.lean`
  - `spec/LeanSonic/Proofs/PtxCfgUniformityWhnf1327.lean`
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field


# ============================================================================
# Shared PTX Lexing & CFG Extraction (#1327)
# ============================================================================

RE_PTX_COMMENT_LINE = re.compile(r"//[^\n]*")
RE_PTX_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
RE_PTX_LABEL = re.compile(r"^\s*([A-Za-z_.$][A-Za-z0-9_.$]*)\s*:(?!:)\s*(.*)$")
RE_PTX_BRA = re.compile(
    r"^(?:(@!?%[A-Za-z0-9_.$]+)\s+)?bra(?:\.uni)?\s+([A-Za-z_.$][A-Za-z0-9_.$]*)\s*;"
)
RE_PTX_RET = re.compile(r"^(?:(@!?%[A-Za-z0-9_.$]+)\s+)?(?:ret|exit)\b[^;]*;")
RE_PTX_BAR_FULL_CTA = re.compile(
    r"^(?:(@!?%[A-Za-z0-9_.$]+)\s+)?(?:bar|barrier)\.sync\s+0\s*;"
)
RE_PTX_BAR_NAMED = re.compile(
    r"^(?:(@!?%[A-Za-z0-9_.$]+)\s+)?(?:bar|barrier)\.sync\s+([^,\s;]+)\s*,\s*(\d+)\s*;"
)
RE_PTX_REG_TOKEN = re.compile(r"%[A-Za-z_][A-Za-z0-9_$.]*")
RE_PTX_TID_SRC = re.compile(r"%tid(?:\.[xyz])?\b")
RE_PTX_LANEID_SRC = re.compile(r"%laneid\b")
RE_PTX_ELECT_SYNC = re.compile(r"\belect\.sync\b")
RE_PTX_WARP_SHIFT = re.compile(
    r"\b(?:shr(?:\.[usbh]\d+)?|div(?:\.[us]\d+)?)\s+(%[A-Za-z0-9_$.]+)\s*,\s*(%[A-Za-z0-9_$.]+)\s*,\s*(5|32)\b"
)
RE_PTX_LANE_MASK = re.compile(
    r"\b(?:and\.b32\s+(%[A-Za-z0-9_$.]+)\s*,\s*(%[A-Za-z0-9_$.]+)\s*,\s*(?:31|0x1f)|"
    r"bfe\.u32\s+(%[A-Za-z0-9_$.]+)\s*,\s*(%[A-Za-z0-9_$.]+)\s*,\s*0\s*,\s*5)\b",
    re.IGNORECASE,
)
RE_PTX_SETP_WARP_BOUND = re.compile(
    r"\bsetp\.(lt|ge|le|gt)\.[us](?:32|64)\s+(%[A-Za-z0-9_$.]+)\s*,\s*(%[A-Za-z0-9_$.]+)\s*,\s*(\d+)\b"
)
RE_PTX_WARP_REDUCE_FULL = re.compile(
    r"\b(?:vote\.sync\.(?:ballot|all|any|uni)|redux\.sync)\b"
)

# #1326 patterns
RE_PDL_WAIT = re.compile(r"(?:(@!?%[A-Za-z0-9_.$]+)\s+)?\bgriddepcontrol\.wait\b")
RE_PDL_DEP_PARAM = re.compile(r"//\s*@pdl_dep_param\s*=\s*([A-Za-z_.$][A-Za-z0-9_.$]*)")
RE_PDL_DEP_PTR = re.compile(r"//\s*@pdl_dep_ptr\s*=\s*(%[A-Za-z0-9_$.]+)")
RE_PDL_STRICT = re.compile(r"//\s*@pdl_strict_no_pre_wait_ldg\b")
RE_LD_PARAM_PTR = re.compile(
    r"\bld\.param(?:\.[a-z0-9]+)*\s+(%[A-Za-z0-9_$.]+)\s*,\s*\[\s*([A-Za-z_.$][A-Za-z0-9_.$]*)\s*\]"
)
RE_LD_GLOBAL = re.compile(
    r"(?:(@!?%[A-Za-z0-9_.$]+)\s+)?\bld\.global((?:\.[A-Za-z0-9:_]+)*)\s+[^;\[]+\[\s*([^\]]+)\]"
)
RE_ST_GLOBAL = re.compile(
    r"(?:(@!?%[A-Za-z0-9_.$]+)\s+)?\bst\.global((?:\.[A-Za-z0-9:_]+)*)\s*\[\s*([^\]]+)\]"
)
RE_PTR_PROP = re.compile(
    r"\b(?:cvta\.to\.global|mov|add|sub|mad)(?:\.[a-z0-9]+)*\s+(%[A-Za-z0-9_$.]+)\s*,\s*([^;]+);"
)

RE_FENCE_PROXY_ASYNC = re.compile(
    r"(?:(@!?%[A-Za-z0-9_.$]+)\s+)?\bfence\.proxy\.async(?:\.[a-z0-9_:]+)*\s*;"
)
RE_CP_ASYNC_BULK_LINE = re.compile(
    r"(?:(@!?%[A-Za-z0-9_.$]+)\s+)?\b(cp\.async\.bulk(?:\.tensor)?(?:\.[a-z0-9_:]+)*)\s+([^;]+);"
)
RE_ST_SHARED_ANY = re.compile(
    r"(?:(@!?%[A-Za-z0-9_.$]+)\s+)?\bst(?:\.[a-z0-9_:]+)*\.shared(?:\.[a-z0-9_:]+)*\s*\[\s*([^\]]+)\]"
)
RE_LD_SHARED_ANY = re.compile(
    r"(?:(@!?%[A-Za-z0-9_.$]+)\s+)?\bld(?:\.[a-z0-9_:]+)*\.shared(?:\.[a-z0-9_:]+)*\s+[^;\[]+\[\s*([^\]]+)\]"
)
RE_MMA_SYNC_LINE = re.compile(r"\bmma\.sync\b")
RE_MBAR_INIT_OP = re.compile(
    r"(?:(@!?%[A-Za-z0-9_.$]+)\s+)?\bmbarrier\.init(?:\.[a-z0-9_:]+)*\s*\[\s*([^\]]+)\]"
)
RE_MBAR_INVAL_OP = re.compile(
    r"(?:(@!?%[A-Za-z0-9_.$]+)\s+)?\bmbarrier\.inval(?:\.[a-z0-9_:]+)*\s*\[\s*([^\]]+)\]"
)
RE_MBAR_TRY_WAIT_LINE = re.compile(r"\bmbarrier\.try_wait\b")
RE_TMA_REUSE_CHECK = re.compile(r"//\s*@tma_reuse_check\b")

RE_ATOM_GLOBAL_CTA = re.compile(
    r"\b(?:atom|red)(?:\.[a-z0-9_]+)*\.cta(?:\.[a-z0-9_]+)*\.global\b|"
    r"\b(?:atom|red)\.global(?:\.[a-z0-9_]+)*\.cta\b"
)
RE_ATOM_SHARED_SYM = re.compile(
    r"(?:(@!?%[A-Za-z0-9_.$]+)\s+)?\b(atom|red)((?:\.[a-z0-9_]+)*)\.shared((?:\.[a-z0-9_]+)*)\s+"
    r"(?:%[A-Za-z0-9_$.]+\s*,\s*)?\[\s*([A-Za-z_.$][A-Za-z0-9_.$]*)(?:\s*\+\s*(\d+))?\s*\]"
)
RE_LD_SHARED_SYM = re.compile(
    r"(?:(@!?%[A-Za-z0-9_.$]+)\s+)?\bld(?:\.(?:weak|relaxed|acquire|volatile|cta|cluster|gpu|sys|ca|cg|cs|lu|cv))*"
    r"\.shared(?:\.(?:weak|relaxed|acquire|volatile|cta|cluster|gpu|sys|ca|cg|cs|lu|cv))*"
    r"\.(?:(v2|v4)\.)?(b8|u8|s8|b16|u16|s16|f16|bf16|b32|u32|s32|f32|b64|u64|s64|f64)\s+"
    r"[^;\[]+\[\s*([A-Za-z_.$][A-Za-z0-9_.$]*)(?:\s*\+\s*(\d+))?\s*\]"
)
RE_ST_SHARED_SYM = re.compile(
    r"(?:(@!?%[A-Za-z0-9_.$]+)\s+)?\bst(?:\.(?:weak|relaxed|release|volatile|cta|cluster|gpu|sys|wb|cg|cs|wt))*"
    r"\.shared(?:\.(?:weak|relaxed|release|volatile|cta|cluster|gpu|sys|wb|cg|cs|wt))*"
    r"\.(?:(v2|v4)\.)?(b8|u8|s8|b16|u16|s16|f16|bf16|b32|u32|s32|f32|b64|u64|s64|f64)\s*"
    r"\[\s*([A-Za-z_.$][A-Za-z0-9_.$]*)(?:\s*\+\s*(\d+))?\s*\]"
)
RE_PHASE_BARRIER = re.compile(r"\b(?:bar\.sync|barrier\.sync|mbarrier\.try_wait)\b")
RE_MAP_WRITER_TAG = re.compile(r"//\s*@map_writer\s*=\s*([A-Za-z0-9_]+)")

# #1573 Cluster narrow fence (`sync_restrict::shared::cta.cluster`) & DSM buffer reuse patterns
RE_CLUSTER_NARROW_FENCE = re.compile(
    r"\bfence\.release\.sync_restrict::shared::cta\.cluster\b"
)
RE_CLUSTER_FULL_FENCE = re.compile(
    r"\bfence\.(?:release|acq_rel)\.cluster\b"
)
RE_REMOTE_DSM_WRITE = re.compile(
    r"\b(?:st|st\.async)(?:\.[a-z0-9_:]+)*\.shared::cluster\b"
)
RE_REMOTE_DSM_READ = re.compile(
    r"\bld(?:\.[a-z0-9_:]+)*\.shared::cluster\b"
)
RE_LOCAL_SHARED_CTA_WRITE = re.compile(
    r"\bst(?:\.[a-z0-9_:]+)*\.shared::cta\b"
)
RE_CLUSTER_ARRIVE = re.compile(r"\bbarrier\.cluster\.arrive\b")
RE_CLUSTER_WAIT = re.compile(r"\bbarrier\.cluster\.wait\b")
RE_DSM_BUF_REUSE_TAG = re.compile(r"//\s*@dsm_buf_reuse\b")
DSM_BUF_REUSE_STMT_TOKEN = "__dsm_buf_reuse_1573;"

PTX_SCALAR_BYTES = {
    "b8": 1, "u8": 1, "s8": 1,
    "b16": 2, "u16": 2, "s16": 2, "f16": 2, "bf16": 2,
    "b32": 4, "u32": 4, "s32": 4, "f32": 4,
    "b64": 8, "u64": 8, "s64": 8, "f64": 8,
}


def _strip_comments_lex_1723(src: str, preserve_dsm_reuse: bool = False) -> str:
    """Single-pass lexical PTX comment stripper (`#1723`).

    Distinguishes `//` line comments, `/* ... */` single/multi-line block comments,
    and double-quoted strings in exact left-to-right lexical order (so `// /*` does
    not start a block comment and `/* // */` does not swallow the rest of the line).
    When `preserve_dsm_reuse=True`, genuine `// @dsm_buf_reuse` line annotations are
    lowered to `DSM_BUF_REUSE_STMT_TOKEN` (`;`-terminated) at their exact position,
    while commented-out PTX instructions inside `//` or `/* ... */` are stripped.
    """
    out: list[str] = []
    n = len(src)
    i = 0
    while i < n:
        ch = src[i]
        if ch == '"':
            j = i + 1
            while j < n:
                if src[j] == "\\" and j + 1 < n:
                    j += 2
                    continue
                if src[j] == '"':
                    j += 1
                    break
                j += 1
            out.append(src[i:j])
            i = j
            continue
        if ch == "/" and i + 1 < n:
            nxt = src[i + 1]
            if nxt == "/":
                nl = src.find("\n", i + 2)
                end = n if nl < 0 else nl
                comment_span = src[i:end]
                if preserve_dsm_reuse and RE_DSM_BUF_REUSE_TAG.match(comment_span):
                    out.append(f" {DSM_BUF_REUSE_STMT_TOKEN} ")
                else:
                    out.append(" ")
                if nl >= 0:
                    out.append("\n")
                    i = nl + 1
                else:
                    i = n
                continue
            if nxt == "*":
                end = src.find("*/", i + 2)
                if end < 0:
                    if "\n" in src[i + 2 :]:
                        out.append("\n")
                    else:
                        out.append(" ")
                    i = n
                else:
                    out.append("\n" if "\n" in src[i + 2 : end] else " ")
                    i = end + 2
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def _strip_comments(src: str) -> str:
    return _strip_comments_lex_1723(src, preserve_dsm_reuse=False)


def _norm_pred_reg(pred_tok: str) -> str:
    p = pred_tok.strip()
    if p.startswith("@!"):
        return p[2:]
    if p.startswith("@"):
        return p[1:]
    return p


@dataclass
class PtxBasicBlock:
    bid: int
    label: str
    instrs: list[str] = field(default_factory=list)
    # terminator kind: "ret" | "jump" | "branch"
    term_kind: str = "ret"
    succs: list[int] = field(default_factory=list)
    branch_pred: str | None = None
    has_full_cta_barrier: bool = False
    has_named_barrier: bool = False
    predicated_barrier_lines: list[str] = field(default_factory=list)


@dataclass
class PtxCfgAnalysis:
    blocks: list[PtxBasicBlock]
    # Per-block out-taint sets (flow-sensitive: kills stale taint on PTX register reuse!)
    block_tid_out: list[set[str]]
    block_lane_out: list[set[str]]
    block_warp_out: list[set[str]]
    block_elect_out: list[set[str]]
    # Per-block in-taint sets (for instruction-level election checks inside each block)
    block_tid_in: list[set[str]]
    block_elect_in: list[set[str]]
    cta_uniform_blocks: set[int]
    lane_uniform_blocks: set[int]
    # Exact SplitCert data per divergent block: (meet_block, visT, visF)
    cta_splits: dict[int, tuple[int | None, set[int], set[int]]]
    lane_splits: dict[int, tuple[int | None, set[int], set[int]]]
    # Ordered `;`-terminated statements (including `DSM_BUF_REUSE_STMT_TOKEN`, `#1723`)
    dsm_stmts: list[str] = field(default_factory=list)


_PTX_DECL_PREFIXES = (
    ".reg",
    ".param",
    ".shared",
    ".local",
    ".const",
    ".global",
    ".loc",
    ".pragma",
    ".file",
)


def _split_ptx_body_statements_1723(body: str) -> list[str]:
    """Split comment-stripped `.entry` body into ordered PTX labels & `;`-terminated statements (`#1723`)."""
    brace = body.find("{")
    if brace >= 0:
        body = body[brace + 1 :]
    end_brace = body.rfind("}")
    if end_brace >= 0:
        body = body[:end_brace]

    raw_units: list[str] = []
    cur: list[str] = []
    in_str = False
    n = len(body)
    i = 0
    while i < n:
        ch = body[i]
        if in_str:
            cur.append(ch)
            if ch == "\\" and i + 1 < n:
                cur.append(body[i + 1])
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            cur.append(ch)
            i += 1
            continue
        if ch in ("{", "}") and not "".join(cur).strip():
            cur.clear()
            i += 1
            continue
        if ch == "\n":
            probe = "".join(cur).strip()
            if probe.startswith((".loc", ".file")):
                cur.clear()
                i += 1
                continue
            while True:
                m_lbl = RE_PTX_LABEL.match(probe)
                if not m_lbl:
                    break
                lbl, rest = m_lbl.group(1), m_lbl.group(2).strip()
                raw_units.append(f"{lbl}:")
                probe = rest
                if not probe:
                    break
            cur = [probe + " "] if probe else []
            i += 1
            continue
        if ch == ";":
            stmt = " ".join("".join(cur).split())
            cur.clear()
            if stmt:
                raw_units.append(f"{stmt};")
            i += 1
            continue
        cur.append(ch)
        i += 1

    tail = " ".join("".join(cur).split())
    if tail:
        raw_units.append(tail)

    stmts: list[str] = []
    for unit in raw_units:
        line = unit.strip()
        if not line or line in ("{", "}"):
            continue
        if line.endswith(":") and not line.endswith("::"):
            stmts.append(line)
            continue
        while True:
            m_lbl = RE_PTX_LABEL.match(line)
            if not m_lbl:
                break
            lbl, rest = m_lbl.group(1), m_lbl.group(2).strip()
            stmts.append(f"{lbl}:")
            line = rest
            if not line:
                break
        while line.startswith(("{", "}")):
            line = line[1:].strip()
        if not line or line in ("{", "}"):
            continue
        if line.startswith(_PTX_DECL_PREFIXES):
            continue
        stmts.append(line)
    return stmts


def _parse_ptx_statements(raw_body: str, preserve_dsm_reuse: bool = False) -> list[str]:
    """Extract normalized PTX instructions & labels from an `.entry` body (`#1327`, `#1723`)."""
    body = _strip_comments_lex_1723(raw_body, preserve_dsm_reuse=preserve_dsm_reuse)
    return _split_ptx_body_statements_1723(body)


_PTX_BASE_TID_REGS = frozenset({"%tid", "%tid.x", "%tid.y", "%tid.z", "%laneid"})
_PTX_BASE_LANE_REGS = frozenset({"%tid", "%tid.x", "%tid.y", "%tid.z", "%laneid"})
_PTX_NON_DEF_OPS = (
    "st.", "bra", "bar.", "barrier.", "ret", "exit",
    "fence.", "cp.async", "mbarrier.init", "mbarrier.inval", "griddepcontrol",
)


def _parse_def_use(line: str) -> tuple[str, list[str], list[str], str] | None:
    """Parse `(opcode, dst_regs, src_regs, code_without_guard)` for a PTX instruction."""
    if line.endswith(":"):
        return None
    code = re.sub(r"^@!?%[A-Za-z0-9_.$]+\s+", "", line).strip()
    if not code:
        return None
    parts = code.split(None, 1)
    if len(parts) < 2:
        return None
    op, ops_str = parts[0], parts[1].rstrip(";").strip()
    if op.startswith(_PTX_NON_DEF_OPS):
        return None
    dsts: list[str] = []
    srcs: list[str] = []
    if ops_str.startswith("{"):
        close = ops_str.find("}")
        if close > 0:
            dsts = RE_PTX_REG_TOKEN.findall(ops_str[: close + 1])
            srcs = RE_PTX_REG_TOKEN.findall(ops_str[close + 1 :])
    else:
        comma = ops_str.find(",")
        if comma > 0:
            head = ops_str[:comma]
            tail = ops_str[comma + 1 :]
            dsts = RE_PTX_REG_TOKEN.findall(head)
            srcs = RE_PTX_REG_TOKEN.findall(tail)
    if not dsts:
        return None
    return op, dsts, srcs, code


def _step_taint_instr(
    line: str,
    tid_r: set[str],
    lane_r: set[str],
    warp_r: set[str],
    elect_r: set[str],
    pure_lane_r: set[str] | None = None,
) -> None:
    """Apply flow-sensitive transfer function for one PTX instruction (kills stale taint on overwrite!)."""
    parsed = _parse_def_use(line)
    if parsed is None:
        return
    _op, dsts, srcs, code = parsed
    is_predicated = line.lstrip().startswith("@")
    if pure_lane_r is None:
        pure_lane_r = set()

    if RE_PTX_ELECT_SYNC.search(code):
        for d in dsts:
            tid_r.add(d)
            lane_r.add(d)
            elect_r.add(d)
            warp_r.discard(d)
            pure_lane_r.discard(d)
        return

    # Pure lane projection `and.b32 dst, tid, 31` or `bfe.u32 dst, tid, 0, 5` (`lane = tid & 31`)
    m_lm = RE_PTX_LANE_MASK.search(code)
    if m_lm:
        dst_r = m_lm.group(1) or m_lm.group(3)
        src_r = m_lm.group(2) or m_lm.group(4)
        if dst_r and src_r and src_r in tid_r:
            tid_r.add(dst_r)
            lane_r.add(dst_r)
            pure_lane_r.add(dst_r)
            if not is_predicated:
                warp_r.discard(dst_r)
                elect_r.discard(dst_r)
            return

    # Pure warp-ID projection `shr dst, tid, 5` or `div dst, tid, 32`
    m_ws = RE_PTX_WARP_SHIFT.search(code)
    if m_ws:
        dst_r, src_r = m_ws.group(1), m_ws.group(2)
        if src_r in tid_r:
            tid_r.add(dst_r)
            warp_r.add(dst_r)
            if not is_predicated:
                lane_r.discard(dst_r)
                elect_r.discard(dst_r)
                pure_lane_r.discard(dst_r)
            return

    # Warp-aligned `%tid.x` boundary comparison:
    # `tid < 32*k`, `tid >= 32*k`, `tid <= 32*k - 1`, `tid > 32*k - 1` is 100% warp/lane-uniform!
    m_wb = RE_PTX_SETP_WARP_BOUND.search(code)
    if m_wb:
        cmp_op, dst_r, src_r, imm_s = m_wb.group(1), m_wb.group(2), m_wb.group(3), m_wb.group(4)
        imm = int(imm_s)
        is_warp_aligned = (
            (cmp_op in ("lt", "ge") and imm > 0 and imm % 32 == 0)
            or (cmp_op in ("le", "gt") and (imm + 1) % 32 == 0)
        )
        if is_warp_aligned and src_r in tid_r and src_r not in pure_lane_r:
            tid_r.add(dst_r)
            warp_r.add(dst_r)
            if not is_predicated:
                lane_r.discard(dst_r)
                elect_r.discard(dst_r)
                pure_lane_r.discard(dst_r)
            return

    # Full-warp reduction (`vote.sync.{ballot,all,any,uni}` / `redux.sync` with 0xffffffff):
    # Result is always warp-uniform (clears lane_r); if inputs are pure-lane only (independent
    # of warp_id), every warp computes the exact same scalar, so the result is CTA-uniform!
    if RE_PTX_WARP_REDUCE_FULL.search(code):
        src_has_warp_or_raw_tid = any(
            (s in tid_r and s not in pure_lane_r) for s in srcs
        )
        for d in dsts:
            if not is_predicated:
                lane_r.discard(d)
                elect_r.discard(d)
                pure_lane_r.discard(d)
            if src_has_warp_or_raw_tid:
                tid_r.add(d)
                warp_r.add(d)
            elif not is_predicated and d not in _PTX_BASE_TID_REGS:
                tid_r.discard(d)
                warp_r.discard(d)
        return

    has_tid = any(s in tid_r for s in srcs)
    has_lane = any(s in lane_r for s in srcs)
    has_warp = any(s in warp_r for s in srcs)
    has_elect = any(s in elect_r for s in srcs)
    has_non_elect_tid = any((s in tid_r and s not in elect_r) for s in srcs)
    has_pure_lane_only = (
        any(s in pure_lane_r for s in srcs)
        and not any((s in tid_r and s not in pure_lane_r) for s in srcs)
    )

    for d in dsts:
        if has_tid:
            tid_r.add(d)
        elif not is_predicated and d not in _PTX_BASE_TID_REGS:
            tid_r.discard(d)

        if has_lane:
            lane_r.add(d)
            warp_r.discard(d)
        elif has_warp:
            warp_r.add(d)
            if not is_predicated and d not in _PTX_BASE_LANE_REGS:
                lane_r.discard(d)
        elif not is_predicated and d not in _PTX_BASE_LANE_REGS:
            lane_r.discard(d)
            warp_r.discard(d)

        if has_pure_lane_only:
            pure_lane_r.add(d)
        elif not is_predicated and d != "%laneid":
            pure_lane_r.discard(d)

        if has_elect and not has_non_elect_tid:
            elect_r.add(d)
        elif not is_predicated:
            elect_r.discard(d)


def _compute_flow_sensitive_taint(
    blocks: list[PtxBasicBlock],
) -> tuple[list[set[str]], list[set[str]], list[set[str]], list[set[str]], list[set[str]], list[set[str]]]:
    """
    Flow-sensitive forward taint dataflow over `blocks`.
    Accurately kills stale `%tid`/`%laneid` taint when `nvcc` reuses predicate or GPR
    registers across basic blocks (preventing false positives on reused `%p*` registers!).
    """
    n = len(blocks)
    preds: list[list[int]] = [[] for _ in range(n)]
    for b in blocks:
        for s in b.succs:
            if 0 <= s < n:
                preds[s].append(b.bid)

    tid_in: list[set[str]] = [set(_PTX_BASE_TID_REGS) for _ in range(n)]
    lane_in: list[set[str]] = [set(_PTX_BASE_LANE_REGS) for _ in range(n)]
    warp_in: list[set[str]] = [set() for _ in range(n)]
    elect_in: list[set[str]] = [set() for _ in range(n)]
    pure_lane_in: list[set[str]] = [{"%laneid"} for _ in range(n)]

    tid_out: list[set[str]] = [set(_PTX_BASE_TID_REGS) for _ in range(n)]
    lane_out: list[set[str]] = [set(_PTX_BASE_LANE_REGS) for _ in range(n)]
    warp_out: list[set[str]] = [set() for _ in range(n)]
    elect_out: list[set[str]] = [set() for _ in range(n)]
    pure_lane_out: list[set[str]] = [{"%laneid"} for _ in range(n)]

    for _ in range(min(32, n + 4)):
        changed = False
        for bid in range(n):
            if bid == 0 and not preds[0]:
                t_i = set(_PTX_BASE_TID_REGS)
                l_i = set(_PTX_BASE_LANE_REGS)
                w_i: set[str] = set()
                e_i: set[str] = set()
                pl_i: set[str] = {"%laneid"}
            else:
                t_i = set(_PTX_BASE_TID_REGS)
                l_i = set(_PTX_BASE_LANE_REGS)
                w_i = set()
                e_i = set()
                pl_i = {"%laneid"}
                for p in preds[bid]:
                    t_i |= tid_out[p]
                    l_i |= lane_out[p]
                    w_i |= warp_out[p]
                    e_i |= elect_out[p]
                    pl_i |= pure_lane_out[p]
                w_i -= l_i

            tid_in[bid] = set(t_i)
            lane_in[bid] = set(l_i)
            warp_in[bid] = set(w_i)
            elect_in[bid] = set(e_i)
            pure_lane_in[bid] = set(pl_i)

            t_o = set(t_i)
            l_o = set(l_i)
            w_o = set(w_i)
            e_o = set(e_i)
            pl_o = set(pl_i)
            for line in blocks[bid].instrs:
                _step_taint_instr(line, t_o, l_o, w_o, e_o, pl_o)

            if (
                t_o != tid_out[bid]
                or l_o != lane_out[bid]
                or w_o != warp_out[bid]
                or e_o != elect_out[bid]
                or pl_o != pure_lane_out[bid]
            ):
                tid_out[bid] = t_o
                lane_out[bid] = l_o
                warp_out[bid] = w_o
                elect_out[bid] = e_o
                pure_lane_out[bid] = pl_o
                changed = True
        if not changed:
            break

    return tid_in, elect_in, tid_out, lane_out, warp_out, elect_out


def _build_ptx_cfg_blocks(stmts: list[str]) -> list[PtxBasicBlock]:
    """Construct basic blocks (`PtxBasicBlock`) from normalized PTX statements."""
    if not stmts:
        return [PtxBasicBlock(bid=0, label="$entry", term_kind="ret", succs=[])]

    raw_blocks: list[tuple[str, list[str]]] = []
    cur_label = "$entry"
    cur_instrs: list[str] = []

    def flush(next_label: str) -> None:
        nonlocal cur_label, cur_instrs
        if cur_instrs or not raw_blocks:
            raw_blocks.append((cur_label, cur_instrs))
        cur_label = next_label
        cur_instrs = []

    for idx, st in enumerate(stmts):
        if st.endswith(":"):
            lbl = st[:-1]
            if cur_instrs:
                flush(lbl)
            else:
                cur_label = lbl
            continue
        cur_instrs.append(st)
        if RE_PTX_BRA.match(st) or RE_PTX_RET.match(st):
            flush(f"$fall_{idx + 1}")

    if cur_instrs or not raw_blocks:
        raw_blocks.append((cur_label, cur_instrs))

    label_to_bid: dict[str, int] = {}
    for bid, (lbl, _) in enumerate(raw_blocks):
        label_to_bid[lbl] = bid

    blocks: list[PtxBasicBlock] = []
    n = len(raw_blocks)
    for bid, (lbl, instrs) in enumerate(raw_blocks):
        blk = PtxBasicBlock(bid=bid, label=lbl, instrs=instrs)
        for line in instrs:
            m_full = RE_PTX_BAR_FULL_CTA.match(line)
            if m_full:
                blk.has_full_cta_barrier = True
                if m_full.group(1) is not None:
                    blk.predicated_barrier_lines.append(line)
            else:
                m_named = RE_PTX_BAR_NAMED.match(line)
                if m_named:
                    blk.has_named_barrier = True
                    if m_named.group(1) is not None:
                        blk.predicated_barrier_lines.append(line)

        last = instrs[-1] if instrs else ""
        m_bra = RE_PTX_BRA.match(last)
        m_ret = RE_PTX_RET.match(last)
        if m_bra:
            pred_tok, target_lbl = m_bra.group(1), m_bra.group(2)
            t_bid = label_to_bid.get(target_lbl)
            if pred_tok is None:
                blk.term_kind = "jump"
                blk.succs = [t_bid] if t_bid is not None else []
            else:
                blk.term_kind = "branch"
                blk.branch_pred = _norm_pred_reg(pred_tok)
                f_bid = bid + 1 if bid + 1 < n else None
                succs: list[int] = []
                if t_bid is not None:
                    succs.append(t_bid)
                if f_bid is not None:
                    succs.append(f_bid)
                blk.succs = succs
        elif m_ret:
            pred_tok = m_ret.group(1)
            if pred_tok is None:
                blk.term_kind = "ret"
                blk.succs = []
            else:
                # Predicated `@%p ret;` models a divergent/conditional early exit:
                # represent as a branch to virtual exit (`None`) vs fallthrough.
                blk.term_kind = "branch"
                blk.branch_pred = _norm_pred_reg(pred_tok)
                f_bid = bid + 1 if bid + 1 < n else None
                blk.succs = [-1] + ([f_bid] if f_bid is not None else [])
        else:
            if bid + 1 < n:
                blk.term_kind = "jump"
                blk.succs = [bid + 1]
            else:
                blk.term_kind = "ret"
                blk.succs = []
        blocks.append(blk)

    return blocks


def _compute_post_dominators(blocks: list[PtxBasicBlock]) -> dict[int, int | None]:
    """
    Compute immediate post-dominator `ipdom[b]` for every basic block `b` in `blocks`
    using a virtual exit node `EXIT = len(blocks)`.
    Returns `ipdom[b] = m` (`0 <= m < len(blocks)`) or `None` if `ipdom[b] == EXIT`.
    """
    n = len(blocks)
    exit_id = n
    # Build successor map where exit-capable blocks link to `exit_id`
    succs: list[list[int]] = [[] for _ in range(n + 1)]
    for b in blocks:
        if not b.succs:
            succs[b.bid] = [exit_id]
        else:
            mapped = [exit_id if s < 0 else s for s in b.succs]
            succs[b.bid] = mapped

    # Compute post-dominator sets on reachable-to-exit subgraph (fast iterative dataflow)
    all_nodes = set(range(n + 1))
    pdom: list[set[int]] = [set(all_nodes) for _ in range(n + 1)]
    pdom[exit_id] = {exit_id}

    for _ in range(n + 2):
        changed = False
        for bid in range(n - 1, -1, -1):
            ss = succs[bid]
            if not ss:
                new_set = {bid, exit_id}
            else:
                inter = set(pdom[ss[0]])
                for s in ss[1:]:
                    inter &= pdom[s]
                new_set = inter | {bid}
            if new_set != pdom[bid]:
                pdom[bid] = new_set
                changed = True
        if not changed:
            break

    # Immediate post-dominator: strict post-dominator `d` of `b` with largest |pdom[d]|
    # (equivalently `pdom[d] == pdom[b] - {b}`)
    ipdom: dict[int, int | None] = {}
    for bid in range(n):
        strict = pdom[bid] - {bid}
        best: int | None = None
        best_size = -1
        for d in strict:
            if len(pdom[d]) > best_size:
                best_size = len(pdom[d])
                best = d
        ipdom[bid] = None if (best is None or best == exit_id) else best
    return ipdom


def _collect_arm_blocks(
    blocks: list[PtxBasicBlock],
    start: int,
    meet: int | None,
) -> tuple[set[int], bool]:
    """DFS from `start` stopping at `meet`; returns `(visited_blocks, hit_early_ret)`."""
    if start < 0:
        return set(), True
    if meet is not None and start == meet:
        return set(), False
    vis: set[int] = set()
    stack = [start]
    hit_ret = False
    while stack:
        cur = stack.pop()
        if cur < 0:
            hit_ret = True
            continue
        if meet is not None and cur == meet:
            continue
        if cur in vis or cur >= len(blocks):
            continue
        vis.add(cur)
        blk = blocks[cur]
        if blk.term_kind == "ret" or not blk.succs:
            hit_ret = True
        for s in blk.succs:
            if s < 0:
                hit_ret = True
            elif meet is None or s != meet:
                if s not in vis:
                    stack.append(s)
    return vis, hit_ret


def _uniform_reachable_nodes(
    blocks: list[PtxBasicBlock],
    ipdom: dict[int, int | None],
    block_div_out: list[set[str]],
    start: int,
    stop: int | None,
) -> set[int]:
    """
    Collect blocks reachable from `start` (stopping at `stop`) while traversing
    `jump`, non-divergent (`branchUniform`) edges, and post-dominator reconvergence
    steps (`cur -> ipdom[cur]` when neither inner arm hits `ret`).
    Used to identify exact reconvergence points across `nvcc -O3` jump-threaded
    CTA-uniform branches (`if (tid < 128) {...} if (uniform_flag) { bar.sync 0; }`).
    """
    if start < 0:
        return set()
    vis: set[int] = set()
    stack = [start]
    while stack:
        cur = stack.pop()
        if cur < 0 or cur >= len(blocks) or cur in vis:
            continue
        vis.add(cur)
        if stop is not None and cur == stop:
            continue
        blk = blocks[cur]
        if blk.term_kind == "jump":
            for s in blk.succs:
                if 0 <= s < len(blocks) and s not in vis:
                    stack.append(s)
        elif blk.term_kind == "branch":
            is_div = blk.branch_pred is not None and blk.branch_pred in block_div_out[cur]
            if not is_div:
                for s in blk.succs:
                    if 0 <= s < len(blocks) and s not in vis:
                        stack.append(s)
            else:
                inner_meet = ipdom.get(cur)
                if inner_meet is not None and inner_meet not in vis:
                    it_succ = blk.succs[0] if len(blk.succs) >= 1 else -1
                    if_succ = blk.succs[1] if len(blk.succs) >= 2 else -1
                    _, ret_it = _collect_arm_blocks(blocks, it_succ, inner_meet)
                    _, ret_if = _collect_arm_blocks(blocks, if_succ, inner_meet)
                    if not ret_it and not ret_if:
                        stack.append(inner_meet)
    return vis


def _run_split_assign_meet(
    blocks: list[PtxBasicBlock],
    ipdom: dict[int, int | None],
    block_div_out: list[set[str]],
) -> tuple[set[int], dict[int, tuple[int | None, set[int], set[int]]]]:
    """
    Execute the exact `Split -> Assign -> Meet` algorithm mirrored in
    `PtxCfgUniformityWhnf1327.lean::verifyPtxCfgUniformity`:
      - Starts with `entry = 0` uniform.
      - Propagates uniformity across `jump` and uniform `branch` edges.
      - At a divergent `branch` (`branch_pred in block_div_out[bid]`):
        computes `meet = ipdom[b]`, `visT`, `visF`. Marks `meet` uniform when
        neither arm hits a divergent early `ret`.
      - Also recognizes `nvcc -O3` jump-threaded CTA-uniform reconvergence points:
        blocks `m ∈ vis_t ∩ vis_f` reachable from BOTH arms along purely uniform
        (`jump` / `branchUniform`) edges, where both arms test the same post-diamond
        uniform guard before `bar.sync`.
    """
    uniform: set[int] = set()
    splits: dict[int, tuple[int | None, set[int], set[int]]] = {}
    if not blocks:
        return uniform, splits

    worklist = [0]
    uniform.add(0)
    while worklist:
        bid = worklist.pop()
        blk = blocks[bid]
        if blk.term_kind == "jump":
            for s in blk.succs:
                if s >= 0 and s not in uniform:
                    uniform.add(s)
                    worklist.append(s)
        elif blk.term_kind == "branch":
            is_div = blk.branch_pred is not None and blk.branch_pred in block_div_out[bid]
            if not is_div:
                for s in blk.succs:
                    if s >= 0 and s not in uniform:
                        uniform.add(s)
                        worklist.append(s)
            else:
                meet = ipdom.get(bid)
                t_succ = blk.succs[0] if len(blk.succs) >= 1 else -1
                f_succ = blk.succs[1] if len(blk.succs) >= 2 else -1
                vis_t, ret_t = _collect_arm_blocks(blocks, t_succ, meet)
                vis_f, ret_f = _collect_arm_blocks(blocks, f_succ, meet)
                # Mirror Lean `checkDivergentArmBlock`: if an arm hits `ret`,
                # `meet` cannot be certified as a post-dominator reconvergence point.
                eff_meet = None if (ret_t or ret_f) else meet
                if eff_meet is None:
                    vis_t, _ = _collect_arm_blocks(blocks, t_succ, None)
                    vis_f, _ = _collect_arm_blocks(blocks, f_succ, None)
                # Jump-threaded uniform reconvergence: if both arms converge at a shared
                # block `m` along purely non-divergent edges (e.g. duplicated `if (out_xq != nullptr)`),
                # then all threads in the CTA converge at `m` whenever the uniform guard holds.
                u_t = _uniform_reachable_nodes(blocks, ipdom, block_div_out, t_succ, eff_meet)
                u_f = _uniform_reachable_nodes(blocks, ipdom, block_div_out, f_succ, eff_meet)
                shared_reconv = (u_t & u_f) - ({eff_meet} if eff_meet is not None else set())
                splits[bid] = (eff_meet, vis_t - shared_reconv, vis_f - shared_reconv)
                if eff_meet is not None and eff_meet not in uniform:
                    uniform.add(eff_meet)
                    worklist.append(eff_meet)
                for m in shared_reconv:
                    if m not in uniform:
                        uniform.add(m)
                        worklist.append(m)

    return uniform, splits


def analyze_ptx_cfg_1327(raw_body: str) -> PtxCfgAnalysis:
    dsm_stmts = _parse_ptx_statements(raw_body, preserve_dsm_reuse=True)
    stmts = [s for s in dsm_stmts if s != DSM_BUF_REUSE_STMT_TOKEN]
    blocks = _build_ptx_cfg_blocks(stmts)
    tid_in, elect_in, tid_out, lane_out, warp_out, elect_out = _compute_flow_sensitive_taint(blocks)
    ipdom = _compute_post_dominators(blocks)
    cta_uniform, cta_splits = _run_split_assign_meet(blocks, ipdom, tid_out)
    lane_uniform, lane_splits = _run_split_assign_meet(blocks, ipdom, lane_out)
    return PtxCfgAnalysis(
        blocks=blocks,
        block_tid_out=tid_out,
        block_lane_out=lane_out,
        block_warp_out=warp_out,
        block_elect_out=elect_out,
        block_tid_in=tid_in,
        block_elect_in=elect_in,
        cta_uniform_blocks=cta_uniform,
        lane_uniform_blocks=lane_uniform,
        cta_splits=cta_splits,
        lane_splits=lane_splits,
        dsm_stmts=dsm_stmts,
    )


def audit_ptx_cfg_uniformity_1327(
    loc: str, raw_body: str, analysis: PtxCfgAnalysis | None = None
) -> list[str]:
    """
    Audit expanded-PTX CFG CTA uniformity (`Split -> Assign -> Meet`, `#1327`,
    mirrors `PtxCfgUniformityWhnf1327.lean::verifyPtxCfgUniformity`):
      1. Predicated `bar.sync` / `barrier.sync` (`@%p bar.sync ...`) is rejected.
      2. Full-CTA `bar.sync 0;` must reside in a CTA-uniform block (not inside a
         `%tid`/`%laneid`-divergent branch or after a divergent early `ret`).
      3. Named barriers `bar.sync N, M;` must reside in a lane-uniform block
         (prevents `named-barrier-aligned-under-divergent-rendezvous` while allowing
         warp-uniform `warp_id = tid >> 5` warp-group partitioning).
    """
    violations: list[str] = []
    cfg = analysis if analysis is not None else analyze_ptx_cfg_1327(raw_body)
    for blk in cfg.blocks:
        for pline in blk.predicated_barrier_lines:
            violations.append(
                f"{loc}: PTX CFG uniformity violation: predicated barrier `{pline}` in block {blk.label} (#1327)"
            )
        if blk.has_full_cta_barrier and blk.bid not in cfg.cta_uniform_blocks:
            violations.append(
                f"{loc}: PTX CFG CTA-uniformity violation: full-CTA `bar.sync 0` in non-uniform block "
                f"`{blk.label}` (divergent branch or divergent early return before barrier, #1327)"
            )
        if blk.has_named_barrier and blk.bid not in cfg.lane_uniform_blocks:
            violations.append(
                f"{loc}: PTX CFG named-barrier divergent rendezvous in lane-divergent block "
                f"`{blk.label}` (#1326, #1327)"
            )
    return violations


# ============================================================================
# Issue #1326: Blackwell PTX Sync Contracts
# ============================================================================

def audit_ptx_pdl_wait_1326(loc: str, raw_body: str) -> list[str]:
    """
    Audit Blackwell PDL `griddepcontrol.wait` ordering (`#1326`, mirrors
    `PtxSyncContracts1326.lean::pdlOrderedTrace`):
      1. Rejects predicated `griddepcontrol.wait`.
      2. Rejects any `ld.global` of a dependent prior-kernel output pointer
         (`@pdl_dep_param`, `@pdl_dep_ptr`, or any `ld.global` under `@pdl_strict_no_pre_wait_ldg`)
         issued before `griddepcontrol.wait`.
      3. Permits pre-wait immutable weight/constant prefetch (`ld.global.nc` / non-dependent ptrs).
    """
    violations: list[str] = []
    has_pdl_wait = bool(RE_PDL_WAIT.search(raw_body))
    dep_params = set(RE_PDL_DEP_PARAM.findall(raw_body))
    dep_ptrs = set(RE_PDL_DEP_PTR.findall(raw_body))
    strict_mode = bool(RE_PDL_STRICT.search(raw_body))
    if not has_pdl_wait and not dep_params and not dep_ptrs and not strict_mode:
        return violations

    stmts = _parse_ptx_statements(raw_body)
    tainted_ptrs: set[str] = set(dep_ptrs)
    wait_seen = False

    for line in stmts:
        if line.endswith(":"):
            continue
        m_pw = RE_PDL_WAIT.search(line)
        if m_pw:
            if m_pw.group(1) is not None:
                violations.append(
                    f"{loc}: PDL violation: predicated `griddepcontrol.wait` (`{line}`) is non-uniform (#1326)"
                )
            wait_seen = True
            continue

        m_lp = RE_LD_PARAM_PTR.search(line)
        if m_lp:
            reg, pname = m_lp.group(1), m_lp.group(2)
            if pname in dep_params:
                tainted_ptrs.add(reg)
            continue

        m_prop = RE_PTR_PROP.search(line)
        if m_prop:
            dst, rhs = m_prop.group(1), m_prop.group(2)
            rhs_regs = RE_PTX_REG_TOKEN.findall(rhs)
            if any(r in tainted_ptrs for r in rhs_regs):
                tainted_ptrs.add(dst)

        if not wait_seen:
            m_ldg = RE_LD_GLOBAL.search(line)
            if m_ldg:
                mods = m_ldg.group(2) or ""
                addr_expr = m_ldg.group(3)
                addr_regs = RE_PTX_REG_TOKEN.findall(addr_expr)
                is_dep = any(r in tainted_ptrs for r in addr_regs)
                if is_dep or (strict_mode and ".nc" not in mods):
                    violations.append(
                        f"{loc}: PDL ordering violation: dependent global read `{line}` issued before `griddepcontrol.wait` (#1326)"
                    )

    return violations


def audit_ptx_proxy_fence_1326(
    loc: str, raw_body: str, analysis: PtxCfgAnalysis | None = None
) -> list[str]:
    """
    Audit Generic <-> Async proxy coherence (`fence.proxy.async.shared::cta`, `#1326`,
    mirrors `PtxSyncContracts1326.lean::proxyCoherentTrace`):
      1. Rejects `fence.proxy.async` executed inside a predicated instruction or
         non-CTA-uniform (e.g. single elected thread) CFG block.
      2. Rejects generic `st.shared` -> async TMA store (`cp.async.bulk*.global.shared`)
         without an intervening CTA-wide `fence.proxy.async`.
      3. Rejects async TMA load (`cp.async.bulk*.shared*.global`) -> generic SMEM/MMA
         consumption when neither `mbarrier::complete_tx::bytes` nor `fence.proxy.async`
         mediates proxy coherence, or when `@tma_reuse_check` detects TMA buffer reuse
         without a consumer proxy fence.
    """
    violations: list[str] = []
    if "cp.async.bulk" not in raw_body and "fence.proxy.async" not in raw_body:
        return violations

    cfg = analysis if analysis is not None else analyze_ptx_cfg_1327(raw_body)
    tma_reuse_check = bool(RE_TMA_REUSE_CHECK.search(raw_body))

    generic_dirty = False
    async_dirty = False
    tma_load_consumed_generic = False

    for blk in cfg.blocks:
        is_cta_uniform = blk.bid in cfg.cta_uniform_blocks
        for line in blk.instrs:
            m_fp = RE_FENCE_PROXY_ASYNC.search(line)
            if m_fp:
                if m_fp.group(1) is not None or not is_cta_uniform:
                    violations.append(
                        f"{loc}: proxy fence violation: `fence.proxy.async` executed only in elected/non-uniform "
                        f"thread scope in block `{blk.label}` (`{line}`, #1326)"
                    )
                else:
                    generic_dirty = False
                    async_dirty = False
                    tma_load_consumed_generic = False
                continue

            m_bulk = RE_CP_ASYNC_BULK_LINE.search(line)
            if m_bulk:
                opcode = m_bulk.group(2)
                is_tma_store = ".global.shared" in opcode
                is_tma_load = ".shared" in opcode and ".global" in opcode and not is_tma_store
                if is_tma_store:
                    if generic_dirty:
                        violations.append(
                            f"{loc}: proxy coherence violation: generic `st.shared` -> TMA store `{opcode}` "
                            f"without CTA-wide `fence.proxy.async.shared::cta` (#1326)"
                        )
                elif is_tma_load:
                    if generic_dirty:
                        violations.append(
                            f"{loc}: proxy coherence violation: generic `st.shared` -> TMA load `{opcode}` "
                            f"without CTA-wide `fence.proxy.async.shared::cta` (#1326)"
                        )
                    if tma_reuse_check and tma_load_consumed_generic:
                        violations.append(
                            f"{loc}: proxy coherence violation: TMA buffer reuse `{opcode}` after generic "
                            f"consumption without consumer `fence.proxy.async.shared::cta` (#1326)"
                        )
                    if "mbarrier::complete_tx::bytes" not in opcode:
                        async_dirty = True
                continue

            if RE_ST_SHARED_ANY.search(line):
                if async_dirty:
                    violations.append(
                        f"{loc}: proxy coherence violation: generic `st.shared` after async bulk load "
                        f"without `fence.proxy.async.shared::cta` (#1326)"
                    )
                generic_dirty = True
                continue

            if RE_LD_SHARED_ANY.search(line) or RE_MMA_SYNC_LINE.search(line):
                if async_dirty:
                    violations.append(
                        f"{loc}: proxy coherence violation: generic SMEM/MMA consumer `{line}` after "
                        f"async bulk load without `fence.proxy.async.shared::cta` (#1326)"
                    )
                tma_load_consumed_generic = True

    return violations


def audit_ptx_mbar_election_1326(
    loc: str, raw_body: str, analysis: PtxCfgAnalysis | None = None
) -> list[str]:
    """
    Audit single-thread election & `mbarrier` lifecycle (`#1326`, mirrors
    `PtxSyncContracts1326.lean::mbarLifecycleValid`):
      1. Rejects `mbarrier.init` re-initializing an already-active barrier address
         without an intervening `mbarrier.inval`.
      2. Rejects unguarded (all-thread) `mbarrier.init` or `cp.async.bulk`
         (`bulk-copy-issued-by-every-thread`).
      3. Rejects `mbarrier.init` or `cp.async.bulk` guarded solely by `elect.sync`
         without warp-0 / `%tid` narrowing (`mbarrier-init-under-elect-in-every-warp`).
    """
    violations: list[str] = []
    if "mbarrier.init" not in raw_body and "cp.async.bulk" not in raw_body:
        return violations

    cfg = analysis if analysis is not None else analyze_ptx_cfg_1327(raw_body)

    # Identify blocks that are strictly inside a warp-narrowed (`tid_regs - elect_only_regs`) guard
    # vs blocks guarded ONLY by `elect.sync` (every-warp election).
    elect_only_blocks: set[int] = set()
    single_thread_blocks: set[int] = set()
    for b_id, (_meet, vis_t, vis_f) in cfg.cta_splits.items():
        b_pred = cfg.blocks[b_id].branch_pred
        arm_union = vis_t | vis_f
        if b_pred is not None and b_pred in cfg.block_elect_out[b_id]:
            elect_only_blocks |= arm_union
        else:
            single_thread_blocks |= arm_union

    active_mbars: set[str] = set()
    for blk in cfg.blocks:
        in_single_thread_blk = blk.bid in single_thread_blocks
        in_elect_only_blk = (blk.bid in elect_only_blocks) and not in_single_thread_blk
        cur_tid = set(cfg.block_tid_in[blk.bid])
        cur_lane = set(_PTX_BASE_LANE_REGS)
        cur_warp: set[str] = set()
        cur_elect = set(cfg.block_elect_in[blk.bid])
        for line in blk.instrs:
            m_inval = RE_MBAR_INVAL_OP.search(line)
            if m_inval:
                addr = re.sub(r"\s+", "", m_inval.group(2))
                active_mbars.discard(addr)
                continue

            m_init = RE_MBAR_INIT_OP.search(line)
            if m_init:
                pred_tok = m_init.group(1)
                addr = re.sub(r"\s+", "", m_init.group(2))
                if addr in active_mbars:
                    violations.append(
                        f"{loc}: mbarrier lifecycle violation: `mbarrier.init [{addr}]` re-initialized "
                        f"without intervening `mbarrier.inval` (#1326)"
                    )
                active_mbars.add(addr)

                pred_reg = _norm_pred_reg(pred_tok) if pred_tok else None
                pred_is_elect_only = pred_reg is not None and pred_reg in cur_elect
                pred_is_single = pred_reg is not None and pred_reg in cur_tid and not pred_is_elect_only
                if not in_single_thread_blk and not pred_is_single:
                    if in_elect_only_blk or pred_is_elect_only:
                        violations.append(
                            f"{loc}: mbarrier election violation: `mbarrier.init [{addr}]` guarded only by "
                            f"`elect.sync` (executes in every warp; requires single CTA thread, #1326)"
                        )
                    else:
                        violations.append(
                            f"{loc}: mbarrier election violation: unguarded `mbarrier.init [{addr}]` "
                            f"issued by every thread in block `{blk.label}` (#1326)"
                        )
                continue

            m_bulk = RE_CP_ASYNC_BULK_LINE.search(line)
            if m_bulk:
                pred_tok = m_bulk.group(1)
                opcode = m_bulk.group(2)
                pred_reg = _norm_pred_reg(pred_tok) if pred_tok else None
                pred_is_elect_only = pred_reg is not None and pred_reg in cur_elect
                pred_is_single = pred_reg is not None and pred_reg in cur_tid and not pred_is_elect_only
                if not in_single_thread_blk and not pred_is_single:
                    if in_elect_only_blk or pred_is_elect_only:
                        violations.append(
                            f"{loc}: bulk-copy election violation: `{opcode}` guarded only by `elect.sync` "
                            f"(executes in every warp; requires single CTA thread, #1326)"
                        )
                    else:
                        violations.append(
                            f"{loc}: bulk-copy election violation: unguarded `{opcode}` issued by every "
                            f"thread in block `{blk.label}` (#1326)"
                        )
                continue

            _step_taint_instr(line, cur_tid, cur_lane, cur_warp, cur_elect)

    return violations


def audit_ptx_atomic_scope_1326(loc: str, raw_body: str) -> list[str]:
    """
    Audit PTX ISA §8.4 `morallyStrongAtomic` scope & mixed atomic/non-atomic shared races
    (`#1326`, mirrors `PtxSyncContracts1326.lean::memoryAccessPairRaceFree`):
      1. Rejects `.cta`-scoped global atomics (`atom.cta.global` / `red.cta.global`).
      2. Rejects overlapping atomic (`atom.shared` / `red.shared`) + non-atomic
         (`st.shared` / `ld.shared`) accesses by distinct writers on the same static
         `.shared` symbol within the same barrier phase.
    """
    violations: list[str] = []
    body = _strip_comments(raw_body)
    for m in RE_ATOM_GLOBAL_CTA.finditer(body):
        violations.append(
            f"{loc}: PTX ISA §8.4 atomic scope violation: `{m.group(0)}` uses `.cta` scope on `.global` "
            f"memory (cannot be morally strong across CTAs; use `.gpu` or `.sys`, #1326)"
        )

    # Same-phase static `.shared` mixed atomic vs non-atomic race check
    if "atom." not in body and "red." not in body:
        return violations

    phase_id = 0
    pending_writer: str | None = None
    # (phase_id, sym, writer, off, sz, is_write, is_atomic)
    accesses: list[tuple[int, str, str, int, int, bool, bool]] = []

    for line in raw_body.splitlines():
        w_m = RE_MAP_WRITER_TAG.search(line)
        if w_m:
            pending_writer = w_m.group(1)
        code = RE_PTX_COMMENT_LINE.sub("", line).strip()
        if not code:
            continue
        if RE_PHASE_BARRIER.search(code):
            phase_id += 1
            pending_writer = None
            continue

        matched: tuple[str, str, int, int, bool, bool] | None = None
        m_at = RE_ATOM_SHARED_SYM.search(code)
        if m_at:
            pred, _op, m1, m2, sym, off_s = m_at.groups()
            mods = f"{m1}{m2}"
            sz = 8 if any(t in mods for t in (".b64", ".u64", ".s64", ".f64")) else 4
            off = int(off_s) if off_s else 0
            writer = pending_writer or (pred if pred else "uniform")
            matched = (sym, writer, off, sz, True, True)
        else:
            m_st = RE_ST_SHARED_SYM.search(code)
            if m_st:
                pred, vec, scalar, sym, off_s = m_st.groups()
                sz = (2 if vec == "v2" else 4 if vec == "v4" else 1) * PTX_SCALAR_BYTES.get(scalar, 4)
                off = int(off_s) if off_s else 0
                writer = pending_writer or (pred if pred else "uniform")
                matched = (sym, writer, off, sz, True, False)
            else:
                m_ld = RE_LD_SHARED_SYM.search(code)
                if m_ld:
                    pred, vec, scalar, sym, off_s = m_ld.groups()
                    sz = (2 if vec == "v2" else 4 if vec == "v4" else 1) * PTX_SCALAR_BYTES.get(scalar, 4)
                    off = int(off_s) if off_s else 0
                    writer = pending_writer or (pred if pred else "uniform")
                    matched = (sym, writer, off, sz, False, False)

        if matched is not None:
            sym, writer, off, sz, is_write, is_atomic = matched
            pending_writer = None
            for p_ph, p_sym, p_w, p_off, p_sz, p_wr, p_at in accesses:
                if p_ph == phase_id and p_sym == sym and p_w != writer:
                    if (is_write or p_wr) and (off < p_off + p_sz and p_off < off + sz):
                        if is_atomic != p_at:
                            violations.append(
                                f"{loc}: PTX ISA §8.4 mixed atomic/non-atomic SMEM race (phase={phase_id}, "
                                f"sym=`{sym}`): writer `{p_w}` (atomic={p_at}) overlaps writer `{writer}` "
                                f"(atomic={is_atomic}) without intervening barrier (#1326)"
                            )
            accesses.append((phase_id, sym, writer, off, sz, is_write, is_atomic))

    return violations


def audit_ptx_cluster_dsm_sync_1573(
    loc: str, raw_body: str, analysis: PtxCfgAnalysis | None = None
) -> list[str]:
    """Audit inter-SM narrow PTX fence (`sync_restrict::shared::cta.cluster`) scope &
    DSM buffer reuse contracts (`#1573`, `#1723`, mirroring `ClusterSyncContracts.lean`)."""
    violations: list[str] = []
    # Fast path: only engage when the entry mentions cluster DSM primitives or barriers/fences.
    if not (
        RE_CLUSTER_NARROW_FENCE.search(raw_body)
        or RE_REMOTE_DSM_WRITE.search(raw_body)
        or RE_CLUSTER_ARRIVE.search(raw_body)
        or RE_DSM_BUF_REUSE_TAG.search(raw_body)
    ):
        return violations

    stmts = (
        analysis.dsm_stmts
        if (analysis is not None and analysis.dsm_stmts)
        else _parse_ptx_statements(raw_body, preserve_dsm_reuse=True)
    )

    pending_remote_dsm_write = False
    dsm_buffer_in_flight = False
    saw_narrow_fence_with_remote = False

    for code in stmts:
        if code == DSM_BUF_REUSE_STMT_TOKEN:
            if dsm_buffer_in_flight:
                violations.append(
                    f"{loc}: DSM buffer reuse before consumer `barrier.cluster.wait` completion ack (#1573)"
                )
            continue

        if not code or code.endswith(":"):
            continue

        if RE_REMOTE_DSM_WRITE.search(code):
            if dsm_buffer_in_flight:
                violations.append(
                    f"{loc}: remote DSM write overwrites in-flight cluster buffer before `barrier.cluster.wait` (#1573)"
                )
            pending_remote_dsm_write = True
        elif RE_LOCAL_SHARED_CTA_WRITE.search(code):
            if dsm_buffer_in_flight:
                violations.append(
                    f"{loc}: local `shared::cta` write overwrites in-flight cluster buffer before `barrier.cluster.wait` (#1573)"
                )
        elif RE_CLUSTER_FULL_FENCE.search(code):
            pending_remote_dsm_write = False
            saw_narrow_fence_with_remote = False
        elif RE_CLUSTER_NARROW_FENCE.search(code):
            # Narrow CTA-only fence orders `shared::cta` ONLY; `pending_remote_dsm_write` stays true.
            if pending_remote_dsm_write:
                saw_narrow_fence_with_remote = True
        elif RE_CLUSTER_ARRIVE.search(code):
            if pending_remote_dsm_write:
                if saw_narrow_fence_with_remote:
                    violations.append(
                        f"{loc}: narrow `fence.release.sync_restrict::shared::cta.cluster` does not order "
                        f"remote `shared::cluster` DSM writes before `barrier.cluster.arrive` (#1573)"
                    )
                else:
                    violations.append(
                        f"{loc}: remote `shared::cluster` DSM write reaches `barrier.cluster.arrive` without "
                        f"full `fence.release.cluster` (#1573)"
                    )
            else:
                dsm_buffer_in_flight = True
        elif RE_CLUSTER_WAIT.search(code):
            dsm_buffer_in_flight = False

    return violations


def audit_ptx_entry_1326_1327(loc: str, raw_body: str) -> list[str]:
    """Run all `#1326` (sync/proxy/PDL/mbarrier/atomic), `#1327` (PTX CFG uniformity),
    and `#1573`/`#1723` (cluster narrow fence & DSM buffer reuse) audits."""
    analysis = analyze_ptx_cfg_1327(raw_body)
    violations: list[str] = []
    violations.extend(audit_ptx_pdl_wait_1326(loc, raw_body))
    violations.extend(audit_ptx_proxy_fence_1326(loc, raw_body, analysis))
    violations.extend(audit_ptx_mbar_election_1326(loc, raw_body, analysis))
    violations.extend(audit_ptx_atomic_scope_1326(loc, raw_body))
    violations.extend(audit_ptx_cfg_uniformity_1327(loc, raw_body, analysis))
    violations.extend(audit_ptx_cluster_dsm_sync_1573(loc, raw_body, analysis))
    return violations


# ============================================================================
# Self-Test Suite (#1326 & #1327 Red->Green Bad/Fixed Mutation Pairs)
# ============================================================================

def run_self_test_1326_1327() -> int:
    """Verify 100% pass on clean fixtures and 100% kill rate on all #1326 & #1327 mutants."""
    clean_cases: list[tuple[str, str]] = [
        (
            "clean_pdl_overlap_1326.ptx",
            """
            .version 8.7
            .target sm_120a
            .address_size 64
            // @pdl_dep_param = p_dep
            .visible .entry k_pdl_clean(.param .u64 p_weights, .param .u64 p_dep) {
                .reg .u64 %rd<4>;
                .reg .f32 %f<4>;
                ld.param.u64 %rd1, [p_weights];
                ld.param.u64 %rd2, [p_dep];
                ld.global.nc.f32 %f1, [%rd1];
                griddepcontrol.wait;
                ld.global.f32 %f2, [%rd2];
                ret;
            }
            """,
        ),
        (
            "clean_tma_store_proxy_1326.ptx",
            """
            .version 8.7
            .target sm_120a
            .address_size 64
            .visible .entry k_tma_store_clean(.param .u64 g_out) {
                .reg .u32 %r<4>;
                .reg .u64 %rd<2>;
                .reg .pred %p<2>;
                .shared .align 16 .b8 smem[4096];
                mov.u32 %r0, %tid.x;
                st.shared.u32 [smem], %r0;
                fence.proxy.async.shared::cta;
                bar.sync 0;
                setp.eq.u32 %p1, %r0, 0;
                @!%p1 bra $L_done;
                cp.async.bulk.global.shared::cta [%rd0], [smem], 4096;
            $L_done:
                ret;
            }
            """,
        ),
        (
            "clean_cluster_narrow_fence_local_cta_1573.ptx",
            """
            .version 8.7
            .target sm_120a
            .address_size 64
            .visible .entry k_cluster_local_ok(.param .u64 g_out) {
                .reg .u32 %r<2>;
                .shared .align 16 .b32 s_buf[32];
                st.shared::cta.u32 [s_buf], %r0;
                fence.release.sync_restrict::shared::cta.cluster;
                barrier.cluster.arrive;
                barrier.cluster.wait;
                // @dsm_buf_reuse
                st.shared::cta.u32 [s_buf], %r1;
                ret;
            }
            """,
        ),
        (
            "clean_cluster_full_fence_remote_dsm_1573.ptx",
            """
            .version 8.7
            .target sm_120a
            .address_size 64
            .visible .entry k_cluster_remote_ok(.param .u64 g_out) {
                .reg .u32 %r<2>;
                .reg .u64 %rd<2>;
                st.shared::cluster.u32 [%rd0], %r0;
                fence.release.cluster;
                barrier.cluster.arrive;
                ld.shared::cluster.u32 %r1, [%rd1];
                barrier.cluster.wait;
                // @dsm_buf_reuse
                ret;
            }
            """,
        ),
        (
            "clean_mbar_lifecycle_1326.ptx",
            """
            .version 8.7
            .target sm_120a
            .address_size 64
            .visible .entry k_mbar_reinit_clean(.param .u64 g_in) {
                .reg .u32 %r<4>;
                .reg .u64 %rd<2>;
                .reg .pred %p<2>;
                .shared .align 8 .b64 mbar;
                .shared .align 16 .b8 smem[4096];
                mov.u32 %r0, %tid.x;
                setp.eq.u32 %p1, %r0, 0;
                @!%p1 bra $L_sync1;
                mbarrier.init.shared.b64 [mbar], 1;
                cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [smem], [%rd0], 4096, [mbar];
            $L_sync1:
                bar.sync 0;
                mbarrier.try_wait.parity.shared.b64 %p0, [mbar], 0;
                bar.sync 0;
                @!%p1 bra $L_done;
                mbarrier.inval.shared.b64 [mbar];
                mbarrier.init.shared.b64 [mbar], 1;
            $L_done:
                ret;
            }
            """,
        ),
        (
            "clean_morally_strong_atomic_1326.ptx",
            """
            .version 8.7
            .target sm_120a
            .address_size 64
            .visible .entry k_atomic_clean(.param .u64 g_out) {
                .reg .u32 %r<4>;
                .reg .u64 %rd<2>;
                .shared .align 4 .b32 s_acc[32];
                // @map_writer = w0
                atom.cta.shared.add.u32 %r1, [s_acc + 0], 1;
                // @map_writer = w1
                atom.cta.shared.add.u32 %r2, [s_acc + 0], 1;
                bar.sync 0;
                // @map_writer = w0
                ld.shared.u32 %r3, [s_acc + 0];
                atom.gpu.global.add.u32 %r1, [%rd0], %r3;
                ret;
            }
            """,
        ),
        (
            "clean_cfg_diamond_and_warp_named_bar_1327.ptx",
            """
            .version 8.7
            .target sm_120a
            .address_size 64
            .visible .entry k_cfg_clean(.param .u32 n) {
                .reg .u32 %r<6>;
                .reg .pred %p<5>;
                mov.u32 %r0, %tid.x;
                setp.lt.u32 %p1, %r0, 64;
                @%p1 bra $L_then;
                add.u32 %r1, %r0, 1;
                bra $L_merge;
            $L_then:
                add.u32 %r1, %r0, 2;
            $L_merge:
                bar.sync 0;
                // Warp-aligned tid < 128 guard for named barrier (lane-uniform)
                setp.ge.u32 %p2, %r0, 128;
                @%p2 bra $L_exit;
                bar.sync 1, 128;
                // Pure-lane ballot reduction is CTA-uniform across all warps
                and.b32 %r3, %r0, 31;
                ld.param.u32 %r4, [n];
                setp.lt.u32 %p3, %r3, %r4;
                mov.u32 %r5, -1;
                vote.sync.ballot.b32 %r2, %p3, %r5;
                setp.eq.u32 %p4, %r2, 0;
                @%p4 bra $L_exit;
                bar.sync 1, 128;
            $L_exit:
                ret;
            }
            """,
        ),
    ]

    for name, src in clean_cases:
        res = audit_ptx_entry_1326_1327(name, src)
        if res:
            print(f"[FAIL] #1326/#1327 clean fixture `{name}` rejected: {res}", file=sys.stderr)
            return 1

    # Synthetic 256-block clean CFG matching `PtxCfgUniformityWhnf1327.lean::mkSyntheticCfg256`
    lines_256 = [
        ".version 8.7",
        ".target sm_120a",
        ".address_size 64",
        ".visible .entry k_cfg_256(.param .u32 n) {",
        "    .reg .u32 %r<4>;",
        "    .reg .pred %p<2>;",
        "    mov.u32 %r0, %tid.x;",
    ]
    for i in range(252):
        lines_256.append(f"$L_B{i}:")
        if i % 32 == 0:
            lines_256.append("    bar.sync 0;")
        lines_256.append(f"    bra $L_B{i + 1};")
    lines_256.extend([
        "$L_B252:",
        "    setp.eq.u32 %p1, %r0, 0;",
        "    @%p1 bra $L_B253;",
        "    bra $L_B254;",
        "$L_B253:",
        "    add.u32 %r1, %r0, 1;",
        "    bra $L_B255;",
        "$L_B254:",
        "    add.u32 %r1, %r0, 2;",
        "    bra $L_B255;",
        "$L_B255:",
        "    bar.sync 0;",
        "    ret;",
        "}",
    ])
    ptx_256 = "\n".join(lines_256)
    res_256 = audit_ptx_entry_1326_1327("clean_cfg_256_1327.ptx", ptx_256)
    if res_256:
        print(f"[FAIL] #1327 256-block clean CFG rejected: {res_256}", file=sys.stderr)
        return 1

    # Negative planted-fault mutants (all MUST be rejected!)
    mutants: list[tuple[str, str, str]] = [
        (
            "pdl_dep_read_before_wait_1326.ptx",
            "PDL ordering",
            """
            .version 8.7
            .target sm_120a
            .address_size 64
            // @pdl_dep_param = p_bias
            .visible .entry k_bad_pdl(.param .u64 p_bias) {
                .reg .u64 %rd<2>;
                .reg .f32 %f<2>;
                ld.param.u64 %rd1, [p_bias];
                ld.global.f32 %f1, [%rd1];
                griddepcontrol.wait;
                ret;
            }
            """,
        ),
        (
            "pdl_predicated_wait_1326.ptx",
            "predicated `griddepcontrol.wait`",
            """
            .version 8.7
            .target sm_120a
            .address_size 64
            .visible .entry k_bad_pdl_pred(.param .u64 p_bias) {
                .reg .pred %p1;
                @%p1 griddepcontrol.wait;
                ret;
            }
            """,
        ),
        (
            "smem_store_to_tma_no_proxy_fence_1326.ptx",
            "proxy coherence",
            """
            .version 8.7
            .target sm_120a
            .address_size 64
            .visible .entry k_bad_tma_proxy(.param .u64 g_out) {
                .reg .u32 %r<2>;
                .reg .u64 %rd<2>;
                .reg .pred %p<2>;
                .shared .align 16 .b8 smem[4096];
                mov.u32 %r0, %tid.x;
                st.shared.u32 [smem], %r0;
                bar.sync 0;
                setp.eq.u32 %p1, %r0, 0;
                @!%p1 bra $L_done;
                cp.async.bulk.global.shared::cta [%rd0], [smem], 4096;
            $L_done:
                ret;
            }
            """,
        ),
        (
            "proxy_fence_elected_thread_only_1326.ptx",
            "elected/non-uniform",
            """
            .version 8.7
            .target sm_120a
            .address_size 64
            .visible .entry k_bad_elected_fence(.param .u64 g_out) {
                .reg .u32 %r<2>;
                .reg .u64 %rd<2>;
                .reg .pred %p<2>;
                .shared .align 16 .b8 smem[4096];
                mov.u32 %r0, %tid.x;
                st.shared.u32 [smem], %r0;
                bar.sync 0;
                setp.eq.u32 %p1, %r0, 0;
                @!%p1 bra $L_done;
                fence.proxy.async.shared::cta;
                cp.async.bulk.global.shared::cta [%rd0], [smem], 4096;
            $L_done:
                ret;
            }
            """,
        ),
        (
            "tma_load_into_mma_no_proxy_fence_1326.ptx",
            "proxy coherence",
            """
            .version 8.7
            .target sm_120a
            .address_size 64
            .visible .entry k_bad_tma_mma(.param .u64 g_in) {
                .reg .u32 %r<4>;
                .reg .u64 %rd<2>;
                .reg .pred %p<2>;
                .shared .align 16 .b8 smem[4096];
                mov.u32 %r0, %tid.x;
                setp.eq.u32 %p1, %r0, 0;
                @!%p1 bra $L_use;
                cp.async.bulk.shared::cta.global [smem], [%rd0], 4096;
            $L_use:
                bar.sync 0;
                mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%r0,%r1,%r2,%r3}, {%r0,%r1}, {%r2}, {%r0,%r1,%r2,%r3};
                ret;
            }
            """,
        ),
        (
            "tma_reuse_without_consumer_proxy_fence_1326.ptx",
            "TMA buffer reuse",
            """
            .version 8.7
            .target sm_120a
            .address_size 64
            // @tma_reuse_check
            .visible .entry k_bad_tma_reuse(.param .u64 g_in) {
                .reg .u32 %r<4>;
                .reg .u64 %rd<2>;
                .reg .pred %p<2>;
                .shared .align 8 .b64 mbar;
                .shared .align 16 .b8 smem[4096];
                mov.u32 %r0, %tid.x;
                setp.eq.u32 %p1, %r0, 0;
                @!%p1 bra $L_use1;
                mbarrier.init.shared.b64 [mbar], 1;
                cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [smem], [%rd0], 4096, [mbar];
            $L_use1:
                bar.sync 0;
                ld.shared.u32 %r1, [smem];
                bar.sync 0;
                @!%p1 bra $L_done;
                cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [smem], [%rd0], 4096, [mbar];
            $L_done:
                ret;
            }
            """,
        ),
        (
            "mbar_reinit_without_inval_1326.ptx",
            "without intervening `mbarrier.inval`",
            """
            .version 8.7
            .target sm_120a
            .address_size 64
            .visible .entry k_bad_reinit(.param .u64 g_in) {
                .reg .u32 %r<2>;
                .reg .pred %p<2>;
                .shared .align 8 .b64 mbar;
                mov.u32 %r0, %tid.x;
                setp.eq.u32 %p1, %r0, 0;
                @!%p1 bra $L_done;
                mbarrier.init.shared.b64 [mbar], 1;
                mbarrier.init.shared.b64 [mbar], 1;
            $L_done:
                ret;
            }
            """,
        ),
        (
            "bulk_copy_every_thread_1326.ptx",
            "issued by every thread",
            """
            .version 8.7
            .target sm_120a
            .address_size 64
            .visible .entry k_bad_bulk_all(.param .u64 g_in) {
                .reg .u64 %rd<2>;
                .shared .align 16 .b8 smem[4096];
                cp.async.bulk.shared::cta.global [smem], [%rd0], 4096;
                ret;
            }
            """,
        ),
        (
            "mbar_init_elect_every_warp_1326.ptx",
            "executes in every warp",
            """
            .version 8.7
            .target sm_120a
            .address_size 64
            .visible .entry k_bad_elect_warp(.param .u64 g_in) {
                .reg .u32 %r<2>;
                .reg .pred %p<2>;
                .shared .align 8 .b64 mbar;
                elect.sync %r0|%p1, 0xffffffff;
                @!%p1 bra $L_done;
                mbarrier.init.shared.b64 [mbar], 1;
            $L_done:
                ret;
            }
            """,
        ),
        (
            "global_atomic_cta_scope_1326.ptx",
            "uses `.cta` scope on `.global`",
            """
            .version 8.7
            .target sm_120a
            .address_size 64
            .visible .entry k_bad_atom_cta(.param .u64 g_out) {
                .reg .u32 %r<2>;
                .reg .u64 %rd<2>;
                atom.cta.global.add.u32 %r1, [%rd0], 1;
                ret;
            }
            """,
        ),
        (
            "mixed_atomic_nonatomic_smem_race_1326.ptx",
            "mixed atomic/non-atomic SMEM race",
            """
            .version 8.7
            .target sm_120a
            .address_size 64
            .visible .entry k_bad_mixed_atom(.param .u64 g_out) {
                .reg .u32 %r<4>;
                .shared .align 4 .b32 s_acc[32];
                // @map_writer = w0
                atom.cta.shared.add.u32 %r1, [s_acc + 0], 1;
                // @map_writer = w1
                ld.shared.u32 %r2, [s_acc + 0];
                ret;
            }
            """,
        ),
        (
            "cfg_divergent_bar_sync_1327.ptx",
            "CTA-uniformity violation",
            """
            .version 8.7
            .target sm_120a
            .address_size 64
            .visible .entry k_bad_div_bar(.param .u32 n) {
                .reg .u32 %r<2>;
                .reg .pred %p<2>;
                mov.u32 %r0, %tid.x;
                setp.eq.u32 %p1, %r0, 0;
                @!%p1 bra $L_merge;
                bar.sync 0;
            $L_merge:
                ret;
            }
            """,
        ),
        (
            "cfg_divergent_early_ret_before_bar_1327.ptx",
            "CTA-uniformity violation",
            """
            .version 8.7
            .target sm_120a
            .address_size 64
            .visible .entry k_bad_early_ret(.param .u32 n) {
                .reg .u32 %r<2>;
                .reg .pred %p<2>;
                mov.u32 %r0, %tid.x;
                setp.ge.u32 %p1, %r0, 32;
                @!%p1 bra $L_work;
                ret;
            $L_work:
                bar.sync 0;
                ret;
            }
            """,
        ),
        (
            "cfg_bra_uni_spoof_divergent_bar_1327.ptx",
            "CTA-uniformity violation",
            """
            .version 8.7
            .target sm_120a
            .address_size 64
            .visible .entry k_bad_bra_uni(.param .u32 n) {
                .reg .u32 %r<2>;
                .reg .pred %p<2>;
                mov.u32 %r0, %tid.x;
                setp.lt.u32 %p1, %r0, 16;
                @!%p1 bra.uni $L_merge;
                bar.sync 0;
            $L_merge:
                ret;
            }
            """,
        ),
        (
            "cluster_narrow_fence_remote_dsm_write_1573.ptx",
            "sync_restrict::shared::cta.cluster",
            """
            .version 8.7
            .target sm_120a
            .address_size 64
            .visible .entry k_bad_cluster_narrow(.param .u64 g_out) {
                .reg .u32 %r<2>;
                .reg .u64 %rd<2>;
                st.shared::cluster.u32 [%rd0], %r0;
                fence.release.sync_restrict::shared::cta.cluster;
                barrier.cluster.arrive;
                ret;
            }
            """,
        ),
        (
            "cluster_narrow_fence_remote_async_dsm_1573.ptx",
            "sync_restrict::shared::cta.cluster",
            """
            .version 8.7
            .target sm_120a
            .address_size 64
            .visible .entry k_bad_cluster_async_narrow(.param .u64 g_out) {
                .reg .u32 %r<2>;
                .reg .u64 %rd<2>;
                st.async.shared::cluster.mbarrier::complete_tx::bytes.u32 [%rd0], %r0, [%rd1];
                fence.release.sync_restrict::shared::cta.cluster;
                barrier.cluster.arrive;
                ret;
            }
            """,
        ),
        (
            "cluster_unfenced_remote_dsm_1573.ptx",
            "without full `fence.release.cluster`",
            """
            .version 8.7
            .target sm_120a
            .address_size 64
            .visible .entry k_bad_cluster_unfenced(.param .u64 g_out) {
                .reg .u32 %r<2>;
                .reg .u64 %rd<2>;
                st.shared::cluster.u32 [%rd0], %r0;
                barrier.cluster.arrive;
                ret;
            }
            """,
        ),
        (
            "cluster_dsm_reuse_before_wait_1573.ptx",
            "before consumer `barrier.cluster.wait`",
            """
            .version 8.7
            .target sm_120a
            .address_size 64
            .visible .entry k_bad_dsm_reuse(.param .u64 g_out) {
                .reg .u32 %r<2>;
                .shared .align 16 .b32 s_buf[32];
                st.shared::cta.u32 [s_buf], %r0;
                fence.release.sync_restrict::shared::cta.cluster;
                barrier.cluster.arrive;
                // @dsm_buf_reuse
                ret;
            }
            """,
        ),
        (
            "cfg_named_bar_lane_divergent_1326_1327.ptx",
            "named-barrier divergent rendezvous",
            """
            .version 8.7
            .target sm_120a
            .address_size 64
            .visible .entry k_bad_named_bar(.param .u32 n) {
                .reg .u32 %r<2>;
                .reg .pred %p<2>;
                mov.u32 %r0, %laneid;
                setp.lt.u32 %p1, %r0, 16;
                @!%p1 bra $L_exit;
                bar.sync 1, 128;
            $L_exit:
                ret;
            }
            """,
        ),
    ]

    for name, expected_sub, src in mutants:
        res = audit_ptx_entry_1326_1327(name, src)
        if not res:
            print(f"[FAIL] #1326/#1327 mutant `{name}` was NOT caught!", file=sys.stderr)
            return 1
        if not any(expected_sub in msg for msg in res):
            print(
                f"[FAIL] #1326/#1327 mutant `{name}` caught wrong reason: got {res}, expected `{expected_sub}`",
                file=sys.stderr,
            )
            return 1

    # Also verify 256-block mutant (inject bar.sync 0 inside divergent arm $L_B253) is caught!
    ptx_256_bad = ptx_256.replace(
        "$L_B253:\n    add.u32 %r1, %r0, 1;",
        "$L_B253:\n    bar.sync 0;\n    add.u32 %r1, %r0, 1;",
    )
    if not audit_ptx_entry_1326_1327("bad_cfg_256_1327.ptx", ptx_256_bad):
        print("[FAIL] #1327 256-block divergent barrier mutant was NOT caught!", file=sys.stderr)
        return 1

    # Issue #1723: Exhaustive 2,800-sequence metamorphic parity vs `ClusterSyncContracts.lean::clusterTraceSafe`
    # across 1-per-line, single-line space-joined, `// ...` line-commented, and `/* ... */` block-commented forms,
    # plus comment-only contrast fixtures.
    dsm_ops: list[tuple[str, str]] = [
        ("remote_w", "st.shared::cluster.u32 [%rd0], %r0;"),
        ("local_w", "st.shared::cta.u32 [%rd0], %r0;"),
        ("remote_r", "ld.shared::cluster.u32 %r1, [%rd0];"),
        ("arrive", "barrier.cluster.arrive;"),
        ("wait", "barrier.cluster.wait;"),
        ("full_f", "fence.release.cluster;"),
        ("narrow_f", "fence.release.sync_restrict::shared::cta.cluster;"),
    ]

    def _lean_cluster_trace_safe(seq: tuple[int, ...]) -> bool:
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
            elif kind == "remote_r":
                pass
            elif kind == "full_f":
                pending_remote = False
            elif kind == "narrow_f":
                pass
            elif kind == "arrive":
                if pending_remote:
                    return False
                in_flight = True
            elif kind == "wait":
                in_flight = False
        return True

    seps = [
        "\n",
        " ",
        "\n/* fence.release.cluster; */\n",
        "\n/* barrier.cluster.arrive; */\n",
        "\n/*\n  barrier.cluster.wait;\n*/\n",
        "\n/* st.shared::cluster.u32 [%rd0], %r0; */\n",
        "\n// fence.release.cluster;\n",
    ]
    allowed_cnt = 0
    rejected_cnt = 0

    def _iter_seqs_1_to_4():
        for a in range(7):
            yield (a,)
            for b in range(7):
                yield (a, b)
                for c in range(7):
                    yield (a, b, c)
                    for d in range(7):
                        yield (a, b, c, d)

    for seq in _iter_seqs_1_to_4():
        lean_ok = _lean_cluster_trace_safe(seq)
        if lean_ok:
            allowed_cnt += 1
        else:
            rejected_cnt += 1
        ins = [dsm_ops[i][1] for i in seq]
        for sep in seps:
            ptx_src = ".visible .entry test_1723() {\n" + sep.join(ins) + "\nret;\n}"
            py_ok = len(audit_ptx_entry_1326_1327("test_1723.ptx", ptx_src)) == 0
            if py_ok != lean_ok:
                print(
                    f"[FAIL] #1723 metamorphic DSM drift on seq={[dsm_ops[i][0] for i in seq]} "
                    f"sep={sep!r}: python_ok={py_ok} != lean_ok={lean_ok}",
                    file=sys.stderr,
                )
                return 1

    if (allowed_cnt, rejected_cnt) != (2202, 598):
        print(
            f"[FAIL] #1723 unexpected Lean partition counts: {(allowed_cnt, rejected_cnt)} != (2202, 598)",
            file=sys.stderr,
        )
        return 1

    # Contrast tests: real sync instruction vs comment-only sync instruction + `@dsm_buf_reuse` preservation
    contrast_clean = (
        ".visible .entry k_clean_comment_1723() {\n"
        "/* st.shared::cluster.u32 [%rd0], %r0; */\n"
        "/* barrier.cluster.arrive; */\n"
        "st.shared::cluster.u32 [%rd0], %r0; fence.release.cluster; barrier.cluster.arrive; "
        "barrier.cluster.wait; // @dsm_buf_reuse\n"
        "ret;\n}"
    )
    if audit_ptx_entry_1326_1327("k_clean_comment_1723.ptx", contrast_clean):
        print("[FAIL] #1723 clean comment/inline contrast fixture failed!", file=sys.stderr)
        return 1
    contrast_bad_reuse = (
        ".visible .entry k_bad_reuse_inline_1723() {\n"
        "st.shared::cta.u32 [s_buf], %r0; fence.release.sync_restrict::shared::cta.cluster; "
        "barrier.cluster.arrive; /* barrier.cluster.wait; */ // @dsm_buf_reuse\n"
        "ret;\n}"
    )
    if not audit_ptx_entry_1326_1327("k_bad_reuse_inline_1723.ptx", contrast_bad_reuse):
        print("[FAIL] #1723 inline block-commented wait before @dsm_buf_reuse was NOT caught!", file=sys.stderr)
        return 1

    print(
        f"[PASS] Blackwell PTX sync contracts & CFG uniformity self-test (#1326, #1327, #1723): "
        f"{len(clean_cases) + 1} clean + {len(mutants) + 1} mutants + 2,800x{len(seps)} DSM metamorphic traces "
        f"({allowed_cnt} allow / {rejected_cnt} reject == Lean) verified (100% kill rate)."
    )
    return 0
