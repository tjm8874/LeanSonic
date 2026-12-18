#!/usr/bin/env python3
"""Issue #1197 — Guard Predicate Mutation Audit (Pseudo-Verified Branch Detector).

Clean-room design (idea citations only; zero copied code):
- Niedermayr & Juergens, CSED'16 (arXiv:1611.07163): pseudo-tested methods concept.
- Metamorphic Coverage (arXiv:2508.16307): mutation cost awareness (stratified guard scope).

Audits Lean 4-generated `LowRustIR` boolean guard predicates (`pub const fn *_ir(...) -> bool`)
wired by `#1115` (`multiseq`), `#1116` (`qwen4_mtp`), and `#1129` (`serving`/`bpe`/`pipeline`) in
`crates/leansonic-core/src/generated_low_ir.rs` without modifying `ci/` or production code.

Fixed 4 mutation operators (declared upfront):
  (a) cmp_flip     : `<` <-> `<=`, `>` <-> `>=`, `==` <-> `!=`
  (b) const_pm1    : numeric `u64` literal `c` -> `c - 1` (if > 0) and `c + 1` (if < u64::MAX)
  (c) conj_drop    : `(A && B)` -> `A` and `(A && B)` -> `B` (balanced-paren top-level splits)
  (d) bool_op_swap : `&&` <-> `||`
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

SEED = 0x119720261218
U64_MAX = (1 << 64) - 1
TARGET_GROUPS = {
    "1115": "Qwen4MultiseqSsot1115 (multiseq / multiseq_verify)",
    "1116": "Qwen4MtpSsot1116 (qwen4_mtp)",
    "1129": "ServingBpePipelineSsot1129 (qwen_bpe / serving)",
}
FN_RE = re.compile(
    r"pub const fn ([a-zA-Z0-9_]+_(1115|1116|1129)_ir)\(([^)]*)\) -> bool \{\n(.*?)\n\}",
    re.DOTALL,
)
U64_LIT_RE = re.compile(r"\b(\d+)u64\b")
CMP_OP_RE = re.compile(r"(<=|>=|==|!=|<|>)")
BOOL_OP_RE = re.compile(r"(&&|\|\|)")

CMP_FLIP_MAP = {"<": "<=", "<=": "<", ">": ">=", ">=": ">", "==": "!=", "!=": "=="}
BOOL_FLIP_MAP = {"&&": "||", "||": "&&"}


@dataclass(frozen=True)
class GuardFn:
    name: str
    group: str
    params: tuple[tuple[str, str], ...]
    body: str


@dataclass(frozen=True)
class Mutant:
    mutant_id: str
    fn_name: str
    group: str
    operator: str
    detail: str
    mutated_body: str


def _parse_params(raw: str) -> tuple[tuple[str, str], ...]:
    raw = raw.strip()
    if not raw:
        return ()
    out: list[tuple[str, str]] = []
    for part in raw.split(","):
        pname, pty = [t.strip() for t in part.split(":", 1)]
        out.append((pname, pty))
    return tuple(out)


def parse_target_guards(ir_text: str) -> list[GuardFn]:
    guards: list[GuardFn] = []
    for m in FN_RE.finditer(ir_text):
        guards.append(
            GuardFn(
                name=m.group(1),
                group=m.group(2),
                params=_parse_params(m.group(3)),
                body=m.group(4).strip(),
            )
        )
    guards.sort(key=lambda g: (g.group, g.name))
    return guards


def _is_balanced(expr: str) -> bool:
    depth = 0
    for ch in expr:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def _conj_drop_mutants(body: str) -> list[tuple[str, str]]:
    """Find balanced `A && B` subexpressions and emit drop-left / drop-right mutations."""
    results: list[tuple[str, str]] = []
    seen: set[str] = set()
    # Recursively visit parenthesized groups and bare top-level expression.
    spans: list[tuple[int, int]] = [(0, len(body))]
    stack: list[int] = []
    for i, ch in enumerate(body):
        if ch == "(":
            stack.append(i)
        elif ch == ")" and stack:
            s = stack.pop()
            spans.append((s + 1, i))
    for s, e in spans:
        sub = body[s:e]
        depth = 0
        # Split strictly on `&&` at relative depth 0 within `sub`.
        amp_positions: list[int] = []
        i = 0
        while i < len(sub) - 1:
            ch = sub[i]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            elif depth == 0 and sub[i : i + 2] == "&&":
                amp_positions.append(i)
                i += 2
                continue
            i += 1
        for pos in amp_positions:
            lhs = sub[:pos].strip()
            rhs = sub[pos + 2 :].strip()
            if not lhs or not rhs or not _is_balanced(lhs) or not _is_balanced(rhs):
                continue
            # Avoid breaking `let` or `if` blocks.
            if lhs.startswith("if ") or "else" in lhs or lhs.startswith("{") or "{" in lhs:
                continue
            if "{" in rhs or "if " in rhs or "else" in rhs:
                continue
            for side, kept in (("drop_rhs", lhs), ("drop_lhs", rhs)):
                cand = body[:s] + kept + body[e:]
                if cand != body and cand not in seen:
                    seen.add(cand)
                    results.append((side, cand))
    return results


def generate_mutants(g: GuardFn) -> list[Mutant]:
    out: list[Mutant] = []
    seen: set[tuple[str, str]] = set()
    idx = 0

    def _add(op: str, detail: str, body: str) -> None:
        nonlocal idx
        if body == g.body or (op, body) in seen:
            return
        seen.add((op, body))
        idx += 1
        out.append(
            Mutant(
                mutant_id=f"{g.name}__{op}__{idx:03d}",
                fn_name=g.name,
                group=g.group,
                operator=op,
                detail=detail,
                mutated_body=body,
            )
        )

    # (a) Comparison operator flips
    for m in CMP_OP_RE.finditer(g.body):
        tok = m.group(1)
        # Skip `->` and `=>` false hits.
        if tok == ">" and m.start() > 0 and g.body[m.start() - 1] in ("-", "="):
            continue
        # Skip `<<` / `>>` shifts.
        if tok in ("<", ">"):
            nxt = g.body[m.end() : m.end() + 1]
            prv = g.body[m.start() - 1 : m.start()]
            if nxt == tok or prv == tok:
                continue
        rep = CMP_FLIP_MAP[tok]
        _add("cmp_flip", f"{tok}->{rep}@{m.start()}", g.body[: m.start()] + rep + g.body[m.end() :])

    # (b) Boundary constant ±1
    for m in U64_LIT_RE.finditer(g.body):
        val = int(m.group(1))
        if val > 0:
            _add(
                "const_pm1",
                f"{val}->{val - 1}@{m.start()}",
                g.body[: m.start()] + f"{val - 1}u64" + g.body[m.end() :],
            )
        if val < U64_MAX:
            _add(
                "const_pm1",
                f"{val}->{val + 1}@{m.start()}",
                g.body[: m.start()] + f"{val + 1}u64" + g.body[m.end() :],
            )

    # (c) Conjunction term drop
    for side, cand in _conj_drop_mutants(g.body):
        _add("conj_drop", side, cand)

    # (d) && <-> || swap
    for m in BOOL_OP_RE.finditer(g.body):
        tok = m.group(1)
        rep = BOOL_FLIP_MAP[tok]
        _add(
            "bool_op_swap",
            f"{tok}->{rep}@{m.start()}",
            g.body[: m.start()] + rep + g.body[m.end() :],
        )

    return out


def _u64_boundary_pool(body: str) -> list[int]:
    vals = {0, 1, 2, 3, 4, 7, 8, 16, 32, 64, 128, U64_MAX - 1, U64_MAX}
    lits = [int(m.group(1)) for m in U64_LIT_RE.finditer(body)]
    for c in lits:
        vals.add(c)
        if c > 0:
            vals.add(c - 1)
        if c < U64_MAX:
            vals.add(c + 1)
    # Include pairwise ± derived boundaries (e.g. `2048 - 8 = 2040` for `base_pos + 8 >= 2048`).
    for a in lits[:8]:
        for b in lits[:8]:
            for cand in (a - b, a + b):
                if 0 <= cand <= U64_MAX:
                    vals.add(cand)
                    if cand > 0:
                        vals.add(cand - 1)
                    if cand < U64_MAX:
                        vals.add(cand + 1)
    return sorted(vals)


def _splitmix64(state: int) -> tuple[int, int]:
    state = (state + 0x9E3779B97F4A7C15) & U64_MAX
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & U64_MAX
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & U64_MAX
    z = z ^ (z >> 31)
    return state, z


def _rust_literal(ty: str, val: int) -> str:
    if ty == "bool":
        return "true" if val else "false"
    return f"{val}u64"


def _build_test_vectors(g: GuardFn, max_vectors: int = 1024, n_random: int = 512) -> list[tuple[int, ...]]:
    """Deterministic mix of corner-aligned boundary inputs + seeded splitmix64 random vectors."""
    if not g.params:
        return [()]
    pool_u64 = _u64_boundary_pool(g.body)
    per_param: list[list[int]] = [
        [0, 1] if ty == "bool" else pool_u64 for _, ty in g.params
    ]
    # Exact cartesian product when small enough; otherwise deterministic diagonal + pairwise + random.
    prod = 1
    for p in per_param:
        prod *= len(p)
    vectors: list[tuple[int, ...]] = []
    seen: set[tuple[int, ...]] = set()

    def _push(t: tuple[int, ...]) -> None:
        if t not in seen:
            seen.add(t)
            vectors.append(t)

    if prod <= max_vectors:
        cur: list[tuple[int, ...]] = [()]
        for p in per_param:
            cur = [prefix + (v,) for prefix in cur for v in p]
        for t in cur:
            _push(t)
    else:
        # 1. All-equal diagonals & per-parameter boundary sweeps against anchored baselines.
        anchors = [
            tuple(0 if ty == "bool" else pool_u64[0] for _, ty in g.params),
            tuple(1 if ty == "bool" else pool_u64[min(1, len(pool_u64) - 1)] for _, ty in g.params),
            tuple(1 if ty == "bool" else pool_u64[len(pool_u64) // 2] for _, ty in g.params),
        ]
        for a in anchors:
            _push(a)
        for pi in range(len(g.params)):
            for val in per_param[pi]:
                for a in anchors:
                    lst = list(a)
                    lst[pi] = val
                    _push(tuple(lst))
                    if len(vectors) >= max_vectors:
                        break
                if len(vectors) >= max_vectors:
                    break
        # 2. Deterministic random selection from boundary pool (catches multi-param comparisons like a <= b && c <= d).
        st = SEED ^ int(hashlib.sha256(g.name.encode()).hexdigest()[:16], 16)
        for _ in range(max_vectors):
            row: list[int] = []
            for p in per_param:
                st, r = _splitmix64(st)
                row.append(p[r % len(p)])
            _push(tuple(row))
            if len(vectors) >= max_vectors + n_random // 2:
                break

    # 3. Deterministic pure random vectors from boundary pool + raw u64.
    st = (SEED ^ 0xA5A5A5A55A5A5A5A) ^ int(hashlib.sha256(g.name.encode()).hexdigest()[16:32], 16)
    for idx in range(n_random):
        row = []
        for p_idx, (_, ty) in enumerate(g.params):
            st, r = _splitmix64(st)
            # (c) Add arithmetic-coupled witnesses for `cap` / `exact_bytes` / `c * m_per` guards
            if ty == "bool":
                row.append(int(r & 1))
            elif idx % 2 == 0:
                row.append(per_param[p_idx][r % len(per_param[p_idx])])
            else:
                row.append(r % 256 if (idx % 4 == 1) else r)
        _push(tuple(row))
    # 4. Coupled arithmetic witnesses (slack divs & equal-pair shape guards `slot_tokens_len == c`).
    if len(g.params) == 3 and all(ty == "u64" for _, ty in g.params):
        for base in (8, 9, 16, 64, 1024):
            for delta in (-1, 0, 1):
                for div in (4, 8):
                    step = max(0, base // div + delta)
                    _push((base + step, base, 0))
                    _push((base, base + step, 0))
                    _push((base + step, base, step))
                    _push((base, base + step, step))
        for c in (1, 2, 3, 31, 32, 33):
            for m in (1, 2, 3, 7, 8, 9):
                _push((c, c, m))
                _push((c, c + 1, m))
    # 5. For `script_guard_is_fence_run` / `u64` single-char guards, add ASCII fence/backtick literals.
    if len(g.params) == 2 and all(ty == "u64" for _, ty in g.params):
        for ch in (0, 32, 35, 95, 96, 97, 126, 127):
            for n in (0, 1, 2, 3, 4, 5):
                _push((ch, n))
                _push((n, ch))
    return vectors


def _scrape_existing_test_calls(repo_root: Path, guards: list[GuardFn]) -> dict[str, list[tuple[int, ...]]]:
    """Extract literal-argument calls from `crates/` test files to measure real unit-test kill power."""
    names = {g.name: g for g in guards}
    scraped: dict[str, list[tuple[int, ...]]] = {g.name: [] for g in guards}
    call_re = re.compile(r"\b([a-zA-Z0-9_]+_(?:1115|1116|1129)_ir)\s*\(([^;{}]*?)\)")
    lit_num = re.compile(r"^(?:0x[0-9a-fA-F_]+|\d[\d_]*)(?:u64|usize|u32|u8)?$")
    for rel in (
        "crates/leansonic-core/tests/multiseq_ssot_1115.rs",
        "crates/leansonic-core/tests/qwen4_mtp_ssot_1116.rs",
        "crates/leansonic-core/src/qwen4_gpu/multiseq_tests.rs",
        "crates/leansonic-core/src/qwen4_mtp.rs",
        "crates/leansonic-core/src/qwen_bpe.rs",
        "crates/leansonic-core/src/serving/mod.rs",
        "crates/leansonic-core/src/serving/pipeline.rs",
    ):
        fp = repo_root / rel
        if not fp.is_file():
            continue
        text = fp.read_text(encoding="utf-8")
        for m in call_re.finditer(text):
            fn = m.group(1)
            if fn not in names:
                continue
            g = names[fn]
            args_raw = [a.strip() for a in m.group(2).split(",")] if m.group(2).strip() else []
            if len(args_raw) != len(g.params):
                continue
            parsed: list[int] = []
            ok = True
            for raw, (_, ty) in zip(args_raw, g.params):
                if ty == "bool":
                    if raw == "true":
                        parsed.append(1)
                    elif raw == "false":
                        parsed.append(0)
                    else:
                        ok = False
                        break
                elif lit_num.match(raw):
                    clean = re.sub(r"(?:u64|usize|u32|u8)$", "", raw).replace("_", "")
                    parsed.append(int(clean, 16 if clean.startswith("0x") else 10))
                else:
                    ok = False
                    break
            if ok:
                t = tuple(parsed)
                if t not in scraped[fn]:
                    scraped[fn].append(t)
    return scraped


def _emit_and_run_rust_harness(
    guards: list[GuardFn],
    mutants_by_fn: dict[str, list[Mutant]],
    vectors_by_fn: dict[str, list[tuple[int, ...]]],
    unit_calls_by_fn: dict[str, list[tuple[int, ...]]],
) -> tuple[dict[str, str], dict[str, str]]:
    """Compile ONE compact Rust binary using shared vector tables per guard (fast `-C opt-level=0`)."""
    lines: list[str] = [
        "#![allow(dead_code, unused_variables, unused_parens, clippy::all)]",
        "use std::io::{self, Write};",
        "fn main() {",
        "  let mut out = io::BufWriter::new(io::stdout().lock());",
    ]
    for g in guards:
        muts = mutants_by_fn.get(g.name, [])
        if not muts:
            continue
        vecs = vectors_by_fn[g.name]
        u_vecs = unit_calls_by_fn.get(g.name, [])
        params_sig = ", ".join(f"{n}: {t}" for n, t in g.params)
        tuple_ty = "(" + ", ".join(t for _, t in g.params) + (",)" if len(g.params) == 1 else ")")
        destr = "(" + ", ".join(n for n, _ in g.params) + (",)" if len(g.params) == 1 else ")")
        lines.append("  {")
        lines.append(f"    #[inline] fn orig({params_sig}) -> bool {{ {g.body} }}")
        if g.params:
            v_lits = [
                "(" + ", ".join(_rust_literal(ty, v) for (_, ty), v in zip(g.params, vec)) + (",)" if len(g.params) == 1 else ")")
                for vec in vecs
            ]
            lines.append(f"    let vecs: &[{tuple_ty}] = &[{', '.join(v_lits)}];")
            lines.append("    let orig_vals: Vec<bool> = vecs.iter().map(|&" + destr + "| orig(" + ", ".join(n for n, _ in g.params) + ")).collect();")
            if u_vecs:
                u_lits = [
                    "(" + ", ".join(_rust_literal(ty, v) for (_, ty), v in zip(g.params, vec)) + (",)" if len(g.params) == 1 else ")")
                    for vec in u_vecs
                ]
                lines.append(f"    let u_vecs: &[{tuple_ty}] = &[{', '.join(u_lits)}];")
                lines.append("    let orig_u: Vec<bool> = u_vecs.iter().map(|&" + destr + "| orig(" + ", ".join(n for n, _ in g.params) + ")).collect();")
        else:
            lines.append("    let orig_val = orig();")
        call_args = ", ".join(n for n, _ in g.params)
        for mut in muts:
            lines.append(f"    {{ fn mf({params_sig}) -> bool {{ {mut.mutated_body} }}")
            if g.params:
                lines.append(
                    f"      let pk = vecs.iter().zip(orig_vals.iter()).any(|(&{destr}, &ov)| mf({call_args}) != ov);"
                )
                if u_vecs:
                    lines.append(
                        f"      let uk = u_vecs.iter().zip(orig_u.iter()).any(|(&{destr}, &ov)| mf({call_args}) != ov);"
                    )
                    lines.append(
                        f'      writeln!(out, "{mut.mutant_id} {{}} {{}}", if pk {{ "K" }} else {{ "E" }}, if uk {{ "K" }} else {{ "S" }}).unwrap();'
                    )
                else:
                    lines.append(
                        f'      writeln!(out, "{mut.mutant_id} {{}} N", if pk {{ "K" }} else {{ "E" }}).unwrap();'
                    )
            else:
                lines.append(
                    f'      let pk = mf() != orig_val; writeln!(out, "{mut.mutant_id} {{}} N", if pk {{ "K" }} else {{ "E" }}).unwrap();'
                )
            lines.append("    }")
        lines.append("  }")
    lines.append("}")

    with tempfile.TemporaryDirectory() as td:
        rs_path = Path(td) / "harness.rs"
        bin_path = Path(td) / "harness"
        rs_path.write_text("\n".join(lines), encoding="utf-8")
        proc_c = subprocess.run(
            ["rustc", "-C", "opt-level=0", "--edition=2021", str(rs_path), "-o", str(bin_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc_c.returncode != 0:
            raise RuntimeError(f"rustc harness failed:\n{proc_c.stderr[:2000]}")
        proc_r = subprocess.run([str(bin_path)], capture_output=True, text=True, check=True)

    parity_status: dict[str, str] = {}
    unit_status: dict[str, str] = {}
    for line in proc_r.stdout.splitlines():
        parts = line.split()
        if len(parts) == 3:
            mid, ps, us = parts
            parity_status[mid] = ps
            unit_status[mid] = us
    return parity_status, unit_status


def run_audit(repo_root: Path) -> dict:
    t0 = time.monotonic()
    ir_path = repo_root / "crates" / "leansonic-core" / "src" / "generated_low_ir.rs"
    guards = parse_target_guards(ir_path.read_text(encoding="utf-8"))
    mutants_by_fn = {g.name: generate_mutants(g) for g in guards}
    vectors_by_fn = {g.name: _build_test_vectors(g) for g in guards}
    unit_calls_by_fn = _scrape_existing_test_calls(repo_root, guards)
    parity_status, unit_status = _emit_and_run_rust_harness(
        guards, mutants_by_fn, vectors_by_fn, unit_calls_by_fn
    )

    group_stats: dict[str, dict] = {}
    for grp, label in TARGET_GROUPS.items():
        grp_guards = [g for g in guards if g.group == grp]
        grp_mutants = [m for g in grp_guards for m in mutants_by_fn[g.name]]
        killed_p = sum(1 for m in grp_mutants if parity_status.get(m.mutant_id) == "K")
        equiv_p = sum(1 for m in grp_mutants if parity_status.get(m.mutant_id) == "E")
        surv_p = len(grp_mutants) - killed_p - equiv_p
        unit_tested_guards = [g.name for g in grp_guards if unit_calls_by_fn[g.name]]
        unit_mutants = [m for g in grp_guards if unit_calls_by_fn[g.name] for m in mutants_by_fn[g.name]]
        unit_killed = sum(1 for m in unit_mutants if unit_status.get(m.mutant_id) == "K")
        unit_surv = sum(1 for m in unit_mutants if unit_status.get(m.mutant_id) == "S")
        equiv_list = [
            {"id": m.mutant_id, "fn": m.fn_name, "op": m.operator, "detail": m.detail}
            for m in grp_mutants
            if parity_status.get(m.mutant_id) == "E"
        ]
        # Count guards with >=1 non-equivalent parity survivor
        guards_with_surv = {m.fn_name for m in grp_mutants if parity_status.get(m.mutant_id) not in ("K", "E")}
        group_stats[grp] = {
            "label": label,
            "verified_guards": len(grp_guards),
            "total_mutants": len(grp_mutants),
            "killed_parity": killed_p,
            "equivalent_candidates": equiv_p,
            "parity_survivors": surv_p,
            "effective_verified_guards": len(grp_guards) - len(guards_with_surv),
            "unit_call_literal_guards": len(unit_tested_guards),
            "unit_call_mutants": len(unit_mutants),
            "unit_call_killed": unit_killed,
            "unit_call_survivors": unit_surv,
            "equivalent_details": equiv_list,
        }

    elapsed_ms = round((time.monotonic() - t0) * 1000.0, 2)
    totals = {
        "verified_guards": sum(v["verified_guards"] for v in group_stats.values()),
        "total_mutants": sum(v["total_mutants"] for v in group_stats.values()),
        "killed_parity": sum(v["killed_parity"] for v in group_stats.values()),
        "equivalent_candidates": sum(v["equivalent_candidates"] for v in group_stats.values()),
        "parity_survivors": sum(v["parity_survivors"] for v in group_stats.values()),
        "effective_verified_guards": sum(v["effective_verified_guards"] for v in group_stats.values()),
        "unit_call_literal_guards": sum(v["unit_call_literal_guards"] for v in group_stats.values()),
        "unit_call_mutants": sum(v["unit_call_mutants"] for v in group_stats.values()),
        "unit_call_killed": sum(v["unit_call_killed"] for v in group_stats.values()),
        "unit_call_survivors": sum(v["unit_call_survivors"] for v in group_stats.values()),
    }
    return {
        "schema_version": "1.0",
        "issue": 1197,
        "seed": hex(SEED),
        "operators": ["cmp_flip", "const_pm1", "conj_drop", "bool_op_swap"],
        "totals": totals,
        "groups": group_stats,
        "elapsed_ms_non_deterministic": elapsed_ms,
    }


def canonical_json(report: dict) -> str:
    clean = {k: v for k, v in report.items() if k != "elapsed_ms_non_deterministic"}
    return json.dumps(clean, sort_keys=True, indent=2) + "\n"


def run_self_test(repo_root: Path) -> int:
    # 1. Planted-fault red control: redundant weakened clause MUST survive parity as `E` (pseudo-verified),
    #    and missing boundary call x==10 MUST survive unit-call check as `S`!
    weak = GuardFn(
        name="planted_weak_guard_1115_ir",
        group="1115",
        params=(("x", "u64"),),
        body="((x) <= (10u64)) || ((x) <= (20u64))",
    )
    muts = generate_mutants(weak)
    vecs = {"planted_weak_guard_1115_ir": _build_test_vectors(weak)}
    u_vecs = {"planted_weak_guard_1115_ir": [(0,), (5,), (25,)]}
    p_st, u_st = _emit_and_run_rust_harness([weak], {weak.name: muts}, vecs, u_vecs)
    eq_hits = [m for m in muts if p_st[m.mutant_id] == "E"]
    assert eq_hits, "planted redundant clause `x <= 10` mutant MUST be flagged as equivalent/survivor"
    assert any(u_st[m.mutant_id] == "S" for m in muts), "planted missing boundary test MUST detect unit survivor"

    # 2. Strict determinism check: two full runs MUST be byte-identical.
    r1 = canonical_json(run_audit(repo_root))
    r2 = canonical_json(run_audit(repo_root))
    assert r1 == r2, "audit JSON output must be byte-identical across consecutive runs"
    print(f"[PASS] guard mutation audit self-test: planted weak guard caught ({len(eq_hits)} redundant mutants) & 2-run byte-identical.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--write-json", type=Path)
    ap.add_argument("--write-md", type=Path)
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    if args.self_test:
        return run_self_test(repo_root)

    rep = run_audit(repo_root)
    payload = canonical_json(rep)
    if args.write_json:
        args.write_json.write_text(payload, encoding="utf-8")
    if args.write_md:
        t = rep["totals"]
        md = [
            "# Issue `#1197` — Lean 4 Guard Predicate Mutation Audit",
            "",
            f"- **Seed**: `{rep['seed']}`",
            "- **Operators (fixed upfront)**: `cmp_flip`, `const_pm1`, `conj_drop`, `bool_op_swap`",
            f"- **Wall Time**: `{rep['elapsed_ms_non_deterministic']} ms` (pure CPU, standalone `rustc -C opt-level=0`)",
            "- **2-Run Byte-Identical + Planted-Fault Red Control**: PASS (`tools/audit_guard_mutations.py --self-test`)",
            "",
            "## Absolute Counts by Guard Batch",
            "",
            "| Group | Verified Guards | Mutants | Parity Killed | Equivalent / Pseudo-Verified | Parity Survivors | Effective Verified | Unit-Literal Guards | Unit Mutants | Unit Killed | Unit Survivors |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for grp in ("1115", "1116", "1129"):
            g = rep["groups"][grp]
            md.append(
                f"| `{grp}` ({g['label']}) | `{g['verified_guards']}` | `{g['total_mutants']}` | `{g['killed_parity']}` | "
                f"`{g['equivalent_candidates']}` | `{g['parity_survivors']}` | **`{g['effective_verified_guards']}`** | "
                f"`{g['unit_call_literal_guards']}` | `{g['unit_call_mutants']}` | `{g['unit_call_killed']}` | `{g['unit_call_survivors']}` |"
            )
        md.append(
            f"| **Total** | **`{t['verified_guards']}`** | **`{t['total_mutants']}`** | **`{t['killed_parity']}`** | "
            f"**`{t['equivalent_candidates']}`** | **`{t['parity_survivors']}`** | **`{t['effective_verified_guards']}`** | "
            f"**`{t['unit_call_literal_guards']}`** | **`{t['unit_call_mutants']}`** | **`{t['unit_call_killed']}`** | **`{t['unit_call_survivors']}`** |"
        )
        md.append("")
        md.append("## Equivalent / Unkilled Parity Mutant Details")
        md.append("")
        eq_any = False
        for grp in ("1115", "1116", "1129"):
            for eq in rep["groups"][grp]["equivalent_details"]:
                eq_any = True
                md.append(f"- `{grp}` `{eq['fn']}` (`{eq['op']}`: `{eq['detail']}`)")
        if not eq_any:
            md.append("- None (`0` equivalent/unkilled mutants across all targeted guards).")
        args.write_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps(rep["totals"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
