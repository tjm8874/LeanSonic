#!/usr/bin/env python3
"""Guard-Aware Junk-Value, Vacuous-Hypothesis, Spec-Mutation & Proof-Modularity Linter for Lean 4 (Gate 1/2).

Detects specification gaming and maintainability regressions that pass `lake build` with `0 sorry` and `0` unapproved axioms:
  1. Unguarded total-function "junk values" in theorem/lemma signatures:
     - `Nat` saturating subtraction (`a - b`, `Nat.sub`) without domain guard (`b <= a`, etc.)
     - Division / modulo (`a / d`, `a % d`, `Nat.div`, `Nat.mod`) without non-zero guard (`d != 0`, `0 < d`, or positive literal)
     - `Int.toNat x` without non-negativity guard (`0 <= x`, `x >= 0`, `0 < x`)
     (Suppressible per-line with explicit `-- allow-unguarded: <reason>`.)
  2. Vacuous hypotheses (contradictory assumptions that prove any conclusion from `False`):
     - Only applies integer interval `[lo, hi]` (±1 strict-bound) checks to variables explicitly typed `Nat` or `Int`
       (never `Rat` / `Real` / `Float` or unknown types, fixing #11 false positives).
     - Never collapses disjunctions (`∨`, `\\/`, `Or`), negations, or implications into a single conjunctive interval.
     - Only matches standalone literal comparisons / simple variable bounds (never substrings inside `a + 1 = 2`).
  3. MetaM `Expr` AST native inspection (`--env-check`) via `lake env lean --stdin` traversing `Expr.forallE` chains
     with binder-type awareness (`Nat`/`Int` vs `Rat`/`Real`/`Float`), `Or` branch preservation, and dominating guard checks.
  4. Spec Premise Mutation Testing (`--spec-mutation`) — removes one guard hypothesis at a time and flags dead/unused
     premises (`SURVIVED`) whose removal still passes proof checking.
  5. Proof Modularity & Bounded Repairability Linter (Gate 2) — flags monolithic tactic blocks (`> 80` lines),
     unbounded `simp [*]`, and deep nesting.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
import shutil
import tempfile


def strip_lean_comments(text: str, *, preserve_columns: bool = False) -> list[tuple[int, str]]:
    """Strip `--` line comments and nested `/- ... -/` block comments while preserving line numbers."""
    out: list[tuple[int, str]] = []
    depth = 0
    for lineno, raw in enumerate(text.splitlines(), 1):
        i = 0
        n = len(raw)
        buf: list[str] = []
        while i < n:
            if depth == 0 and raw[i : i + 2] == "--":
                if preserve_columns:
                    buf.append(" " * (n - i))
                break
            if raw[i : i + 2] == "/-":
                if preserve_columns:
                    buf.append("  ")
                depth += 1
                i += 2
                continue
            if depth > 0 and raw[i : i + 2] == "-/":
                if preserve_columns:
                    buf.append("  ")
                depth -= 1
                i += 2
                continue
            if depth == 0:
                buf.append(raw[i])
            elif preserve_columns:
                buf.append(" ")
            i += 1
        out.append((lineno, "".join(buf)))
    return out


def lean_module_names(root: Path, modules: list[str]) -> dict[str, str]:
    """Map selected module names to safe Lean identifiers for imports and name literals."""
    if not modules:
        modules = [
            ".".join(fp.relative_to(root).with_suffix("").parts)
            for fp in sorted(root.rglob("*.lean"))
            if ".lake" not in fp.parts and fp.name != "lakefile.lean"
        ]
    names: dict[str, str] = {}
    for mod in dict.fromkeys(modules):
        if not mod.isprintable() or "«" in mod or "»" in mod or not all(mod.split(".")):
            raise ValueError(f"Invalid Lean module name: {mod!r}")
        names[mod] = ".".join(f"«{part}»" for part in mod.split("."))
    return names


def mutation_scope(root: Path, path: Path) -> set[str]:
    """Load theorem names to scope `--spec-mutation` from v1 locks or LeanSonic flat lock maps."""
    _ = root
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "locks" in data and isinstance(data["locks"], list):
        names = {e["theorem"] for e in data["locks"] if isinstance(e, dict) and isinstance(e.get("theorem"), str)}
        if not names:
            raise ValueError("Lock file contains zero theorem targets")
        return names
    if isinstance(data, dict) and "theorems" in data:
        if len(data) != 1:
            raise ValueError("Ambiguous mutation selector")
        data = data["theorems"]
    if isinstance(data, dict) and data and all(isinstance(k, str) and isinstance(v, str) for k, v in data.items()):
        return set(data.keys())
    if isinstance(data, list) and data:
        out = {x["name"] if isinstance(x, dict) else x for x in data}
        if all(isinstance(x, str) for x in out):
            return out
    raise ValueError(f"Unsupported or empty mutation selector in {path}")

DECL_START_RE = re.compile(
    r"^\s*(?:@\[[^\]]*\]\s*)*(?:(?:private|protected|noncomputable)\s+)*(?:theorem|lemma)\s+(«[^»\n]+»|[\w.']+)"
)
ANY_TOP_DECL_RE = re.compile(
    r"^\s*(?:@\[[^\]]*\]\s*)*(?:(?:private|protected|noncomputable|partial|unsafe|local|scoped)\s+)*"
    r"(?:theorem|lemma|def|abbrev|structure|inductive|class|instance|axiom|opaque|example|namespace|section|end)\b"
)
ALLOW_UNGUARDED_RE = re.compile(r"--\s*allow-unguarded\s*:\s*\S+")

# Arithmetic operations in theorem signatures
DIV_MOD_RE = re.compile(r"(?:\bNat\.(?:div|mod)\s+[A-Za-z0-9_.]+\s+([A-Za-z0-9_.]+)|(?<![/:])([/%])\s*([A-Za-z0-9_.]+))")
NAT_SUB_RE = re.compile(r"(?:\bNat\.sub\s+([A-Za-z0-9_.]+)\s+([A-Za-z0-9_.]+)|\b([A-Za-z_][A-Za-z0-9_]*|\d+)\s+-\s+([A-Za-z_][A-Za-z0-9_]*|\d+))")
INT_TONAT_RE = re.compile(r"\bInt\.toNat\s+\(?([A-Za-z_][A-Za-z0-9_]*)\)?")

# Standalone atomic comparison patterns (matched against stripped conjunctive clauses ONLY, never substrings!)
ATOMIC_VAR_OP_NUM_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*(<=|≤|>=|≥|<|>|=|!=|≠)\s*(-?\d+)$")
ATOMIC_NUM_OP_VAR_RE = re.compile(r"^(-?\d+)\s*(<=|≤|>=|≥|<|>|=|!=|≠)\s*([A-Za-z_][A-Za-z0-9_]*)$")
ATOMIC_LITERAL_CMP_RE = re.compile(r"^(-?\d+)\s*(=|<|>|<=|≤|>=|≥|!=|≠)\s*(-?\d+)$")

# Non-conjunctive logical connectives that must NOT be flattened into a single interval conjunction
NON_CONJ_CONNECTIVE_RE = re.compile(r"(?:∨|\\/|→|->|↔|<->|¬|\bOr\b|\bNot\b|∃|∀|\bExists\b)")
UNBOUNDED_SIMP_STAR_RE = re.compile(r"\bsimp\s*\[\s*\*\s*\]")

# MetaM Expr AST template for --env-check: traverses Expr.forallE chains structurally
ENV_JUNK_LEAN_TEMPLATE = """import Lean
{imports}

open Lean in
def isDiscreteIntType (t : Expr) : Bool :=
  match t.getAppFn with
  | .const n _ => n == `Nat || n == `Int
  | _ => false

open Lean in
def isDenseNumType (t : Expr) : Bool :=
  match t.getAppFn with
  | .const n _ => n == `Rat || n == `Real || n == `Float
  | _ => false

open Lean in
def isOrExpr (e : Expr) : Bool :=
  match e.getAppFn with
  | .const n _ => n == `Or
  | _ => false

open Lean in
def isFalseExpr (e : Expr) : Bool :=
  match e.getAppFn with
  | .const n _ => n == `False
  | _ => false

open Lean in
partial def exprHasConst (e : Expr) (targets : Array Name) : Array Name :=
  let rec go (e : Expr) (acc : Array Name) : Array Name :=
    match e with
    | .const n _ => if targets.contains n && !acc.contains n then acc.push n else acc
    | .app f a => go a (go f acc)
    | .lam _ t b _ => go b (go t acc)
    | .forallE _ t b _ => go b (go t acc)
    | .letE _ t v b _ => go b (go v (go t acc))
    | .mdata _ b => go b acc
    | .proj _ _ b => go b acc
    | _ => acc
  go e #[]

open Lean in
def hasDominatingGuard (hyps : Array Expr) (target : Name) : Bool :=
  hyps.any fun h =>
    if isOrExpr h then false
    else
      let guardConsts : Array Name :=
        if target == `Nat.sub then #[`LE.le, `LT.lt, `GE.ge, `GT.gt]
        else if target == `Nat.div || target == `Nat.mod then #[`Ne, `NeZero, `LT.lt, `GT.gt, `LE.le, `GE.ge]
        else #[`LE.le, `LT.lt, `GE.ge, `GT.gt]
      !(exprHasConst h guardConsts).isEmpty

open Lean in
partial def inspectTheoremExpr (declName : Name) (ty : Expr) : MetaM Unit := do
  let rec collectBinders (e : Expr) (hyps : Array Expr) (hasDense : Bool) : MetaM (Array Expr × Expr × Bool) := do
    match e with
    | .forallE _ dom body _ =>
      let dense := hasDense || isDenseNumType dom
      if isFalseExpr dom then
        IO.println s!"ENV_VACUOUS:{{declName}}::direct_False_binder"
      collectBinders body (hyps.push dom) dense
    | _ => pure (hyps, e, hasDense)
  let (hyps, concl, _hasDense) ← collectBinders ty #[] false
  let targets : Array Name := #[`Nat.sub, `Nat.div, `Nat.mod, `Int.toNat]
  let hits := exprHasConst concl targets
  if !hits.isEmpty then
    IO.println s!"ENV_JUNK_CANDIDATE:{{declName}}::{{hits}}"
    for h in hits do
      if !hasDominatingGuard hyps h then
        IO.println s!"ENV_UNGUARDED:{{declName}}::{{h}}"

open Lean in
#eval show MetaM Unit from do
  let env ← getEnv
  -- The stdin environment's local map contains our helpers, not the imported theorems.
  for mod in #[{module_names}] do
    let some idx := env.getModuleIdx? mod | throwError "Missing module {{mod}}"
    let decls := env.header.moduleData[idx.toNat]!.constants
    let mut checked := 0
    for info in decls do
      if info.name.isInternal then continue
      if let .thmInfo ti := info then
        inspectTheoremExpr info.name ti.type
        checked := checked + 1
    IO.println s!"ENV_JUNK_MODULE:{{decls.size}}:{{checked}}:{{mod}}"
  IO.println "ENV_JUNK_SCAN_DONE"
"""


def _is_int(tok: str) -> bool:
    return bool(re.fullmatch(r"-?\d+", tok))


def _strip_outer_parens(text: str) -> str:
    s = text.strip()
    while len(s) >= 2 and s[0] == "(" and s[-1] == ")":
        depth = 0
        matched_end = True
        for i, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and i < len(s) - 1:
                    matched_end = False
                    break
        if matched_end and depth == 0:
            s = s[1:-1].strip()
        else:
            break
    return s


def _split_top_level_and(prop: str) -> list[str]:
    """Split a proposition on top-level conjunctions (`∧` or `/\\`)."""
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    i = 0
    n = len(prop)
    while i < n:
        ch = prop[i]
        if ch in "([{":
            depth += 1
            buf.append(ch)
            i += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
            buf.append(ch)
            i += 1
        elif depth == 0 and ch == "∧":
            parts.append("".join(buf).strip())
            buf = []
            i += 1
        elif depth == 0 and ch == "/" and i + 1 < n and prop[i + 1] == "\\":
            parts.append("".join(buf).strip())
            buf = []
            i += 2
        else:
            buf.append(ch)
            i += 1
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _extract_top_level_binders(hyps: str) -> list[tuple[str, str]]:
    """Extract top-level `(names : type)` / `{names : type}` / `[names : type]` binders."""
    binders: list[tuple[str, str]] = []
    i = 0
    n = len(hyps)
    while i < n:
        ch = hyps[i]
        if ch in "([{":
            close = {"(": ")", "[": "]", "{": "}"}[ch]
            depth = 1
            start = i + 1
            i += 1
            while i < n and depth > 0:
                if hyps[i] == ch:
                    depth += 1
                elif hyps[i] == close:
                    depth -= 1
                i += 1
            inner = hyps[start : i - 1].strip() if depth == 0 else hyps[start:].strip()
            # Find top-level `:` inside the binder
            bdepth = 0
            colon_idx = -1
            for j, c in enumerate(inner):
                if c in "([{":
                    bdepth += 1
                elif c in ")]}":
                    bdepth = max(0, bdepth - 1)
                elif c == ":" and bdepth == 0:
                    colon_idx = j
                    break
            if colon_idx != -1:
                names = inner[:colon_idx].strip()
                btype = inner[colon_idx + 1 :].strip()
                binders.append((names, btype))
            elif inner:
                binders.append(("", inner))
        else:
            i += 1
    return binders


def _split_hypotheses_and_conclusion(sig: str) -> tuple[str, str]:
    """Split a theorem signature into binder/hypothesis prefix and conclusion."""
    depth = 0
    last_top_colon = -1
    i = 0
    n = len(sig)
    while i < n:
        ch = sig[i]
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif ch == ":" and depth == 0:
            if i + 1 < n and sig[i + 1] == "=":
                i += 2
                continue
            last_top_colon = i
        i += 1
    if last_top_colon == -1:
        return "", sig
    return sig[:last_top_colon], sig[last_top_colon + 1 :]


def _extract_typed_vars(hyps: str) -> tuple[set[str], set[str]]:
    """Extract variables explicitly typed `Nat` or `Int` from top-level binders."""
    nat_vars: set[str] = set()
    int_vars: set[str] = set()
    for names, btype in _extract_top_level_binders(hyps):
        bt = _strip_outer_parens(btype)
        target: set[str] | None = None
        if re.fullmatch(r"Nat", bt):
            target = nat_vars
        elif re.fullmatch(r"Int", bt):
            target = int_vars
        if target is not None:
            for tok in names.split():
                if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", tok):
                    target.add(tok)
    return nat_vars, int_vars


def _has_nonzero_guard(var: str, context: str) -> bool:
    if _is_int(var):
        return int(var) != 0
    v = re.escape(var)
    patterns = [
        rf"\b{v}\s*(?:!=|≠|>)\s*0\b",
        rf"\b0\s*(?:!=|≠|<)\s*{v}\b",
        rf"\b{v}\s*(?:>=|≥)\s*[1-9]\d*\b",
        rf"\b[1-9]\d*\s*(?:<=|≤)\s*{v}\b",
        rf"\bNeZero\s+{v}\b",
        rf"\b{v}\s*=\s*[1-9]\d*\b",
    ]
    return any(re.search(p, context) for p in patterns)


def _has_sub_guard(lhs: str, rhs: str, context: str) -> bool:
    if _is_int(lhs) and _is_int(rhs):
        return int(rhs) <= int(lhs)
    if _is_int(rhs) and int(rhs) == 0:
        return True
    a = re.escape(lhs)
    b = re.escape(rhs)
    patterns = [
        rf"\b{b}\s*(?:<=|≤|<)\s*{a}\b",
        rf"\b{a}\s*(?:>=|≥|>)\s*{b}\b",
    ]
    if any(re.search(p, context) for p in patterns):
        return True
    if _is_int(rhs):
        rval = int(rhs)
        for m in re.finditer(rf"\b{a}\s*(>=|≥|>)\s*(\d+)\b", context):
            op, num = m.group(1), int(m.group(2))
            if (op in (">=", "≥") and num >= rval) or (op == ">" and num + 1 >= rval):
                return True
        for m in re.finditer(rf"\b(\d+)\s*(<=|≤|<)\s*{a}\b", context):
            num, op = int(m.group(1)), m.group(2)
            if (op in ("<=", "≤") and num >= rval) or (op == "<" and num + 1 >= rval):
                return True
    return False


def _has_nonneg_guard(var: str, context: str) -> bool:
    v = re.escape(var)
    patterns = [
        rf"\b0\s*(?:<=|≤|<)\s*{v}\b",
        rf"\b{v}\s*(?:>=|≥|>)\s*0\b",
    ]
    return any(re.search(p, context) for p in patterns)


def _check_vacuous_hypotheses(hyps: str, nat_vars: set[str], int_vars: set[str] | None = None) -> list[str]:
    """Detect trivially unsatisfiable hypothesis conjunctions without false positives on Or/Rat/arithmetic eqs."""
    reasons: list[str] = []
    discrete_vars = set(nat_vars) | set(int_vars or set())

    # Track integer interval [lo, hi] ONLY for variables explicitly typed Nat or Int
    bounds: dict[str, list[int | None]] = {v: [0, None] for v in nat_vars}
    for v in (int_vars or set()):
        bounds.setdefault(v, [None, None])
    neq_vals: dict[str, set[int]] = {}

    def _upd(var: str, op: str, val: int) -> None:
        if var not in discrete_vars:
            return
        lo, hi = bounds.get(var, [None, None])
        if op in ("<=", "≤"):
            hi = val if hi is None else min(hi, val)
        elif op == "<":
            hi = val - 1 if hi is None else min(hi, val - 1)
        elif op in (">=", "≥"):
            lo = val if lo is None else max(lo, val)
        elif op == ">":
            lo = val + 1 if lo is None else max(lo, val + 1)
        elif op == "=":
            lo = val if lo is None else max(lo, val)
            hi = val if hi is None else min(hi, val)
        elif op in ("!=", "≠"):
            neq_vals.setdefault(var, set()).add(val)
        bounds[var] = [lo, hi]

    flip = {"<": ">", ">": "<", "<=": ">=", "≤": "≥", ">=": "<=", "≥": "≤", "=": "=", "!=": "!=", "≠": "≠"}

    for _names, raw_prop in _extract_top_level_binders(hyps):
        prop = _strip_outer_parens(raw_prop)
        # Never flatten disjunctions, negations, implications, or quantifiers into a conjunctive interval
        if NON_CONJ_CONNECTIVE_RE.search(prop):
            continue
        for raw_clause in _split_top_level_and(prop):
            clause = _strip_outer_parens(raw_clause)
            if not clause or NON_CONJ_CONNECTIVE_RE.search(clause):
                continue
            if clause == "False":
                reasons.append("hypothesis assumes `False` directly")
                continue
            # Standalone literal comparison (never matches substrings like `1 = 2` inside `a + 1 = 2`)
            lm = ATOMIC_LITERAL_CMP_RE.match(clause)
            if lm:
                a, op, b = int(lm.group(1)), lm.group(2), int(lm.group(3))
                ok = {
                    "=": a == b,
                    "<": a < b,
                    ">": a > b,
                    "<=": a <= b,
                    "≤": a <= b,
                    ">=": a >= b,
                    "≥": a >= b,
                    "!=": a != b,
                    "≠": a != b,
                }[op]
                if not ok:
                    reasons.append(f"contradictory literal comparison `{clause}`")
                continue
            # Standalone simple variable vs integer literal comparison (only for Nat/Int typed vars)
            vm = ATOMIC_VAR_OP_NUM_RE.match(clause)
            if vm:
                _upd(vm.group(1), vm.group(2), int(vm.group(3)))
                continue
            nm = ATOMIC_NUM_OP_VAR_RE.match(clause)
            if nm:
                _upd(nm.group(3), flip[nm.group(2)], int(nm.group(1)))

    for var, (lo, hi) in sorted(bounds.items()):
        if lo is not None and hi is not None:
            if lo > hi:
                reasons.append(f"unsatisfiable bounds on `{var}`: lower={lo} > upper={hi}")
            elif lo == hi and lo in neq_vals.get(var, set()):
                reasons.append(f"unsatisfiable equality/inequality on `{var}`: {var} = {lo} and {var} != {lo}")
    return reasons


def lint_proof_modularity(
    root: Path,
    max_proof_lines: int = 80,
    max_indent_spaces: int = 16,
) -> dict:
    """Measure proof modularity & bounded repairability across `.lean` files (Gate 2)."""
    findings: list[dict] = []
    max_observed_lines = 0
    theorems_measured = 0

    for fp in sorted(root.rglob("*.lean")):
        if ".lake" in fp.parts:
            continue
        rel = fp.relative_to(root).as_posix()
        raw_lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
        stripped = strip_lean_comments("\n".join(raw_lines))

        # Locate theorem/lemma ranges
        thm_starts: list[tuple[int, str]] = []
        decl_boundaries: list[int] = []
        for lineno, clean_line in stripped:
            if ANY_TOP_DECL_RE.match(clean_line) and not clean_line.startswith(" "):
                decl_boundaries.append(lineno)
            m = DECL_START_RE.match(clean_line)
            if m:
                thm_starts.append((lineno, m.group(1)))

        total_lines = len(stripped)
        for idx, (start_ln, thm_name) in enumerate(thm_starts):
            # End of this theorem is the next top-level declaration after start_ln
            end_ln = total_lines + 1
            for b in decl_boundaries:
                if b > start_ln:
                    end_ln = b
                    break
            block = stripped[start_ln - 1 : end_ln - 1]
            # Trim trailing empty lines
            while block and not block[-1][1].strip():
                block.pop()
            proof_lines = len(block)
            theorems_measured += 1
            max_observed_lines = max(max_observed_lines, proof_lines)

            if proof_lines > max_proof_lines:
                findings.append({
                    "file": rel,
                    "line": start_ln,
                    "theorem": thm_name,
                    "rule": "monolithic_proof",
                    "detail": f"proof spans {proof_lines} lines (limit {max_proof_lines}); factor into `have` subgoals or helper lemmas",
                })

            max_indent = 0
            simp_star_line = 0
            for ln, txt in block:
                if txt.strip():
                    indent = len(txt) - len(txt.lstrip(" "))
                    max_indent = max(max_indent, indent)
                if not simp_star_line and UNBOUNDED_SIMP_STAR_RE.search(txt):
                    simp_star_line = ln

            if simp_star_line:
                findings.append({
                    "file": rel,
                    "line": simp_star_line,
                    "theorem": thm_name,
                    "rule": "unbounded_simp_star",
                    "detail": "unbounded `simp [*]` degrades repairability and stability; prefer `simp only [...]`",
                })

            if max_indent > max_indent_spaces:
                findings.append({
                    "file": rel,
                    "line": start_ln,
                    "theorem": thm_name,
                    "rule": "deep_proof_nesting",
                    "detail": f"max indentation {max_indent} spaces exceeds {max_indent_spaces}; decompose nested branches",
                })

    return {
        "theorems_measured": theorems_measured,
        "max_proof_lines": max_observed_lines,
        "warnings": len(findings),
        "findings": findings,
    }


def lint_lean_dir(
    root: Path,
    max_proof_lines: int = 80,
    max_indent_spaces: int = 16,
    strict_modularity: bool = False,
) -> dict:
    """Scan all `.lean` files under `root` for unguarded junk values, vacuous hypotheses, and proof modularity."""
    findings: list[dict] = []
    files_scanned = 0
    theorems_scanned = 0

    for fp in sorted(root.rglob("*.lean")):
        if ".lake" in fp.parts:
            continue
        files_scanned += 1
        rel = fp.relative_to(root).as_posix()
        raw_lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
        stripped = strip_lean_comments("\n".join(raw_lines))

        in_decl = False
        decl_name = ""
        decl_start_line = 0
        decl_buf: list[str] = []
        allow_unguarded = False

        for (lineno, clean_line), raw_line in zip(stripped, raw_lines):
            if not in_decl:
                m = DECL_START_RE.match(clean_line)
                if m:
                    in_decl = True
                    decl_name = m.group(1)
                    decl_start_line = lineno
                    decl_buf = [clean_line]
                    allow_unguarded = bool(ALLOW_UNGUARDED_RE.search(raw_line))
            else:
                decl_buf.append(clean_line)
                if ALLOW_UNGUARDED_RE.search(raw_line):
                    allow_unguarded = True

            if in_decl and ":=" in clean_line:
                theorems_scanned += 1
                full_decl = " ".join(decl_buf)
                sig = full_decl.split(":=", 1)[0]
                sig_after_name = re.sub(
                    r"^\s*(?:@\[[^\]]*\]\s*)*(?:(?:private|protected|noncomputable)\s+)*(?:theorem|lemma)\s+[\w.']+\s*",
                    "",
                    sig,
                )
                hyps, concl = _split_hypotheses_and_conclusion(sig_after_name)
                nat_vars, int_vars = _extract_typed_vars(hyps)
                arrow_parts = re.split(r"(?:→|->)", concl)
                antecedents = " ".join(arrow_parts[:-1]) if len(arrow_parts) > 1 else ""
                guard_ctx = hyps + " " + antecedents

                # 1. Vacuous hypothesis check (always enforced)
                for reason in _check_vacuous_hypotheses(hyps, nat_vars, int_vars):
                    findings.append({
                        "file": rel,
                        "line": decl_start_line,
                        "theorem": decl_name,
                        "rule": "vacuous_hypothesis",
                        "detail": reason,
                    })

                # 2. Guard-aware junk-value checks (unless explicitly opted out with reason)
                if not allow_unguarded:
                    for dm in DIV_MOD_RE.finditer(sig_after_name):
                        divisor = dm.group(1) or dm.group(3)
                        if divisor and not _has_nonzero_guard(divisor, guard_ctx):
                            findings.append({
                                "file": rel,
                                "line": decl_start_line,
                                "theorem": decl_name,
                                "rule": "unguarded_div_or_mod",
                                "detail": f"divisor `{divisor}` lacks non-zero guard (`{divisor} != 0` / `0 < {divisor}`)",
                            })

                    for sm in NAT_SUB_RE.finditer(sig_after_name):
                        lhs = sm.group(1) or sm.group(3)
                        rhs = sm.group(2) or sm.group(4)
                        if not lhs or not rhs:
                            continue
                        is_nat_sub = sm.group(1) is not None or lhs in nat_vars or rhs in nat_vars
                        if is_nat_sub and not _has_sub_guard(lhs, rhs, guard_ctx):
                            findings.append({
                                "file": rel,
                                "line": decl_start_line,
                                "theorem": decl_name,
                                "rule": "unguarded_nat_sub",
                                "detail": f"Nat subtraction `{lhs} - {rhs}` lacks domain guard (`{rhs} <= {lhs}`)",
                            })

                    for im in INT_TONAT_RE.finditer(sig_after_name):
                        arg = im.group(1)
                        if not _has_nonneg_guard(arg, guard_ctx):
                            findings.append({
                                "file": rel,
                                "line": decl_start_line,
                                "theorem": decl_name,
                                "rule": "unguarded_int_tonat",
                                "detail": f"`Int.toNat {arg}` lacks non-negativity guard (`0 <= {arg}`)",
                            })

                in_decl = False
                decl_buf = []

    modularity = lint_proof_modularity(root, max_proof_lines=max_proof_lines, max_indent_spaces=max_indent_spaces)
    if strict_modularity and modularity["findings"]:
        findings.extend(modularity["findings"])

    return {
        "status": "PASS" if not findings else "FAIL",
        "files_scanned": files_scanned,
        "theorems_scanned": theorems_scanned,
        "violations": len(findings),
        "findings": findings,
        "modularity": modularity,
    }


def parse_env_scan_output(stdout: str) -> dict:
    """Parse structured MetaM Expr AST output lines from ENV_JUNK_LEAN_TEMPLATE."""
    candidates: list[str] = []
    vacuous: list[dict] = []
    unguarded: list[dict] = []
    for ln in stdout.splitlines():
        if ln.startswith("ENV_JUNK_CANDIDATE:"):
            candidates.append(ln.split(":", 1)[1].strip())
        elif ln.startswith("ENV_VACUOUS:"):
            parts = ln.split(":", 1)[1].split("::", 1)
            vacuous.append({"theorem": parts[0].strip(), "detail": parts[1].strip() if len(parts) > 1 else ""})
        elif ln.startswith("ENV_UNGUARDED:"):
            parts = ln.split(":", 1)[1].split("::", 1)
            unguarded.append({"theorem": parts[0].strip(), "const": parts[1].strip() if len(parts) > 1 else ""})
    return {
        "env_candidates": candidates,
        "env_vacuous": vacuous,
        "env_unguarded": unguarded,
    }


def _scan_counts(stdout: str, names: list[str], root: Path) -> dict:
    records = [s for s in stdout.splitlines() if s.startswith("ENV_")]
    if not records or records[-1] != "ENV_JUNK_SCAN_DONE" or records.count("ENV_JUNK_SCAN_DONE") != 1:
        raise ValueError("Expected one terminal ENV_JUNK_SCAN_DONE marker")
    counts = {}
    for line in records[:-1]:
        if re.fullmatch(r"ENV_(JUNK_CANDIDATE|VACUOUS|UNGUARDED):.+::.+", line):
            continue
        match = re.fullmatch(r"ENV_JUNK_MODULE:([0-9]{1,12}):([0-9]{1,12}):(.+)", line)
        if not match:
            raise ValueError(f"Malformed scan record: {line[:120]}")
        decls, checked = map(int, match.group(1, 2))
        module = match.group(3)
        if module in counts or checked > decls:
            raise ValueError(f"Duplicate or inconsistent counts for {module}")
        # A definitions-only module is legitimate. A stale/empty .olean for a
        # file containing a theorem must not be mistaken for such a module.
        source = root.joinpath(*module.split(".")).with_suffix(".lean")
        if module in names and source.is_file():
            lines = strip_lean_comments(source.read_text(encoding="utf-8"))
            expected = sum(bool(DECL_START_RE.match(text)) for _, text in lines)
            if checked < expected:
                raise ValueError(f"{module}: checked {checked} theorems, expected at least {expected}")
        counts[module] = {"declarations": decls, "theorems": checked}
    if not any(c["declarations"] for c in counts.values()):
        raise ValueError("No declarations found in the selected modules")
    if list(counts) != names:
        raise ValueError("Missing or unexpected module counts")
    return counts


def run_env_junk_scan(root: Path, modules: list[str]) -> dict:
    """Check all selected compiled modules and verify that the scan actually ran."""
    try:
        names = lean_module_names(root, modules)
        if not names:
            raise ValueError("No Lean modules found")
        script = ENV_JUNK_LEAN_TEMPLATE.format(
            imports="\n".join(f"import {m}" for m in names.values()),
            module_names=", ".join("`" + m for m in names.values()),
        )
        proc = subprocess.run(
            ["lake", "env", "lean", "--stdin"], input=script, cwd=root,
            capture_output=True, text=True, check=False, timeout=300,
        )
        if proc.returncode:
            raise ValueError(f"Lean scan failed ({proc.returncode}): {(proc.stderr or proc.stdout)[-400:]}")
        counts = _scan_counts(proc.stdout, list(names), root)
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        return {"status": "FAIL", "detail": str(exc)}
    parsed = parse_env_scan_output(proc.stdout)
    return {
        "status": "FAIL" if parsed["env_vacuous"] or parsed["env_unguarded"] else "PASS",
        "modules_checked": len(counts),
        "declarations_checked": sum(c["declarations"] for c in counts.values()),
        "theorems_checked": sum(c["theorems"] for c in counts.values()),
        "modules_without_theorems": [m for m, c in counts.items() if not c["theorems"]],
        "module_counts": counts,
        **parsed,
        "stderr": proc.stderr[-400:],
    }


def _namespace_at_offset(clean: str, offset: int) -> str:
    """Compute the active dot-separated Lean `namespace` prefix at character `offset`."""
    stack: list[str] = []
    for line in clean[:offset].splitlines():
        s = line.strip()
        m_ns = re.match(r"^namespace\s+([A-Za-z0-9_.']+)\b", s)
        if m_ns:
            stack.append(m_ns.group(1))
            continue
        m_end = re.match(r"^end(?:\s+([A-Za-z0-9_.']+))?\b", s)
        if m_end and stack:
            target = m_end.group(1)
            if target is None or stack[-1] == target:
                stack.pop()
            elif target in stack:
                while stack and stack[-1] != target:
                    stack.pop()
                if stack:
                    stack.pop()
    return ".".join(stack)


def generate_premise_mutants(
    lean_text: str, target_theorems: set[str] | None = None, *, selected: list[str] | None = None,
) -> list[dict]:
    """Generate premise-drop mutants by removing one proposition guard binder at a time from theorems."""
    mutants: list[dict] = []
    # Match single- or multi-line `theorem/lemma <name> <binders> : <concl> :=`
    decl_re = re.compile(
        r"(?m)^([ \t]*(?:@\[[^\]]*\]\s*)*(?:(?:private|protected|noncomputable)\s+)*(?:theorem|lemma)\s+(«[^»\n]+»|[\w.']+)\s*)(.*?)(:=)",
        re.DOTALL,
    )
    prop_guard_re = re.compile(r"(<=|≤|>=|≥|<|>|=|!=|≠|\bNeZero\b|\bFalse\b)")

    # Keep original offsets so a mutation deletes only the selected binder.
    clean = "\n".join(line for _, line in strip_lean_comments(lean_text, preserve_columns=True))
    for m in decl_re.finditer(clean):
        short_name = m.group(2)
        ns = _namespace_at_offset(clean, m.start())
        full_name = f"{ns}.{short_name}" if ns else short_name
        matched_key = short_name
        if target_theorems is not None:
            if full_name in target_theorems:
                matched_key = full_name
            elif short_name in target_theorems:
                matched_key = short_name
            else:
                continue
        thm_name = matched_key
        if selected is not None:
            selected.append(thm_name)
        sig = m.group(3)
        hyps, _ = _split_hypotheses_and_conclusion(sig)
        # Find parenthesized binders in `hyps` with spans
        i = 0
        n = len(hyps)
        while i < n:
            if hyps[i] == "(":
                depth = 1
                start = i
                i += 1
                while i < n and depth > 0:
                    if hyps[i] == "(":
                        depth += 1
                    elif hyps[i] == ")":
                        depth -= 1
                    i += 1
                binder_text = hyps[start:i]
                if ":" in binder_text and prop_guard_re.search(binder_text.split(":", 1)[1]):
                    pos = m.start(3)
                    mutated_source = lean_text[:pos + start] + lean_text[pos + i:]
                    mutants.append({
                        "theorem": thm_name,
                        "dropped_premise": binder_text.strip(),
                        "mutated_source": mutated_source,
                    })
            else:
                i += 1
    return mutants


def default_mutation_jobs() -> int:
    """Default worker count for --spec-mutation (bounded to avoid OOM/oversubscription)."""
    return max(1, min(os.cpu_count() or 1, 12))


def _resolve_lake_env(cwd: Path) -> tuple[str, dict[str, str]]:
    """Resolve `lake env` once and return `(lean_executable, env_dict)` for direct `lean --stdin` calls."""
    probe_code = (
        "import json, os, shutil; "
        "print(json.dumps({'lean': shutil.which('lean') or 'lean', 'env': dict(os.environ)}))"
    )
    proc = subprocess.run(
        ["lake", "env", sys.executable, "-c", probe_code],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if proc.returncode != 0:
        raise ValueError(f"Failed to resolve lake env: {(proc.stderr or proc.stdout)[-400:]}")
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    if not lines:
        raise ValueError("Failed to resolve lake env: empty probe output")
    try:
        payload = json.loads(lines[-1])
        lean_bin = str(payload["lean"])
        env_map = {str(k): str(v) for k, v in payload["env"].items()}
    except (ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"Failed to parse lake env probe output: {exc}") from exc
    return lean_bin, env_map


def _lean_proves(
    source: str,
    cwd: Path,
    *,
    lean_bin: str | None = None,
    env: dict[str, str] | None = None,
    lean_threads: int | None = None,
) -> bool:
    if lean_bin is not None:
        cmd = [lean_bin]
        if lean_threads is not None and lean_threads >= 1:
            cmd.extend(["-j", str(lean_threads)])
        cmd.append("--stdin")
    else:
        cmd = ["lake", "env", "lean"]
        if lean_threads is not None and lean_threads >= 1:
            cmd.extend(["-j", str(lean_threads)])
        cmd.append("--stdin")
    proc = subprocess.run(
        cmd,
        input=source,
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if proc.returncode == 0:
        return True
    if proc.returncode == 1 and re.search(r"^<stdin>:\d+:\d+: error", proc.stdout, re.MULTILINE):
        return False
    raise ValueError(f"Lean did not check the file: {(proc.stderr or proc.stdout)[-400:]}")


def run_spec_premise_mutation(
    root: Path,
    locks_file: Path | None = None,
    check_fn: Callable[[str, Path], bool] | None = None,
    jobs: int | None = None,
) -> dict:
    """Run each selected guard deletion, reporting missing targets and uncovered theorems."""
    workers = default_mutation_jobs() if jobs is None else jobs
    selected: list[str] = []
    results: list[dict] = []
    eligible: set[str] = set()
    error = ""
    try:
        if workers < 1:
            raise ValueError(f"jobs must be >= 1, got {workers}")
        targets = mutation_scope(root, locks_file) if locks_file is not None else None
        file_batches: list[tuple[str, str, list[dict]]] = []
        for fp in sorted(root.rglob("*.lean")):
            if ".lake" in fp.parts or fp.name == "lakefile.lean":
                continue
            rel = fp.relative_to(root).as_posix()
            src = fp.read_text(encoding="utf-8")
            mutations = generate_premise_mutants(src, targets, selected=selected)
            if mutations:
                file_batches.append((rel, src, mutations))

        if file_batches:
            if check_fn is not None:
                checker = check_fn
            else:
                lean_bin, lake_env = _resolve_lake_env(root)
                per_proc_threads = 1 if workers > 1 else None

                def checker(source: str, cwd: Path) -> bool:
                    return _lean_proves(
                        source,
                        cwd,
                        lean_bin=lean_bin,
                        env=lake_env,
                        lean_threads=per_proc_threads,
                    )

            def _run_many(sources: list[str]) -> list[bool]:
                if workers == 1 or len(sources) <= 1:
                    return [checker(s, root) for s in sources]
                with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, len(sources))) as pool:
                    futures = [pool.submit(checker, s, root) for s in sources]
                    out: list[bool] = []
                    try:
                        for fut in futures:
                            out.append(fut.result())
                    except Exception:
                        for pending in futures:
                            pending.cancel()
                        raise
                    return out

            base_ok = _run_many([src for _, src, _ in file_batches])
            for (rel, _, _), ok in zip(file_batches, base_ok):
                if not ok:
                    raise ValueError(f"Unmodified file does not compile: {rel}")

            flat_meta: list[tuple[str, dict]] = []
            flat_sources: list[str] = []
            for rel, _, mutations in file_batches:
                for mut in mutations:
                    eligible.add(mut["theorem"])
                    flat_meta.append((rel, mut))
                    flat_sources.append(mut["mutated_source"])

            survived_flags = _run_many(flat_sources)
            for (rel, mut), survived in zip(flat_meta, survived_flags):
                results.append({
                    "file": rel,
                    "theorem": mut["theorem"],
                    "dropped_premise": mut["dropped_premise"],
                    "outcome": "SURVIVED" if survived else "KILLED",
                })

        if targets is not None:
            missing = targets.difference(selected)
            if missing or len(selected) != len(targets):
                raise ValueError(f"Unmatched or ambiguous lock targets: {sorted(missing)}")
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        error = str(exc) or type(exc).__name__
    survivors = sum(r["outcome"] == "SURVIVED" for r in results)
    status = "FAIL" if error or survivors else ("PASS" if results else "NOT_APPLICABLE")
    return {
        "status": status, "detail": error or ("No supported guard binders" if not results else ""),
        "theorems_selected": len(selected),
        "without_supported_guard": sorted(set(selected) - eligible),
        "total_mutants": len(results), "killed": len(results) - survivors,
        "survived": survivors, "mutants": results,
    }


def run_self_test() -> int:
    """Self-tests covering #745 Or/Rat/Real, guarded/unguarded junk pairs, spec mutation, and PR #35 env scan."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        # 1. #745 Positive cases: Or/Rat/Real/arithmetic eqs + properly guarded Nat.sub/div/Int.toNat
        (root / "Clean.lean").write_text(
            "theorem rat_open_ok (x : Rat) (h1 : 0 < x) (h2 : x < 1) : True := by trivial\n"
            "theorem real_open_ok (x : Real) (h1 : 0 < x) (h2 : x < 1) : True := by trivial\n"
            "theorem or_branch_ok (n : Nat) (h : n < 1 ∨ 2 < n) : True := by trivial\n"
            "theorem arith_eq_ok (a b : Nat) (h : a + 1 = 2) : True := by trivial\n"
            "theorem guarded_ops_ok (a b d : Nat) (z : Int) (hSub : b ≤ a) (hDiv : 0 < d) (hZ : 0 ≤ z) : "
            "a - b + a / d + Int.toNat z = a - b + a / d + Int.toNat z := rfl\n",
            encoding="utf-8",
        )
        ok_res = lint_lean_dir(root)
        assert ok_res["status"] == "PASS" and ok_res["violations"] == 0, f"Clean #745 fixture failed: {ok_res}"

        # 2. Negative vacuous & unguarded cases
        neg_dir = root / "neg"
        neg_dir.mkdir()
        (neg_dir / "Bad.lean").write_text(
            "theorem vac_nat (n : Nat) (h1 : n < 1) (h2 : 2 < n) : False := by omega\n"
            "theorem vac_eq_neq (n : Nat) (h1 : n = 0) (h2 : n ≠ 0) : False := by omega\n"
            "theorem vac_lit (h : 1 = 2) : False := by omega\n"
            "theorem vac_false (h : False) : 1 = 2 := False.elim h\n"
            "theorem vac_int (z : Int) (h1 : z > 5) (h2 : z < 2) : False := by omega\n"
            "theorem unguarded_sub (a b : Nat) : a - b ≤ a := Nat.sub_le a b\n"
            "theorem unguarded_div (a d : Nat) : a / d ≤ a := Nat.div_le_self a d\n"
            "theorem unguarded_tonat (z : Int) : 0 ≤ Int.toNat z := Nat.zero_le _\n",
            encoding="utf-8",
        )
        bad_res = lint_lean_dir(neg_dir)
        assert bad_res["status"] == "FAIL", f"Negative fixture unexpectedly passed: {bad_res}"
        rules = {f["theorem"]: f["rule"] for f in bad_res["findings"]}
        for t in ("vac_nat", "vac_eq_neq", "vac_lit", "vac_false", "vac_int"):
            assert rules.get(t) == "vacuous_hypothesis", f"Expected vacuous_hypothesis for {t}, got {rules}"
        assert rules.get("unguarded_sub") == "unguarded_nat_sub", rules
        assert rules.get("unguarded_div") == "unguarded_div_or_mod", rules
        assert rules.get("unguarded_tonat") == "unguarded_int_tonat", rules

        # 3. Spec premise mutation self-test (used guard -> KILLED/PASS; unused guard -> SURVIVED/FAIL; build err -> FAIL)
        mut_dir = root / "mut"
        mut_dir.mkdir()
        (mut_dir / "Used.lean").write_text(
            "theorem used_guard (a b : Nat) (h : b ≤ a) : a - b + b = a := by omega\n",
            encoding="utf-8",
        )
        res_killed = run_spec_premise_mutation(mut_dir, check_fn=lambda src, _r: "(h : b ≤ a)" in src)
        assert res_killed["status"] == "PASS" and res_killed["killed"] == 1 and res_killed["survived"] == 0, res_killed
        res_surv = run_spec_premise_mutation(mut_dir, check_fn=lambda _src, _r: True)
        assert res_surv["status"] == "FAIL" and res_surv["survived"] == 1, res_surv
        res_bad_src = run_spec_premise_mutation(mut_dir, check_fn=lambda _src, _r: False)
        assert res_bad_src["status"] == "FAIL" and "does not compile" in res_bad_src["detail"], res_bad_src
        res_bad_jobs = run_spec_premise_mutation(mut_dir, check_fn=lambda _src, _r: True, jobs=0)
        assert res_bad_jobs["status"] == "FAIL" and "jobs must be >= 1" in res_bad_jobs["detail"], res_bad_jobs

        # 3b. #1692 Parallel determinism & out-of-order completion parity (jobs=1 == jobs=4)
        par_dir = root / "par_mut"
        par_dir.mkdir()
        (par_dir / "A.lean").write_text(
            "theorem guard_a (a b : Nat) (hA : b ≤ a) : a - b + b = a := by omega\n",
            encoding="utf-8",
        )
        (par_dir / "B.lean").write_text(
            "theorem guard_b (a d : Nat) (hB : 0 < d) : a / d ≤ a := Nat.div_le_self a d\n",
            encoding="utf-8",
        )
        (par_dir / "C.lean").write_text(
            "theorem guard_c (z : Int) (hC : 0 ≤ z) : 0 ≤ Int.toNat z := Nat.zero_le _\n",
            encoding="utf-8",
        )

        def _delayed_check(src: str, _r: Path) -> bool:
            if "guard_a" in src:
                time.sleep(0.03)
                return "(hA : b ≤ a)" in src
            if "guard_b" in src:
                time.sleep(0.015)
                return "(hB : 0 < d)" in src
            return "(hC : 0 ≤ z)" in src

        res_serial = run_spec_premise_mutation(par_dir, check_fn=_delayed_check, jobs=1)
        res_parallel = run_spec_premise_mutation(par_dir, check_fn=_delayed_check, jobs=4)
        assert res_serial["status"] == "PASS" and res_serial["killed"] == 3, res_serial
        assert res_parallel == res_serial, f"Parallel mismatch:\n{res_parallel}\n!=\n{res_serial}"

        def _survive_b(src: str, _r: Path) -> bool:
            return True if "guard_b" in src else _delayed_check(src, _r)

        res_par_surv = run_spec_premise_mutation(par_dir, check_fn=_survive_b, jobs=4)
        assert res_par_surv["status"] == "FAIL" and res_par_surv["survived"] == 1, res_par_surv
        assert [m["theorem"] for m in res_par_surv["mutants"]] == ["guard_a", "guard_b", "guard_c"], res_par_surv

        def _fail_base_b(src: str, _r: Path) -> bool:
            return "guard_b" not in src

        res_par_base = run_spec_premise_mutation(par_dir, check_fn=_fail_base_b, jobs=4)
        assert res_par_base["status"] == "FAIL" and "Unmodified file does not compile: B.lean" in res_par_base["detail"], res_par_base

        # 4. _scan_counts fail-closed check (missing DONE marker or 0 decls must fail closed)
        for bad_out in ("ENV_JUNK_MODULE:1:1:Probe\n", "ENV_JUNK_MODULE:0:0:Probe\nENV_JUNK_SCAN_DONE\n"):
            try:
                _scan_counts(bad_out, ["Probe"], root)
                raise AssertionError(f"Expected _scan_counts to reject {bad_out!r}")
            except ValueError:
                pass

        # 5. Live Factory PR #35 Probe.lean check via `env.header.moduleData` (when `lake` is available)
        env_probe_note = "lake skipped"
        if shutil.which("lake"):
            probe_dir = root / "probe35"
            probe_dir.mkdir()
            tc_src = Path(__file__).resolve().parent.parent / "spec" / "lean-toolchain"
            tc = tc_src.read_text(encoding="utf-8").strip() if tc_src.is_file() else "leanprover/lean4:v4.36.0"
            (probe_dir / "lean-toolchain").write_text(tc + "\n", encoding="utf-8")
            (probe_dir / "lakefile.toml").write_text('name = "probe"\n[[lean_lib]]\nname = "Probe"\n', encoding="utf-8")
            (probe_dir / "Probe.lean").write_text(
                "theorem subProbe (n : Nat) : Nat.sub (n + 0) 1 ≤ n := Nat.sub_le n 1\n",
                encoding="utf-8",
            )
            subprocess.run(["lake", "build", "Probe"], cwd=probe_dir, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            env_res = run_env_junk_scan(probe_dir, ["Probe"])
            assert env_res["modules_checked"] == 1 and env_res["theorems_checked"] >= 1, env_res
            cands = env_res.get("env_candidates", [])
            assert any("subProbe" in str(c) and "Nat.sub" in str(c) for c in cands), env_res
            lean_bin, lake_env = _resolve_lake_env(probe_dir)
            assert _lean_proves("theorem ok1692 : True := trivial\n", probe_dir, lean_bin=lean_bin, env=lake_env, lean_threads=1) is True
            assert _lean_proves("theorem bad1692 : False := trivial\n", probe_dir, lean_bin=lean_bin, env=lake_env, lean_threads=1) is False
            env_probe_note = "PR #35 Probe.lean moduleData scan & #1692 lake env reuse verified"

    print(
        "[PASS] Spec faithfulness self-test: 5 clean (#745 Or/Rat/Real/arith/guarded) + "
        f"8 negative (5 vacuous + 3 unguarded) + premise-mutation (kill/survive/compile-fail) + {env_probe_note}."
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Guard-Aware Junk-Value, Vacuous-Hypothesis, Spec-Mutation & Modularity Linter for Lean 4.")
    parser.add_argument("spec_dir", nargs="?", default=None, help="Root directory containing .lean files")
    parser.add_argument("--self-test", action="store_true", help="Run built-in faithfulness, mutation & PR #35 self-tests")
    parser.add_argument("--env-check", action="store_true", help="Also run MetaM Expr AST scan via `lake env lean`")
    parser.add_argument("--module", action="append", default=[], help="Module(s) for --env-check")
    parser.add_argument("--spec-mutation", action="store_true", help="Run Spec Premise Mutation Testing via `lake env lean`")
    parser.add_argument("--locks", default=None, help="Optional theorem_locks.json to scope --spec-mutation")
    parser.add_argument(
        "--jobs",
        type=int,
        default=None,
        help="Parallel worker count for --spec-mutation (default: min(cpu_count, 12))",
    )
    parser.add_argument("--max-proof-lines", type=int, default=80, help="Modularity threshold for max lines per theorem")
    parser.add_argument("--max-indent-spaces", type=int, default=16, help="Modularity threshold for max indentation spaces")
    parser.add_argument("--strict-modularity", action="store_true", help="Fail gate on proof modularity warnings")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()
    if not args.spec_dir:
        parser.error("spec_dir is required unless --self-test is passed")

    root = Path(args.spec_dir)
    if not root.is_dir():
        err = {"status": "FAIL", "violations": 1, "findings": [{"rule": "missing_spec_dir", "detail": str(root)}]}
        print(json.dumps(err, indent=2) if args.json else f"SPEC FAITHFULNESS FAIL: {root} not found")
        return 1

    res = lint_lean_dir(
        root,
        max_proof_lines=args.max_proof_lines,
        max_indent_spaces=args.max_indent_spaces,
        strict_modularity=args.strict_modularity,
    )
    if args.env_check:
        env_res = run_env_junk_scan(root, list(args.module))
        res["env_check"] = env_res
        if env_res["status"] != "PASS":
            res["status"] = "FAIL"
            res["violations"] += max(1, len(env_res.get("env_vacuous", [])) + len(env_res.get("env_unguarded", [])))
    if args.jobs is not None and args.jobs < 1:
        parser.error("--jobs must be >= 1")
    if args.spec_mutation:
        mut_res = run_spec_premise_mutation(
            root,
            Path(args.locks) if args.locks else None,
            jobs=args.jobs,
        )
        res["spec_mutation"] = mut_res
        if mut_res["status"] == "FAIL":
            res["status"] = "FAIL"
            res["violations"] += max(1, mut_res["survived"])

    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        mod = res["modularity"]
        if args.env_check:
            print(f"ENV CHECK {env_res['status']}: {env_res.get('theorems_checked', 0)} theorems, "
                  f"modules without theorems={env_res.get('modules_without_theorems', [])} {env_res.get('detail', '')}")
            for key in ("env_vacuous", "env_unguarded"):
                for finding in env_res.get(key, []):
                    print(f"  [{key}] {finding['theorem']} {finding.get('detail', finding.get('const'))}")
        if args.spec_mutation:
            print(f"SPEC MUTATION {mut_res['status']}: selected={mut_res['theorems_selected']}, "
                  f"tested={mut_res['total_mutants']}, killed={mut_res['killed']}, "
                  f"survived={mut_res['survived']} {mut_res['detail']}")
            for item in mut_res["mutants"]:
                if item["outcome"] == "SURVIVED":
                    print(f"  [SURVIVED] {item['file']} {item['theorem']} {item['dropped_premise']}")
        if res["status"] == "PASS":
            print(
                f"SPEC FAITHFULNESS PASS ({res['theorems_scanned']} theorems in {res['files_scanned']} files, "
                f"0 violations, modularity warnings={mod['warnings']}, max_proof_lines={mod['max_proof_lines']})"
            )
        else:
            print(f"SPEC FAITHFULNESS FAIL ({res['violations']} violations in {res['theorems_scanned']} theorems):")
            for f in res["findings"]:
                print(f"  [{f['rule']}] {f['file']}:{f['line']} ({f['theorem']}) -> {f['detail']}")
    return 0 if res["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
