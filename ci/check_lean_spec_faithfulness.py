#!/usr/bin/env python3
"""Guard-Aware Junk-Value, Vacuous-Hypothesis & Shadowing Linter for Lean 4 (Gate 1/2).

Detects specification gaming that passes `lake build` with `0 sorry` and `0` unapproved axioms:
  1. Unguarded total-function "junk values" in theorem/lemma signatures:
     - `Nat` saturating subtraction (`a - b`, `Nat.sub`) without domain guard (`b <= a`, etc.)
     - Division / modulo (`a / d`, `a % d`, `Nat.div`, `Nat.mod`) without non-zero guard (`d != 0`, `0 < d`, or positive literal)
     - `Int.toNat x` without non-negativity guard (`0 <= x`, `x >= 0`, `0 < x`)
     (Suppressible per-line with explicit `-- allow-unguarded: <reason>`.)
  2. Vacuous hypotheses (contradictory assumptions that prove any conclusion from `False`):
     - Contradictory arithmetic bounds on the same variable (e.g. `n < 1` and `2 < n`, `x = 0` and `x != 0`)
     - Explicit `False` or trivial literal contradiction (`1 = 2`, `0 > 1`) in hypotheses
  3. Optional `MetaM` environment AST inspection (`--env-check`) via `lake env lean --stdin`.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

def strip_lean_comments_lines(text: str) -> list[tuple[int, str]]:
    """Strip Lean `--` line comments and nested `/- ... -/` block comments, preserving line numbers."""
    out: list[tuple[int, str]] = []
    depth = 0
    for lineno, line in enumerate(text.splitlines(), 1):
        buf: list[str] = []
        i = 0
        n = len(line)
        while i < n:
            if depth > 0:
                if i + 1 < n and line[i : i + 2] == "/-":
                    depth += 1
                    i += 2
                elif i + 1 < n and line[i : i + 2] == "-/":
                    depth -= 1
                    i += 2
                else:
                    i += 1
            else:
                if i + 1 < n and line[i : i + 2] == "/-":
                    depth += 1
                    i += 2
                elif i + 1 < n and line[i : i + 2] == "--":
                    break
                else:
                    buf.append(line[i])
                    i += 1
        out.append((lineno, "".join(buf)))
    return out

DECL_START_RE = re.compile(
    r"^\s*(?:@\[[^\]]*\]\s*)*(?:(?:private|protected|noncomputable)\s+)*(?:theorem|lemma)\s+([A-Za-z0-9_.']+)"
)
ALLOW_UNGUARDED_RE = re.compile(r"--\s*allow-unguarded\s*:\s*\S+")

# Arithmetic operations in theorem signatures
DIV_MOD_RE = re.compile(r"(?:\bNat\.(?:div|mod)\s+[A-Za-z0-9_.]+\s+([A-Za-z0-9_.]+)|(?<![/:])([/%])\s*([A-Za-z0-9_.]+))")
NAT_SUB_RE = re.compile(r"(?:\bNat\.sub\s+([A-Za-z0-9_.]+)\s+([A-Za-z0-9_.]+)|\b([A-Za-z_][A-Za-z0-9_]*|\d+)\s+-\s+([A-Za-z_][A-Za-z0-9_]*|\d+))")
INT_TONAT_RE = re.compile(r"\bInt\.toNat\s+\(?([A-Za-z_][A-Za-z0-9_]*)\)?")

# Bound patterns in hypotheses: `(h : var < c)`, `(h : c < var)`, etc.
BOUND_VAR_OP_NUM_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*(<=|≤|>=|≥|<|>|=|!=|≠)\s*(-?\d+)\b")
BOUND_NUM_OP_VAR_RE = re.compile(r"\b(-?\d+)\s*(<=|≤|>=|≥|<|>|=|!=|≠)\s*([A-Za-z_][A-Za-z0-9_]*)\b")
LITERAL_EQ_RE = re.compile(r"\b(-?\d+)\s*=\s*(-?\d+)\b")
LITERAL_LT_RE = re.compile(r"\b(-?\d+)\s*<\s*(-?\d+)\b")
LITERAL_GT_RE = re.compile(r"\b(-?\d+)\s*>\s*(-?\d+)\b")
NAT_VAR_RE = re.compile(r"\(([^():]+):\s*Nat\b")

ENV_JUNK_LEAN_TEMPLATE = """import Lean
{imports}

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
#eval show MetaM Unit from do
  let env ← getEnv
  let targets : Array Name := #[`Nat.sub, `Nat.div, `Nat.mod, `Int.toNat]
  for (declName, info) in env.constants.map₂.toList do
    if declName.isInternal then continue
    match info with
    | .thmInfo ti =>
      let hits := exprHasConst ti.type targets
      if !hits.isEmpty then
        IO.println s!"ENV_JUNK_CANDIDATE:{{declName}}::{{hits}}"
    | _ => pure ()
  IO.println "ENV_JUNK_SCAN_DONE"
"""


def _is_int(tok: str) -> bool:
    return bool(re.fullmatch(r"-?\d+", tok))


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
            # Ignore `:=`
            if i + 1 < n and sig[i + 1] == "=":
                i += 2
                continue
            last_top_colon = i
        i += 1
    if last_top_colon == -1:
        return "", sig
    return sig[:last_top_colon], sig[last_top_colon + 1:]


def _extract_nat_vars(hyps: str) -> set[str]:
    nat_vars: set[str] = set()
    for m in NAT_VAR_RE.finditer(hyps):
        for tok in m.group(1).split():
            if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", tok):
                nat_vars.add(tok)
    return nat_vars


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
    # Also accept `a >= k` when rhs is a positive literal <= k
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


def _check_vacuous_hypotheses(hyps: str, nat_vars: set[str]) -> list[str]:
    """Detect trivially unsatisfiable hypothesis conjunctions."""
    reasons: list[str] = []
    # Check direct `False` binder like `(h : False)`
    if re.search(r":\s*False\b", hyps):
        reasons.append("hypothesis assumes `False` directly")
    # Literal contradictions like `(h : 1 = 2)` or `(h : 3 < 2)`
    for m in LITERAL_EQ_RE.finditer(hyps):
        prefix = hyps[: m.start()].rstrip()
        suffix = hyps[m.end() :]
        if prefix.endswith(("%", "/", "+", "-", "*", "^", "#")) or suffix.startswith("#"):
            continue
        if int(m.group(1)) != int(m.group(2)):
            reasons.append(f"contradictory literal equality `{m.group(0)}`")
    for m in LITERAL_LT_RE.finditer(hyps):
        if not (int(m.group(1)) < int(m.group(2))):
            reasons.append(f"contradictory literal inequality `{m.group(0)}`")
    for m in LITERAL_GT_RE.finditer(hyps):
        if not (int(m.group(1)) > int(m.group(2))):
            reasons.append(f"contradictory literal inequality `{m.group(0)}`")

    # Track integer interval [lo, hi] and forbidden exact values per variable
    bounds: dict[str, list[int | None]] = {v: [0, None] for v in nat_vars}
    neq_vals: dict[str, set[int]] = {}

    def _upd(var: str, op: str, val: int) -> None:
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

    # Only scan hypothesis propositions (inside `(... : ...)` or `[... : ...]`)
    for m in BOUND_VAR_OP_NUM_RE.finditer(hyps):
        _upd(m.group(1), m.group(2), int(m.group(3)))
    for m in BOUND_NUM_OP_VAR_RE.finditer(hyps):
        _upd(m.group(3), flip[m.group(2)], int(m.group(1)))

    for var, (lo, hi) in sorted(bounds.items()):
        if lo is not None and hi is not None:
            if lo > hi:
                reasons.append(f"unsatisfiable bounds on `{var}`: lower={lo} > upper={hi}")
            elif lo == hi and lo in neq_vals.get(var, set()):
                reasons.append(f"unsatisfiable equality/inequality on `{var}`: {var} = {lo} and {var} != {lo}")
    return reasons


def lint_lean_dir(root: Path) -> dict:
    """Scan all `.lean` files under `root` for unguarded junk values and vacuous hypotheses."""
    findings: list[dict] = []
    files_scanned = 0
    theorems_scanned = 0

    for fp in sorted(root.rglob("*.lean")):
        if ".lake" in fp.parts:
            continue
        files_scanned += 1
        rel = fp.relative_to(root).as_posix()
        raw_lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
        stripped = strip_lean_comments_lines("\n".join(raw_lines))

        # Collect multi-line theorem/lemma declarations up to `:=`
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
                # Remove leading `theorem <name>`
                sig_after_name = re.sub(
                    r"^\s*(?:@\[[^\]]*\]\s*)*(?:(?:private|protected|noncomputable)\s+)*(?:theorem|lemma)\s+[A-Za-z0-9_.']+\s*",
                    "",
                    sig,
                )
                hyps, concl = _split_hypotheses_and_conclusion(sig_after_name)
                nat_vars = _extract_nat_vars(hyps)
                # Guard context includes hypotheses and explicit `→`/`->` antecedents ONLY (never the final conclusion!)
                arrow_parts = re.split(r"(?:→|->)", concl)
                antecedents = " ".join(arrow_parts[:-1]) if len(arrow_parts) > 1 else ""
                guard_ctx = hyps + " " + antecedents

                # 1. Vacuous hypothesis check (always enforced)
                for reason in _check_vacuous_hypotheses(hyps, nat_vars):
                    findings.append({
                        "file": rel,
                        "line": decl_start_line,
                        "theorem": decl_name,
                        "rule": "vacuous_hypothesis",
                        "detail": reason,
                    })

                # 2. Guard-aware junk-value checks (unless explicitly opted out with reason)
                if not allow_unguarded:
                    # 2a. Division / modulo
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

                    # 2b. Nat saturating subtraction
                    for sm in NAT_SUB_RE.finditer(sig_after_name):
                        lhs = sm.group(1) or sm.group(3)
                        rhs = sm.group(2) or sm.group(4)
                        if not lhs or not rhs:
                            continue
                        # Check if either operand is typed Nat (or explicit Nat.sub)
                        is_nat_sub = sm.group(1) is not None or lhs in nat_vars or rhs in nat_vars
                        if is_nat_sub and not _has_sub_guard(lhs, rhs, guard_ctx):
                            findings.append({
                                "file": rel,
                                "line": decl_start_line,
                                "theorem": decl_name,
                                "rule": "unguarded_nat_sub",
                                "detail": f"Nat subtraction `{lhs} - {rhs}` lacks domain guard (`{rhs} <= {lhs}`)",
                            })

                    # 2c. Int.toNat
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

    return {
        "status": "PASS" if not findings else "FAIL",
        "files_scanned": files_scanned,
        "theorems_scanned": theorems_scanned,
        "violations": len(findings),
        "findings": findings,
    }


def run_env_junk_scan(root: Path, modules: list[str]) -> dict:
    """Optional MetaM Expr AST scan via `lake env lean --stdin`."""
    if not modules:
        for fp in sorted(root.rglob("*.lean")):
            if ".lake" in fp.parts or fp.name == "lakefile.lean":
                continue
            modules.append(".".join(fp.relative_to(root).with_suffix("").parts))
    if not modules:
        return {"status": "FAIL", "detail": "No Lean modules found"}
    script = ENV_JUNK_LEAN_TEMPLATE.format(imports="\n".join(f"import {m}" for m in modules))
    try:
        proc = subprocess.run(["lake", "env", "lean", "--stdin"], input=script, cwd=str(root), capture_output=True, text=True, timeout=300)
    except FileNotFoundError:
        return {"status": "FAIL", "detail": "`lake` binary not found on PATH"}
    candidates = [ln.split(":", 1)[1].strip() for ln in proc.stdout.splitlines() if ln.startswith("ENV_JUNK_CANDIDATE:")]
    return {
        "status": "PASS" if proc.returncode == 0 else "FAIL",
        "modules_checked": len(modules),
        "env_candidates": candidates,
        "stderr": proc.stderr[-400:] if proc.returncode != 0 else "",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Guard-Aware Junk-Value & Vacuous-Hypothesis Linter for Lean 4.")
    parser.add_argument("spec_dir", help="Root directory containing .lean files")
    parser.add_argument("--env-check", action="store_true", help="Also run MetaM Expr AST scan via `lake env lean`")
    parser.add_argument("--module", action="append", default=[], help="Module(s) for --env-check")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    args = parser.parse_args()

    root = Path(args.spec_dir)
    if not root.is_dir():
        err = {"status": "FAIL", "violations": 1, "findings": [{"rule": "missing_spec_dir", "detail": str(root)}]}
        print(json.dumps(err, indent=2) if args.json else f"SPEC FAITHFULNESS FAIL: {root} not found")
        return 1

    res = lint_lean_dir(root)
    if args.env_check:
        env_res = run_env_junk_scan(root, list(args.module))
        res["env_check"] = env_res
        if env_res["status"] != "PASS":
            res["status"] = "FAIL"

    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        if res["status"] == "PASS":
            print(f"SPEC FAITHFULNESS PASS ({res['theorems_scanned']} theorems in {res['files_scanned']} files, 0 violations)")
        else:
            print(f"SPEC FAITHFULNESS FAIL ({res['violations']} violations in {res['theorems_scanned']} theorems):")
            for f in res["findings"]:
                print(f"  [{f['rule']}] {f['file']}:{f['line']} ({f['theorem']}) -> {f['detail']}")
    return 0 if res["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
