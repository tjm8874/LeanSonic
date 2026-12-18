#!/usr/bin/env python3
"""Gate 5 — Strict Deterministic Issue Sanitizer (`ci/sanitize_opt_issue.py`, Issue #1123).

Converts an untrusted GitHub Issue body carrying `autonomous-opt` into a restricted,
deterministic JSON task specification for an isolated coding agent.

Fail-closed guarantees (#1123):
1. NEVER extracts `min_abba_speedup_pct` from arbitrary free-form prose digits (such as
   `0-ULP`, `v3.5.0`, or `#1108`). Only parses explicit structured fields:
   - GitHub Issue Form heading `### Minimum Gate 4 Interleaved ABBA Speedup (%)`
   - Or explicit key-value line `Min-Gain-Pct: <number>`
2. NEVER iterates over a Python `set` for `mutable_target`. Uses an explicit ordered tuple
   `ALLOWED_TARGETS` and ONLY accepts exact matches inside the structured target field:
   - GitHub Issue Form heading `### Mutable Component Scope`
   - Or explicit key-value line `Target: <path>`
3. Rejects missing fields, out-of-range / NaN / infinite thresholds (`[0.0, 50.0]`), unknown
   targets (including Immutable Core paths), and ambiguous multi-target values (fail-closed).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from typing import Any

# Deterministic ordered list of allowed mutable targets (most specific first).
ALLOWED_TARGETS: tuple[str, ...] = (
    "kernels/attn_blocklist_tc.cu",
    "kernels/moe_dual_regime.cu",
    "kernels/loop_residual_blend.cu",
    "crates/leansonic-core",
    "crates/leansonic-tuner",
    "spec/LeanSonic/Proofs",
)

MIN_SPEEDUP_LOWER = 0.0
MIN_SPEEDUP_UPPER = 50.0

STRICT_NUMBER_RE = re.compile(r"^\s*([+-]?\d+(?:\.\d+)?)\s*%?\s*$")
KV_TARGET_RE = re.compile(r"^\s*Target\s*:\s*(.+?)\s*$", re.IGNORECASE)
KV_GAIN_RE = re.compile(r"^\s*Min-Gain-Pct\s*:\s*(.+?)\s*$", re.IGNORECASE)
SECTION_HEADER_RE = re.compile(r"^###\s+(.+?)\s*$")


def _extract_issue_form_sections(body: str) -> dict[str, str]:
    """Parse GitHub Issue Form `### Heading` sections into stripped text blocks."""
    sections: dict[str, list[str]] = {}
    current: str | None = None
    for raw_line in body.splitlines():
        m = SECTION_HEADER_RE.match(raw_line)
        if m:
            current = m.group(1).strip()
            sections.setdefault(current, [])
        elif current is not None:
            sections[current].append(raw_line)
    return {k: "\n".join(v).strip() for k, v in sections.items()}


def _parse_target_field(body: str, sections: dict[str, str]) -> str:
    raw_values: list[str] = []
    if "Mutable Component Scope" in sections and sections["Mutable Component Scope"]:
        raw_values.append(sections["Mutable Component Scope"])
    for line in body.splitlines():
        m = KV_TARGET_RE.match(line)
        if m:
            raw_values.append(m.group(1).strip())

    if not raw_values:
        raise ValueError(
            "Missing required structured target field "
            "(`### Mutable Component Scope` or `Target: <allowed-path>`)."
        )

    cleaned: list[str] = []
    for raw in raw_values:
        # Strip optional backticks and trailing whitespace; forbid multi-line ambiguity.
        lines = [ln.strip().strip("`") for ln in raw.splitlines() if ln.strip()]
        if len(lines) != 1:
            raise ValueError(f"Ambiguous multi-line target field: {raw!r}")
        cleaned.append(lines[0])

    unique = list(dict.fromkeys(cleaned))
    if len(unique) != 1:
        raise ValueError(f"Conflicting target fields specified: {unique!r}")

    target = unique[0]
    if target not in ALLOWED_TARGETS:
        raise ValueError(
            f"Disallowed or unknown mutable target {target!r}; "
            f"allowed targets: {', '.join(ALLOWED_TARGETS)}"
        )
    return target


def _parse_min_gain_field(body: str, sections: dict[str, str]) -> float:
    raw_values: list[str] = []
    heading = "Minimum Gate 4 Interleaved ABBA Speedup (%)"
    if heading in sections and sections[heading]:
        raw_values.append(sections[heading])
    for line in body.splitlines():
        m = KV_GAIN_RE.match(line)
        if m:
            raw_values.append(m.group(1).strip())

    if not raw_values:
        raise ValueError(
            "Missing required structured threshold field "
            "(`### Minimum Gate 4 Interleaved ABBA Speedup (%)` or `Min-Gain-Pct: <0..50>`)."
        )

    parsed: list[float] = []
    for raw in raw_values:
        lines = [ln.strip().strip("`") for ln in raw.splitlines() if ln.strip()]
        if len(lines) != 1:
            raise ValueError(f"Ambiguous multi-line Min-Gain-Pct field: {raw!r}")
        m = STRICT_NUMBER_RE.match(lines[0])
        if not m:
            raise ValueError(
                f"Invalid numeric syntax in Min-Gain-Pct field: {lines[0]!r} "
                "(must be a plain finite decimal in [0.0, 50.0])."
            )
        val = float(m.group(1))
        if not math.isfinite(val) or val < MIN_SPEEDUP_LOWER or val > MIN_SPEEDUP_UPPER:
            raise ValueError(
                f"Min-Gain-Pct {val} out of allowed range [{MIN_SPEEDUP_LOWER}, {MIN_SPEEDUP_UPPER}]."
            )
        parsed.append(val)

    unique = list(dict.fromkeys(parsed))
    if len(unique) != 1:
        raise ValueError(f"Conflicting Min-Gain-Pct fields specified: {unique!r}")
    return unique[0]


def sanitize_issue(issue_num: int, body: str) -> dict[str, Any]:
    if issue_num <= 0:
        raise ValueError(f"Invalid issue number: {issue_num}")
    sections = _extract_issue_form_sections(body)
    target = _parse_target_field(body, sections)
    min_gain = _parse_min_gain_field(body, sections)
    return {
        "issue": issue_num,
        "mutable_target": target,
        "min_abba_speedup_pct": round(min_gain, 4),
        "immutable_core_locked": True,
    }


def _expect_fail(body: str, label: str) -> None:
    try:
        res = sanitize_issue(1123, body)
    except ValueError:
        return
    raise AssertionError(f"Negative fixture {label!r} MUST fail closed, got {res!r}")


def run_self_test() -> int:
    # 1. Valid GitHub Issue Form body (with distracting prose numbers 0-ULP, v3.5.0, #1108, and other paths!)
    form_body = """### Target Architecture Family

Qwen3.8-Flash-Next (3:1 GDN + QSA + 4-Branch GR + Engram)

### Mutable Component Scope

kernels/moe_dual_regime.cu

### Gate 3 Numerical Contract

0-ULP Bitwise Identical (C=1 == C=64 BATCH IDENTICAL)

### Minimum Gate 4 Interleaved ABBA Speedup (%)

2.5

### Bottleneck & Mechanism Hypothesis

After v3.5.0 (#1108), crates/leansonic-core sees 0-ULP parity and 15.0% stall in MoE dispatch.
"""
    spec1 = sanitize_issue(1200, form_body)
    spec2 = sanitize_issue(1200, form_body)
    assert json.dumps(spec1, sort_keys=True) == json.dumps(spec2, sort_keys=True)
    assert spec1 == {
        "issue": 1200,
        "mutable_target": "kernels/moe_dual_regime.cu",
        "min_abba_speedup_pct": 2.5,
        "immutable_core_locked": True,
    }, spec1

    # 2. Valid key-value structured fields
    kv_body = (
        "0-ULP optimization proposal for v3.5.0 (#1108).\n"
        "Target: `crates/leansonic-tuner`\n"
        "Min-Gain-Pct: 1.25\n"
    )
    spec_kv = sanitize_issue(1201, kv_body)
    assert spec_kv["mutable_target"] == "crates/leansonic-tuner"
    assert spec_kv["min_abba_speedup_pct"] == 1.25

    # 3. Negative fixtures MUST all fail closed
    _expect_fail(
        "0-ULP improvement on crates/leansonic-core with 3.5% expected gain",
        "prose_only_0_ulp",
    )
    _expect_fail(
        "v3.5.0 regression #1108 in kernels/attn_blocklist_tc.cu and crates/leansonic-core",
        "prose_v350_and_multi_targets",
    )
    _expect_fail(
        "Target: crates/leansonic-core\n",
        "missing_min_gain",
    )
    _expect_fail(
        "Min-Gain-Pct: 1.5\n",
        "missing_target",
    )
    _expect_fail(
        "Target: ci/check_immutable_core.py\nMin-Gain-Pct: 1.5\n",
        "immutable_core_target",
    )
    _expect_fail(
        "Target: crates/leansonic-core\nTarget: crates/leansonic-tuner\nMin-Gain-Pct: 1.5\n",
        "conflicting_targets",
    )
    _expect_fail(
        "Target: crates/leansonic-core\nMin-Gain-Pct: -0.1\n",
        "negative_gain",
    )
    _expect_fail(
        "Target: crates/leansonic-core\nMin-Gain-Pct: 50.5\n",
        "excessive_gain",
    )
    _expect_fail(
        "Target: crates/leansonic-core\nMin-Gain-Pct: NaN\n",
        "nan_gain",
    )
    _expect_fail(
        "Target: crates/leansonic-core\nMin-Gain-Pct: 1.5% (0-ULP)\n",
        "non_strict_gain_text",
    )

    print(
        "[PASS] Gate 5 sanitizer self-test: deterministic structured parsing & "
        "10 negative fail-closed fixtures verified (#1123)."
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Gate 5 Strict Optimization Issue Sanitizer")
    parser.add_argument("--issue-num", type=int, help="GitHub Issue number (or ISSUE_NUM env)")
    parser.add_argument("--output", default="sanitized_task.json", help="Output JSON file path")
    parser.add_argument("--self-test", action="store_true", help="Run sanitizer self-tests")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()

    issue_num = args.issue_num if args.issue_num is not None else int(os.environ.get("ISSUE_NUM", "0"))
    body = os.environ.get("ISSUE_BODY", "")
    try:
        spec = sanitize_issue(issue_num, body)
    except ValueError as exc:
        print(f"[FAIL] Gate 5 Issue Sanitizer rejected untrusted issue #{issue_num}: {exc}", file=sys.stderr)
        return 1

    rendered = json.dumps(spec, indent=2, sort_keys=True) + "\n"
    with open(args.output, "w", encoding="utf-8") as f:
        f.write(rendered)
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
