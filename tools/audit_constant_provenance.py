#!/usr/bin/env python3
"""Gate 2 — Lean 4 Constant Provenance & Zero-Unresolved-Contradicts Auditor (`tools/audit_constant_provenance.py`, Issue #1140).

Separates Lean 4 SSOT constants into four provenance tiers:
  - E1_MODEL_ABI             : Model checkpoint / ABI / math ground truth
  - E2_SILICON_EVIDENCE      : Live hardware evidence under `evidence/*.v1.json`
  - D1_VENDOR_SPEC_UNVERIFIED: Vendor spec / architectural estimate not yet silicon-probed
  - H1_HEURISTIC             : Runtime empirical heuristic / single-SKU tuning value

Enforces two fail-closed invariants:
  1. Every `E2_SILICON_EVIDENCE` constant in `evidence/constant_provenance.v1.json` MUST match
     its live value extracted from the cited `evidence/*.v1.json` receipt (zero numeric drift).
  2. Every `evidence/*.v1.json` receipt MUST have ZERO unresolved `"contradicts"` entries.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
REGISTRY_REL = Path("evidence/constant_provenance.v1.json")
VALID_TIERS = {
    "E1_MODEL_ABI",
    "E2_SILICON_EVIDENCE",
    "D1_VENDOR_SPEC_UNVERIFIED",
    "H1_HEURISTIC",
}


def _extract_lean_int(repo_root: Path, entry: dict[str, Any]) -> int:
    lean_path = repo_root / entry["lean_file"]
    text = lean_path.read_text(encoding="utf-8")
    search_text = text
    block = entry.get("lean_block")
    if block:
        idx = text.find(block)
        if idx < 0:
            raise ValueError(f"{entry['id']}: block {block!r} not found in {entry['lean_file']}")
        # Bound search to the next top-level declaration or 600 chars after block start
        search_text = text[idx : idx + 800]
    m = re.search(entry["lean_pattern"], search_text)
    if not m:
        raise ValueError(
            f"{entry['id']}: pattern {entry['lean_pattern']!r} not found in {entry['lean_file']}"
        )
    return int(m.group(1))


def _eval_evidence_expr(ev_data: dict[str, Any], evidence_id: str, expr: str) -> int:
    # Locate matching evidence record (for bundles with `evidence: [...]`) or root resource replay
    rec: dict[str, Any] = ev_data
    if isinstance(ev_data.get("evidence"), list):
        matched = [e for e in ev_data["evidence"] if e.get("evidenceId") == evidence_id]
        if not matched:
            raise ValueError(f"evidenceId {evidence_id!r} not found in bundle")
        rec = matched[0]

    if expr.startswith("values."):
        key = expr.split(".", 1)[1]
        return int(rec["values"][key])
    if expr == "round(values.medianGBps * 1000)":
        return int(round(float(rec["values"]["medianGBps"]) * 1000.0))
    if expr == "round(values.medianGBps)":
        return int(round(float(rec["values"]["medianGBps"])))
    if expr == "round(values.readPlusWriteGBps * 1000)":
        return int(round(float(rec["values"]["readPlusWriteGBps"]) * 1000.0))
    if expr == "round(values.readPlusWriteGBps)":
        return int(round(float(rec["values"]["readPlusWriteGBps"])))
    if expr == "round(peaks.hmma_bf16 * maxSmMHz / 1000)":
        ops = float(
            rec["peaks"]["sm__ops_path_tensor_op_hmma_src_bf16_dst_fp32_sparsity_off.sum.peak_sustained"]
        )
        mhz = float(rec["maxSmMHz"])
        return int(round(ops * mhz / 1000.0))
    if expr.startswith("kernels."):
        _, kname, field = expr.split(".", 2)
        return int(rec["kernels"][kname][field])
    raise ValueError(f"Unsupported evidence_expr: {expr!r}")


def audit_contradicts(repo_root: Path) -> list[str]:
    errors: list[str] = []
    ev_dir = repo_root / "evidence"
    if not ev_dir.is_dir():
        return errors
    for fp in sorted(ev_dir.glob("*.v1.json")):
        if fp.name == REGISTRY_REL.name:
            continue
        data = json.loads(fp.read_text(encoding="utf-8"))
        # Top-level or nested inside `evidence: [...]`
        records = data.get("evidence") if isinstance(data.get("evidence"), list) else [data]
        for rec in records:
            if not isinstance(rec, dict):
                continue
            contradicts = rec.get("contradicts")
            if isinstance(contradicts, list) and len(contradicts) > 0:
                ev_id = rec.get("evidenceId") or fp.name
                for item in contradicts:
                    errors.append(
                        f"Unresolved evidence contradiction in {fp.relative_to(repo_root)} ({ev_id}): {item}"
                    )
    return errors


def audit_provenance(repo_root: Path) -> tuple[list[str], dict[str, int]]:
    reg_path = repo_root / REGISTRY_REL
    if not reg_path.is_file():
        return [f"Missing provenance registry: {REGISTRY_REL}"], {}
    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    if reg.get("schema_version") != "constant_provenance.v1":
        return ["Invalid schema_version in constant_provenance.v1.json"], {}

    errors: list[str] = []
    counts: dict[str, int] = {t: 0 for t in sorted(VALID_TIERS)}
    ev_cache: dict[str, dict[str, Any]] = {}

    for entry in reg.get("constants", []):
        tier = entry.get("tier")
        cid = entry.get("id", "<unnamed>")
        if tier not in VALID_TIERS:
            errors.append(f"{cid}: invalid tier {tier!r}")
            continue
        counts[tier] += 1
        try:
            lean_val = _extract_lean_int(repo_root, entry)
        except Exception as exc:
            errors.append(str(exc))
            continue

        if tier == "E2_SILICON_EVIDENCE":
            ev_rel = entry.get("evidence_file")
            ev_id = entry.get("evidence_id")
            ev_expr = entry.get("evidence_expr")
            if not (ev_rel and ev_id and ev_expr):
                errors.append(f"{cid}: E2 entry missing evidence_file/evidence_id/evidence_expr")
                continue
            if ev_rel not in ev_cache:
                ev_cache[ev_rel] = json.loads((repo_root / ev_rel).read_text(encoding="utf-8"))
            try:
                ev_val = _eval_evidence_expr(ev_cache[ev_rel], ev_id, ev_expr)
            except Exception as exc:
                errors.append(f"{cid}: failed to evaluate evidence {ev_rel} ({ev_id}): {exc}")
                continue
            if lean_val != ev_val:
                errors.append(
                    f"{cid}: E2 drift! Lean={lean_val} ({entry['lean_file']}) != "
                    f"Evidence={ev_val} ({ev_rel}::{ev_id})"
                )
        elif "expected_value" in entry:
            if lean_val != int(entry["expected_value"]):
                errors.append(
                    f"{cid}: registered value mismatch Lean={lean_val} != expected={entry['expected_value']}"
                )

    errors.extend(audit_contradicts(repo_root))
    return errors, counts


def run_self_test() -> int:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        (tmp / "spec" / "LeanSonic").mkdir(parents=True)
        (tmp / "evidence").mkdir(parents=True)
        (tmp / "spec" / "LeanSonic" / "Axioms.lean").write_text(
            "def sm120MaxCtasPerSm : Nat := 24\n", encoding="utf-8"
        )
        (tmp / "evidence" / "gpu.v1.json").write_text(
            json.dumps(
                {
                    "evidence": [
                        {
                            "evidenceId": "ev_drv",
                            "values": {"MAX_BLOCKS_PER_MULTIPROCESSOR": 24},
                            "contradicts": [],
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        (tmp / "evidence" / "constant_provenance.v1.json").write_text(
            json.dumps(
                {
                    "schema_version": "constant_provenance.v1",
                    "constants": [
                        {
                            "id": "ctas",
                            "tier": "E2_SILICON_EVIDENCE",
                            "lean_file": "spec/LeanSonic/Axioms.lean",
                            "lean_pattern": "def sm120MaxCtasPerSm : Nat := (\\d+)",
                            "evidence_file": "evidence/gpu.v1.json",
                            "evidence_id": "ev_drv",
                            "evidence_expr": "values.MAX_BLOCKS_PER_MULTIPROCESSOR",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        errs, _ = audit_provenance(tmp)
        assert not errs, f"clean fixture failed: {errs}"

        # Planted Fault 1: E2 numeric drift (32 vs 24)
        (tmp / "spec" / "LeanSonic" / "Axioms.lean").write_text(
            "def sm120MaxCtasPerSm : Nat := 32\n", encoding="utf-8"
        )
        errs_drift, _ = audit_provenance(tmp)
        assert any("E2 drift" in e for e in errs_drift), f"missed E2 drift: {errs_drift}"

        # Planted Fault 2: Unresolved contradicts in evidence JSON
        (tmp / "spec" / "LeanSonic" / "Axioms.lean").write_text(
            "def sm120MaxCtasPerSm : Nat := 24\n", encoding="utf-8"
        )
        (tmp / "evidence" / "gpu.v1.json").write_text(
            json.dumps(
                {
                    "evidence": [
                        {
                            "evidenceId": "ev_drv",
                            "values": {"MAX_BLOCKS_PER_MULTIPROCESSOR": 24},
                            "contradicts": ["spec/LeanSonic/Axioms.lean::sm120MaxCtasPerSm=32"],
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        errs_con, _ = audit_provenance(tmp)
        assert any("Unresolved evidence contradiction" in e for e in errs_con), f"missed contradicts: {errs_con}"

    print("[PASS] Constant provenance self-test: clean + E2-drift kill + unresolved-contradicts kill verified (#1140).")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Lean 4 Constant Provenance & Zero-Contradicts Auditor")
    parser.add_argument("--self-test", action="store_true", help="Run self-tests")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()

    errors, counts = audit_provenance(ROOT)
    if errors:
        for e in errors:
            print(f"[FAIL] {e}", file=sys.stderr)
        return 1

    summary = ", ".join(f"{k}={v}" for k, v in counts.items())
    print(f"[PASS] Constant provenance audit clean (0 E2 drift, 0 unresolved contradicts; {summary}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
