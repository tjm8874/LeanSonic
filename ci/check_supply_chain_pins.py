#!/usr/bin/env python3
"""Gate 0 / Gate 2 — CI Supply-Chain Pin Auditor (`ci/check_supply_chain_pins.py`, Issue #636).

Enforces three fail-closed supply-chain invariants:
1. Every `uses:` entry across `.github/workflows/*.yml` is pinned to a 40-char lowercase
   commit SHA and matches `ci/pins.json`.
2. Zero unverified `curl ... | sh` / `elan-init.sh` pipelines exist in `.github/workflows/*.yml`.
3. `rust-toolchain.toml`, `spec/lean-toolchain`, and workflow elan URL/SHA-256 + Rust
   channel stay in lockstep with `ci/pins.json`.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

RE_USES = re.compile(r"^\s*-?\s*uses:\s*([^\s#]+)", re.MULTILINE)
RE_SHA40 = re.compile(r"^[0-9a-f]{40}$")
RE_CURL_PIPE_SH = re.compile(r"curl\b[^\n|]*\|\s*(?:ba)?sh\b", re.IGNORECASE)
RE_ELAN_INIT_SH = re.compile(r"elan-init\.sh", re.IGNORECASE)
RE_RUST_CHANNEL = re.compile(r'^\s*channel\s*=\s*"([^"]+)"', re.MULTILINE)
RE_WORKFLOW_TOOLCHAIN = re.compile(r'^\s*toolchain:\s*"?([0-9]+\.[0-9]+\.[0-9]+)"?', re.MULTILINE)


def audit_workflow_text(
    rel_name: str,
    text: str,
    pins: dict,
) -> list[str]:
    errors: list[str] = []
    actions_pins: dict[str, dict[str, str]] = pins.get("actions", {})

    for m in RE_USES.finditer(text):
        spec = m.group(1).strip().strip("\"'")
        if spec.startswith("./"):
            continue
        if "@" not in spec:
            errors.append(f"{rel_name}: `uses: {spec}` is missing `@<40-char-sha>`")
            continue
        action, ref = spec.split("@", 1)
        if not RE_SHA40.match(ref):
            errors.append(
                f"{rel_name}: `uses: {spec}` must be pinned to a 40-char lowercase commit SHA"
            )
            continue
        if action not in actions_pins:
            errors.append(f"{rel_name}: action `{action}` is not registered in ci/pins.json")
        elif actions_pins[action].get("sha") != ref:
            errors.append(
                f"{rel_name}: action `{action}` SHA `{ref}` != ci/pins.json `{actions_pins[action].get('sha')}`"
            )

    if RE_CURL_PIPE_SH.search(text):
        errors.append(f"{rel_name}: forbidden unverified `curl | sh` pipeline detected")
    if RE_ELAN_INIT_SH.search(text):
        errors.append(f"{rel_name}: forbidden unverified `elan-init.sh` reference detected")

    # Verify elan download pin if workflow installs elan
    elan_pin = pins.get("elan", {})
    if "elan" in text and "releases/download" in text:
        if elan_pin.get("url", "") not in text:
            errors.append(f"{rel_name}: elan release URL does not match ci/pins.json")
        if elan_pin.get("sha256", "") not in text:
            errors.append(f"{rel_name}: elan SHA-256 does not match ci/pins.json")

    # Verify Rust toolchain pin whenever dtolnay/rust-toolchain is used
    rust_channel = pins.get("rust", {}).get("channel", "")
    if "dtolnay/rust-toolchain" in text:
        channels = RE_WORKFLOW_TOOLCHAIN.findall(text)
        if not channels:
            errors.append(f"{rel_name}: dtolnay/rust-toolchain must specify explicit `toolchain: \"{rust_channel}\"`")
        else:
            for ch in channels:
                if ch != rust_channel:
                    errors.append(
                        f"{rel_name}: Rust toolchain `{ch}` != ci/pins.json `{rust_channel}`"
                    )

    return errors


def audit_repo(repo_root: pathlib.Path) -> list[str]:
    errors: list[str] = []
    pins_path = repo_root / "ci" / "pins.json"
    if not pins_path.is_file():
        return ["ci/pins.json is missing"]

    pins = json.loads(pins_path.read_text(encoding="utf-8"))

    # Check rust-toolchain.toml
    rt_path = repo_root / "rust-toolchain.toml"
    if not rt_path.is_file():
        errors.append("rust-toolchain.toml is missing")
    else:
        m = RE_RUST_CHANNEL.search(rt_path.read_text(encoding="utf-8"))
        expected_rust = pins.get("rust", {}).get("channel", "")
        if not m or m.group(1) != expected_rust:
            errors.append(
                f"rust-toolchain.toml channel ({m.group(1) if m else 'missing'}) != ci/pins.json ({expected_rust})"
            )

    # Check spec/lean-toolchain
    lt_path = repo_root / "spec" / "lean-toolchain"
    if not lt_path.is_file():
        errors.append("spec/lean-toolchain is missing")
    else:
        actual_lean = lt_path.read_text(encoding="utf-8").strip()
        expected_lean = pins.get("lean", {}).get("toolchain", "")
        if actual_lean != expected_lean:
            errors.append(
                f"spec/lean-toolchain ({actual_lean}) != ci/pins.json ({expected_lean})"
            )

    # Check all workflows
    wf_dir = repo_root / ".github" / "workflows"
    workflows = sorted(wf_dir.glob("*.yml")) + sorted(wf_dir.glob("*.yaml"))
    if not workflows:
        errors.append("No workflows found under .github/workflows/")
    for wf in workflows:
        rel = wf.relative_to(repo_root).as_posix()
        errors.extend(audit_workflow_text(rel, wf.read_text(encoding="utf-8"), pins))

    return errors


def run_self_test() -> int:
    sample_pins = {
        "actions": {
            "actions/checkout": {"sha": "3d3c42e5aac5ba805825da76410c181273ba90b1"},
            "dtolnay/rust-toolchain": {"sha": "df2a88e9fe4098bad09cb42c3dec7187f15861fc"},
        },
        "elan": {
            "url": "https://github.com/leanprover/elan/releases/download/v4.5.0/elan-x86_64-unknown-linux-gnu.tar.gz",
            "sha256": "797beeb1244d07a6887942f85b32b5c03339c5a69adbb24ffa6ca747eb6bd5e4",
        },
        "rust": {"channel": "1.94.1"},
    }
    good = """
steps:
  - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7
  - uses: dtolnay/rust-toolchain@df2a88e9fe4098bad09cb42c3dec7187f15861fc
    with:
      toolchain: "1.94.1"
"""
    assert audit_workflow_text("good.yml", good, sample_pins) == [], "good workflow failed"

    bad_tag = "  - uses: actions/checkout@v7\n"
    assert audit_workflow_text("bad_tag.yml", bad_tag, sample_pins), "tag ref must fail"

    bad_curl = "  run: curl https://elan.lean-lang.org/elan-init.sh -sSf | sh -s -- -y\n"
    errs = audit_workflow_text("bad_curl.yml", bad_curl, sample_pins)
    assert len(errs) >= 2, f"curl|sh + elan-init.sh must both fail, got {errs}"

    bad_drift = "  - uses: actions/checkout@0000000000000000000000000000000000000000\n"
    assert audit_workflow_text("bad_drift.yml", bad_drift, sample_pins), "SHA drift must fail"

    bad_rust = """
  - uses: dtolnay/rust-toolchain@df2a88e9fe4098bad09cb42c3dec7187f15861fc
    with:
      toolchain: "1.89.0"
"""
    assert audit_workflow_text("bad_rust.yml", bad_rust, sample_pins), "Rust pin drift must fail"

    print("[PASS] Supply-chain pin self-test: 1 clean + 4 negative cases verified.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Gate 0/2 CI Supply-Chain Pin Auditor")
    parser.add_argument("--self-test", action="store_true", help="Run negative-case self-tests")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()

    repo_root = pathlib.Path(__file__).resolve().parent.parent
    errors = audit_repo(repo_root)
    if errors:
        for e in errors:
            print(f"[FAIL] {e}", file=sys.stderr)
        return 1
    print("[PASS] Supply-chain pin gate clean (all workflows, rust-toolchain.toml, spec/lean-toolchain match ci/pins.json).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
