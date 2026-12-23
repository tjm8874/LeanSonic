#!/usr/bin/env python3
"""Verify relative links and recent receipt coverage in docs/benchmarks/README.md (#1395)."""

from __future__ import annotations

import glob
import os
import re
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BENCH_DIR = os.path.join(REPO_ROOT, "docs", "benchmarks")
README_PATH = os.path.join(BENCH_DIR, "README.md")

# Receipts dated 2026-12-20 and newer must be indexed in docs/benchmarks/README.md.
MIN_INDEXED_DATE = "20261220"
DATE_RE = re.compile(r"_(\d{8})\.md$")
LINK_RE = re.compile(r'\]\(([^)\s]+)(?:\s+"[^"]*")?\)')


def main() -> int:
    with open(README_PATH, "r", encoding="utf-8") as fh:
        raw = fh.read()

    # Strip fenced code blocks before checking markdown links.
    stripped = re.sub(r"```.*?```", "", raw, flags=re.S)
    broken_links: list[tuple[str, str]] = []
    for target in LINK_RE.findall(stripped):
        if target.startswith(("http://", "https://", "#", "mailto:")):
            continue
        rel_path = target.split("#", 1)[0]
        resolved = os.path.normpath(os.path.join(BENCH_DIR, rel_path))
        if not os.path.exists(resolved):
            broken_links.append((target, os.path.relpath(resolved, REPO_ROOT)))

    missing_receipts: list[str] = []
    for path in sorted(glob.glob(os.path.join(BENCH_DIR, "*.md"))):
        name = os.path.basename(path)
        if name == "README.md":
            continue
        m = DATE_RE.search(name)
        if m and m.group(1) >= MIN_INDEXED_DATE and name not in raw:
            missing_receipts.append(name)

    if broken_links:
        print("FAIL: broken relative links in docs/benchmarks/README.md:", file=sys.stderr)
        for link, resolved in broken_links:
            print(f"  - {link} -> {resolved}", file=sys.stderr)
    if missing_receipts:
        print(
            f"FAIL: unindexed docs/benchmarks/*.md receipts (>= {MIN_INDEXED_DATE}):",
            file=sys.stderr,
        )
        for name in missing_receipts:
            print(f"  - {name}", file=sys.stderr)

    if broken_links or missing_receipts:
        return 1

    print(
        f"PASS: docs/benchmarks/README.md has 0 broken relative links and "
        f"100% receipt coverage for >= {MIN_INDEXED_DATE}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
