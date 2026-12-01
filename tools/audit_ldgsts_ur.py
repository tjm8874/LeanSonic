#!/usr/bin/env python3
"""Static SASS auditor for CUDA 13 ptxas LDGSTS odd Uniform Register hazard (Issue #378).

Checks `cuobjdump --dump-sass <cubin>` for any `LDGSTS.*` instruction carrying a
64-bit cache descriptor in an odd Uniform Register (`desc[UR1]`, `desc[UR3]`, ...),
which causes `CUDA_ERROR_ILLEGAL_INSTRUCTION (715)` on Hopper/Blackwell (`sm_90+`).
"""

import argparse
import re
import subprocess
import sys

ODD_UR_LDGSTS_RE = re.compile(r"\bLDGSTS\b[^\n]*desc\[UR(\d+)\]")


def find_odd_ur_ldgsts(sass_text: str) -> list[str]:
    violations: list[str] = []
    for lineno, line in enumerate(sass_text.splitlines(), 1):
        for m in ODD_UR_LDGSTS_RE.finditer(line):
            ur_num = int(m.group(1))
            if ur_num % 2 == 1:
                violations.append(f"line {lineno}: UR{ur_num} (odd) in `{line.strip()}`")
    return violations


def run_self_test() -> int:
    clean = "        LDGSTS.E.128.CONSTANT [R4], [R6.64], desc[UR4] ;\n"
    bad = "        LDGSTS.E.128.CONSTANT [R4], [R6.64], desc[UR1] ;\n"
    assert find_odd_ur_ldgsts(clean) == [], "expected even UR4 to pass"
    v = find_odd_ur_ldgsts(bad)
    assert len(v) == 1 and "UR1" in v[0], f"expected odd UR1 violation, got {v}"
    print("[PASS] audit_ldgsts_ur.py self-test passed.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit cubin SASS for LDGSTS odd UR descriptors.")
    parser.add_argument("--cubin", help="Path to compiled .cubin file")
    parser.add_argument("--self-test", action="store_true", help="Run built-in unit self-test")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()
    if not args.cubin:
        parser.error("--cubin is required unless --self-test is passed")

    proc = subprocess.run(
        ["cuobjdump", "--dump-sass", args.cubin],
        capture_output=True,
        text=True,
        check=True,
    )
    violations = find_odd_ur_ldgsts(proc.stdout)
    if violations:
        print(f"[FAIL] Found {len(violations)} LDGSTS odd-UR descriptor(s) in {args.cubin}:", file=sys.stderr)
        for v in violations[:20]:
            print(f"  {v}", file=sys.stderr)
        return 1
    print(f"[PASS] 0 LDGSTS odd-UR descriptors in {args.cubin}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
