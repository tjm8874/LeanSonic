#!/usr/bin/env python3
"""Unit & regression tests for #824 coverage scope-drift detection under --ratchet."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MEASURE = ROOT / "ci" / "measure_lean_coverage.py"


def _run_measure(repo: Path, *args: str) -> tuple[int, dict]:
    proc = subprocess.run(
        [sys.executable, str(MEASURE), str(repo), *args, "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    payload = json.loads(proc.stdout)
    return proc.returncode, payload


def _make_fixture_repo(root: Path) -> tuple[Path, Path]:
    """Create a minimal Rust + CUDA + Lean fixture repository."""
    (root / "spec" / "LeanSonic").mkdir(parents=True)
    (root / "src").mkdir(parents=True)
    (root / "kernels" / "include").mkdir(parents=True)

    (root / "spec" / "LeanSonic" / "Emit.lean").write_text(
        "def FOO_LIMIT : Nat := 64\ntheorem foo_limit_ok : FOO_LIMIT = 64 := rfl\n",
        encoding="utf-8",
    )
    (root / "src" / "generated_spec.rs").write_text(
        "// AUTO-GENERATED from LeanSonic\npub const FOO_LIMIT: usize = 64;\n",
        encoding="utf-8",
    )
    (root / "src" / "vram_admission.rs").write_text(
        "pub const MAX_LAYERS: usize = 64;\npub fn fits(x: usize) -> bool { x <= MAX_LAYERS }\n",
        encoding="utf-8",
    )
    (root / "src" / "other.rs").write_text(
        "pub fn helper(x: usize) -> usize { if x > 0 { x } else { 1 } }\n",
        encoding="utf-8",
    )
    (root / "kernels" / "include" / "leansonic_verified.cuh").write_text(
        "// AUTO-GENERATED from LeanSonic\n#define FOO_LIMIT 64\n",
        encoding="utf-8",
    )

    cfg = root / "lean_coverage.toml"
    cfg.write_text(
        '[coverage]\n'
        'spec_dir = "spec"\n'
        'critical_globs = ["src/generated_*.rs", "src/vram_admission.rs", "kernels/include/leansonic_verified.cuh"]\n'
        'generated_globs = ["src/generated_*.rs", "kernels/include/leansonic_verified.cuh"]\n'
        'exclude_globs = ["target/**"]\n',
        encoding="utf-8",
    )
    baseline = root / "baseline.json"
    rc, rep = _run_measure(root, "--config", str(cfg), "--write-json", str(baseline))
    assert rc == 0 and rep["status"] == "PASS", f"baseline creation failed: {rep}"
    return cfg, baseline


def test_clean_and_equivalent_glob_pass() -> None:
    with tempfile.TemporaryDirectory() as td:
        repo = Path(td)
        cfg, baseline = _make_fixture_repo(repo)
        # 1. Identical config passes cleanly
        rc, rep = _run_measure(repo, "--config", str(cfg), "--baseline", str(baseline), "--ratchet")
        assert rc == 0 and rep["status"] == "PASS", rep
        assert rep["scope_drift"]["status"] == "CLEAN", rep["scope_drift"]

        # 2. Equivalent glob rewrite (same matched set) passes cleanly with zero warnings
        cfg.write_text(
            '[coverage]\n'
            'spec_dir = "spec"\n'
            'critical_globs = ["src/generated_spec.rs", "src/vram_admission.rs", "kernels/include/leansonic_verified.cuh"]\n'
            'generated_globs = ["src/generated_spec.rs", "kernels/include/leansonic_verified.cuh"]\n'
            'exclude_globs = ["target/**"]\n',
            encoding="utf-8",
        )
        rc2, rep2 = _run_measure(repo, "--config", str(cfg), "--baseline", str(baseline), "--ratchet")
        assert rc2 == 0 and rep2["status"] == "PASS", rep2
        assert rep2["scope_drift"]["status"] == "CLEAN", rep2["scope_drift"]


def test_narrow_critical_globs_fails_ratchet() -> None:
    with tempfile.TemporaryDirectory() as td:
        repo = Path(td)
        cfg, baseline = _make_fixture_repo(repo)
        # Drop kernels/include/leansonic_verified.cuh from critical_globs while file still exists
        cfg.write_text(
            '[coverage]\n'
            'spec_dir = "spec"\n'
            'critical_globs = ["src/generated_*.rs", "src/vram_admission.rs"]\n'
            'generated_globs = ["src/generated_*.rs", "kernels/include/leansonic_verified.cuh"]\n'
            'exclude_globs = ["target/**"]\n',
            encoding="utf-8",
        )
        rc, rep = _run_measure(repo, "--config", str(cfg), "--baseline", str(baseline), "--ratchet")
        assert rc != 0 and rep["status"] == "FAIL", rep
        assert rep["scope_drift"]["status"] == "WARN", rep["scope_drift"]
        dropped = [d["path"] for d in rep["scope_drift"]["dropped_from_critical"]]
        assert "kernels/include/leansonic_verified.cuh" in dropped, dropped
        assert any(v["rule"] == "coverage_scope_drift" for v in rep["violations"]), rep["violations"]


def test_adding_exclude_globs_fails_ratchet() -> None:
    with tempfile.TemporaryDirectory() as td:
        repo = Path(td)
        cfg, baseline = _make_fixture_repo(repo)
        cfg.write_text(
            '[coverage]\n'
            'spec_dir = "spec"\n'
            'critical_globs = ["src/generated_*.rs", "src/vram_admission.rs", "kernels/include/leansonic_verified.cuh"]\n'
            'generated_globs = ["src/generated_*.rs", "kernels/include/leansonic_verified.cuh"]\n'
            'exclude_globs = ["target/**", "src/other.rs"]\n',
            encoding="utf-8",
        )
        rc, rep = _run_measure(repo, "--config", str(cfg), "--baseline", str(baseline), "--ratchet")
        assert rc != 0 and rep["status"] == "FAIL", rep
        assert rep["scope_drift"]["status"] == "WARN", rep["scope_drift"]
        excluded = [e["path"] for e in rep["scope_drift"]["excluded_by_config"]]
        assert "src/other.rs" in excluded, excluded
        assert any(v["rule"] == "coverage_scope_drift" for v in rep["violations"]), rep["violations"]


def test_reclassify_critical_to_generated_fails_ratchet() -> None:
    with tempfile.TemporaryDirectory() as td:
        repo = Path(td)
        cfg, baseline = _make_fixture_repo(repo)
        # Reclassify hand-written critical file src/vram_admission.rs as generated
        cfg.write_text(
            '[coverage]\n'
            'spec_dir = "spec"\n'
            'critical_globs = ["src/generated_*.rs", "src/vram_admission.rs", "kernels/include/leansonic_verified.cuh"]\n'
            'generated_globs = ["src/generated_*.rs", "src/vram_admission.rs", "kernels/include/leansonic_verified.cuh"]\n'
            'exclude_globs = ["target/**"]\n',
            encoding="utf-8",
        )
        rc, rep = _run_measure(repo, "--config", str(cfg), "--baseline", str(baseline), "--ratchet")
        assert rc != 0 and rep["status"] == "FAIL", rep
        assert rep["scope_drift"]["status"] == "WARN", rep["scope_drift"]
        recl = [r["path"] for r in rep["scope_drift"]["reclassified_to_generated"]]
        assert "src/vram_admission.rs" in recl, recl
        assert any(v["rule"] == "coverage_scope_drift" for v in rep["violations"]), rep["violations"]


def test_equal_count_critical_swap_fails_ratchet() -> None:
    with tempfile.TemporaryDirectory() as td:
        repo = Path(td)
        cfg, baseline = _make_fixture_repo(repo)
        # Swap vram_admission.rs out and other.rs in (same count of critical files)
        cfg.write_text(
            '[coverage]\n'
            'spec_dir = "spec"\n'
            'critical_globs = ["src/generated_*.rs", "src/other.rs", "kernels/include/leansonic_verified.cuh"]\n'
            'generated_globs = ["src/generated_*.rs", "kernels/include/leansonic_verified.cuh"]\n'
            'exclude_globs = ["target/**"]\n',
            encoding="utf-8",
        )
        rc, rep = _run_measure(repo, "--config", str(cfg), "--baseline", str(baseline), "--ratchet")
        assert rc != 0 and rep["status"] == "FAIL", rep
        assert rep["scope_drift"]["status"] == "WARN", rep["scope_drift"]
        assert rep["scope_drift"]["equal_count_critical_swap"] is True, rep["scope_drift"]


def test_legacy_baseline_without_scope_fails_closed() -> None:
    with tempfile.TemporaryDirectory() as td:
        repo = Path(td)
        cfg, baseline = _make_fixture_repo(repo)
        base = json.loads(baseline.read_text(encoding="utf-8"))
        base.pop("scope_config", None)
        base.pop("scope_manifest", None)
        baseline.write_text(json.dumps(base, indent=2), encoding="utf-8")
        rc, rep = _run_measure(repo, "--config", str(cfg), "--baseline", str(baseline), "--ratchet")
        assert rc != 0 and rep["status"] == "FAIL", rep
        assert rep["scope_drift"]["status"] == "UNCOMPARABLE", rep["scope_drift"]
        assert any(v["rule"] == "coverage_scope_drift" for v in rep["violations"]), rep["violations"]


def main() -> int:
    test_clean_and_equivalent_glob_pass()
    test_narrow_critical_globs_fails_ratchet()
    test_adding_exclude_globs_fails_ratchet()
    test_reclassify_critical_to_generated_fails_ratchet()
    test_equal_count_critical_swap_fails_ratchet()
    test_legacy_baseline_without_scope_fails_closed()
    print("[PASS] Scope-drift ratchet tests: 6/6 scenarios verified (clean, equiv-glob, narrow, exclude, reclassify, swap, legacy fail-closed).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
