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


def test_extracted_l1_qualified_by_file_and_type_876() -> None:
    """Issue #876: L1 extracted matching MUST qualify by `(file, owner_type, fn_name)`.

    - Same method name in a different file (`PromptParkPool::used_bytes`) MUST stay unverified.
    - Same method name on a different type in the same file (`OtherState::used_bytes`) MUST stay unverified
      (and its decisions MUST NOT inherit `lean_guarded`).
    - Callers in unrelated files invoking `self.used_bytes()` MUST NOT be falsely marked `l2_ssot_wired`.
    """
    with tempfile.TemporaryDirectory() as td:
        repo = Path(td)
        (repo / "spec" / "LeanSonic" / "Generated").mkdir(parents=True)
        (repo / "src").mkdir(parents=True)

        (repo / "spec" / "LeanSonic" / "Generated" / "VramModel.lean").write_text(
            'def extractedRustBindings : List (String × String × String) :=\n'
            '  [ ("src/vram_admission.rs", "VramState", "used_bytes")\n'
            '  , ("src/vram_admission.rs", "", "free_plan")\n'
            '  ]\n'
            'abbrev used_bytes := 0\n'
            'abbrev free_plan := 0\n',
            encoding="utf-8",
        )
        (repo / "src" / "vram_admission.rs").write_text(
            "pub struct VramState;\n"
            "impl VramState {\n"
            "    pub fn used_bytes(&self) -> usize { if true { 1 } else { 0 } }\n"
            "}\n"
            "pub struct OtherState;\n"
            "impl OtherState {\n"
            "    pub fn used_bytes(&self) -> usize { if true { 2 } else { 0 } }\n"
            "}\n"
            "pub fn free_plan(x: usize) -> usize { x }\n",
            encoding="utf-8",
        )
        (repo / "src" / "sticky_slot.rs").write_text(
            "pub struct PromptParkPool;\n"
            "impl PromptParkPool {\n"
            "    pub fn used_bytes(&self) -> usize { 0 }\n"
            "    pub fn caller(&self) -> usize { self.used_bytes() }\n"
            "}\n"
            "pub fn free_plan(x: usize) -> usize { x }\n",
            encoding="utf-8",
        )
        cfg = repo / "lean_coverage.toml"
        cfg.write_text(
            '[coverage]\n'
            'spec_dir = "spec"\n'
            'critical_globs = ["src/vram_admission.rs"]\n'
            'generated_globs = []\n'
            'exclude_globs = ["target/**"]\n',
            encoding="utf-8",
        )

        # Verify via measure_lean_coverage API directly AND CLI JSON output
        sys.path.insert(0, str(ROOT / "ci"))
        import measure_lean_coverage as mlc  # type: ignore

        rc, rep = _run_measure(repo, "--config", str(cfg))
        assert rc == 0 and rep["status"] == "PASS", rep
        # Overall has 6 functions: ONLY VramState::used_bytes and vram_admission::free_plan are L1!
        assert rep["overall"]["functions"]["total"] == 6, rep["overall"]["functions"]
        assert rep["overall"]["functions"]["l1_generated_or_extracted"] == 2, rep["overall"]["functions"]
        assert rep["overall"]["functions"]["l2_ssot_wired"] == 0, rep["overall"]["functions"]
        assert rep["overall"]["functions"]["unverified"] == 4, rep["overall"]["functions"]
        # Critical domain (vram_admission.rs) has 2 decisions (1 in VramState::used_bytes, 1 in OtherState::used_bytes):
        # ONLY VramState::used_bytes's branch is lean_guarded; OtherState::used_bytes's branch MUST remain unverified!
        assert rep["critical_domain"]["decisions"]["total"] == 2, rep["critical_domain"]["decisions"]
        assert rep["critical_domain"]["decisions"]["lean_guarded"] == 1, rep["critical_domain"]["decisions"]
        assert rep["critical_domain"]["decisions"]["unverified"] == 1, rep["critical_domain"]["decisions"]

        # Verify exact per-function classification helper parity
        _, fs_vram, _ = mlc.parse_rust_file("src/vram_admission.rs", (repo / "src" / "vram_admission.rs").read_text(), False)
        _, fs_sticky, _ = mlc.parse_rust_file("src/sticky_slot.rs", (repo / "src" / "sticky_slot.rs").read_text(), False)
        idx = mlc.index_lean_spec(repo, repo / "spec")
        assert ("src/vram_admission.rs", "VramState", "used_bytes") in idx.extracted_bindings
        assert "used_bytes" not in idx.extracted_fn_names
        matched = [
            (f.file, f.owner_type, f.name)
            for f in (fs_vram + fs_sticky)
            if mlc._is_l1_extracted_func(f, idx.extracted_bindings, idx.extracted_fn_names)
        ]
        assert matched == [
            ("src/vram_admission.rs", "VramState", "used_bytes"),
            ("src/vram_admission.rs", "", "free_plan"),
        ], matched


def test_unused_ssot_binding_rejected_and_real_delegation_verified_1015() -> None:
    """Issue #1015: Unused bindings (`let _cap = FOO_SSOT;`, `let _ = FOO_SSOT;`, bare path stmt)
    MUST NOT inflate L2 function wiring, while genuine live SSOT usage and verified return/state
    delegation (`Self::new()` / `*self = Self::new()`) MUST track the callee's real SSOT status."""
    with tempfile.TemporaryDirectory() as td:
        repo = Path(td)
        (repo / "spec" / "LeanSonic").mkdir(parents=True)
        (repo / "src").mkdir(parents=True)
        (repo / "spec" / "LeanSonic" / "Emit.lean").write_text(
            "def FOO_LIMIT_SSOT : Nat := 64\ntheorem foo_limit_ok : FOO_LIMIT_SSOT = 64 := rfl\n",
            encoding="utf-8",
        )
        (repo / "src" / "generated_spec.rs").write_text(
            "// AUTO-GENERATED from LeanSonic\npub const FOO_LIMIT_SSOT: usize = 64;\n",
            encoding="utf-8",
        )
        cfg = repo / "lean_coverage.toml"
        cfg.write_text(
            '[coverage]\n'
            'spec_dir = "spec"\n'
            'critical_globs = ["src/generated_*.rs", "src/curve.rs"]\n'
            'generated_globs = ["src/generated_*.rs"]\n'
            'exclude_globs = ["target/**"]\n',
            encoding="utf-8",
        )

        # Case A: 3 genuinely connected (`new` live use + `default` & `reset` delegating to `new`)
        #         + 4 adversarial non-connected (unused `_cap`, wildcard `_`, bare path, dead binding + unverified delegate)
        (repo / "src" / "curve.rs").write_text(
            "pub struct Curve { pub cap: usize }\n"
            "impl Default for Curve {\n"
            "    fn default() -> Self { Self::new() }\n"
            "}\n"
            "impl Curve {\n"
            "    pub fn new() -> Self {\n"
            "        let cap = crate::generated_spec::FOO_LIMIT_SSOT;\n"
            "        Self { cap }\n"
            "    }\n"
            "    pub fn reset(&mut self) { *self = Self::new(); }\n"
            "    pub fn plain_helper() -> Self { Self { cap: 7 } }\n"
            "    pub fn dead_underscore_only() -> usize {\n"
            "        let _cap = crate::generated_spec::FOO_LIMIT_SSOT;\n"
            "        7\n"
            "    }\n"
            "    pub fn dead_wildcard_only() -> usize {\n"
            "        let _ = crate::generated_spec::FOO_LIMIT_SSOT;\n"
            "        7\n"
            "    }\n"
            "    pub fn dead_bare_stmt_only() -> usize {\n"
            "        crate::generated_spec::FOO_LIMIT_SSOT;\n"
            "        7\n"
            "    }\n"
            "    pub fn dead_binding_plus_unverified_delegate() -> Self {\n"
            "        let _cap = crate::generated_spec::FOO_LIMIT_SSOT;\n"
            "        Self::plain_helper()\n"
            "    }\n"
            "}\n",
            encoding="utf-8",
        )
        rc, rep = _run_measure(repo, "--config", str(cfg))
        assert rc == 0 and rep["status"] == "PASS", rep
        cf = rep["critical_domain"]["functions"]
        # Exactly 3 L2 functions (`new`, `default`, `reset`); all 5 others (`plain_helper` + 4 dead-binding decoys) MUST stay unverified!
        assert cf["total"] == 8, cf
        assert cf["l2_ssot_wired"] == 3, cf
        assert cf["unverified"] == 5, cf

        # Case B: Break `new()` so it no longer uses `FOO_LIMIT_SSOT` (even with a dead `_cap` left in `default()`):
        #         `new`, `default`, and `reset` MUST ALL drop to `unverified` (`l2_ssot_wired == 0`)!
        (repo / "src" / "curve.rs").write_text(
            "pub struct Curve { pub cap: usize }\n"
            "impl Default for Curve {\n"
            "    fn default() -> Self {\n"
            "        let _cap = crate::generated_spec::FOO_LIMIT_SSOT;\n"
            "        Self::new()\n"
            "    }\n"
            "}\n"
            "impl Curve {\n"
            "    pub fn new() -> Self { Self { cap: 7 } }\n"
            "    pub fn reset(&mut self) { *self = Self::new(); }\n"
            "}\n",
            encoding="utf-8",
        )
        rc2, rep2 = _run_measure(repo, "--config", str(cfg))
        assert rc2 == 0 and rep2["status"] == "PASS", rep2
        cf2 = rep2["critical_domain"]["functions"]
        assert cf2["total"] == 3, cf2
        assert cf2["l2_ssot_wired"] == 0, cf2
        assert cf2["unverified"] == 3, cf2


def test_prose_word_not_mistaken_for_l3_theorem_1120() -> None:
    """Issue #1120: Generic prose words (`store`, `aligned`, `counts`, `fit`) MUST NOT match
    bare short Lean theorem names or mark enclosing functions/loops as L3 `theorem_anchored`,
    while explicit backticked/qualified citations (`SharedQ6.store`, `Emit.lean::foo_limit_ok`,
    `` `foo_limit_ok` ``) MUST continue to count as L3."""
    with tempfile.TemporaryDirectory() as td:
        repo = Path(td)
        (repo / "spec" / "LeanSonic").mkdir(parents=True)
        (repo / "kernels").mkdir(parents=True)
        (repo / "spec" / "LeanSonic" / "Emit.lean").write_text(
            "namespace SharedQ6\n"
            "theorem store : True := trivial\n"
            "theorem aligned : True := trivial\n"
            "theorem counts : True := trivial\n"
            "theorem fit : True := trivial\n"
            "end SharedQ6\n"
            "theorem foo_limit_ok : True := trivial\n",
            encoding="utf-8",
        )
        (repo / "kernels" / "sample.cuh").write_text(
            "// BF16 output store width aligned counts fit for buffer\n"
            "__global__ void prose_only_kernel(int n) {\n"
            "    for (int i = 0; i < n; ++i) { if (i > 0) {} }\n"
            "}\n"
            "// Verified by `SharedQ6.store` and `Emit.lean::foo_limit_ok`\n"
            "__global__ void explicit_cited_kernel(int n) {\n"
            "    for (int i = 0; i < n; ++i) { if (i > 0) {} }\n"
            "}\n",
            encoding="utf-8",
        )
        cfg = repo / "lean_coverage.toml"
        cfg.write_text(
            '[coverage]\n'
            'spec_dir = "spec"\n'
            'critical_globs = []\n'
            'generated_globs = []\n'
            'exclude_globs = ["target/**"]\n',
            encoding="utf-8",
        )
        rc, rep = _run_measure(repo, "--config", str(cfg))
        assert rc == 0 and rep["status"] == "PASS", rep
        # Exactly 1 L3 function (`explicit_cited_kernel`), 1 unverified (`prose_only_kernel`)
        assert rep["overall"]["functions"]["total"] == 2, rep["overall"]["functions"]
        assert rep["overall"]["functions"]["l3_theorem_anchored"] == 1, rep["overall"]["functions"]
        assert rep["overall"]["functions"]["unverified"] == 1, rep["overall"]["functions"]
        # Decisions (2 per fn = 4 total: 1 loop + 1 branch each): ONLY explicit_cited_kernel's 2 are anchored
        assert rep["overall"]["decisions"]["total"] == 4, rep["overall"]["decisions"]
        assert rep["overall"]["decisions"]["theorem_anchored"] == 2, rep["overall"]["decisions"]
        assert rep["overall"]["decisions"]["unverified"] == 2, rep["overall"]["decisions"]
        assert rep["overall"]["decisions"]["loops"]["theorem_anchored"] == 1, rep["overall"]["decisions"]["loops"]

        # Adding another unrelated short theorem (`buffer`, `width`) MUST NOT change any count
        (repo / "spec" / "LeanSonic" / "Emit.lean").write_text(
            "namespace SharedQ6\n"
            "theorem store : True := trivial\n"
            "theorem aligned : True := trivial\n"
            "theorem counts : True := trivial\n"
            "theorem fit : True := trivial\n"
            "theorem buffer : True := trivial\n"
            "theorem width : True := trivial\n"
            "end SharedQ6\n"
            "theorem foo_limit_ok : True := trivial\n",
            encoding="utf-8",
        )
        rc2, rep2 = _run_measure(repo, "--config", str(cfg))
        assert rc2 == 0 and rep2["overall"]["functions"] == rep["overall"]["functions"], (rep, rep2)
        assert rep2["overall"]["decisions"] == rep["overall"]["decisions"], (rep, rep2)


def test_cuda_audit_targets_ssot_wired_1122() -> None:
    """Issue #1122: Local Gate 2b (`tools/check_all_gates.sh`) and CI workflows (`ci_gates.yml`,
    `blackwell_self_hosted_gate.yml`) MUST stay aligned with `ci/cuda_audit_targets.json` and
    run `tools/audit_ptx_lean.py`."""
    manifest_path = ROOT / "ci" / "cuda_audit_targets.json"
    assert manifest_path.is_file(), f"Missing SSOT manifest: {manifest_path}"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["ptx_and_sass_arches"] == ["sm_120a", "sm_121a"], manifest
    assert set(manifest["ptx_and_sass_tus"]) >= {"inkling2_sm120", "qwen38_sm120", "qwen4_sm120"}, manifest

    ci_gates = (ROOT / ".github" / "workflows" / "ci_gates.yml").read_text(encoding="utf-8")
    assert "tools/audit_ptx_lean.py --self-test" in ci_gates, "ci_gates.yml must run audit_ptx_lean.py --self-test"
    assert "python3 tools/audit_ptx_lean.py" in ci_gates, "ci_gates.yml must run audit_ptx_lean.py"

    bw_gate = (ROOT / ".github" / "workflows" / "blackwell_self_hosted_gate.yml").read_text(encoding="utf-8")
    assert "ci/cuda_audit_targets.json" in bw_gate, "blackwell_self_hosted_gate.yml must consume ci/cuda_audit_targets.json"
    assert "tools/audit_ptx_lean.py --ptx" in bw_gate, "blackwell_self_hosted_gate.yml must run audit_ptx_lean.py --ptx"

    local_gate = (ROOT / "tools" / "check_all_gates.sh").read_text(encoding="utf-8")
    assert "ci/cuda_audit_targets.json" in local_gate, "tools/check_all_gates.sh must consume ci/cuda_audit_targets.json"
    assert "tools/audit_ptx_lean.py --self-test" in local_gate, "tools/check_all_gates.sh must run audit_ptx_lean.py --self-test"


def main() -> int:
    test_clean_and_equivalent_glob_pass()
    test_narrow_critical_globs_fails_ratchet()
    test_adding_exclude_globs_fails_ratchet()
    test_reclassify_critical_to_generated_fails_ratchet()
    test_equal_count_critical_swap_fails_ratchet()
    test_legacy_baseline_without_scope_fails_closed()
    test_extracted_l1_qualified_by_file_and_type_876()
    test_unused_ssot_binding_rejected_and_real_delegation_verified_1015()
    test_prose_word_not_mistaken_for_l3_theorem_1120()
    test_cuda_audit_targets_ssot_wired_1122()
    print("[PASS] Scope-drift, qualified-L1, unused-binding, #1120 L3-doc & #1122 CUDA-audit-SSOT tests: 10/10 scenarios verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
