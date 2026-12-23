#!/usr/bin/env python3
"""Unit & regression tests for #824 coverage scope-drift detection under --ratchet."""
from __future__ import annotations

import json
import re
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


def _make_mr_1199_repo(
    root: Path,
    *,
    emit_lean: str | None = None,
    policy_rs: str | None = None,
    sample_cuh: str | None = None,
) -> Path:
    """Create a minimal synthetic Lean + Rust + CUDA fixture for #1199 MR-1..MR-7."""
    (root / "spec" / "LeanSonic" / "Generated").mkdir(parents=True, exist_ok=True)
    (root / "src").mkdir(parents=True, exist_ok=True)
    (root / "kernels").mkdir(parents=True, exist_ok=True)
    (root / "spec" / "LeanSonic" / "Emit.lean").write_text(
        emit_lean
        if emit_lean is not None
        else (
            "def FOO_LIMIT_SSOT : Nat := 64\n"
            "theorem foo_limit_ok : FOO_LIMIT_SSOT = 64 := rfl\n"
            "namespace SharedQ6\n"
            "theorem store : True := trivial\n"
            "end SharedQ6\n"
        ),
        encoding="utf-8",
    )
    (root / "spec" / "LeanSonic" / "Generated" / "VramModel.lean").write_text(
        'def extractedRustBindings : List (String × String × String) :=\n'
        '  [ ("src/policy.rs", "Policy", "admit") ]\n'
        "abbrev admit := 0\n",
        encoding="utf-8",
    )
    (root / "src" / "generated_spec.rs").write_text(
        "// AUTO-GENERATED from LeanSonic\npub const FOO_LIMIT_SSOT: usize = 64;\n",
        encoding="utf-8",
    )
    (root / "src" / "policy.rs").write_text(
        policy_rs
        if policy_rs is not None
        else (
            "pub const MAX_LAYERS: usize = crate::generated_spec::FOO_LIMIT_SSOT;\n"
            "pub struct Policy;\n"
            "impl Policy {\n"
            "    pub fn admit(&self, x: usize) -> bool { if x > 0 { true } else { false } }\n"
            "}\n"
            "pub fn guarded_check(x: usize) -> bool {\n"
            "    if x <= crate::generated_spec::FOO_LIMIT_SSOT { true } else { false }\n"
            "}\n"
            "pub fn plain_fn(x: usize) -> usize { if x > 3 { x } else { 0 } }\n"
            "/// Verified by `Emit.lean::foo_limit_ok`\n"
            "pub fn cited_fn(x: usize) -> usize { if x > 1 { x } else { 1 } }\n"
        ),
        encoding="utf-8",
    )
    (root / "kernels" / "sample.cuh").write_text(
        sample_cuh
        if sample_cuh is not None
        else (
            "// Plain buffer store check\n"
            "__global__ void plain_k(int n) {\n"
            "    for (int i = 0; i < n; ++i) { if (i > 0) {} }\n"
            "}\n"
            "#define K_LIM FOO_LIMIT_SSOT\n"
        ),
        encoding="utf-8",
    )
    cfg = root / "lean_coverage.toml"
    cfg.write_text(
        '[coverage]\n'
        'spec_dir = "spec"\n'
        'critical_globs = ["src/generated_*.rs", "src/policy.rs", "kernels/sample.cuh"]\n'
        'generated_globs = ["src/generated_*.rs"]\n'
        'exclude_globs = ["target/**"]\n',
        encoding="utf-8",
    )
    return cfg


def _run_measure_with(measure_script: Path, repo: Path, cfg: Path) -> dict:
    proc = subprocess.run(
        [sys.executable, str(measure_script), str(repo), "--config", str(cfg), "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"measure failed: {proc.stderr or proc.stdout}"
    return json.loads(proc.stdout)


def _metric_snapshot(rep: dict) -> dict:
    return {
        "overall": rep["overall"],
        "critical_domain": rep["critical_domain"],
    }


def _counts_only_snapshot(snap: dict) -> dict:
    """Strip physical LOC fields (`loc_total`, `*_loc_pct`) so MR-3 checks semantic counts
    across line-wrapping/reformatting while preserving strict invariance of all counts."""
    out: dict = {}
    for scope in ("overall", "critical_domain"):
        fn = {k: v for k, v in snap[scope]["functions"].items() if "loc" not in k}
        out[scope] = {
            "constants": snap[scope]["constants"],
            "functions": fn,
            "decisions": snap[scope]["decisions"],
        }
    return out


def _evaluate_mr_1199_suite(measure_script: Path) -> dict[str, bool]:
    """Run all 7 metamorphic relations (#1199 MR-1..MR-7) against `measure_script`."""
    results: dict[str, bool] = {}

    # Baseline R0
    with tempfile.TemporaryDirectory() as td0:
        cfg0 = _make_mr_1199_repo(Path(td0))
        r0 = _metric_snapshot(_run_measure_with(measure_script, Path(td0), cfg0))

    # MR-1: Comment add/paraphrase including generic prose homonyms (`store`, `FOO_LIMIT_SSOT`)
    with tempfile.TemporaryDirectory() as td1:
        cfg1 = _make_mr_1199_repo(
            Path(td1),
            emit_lean=(
                "-- comment mentioning store and foo_limit_ok\n"
                "def FOO_LIMIT_SSOT : Nat := 64\n"
                "theorem foo_limit_ok : FOO_LIMIT_SSOT = 64 := rfl\n"
                "namespace SharedQ6\n"
                "/- nested /- comment -/ store -/\n"
                "theorem store : True := trivial\n"
                "end SharedQ6\n"
            ),
            policy_rs=(
                "// Paraphrase: MAX_LAYERS mirrors FOO_LIMIT_SSOT limit semantics\n"
                "pub const MAX_LAYERS: usize = crate::generated_spec::FOO_LIMIT_SSOT;\n"
                "pub struct Policy;\n"
                "impl Policy {\n"
                "    /// Documentation about admit and store\n"
                "    pub fn admit(&self, x: usize) -> bool { if x > 0 { true } else { false } }\n"
                "}\n"
                "/* /* nested */ comment citing store word in prose */\n"
                "pub fn guarded_check(x: usize) -> bool {\n"
                "    if x <= crate::generated_spec::FOO_LIMIT_SSOT { true } else { false }\n"
                "}\n"
                "// General store path without explicit directive\n"
                "pub fn plain_fn(x: usize) -> usize { let _s = r#\"FOO_LIMIT_SSOT\"#; if x > 3 { x } else { 0 } }\n"
                "/// Verified by `Emit.lean::foo_limit_ok`\n"
                "pub fn cited_fn(x: usize) -> usize { if x > 1 { x } else { 1 } }\n"
            ),
            sample_cuh=(
                "// Buffer store width aligned check in plain prose\n"
                "/* store FOO_LIMIT_SSOT */\n"
                "__global__ void plain_k(int n) {\n"
                "    for (int i = 0; i < n; ++i) { if (i > 0) {} }\n"
                "}\n"
                "#define K_LIM FOO_LIMIT_SSOT\n"
            ),
        )
        r1 = _metric_snapshot(_run_measure_with(measure_script, Path(td1), cfg1))
        results["MR-1"] = r1 == r0

    # MR-2: Consistent theorem rename (`foo_limit_ok` -> `foo_limit_v2`) in both Lean and citation
    with tempfile.TemporaryDirectory() as td2:
        cfg2 = _make_mr_1199_repo(
            Path(td2),
            emit_lean=(
                "def FOO_LIMIT_SSOT : Nat := 64\n"
                "theorem foo_limit_v2 : FOO_LIMIT_SSOT = 64 := rfl\n"
                "namespace SharedQ6\n"
                "theorem store : True := trivial\n"
                "end SharedQ6\n"
            ),
            policy_rs=(
                "pub const MAX_LAYERS: usize = crate::generated_spec::FOO_LIMIT_SSOT;\n"
                "pub struct Policy;\n"
                "impl Policy {\n"
                "    pub fn admit(&self, x: usize) -> bool { if x > 0 { true } else { false } }\n"
                "}\n"
                "pub fn guarded_check(x: usize) -> bool {\n"
                "    if x <= crate::generated_spec::FOO_LIMIT_SSOT { true } else { false }\n"
                "}\n"
                "pub fn plain_fn(x: usize) -> usize { if x > 3 { x } else { 0 } }\n"
                "/// Verified by `Emit.lean::foo_limit_v2`\n"
                "pub fn cited_fn(x: usize) -> usize { if x > 1 { x } else { 1 } }\n"
            ),
        )
        r2 = _metric_snapshot(_run_measure_with(measure_script, Path(td2), cfg2))
        results["MR-2"] = r2 == r0

    # MR-3: Declaration reorder and whitespace/formatting changes
    with tempfile.TemporaryDirectory() as td3:
        cfg3 = _make_mr_1199_repo(
            Path(td3),
            emit_lean=(
                "namespace SharedQ6\n"
                "theorem store : True := trivial\n"
                "end SharedQ6\n\n"
                "theorem foo_limit_ok : FOO_LIMIT_SSOT = 64 := rfl\n"
                "def FOO_LIMIT_SSOT : Nat := 64\n"
            ),
            policy_rs=(
                "/// Verified by `Emit.lean::foo_limit_ok`\n"
                "pub fn cited_fn(x: usize) -> usize {\n    if x > 1 { x } else { 1 }\n}\n\n"
                "pub fn plain_fn(x: usize) -> usize {\n    if x > 3 { x } else { 0 }\n}\n\n"
                "pub fn guarded_check(x: usize) -> bool {\n"
                "    if x <= crate::generated_spec::FOO_LIMIT_SSOT {\n        true\n    } else {\n        false\n    }\n}\n\n"
                "pub struct Policy;\n"
                "impl Policy {\n"
                "    pub fn admit(&self, x: usize) -> bool {\n        if x > 0 { true } else { false }\n    }\n}\n\n"
                "pub const MAX_LAYERS: usize = crate::generated_spec::FOO_LIMIT_SSOT;\n"
            ),
            sample_cuh=(
                "#define K_LIM FOO_LIMIT_SSOT\n\n"
                "// Plain buffer store check\n"
                "__global__ void plain_k(int n) {\n"
                "    for (int i = 0; i < n; ++i) {\n        if (i > 0) {}\n    }\n}\n"
            ),
        )
        r3 = _metric_snapshot(_run_measure_with(measure_script, Path(td3), cfg3))
        results["MR-3"] = _counts_only_snapshot(r3) == _counts_only_snapshot(r0)

    # MR-4: Add unrelated theorem & function (existing verified counts MUST be unchanged)
    with tempfile.TemporaryDirectory() as td4:
        cfg4 = _make_mr_1199_repo(
            Path(td4),
            emit_lean=(
                "def FOO_LIMIT_SSOT : Nat := 64\n"
                "theorem foo_limit_ok : FOO_LIMIT_SSOT = 64 := rfl\n"
                "theorem unrelated_extra_ok : True := trivial\n"
                "theorem buffer : True := trivial\n"
                "namespace SharedQ6\n"
                "theorem store : True := trivial\n"
                "end SharedQ6\n"
            ),
            policy_rs=(
                "pub const MAX_LAYERS: usize = crate::generated_spec::FOO_LIMIT_SSOT;\n"
                "pub struct Policy;\n"
                "impl Policy {\n"
                "    pub fn admit(&self, x: usize) -> bool { if x > 0 { true } else { false } }\n"
                "}\n"
                "pub fn guarded_check(x: usize) -> bool {\n"
                "    if x <= crate::generated_spec::FOO_LIMIT_SSOT { true } else { false }\n"
                "}\n"
                "pub fn plain_fn(x: usize) -> usize { if x > 3 { x } else { 0 } }\n"
                "pub fn unrelated_fn(x: usize) -> usize { if x > 9 { x } else { 0 } }\n"
                "/// Verified by `Emit.lean::foo_limit_ok`\n"
                "pub fn cited_fn(x: usize) -> usize { if x > 1 { x } else { 1 } }\n"
            ),
        )
        r4 = _metric_snapshot(_run_measure_with(measure_script, Path(td4), cfg4))
        ov0, ov4 = r0["overall"], r4["overall"]
        results["MR-4"] = (
            ov4["constants"] == ov0["constants"]
            and ov4["functions"]["l1_generated_or_extracted"] == ov0["functions"]["l1_generated_or_extracted"]
            and ov4["functions"]["l2_ssot_wired"] == ov0["functions"]["l2_ssot_wired"]
            and ov4["functions"]["l3_theorem_anchored"] == ov0["functions"]["l3_theorem_anchored"]
            and ov4["functions"]["total"] == ov0["functions"]["total"] + 1
            and ov4["functions"]["unverified"] == ov0["functions"]["unverified"] + 1
            and ov4["decisions"]["lean_guarded"] == ov0["decisions"]["lean_guarded"]
            and ov4["decisions"]["theorem_anchored"] == ov0["decisions"]["theorem_anchored"]
            and ov4["decisions"]["total"] == ov0["decisions"]["total"] + 1
            and ov4["decisions"]["unverified"] == ov0["decisions"]["unverified"] + 1
        )

    # MR-5: Remove 1 guard -> verified drops by exact 1 branch, zero bleed
    with tempfile.TemporaryDirectory() as td5:
        cfg5 = _make_mr_1199_repo(
            Path(td5),
            policy_rs=(
                "pub const MAX_LAYERS: usize = crate::generated_spec::FOO_LIMIT_SSOT;\n"
                "pub struct Policy;\n"
                "impl Policy {\n"
                "    pub fn admit(&self, x: usize) -> bool { if x > 0 { true } else { false } }\n"
                "}\n"
                "pub fn guarded_check(x: usize) -> bool {\n"
                "    if x <= 64 { true } else { false }\n"
                "}\n"
                "pub fn plain_fn(x: usize) -> usize { if x > 3 { x } else { 0 } }\n"
                "/// Verified by `Emit.lean::foo_limit_ok`\n"
                "pub fn cited_fn(x: usize) -> usize { if x > 1 { x } else { 1 } }\n"
            ),
        )
        r5 = _metric_snapshot(_run_measure_with(measure_script, Path(td5), cfg5))
        ov0, ov5 = r0["overall"], r5["overall"]
        results["MR-5"] = (
            ov5["constants"] == ov0["constants"]
            and ov5["decisions"]["lean_guarded"] == ov0["decisions"]["lean_guarded"] - 1
            and ov5["decisions"]["theorem_anchored"] == ov0["decisions"]["theorem_anchored"]
            and ov5["decisions"]["unverified"] == ov0["decisions"]["unverified"] + 1
            and ov5["functions"]["l2_ssot_wired"] == ov0["functions"]["l2_ssot_wired"] - 1
            and ov5["functions"]["unverified"] == ov0["functions"]["unverified"] + 1
        )

    # MR-6: Add 1 explicit theorem citation -> verified increases by exact target fn decisions
    with tempfile.TemporaryDirectory() as td6:
        cfg6 = _make_mr_1199_repo(
            Path(td6),
            sample_cuh=(
                "// Verified by `SharedQ6.store`\n"
                "__global__ void plain_k(int n) {\n"
                "    for (int i = 0; i < n; ++i) { if (i > 0) {} }\n"
                "}\n"
                "#define K_LIM FOO_LIMIT_SSOT\n"
            ),
        )
        r6 = _metric_snapshot(_run_measure_with(measure_script, Path(td6), cfg6))
        ov0, ov6 = r0["overall"], r6["overall"]
        results["MR-6"] = (
            ov6["constants"] == ov0["constants"]
            and ov6["functions"]["l1_generated_or_extracted"] == ov0["functions"]["l1_generated_or_extracted"]
            and ov6["functions"]["l2_ssot_wired"] == ov0["functions"]["l2_ssot_wired"]
            and ov6["functions"]["l3_theorem_anchored"] == ov0["functions"]["l3_theorem_anchored"] + 1
            and ov6["decisions"]["lean_guarded"] == ov0["decisions"]["lean_guarded"]
            and ov6["decisions"]["theorem_anchored"] == ov0["decisions"]["theorem_anchored"] + 2
            and ov6["decisions"]["unverified"] == ov0["decisions"]["unverified"] - 2
        )

    # MR-7: Revert 1 constant from SSOT ref to literal -> constant SSOT drops by exact 1
    with tempfile.TemporaryDirectory() as td7:
        cfg7 = _make_mr_1199_repo(
            Path(td7),
            policy_rs=(
                "pub const MAX_LAYERS: usize = 64; // FOO_LIMIT_SSOT\n"
                "pub struct Policy;\n"
                "impl Policy {\n"
                "    pub fn admit(&self, x: usize) -> bool { if x > 0 { true } else { false } }\n"
                "}\n"
                "pub fn guarded_check(x: usize) -> bool {\n"
                "    if x <= crate::generated_spec::FOO_LIMIT_SSOT { true } else { false }\n"
                "}\n"
                "pub fn plain_fn(x: usize) -> usize { if x > 3 { x } else { 0 } }\n"
                "/// Verified by `Emit.lean::foo_limit_ok`\n"
                "pub fn cited_fn(x: usize) -> usize { if x > 1 { x } else { 1 } }\n"
            ),
        )
        r7 = _metric_snapshot(_run_measure_with(measure_script, Path(td7), cfg7))
        ov0, ov7 = r0["overall"], r7["overall"]
        results["MR-7"] = (
            ov7["constants"]["ssot_referenced"] == ov0["constants"]["ssot_referenced"] - 1
            and ov7["constants"]["unverified"] == ov0["constants"]["unverified"] + 1
            and ov7["constants"]["ssot_generated"] == ov0["constants"]["ssot_generated"]
            and ov7["functions"] == ov0["functions"]
            and ov7["decisions"] == ov0["decisions"]
        )

    return results


def test_metamorphic_relations_1199() -> None:
    """Issue #1199: MR-1..MR-7 metamorphic audit on synthetic fixtures, 2-run determinism,
    and planted-fault red control restoring generic prose-word matching (`store`)."""
    run1 = _evaluate_mr_1199_suite(MEASURE)
    run2 = _evaluate_mr_1199_suite(MEASURE)
    assert run1 == run2, f"MR verdicts must be deterministic across 2 runs: {run1} != {run2}"
    assert all(run1.values()), f"MR-1..MR-7 violation(s) on current measurer: {run1}"

    # Planted-fault red control: copy `measure_lean_coverage.py` to a temp file and re-enable
    # bare prose-word theorem matching; MR-1 MUST fail closed (turn RED).
    orig_src = MEASURE.read_text(encoding="utf-8")
    needle = "def find_verified_theorems_in_doc(doc: str, lean_index: LeanSpecIndex) -> list[str]:"
    assert needle in orig_src, "expected find_verified_theorems_in_doc signature"
    mutant_fn = (
        needle
        + "\n    hits = {t for t in re.findall(r'\\b[A-Za-z_][A-Za-z0-9_]{3,}\\b', doc) if t in lean_index.theorems}\n"
        "    return sorted(hits)\n"
        "def _unused_orig_find_verified_theorems_in_doc(doc: str, lean_index: LeanSpecIndex) -> list[str]:"
    )
    with tempfile.TemporaryDirectory() as td_mut:
        mut_script = Path(td_mut) / "measure_lean_coverage_mut.py"
        mut_script.write_text(orig_src.replace(needle, mutant_fn, 1), encoding="utf-8")
        mut_res = _evaluate_mr_1199_suite(mut_script)
        assert mut_res["MR-1"] is False, f"planted prose-matching mutant MUST fail MR-1: {mut_res}"


def _extract_git_diff_paths(text: str) -> set[str]:
    """Extract path arguments from the Gate 1 `git diff --exit-code` multiline block."""
    m = re.search(r"git diff --exit-code\s*(?:\\\n|\s+)(?P<body>(?:[^\n]+\\\n)*[^\n]+)", text)
    assert m is not None, "Expected `git diff --exit-code` block in Gate 1 script/workflow"
    tokens = re.findall(r"[A-Za-z0-9_./-]+\.[A-Za-z0-9_]+", m.group("body"))
    return set(tokens)


def test_emit_lean_generated_files_synced_across_ci_and_local_1408() -> None:
    """Issue #1408: Every file written by `spec/LeanSonic/Emit.lean` (`def main`) MUST be checked
    by BOTH CI Gate 1 (`.github/workflows/ci_gates.yml`) AND local Gate 1 (`tools/check_all_gates.sh`),
    plus `LEAN_GENERATED_FILES` in `crates/leansonic-core/tests/hygiene_gate.rs`."""
    emit_src = (ROOT / "spec" / "LeanSonic" / "Emit.lean").read_text(encoding="utf-8")
    main_idx = emit_src.rfind("def main (args : List String)")
    assert main_idx != -1, "Expected `def main` in spec/LeanSonic/Emit.lean"
    main_body = emit_src[main_idx:]
    emitted = set(re.findall(r'repoRoot\s*\+\+\s*"/([^"]+)"', main_body))
    assert len(emitted) >= 12, f"Expected >= 12 emitted files in Emit.lean, found {sorted(emitted)}"
    assert "crates/leansonic-core/src/generated_opt_strategy.rs" in emitted

    ci_gates = (ROOT / ".github" / "workflows" / "ci_gates.yml").read_text(encoding="utf-8")
    ci_paths = _extract_git_diff_paths(ci_gates)
    missing_ci = sorted(emitted - ci_paths)
    assert not missing_ci, (
        f"#1408 drift: .github/workflows/ci_gates.yml Gate 1 `git diff --exit-code` is missing "
        f"Emit.lean output(s): {missing_ci}"
    )
    assert "docs/benchmarks/receipt.v1.json" in ci_paths, (
        "ci_gates.yml Gate 1 must also verify docs/benchmarks/receipt.v1.json"
    )

    local_gate = (ROOT / "tools" / "check_all_gates.sh").read_text(encoding="utf-8")
    local_paths = _extract_git_diff_paths(local_gate)
    missing_local = sorted(emitted - local_paths)
    assert not missing_local, (
        f"#1408 drift: tools/check_all_gates.sh Gate 1 `git diff --exit-code` is missing "
        f"Emit.lean output(s): {missing_local}"
    )

    hygiene_rs = (ROOT / "crates" / "leansonic-core" / "tests" / "hygiene_gate.rs").read_text(
        encoding="utf-8"
    )
    m_arr = re.search(r"const LEAN_GENERATED_FILES:\s*&\[&str\]\s*=\s*&\[(?P<items>.*?)\];", hygiene_rs, re.S)
    assert m_arr is not None, "Expected LEAN_GENERATED_FILES array in hygiene_gate.rs"
    hygiene_paths = set(re.findall(r'"([^"]+)"', m_arr.group("items")))
    missing_hygiene = sorted(emitted - hygiene_paths)
    assert not missing_hygiene, (
        f"#1408 drift: crates/leansonic-core/tests/hygiene_gate.rs LEAN_GENERATED_FILES is missing "
        f"Emit.lean output(s): {missing_hygiene}"
    )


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
    test_metamorphic_relations_1199()
    test_emit_lean_generated_files_synced_across_ci_and_local_1408()
    print("[PASS] Scope-drift, qualified-L1, unused-binding, #1120 L3-doc, #1122 CUDA-audit-SSOT, #1199 MR-1..MR-7 & #1408 Emit.lean-CI sync tests: 12/12 scenarios verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
