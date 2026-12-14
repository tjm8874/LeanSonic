#!/usr/bin/env python3
"""CPU-only fixture regression tests for `ci/pr_verification_summary.py` (Issue #776).

Verifies all acceptance criteria without requiring a GPU:
1. Dropping `kernels/include/leansonic_verified.cuh` from `critical_globs` (including an
   equal-count swap that preserves aggregate file count/rate) surfaces exact path + reason.
2. Equivalent glob rewrite emits zero scope-drift warnings.
3. Distinguishes surviving-file config exclusion from file deletion and rename.
4. Generated header change surfaces `spec/LeanSonic/Emit.lean`, `lake exe leansonic-gen ..`,
   and `git diff --exit-code` regeneration check.
5. Handwritten CUDA change (`kernels/qwen4_sm120.cu`) does not conflate "outside critical scope"
   with "no verification needed", and lists static audits + `0-ULP` + `ABBA` (incl. `DFlash 2`).
6. Strict receipt matching (separate `0-ULP` and `ABBA` columns):
   - No receipt -> `未実施`
   - Wrong commit SHA -> `未実施`
   - Solo-only receipt for DF2 path -> Solo `合格`, DF2 `未実施`
   - Self-test-only receipt -> `未実施`
   - Wrong GPU -> `未実施`
   - Exact SHA + GPU + DF2 receipt for `0-ULP` only -> `0-ULP` `合格`, `ABBA` `未実施`
   - Exact SHA + GPU + DF2 receipts for both -> both `合格`
7. Doc-only PR marks GPU `0-ULP` and `ABBA` as `対象外`.
8. Unmapped file marks verification as `未判定` (fail-closed).
"""

from __future__ import annotations

import pathlib
import sys

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import pr_verification_summary as pvs  # noqa: E402

SHA_HEAD = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
SHA_OTHER = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
GPU_PRO5000 = "NVIDIA RTX PRO 5000 72GB Blackwell"
GPU_5070TI = "NVIDIA GeForce RTX 5070 Ti"

BASE_CONFIG = {
    "exclude_globs": ["docs/**", "tests/**"],
    "critical_globs": [
        "crates/leansonic-core/src/generated_*.rs",
        "crates/leansonic-core/src/vram_admission.rs",
        "crates/leansonic-core/src/spec_*.rs",
        "kernels/include/leansonic_verified.cuh",
    ],
    "generated_globs": ["**/generated_*.rs", "**/*_verified.cuh"],
}

BASE_FILES = [
    "crates/leansonic-core/src/generated_spec.rs",
    "crates/leansonic-core/src/vram_admission.rs",
    "crates/leansonic-core/src/spec_decode.rs",
    "crates/leansonic-core/src/other_module.rs",
    "kernels/include/leansonic_verified.cuh",
    "kernels/qwen4_sm120.cu",
]


def test_equal_count_critical_swap_surfaces_dropped_header() -> None:
    """Case 1: Dropping leansonic_verified.cuh while adding another file (equal count/rate)."""
    head_cfg = {
        "exclude_globs": ["docs/**", "tests/**"],
        "critical_globs": [
            "crates/leansonic-core/src/generated_*.rs",
            "crates/leansonic-core/src/vram_admission.rs",
            "crates/leansonic-core/src/spec_*.rs",
            "crates/leansonic-core/src/other_module.rs",
        ],
        "generated_globs": ["**/generated_*.rs", "**/*_verified.cuh"],
    }
    base_m = pvs.build_manifest_from_paths(BASE_FILES, BASE_CONFIG)
    head_m = pvs.build_manifest_from_paths(BASE_FILES, head_cfg)
    summary = pvs.build_verification_summary(
        changed_files=[{"status": "M", "path": "ci/lean_coverage.toml"}],
        base_manifest=base_m,
        base_config=BASE_CONFIG,
        head_manifest=head_m,
        head_config=head_cfg,
        commit_sha=SHA_HEAD,
    )
    sd = summary["scope_diff"]
    assert sd["status"] == "WARN", sd
    assert sd["base_critical_count"] == sd["head_critical_count"] == 4
    assert sd["equal_count_critical_swap"] is True
    dropped_paths = [d["path"] for d in sd["dropped_from_critical"]]
    assert "kernels/include/leansonic_verified.cuh" in dropped_paths, dropped_paths
    assert sd["dropped_from_critical"][0]["previous_rule"] == "kernels/include/leansonic_verified.cuh"
    assert sd["deleted_files"] == []
    md = pvs.render_markdown(summary)
    assert "kernels/include/leansonic_verified.cuh" in md
    assert "critical_scope_swap" in md


def test_equivalent_glob_rewrite_emits_zero_warnings() -> None:
    head_cfg = {
        "exclude_globs": ["docs/**", "tests/**"],
        "critical_globs": [
            "crates/leansonic-core/src/generated_*.rs",
            "crates/leansonic-core/src/vram_admission.rs",
            "crates/leansonic-core/src/spec_*.rs",
            "kernels/include/*_verified.cuh",
        ],
        "generated_globs": ["**/generated_*.rs", "**/*_verified.cuh"],
    }
    base_m = pvs.build_manifest_from_paths(BASE_FILES, BASE_CONFIG)
    head_m = pvs.build_manifest_from_paths(BASE_FILES, head_cfg)
    summary = pvs.build_verification_summary(
        changed_files=[{"status": "M", "path": "ci/lean_coverage.toml"}],
        base_manifest=base_m,
        base_config=BASE_CONFIG,
        head_manifest=head_m,
        head_config=head_cfg,
        commit_sha=SHA_HEAD,
    )
    sd = summary["scope_diff"]
    assert sd["status"] == "CLEAN", sd
    assert sd["warnings"] == [], sd


def test_distinguishes_deletion_and_rename_from_config_exclusion() -> None:
    # Delete `spec_decode.rs`, rename `vram_admission.rs` -> `vram_budget.rs` (outside critical)
    head_files = [
        "crates/leansonic-core/src/generated_spec.rs",
        "crates/leansonic-core/src/vram_budget.rs",
        "crates/leansonic-core/src/other_module.rs",
        "kernels/include/leansonic_verified.cuh",
        "kernels/qwen4_sm120.cu",
    ]
    base_m = pvs.build_manifest_from_paths(BASE_FILES, BASE_CONFIG)
    head_m = pvs.build_manifest_from_paths(head_files, BASE_CONFIG)
    summary = pvs.build_verification_summary(
        changed_files=[
            {"status": "D", "path": "crates/leansonic-core/src/spec_decode.rs"},
            {
                "status": "R",
                "old_path": "crates/leansonic-core/src/vram_admission.rs",
                "path": "crates/leansonic-core/src/vram_budget.rs",
            },
        ],
        base_manifest=base_m,
        base_config=BASE_CONFIG,
        head_manifest=head_m,
        head_config=BASE_CONFIG,
        renames={"crates/leansonic-core/src/vram_admission.rs": "crates/leansonic-core/src/vram_budget.rs"},
        commit_sha=SHA_HEAD,
    )
    sd = summary["scope_diff"]
    assert sd["dropped_from_critical"] == []
    assert [d["path"] for d in sd["deleted_files"]] == ["crates/leansonic-core/src/spec_decode.rs"]
    assert sd["deleted_files"][0]["was_critical"] is True
    assert len(sd["renamed_files"]) == 1
    assert sd["renamed_files"][0]["old_path"] == "crates/leansonic-core/src/vram_admission.rs"
    assert sd["renamed_files"][0]["new_path"] == "crates/leansonic-core/src/vram_budget.rs"
    assert any(w["kind"] == "renamed_out_of_critical" for w in sd["warnings"])


def test_generated_header_change_shows_regeneration_commands() -> None:
    base_m = pvs.build_manifest_from_paths(BASE_FILES, BASE_CONFIG)
    summary = pvs.build_verification_summary(
        changed_files=[{"status": "M", "path": "kernels/include/leansonic_verified.cuh"}],
        base_manifest=base_m,
        base_config=BASE_CONFIG,
        head_manifest=base_m,
        head_config=BASE_CONFIG,
        commit_sha=SHA_HEAD,
    )
    f = summary["changed_files"][0]
    assert f["category"] == "generated_header"
    assert f["in_critical_scope"] is True
    assert f["lean_generator_source"] == "spec/LeanSonic/Emit.lean"
    assert f["regeneration_cmd"] == "cd spec && lake exe leansonic-gen .."
    assert "git diff --exit-code kernels/include/leansonic_verified.cuh" in f["drift_check_cmd"]
    md = pvs.render_markdown(summary)
    assert "spec/LeanSonic/Emit.lean" in md
    assert "lake exe leansonic-gen .." in md
    assert "git diff --exit-code kernels/include/leansonic_verified.cuh" in md


def test_handwritten_cuda_strict_receipt_matching() -> None:
    base_m = pvs.build_manifest_from_paths(BASE_FILES, BASE_CONFIG)
    changed = [{"status": "M", "path": "kernels/qwen4_sm120.cu"}]

    # 1) No receipts
    s_none = pvs.build_verification_summary(
        changed_files=changed,
        base_manifest=base_m,
        base_config=BASE_CONFIG,
        head_manifest=base_m,
        head_config=BASE_CONFIG,
        commit_sha=SHA_HEAD,
        target_gpu=GPU_PRO5000,
        receipts=[],
    )
    f = s_none["changed_files"][0]
    assert f["in_critical_scope"] is False
    assert "検査不要ではない" in f["note"]
    assert any("audit_sass.py" in cmd for cmd in f["static_audits"])
    by_mode = {r["mode"]: r for r in s_none["gpu_verification"]}
    assert set(by_mode.keys()) == {"solo", "dflash2"}
    assert by_mode["solo"]["zero_ulp_status"] == pvs.STATUS_NOT_RUN
    assert by_mode["dflash2"]["zero_ulp_status"] == pvs.STATUS_NOT_RUN
    assert by_mode["dflash2"]["abba_status"] == pvs.STATUS_NOT_RUN

    # 2) Wrong SHA, Solo-only, self-test-only, wrong GPU -> DF2 must NEVER be PASS!
    tricky_receipts = [
        {"kind": "zero_ulp", "commit_sha": SHA_OTHER, "gpu": GPU_PRO5000, "spec_mode": "dflash2", "passed": True},
        {"kind": "abba", "commit_sha": SHA_OTHER, "gpu": GPU_PRO5000, "spec_mode": "dflash2", "passed": True},
        {"kind": "zero_ulp", "commit_sha": SHA_HEAD, "gpu": GPU_PRO5000, "spec_mode": "solo", "passed": True},
        {"kind": "zero_ulp", "commit_sha": SHA_HEAD, "gpu": GPU_5070TI, "spec_mode": "dflash2", "passed": True},
        {
            "kind": "zero_ulp",
            "commit_sha": SHA_HEAD,
            "gpu": GPU_PRO5000,
            "spec_mode": "dflash2",
            "source_kind": "self_test",
            "passed": True,
        },
        {
            "kind": "abba",
            "commit_sha": SHA_HEAD,
            "gpu": GPU_PRO5000,
            "spec_mode": "dflash2",
            "source_kind": "self_test",
            "passed": True,
        },
    ]
    s_tricky = pvs.build_verification_summary(
        changed_files=changed,
        base_manifest=base_m,
        base_config=BASE_CONFIG,
        head_manifest=base_m,
        head_config=BASE_CONFIG,
        commit_sha=SHA_HEAD,
        target_gpu=GPU_PRO5000,
        receipts=tricky_receipts,
    )
    bm = {r["mode"]: r for r in s_tricky["gpu_verification"]}
    assert bm["solo"]["zero_ulp_status"] == pvs.STATUS_PASS
    assert bm["solo"]["abba_status"] == pvs.STATUS_NOT_RUN
    assert bm["dflash2"]["zero_ulp_status"] == pvs.STATUS_NOT_RUN, bm["dflash2"]
    assert bm["dflash2"]["abba_status"] == pvs.STATUS_NOT_RUN, bm["dflash2"]

    # 3) Exact SHA + GPU + DF2 for 0-ULP only -> 0-ULP PASS, ABBA still NOT_RUN (separate columns!)
    df2_zero_ulp_only = [
        {"kind": "zero_ulp", "commit_sha": SHA_HEAD, "gpu": GPU_PRO5000, "spec_mode": "dflash2", "passed": True},
    ]
    s_half = pvs.build_verification_summary(
        changed_files=changed,
        base_manifest=base_m,
        base_config=BASE_CONFIG,
        head_manifest=base_m,
        head_config=BASE_CONFIG,
        commit_sha=SHA_HEAD,
        target_gpu=GPU_PRO5000,
        receipts=df2_zero_ulp_only,
    )
    bm_half = {r["mode"]: r for r in s_half["gpu_verification"]}
    assert bm_half["dflash2"]["zero_ulp_status"] == pvs.STATUS_PASS
    assert bm_half["dflash2"]["abba_status"] == pvs.STATUS_NOT_RUN
    assert bm_half["solo"]["zero_ulp_status"] == pvs.STATUS_NOT_RUN

    # 4) Exact SHA + GPU + DF2 for both 0-ULP and ABBA -> both PASS
    df2_both = [
        {"kind": "zero_ulp", "commit_sha": SHA_HEAD, "gpu": GPU_PRO5000, "spec_mode": "dflash2", "passed": True},
        {"kind": "abba", "commit_sha": SHA_HEAD, "gpu": GPU_PRO5000, "spec_mode": "dflash2", "passed": True},
    ]
    s_both = pvs.build_verification_summary(
        changed_files=changed,
        base_manifest=base_m,
        base_config=BASE_CONFIG,
        head_manifest=base_m,
        head_config=BASE_CONFIG,
        commit_sha=SHA_HEAD,
        target_gpu=GPU_PRO5000,
        receipts=df2_both,
    )
    bm_both = {r["mode"]: r for r in s_both["gpu_verification"]}
    assert bm_both["dflash2"]["zero_ulp_status"] == pvs.STATUS_PASS
    assert bm_both["dflash2"]["abba_status"] == pvs.STATUS_PASS


def test_doc_only_pr_marks_gpu_not_applicable() -> None:
    base_m = pvs.build_manifest_from_paths(BASE_FILES, BASE_CONFIG)
    summary = pvs.build_verification_summary(
        changed_files=[
            {"status": "M", "path": "README.md"},
            {"status": "A", "path": "docs/benchmarks/new_note.md"},
        ],
        base_manifest=base_m,
        base_config=BASE_CONFIG,
        head_manifest=base_m,
        head_config=BASE_CONFIG,
        commit_sha=SHA_HEAD,
    )
    assert len(summary["gpu_verification"]) == 1
    row = summary["gpu_verification"][0]
    assert row["zero_ulp_status"] == pvs.STATUS_NA
    assert row["abba_status"] == pvs.STATUS_NA


def test_unmapped_file_marks_undetermined() -> None:
    base_m = pvs.build_manifest_from_paths(BASE_FILES, BASE_CONFIG)
    summary = pvs.build_verification_summary(
        changed_files=[{"status": "A", "path": "kernels/experimental_unmapped_kernel.cu"}],
        base_manifest=base_m,
        base_config=BASE_CONFIG,
        head_manifest=base_m,
        head_config=BASE_CONFIG,
        commit_sha=SHA_HEAD,
    )
    assert summary["changed_files"][0]["verification_known"] is False
    assert any(r["zero_ulp_status"] == pvs.STATUS_UNDETERMINED for r in summary["gpu_verification"])
    assert any(r["abba_status"] == pvs.STATUS_UNDETERMINED for r in summary["gpu_verification"])


def main() -> int:
    tests = [
        test_equal_count_critical_swap_surfaces_dropped_header,
        test_equivalent_glob_rewrite_emits_zero_warnings,
        test_distinguishes_deletion_and_rename_from_config_exclusion,
        test_generated_header_change_shows_regeneration_commands,
        test_handwritten_cuda_strict_receipt_matching,
        test_doc_only_pr_marks_gpu_not_applicable,
        test_unmapped_file_marks_undetermined,
    ]
    for fn in tests:
        fn()
    print(f"[PASS] PR verification summary test suite: {len(tests)}/{len(tests)} CPU-only cases verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
