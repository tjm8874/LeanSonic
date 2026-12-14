#!/usr/bin/env python3
"""Gate 1-3 Informational PR Verification Summary (`ci/pr_verification_summary.py`, Issue #776).

Display-only PR summary that surfaces:
1. Critical-domain scope drift between base and head (reusing `ci/measure_lean_coverage.py`'s
   `compute_scope_drift`), distinguishing surviving files dropped/excluded by config rules from
   deleted or renamed files, with zero warnings on equivalent glob rewrites.
2. Per-file verification mapping:
   - Generated SSOT headers/Rust files (`kernels/include/leansonic_verified.cuh`,
     `crates/leansonic-core/src/generated_*.rs`, etc.) -> Lean generator source
     (`spec/LeanSonic/Emit.lean`), regeneration command (`cd spec && lake exe leansonic-gen ..`),
     and `git diff --exit-code` drift check.
   - Handwritten CUDA/runtime kernels (`kernels/qwen4_sm120.cu`, etc.) -> explicitly separates
     "outside Lean critical domain" from "no verification needed", listing applicable static
     audits (`ci/audit_sass.py`, `ptx_lean_gate`, `sku_portability_contract`), hardware `0-ULP`,
     and `ABBA` performance checks (including speculative decode paths such as `DFlash 2` / `MTP`).
   - Doc-only / CI-only changes -> marks GPU checks `対象外` (not applicable).
   - Unmapped / ambiguous changes -> marks checks `未判定` (undetermined).
3. Strict hardware receipt matching with separate `0-ULP` and `ABBA` columns:
   - Distinguishes `合格`, `不合格`, `未実施`, `未判定`, `対象外`.
   - Marks a hardware path `合格` ONLY when a non-self-test hardware receipt matches the exact
     target commit SHA, target GPU, and speculative mode (`solo` / `dflash2` / `mtp`).
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
from typing import Any

try:
    import tomllib  # type: ignore[import-not-found]
except ModuleNotFoundError:  # pragma: no cover
    tomllib = None  # type: ignore[assignment]

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import measure_lean_coverage as cov  # noqa: E402

STATUS_PASS = "合格"
STATUS_FAIL = "不合格"
STATUS_NOT_RUN = "未実施"
STATUS_UNDETERMINED = "未判定"
STATUS_NA = "対象外"

LEAN_GENERATOR_SOURCE = "spec/LeanSonic/Emit.lean"
LEAN_REGEN_CMD = "cd spec && lake exe leansonic-gen .."

GENERATED_SSOT_FILES: dict[str, str] = {
    "kernels/include/leansonic_verified.cuh": "generated_header",
    "crates/leansonic-core/src/generated_spec.rs": "generated_rust",
    "crates/leansonic-core/src/generated_config_schema.rs": "generated_rust",
    "crates/leansonic-core/src/generated_feature_contracts.rs": "generated_rust",
    "crates/leansonic-core/src/generated_sku_portability.rs": "generated_rust",
    "crates/leansonic-core/src/generated_non_interference.rs": "generated_rust",
    "spec/LeanSonic/Generated/EmitKernel.lean": "generated_lean",
    "docs/CONFIG_REFERENCE.md": "generated_doc",
    "docs/ARCHITECTURE_AND_KERNEL_MAP.md": "generated_doc",
    "docs/benchmarks/receipt.v1.json": "generated_doc",
}

DOC_ROOT_FILES = {
    "README.md",
    "README_ja.md",
    "CHANGELOG.md",
    "CREDITS.md",
    "LICENSE",
    "SECURITY.md",
    "CONTRIBUTING.md",
}

DOC_EXTENSIONS = {".md", ".svg", ".png", ".jpg", ".jpeg", ".txt", ".rst"}

NON_HARDWARE_GPU_VALUES = {
    "",
    "none",
    "cpu",
    "ci",
    "ubuntu-latest",
    "self-test",
    "selftest",
    "mock",
    "synthetic",
}

NON_HARDWARE_SOURCE_KINDS = {
    "self_test",
    "self-test",
    "selftest",
    "ci_self_test",
    "ci-self-test",
    "ci_unit",
    "unit_test",
    "mock",
    "synthetic",
}

SPEC_MODE_ALIASES = {
    "solo": "solo",
    "none": "solo",
    "no_spec": "solo",
    "nospec": "solo",
    "dflash2": "dflash2",
    "df2": "dflash2",
    "dflash-2": "dflash2",
    "dflash_2": "dflash2",
    "mtp": "mtp",
    "dmtp": "mtp",
}

SPEC_MODE_LABELS = {
    "solo": "Solo",
    "dflash2": "DFlash 2 (DF2)",
    "mtp": "MTP",
}

KIND_ALIASES = {
    "zero_ulp": "zero_ulp",
    "0-ulp": "zero_ulp",
    "0_ulp": "zero_ulp",
    "parity": "zero_ulp",
    "abba": "abba",
    "perf": "abba",
    "benchmark": "abba",
}

SOURCE_SUFFIXES = (".go", ".rs", ".cu", ".cuh", ".sql")


def normalize_spec_mode(raw: str | None) -> str | None:
    if not isinstance(raw, str):
        return None
    key = raw.strip().lower().replace(" ", "_")
    return SPEC_MODE_ALIASES.get(key)


def normalize_receipt_kind(raw: str | None) -> str | None:
    if not isinstance(raw, str):
        return None
    key = raw.strip().lower().replace(" ", "_")
    return KIND_ALIASES.get(key)


def parse_coverage_toml_text(text: str) -> dict[str, list[str]]:
    """Extract `exclude_globs`, `critical_globs`, and `generated_globs` from TOML text."""
    data: dict[str, Any] = {}
    if tomllib is not None:
        data = tomllib.loads(text)
    cov_sec = data.get("coverage") if isinstance(data.get("coverage"), dict) else data
    excl = list(cov_sec.get("exclude_globs") or [])
    crit = list(cov_sec.get("critical_globs") or [])
    gen = list(cov_sec.get("generated_globs") or [])
    return {
        "exclude_globs": excl,
        "critical_globs": crit,
        "generated_globs": gen,
    }


def load_coverage_config_file(path: pathlib.Path) -> dict[str, list[str]]:
    return parse_coverage_toml_text(path.read_text(encoding="utf-8"))


def build_manifest_from_paths(
    files: list[str] | list[dict[str, Any]],
    scope_config: dict[str, list[str]],
) -> list[dict[str, Any]]:
    """Build a `measure_lean_coverage`-compatible scope_manifest for source files."""
    excl = list(scope_config.get("exclude_globs") or [])
    crit = list(scope_config.get("critical_globs") or [])
    gen = list(scope_config.get("generated_globs") or [])
    manifest: list[dict[str, Any]] = []
    for item in files:
        if isinstance(item, dict):
            rel = str(item["path"])
            hdr_gen = bool(item.get("generated_by_header", False))
        else:
            rel = str(item)
            hdr_gen = False
        if not rel.lower().endswith(SOURCE_SUFFIXES):
            continue
        manifest.append(cov._classify_candidate_file(rel, hdr_gen, excl, crit, gen))
    manifest.sort(key=lambda e: e["path"])
    return manifest


def _git_output(repo: pathlib.Path, args: list[str]) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo), *args],
        text=True,
        stderr=subprocess.PIPE,
    )


def _git_show_optional(repo: pathlib.Path, ref: str, rel_path: str) -> str | None:
    try:
        return _git_output(repo, ["show", f"{ref}:{rel_path}"])
    except subprocess.CalledProcessError:
        return None


def _git_manifest_at_ref(
    repo: pathlib.Path,
    ref: str,
    scope_config: dict[str, list[str]],
) -> list[dict[str, Any]]:
    raw = _git_output(repo, ["ls-tree", "-r", "--name-only", ref])
    entries: list[dict[str, Any]] = []
    excl = list(scope_config.get("exclude_globs") or [])
    crit = list(scope_config.get("critical_globs") or [])
    gen = list(scope_config.get("generated_globs") or [])
    for line in raw.splitlines():
        rel = line.strip()
        if not rel or not rel.lower().endswith(SOURCE_SUFFIXES):
            continue
        pre = cov._classify_candidate_file(rel, False, excl, crit, gen)
        if not pre["scanned"]:
            entries.append(pre)
            continue
        text = _git_show_optional(repo, ref, rel) or ""
        hdr_gen = (not rel.lower().endswith(".sql")) and cov._is_generated_header(text)
        entries.append(cov._classify_candidate_file(rel, hdr_gen, excl, crit, gen))
    entries.sort(key=lambda e: e["path"])
    return entries


def _git_changed_files(
    repo: pathlib.Path,
    base_ref: str,
    head_ref: str,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    raw = _git_output(repo, ["diff", "--name-status", "-M", f"{base_ref}...{head_ref}"])
    changed: list[dict[str, Any]] = []
    renames: dict[str, str] = {}
    for line in raw.splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        status = parts[0]
        if status.startswith("R") and len(parts) >= 3:
            old_p, new_p = parts[1], parts[2]
            renames[old_p] = new_p
            changed.append({"status": "R", "old_path": old_p, "path": new_p})
        elif status.startswith("D") and len(parts) >= 2:
            changed.append({"status": "D", "path": parts[1]})
        elif len(parts) >= 2:
            changed.append({"status": status[0], "path": parts[1]})
    return changed, renames


def analyze_scope_diff(
    base_manifest: list[dict[str, Any]],
    base_config: dict[str, list[str]],
    head_manifest: list[dict[str, Any]],
    head_config: dict[str, list[str]],
    renames: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Compare base vs head coverage scope and separate config drift from deletions/renames."""
    renames = dict(renames or {})
    drift = cov.compute_scope_drift(
        head_manifest,
        head_config,
        {"scope_config": base_config, "scope_manifest": base_manifest},
    )

    base_by_path = {e["path"]: e for e in base_manifest}
    head_by_path = {e["path"]: e for e in head_manifest}

    deleted_files: list[dict[str, Any]] = []
    renamed_files: list[dict[str, Any]] = []
    for old_path in drift.get("removed_files", []):
        old_e = base_by_path.get(old_path, {})
        if old_path in renames:
            new_path = renames[old_path]
            new_e = head_by_path.get(new_path, {})
            renamed_files.append({
                "old_path": old_path,
                "new_path": new_path,
                "was_critical": bool(old_e.get("critical", False)),
                "is_critical": bool(new_e.get("critical", False)),
                "previous_rule": old_e.get("critical_rule"),
                "current_rule": new_e.get("critical_rule"),
            })
        else:
            deleted_files.append({
                "path": old_path,
                "was_critical": bool(old_e.get("critical", False)),
                "previous_rule": old_e.get("critical_rule"),
            })

    # Re-attach any surviving renamed critical file that lost critical coverage after rename
    rename_scope_warnings: list[dict[str, Any]] = []
    for r in renamed_files:
        if r["was_critical"] and not r["is_critical"]:
            rename_scope_warnings.append({
                "kind": "renamed_out_of_critical",
                "path": r["new_path"],
                "old_path": r["old_path"],
                "previous_rule": r["previous_rule"],
                "detail": (
                    f"`{r['old_path']}` -> `{r['new_path']}` renamed out of critical scope "
                    f"(previously matched `{r['previous_rule']}`)"
                ),
            })

    base_critical_paths = sorted(e["path"] for e in base_manifest if e.get("critical"))
    head_critical_paths = sorted(e["path"] for e in head_manifest if e.get("critical"))

    warnings = list(drift.get("warnings", [])) + rename_scope_warnings
    status = "WARN" if warnings else drift.get("status", "CLEAN")

    return {
        "status": status,
        "base_critical_count": len(base_critical_paths),
        "head_critical_count": len(head_critical_paths),
        "base_critical_paths": base_critical_paths,
        "head_critical_paths": head_critical_paths,
        "dropped_from_critical": drift.get("dropped_from_critical", []),
        "added_to_critical": drift.get("added_to_critical", []),
        "excluded_by_config": drift.get("excluded_by_config", []),
        "reclassified_to_generated": drift.get("reclassified_to_generated", []),
        "equal_count_critical_swap": bool(drift.get("equal_count_critical_swap", False)),
        "deleted_files": deleted_files,
        "renamed_files": renamed_files,
        "warnings": warnings,
    }


def classify_changed_file(
    path: str,
    head_entry: dict[str, Any] | None,
    base_entry: dict[str, Any] | None = None,
    change_status: str = "M",
) -> dict[str, Any]:
    """Classify a single changed file and map it to LeanSonic's verification requirements."""
    p = path.strip()
    p_low = p.lower()
    in_critical = bool((head_entry or {}).get("critical", False))
    critical_rule = (head_entry or {}).get("critical_rule")
    if head_entry is None and base_entry is not None:
        critical_rule = base_entry.get("critical_rule")

    # 1. Known Lean-generated SSOT artifacts
    if p in GENERATED_SSOT_FILES:
        kind = GENERATED_SSOT_FILES[p]
        static_cmds = [
            f"`{LEAN_REGEN_CMD}`",
            f"`git diff --exit-code {p}`",
        ]
        needs_gpu = kind == "generated_header"
        spec_modes: list[str] = ["solo", "dflash2", "mtp"] if needs_gpu else []
        if kind == "generated_header":
            static_cmds.append("`python3 ci/audit_sass.py`")
            static_cmds.append("`ptx_lean_gate` (`nvcc -arch=sm_120a/sm_121a` + `tools/audit_ldgsts_ur.py`)")
            static_cmds.append("`sku_portability_contract` (`cargo test --workspace`)")
        elif kind == "generated_rust":
            static_cmds.append("`cargo test --workspace`")
        elif kind == "generated_lean":
            static_cmds.append("`cd spec && lake build`")
        return {
            "path": p,
            "change_status": change_status,
            "category": kind,
            "in_critical_scope": in_critical,
            "critical_rule": critical_rule,
            "lean_generator_source": LEAN_GENERATOR_SOURCE,
            "regeneration_cmd": LEAN_REGEN_CMD,
            "drift_check_cmd": f"git diff --exit-code {p}",
            "static_audits": static_cmds,
            "requires_gpu_zero_ulp": needs_gpu,
            "requires_gpu_abba": needs_gpu,
            "spec_modes": spec_modes,
            "verification_known": True,
            "note": (
                "Lean 生成ヘッダ（重点対象）。`Emit.lean` からの再生成差分検査と実機 0-ULP/ABBA 確認対象。"
                if kind == "generated_header"
                else "Lean 生成 SSOT 成果物。再生成差分検査対象。"
            ),
        }

    # 2. Pure documentation / visual assets (must never demand GPU checks)
    is_doc = (
        p in DOC_ROOT_FILES
        or p.startswith("docs/")
        or (pathlib.PurePosixPath(p).suffix.lower() in DOC_EXTENSIONS and not p.startswith("spec/"))
    )
    if is_doc:
        return {
            "path": p,
            "change_status": change_status,
            "category": "doc_only",
            "in_critical_scope": False,
            "critical_rule": None,
            "lean_generator_source": None,
            "regeneration_cmd": None,
            "drift_check_cmd": None,
            "static_audits": ["`python3 tools/check_hygiene.py --all`"],
            "requires_gpu_zero_ulp": False,
            "requires_gpu_abba": False,
            "spec_modes": [],
            "verification_known": True,
            "note": "ドキュメント変更（GPU 検査対象外）。",
        }

    # 3. Lean 4 formal proofs / locks
    if p.startswith("spec/"):
        return {
            "path": p,
            "change_status": change_status,
            "category": "lean_spec",
            "in_critical_scope": False,
            "critical_rule": None,
            "lean_generator_source": None,
            "regeneration_cmd": LEAN_REGEN_CMD if p.endswith("Emit.lean") else None,
            "drift_check_cmd": None,
            "static_audits": [
                "`cd spec && lake build`",
                "`python3 ci/check_lean_axioms.py`",
                "`python3 ci/check_lean_spec_faithfulness.py spec --env-check --spec-mutation --locks spec/theorem_locks.json`",
            ],
            "requires_gpu_zero_ulp": False,
            "requires_gpu_abba": False,
            "spec_modes": [],
            "verification_known": True,
            "note": "Lean 4 仕様・証明変更（Gate 1 対象、GPU 検査対象外）。",
        }

    # 4. CI / Tools / Workflows / Config
    if p.startswith(("ci/", "tools/", ".github/")) or p in ("CODEOWNERS", "Cargo.toml", "Cargo.lock", "rust-toolchain.toml"):
        static_audits = ["`./tools/check_all_gates.sh`"]
        if p == "ci/lean_coverage.toml":
            static_audits.append("`python3 ci/measure_lean_coverage.py . --config ci/lean_coverage.toml --baseline ci/lean_coverage_baseline.json --ratchet`")
        return {
            "path": p,
            "change_status": change_status,
            "category": "ci_or_tooling",
            "in_critical_scope": False,
            "critical_rule": None,
            "lean_generator_source": None,
            "regeneration_cmd": None,
            "drift_check_cmd": None,
            "static_audits": static_audits,
            "requires_gpu_zero_ulp": False,
            "requires_gpu_abba": False,
            "spec_modes": [],
            "verification_known": True,
            "note": "CI / 検証ゲート設定変更（GPU 検査対象外）。",
        }

    # 5. Handwritten CUDA kernels & headers (`kernels/**`)
    if p.startswith("kernels/") and p_low.endswith((".cu", ".cuh")):
        if p.startswith("kernels/tests/"):
            return {
                "path": p,
                "change_status": change_status,
                "category": "cuda_test",
                "in_critical_scope": in_critical,
                "critical_rule": critical_rule,
                "lean_generator_source": None,
                "regeneration_cmd": None,
                "drift_check_cmd": None,
                "static_audits": ["`python3 ci/audit_sass.py`"],
                "requires_gpu_zero_ulp": False,
                "requires_gpu_abba": False,
                "spec_modes": [],
                "verification_known": True,
                "note": "CUDA テストコード。",
            }

        spec_modes, known_cuda = _infer_cuda_spec_modes(p_low)
        static_audits = [
            "`python3 ci/audit_sass.py`",
            "`ptx_lean_gate` (`nvcc -O3 -arch=sm_120a/sm_121a -cubin` + `ci/audit_sass.py --cubin` + `tools/audit_ldgsts_ur.py --cubin`)",
            "`sku_portability_contract` (`cargo test --workspace`)",
        ]
        scope_note = (
            "Lean 重点計測対象外だが検査不要ではない（手書き CUDA カーネル）。静的 SASS/PTX 監査・対象 GPU 実測 0-ULP・性能変更時 ABBA が必要。"
            if not in_critical
            else "Lean 重点計測対象 CUDA ファイル。静的 SASS/PTX 監査・対象 GPU 実測 0-ULP・性能変更時 ABBA が必要。"
        )
        return {
            "path": p,
            "change_status": change_status,
            "category": "handwritten_cuda",
            "in_critical_scope": in_critical,
            "critical_rule": critical_rule,
            "lean_generator_source": None,
            "regeneration_cmd": None,
            "drift_check_cmd": None,
            "static_audits": static_audits,
            "requires_gpu_zero_ulp": True,
            "requires_gpu_abba": True,
            "spec_modes": spec_modes,
            "verification_known": known_cuda,
            "note": scope_note,
        }

    # 6. Rust sources under `crates/`
    if p.startswith("crates/") and p_low.endswith(".rs"):
        is_cuda_crate = p.startswith("crates/leansonic-cuda/")
        is_test_file = "/tests/" in p_low or p_low.endswith("_test.rs")
        if is_test_file:
            return {
                "path": p,
                "change_status": change_status,
                "category": "rust_test",
                "in_critical_scope": in_critical,
                "critical_rule": critical_rule,
                "lean_generator_source": None,
                "regeneration_cmd": None,
                "drift_check_cmd": None,
                "static_audits": ["`cargo test --workspace`"],
                "requires_gpu_zero_ulp": False,
                "requires_gpu_abba": False,
                "spec_modes": [],
                "verification_known": True,
                "note": "Rust テストコード（CPU Gate 3 対象）。",
            }
        if is_cuda_crate:
            spec_modes, known = _infer_rust_cuda_spec_modes(p_low)
            return {
                "path": p,
                "change_status": change_status,
                "category": "cuda_runtime_rust",
                "in_critical_scope": in_critical,
                "critical_rule": critical_rule,
                "lean_generator_source": None,
                "regeneration_cmd": None,
                "drift_check_cmd": None,
                "static_audits": [
                    "`cargo clippy --workspace --all-targets -- -D warnings`",
                    "`cargo test --workspace`",
                ],
                "requires_gpu_zero_ulp": True,
                "requires_gpu_abba": True,
                "spec_modes": spec_modes,
                "verification_known": known,
                "note": "CUDA ランタイム呼び出し側（重点対象外でも実機 0-ULP / ABBA 確認対象）。",
            }
        if in_critical:
            return {
                "path": p,
                "change_status": change_status,
                "category": "critical_rust",
                "in_critical_scope": True,
                "critical_rule": critical_rule,
                "lean_generator_source": None,
                "regeneration_cmd": None,
                "drift_check_cmd": None,
                "static_audits": [
                    "`python3 ci/measure_lean_coverage.py . --config ci/lean_coverage.toml --baseline ci/lean_coverage_baseline.json --ratchet`",
                    "`cargo clippy --workspace --all-targets -- -D warnings`",
                    "`cargo test --workspace`",
                ],
                "requires_gpu_zero_ulp": False,
                "requires_gpu_abba": False,
                "spec_modes": [],
                "verification_known": True,
                "note": "Lean 重点計測対象 Rust モジュール（Gate 2 ラチェット＋CPU Gate 3 対象）。",
            }
        return {
            "path": p,
            "change_status": change_status,
            "category": "runtime_rust",
            "in_critical_scope": False,
            "critical_rule": None,
            "lean_generator_source": None,
            "regeneration_cmd": None,
            "drift_check_cmd": None,
            "static_audits": [
                "`cargo clippy --workspace --all-targets -- -D warnings`",
                "`cargo test --workspace`",
            ],
            "requires_gpu_zero_ulp": False,
            "requires_gpu_abba": False,
            "spec_modes": [],
            "verification_known": True,
            "note": "Rust ランタイム変更（通常 CI Clippy + Workspace テスト対象）。",
        }

    # 7. Unmapped file -> fail-closed `未判定`
    return {
        "path": p,
        "change_status": change_status,
        "category": "unknown",
        "in_critical_scope": in_critical,
        "critical_rule": critical_rule,
        "lean_generator_source": None,
        "regeneration_cmd": None,
        "drift_check_cmd": None,
        "static_audits": [],
        "requires_gpu_zero_ulp": False,
        "requires_gpu_abba": False,
        "spec_modes": [],
        "verification_known": False,
        "note": "検査対応を静的に確定できないため「未判定」。",
    }


def _infer_cuda_spec_modes(path_lower: str) -> tuple[list[str], bool]:
    """Infer required GPU verification modes (Solo / DFlash 2 / MTP) for a CUDA file."""
    base = pathlib.PurePosixPath(path_lower).name
    if "dflash2" in path_lower:
        return ["solo", "dflash2"], True
    if "mtp" in path_lower:
        return ["solo", "mtp"], True
    if base in ("qwen4_sm120.cu", "inkling2_sm120.cu", "inkling2_flist_sm120.cu"):
        return ["solo", "dflash2"], True
    if path_lower.startswith(("kernels/include/qwen4/", "kernels/include/ink2/")):
        return ["solo", "dflash2"], True
    if base in ("qwen38_sm120.cu", "qwen38_qsa_sm120.cu", "qwen38_gdn_wy_sm120.cu"):
        return ["solo", "mtp"], True
    if base in (
        "flist_quant_sm120.cu",
        "moe_dual_regime.cu",
        "attn_blocklist_tc.cu",
        "loop_residual_blend.cu",
        "certified_head_sm120.cuh",
        "sm120_ptx.cuh",
    ):
        return ["solo", "dflash2", "mtp"], True
    if base in (
        "qwen38_engram_sm120.cu",
        "qwen38_prefill_sm120.cu",
        "qwen38_loop_sm120.cu",
        "inkling2_memt_sm120.cu",
    ):
        return ["solo"], True
    # Unknown CUDA file: keep conservative speculative uncertainty (`未判定`)
    return [], False


def _infer_rust_cuda_spec_modes(path_lower: str) -> tuple[list[str], bool]:
    if any(tok in path_lower for tok in ("dflash", "spec", "verify", "qwen4", "inkling2")):
        return ["solo", "dflash2"], True
    if any(tok in path_lower for tok in ("mtp", "qwen38")):
        return ["solo", "mtp"], True
    if any(tok in path_lower for tok in ("kv", "engine", "graph", "decode", "launcher", "lib.rs")):
        return ["solo", "dflash2", "mtp"], True
    return ["solo"], True


def _sha_matches(receipt_sha: str, target_sha: str) -> bool:
    r = receipt_sha.strip().lower()
    t = target_sha.strip().lower()
    if not r or not t:
        return False
    if r == t:
        return True
    # Allow unambiguous >=7-char prefix match only when one is full/longer prefix of the other
    if len(r) >= 7 and len(t) >= 7 and (r.startswith(t) or t.startswith(r)):
        return True
    return False


def _gpu_is_hardware(gpu: str | None) -> bool:
    if not isinstance(gpu, str):
        return False
    g = gpu.strip().lower()
    if g in NON_HARDWARE_GPU_VALUES:
        return False
    if any(tok in g for tok in ("self-test", "selftest", "mock", "synthetic", "cpu-only")):
        return False
    return True


def _gpu_matches(receipt_gpu: str, target_gpu: str | None) -> bool:
    if not _gpu_is_hardware(receipt_gpu):
        return False
    if not target_gpu:
        return True
    r = receipt_gpu.strip().lower()
    t = target_gpu.strip().lower()
    return r == t or t in r or r in t


def _receipt_is_self_test(rec: dict[str, Any]) -> bool:
    src = str(rec.get("source_kind", "hardware")).strip().lower()
    if src in NON_HARDWARE_SOURCE_KINDS:
        return True
    if rec.get("is_self_test") is True:
        return True
    gpu = str(rec.get("gpu", "")).strip().lower()
    if gpu in NON_HARDWARE_GPU_VALUES or "self-test" in gpu or "selftest" in gpu:
        return True
    return False


def evaluate_hardware_check(
    kind: str,
    required_mode: str,
    receipts: list[dict[str, Any]],
    target_sha: str | None,
    target_gpu: str | None,
) -> dict[str, Any]:
    """Strictly match a hardware receipt for one `(kind, spec_mode)` cell."""
    if not target_sha:
        return {
            "status": STATUS_UNDETERMINED,
            "reason": "対象コミット SHA 未指定のため照合不能",
            "matched_receipt": None,
        }

    same_kind = [r for r in receipts if normalize_receipt_kind(r.get("kind")) == kind]
    if not same_kind:
        if any(_receipt_is_self_test(r) for r in receipts):
            return {
                "status": STATUS_NOT_RUN,
                "reason": "計測器の自己試験ログのみ（対象実機記録なし）",
                "matched_receipt": None,
            }
        return {
            "status": STATUS_NOT_RUN,
            "reason": "対象実機記録なし",
            "matched_receipt": None,
        }

    rejection_reasons: list[str] = []
    has_missing_metadata = False

    for rec in same_kind:
        if _receipt_is_self_test(rec):
            rejection_reasons.append("計測器の自己試験ログのみ")
            continue

        rec_sha = rec.get("commit_sha")
        rec_gpu = rec.get("gpu")
        rec_mode = normalize_spec_mode(rec.get("spec_mode"))
        if not isinstance(rec_sha, str) or not rec_sha.strip() or not isinstance(rec_gpu, str) or not rec_gpu.strip() or rec_mode is None:
            has_missing_metadata = True
            rejection_reasons.append("記録の必須メタデータ(SHA/GPU/投機条件)不足")
            continue

        if not _sha_matches(rec_sha, target_sha):
            rejection_reasons.append(f"別SHA({rec_sha[:12]})の記録のみ")
            continue

        if not _gpu_matches(rec_gpu, target_gpu):
            rejection_reasons.append(f"別GPU({rec_gpu})の記録のみ")
            continue

        if rec_mode != required_mode:
            rejection_reasons.append(
                f"{SPEC_MODE_LABELS.get(rec_mode, rec_mode)}記録のみで{SPEC_MODE_LABELS.get(required_mode, required_mode)}未確認"
            )
            continue

        passed = rec.get("passed")
        if passed is True:
            return {
                "status": STATUS_PASS,
                "reason": f"実機記録一致 ({rec_gpu}, {rec_sha[:12]}, {SPEC_MODE_LABELS.get(rec_mode, rec_mode)})",
                "matched_receipt": {
                    "commit_sha": rec_sha,
                    "gpu": rec_gpu,
                    "spec_mode": rec_mode,
                    "kind": kind,
                },
            }
        if passed is False:
            return {
                "status": STATUS_FAIL,
                "reason": f"実機記録が失敗 ({rec_gpu}, {rec_sha[:12]}, {SPEC_MODE_LABELS.get(rec_mode, rec_mode)})",
                "matched_receipt": {
                    "commit_sha": rec_sha,
                    "gpu": rec_gpu,
                    "spec_mode": rec_mode,
                    "kind": kind,
                },
            }
        has_missing_metadata = True
        rejection_reasons.append("記録の passed 判定が欠落")

    dedup_reasons = list(dict.fromkeys(rejection_reasons))
    if has_missing_metadata and all("メタデータ" in r or "passed" in r for r in dedup_reasons):
        return {
            "status": STATUS_UNDETERMINED,
            "reason": " / ".join(dedup_reasons),
            "matched_receipt": None,
        }
    return {
        "status": STATUS_NOT_RUN,
        "reason": " / ".join(dedup_reasons) if dedup_reasons else "対象実機記録なし",
        "matched_receipt": None,
    }


def build_verification_summary(
    *,
    changed_files: list[dict[str, Any]],
    base_manifest: list[dict[str, Any]],
    base_config: dict[str, list[str]],
    head_manifest: list[dict[str, Any]],
    head_config: dict[str, list[str]],
    renames: dict[str, str] | None = None,
    commit_sha: str | None = None,
    target_gpu: str | None = None,
    receipts: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build complete structured PR verification summary."""
    receipts = list(receipts or [])
    scope_diff = analyze_scope_diff(
        base_manifest=base_manifest,
        base_config=base_config,
        head_manifest=head_manifest,
        head_config=head_config,
        renames=renames,
    )

    base_by_path = {e["path"]: e for e in base_manifest}
    head_by_path = {e["path"]: e for e in head_manifest}

    file_assessments: list[dict[str, Any]] = []
    for cf in changed_files:
        path = cf["path"]
        st = cf.get("status", "M")
        old_path = cf.get("old_path")
        head_entry = head_by_path.get(path)
        base_entry = base_by_path.get(old_path or path)
        file_assessments.append(classify_changed_file(path, head_entry, base_entry, change_status=st))

    # Determine aggregate GPU verification rows (separate `0-ULP` and `ABBA` columns)
    has_unknown_file = any(not a["verification_known"] for a in file_assessments)
    required_modes_ordered: list[str] = []
    any_gpu_required = False
    for a in file_assessments:
        if a["requires_gpu_zero_ulp"] or a["requires_gpu_abba"]:
            any_gpu_required = True
            for m in a["spec_modes"]:
                if m not in required_modes_ordered:
                    required_modes_ordered.append(m)

    gpu_rows: list[dict[str, Any]] = []
    if any_gpu_required:
        if required_modes_ordered:
            for mode in required_modes_ordered:
                z = evaluate_hardware_check("zero_ulp", mode, receipts, commit_sha, target_gpu)
                ab = evaluate_hardware_check("abba", mode, receipts, commit_sha, target_gpu)
                gpu_rows.append({
                    "mode": mode,
                    "mode_label": SPEC_MODE_LABELS.get(mode, mode),
                    "zero_ulp_status": z["status"],
                    "zero_ulp_reason": z["reason"],
                    "abba_status": ab["status"],
                    "abba_reason": ab["reason"],
                })
        if has_unknown_file:
            gpu_rows.append({
                "mode": "undetermined",
                "mode_label": "未分類経路",
                "zero_ulp_status": STATUS_UNDETERMINED,
                "zero_ulp_reason": "変更ファイルと検査経路の対応を静的に確定不能",
                "abba_status": STATUS_UNDETERMINED,
                "abba_reason": "変更ファイルと検査経路の対応を静的に確定不能",
            })
    elif has_unknown_file:
        gpu_rows.append({
            "mode": "undetermined",
            "mode_label": "未分類経路",
            "zero_ulp_status": STATUS_UNDETERMINED,
            "zero_ulp_reason": "変更ファイルと GPU 検査の要否を静的に確定不能",
            "abba_status": STATUS_UNDETERMINED,
            "abba_reason": "変更ファイルと性能検査の要否を静的に確定不能",
        })
    else:
        gpu_rows.append({
            "mode": "none",
            "mode_label": "全経路",
            "zero_ulp_status": STATUS_NA,
            "zero_ulp_reason": "GPU カーネル / 生成ヘッダ非変更（通常 CI のみ）",
            "abba_status": STATUS_NA,
            "abba_reason": "GPU カーネル / 生成ヘッダ非変更（通常 CI のみ）",
        })

    return {
        "schema_version": "1.0",
        "display_only": True,
        "commit_sha": commit_sha,
        "target_gpu": target_gpu,
        "scope_diff": scope_diff,
        "changed_files": file_assessments,
        "gpu_verification": gpu_rows,
    }


def render_markdown(summary: dict[str, Any]) -> str:
    """Render concise Markdown summary suitable for GitHub Step Summary / PR comments."""
    lines: list[str] = []
    lines.append("## LeanSonic PR Verification Summary (Display-Only)")
    lines.append("")
    sha_txt = f"`{summary['commit_sha'][:12]}`" if summary.get("commit_sha") else "`(unspecified)`"
    gpu_txt = f"`{summary['target_gpu']}`" if summary.get("target_gpu") else "`(any Blackwell GPU)`"
    lines.append(f"- **Target SHA**: {sha_txt} | **Target GPU**: {gpu_txt} | **Mode**: 情報表示のみ（通常 CI に GPU 必須条件を追加しない）")
    lines.append("")

    # 1. Scope Diff
    sd = summary["scope_diff"]
    lines.append("### 1. Lean 重点計測範囲（Critical Domain）の差分")
    lines.append(
        f"- **判定**: `{sd['status']}` "
        f"(重点対象ファイル数: `{sd['base_critical_count']} -> {sd['head_critical_count']}`)"
    )
    if sd["warnings"]:
        for w in sd["warnings"]:
            lines.append(f"- **[WARN]** `{w.get('kind')}`: {w.get('detail')}")
    else:
        lines.append("- 残存ファイルの重点対象外し・除外追加・生成物再分類は検出されませんでした。")

    if sd["deleted_files"]:
        del_str = ", ".join(
            f"`{d['path']}`" + (" (旧重点対象)" if d["was_critical"] else "")
            for d in sd["deleted_files"]
        )
        lines.append(f"- **削除ファイル（設定除外とは区別）**: {del_str}")
    if sd["renamed_files"]:
        ren_str = ", ".join(
            f"`{r['old_path']}` -> `{r['new_path']}`"
            + (" (重点対象維持)" if r["is_critical"] else " (重点対象外)")
            for r in sd["renamed_files"]
        )
        lines.append(f"- **改名ファイル（設定除外とは区別）**: {ren_str}")
    lines.append("")

    # 2. Changed Files & Required Audits
    lines.append("### 2. 変更ファイルと該当する再生成・静的監査")
    if not summary["changed_files"]:
        lines.append("- 変更ファイルなし。")
    else:
        lines.append("| ファイル | 区分 | Lean 重点対象 | 再生成元 / 該当監査コマンド | 備考 |")
        lines.append("|---|---|---|---|---|")
        for f in summary["changed_files"]:
            crit_lbl = (
                f"重点対象 (`{f['critical_rule']}`)"
                if f["in_critical_scope"]
                else ("重点対象外（※検査不要ではない）" if f["requires_gpu_zero_ulp"] else "対象外")
            )
            cmds: list[str] = []
            if f["lean_generator_source"]:
                cmds.append(f"生成元: `{f['lean_generator_source']}`")
            cmds.extend(f["static_audits"])
            cmd_str = "<br>".join(cmds) if cmds else STATUS_UNDETERMINED
            lines.append(
                f"| `{f['path']}` | `{f['category']}` | {crit_lbl} | {cmd_str} | {f['note']} |"
            )
    lines.append("")

    # 3. Hardware 0-ULP & ABBA Matrix (separate columns!)
    lines.append("### 3. 対象 GPU 実測状況（通常 CI と区別・`0-ULP` と `ABBA` は別欄）")
    lines.append("| 実行経路 | 実機 `0-ULP` パリティ | `0-ULP` 根拠 | 実機 `ABBA` 性能測定 | `ABBA` 根拠 |")
    lines.append("|---|---|---|---|---|")
    for row in summary["gpu_verification"]:
        lines.append(
            f"| {row['mode_label']} | **{row['zero_ulp_status']}** | {row['zero_ulp_reason']} "
            f"| **{row['abba_status']}** | {row['abba_reason']} |"
        )
    lines.append("")
    return "\n".join(lines)


def _load_receipts(paths: list[str]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for raw_p in paths:
        p = pathlib.Path(raw_p)
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, list):
            out.extend(x for x in data if isinstance(x, dict))
        elif isinstance(data, dict):
            if isinstance(data.get("receipts"), list):
                out.extend(x for x in data["receipts"] if isinstance(x, dict))
            else:
                out.append(data)
    return out


def run_self_test() -> int:
    base_cfg = {
        "exclude_globs": ["docs/**"],
        "critical_globs": [
            "crates/leansonic-core/src/vram_admission.rs",
            "kernels/include/leansonic_verified.cuh",
        ],
        "generated_globs": ["**/*_verified.cuh"],
    }
    base_files = [
        "crates/leansonic-core/src/vram_admission.rs",
        "kernels/include/leansonic_verified.cuh",
        "kernels/qwen4_sm120.cu",
    ]
    equiv_cfg = {
        "exclude_globs": ["docs/**"],
        "critical_globs": [
            "crates/leansonic-core/src/vram_admission.rs",
            "kernels/include/*_verified.cuh",
        ],
        "generated_globs": ["**/*_verified.cuh"],
    }
    base_m = build_manifest_from_paths(base_files, base_cfg)
    equiv_m = build_manifest_from_paths(base_files, equiv_cfg)
    s = build_verification_summary(
        changed_files=[{"status": "M", "path": "docs/README.md"}],
        base_manifest=base_m,
        base_config=base_cfg,
        head_manifest=equiv_m,
        head_config=equiv_cfg,
        commit_sha="1111111111111111111111111111111111111111",
    )
    assert s["scope_diff"]["status"] == "CLEAN", s["scope_diff"]
    assert s["gpu_verification"][0]["zero_ulp_status"] == STATUS_NA
    assert s["gpu_verification"][0]["abba_status"] == STATUS_NA
    print("[PASS] PR verification summary self-test verified.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="LeanSonic Gate 1-3 Display-Only PR Verification Summary")
    parser.add_argument("--repo", default=".", help="Repository root")
    parser.add_argument("--config-rel", default="ci/lean_coverage.toml", help="Relative path to coverage config")
    parser.add_argument("--base-ref", help="Git base ref/SHA")
    parser.add_argument("--head-ref", default="HEAD", help="Git head ref/SHA")
    parser.add_argument("--commit-sha", help="Target commit SHA for hardware receipt matching")
    parser.add_argument("--target-gpu", help="Optional target GPU filter for receipt matching")
    parser.add_argument("--receipt", action="append", default=[], help="Optional JSON receipt file(s)")
    parser.add_argument("--markdown-out", help="Optional output path for Markdown summary")
    parser.add_argument("--json-out", help="Optional output path for JSON summary")
    parser.add_argument("--github-step-summary", action="store_true", help="Append Markdown to $GITHUB_STEP_SUMMARY")
    parser.add_argument("--self-test", action="store_true", help="Run built-in self-test")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()

    repo = pathlib.Path(args.repo).resolve()
    head_ref = args.head_ref
    base_ref = args.base_ref

    head_sha = args.commit_sha
    if not head_sha:
        try:
            head_sha = _git_output(repo, ["rev-parse", head_ref]).strip()
        except subprocess.CalledProcessError:
            head_sha = None

    head_cfg_text = _git_show_optional(repo, head_ref, args.config_rel)
    if head_cfg_text is None:
        cfg_file = repo / args.config_rel
        head_cfg_text = cfg_file.read_text(encoding="utf-8") if cfg_file.is_file() else ""
    head_config = parse_coverage_toml_text(head_cfg_text)

    if base_ref:
        base_cfg_text = _git_show_optional(repo, base_ref, args.config_rel) or head_cfg_text
        base_config = parse_coverage_toml_text(base_cfg_text)
        base_manifest = _git_manifest_at_ref(repo, base_ref, base_config)
        head_manifest = _git_manifest_at_ref(repo, head_ref, head_config)
        changed_files, renames = _git_changed_files(repo, base_ref, head_ref)
    else:
        base_config = head_config
        head_manifest = _git_manifest_at_ref(repo, head_ref, head_config)
        base_manifest = head_manifest
        changed_files, renames = [], {}

    receipts = _load_receipts(args.receipt)
    summary = build_verification_summary(
        changed_files=changed_files,
        base_manifest=base_manifest,
        base_config=base_config,
        head_manifest=head_manifest,
        head_config=head_config,
        renames=renames,
        commit_sha=head_sha,
        target_gpu=args.target_gpu,
        receipts=receipts,
    )
    md = render_markdown(summary)

    if args.json_out:
        pathlib.Path(args.json_out).write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.markdown_out:
        pathlib.Path(args.markdown_out).write_text(md, encoding="utf-8")
    if args.github_step_summary:
        step_path = os.environ.get("GITHUB_STEP_SUMMARY")
        if step_path:
            with open(step_path, "a", encoding="utf-8") as fh:
                fh.write("\n" + md + "\n")

    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
