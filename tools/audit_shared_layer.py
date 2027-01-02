#!/usr/bin/env python3
"""Issue `#1527` / `#1554` / `#1555` Gate 2 Ratchet — Cross-Model Shared Source Layer Audit.

Enforces zero regression on LeanSonic's cross-model shared CUDA + Rust layer:
  1. Shared CUDA LOC ratio >= 35.0% (`kernels/include/common/*.cuh`, shared headers, `kernels/blocks/**`,
     ratcheted in Wave 2B `#1555`).
  2. Zero cross-model duplicate `ptx_sincos_rope` definitions outside `kernels/include/common/rope_dekker.cuh`.
  3. Zero cross-model duplicate `float_to_ord_u32` / `pack_lex_key` definitions outside
     `kernels/include/common/argmax_rank_key.cuh`.
  4. Zero duplicate GDN WY (`gdn_wy_*` / `q4_wy_store_a_tri` / `q*_gdn_wy_{prep,scan}_chunk64`),
     QSA indexer/MMA (`qsa_{pack,mma}_*` / `q*_qsa_index_score`), or Routed MoE
     (`moe_warp_max_f32` / `moe_swiglu_vec4` / `q4_pf_moe_router_top8`) definitions outside `kernels/blocks/**`.
  5. Shared Rust non-generated LOC ratio >= 60.0% (both ALL `crates/**/src/**/*.rs` and PROD-only,
     ratcheted in Wave 2B `#1555`).
  6. All 5 `crates/leansonic-cli/src/serve_*.rs` backends instantiate `ServingTurnPipeline` in
     production code and contain zero standalone `ReasoningBudgetGuard::new(` in production code.
  7. All 6 canonical Blackwell model families registered in Lean-generated `generated_opt_strategy.rs`
     AND all 6 canonical `ModelBlueprint` descriptors registered in `blueprint_engine.rs`.

Supports `--self-test` (Real Red->Green negative controls for every ratchet rule) and `--json`.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

MODEL_PAT = re.compile(r"(qwen4|qwen38|inkling|ink2|muse_glimmer|nemochonk|dory2|mistral5)", re.I)
ROPE_DEF_PAT = re.compile(r"__device__[^\n]*\bvoid\s+ptx_sincos_rope\s*\(")
RANK_KEY_DEF_PAT = re.compile(
    r"__device__[^\n]*\b(?:uint32_t\s+float_to_ord_u32|uint64_t\s+pack_lex_key)\s*\("
)
GDN_WY_DEF_PAT = re.compile(
    r"(?:__device__|__global__)[^\n]*\b(?:"
    r"gdn_wy_store_a_tri|gdn_wy_load_a_tri|gdn_wy_pack_f16x2|gdn_wy_unpack_f16x2|"
    r"gdn_wy_mma_m16n8k16_f16|q4_wy_store_a_tri|"
    r"q38_gdn_wy_prep_chunk64|q38_gdn_wy_scan_chunk64|"
    r"q4_pf_gdn_wy_prep_chunk64|q4_pf_gdn_wy_scan_chunk64"
    r")\s*\("
)
QSA_BLOCK_DEF_PAT = re.compile(
    r"(?:__device__|__global__)[^\n]*\b(?:"
    r"qsa_pack_f16x2|qsa_pack_bf16x2|qsa_mma_m16n8k16_bf16|qsa_mma_m16n8k16_f16|"
    r"q38_qsa_index_score|q4_pf_qsa_index_score"
    r")\s*\("
)
MOE_BLOCK_DEF_PAT = re.compile(
    r"(?:__device__|__global__)[^\n]*\b(?:"
    r"moe_warp_max_f32|moe_swiglu_vec4|q4_pf_moe_router_top8"
    r")\s*\("
)
EXPECTED_CANONICAL_SLUGS = (
    "qwen4",
    "qwen38",
    "inkling2",
    "muse-glimmer",
    "mistral-5-nano",
    "dory2",
)
EXPECTED_BLUEPRINT_DESCRIPTORS = (
    "muse_glimmer_blueprint_descriptor",
    "dory2_blueprint_descriptor",
    "qwen4_blueprint_descriptor",
    "qwen38_blueprint_descriptor",
    "inkling2_blueprint_descriptor",
    "nemochonk_blueprint_descriptor",
)

EXPECTED_SERVING_BACKENDS = (
    "serve_batch.rs",
    "serve_dory2.rs",
    "serve_muse_glimmer.rs",
    "serve_nemochonk.rs",
    "serve_qwen4.rs",
)

MIN_CUDA_SHARED_PCT = 35.0
MIN_RUST_SHARED_PCT = 60.0


def is_shared_cuda_path(rel: str) -> bool:
    norm = rel.replace("\\", "/")
    if norm.startswith("kernels/include/common/"):
        return True
    if norm.startswith("kernels/blocks/"):
        return True
    if norm in (
        "kernels/include/leansonic_verified.cuh",
        "kernels/include/certified_head_sm120.cuh",
        "kernels/flist_quant_sm120.cu",
        "kernels/inkling2_flist_sm120.cu",
    ):
        return True
    return not bool(MODEL_PAT.search(norm))


def measure_cuda(root: pathlib.Path) -> dict[str, object]:
    kdir = root / "kernels"
    shared_loc = 0
    total_loc = 0
    shared_files = 0
    total_files = 0
    dup_rope: list[str] = []
    dup_rank_key: list[str] = []
    dup_gdn_wy: list[str] = []
    dup_qsa_block: list[str] = []
    dup_moe_block: list[str] = []

    for p in sorted(kdir.rglob("*")):
        if not p.is_file() or p.suffix not in (".cu", ".cuh"):
            continue
        rel = p.relative_to(root).as_posix()
        text = p.read_text(errors="replace")
        loc = len(text.splitlines())
        total_loc += loc
        total_files += 1
        if is_shared_cuda_path(rel):
            shared_loc += loc
            shared_files += 1
        if rel != "kernels/include/common/rope_dekker.cuh" and ROPE_DEF_PAT.search(text):
            dup_rope.append(rel)
        if rel != "kernels/include/common/argmax_rank_key.cuh":
            for m in RANK_KEY_DEF_PAT.finditer(text):
                line_end = text.find("\n", m.start())
                line = text[m.start() : (line_end if line_end != -1 else len(text))]
                if "leansonic::common::" not in line:
                    dup_rank_key.append(rel)
                    break
        if not rel.startswith("kernels/blocks/"):
            if GDN_WY_DEF_PAT.search(text):
                dup_gdn_wy.append(rel)
            if QSA_BLOCK_DEF_PAT.search(text):
                dup_qsa_block.append(rel)
            if MOE_BLOCK_DEF_PAT.search(text):
                dup_moe_block.append(rel)

    pct = (100.0 * shared_loc / total_loc) if total_loc > 0 else 0.0
    return {
        "cuda_shared_loc": shared_loc,
        "cuda_total_loc": total_loc,
        "cuda_shared_files": shared_files,
        "cuda_total_files": total_files,
        "cuda_shared_pct": round(pct, 2),
        "dup_rope_defs": dup_rope,
        "dup_rank_key_defs": dup_rank_key,
        "dup_gdn_wy_defs": dup_gdn_wy,
        "dup_qsa_block_defs": dup_qsa_block,
        "dup_moe_block_defs": dup_moe_block,
    }


def measure_rust(root: pathlib.Path) -> dict[str, object]:
    cdir = root / "crates"
    shared_all = model_all = 0
    shared_prod = model_prod = 0
    shared_files = model_files = 0

    for p in sorted(cdir.rglob("*.rs")):
        rel = p.relative_to(root).as_posix()
        if "/tests/" in rel or "/benches/" in rel or "/examples/" in rel:
            continue
        if "generated_" in p.name:
            continue
        lines = p.read_text(errors="replace").splitlines()
        loc = len(lines)
        prod = loc
        if p.name.endswith("_tests.rs") or "_tests_" in p.name or p.name.startswith("tests"):
            prod = 0
        else:
            for i, line in enumerate(lines):
                if (
                    line.strip() == "#[cfg(test)]"
                    and i + 1 < loc
                    and ("mod " in lines[i + 1] or (i + 2 < loc and "mod " in lines[i + 2]))
                ):
                    prod = i
                    break
        if MODEL_PAT.search(rel):
            model_all += loc
            model_prod += prod
            model_files += 1
        else:
            shared_all += loc
            shared_prod += prod
            shared_files += 1

    tot_all = shared_all + model_all
    tot_prod = shared_prod + model_prod
    pct_all = (100.0 * shared_all / tot_all) if tot_all > 0 else 0.0
    pct_prod = (100.0 * shared_prod / tot_prod) if tot_prod > 0 else 0.0
    return {
        "rust_shared_loc": shared_all,
        "rust_total_loc": tot_all,
        "rust_shared_pct": round(pct_all, 2),
        "rust_prod_shared_loc": shared_prod,
        "rust_prod_total_loc": tot_prod,
        "rust_prod_shared_pct": round(pct_prod, 2),
        "rust_shared_files": shared_files,
        "rust_model_files": model_files,
    }


def check_serving_pipeline_wiring(root: pathlib.Path) -> dict[str, object]:
    cli_src = root / "crates/leansonic-cli/src"
    wired: list[str] = []
    missing_pipeline: list[str] = []
    missing_budget_enforcement: list[str] = []
    standalone_budget_guard: list[str] = []
    raw_response_format_compile_1730: list[str] = []

    for p in sorted(cli_src.glob("serve_*.rs")):
        if p.name.endswith("_tests.rs") or "_tests_" in p.name or p.name.endswith("_bench.rs"):
            continue
        lines = p.read_text(errors="replace").splitlines()
        prod_end = len(lines)
        for i, line in enumerate(lines):
            if (
                line.strip() == "#[cfg(test)]"
                and i + 1 < len(lines)
                and ("mod " in lines[i + 1] or (i + 2 < len(lines) and "mod " in lines[i + 2]))
            ):
                prod_end = i
                break
        prod_text = "\n".join(lines[:prod_end])
        if "from_response_format_shared(" in prod_text:
            raw_response_format_compile_1730.append(p.name)

    for name in EXPECTED_SERVING_BACKENDS:
        p = cli_src / name
        if not p.is_file():
            missing_pipeline.append(name)
            continue
        lines = p.read_text(errors="replace").splitlines()
        prod_end = len(lines)
        for i, line in enumerate(lines):
            if (
                line.strip() == "#[cfg(test)]"
                and i + 1 < len(lines)
                and ("mod " in lines[i + 1] or (i + 2 < len(lines) and "mod " in lines[i + 2]))
            ):
                prod_end = i
                break
        prod_text = "\n".join(lines[:prod_end])
        if "ServingTurnPipeline::" in prod_text:
            wired.append(name)
            # Issue #1605 / #1755: Constructing ServingTurnPipeline is insufficient unless the
            # decode loop actually consumes thinking budget / reasoning watch via observe_token*,
            # or accept_thinking_step*.
            if (
                ".observe_token(" not in prod_text
                and ".observe_token_with_bytes(" not in prod_text
                and ".accept_thinking_step(" not in prod_text
                and ".accept_thinking_step_with_watch_1755(" not in prod_text
            ):
                missing_budget_enforcement.append(name)
        else:
            missing_pipeline.append(name)
        if "ReasoningBudgetGuard::new(" in prod_text:
            standalone_budget_guard.append(name)

    return {
        "serving_wired_backends": wired,
        "serving_missing_pipeline": missing_pipeline,
        "serving_missing_budget_enforcement": missing_budget_enforcement,
        "serving_standalone_budget_guard": standalone_budget_guard,
        "serving_raw_response_format_compile_1730": raw_response_format_compile_1730,
    }


def check_opt_strategy_catalog(root: pathlib.Path) -> dict[str, object]:
    gen_path = root / "crates/leansonic-core/src/generated_opt_strategy.rs"
    text = gen_path.read_text(errors="replace")
    slugs = re.findall(r'slug:\s*"([^"]+)"', text)
    missing = [s for s in EXPECTED_CANONICAL_SLUGS if s not in slugs]
    bp_path = root / "crates/leansonic-core/src/blueprint_engine.rs"
    bp_text = bp_path.read_text(errors="replace") if bp_path.is_file() else ""
    registered_bp = [fn for fn in EXPECTED_BLUEPRINT_DESCRIPTORS if f"pub fn {fn}(" in bp_text]
    missing_bp = [fn for fn in EXPECTED_BLUEPRINT_DESCRIPTORS if fn not in registered_bp]
    return {
        "registered_models": slugs,
        "missing_models": missing,
        "registered_blueprints": registered_bp,
        "missing_blueprints": missing_bp,
    }


def evaluate_ratchet(report: dict[str, object]) -> list[str]:
    errors: list[str] = []
    if float(report["cuda_shared_pct"]) < MIN_CUDA_SHARED_PCT:
        errors.append(
            f"CUDA shared ratio {report['cuda_shared_pct']}% < floor {MIN_CUDA_SHARED_PCT}%"
        )
    if report["dup_rope_defs"]:
        errors.append(f"Duplicate ptx_sincos_rope definitions: {report['dup_rope_defs']}")
    if report["dup_rank_key_defs"]:
        errors.append(f"Duplicate rank-key argmax definitions: {report['dup_rank_key_defs']}")
    if report.get("dup_gdn_wy_defs"):
        errors.append(
            f"Duplicate GDN WY kernel/primitive definitions outside kernels/blocks/: "
            f"{report['dup_gdn_wy_defs']}"
        )
    if report.get("dup_qsa_block_defs"):
        errors.append(
            f"Duplicate QSA indexer/MMA definitions outside kernels/blocks/: "
            f"{report['dup_qsa_block_defs']}"
        )
    if report.get("dup_moe_block_defs"):
        errors.append(
            f"Duplicate Routed MoE kernel/primitive definitions outside kernels/blocks/: "
            f"{report['dup_moe_block_defs']}"
        )
    if float(report["rust_shared_pct"]) < MIN_RUST_SHARED_PCT:
        errors.append(
            f"Rust shared ratio {report['rust_shared_pct']}% < floor {MIN_RUST_SHARED_PCT}%"
        )
    if float(report["rust_prod_shared_pct"]) < MIN_RUST_SHARED_PCT:
        errors.append(
            f"Rust prod shared ratio {report['rust_prod_shared_pct']}% < floor {MIN_RUST_SHARED_PCT}%"
        )
    if report["missing_models"]:
        errors.append(f"Missing canonical ModelOptSynthesis models: {report['missing_models']}")
    if report.get("missing_blueprints"):
        errors.append(f"Missing canonical ModelBlueprint descriptors: {report['missing_blueprints']}")
    if report.get("serving_missing_pipeline"):
        errors.append(
            f"Serving backends missing ServingTurnPipeline wiring: {report['serving_missing_pipeline']}"
        )
    if report.get("serving_missing_budget_enforcement"):
        errors.append(
            f"Serving backends constructing ServingTurnPipeline without observe_token/accept_thinking_step (#1605): "
            f"{report['serving_missing_budget_enforcement']}"
        )
    if report.get("serving_standalone_budget_guard"):
        errors.append(
            f"Serving backends with standalone ReasoningBudgetGuard::new in prod: "
            f"{report['serving_standalone_budget_guard']}"
        )
    if report.get("serving_raw_response_format_compile_1730"):
        errors.append(
            f"Serving backends calling from_response_format_shared directly instead of "
            f"compile_request_response_format_1730 (#1730): "
            f"{report['serving_raw_response_format_compile_1730']}"
        )
    return errors


def run_self_test() -> int:
    clean = {
        "cuda_shared_pct": 38.91,
        "dup_rope_defs": [],
        "dup_rank_key_defs": [],
        "dup_gdn_wy_defs": [],
        "dup_qsa_block_defs": [],
        "dup_moe_block_defs": [],
        "rust_shared_pct": 67.78,
        "rust_prod_shared_pct": 78.27,
        "missing_models": [],
        "missing_blueprints": [],
        "serving_missing_pipeline": [],
        "serving_missing_budget_enforcement": [],
        "serving_standalone_budget_guard": [],
        "serving_raw_response_format_compile_1730": [],
    }
    assert evaluate_ratchet(clean) == [], f"clean baseline unexpectedly failed: {evaluate_ratchet(clean)}"

    mutants = [
        ("cuda_ratio_regression", {**clean, "cuda_shared_pct": 34.99}),
        ("dup_rope_mutant", {**clean, "dup_rope_defs": ["kernels/fake_model_sm120.cu"]}),
        ("dup_rank_key_mutant", {**clean, "dup_rank_key_defs": ["kernels/fake_model_sm120.cu"]}),
        ("dup_gdn_wy_mutant", {**clean, "dup_gdn_wy_defs": ["kernels/fake_model_sm120.cu"]}),
        ("dup_qsa_block_mutant", {**clean, "dup_qsa_block_defs": ["kernels/fake_model_sm120.cu"]}),
        ("dup_moe_block_mutant", {**clean, "dup_moe_block_defs": ["kernels/fake_model_sm120.cu"]}),
        ("rust_ratio_regression", {**clean, "rust_shared_pct": 59.99}),
        ("rust_prod_ratio_regression", {**clean, "rust_prod_shared_pct": 59.99}),
        ("missing_dory2_model", {**clean, "missing_models": ["dory2"]}),
        ("missing_qwen4_blueprint", {**clean, "missing_blueprints": ["qwen4_blueprint_descriptor"]}),
        (
            "serving_missing_pipeline_mutant",
            {**clean, "serving_missing_pipeline": ["serve_dory2.rs"]},
        ),
        (
            "serving_missing_budget_enforcement_mutant",
            {**clean, "serving_missing_budget_enforcement": ["serve_dory2.rs"]},
        ),
        (
            "serving_standalone_budget_guard_mutant",
            {**clean, "serving_standalone_budget_guard": ["serve_muse_glimmer.rs"]},
        ),
        (
            "serving_raw_response_format_compile_1730_mutant",
            {**clean, "serving_raw_response_format_compile_1730": ["serve_nemochonk.rs"]},
        ),
    ]
    for name, mutated in mutants:
        errs = evaluate_ratchet(mutated)
        assert errs, f"mutant `{name}` was NOT killed by ratchet!"

    # Verify regex detectors catch duplicate device/global definitions cleanly.
    assert ROPE_DEF_PAT.search("__device__ __forceinline__ void ptx_sincos_rope(float x) {}")
    assert RANK_KEY_DEF_PAT.search("__device__ __forceinline__ uint32_t float_to_ord_u32(float x) {}")
    assert RANK_KEY_DEF_PAT.search("__device__ __forceinline__ uint64_t pack_lex_key(float s, int id) {}")
    assert GDN_WY_DEF_PAT.search("__device__ __forceinline__ void gdn_wy_store_a_tri(float* p) {}")
    assert GDN_WY_DEF_PAT.search('extern "C" __global__ void q38_gdn_wy_prep_chunk64(float* p) {}')
    assert QSA_BLOCK_DEF_PAT.search("__device__ __forceinline__ uint32_t qsa_pack_bf16x2(float a, float b) {}")
    assert MOE_BLOCK_DEF_PAT.search("__device__ __forceinline__ float4 moe_swiglu_vec4(float4 g, float4 u) {}")
    assert MOE_BLOCK_DEF_PAT.search('extern "C" __global__ void q4_pf_moe_router_top8(float* x) {}')

    print(
        f"[PASS] #1527/#1554/#1555 audit_shared_layer.py self-test GREEN "
        f"({len(mutants)}/{len(mutants)} regression & duplication mutants killed)."
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="LeanSonic #1527 Shared-Layer Ratchet Auditor")
    ap.add_argument("--root", default=".", help="Repository root path")
    ap.add_argument("--self-test", action="store_true", help="Run Red->Green self-tests")
    ap.add_argument("--json", action="store_true", help="Emit JSON metrics report")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    root = pathlib.Path(args.root).resolve()
    report: dict[str, object] = {}
    report.update(measure_cuda(root))
    report.update(measure_rust(root))
    report.update(check_opt_strategy_catalog(root))
    report.update(check_serving_pipeline_wiring(root))
    errors = evaluate_ratchet(report)
    report["ratchet_ok"] = len(errors) == 0
    report["errors"] = errors

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(
            f"[#1527/#1554/#1555 Shared-Layer Audit] "
            f"CUDA={report['cuda_shared_pct']}% ({report['cuda_shared_loc']}/{report['cuda_total_loc']} LOC, "
            f"dup_rope={len(report['dup_rope_defs'])}, dup_rank_key={len(report['dup_rank_key_defs'])}, "
            f"dup_gdn_wy={len(report['dup_gdn_wy_defs'])}, dup_qsa={len(report['dup_qsa_block_defs'])}, "
            f"dup_moe={len(report['dup_moe_block_defs'])}) | "
            f"Rust={report['rust_shared_pct']}% ALL / {report['rust_prod_shared_pct']}% PROD "
            f"({report['rust_shared_loc']}/{report['rust_total_loc']} LOC) | "
            f"Serving={len(report['serving_wired_backends'])}/{len(EXPECTED_SERVING_BACKENDS)} | "
            f"Blueprints={len(report['registered_blueprints'])}/6 | "
            f"Models={len(report['registered_models'])}/6"
        )
        for err in errors:
            print(f"  [FAIL] {err}", file=sys.stderr)

    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
