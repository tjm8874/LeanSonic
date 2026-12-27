#!/usr/bin/env bash
# Single-Command Local Pre-PR Verification Gate Runner (`tools/check_all_gates.sh`, Issue #511).
# Runs Gates 0–2 + CPU Gate 3 tests (Lean 4 proofs, SSOT drift, public hygiene, SASS static audit,
# formatting, strict Clippy, and workspace unit/integration tests including `#499` non-interference).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

BASE_REF="${BASE_REF:-}"
if [[ -z "$BASE_REF" ]] && git rev-parse --verify origin/main >/dev/null 2>&1; then
  BASE_REF="origin/main"
fi

echo "==> [Gate 0] Immutable Trust Core, Supply-Chain Pins & Zero External Dependencies"
python3 ci/check_immutable_core.py --self-test
python3 ci/check_supply_chain_pins.py --self-test
python3 ci/check_supply_chain_pins.py
if [[ -n "$BASE_REF" ]]; then
  LIVE_BASE_ARGS=()
  if git rev-parse --verify origin/main >/dev/null 2>&1; then
    LIVE_BASE_ARGS=(--live-base origin/main)
  fi
  if [[ "${HUMAN_CORE_OVERRIDE:-0}" == "1" ]]; then
    python3 ci/check_immutable_core.py --base "$BASE_REF" --head HEAD "${LIVE_BASE_ARGS[@]}" --human-override
  else
    python3 ci/check_immutable_core.py --base "$BASE_REF" --head HEAD "${LIVE_BASE_ARGS[@]}"
  fi
fi

echo "==> [Gate 1] Lean 4 Formal Proofs, Codegen Sync, Locks & Independent Kernels"
python3 ci/check_lean_axioms.py --self-test
python3 ci/check_lean_spec_faithfulness.py --self-test
python3 ci/verify_independent_kernels.py --self-test
python3 ci/verify_independent_kernels.py --isolation-only
if command -v lake >/dev/null 2>&1; then
  (cd spec && lake build && lake exe leansonic-gen ..)
  git diff --exit-code \
    crates/leansonic-core/src/generated_spec.rs \
    crates/leansonic-core/src/generated_config_schema.rs \
    crates/leansonic-core/src/generated_feature_contracts.rs \
    crates/leansonic-core/src/generated_sku_portability.rs \
    crates/leansonic-core/src/generated_non_interference.rs \
    crates/leansonic-core/src/generated_opt_strategy.rs \
    crates/leansonic-core/src/generated_low_ir.rs \
    crates/leansonic-tuner/perf_laws.ssot.json \
    kernels/include/leansonic_verified.cuh \
    docs/CONFIG_REFERENCE.md \
    docs/ARCHITECTURE_AND_KERNEL_MAP.md \
    spec/LeanSonic/Generated/EmitKernel.lean
  GATE1_OUT="$(python3 ci/check_lean_axioms.py)"
  echo "$GATE1_OUT"
  EXPECTED_LEAN_THEOREMS="$(printf '%s\n' "$GATE1_OUT" | sed -n 's/.*Audited ALL \([0-9][0-9]*\) Lean 4 theorems.*/\1/p' | tail -n 1)"
  python3 ci/check_lean_spec_faithfulness.py spec --env-check --spec-mutation --locks spec/theorem_locks.json
  if [[ "${SKIP_INDEPENDENT_KERNELS:-0}" != "1" ]]; then
    python3 ci/verify_independent_kernels.py
  fi
else
  python3 ci/check_lean_spec_faithfulness.py spec
  echo "[SKIP] Gate 1 kernel audit: \`lake\` not found on PATH (install Lean 4 via elan for full formal verification; continuing Gates 2–3)."
fi

echo "==> [Gate 2a] Public Hygiene, Release Link Rewriter, Lean Coverage Ratchet, PTX/SASS & Provenance Audit"
python3 ci/test_scope_drift.py
python3 ci/measure_lean_coverage.py . --config ci/lean_coverage.toml --baseline ci/lean_coverage_baseline.json --ratchet
python3 ci/pr_verification_summary.py --self-test
python3 ci/test_pr_verification_summary.py
python3 ci/sanitize_opt_issue.py --self-test
python3 tools/check_hygiene.py --self-test
if [[ -n "${EXPECTED_LEAN_THEOREMS:-}" ]]; then
  python3 tools/check_hygiene.py --all --expected-lean-theorems "$EXPECTED_LEAN_THEOREMS"
else
  python3 tools/check_hygiene.py --all
fi
python3 tools/render_release_notes.py --self-test
python3 ci/audit_sass.py --self-test
python3 tools/audit_kraken_bitvec_1533.py --self-test
python3 tools/audit_shared_layer.py --self-test
python3 tools/audit_shared_layer.py
python3 tools/audit_ptx_lean.py --self-test
python3 tools/audit_ptx_lean.py
python3 tools/audit_constant_provenance.py --self-test
python3 tools/audit_constant_provenance.py
python3 tools/audit_ffi_aliasing.py --self-test
python3 tools/audit_ffi_aliasing.py

if [[ "${RUN_CUDA_SASS:-0}" == "1" ]] && command -v nvcc >/dev/null 2>&1; then
  echo "==> [Gate 2b] Blackwell sm_120a / sm_121a Cubin Spill & SASS Audit (from ci/cuda_audit_targets.json)"
  TMP_CUBIN="$(mktemp -d)"
  trap 'rm -rf "$TMP_CUBIN"' EXIT
  ARCHES="$(python3 -c 'import json; print(" ".join(json.load(open("ci/cuda_audit_targets.json"))["ptx_and_sass_arches"]))')"
  TUS="$(python3 -c 'import json; print(" ".join(json.load(open("ci/cuda_audit_targets.json"))["ptx_and_sass_tus"]))')"
  for arch in $ARCHES; do
    for tu in $TUS; do
      nvcc -O3 -arch="$arch" -I kernels -I kernels/include -cubin "kernels/${tu}.cu" -o "${TMP_CUBIN}/${tu}_${arch}.cubin"
      python3 ci/audit_sass.py --cubin "${TMP_CUBIN}/${tu}_${arch}.cubin"
      python3 tools/audit_ldgsts_ur.py --cubin "${TMP_CUBIN}/${tu}_${arch}.cubin"
      nvcc -O3 -arch="$arch" -I kernels -I kernels/include --ptx "kernels/${tu}.cu" -o "${TMP_CUBIN}/${tu}_${arch}.ptx"
      python3 tools/audit_ptx_lean.py --ptx "${TMP_CUBIN}/${tu}_${arch}.ptx"
    done
  done
fi

echo "==> [Gate 2c / Gate 3 CPU] Rust Format, Clippy (-D warnings) & Workspace Tests"
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
if command -v lake >/dev/null 2>&1; then
  cargo test -p leansonic-lean-ffi --features lean-ffi
fi

echo "[ALL GATES PASSED] Ready for PR / Blackwell GPU Gate 4."
