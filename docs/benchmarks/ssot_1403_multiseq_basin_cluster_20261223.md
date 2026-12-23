# Self-SSOT % Audit #18: Multi-Slot Continuous Batching & Bounded-KV Cluster (`#1403`)

- **Date**: 2026-12-23
- **Issue**: `#1403` (`[SSOT] Self-SSOT % Audit #18: Multi-Slot Continuous Batching & Bounded-KV Cluster`)
- **Base Commit**: `origin/main` (`ef0bd421`)
- **Hardware**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120`, GPU 1, `CUDA_DEVICE_ORDER=PCI_BUS_ID`)
- **Lean 4 Spec Module**: `spec/LeanSonic/Proofs/MultiseqClusterSsot1403.lean` (registered in `AllProofs.lean` and `Emit.lean`)

## 1. SSOT Coverage Delta (`ci/measure_lean_coverage.py`)

| Target File | Baseline `unvD` | After `#1403` `unvD` | Decision Coverage | Baseline `unvC` → After | Baseline `magic` → After |
| :--- | ---: | ---: | ---: | :---: | :---: |
| `crates/leansonic-core/src/basin_kv.rs` | `125 / 125` | `37 / 125` | `0.0% → 70.4%` | `3 → 0` | `18 → 12` |
| `crates/leansonic-cli/src/multiseq.rs` | `152 / 152` | `81 / 149` | `0.0% → 45.6%` | `0 → 0` | `19 → 12` |
| `crates/leansonic-core/src/qwen4_gpu/multiseq.rs` | `235 / 282` | `160 / 275` | `6.4% → 41.8%` | `0 → 0` | `21 → 3` |
| `crates/leansonic-core/src/qwen4_gpu/multiseq_verify.rs` | `241 / 255` | `157 / 252` | `5.5% → 37.7%` | `2 → 2`* | `16 → 6` |
| **Cluster Total** | **`753`** | **`435` (`-318`, `-42.2%`)** | **Target `>= 40%` (`<= 450`) PASS** | **`5 → 2`** | **`74 → 33` (`-55.4%`)** |

\*The 2 remaining items in `multiseq_verify.rs` are runtime `OnceLock` env-var caches (`ENABLED`, `OVERRIDE`).

- **Critical Domain Ratchet (`ci/lean_coverage.toml`)**: **PASS** — Constants `1026/1026 (100.0%)`, Functions `1269/1269 (100.0%)`, Decisions `1398/1398 (100.0%)`, `unv_magic = 0`.
- **Gate 1 (Lean 4 Formal Audit)**: **PASS** — `9,888` Lean 4 theorems across `146` project modules (`0 sorry`, `0` custom axioms, `0` `implemented_by`/`extern`/`unsafe`/`opaque`, `57` `EmitKernel` theorems, `276` locked statements+closures).

## 2. Fail-Closed Edge-Case Hardening & Gate 5 Tests

- **Overflow-safe `LowRustIR` bounds**: `ms_ckpt_read_fits_1403_ir`, `ms_verify_slot_window_fits_1403_ir`, and `basin_nvfp4_fetch_in_bounds_1403_ir` use subtraction-form bounds (`cursor <= buf_len && need <= buf_len - cursor`) so `u64::MAX - 2 + 8` saturating addition never falsely passes.
- **Latent OOB panic fix (`multiseq_verify.rs::can_verify_batch_slots`)**: Guards `sl < self.num_slots()` via `ms_slot_in_bounds_1115_ir` before indexing `self.extra_slots[sl - 1]`.
- **Degenerate `sinks > working_set` guard (`basin_kv.rs::materialize_working_set_{bf16,f16}`)**: Guards sink writes via `basin_working_set_slot_fits_1403_ir(dst_tok, working_set)` so degenerate configs never slice out-of-bounds.
- **Gate 5 unit tests**: `basin_kv::round2_ssot_tests::red_green_1403_basin_working_set_and_authority_cap` and `qwen4_gpu::multiseq_verify::ssot_1403_tests::red_green_1403_multiseq_slot_and_max_ctx_guards` PASS.

## 3. Physical Blackwell GPU Verification (`RTX PRO 5000 72 GB`)

### Gate 3A — Bit-Exact `BASE == #1403` SHA-256 Parity (`PresetB-Q6Q8`, `C=4`, `--spec 7`, `--prefix-cache-slots`)
- All 4 mixed-length slots (`62 / 70 / 97 / 56` prompt tokens, `gen = 32`) produced bit-identical `tokens_sha256` and `logits_sha256` between `origin/main@ef0bd421` and `#1403` (`diff` empty).

### Gate 3B — Certified `0-ULP` `C=1 == C=4` Parity & 2-Cycle Leak Check (`LEANSONIC_CERTIFIED_ROUNDING=1 LEANSONIC_Q4_DENSE_QUANT=bf16`)
- `--seqs 4 --mixed --gen 16 --spec 0 --cycles 2`: `4/4` slots `first_diff=None, logits_0ulp=true` on cycles 1 & 2, `vram_leak_bytes = 0 B`, `rss_delta_bytes = 0 B`, **`MULTISEQ CHECK PASS`**.
- `--seqs 4 --mixed --gen 16 --spec 7 --cycles 2` (DFlash-2): `4/4` slots `first_diff=None, logits_0ulp=true` on cycles 1 & 2 (exact SHA-256 match vs `--spec 0`), `vram_leak_bytes = 0 B`, `rss_delta_bytes = 0 B`, **`MULTISEQ CHECK PASS`**.

### Gate 4 — `N = 6` Interleaved ABBA Non-Regression (`C=4 --mixed --gen 64 --spec 7 --prefix-cache-slots --no-check --cycles 2`, warm cycle 2)

| Run Order | Arm A (`ef0bd421`) tok/s | Arm B (`#1403`) tok/s | `vram_leak_bytes` |
| :--- | ---: | ---: | ---: |
| Pair 1 (`A, B`) | `544.30` | `544.40` | `0 B` |
| Pair 2 (`B, A`) | `544.20` | `544.30` | `0 B` |
| Pair 3 (`A, B`) | `544.10` | `544.30` | `0 B` |
| Pair 4 (`B, A`) | `544.00` | `544.40` | `0 B` |
| Pair 5 (`A, B`) | `544.00` | `544.10` | `0 B` |
| Pair 6 (`B, A`) | `544.20` | `544.30` | `0 B` |
| **Median (Mean)** | **`544.15` (`544.13`)** | **`544.30` (`544.30`)** | **`0 B`** |
| **Delta (`B vs A`)** | — | **`+0.03%` (`+0.03%`), `6/6` non-reg** | **`+0 B`** |

## 4. Reproduction Commands

```bash
# Gate 1 + Gate 2 (SSOT coverage + axioms + hygiene)
(cd spec && lake build && lake exe leansonic-gen)
python3 ci/check_lean_axioms.py
python3 ci/measure_lean_coverage.py --config ci/lean_coverage.toml

# Gate 3 (Certified 0-ULP C=1 == C=4 + 2-cycle leak check on RTX PRO 5000)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
  LEANSONIC_CERTIFIED_ROUNDING=1 LEANSONIC_Q4_DENSE_QUANT=bf16 \
  ./target/release/leansonic multiseq --weights ./weights/Qwen4-35B-A3B-NVFP4 \
  --seqs 4 --mixed --gen 16 --spec 7 --cycles 2
```
