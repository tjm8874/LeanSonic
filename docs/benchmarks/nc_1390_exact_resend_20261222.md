# Issue `#1390` Dual-GPU Determinism Audit & Exact-Match Resend Benchmark Receipt

- **Date**: `2026-12-22`
- **Issue**: `#1390` (`NemoChonk` exact-length `delta == 0` resend reuse: skip cold prefill & re-save using saved `first_tok` + `#1385/#1386` reusable pinned GDP slot)
- **Hardware**:
  - `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120`, full On-VRAM resident, `48.48 GiB` weights)
  - `NVIDIA RTX PRO 4500 Blackwell` (`32 GB`, `sm_120`, Clock-LFU offload `291/512` slots/layer + `ExactRouterLookahead` + `cpu_cold=12t/avx512`)
  - CUDA Driver `595.112.07`
- **Config**: `LEANSONIC_NC_DENSE_QUANT=nvfp4`, `LEANSONIC_NC_KV_INT8=1`, `LEANSONIC_CTX=8192`, `LEANSONIC_NC_PREFIX_REUSE=1`, `LEANSONIC_NC_PREFIX_COPY_MODE=auto` (Arm C `cuMemcpyBatchAsync_v2`), `N=6` interleaved ABBA (prior turn rebuilt cold before every trial).

## 1. Independent Cold `AA / BB / AB` Determinism Gate (Governing Adoption Scope)

Per Issue `#1390` requirement 4, every `(GPU, prompt_len, MTP)` configuration was tested first for **independent cold `AA` bit-exactness** (`262,144`-vocab logits + all `64` generated tokens) before comparing `A` (cold resend) vs `B` (pinned exact resend):

| GPU | `P` (tokens) | Path | MTP | Independent Cold `AA` `0-ULP` | `max_abs_aa` (262K logits) | `BB` Exact | `AB` Exact (`64/64` tok) | Adoption Status |
|---|---:|---|---|---|---|---|---|---|
| **PRO 5000 (resident)** | `28` | non-macro | on | **`true`** | `0.00e0` | **`true`** | **`true`** | **Enabled (Default)** |
| **PRO 5000 (resident)** | `64` | non-macro | on | **`true`** | `0.00e0` | **`true`** | **`true`** | **Enabled (Default)** |
| **PRO 5000 (resident)** | **`127` (main)** | **non-macro** | **on** | **`true`** | **`0.00e0`** | **`true`** | **`true`** | **Enabled (Default)** |
| **PRO 5000 (resident)** | **`127` (ctrl)** | **non-macro** | **off** | **`true`** | **`0.00e0`** | **`true`** | **`true`** | **Enabled (Default)** |
| PRO 5000 (resident) | `128` | macro (`W2 atomicAdd`) | on | `true` | `0.00e0` | `true` | `true` | Disabled by default (`P > 127` cap) |
| PRO 5000 (resident) | `1024` | macro (`W2 atomicAdd`) | on | `true` | `0.00e0` | `true` | `true` | Disabled by default (`P > 127` cap) |
| PRO 5000 (resident) | `4096` | macro (`W2 atomicAdd`) | on | **`false`** | `9.70e0` | `true` | `false` | **Fail-Closed Disabled** (macro `atomicAdd` AA drift) |
| PRO 4500 (Clock-LFU) | `28..127` | non-macro + `cpu_cold` | on/off | **`false`** (decode) | `0.00e0` (prompt) | `false` | `false` | **Fail-Closed Disabled** (Clock-LFU CPU/GPU placement drift) |
| PRO 4500 (Clock-LFU) | `128..4096` | macro + `cpu_cold` | on | **`false`** | `0.00e0`–`1.10e1` | `false` | `false` | **Fail-Closed Disabled** |

- **Strict Adoption Boundary Enforced by Lean 4 SSOT (`nc_prefix_exact_resend_eligible_1390_ir`)**:
  - Enabled by default **ONLY** for **full-resident (`!gpu.is_offloaded()`)**, **non-macro (`1 <= P <= NC_PREFIX_EXACT_RESEND_MAX_NON_MACRO_1390_SSOT = 127`)**, **cold-originated**, **prior-clean-completed**, **unconstrained greedy** requests using the valid `#1385/#1386` pinned slot.
  - All macro (`P >= 128`) and offloaded (`gpu.is_offloaded()`) configurations fail closed into existing Mode 0/1/2 with zero regression.

## 2. `N=6` Interleaved ABBA Performance Results

| GPU | Scenario | A (Cold Resend) TTFT | B (Exact Resend) TTFT | TTFT Reduction (Wins) | Prefill Chunks | Re-Save D2H | Decode `tok/s` (A → B) | `p95` ITL (A → B) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **RTX PRO 5000 (resident)** | **`P=127` MTP on (Main)** | `138.66 ms` | **`1.12 ms`** | **`-99.2%` (`6/6`)** | **`0`** | **`0`** | `171.4 → 171.3` (`-0.06%`) | `26.88 → 26.88 ms` (`0.00%`) |
| **RTX PRO 5000 (resident)** | **`P=127` MTP off (Ctrl)** | `136.26 ms` | **`1.12 ms`** | **`-99.2%` (`6/6`)** | **`0`** | **`0`** | `249.3 → 249.3` (`0.00%`) | `4.08 → 4.08 ms` (`0.00%`) |
| RTX PRO 5000 (resident) | `P=128` MTP on (ref only, gated off) | `50.49 ms` | `1.12 ms` | `-97.8%` (`6/6`) | `0` | `0` | `301.8 → 301.8` | `8.98 → 8.98 ms` |
| RTX PRO 4500 (offload) | `P=127` MTP on (ref only, gated off) | `239.10 ms` | `1.14 ms` | `-99.5%` (`6/6`) | `0` | `0` | `185.9 → 185.4` | `20.15 → 20.27 ms` |
| RTX PRO 4500 (offload) | `P=127` MTP off (ref only, gated off) | `233.11 ms` | `1.13 ms` | `-99.5%` (`6/6`) | `0` | `0` | `172.9 → 171.6` | `6.17 → 6.26 ms` |

## 3. Memory & Formal Verification
- **1,000-Resend VRAM Stability**: `VRAM delta = 0 B` on both GPUs (`pinned_bytes = 31,672,320 B`, reusing the single `#1385` pinned slot; `+0 B` extra device/pinned allocation).
- **Lean 4 SSOT**: `nc_prefix_exact_resend_eligible_1390_ir` + 4 new theorems (`ir_nc_prefix_exact_resend_sound_1390`, `rejects_empty`, `rejects_oob_tok`, `rejects_over_det_cap`) in `ServingHardening1275_1276.lean` (`9,703` total Lean 4 theorems, `0 sorry`, `0` custom axioms).
- **CPU Gate 3/5 Red→Green**: `red_green_1390_exact_resend_guard_and_controls` verifies all positive & fail-closed negative controls (including Mode 0 preservation in `#1353`, offloaded rejection, legacy rejection, MTP mismatch, generation bump, and incomplete prior turn).
