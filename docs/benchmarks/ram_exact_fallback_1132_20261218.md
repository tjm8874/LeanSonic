# `PromptParkPool` Exact-ID Shorter-History Fallback (`#1132`)

- **Date**: `2026-12-18`
- **GPU**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`, `110` SMs, `71.12 GiB` usable VRAM)
- **Model**: `Qwen4-35B-A3B` Official `NVFP4` (`PresetB-Q6Q8`, `KV = FP16`, `GDN = ExactFp32`, `max_ctx = 66,048`, `max_b = 18,432`, greedy `gen = 32`, no spec)
- **Protocol**: Interleaved `A-B-B-A` (`N = 12` pairs after warmup, fresh 2-entry pool per trial: `P(65,536)` parked via `X(512)` then `S(45,056) = P[:45056]` parked via `Y(512)`, `4 GiB` RAM, disk OFF, VMM OFF, `dec = None`).
  - `A`: Current `#1098` pre-take guard only (rejects `P` on `T = P + 16` without checking shorter exact-ID candidate `S`).
  - `B`: Lean 4 SSOT `#1132` exact-ID shorter-history fallback (`should_fallback_shorter_ram_exact_1132_ir` + shared `peek == take` selector) rescuing `S(45,056)` when longest pure `ExactFp32` `P(65,536)` is rejected solely by `#1032` tail length, while leaving `P` untouched for subsequent `Z(512) -> P + 128`.
- **Verification**:
  - **0-ULP Parity**: `100%` exact SHA-256 logits & `32/32` greedy token IDs vs cold solo across all scenarios (`T = P+16`, `P+128`, `P+31`, `P+32`, `S_branch = S+128`, `P-only`, `BothRej S=47,104`).
  - **Memory Safety**: `compute-sanitizer --tool memcheck --padding 65536`: **`ERROR SUMMARY: 0 errors`**.
  - **Formal Proofs**: `spec/LeanSonic/Proofs/HadamardKvStickySlot/RamExactFallback1132.lean` (`7` Lean 4 theorems + `should_fallback_shorter_ram_exact_1132_ir`, `0 sorry`, `0` custom axioms).

## 1. Real `RTX PRO 5000 72 GB` `N = 12` ABBA & Control Results

| Scenario | Reuse `A -> B` | Prefill Rows | Primary Metric `A -> B` | Delta (Wins) | Decode `A -> B` (tok/s) | Peak VRAM `A -> B` | RAM Pool+Spare / RSS | `0-ULP` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`primary` `T = P+16` TTFT (median)** | `0 -> 45,056` | `65,552 -> 20,496` | `2,890.89 -> 987.04 ms` | **`-65.86%` (`2.93×`, `12/12`)** | `182.6 -> 182.7` (`+0.03%`) | **`29,279 -> 29,279 MiB (+0)`** | `2,291.4 MiB` (`<= 4 GiB`) / `22,286 -> 21,378 MiB` (`HWM 24,649 MiB`) | PASS |
| **`primary` `T = P+16` TTFT (`p95`)** | `0 -> 45,056` | `65,552 -> 20,496` | `2,911.92 -> 994.65 ms` | **`-65.84%`** | — | **`+0 MiB`** | H2D prep `0.19 -> 51.96 ms` (`971.4 MiB`) | PASS |
| **`primary` Sequence `T -> Z -> P+128`** | `P=65,536` intact | `P+128: 128` rows | `3,022.75 -> 1,131.58 ms` | **`-62.56%` (`2.67×`)** | — | **`+0 MiB`** | `P` preserved (`98.52 -> 111.27 ms` on `P+128`) | PASS |
| **`s_branch` `T -> Z -> S+128` (`N=6`)** | `S` consumed on `T` | `65,680 -> 65,680` | `3,033.17 -> 3,020.88 ms` | **`-0.41%` (no regression)** | — | **`+0 MiB`** | `S+128`: `77.31 -> 1,989.69 ms`, total `-0.41%` | PASS |
| **`ctrl_p_only` (`P` only, `p95`, `N=6`)** | `0 -> 0` | `65,552 -> 65,552` | `2,925.17 -> 2,924.29 ms` | **`-0.03%` (`<= +2%`)** | — | **`+0 MiB`** | `pre_take_rejects_1098=1`, `rescues=0` | PASS |
| **`ctrl_normal_hit` (`P+128`, `p95`, `N=6`)** | `65,536 -> 65,536` | `128 -> 128` | `98.73 -> 98.87 ms` | **`+0.14%` (`<= +2%`)** | — | **`+0 MiB`** | Fast path (`0` secondary scan, `rescues=0`) | PASS |
| **`ctrl_both_rej` (`S=47,104`, `p95`, `N=6`)** | `0 -> 0` | `65,552 -> 65,552` | `2,918.06 -> 2,918.07 ms` | **`+0.00%` (`<= +2%`)** | — | **`+0 MiB`** | `cand_rejects=2`, `miss=1`, pool intact | PASS |

## 2. Real-GPU Boundary, Provenance, BPE & `#1112` Matrix (`5/5` PASS, `100% 0-ULP`)

| Case | Condition | Expected Behavior | Observed Result |
| :--- | :--- | :--- | :--- |
| `ctrl_reverse_order` | Park `S(45,056)` then `P(65,536)` | `#966` drops superseded `S` (`len=1`), `T=P+16` misses cleanly (`reuse=0`) | PASS |
| `ctrl_tails_31_32` | `P+31` then `Z` then `P+32` | `P+31` rescues `S(45,056)` (`0-ULP`), `P+32` pops `P(65,536)` directly (`0-ULP`) | PASS (`0-ULP`) |
| `ctrl_loop_mismatch` | Query with `loop_passes = 2` | No match (`peek = 0`), pool intact | PASS |
| `ctrl_decode_mixed_p` | `P` with `pure_prefill_verified = false` + pure `S` | Non-tail rejection blocks fallback (`peek = 0`, `reuse = 0`, `rescues = 0`) | PASS |
| `ctrl_bpe_and_1112` | Exact match rejected with `dec = Some(...)` & `#1112` `peek` | Exact rejection does not fall through to BPE respell; `peek == take` 1-to-1 (`45,056` / `0`) | PASS |

## Reproduction

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID LEANSONIC_KV=fp16 \
  Q4_1132_ROUNDS=12 Q4_1132_GEN=32 Q4_TEST_WEIGHTS_DIR=./weights/Qwen4-35B-A3B-NVFP4 \
  cargo test --release -p leansonic-cli --bin leansonic bench_ram_exact_fallback_1132_abba -- --ignored --nocapture
```
