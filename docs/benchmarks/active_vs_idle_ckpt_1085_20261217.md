# Active Published Checkpoint vs Shorter `IdleCached` Checkpoint Comparison (`#1085`)

- **Date**: `2026-12-17`
- **GPU**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`, `110` SMs, `71.12 GiB` usable VRAM)
- **Model**: `Qwen4-35B-A3B` Official `NVFP4` (`PresetB-Q6Q8`, `KV = NVFP4`, `GDN = ExactFp32`, `max_ctx = 32,768`, `max_b = 18,432`, greedy `gen = 128`, no spec)
- **Protocol**: Interleaved `A-B-B-A` (`N = 6` pairs, warmup excluded, setup excluded from TTFT timing), `A = legacy IdleCached-first` (`active_vs_idle_ckpt_delta_1085 = 0`), `B = Lean 4 SSOT Free-only Active-vs-Idle comparison` (`should_prefer_active_ckpt_over_idle_1085_ir`, `Δ = 4,096` and `Δ = 8,192`), evaluated separately for **`VMM=OFF`** and **`VMM=ON`** (`LEANSONIC_VMM_COW_KV=0|1`) on `3`-slot and `8`-slot engines.
- **VMM-Specific Default Policy (Strict `#1085` `<= +16 MiB` Peak VRAM Gate)**:
  - **`VMM=OFF` -> DEFAULT ON (`PASS` all gates)**: `Q_TTFT` **`-96.2%` (`6/6`, `733.7 -> 27.9 ms`, `18,523 -> 91` rows)**, concurrent `B` decode ITL p95 **`-0.0%` (`5.99 -> 5.99 ms`)**, total `Q + A_revisit` TTFT **`-93.5%` (`763.8 -> 49.3 ms`)**, exact **`+0 MiB`** peak VRAM (`30,121 -> 30,121 MiB`), `0` extra host checkpoints.
  - **`VMM=ON` -> DEFAULT OFF (Opt-In via `active_vs_idle_allow_vmm_1085 = true`)**: `Q_TTFT` **`-95.7%` to `-95.8%` (`6/6`, `710.6 -> 30.8 ms`)**, `B` ITL p95 **`-0.1%`**, `tot+A` **`-93.0%` to `-93.2%`**, `100% 0-ULP`, **HOWEVER** populating the 3rd `Free` slot `C`'s private `2 MiB` VMM granules (`K/V` CoW tail + `K_scale`/`V_scale`/`idx_blk`, `+140 MiB` minus `-80 MiB` K/V prefix sharing) while keeping `IdleCached` Slot `A` mapped adds **`+60 MiB` (`28,819 -> 28,879 MiB`)**, exceeding `#1085`'s `<= +16 MiB` default-on ceiling. Enforced formally by Lean 4 `vmm_policy_ok` in `should_prefer_active_ckpt_over_idle_1085_ir`.
- **Verification**:
  - **0-ULP Parity**: `100%` exact SHA-256 logits & `128/128` greedy tokens vs cold solo across all `18` (`9` `VMM=OFF` + `9` `VMM=ON`) scenarios for **`Q`**, concurrent **`Active` `B`** (CoW write isolation), AND **`A`'s original conversation revisit**!
  - **Memory & Sync Safety**: `compute-sanitizer --tool memcheck --padding 65536` (`VMM=OFF` & `VMM=ON`) **`0 errors`**; `compute-sanitizer --tool synccheck` **`0 errors`**.
  - **Formal Proofs**: `spec/LeanSonic/Proofs/HadamardKvStickySlot/ActiveVsIdleCkpt1085.lean` (`5` Lean 4 theorems + `should_prefer_active_ckpt_over_idle_1085_ir`, `0 sorry`, `0` custom axioms).

## 1. `VMM=OFF` (Default-Active Configuration, `N = 6` ABBA, `gen = 128`)

| Scenario | Slot `A -> B` | Reuse `A -> B` | Prefill Rows | `Q` TTFT `A -> B` (ms) | Delta (Wins) | `B` ITL p95 Delta | `Q + A_revisit` TTFT | Peak VRAM Delta | `0-ULP` (`Q/B/A`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`primary_3slot_d4k`** (`Δ=4,096`) | `0 -> 2` | `2,048 -> 20,480` | `18,523 -> 91` | `733.69 -> 27.91` | **`-96.2%` (`6/6`)** | `-0.0%` (`5.99ms`) | `763.77 -> 49.34` (**`-93.5%`**) | **`+0 MiB`** (`30,121`) | PASS |
| **`primary_3slot_d8k`** (`Δ=8,192`) | `0 -> 2` | `2,048 -> 20,480` | `18,523 -> 91` | `737.59 -> 27.93` | **`-96.2%` (`6/6`)** | `-0.0%` (`5.99ms`) | `767.66 -> 49.36` (**`-93.6%`**) | **`+0 MiB`** (`30,121`) | PASS |
| **`primary_8slot_d4k`** (`8` slots) | `0 -> 2` | `2,048 -> 20,480` | `18,523 -> 91` | `739.19 -> 27.93` | **`-96.2%` (`6/6`)** | `+0.0%` (`6.00ms`) | `769.27 -> 49.36` (**`-93.6%`**) | **`+0 MiB`** (`30,121`) | PASS |
| `ctrl_a_absent_3slot` (`A` absent) | `1 -> 1` | `20,480 -> 20,480` | `91 -> 91` | `27.97 -> 27.96` | `-0.0%` | `+0.0%` | `27.97 -> 27.96` (`-0.0%`) | `+0 MiB` | PASS |
| `neg_1id_mismatch_d1` (`d-1` 1-ID diff) | `0 -> 0` | `2,048 -> 2,048` | `18,523 -> 18,523` | `741.25 -> 741.24` | `-0.0%` | `-0.0%` | `771.33 -> 771.36` (`+0.0%`) | `+0 MiB` | PASS (`0` sw) |
| `neg_b_unpublished` (`B` unpublished) | `0 -> 0` | `2,048 -> 2,048` | `18,523 -> 18,523` | `741.76 -> 741.83` | `+0.0%` | `+0.0%` | `771.91 -> 771.90` (`-0.0%`) | `+0 MiB` | PASS (`0` sw) |
| `neg_b_int8_ckpt` (`B` `RestingInt8`) | `0 -> 0` | `2,048 -> 2,048` | `18,523 -> 18,523` | `742.37 -> 742.52` | `+0.0%` | `+0.0%` | `772.46 -> 772.64` (`+0.0%`) | `+0 MiB` | PASS (`0` sw) |
| `neg_no_free_2slot` (`Free = 0`) | `0 -> 0` | `2,048 -> 2,048` | `18,523 -> 18,523` | `740.86 -> 740.86` | `-0.0%` | `-0.0%` | `770.96 -> 770.97` (`+0.0%`) | `+0 MiB` | PASS (`0` sw) |
| `neg_short_diff_2k` (`d - s = 2K < 4K`) | `0 -> 0` | `16,384 -> 16,384` | `4,187 -> 4,187` | `176.03 -> 175.94` | `-0.0%` | `+0.0%` | `207.35 -> 207.33` (`-0.0%`) | `+0 MiB` | PASS (`0` sw) |

## 2. `VMM=ON` (Opt-In Only — Held Off by Default due to `+60 MiB > +16 MiB` 3rd-Slot Granule Fill)

| Scenario | Slot `A -> B` | Reuse `A -> B` | `Q` TTFT `A -> B` (ms) | Delta (Wins) | `B` ITL p95 Delta | `Q + A_revisit` TTFT | Peak VRAM `A -> B` | `0-ULP` (`Q/B/A`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `primary_3slot_d4k` (opt-in) | `0 -> 2` | `2,048 -> 20,480` | `710.58 -> 30.79` | `-95.7%` (`6/6`) | `-0.1%` (`5.98ms`) | `740.63 -> 52.11` (`-93.0%`) | `28,819 -> 28,879` (**`+60 MiB`**) | PASS |
| `primary_3slot_d8k` (opt-in) | `0 -> 2` | `2,048 -> 20,480` | `727.13 -> 30.83` | `-95.8%` (`6/6`) | `-0.1%` (`5.98ms`) | `757.19 -> 52.22` (`-93.1%`) | `28,819 -> 28,879` (**`+60 MiB`**) | PASS |
| `primary_8slot_d4k` (opt-in) | `0 -> 2` | `2,048 -> 20,480` | `733.07 -> 30.84` | `-95.8%` (`6/6`) | `-0.0%` (`5.98ms`) | `763.13 -> 52.22` (`-93.2%`) | `28,819 -> 28,879` (**`+60 MiB`**) | PASS |
| All 6 controls & negative cases | identical | identical | identical | `-0.0%`..`+0.0%` | `-0.1%`..`+0.0%` | `-0.0%`..`+0.1%` | **`+0 MiB`** | PASS (`0` sw) |

## Reproduction

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID LEANSONIC_KV=nvfp4 LEANSONIC_VMM_COW_KV=0 LEANSONIC_QWEN4_PREFILL_MAX_B=18432 \
  Q4_1085_ROUNDS=6 Q4_1085_GEN=128 Q4_TEST_WEIGHTS_DIR=./weights/Qwen4-35B-A3B-NVFP4 \
  cargo test --release -p leansonic-cli --bin leansonic bench_active_vs_idle_ckpt_1085_abba -- --ignored --nocapture
```
