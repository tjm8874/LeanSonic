# Multi-`IdleCached` Eligibility-Before-Longest Selection (`#1084`)

- **Date**: `2026-12-17`
- **GPU**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`, `110` SMs, `71.12 GiB` usable VRAM)
- **Model**: `Qwen4-35B-A3B` Official `NVFP4` (`PresetB-Q6Q8`, `KV = NVFP4`, `GDN = ExactFp32`, `max_ctx = 32,768`, `max_b = 18,432`, greedy `gen = 128`, no spec)
- **Protocol**: Interleaved `A-B-B-A` (`N = 6` pairs, warmup excluded, setup excluded from TTFT timing), `A = legacy unfiltered longest-first` (`idle_multi_filter_1084_enabled = false`), `B = Lean 4 SSOT eligibility-before-longest` (`idle_candidate_better_1084_ir`, default `ON`).
- **Verification**:
  - **0-ULP Parity**: `100%` exact SHA-256 logits & `128/128` greedy tokens vs cold solo across all 9 scenarios, PLUS unselected Slot `B` next-turn follow-up (`16,448 -> 16,576`) `100% 0-ULP` preserved.
  - **Memory Safety**: `compute-sanitizer --tool memcheck --padding 65536`: **`0 errors`**.
  - **VRAM**: `+0 B` new GPU buffers (`22.20 / 71.12 GiB` identical across A & B), `0` OOM, `0` spill.
  - **Formal Proofs**: `spec/LeanSonic/Proofs/HadamardKvStickySlot/IdleMultiSelect1084.lean` (`6` Lean 4 theorems + `idle_candidate_better_1084_ir`, `0 sorry`, `0` custom axioms).

## `RTX PRO 5000 72 GB` (`NVFP4` KV, `N = 6` ABBA, `gen = 128`)

| Scenario | Slot `A -> B` | Reuse `A -> B` | Prefill Rows `A -> B` | `cache_hits` `A -> B` | TTFT Median `A -> B` (ms) | TTFT Delta | ABBA Wins | Decode `tok/s` Delta | `0-ULP` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`row1_2slot_suffix16`** (`Q=16,464`, `A=16,384`, `B=16,448` suffix 16) | `1 -> 0` | `0 -> 16,384` | `16,464 -> 80` | `1 -> 1` | `622.26 -> 22.45` | **`-96.4%`** | **`6/6`** | `-0.4%` | PASS (`+B` intact) |
| **`row1_8slot_suffix16`** (`8` slots, same) | `1 -> 0` | `0 -> 16,384` | `16,464 -> 80` | `1 -> 1` | `634.12 -> 22.47` | **`-96.5%`** | **`6/6`** | `-0.4%` | PASS (`+B` intact) |
| **`row2_2slot_b_decoded`** (`Q=16,576`, `A=16,384`, `B=16,448` decoded) | `1 -> 0` | `0 -> 16,384` | `16,576 -> 192` | `1 -> 1` | `638.51 -> 27.45` | **`-95.7%`** | **`6/6`** | `-0.4%` | PASS |
| **`gpu_pos_mismatch_b`** (`B` GPU pos desynced) | `1 -> 0` | `0 -> 16,384` | `16,464 -> 80` | `1 -> 1` | `638.66 -> 22.51` | **`-96.5%`** | **`6/6`** | `-0.4%` | PASS |
| `row3_ctrl_both_elig` (`Q=16,576`, both eligible) | `1 -> 1` | `16,448 -> 16,448` | `128 -> 128` | `1 -> 1` | `23.74 -> 23.74` | `+0.0%` | `1/6` | `+0.0%` | PASS |
| `tie_eq_len_one_elig` (`16,384` single eligible) | `1 -> 1` | `16,384 -> 16,384` | `192 -> 192` | `1 -> 1` | `28.37 -> 28.36` | `-0.0%` | `2/6` | `-0.0%` | PASS |
| `all_ineligible_ctrl` (`Q=16,464`, both `16,448`) | `0 -> 0` | `0 -> 0` | `16,464 -> 16,464` | **`1 -> 0`** | `638.48 -> 638.48` | `-0.0%` | `3/6` | `-0.0%` | PASS (0 fake hit) |
| `single_slot_ctrl` (`1` slot `16,384`) | `0 -> 0` | `16,384 -> 16,384` | `80 -> 80` | `1 -> 1` | `22.51 -> 22.50` | `-0.0%` | `3/6` | `+0.0%` | PASS |
| `ctrl_1046_active` (`#1046` checkpoint preferred) | `1 -> 1` | `16,384 -> 16,384` | `4,192 -> 4,192` | `1 -> 1` | `177.94 -> 177.92` | `-0.0%` | `3/6` | `+0.0%` | PASS |

## Reproduction

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID LEANSONIC_KV=nvfp4 LEANSONIC_QWEN4_PREFILL_MAX_B=18432 \
  Q4_1084_ROUNDS=6 Q4_1084_GEN=128 Q4_TEST_WEIGHTS_DIR=./weights/Qwen4-35B-A3B-NVFP4 \
  cargo test --release -p leansonic-cli --bin leansonic bench_idle_multi_select_1084_abba -- --ignored --nocapture
```
