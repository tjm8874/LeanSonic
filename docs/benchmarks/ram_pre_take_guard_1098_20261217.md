# `PromptParkPool` Pre-Take `#1032` Guard & Non-Destructive Rejection (`#1098`)

- **Date**: `2026-12-17`
- **GPU**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`, `110` SMs, `71.12 GiB` usable VRAM)
- **Model**: `Qwen4-35B-A3B` Official `NVFP4` (`PresetB-Q6Q8`, `KV = FP16`, `GDN = ExactFp32`, `max_ctx = 66,048`, `max_b = 18,432`, greedy `gen = 32`, no spec)
- **Protocol**: Interleaved `A-B-B-A` (`N = 12` pairs after warmup, fresh pool per run), `A = legacy destructive swap_remove before #1032 check`, `B = Lean 4 SSOT pre-take guard` (`should_take_parked_ram_entry_1098_ir` + `can_reuse_qwen4_prefix_zero_ulp_1032_ir` evaluated before `swap_remove`).
- **Verification**:
  - **0-ULP Parity**: `100%` exact SHA-256 logits & `32/32` greedy tokens vs cold solo across all scenarios (`P+16` verified via separate cloned trial, `P+128`, `P+32`, `K=3*max_b`, `#728` alternating `P+128`/`Q+128`, BPE respell, post-cancel).
  - **Memory Safety**: `compute-sanitizer --tool memcheck --padding 65536`: **`ERROR SUMMARY: 0 errors`**.
  - **Formal Proofs**: `spec/LeanSonic/Proofs/HadamardKvStickySlot/RamPreTakeGuard1098.lean` (`5` Lean 4 theorems + `should_take_parked_ram_entry_1098_ir`, `0 sorry`, `0` custom axioms).

## 1. Real `RTX PRO 5000 72 GB` `N = 12` ABBA & Control Results

| Scenario | Reuse `A -> B` | Prefill Rows | Primary Metric `A -> B` | Delta (Wins) | Decode `A -> B` (tok/s) | Peak VRAM `A -> B` | RAM Pool+Spare / RSS | `0-ULP` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`primary_p16_p128` (`P+128` revisit)** | `0 -> 65,536` | `65,664 -> 128` | `2,921.80 -> 99.37 ms` | **`-96.6%` (`29.40×`, `12/12`)** | `175.2 -> 175.6` (`+0.25%`) | **`29,261 -> 29,261 MiB (+0)`** | `1,383.9 MiB` (`spare 1,320.0 MiB`) / `21,383 -> 22,703 MiB` (`HWM 24,647 MiB`) | PASS |
| **`primary_p16_p128` (`X -> P+128` total)** | `0 -> 65,536` | — | `6,212.63 -> 3,349.11 ms` | **`-46.1%`** | — | **`+0 MiB`** | `<= 4 GiB` budget, `0` spill | PASS |
| **`primary_p16_p128` (`P+16` init reject)** | `0 -> 0` | `65,552 -> 65,552` | `2,933.75 -> 2,903.99 ms` | **`-1.01%` (`<= +2%`)** | — | **`+0 MiB`** | `P` preserved (`restores=0`, `rejects=1`) | PASS |
| **`ctrl_k_mult_maxb` (`55,296 + 16`)** | `55,296 -> 55,296` | `16 -> 16` | `92.24 -> 86.23 ms` | **`-6.52%` (`<= +2%`)** | `184.0 -> 183.8` (`-0.06%`) | **`+0 MiB`** | `0` rejects | PASS |
| **`ctrl_728_tight_2gib_alternating`** | `65,536 -> 65,536` | `128 -> 128` | `421.14 -> 421.09 ms` | **`-0.01%` (`<= +2%`)** | `175.8 -> 175.8` (`-0.03%`) | **`+0 MiB`** | `0` evictions (`#728` order intact) | PASS |

## 2. Real-GPU Boundary, Respelling, Cancel & Provenance Matrix (`6/6` PASS, `100% 0-ULP`)

| Case | Condition | Expected Behavior | Observed Result |
| :--- | :--- | :--- | :--- |
| `boundary_31_then_32` | `P+31` then `Y` then `P+32` | Reject `P+31` (`P` intact, `restores=0`), restore `P+32` (`65,536` reuse, `32` rows) | PASS (`0-ULP`) |
| `boundary_respell_bpe` | BPE-respelled `+16` then `+128` | Compute `eff_len` before pop; preserve `P` on `+16`, restore on `+128` (`respell_hits=1`) | PASS (`0-ULP`) |
| `boundary_narrow_2gib_evict` | `2 GiB` RAM, preserved `P` then `Q(65,536)` | Preserved `P` does not block normal LRU eviction (`evictions=1`, `used <= 2 GiB`) | PASS (`0-ULP`) |
| `boundary_loop_mismatch` | Query with `loop_passes + 1` | No match, `P` preserved (`restores=0`) | PASS |
| `boundary_cancel_and_decode_purity` | Mid-prefill cancel at `65,536` vs decode-mixed `65,535+1` | Pure-prefill cancelled `P` survives `P+16` & restores `P+128` (`0-ULP`); decode-mixed `P` NEVER salvaged (`0` mis-restores) | PASS (`0-ULP`) |
| `boundary_corrupt_gpu_restore` | Corrupted KV length on GPU restore | Fail-closed, entry NOT returned to `park_pool` (`len=0`, `park_restores=0`) | PASS |

## Reproduction

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID LEANSONIC_KV=fp16 \
  Q4_1098_ROUNDS=12 Q4_1098_GEN=32 Q4_TEST_WEIGHTS_DIR=./weights/Qwen4-35B-A3B-NVFP4 \
  cargo test --release -p leansonic-cli --bin leansonic bench_ram_pre_take_guard_1098_abba -- --ignored --nocapture
```
