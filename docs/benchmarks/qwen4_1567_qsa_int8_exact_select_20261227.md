# Qwen4-35B-A3B Exact `0-ULP` Two-Pass `INT8-g16` Decode QSA Block Selector (`#1567`, `2026-12-27`)

- **Issue**: `#1567` (clean-room inspiration: `jesdga95/basalt#4963`, MIT License; zero external code copied)
- **Lean 4 Formal Spec**: `spec/LeanSonic/Proofs/QsaInt8ExactSelect1567.lean` (`11,913` theorems across `199` project modules, `0 sorry`, `0` custom axioms, `0` faithfulness violations, `11` modularity warnings, Critical Domain `100.0%` / `0` magic, Aeneas `11/11` PASS)
- **SSOT & LowRustIR**: `9` Rust SSOT constants (`QSA_DEC_Q8_*_1567_SSOT`), `11` CUDA SSOT constants (`kQsaDecQ8*1567`), and `LowRustIR` eligibility guard `qsa_dec_q8_eligible_1567_ir(n_blocks, bounded_kv_active, has_non_finite)`
- **Hardware Verified**: Dual Blackwell (`NVIDIA RTX PRO 5000 72 GB Blackwell` [`1,792 GB/s`, `96 MiB` L2] + `NVIDIA RTX PRO 4500 32 GB Blackwell` [`672 GB/s`, `48 MiB` L2]), CUDA 13 (`sm_120a` & `sm_121a` cubins)

---

## 1. Architecture & Memory Savings

For `Qwen4-35B-A3B` decode QSA block selection (`>= 64K` context, `n_blocks >= 1024`), each `64`-token indexer key block is quantized into a chunk-64 interleaved `160 B/block` `INT8-g16` layout (`128 B` `q_i8` + `16 B` `8×FP16` group scales + `4 B` upward-rounded `r_eff` bound + `12 B` pad), while full-precision FP16 `idx_block_k` resides in pinned `DEVICEMAP` host memory (`0 B` GPU VRAM) and a single reusable 1-layer GPU staging buffer (`pf_ibk_stage`) keeps prefill at full GDDR7 bandwidth:

- **QSA Indexer GPU VRAM**: `160 B/block` vs `256 B/block` FP16 → **exact `-37.5%`** (`160 × 8 = 256 × 5`, proved in `qsa_q8_layout_and_vram_savings_1567`).
  - `64K` (`10` QSA layers): `40 → 25 MiB`
  - `128K`: `80 → 50 MiB`
  - `256K`: `160 → 100 MiB`
  - `512K`: `320 → 200 MiB`
  - Live `66K` (`max_ctx = 73,728`): `fp16_gpu_bytes = 0 B`, `idx_q8_gpu_bytes = 28.22 MiB` (vs `45.16 MiB` FP16).
- **Exact `0-ULP` Guarantee**: 3-way partition (`Pruned` / `Definite-In` / `Uncertain`) using tight sound upper/lower brackets (`f_tight` and `u_tight = s_prefix | ~s_mask`), 2×-pipelined exact FP16→FP32 rescore on `Uncertain` blocks only, warp-local bitonic ascending Top-512 emission, and Graph-safe fail-closed exact FP16 fallback on overflow or non-finite inputs.

---

## 2. Blackwell `sm_120a` / `sm_121a` SASS Resource Audit (`cuobjdump`)

All 5 new kernels compile cleanly on both `sm_120a` and `sm_121a` with zero register spills, zero local memory, zero `STL/LDL`, zero device calls, and `userSmem <= 64 KiB` (well below the Blackwell `64 KiB → 100 KiB` carveout cliff):

| Kernel (`qsa_index_nvfp4_sm120.cuh`) | `REG` | `STACK` | `LOCAL` | `SHARED` (Total / User) | `STL/LDL` | `CALL` | `odd_ur` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `q4_qsa_q8_bracket_rescore_emit_1567` | `55` | `0` | `0` | `41,136 B` (`40,112 B` user `<= 64 KiB`) | `0` | `0` | `0` |
| `q4_qsa_q8_scan_filter_1567` | `64` | `0` | `0` | `23,072 B` (`22,048 B` user `<= 31 KiB`) | `0` | `0` | `0` |
| `q4_qsa_q8_sample_floor_1567` | `39` | `0` | `0` | `12,576 B` (`11,552 B` user `<= 16 KiB`) | `0` | `0` | `0` |
| `q4_qsa_quant_idx_q8_decode_1567` | `26` | `0` | `0` | `1,024 B` (`0 B` user) | `0` | `0` | `0` |
| `q4_qsa_quant_idx_q8_blocks_1567` | `36` | `0` | `0` | `1,024 B` (`0 B` user) | `0` | `0` | `0` |

---

## 3. Dual-Blackwell 10-Layer Cold-DRAM `N=6` ABBA Benchmark

- **Arm A**: Baseline 100% GPU GDDR7 FP16 `idx_block_k` (`256 B/block`)
- **Arm B1**: GPU `idx_q8` (`160 B/block`, **`-37.5%` VRAM**) + `DEVICEMAP` FP16 `Uncertain`-only rescore
- **Arm B2**: GPU `idx_q8` (`160 B/block`) + VRAM FP16 `Uncertain`-only rescore
- **Parity**: **`100% 0-ULP`** exact Top-512 indices and bit-identical scores across every context length and GPU.

### NVIDIA RTX PRO 5000 72 GB Blackwell (`1,792 GB/s`, `96 MiB` L2)

| Context | Indexer VRAM (`A → B1`) | Pruned % (`def / unc`) | Arm A (FP16) | Arm B1 (`-37.5%` VRAM + DEVICEMAP) | Arm B2 (`idx_q8` + VRAM rescore) | Regime |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| `64K` | `40 → 25 MiB` (`-37.5%`) | `96.22%` (`407 / 176`) | `22.7 µs` | `39.7 µs` | `30.2 µs` | `40 MiB < 96 MiB` L2-resident |
| `128K` | `80 → 50 MiB` (`-37.5%`) | `97.94%` (`431 / 162`) | `30.2 µs` | `42.3 µs` | `33.2 µs` | `80 MiB < 96 MiB` L2-resident |
| `256K` | `160 → 100 MiB` (`-37.5%`) | `98.77%` (`437 / 157`) | `45.8 µs` | `50.4 µs` | **`43.1 µs` (`-5.9%`, `1.06×`, `6/6`)** | Cold GDDR7 spill |
| `512K` | `320 → 200 MiB` (`-37.5%`) | `99.19%` (`442 / 125`) | `78.0 µs` | **`71.8 µs` (`-8.0%`, `1.09×`, `6/6`)** | **`59.5 µs` (`-23.8%`, `1.31×`, `6/6`)** | Cold GDDR7 spill |

### NVIDIA RTX PRO 4500 32 GB Blackwell (`672 GB/s`, `48 MiB` L2)

| Context | Indexer VRAM (`A → B1`) | Arm A (FP16) | Arm B1 (`-37.5%` VRAM + DEVICEMAP) | Arm B2 (`idx_q8` + VRAM rescore) | Regime |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `64K` | `40 → 25 MiB` (`-37.5%`) | `20.5 µs` | `37.4 µs` | `28.4 µs` | `40 MiB < 48 MiB` L2-resident |
| `128K` | `80 → 50 MiB` (`-37.5%`) | `29.6 µs` | `41.3 µs` | `32.6 µs` | L2-warm transition |
| `256K` | `160 → 100 MiB` (`-37.5%`) | `45.4 µs` | `51.4 µs` | `46.1 µs` | Cold GDDR7 spill |
| `512K` | `320 → 200 MiB` (`-37.5%`) | `79.0 µs` | **`72.5 µs` (`-8.2%`, `1.09×`, `6/6`)** | **`61.5 µs` (`-22.2%`, `1.28×`, `6/6`)** | Cold GDDR7 spill |

---

## 4. Live `66K` `Qwen4-35B-A3B` End-to-End Parity, Adversarial Red→Green & Compute Sanitizer

- **Live `66K` `Qwen4-35B-A3B NVFP4` (`max_ctx = 73,728`, non-periodic 32-token decode)**:
  - `RTX PRO 5000 72 GB`: `fp16_gpu = 0 B`, `idx_q8_gpu = 28.22 MiB` (`-37.5%` QSA indexer VRAM), **`100% 0-ULP` greedy tokens & all `248,320` logits exact** (`185.18 ms` vs `160.94 ms` at the `66K` L2-resident boundary).
  - `RTX PRO 4500 32 GB`: `fp16_gpu = 0 B`, `idx_q8_gpu = 28.22 MiB` (`-37.5%` QSA indexer VRAM), **`100% 0-ULP` greedy tokens & all `248,320` logits exact** (`202.11 ms` vs `181.77 ms`).
- **Adversarial & Gate 5 Real Red→Green (`64K`, verified on BOTH GPUs)**:
  - Dense ties (`600` tied blocks), all-equal (fail-closed exact FP16 fallback), all-zeros, and `NaN` / `+Inf` (fail-closed exact FP16 fallback): **`100% 0-ULP` PASS**.
  - Planted fault (`delta_scale = 0.0`): caught exact `Top-512` mismatch (REAL RED) → restored `delta_scale = 1.0` → **`0-ULP` PASS** (GREEN).
- **3-Tool `compute-sanitizer` (`RTX PRO 5000`, `Q4_1567_SAN_ONLY=1`)**:
  - `compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77`: **`ERROR SUMMARY: 0 errors`**
  - `compute-sanitizer --tool synccheck --error-exitcode 77`: **`ERROR SUMMARY: 0 errors`**
  - `compute-sanitizer --tool initcheck --error-exitcode 77`: **`ERROR SUMMARY: 0 errors`**

---

## 5. Reproduction

```bash
# CPU unit + Lean SSOT + LowRustIR differential tests
cargo test -p leansonic-core --test qsa_int8_select_1567

# Physical Blackwell GPU: 64K-512K N=6 ABBA + Adversarial + Red->Green + Live 66K Qwen4 0-ULP
Q4_1567_MODEL=./weights/Qwen4-35B-A3B-NVFP4 \
  cargo test --release -p leansonic-core --test gpu_1567_qsa_int8_exact_select -- --ignored --nocapture

# 3-Tool Compute Sanitizer (memcheck --padding 65536, synccheck, initcheck)
Q4_1567_SAN_ONLY=1 compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77 \
  ./target/release/deps/gpu_1567_qsa_int8_exact_select-* --ignored --nocapture
```
