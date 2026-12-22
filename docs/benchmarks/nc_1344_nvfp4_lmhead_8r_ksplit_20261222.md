# Mistral-5-Nano (`#1344`): 8-Token K-Split NVFP4 LM Head (`24 KiB` SMEM, Optional XOR Swizzle) Empirical Evaluation Receipt

- **Date**: `2026-12-22`
- **Issue**: `#1344` (Astra Lean investigation — share NVFP4 LM Head weights across 8 verify rows by splitting `K = 3072` into two `K_half = 1536` phases reusing `8 * 1536 * 2 = 24 KiB` SMEM, plus separate A/B vs B/C evaluation of `v ^ ((v >> 3) & 1)` XOR bank-conflict swizzle)
- **Lean 4 SSOT**: `spec/LeanSonic/Proofs/NemoChonkVerifyIdxShare1292.lean`
  - Proved `24 KiB` SMEM bound & exact `8`-row tile + `< 8` tail partition (`nc_nvfp4_lmhead_8r_smem_and_partition_1344`), exact 6-superblock visit order equivalence (`nc_nvfp4_lmhead_8r_sb_order_exact_1344`), XOR swizzle self-inverse bijection on `0..192` (`nc_nvfp4_lmhead_8r_xor_bijection_1344`), and `LowRustIR` admissibility guard `nc_nvfp4_lmhead_8r_eligible_1344_ir`.
- **Hardware**:
  - NVIDIA RTX PRO 5000 Blackwell (`72 GB` GDDR7, `GPU 1`, On-VRAM, `B <= 32`)
  - NVIDIA RTX PRO 4500 Blackwell (`32 GB` GDDR7, `GPU 0`, Clock-LFU Offload `290–291/512` + `12t AVX-512`, `B <= 16`)
- **Configuration**: `/models/canonical/nemochonk-nano-95b-a7b-preview`, `LEANSONIC_NC_DENSE_QUANT=nvfp4`, `LEANSONIC_NC_KV_INT8=1`, `LEANSONIC_PATTERN_EXTRAP=1`, `C=1` greedy, `DualSlotReplay`, `ctx=4096`
- **Runtime Toggle**: `LEANSONIC_NC_NVFP4_LMHEAD_8R=0|1|2` (`0` = 4-row baseline **default**, `1` = 8-row K-split `B`, `2` = 8-row K-split + XOR swizzle `C`)

---

## 1. Compiler Resource Budget (`ptxas -v`, `sm_120a`) & Sanitizers

| Kernel | Registers | Stack / Spills | Dynamic SMEM | Extra VRAM | Occupancy (`sm_120a`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `nc_nvfp4_gemv_lmhead_8r_ksplit` (Arm B) | `85` | `0 B / 0` | `24,576 B` (`24 KiB`) | `0 B` | `2 CTAs/SM` (SMEM-bound) |
| `nc_nvfp4_gemv_lmhead_8r_ksplit_xor` (Arm C) | `88` | `0 B / 0` | `24,576 B` (`24 KiB`) | `0 B` | `2 CTAs/SM` (SMEM-bound) |

| Check | Scope | Result |
| :--- | :--- | :---: |
| Exhaustive `0-ULP` FP32 logits (`A == B == C`) | `B = 1..=32` (PRO 5000), `B = 1..=16` (PRO 4500) | **`0 bit diffs` PASS** |
| `compute-sanitizer --tool memcheck --padding 65536` | `nc_nvfp4_gemv_lmhead_8r_ksplit*` (`B=8,9,15,16`) | **`0 errors`** |
| `compute-sanitizer --tool racecheck` | `nc_nvfp4_gemv_lmhead_8r_ksplit*` (`B=8,9,15,16`) | **`0 hazards (0 errors, 0 warnings)`** |
| `compute-sanitizer --tool synccheck` | `nc_nvfp4_gemv_lmhead_8r_ksplit*` (`B=8,9,15,16`) | **`0 errors`** |

---

## 2. CUDA Event LM-Head Microbenchmark (`N=6` Interleaved ABBA)

### RTX PRO 5000 72 GB (`GPU 1`, On-VRAM)

| Width `B` | Arm A `4r` (ms) | Arm B `8r` (ms) | `A -> B` Δ (Wins) | Arm C `8r+XOR` (ms) | `B -> C` Δ (Wins) | Total `A -> C` Δ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B = 8` | `0.830` | `0.720` | `-13.27%` (`6/6`) | **`0.710`** | `-2.62%` (`6/6`) | **`-14.46%`** |
| `B = 16` | `1.703` | `1.462` | `-14.12%` (`6/6`) | **`1.425`** | `-2.56%` (`6/6`) | **`-16.32%`** |
| `B = 24` | `2.559` | `2.198` | `-14.09%` (`6/6`) | **`2.144`** | `-2.47%` (`6/6`) | **`-16.22%`** |
| **`B = 32`** | `3.421` | `2.937` | `-14.16%` (`6/6`) | **`2.859`** | `-2.63%` (`6/6`) | **`-16.43%`** |

### RTX PRO 4500 32 GB (`GPU 0`, Offload)

| Width `B` | Arm A `4r` (ms) | Arm B `8r` (ms) | `A -> B` Δ (Wins) | Arm C `8r+XOR` (ms) | `B -> C` Δ (Wins) | Total `A -> C` Δ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B = 8` | `1.167` | `0.953` | `-18.36%` (`6/6`) | **`0.931`** | `-2.35%` (`6/6`) | **`-20.22%`** |
| **`B = 16`** | `2.355` | `1.915` | `-18.72%` (`6/6`) | **`1.865`** | `-2.09%` (`6/6`) | **`-20.81%`** |

**Micro takeaway**: Both the 8-row K-split (`-14.2%` / `-18.7%`) and the `v ^ ((v >> 3) & 1)` XOR bank-conflict swizzle (additional **`-2.1%` to `-2.6%`**, `36/36` ABBA wins) are real, reproducible Blackwell wins, clearing the `>= 15%` LM-head reduction criterion on both GPUs (`-16.43%` on PRO 5000 `B=32`, `-20.81%` on PRO 4500 `B=16`).

---

## 3. End-to-End `N=6` Interleaved ABBA (`gen = 192`, Fixed Post-Prefill Snapshot)

### RTX PRO 5000 72 GB (`B <= 32`)

| Workload | `A -> B` (tok/s) | `A -> B` Δ (Wins) | `B -> C` Δ (Wins) | Pattern Steps / Acc | `0-ULP` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `repeat_line` | `798.00 -> 808.54` | **`+1.32%` (`6/6`)** | **`+0.18%` (`6/6`)** (~`+1.50%` `A->C`) | `6 / 185` | **`EXACT`** |
| `json_seq` | `461.66 -> 462.93` | `+0.28%` (`6/6`) | `+0.04%` (`6/6`) | `2 / 57` | **`EXACT`** |
| `pat_break` | `347.63 -> 348.02` | `+0.11%` (`6/6`) | `+0.02%` (`5/6`) | `1 / 23` | **`EXACT`** |
| `periodic_csv` | `353.28 -> 353.65` | `+0.10%` (`6/6`) | `+0.00%` (`5/6`) | `1 / 17` | **`EXACT`** |
| `conv_ctrl` | `238.66 -> 238.65` | `-0.00%` (`1/6`) | `+0.01%` (`2/6`) | `0 / 0` | **`EXACT`** |

### RTX PRO 4500 32 GB (`B <= 16`, Clock-LFU Offload)

| Workload | `A -> B` (tok/s) | `A -> B` Δ (Wins) | `B -> C` Δ (Wins) | Pattern Steps / Acc | `0-ULP` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `repeat_line` | `546.80 -> 557.46` | **`+1.95%` (`6/6`)** | **`+0.12%` (`6/6`)** (~`+2.07%` `A->C`) | `12 / 179` | **`EXACT`** |
| `pat_break` | `508.01 -> 517.17` | **`+1.80%` (`6/6`)** | **`+0.15%` (`6/6`)** (~`+1.95%` `A->C`) | `12 / 167` | **`EXACT`** |
| `json_seq` | `355.31 -> 356.83` | `+0.43%` (`6/6`) | `+0.09%` (`6/6`) | `4 / 55` | **`EXACT`** |
| `periodic_csv` | `284.35 -> 284.80` | `+0.16%` (`6/6`) | `+0.00%` (`4/6`) | `2 / 16` | **`EXACT`** |

---

## 4. Verdict: OPT-IN ONLY (Default OFF per `#1344` Adoption Criteria)

- **Passes**: `0-ULP` (`B=1..32`), `0` sanitizer errors (`memcheck`/`racecheck`/`synccheck`), `0 B` extra VRAM, `24 KiB` SMEM, `0` spills, and LM-head micro speedup **`-16.43%` (PRO 5000 `B=32`) / `-20.81%` (PRO 4500 `B=16`)** (both clearing `>= 15%`).
- **Does NOT clear E2E default-enable gate**: Because the 28 MoE + 32 GDP + 8 DSA trunk layers account for ~`88%` of verify step time on `repeat_line`, E2E throughput gain on PRO 5000 `repeat_line` (`~+1.50%`) and the `periodic_csv` / `repeat_line` geometric mean (`+0.80%` PRO 5000, `+1.11%` PRO 4500) fall below `#1344`'s strict **`>= 2.0%` E2E geometric mean** default-enable bar.
- **Decision**: Per `#1344`'s rule (*"未達は既定化しない"*), `LEANSONIC_NC_NVFP4_LMHEAD_8R` defaults to **`0` (OFF)** while preserving the formally verified, sanitizer-clean opt-in (`LEANSONIC_NC_NVFP4_LMHEAD_8R=2` for K-split + XOR) and this empirical receipt.
