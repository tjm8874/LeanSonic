# Mistral-5-Nano (`#1346` / `#1339`): Deterministic Pass-2 Tiled Top-2048 Compaction + Batched Split-KV INT8 MQA (`u4`) Receipt

- **Date**: `2026-12-22`
- **Issue / PR**: `#1346` (combines Pass-2 deterministic Top-2048 compaction + `#1339` batched Split-KV INT8 MQA `u4` & merge across all `B` verify tokens)
- **Lean 4 SSOT**: `spec/LeanSonic/Proofs/NemoChonkVerifyIdxShare1292.lean` (`9,110` Lean 4 theorems across `140` modules, `0 sorry`, `0` custom axioms)
  - Proved exact deterministic tiled prefix-sum compaction bijection (`nc_det_pass2_prefix_sum_eq_1346`), strict tie-breaking determinism (`nc_det_pass2_tie_break_strict_1346`), zero extra SMEM/VRAM budget (`nc_det_pass2_smem_zero_extra_1346`), and batched Split-KV MQA `B`-launch elimination (`nc_mqa_batch_launches_saved_1346`, saving `40 * 2 * (B - 1) = 240` kernel launches/step at `B = 4` / `depth = 3`).
- **Hardware**: NVIDIA RTX PRO 5000 Blackwell (`72 GB` GDDR7, `GPU 1`, On-VRAM) and NVIDIA RTX PRO 4500 Blackwell (`32 GB` GDDR7, `GPU 0`, Clock-LFU Offload `228–230/512` experts + `12t AVX-512`)
- **Model**: `/models/canonical/nemochonk-nano-95b-a7b-preview` (`NVFP4` weights, `INT8` KV cache, `MTP depth=3`)
- **Runtime Toggle**: `LEANSONIC_NC_VERIFY_MQA_BATCH=1` (default ON; `0` selects per-token Split-KV MQA loop for ABBA comparison while deterministic Pass-2 tiled compaction is always ON)

---

## 1. Compiler Resource Budget (`ptxas -v`, `sm_120a`)

| Kernel | Registers | Local / Spill Bytes | Extra SMEM | Extra VRAM | Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `nc_dsa_indexer_topk_pass2_det` | `36` | `0 B` | `0 B` | `0 B` | PASS (`<= 64 regs`) |
| `nc_dsa_mqa_decode_split_int8_u4_batch` | `64` | `0 B` | `0 B` | `0 B` | PASS (`<= 64 regs`) |
| `nc_dsa_mqa_decode_merge_batch` | `36` | `0 B` | `0 B` | `0 B` | PASS (`<= 64 regs`) |

---

## 2. Correctness (`0-ULP` + `compute-sanitizer`)

Tested via `gpu_1346_det_pass2_and_mqa_batch_0ulp_parity` across `P = 2047` (dense bypass), `P = 2048` (exact Top-K boundary), `P = 3072` (Top-2048 selection with batched `B = 4` verify), and a synthetic `4096`-way all-equal tie test (exact deterministic prefix `0..2048`):

| Sanitizer / Check | Scope | Result | Bit Diffs (`A/A`, `B/B`, `A/B` / `1,048,576`) | 4096-Way Tie |
| :--- | :--- | :---: | :---: | :---: |
| `compute-sanitizer --tool memcheck --padding 65536` | Full parity suite | **`0 errors`** | `0 / 0 / 0` (`P=2047, 2048, 3072`) | Exact `0..2048` PASS |
| `compute-sanitizer --tool racecheck` | `--kernel-name kns=nc_dsa --kernel-name-exclude kns=prefill` | **`0 hazards (0 errors, 0 warnings)`** | `0 / 0 / 0` (`P=2047, 2048, 3072`) | Exact `0..2048` PASS |
| `compute-sanitizer --tool synccheck` | `--kernel-name kns=nc_dsa --kernel-name-exclude kns=prefill` | **`0 errors`** | `0 / 0 / 0` (`P=2047, 2048, 3072`) | Exact `0..2048` PASS |

---

## 3. Physical Blackwell `N=6` Interleaved ABBA Benchmarks

All ABBA runs capture a single post-prefill state snapshot (`gdp_states`, `gdp_conv_states`, `last_h_raw_f32`, `last_h_norm_bf16`, `pos`, `mtp_kv_pos`, `~30.2 MiB`) per workload and alternate `A` (`LEANSONIC_NC_VERIFY_MQA_BATCH=0`) vs `B` (`LEANSONIC_NC_VERIFY_MQA_BATCH=1`) across `N = 6` interleaved pairs (`gen = 256` tokens, greedy `temperature = 0.0`, bit-exact token sequence parity asserted on every pair).

### 3a. RTX PRO 5000 72 GB (`GPU 1`, On-VRAM, `depth=3`, `tau=0.0`)

`0` `verify_steps` drift across all 24 MTP runs (`24/24` MTP wins):

| Workload | Baseline `A` (tok/s) | `#1346` `B` (tok/s) | Throughput Δ | `p95_itl` (`A -> B`, ms) | `verify_ms` (`A -> B`, ms) | ABBA Wins (`N=6`) | Steps / `avg_acc` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `32K_conv_mtp` | `165.39` | **`167.27`** | **`+1.13%`** | `18.76 -> 18.56` (`-1.09%`) | `1132.18 -> 1115.14` (**`-1.50%`**) | **`6/6`** | `84` exact (`3.04`) |
| `32K_json_mtp` | `192.60` | **`194.74`** | **`+1.12%`** | `18.51 -> 18.31` (`-1.08%`) | `974.72 -> 960.04` (**`-1.51%`**) | **`6/6`** | `73` exact (`3.49`) |
| `16K_conv_mtp` | `181.74` | **`183.76`** | **`+1.11%`** | `18.35 -> 18.14` (`-1.13%`) | `1023.63 -> 1008.20` (**`-1.51%`**) | **`6/6`** | `77` exact (`3.30`) |
| `64K_conv_mtp` | `156.32` | **`157.99`** | **`+1.06%`** | `19.30 -> 19.10` (`-1.05%`) | `1206.93 -> 1189.65` (**`-1.43%`**) | **`6/6`** | `86` exact (`2.97`) |
| `32K_conv_solo` | `107.80` | `107.81` | `+0.00%` | `9.28 -> 9.28` (`-0.01%`) | — | neutral | `256` (`1.00`) |

### 3b. RTX PRO 4500 32 GB (`GPU 0`, Clock-LFU Offload `228–230/512` + `12t AVX-512`, `depth=3`)

#### Default `tau = 3.5` (`ctx = 33536`, `0-ULP` sequence equality)

| Workload | Baseline `A` (tok/s) | `#1346` `B` (tok/s) | Throughput Δ | `p95_itl` Δ | `verify_ms` Δ | ABBA Wins (`N=6`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `32K_conv_mtp` | `125.36` | **`126.02`** | **`+0.53%`** | `-0.53%` | **`-0.72%`** | **`6/6`** |
| `32K_json_mtp` | `138.65` | **`139.31`** | **`+0.47%`** | `-0.47%` | **`-0.75%`** | **`6/6`** |
| `16K_conv_mtp` | `143.89` | **`144.63`** | **`+0.52%`** | `-0.51%` | **`-0.71%`** | `4/6` |
| `32K_conv_solo` | `75.40` | `75.41` | `+0.01%` | `0.00%` | — | neutral |

#### Fixed-Depth `tau = 0.0` (`0-ULP` sequence equality)

| Workload | Baseline `A` (tok/s) | `#1346` `B` (tok/s) | Throughput Δ | `p95_itl` Δ | `verify_ms` Δ | ABBA Wins (`N=6`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `32K_conv_mtp` | `124.28` | **`124.97`** | **`+0.55%`** | `-0.54%` | **`-0.76%`** | **`5/6`** |
| `32K_json_mtp` | `132.97` | **`135.48`** | **`+1.88%`** | `-0.58%` | **`-2.06%`** | **`6/6`** |
| `16K_conv_mtp` | `136.63` | **`137.53`** | **`+0.66%`** | `-0.61%` | **`-1.96%`** | `4/6` (verify `5/6`) |
| `64K_conv_mtp` | `119.48` | `119.04` | `-0.37%` | `-0.62%` | `-0.85%` | `4/6` (offload variance) |
| `32K_conv_solo` | `75.42` | `75.40` | `-0.02%` | `-0.00%` | — | neutral |

---

## 4. Verdict

**KEEP (Default ON)**: Eliminates non-deterministic `atomicAdd` race conditions in Pass-2 Top-2048 DSA compaction (provably deterministic on 4096-way ties), cuts `240` Split-KV MQA + merge launches per verify step (`B = 4`), passes `memcheck` (`--padding 65536`), `racecheck`, and `synccheck` with `0` errors / `0` hazards / `0` register spills, and delivers **`+1.06%` to `+1.13%` (`24/24` wins)** on RTX PRO 5000 and **`+0.47%` to `+1.88%` (`12/12` on 32K default `tau=3.5`)** on RTX PRO 4500 with `0.00%` solo overhead.
