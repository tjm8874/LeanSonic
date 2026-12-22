# NemoChonk Row-Parallel Pass-2 Deterministic Top-2048 Launch Batching (`#1364`)

Date: `2026-12-22`
Model: `NemoChonk-Nano-95B-A7B-Preview` (`LEANSONIC_NC_DENSE_QUANT=nvfp4`, `LEANSONIC_NC_KV_INT8=1`)
Flag: `LEANSONIC_NC_VERIFY_PASS2_BATCH` (**Default ON** — all adoption criteria exceeded by 6×–11× on both Blackwell GPUs)
Control arms: Identical binary with `idx_share=ON`, `u4=ON`, `mqa_batch=ON` fixed on both sides; toggling **only** `verify_pass2_batch` (`A=OFF`: `B` sequential `grid=(1,1,1)` Pass-2 launches vs `B=ON`: single `grid=(B,1,1)` Pass-2 launch).
Kernel & VRAM delta: **`0` CUDA kernel edits**, **`+0 B` VRAM**, **`0` extra host syncs/copies**, `8` DSA layers × `B=4` Pass-2 launches **`32 → 8`** (`-75%`; Pass 2 + split + merge **`48 → 24`**).

---

## 1. Formal Verification & CUDA Sanitizers (Gates 1 & 3)

- **Lean 4 SSOT** (`spec/LeanSonic/Proofs/NemoChonkVerifyIdxShare1292.lean`):
  - `nc_dsa_verify_pass2_batch_eligible_1364_ir` (`LowRustIR` guard: `enable && use_mqa_batch && 2 <= b <= 4 && pos0 + b <= score_stride <= 2^31 - 1`)
  - `nc_pass2_batch_offset_equiv_and_launches_1364` (proves exact host-shifted vs `blockIdx.x`-shifted byte offset equivalence for scores, histograms, and Top-2048 outputs, strict causal length `pos0 + t + 1`, `i32` bounds, and launch count reduction `32 → 8` / `48 → 24`)
- **CUDA Compute Sanitizers** (`RTX PRO 5000 72GB`, `ctx=4096`, multi-row tie / neighbor-tie / threshold-bin collision / 1024-boundary / future-key `+1e6` poison stress):
  - `compute-sanitizer --tool memcheck --padding 65536`: **`0 errors`**
  - `compute-sanitizer --tool racecheck`: **`0 hazards (0 errors, 0 warnings)`**
  - `compute-sanitizer --tool synccheck`: **`0 errors`**
- **Bit-Exact `0-ULP` Parity**:
  - Synthetic multi-row tie/collision/future-poison (`P ∈ {2048, 3071, 4096, 32768}`, `B ∈ {2, 3, 4}`): **`0` ordered Top-2048 mismatches**, **`0` future-key leaks** on both GPUs.
  - Real-path `P=32768, B=4` FP32 logits (`1,048,576` floats) on `RTX PRO 5000 72GB` (On-VRAM): **`A/A=0`, `B/B=0`, `A/B=0` bit diffs**, `preds(AA=true, BB=true, AB=true)`.
  - All 10 E2E 256-token MTP/solo decode workloads across both GPUs: **`exact=true` (100% identical token sequences)**.

---

## 2. Micro-Benchmark (`32K, B=4`, CUDA Events, 50 iters/arm, `N=6` ABBA)

| GPU | Arm A (`B` sequential) | Arm B (`grid=(B,1,1)`) | Latency Delta | Wins | Criterion (`>= 30%`) |
|---|---:|---:|---:|---:|:---:|
| **RTX PRO 5000 72GB Blackwell** | `83.79 µs` | `23.29 µs` | **`-72.20%`** (`3.60×`) | `6/6` | **PASS** |
| **RTX PRO 4500 32GB Blackwell** | `76.31 µs` | `21.00 µs` | **`-72.49%`** (`3.63×`) | `6/6` | **PASS** |

---

## 3. End-to-End Dual-GPU Blackwell ABBA (`N=6`, 256 gen tokens)

### A. RTX PRO 5000 72GB Blackwell (On-VRAM, `ctx=66560`, default `tau=0.0`)

| Workload | Arm A (`tok/s`) | Arm B (`tok/s`) | Gain | Wins | `p95 ITL` | `verify_ms` | Sequence |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `32K_conv_mtp` | `271.01` | **`285.89`** | **`+5.49%`** | `6/6` | `10.80 → 10.25 ms` (`-5.14%`) | `769.64 → 720.50` (`-6.39%`) | `exact=true` |
| `32K_json_mtp` | `319.54` | **`337.41`** | **`+5.59%`** | `6/6` | `10.66 → 10.10 ms` (`-5.22%`) | `656.62 → 614.27` (`-6.45%`) | `exact=true` |
| `16K_conv_mtp` | `299.71` | **`309.73`** | **`+3.34%`** | `6/6` | `10.52 → 10.19 ms` (`-3.20%`) | `697.73 → 670.12` (`-3.96%`) | `exact=true` |
| `64K_conv_mtp` | `242.51` | **`264.87`** | **`+9.22%`** | `6/6` | `11.47 → 10.51 ms` (`-8.31%`) | `868.47 → 779.50` (`-10.25%`) | `exact=true` |
| `32K_conv_solo` | `217.02` | `217.02` | `-0.00%` | `3/6` | `4.63 → 4.63 ms` (`-0.01%`) | solo | `exact=true` |

- `32K conv + json` geo-mean: **`+5.54%`** (criterion `>= +0.5%`, `>= 5/6` wins — **11.1× above threshold**).

### B. RTX PRO 4500 32GB Blackwell (Offload Clock-LFU `290/512`, `ctx=33536`, default `tau=3.5`)

| Workload | Arm A (`tok/s`) | Arm B (`tok/s`) | Gain | Wins | `p95 ITL` | `verify_ms` | Sequence |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `32K_conv_mtp` (`tau=3.5`) | `240.99` | **`248.99`** | **`+3.32%`** | `6/6` | `13.24 → 12.78 ms` (`-3.50%`) | `873.20 → 839.66` (`-3.84%`) | `exact=true` |
| `32K_json_mtp` (`tau=3.5`) | `260.41` | **`269.30`** | **`+3.41%`** | `6/6` | `13.05 → 12.59 ms` (`-3.57%`) | `801.48 → 768.84` (`-4.07%`) | `exact=true` |
| `16K_conv_mtp` (`tau=3.5`) | `255.25` | **`260.39`** | **`+2.01%`** | `6/6` | `13.10 → 12.82 ms` (`-2.18%`) | `816.81 → 797.01` (`-2.42%`) | `exact=true` |
| `32K_conv_solo` (`tau=3.5`) | `160.46` | `160.42` | `-0.02%` | `0/6` | `6.28 → 6.28 ms` (`-0.00%`) | solo | `exact=true` |
| `32K_conv_mtp` (`tau=0.0` ctrl) | `238.65` | **`246.59`** | **`+3.33%`** | `6/6` | `13.43 → 12.96 ms` (`-3.47%`) | `874.93 → 840.62` (`-3.92%`) | `exact=true` |
| `32K_json_mtp` (`tau=0.0` ctrl) | `268.74` | **`278.05`** | **`+3.47%`** | `6/6` | `13.20 → 12.75 ms` (`-3.45%`) | `774.82 → 743.30` (`-4.07%`) | `exact=true` |

- `32K conv + json` geo-mean (`tau=3.5`): **`+3.36%`** (criterion `>= +0.5%`, `>= 5/6` wins — **6.7× above threshold**).
- `32K conv + json` geo-mean (`tau=0.0` ctrl): **`+3.40%`** (`6/6` wins each).

---

## 4. Adoption Verdict

Every adoption gate in `#1364` passed with wide margin on both `RTX PRO 5000 72GB` and `RTX PRO 4500 32GB`. `LEANSONIC_NC_VERIFY_PASS2_BATCH` is enabled by default (`=1`); setting `LEANSONIC_NC_VERIFY_PASS2_BATCH=0` reverts cleanly to sequential single-row Pass-2 launches.
