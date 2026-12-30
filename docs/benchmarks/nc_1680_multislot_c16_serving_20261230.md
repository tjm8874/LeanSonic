# Mistral-5-Nano (`NemoChonk-Nano-95B-A7B`) Multi-Slot (`C = 2..16`) `0-ULP` Batched Serving in `NemoChonkServingBackend` (`#1680`, `2026-12-30`)

## 1. Summary & Ceilings-First Diagnosis

- **Issue**: `#1680` — `NemoChonkServingBackend` serialized all concurrent HTTP worker slots on a single `Mutex<(NemoChonkGpuEngine, NcPrefixCache)>` (`C = 1`), holding `C = 16` (`16 × 256 = 4,096` tokens/wave) on `NVIDIA RTX PRO 5000 Blackwell (72 GB)` at `247.18 tok/s` E2E (`247.06 tok/s` wave decode, `avg_ttft = 7,706.4 ms`, `max_ttft = 15,563.3 ms`).
- **Whole-Model Roofline & Nsight / SASS Progression**:
  - `Mistral-5-Nano` (`NemoChonk-Nano-95B-A7B`, `40` hybrid blocks = `32` GDP SSM + `8` DeepSeek-Sparse-Attention `DSA`, `512` routed NVFP4 experts top-`10` + dense NVFP4 trunk + FP8/CertHead LM head) occupies `48.83 GiB` VRAM in `Nvfp4TrunkFp8Head`. Slot `0` reuses the engine's primary buffers (`+0 B`), while `15` extra sequence slots (`1..15`) at `4,096` INT8 DSA KV context occupy exact `795,279,360 B` (`758.44 MiB`), leaving **`18.93–19.09 GiB` free VRAM** on `72 GB`.
  - At `C = 16`, `16 × 10 = 160` expert activations touch `~115–140` unique experts/layer (`~16.5 GB/step` NVFP4 trunk + active MoE + FP8 head weights, practical `85%` of `1,344 GB/s` GDDR7 ceiling `~1,100 tok/s`).
  - **Arm A (Initial `C = 16` CUDA-Graphed `1`-row/warp `nc_nvfp4_gemv_b16_1680` + `O(N^2)` MoE dedup + `1`-row `W1`/`W2`)**: Reached `500.12 tok/s` E2E (`542.53 tok/s` post-prefill steady decode, `avg_ttft = 628.8 ms`).
  - **Arm B (`nsys` Loop 1 — `O(1)` SMEM MoE dedup + `2`-row/warp `16 KiB` SMEM NVFP4 trunk incl. `K = 768` + conflict-free split-SMEM `__ldcs` `W1`/`W2`)**:
    - Replaced single-lane `O(N^2)` scan in `nc_moe_group_dedup_b16_1680` (`92.75 µs`) with `512`-entry `__shared__ int16_t s_open_grp[512]` `O(1)` lookup (`11.83 µs`, **`7.84×` faster**).
    - Upgraded `nc_nvfp4_gemv_b16_1680` to `2` rows/warp (`16` rows/CTA) with software-pipelined next-tile `__ldcs` weight prefetch, explicit `__fmul_rn`/`__fadd_rn` `0-ULP` epilogue (`0` `FFMA` contraction drift vs `B = 1` solo), and Lean-guarded `K % 256 == 0` coverage (`K = 768` `routed_up_proj` included).
    - Split `nc_moe_nvfp4_w1_dedup_b16_1680` (`s_x0/s_x1[3][48]`) and `nc_moe_nvfp4_w2_dedup_b16_1680` (`s_mid[3][4][128]`, `24,576 B <= 31,744 B` `2 CTAs/SM` cliff) to eliminate 2-way SMEM bank conflicts and preloaded GDDR7 weights via `__ldcs` before `__syncthreads()`. Pushed steady decode from **`542.53 → 822.29 tok/s` (`+51.57%`)** and E2E to **`728.28 tok/s`**.
  - **Arm C (Kept — `cuobjdump -sass` Hoisted `nc_unpack_e2m1x16_h2_1680` + `#pragma unroll 1` Outer Tile Loop + `4`-Row/Half-Warp `W1` & `2`-Row/Warp `W2`)**:
    - SASS inspection revealed `260` `F2FP` (`cvt.rn.f16x2.e2m1x2`) instructions in `nc_nvfp4_gemv_b16_1680` because inline PTX `asm` inside `nc_dot16_e2m1_h2_f32` blocked loop-invariant CSE across `b = 0..15` and `k = 0..2`. Splitting `nc_unpack_e2m1x16_h2_1680` + `nc_dot16_unpacked_h2_f32_1680` cut `F2FP` from **`260 → 20`** (`13×` fewer conversions) while upgrading `W1` to `4` rows/half-warp (`32` rows/CTA) and `W2` to `2` rows/warp (`16` rows/CTA, `REG: 90 <= 128` for `2 CTAs/SM`). Pushed post-prefill steady decode to **`853.12 tok/s` median (`860.72 tok/s` peak)** and `N = 6` `ABBA` E2E median to **`750.09 tok/s` (`3.03×`, `6/6` wins)** at **`100% 0-ULP`**.

---

## 2. Formal Verification, SASS & Exact-Size `compute-sanitizer` Gates

- **Gate 1 (Lean 4 SSOT)**: [`spec/LeanSonic/Proofs/NemoChonkMultiSlotServing1680.lean`](../../spec/LeanSonic/Proofs/NemoChonkMultiSlotServing1680.lean) (`13,352` theorems across `240` modules, `0 sorry`, `0` custom axioms, `0` faithfulness violations, `135/135` spec-mutation kills, Critical Domain `100.0%` / `0` magic literals, Aeneas `11/11`) proves:
  - Per-slot geometry (`32` GDP + `8` DSA = `40` hybrid blocks; `31,653,888 B`/seq GDP+Conv; `5,216 B/tok` INT8 & `10,240 B/tok` BF16 DSA+Indexer KV), bijective flat pointer-table disjointness (`seq_slot * 32 + gdp_idx`, `seq_slot * 8 + dsa_idx`), and `72 GB` VRAM fit (`15` extra slots @ `4,096` INT8 ctx = `795,279,360 B` + `2 GiB` safety reserve `<= 20 GiB`).
  - Blackwell `sm_120` `64 KiB` SMEM carveout cliffs: `ncMoeW2DedupB16SmemBytes1680 = 24,576 <= 31,744 B` (`2 CTAs/SM`, whereas `K = 4` `32,768 B > 31,744 B` drops to `1 CTA/SM`), `ncNvfp4B16SmemBytes1680 = 16,384 <= 20,821 B` (`3 CTAs/SM`), and `160`-group pigeonhole upper bound (`b <= 16 -> u_cnt <= 160`).
  - `LowRustIR`-emitted `nc_multislot_clamp_seqs_1680_ir`, `nc_multislot_gdp_flat_idx_1680_ir`, `nc_multislot_dsa_flat_idx_1680_ir`, `nc_multislot_ctx_cap_1680_ir`, `nc_multislot_defer_long_prefill_1680_ir`, `nc_moe_use_group_dedup_b16_1680_ir`, and `nc_nvfp4_use_b16_smem_1680_ir`.
- **Gate 2b (`sm_120a` & `sm_121a` SASS / PTX Audit)**:
  - All `12` `#1680` multi-slot kernels (`nc_embed_wide_init_multislot_1680` [`REG: 16`], `nc_gdp_conv_silu_multislot_1680` [`REG: 40`], `nc_gdp_householder3_multislot_1680` [`REG: 70, SHARED: 3840`], `nc_dsa_kv_and_idx_k_store_multislot_int8_1680` [`REG: 47, SHARED: 1024`], `nc_dsa_kv_and_idx_k_store_multislot_bf16_1680` [`REG: 40, SHARED: 1024`], `nc_dsa_mqa_decode_split_int8_u4_multislot_1680` [`REG: 56, SHARED: 3072`], `nc_dsa_mqa_decode_split_bf16_u4_multislot_1680` [`REG: 56, SHARED: 3072`], `nc_nvfp4_gemv_b16_1680` [`REG: 80, SHARED: 17408` -> `3 CTAs/SM`], `nc_bf16_gemv_b16_1680` [`REG: 72, SHARED: 9216`], `nc_moe_group_dedup_b16_1680` [`REG: 32, SHARED: 2048`], `nc_moe_nvfp4_w1_dedup_b16_1680` [`REG: 80, SHARED: 5632`], `nc_moe_nvfp4_w2_dedup_b16_1680` [`REG: 90, SHARED: 25600` -> `2 CTAs/SM`]) verified with **`STACK: 0`, `STL/LDL: 0`, `LDG.E.[US]8: 0`, and `0` PTX CTA-uniformity violations**.
- **Gate 3 (Exact-Size `compute-sanitizer` & Physical `0-ULP` GPU Isolation)**:
  - `compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77`: **`0 errors` (Green)** + **`12/12` `0-ULP` kernel parity checks** + **`12/12` planted-fault Red controls caught (`rc = 77` across `fault = 0..11`)**.
  - `test_nc_gpu_c16_multislot_0ulp_parity_and_isolation_1680`: **`16/16` concurrent slots × `20` steps match `C = 1` Solo `100% 0-ULP`**, plus cross-slot poison `reset_slot` isolation and mid-flight slot replacement (`19.09 GiB` free VRAM).
  - Live OpenAI HTTP + SSE E2E check: `origin/main` `C = 1` Solo (`--spec 0`) `256`-token streamed outputs match `#1680` `C = 16` concurrent wave outputs **`100% 0-ULP`** across sampled slots `[0, 5, 11, 15]`, and all `6` `C = 16` `ABBA` candidate waves (`24,576` tokens) are `100%` bit-identical across waves.

---

## 3. Physical Blackwell (`RTX PRO 5000 72 GB`) `N = 6` Interleaved `ABBA` Results

### A. `C = 16` Concurrent HTTP Wave (`16 × 256 = 4,096` Server `usage` Tokens/Wave, `LEANSONIC_SEQS=16`, `LEANSONIC_CTX=4096`, `LEANSONIC_NC_KV_INT8=1`)

| Pair / Arm | Total `usage` Tokens | Wave E2E (`tok/s`) | Wave Decode (`tok/s`) | Post-Prefill Steady Decode (`tok/s`) | Avg TTFT (`ms`) | Max TTFT (`ms`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `[01/12]` `A_ctl` (`origin/main`) | 4,096 | 247.55 | 247.36 | — *(serialized `C = 1`)* | 7,685.7 | 15,492.1 |
| `[02/12]` `B_cand` (`#1680` Arm C) | 4,096 | **757.06** | **759.97** | **860.72** | **629.0** | **670.2** |
| `[03/12]` `B_cand` (`#1680` Arm C) | 4,096 | **754.92** | **757.85** | **858.45** | **631.8** | **673.0** |
| `[04/12]` `A_ctl` (`origin/main`) | 4,096 | 247.19 | 247.01 | — *(serialized `C = 1`)* | 7,727.4 | 15,515.0 |
| `[05/12]` `A_ctl` (`origin/main`) | 4,096 | 247.23 | 247.20 | — *(serialized `C = 1`)* | 7,708.3 | 15,561.5 |
| `[06/12]` `B_cand` (`#1680` Arm C) | 4,096 | **750.87** | **754.06** | **853.96** | **636.0** | **677.2** |
| `[07/12]` `B_cand` (`#1680` Arm C) | 4,096 | **749.22** | **752.32** | **852.28** | **638.5** | **679.9** |
| `[08/12]` `A_ctl` (`origin/main`) | 4,096 | 247.17 | 246.99 | — *(serialized `C = 1`)* | 7,726.6 | 15,565.0 |
| `[09/12]` `A_ctl` (`origin/main`) | 4,096 | 247.12 | 247.10 | — *(serialized `C = 1`)* | 7,677.3 | 15,607.2 |
| `[10/12]` `B_cand` (`#1680` Arm C) | 4,096 | **749.31** | **752.49** | **852.26** | **637.7** | **679.1** |
| `[11/12]` `B_cand` (`#1680` Arm C) | 4,096 | **747.81** | **751.03** | **850.83** | **640.6** | **682.0** |
| `[12/12]` `A_ctl` (`origin/main`) | 4,096 | 247.12 | 246.94 | — *(serialized `C = 1`)* | 7,704.4 | 15,568.3 |
| **Median (`A_ctl` → `B_cand`)** | **4,096** | **`247.18 → 750.09 tok/s` (`3.03×`, `+203.5%`, `6/6`)** | **`247.06 → 753.27 tok/s` (`3.05×`, `+204.9%`, `6/6`)** | **`853.12 tok/s` (peak `860.72`)** | **`7,706.4 → 636.8 ms` (`12.10×` faster)** | **`15,563.3 → 678.2 ms` (`22.95×` faster)** |

### B. Single-Lever Progression & `C = 1` Solo / Speculative Non-Regression (`N = 6` Interleaved `ABBA`)

| Workload (`RTX PRO 5000 72 GB`) | Arm A / Control Median | Arm B / Candidate Median | Delta & Wins | Parity |
| :--- | ---: | ---: | :---: | :---: |
| `C = 16` Step 1: Arm A (`1`-row + `O(N^2)` dedup) → Arm B (`O(1)` dedup + `2`-row `16 KiB` SMEM + `__ldcs`) | `542.53 tok/s` steady (`500.12` E2E) | **`822.29 tok/s` steady (`728.28` E2E)** | **`+51.57%` steady / `+45.62%` E2E** | `100% 0-ULP` |
| `C = 16` Step 2: Arm B → Arm C (hoisted `F2FP` `260 → 20` + `4`-row `W1` / `2`-row `W2`) | `822.29 tok/s` steady (`728.28` E2E) | **`853.12 tok/s` steady (`750.09` E2E; peak `860.72` / `757.06`)** | **`+3.75%` steady / `+3.00%` E2E** | `100% 0-ULP` |
| `C = 1` HTTP `serve` Solo (`--spec 0`, `LEANSONIC_CTX=16384`, `256` gen) | `244.40 tok/s` | **`244.73 tok/s`** | **`+0.14%`** | `100% 0-ULP` |
| `C = 1` HTTP `serve` Speculative (`Native MTP + Wide Suffix`, `LEANSONIC_CTX=16384`, `256` gen) | `266.81 tok/s` | **`267.99 tok/s`** | **`+0.44%`** | `100% 0-ULP` |

---

## 4. Reproduction Commands

```bash
# 1. Physical GPU C=16 vs C=1 0-ULP parity & cross-slot poison isolation test
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 LEANSONIC_NC_KV_INT8=1 \
  NC_MODEL_DIR=/models/canonical/nemochonk-nano-95b-a7b-preview \
  cargo test --release -p leansonic-core --lib test_nc_gpu_c16_multislot_0ulp_parity_and_isolation_1680 -- --nocapture

# 2. Launch C=16 multi-slot OpenAI HTTP + SSE server on 72 GB Blackwell
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 LEANSONIC_SEQS=16 LEANSONIC_CTX=4096 LEANSONIC_NC_KV_INT8=1 \
  ./target/release/leansonic serve --weights /models/canonical/nemochonk-nano-95b-a7b-preview --port 8080
```
