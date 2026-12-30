# Dory2.0-4B Multi-Slot (`C = 2..16`) Batched Decode & State Slots in `Dory2ServingBackend` (`#1682`, `2026-12-30`)

## 1. Summary & Ceilings-First Diagnosis

- **Issue**: `#1682` — `Dory2ServingBackend` serialized all concurrent HTTP worker slots on a single `Mutex<Dory2ServeState>` (`C = 1`), holding `C = 16` (`16 × 256 = 4,096` tokens/wave, `K = 4`) on `NVIDIA GeForce RTX 5070 Ti (16 GB)` at `109.84 tok/s` decode (`109.99 tok/s` E2E, `avg_ttft = 17,135.9 ms`).
- **Whole-Model Roofline & Bottleneck Progression**:
  - `Dory2.0-4B` (`Q8_K_XL`, `K = 4` recurrent loops = `124` logical layers) streams `~8.2 GB/step` of Q8 + BF16 weights (`~10.8 ms` at `85%` of `896 GB/s` GDDR7), occupying `4.00 GiB` VRAM and leaving `> 11 GiB` for `16` independent recurrent GDP (`56` target slots), Conv1d (`56` target slots), and `K = 4` PerLoop BF16 GQA KV (`15` target slots × `4,096` tokens = `4.24 GiB` for `15` extra slots, leaving `3.93 GiB` free VRAM).
  - **Arm A (`nosmem` `B <= 16` weight-shared decode + CUDA Graph)**: Reached `517.92 tok/s` decode (`516.45 tok/s` E2E). Nsight Systems profiling (`cuda_gpu_kern_sum`) showed `dory2_q8_dp4a_{gemm,gdp6,gqa3}_b16_1682_f32` accounted for `86.5%` of pure `C = 16` decode step time because `8` warps independently issued `16 ×` uncached global `x_i8`/`x_scale` loads (`192 KiB > 64 KiB` L1 cache on `K = 12,288` `down_proj`).
  - **Arm B (`18 KiB` conflict-free SMEM `x_i8`/`x_scale` tile staging)**: Cooperatively stages `32` Q8 blocks (`1,024` K-elements = `1` warp stride) into separate `sm_x0[16][32]` + `sm_x1[16][32]` + `sm_xs[16][32]` (`18,432 B` user SMEM, `19,456 B` total/CTA → `3 CTAs/SM = 58,368 B <= 64 KiB` SMEM cliff, preserving the full `64 KiB` L1 cache and `100% 0-ULP` reduction order). Pushed `C = 16` decode from **`517.92 → 700.64 tok/s` (`+35.28%`, `6/6` wins)**.
  - **Arm C (Kept: `18 KiB` SMEM + pre-barrier `__ldcs` GDDR7 weight preload)**: Preloads `w0`, `w1`, and `ws` via cache-streaming `__ldcs` into registers (`REG: 80, STACK: 0`) before the cooperative SMEM `x` load + `__syncthreads()` barrier, overlapping GDDR7 DRAM latency with L2→SMEM staging while protecting `x_i8` and KV in the `48 MiB` L2 cache. Pushed `C = 16` decode from **`699.98 → 742.95 tok/s` (`+6.14%`, `6/6` wins)** and E2E to **`738.63 tok/s`** — surpassing `llama.cpp PR #32766` (`725.05 tok/s` decode / `722.60 tok/s` E2E) while maintaining **`100% 0-ULP`** (`C = 1 == C = 16`) bit-exactness.

---

## 2. Formal Verification, SASS & Exact-Size `compute-sanitizer` Gates

- **Gate 1 (Lean 4 SSOT)**: [`spec/LeanSonic/Proofs/Dory2MultiSlotServing1682.lean`](../../spec/LeanSonic/Proofs/Dory2MultiSlotServing1682.lean) (`13,312` theorems across `239` modules, `0 sorry`, `0` custom axioms, `0` faithfulness violations, `135/135` spec-mutation kills, Critical Domain `100.0%` / `0` magic literals, Aeneas `11/11`) proves:
  - Exact target slot counts (`56` Target GDP/Conv slots `0..55`; `15` Target GQA KV slots `0..14`), bijective flat pointer-table non-interference (`seq_slot * 56 + gdp_slot`, `seq_slot * 15 + attn_slot`), and `16 GB` VRAM fit (`15` extra slots @ `4,096` ctx = `4,549,017,600 B`).
  - `LowRustIR`-emitted `dory2_multislot_clamp_seqs_1682_ir`, `64`-aligned `dory2_multislot_ctx_cap_1682_ir`, `dory2_multislot_batch_compatible_1682_ir`, and non-starving `dory2_multislot_defer_long_prefill_1682_ir`.
- **Gate 2b (`sm_120a` & `sm_121a` SASS / PTX Audit)**:
  - All `10` new `#1682` kernels (`dory2_q8_dp4a_{gemm,gdp6,gqa3}_b16_1682_f32` [`REG: 80, STACK: 0, SHARED: 19456`], `dory2_bf16_{linear,state_update_exit}_b16_1682_f32` [`REG: 72/78, STACK: 0`], `dory2_conv1d_silu_multislot_1682_f32` [`REG: 28, STACK: 0`], `dory2_gdp_rect_3h{_192cta,}_multislot_1682_f32` [`REG: 80/146, STACK: 0, SHARED: 1280`], `dory2_kv_write_multislot_1682_bf16` [`REG: 18, STACK: 0`], `dory2_nope_gqa3_splitkv_u4_multislot_1682_f32` [`REG: 90, STACK: 0, SHARED: 3168`]) verified with **`STACK: 0`, `STL/LDL: 0`, `CALL.REL.NOINC: 0`, `LDG.E.[US]8: 0`, `LDGSTS odd-UR: 0`, and `0` PTX CTA-uniformity violations**.
- **Gate 3 (Exact-Size `compute-sanitizer` & Physical `0-ULP` GPU Isolation)**:
  - `compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77`: **`0 errors` (Green)** + **`10/10` planted-fault Red controls caught (`rc = 77` across `fault = 0..9`)**.
  - `test_dory2_gpu_c16_multislot_0ulp_parity_and_isolation_1682`: **`16/16` concurrent slots match `C = 1` Solo `100% 0-ULP`** across mixed `> 512`-token Split-KV & short prompts, mid-flight slot `reset_slot` + `prefill_slot` replacement, and cross-tenant `X-Cache-Salt` isolation.

---

## 3. Physical Blackwell (`RTX 5070 Ti 16 GB`) `N = 6` Interleaved `ABBA` Results

### A. `C = 16` Concurrent HTTP Wave (`16 × 256 = 4,096` Server `usage` Tokens/Wave, `K = 4`, `LEANSONIC_SEQS=16`, `LEANSONIC_CTX=4096`)

| Pair / Arm | Total `usage` Tokens | Wave E2E (`tok/s`) | Wave Decode (`tok/s`) | Avg TTFT (`ms`) | Max TTFT (`ms`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `[01/12]` `A_ctl` (`origin/main`) | 4,096 | 109.98 | 109.83 | 17,094.2 | 34,873.7 |
| `[02/12]` `B_cand` (`#1682` Arm C) | 4,096 | **739.00** | **743.32** | **452.5** | **840.5** |
| `[03/12]` `B_cand` (`#1682` Arm C) | 4,096 | **738.42** | **742.73** | **452.2** | **840.7** |
| `[04/12]` `A_ctl` (`origin/main`) | 4,096 | 109.94 | 109.79 | 17,160.0 | 35,114.0 |
| `[05/12]` `A_ctl` (`origin/main`) | 4,096 | 110.19 | 110.04 | 17,105.2 | 34,796.5 |
| `[06/12]` `B_cand` (`#1682` Arm C) | 4,096 | **737.49** | **741.71** | **456.2** | **844.6** |
| `[07/12]` `B_cand` (`#1682` Arm C) | 4,096 | **737.69** | **741.96** | **451.9** | **840.7** |
| `[08/12]` `A_ctl` (`origin/main`) | 4,096 | 109.99 | 109.84 | 17,111.8 | 34,860.8 |
| `[09/12]` `A_ctl` (`origin/main`) | 4,096 | 110.00 | 109.85 | 17,179.2 | 34,874.5 |
| `[10/12]` `B_cand` (`#1682` Arm C) | 4,096 | **737.31** | **741.60** | **456.4** | **844.5** |
| `[11/12]` `B_cand` (`#1682` Arm C) | 4,096 | **737.73** | **742.14** | **452.5** | **840.4** |
| `[12/12]` `A_ctl` (`origin/main`) | 4,096 | 110.02 | 109.86 | 17,192.5 | 34,867.0 |
| **Median (`A_ctl` → `B_cand`)** | **4,096** | **`109.99 → 737.71 tok/s` (`6.71×`, `+570.7%`, `6/6`)** | **`109.84 → 742.05 tok/s` (`6.76×`, `+575.6%`, `6/6`)** | **`17,135.9 → 452.5 ms` (`37.87×` faster)** | **`34,870.3 → 840.7 ms` (`41.48×` faster)** |

### B. Single-Lever Progression & `C = 1` Solo / `loop_draft` Non-Regression (`N = 6` Interleaved `ABBA`, `K = 4`)

| Workload (`RTX 5070 Ti 16 GB`) | Arm A / Control Median | Arm B / Candidate Median | Delta & Wins | Parity |
| :--- | ---: | ---: | :---: | :---: |
| `C = 16` Step 1: `nosmem` → `18 KiB` SMEM `x`-tile | `517.92 tok/s` dec (`516.45` E2E) | **`700.64 tok/s` dec (`696.99` E2E)** | **`+35.28%` (`6/6` wins)** | `100% 0-ULP` |
| `C = 16` Step 2: `18 KiB` SMEM → `+ __ldcs` weight preload | `699.98 tok/s` dec (`696.33` E2E) | **`742.95 tok/s` dec (`738.63` E2E)** | **`+6.14%` (`6/6` wins)** | `100% 0-ULP` |
| `C = 1` CLI `bench` Solo (`--spec 0`, `256` gen) | `84.30 tok/s` | **`84.30 tok/s`** | **`+0.00%`** | `100% 0-ULP` |
| `C = 1` CLI `bench` Spec (`--spec loop_draft`, `256` gen) | `123.20 tok/s` (`31.36 ms`, `acc_len=3.86`) | **`122.70 tok/s` (`31.50 ms`, `acc_len=3.86`)** | **`-0.41%` (noise)** | `100% 0-ULP` |

---

## 4. Reproduction Commands

```bash
# 1. Physical GPU C=16 vs C=1 0-ULP parity & cross-slot poison isolation test
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
  LEANSONIC_DORY2_GGUF=/models/canonical/dory2.0-4b-q8_k_xl.gguf \
  cargo test --release -p leansonic-core --lib test_dory2_gpu_c16_multislot_0ulp_parity_and_isolation_1682 -- --nocapture

# 2. Launch C=16 multi-slot OpenAI HTTP + SSE server on 16 GB Blackwell
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 LEANSONIC_SEQS=16 LEANSONIC_CTX=4096 \
  ./target/release/leansonic serve --weights /models/canonical/dory2.0-4b-q8_k_xl.gguf --port 8080 --num-loops 4
```
