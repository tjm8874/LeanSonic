# Issue `#1421` — NemoChonk Fixed-Depth MTP Device-Chained Candidate Handoff & 1-Sync Verify Receipt (`2026-12-23`)

## 1. Summary & Default Policy Decision

- **Target**: `NemoChonk-Nano-95B-A7B-Preview` (`Mistral-5-Nano`), full-resident `C=1` greedy native MTP (`tau = 0`, `eff_depth = min(cfg_depth, rem - 1, 3) ∈ {2, 3}`, `used_pattern = false`, dense & effective LM head `NVFP4`, `CertHead` OFF, `INT8` KV, `DualSlotReplay`).
- **Lean 4 SSOT (`spec/LeanSonic/Proofs/NemoChonkMtpGpuChain1421.lean`, `9,970` theorems / `148` modules, `0 sorry`, `0` custom axioms)**:
  - `8` SSOT constants (`NC_MTP_CHAIN_MIN_DEPTH_1421_SSOT = 2`, `MAX_DEPTH = 3`, `MAX_B = 4`, `CANDS_OFFSET_BYTES = 0`, `PREDS_OFFSET_BYTES = 16`, `POS0_OFFSET_BYTES = 32`, `ERR_OFFSET_BYTES = 36`, `PINNED_PAYLOAD_BYTES = 40`).
  - `5` `LowRustIR` functions (`nc_mtp_chain_effective_depth_1421_ir`, `nc_mtp_chain_draft_out_slot_1421_ir`, `nc_mtp_chain_copy_bytes_1421_ir`, `nc_mtp_chain_tok_id_valid_1421_ir`, `nc_mtp_chain_eligible_1421_ir`) + `4` constructive disjointness/slot-flow/sync-reduction/eligibility soundness proofs.
- **CUDA & Runtime (`kernels/nemochonk_sm120.cu`, `crates/leansonic-core/src/nemochonk_gpu/{mtp.rs,mod.rs}`)**:
  - `nc_mtp_concat_norm_chain` (`sm_120a`: `REG: 40`, `STACK: 0`, `LOCAL: 0`, `0` spills) stores `cur_tok` into `prefill_tok_ids_dev[0]` at `step_j == 0` and reads `prefill_tok_ids_dev[step_j]` directly on GPU at `step_j > 0`, clamping any out-of-range ID before embedding dereference while preserving the raw ID in `prefill_tok_ids_dev` so post-verify pinned D2H validation deterministically rejects abnormal IDs as `Err(...)`.
  - Also fixed a pre-existing null-stream vs `CU_STREAM_NON_BLOCKING` `compute_stream` race in `NemoChonkGpuEngine::reset()` (`cuMemsetD32Async` on `compute_stream` + stream drain).
  - **VRAM & Host Memory**: **`+0 B` device VRAM** (`vram_delta = +0 B` across all 13 workloads); **`40 B` logical pinned host payload** (`1 × 4,096 B` OS host page via `cuMemHostAlloc`, pre-poisoned with `0xFF` and guarded by `mtp_chain_pinned_in_flight` per `Strata#10476`).
- **Default Policy (`OPT-IN` via `LEANSONIC_NC_MTP_GPU_CHAIN=1`, default `0`)**:
  - Arm B beat Arm A **`6/6` (`60/60`, `100%`)** AND beat Arm C **`6/6` (`60/60`, `100%`)** across all 10 eligible workloads, confirmed **`1.000` `cuStreamSynchronize` per round** in Nsight Systems (`P=512` and `P=65,536`), and cleared `>= +0.50%` on all `16K` / `64K` workloads (`+0.53%..+0.61%`) and `512` Graph-OFF (`+0.70%`).
  - Because `512` short Graph-ON (`512_conv_d3_g1`) measured **`+0.47%` (`6/6` wins, `B/C +0.32%` `6/6`, `p95 ITL -0.63%`)** — `0.03%` below Issue `#1421`'s strict two-endpoint `>= +0.50%` conjunction (`512` short AND `64K` conv) — `#1421` is shipped **opt-in (`LEANSONIC_NC_MTP_GPU_CHAIN=1`)** by default.

---

## 2. Correctness, `0-ULP` Parity & 4-Tool `compute-sanitizer` Audit

- **Kernel `0-ULP` & OOB Clamp (`gpu_1421_nc_mtp_concat_norm_chain_0ulp_and_oob_guard`)**:
  - `12/12` `(e_first ∈ {0,1} × h_is_bf16 ∈ {0,1} × step_j ∈ {0,1,2})` `0-ULP` exact vs `nc_mtp_concat_norm` + `2/2` OOB token-ID clamp (`tiny_vocab` & `0xFFFF_FFFF`) PASS.
  - `compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77`:
    - Planted-fault red control (`NC_1421_SAN_PLANT_OOB=1`, `+32 B` past exact `16 B` `d_ids`): **`rc = 77` (CAUGHT)**.
    - Clean green `memcheck --padding 65536`: **`0 errors`** (`rc = 0`).
    - `racecheck`: **`0 hazards (0 errors, 0 warnings)`**.
    - `synccheck`: **`0 errors`**.
    - `initcheck`: **`0 errors`**.
- **Real-Weights `RTX PRO 5000 72 GB` `0-ULP` Edge, State & Gate-5 Fault Suite (`NC_1421_SUITE=parity`, `ctx = 66,560`)**:
  - Checked `A/A`, `B/B`, `A/B`, `A/C` across emitted token IDs, stop flags, drafted/accepted counts, both `DualSlotReplay` parities, `4,096 B` `gdp_states[0]`, `4,096 B` `gdp_conv_states[0]`, next greedy token, and `4,096 B` next-step FP32 logits:
    - `rem1_d3` (`len=1`), `rem2_d3` (`len=2`), `rem3_d3_eff2` (`len=3, drafted=1, accepted=1`), `rem4_d3_eff3` (`len=4, drafted=2, accepted=2`), `rem5_d3` (`len=5, drafted=3, accepted=2`): **`0-ULP PASS`**
    - `short_d2_graph_on` (`len=32, drafted=30, accepted=15, swap=5, replay=10`, both parities): **`0-ULP PASS`**
    - `short_d3_graph_on` (`len=48, drafted=62, accepted=25, swap=2, replay=19`) + mid-sequence `EOS STOP` (`len=7`): **`0-ULP PASS`**
    - `short_d3_graph_off` (`len=48, drafted=62, accepted=25`): **`0-ULP PASS`**
    - `cross_2048_d3` (`P=2042 -> 2074`, `len=32, drafted=24, accepted=22, swap=6, replay=2`): **`0-ULP PASS`**
    - `pattern_to_mtp_d3` (`len=64, drafted=61, accepted=61`): **`0-ULP PASS`**
    - `ctx_tail_d3` (`P=66,546..66,559`, `len=13, drafted=13, accepted=7`): **`0-ULP PASS`**
    - `cancel + resume` (`9`-tok cancel -> fresh `24`-tok `0-ULP` exact): **`PASS`**
    - Gate 5 planted OOB candidate IDs (`slot=1, id=262144` & `slot=3, id=0xFFFFFFFF`): deterministically rejected with `Err("MTP GPU chain (#1421): out-of-range candidate token id ...")` without corrupting CUDA context.

---

## 3. Nsight Systems (`nsys`) Timed Decode Window Audit (`gen = 256`, `d = 3`)

Bracketed strictly around the timed `decode_mtp_streaming` window (`[cuEventRecord(ev_start), cuEventRecord(ev_stop)]`, excluding model load, prefill, and warmup):

| Metric (Timed `256`-tok Decode Window) | `P = 512` Arm A | `P = 512` Arm B (`#1421`) | `P = 65,536` Arm A | `P = 65,536` Arm B (`#1421`) |
| :--- | ---: | ---: | ---: | ---: |
| Verify Rounds (`verify_steps`) | `123` | `123` | `101` | `94` |
| **`cuStreamSynchronize` Calls (Total / Per Round)** | `614` (`4.99`/rnd) | **`124` (`1.000`/rnd + `1` exit, `-79.8%`)** | `606` (`6.00`/rnd) | **`95` (`1.000`/rnd + `1` exit, `-83.3%`/rnd)** |
| `cuMemcpyDtoH_v2` (Sync Pageable D2H) | `859` (`6.98`/rnd) | **`0` (`-100%`)** | `707` (`7.00`/rnd) | **`0` (`-100%`)** |
| `cuMemcpyDtoHAsync_v2` (Pinned Async D2H) | `0` | **`246` (`2.00`/rnd, `32 B`/rnd)** | `0` | **`188` (`2.00`/rnd, `32 B`/rnd)** |
| Candidate H2D Copies (`tok_ids`) | `123` (`16 B`/rnd) | **`0` (`0 B`/rnd)** | `101` (`16 B`/rnd) | **`0` (`0 B`/rnd)** |
| Graph `pos0` Async H2D (`4 B`) | `123` | `123` | `0` | `0` |
| GPU Idle Bubble (`gpu_span - gpu_busy`) | `912.03 ms` *(graph opaque)* | **`900.61 ms` (`-11.42 ms`)** | `32.39 ms` (`320.7 µs`/rnd) | **`24.16 ms` (`257.0 µs`/rnd, `-19.9%`/rnd)** |

*(Note: Under `nsys --trace=cuda` without `--cuda-graph-trace=node`, `cuGraphLaunch` internal nodes are not expanded in `CUPTI_ACTIVITY_KIND_KERNEL`; at `P = 65,536` where every kernel is individually traced, per-round GPU idle gap drops from `320.7 µs` to `257.0 µs` [`-19.9%`/round, `-25.4%` total].)*

---

## 4. `RTX PRO 5000 72 GB` `N = 6` 3-Arm Interleaved ABBA (`gen = 256`, `ctx = 66,560`)

Arms: **A** = Legacy (`mode=0`), **C** = Skip `4 B` margin D2H only (`mode=2`), **B** = `#1421` 1-Sync GPU Chain (`mode=1`). All 13 workloads verified `AA == BB == AB == AC` `0-ULP` exact and `vram_delta = +0 B`:

| Workload | Arm A (`tok/s`) | Arm C (`tok/s`, `C/A`) | Arm B (`tok/s`) | `B/A` (`Wins`) | `B/C` (`Wins`) | CUDA Event (`A -> B`) | `p95 ITL` (`A -> B`) | TTFT (`ms`) | `acc / drafted` (`steps`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `512_conv_d3_g1` | `234.63` | `234.99` (`+0.15%`) | **`235.74`** | **`+0.47%` (`6/6`)** | **`+0.32%` (`6/6`)** | `1091.07 -> 1085.94 ms` (`-0.47%`) | `9.207 -> 9.149 ms` (`-0.63%`) | `101.6` | `133 / 360` (`121`) |
| `512_conv_d3_g0` | `226.63` | `227.08` (`+0.20%`) | **`228.22`** | **`+0.70%` (`6/6`)** | **`+0.50%` (`6/6`)** | `1129.59 -> 1121.72 ms` (`-0.70%`) | `9.434 -> 9.302 ms` (`-1.40%`) | `70.2` | `132 / 368` (`123`) |
| `512_conv_d2_g1` | `266.59` | `266.86` (`+0.10%`) | **`267.64`** | **`+0.39%` (`6/6`)** | **`+0.29%` (`6/6`)** | `960.28 -> 956.52 ms` (`-0.39%`) | `7.548 -> 7.517 ms` (`-0.42%`) | `70.4` | `125 / 260` (`130`) |
| `512_json_d3_g1` | `375.29` | `375.77` (`+0.13%`) | **`376.96`** | **`+0.44%` (`6/6`)** | **`+0.32%` (`6/6`)** | `682.13 -> 679.11 ms` (`-0.44%`) | `9.346 -> 9.296 ms` (`-0.54%`) | `73.0` | `180 / 224` (`75`) |
| `16K_conv_d3_g1` | `318.27` | `318.71` (`+0.14%`) | **`320.22`** | **`+0.61%` (`6/6`)** | **`+0.47%` (`6/6`)** | `804.34 -> 799.45 ms` (`-0.61%`) | `10.172 -> 10.072 ms` (`-0.98%`) | `2315.0` | `174 / 242` (`81`) |
| `16K_json_d3_g1` | `353.51` | `353.86` (`+0.10%`) | **`355.54`** | **`+0.57%` (`6/6`)** | **`+0.48%` (`6/6`)** | `724.16 -> 720.03 ms` (`-0.57%`) | `10.022 -> 9.915 ms` (`-1.07%`) | `2292.1` | `181 / 220` (`74`) |
| `64K_conv_d3_g1` | `266.78` | `267.06` (`+0.11%`) | **`268.31`** | **`+0.57%` (`6/6`)** | **`+0.47%` (`6/6`)** | `959.58 -> 954.11 ms` (`-0.57%`) | `10.223 -> 10.093 ms` (`-1.27%`) | `9610.0` | `158 / 286` (`96`) |
| `64K_conv_d3_g0` | `272.28` | `272.57` (`+0.11%`) | **`273.87`** | **`+0.58%` (`6/6`)** | **`+0.47%` (`6/6`)** | `940.21 -> 934.75 ms` (`-0.58%`) | `10.237 -> 10.140 ms` (`-0.95%`) | `9634.6` | `161 / 282` (`94`) |
| `64K_conv_d2_g1` | `280.30` | `280.48` (`+0.07%`) | **`281.78`** | **`+0.53%` (`6/6`)** | **`+0.46%` (`6/6`)** | `913.31 -> 908.49 ms` (`-0.53%`) | `8.453 -> 8.371 ms` (`-0.97%`) | `9628.6` | `143 / 221` (`111`) |
| `64K_json_d3_g1` | `311.58` | `311.81` (`+0.08%`) | **`313.31`** | **`+0.56%` (`6/6`)** | **`+0.48%` (`6/6`)** | `821.62 -> 817.08 ms` (`-0.55%`) | `10.154 -> 10.094 ms` (`-0.59%`) | `9403.4` | `172 / 248` (`83`) |
| `ctrl_512_json_pat1` | `373.16` | `373.65` (`+0.13%`) | `374.84` | `+0.45%` (`6/6`) | `+0.32%` (`6/6`) | `686.03 -> 682.96 ms` (`-0.45%`) | `9.398 -> 9.343 ms` (`-0.59%`) | `73.1` | `180 / 224` (`75`) |
| `ctrl_512_conv_tau35` | `289.37` | `289.42` (`+0.01%`) | `289.40` | `+0.01%` (`5/6`) | `-0.00%` (`3/6`) | `884.66 -> 884.58 ms` (`-0.01%`) | `9.205 -> 9.201 ms` (`-0.04%`) | `71.2` | `124 / 205` (`130`) |
| `ctrl_512_conv_d1` | `282.21` | `282.39` (`+0.07%`) | `282.20` | `-0.00%` (`2/6`) | `-0.07%` (`0/6`) | `907.14 -> 907.14 ms` (`+0.00%`) | `5.911 -> 5.912 ms` (`+0.01%`) | `71.1` | `98 / 156` (`156`) |
| `ctrl_pro4500_offload` (`32 GB`, `291/512`, `gen=128`) | `198.35` | `198.39` (`+0.02%`) | `196.94` | `-0.71%` (`4/6`) | `-0.73%` (`1/6`) | `645.31 -> 650.00 ms` (`+0.73%`) | `13.147 -> 13.135 ms` (`-0.09%`) | `521.9` | `73 / 159` (`53`) |

---

## 5. Reproduction Commands

```bash
# 1. CPU SSOT Red->Green guard test
cargo test -p leansonic-core --lib red_green_1421_nc_mtp_gpu_chain_ssot

# 2. Standalone kernel 0-ULP + OOB clamp + exact-size compute-sanitizer
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77 \
  cargo test --release -p leansonic-core --lib gpu_1421_nc_mtp_concat_norm_chain_0ulp_and_oob_guard -- --ignored --nocapture

# 3. Full real-weights 0-ULP edge/fault audit + N=6 3-Arm ABBA on 72 GB Blackwell
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
  NC_TEST_WEIGHTS_DIR=./weights/nemochonk-nano-95b-a7b-preview \
  LEANSONIC_NC_DENSE_QUANT=nvfp4 LEANSONIC_NC_KV_INT8=1 LEANSONIC_CTX=66560 \
  NC_1421_SUITE=all NC_1421_PAIRS=6 NC_1421_GEN=256 \
  cargo test --release -p leansonic-core --lib gpu_1421_nc_mtp_gpu_chain_real_0ulp_and_abba -- --ignored --nocapture
```
