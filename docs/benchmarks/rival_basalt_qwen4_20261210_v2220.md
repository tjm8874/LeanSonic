# `v2.22.0` Rival Benchmark & `nsys` / `cuda_next.py` Bottleneck Analysis (`2026-12-10` UTC)

- **Hardware**: **NVIDIA RTX PRO 5000 72 GB Blackwell** (`sm_120a`, `110` SMs, `96 MiB` L2, `CUDA_DEVICE_ORDER=PCI_BUS_ID`)
- **LeanSonic**: **`v2.22.0`** (`e600153`, `Qwen4-35B-A3B NVFP4` + `DFlash 2`, `PresetB-Q6Q8`, `2,506` Lean 4 theorems, `0-ULP`, `memcheck 0 errors`)
- **Basalt Reference**: `jesdga95/basalt v0.7.2+ (14e0a6c21)` from [`rival_basalt_qwen4_20261209.md`](./rival_basalt_qwen4_20261209.md)

## 1. Rival Benchmark Summary (`Qwen4-35B-A3B NVFP4`)

| Workload | `LeanSonic v2.22.0` | `Basalt 14e0a6c21` | Delta |
| :--- | ---: | ---: | :--- |
| **`16K` Cold Prefill (`INT8` KV, `0-ULP` / `--prefill-dense-nvfp4 auto`)** | `22,825.0` / `24,327.3 tok/s` | `27,106.3 tok/s` | Basalt ahead |
| **`64K` Cold Prefill (`INT8` KV, `--prefill-dense-nvfp4 auto`)** | `23,476.9 tok/s` | `25,338.6 tok/s` | Basalt `+7.9%` |
| **`16K / 64K` Cold Prefill (`NVFP4` KV, `--prefill-dense-nvfp4 auto`)** | **`22,643.6 / 22,006.1 tok/s`** | — (unsupported) | **LeanSonic Exclusive ★** |
| **Short `Solo` (`conv / struct / prose`, `--spec 0`)** | **`276.9 / 275.6 / 276.9 tok/s`** | `261.8 / 265.5 / 265.9 tok/s` | **LeanSonic `+3.8%–5.8%` WIN ★** |
| **`C = 1` `DFlash 2` (`struct / conv / prose`, `gen 256`)** | `977.0 / 359.9 / 342.3 tok/s` | `1,038.6 / 495.0 / 421.7 tok/s` | Basalt ahead |
| **`C = 4` Batched `DFlash 2` (`struct`, `--same-prompt`, `INT8`)** | `1,996.6 tok/s` | `2,144.0` (`pc=0`) / `2,421.8` (`pc=6`) | Basalt ahead |
| **`C = 8` Batched `DFlash 2` (`struct`, `--same-prompt`, `INT8`)** | `2,696.7 tok/s` | `3,460.9` (`pc=0`) / `3,952.6` (`pc=6`) | Basalt ahead |
| **`C = 16` Batched `DFlash 2` (`struct`, `--same-prompt`, `INT8`)** | `3,866.2 tok/s` | `4,040.3` (`pc=0`) / `4,912.6` (`pc=6`) | Basalt `+4.5%` (`pc=0`) |
| **`C = 32` Batched `DFlash 2` (`struct`, `--same-prompt`, `INT8`)** | **`4,825.7 tok/s`** (`150.8/slot`) | `4,553.8` (`pc=0`) / `5,639.9` (`pc=6`) | **LeanSonic `+6.0%` vs `pc=0` ★** |
| **`C = 32` Batched `DFlash 2` (`struct`, `--same-prompt`, `NVFP4`)** | **`4,991.1 tok/s`** (`156.0/slot`) | — (`NVFP4` KV unsupported) | **LeanSonic `+9.6%` vs `pc=0` ★** |
| **`#693` `N=5` ABBA (`--kv nvfp4` `DFlash 2`, Sparse & Dense)** | `C=16 4K`: **`818.9`** (`+8.39%`) · `C=1 64K`: **`859.9`** (`+3.09%`) · `C=32`: **`1,861.8`** (`+1.78%`) | — | **`5/5` ABBA wins across all 3 ★** |

## 2. `nsys` Kernel Breakdown & `cuda_next.py` Top 5 Next Optimization Targets

### A. `16K` Cold Prefill (`INT8` KV, `--prefill-dense-nvfp4 auto`)
1. **`q4_pf_moe_nvfp4_up_w4a4_bm64` (`18.1%`, `126.2 ms`) + `q4_pf_moe_nvfp4_down_w4a4_bm64` (`10.9%`, `75.5 ms`) = `29.0%` (`201.7 ms`)**:
   - Largest single Prefill slice; `BM=128` / deeper pipelining / persistent expert tile scheduling can recover significant throughput.
2. **`q4_pf_fp8_streamk_gemm` (`12.2%`, `84.7 ms`, `SM120_64KB_SMEM_CLIFF` `~101.6 µs/step`)**:
   - Still executes 605 times even under `--prefill-dense-nvfp4 auto` and crosses the `64 KiB` SMEM carveout cliff. Moving remaining projections onto `NVFP4` or `<= 32 KiB/CTA` (`3 CTAs/SM`) is the top Prefill ceiling-shift target.
3. **`q4_pf_hc_norm4_fused_inj` (`8.6%`, `59.9 ms`) + `q4_pf_hc_up_mix4_w8a8` (`4.8%`, `33.5 ms`) = `13.4%` (`93.4 ms`)**:
   - 810 HC launches across 40 layers; fusing `hc_low_reduce4_quant -> hc_up_mix4_w8a8` and reducing 4-stream DRAM traffic yields pure `0-ULP` Prefill gains.
4. **`q4_pf_qsa_flash_attn_2q_sparse_i8` (`9.4%`, `65.6 ms`, `SM120_64KB_SMEM_CLIFF` `~78.7 µs/step`)**:
   - Trimming SMEM below `64 KiB` cliff (`<= 31 KiB/CTA`) restores L1 capacity for sparse QSA blocks.

### B. `C = 1` & `C = 32` Batched `DFlash 2` (`NVFP4` KV)
5. **`q4_ms_gdn_ssm_commit_all_persist` (`10.3%`, `104.4 ms`, `5.80 ms/call` at `C=32`) & Full Batched `DFlash 2` CUDA Graph Capture**:
   - Each 32-slot async GDN commit takes `5.80 ms` on `commit_stream`; widening its persistent CTA budget / vectorizing state updates and capturing remaining non-graphed batched verify/drafter launches (`q4_df2_gemm_sk` `SM120_64KB_SMEM_CLIFF` `~53.2 µs/step`) is the #1 lever to push `C=32` toward `5,500+ tok/s` and close `C=1` `conv`/`prose` gap.
