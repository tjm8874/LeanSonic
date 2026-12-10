# RTX 5070 Ti (16 GB) × Qwen4-35B-A3B FLIST 3.0 bpw — 16K Cold Prefill Optimization Receipt (`#716`)

- **Date (UTC)**: `2026-12-10`
- **Hardware**: Physical `NVIDIA GeForce RTX 5070 Ti (16 GB, sm_120a, 70 SMs, 896 GB/s)` (`CUDA_DEVICE_ORDER=PCI_BUS_ID`)
- **Model**: `Qwen4-35B-A3B` FLIST `3.0 bpw` (`40/40 VRAM` Zero-Spill, `PresetA-Q8FP8`, `--kv nvfp4`)
- **Outcome**: **`16K Cold Prefill` `2,681.9 → 8,805.9 tok/s` (`+228.35%` / `3.28×` over `v2.23.0` baseline; `3.96×` over `v2.20.0` `2,225 tok/s`, `5/5` ABBA wins)**, **`4K Cold Prefill` `2,788.1 → 8,813.8 tok/s` (`3.16×`, `5/5` wins, `0-ULP`)**, `Solo` (`161.9 → 161.9 tok/s`, `0.00%`) & `C=4` (`448.3 → 448.0 tok/s`, `MULTISEQ CHECK PASS`) non-regression, `0` OOM, `compute-sanitizer --tool memcheck --padding 65536`: `0 errors`.

## 1. Root-Cause Diagnosis (`nsys` + `cuda_next.py`)

1. **Hardcoded `b = 256` Cap on `< 20 GiB` GPUs (`Q4PrefillScratch::alloc`)**:
   - `Q4PrefillScratch::alloc` hardcoded `max_allowed_b = 256` whenever `total_vram < 20 GiB`, slicing `16K` into **`64` chunks** (`2,560` MoE launches) — forcing `12 GB` FLIST MoE weights to be read & unpacked `64` times (`768 GB` total!) with only `8/64` (`12.5%`) `BM=64` Tensor Core tile fill.
2. **Missed `#578` Hardware `cvt.rn.f16x2.e2m1x2` NVFP4 QSA TC Prefill**:
   - `gdn_qsa.rs` gated NVFP4 QSA TC on `b >= 512`, so `b = 256` silently fell back to the legacy SIMT `q4_pf_qsa_flash_attn_nvfp4` kernel (`715.9 ms` vs `98.5 ms` TC).
3. **Unaligned `BN = 64` 2-Thread Unpack in `q4_pf_moe_flist_up_grouped_tc` (`47.3%` at `b = 2048`)**:
   - Adjacent warp lanes strided `768 B` across FLIST rows, unpacked `64` weights/thread, and consumed `124` regs (`2 CTAs/SM`).

## 2. `cuda_next.py` Track 1 (`LOSSLESS_0ULP`) Trial Ledger

| Lever | Change | Physical `RTX 5070 Ti` `16K` | Verdict |
| :--- | :--- | ---: | :---: |
| Baseline (`v2.23.0`) | `b = 256`, `up BN=64` 2-thr | `2,681.9 tok/s` | BASE |
| Lever 1 | Dynamic `< 20 GiB` `max_allowed_b` (`1024`) + `#578` NVFP4 QSA TC | `6,500.3 tok/s` (`2.42×`) | **KEEP** |
| Lever 2 (trial) | `ld.global.nc` + `uint32_t s_lut[256]` in FLIST unpack | `6,454.5 tok/s` (`-0.7%`) | **REVERT** |
| Lever 2 (`phase_arena`) | `48 KiB/tok` lifetime-disjoint `phase_arena` (`-156 MiB` @ `b=2048`) → `b = 2048` default | `7,902.1 tok/s` (`2.95×`) | **KEEP** |
| Lever 3 (`up BN=32`) | `q4_pf_moe_flist_up_grouped_tc` `BN=32` + 4-thr quarter-group unpack (`REG: 124→74`, `SHARED: 20,736 B`, `3 CTAs/SM`) | **`8,805.9 tok/s` (`3.28×`)** | **KEEP** |
| Lever 4 (trial) | `q4_pf_moe_flist_down_grouped_tc` `BN=32` (`2×` `sA` loads) | `8,380.9 tok/s` (`-4.5%`) | **REVERT** |

## 3. Physical `RTX 5070 Ti 16 GB` `N = 5` Interleaved ABBA Results

| Workload (`FLIST 3.0 bpw`, `40/40 VRAM`) | `A` (`v2.23.0` Base) | `B` (`#716` Cand) | Delta | ABBA Wins | Parity |
| :--- | ---: | ---: | ---: | :---: | :---: |
| **`16K` Cold Prefill (`--kv nvfp4`)** | `2,681.9 tok/s` | **`8,805.9 tok/s`** | **`+228.35%` (`3.28×`)** | **`5/5`** | `0-ULP` vs `#578` TC (`a0fc3781...`) |
| **`4K` Cold Prefill (`--kv nvfp4`)** | `2,788.1 tok/s` | **`8,813.8 tok/s`** | **`+216.12%` (`3.16×`)** | **`5/5`** | **`0-ULP` (`tok_sha_eq=True`)** |
| **`Solo` Decode (`gen 128`)** | `161.9 tok/s` | **`161.9 tok/s`** | `+0.00%` (`1.00×`) | Non-reg | **`0-ULP` (`tok_sha_eq=True`)** |
| **`C=4` Decode (`gen 64`)** | `448.3 tok/s` | **`448.0 tok/s`** | `-0.07%` | Non-reg | **`MULTISEQ CHECK PASS`** |
| **Gate 5 `16K` Prefill → `64`-tok Decode** | — | **`8,812.6` / `150.1 tok/s`** | `40/40 VRAM`, `0` OOM | PASS | `0-ULP` |

## 4. `cuobjdump`, `nsys`, & Sanitizer Evidence

- **`cuobjdump -res-usage` (`sm_120a`)**: `q4_pf_moe_flist_up_grouped_tc`: `REG: 74`, `STACK: 0`, `LOCAL: 0`, `SHARED: 20,736 B` (`3 CTAs/SM` = `62,208 B <= 64 KiB`, `64 KiB` L1 intact), `CALL.REL.NOINC: 0`.
- **`nsys` `q4_pf_moe_flist_up_grouped_tc` (`b=2048`, `320x`)**: `712.52 ms → 523.30 ms` (`-26.6%` / `1.36×` single-kernel speedup).
- **`compute-sanitizer --tool memcheck --padding 65536`**: `ERROR SUMMARY: 0 errors`.
- **Lean 4 Gate 1**: `q4_v2230_flist_up_qtr_bn32_sm120_valid_716` in `spec/LeanSonic/Proofs/Qwen4Dflash2Qsa.lean`.
