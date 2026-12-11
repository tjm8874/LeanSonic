# Issue `#731` — Native Blackwell Tensor Core QSA `NVFP4` KV Prefill (`q4_pf_qsa_flash_attn_2q_sparse_fp4`, `2026-12-11` UTC)

- **Flagship Hardware**: **NVIDIA RTX PRO 5000 72 GB Blackwell** (`sm_120a`, `110` SMs, `96 MiB` L2, `300 W`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`)
- **Consumer 16 GB Reference**: **NVIDIA GeForce RTX 5070 Ti 16 GB** (`sm_120a`, `70` SMs)
- **Model**: `Qwen4-35B-A3B NVFP4` (`PresetB-Q6Q8`, `NVFP4` / `INT8` QSA KV)
- **JSON Receipt**: [`qsa_nvfp4_tc_prefill_731_20261211.json`](./qsa_nvfp4_tc_prefill_731_20261211.json)

## 1. Architecture & Kernel Design
- **New Kernel**: `q4_pf_qsa_flash_attn_2q_sparse_fp4` (`kernels/include/qwen4/08_prefill_28k_w8a8_w4a4.cuh`), active for `kv_mode == 2` (`NVFP4` KV) on Blackwell (`sm_120` / `sm_121`) across both dense and sparse QSA prefill paths (kill-switch `LEANSONIC_QSA_FP4_TC=0` for A/B testing).
- **`Q @ K^T` (`8 × QMMA.SF.16832.F32.E4M3.E2M1`)**: Quantizes query tile on-the-fly to `E4M3` per-32-group with `UE8M0` scales, loads XOR-swizzled packed `NVFP4` `sK_raw` directly via `2 × ldmatrix.x4`, unpacks 4-bit `E2M1` nibbles in registers (`(w << 2) & 0x3C3C3C3Cu` / `(w >> 2) & 0x3C3C3C3Cu` + `__byte_perm`), and applies exact `FP16` per-32-group `k_scales` (`0` SMEM unpack, `0` extra barriers).
- **`P @ V` (`16 × HMMA.16816.F32.F16`)**: Absorbs exact per-group `v_scales` directly into `f16x2` `P` (`HMUL2`) and unpacks `sV_raw` in registers via Blackwell hardware `cvt.rn.f16x2.e2m1x2` (`0` SMEM unpack, eliminates scalar `P`-quantization overhead AND improves KLD over legacy `FP16`-unpacked `TC=0`).
- **64 KiB Carveout Occupancy**: `REG: 128`, `STACK: 0`, `SHARED: 15,216 B` (`14,192 B` user SMEM + `1,024 B` driver -> `4 CTAs/SM` inside `64 KiB` carveout with `64 KiB` L1 intact), `LOCAL: 0`, `CALL.REL.NOINC: 0`, `0` odd-UR `LDGSTS`.
- **Nsight Systems (`64K` `NVFP4` KV)**: QSA attention time dropped from `464.39 ms` (`11.61 ms/call`) to **`277.88 ms` (`6.95 ms/call`, `1.67×` faster, `-186.5 ms`)**.
- **Track 1 Audit**: Verified that the `#720` `21.0K / 22.7K` regression was caused by orphaned VRAM contention during `#720` rather than `#719` code regressions; clean baseline `TC=0` is `25,508.5 / 24,183.3 tok/s` (`NVFP4` opt-in) and `27,033.0 / 25,600.2 tok/s` (`INT8` opt-in).

## 2. Gate 4 — `N = 5` Interleaved ABBA (`RTX PRO 5000 72 GB`, `A = TC=0` vs `B = TC=1`)

| Workload (`Qwen4-35B-A3B NVFP4`) | Arm A (`TC=0` Median) | **Arm B (`TC=1` Median)** | **ABBA Delta** | **Wins** | **vs `Basalt v0.7.3`** |
| :--- | ---: | ---: | ---: | :---: | :--- |
| **`16K` `NVFP4` KV (`0-ULP` dense default)** | `23,840.2 tok/s` (`699.49 ms`) | **`25,506.7 tok/s`** (`653.79 ms`) | **`+6.99%`** | **`5/5`** | `5/5` identical SHA-256 |
| **`64K` `NVFP4` KV (`0-ULP` dense default)** | `22,740.1 tok/s` (`2,894.79 ms`) | **`24,393.2 tok/s`** (`2,698.62 ms`) | **`+7.27%`** | **`5/5`** | `5/5` identical SHA-256 |
| **`16K` `NVFP4` KV (`--prefill-dense-nvfp4 auto`)** | `25,508.5 tok/s` (`653.74 ms`) | **`27,395.8 tok/s`** (`608.71 ms`) | **`+7.40%`** | **`5/5`** | **`+3.01%` WIN ★** (`26,596`, also > Basalt `INT8` `27,160`) |
| **`64K` `NVFP4` KV (`--prefill-dense-nvfp4 auto`)** | `24,183.3 tok/s` (`2,722.04 ms`) | **`26,080.0 tok/s`** (`2,524.08 ms`) | **`+7.84%`** | **`5/5`** | **`+2.73%` WIN ★** (`25,388`) |
| **`C = 1` Solo Decode (`NVFP4` KV, `struct`, `gen=256`)** | `275.7 tok/s` | **`275.7 tok/s`** | `0.00%` | — | Non-regression PASS (`0-ULP`) |
| **`C = 1` `DFlash 2` (`NVFP4` KV, `struct`, `gen=256`)** | `1,003.5 tok/s` | **`1,005.9 tok/s`** (`94.5%` acc) | `+0.24%` | — | Non-regression PASS (`0-ULP`) |

## 3. Gate 5 — `RTX 5070 Ti 16 GB` (`Official NVFP4`, `26/40 VRAM + 14/40 HostPinned`, `0 OOM`)

| Mode (`16K` Cold Prefill, `NVFP4` KV, `13.71/15.47 GiB` VRAM) | `TC=0` (`run 0 / run 1`) | **`TC=1` (`run 0 / run 1`)** | **Delta** | **Solo Decode (`run 1`)** |
| :--- | ---: | ---: | ---: | ---: |
| **`0-ULP` default** | `5,389.8 / 5,424.2 tok/s` | **`5,509.1 / 5,541.1 tok/s`** | **`+2.21% / +2.16%`** | `189.8 tok/s` (`0 OOM`) |
| **`--prefill-dense-nvfp4 auto`** | `5,476.2 / 5,510.5 tok/s` | **`5,574.5 / 5,603.6 tok/s`** | **`+1.80% / +1.69%`** | `198.3 tok/s` (`0 OOM`) |

## 4. Verification Gates
- **Gate 1 (Lean 4)**: `q4_qsa_nvfp4_tc_prefill_731` (`2,617` theorems across `41` modules, `0 sorry`, `0` custom axioms, `SPEC FAITHFULNESS PASS`, `leanchecker` + `con-ron --verified`).
- **Gate 2 (SASS & Sanitizers)**: `REG: 128`, `STACK: 0`, `SHARED: 15216`, `LOCAL: 0`, `QMMA: 8`, `HMMA: 16`, `CALL.REL.NOINC: 0`, `ODD_UR_LDGSTS: 0`; `compute-sanitizer --tool memcheck --padding 65536`: **`0 errors`**; `compute-sanitizer --tool synccheck`: **`0 errors`**.
- **Gate 3 (Parity, KLD & Needle)**:
  - `16K NVFP4` `Solo == DFlash 2 (spec=7)`: **`100% 0-ULP` exact SHA-256 match** (`tokens_sha256=82b45201...`, `final_logits_sha256=8f42c6fc...`).
  - `eval-kld` (`ctx=4608`, `2,303` sparse rows vs `TC=0` decode master): `TC=0` `mean_kld = 0.004830` (`max_kld = 0.965549`, `top1 = 2303/2303`) → `TC=1` **`mean_kld = 0.004263` (`ΔKLD = -0.000568 <= 0.0005`, strictly more accurate)**, `max_kld = 0.584069` (`-39.5%`), **`top1 = 2303/2303 (100.0%)`**.
  - `32K` (`33,399` tok) Needle Recall (`NVFP4` KV `TC=1`): **`PASS`** (`25,415.0 tok/s` prefill, exact needle string recalled).
