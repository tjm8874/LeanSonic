# Issue #1001 — `q4_df2_gemm_sk` Coalesced `float4` Weight-Scale Load (`w_sc64`) & Occupancy Cliff Audit

- **Date**: 2026-12-16
- **Hardware / Model**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`, `110` SMs, `40/40 VRAM`, `Qwen4-35B-A3B Official NVFP4 PresetB-Q6Q8`, 5-layer `DFlash 2 Q8` + `FR-Spec 65,536`, greedy `temp = 0`, `C = 1`)
- **Kernel**: `kernels/qwen4_dflash2_sm120.cu` (`q4_df2_gemm_sk`, `__launch_bounds__(128, 4)`, `13,056 B` static SMEM)
- **Formal Proofs**: `LeanSonic.Proofs.Qwen4Dflash2Qsa.q4_df2_ws4_lane_group_aligned_and_in_bounds_1001`, `q4_df2_ws4_extract_equiv_scalar_1001`, `q4_df2_w_lane_xor_bijection_1001` (`spec/LeanSonic/Proofs/Qwen4Dflash2Qsa.lean`, `0 sorry`)
- **Decision**: **ADOPT Arm C (`float4` coalesced `w_sc64` load)**; **REJECT Arm B (XOR lane permute)** and **Arm BC (B + C)**.

---

## 1. Four-Arm Ablation (`A` vs `B` vs `C` vs `BC`) & SASS Resource Audit

All four arms compiled with `nvcc -O3 -arch=sm_120a`, profiled via `nsys profile --trace=cuda` (`--no-graph` so all `461` uncaptured `q4_df2_gemm_sk` launches are timed individually), and measured end-to-end with CUDA Graph enabled (`N = 10` interleaved ABBA, `conv NVFP4`, `--spec auto`, `--gen 256`):

| Arm | `REG` / `STACK` / `SHARED` (B) | `q4_df2_gemm_sk` Total (`461` calls) | Avg / Med (µs) | Kernel Δ vs A | E2E Median (`N=10` ABBA) | E2E Δ vs A (Wins) | `0-ULP` SHA-256 |
|---|---|---:|---:|---:|---:|---:|---|
| **A (Baseline)** | `66 / 0 / 14,080` | `16.78 ms` | `36.39 / 23.81` | — | `415.75 tok/s` | — | exact |
| **B (XOR tile permute)** | `67 / 0 / 14,080` | `16.86 ms` | `36.57 / 22.62` | `+0.49%` | `415.00` vs `416.10` | `-0.26%` (`0/10`) | exact |
| **C (`float4` `w_sc64` load)** | **`59 / 0 / 14,080`** (`-7` regs) | **`13.31 ms`** | **`28.86 / 15.55`** | **`-20.68%` (`-34.68%` med)** | **`418.70` vs `415.75`** | **`+0.71%` (`10/10`)** | exact |
| **BC (B + C)** | `60 / 0 / 14,080` | `15.06 ms` | `32.67 / 16.16` | `-10.24%` | `416.65` vs `415.65` | `+0.24%` (`10/10`) | exact |

### Microarchitectural Root Cause (`cuobjdump --dump-sass`)
1. **Why Arm C wins (`-20.68%` kernel, `+0.71%` E2E, `95% CI [+0.68%, +0.75%]`, `10/10`)**:
   - Baseline Arm A (`nvcc` `3×` loop unroll: `6` `IMMA.16832.S8.S8`, `11` `LDG.E.128.CONSTANT`, `8` `LDG.E.CONSTANT`) inflated register pressure to **`REG: 66`**, exceeding Blackwell's **`64`-register warp-occupancy cliff** (`65,536` regs/SM).
   - Arm C coalesces 4 consecutive `w_sc64` float scales per row into a single 16-byte `float4` (`LDG.E.128`, guarded by `slice64 > 0 && ((slice64 | cols64 | c0_64) & 3) == 0 && (ws_ptr & 15) == 0`) with static `.x/.y/.z/.w` extraction (zero local array / `STACK: 0`). The compiler emits a clean rolled loop (`2` `LDG.E.128`, `2` `IMMA.16832.S8.S8`) at **`REG: 59` (`-7` regs <= `64`)**, simultaneously eliminating the occupancy cliff and cutting scale loads `4×`.
2. **Why Arm B (`-0.26%`, `0/10`) and Arm BC (`+0.24%`, half of Arm C) are rejected**:
   - Arm B keeps `REG: 67` (> `64`) while adding XOR address arithmetic (`half_flip`) on the hot prefetch path (`+0.49%` kernel time, `0/10` E2E).
   - Combining B with C (Arm BC, `REG: 60`) loses `+1.75 ms` (`+13.2%`) of kernel time relative to Arm C alone (`15.06 ms` vs `13.31 ms`).

---

## 2. Full Control Suite (`N = 5` Interleaved ABBA, Arm A vs Arm C)

Every control workload passed `5/5` unanimous wins with strictly positive `95% CI` and bit-identical token SHA-256 (`0-ULP`):

| Workload (`RTX PRO 5000 72 GB`) | Pairs (`N`) | Arm A (tok/s) | Arm C (tok/s) | Median Δ | Paired `95% CI` | Wins | `0-ULP` SHA-256 |
|---|---:|---:|---:|---:|---|---:|---|
| **Primary: `conv` NVFP4 (`spec=auto`, `gen=256`)** | 10 | 415.75 | **418.70** | **+0.71%** | `[+0.68%, +0.75%]` | **10/10** | exact |
| `conv` NVFP4 (`spec=auto`, `gen=1024`) | 5 | 428.50 | **431.60** | **+0.72%** | `[+0.63%, +0.79%]` | **5/5** | exact |
| `conv` INT8 KV (`spec=auto`, `gen=256`) | 5 | 357.50 | **360.10** | **+0.73%** | `[+0.66%, +0.76%]` | **5/5** | exact |
| `conv` INT8 KV (`spec=7`, `gen=256`) | 5 | 367.40 | **370.60** | **+0.87%** | `[+0.78%, +0.88%]` | **5/5** | exact |
| `prose` NVFP4 (`spec=auto`, `gen=256`) | 5 | 371.00 | **373.40** | **+0.65%** | `[+0.62%, +0.73%]` | **5/5** | exact |
| `struct` NVFP4 (`spec=auto`, `gen=256`) | 5 | 982.70 | **986.30** | **+0.37%** | `[+0.26%, +0.46%]` | **5/5** | exact |

---

## 3. Correctness, Sanitizers & Memory Budget
- **Solo `0-ULP` Parity (`gen = 64`)**: `Solo (--spec 0) == Arm A (--spec auto) == Arm C (--spec auto) == Arm C (--spec 7)` (`SHA-256 = 178b0cad6cb4bd7d4407de91f247f6f4e5f881567cbf01a7761106b1e9a71b31`).
- **`compute-sanitizer` (Arm C, `--no-graph`)**:
  - `memcheck --padding 65536`: **`0 errors`** (`rc = 0`)
  - `racecheck`: **`0 hazards displayed (0 errors, 0 warnings)`**
  - `synccheck`: **`0 errors`** (`rc = 0`)
- **Memory & Resources**: Extra VRAM **`0 B`**, static SMEM **`13,056 B`** (unchanged), `STACK: 0`, `LOCAL: 0`, `0` extra CUDA Graph captures.
- **Note on `ncu`**: Hardware performance counter capture (`ncu`) was unavailable in the unprivileged container environment; SASS instruction mix (`cuobjdump`), register/SMEM resource usage (`REG: 66 -> 59`), and `nsys` per-kernel timing (`-20.68%` total / `-34.68%` median across `461` launches) were audited directly.
