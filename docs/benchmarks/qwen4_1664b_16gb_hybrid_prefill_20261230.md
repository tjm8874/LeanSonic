# Qwen4-35B-A3B 16 GB VMM-Elastic Two-Band Hot-Expert Pool & Dual-Tier Pool-Cooperative `16K` Prefill (`#1664` Phase B, `2026-12-30`)

- **Issue**: `#1664` (Phase B — `Closes #1664`)
- **Model**: `Qwen4-35B-A3B-NVFP4` (`/models/canonical/qwen4-35b-a3b-nvfp4`) + `5L DFlash-2` (`/models/canonical/qwen4-35b-a3b-dflash2`), `KV = NVFP4`, `max_ctx = 16,512`, `40/40 HostPinned` + Blackwell CUDA VMM-Elastic Two-Band `UnifiedExpertPool`
- **Hardware**: `NVIDIA GeForce RTX 5070 Ti` (`16 GB` GDDR7, `sm_120a`, `70` SMs, PCIe Gen4 x16, exclusive `flock`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`)
- **Formal Verification (Gate 1)**:
  - [`spec/LeanSonic/Proofs/Qwen4HybridPrefill1664B.lean`](../../spec/LeanSonic/Proofs/Qwen4HybridPrefill1664B.lean) — **`13,081` Lean 4 theorems across `234` modules** (`0 sorry`, `0` custom axioms, `0` faithfulness violations, `11` modularity warnings, Aeneas `11/11` refinement theorems PASS).
  - Critical Domain Coverage: **`100.0%`** (`1845/1845` Constants, `1713/1713` Functions, `1923/1923` Decisions, `unv_magic = 0`).
- **SASS & Memory Sanitizer (Gates 2 & 3)**:
  - `q4_pf_moe_nvfp4_up_w4a4_bm64_dual_1664b` (`sm_120a` & `sm_121a`): **`REG: 127, STACK: 0, SHARED: 3,072 B, LOCAL: 0, STL/LDL: 0, CALL.REL.NOINC: 0, LDG.E.U8: 0, LDGSTS odd-UR: 0`**.
  - `q4_pf_moe_nvfp4_down_w4a4_bm64_dual_1664b` (`sm_120a` & `sm_121a`): **`REG: 127, STACK: 0, SHARED: 48,128 B, LOCAL: 0, STL/LDL: 0, CALL.REL.NOINC: 0, LDG.E.U8: 0, LDGSTS odd-UR: 0`**.
  - Exact-size `compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77`: **Green `0 errors` (`100% 0-ULP` across 1-term FP8 & 2-term BF16)** + Planted-Fault Red Control (`PLANT_FAULT_1664B=1`) **`RED_CONTROL_RC = 77`**.

---

## 1. Ceilings-First Roofline Analysis (`K_cpu = 0` at `16K` Prefill)

1. **Host-SIMD (`K_cpu > 0`) vs PCIe + Blackwell `W4A4` Tensor Cores at `B = 16,384`**:
   - At `B = 16,384` (`Top-8` over `256` experts -> `M_exp = 512` tokens/expert = `3.221 GFLOPs`/expert), a `16`-thread AVX2/AVX-512 host CPU (`300–2,000 GFLOP/s`) requires `1.61–10.74 ms` for **a single expert**, whereas PCIe Gen4 x16 (`~26.5 GB/s`) + `RTX 5070 Ti` `W4A4` Tensor Cores streams and computes an expert in `~0.068 ms` (`67–158x` faster).
   - Formally proved in `Qwen4HybridPrefill1664B.lean` (`pf_cpu_share_zero_at_16k_all_desktop_cpus_1664b`): `q4_pf_cpu_expert_share_1664b_ir(16384, cpu_gflops, pcie_gbps) == 0` for all `cpu_gflops <= 2,000` and `pcie_gbps >= 8`.
2. **Eliminating the `#1664A` Full-Pool Drop & `100%` PCIe Re-Stream Bottleneck**:
   - In `#1664A`, entering `1`-chunk `16K` prefill dropped the entire `12.04 GiB` `UnifiedExpertPool` (`release_bevy_cache_and_graphs_1664`), leaving `~8.2 GiB` of GDDR7 VRAM unused during prefill (`pf_scratch = 3.05 GiB`, `stager = 0.42 GiB`), streaming all `256` experts/layer (`16.88 GiB` PCIe H2D), and wiping all learned hot-expert frequencies before the next decode turn (`+0.52 s` full re-prewarm penalty).
   - `#1664B` backs `UnifiedExpertPool` with exact `32`-slot (`54 MiB` = `27 × 2 MiB` Blackwell VMM granule, `0 B` rounding waste) elastic CUDA VMM planes, retains Band 0 (`4,800–4,864` slots = `8.10–8.21 GiB`, `46.9%–47.5%` of all experts) resident in GDDR7 VRAM throughout `1`-chunk `16K` prefill (cutting PCIe H2D by `-47%` to `134–136` cold experts/layer via `q4_pf_moe_nvfp4_{up,down}_w4a4_bm64_dual_1664b`), preserves Band 0 across `load_dflash2`, and VMM-regrows Band 1 (`-> 7,136–7,168` slots) in place by descending learned frequency (`select_band1_restore_experts_1664b`) with `O(1)` cached grow-state gating (`0` per-step `cuMemGetInfo_v2` calls).

---

## 2. Physical `RTX 5070 Ti (16 GB)` Interleaved `N = 6` ABBA (`24/24` Wins, `100% 0-ULP`)

- **Cold-Boot First `16K` Prefill** (immediately after `load_from_dir` + `load_dflash2`, `cap_slots = 4,864` Band 0 retained with `0` double-prewarm): **`18,602.71 tok/s` (`880.73 ms`)**, `first_tok = 18725` (`100% 0-ULP`).
- **Symmetric `12`-Slot (`N = 6` per arm) Interleaved `ABBA` (`[A, B, B, A, A, B, B, A, A, B, B, A]`)** starting every slot from full `7,136–7,200`-slot decode residency (`Arm A`: `#1664A` full pool release + `256`-expert stager; `Arm B`: `#1664B` VMM elastic Band-0 retain + Dual-Tier `W4A4` prefill + hot-frequency Band-1 restore):

| Workload (`RTX 5070 Ti 16 GB`, `KV = NVFP4`) | Arm A (`#1664A` Control) | Arm B (`#1664B` Default) | Delta (`ABBA` Wins) | Latency / Step Decomposition | Expert Hit % | Parity |
| :--- | ---: | ---: | :---: | :---: | :---: | :---: |
| **`pf16k_post_decode`** (`7,136`-slot decode → `16K` prefill) | `15,654.49 tok/s` | **`17,781.13 tok/s`** | **`+13.58%` (`6/6` wins)** | `1,046.60 → 921.43 ms` (`-125.17 ms`) | — | **`0-ULP`** |
| **`pf16k_warm`** (`16,384`-tok steady-state `1`-chunk prefill) | `17,696.42 tok/s` | **`18,455.84 tok/s`** *(cold-boot `18,602.71`)* | **`+4.29%` (`6/6` wins)** | `925.84 → 887.74 ms` (`-38.10 ms`) | — | **`0-ULP`** |
| **`solo_struct_128`** (post-`16K`-prefill Solo Decode, `128` tok) | `204.15 tok/s` | **`221.54 tok/s`** | **`+8.52%` (`6/6` wins)** | `4.90 → 4.51 ms/tok` | `96.4% → 97.8%` | **`0-ULP`** |
| **`spec_struct_256`** (post-`16K`-prefill `5L DFlash-2 --spec auto`, `256` tok) | `686.73 tok/s` | **`763.81 tok/s`** | **`+11.23%` (`6/6` wins)** | `11.25 → 10.12 ms/win`, `7.73 == 7.73 tok/win` | `99.0% → 99.7%` | **`0-ULP`** |

---

## 3. 1-Command Reproduction

```bash
# 1. Unit, Lean SSOT & VMM Dual-Tier partition/shrink/grow invariants
cargo test --release -p leansonic-core --test gpu_1664b_qwen4_hybrid_prefill

# 2. Exact-size compute-sanitizer (Green 0 errors + Red Control rc == 77)
TEST_BIN=$(ls -t target/release/deps/gpu_1664b_qwen4_hybrid_prefill-* | grep -v '\.d$' | head -n 1)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
  compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77 -- \
  "$TEST_BIN" gpu_1664b_dual_w4a4_bm64_exact_memcheck_and_0ulp --ignored --nocapture

# 3. Physical 16 GB Blackwell N=6 Interleaved ABBA + Cold-Boot 16K Prefill + 100% 0-ULP
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
  Q4_TEST_MODEL_DIR=/models/canonical/qwen4-35b-a3b-nvfp4 \
  Q4_TEST_DF2_DIR=/models/canonical/qwen4-35b-a3b-dflash2 \
  Q4_TEST_FIXTURE_DIR=/models/canonical/qwen4-fixtures \
  cargo test --release -p leansonic-core --test gpu_1664b_qwen4_hybrid_prefill \
  gpu_1664b_rtx5070ti_abba_16k_prefill_and_decode_nonregression -- --ignored --nocapture
```
