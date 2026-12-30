# Issue `#1664` (Phase A) — Qwen4-35B-A3B 16 GB Zero-Sync Dual-Tier Hot-Expert VRAM Pool & Two-Phase Non-Blocking Promotion (`2026-12-30`)

## 1. Ceilings-First Diagnosis & Architecture

On a physical 16 GB Consumer Blackwell GPU (`NVIDIA GeForce RTX 5070 Ti 16 GB`, `sm_120a`, `672 GB/s` GDDR7 + `Core i5-14400` DDR5), `Qwen4-35B-A3B Official NVFP4` (`40` layers, `256` experts/layer, `Top-8`, `max_ctx = 16512`, `KV = NVFP4`) previously defaulted to static `27/40 VRAM + 13/40 HostPinned` whole-layer residency:
- The `13` spilled layers retained only `32–37` transient Bevy slots/layer (`702–812 MiB`), whereas an `8`-token `DFlash-2` speculative window (`B = 8`) activates `~35–52` unique experts/layer, causing `43%` cache misses (`~332 MiB/win` synchronous PCIe H2D stalls) AND capping `--spec auto` draft depth to `K <= 3` (`B <= 4`) while disabling full-model 40-layer CUDA Graphs.
- Simply enabling the legacy `40/40` unified cache (`#1191`) raised hit rates to `98.0%–99.3%` (`-85%` PCIe H2D), but introduced `40 × cuEventSynchronize(ev_router)` CPU-GPU stalls (`~6.5–13 ms/step`) across all 40 layers.

**`#1664` Phase A Single-Lever Fix (`spec/LeanSonic/Proofs/Qwen4HotExpertPool1664A.lean`, `13,042` Lean 4 theorems / `233` modules, `0 sorry`, `0` custom axioms)**:
1. **Default 16 GB `C = 1` Unified Pool Admission (`q4_16gb_unified_pool_admit_1664_ir`) & Order-Invariant Headroom (`q4_unified_pool_headroom_mib_1664_ir`)**:
   - Admits `0/40 VRAM + 40/40 HostPinned` paired with a **`6,726–7,143` expert slot (`65.7%–69.8%`, `11.35–12.05 GiB`)** unified 40-layer VRAM pool by default on `16 GB` NVFP4 `C = 1` (`free_vram >= 4 GiB`, `host_avail >= 22 GiB`), while leaving `72 GB` / `32 GB` full-resident (`target_resident == 40`), `FLIST`, multi-slot (`#1660`), and `LEANSONIC_NVFP4_UNIFIED_CACHE=0` untouched.
   - Reserves `[448, 1,392]` MiB order-invariantly so `Q4VerifySnap`, `d_logits_c4`, `Q4PrefillScratch(32)`, and 40-layer CUDA Graphs allocate with `0` OOM whether `Solo 1` or `Spec 1` runs first, and enables `1`-chunk `16K` prefill (`eff_free >= 4 GiB`).
2. **Zero-Sync Device-LUT Dual-Tier NVFP4 Kernels & Full 40-Layer CUDA Graphs (`q4_moe_nvfp4_{up,down}_dual_1664`)**:
   - `q4_moe_nvfp4_up_dual_1664` (`REG:64, STACK:0, SHARED:0`) and `q4_moe_nvfp4_down_dual_1664` (`REG:80, STACK:0, SHARED:0`) resolve `sl = d_slot_lut[l][orig_e]` in CTA-uniform registers: `sl >= 0` reads GDDR7 VRAM slot `sl`; `sl < 0` (`~1.8%–3.5%` cold tail) reads coalesced `256 B` warp `HostPinned` (`DEVICEMAP`) expert `orig_e` with `0` CPU router syncs and **`100% 0-ULP` bit-exact equivalence**.
   - Per-layer routers write directly into `d_window_top8_ids` (`[40, 16, 8]` `i32` = `20 KiB`, `512 B`/layer), enabling full 40-layer `decode_graph_logits`, `verify_graphs[par][2..=16]`, and `rollback_graphs`, and lifting the `K <= 3` `--spec auto` draft cap (`q4_eff_spilled_layers_for_spec_1664_ir`).
3. **Accepted-Only Two-Phase Non-Blocking Async Promotion (`SlotState1664`)**:
   - Only accepted verify rows `[0, acc + 1)` (`q4_accepted_verify_rows_1664_ir`) update `0.85x`-decayed (`218 / 256`) frequencies (`+256` per hit, `+128` hysteresis).
   - Victim slots transition to `InFlightDMA` (`254`) and are unmapped (`lut = -1`) on `compute_stream` BEFORE `ctx.h2d_stream` overwrites them, then retire via non-blocking `cuEventQuery(ev_promo_done)` (`0.000 ms` `compute_stream` stall, formally race-free).

---

## 2. SASS & Exact-Size `compute-sanitizer` Verification (`sm_120a` & `sm_121a`)

- **`cuobjdump -res-usage -sass` (`sm_120a` & `sm_121a`)**:
  - `q4_moe_nvfp4_up_dual_1664`: `REG:64, STACK:0, LOCAL:0` (`0` spills, `0` `STL/LDL`, `0` `CALL.REL.NOINC`, `0` `LDG.E.[US]8`, `0` odd-UR `LDGSTS`).
  - `q4_moe_nvfp4_down_dual_1664`: `REG:80, STACK:0, LOCAL:0` (`0` spills, `0` `STL/LDL`, `0` `CALL.REL.NOINC`, `0` `LDG.E.[US]8`, `0` odd-UR `LDGSTS`).
- **Exact-Size `compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77`**:
  - **Green**: `b = 1` (`2,048` floats `100% 0-ULP`) & `b = 8` (`16,384` floats `100% 0-ULP`) vs single-tier reference, **`ERROR SUMMARY: 0 errors`**.
  - **Planted-Fault Red Control (`PLANT_FAULT_1664A=1`)**: `ERROR SUMMARY: 5213 errors`, **`RED_CONTROL_RC=77`**.

---

## 3. Physical `RTX 5070 Ti 16 GB` `N = 6` Interleaved `ABBA` (`100% 0-ULP` Verified Across All `96` Runs)

Schedule: `A - B - B - A - A - B - B - A - A - B - B - A` (`N = 6` pairs × `8` workloads = `96` runs; **Arm A** = `LEANSONIC_NVFP4_UNIFIED_CACHE=0` static `27/40 VRAM + 13/40 HostPinned`; **Arm B** = `#1664A` default `40/40 HostPinned` + `6,726–7,143`-slot unified hot-expert VRAM pool + zero-sync device-LUT 40-layer CUDA Graphs + background async promotion; `LEANSONIC_KV=nvfp4`, `max_ctx = 16512`).

| Workload (`RTX 5070 Ti 16 GB`) | Arm A Median (`27/40` Static) | Arm B Median (`#1664A` Default) | Warm `7,143`-Slot Steady-State | Speedup (`ABBA` Wins) | Step Latency (`A → B`) | `tok/win` (`A → B`) | Expert Hit Rate (`A → B`) | PCIe H2D / Win (`A → B`) | Parity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`16K Prefill`** (`16,384` tok) | `12,350.63 tok/s` | **`17,829.95 tok/s`** | **`17,964.4 tok/s`** | **`+44.36%` (`6/6`)** | `1,326.57 → 918.90 ms` | `16,384` | — (`1`-chunk) | — | **`0-ULP`** |
| **`Solo 1 conv_128`** (`--spec 0`) | `164.87 tok/s` | **`189.50 tok/s`** | **`192.1 tok/s`** | **`+14.94%` (`6/6`)** | `6.07 → 5.28 ms` | `1.00 → 1.00` | `80.3% → 96.5%` | `34.55 → 19.64 MiB` | **`0-ULP`** |
| **`Solo 1 struct_128`** (`--spec 0`) | `147.89 tok/s` | **`198.07 tok/s`** | **`202.4 tok/s`** | **`+33.93%` (`6/6`)** | `6.76 → 5.05 ms` | `1.00 → 1.00` | `72.0% → 96.8%` | `49.11 → 19.01 MiB` | **`0-ULP`** |
| **`Solo 1 prose_128`** (`--spec 0`) | `167.57 tok/s` | **`198.04 tok/s`** | **`203.7 tok/s`** | **`+18.18%` (`6/6`)** | `5.97 → 5.05 ms` | `1.00 → 1.00` | `81.3% → 97.9%` | `32.75 → 11.54 MiB` | **`0-ULP`** |
| **`Spec 1 conv_256`** (`--spec auto`) | `181.69 tok/s` | **`225.83 tok/s`** | **`234.3 tok/s`** | **`+24.29%` (`6/6`)** | `11.89 → 9.58 ms` | `2.16 → 2.16` | `69.9% → 97.0%` | `106.86 → 17.96 MiB` (`-83.2%`) | **`0-ULP == Solo`** |
| **`Spec 1 struct_256`** (`--spec auto`) | `298.19 tok/s` | **`364.41 tok/s`** | **`394.9 tok/s`** | **`+22.20%` (`6/6`)** | `25.91 → 21.35 ms` | `7.73 → 7.73` | `56.5% → 92.8%` | `331.88 → 54.31 MiB` (`-83.6%`) | **`0-ULP == Solo`** |
| **`Spec 1 prose_256`** (`--spec auto`) | `193.14 tok/s` | **`241.03 tok/s`** | **`250.3 tok/s`** | **`+24.80%` (`6/6`)** | `9.57 → 8.03 ms` | `1.85 → 1.93` | `76.0% → 97.9%` | `70.56 → 13.30 MiB` (`-81.2%`) | **`0-ULP == Solo`** |
| **`Spec 1 struct_1024`** (`--spec auto`) | `286.77 tok/s` | **`588.93 tok/s`** | **`636.3 tok/s`** (`12.46 ms`) | **`+105.37%` / `2.05×` (`6/6`)** | `27.74 → 13.55 ms` | `7.93 → 7.93` | `57.2% → 97.6%` (`98.2%` warm) | `333.54 → 25.47 MiB` (`-92.4%`) | **`0-ULP`** |

## 4. 1-Command Reproduction

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
Q4_TEST_MODEL_DIR=/models/canonical/qwen4-35b-a3b-nvfp4 \
Q4_TEST_DF2_DIR=/models/canonical/qwen4-35b-a3b-dflash2 \
Q4_TEST_FIXTURE_DIR=/models/canonical/qwen4-fixtures \
cargo test --release -p leansonic-core --test gpu_1664a_qwen4_hot_expert_pool -- --ignored --nocapture
```
