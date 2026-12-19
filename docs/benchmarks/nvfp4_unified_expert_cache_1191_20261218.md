# `#1191` — Unified 40-Layer Clock-LFU NVFP4 Expert Cache + 1-Chunk 16K Prefill Receipt (2026-12-18)

## Summary

Adds opt-in **`LEANSONIC_NVFP4_UNIFIED_CACHE=1`** (default `0`, documented in `docs/MIGRATION_v2.md`) with uniform prompt-agnostic load-time pre-warm (**`LEANSONIC_NVFP4_UNIFIED_PREWARM`**, default `1` when unified cache is enabled) for 16 GB spilled `Qwen4-35B-A3B NVFP4` (`~21 GiB` official weights):

- Replaces fixed whole-layer residency (`26/40 VRAM + 14/40 HostPinned`, where 14 spilled layers only get `23–32` slots/layer and thrash on `b=8` verify windows while 26 resident layers hoard cold experts) with a **unified 40-layer clock-LFU expert pool (`6,757–7,288 / 10,240` slots, `66.0%–71.2%`)**.
- Adds optional trailing `const int* __restrict__ slot_lut` to:
  - `q4_vf_moe_nvfp4_up_mxf4_n8` / `q4_vf_moe_nvfp4_down_mxf4_n8` (`kernels/include/qwen4/04_mtp_nvfp4_and_qsa_index.cuh`)
  - `q4_pf_moe_nvfp4_up_w4a4_bm64` / `q4_pf_moe_nvfp4_down_w4a4_bm64` (`kernels/include/qwen4/08_prefill_28k_w8a8_w4a4.cuh`) for `100% 0-ULP` short prefill (`b < 128`).
- Adds per-layer `d_slot_lut` (`40 * 256 * 4 = 40 KiB`) with `UnifiedSlotTable::take_layer_lut_dirty(li, need_lut)` (clearing dirty flags strictly when `d_slot_lut` is uploaded on `!fp32_exact && c >= 2`), avoiding redundant H2D LUT transfers on hits while preventing stale/uninitialized `-1` slot reads across mixed `c == 1` / `c >= 2` sequences.
- Unlocks single-chunk 16K prefill (`cap_b = Q4_PF_MAX_B_72G = 18432`, `next_multiple_of(64)` for `req_b > 8192`) when `eff_free >= 4 GiB` in `ragged_prefill.rs`, skips eager `max_b = 2048` `pf_scratch` pre-allocation in `weights.rs` under unified mode, and extends `prefill.rs:146` reallocation guard so `run 0` streams all 40 layers once (`17.28 GiB`) instead of 4–9 chunks.
- Aligns stale `ResidencyAndArena.lean` `q4Nvfp4ExpertBytes` from `1769480` to `1769484` (matching `BevyScheduler.lean` SSOT).
- Extracts `prefix_state_tests_770.rs` and `prefill_helpers.rs` so `multiseq_verify.rs` (`150,252 B`) and `prefill.rs` (`152,018 B`) remain within the `150 KiB` monolith guard.
- Clean-room work; no external code or crates added.

## Real `RTX 5070 Ti 16 GB` Results (`LEANSONIC_KV=nvfp4`, `PresetB-Q6Q8`)

| Benchmark | Baseline (`UNIFIED_CACHE=0`, `26/40 + 14/40`) | Unified (`UNIFIED_CACHE=1`, `0/40 + 40/40`) | Speedup | `0-ULP` Parity |
|---|---:|---:|---:|---|
| `16K` Cold Prefill (`16,676 tok`, run 0) | `1,633.6 ms` (`10,208 tok/s`) | **`918.99 ms` (`18,146 tok/s`)** (`run 2`: `912.05 ms` / `18,284 tok/s`) | **`1.79×`** | EXACT (`3788a158...`) |
| `16K` + `DFlash2` `gen=128` (run 0) | prefill `2,969.5 ms` + dec `904.2 ms` (`run 1` failed) | prefill **`924.9 ms`** + pw `610 ms` + dec `1,118.8 ms` (`run 1` pass) | **`1.46×` total** (`3.21×` prefill) | EXACT (`6f8fd906...`) |
| `struct` Prefill (`98 tok`, run 1) | `299.16 ms` (`327.6 tok/s`) | **`32.37 ms` (`3,027.4 tok/s`)** | **`9.24×`** | EXACT (`90a0b6dc...`) |
| `prose` Prefill (`19 tok`, run 1) | `130.85 ms` (`145.2 tok/s`) | **`17.71 ms` (`1,072.6 tok/s`)** | **`7.39×`** | EXACT (`3ff0099e...`) |
| `conv` Prefill (`38 tok`, run 1) | `213.86 ms` (`177.7 tok/s`) | **`28.47 ms` (`1,334.6 tok/s`)** | **`7.51×`** | EXACT (`edca9d6d...`) |
| `struct` `DFlash2` `gen=128` (run 0 / run 1) | `229.6 / 239.6 tok/s` (`+4,513` miss/run) | **`549.5 / 771.1 tok/s`** (`+0` miss run 1) | **`2.39× / 3.22×`** | EXACT (`0cf90886...`) |
| `struct` `DFlash2` `gen=512` (run 0 / run 1) | `219.7 / 222.0 tok/s` | **`640.0 / 722.6 tok/s`** | **`2.91× / 3.25×`** | EXACT (`0a0d78f8...`) |
| `prose` `DFlash2` `gen=128` (run 0 / run 1) | `163.3 / 171.5 tok/s` | **`228.6 / 289.6 tok/s`** (`+0` miss run 1) | **`1.40× / 1.69×`** | EXACT (`8ab37688...`) |
| `prose` `DFlash2` `gen=512` (run 0 / run 1) | `167.4 / 170.0 tok/s` | **`249.2 / 273.5 tok/s`** (`+0` miss run 1) | **`1.49× / 1.61×`** | EXACT (`6cbe3c84...`) |
| `conv` `DFlash2` `gen=128` (run 0 / run 1) | `161.1 / 168.5 tok/s` | **`247.2 / 303.0 tok/s`** (`+0` miss run 1) | **`1.53× / 1.80×`** | EXACT (`2e54b95e...`) |
| `conv` `DFlash2` `gen=512` (run 0 / run 1) | `161.0 / 163.1 tok/s` | **`300.7 / 322.4 tok/s`** | **`1.87× / 1.98×`** | EXACT (`a637b87d...`) |
| `struct` `spec=0` `gen=64` (run 0 / run 1) | `158.6 / 175.0 tok/s` | **`188.9 / 217.4 tok/s`** (`+0` miss run 1) | **`1.19× / 1.24×`** | EXACT (`8ff81e44...`) |
| `prose` `spec=0` `gen=64` (run 0 / run 1) | `169.5 / 190.5 tok/s` | **`175.4 / 217.1 tok/s`** (`+0` miss run 1) | **`1.03× / 1.14×`** | EXACT (`63deba37...`) |
| `conv` `spec=0` `gen=64` (run 0 / run 1) | `159.9 / 177.2 tok/s` | **`183.3 / 216.1 tok/s`** (`+0` miss run 1) | **`1.15× / 1.22×`** | EXACT (`ff99fe23...`) |
| `multiseq C=4 spec=0` (4 prompts, 64 tok) | `174.1 tok/s` (`hit=67.0%`, `29.47 GiB` H2D) | **`388.9 tok/s`** (`hit=97.7%`, `7.16 GiB` H2D) | **`2.23×`** (`-75.7%` H2D) | `4/4` `logits_0ulp=true` |
| `multiseq C=4 spec=7` (`DFlash2`, 64 tok) | OOM (`CUDA error 2 in cuMemAlloc_v2`) | **`350.2 tok/s`** (`87.5 tok/s/slot`, `2,875.1 tok/s` pf) | OOM → PASS | `4/4` `logits_0ulp=true` |

Note: `run 0` short prefill includes the one-time uniform `~0.60–0.66s` H2D pre-warm (`LEANSONIC_NVFP4_UNIFIED_PREWARM=1`, opt-out via `0`).

## Correctness, Sanitizer & Resident Regression Checks

- `RTX PRO 5000 72GB` Resident (`40/40 VRAM`, `slot_lut = nullptr`): `prefill_logits_sha256=11c75a1a...`, `0-ULP` identical to emulated `15 GiB` `mode=0` and `mode=1`.
- `RTX PRO 5000 72GB` Emulated `16 GB` (`LEANSONIC_VRAM_BUDGET_MIB=15360`, `UNIFIED_CACHE=1`):
  - `compute-sanitizer --tool memcheck --padding 65536 --error-exitcode=77`: **`ERROR SUMMARY: 0 errors`**.
  - `mode=0` vs `mode=1` (`gen=128`, `DFlash2`): exact `tokens_sha256=76a01d59...`, `final_logits_sha256=1d62c2b4...`, H2D reduced `23.97 GiB → 8.66 GiB (-63.9%)`.
  - Kept opt-in (`LEANSONIC_NVFP4_UNIFIED_CACHE=1`) because slow-PCIe emulated-15 GiB `PREWARM=0` cold `gen=128` ran `15.5` vs `19.6 tok/s`, and short-gen `16K+DFlash2` decode (`38` windows) ran `115.2` vs `141.6 tok/s`.
- Pure CPU unit test `qwen4_gpu::bevy_scheduler::tests::red_green_1191_unified_slot_table_bijection_eviction_and_dirty_lut` verifies exact `slot_of` / `owner_of` / `lut_all` bijection, clock-LFU termination, `pin_epoch` wraparound, fail-closed bounds checks, and `take_layer_lut_dirty(li, false)` preserving dirty flags across `c == 1` steps.

## Bugs Found & Fixed During Verification

1. `ResidencyAndArena.lean:181`: `q4Nvfp4ExpertBytes` stale constant `1769480` → `1769484`.
2. `weights.rs:2203` & `prefill.rs:146`: eager load-time `max_b=2048` `pf_scratch` forced `9`-chunk `6.58s` `run 0` 16K prefill and consumed `~350–550 MiB` from the unified pool; skipping eager alloc under unified mode and tightening the realloc guard yields `919 ms` (`18,146 tok/s`) on `run 0`.
3. `bevy_scheduler.rs:1603`: clearing `layer_lut_dirty[li]` unconditionally before checking `c >= 2 && !fp32_exact` caused `multiseq C=4` to read stale/uninitialized `-1` LUT entries (`CUDA error 700` on `spec=0`, `first_diff=Some(45)` on `spec=7`); fixed via `take_layer_lut_dirty(li, need_lut)`.
