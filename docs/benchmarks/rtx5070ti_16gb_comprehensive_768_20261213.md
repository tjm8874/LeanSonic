# Issue #768 — Physical RTX 5070 Ti (16 GB) Comprehensive Prefill & Decode Acceleration Receipt

- **Date**: `2026-12-13`
- **Issue**: `#768`
- **Base Commit**: `main @ aa3ba95` (`v2.24.0`)
- **Primary Hardware**: Physical `NVIDIA GeForce RTX 5070 Ti (16 GB, 70 SMs, sm_120a)` / Driver `595.99.02` / PCIe Gen4 x16 (`~25 GB/s`)
- **Secondary Verification Hardware**:
  - `NVIDIA RTX PRO 4500 Blackwell (32 GB, 82 SMs, sm_120a)` (full-tracked `16 GB`-budget `memcheck`, `FLIST` `nsys` & `synccheck`)
  - `NVIDIA RTX PRO 5000 72GB Blackwell (72 GB, 110 SMs, sm_120a)` (Gate 5 `>= 24 GiB` non-regression)
- **Target Model**: `Qwen4-35B-A3B` (`Official NVFP4` and `FLIST 3.0 bpw` + `DFlash 2` 5-layer block-diffusion drafter)
- **Lean 4 Formal Verification**: `2,995` theorems across `42` modules (`0 sorry`, `0` custom axioms, `leanchecker` + `con-ron --verified`), adding Theorems 22–23 in `spec/LeanSonic/Proofs/VramAdmission.lean`.

---

## 1. Executive Summary: `5/5` ABBA Wins vs Initial Target Attainment

Per review guidance, statistical `N = 5` Interleaved `ABBA` (`A-B-B-A-A-B-B-A-A-B`) win counts are reported separately from the issue's aspirational target numbers:

| Model / Mode (Physical `RTX 5070 Ti 16 GB`) | Arm A (`aa3ba95`) Median | Arm B (`#768`) Median | Speedup / Delta | ABBA Wins | Target Attainment | Parity / Safety |
|---|---:|---:|---:|---:|---|---|
| **Official NVFP4 `16K` Cold Prefill (default `--kv nvfp4`)** | `4,293.0 tok/s` | **`12,025.4 tok/s`** | **`2.80×` (`+180.1%`)** | **`5/5`** | **MET (`12K+`)** | `STAGE=0 == STAGE=1` `100% 0-ULP` (`d2594a57...`); fixes `prefill.rs:1206` bug |
| **Official NVFP4 `16K` Cold Prefill (`--prefill-dense-nvfp4 auto`)** | `4,500.7 tok/s` | **`12,261.9 tok/s`** | **`2.72×` (`+172.4%`)** | **`5/5`** | **MET (`12K+`)** | `tokens_sha256` exact match (`e6fcca4bf502`) |
| **Official NVFP4 `16K -> 64-tok` Decode (`0 OOM`)** | `128.1 tok/s` (39 slots) | **`145.2 tok/s`** (58 slots) | **`1.13×` (`+13.3%`)** | **`5/5`** | **MET** | `0 OOM`, `MIN_FREE = 210 MiB` |
| **Official NVFP4 `prose` Solo Decode** | `161.7 tok/s` (42 slots) | **`192.5 tok/s`** (59 slots) | **`1.19×` (`+19.0%`)** | **`5/5`** | **MET** | **`100% 0-ULP`** (`7e6efe86c3e6` / `3bd8824a2076`) |
| **Official NVFP4 `prose` `DFlash 2` Decode** | `102.9 tok/s` (8 slots) | **`186.6 tok/s`** (32 slots) | **`1.81×` (`+81.3%`)** | **`5/5`** | **MET** | **`100% 0-ULP == Solo`** (`7e6efe86c3e6` / `3bd8824a2076`) |
| **Official NVFP4 `struct` `DFlash 2` Decode** | `151.1 tok/s` (0% acc bug) | **`222.4 tok/s`** (31 slots, 82.8% acc) | **`1.47×` (`+47.2%`)** | **`5/5`** | **MET** | Fixes `prefill.rs:1206` bug; `tokens_sha256` `Solo == DF2` (`dd13afa9...`) |
| **Official NVFP4 `conv` `DFlash 2` Decode** | `151.4 tok/s` | **`171.8 tok/s`** (36 slots, 59.4% acc) | **`1.13×` (`+13.5%`)** | **`5/5`** | **MET** | **`100% 0-ULP == Solo`** (`4783cfa4...` / `60e0c76e...`) |
| **Official NVFP4 `C=4` MultiSeq (`synth:64`)** | `168.2 tok/s` (`42.1/slot`) | **`380.4 tok/s`** (`95.1/slot`) | **`2.26×` (`+126.2%`)** | `1/1` (`0-ULP`) | **MET** | `MULTISEQ CHECK PASS`; Bevy `14 -> 33` slots, `h2d 16.53 -> 3.34 GiB` (`-79.8%`) |
| **FLIST `3.0 bpw` `40/40 VRAM` + `DFlash 2` (`struct`)** | **OOM (`CUDA error 2`)** | **`450.0 tok/s`** (`411.5` cold) | **Unlocked (`2.51×` vs Solo)** | **`5/5` (`0 OOM`)** | **MET (Zero-Spill DF2)** | `40/40 VRAM + 0/40 HostPinned`, `PEAK = 15,726 MiB`, `MIN_FREE = 116 MiB`, `tokens_sha256 == Solo` (`6845875c9fe3`) |
| **FLIST `3.0 bpw` `40/40 VRAM` + `DFlash 2` (`prose`)** | **OOM (`CUDA error 2`)** | **`247.7 tok/s`** (`225.7` cold) | **Unlocked (`1.41×` vs Solo)** | **`5/5` (`0 OOM`)** | **MET (Zero-Spill DF2)** | `40/40 VRAM`, `PEAK = 15,730 MiB`, `MIN_FREE = 112 MiB`, `tokens_sha256 == Solo` (`d0f561665cfd`) |
| **FLIST `3.0 bpw` `40/40 VRAM` + `DFlash 2` (`conv`)** | **OOM (`CUDA error 2`)** | **`220.4 tok/s`** (`203.9` cold) | **Unlocked (`1.23×` vs Solo)** | **`5/5` (`0 OOM`)** | **MET (Zero-Spill DF2)** | `40/40 VRAM`, `tokens_sha256 == Solo` (`3c974686ce90`) |
| **FLIST `3.0 bpw` `16K -> DFlash 2` (`0 OOM`)** | **OOM** | **`188.5 tok/s`** (32-tok gen) | **Unlocked** | `0 OOM` | **MET** | Continuous `16K -> DFlash 2` `0 OOM` |
| **FLIST `3.0 bpw` Solo Decode (`struct`)** | `163.6 tok/s` | **`179.5 tok/s`** | **`1.10×` (`+9.72%`)** | **`5/5`** | **MET** | **`100% 0-ULP`** (`6845875c9fe3` / `4dc01b186fff`) |
| **FLIST `3.0 bpw` `16K -> 64-tok` Decode** | `152.0 tok/s` | **`164.6 tok/s`** | **`1.08×` (`+8.29%`)** | **`5/5`** | **MET** | **`100% 0-ULP`** (`04b239a03c42` / `0eaa430daa4e`) |
| **FLIST `3.0 bpw` `C=4` MultiSeq (`synth:64`)** | `465.2 tok/s` (`116.3/slot`) | **`477.2 tok/s`** (`119.3/slot`) | **`1.03×` (`+2.58%`)** | **`5/5`** | **MET** | `MULTISEQ CHECK PASS`, **`100% 0-ULP`** |
| **FLIST `3.0 bpw` `16K` Cold Prefill (`100% 0-ULP`)** | `11,716.0 tok/s` | **`11,769.8 tok/s`** | **`1.005×` (`+0.46%`)** | **`5/5`** | **NOT MET (`16K+` aspirational)** | **`100% 0-ULP`** (`d2184fe8...`); `MIN_FREE = 188 MiB`. Physically INT8 TC + per-128-group FMA bound (`22 TOP` MoE Up + `11 TOP` Down) without precision-shifting to FP8. |

---

## 2. VRAM Budget, Resident Layers, Transfer Bytes & Chunk Width (`b`)

Usable VRAM on physical `RTX 5070 Ti`: `15.47 GiB` (`15,842 MiB`).

| Workload | Resident / Spilled MoE | Loaded VRAM | Prefill Chunk `b` (#Chunks for `16,413` tok) | Spilled PCIe Transfer Bytes (`16K`) | Peak Used VRAM | Min Free VRAM |
|---|---:|---:|---:|---:|---:|---:|
| **Official NVFP4 (Arm A `aa3ba95`) `16K`** | `26/40 VRAM` + `14/40 HostPinned` | `13.72 GiB` | `b = 2048` (`9` chunks) | `54.43 GiB` (UVA zero-copy `12.1–13.3 GB/s`) | `~15,400 MiB` | `~440 MiB` |
| **Official NVFP4 (Arm B `#768`) `16K -> Decode`** | `26/40 VRAM` + `14/40 HostPinned` | `13.72 GiB` | `b = 5504` (`3` chunks) | **`18.14 GiB`** (`-66.7%`, async bulk `432 MiB` stager, `~25 GB/s` overlapped) | **`15,632 MiB`** | **`210 MiB`** (`0 OOM`) |
| **Official NVFP4 (Arm B `#768`) `prose` Solo / `DFlash 2`** | `26/40 VRAM` + `14/40 HostPinned` | `13.63 GiB` | `b = 32` (`alloc_for_verify`) | Decode Bevy `59` slots (Solo) / `32` slots (`DF2`, `+4×` vs Arm A `8` slots) | `~15,500 MiB` | `>= 300 MiB` |
| **FLIST `3.0 bpw` (Arm B `#768`) `16K -> Decode`** | **`40/40 VRAM` + `0/40 HostPinned`** | `14.64 GiB` | `b = 3328` (`5` chunks) | **`0 B`** (Zero-Spill) | **`15,654 MiB`** | **`188 MiB`** (`0 OOM`) |
| **FLIST `3.0 bpw` (Arm A `aa3ba95`) + `DFlash 2`** | `40/40 VRAM` | `14.55 GiB` | `b = 2048` (`405 MiB` retained!) | `0 B` | `> 15,842 MiB` | **OOM (`CUDA error 2`)** |
| **FLIST `3.0 bpw` (Arm B `#768`) + `DFlash 2` (`struct`/`prose`)** | **`40/40 VRAM` + `0/40 HostPinned`** | `14.55 GiB` | `b = 128` (`48 MiB`, right-sized) | **`0 B`** (Zero-Spill) | **`15,726–15,730 MiB`** | **`112–116 MiB`** (`0 OOM`) |

---

## 3. Root-Cause `nsys` Bottleneck Decomposition

### Track 1: Official NVFP4 `16K` Cold Prefill (`4,293 -> 12,025 tok/s`, `2.80×`)
- **Baseline `nsys`**: `82.6%` (`3,096.3 ms / 3,750 ms`) of GPU time sat in UVA zero-copy reads (`12.1–13.3 GB/s`) inside `q4_pf_moe_nvfp4_up_w4a4_bm64` (`2,134.1 ms`, max `23.8 ms/layer`) and `q4_pf_moe_nvfp4_down_w4a4_bm64` (`962.3 ms`, max `10.8 ms/layer`).
- **Implemented levers**:
  1. `Q4SpilledPrefillStager` (`432.003 MiB` = `288 MiB` `gate_up` + `144 MiB` `down` in one `DeviceArena`, `434 MiB` 2 MiB-granule rounded): phase-disjoint async `cuMemcpyHtoDAsync_v2` on `ctx.h2d_stream` with strict 2-slot acyclic event DAG (`ev_gu_ready/free`, `ev_dn_ready/free`), dropped at prefill exit (`0 B` decode VRAM).
  2. `nvfp4_compact_16gb` scratch (`BF16 HC` `16 KiB/tok`, compact `x_bf16` `(b * 4 KiB).max(256 * 16 KiB)`, compact `moe_down_out` `38 KiB/tok` FP16 WY / `23 KiB/tok` FP8 WY) unlocking `b = 5504` (`3` chunks vs `9`, `-66.7%` PCIe bytes).
  3. **Bug fix (`prefill.rs:1206` -> `pf_hc_bq_md_flags`)**: On 16 GB `BlockQuant` HC paths where `pf_layer_w8` is `None`, `pf_moe_nvfp4_down_w4a4_bm64` emits FP8 block-32 (`0x800`) when `!loop_on`, whereas `main` passed `0x100` (BF16), corrupting `struct`/`conv`/`16K` outputs and collapsing `DFlash 2` acceptance (`0%` on `struct`). Verified by Real Red->Green unit test `pf_hc_bq_md_flags_matches_fp8_down_output_768`.
- **Post-fix `nsys`**: `q4_pf_moe_nvfp4_up_w4a4_bm64` dropped `2,134.1 -> 108.85 ms` (`19.6×`), `down` dropped `962.3 -> 62.02 ms` (`15.5×`); total GPU compute `786 ms` overlapped with `18.14 GiB` bulk PCIe Gen4 x16 DMA (~`92%` of physical hardware ceiling).

### Track 2: Official NVFP4 Solo / `DFlash 2` / `C=4` Decode (`+19.0%` Solo, `+81.3%` DF2, `2.26×` C=4)
- **Implemented levers**:
  1. Release large `pf_scratch` (`max_b > 128`) on prefill exit + `Q4PrefillScratch::alloc_for_verify` (`b = 32..128`), boosting `BevyRunaheadCache` from `8 -> 32` slots (`prose DF2`), `39 -> 58` slots (`16K -> Decode`), and `14 -> 33` slots (`C=4`, raising Bevy hit rate `61.1% -> 91.0%` and cutting H2D `16.53 -> 3.34 GiB`).
  2. Lower `DFlash 2` `65K` FR-Spec Q4 head auto-unlock threshold to `384 MiB` (`268 -> 64 MiB`, `+204 MiB` VRAM reclaimed -> `+9` Bevy slots/layer and `4×` faster drafting).
  3. Resident Prefix CUDA Graph (`decode_prefix_graph[2]` & `verify_prefix_graphs[2][b]` over `embed + layers 0..resident_layers`), frequency-biased LRU (`slot_hits` with 256-tick decay), async router DtoH prefetch (`prefetch_bevy_router_async` overlapping Shared Expert), and split `gu`/`dn` DMA (`ev_gu_done`/`ev_dn_done`).

### Track 3 & 4: FLIST `3.0 bpw` `40/40 VRAM` Decode, `C=4`, `16K` Prefill & Zero-Spill `DFlash 2`
- **Implemented levers (`100% 0-ULP`, zero precision shift)**:
  1. 4-lane cooperative coalesced `3.0 bpw` decoder `q4_flist_dp4a_group128_qtr_t<kCnt>` (`qmask = 0xFu << (lane & ~3)` warp-safe) in `q4_moe_flist_up_swiglu` (`Grid=(128,8)`, `-19.4%` kernel time) and `q4_moe_flist_down_reduce` (`Grid=(1024,1)`, `-19.7%` kernel time) + enabled `sh_overlap` on FLIST decode -> **`+9.72%` Solo** (`163.6 -> 179.5 tok/s`) and **`+8.29%` `16K -> Decode`** (`152.0 -> 164.6 tok/s`) on RTX 5070 Ti (`+11.7%` on PRO 4500).
  2. Zero-barrier `q4_vf_moe_flist_{up,down}_grouped` (`Grid=(32, slots)`) with `cnt == 1` specialization (`q4_flist_dp4a_group128_t<1>`) + PDL preload -> **`+2.58%` `C=4`** (`465.2 -> 477.2 tok/s`, `5/5` wins).
  3. Long/short-context split FLIST prefill (`q4_pf_moe_flist_up_grouped_tc_2m` 2-M-tile pairing for `b >= 1024`: `-8.2%` kernel time on PRO 4500; `q4_pf_moe_flist_up_grouped_tc` 3 CTAs/SM for `b < 1024`; 4-way `s_lut[4][256]` + PDL preload in `down_grouped_tc`; `pf_launch_moe_group_sort` `3.88×`) -> **`+2.7%` on PRO 4500 (`12,350 -> 12,687 tok/s`)**, **`+0.46%` (`5/5` wins) on RTX 5070 Ti (`11,716 -> 11,770 tok/s`)**. Chunk-width sweep (`b = 3328..8192`) confirmed FLIST `16K` prefill is physically INT8 TC + per-128-group FMA saturated (`22 TOP` Up + `11 TOP` Down), so reaching `16K+` would require non-`0-ULP` FP8 weight conversion (deliberately not enabled to preserve `100% 0-ULP`).
  4. **16 GB Zero-Spill `FLIST 3.0 bpw + DFlash 2` Unlock**: Extended `req_b_opt = Some(tokens.len())`, `alloc_for_verify` right-sizing, and post-prefill scratch release (`max_b > 128`) to all `< 20 GiB` GPUs (`is_16gb_tier`), reclaiming `357 MiB` vs Arm A's retained `b = 2048` scratch (`405 -> 48 MiB`) and unlocking **`450.0 tok/s` `struct` / `247.7 tok/s` `prose` / `220.4 tok/s` `conv` / `188.5 tok/s` `16K -> DF2`** at **`40/40 VRAM Zero-Spill, 0 OOM`**.

---

## 4. Gate 5: `72 GB` (`>= 24 GiB`) Non-Regression & Sanitizer Audits

### `NVIDIA RTX PRO 5000 72GB Blackwell` Non-Regression (`Official NVFP4`)
- `16K` Prefill: Arm A `28,846.6 tok/s` vs Arm B `28,808.6 tok/s` (`-0.13%`, `100% 0-ULP` `50feb7f0...`)
- `16K -> 64-tok` Solo Decode: Arm A `260.8 tok/s` vs Arm B `261.0 tok/s` (`+0.08%`, `100% 0-ULP` `c8279b09...`)
- `DFlash 2` Decode: Arm A `259.5 tok/s` vs Arm B `259.9 tok/s` (`+0.15%`, `100% 0-ULP` `ee344259...`)
- `C=32` MultiSeq (`synth:256`, 32-tok): Arm A `1,626.5 tok/s` vs Arm B `1,614.4 tok/s` (`-0.74%`, `MULTISEQ CHECK PASS 0-ULP`)

### `compute-sanitizer` Audits (All `ERROR SUMMARY: 0 errors`)
1. Physical `RTX 5070 Ti 16 GB` — `Official NVFP4` `synth:512 -> 8-tok` (`stager` + `compact_16gb` + `Bevy` + `decode_prefix_graph`): `memcheck --padding 65536 --error-exitcode 77` -> **`0 errors`**
2. Physical `RTX 5070 Ti 16 GB` — `Official NVFP4` `prose DFlash 2` (`frspec 65K` + `alloc_for_verify` + `verify_prefix_graphs`): `memcheck --padding 65536 --error-exitcode 77` -> **`0 errors`**
3. `RTX PRO 4500` (`LEANSONIC_VRAM_BUDGET_MIB=15840`) — `Official NVFP4` full `16K` (`b = 5504`, `stager ON`) + 4-tok decode: `memcheck --padding 65536 --error-exitcode 77` -> **`0 errors`**
4. `RTX PRO 5000` (`LEANSONIC_VRAM_BUDGET_MIB=15840`) — `Official NVFP4` `synth:512 -> 8-tok`: `synccheck --error-exitcode 77` -> **`0 errors`**
5. `RTX PRO 4500` — `FLIST 3.0 bpw` `DFlash 2`, `C=4` MultiSeq (`MULTISEQ CHECK PASS`), and `16K` Prefill + Decode (`2m` kernel): `memcheck --padding 65536 --error-exitcode 77` -> **`0 errors`** (all 3 runs)
6. `RTX PRO 4500` — `FLIST 3.0 bpw` `2K` Prefill + Solo Decode: `synccheck --error-exitcode 77` -> **`0 errors`**
7. `nvcc -cubin` compilation verified clean for both `sm_120a` and `sm_121a`.
