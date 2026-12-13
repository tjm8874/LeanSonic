# Rival Benchmark Showdown (`v2.25.0`) — `LeanSonic v2.25.0` (`4c23899`) vs `Basalt v0.7.3` (`fc721dec25`) on `RTX PRO 5000 72 GB` & `RTX 5070 Ti 16 GB` (`2026-12-13` UTC)

![Head-to-Head Showdown 2026-12-13: LeanSonic v2.25.0 vs Basalt v0.7.3](./rival_basalt_073_qwen4_20261213.svg)

- **Measurement Date (UTC)**: `2026-12-13` (Fresh full re-measurement on `main @ 4c23899` covering all 30 PRs since `v2.24.0`, including `#765`, `#767`, `#768`, `#801`, `#806`, `#816`)
- **Workstation Hardware**: **NVIDIA RTX PRO 5000 72 GB Blackwell** (`sm_120a`, `110` SMs, `96 MiB` L2, `300 W`, Driver `595.99.02`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`)
- **Consumer 16 GB Hardware**: **NVIDIA GeForce RTX 5070 Ti 16 GB** (`sm_120a`, `70` SMs, `300 W`, Driver `595.99.02`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`)
- **LeanSonic Target**: **`v2.25.0` (`4c23899`, MIT)** — `Qwen4-35B-A3B` Official `NVFP4` (`MTP 1207` + `DFlash 2`, `PresetB-Q6Q8`, `100% 0-ULP` default, opt-in `--prefill-dense-nvfp4 auto`, `--cert-head-topk`, and `FLIST 3.0 bpw` `40/40 VRAM` Zero-Spill; **`3,057` Lean 4 theorems across `42` modules**, `0 sorry`, `0` custom axioms, verified by `leanchecker` + `con-ron --verified`)
- **Basalt Target**: **[`jesdga95/basalt`](https://github.com/jesdga95/basalt) `v0.7.3` (`fc721dec25`, latest official Linux x64 release, MIT)** — `Qwen4-35B-A3B-NVFP4.basalt` (`34.38 GB`, `--ple-io ram`, `--drafter dflash2` / `--spec 0`, measured on both `RTX PRO 5000 72 GB` and physical `RTX 5070 Ti 16 GB`)
- **JSON Receipt**: [`rival_basalt_073_qwen4_20261213.json`](./rival_basalt_073_qwen4_20261213.json) · **16 GB `#768` Receipt**: [`rtx5070ti_16gb_comprehensive_768_20261213.md`](./rtx5070ti_16gb_comprehensive_768_20261213.md) · **Top-K CertHead `#816` Receipt**: [`cert_head_topk_816_20261213.md`](./cert_head_topk_816_20261213.md)
- **Japanese Infographic**: [`rival_basalt_073_qwen4_20261213.ja.svg`](./rival_basalt_073_qwen4_20261213.ja.svg)

---

## 1. Workstation Tier Head-to-Head (`RTX PRO 5000 72 GB`, `N = 5` Median, `2026-12-13`)

| Workload / Metric (`Qwen4-35B-A3B NVFP4`) | `LeanSonic v2.25.0` (`4c23899`) | `Basalt v0.7.3` (`fc721dec25`) | Winner & Fair Delta |
| :--- | ---: | ---: | :--- |
| **`16K` Cold Prefill (`NVFP4` KV, `16,676` tok)** | **`27,564.5`** (`0-ULP` def) · **`29,888.9`** (`auto`, cold **`30,101.9`**) | `26,596` (`26,599 ± 285`) | **LeanSonic `+3.6%` def `0-ULP` / `+12.4%` (`+13.2%` cold) WIN ★** |
| **`64K` Cold Prefill (`NVFP4` KV, `65,828` tok)** | **`26,182.9`** (cold `26,415.7`, `0-ULP` def) · **`28,124.0`** (`auto`, cold **`28,344.4`**) | `25,388` (`25,444 ± 252`) | **LeanSonic `+3.1%` def `0-ULP` REVERSAL ★ / `+10.8%` `auto` WIN ★** |
| **`16K` Cold Prefill (`INT8` KV, `16,676` tok)** | `26,777.0` (`0-ULP` def, cold `27,026.5`) · **`29,088.6`** (`auto`, cold **`29,291.5`**) | `27,160` (`27,127 ± 329`) | **LeanSonic `+7.1%` (`+7.8%` cold) `auto` WIN ★** |
| **`64K` Cold Prefill (`INT8` KV, `65,828` tok)** | **`27,683.3`** (`auto`, cold **`27,883.8`**) | `24,728` (`24,657 ± 348`) | **LeanSonic `+12.0%` (`+12.8%` cold) WIN ★** |
| **`C = 1` Solo Decode (`INT8` KV, `conv / struct / prose`)** | **`297.7 / 297.0 / 298.8 tok/s`** (`0-ULP`, `#765`) | `260 / 259 / 259 tok/s` | **LeanSonic `+14.5% / +14.7% / +15.4%` WIN ★** |
| **`C = 1` Solo Decode (`NVFP4` KV, `conv / struct / prose`)** | **`297.6 / 297.0 / 298.1 tok/s`** (`0-ULP`, `#765`) | `263 / 261 / 262 tok/s` | **LeanSonic `+13.2% / +13.8% / +13.8%` WIN ★** |
| **`C = 1` `DFlash 2` (`struct`, `NVFP4` KV)** | **`1,067.8 tok/s`** (`97.8%` acc, `0-ULP`, `#767`) | `1,003.7 tok/s` (`94.9%` acc) | **LeanSonic `+6.4%` WIN ★** |
| **`C = 1` `DFlash 2` (`struct`, `INT8` KV)** | **`1,038.4 tok/s`** (`95.3%` acc, `0-ULP`, `#767`) | `998.5 tok/s` (`93.5%` acc) | **LeanSonic `+4.0%` REVERSAL WIN ★** |
| **`C = 1` `DFlash 2` (`prose`, `NVFP4` KV)** | **`372.7 tok/s`** (peak `373.0`, `0-ULP`, `#767`) | `362.7 tok/s` (`60.0%` acc) | **LeanSonic `+2.8%` REVERSAL WIN ★** |
| **`C = 1` `DFlash 2` (`prose`, `INT8` KV)** | `358.8 tok/s` (`0-ULP`, up from `319.0`) | **`372.9 tok/s`** (`60.1%` acc) | Basalt `+3.9%` (gap narrowed from `+16.9%`) |
| **`C = 1` `DFlash 2` (`conv`, `NVFP4 / INT8` KV)** | `417.4 / 357.8 tok/s` (`0-ULP`, `+22.9% / +23.7%` vs `v2.23`) | **`473.7 / 490.2 tok/s`** | Basalt `+13.5% / +37.0%` |
| **`C = 16` Batched `DFlash 2` (`struct`, `INT8` KV)** | **`4,616.8 tok/s`** (`93.2%` acc, `pc=0`, `0-ULP`) | `2,956.3` (`pc=0`) / **`5,618.4`** (`pc=6`) | **LeanSonic `+56.2%` vs `pc=0` WIN ★** (Basalt `+21.7%` w/ `pc=6`) |
| **`C = 32` Batched `DFlash 2` (`struct`, `INT8` KV)** | **`5,764.0 tok/s`** (`93.2%` acc, `pc=0`, `0-ULP`) | `3,576.7` (`pc=0`) / **`6,511.0`** (`pc=6`) | **LeanSonic `+61.2%` vs `pc=0` WIN ★** (Basalt `+13.0%` w/ `pc=6`) |
| **`C = 16` Batched `DFlash 2` (`struct`, `NVFP4` KV)** | **`4,643.6 tok/s`** (`96.5%` acc, `pc=0`, `0-ULP`) | `2,741.8` (`pc=0`) / **`5,455.2`** (`pc=6`) | **LeanSonic `+69.4%` vs `pc=0` WIN ★** (Basalt `+17.5%` w/ `pc=6`) |
| **`C = 32` Batched `DFlash 2` (`struct`, `NVFP4` KV)** | **`5,833.5 tok/s`** (`96.5%` acc, `pc=0`, `0-ULP`) | `3,367.8` (`pc=0`) / **`6,307.9`** (`pc=6`) | **LeanSonic `+73.2%` vs `pc=0` WIN ★** (Basalt `+8.1%` w/ `pc=6`) |
| **Lossless `0-ULP` Sampling (`temp=1.0, K=20`, `#816`)** | **`281.3` Solo (`+12.7%`) / `475.1` `DF2` (`+7.6%`)** | — (no certified Top-K LM head) | **LeanSonic Exclusive (`2.19×` LM Head, `0-ULP`) ★** |
| **Cached-Prefix Short-Suffix Fold (`C=16/32`, `#801`)** | **`-74.0%` to `-78.0%` TTFT (`3.85×–4.53×`, `0-ULP`)** | — | **LeanSonic Verified Multi-Slot Serving ★** |
| **Formal Verification & Independent Kernel Replay** | **`3,057` Lean 4 theorems (`42` modules, `0 sorry`)** | None | **LeanSonic Exclusive (`leanchecker` + `con-ron`) ★** |

---

## 2. Consumer 16 GB Head-to-Head (`NVIDIA GeForce RTX 5070 Ti 16 GB`, `2026-12-13`)

First direct head-to-head on identical physical `RTX 5070 Ti 16 GB` (`sm_120a`, `70` SMs, `300 W`, Driver `595.99.02`, `100% 0-ULP` on LeanSonic, `r = 3` mean ± sd on `Basalt v0.7.3`):

| Workload (`Qwen4-35B-A3B` on Physical `RTX 5070 Ti 16 GB`) | `LeanSonic v2.25.0` `Official NVFP4` (`#768`) | `LeanSonic v2.25.0` `FLIST 3.0 bpw` (`40/40 VRAM`) | `Basalt v0.7.3` (`NVFP4` / `INT8` KV) | Fair Assessment |
| :--- | ---: | ---: | ---: | :--- |
| **`C = 1` Solo Decode (`prose / struct / conv`)** | **`192.5 tok/s`** (`prose`, `0-ULP`, `59`-slot Bevy) | `179.5 tok/s` (`struct`, `40/40 VRAM`) | `182 / 183 / 180` (`NVFP4`) · `180 / 183 / 179` (`INT8`) | **LeanSonic `+5.2%–+6.9%` Solo WIN ★** |
| **`16K` Cold Prefill (`16,676` tok, `0-ULP` / `auto`)** | `12,025.4` (`0-ULP`) / `12,261.9` (`auto`, `2.80×` vs `v2.24`) | `11,769.8 tok/s` (`0-ULP`, `5.29×` vs `v2.20`) | **`20,149` eng / `17,088` wall** (`NVFP4`) · `19,712 / 17,124` (`INT8`) | Basalt leads 16 GB prefill (`+39–64%`, smaller `.basalt` pack fits more resident layers) |
| **`C = 1` `DFlash 2` (`struct`)** | `222.4 tok/s` (`+47.2%` vs `v2.24`, `0-ULP`) | **`450.0 tok/s`** (`40/40 VRAM`, `0 OOM`, unlocked `#768`) | **`750 ± 7` (`NVFP4`) / `751 ± 3` (`INT8`)** | Basalt leads 16 GB `DFlash 2` (`+66.7%` vs FLIST) |
| **`C = 1` `DFlash 2` (`prose / conv`)** | `186.6 / 171.8 tok/s` (`+81.3% / +13.5%`, `0-ULP`) | **`247.7 / 220.4 tok/s`** (`40/40 VRAM`, `0 OOM`) | **`278 ± 11 / 331 ± 11`** (`NVFP4`) · `258 / 323` (`INT8`) | Basalt leads 16 GB `DFlash 2` (`prose` within `-10.9%` on FLIST) |
| **`C = 4 / C = 8` Multi-Slot & Ultra-Long Context** | **`380.4` (`C=4`, `2.26×`) / `219.5` (`C=8`)** · **`2M–20M` BasinKV+SSD** | **`477.2 tok/s` (`C=4`, `119.3/slot`, `0-ULP`)** | — (single-slot bench) | **LeanSonic Verified 16 GB Multi-Slot & `2M–20M` Context ★** |

---

## 3. Summary of Progress Since `v2.24.0` (30 PRs)

1. **`RTX PRO 5000 72 GB` Sweeping Gains**: Solo jumped **`277 → 298.8 tok/s` (`+13.2%–15.4%` over Basalt)** via `#765` Shared-Expert stream overlap; `DFlash 2` `struct` jumped **`1,004 → 1,067.8 tok/s` (`+6.4%`)** and **`INT8` `struct` (`1,038.4`) + `NVFP4` `prose` (`372.7`) both reversed to beat `Basalt v0.7.3`** via `#767`; `64K NVFP4` default `0-ULP` prefill jumped **`24,393 → 26,182.9 tok/s` (`+3.1%` reversal over Basalt without opt-in flags)**; `C=16/32` Batched `DFlash 2` (`pc=0`) reached **`4,643.6 / 5,833.5 tok/s` (`+69.4% / +73.2%` over Basalt `pc=0`)**.
2. **`RTX 5070 Ti 16 GB` Breakthrough (`#768`)**: `Official NVFP4` Solo reached **`192.5 tok/s`** (beating `Basalt v0.7.3` `180–183 tok/s` on physical 16 GB hardware!), `16K` Cold Prefill jumped `2.80×` (`4,293 → 12,025 tok/s`), `C=4` jumped `2.26×` (`168 → 380.4 tok/s`), and `FLIST 3.0 bpw` unlocked `40/40 VRAM` Zero-Spill `DFlash 2` (`450.0` `struct` / `247.7` `prose` / `220.4` `conv`, `0 OOM`).
3. **Actionable Next Targets**: (a) Prefix-cached `pc=6` Batched `DFlash 2` (`#770`, closing the remaining `8.1%–13.0%` vs `Basalt pc=6`), (b) 16 GB `Official NVFP4` resident-layer packing & `DFlash 2` spill reduction to close the 16 GB `16K` prefill / `DFlash 2` gap vs `Basalt v0.7.3`, and (c) `C=1` `conv` drafter acceptance (`417 vs 474 tok/s`).
