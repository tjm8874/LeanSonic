# LeanSonic `v3.14.1` 6-Model × 3-Blackwell Live Benchmark Receipt (`2026-12-29`)

- **Release**: `v3.14.1` (`12,713` Lean 4 theorems across `223` modules, `0 sorry`, `0` custom axioms, `0` faithfulness violations, `11` modularity warnings, Critical Domain `100.0%` all 4 axes / `0` magic, Overall Const SSOT `95.6%`, CUDA Const SSOT `98.5%`, Aeneas `11/11` PASS)
- **Hardware**:
  - **Workstation 72 GB**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`, `110` SMs, Driver `595.112.07`)
  - **Workstation 32 GB**: `NVIDIA RTX PRO 4500 Blackwell` (`sm_120a`, `82` SMs, Driver `595.112.07`)
  - **Consumer 16 GB**: `NVIDIA GeForce RTX 5070 Ti 16 GB` (`sm_120a`, `70` SMs, Driver `595.99.02`, `0 OOM`, `100% 0-ULP`)
- **Machine-Readable Receipt**: [`v3141_6model_3gpu_benchmark_20261229.json`](./v3141_6model_3gpu_benchmark_20261229.json)
- **Infographics**:
  - Workstation Tier: [EN SVG](./workstation_tier_v3141.svg) / [JA SVG](./workstation_tier_v3141.ja.svg)
  - 16 GB Consumer Tier: [EN SVG](./consumer_16gb_v3141.svg) / [JA SVG](./consumer_16gb_v3141.ja.svg)
- **Real Regression Caught & Fixed During Sweep (`#1387` SSOT Unification)**:
  - During the live `Mistral-5-Nano` `16K` macro-prefill run, `nc_macro_layer_tiles_overflow_1387_ir` tripped at `2,810` tiles because `NemoChonkClusterSsot1387.lean` duplicated `ncLayerMaxTiles1387 := 1024` instead of referencing `NemoChonkV381Ssot1285.ncLayerMaxTiles1285` (`8192`). Unified to the single Lean 4 SSOT definition (`nc_layer_max_tiles_1387_eq_ssot`, `nc_macro_layer_tiles_overflow_boundary_1387`, plus Rust regression test `nc_macro_layer_tiles_overflow_matches_ssot_8192_v3141`), immediately restoring `16K`/`64K` macro-prefill across all 3 GPUs (`12,923.5` / `9,157.0` / `6,445.6 tok/s`).

---

## 1. Workstation Tier (`RTX PRO 5000 72 GB` & `RTX PRO 4500 32 GB`)

| Model | VRAM (`72G / 32G`) | `16K` Prefill (`PRO 5000`) | `16K` Prefill (`PRO 4500`) | Solo (`B=1`, `PRO 5000 / 4500`) | Speculative `C=1` (`PRO 5000 / 4500`) | Parallel / Extra |
| :--- | :---: | ---: | ---: | :---: | :---: | :--- |
| **Qwen4-35B-A3B NVFP4** | `20.1 GiB` | **30,462** *(0-ULP 28,028)* | **21,215** | **311.8** / **246.4** | **1,140.7** / **888.6** *(DF2 struct)* | `C=32` INT8 **6,485.8** dec (**6,316.8** E2E) · NVFP4 **6,224.1** |
| **Mistral-5-Nano (`95B-A7B`)** | `48.5 / 27.8 GiB` | **12,924** *(64K 11,897)* | **9,157** *(64K 8,500)* | — *(Native MTP)* | **266.0** / **210.1** *(JSON; Conv 244.2 / 200.0)* | `PRO 4500` `291/512` slots + 12t AVX-512 (`+20.9%` vs Basalt `#490`) |
| **Muse-Glimmer-1.5-30B NVFP4** | `16.4 GiB` | **10,319** *(steady 10,193)* | **7,665** *(steady 7,622)* | — *(DFlash-2)* | **244.6** / **439.0** *(`-p` JSON; 3-way 329.1 / 239.6)* | `C=16` **1,488.9** / **1,132.7** (`v3.7.0` `17/17` 3-way sweep) |
| **Inkling-2-Mini NVFP4** | `17.8 GiB` | **15,448** | **11,185** | **220.8** / **173.0** | **314.8** / **249.2** *(DF2 K=7; DSpark 280.5 / 220.7)* | `0-ULP` cross-GPU `tokens_sha256` exact |
| **Qwen3.8-Flash-Next (`3.5 bpw`)** | `40.0 GiB` | **7,728** | — *(72 GB)* | **170.8** / — | **268.9** / — *(MTP spec=3, 93.1% acc)* | `#1637`+`#1646` Sampled MTP `-36.1%` E2E (`z24` `0-ULP`) |
| **Dory2.0-4B-Q8 (`K=1..4`)** | `4.00 GiB` | **6,669** *(4K 7,194)* | **4,744** *(4K 5,044)* | **260.5** (`K=1`) / **188.2** | **182.0** / **131.5** *(`K=4` `loop_draft`, `1.59×`)* | `K=4` Solo **114.3** / **83.2** · `4.8K` Hit **4.06 ms** (`349×`) |

---

## 2. Real 16 GB Consumer Tier (`NVIDIA GeForce RTX 5070 Ti 16 GB`)

| Model (`RTX 5070 Ti 16 GB`) | Residency / VRAM | `16K` Prefill | Decode (`tok/s`) | Parity & OOM |
| :--- | :---: | ---: | :--- | :---: |
| **Qwen4-35B-A3B Official NVFP4** | `27/40` VRAM + Bevy (`13.58 GiB`) | **10,481** | **317.5** DF2 struct · **197.3** Solo · **174.3** `C=4` | `0-ULP` · `0 OOM` |
| **Mistral-5-Nano (`95B-A7B`)** | `124/512` VMM + AVX2 (`13.19 GiB`) | **6,446** | **129.8** Conv · **124.1** JSON · **123.4** Prose *(MTP)* | `0-ULP` · `0 OOM` |
| **Dory2.0-4B-Q8 (`K=1..4`)** | `52/52` Resident (`4.00 GiB`) | **3,907** *(4K 4,119)* | **193.2** `K=1` · **135.2** `K=4` Loop · **85.4** `K=4` Solo | `0-ULP` · `0 OOM` |
| **Muse-Glimmer-1.5-30B NVFP4** | `43/52` + DF2 + BasinKV (`13.75 GiB`) | **3,674** | **51.5** JSON · **31.1** Code *(DF2 auto 16 GB)* | `0-ULP` · `0 OOM` |
| **Inkling-2-Mini Official** | `22/24` VRAM + 2 Spill (`15.45 GiB`) | **7,419** | **139.1** Solo *(exact `tokens_sha256` == PRO 5000)* | `0-ULP` · `0 OOM` |

*(Historical `v3.3.0` `Qwen4 FLIST 3.0 bpw` `40/40 VRAM` Zero-Spill reference: `16K` `11,499`, `DF2 struct` `499.4`, `C=4` `510.5`, Solo `177.5`; see [`rival_basalt_080_qwen4_20261216.md`](./rival_basalt_080_qwen4_20261216.md).)*
