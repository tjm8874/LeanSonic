# Rival Benchmark Showdown (`v3.3.0`) — `LeanSonic v3.3.0` (`f1425a7`) vs `Basalt v0.8.0` (`bb70ebecd4`) on `RTX PRO 5000 72 GB` & `RTX 5070 Ti 16 GB` (`2026-12-16` UTC)

![Head-to-Head Showdown 2026-12-16: LeanSonic v3.3.0 vs Basalt v0.8.0](./rival_basalt_080_qwen4_20261216.svg)

- **Measurement Date (UTC)**: `2026-12-16` (Fresh full Dual-Blackwell re-measurement on `main @ f1425a7` covering all `14` PRs since `v3.2.0`: `#962`, `#975`, `#978`, `#977`/`#966`, `#980`, `#976`, `#968`, `#967`, `#969`, `#971`/`#972`, `#979`, `#986`, `#988`, `#987`, `#995`)
- **Workstation Hardware**: **NVIDIA RTX PRO 5000 72 GB Blackwell** (`sm_120a`, `110` SMs, `96 MiB` L2, `300 W`, Driver `595.112.07`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`)
- **Consumer 16 GB Hardware**: **NVIDIA GeForce RTX 5070 Ti 16 GB** (`sm_120a`, `70` SMs, `300 W`, Driver `595.99.02`, `583 MiB` active desktop VRAM overhead, `CUDA_DEVICE_ORDER=PCI_BUS_ID`)
- **LeanSonic Target**: **`v3.3.0` (`f1425a7`, MIT)** — `Qwen4-35B-A3B` Official `NVFP4` (`MTP 1207` + `DFlash 2`, `PresetB-Q6Q8`, `100% 0-ULP` default, `v3.2.0` Lean SOL-Map `q4_bq_gemv_multi4_b1`, `#976` 2D CTA swizzle BF16 GEMM, `#968`/`#986`/`#988`/`#987`/`#969` JSON grammar + sparse LM-head fast path, zero-copy `--prefix-cache-slots` `pc=6`, `FLIST 3.0 bpw` `40/40 VRAM` Zero-Spill; **`4,963` Lean 4 theorems across `56` modules**, Critical Domain SSOT loops **`14.0% → 49.1%`**, `0 sorry`, `0` custom axioms, verified by `leanchecker` + `con-ron --verified`)
- **Basalt Target**: **[`jesdga95/basalt`](https://github.com/jesdga95/basalt) `v0.8.0` (`bb70ebecd4`, latest official Linux x64 release `2026-12-15`, MIT)** — Official `Qwen4-35B-A3B-NVFP4.basalt` (`34.38 GB`, `--ple-io ram`, `--drafter dflash2` / `--spec 0`, measured identically on both `RTX PRO 5000 72 GB` and physical `RTX 5070 Ti 16 GB`)
- **JSON Receipt**: [`rival_basalt_080_qwen4_20261216.json`](./rival_basalt_080_qwen4_20261216.json) · **Japanese Infographic**: [`rival_basalt_080_qwen4_20261216.ja.svg`](./rival_basalt_080_qwen4_20261216.ja.svg)

---

## 1. Workstation Tier Head-to-Head (`RTX PRO 5000 72 GB`, `N = 5` Median, `2026-12-16`)

| Workload / Metric (`Qwen4-35B-A3B NVFP4`) | `LeanSonic v3.3.0` (`f1425a7`) | `Basalt v0.8.0` (`bb70ebecd4`) | Winner & Fair Delta |
| :--- | ---: | ---: | :--- |
| **`16K` Cold Prefill (`NVFP4` KV, `16,676` tok)** | **`29,193.4`** (cold **`29,283.3`**, `auto`) · `26,922.9` (`0-ULP` def) | `27,928.3` | **LeanSonic `auto` `+4.5%` (`+4.9%` cold) WIN ★** (`Basalt` `+3.7%` vs def) |
| **`64K` Cold Prefill (`NVFP4` KV, `65,828` tok)** | **`27,676.6`** (cold **`27,769.2`**, `auto`) · `25,609.2` (`0-ULP` def) | `26,980.9` | **LeanSonic `auto` `+2.6%` (`+2.9%` cold) WIN ★** (`Basalt` `+5.4%` vs def) |
| **`16K` Cold Prefill (`INT8` KV, `16,676` tok)** | **`28,570.5`** (cold **`28,577.3`**, `auto`) · `26,501.4` (`0-ULP` def) | `26,853.5` | **LeanSonic `auto` `+6.4%` WIN ★** |
| **`64K` Cold Prefill (`INT8` KV, `65,828` tok)** | **`27,113.2`** (`auto`, cold `27,182.0`) · **`25,192.3`** (`0-ULP` def) | `24,711.1` | **LeanSonic `+1.9%` def `0-ULP` / `+9.7%` `auto` BOTH WIN ★** |
| **`C = 1` Solo Decode (`NVFP4` KV, `conv / struct / prose`)** | **`307.1 / 306.4 / 307.6 tok/s`** (`0-ULP`) | `275.8 / 275.5 / 275.9 tok/s` | **LeanSonic `+11.3% / +11.2% / +11.5%` WIN ★** |
| **`C = 1` Solo Decode (`INT8` KV, `conv / struct / prose`)** | **`306.5 / 304.9 / 306.2 tok/s`** (`0-ULP`) | `271.9 / 271.5 / 272.0 tok/s` | **LeanSonic `+12.7% / +12.3% / +12.6%` WIN ★** |
| **`C = 1` `DFlash 2` (`struct`, `INT8` / `NVFP4` KV)** | `1,032.3` (`k=7`, `1,028.6` `auto`, `94.0%`) / `985.3` (`86.6%`) | **`1,073.2` (`97.4%`) / `1,051.1` (`96.1%`)** | `Basalt v0.8.0` `+4.0%` (`INT8`) / `+6.7%` (`NVFP4`) |
| **`C = 1` `DFlash 2` (`prose`, `NVFP4` / `INT8` KV)** | `371.5` (`auto`) / `364.0` (`k=7`, `0-ULP`) | **`449.3` (`56.9%`) / `431.9` (`53.4%`)** | `Basalt v0.8.0` `+20.9%` / `+18.7%` |
| **`C = 1` `DFlash 2` (`conv`, `NVFP4` / `INT8` KV)** | `416.0` (`auto`) / `367.6` (`k=7`, `0-ULP`) | **`481.1` (`58.8%`) / `513.2` (`66.5%`)** | `Basalt v0.8.0` `+15.6%` / `+39.6%` |
| **`C = 16` Batched `DFlash 2` (`INT8`, `pc=0` / `pc=6`)** | **`4,944.0`** (`pc=0` dec) · **`4,958.2` dec / `4,798.8` E2E** (`pc=6`, `27.3 ms` pf) | `4,082.2` (`pc=0`) / `4,600.5` (`pc=6`) | **LeanSonic `+4.3%` E2E (`+7.8%` dec) `pc=6` & `+21.1%` dec `pc=0` REVERSAL WIN ★** |
| **`C = 32` Batched `DFlash 2` (`INT8`, `pc=0` / `pc=6`)** | **`6,353.4`** (`pc=0` dec) · **`6,341.2` dec / `6,199.4` E2E** (`pc=6`, `29.5 ms` pf) | `4,563.6` (`pc=0`) / `5,266.3` (`pc=6`) | **LeanSonic `+17.7%` E2E (`+20.4%` dec) `pc=6` & `+39.2%` dec `pc=0` REVERSAL WIN ★** |
| **`C = 16` Batched `DFlash 2` (`NVFP4`, `pc=0` / `pc=6`)** | **`4,865.7`** (`pc=0` dec) · **`4,869.9` dec / `4,713.6` E2E** (`pc=6`, `27.9 ms` pf) | `3,978.4` (`pc=0`) / `4,653.2` (`pc=6`) | **LeanSonic `+1.3%` E2E (`+4.7%` dec) `pc=6` & `+22.3%` dec `pc=0` REVERSAL WIN ★** |
| **`C = 32` Batched `DFlash 2` (`NVFP4`, `pc=0` / `pc=6`)** | **`6,268.2`** (`pc=0` dec) · **`6,245.4` dec / `6,105.2` E2E** (`pc=6`, `30.0 ms` pf) | `4,447.3` (`pc=0`) / `5,341.6` (`pc=6`) | **LeanSonic `+14.3%` E2E (`+16.9%` dec) `pc=6` & `+40.9%` dec `pc=0` REVERSAL WIN ★** |
| **Structured JSON Guided Decode (`#968`/`#969`/`#986`/`#987`/`#988`)** | **Up to `3.40×` (`+240.4%` 8-branch `anyOf`), `+61.7%` `AnyJsonObj`, `0 B` VRAM** | — | **LeanSonic Exclusive (`100% 0-ULP` & Lean-verified) ★** |
| **Formal Verification & Critical-Domain Lean SSOT (`#979`/`#995`)** | **`4,963` Lean 4 theorems (`56` modules, `0 sorry`, loops `14.0% → 49.1%`)** | None | **LeanSonic Exclusive (`leanchecker` + `con-ron --verified`) ★** |

---

## 2. Consumer 16 GB Head-to-Head (`NVIDIA GeForce RTX 5070 Ti 16 GB`, `2026-12-16`)

Direct physical `RTX 5070 Ti 16 GB` verification (`sm_120a`, `70` SMs, `300 W`, Driver `595.99.02`, **`583 MiB` active desktop VRAM overhead** on GPU 0 for BOTH engines, `N = 3` median, `100% 0-ULP` on LeanSonic):

| Workload (`Qwen4-35B-A3B` on Physical `RTX 5070 Ti 16 GB`) | `LeanSonic v3.3.0` `Official NVFP4` (`26/40 VRAM`) | `LeanSonic v3.3.0` `FLIST 3.0 bpw` (`40/40 VRAM`) | `Basalt v0.8.0` (`NVFP4` / `INT8` KV) | Fair Assessment |
| :--- | ---: | ---: | ---: | :--- |
| **`C = 1` Solo Decode (`prose / struct / conv`)** | `190.9 / 170.4 / 173.0 tok/s` (`0-ULP`) | `173.7 / 176.1 / 177.5 tok/s` (`40/40 VRAM`) | **`196.6 / 194.9 / 192.4`** (`NVFP4`) · `194.3 / 192.8 / 190.7` (`INT8`) | `Basalt v0.8.0` rose `+7–8%` vs `v0.7.3` & leads 16 GB Solo (`prose` within `-2.9%` on LeanSonic) |
| **`16K` Cold Prefill (`16,676` tok, `0-ULP` / `auto`)** | `10,166.7` (`0-ULP`) / `10,195.0` (`auto`, cold `10,252.0`) | `11,499.2 tok/s` (`0-ULP`, `16K` dec **`179.3`**) | **`21,812.9` eng / `18,809.3` wall** (`NVFP4`) · `20,220.7 / 17,530.8` (`INT8`) | `Basalt v0.8.0` leads 16 GB prefill (`+8.3%` vs `v0.7.3`) via smaller packed experts + CPU prefill share |
| **`C = 1` `DFlash 2` (`struct`)** | `214.6 tok/s` (`89.5%` acc, `0-ULP`) | **`499.4 tok/s`** (**`+11.0%`** vs `v2.26.0`, `40/40 VRAM`, `0 OOM`) | **`786.1` (`NVFP4`) / `801.1` (`INT8`)** | `Basalt v0.8.0` leads 16 GB `DFlash 2`; LeanSonic `FLIST` climbs to **`499.4`** (`+11.0%`) |
| **`C = 1` `DFlash 2` (`prose / conv`)** | `175.9 / 148.7 tok/s` (`0-ULP`) | **`219.0 / 200.0 tok/s`** (`40/40 VRAM`, `0 OOM`) | **`311.4 / 369.3`** (`NVFP4`) · `315.4 / 346.3` (`INT8`) | `Basalt v0.8.0` leads 16 GB `DFlash 2` |
| **`C = 4` Multi-Slot, VMM CoW & Ultra-Long Context** | **`497.9 tok/s`** (`C=4` shared, `0-ULP`) · **`#808` `C=4 32K` `9.56×` TTFT** · **`2M–20M` BasinKV+SSD** | **`510.5 tok/s`** (`C=4`, `127.6/slot`, **`+7.0%`** vs `v2.26.0`, `0-ULP`) | — (single-slot bench) | **LeanSonic Verified 16 GB Multi-Slot (`510.5` FLIST / `497.9` NVFP4), VMM CoW & `2M–20M` BasinKV ★** |

---

## 3. Fair Takeaways & Next Optimization Roadmap

1. **Workstation `RTX PRO 5000 72 GB` Reversal & Dominance**:
   - **`C=16 / C=32` Batched `DFlash 2` Clean Sweep (`8/8` cells)**: LeanSonic `v3.3.0` now beats `Basalt v0.8.0` on **every single `C=16` and `C=32` cell — including `pc=6` E2E (`C=32 INT8` `6,199.4` vs `5,266.3` `+17.7%` / dec `6,341.2` `+20.4%`; `C=32 NVFP4` `6,105.2` vs `5,341.6` `+14.3%` / dec `6,245.4` `+16.9%`; `C=16` `+1.3%–+4.3%` E2E / `+4.7%–+7.8%` dec)** while preserving `100% 0-ULP` parity.
   - **`C=1` Solo Breaks `307 tok/s`**: Even after `Basalt v0.8.0` gained `+5.5%` on Solo (`261 → 275.9`), LeanSonic `v3.3.0` (`v3.2.0` Lean SOL-Map `q4_bq_gemv_multi4_b1`) reaches **`307.6 tok/s` (`NVFP4`) / `306.5 tok/s` (`INT8`)** — leading by **`+11.2%–+12.7%`** across all 6 cells (`94.75%` sustained D2D SOL).
   - **Cold Prefill (`auto`) `4/4` Wins**: LeanSonic `auto` leads all 4 prefill cells (`16K`/`64K` × `NVFP4`/`INT8`) by `+2.6%` to `+9.7%` (`64K INT8` also wins in default `0-ULP` by `+1.9%`).
2. **Where `Basalt v0.8.0` Advanced (Actionable Next Targets for `v3.4.0`)**:
   - `Basalt v0.8.0` made strong gains in `C=1 DFlash 2` (`struct` `1,073.2`, `prose` `449.3`, `conv` `513.2`), default `16K/64K NVFP4` prefill (`27,928` / `26,981`), and physical `16 GB` single-slot decode/prefill (`Solo 196.6`, `DF2 801.1`, `16K 21.8K`) via adaptive expert tiering + CPU prefill offloading.
   - **LeanSonic `FLIST 3.0 bpw` (`40/40 VRAM` Zero-Spill)** surged to **`499.4 tok/s` `DFlash 2` (`+11.0%`)**, **`510.5 tok/s` `C=4` (`+7.0%`)**, and **`179.3 tok/s` `16K` Decode (`+8.9%`)** on physical `RTX 5070 Ti 16 GB` even with `583 MiB` desktop VRAM active.
   - Next targets: (a) `C=1 DFlash 2` drafter acceptance / verify latency (`prose`/`conv`/`NVFP4 struct`), (b) `0-ULP` default `NVFP4` prefill speedup to reclaim default-mode lead over `27.9K`, and (c) higher-density 16 GB resident expert caching / adaptive promotion for `Official NVFP4`.
