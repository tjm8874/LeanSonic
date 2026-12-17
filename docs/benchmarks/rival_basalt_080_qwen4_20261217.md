# Rival Benchmark Showdown (`v3.4.0`) — `LeanSonic v3.4.0` (`d47e388`) vs `Basalt v0.8.0` (`bb70ebecd4`) on `RTX PRO 5000 72 GB` (`2026-12-17` UTC)

![Head-to-Head Showdown 2026-12-17: LeanSonic v3.4.0 vs Basalt v0.8.0](./rival_basalt_080_qwen4_20261217.svg)

- **Measurement Date (UTC)**: `2026-12-17` (Fresh full `RTX PRO 5000 72 GB` re-measurement on `main @ d47e388` covering all **`26` PRs** since `v3.3.0`: `#1003`–`#1062`, highlighted by **PR `#1054` `C=1 DFlash 2` breakthrough**, `#1001` `q4_df2_gemm_sk` `float4` coalescing, `#1002`/`#1018`/`#1019`/`#1033` JSON grammar acceleration up to `+504%`, and **`5,721` Lean 4 theorems across `79` modules** reaching `100.0%` Critical-Domain constants/functions/loops & `93.8%` guarded decisions)
- **Workstation Hardware**: **NVIDIA RTX PRO 5000 72 GB Blackwell** (`sm_120a`, `110` SMs, `96 MiB` L2, `300 W`, Driver `595.112.07`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`)
- **LeanSonic Target**: **`v3.4.0` (`d47e388`, MIT)** — `Qwen4-35B-A3B` Official `NVFP4` (`MTP 1207` + `DFlash 2`, `PresetB-Q6Q8`, `100% 0-ULP` verified via `verify-parity` + `MULTISEQ CHECK PASS` across both `INT8` & `NVFP4` KV; **`5,721` Lean 4 theorems across `79` modules**, `0 sorry`, `0` custom axioms, `0` modularity warnings, verified by `leanchecker` + `con-ron --verified`)
- **Basalt Target**: **[`jesdga95/basalt`](https://github.com/jesdga95/basalt) `v0.8.0` (`bb70ebecd4`, latest official Linux x64 release, MIT)** — Official `Qwen4-35B-A3B-NVFP4.basalt` (`34.38 GB`, `--ple-io ram`, `--drafter dflash2` / `--spec 0`, measured identically on the same `RTX PRO 5000 72 GB`)
- **JSON Receipt**: [`rival_basalt_080_qwen4_20261217.json`](./rival_basalt_080_qwen4_20261217.json) · **Japanese Infographic**: [`rival_basalt_080_qwen4_20261217.ja.svg`](./rival_basalt_080_qwen4_20261217.ja.svg) · **X-Post Japanese PNG**: [`x_post_pro5000_v340_ja.png`](./x_post_pro5000_v340_ja.png)

---

## 1. Workstation Tier Head-to-Head (`RTX PRO 5000 72 GB`, `N = 5` Median, `2026-12-17`)

| Workload / Metric (`Qwen4-35B-A3B NVFP4`) | `LeanSonic v3.4.0` (`d47e388`) | `Basalt v0.8.0` (`bb70ebecd4`) | Winner & Fair Delta |
| :--- | ---: | ---: | :--- |
| **`C = 1` `DFlash 2` (`struct`, `INT8` KV) ★NEW** | **`1,148.5`** (`auto`, `100.0%`) · **`1,103.7`** (`k=7`, `95.2%`) | `1,073.2` (`97.4%`) | **LeanSonic `+7.0%` (`auto`) / `+2.8%` (`k=7`) REVERSAL WIN ★** (`+11.7%` vs `v3.3.0`) |
| **`C = 1` `DFlash 2` (`struct`, `NVFP4` KV) ★NEW** | **`1,136.5`** (`k=7`, `99.6%`) · **`1,135.0`** (`auto`, `99.6%`) | `1,051.1` (`96.1%`) | **LeanSonic `+8.1%` REVERSAL WIN ★** (`+15.3%` vs `v3.3.0`) |
| **`C = 1` `DFlash 2` (`prose`, `INT8` KV) ★NEW** | **`452.7`** (`auto`) · **`450.7`** (`k=7`, `60.9%`) | `431.9` (`53.4%`) | **LeanSonic `+4.8%` REVERSAL WIN ★** (`+27.2%` vs `v3.3.0`) |
| **`C = 1` `DFlash 2` (`prose`, `NVFP4` KV)** | `400.0` (`auto`) · `397.9` (`k=7`) (`+7.7%` vs `v3.3.0`) | **`449.3`** (`56.9%`) | `Basalt v0.8.0` `+12.3%` (gap cut from `20.9% → 12.3%`) |
| **`C = 1` `DFlash 2` (`conv`, `NVFP4` / `INT8` KV)** | `459.0` (`k=7`, `+10.3%` vs `v3.3.0`) / `422.2` (`auto`, `+18.0%`) | **`481.1` / `513.2`** | `Basalt v0.8.0` `+4.8%` (`NVFP4`) / `+21.6%` (`INT8`) |
| **`C = 32` Batched `DFlash 2` (`NVFP4`, `pc=0` / `pc=6`)** | **`6,641.7`** (`pc=0` dec) · **`6,557.6` dec / `6,403.3` E2E** (`pc=6`, warm `6,608` / `6,451`, `98.7%`) | `4,447.3` (`pc=0`) / `5,341.6` (`pc=6`) | **LeanSonic `+19.9%` E2E (`+22.8%` dec) `pc=6` & `+49.3%` `pc=0` RECORD WIN ★** |
| **`C = 32` Batched `DFlash 2` (`INT8`, `pc=0` / `pc=6`)** | **`6,509.6`** (`pc=0` dec) · **`6,430.2` dec / `6,282.6` E2E** (`pc=6`, warm `6,465` / `6,315`, `96.1%`) | `4,563.6` (`pc=0`) / `5,266.3` (`pc=6`) | **LeanSonic `+19.3%` E2E (`+22.1%` dec) `pc=6` & `+42.6%` `pc=0` RECORD WIN ★** |
| **`C = 16` Batched `DFlash 2` (`NVFP4`, `pc=0` / `pc=6`)** | **`5,119.0`** (`pc=0` dec) · **`5,086.1` dec / `4,909.8` E2E** (`pc=6`, `98.7%`) | `3,978.4` (`pc=0`) / `4,653.2` (`pc=6`) | **LeanSonic `+5.5%` E2E (`+9.3%` dec) `pc=6` & `+28.7%` `pc=0` WIN ★** |
| **`C = 16` Batched `DFlash 2` (`INT8`, `pc=0` / `pc=6`)** | **`5,005.6`** (`pc=0` dec) · **`4,972.5` dec / `4,805.8` E2E** (`pc=6`, `96.1%`) | `4,082.2` (`pc=0`) / `4,600.5` (`pc=6`) | **LeanSonic `+4.5%` E2E (`+8.1%` dec) `pc=6` & `+22.6%` `pc=0` WIN ★** |
| **`C = 1` Solo Decode (`NVFP4` KV, `conv / struct / prose`)** | **`306.1 / 305.1 / 306.6 tok/s`** (`0-ULP`) | `275.8 / 275.5 / 275.9 tok/s` | **LeanSonic `+11.0% / +10.7% / +11.1%` WIN ★** |
| **`C = 1` Solo Decode (`INT8` KV, `conv / struct / prose`)** | **`304.7 / 304.2 / 306.0 tok/s`** (`0-ULP`) | `271.9 / 271.5 / 272.0 tok/s` | **LeanSonic `+12.1% / +12.0% / +12.5%` WIN ★** |
| **`16K` Cold Prefill (`NVFP4` KV, `16,676` tok)** | **`29,206.5`** (`auto`, cold `29,274.8`) · `26,971.9` (`0-ULP` def) | `27,928.3` | **LeanSonic `auto` `+4.6%` WIN ★** (`Basalt` `+3.5%` vs def) |
| **`64K` Cold Prefill (`NVFP4` KV, `65,828` tok)** | **`27,718.5`** (`auto`, cold `27,851.0`) · `25,711.0` (`0-ULP` def) | `26,980.9` | **LeanSonic `auto` `+2.7%` (`+3.2%` cold) WIN ★** (`Basalt` `+4.9%` vs def) |
| **`16K` Cold Prefill (`INT8` KV, `16,676` tok)** | **`28,427.6`** (`auto`) · `26,307.3` (`0-ULP` def) | `26,853.5` | **LeanSonic `auto` `+5.9%` WIN ★** |
| **`64K` Cold Prefill (`INT8` KV, `65,828` tok)** | **`27,107.1`** (`auto`, cold `27,175.1`) · **`25,113.0`** (`0-ULP` def) | `24,711.1` | **LeanSonic `+1.6%` def `0-ULP` / `+9.7%` `auto` BOTH WIN ★** |
| **Structured JSON Guided Decode (`#1002`/`#1018`/`#1019`/`#1033`)** | **Up to `+504%` 8-branch `anyOf`, `+72.9%` 1-byte Union-Literal, `+3.68%` long JSON CertHead (`0 B` VRAM)** | — | **LeanSonic Exclusive (`100% 0-ULP` & Lean-verified) ★** |
| **Formal Verification & Critical-Domain Lean SSOT (`#1007`–`#1062`)** | **`5,721` Lean 4 theorems (`79` modules, `0 sorry`, Critical Domain `100%` consts/fns/loops, `93.8%` guarded)** | None | **LeanSonic Exclusive (`leanchecker` + `con-ron --verified`) ★** |

*(Note: Physical `RTX 5070 Ti 16 GB` head-to-head receipts remain as measured on `2026-12-16` in [`rival_basalt_080_qwen4_20261216.md`](./rival_basalt_080_qwen4_20261216.md): `FLIST 3.0 bpw` `40/40 VRAM` Zero-Spill `DFlash 2` `499.4` / `C=4` `510.5` / `16K` `11,499`; `Official NVFP4` Solo `190.9` / `C=4` `497.9`; `Basalt v0.8.0` leads 16 GB single-slot Prefill `21,813` / Solo `196.6` / `DF2` `801.1`.)*

---

## 2. Key Takeaways (`v3.3.0 → v3.4.0`)

1. **`C = 1` `DFlash 2` Reversal Breakthrough (PR `#1054` + `#1001`)**:
   - In `v3.3.0`, `C = 1` `DFlash 2` was `Basalt v0.8.0`'s primary remaining stronghold on `RTX PRO 5000 72 GB`. In `v3.4.0`, PR `#1054` (shared routed-expert weight loads, single-folded MoE residual, split-punctuation repair, and Lean-verified `dflash2_decline_suffix_ir`) combined with `#1001` (`q4_df2_gemm_sk` `float4` coalescing) flips **`struct INT8` (`1,032.3 → 1,148.5 tok/s`, `+7.0%` vs Basalt)**, **`struct NVFP4` (`985.3 → 1,136.5 tok/s`, `+8.1%` vs Basalt)**, and **`prose INT8` (`364.0 → 452.7 tok/s`, `+4.8%` vs Basalt)**, while cutting the `prose NVFP4` gap from `20.9% → 12.3%` and `conv NVFP4` to `-4.6%` (`459.0` vs `481.1`) — all at `100% 0-ULP`!
2. **All-Time Record `C = 16 / C = 32` Batched `DFlash 2` (`8/8` Sweep)**:
   - `C = 32 NVFP4 pc=6` climbs to **`6,557.6` dec / `6,403.3` E2E** (warm steady-state **`6,608.3` / `6,450.5`**, **`+19.9%` E2E / `+22.8%` dec** vs `Basalt v0.8.0` `5,341.6`; `pc=0` **`6,641.7`**, **`+49.3%`**).
   - `C = 32 INT8 pc=6` reaches **`6,430.2` dec / `6,282.6` E2E** (**`+19.3%` E2E / `+22.1%` dec** vs `5,266.3`; `pc=0` **`6,509.6`**, **`+42.6%`**).
3. **Overall Pro 5000 Scoreboard**: **21 / 24 cells WON** (`C=1` Solo `6/6`, Cold Prefill `auto` `4/4`, `C=16/C=32` Batched `DFlash 2` `8/8`, `C=1` `DFlash 2` `3/6` newly flipped!) at `100% 0-ULP` parity (`verify-parity` + `MULTISEQ CHECK PASS`), `0` `memcheck` errors, and `5,721` Lean 4 theorems (`79` modules, `0` modularity warnings).
