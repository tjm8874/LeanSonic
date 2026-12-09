# Rival Benchmark Showdown (`#583`) — `LeanSonic v2.21.0+ (302e0d5)` vs `Basalt v0.7.1+ (main@edd6adeff8)` on `Qwen4-35B-A3B NVFP4` (`2026-12-08` UTC)

![Head-to-Head Showdown: LeanSonic v2.21.0+ vs Basalt main@edd6adeff8](./rival_basalt_qwen4_20261208_v2210.svg)

- **Measurement Date (UTC)**: `2026-12-08`
- **Hardware**: **NVIDIA RTX PRO 5000 72 GB Blackwell** (`sm_120a`, `110` SMs, `96 MiB` L2, `300 W` enforced, Driver `595.99.02`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`, exclusive `flock`)
- **LeanSonic Target**: **`v2.21.0+` (`302e0d5`, MIT)** — `RadixArk/Qwen4-35B-A3B-NVFP4` (`MTP 1207` + `DFlash 2`, `PresetB-Q6Q8`, `0%` hot-path diff vs `v2.21.0` `0a5090b`; `100% 0-ULP`, `STACK: 0`, `memcheck --padding 65536` `0 errors`, `2,174` Lean 4 theorems `0 sorry`)
- **Basalt Target**: **[`jesdga95/basalt`](https://github.com/jesdga95/basalt) `v0.7.1+` (`main@edd6adeff8`, MIT)** — Official `34.38 GB` `jesdga/Qwen4-35B-A3B-Basalt` pack (`--ple-io ram`, `IQ4_NL` PLE)
- **Methodology**: Strict **`N = 5` Interleaved `ABBA`** (`AB, BA, AB, BA, AB`) for Prefill (`16K` / `64K`, `INT8` & `FP16` KV) and `C = 1` Decode (`Solo`, `MTP`, `DFlash 2`), plus `N = 5` matched-token `C = 4, 8, 16, 32` (`struct.ids`, `gen 256`, `temp = 0`).
- **JSON Receipt**: [`rival_basalt_qwen4_20261208_v2210.json`](./rival_basalt_qwen4_20261208_v2210.json)

---

## 1. Side-by-Side Results (`N = 5` Medians, `RTX PRO 5000 72 GB`, `300 W`)

| Workload / Metric | `LeanSonic v2.21.0+` (`302e0d5`) | `Basalt v0.7.1+` (`edd6adeff8`) | Winner & Delta |
| :--- | ---: | ---: | :--- |
| **`16K` Cold Prefill (`INT8` KV, `16,676` tok)** | `23,613.7 tok/s` | **`27,293.0 tok/s`** | **Basalt `+15.6%`** (`#584` Track 1) |
| **`16K` Cold Prefill (`FP16` KV, `16,676` tok)** | `22,746.5 tok/s` | **`25,538.0 tok/s`** | **Basalt `+12.3%`** |
| **`16K` Cold Prefill (`NVFP4` KV, `16,676` tok)** | **`22,907.8 tok/s`** | — (unsupported) | **LeanSonic Exclusive (`5,760 B/tok`) ★** |
| **`64K` Cold Prefill (`INT8` KV, `65,828` tok)** | `22,056.7 tok/s` | **`25,224.0 tok/s`** | **Basalt `+14.4%`** (`#584` Track 1) |
| **`64K` Cold Prefill (`FP16` KV, `65,828` tok)** | `21,223.7 tok/s` | **`22,613.0 tok/s`** | **Basalt `+6.5%`** |
| **`64K` Cold Prefill (`NVFP4` KV, `65,828` tok)** | **`21,516.9 tok/s`** | — (unsupported) | **LeanSonic Exclusive (`1M` in `28.6 GiB`) ★** |
| **Short `Solo` (`conv / struct / prose`, `--spec 0`)** | **`277.1 / 276.7 / 277.5 tok/s`** | `259.7 / 259.6 / 259.3 tok/s` | **LeanSonic `+6.7% / +6.6% / +7.0%` WIN ★** |
| **Native `1`-Layer `MTP` (`struct`)** | **`647.1 tok/s`** (`MTP 1207`) | `521.5 tok/s` | **LeanSonic `+24.1%` WIN ★** |
| **Native `1`-Layer `MTP` (`prose`)** | **`356.7 tok/s`** | `350.0 tok/s` | **LeanSonic `+1.9%` WIN ★** |
| **Native `1`-Layer `MTP` (`conv`)** | `373.5 tok/s` | **`393.7 tok/s`** | Basalt `+5.4%` |
| **`C = 1` `DFlash 2` (`struct`)** | `911.7 tok/s` | **`996.0 tok/s`** | **Basalt `+9.2%`** (`#584` Track 2) |
| **`C = 1` `DFlash 2` (`conv`)** | `366.5 tok/s` | **`482.2 tok/s`** | **Basalt `+31.6%`** (`#584` Track 2) |
| **`C = 1` `DFlash 2` (`prose`)** | `363.4 tok/s` | **`366.4 tok/s`** | Near-tie (`-0.8%`) |
| **`C = 4` Batched `DFlash 2` (`struct`, `gen 256`)** | `1,961.8 tok/s` | **`2,119.2`** dec / `1,961.6` e2e | **E2E Tie (`+0.0%`)** / Basalt `+8.0%` dec |
| **`C = 8` Batched `DFlash 2` (`struct`, `gen 256`)** | **`2,684.6 tok/s`** (`2,722.0` `--kv nvfp4`) | `2,799.7` dec / `2,658.4` e2e | **LeanSonic `+1.0%` E2E** / Basalt `+4.3%` dec |
| **`C = 16` Batched `DFlash 2` (`struct`, `gen 256`)** | **`3,559.8 tok/s`** (max `3,562.0`) | `3,151.3` dec / `3,009.8` e2e | **LeanSonic `+13.0%` dec (`+18.3%` E2E) WIN ★** |
| **`C = 32` Batched `DFlash 2` (`struct`, `gen 256`)** | **`3,965.1 tok/s`** (`4,001.7` `--kv nvfp4`) | `3,380.1` dec / `3,277.3` e2e | **LeanSonic `+17.3%` dec (`+21.0%` E2E) WIN ★** |
| **Host RAM (`VmHWM`, `8K` `INT8` KV)** | `24.88 GiB` (`0.25 GiB` w/ `--engram-ssd`) | **`14.68 GiB`** (`IQ4_NL` PLE) | Basalt lower default RAM · LeanSonic `--engram-ssd` `-98%` |
| **Static VRAM (`8K` `INT8` KV)** | `20.1 GiB` (`30.49 GiB` `serve` w/ `C` pool) | `20.46 GiB` (`max-running 1`) | Comparable (`LeanSonic 1M` in `28.6 GiB` `--kv nvfp4`) |
| **Quality (`eval-kld` vs `BF16`, separate corpora)** | **`0.001485`** (`real_code_16k`, `Q8_0` PLE) | `0.0196` (doc ref, `IQ4_NL` PLE) | Reported separately (different corpora) |

---

## 2. Lightweight Refresh (`main @ 9ebd721`, post-`#584`–`#598`, `RTX PRO 5000 72 GB`, `INT8` KV)

Re-measured `LeanSonic main @ 9ebd721` (`N = 5` medians for `C = 1` `DFlash 2`, matched `--same-prompt struct.ids` `gen 256` for `C = 4..32`, `2,234` Lean 4 theorems `0 sorry`) after landing `#584`, `#588`, `#591`, `#595` (MoE `r2` + PDL preload & `65K` FR-Spec Ring), `#596` (`8192`-row chunked prefill yield), `#597` (GDN conv PDL+vec), and `#598`:

| Workload (`INT8` KV, `gen 256`) | `LeanSonic 302e0d5` | `LeanSonic 9ebd721` | `Basalt edd6adeff8` | Delta vs `302e0d5` / vs Basalt |
| :--- | ---: | ---: | ---: | :--- |
| **`C = 1` `DFlash 2` (`struct.ids`)** | `911.7 tok/s` | **`961.7 tok/s`** | `996.0 tok/s` | **`+5.5%`** (gap `-9.2%` → **`-3.4%`**) |
| **`C = 1` `DFlash 2` (`conv.ids`)** | `366.5 tok/s` | **`379.4 tok/s`** | `482.2 tok/s` | **`+3.5%`** (`0-ULP`) |
| **`C = 1` `DFlash 2` (`prose.ids`)** | `363.4 tok/s` | **`367.7 tok/s`** | `366.4 tok/s` | **`+1.2%`** (**LeanSonic `+0.4%` WIN ★**) |
| **`C = 4` Batched `DFlash 2` (`struct.ids`)** | `1,961.8 tok/s` | **`1,964.7 tok/s`** | `2,119.2` dec / `1,961.6` e2e | **`+0.1%`** (**`+0.2%` E2E WIN ★**) |
| **`C = 8` Batched `DFlash 2` (`struct.ids`)** | `2,684.6 tok/s` | **`2,689.0 tok/s`** | `2,799.7` dec / `2,658.4` e2e | **`+0.2%`** (**`+1.2%` E2E WIN ★**) |
| **`C = 16` Batched `DFlash 2` (`struct.ids`)** | `3,559.8 tok/s` | **`3,568.8 tok/s`** | `3,151.3` dec / `3,009.8` e2e | **`+0.3%`** (**`+13.2%` dec / `+18.6%` E2E WIN ★**) |
| **`C = 32` Batched `DFlash 2` (`struct.ids`)** | `3,965.1 tok/s` | **`4,017.5 tok/s`** | `3,380.1` dec / `3,277.3` e2e | **`+1.3%`** (**`+18.9%` dec / `+22.6%` E2E WIN ★**) |

---

## 3. Latest Refresh (`main @ 692983e`, LeanSonic Side Only, post-`#605`–`#611`, `RTX PRO 5000 72 GB`, `INT8` KV)

Updated **LeanSonic side only** (`main @ 692983e`, `2,256` Lean 4 theorems `0 sorry`, `100% 0-ULP` default `q8`, `compute-sanitizer --tool memcheck --padding 65536` `0 errors`; `Basalt edd6adeff8` reference column unchanged) after landing:
- **`#605` (`f69fbe4`)**: `BK = 128` 2-stage NVFP4 MoE Prefill (`+4.31%` `16K`, `+3.94%` `64K`, `5/5` ABBA, [`prefill_605_20261208.md`](./prefill_605_20261208.md))
- **`#607` (`905c57e`)**: `BK = 128` 2-stage FP8/INT8 Stream-K GEMM (`+1.49%` `16K`, `+1.39%` `64K`, `5/5` ABBA, [`prefill_607_20261208.md`](./prefill_607_20261208.md))
- **`#609` (`21681c7`)**: L2-cached (`ld.global.cg`) pipelined NVFP4 MoE verify + `q4_df2_gemm_sk` `g+1` prefetch (`+5.19%` `struct`, `+1.77%` `conv`, `+1.69%` `prose`, `15/15` ABBA, [`dflash2_609_20261208.md`](./dflash2_609_20261208.md))
- **`#611` (`692983e`)**: Opt-in `--ple-quant iq4_nl` 4-bit THP Host PLE (`24.80 → 13.46 GiB` `-45.7%`, `0 B` SSD I/O, [`ple_quant_4bit_20261208.md`](./ple_quant_4bit_20261208.md))

| Workload / Metric (`INT8` KV) | `LeanSonic 302e0d5` | **`LeanSonic 692983e`** | `Basalt edd6adeff8` (unchanged) | Delta vs `302e0d5` / vs Basalt |
| :--- | ---: | ---: | ---: | :--- |
| **`16K` Cold Prefill (`INT8` KV)** | `23,613.7 tok/s` | **`24,879.9 tok/s`** (peak `25,011.6`) | `27,293.0 tok/s` | **`+5.4%`** (gap `-13.5%` → **`-8.8%`**) |
| **`64K` Cold Prefill (`INT8` KV)** | `22,056.7 tok/s` | **`22,981.8 tok/s`** (peak `23,157.3`) | `25,224.0 tok/s` | **`+4.2%`** (gap `-12.6%` → **`-8.9%`**) |
| **`C = 1` `DFlash 2` (`struct.ids`)** | `911.7 tok/s` | **`1,008.6 tok/s`** (`1,003.9` w/ `iq4_nl`) | `996.0 tok/s` | **`+10.6%`** (**LeanSonic `+1.3%` WIN ★ — REVERSED!**) |
| **`C = 1` `DFlash 2` (`conv.ids`)** | `366.5 tok/s` | **`385.0 tok/s`** | `482.2 tok/s` | **`+5.0%`** (`0-ULP`) |
| **`C = 1` `DFlash 2` (`prose.ids`)** | `363.4 tok/s` | **`372.0 tok/s`** | `366.4 tok/s` | **`+2.4%`** (**LeanSonic `+1.5%` WIN ★**) |
| **`C = 1` `Solo` (`conv.ids`, `--spec 0`)** | `277.1 tok/s` | **`277.0 tok/s`** (`276.7` w/ `iq4_nl`) | `259.7 tok/s` | **LeanSonic `+6.7%` WIN ★** |
| **`C = 32` Batched `DFlash 2` (`struct.ids`)** | `3,965.1 tok/s` | **`4,017.5 tok/s`** | `3,380.1` dec / `3,277.3` e2e | **`+1.3%`** (**LeanSonic `+18.9%` dec / `+22.6%` E2E WIN ★**) |
| **Host RAM (`VmHWM`, `8K` `INT8` KV)** | `24.88 GiB` | **`13.46 GiB`** (`--ple-quant iq4_nl`) · `0.25 GiB` (`--engram-ssd`) · `24.80 GiB` (`q8`) | `14.68 GiB` (`IQ4_NL` PLE) | **`-45.7%`** (**LeanSonic `-8.3%` (`-1.22 GiB`) WIN ★**, `0 B` SSD I/O) |

---

## 4. Residual Gaps & Next Optimization Targets

1. **Prefill Gap (`-8.8%` to `-8.9%` vs `Basalt edd6adeff8`)**: Narrowed from `-15.6%` → `-8.8%` (`16K`: `24,879.9`, peak `25,011.6`; `64K`: `22,981.8`, peak `23,157.3`) via `#605` + `#607`.
2. **`C = 1` `DFlash 2` `conv` Gap**: `struct` (`1,008.6` vs `996.0`, `+1.3%`) and `prose` (`372.0` vs `366.4`, `+1.5%`) now both lead Basalt; `conv` improved to `385.0 tok/s` (`+5.0%` vs `302e0d5`, `100% 0-ULP`).
3. **Host RAM Gap — CLOSED**: Opt-in `--ple-quant iq4_nl` (`13.46 GiB`, `0 B` SSD I/O) now undercuts Basalt (`14.68 GiB`) by `1.22 GiB` (`-8.3%`), while `--engram-ssd` remains `0.25 GiB` (`-98.3%`).
