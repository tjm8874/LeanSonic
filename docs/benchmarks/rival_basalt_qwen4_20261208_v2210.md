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

## 3. Residual Gaps & Next Optimization Targets

1. **Prefill Gap (`-12.3%` to `-15.6%` vs `Basalt edd6adeff8`)**: Basalt's latest prefill advances lifted `16K INT8` from `24,452 → 27,293 tok/s` (`+11.6%`).
2. **`C = 1` `DFlash 2` Gap**: `struct` narrowed to `-3.4%` (`961.7` vs `996.0`), `prose` now leads (`367.7` vs `366.4`), and `conv` improved to `379.4 tok/s`.
