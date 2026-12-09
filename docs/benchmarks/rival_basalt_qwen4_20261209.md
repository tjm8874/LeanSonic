# Rival Benchmark Showdown (`#644`) — `LeanSonic v2.21.0+ (1e6d90b)` vs `Basalt v0.7.2+ (14e0a6c21)` on `Qwen4-35B-A3B NVFP4` (`2026-12-09` UTC)

![Head-to-Head Showdown 2026-12-09: LeanSonic 1e6d90b vs Basalt 14e0a6c21](./rival_basalt_qwen4_20261209.svg)

- **Measurement Date (UTC)**: `2026-12-09`
- **Hardware**: **NVIDIA RTX PRO 5000 72 GB Blackwell** (`sm_120a`, `110` SMs, `96 MiB` L2, `300 W` enforced, Driver `595.99.02`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`)
- **LeanSonic Target**: **`v2.21.0+` (`1e6d90b`, MIT)** — `RadixArk/Qwen4-35B-A3B-NVFP4` (`MTP 1207` + `DFlash 2`, `PresetB-Q6Q8`, `100% 0-ULP` default, opt-in `--prefill-dense-nvfp4 auto` `#630`, `2,405` Lean 4 theorems verified by `leanchecker` + `con-ron --verified`)
- **Basalt Target**: **[`jesdga95/basalt`](https://github.com/jesdga95/basalt) `v0.7.2+` (`main@14e0a6c21`, MIT)** — Official `34.38 GB` `Qwen4-35B-A3B-NVFP4.basalt` pack (`--ple-io ram`, `IQ4_NL` PLE, `--drafter dflash2`, including `67bf76a6f` short-prompt folding, `cc674b300` CUDA-graphed batched `DFlash 2`, and `14e0a6c21` parallel GDN commit)
- **Related Part A Report (`jesdga95/basalt#1980`)**: [`basalt_1980_rebench_14e0a6c21_20261209.md`](./basalt_1980_rebench_14e0a6c21_20261209.md)
- **JSON Receipt**: [`rival_basalt_qwen4_20261209.json`](./rival_basalt_qwen4_20261209.json)

---

## 1. Side-by-Side Results (`RTX PRO 5000 72 GB`, `300 W`, `2026-12-09`)

| Workload / Metric | `LeanSonic v2.21.0+` (`1e6d90b`) | `Basalt v0.7.2+` (`14e0a6c21`) | Winner & Delta |
| :--- | ---: | ---: | :--- |
| **`16K` Cold Prefill (`INT8` KV, `16,676` tok)** | `24,446.9` (`0-ULP`) · **`25,892.1`** (`--prefill-dense-nvfp4 auto`, peak `26,015.0`) | **`27,106.3 tok/s`** | Basalt `+4.7%` vs opt-in (`+10.9%` vs `0-ULP`) |
| **`64K` Cold Prefill (`INT8` KV, `65,828` tok)** | `23,068.3` (`0-ULP`) · **`24,270.4`** (`--prefill-dense-nvfp4 auto`, peak `24,370.8`) | **`25,338.6 tok/s`** | Basalt `+4.4%` vs opt-in (`+9.8%` vs `0-ULP`) |
| **`16K` Cold Prefill (`FP16` KV)** | `23,684.8 tok/s` | **`25,449.4 tok/s`** | Basalt `+7.5%` |
| **`64K` Cold Prefill (`FP16` KV)** | `22,137.7 tok/s` | **`22,536.3 tok/s`** | Basalt `+1.8%` (near-tie) |
| **`16K / 64K` Cold Prefill (`NVFP4` KV, `5,760 B/tok`)** | **`23,732.8 / 22,268.9`** (`0-ULP`) · **`25,270.5 / 23,594.4`** (opt-in) | — (unsupported) | **LeanSonic Exclusive (`1M` ctx in `28.6 GiB`) ★** |
| **Short `Solo` (`conv / struct / prose`, `--spec 0`)** | **`276.3 / 275.8 / 276.8 tok/s`** | `261.8 / 265.5 / 265.9 tok/s` | **LeanSonic `+5.5% / +3.9% / +4.1%` WIN ★** |
| **`C = 1` `DFlash 2` (`struct.ids`, `gen 256`)** | `1,015.7 tok/s` (`0-ULP`) | **`1,038.6 tok/s`** | Basalt `+2.3%` |
| **`C = 1` `DFlash 2` (`conv.ids`, `gen 256`)** | `387.9 tok/s` | **`495.0 tok/s`** | Basalt `+27.6%` |
| **`C = 1` `DFlash 2` (`prose.ids`, `gen 256`)** | `374.5 tok/s` | **`421.7 tok/s`** | Basalt `+12.6%` |
| **`C = 4` Batched `DFlash 2` (`struct`, `gen 256`)** | `1,996.4 tok/s` | **`2,144.0`** (`pc=0`) / **`2,421.8`** (`pc=6`) | Basalt `+7.4%` (`pc=0`) / `+21.3%` (`pc=6`) |
| **`C = 8` Batched `DFlash 2` (`struct`, `gen 256`)** | `2,710.6 tok/s` | **`3,460.9`** (`pc=0`) / **`3,952.6`** (`pc=6`) | Basalt `+27.7%` (`pc=0`) / `+45.8%` (`pc=6`) |
| **`C = 16` Batched `DFlash 2` (`struct`, `gen 256`)** | `3,569.2 tok/s` | **`4,040.3`** (`pc=0`) / **`4,912.6`** (`pc=6`) | Basalt `+13.2%` (`pc=0`) / `+37.6%` (`pc=6`) |
| **`C = 32` Batched `DFlash 2` (`struct`, `gen 256`)** | `3,940.3 tok/s` | **`4,553.8`** (`pc=0`) / **`5,639.9`** (`pc=6`) | Basalt `+15.6%` (`pc=0`) / `+43.1%` (`pc=6`) |
| **Host RAM (`VmHWM`, `8K` `INT8` KV)** | **`13.46 GiB`** (`--ple-quant iq4_nl`) · **`0.25 GiB`** (`--engram-ssd`) · `24.80 GiB` (`q8`) | `14.68 GiB` (`IQ4_NL` PLE) | **LeanSonic `-8.3%` (`iq4_nl`) / `-98.3%` (`--engram-ssd`) WIN ★** |
| **Formal Proofs & Independent Kernel Replay** | **`2,405` Lean 4 theorems** (`leanchecker` + `con-ron --verified`, `0 sorry`) | None | **LeanSonic Exclusive ★** |

---

## 2. Engineering Takeaways & Next Targets

1. **Prefill Gap Narrowed to `4.4–4.7%`**: With `#630` (`--prefill-dense-nvfp4 auto`), LeanSonic's `16K`/`64K` `INT8` Prefill reached **`25,892` / `24,270 tok/s`** (peak `26,015` / `24,371`), closing the gap against `Basalt 14e0a6c21` (`27,106` / `25,339 tok/s`) from `-15.6%` down to **`-4.5%`**, while retaining exclusive `NVFP4` KV (`5,760 B/tok`, `25,271 tok/s`).
2. **Basalt `14e0a6c21` Multi-Slot Leap (`C = 16 / 32`)**: Between `edd6adeff8` and `14e0a6c21`, Basalt's CUDA-graphed batched `DFlash 2` (`cc674b300`), short-prompt folding (`67bf76a6f`), and parallel GDN commit (`14e0a6c21`) lifted `C = 32` from `3,277 → 4,554` (`pc=0`) / `5,640 tok/s` (`pc=6`), overtaking LeanSonic (`3,940 tok/s`) and giving LeanSonic a clear next optimization target for `C = 8..32` batched verify + GDN commit overlap.
3. **LeanSonic Clear Wins**: Solo decode (`+3.9%–5.5%` across all 3 prompts), Host RAM (`13.46 GiB` with `--ple-quant iq4_nl` vs `14.68 GiB`, or `0.25 GiB` with `--engram-ssd`), exclusive `NVFP4` KV (`1M` context in `28.6 GiB`), and `2,405` independently re-verified Lean 4 theorems.
