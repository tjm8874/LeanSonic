# Rival Benchmark Watch Update — `LeanSonic v2.16.0 (54bd569)` vs `Basalt v0.7.1 (main@f60662b97e)` on `Qwen4-35B-A3B NVFP4` (`2026-12-07` UTC)

- **Measurement Date (UTC)**: `2026-12-07` (post-`#530` / `#531` / `#532` / `#533` / `#534` release wave: `v2.12.0` → `v2.16.0`)
- **LeanSonic Target**: **`v2.16.0` (`54bd569`, MIT)** — `PresetB-Q6Q8` (`NVFP4` MoE + `Q6`/`Q8` Dense/HC + `W8A8` Stream-K / `W4A4` 1-Term NVFP4 Prefill `#530` + Batched `C=1..32` `DFlash 2` `#531` + Rollback-Free Weaver Tree `#532` + Unified `CurveK`/`TAPS` `#533` + `16 GB` Spill Bevy Runahead `#534`)
- **Basalt Target**: **`Basalt v0.7.1 (main@f60662b97e)` + Official `34.38 GB` `jesdga/Qwen4-35B-A3B-Basalt` Pack** (from [`rival_basalt_v070_qwen4_20261207.md`](./rival_basalt_v070_qwen4_20261207.md))
- **Hardware**: **NVIDIA RTX PRO 5000 72 GB Blackwell** (`sm_120a`, `300 W` power limit, Driver `595.99.02`, `nvcc V13.0.88`, exclusive `flock`)
- **Comparison Methodology Note (`#574`)**: `Basalt v0.7.1` baselines are carried from the same-machine [`rival_basalt_v070_qwen4_20261207.json`](./rival_basalt_v070_qwen4_20261207.json) session (not re-interleaved ABBA with `v2.16.0`); Prefill headline values report cold `run 0` with warm `run 1` explicitly shown in parentheses.
- **Reproduce**: See [`tools/repro_headline.sh`](../../tools/repro_headline.sh) and [`docs/benchmarks/README.md`](./README.md) (Basalt pinned at `f60662b97e`).
- **Machine-Readable Receipt**: [`rival_basalt_v071_qwen4_20261207_v2160.json`](./rival_basalt_v071_qwen4_20261207_v2160.json)

## 1. Executive Summary (`v2.11.0` → `v2.16.0` Transformation)

Across `#530`–`#534`, `LeanSonic v2.16.0` closes the `16K`/`64K` Prefill gap (`+61%..+69%`), overtakes `Basalt v0.7.1` on **`16K` & `64K` `FP16` Prefill (`+1.4%` / `+4.4%` cold; `+0.6%` / `+4.0%` run 1)**, extends its **`Solo` lead (`+6.1%..+6.4%`)**, surges **`+25.1%` to `+37.1%` ahead on matched `gen 256` `C = 4 / 8 / 32` Batched `DFlash 2`** (`+39.1%` at `gen 512`), and adds **`1.61×–2.36×` `0-ULP` Bevy runahead acceleration** on `16 GB` Spill tiers — while preserving `-33.9%` Host RAM, `-3.1` to `-4.9 GiB` Peak VRAM, `100% 0-ULP` bit-exactness, `STACK: 0`, `memcheck 0 errors`, and `0 sorry` Lean 4 proofs. *(Note on BF16 KLD: LeanSonic's `0.0015` is measured on `real_code_16k.txt`, whereas Basalt's `0.0196` is a published doc citation on 28 written conversations — different corpora, so they are reported separately without a direct ratio claim.)*

## 2. Side-by-Side Comparison (`RTX PRO 5000 72 GB`, `300 W`)

| Workload / Metric | `LeanSonic v2.11.0` (`#526`) | `Basalt v0.7.1` (`f60662b97e`) | **`LeanSonic v2.16.0` (`54bd569`)** | `v2.16.0` vs `Basalt v0.7.1` |
| :--- | ---: | ---: | ---: | :--- |
| **`16K` Uncached Prefill (`FP16` KV, `16,676` tok)** | `14,082.7 tok/s` | `22,907.7 tok/s` | **`23,218.9 tok/s`** (`23,044.6` run 1) | **LeanSonic `+1.4%` WIN ★** (`+64.9%` vs `v2.11.0`) |
| **`16K` Uncached Prefill (`INT8` KV, `16,676` tok)** | `14,073.0 tok/s` | **`24,117.8–24,451.8 tok/s`** | **`23,767.9 tok/s`** (`23,632.5` run 1) | Near-tie (`-1.5%..-2.8%`, `+68.9%` vs `v2.11.0`) |
| **`64K` Uncached Prefill (`FP16` KV; LS `65,828` vs Basalt `66,617` tok)** | `13,497.0 tok/s` | `20,798.4 tok/s` | **`21,721.3 tok/s`** (`21,639.2` run 1) | **LeanSonic `+4.4%` (`+4.0%` run 1) WIN ★** (`+60.9%` vs `v2.11.0`) |
| **`64K` Uncached Prefill (`INT8` KV; LS `65,828` vs Basalt `66,617` tok)** | `13,482.0 tok/s` | **`22,853.2–23,003.6 tok/s`** | **`22,349.3 tok/s`** (`22,259.3` run 1) | Near-tie (`-2.2%..-2.8%`, `+65.8%` vs `v2.11.0`) |
| **Short `Solo` (`conv / prose / struct`, `--spec 0`)** | `272.6 / 270.6 / 264.3` | `259.4 / 259.1 / 259.2` | **`275.2 / 275.0 / 275.7 tok/s`** | **LeanSonic `+6.1% / +6.1% / +6.4%` WIN ★** |
| **Single-Stream `DFlash 2` (`struct / conv / prose`)** | `920.1 / 441.0 / 352.1` | **`968.5–974.3 / 472.3 / 361.8`** | `875.3 (gen 256) / 351.8 / 349.7` | Basalt leads `C=1` `DFlash 2` |
| **`C = 4` `struct.ids` Batched `DFlash 2` (`gen 256`)** | `729.5 tok/s` (`spec=0`) | `1,500.9 tok/s` | **`1,960.7 tok/s`** (`94.0%` acc) | **LeanSonic `+30.6%` WIN ★** (`2.69×` vs `v2.11.0`) |
| **`C = 8` `struct.ids` Batched `DFlash 2` (`gen 256`)** | `1,060.9 tok/s` (`spec=0`) | `2,078.9 tok/s` | **`2,600.8 tok/s`** (`94.0%` acc) | **LeanSonic `+25.1%` WIN ★** (`2.45×` vs `v2.11.0`) |
| **`C = 32` `struct.ids` Batched `DFlash 2` (`gen 256` matched / `gen 512`)** | `1,468.0 tok/s` (`spec=0`) | `2,761.0 tok/s` (`gen 256`) | **`3,786.1`** (`gen 256`) / `3,841.3` (`gen 512`) | **LeanSonic `+37.1%` matched (`gen 256`) WIN ★** (`+39.1%` @ `gen 512`) |
| **`C = 32` Mixed Batched `DFlash 2` (`--curvek`)** | `1,567.2 tok/s` | `1,833.5 tok/s` | **`1,810.6–1,890.8 tok/s`** | **Tie / LeanSonic `+3.1%` peak ★** |
| **`16 GB` Spill Tier (`C=4` / `C=8` Bevy `#534`)** | `37.4 / 90.5 tok/s` | — | **`87.7–94.0 / 146.1 tok/s`** (`2.36×` / `1.61×`) | **LeanSonic Exclusive (`0-ULP`) ★** |
| **Host RAM / Peak VRAM / `BF16` KLD** | `23.04 GiB` / `22.7–23.2 GiB` | `34.84 GiB` / `26.3–27.6 GiB` | **`23.04 GiB` / `22.5–23.2 GiB` / `0.0015` KLD** | **LeanSonic `-33.9%` RAM / `-3.1..4.9 GiB` VRAM ★** |
