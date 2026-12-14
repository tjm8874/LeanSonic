# Rival Benchmark Showdown (`v2.26.0`) — `LeanSonic v2.26.0` (`c498f63`) vs `Basalt v0.7.3` (`fc721dec25`) on `RTX PRO 5000 72 GB` & `RTX 5070 Ti 16 GB` (`2026-12-14` UTC)

![Head-to-Head Showdown 2026-12-14: LeanSonic v2.26.0 vs Basalt v0.7.3](./rival_basalt_073_qwen4_20261214.svg)

- **Measurement Date (UTC)**: `2026-12-14` (Fresh full re-measurement on `main @ c498f63` covering all 27 PRs since `v2.25.0`, including `#770`, `#870`, `#871`, `#845`, `#838`, `#834`, `#829`, `#808`, `#841`, `#761`, `#824`, `#775`, `#776`)
- **Workstation Hardware**: **NVIDIA RTX PRO 5000 72 GB Blackwell** (`sm_120a`, `110` SMs, `96 MiB` L2, `300 W`, Driver `595.99.02`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`)
- **Consumer 16 GB Hardware**: **NVIDIA GeForce RTX 5070 Ti 16 GB** (`sm_120a`, `70` SMs, `300 W`, Driver `595.99.02`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`)
- **LeanSonic Target**: **`v2.26.0` (`c498f63`, MIT)** — `Qwen4-35B-A3B` Official `NVFP4` (`MTP 1207` + `DFlash 2`, `PresetB-Q6Q8`, `100% 0-ULP` default, zero-copy `--prefix-cache-slots` `pc=6`, `#870` direct-decode NVFP4 TC QSA, opt-in `--bounded-kv merge`, `--engram-ssd-source` BF16, `FLIST 3.0 bpw` `40/40 VRAM` Zero-Spill, and `Qwen3.8-Flash-Next` opt-in DMTP; **`3,461` Lean 4 theorems across `47` modules**, `0 sorry`, `0` custom axioms, verified by `leanchecker` + `con-ron --verified`)
- **Basalt Target**: **[`jesdga95/basalt`](https://github.com/jesdga95/basalt) `v0.7.3` (`fc721dec25`, latest official Linux x64 release, MIT)** — `Qwen4-35B-A3B-NVFP4.basalt` (`34.38 GB`, `--ple-io ram`, `--drafter dflash2` / `--spec 0`, measured on both `RTX PRO 5000 72 GB` and physical `RTX 5070 Ti 16 GB`)
- **JSON Receipt**: [`rival_basalt_073_qwen4_20261214.json`](./rival_basalt_073_qwen4_20261214.json) · **Multi-Slot `pc=6` `#770`**: [`multiseq_prefix_cache_pc6_20261214.md`](./multiseq_prefix_cache_pc6_20261214.md) · **NVFP4 TC QSA `#870`**: [`nvfp4_tc_qsa_decode_870_20261214.md`](./nvfp4_tc_qsa_decode_870_20261214.md) · **Bounded KV Merge `#871`**: [`bounded_kv_merge_recall_871_20261214.md`](./bounded_kv_merge_recall_871_20261214.md) · **Qwen3.8 DMTP `#845`**: [`qwen38_dmtp_845_20261214.md`](./qwen38_dmtp_845_20261214.md)
- **Japanese Infographic**: [`rival_basalt_073_qwen4_20261214.ja.svg`](./rival_basalt_073_qwen4_20261214.ja.svg)

---

## 1. Workstation Tier Head-to-Head (`RTX PRO 5000 72 GB`, `N = 5` Median, `2026-12-14`)

| Workload / Metric (`Qwen4-35B-A3B NVFP4`) | `LeanSonic v2.26.0` (`c498f63`) | `Basalt v0.7.3` (`fc721dec25`) | Winner & Fair Delta |
| :--- | ---: | ---: | :--- |
| **`16K` Cold Prefill (`NVFP4` KV, `16,676` tok)** | **`27,390.8`** (cold `27,702.1`, `0-ULP` def) · **`29,752.3`** (cold **`29,937.1`**, `auto`) | `26,596` (`26,599 ± 285`) | **LeanSonic `+3.0%` def `0-ULP` / `+11.9%` (`+12.6%` cold) WIN ★** |
| **`64K` Cold Prefill (`NVFP4` KV, `65,828` tok)** | **`26,364.6`** (peak `26,470.8`, `0-ULP` def) · **`28,274.0`** (cold **`28,388.6`**, `auto`) | `25,388` (`25,444 ± 252`) | **LeanSonic `+3.8%` def `0-ULP` / `+11.4%` (`+11.8%` cold) WIN ★** |
| **`16K` Cold Prefill (`INT8` KV, `16,676` tok)** | `26,796.8` (`0-ULP` def, cold `26,966.9`) · **`29,044.9`** (cold **`29,162.2`**, `auto`) | `27,160` (`27,127 ± 329`) | **LeanSonic `+6.9%` (`+7.4%` cold) `auto` WIN ★** |
| **`64K` Cold Prefill (`INT8` KV, `65,828` tok)** | **`27,656.6`** (cold **`27,753.2`**, `auto`) | `24,728` (`24,657 ± 348`) | **LeanSonic `+11.8%` (`+12.2%` cold) WIN ★** |
| **`C = 1` Solo Decode (`INT8` KV, `conv / struct / prose`)** | **`298.3 / 297.6 / 298.2 tok/s`** (`0-ULP`) | `260 / 259 / 259 tok/s` | **LeanSonic `+14.7% / +14.9% / +15.1%` WIN ★** |
| **`C = 1` Solo Decode (`NVFP4` KV, `conv / struct / prose`)** | **`298.3 / 297.8 / 298.7 tok/s`** (`0-ULP`) | `263 / 261 / 262 tok/s` | **LeanSonic `+13.4% / +14.1% / +14.0%` WIN ★** |
| **`C = 1` `16K` Long Decode (`NVFP4` KV, `#870` TC QSA)** | **`269.2` Solo (`+4.3%`) · `686.2` `DF2` (`+3.4%`) · `611.1` `C=4` (`+5.6%`)** | — (direct-decode TC parity) | **LeanSonic `6/6` ABBA WIN (`1.68×–1.95×` QSA kernel) ★** |
| **`C = 1` `DFlash 2` (`struct`, `INT8` KV)** | **`1,038.8 tok/s`** (`auto` / **`1,040.6`** `k=7`, `94.1%` acc, `0-ULP`) | `998.5 tok/s` (`93.5%` acc) | **LeanSonic `+4.0%` (`+4.2%` `k=7`) WIN ★** |
| **`C = 1` `DFlash 2` (`struct`, `NVFP4` KV)** | `987.3 tok/s` (`86.7%` acc, `0-ULP`; `#841` `suffix_win=4`) | **`1,003.7 tok/s`** (`94.9%` acc) | Basalt `+1.7%` (`v2.26.0` `#841` adds `+18.9%` on `code_edit` `978.4`) |
| **`C = 1` `DFlash 2` (`prose`, `NVFP4` KV)** | **`374.0 tok/s`** (`46.9%` acc, `0-ULP`) | `362.7 tok/s` (`60.0%` acc) | **LeanSonic `+3.1%` WIN ★** |
| **`C = 1` `DFlash 2` (`prose`, `INT8` KV)** | `359.1` (`auto`) / `362.8 tok/s` (`k=7`, `0-ULP`) | **`372.9 tok/s`** (`60.1%` acc) | Basalt `+3.8%` (`+2.8%` vs `k=7`) |
| **`C = 1` `DFlash 2` (`conv`, `NVFP4 / INT8` KV)** | `418.8 / 358.0 tok/s` (`k=7`: `365.5`, `0-ULP`) | **`473.7 / 490.2 tok/s`** | Basalt `+13.1% / +36.9%` |
| **`C = 16` Batched `DFlash 2` (`INT8`, `pc=0` / `pc=6` `#770`)** | **`4,869.9`** (`pc=0` dec) · **`4,950.8` dec / `4,773.9` E2E** (`pc=6`, `30.6 ms` pf, `0-ULP`) | `2,956.3` (`pc=0`) / **`5,618.4`** (`pc=6`) | **LeanSonic `+64.7%` vs `pc=0` WIN ★** (`pc=6` E2E `+46.6%` vs `pc=0`) |
| **`C = 32` Batched `DFlash 2` (`INT8`, `pc=0` / `pc=6` `#770`)** | **`6,342.1`** (`pc=0` dec) · **`6,379.5` dec / `6,203.1` E2E** (`pc=6`, `33.2 ms` pf, `0-ULP`) | `3,576.7` (`pc=0`) / **`6,511.0`** (`pc=6`) | **LeanSonic `+77.3%` vs `pc=0` WIN ★** (`pc=6` within **`-2.0%`** dec / `-4.7%` E2E!) |
| **`C = 16` Batched `DFlash 2` (`NVFP4`, `pc=0` / `pc=6` `#770`)** | **`4,797.5`** (`pc=0` dec) · **`4,860.6` dec / `4,685.8` E2E** (`pc=6`, `31.4 ms` pf, `0-ULP`) | `2,741.8` (`pc=0`) / **`5,455.2`** (`pc=6`) | **LeanSonic `+75.0%` vs `pc=0` WIN ★** (`pc=6` E2E `+46.6%` vs `pc=0`) |
| **`C = 32` Batched `DFlash 2` (`NVFP4`, `pc=0` / `pc=6` `#770`)** | **`6,259.2`** (`pc=0` dec) · **`6,282.2` dec / `6,108.3` E2E** (`pc=6`, `33.9 ms` pf, `0-ULP`) | `3,367.8` (`pc=0`) / **`6,307.9`** (`pc=6`) | **LeanSonic `+85.9%` vs `pc=0` WIN ★** (`pc=6` within **`-0.4%`** dec / `-3.2%` E2E!) |
| **Bounded Cosine KV Merge (`#871`) & VMM CoW (`#808`/`#829`)** | **`128K +17.8%` (`269.0`, `-1.4 GiB`) · `64K Ink2 +27.7%` (`213.3`) · `32K C=16` `13.3×` TTFT** | — | **LeanSonic Exclusive (`2/2` Needle + `0-ULP` CoW) ★** |
| **Opt-In `Qwen3.8` DMTP (`#845`) & `BF16` Engram SSD (`#838`/`#834`)** | **`Qwen3.8` `336.0 tok/s` (`+18.3%`, `0 B` head VRAM) · `BF16` SSD KLD `-10.1%` · `io_uring` `+10.4%`** | — | **LeanSonic Exclusive (`0-ULP`) ★** |
| **Formal Verification & Independent Kernel Replay** | **`3,461` Lean 4 theorems (`47` modules, `0 sorry`, `50/50` mutations killed)** | None | **LeanSonic Exclusive (`leanchecker` + `con-ron`) ★** |

---

## 2. Consumer 16 GB Head-to-Head (`NVIDIA GeForce RTX 5070 Ti 16 GB`, `2026-12-14`)

Direct physical `RTX 5070 Ti 16 GB` verification (`sm_120a`, `70` SMs, `300 W`, Driver `595.99.02`, `100% 0-ULP` on LeanSonic, `r = 3` mean ± sd on `Basalt v0.7.3`):

| Workload (`Qwen4-35B-A3B` on Physical `RTX 5070 Ti 16 GB`) | `LeanSonic v2.26.0` `Official NVFP4` | `LeanSonic v2.26.0` `FLIST 3.0 bpw` (`40/40 VRAM`) | `Basalt v0.7.3` (`NVFP4` / `INT8` KV) | Fair Assessment |
| :--- | ---: | ---: | ---: | :--- |
| **`C = 1` Solo Decode (`prose / struct / conv`)** | **`195.6 tok/s`** (`prose`, `+1.6%` vs `v2.25`, `0-ULP`) | `179.5 tok/s` (`struct`, `40/40 VRAM`) | `182 / 183 / 180` (`NVFP4`) · `180 / 183 / 179` (`INT8`) | **LeanSonic `+6.9%–+7.5%` Solo WIN ★** |
| **`16K` Cold Prefill (`16,676` tok, `0-ULP` / `auto`)** | `12,025.4` (`0-ULP`) / `12,261.9` (`auto`, `#768` headless; `10,104` w/ `461 MiB` desktop) | `11,769.8 tok/s` (`0-ULP`, `5.29×` vs `v2.20`) | **`20,149` eng / `17,088` wall** (`NVFP4`) · `19,712 / 17,124` (`INT8`) | Basalt leads 16 GB prefill (`+39–64%`, smaller `.basalt` pack fits more resident layers) |
| **`C = 1` `DFlash 2` (`struct`)** | **`238.8 tok/s`** (`+7.4%` vs `v2.25`, `90.2%` acc, `0-ULP`) | **`450.0 tok/s`** (`40/40 VRAM`, `0 OOM`) | **`750 ± 7` (`NVFP4`) / `751 ± 3` (`INT8`)** | Basalt leads 16 GB `DFlash 2` (`+66.7%` vs FLIST) |
| **`C = 1` `DFlash 2` (`prose / conv`)** | **`200.8` (`+7.6%`) / `171.8 tok/s`** (`0-ULP`) | **`247.7 / 220.4 tok/s`** (`40/40 VRAM`, `0 OOM`) | **`278 ± 11 / 331 ± 11`** (`NVFP4`) · `258 / 323` (`INT8`) | Basalt leads 16 GB `DFlash 2` (`prose` within `-10.9%` on FLIST) |
| **`C = 4 / C = 8` Multi-Slot, VMM CoW & Ultra-Long Context** | **`379.8–380.4` (`C=4` distinct) / `556.6` (`C=4` shared) / `219.5` (`C=8`)** · **`#808` `C=4 32K` `9.56×` TTFT** · **`2M–20M` BasinKV+SSD** | **`477.2 tok/s` (`C=4`, `119.3/slot`, `0-ULP`)** | — (single-slot bench) | **LeanSonic Verified 16 GB Multi-Slot, VMM CoW & `1.70×–2.10×` `#870` TC QSA ★** |

---

## 3. Summary of Progress Since `v2.25.0` (27 PRs)

1. **`C = 16 / C = 32` Multi-Slot `pc=6` Parity & Wide-Batch Verify Surge (`#770`)**: Zero-copy read-only shared-prefix KV (`--prefix-cache-slots`) + 4Q shared-KV verify + 2-row interleaved GDN + L2-cached BF16 GEMV lifted `C=32 INT8` from `5,764 → 6,379.5 tok/s` decode (`6,203.1` E2E, `25.2×` faster prefill) and `C=32 NVFP4` from `5,834 → 6,282.2 tok/s` decode (`6,108.3` E2E) — **beating `Basalt v0.7.3 pc=0` by `+77.3%–+85.9%` and closing within `-0.4%` (`NVFP4`) / `-2.0%` (`INT8`) of `Basalt pc=6` at `100% 0-ULP`**.
2. **Direct-Decode NVFP4 Tensor-Core QSA (`#870`) & Bounded Cosine KV Merge (`#871`)**: `#870` delivers `1.68×–2.10×` sparse QSA decode (`4 CTAs/SM` in `64 KiB` carveout) on BOTH `PRO 5000` (`16K Solo +4.30%`, `C=4 16K +5.57%`) and `RTX 5070 Ti 16 GB`; `#871` adds opt-in O(1) cosine KV merging + cold-SSD episodic recall (`Qwen4 128K +17.79%`, `-1,396 MiB`; `Inkling-2 64K +27.73%`, `-1,046 MiB`, `2/2` Needle PASS).
3. **`RTX 5070 Ti 16 GB` Steady Climb + Multi-Model & Serving Expansion**: Physical `RTX 5070 Ti` `Official NVFP4` Solo rose to **`195.6 tok/s`** (`+7.5%` vs physical 16 GB `Basalt v0.7.3`), `DFlash 2` rose `+7.4%–+7.6%` (`238.8` `struct` / `200.8` `prose`), `#808` VMM CoW delivered `9.56×` `C=4 32K` TTFT (`0 OOM`), `#845` shipped opt-in `Qwen3.8` DMTP (`336.0 tok/s`, `+18.3%`, `0 B` extra head VRAM), `#838`/`#834` added original `BF16` Engram SSD (`-10.1%` KLD) + Linux `io_uring` (`+10.4%`), and Lean 4 formal verification expanded by **`+404` theorems (`3,057 → 3,461`, `47` modules)**.
4. **Actionable Next Targets**: (a) Guard `#841` SuffixDrafter triggers on high-EMA `struct` windows to restore `1,070+ tok/s` `NVFP4 struct` alongside `+18.9%` `code_edit`, (b) 16 GB higher-density resident weight packing to close the 16 GB `16K` prefill / `DFlash 2` gap vs `Basalt v0.7.3`, and (c) `C=1` `conv` drafter acceptance.
