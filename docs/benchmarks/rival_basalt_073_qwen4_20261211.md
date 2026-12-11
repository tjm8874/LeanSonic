# Rival Benchmark Showdown (`#720`, refreshed post-`#730`/`#731`/`#757`) — `LeanSonic v2.23.0+` (`30db109`) vs `Basalt v0.7.3` on `Qwen4-35B-A3B NVFP4` (`2026-12-11` UTC)

![Head-to-Head Showdown 2026-12-11: LeanSonic v2.23.0+ vs Basalt v0.7.3](./rival_basalt_073_qwen4_20261211.svg)

- **Measurement Date (UTC)**: `2026-12-11` (LeanSonic side refreshed post-`#730`, `#731`, `#757` @ `30db109`)
- **Flagship Hardware**: **NVIDIA RTX PRO 5000 72 GB Blackwell** (`sm_120a`, `110` SMs, `96 MiB` L2, `300 W`, Driver `595.99.02`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`)
- **Consumer 16 GB Reference**: **NVIDIA GeForce RTX 5070 Ti 16 GB** (`sm_120a`, `70` SMs, Driver `595.99.02`)
- **LeanSonic Target**: **`v2.23.0+` (`30db109`, MIT)** — `Qwen4-35B-A3B NVFP4` (`MTP 1207` + `DFlash 2`, `PresetB-Q6Q8`, `100% 0-ULP` default, opt-in `--prefill-dense-nvfp4 auto`, **`2,653` Lean 4 theorems**, `0 sorry`, `0` custom axioms, verified by `leanchecker` + `con-ron --verified`)
- **Basalt Target**: **[`jesdga95/basalt`](https://github.com/jesdga95/basalt) `v0.7.3` (`fc721dec25`, official Linux x64 release, MIT)** — `Qwen4-35B-A3B-NVFP4.basalt` (`34.38 GB`, `--ple-io ram`, `--drafter dflash2`, including `NVFP4 K/V on the tensor cores`, wide-window `Q8_0` MMA, and two-chain batch windows)
- **JSON Receipt**: [`rival_basalt_073_qwen4_20261211.json`](./rival_basalt_073_qwen4_20261211.json) · **Prefill `#757` Receipt**: [`prefill_30k_757_20261211.md`](./prefill_30k_757_20261211.md) · **Multi-Slot `#730` Receipt**: [`multiseq_dflash2_730_20261211.md`](./multiseq_dflash2_730_20261211.md)
- **Japanese Infographic**: [`rival_basalt_073_qwen4_20261211.ja.svg`](./rival_basalt_073_qwen4_20261211.ja.svg)

---

## 1. Flagship Head-to-Head (`RTX PRO 5000 72 GB`, `N = 5` Median, `2026-12-11`)

| Workload / Metric (`Qwen4-35B-A3B NVFP4`) | `LeanSonic v2.23.0+` (`30db109`) | `Basalt v0.7.3` (`fc721dec25`) | Winner & Fair Delta |
| :--- | ---: | ---: | :--- |
| **`16K` Cold Prefill (`NVFP4` KV, `16,676` tok)** | **`27,812.7`** (`0-ULP` def, cold `27,946.6`) · **`29,899.0`** (`auto`, cold `30,242.1`) | `26,596` (`26,599 ± 285`, `NVFP4 K/V on TC`) | **LeanSonic `+4.6%` default `0-ULP` WIN ★** (`+12.4%` opt-in WIN ★) |
| **`64K` Cold Prefill (`NVFP4` KV, `65.6K–66.6K` tok)** | `24,393.2` (`#731` `0-ULP`) · **`28,148.1`** (`auto`, cold `28,416.9`) | `25,388` (`25,444 ± 252`, `NVFP4 K/V on TC`) | **LeanSonic `+10.9%` opt-in WIN ★** |
| **`16K` Cold Prefill (`INT8` KV, `16,676` tok)** | **`27,078.6`** (`0-ULP` ABBA med, cold **`27,442.7`**) | `27,160` (`27,127 ± 329`) | **Statistical Tie (`-0.3%` med / `+1.0%` cold WIN ★) at `0-ULP`** |
| **`64K` Cold Prefill (`INT8` KV, `65.8K–66.6K` tok)** | **`25,600.2`** (`#731` opt-in ref) | `24,728` (`24,657 ± 348`) | **LeanSonic `+3.5%` opt-in WIN ★** |
| **`C = 1` Solo Decode (`INT8` KV, `conv / struct / prose`)** | **`276.9 / 276.2 / 276.6 tok/s`** (`0-ULP`) | `260 / 259 / 259 tok/s` | **LeanSonic `+6.5% / +6.6% / +6.8%` WIN ★** |
| **`C = 1` Solo Decode (`NVFP4` KV, `conv / struct / prose`)** | **`277.1 / 276.4 / 277.3 tok/s`** (`0-ULP`) | `263 / 261 / 262 tok/s` | **LeanSonic `+5.4% / +5.9% / +5.8%` WIN ★** |
| **`C = 1` `DFlash 2` (`struct`, `INT8` KV)** | `982.4 tok/s` (`0-ULP`, `92.1%` acc) | **`998.5 tok/s`** (`93.5%` acc) | Basalt `+1.6%` (near-tie) |
| **`C = 1` `DFlash 2` (`struct`, `NVFP4` KV)** | **`1,004.3 tok/s`** (`0-ULP`, `94.5%` acc) | `1,003.7 tok/s` (`94.9%` acc) | **Statistical Tie (`+0.06%`) ★** |
| **`C = 1` `DFlash 2` (`conv`, `INT8 / NVFP4` KV)** | `289.3 / 339.6 tok/s` (`0-ULP`) | **`490.2 / 473.7 tok/s`** (`67.8% / 65.5%` acc) | Basalt `+69.4% / +39.5%` |
| **`C = 1` `DFlash 2` (`prose`, `INT8 / NVFP4` KV)** | `319.0 / 299.2 tok/s` (`0-ULP`) | **`372.9 / 362.7 tok/s`** (`60.1% / 60.0%` acc) | Basalt `+16.9% / +21.2%` |
| **`C = 16` Batched `DFlash 2` (`struct`, `INT8` KV)** | **`4,261.4 tok/s`** (`#730`, `pc=0`, `0-ULP`) | `2,956.3` (`pc=0`) / **`5,618.4`** (`pc=6`) | **LeanSonic `+44.1%` vs `pc=0` WIN ★** (Basalt `+31.8%` with `pc=6`) |
| **`C = 32` Batched `DFlash 2` (`struct`, `INT8` KV)** | **`5,578.1 tok/s`** (`#730`, `pc=0`, `0-ULP`) | `3,576.7` (`pc=0`) / **`6,511.0`** (`pc=6`) | **LeanSonic `+56.0%` vs `pc=0` WIN ★** (Basalt `+16.7%` with `pc=6`) |
| **`C = 16` Batched `DFlash 2` (`struct`, `NVFP4` KV)** | **`4,410.1 tok/s`** (`#730`, `pc=0`, `0-ULP`) | `2,741.8` (`pc=0`) / **`5,455.2`** (`pc=6`) | **LeanSonic `+60.8%` vs `pc=0` WIN ★** (Basalt `+23.7%` with `pc=6`) |
| **`C = 32` Batched `DFlash 2` (`struct`, `NVFP4` KV)** | **`5,802.1 tok/s`** (`#730`+`#757`, `pc=0`, `0-ULP`) | `3,367.8` (`pc=0`) / **`6,307.9`** (`pc=6`) | **LeanSonic `+72.3%` vs `pc=0` WIN ★** (Basalt `+8.7%` with `pc=6`) |
| **Long-Context `DFlash 2` (`NVFP4` KV, `#704` Ref)** | **`250.8` (`101K` Recall) / `555.0` (`65K` Non-Recall)** | — (not in `basalt-bench`) | **LeanSonic Verified Long-Ctx ★** |
| **Formal Proofs & Independent Kernel Replay** | **`2,653` Lean 4 theorems** (`leanchecker` + `con-ron --verified`, `0 sorry`) | None | **LeanSonic Exclusive ★** |

---

## 2. Consumer 16 GB Reference (`NVIDIA GeForce RTX 5070 Ti 16 GB`)

| Profile (`Qwen4-35B-A3B`) | `LeanSonic v2.23.0+` (`30db109`) | Notes |
| :--- | ---: | :--- |
| **`Official NVFP4` 16 GB (`#703` + `#757`)** | **`155–215 tok/s`** (`Solo`/`DFlash 2`) · **`4,557 tok/s`** (`16K auto`) | Per-layer Bevy + Q8 `lm_head`, `0 OOM`, `100% 0-ULP` |
| **`FLIST 3.0 bpw` (`#719`, `40/40 VRAM` Zero-Spill)** | **`11,497.2 tok/s`** (`16K` Cold Prefill) · **`161.8`** (`Solo`) · **`442.1`** (`C=4`) | `5.17×` vs `v2.20.0`, `0-ULP`, `memcheck 0 errors` |

---

## 3. Reversals Achieved Since Initial `#720` Baseline (`#730` + `#731` + `#757`)

1. **Cold Prefill Reversed Even at Default `0-ULP` (`#731` + `#757`)**: Moving QSA `NVFP4` KV prefill onto native Blackwell `QMMA.SF.16832.F32.E4M3.E2M1` (`#731`) plus 8 `100% 0-ULP` kernel levers (`#757`) pushed `16K NVFP4` default `0-ULP` from `21,005 → 27,812.7 tok/s` (`+32.4%`, beating Basalt `v0.7.3` `NVFP4` `26,596` by `+4.6%` and `INT8` `27,160` by `+2.4%` with zero opt-in flags!), and `--prefill-dense-nvfp4 auto` to **`29,899.0 tok/s` ABBA median / `30,242.1 tok/s` cold** (`64K`: **`28,148.1 / 28,416.9 tok/s`**).
2. **`C = 16 / C = 32` Batched `DFlash 2` (`pc=0`) Reversed by `+44%` to `+72%` (`#730` + `#757`)**: Fixing `pf_ple_key` arena aliasing + `BM=64` FP8 HC TC + `r4m16` BF16 GEMV jumped `C = 32 NVFP4` from `2,940 → 5,802.1 tok/s` (`+97.4%`, beating Basalt `pc=0` `3,367.8` by **`+72.3%`** and closing to within `8.7%` of Basalt `pc=6` without prefix-caching!).

---

## 4. Remaining Bottleneck Targets (Actionable Roadmap)

1. **`C = 1` `DFlash 2` Short-Prompt `conv` / `prose` Acceptance Gap (`-17%` to `-69%`)**: `struct` (`NVFP4`) is a tie (`1,004.3 vs 1,003.7 tok/s`), while `conv`/`prose` acceptance (`31–36%` vs Basalt `60–68%`) remains an open drafter calibration / tap-alignment opportunity.
2. **Prefix-Cached Multi-Slot Batching (`pc=6` vs `pc=0`) & Dual-Chain Batched CUDA Graphs**: Closing the remaining `8.7%–16.7%` gap vs Basalt `pc=6` (`6,308 / 6,511 tok/s`) via two-chain batched verify+draft graphs (`#755`).
