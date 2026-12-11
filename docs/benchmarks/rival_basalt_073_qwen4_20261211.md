# Rival Benchmark Showdown (`#720`) — `LeanSonic v2.23.0+` vs `Basalt v0.7.3` on `Qwen4-35B-A3B NVFP4` (`2026-12-11` UTC)

![Head-to-Head Showdown 2026-12-11: LeanSonic v2.23.0+ vs Basalt v0.7.3](./rival_basalt_073_qwen4_20261211.svg)

- **Measurement Date (UTC)**: `2026-12-11`
- **Flagship Hardware**: **NVIDIA RTX PRO 5000 72 GB Blackwell** (`sm_120a`, `110` SMs, `96 MiB` L2, `300 W`, Driver `595.99.02`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`)
- **Consumer 16 GB Reference**: **NVIDIA GeForce RTX 5070 Ti 16 GB** (`sm_120a`, `70` SMs, Driver `595.99.02`)
- **LeanSonic Target**: **`v2.23.0+`** (`058e5f5` + `Q4PrefillScratch::moe_mid` `off(64)` hotfix, MIT) — `Qwen4-35B-A3B NVFP4` (`MTP 1207` + `DFlash 2`, `PresetB-Q6Q8`, `100% 0-ULP` default, opt-in `--prefill-dense-nvfp4 auto`, **`2,605` Lean 4 theorems**, `0 sorry`, `0` custom axioms, verified by `leanchecker` + `con-ron --verified`)
- **Basalt Target**: **[`jesdga95/basalt`](https://github.com/jesdga95/basalt) `v0.7.3` (`fc721dec25`, official Linux x64 release, MIT)** — `Qwen4-35B-A3B-NVFP4.basalt` (`34.38 GB`, `--ple-io ram`, `--drafter dflash2`, including `NVFP4 K/V on the tensor cores`, wide-window `Q8_0` MMA, and two-chain batch windows)
- **JSON Receipt**: [`rival_basalt_073_qwen4_20261211.json`](./rival_basalt_073_qwen4_20261211.json)
- **Japanese Infographic**: [`rival_basalt_073_qwen4_20261211.ja.svg`](./rival_basalt_073_qwen4_20261211.ja.svg)

---

## 1. Flagship Head-to-Head (`RTX PRO 5000 72 GB`, `N = 5` Median, `2026-12-11`)

| Workload / Metric (`Qwen4-35B-A3B NVFP4`) | `LeanSonic v2.23.0+` (`058e5f5+fix`) | `Basalt v0.7.3` (`fc721dec25`) | Winner & Fair Delta |
| :--- | ---: | ---: | :--- |
| **`16K` Cold Prefill (`INT8` KV, `16,676` tok)** | `22,720.1` (`0-ULP`) · `23,998.2` (`--prefill-dense-nvfp4 auto`) | **`27,160`** (`27,127 ± 329`) | Basalt `+13.2%` vs opt-in (`+19.5%` vs `0-ULP`) |
| **`64K` Cold Prefill (`INT8` KV, `65.8K–66.6K` tok)** | `22,043.6` (`0-ULP`) · `23,299.2` (`--prefill-dense-nvfp4 auto`) | **`24,728`** (`24,657 ± 348`) | Basalt `+6.1%` vs opt-in (`+12.2%` vs `0-ULP`) |
| **`16K` Cold Prefill (`NVFP4` KV, `16,676` tok)** | `21,005.3` (`0-ULP`) · `22,185.2` (`--prefill-dense-nvfp4 auto`) | **`26,596`** (`26,599 ± 285`, `NVFP4 K/V on TC`) | Basalt `+19.9%` vs opt-in (`+26.6%` vs `0-ULP`) |
| **`64K` Cold Prefill (`NVFP4` KV, `65.8K–66.6K` tok)** | `20,514.9` (`0-ULP`) · `21,707.7` (`--prefill-dense-nvfp4 auto`) | **`25,388`** (`25,444 ± 252`, `NVFP4 K/V on TC`) | Basalt `+17.0%` vs opt-in (`+23.8%` vs `0-ULP`) |
| **`C = 1` Solo Decode (`INT8` KV, `conv / struct / prose`)** | **`276.9 / 276.2 / 276.6 tok/s`** (`0-ULP`) | `260 / 259 / 259 tok/s` | **LeanSonic `+6.5% / +6.6% / +6.8%` WIN ★** |
| **`C = 1` Solo Decode (`NVFP4` KV, `conv / struct / prose`)** | **`277.1 / 276.4 / 277.3 tok/s`** (`0-ULP`) | `263 / 261 / 262 tok/s` | **LeanSonic `+5.4% / +5.9% / +5.8%` WIN ★** |
| **`C = 1` `DFlash 2` (`struct`, `INT8` KV)** | `982.4 tok/s` (`0-ULP`, `92.1%` acc) | **`998.5 tok/s`** (`93.5%` acc) | Basalt `+1.6%` (near-tie) |
| **`C = 1` `DFlash 2` (`struct`, `NVFP4` KV)** | `1,003.5 tok/s` (`0-ULP`, `94.5%` acc) | **`1,003.7 tok/s`** (`94.9%` acc) | **Statistical Tie (`-0.02%`) ★** |
| **`C = 1` `DFlash 2` (`conv`, `INT8 / NVFP4` KV)** | `289.3 / 339.6 tok/s` (`0-ULP`) | **`490.2 / 473.7 tok/s`** (`67.8% / 65.5%` acc) | Basalt `+69.4% / +39.5%` |
| **`C = 1` `DFlash 2` (`prose`, `INT8 / NVFP4` KV)** | `319.0 / 299.2 tok/s` (`0-ULP`) | **`372.9 / 362.7 tok/s`** (`60.1% / 60.0%` acc) | Basalt `+16.9% / +21.2%` |
| **`C = 16` Batched `DFlash 2` (`struct`, `INT8` KV)** | `2,192.2 tok/s` (`decode`, `pc=0`) | **`2,956.3`** (`pc=0`) / **`5,618.4`** (`pc=6`) | Basalt `+34.9%` (`pc=0`) / `+156.3%` (`pc=6`) |
| **`C = 32` Batched `DFlash 2` (`struct`, `INT8` KV)** | `3,018.2 tok/s` (`decode`, `pc=0`) | **`3,576.7`** (`pc=0`) / **`6,511.0`** (`pc=6`) | Basalt `+18.5%` (`pc=0`) / `+115.7%` (`pc=6`) |
| **`C = 16` Batched `DFlash 2` (`struct`, `NVFP4` KV)** | `2,285.2 tok/s` (`decode`, `pc=0`) | **`2,741.8`** (`pc=0`) / **`5,455.2`** (`pc=6`) | Basalt `+20.0%` (`pc=0`) / `+138.7%` (`pc=6`) |
| **`C = 32` Batched `DFlash 2` (`struct`, `NVFP4` KV)** | `2,939.7 tok/s` (`decode`, `pc=0`) | **`3,367.8`** (`pc=0`) / **`6,307.9`** (`pc=6`) | Basalt `+14.6%` (`pc=0`) / `+114.6%` (`pc=6`) |
| **Long-Context `DFlash 2` (`NVFP4` KV, `#704` Ref)** | **`250.8` (`101K` Recall) / `555.0` (`65K` Non-Recall)** | — (not in `basalt-bench`) | **LeanSonic Verified Long-Ctx ★** |
| **Formal Proofs & Independent Kernel Replay** | **`2,605` Lean 4 theorems** (`leanchecker` + `con-ron --verified`, `0 sorry`) | None | **LeanSonic Exclusive ★** |

---

## 2. Consumer 16 GB Reference (`NVIDIA GeForce RTX 5070 Ti 16 GB`)

| Profile (`Qwen4-35B-A3B`) | `LeanSonic v2.23.0+` | Notes |
| :--- | ---: | :--- |
| **`Official NVFP4` 16 GB (`#703`)** | **`155–185 tok/s`** (`Solo` / `DFlash 2`) | Per-layer Bevy + Q8 `lm_head`, `0-ULP` |
| **`FLIST 3.0 bpw` (`#719`, `40/40 VRAM` Zero-Spill)** | **`11,497.2 tok/s`** (`16K` Cold Prefill) · **`161.8`** (`Solo`) · **`442.1`** (`C=4`) | `5.17×` vs `v2.20.0`, `0-ULP`, `memcheck 0 errors` |

---

## 3. Gate 3 Parity & Hotfix Note

- During this showdown, we caught and fixed an arena-aliasing regression introduced by `#719` (`Q4PrefillScratch::moe_mid` at `off(0)` colliding with `NVFP4` MoE prefill input `qkv` at `off(0)`). Moving `moe_mid` to `off(64)` (`[64..80 KiB/tok]`, `0 B` extra VRAM) restored `100% 0-ULP` deterministic SHA-256 parity across `5/5` prefill runs and `Solo == DFlash 2` (`conv`, `struct`, `prose`, both `INT8` and `NVFP4` KV).

---

## 4. Gate 5 — Next-Target Bottleneck Gaps (Actionable Roadmap)

1. **`NVFP4` KV Prefill Tensor Core Gap (`-17%` to `-20%`)**: `Basalt v0.7.3` landed `NVFP4 K/V on the tensor cores` (`26,596 / 25,388 tok/s` at `16K / 64K`), overtaking LeanSonic (`22,185 / 21,708 tok/s`). Moving QSA `NVFP4` KV prefill attention onto native Blackwell `mxf4nvf4` Tensor Core MMA is the #1 Prefill target.
2. **Batched `C = 16 / C = 32` `DFlash 2` Two-Chain Pipeline & Prefix-Cache Gap (`-15%` to `-35%` `pc=0`, `-54%` `pc=6`)**: `Basalt v0.7.3`'s two-chain batch windows reached `6,511 tok/s` (`INT8`) / `6,308 tok/s` (`NVFP4`) at `C = 32` (`pc=6`), and `3,577 / 3,368 tok/s` even at cold `pc=0`. Capturing the full batched verify+draft+GDN commit loop in a dual-chain CUDA Graph and eliminating the `C=32` throughput regression (`4,991 → 2,940 tok/s`) is the #1 throughput target.
3. **`C = 1` `DFlash 2` Low-Acceptance `conv` / `prose` Gap (`-17%` to `-69%`)**: While `struct` (`NVFP4`) is a statistical tie (`1,003.5 vs 1,003.7 tok/s`), `conv`/`prose` acceptance (`31–36%` vs Basalt `60–68%`) reveals a drafter calibration/tap-alignment opportunity on short (`< 40`-token) prompts.
4. **Multi-Slot `seq 0` Reset Parity Audit**: Isolated `C = 4` `multiseq` `seq 0` `first_diff=Some(2)` (`seq 1..3` `0-ULP` clean) — schedule a dedicated slot-0 reset hygiene fix alongside the `C = 32` batched DFlash 2 optimization.
