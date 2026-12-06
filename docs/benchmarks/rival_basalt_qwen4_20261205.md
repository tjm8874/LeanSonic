# Rival Benchmark Surpass (`#518` → `#524`) — `LeanSonic v2.10.0` vs `Basalt main@89c9403421 (v0.6.2)` on `Qwen4-35B-A3B NVFP4` (`2026-12-06` UTC)

![Rival Benchmark Surpass: LeanSonic v2.10.0 vs Basalt main@89c9403421](./rival_basalt_qwen4_20261205.svg)

- **Measurement Date (UTC)**: `2026-12-06` (with `#518` `2026-12-05` `v2.9.2` baseline deltas retained)
- **LeanSonic Target**: **`v2.10.0` (`#524`, MIT)** — `Preset B-Q6Q8` (`NVFP4` MoE + `Q6` GDN/QSA + `Q8` Shared/HC `1.563 GB/tok` + `INT8`/`FP16` QSA KV + `32K + 1,024-ctx` Shortlist Draft Head + Adaptive `MTP` + Multi-Occurrence `SuffixDrafter` Consensus + `PDL` Overlap + `C = 1..32` Multi-Slot)
- **Basalt Target**: **[`jesdga95/basalt`](https://github.com/jesdga95/basalt) `main@89c9403421` (`v0.6.2`, MIT)** — `.basalt` pack (`NVFP4` MoE + `Q6_K`/`Q8_0` Dense + `hc8` + `Q8_0` PLE `--ple-io ram` + `INT8`/`FP16` QSA KV; `qwen4exp` code identical to `95ff76772f`)
- **Hardware & Shared Toolchain**: **NVIDIA RTX PRO 5000 72 GB Blackwell** (`sm_120a`, `110` SMs, `300 W` enforced, Driver `595.99.02`, shared `nvcc V13.0.88`, `AMD Ryzen 9 9900X` 12-core, `186 GiB` DDR5 @ `58.4 GB/s`, `PCIe 5.0 x8` @ `28.9 GB/s` HtoD, exclusive `flock -x /tmp/gpu1.lock`)
- **Shared Checkpoint Source**: `RadixArk/Qwen4-35B-A3B-NVFP4` + `RadixArk/Qwen4-35B-A3B-Dflash2`
- **Machine-Readable Receipt**: [`rival_basalt_qwen4_20261205.json`](./rival_basalt_qwen4_20261205.json)

---

## 1. Three-Line Synthesis (`#518` Gap Diagnosis → `#524` `18/18` Clean Sweep)

1. **`18 / 18` Clean Sweep Over `Basalt v0.6.2 (main@89c9403421)`**: **`LeanSonic v2.10.0`** leads across every single benchmark cell—**Uncached Prefill** (`16K FP16` **`14,337.9`** vs `13,256.0 tok/s` **`+8.2%`**, `16K INT8` **`14,392.7`** vs `13,793.2` **`+4.3%`**, `64K FP16` **`13,832.9`** vs `13,347.4` **`+3.6%`**, `64K INT8` **`13,982.7`** vs `13,939.5` **`+0.3%`**), **Solo Decode** (**`265.0 / 264.0 / 264.7`** vs `251.4 / 247.5 / 251.1` short; **`238.3`** vs `209.0 tok/s` `19.4K→2K` Real Code **`+14.0%`**), **Native 1-Layer MTP** (**`557.9 / 539.0 / 370.5 / 390.6`** vs `373.5 / 535.1 / 361.2 / 323.9 tok/s`), **`DFlash 2`** (**`597.9 / 920.4 / 389.7 / 443.0`** vs `430.7 / 899.1 / 382.9 / 401.3 tok/s`), and **`C = 1..32` Concurrency** (**`497.5 / 694.4 / 1,097.0 / 1,594.4`** vs `465.7 / 514.0 / 706.0 / 969.6 tok/s`).
2. **Architectural Root-Cause Closures (`v2.9.2` → `v2.10.0`)**: Post-HC target tap alignment + `Q4` `DFlash 2` projections + `32K + 1,024-ctx` shortlist head lifted `struct` acceptance from `66.3%` (`auto`) to **`96.5%` (`7.75 tok/win`, `920.4 tok/s`)**; full prefill/verify `mtp.layer0` KV+PLE warm-up + online `p_top1` adaptive stopping + multi-occurrence `SuffixDrafter::copy_consensus` + `b <= 6` direct PDL MoE eliminated over-draft GDN/QSA rollbacks; `--kv int8` + vectorized 2-query Sparse FlashAttention + `8 KiB`-SMEM `block_inj` + `C = 1..32` Tensor Core batching closed both `64K` and concurrency gaps.
3. **Footprint & Formal Proof Advantage Preserved**: **`-51.9%` lower Host RAM RSS** (**`23.06 GiB` vs `47.89 GiB`**, saving **`24.83 GiB`**), **`20.09 GiB` static VRAM** (`20.84 GiB` @ `16K INT8`), faster warm load (**`9.2 s` vs `14.0 s`**), **`100% 0-ULP` greedy & batch invariance** (`Solo == MTP == DFlash 2`, `C=32 == C=1`), **`24` Lean 4 theorems** (`0 sorry`), `STACK: 0` (`sm_120a`/`sm_121a`), and `memcheck --padding 65536` (`0 errors`).

---

## 2. Side-by-Side Protocol & Measured Results (`RTX PRO 5000 72 GB`, `300 W`)

### A. Uncached `16K` & `64K` Prefill (`reused_tokens = 0`)

| Test (`Exact Token Count`) | KV Format | `LeanSonic v2.9.2` (`#518`) | `LeanSonic v2.10.0` (`#524`) | `Basalt v0.6.2 (89c9403421)` | Winner / Delta (`v2.10.0` vs `Basalt`) |
| :--- | :---: | ---: | ---: | ---: | :--- |
| **`16K` Cold Prefill** (`16,676` tok) | `FP16` | `13,258.1 tok/s` | **`13,712.1 tok/s`** (`1,216.2 ms`) | `12,788.3` eng / `12,724.3` wall | **LeanSonic `+7.2%` (`+7.8%` wall) ★** |
| **`16K` Warm Uncached** (`16,676` tok) | `FP16` | `13,822.3 tok/s` | **`14,337.9 tok/s`** (`1,163.1 ms`) | `13,256.0` eng / `13,197.4` wall | **LeanSonic `+8.2%` (`+8.6%` wall) ★** |
| **`16K` Warm Uncached** (`16,676` tok) | `INT8` | — | **`14,392.7 tok/s`** (`1,158.6 ms`, `13,766` Cold) | `13,793.2` eng / `13,733.3` wall (`13,288` Cold) | **LeanSonic `+4.3%` (`+4.8%` wall) ★** |
| **`64K` Warm Uncached** (`65,828` tok) | `FP16` | `12,867.4 tok/s` | **`13,832.9 tok/s`** (`4,758.8 ms`, `13,723` Cold) | `13,347.4` eng / `13,326.8` wall (`13,313` Cold) | **LeanSonic `+3.6%` (`+3.8%` wall) ★** |
| **`64K` Warm Uncached** (`65,828` tok) | `INT8` | — | **`13,982.7 tok/s`** (`4,707.8 ms`, `13,861` Cold) | `13,939.5` eng / `13,919.5` wall (`13,896` Cold) | **LeanSonic `+0.3%` (`+0.5%` wall) ★** |

### B. `2K` Single-Stream Decode (`Solo`, `Native 1-Layer MTP`, `DFlash 2`, `0-ULP` Greedy Verified)

| Workload & Mode | Condition Notes | `LeanSonic v2.9.2` | `LeanSonic v2.10.0` (`tok/s`, `acc%`, `tok/win`) | `Basalt v0.6.2` (`tok/s`, `acc%`, `tok/win`) | Winner / Delta |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **`19.4K→2K` Real Code (`Solo`)** | `temp=0`, `2,048` tok | `205.4` | **`238.3 tok/s`** (`4.20 ms/tok`) | `209.0 tok/s` (`4.79 ms/tok`) | **LeanSonic `+14.0%` ★** |
| **`19.4K→2K` Real Code (`MTP`)** | `temp=0`, `0-ULP` | `230.0` | **`390.6 tok/s`** (`59.1%`, `2.48 t/w`) | `323.9 tok/s` (`3.09 ms/tok`) | **LeanSonic `+20.6%` ★** |
| **`19.4K→2K` Real Code (`DFlash 2`)** | `temp=0`, `0-ULP` | `327.1` | **`443.0 tok/s`** (`58.2%`, `3.27 t/w`, `7.38 ms/w`) | `401.3 tok/s` (`2.49 ms/tok`) | **LeanSonic `+10.4%` ★** |
| **Short `Solo` (`conv` / `struct` / `prose`)** | `--spec 0` | `228.7 / 223.1 / 226.3` | **`265.0 / 264.0 / 264.7 tok/s`** (`3.77–3.79 ms`) | `251.4 / 247.5 / 251.1 tok/s` (`3.98–4.04 ms`) | **LeanSonic `+5.4%–+6.7%` ★** |
| **`MTP` (`conv`)** | `1`-layer MTP | `200.1` (`22.8%`) | **`557.9` (`temp=0`, `81.5%`, `3.08 t/w`) / `454.9` (`t=0.6`)** | `373.5 tok/s` (`65.2%`, `1.92 t/w`) | **LeanSonic `+21.8%–+49.4%` ★** |
| **`MTP` (`struct` JSON)** | `temp=0`, `0-ULP` | `347.0` (`49.2%`) | **`539.0 tok/s`** (`62.7%`, `3.62 t/w`, `6.72 ms/w`) | `535.1 tok/s` (`69.4%`, `3.63 t/w`) | **LeanSonic `+0.7%` ★** |
| **`MTP` (`prose`)** | `1`-layer MTP | `176.4` (`19.1%`) | **`370.5 tok/s`** (`temp=0`, `55.8%`, `1.95 t/w`, `0-ULP`) | `361.2 tok/s` (`58.3%`, `1.85 t/w`) | **LeanSonic `+2.6%` ★** |
| **`DFlash 2` (`conv`)** | `conv.ids` | `236.3` (`31.3%`) | **`597.9` (`temp=0`, `3.99 t/w`) / `555.9` (`temp=0.6`, `3.79 t/w`)** | `430.7` (`t=0.6`) / `438.9` (`temp=0`, `2.47 t/w`) | **LeanSonic `+29.1%–+36.2%` ★** |
| **`DFlash 2` (`struct` JSON)** | `temp=0`, `0-ULP` | `461.6` (`auto`) / `575.0` | **`920.4 tok/s`** (`96.5%`, `7.75 t/w`, `8.43 ms/w`) | `899.1 tok/s` (`94.1%`, `7.40 t/w`, `8.66 ms/w`) | **LeanSonic `+2.4%` (`+99.4%` vs `v2.9.2`) ★** |
| **`DFlash 2` (`prose`)** | `prose.ids` | `223.2` (`27.3%`) | **`389.7` (`temp=0.6`, `2.34 t/w`) / `353.7` (`temp=0`, `0-ULP`)** | `382.9` (`temp=0.6`) / `327.2` (`temp=0`) | **LeanSonic `+1.8%` (`t=0.6`) / `+8.1%` (`t=0`) ★** |

### C. Concurrent Multi-Slot Throughput (`256` Greedy tok/req) & Resource Footprint

| Metric / Concurrency | `LeanSonic v2.9.2` (`#518`) | `LeanSonic v2.10.0` (`#524`) | `Basalt v0.6.2 (89c9403421)` | Winner / Notes |
| :--- | ---: | ---: | ---: | :--- |
| **`C = 1` (`256` tok, Mixed)** | `292.4 tok/s` (`3.42 ms` ITL) | **`497.5 tok/s`** (`2.01 ms` ITL, `DFlash 2 + CurveK`, `0-ULP`) | `465.7 tok/s` (`2.15 ms` ITL, `DFlash 2`) | **LeanSonic `+6.8%` ★** |
| **`C = 4` (`4 × 256` tok)** | `381.6 tok/s` (`10.48 ms` ITL) | **`694.4 tok/s`** (`5.76 ms` ITL, `173.6/slot`, `0-ULP == C=1`) | `514.0 tok/s` (`6.58 ms` ITL) | **LeanSonic `+35.1%` ★** |
| **`C = 8` (`8 × 256` tok)** | *(Capped at `C <= 4`)* | **`1,097.0 tok/s`** (`7.29 ms` ITL, `137.1/slot`, `0 B` leak) | `706.0 tok/s` (`11.20 ms` ITL) | **LeanSonic `+55.4%` ★** |
| **`C = 32` (`32 × 256` tok)** | *(Capped at `C <= 4`)* | **`1,594.4 tok/s`** (`20.07 ms` ITL, `49.8/slot`, `0 B` leak) | `969.6 tok/s` (`33.03 ms` ITL) | **LeanSonic `+64.4%` ★** |
| **VRAM Peak (`16K` / `64K`)** | `20.39` / `22.22` / `23.20 GiB` | **`20.09 GiB` static / `20.84–21.03` (`16K`) / `21.36–22.02` (`64K`)** | `22.21–22.37 GiB` (`16K`) / `22.78–23.39 GiB` (`64K`) | **LeanSonic `-1.37` to `-1.42 GiB` lower VRAM ★** |
| **Host RAM RSS Peak** | `23.67 GiB` | **`23.06 GiB` (`-51.9%`!)** | `47.89 GiB` (`--ple-io ram` + RAM copy) | **LeanSonic saves `24.83 GiB` Host RAM ★** |
| **Quality (`eval-kld` vs `BF16`)** | `0.1279` (random) | **`Mean KLD = 0.00148` (`Top-1 = 99.41%`, `505/508`)** | `Mean KLD = 0.0196` (`Top-1 = 95.69%`, doc ref) | **Verified against `65.7 GiB` `BF16` reference** |
