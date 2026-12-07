# Rival Benchmark Watch Rematch (`#526`) — `LeanSonic v2.11.0 (d1c116f)` vs `Basalt v0.7.0 (bf55f01d0f) / v0.7.1 (main@f60662b97e)` on `Qwen4-35B-A3B NVFP4` (`2026-12-07` UTC)

![Rival Benchmark Rematch: LeanSonic v2.11.0 vs Basalt v0.7.0 / v0.7.1](./rival_basalt_v070_qwen4_20261207.svg)

- **Measurement Date (UTC)**: `2026-12-07` (with `#518` `2026-12-05` `v2.9.2` / `v0.6.2` and `#524` `v2.10.0` deltas recorded)
- **LeanSonic Target**: **`v2.11.0` (`d1c116f`, MIT)** — `Preset B-Q6Q8` (`NVFP4` MoE + `Q6` GDN/QSA + `Q8` Shared/HC `1.563 GB/tok` + `INT8`/`FP16` QSA KV + Lossless `Q8_0` mmap/GPU-cached PLE + `32K + 1,024-ctx` Shortlist `DFlash 2` + Adaptive `MTP` + `C = 1..32` Multi-Slot)
- **Basalt Target**: **[`jesdga95/basalt`](https://github.com/jesdga95/basalt) Official `v0.7.0` (`bf55f01d0f`) & `v0.7.1` / `main@f60662b97e` (MIT)** — Official [`jesdga/Qwen4-35B-A3B-Basalt`](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) pack (`34,384,266,513` B: `NVFP4` MoE + `W8A8` Stream-K Prefill / `Q6_K`/`Q8_0` Decode Dense + `hc8` + rebuilt `IQ4_NL` PLE `--ple-io ram` + `INT8`/`FP16` QSA KV + Batched `DFlash 2`)
- **Hardware & Shared Toolchain**: **NVIDIA RTX PRO 5000 72 GB Blackwell** (`sm_120a`, `110` SMs, `300 W` enforced, Driver `595.99.02`, shared `nvcc V13.0.88`, `AMD Ryzen 9 9900X` 12-core, `186 GiB` DDR5 @ `58.4 GB/s`, `PCIe 5.0 x8` @ `28.9 GB/s` HtoD, exclusive `flock -x /tmp/gpu1.lock`)
- **Machine-Readable Receipt**: [`rival_basalt_v070_qwen4_20261207.json`](./rival_basalt_v070_qwen4_20261207.json) (previous `#518`/`#524` receipt: [`rival_basalt_qwen4_20261205.json`](./rival_basalt_qwen4_20261205.json))

---

## 1. Three-Point Executive Synthesis (`#518` `v0.6.2` → `#526` Official `v0.7.0 / v0.7.1` Rematch)

1. **`LeanSonic v2.11.0 (d1c116f)` Keeps Short `Solo`, Greedy `MTP`, `C = 8` Mixed, Footprint & Precision Leads**:
   - **Short `Solo` (`--spec 0`)**: **`272.6 / 264.3 / 270.6 tok/s`** (`3.67–3.78 ms/tok`, `+18.5%–+19.6%` vs `#518`) vs `Basalt v0.7.1` `259.4 / 259.2 / 259.1 tok/s` (**`+2.0%` to `+5.1%` WIN ★**).
   - **Greedy `1`-Layer `MTP`**: `struct` **`538.2 tok/s`** (`2K`) / **`524.6 tok/s`** (`full EOS`) vs `512.1 tok/s` (**`+2.4%`–`+5.1%` WIN ★**), `conv` **`424.5 tok/s`** (`greedy 1200`, `374.1` @ `t=0.6`) vs `385.5 tok/s`, and `prose` **`367.8 tok/s`** (`greedy`, `333.9` @ `t=0.6`) vs `343.5 tok/s`.
   - **`C = 8` Mixed Concurrency**: **`1,097.7 tok/s`** (`0 B` VRAM leak, `0-ULP == C=1`) vs `Basalt v0.7.1` `1,050.1 tok/s` decode / `1,028.8` E2E (**`+4.5%` decode / `+6.7%` E2E WIN ★**).
   - **Footprint, Precision & Formal Verification**: **`-33.9%` lower Host RAM RSS** (**`23.04 GiB` vs `34.84 GiB`** on `v0.7.1` / `38.72 GiB` on `v0.7.0`), **`-2.9` to `-4.9 GiB` lower Peak VRAM** (`22.71–23.23` vs `26.31–27.63 GiB` `nvidia-smi`), **`13×` lower `BF16` KLD** (`Mean KLD = 0.001485`, `Top-1 = 99.41%` with lossless `Q8_0` PLE vs `0.0196` / `95.69%`), **`100% 0-ULP` greedy & batch invariance**, and **`33` `Qwen4` + `Looped` Lean 4 theorems** (`0 sorry`, `STACK: 0`, `memcheck 0 errors`).
2. **`Basalt v0.7.0 (bf55f01d0f) / v0.7.1 (main@f60662b97e)` Surges Ahead in `16K`/`64K` Prefill, `DFlash 2` & `C = 4..32` Batched `DFlash 2`**:
   - **Uncached `16K` & `64K` Prefill (`W8A8` Stream-K Dense + `NVFP4` MoE)**: `Basalt` jumps **`+72.8%` to `+79.8%` over `#518`**, reaching **`24,118–24,452 tok/s`** (`v0.7.1`) / **`24,797 tok/s`** (`v0.7.0`) at `16K INT8` (vs `LeanSonic` `14,073 tok/s`) and **`22,853–23,004 tok/s`** (`v0.7.1`) / **`23,375 tok/s`** (`v0.7.0`) at `64K INT8` (vs `LeanSonic` `13,482 tok/s`).
   - **`DFlash 2` & Long-Context `19.4K→2K` Real Code**: `Basalt v0.7.1` reaches **`968.5–974.3 tok/s`** on `struct` (`+8.4%` vs `#518` `899.1`, vs `LeanSonic` `920.1 tok/s` @ `2K`), **`469.7–472.3 tok/s`** on `conv`, **`360.7–361.8 tok/s`** on `prose` (`LeanSonic` `352.1` beats `v0.7.0` `342.3`, while `v0.7.1` edges `+2.5%`), and **`635.3 tok/s`** on `19.4K→2K` Real Code (`+58.3%` vs `#518` `401.3`, vs `LeanSonic` `443.2 tok/s`).
   - **`C = 4..32` Continuous Batched `DFlash 2`**: Because `LeanSonic v2.11.0` currently falls back to `spec = 0` for `C >= 4`, `Basalt v0.7.1`'s batched `DFlash 2` leads `C = 32` Mixed (**`1,833.5` vs `1,567.2 tok/s`**) and `C = 4 / 8 / 32` Structured JSON (**`1,500.9 / 2,078.9 / 2,761.0` vs `729.5 / 1,060.9 / 1,468.0 tok/s`**).
3. **Direct Next-Stage Optimization Targets Queued (`#529 → #530 → #531`)**:
   - **`#529`**: Training-free `0-ULP` `MTP + DFlash 2` parallel tree verification (`B <= 16` single Tensor Core tile) to lift `conv`/`prose` `t+1` hit rate without `struct` overhead.
   - **`#530`**: Epilogue-fused `W8A8` Stream-K Dense + `W4A4` `NVFP4` Grouped MoE + `FP8` HC + `PDL` Prefill targeting **`24,000–28,000+ tok/s`** on `RTX PRO 5000 72 GB`.
   - **`#531`**: `C = 4..32` Batched `DFlash 2` + wide-batch (`64..256` rows) Tensor Core verification + pre-captured bucket CUDA Graphs targeting **`4,000+ tok/s`** (`0-ULP == C=1`).

---

## 2. Pack & Tag Verification Matrix (`Basalt v0.7.0` vs `v0.7.1 / main@f60662b97e`, `INT8` KV + `DFlash 2`)

To ensure unimpeachable fairness, we built both the exact `v0.7.0` release tag (`bf55f01d0f`) and latest `main@f60662b97e` (`v0.7.1` + `qwen4exp` commits `b4c409f7` & `7cce35ab`) and tested both the official `34.38 GB` `IQ4_NL`-PLE pack (`jesdga/Qwen4-35B-A3B-Basalt`) and `#518`'s `46.18 GB` `Q8_0`-PLE pack:

| Basalt Build & Pack | `pp16384` (`tok/s`) | `pp65536` (`tok/s`) | `tg conv` (`tok/s`) | `tg struct` (`tok/s`) | `tg prose` (`tok/s`) | Peak VRAM (`nvidia-smi`) | Peak Host RAM (`VmHWM`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`v0.7.0` (`bf55f01d0f`) + Official `34.4 GB` Pack** | **`24,797.0`** | **`23,374.9`** | `450.2` | `960.7` | `342.3` | `27.63 GiB` | `38.72 GiB` |
| **`v0.7.1 / main@f60662b97e` + Official `34.4 GB` Pack** *(Primary)* | `24,451.8` | `23,003.6` | **`472.3`** | **`974.3`** | **`361.8`** | **`26.33 GiB`** | **`34.84 GiB`** |
| `v0.7.1 / main@f60662b97e` + Legacy `46.2 GB` `Q8_0`-PLE Pack | `17,591.2` | `16,923.2` | `391.3` | `922.2` | `347.4` | `26.87 GiB` | `45.25 GiB` |

All side-by-side tables below compare **`LeanSonic v2.11.0 (d1c116f)`** against **`Basalt v0.7.1 (main@f60662b97e)` + Official `34.4 GB` Pack** (Basalt's strongest overall setup), while noting `v0.7.0 (bf55f01d0f)` wherever `v0.7.0` is higher.

---

## 3. Side-by-Side `ABBA` Results (`RTX PRO 5000 72 GB`, `300 W`)

### A. Uncached `16K` & `64K` Prefill (`reused_tokens = 0`)

| Test (`Exact Token Count`) | KV | `LeanSonic v2.11.0 (d1c116f)` (`Δ` vs `#518`) | `Basalt v0.7.1 (f60662b97e)` (`Δ` vs `#518`) | `Basalt v0.7.0 (bf55f01d0f)` | Current Lead & Gap |
| :--- | :---: | ---: | ---: | ---: | :--- |
| **`16K` Warm Uncached** (`16,676` tok) | `FP16` | `14,082.7 tok/s` (`1,184 ms`, `+1.9%`) | **`22,907.7 tok/s`** (`723 ms`, **`+72.8%`**) | — | **Basalt `+62.7%`** (`#530` target: `25K+`) |
| **`16K` Warm Uncached** (`16,676` tok) | `INT8` | `14,073.0 tok/s` (`1,185 ms`, `13,338` Cold) | **`24,117.8–24,451.8 tok/s`** (`685 ms`, **`+74.9%`**) | **`24,797.0 tok/s`** (`+79.8%`) | **Basalt `+71.4%–+76.2%`** (`#530`) |
| **`64K` Warm Uncached** (`65.8K` / `66.6K`) | `FP16` | `13,497.0 tok/s` (`4,877 ms`, `+4.9%`) | **`20,798.4 tok/s`** (`3,196 ms`, **`+55.8%`**) | — | **Basalt `+54.1%`** (`#530`) |
| **`64K` Warm Uncached** (`65.8K` / `66.6K`) | `INT8` | `13,482.0 tok/s` (`4,883 ms`, `13,361` Cold) | **`22,853.2–23,003.6 tok/s`** (`2,914 ms`, **`+64.0%`**) | **`23,374.9 tok/s`** (`+67.7%`) | **Basalt `+69.5%–+73.4%`** (`#530`) |

### B. Single-Stream Decode (`Solo`, `Native 1-Layer MTP`, `DFlash 2`, `INT8` KV, `0-ULP` Greedy Verified)

| Workload & Mode | Condition | `LeanSonic v2.11.0 (d1c116f)` (`Δ` vs `#518`) | `Basalt v0.7.1 (f60662b97e)` (`Δ` vs `#518`) | Winner / Delta |
| :--- | :--- | ---: | ---: | :--- |
| **Short `Solo` (`conv` / `struct` / `prose`)** | `--spec 0` | **`272.6 / 264.3 / 270.6 tok/s`** (`+18.5%–+19.6%`) | `259.4 / 259.2 / 259.1 tok/s` (`+3.2%–+4.7%`) | **LeanSonic `+5.1% / +2.0% / +4.4%` ★** |
| **`MTP` (`conv`)** | `1`-layer MTP | **`424.5`** (`t=0`, `67.3%`, `+112%`) / `374.1` (`t=0.6`) | **`385.5 tok/s`** (`t=0.6`, `67.0%`, `+3.2%`) | **LeanSonic `+10.1%` (`t=0`)★** / Basalt `+3.0%` (`t=0.6`) |
| **`MTP` (`struct` JSON)** | `t=0`, `0-ULP` | **`538.2 tok/s`** (`2K`, `+55.1%`) / **`524.6`** (`EOS`) | `512.1 tok/s` (`7.2K` EOS, `-4.3%`) | **LeanSonic `+2.4%` (`EOS`) / `+5.1%` (`2K`) ★** |
| **`MTP` (`prose`)** | `1,200` tok | **`367.8`** (`t=0`, `53.3%`, `+108%`) / `333.9` (`t=0.6`) | **`343.5 tok/s`** (`t=0.6`, `59.2%`, `-4.9%`) | **LeanSonic `+7.1%` (`t=0`)★** / Basalt `+2.9%` (`t=0.6`) |
| **`DFlash 2` (`conv`)** | `conv.ids` | `441.0` (`t=0`, `+86.6%`) / `404.3` (`t=0.6`) | **`469.7–472.3 tok/s`** (`v0.7.0`: `450.2`, `+9.7%`) | **Basalt `+6.5%–+16.8%`** (`#529` tree target) |
| **`DFlash 2` (`struct` JSON)** | `t=0`, `0-ULP` | `920.1 tok/s` (`2K`, `96.5%`, `7.75 t/w`, `+99.3%`) | **`968.5–974.3 tok/s`** (`v0.7.0`: `960.7`, `+8.4%`) | **Basalt `+5.3%–+5.9%`** |
| **`DFlash 2` (`prose`)** | `1,200` tok | `352.1` (`t=0`, `+57.8%`) / `316.4` (`t=0.6`) | **`360.7–361.8 tok/s`** (`v0.7.0`: `342.3`, `-5.5%`) | **Basalt `v0.7.1` `+2.5%`** (`LeanSonic +2.9%` vs `v0.7.0`) |
| **`19.4K→2K` Real Code (`Solo`)** | `t=0`, `2,048` tok | `238.2 tok/s` (`4.20 ms/tok`, `+16.0%`) | **`258.3 tok/s`** (`3.87 ms/tok`, **`+23.6%`**) | **Basalt `+8.4%`** (20K QSA indexer gap) |
| **`19.4K→2K` Real Code (`MTP`)** | `t=0`, `0-ULP` | `390.3 tok/s` (`59.1%`, `2.48 t/w`, `+69.7%`) | **`434.3 tok/s`** (`2.30 ms/tok`, **`+34.1%`**) | **Basalt `+11.3%`** |
| **`19.4K→2K` Real Code (`DFlash 2`)** | `t=0`, `0-ULP` | `443.2 tok/s` (`58.2%`, `3.27 t/w`, `+35.5%`) | **`635.3 tok/s`** (`1.57 ms/tok`, **`+58.3%`**) | **Basalt `+43.3%`** (Suffix + DF2 @ 19.4K) |

### C. Concurrent Multi-Slot Throughput (`256` Greedy tok/req, `INT8` KV) & Footprint

| Metric / Concurrency | `LeanSonic v2.11.0 (d1c116f)` (`Δ` vs `#518`) | `Basalt v0.7.1 (f60662b97e)` (`Δ` vs `#518`) | Winner / Notes |
| :--- | ---: | ---: | :--- |
| **`C = 1` Mixed / JSON** | `469.4` (`+60.5%`) / `730.0 tok/s` (`DFlash 2`) | **`538.7` decode (`480.5` E2E, `+15.7%`) / `883.2` (`766.0` E2E)** | **Basalt `+2.3%` E2E (`+14.8%` dec)** |
| **`C = 4` Mixed / JSON** | `694.5` (`+82.0%`) / `729.5 tok/s` (`spec=0`) | **`739.1` (`717.8` E2E, `+43.8%`) / `1,500.9` (`1,457.1` E2E)** | **Basalt `+6.4%` Mixed / `2.06×` JSON** (`#531`) |
| **`C = 8` Mixed (4-Domain)** | **`1,097.7 tok/s`** (`7.29 ms` ITL, `0 B` leak, `0-ULP`) | `1,050.1` decode (`1,028.8` E2E, `+48.7%`) | **LeanSonic `+4.5%` decode (`+6.7%` E2E) ★** |
| **`C = 8` Structured JSON** | `1,060.9 tok/s` (`spec=0` batched) | **`2,078.9` decode (`1,989.1` E2E)** | **Basalt `1.96×`** (Batched `DFlash 2` — `#531`) |
| **`C = 32` Mixed / JSON** | `1,567.2` / `1,468.0 tok/s` (`spec=0`, `0 B` leak) | **`1,833.5` (`+89.1%`) / `2,761.0 tok/s` (`2,726` E2E)** | **Basalt `+17.0%` Mixed / `1.88×` JSON** (`#531`) |
| **Peak GPU VRAM (`nvidia-smi`)** | **`20.09` static / `22.71` (`16K`) / `23.23 GiB` (`64K`)** | `26.31 GiB` (`v0.7.1`) / `27.63 GiB` (`v0.7.0`) | **LeanSonic `-3.08` to `-4.92 GiB` lower VRAM ★** |
| **Peak Host RAM RSS (`VmHWM`)** | **`23.04 GiB` (`-33.9%` vs `v0.7.1`!)** | `34.84 GiB` (`v0.7.1`) / `38.72 GiB` (`v0.7.0`) | **LeanSonic saves `11.80–15.68 GiB` Host RAM ★** |
| **Quality (`eval-kld` vs `BF16`)** | **`Mean KLD = 0.001485` (`Top-1 = 99.41%`)** | `Mean KLD = 0.0196` (`Top-1 = 95.69%`, doc ref) | **LeanSonic `13.2×` lower KLD + `33` Lean 4 proofs ★** |
