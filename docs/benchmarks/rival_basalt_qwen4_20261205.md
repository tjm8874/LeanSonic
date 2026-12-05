# Rival Benchmark Watch (`#518`) — `LeanSonic v2.9.2 (10f28c5)` vs `Basalt main@89c9403421 (v0.6.2)` on `Qwen4-35B-A3B NVFP4` (`2026-12-05` UTC)

![Rival Benchmark Watch: LeanSonic v2.9.2 vs Basalt main@89c9403421](./rival_basalt_qwen4_20261205.svg)

- **Measurement Date (UTC)**: `2026-12-05`
- **LeanSonic Target**: **`v2.9.2` (`10f28c5`, MIT)** — `Preset A` (`NVFP4` MoE + `Q8` Dense/Shared + `FP8` HC + `2-Term mxf4nvf4.block_scale` Prefill MoE + `FP16` QSA KV + `mmap` Engram PLE)
- **Basalt Target**: **[`jesdga95/basalt`](https://github.com/jesdga95/basalt) `main@89c9403421` (`v0.6.2`, MIT)** — `.basalt` pack (`NVFP4` MoE + `Q6_K`/`Q8_0` Dense + `hc8` + `Q8_0` PLE `--ple-io ram` + `INT8`/`FP16` QSA KV; `qwen4exp` code identical to `95ff76772f`)
- **Hardware & Shared Toolchain**: **NVIDIA RTX PRO 5000 72 GB Blackwell** (`sm_120a`, `110` SMs, `300 W` enforced, Driver `595.99.02`, shared `nvcc V13.0.88`, `AMD Ryzen 9 9900X` 12-core, `186 GiB` DDR5 @ `58.4 GB/s`, `PCIe 5.0 x8` @ `28.9 GB/s` HtoD, exclusive `flock -x /tmp/gpu1.lock`)
- **Shared Checkpoint Source**: `RadixArk/Qwen4-35B-A3B-NVFP4` + `RadixArk/Qwen4-35B-A3B-Dflash2`
- **Machine-Readable Receipt**: [`rival_basalt_qwen4_20261205.json`](./rival_basalt_qwen4_20261205.json)

---

## 1. Three-Line Gap Synthesis (`差分分析サマリ`)

1. **Where `LeanSonic v2.9.2` Leads**: **`16K` Uncached Prefill at matched `FP16` KV** (**`13,822.3 tok/s` Warm / `13,258.1 tok/s` Cold** vs `Basalt` `13,256.0` / `12,788.3 tok/s`, **`+4.3%` / `+3.7%`**; tying `Basalt`'s `INT8` KV `13,793.2 tok/s`), **`-50.6%` lower Host RAM RSS** (**`23.67 GiB` vs `47.89 GiB`**), **`-1.92 GiB` lower static VRAM** (`20.39 GiB`), faster warm load (`10.9 s` vs `14.0 s`), and **Lean 4 (`24` theorems) + `memcheck --padding 65536` (`0 errors`) `0-ULP` formal guarantees** (with `19.4K→2K` Real-Code Solo Decode virtually tied: `205.4` vs `209.0 tok/s`).
2. **Where `Basalt v0.6.2 (main@89c9403421)` Leads**: **Single-stream Speculative Decode** across both `DFlash 2` (`conv` **`430.7`** vs `236.3`, `struct` **`899.1`** vs `575.0` `@spec=7` / `461.6` `@auto`, `prose` **`382.9`** vs `226.3`, `19.4K→2K Code` **`401.3`** vs `327.1 tok/s`) and `MTP` (`373.5 / 535.0 / 361.2` vs `200.1 / 347.0 / 176.4 tok/s`), **short-context Solo** (`251.4` vs `228.7 tok/s`), **`64K` `INT8`-KV Prefill** (`13,939.5` vs `12,867.4 tok/s`), and **`C = 8..32` continuous KV-pool concurrency** (`706.0` / **`969.6 tok/s`**).
3. **Actionable Next-Stage Optimization Inputs for `LeanSonic`**:
   - **(A) `DFlash 2` Drafter Compression & Tap Alignment**: Round `DFlash 2` projections to `NVFP4` + add `32K + 1,024-ctx` shortlist head (`-1.9 ms/win` vs full `248,320` Q8 head) + align 5-layer target taps to post-HC block inputs (`82.2% → 94.1%` acceptance, `6.76 → 7.40 tok/win`).
   - **(B) Adaptive Joint-Probability `MTP` + `Q2`/`NVFP4` MTP Experts**: Halt MTP draft steps dynamically when `p_top1` falls below threshold instead of always running fixed `k = 4` (`22.8% → 65.2%` acceptance on `conv`).
   - **(C) Optional `INT8` QSA KV + GPU-Cached `Q8` PLE + `C = 8..32` Continuous Paged KV Pool**: Closes the `+8.3%` `64K` Prefill and `0.39 ms/tok` short-context Solo gaps while scaling `Qwen4` serving from `C = 4` (`381.6 tok/s`) to `C = 8..32` (`700–1,000+ tok/s`).

---

## 2. Side-by-Side Protocol & Measured Results (`RTX PRO 5000 72 GB`, `300 W`)

### A. Uncached `16K` & `64K` Prefill (`Interleaved ABBA`, `reused_tokens = 0`)

| Test (`Exact Token Count`) | KV Format | `LeanSonic v2.9.2 (10f28c5)` | `Basalt main@89c9403421 (v0.6.2)` | Winner / Delta |
| :--- | :---: | ---: | ---: | :---: |
| **`16K` Cold Prefill** (`16,676` tok) | `FP16` | **`13,258.1 tok/s`** (`1,257.8 ms`) | `12,788.3` eng / `12,724.3` wall (`1,304 ms`) | **LeanSonic `+3.7%` (`+4.2%` wall)** |
| **`16K` Warm Uncached** (`16,676` tok) | `FP16` | **`13,822.3 tok/s`** (`1,206.5 ms`) | `13,256.0` eng / `13,197.4` wall (`1,258 ms`) | **LeanSonic `+4.3%` (`+4.7%` wall)** |
| **`16K` Warm Uncached** (`16,676` tok) | `LS FP16` vs `BS INT8` | **`13,822.3 tok/s`** (`FP16` KV) | `13,793.2` eng / `13,733.3` wall (`INT8` KV) | **Tied (`LeanSonic +0.2%` w/ `FP16` KV!)** |
| **`64K` Warm Uncached** (`65,828` tok) | `FP16` | `12,867.4 tok/s` (`5,115.9 ms`) | **`13,347.4` eng / `13,326.8` wall** | **Basalt `+3.7%`** |
| **`64K` Warm Uncached** (`65,828` tok) | `INT8` (Basalt) | — (`FP16` only) | **`13,939.5` eng / `13,919.5` wall** | **Basalt `+8.3%` (via `INT8` KV)** |

### B. `2K` Single-Stream Decode (`Solo`, `Native 1-Layer MTP`, `DFlash 2`)

| Workload & Mode | Condition Notes | `LeanSonic v2.9.2` (`tok/s`, `acc%`, `tok/win`) | `Basalt v0.6.2` (`tok/s`, `acc%`, `tok/win`) | Winner / Gap Driver |
| :--- | :--- | ---: | ---: | :--- |
| **`19.4K→2K` Real Code (`Solo`)** | `temp=0`, `2,048` tok | `205.4 tok/s` (`4.87 ms/tok`) | **`209.0 tok/s`** (`4.79 ms/tok`) | **Virtually Tied (`Basalt +1.7%`)** |
| **`19.4K→2K` Real Code (`MTP`)** | `temp=0`, `2,048` tok | `230.0 tok/s` (`35.3%`, `2.20 t/w`) | **`323.9 tok/s`** | **Basalt `+40.8%`** (Adaptive `Q2_0` MTP) |
| **`19.4K→2K` Real Code (`DFlash 2`)** | `temp=0`, `2,048` tok | `327.1 tok/s` (`55.5%`, `2.90 t/w`; `349.4` @16.4K) | **`401.3 tok/s`** | **Basalt `+22.7%`** (`NVFP4` DF2 + `INT8` KV) |
| **Short `Solo` (`conv` / `struct` / `prose`)** | `--spec 0` | `228.7 / 223.1 / 226.3 tok/s` (`4.37–4.48 ms`) | **`251.4 / 247.5 / 251.1 tok/s`** (`3.98–4.04 ms`) | **Basalt `+10.0%`** (`Q6_K` Dense + `Q8_0` PLE) |
| **`MTP` (`conv` / `struct` / `prose`)** | `1`-layer MTP | `200.1 (22.8%) / 347.0 (49.2%) / 176.4 (19.1%)` | **`373.5 (65.2%) / 535.0 (69.4%) / 361.2 (58.3%)`** | **Basalt `+54%–+105%`** (Prob-cutoff + `32K` vocab) |
| **`DFlash 2` (`conv`)** | `conv.ids` (`796`–`1,009`t) | `236.3 tok/s` (`31.3%`, `1.57 t/w`, `6.67 ms/w`) | **`430.7` (`438.9` `temp=0`, `68.4%`, `2.47 t/w`)** | **Basalt `+82%`** (Tap alignment + `NVFP4` DF2) |
| **`DFlash 2` (`struct` JSON)** | `struct.ids` (`temp=0`) | `575.0` (`spec=7`, `82.2%`, `6.76 t/w`, `11.75 ms/w`) / `461.6` (`auto`) | **`899.1 tok/s`** (`94.1%`, `7.40 t/w`, `8.66 ms/w`) | **Basalt `+56%` vs `spec=7`** (`-3.09 ms/w` + `+0.64 t/w`) |
| **`DFlash 2` (`prose`)** | `prose.ids` (`1,200`t) | `223.2` (`auto`, `27.3%`) / `226.3` (`Solo`) | **`382.9` (`temp=0.6`) / `327.2` (`temp=0`)** | **Basalt `+45%–+72%`** |

### C. Concurrent Multi-Slot Throughput (`256` Greedy tok/req) & Resource Footprint

| Metric / Concurrency | `LeanSonic v2.9.2 (10f28c5)` | `Basalt main@89c9403421 (v0.6.2)` | Notes |
| :--- | ---: | ---: | :--- |
| **`C = 1` (`256` tok)** | `292.4 tok/s` (`3.42 ms` ITL, `CurveK`) / `231.3` (`Solo`) | **`465.7 tok/s`** (`2.15 ms` ITL, `DFlash 2`) | Single-request mixed prompt |
| **`C = 4` (`4 × 256` tok)** | `381.6 tok/s` (`10.48 ms` ITL, `0-ULP` Solo `C=4`) | **`514.0 tok/s`** (`6.58 ms` ITL, `KV Pool`) | Both `0-ULP` batch-invariant |
| **`C = 8` / `C = 32`** | *(Capped at `C <= 4` on `Qwen4`)* | **`706.0 tok/s` (`11.2 ms`) / `969.6 tok/s` (`33.0 ms`)** | Continuous Paged KV Pool target |
| **VRAM Peak @ `16K` / `64K`** | **`20.39 GiB` static / `22.22` (`16K`) / `23.20 GiB` (`64K`)** | `22.21–22.37 GiB` (`16K`) / `22.78–23.39 GiB` (`64K`) | Comparable GPU VRAM (`~22 GiB`) |
| **Host RAM RSS Peak** | **`23.67 GiB` (`-50.6%`!)** | `47.89 GiB` (`--ple-io ram` + RAM expert copy) | **`-24.22 GiB` Host RAM saved by LeanSonic** |
| **Quality (`eval-kld` vs `BF16`)** | `Mean KLD = 0.1279` (`Top-1 = 85.04%`, random chunks) | `Mean KLD = 0.0196` (`Top-1 = 95.69%`, 28 assistant convs) | Different scoring corpora (documented in JSON) |
