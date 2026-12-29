# Issue `#1627`: Qwen3.8 Sampled MTP Full-Vocab Max & Prefilter AVX2 + POPCNT — Ceilings-First & `N=6` ABBA Receipt (`2026-12-29`)

## 1. Test Configuration
- **GPU**: Single `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`)
- **Host CPU**: `AMD Ryzen 9 9900X 12-Core Processor` (`x86_64`, `avx2`, `popcnt`, `bmi1`, `bmi2`; Rust `1.96.1`, `--release`, default target without global `-C target-cpu=native` — AVX2/POPCNT dispatched at runtime via `is_x86_feature_detected!` + `#[target_feature(enable = "avx2,popcnt")]`)
- **Model**: `Qwen3.8-Flash-Next Z24` (`Group-32` 4-bit affine, `48/48` layers resident in VRAM, built-in 1-layer QSA+MoE MTP drafter, `compact = OFF`, `C = 1`, `ctx = 8192`, `k_max = 3`, `128` generated tokens)
- **Prompts**: 6 canonical prompts (`conv_512`, `code_512`, `json_512`, `conv_4096`, `code_4096`, `json_4096`), seeds `1560..=1565`, interleaved `A-B-B-A` (`N = 6` pairs) after warmup.
- **Lean 4 SSOT**: [`spec/LeanSonic/Proofs/Qwen38MtpAvx2Prefilter1627.lean`](../../spec/LeanSonic/Proofs/Qwen38MtpAvx2Prefilter1627.lean) (`12,464` theorems / `216` modules, `0 sorry`, `0` custom axioms, `0` faithfulness violations, `modularity warnings = 11`, Critical Domain `100.0%` across all 4 axes, Aeneas `11/11` PASS).
- **Verification**: Bit-exact `0-ULP` parity across every arm, every pair, output tokens, accept counts, rollback rows, `mtp_pos_end`, and `mtp_last_conf_bits`, plus `4/4` CPU differential & edge-case tests (`qwen38_mtp_avx2_prefilter_1627`: lengths `0/1/7/8/9/31/32/33/63/64/65/1023/1024/1025/1055/1057`, subnormals, exact threshold ties including `max=0.0625, T=0.95f32`, `±0.0`, `NaN`, `±Inf`, all-ties, `#1013` rescan, out-of-`f32`-range cutoff fallback to Arm C, `500` randomized rows).

---

## 2. Ceilings-First Disassembly & Real-Logits Arm A / B / C / D Comparison

- **Baseline Release Disassembly (`v3.14.0`, `truncated_distribution_with_mode`)**: `0` AVX2 instructions (`0` `vmaxps`, `0` `vcvtps2pd`, `0` `vcmppd`, `0` `vmovmsk*`, `0` `popcnt`) — baseline `x86_64` SSE2 target + `f32_ord` / `f64` bit-twiddling kept both full-vocab `248,320`-element scans completely scalar (`115.20–119.98 ms` dist build share = `12.0%–12.2%` of 128-gen decode, far above the `2%` E2E abort ceiling).
- **Arms Tested**:
  - **Arm A (`Scalar`)**: Pre-patch `#1612` Arm B2 (`select_nth_unstable_by(k) + sort(prefix k)` with scalar max + scalar prefilter).
  - **Arm B (`Avx2MaxOnly`)**: 32-wide 4-accumulator AVX2 max + integer abs-bits finiteness guard (`< 0x7F80_0000`) + `stmxcsr` standard IEEE-754 guard (`(mxcsr & 0xE040) == 0`), scalar prefilter.
  - **Arm C (`Avx2F64Mask`)**: Arm B + 8-wide exact `_mm256_cvtps_pd` / `_mm256_cmp_pd(_CMP_GE_OQ)` bitmask + `popcnt` / `tzcnt` sparse ID extraction.
  - **Arm D (`Avx2F32CeilMask`, adopted default `Auto`)**: Arm B + Lean-proved exact ceiling `f32` threshold `h = next_up_f32_ge_f64_1627(cutoff_f64)` (`x >= h <==> f64(x) >= cutoff_f64` for all finite `f32`) with 32-wide `_mm256_cmp_ps(_CMP_GE_OQ)` bitmask + `popcnt` / `tzcnt`; fails closed to Arm C if `h` is out of finite `f32` range, and fails closed to exact scalar on `NaN`/`±Inf`/`±0.0` max/non-standard `MXCSR`/`force_all == 1`/`Reference`/`greedy`/`!(1 <= top_k <= 128 && n >= 1024)`.

| Real Saved Logits (`T=0.8, p=0.95`) | Rows | Fallbacks | Arm A (`Scalar`) | Arm B (`MaxOnly`) | Arm C (`F64Mask`) | **Arm D (`F32Ceil`)** | Arm D vs Arm C | Parity |
|:---|---:|---:|---:|---:|---:|---:|---:|:---|
| `k=32` (`conv_512` + `code_4096`) | 515 | `0` | `213.51 ms` | `123.83 ms` (`-42.00%`) | `36.73 ms` (`-82.80%`) | **`27.26 ms` (`-87.23%`)** | **`-25.80%`** | `0-ULP` (`515/515`) |
| `k=64` (`conv_512` + `code_4096`) | 512 | `0` | `216.96 ms` | `128.95 ms` (`-40.57%`) | `40.52 ms` (`-81.32%`) | **`30.34 ms` (`-86.02%`)** | **`-25.13%`** | `0-ULP` (`512/512`) |

---

## 3. Physical `N=6` Interleaved ABBA — Main & Full Control Suite (`RTX PRO 5000 72 GB`)

### Main Conditions (`T=0.8, p=0.95`, 6 prompts, 128 gen)

| Condition | Arm A Total (`ms`) | Arm C Total (`ms`) | **Arm D (`Auto`) Total (`ms`)** | Arm A Dist (`ms`) | Arm C Dist (`ms`) | **Arm D Dist (`ms`)** | Arm D vs C (Dist) | `p95 ITL` A → D | Natural Prod (`tok/s`) |
|:---|---:|---:|---:|---:|---:|---:|---:|:---|---:|
| **`MAIN k=32, p=0.95`** | `947.06` | `853.68` (`-9.86%`, `6/6`) | **`848.04` (`-10.46%`, `6/6`)** | `115.20` | `21.61` (`-81.24%`) | **`16.11` (`-86.02%`, `7.15×`)** | **`-25.46%`** | `18.56 → 17.31 ms` (`-6.72%`) | **`180.81 tok/s`** |
| **`MAIN k=64, p=0.95`** | `1,001.16` | `907.04` (`-9.40%`, `6/6`) | **`900.13` (`-10.09%`, `6/6`)** | `119.98` | `25.83` (`-78.47%`) | **`18.92` (`-84.23%`, `6.34×`)** | **`-26.76%`** | `18.65 → 17.34 ms` (`-7.01%`) | **`174.78 tok/s`** |

- **Keep-or-Revert Decision (Per `#1627` Acceptance Bar)**:
  - Both Arm C (`-81.24%`/`-78.47%` dist, `-9.86%`/`-9.40%` E2E) and Arm D (`-86.02%`/`-84.23%` dist, `-10.46%`/`-10.09%` E2E, `6/6` wins) crush the `>= 35%` dist-build and `>= 2%` E2E hurdles.
  - **Arm D** additionally beats **Arm C** by **`-25.46%` (`k=32`) / `-26.76%` (`k=64`)** on real E2E distribution build (`5×` above the `>= 5%` Arm D vs Arm C hurdle), so **Arm D is adopted as default `Auto` with fail-closed fallback to Arm C and exact scalar**.

### Control Suite (`N=6` Interleaved ABBA, Arm A Scalar vs Adopted Arm D `Auto`)

| Control Condition | Arm A Total (`ms`) | Arm D Total (`ms`) | Total Delta (Wins) | Arm A Dist (`ms`) | Arm D Dist (`ms`) | Dist Delta | `p95 ITL` A → D | Parity |
|:---|---:|---:|:---|---:|---:|---:|:---|:---|
| `CTRL k=0, p=0.95` (scalar) | `1,041.98` | `1,042.25` | `+0.03%` (`2/6`) | `164.15` | `164.21` | `+0.03%` | `21.27 → 21.33 ms` (`+0.29%`) | `0-ULP` (`6/6`) |
| `CTRL k=1, p=0.95` | `916.00` | **`823.06`** | **`-10.15%` (`6/6`)** | `105.34` | **`12.38`** | **`-88.25%`** | `18.33 → 17.20 ms` (`-6.13%`) | `0-ULP` (`6/6`) |
| `CTRL k=128, p=0.95` | `966.05` | **`867.99`** | **`-10.15%` (`6/6`)** | `113.90` | **`15.82`** | **`-86.11%`** | `18.67 → 17.38 ms` (`-6.89%`) | `0-ULP` (`6/6`) |
| `CTRL k=32, p=0.90` | `995.83` | **`896.99`** | **`-9.93%` (`6/6`)** | `113.88` | **`14.89`** | **`-86.93%`** | `18.32 → 17.16 ms` (`-6.35%`) | `0-ULP` (`6/6`) |
| `CTRL k=32, p=1.00` | `1,050.96` | **`947.05`** | **`-9.89%` (`6/6`)** | `197.22` | **`93.16`** | **`-52.76%`** | `19.30 → 17.96 ms` (`-6.96%`) | `0-ULP` (`6/6`) |
| `CTRL greedy` (`T=0`) | `860.30` | `860.44` | `+0.02%` (`3/6`) | `50.26` | `50.36` | `+0.21%` | `17.58 → 17.58 ms` (`+0.00%`) | `0-ULP` (`6/6`) |

## 4. Memory & Stability
- **Additional Resident VRAM**: `+0 B`
- **Additional CUDA Graphs**: `0`
- **Additional Vocab-Length Host Buffers**: `0`
- **1,000-Iteration Host RSS Stability**: `start = 62,988,692 KiB`, `end = 62,988,692 KiB`, **`delta = 0 KiB`**.

## 5. Reproduction Command
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
BENCH_1627_MODEL=/models/canonical/qwen38-z24 \
  cargo test -p leansonic-core --release --test gpu_1627_qwen38_mtp_avx2_prefilter -- --ignored --nocapture
```
