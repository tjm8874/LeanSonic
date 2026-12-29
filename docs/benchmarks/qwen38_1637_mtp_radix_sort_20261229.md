# Issue `#1637`: Qwen3.8 Full-Vocab Sampled MTP Top-32-Bit 8-Bit LSD Radix Sort + Local Repair — Preceding Gate & `N=6` ABBA Receipt (`2026-12-29`)

## 1. Test Configuration
- **GPU**: Single `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`)
- **Host CPU**: `AMD Ryzen 9 9900X 12-Core Processor` (Rust `1.96.1`, `--release`, default target)
- **Model**: `Qwen3.8-Flash-Next Z24` (`Group-32` 4-bit affine, `48/48` layers resident in VRAM, built-in 1-layer QSA+MoE MTP drafter, `compact = OFF`, `C = 1`, `ctx = 8192`, `k_max = 3`, `128` generated tokens)
- **Scope**: `Qwen3.8` `Auto`, finite positive `T`, `top_k = 0`, `top_p = 1.0`, `vocab_len == cands.len() == 248,320`, positive finite weights in strictly ascending token ID order, LSB-byte max count `< n / 2` (fail-closed to legacy `sort_unstable_by` on any edge condition or allocation error).
- **Lean 4 SSOT**: [`spec/LeanSonic/Proofs/Qwen38MtpRadixSort1637.lean`](../../spec/LeanSonic/Proofs/Qwen38MtpRadixSort1637.lean) (`12,669` theorems / `221` modules, `0 sorry`, `0` custom axioms, `0` faithfulness violations, `modularity warnings = 11`, Critical Domain `100.0%` across all 4 axes / `0 unv_magic`, Aeneas `11/11` PASS).

---

## 2. Preceding Gate: Real `Qwen3.8` Logit Rows (`64` Rows, `N=6` Interleaved ABBA, Alloc + Free Included)

| Metric (`T=1.0, top_k=0, top_p=1.0`, `V=248,320`) | Arm A (`Reference`) | **Arm B (`#1637` LSD Radix + Repair)** | Delta (`Speedup`) | Gate (`<= -20%`) |
|:---|---:|---:|---:|:---:|
| **Sequential 64-Row Total (`ms`)** | `374.425 ms` (`5.850 ms/row`) | **`168.314 ms` (`2.630 ms/row`)** | **`-55.05%` (`2.22×`)** | **PASS (`2.75×` hurdle)** |
| **2-Row Parallel Critical Path (`#1596`, `ms`)** | `198.678 ms` | **`91.486 ms`** | **`-53.95%` (`2.17×`)** | **PASS** |

- **Real-Logits Diagnostics (`64` captured rows from `conv_512` + `code_4096`)**:
  - `active = 64/64` (`0` fallbacks, `0.0%` fallback rate)
  - `avg_passes = 4.00`, `avg_repaired_elems = 2,533.1 / 248,320` (`1.02%`), `max_conflict_run = 4`
  - **`64/64` real logit rows `0-ULP` exact** on every `(token_id, f64::to_bits())`, normalized probability, and CDF boundary draw.

---

## 3. Physical `RTX PRO 5000 72 GB` `N=6` Interleaved `A-B-B-A` E2E Results (`Natural AdaptiveGated` ON Both Arms, Seeds `1560..=1565`)

| Workload (`128` gen, `k_max=3`, `AdaptiveGated` ON) | Arm A (`main`) `ms` | **Arm B (`#1637`) `ms`** | Geomean Ratio | Delta | Arm A `tok/s` | **Arm B `tok/s`** | Wins | `p95 ITL` A → B | `p95` Delta |
|:---|---:|---:|---:|---:|---:|---:|---:|:---|---:|
| **`conv_512`** (`T=1, k=0, p=1`) | `1,880.53` | **`1,261.44`** | **`0.6269`** | **`-37.31%`** | `68.08` | **`101.50`** | **`6/6`** | `30.65 → 20.56 ms` | **`-32.93%`** |
| **`code_512`** (`T=1, k=0, p=1`) | `1,793.04` | **`1,240.89`** | **`0.6860`** | **`-31.40%`** | `71.40` | **`103.16`** | **`6/6`** | `28.47 → 18.09 ms` | **`-36.47%`** |
| **`json_512`** (`T=1, k=0, p=1`) | `1,807.27` | **`1,186.90`** | **`0.6372`** | **`-36.28%`** | `70.86` | **`107.84`** | **`6/6`** | `28.21 → 17.66 ms` | **`-37.40%`** |
| **`conv_4096`** (`T=1, k=0, p=1`) | `1,810.68` | **`1,225.13`** | **`0.6753`** | **`-32.47%`** | `70.69` | **`104.48`** | **`6/6`** | `26.73 → 17.68 ms` | **`-33.86%`** |
| **`code_4096`** (`T=1, k=0, p=1`) | `1,835.82` | **`1,192.35`** | **`0.6272`** | **`-37.28%`** | `69.86` | **`107.36`** | **`6/6`** | `24.77 → 17.70 ms` | **`-28.56%`** |
| **`json_4096`** (`T=1, k=0, p=1`) | `1,772.66` | **`1,175.52`** | **`0.6743`** | **`-32.57%`** | `72.21` | **`108.89`** | **`6/6`** | `28.43 → 17.87 ms` | **`-37.13%`** |
| **Main 6-Workload Geomean** | — | — | **`0.6540`** | **`-34.60%` (`1.53×`)** | — | — | **`36/36`** | Pair `CI95`: **`[0.6341, 0.6732]`** | Seed `CI95`: **`[0.6364, 0.6688]`** |
| `ctrl_k32_p95` (`T=0.8, k=32, p=0.95`) | `778.38` | `777.89` | `0.9985` | `-0.15%` | `164.45` | `164.55` | `2/6` | `11.11 → 11.28 ms` | `+1.57%` |
| `ctrl_k64_p95` (`T=0.8, k=64, p=0.95`) | `789.30` | `789.55` | `1.0000` | `+0.00%` | `162.18` | `162.13` | `2/6` | `10.39 → 10.40 ms` | `+0.13%` |
| `ctrl_k0_p95` (`T=1.0, k=0, p=0.95`) | `1,133.14` | `1,121.45` | `0.9929` | `-0.71%` | `113.03` | `114.20` | `5/6` | `21.57 → 21.38 ms` | `-0.88%` |
| `ctrl_greedy` (`T=0.0`) | `735.02` | `734.24` | `0.9998` | `-0.02%` | `174.15` | `174.33` | `2/6` | `16.91 → 16.93 ms` | `+0.13%` |
| `ctrl_short16` (`16` gen, `T=1, k=0, p=1`) | `309.10` | **`204.00`** | **`0.6561`** | **`-34.39%`** | `51.79` | **`78.47`** | **`6/6`** | `63.39 → 39.35 ms` | **`-37.92%`** |

---

## 4. `0-ULP` Exact Parity Across Fixed-Width (`k=3`) & Deterministic Natural-Width (`widths = 1..3`)

Note: Live wall-clock `CurveKController` inside `spec_decode_tokens_sampled` adapts draft width `k` based on observed `t_cycle.elapsed()`, so a `35%` per-cycle speedup shifts the live width trajectory between Arm A and Arm B. Controlling for wall-clock width adaptation (`gpu_1637_full_0ulp_fixed_and_natural_det`, `128` generated tokens across all `6` canonical workloads, seeds `1560..=1565`) confirms **`12/12` (`100%`) `0-ULP` bit-exact parity** on output token IDs, draft widths, accept counts, rollback rows, `mtp_pos_end`, `mtp_last_conf_bits`, and final logits SHA-256:

| Workload (Seed) | Fixed `k=3` A → B (`ms`) | Natural `widths=1..3` A → B (`ms`) | `0-ULP` (IDs / Widths / Accept / Rollback / MTP / Logits SHA) |
|:---|---:|---:|:---:|
| `conv_512` (`1560`) | `2,536.96 → 1,602.41` (`-36.84%`) | `2,394.48 → 1,567.15` (`-34.55%`) | **`PASS` (`0-ULP`)** |
| `code_512` (`1561`) | `2,337.22 → 1,478.39` (`-36.75%`) | `2,287.72 → 1,468.04` (`-35.83%`) | **`PASS` (`0-ULP`)** |
| `json_512` (`1562`) | `2,409.50 → 1,528.42` (`-36.57%`) | `2,241.19 → 1,437.83` (`-35.85%`) | **`PASS` (`0-ULP`)** |
| `conv_4096` (`1563`) | `2,459.47 → 1,566.74` (`-36.30%`) | `2,421.48 → 1,620.34` (`-33.08%`) | **`PASS` (`0-ULP`)** |
| `code_4096` (`1564`) | `2,612.59 → 1,684.46` (`-35.53%`) | `2,184.91 → 1,363.07` (`-37.61%`) | **`PASS` (`0-ULP`)** |
| `json_4096` (`1565`) | `2,385.82 → 1,518.27` (`-36.36%`) | `2,276.40 → 1,456.20` (`-36.03%`) | **`PASS` (`0-ULP`)** |

- Plus CPU differential & edge-case tests (`qwen38_mtp_radix_sort_1637`: `2/2` PASS covering Gaussian `248,320`, same-top-32-bit lower-bit inversions & ties, `±0.0`, `1e-8` tiny spread, `NaN`/`-Inf`/underflow/ID gaps, and controls).

---

## 5. Memory & Stability
- **Additional Resident VRAM**: `+0 B`
- **Additional CUDA Graphs**: `0`
- **Per-Row Host Scratch**: `3,973,120 B` (`16 B × 248,320`) + `4,096 B` stack histogram (`2` parallel rows = `7,954,432 B = 7.59 MiB < 8 MiB`, formally proved in `q38_radix_scratch_mem_bound_1637`).
- **1,000-Iteration Host RSS Stability**: `before = 62,618,308 KiB`, `after 100 = 62,618,308 KiB`, `after 1,000 = 62,618,308 KiB` (**`delta = 0 KiB`**).

## 6. Reproduction Commands
```bash
# CPU differential & edge cases
cargo test --release -p leansonic-core --test qwen38_mtp_radix_sort_1637 -- --nocapture

# Physical RTX PRO 5000 72 GB Preceding Gate + 1,000-iter RSS + Full 0-ULP Parity
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 BENCH_1637_MODEL=/models/canonical/qwen38-z24 \
  cargo test --release -p leansonic-core --test gpu_1637_qwen38_mtp_radix_sort -- --ignored --nocapture
```
