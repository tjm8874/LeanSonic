# Issue `#1646`: Qwen3.8 Full-Vocab Sampled MTP Normalization Denominator Reuse (`sum_kept = sum_all`) — 4-Arm (`A / B / C / D`) Evaluation & `N=12` ABBA Receipt (`2026-12-29`)

## 1. Test Configuration & Arm Selection
- **GPU**: Single `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`)
- **Host CPU**: `AMD Ryzen 9 9900X 12-Core Processor` (Rust `1.96.1`, `--release`, default target)
- **Model**: `Qwen3.8-Flash-Next Z24` (`Group-32` 4-bit affine, `48/48` layers resident in VRAM, built-in 1-layer QSA+MoE MTP drafter, `compact = OFF`, `C = 1`, `ctx = 8192`, `k_max = 3`, `128` generated tokens, `AdaptiveGated` ON across all arms, seeds `1560..=1565`)
- **Arms Compared**:
  - **Arm A (`origin/main`)**: Baseline post-`#1637` (`sum_all` + second `sum_kept` Neumaier loop + full-slice `proposal_only_max_prob` fold).
  - **Arm B (Adopted Default `Auto`)**: Reuse `sum_kept = sum_all` ONLY on the final accepted iteration when `sort_mode == Auto`, `top_k == 0`, `top_p == 1.0`, `vocab_len == cands.len() == 248,320`, and `dropped_tail == 0` (resetting to `None` on every retry). Touches only `spec_sampling.rs`.
  - **Arm C (Not Adopted)**: `O(1)` sorted-head `q[0].1 as f32` confidence only.
  - **Arm D (Not Adopted)**: Both Arm B + Arm C.
- **Keep-or-Revert Decision**:
  - In the 4-arm symmetric interleaved `N=6` ABBA (`A-B-C-D / D-C-B-A`), **Arm B** alone achieved **`0.9741` (`-2.59%`, `34/36` wins, Seed `CI95 = [0.9698, 0.9788]`)**, **Arm C** alone (`0.9812`, `-1.88%`) missed the `<= 0.98` hurdle, and **Arm D** (`0.9727`, `-2.73%`, Seed `CI95 = [0.9573, 0.9895]`) differed from Arm B by only `-0.14%` (overlapping CIs).
  - Per `#1646`'s simplicity rule ("単独で同等なら簡単な腕を採用"), **Arm B** is adopted cleanly without modifying `qwen38_mtp.rs` or `hardening_1545_1546.rs`, and independently confirmed in a dedicated full 11-workload `N=6` ABBA (`0.9804`, `-1.96%`, `34/36` wins; pooled `N=12` geomean **`0.9772` (`-2.28%`, `68/72` wins)**).
- **Lean 4 SSOT**: [`spec/LeanSonic/Proofs/Qwen38MtpNormReuse1646.lean`](../../spec/LeanSonic/Proofs/Qwen38MtpNormReuse1646.lean) (`12,708` theorems / `223` modules, `0 sorry`, `0` custom axioms, `0` faithfulness violations, `modularity warnings = 11`, Critical Domain `100.0%` all 4 axes / `0 unv_magic`, Aeneas `11/11` PASS).

---

## 2. Preceding Gate: Disassembly & Real `Qwen3.8` Logit Rows (`64` Rows, `N=6`)
- **Release Disassembly (`objdump -d`, `truncated_distribution_with_modes`)**: Confirmed both ascending Neumaier loops (`7` `subsd` instructions) remain in `rustc 1.96.1 --release` Arm A code (LLVM did not auto-eliminate the second pass).
- **64 Real `Qwen3.8` Logit Rows (`conv_512` + `code_4096`, `T=1, k=0, p=1`, `V=248,320`)**:
  - `p` distribution build (64 rows sequential): `167.505 → 157.083 ms` (**`-6.22%`**, `-162.8 µs/row`)
  - 2-row parallel critical path (`#1596`, 32 pairs): `92.323 → 88.470 ms` (**`-4.17%`**)
  - `q` distribution build + confidence (`fold max` vs `O(1)` head): `173.498 → 157.087 ms` (**`-9.46%`**, `-256.4 µs/row`)

---

## 3. Physical `RTX PRO 5000 72 GB` 4-Arm (`A / B / C / D`) & Adopted Arm B Full 11-Workload ABBA

### A. 4-Arm Symmetric Interleaved `N=6` ABBA (`A-B-C-D / D-C-B-A`, 6 Main Workloads, Seeds `1560..=1565`)

| Arm | Main 6-WL E2E Geomean (`Arm / A`) | Delta | Pair `95% CI` | Seed `95% CI` | Wins | `p95 ITL` Range | Decision |
|:---|---:|---:|:---|:---|---:|:---|:---:|
| **Arm B (`sum_all` reuse only)** | **`0.9741`** | **`-2.59%`** | **`[0.9651, 0.9831]`** | **`[0.9698, 0.9788]`** | **`34/36`** | **`-1.04% .. -5.54%`** | **ADOPTED (Simpler)** |
| Arm C (`O(1)` head max only) | `0.9812` | `-1.88%` | `[0.9729, 0.9879]` | `[0.9751, 0.9889]` | `33/36` | `-0.66% .. -2.03%` | Not Adopted (`> 0.98`) |
| Arm D (Both B + C) | `0.9727` | `-2.73%` | `[0.9564, 0.9877]` | `[0.9573, 0.9895]` | `32/36` | `-1.90% .. -3.52%` | Not Adopted (`-0.14%` vs B) |

### B. Dedicated Adopted Arm B vs Arm A Full 11-Workload `N=6` Interleaved ABBA (Independent Confirmation)

| Workload (`128` gen, `k_max=3`, `AdaptiveGated` ON) | Arm A `ms` | **Arm B `ms`** | Geomean Ratio | Delta | Arm A `tok/s` | **Arm B `tok/s`** | Wins | `p95 ITL` A → B | `p95` Delta |
|:---|---:|---:|---:|---:|---:|---:|---:|:---|---:|
| `conv_512` (`T=1, k=0, p=1`) | `1,279.64` | **`1,231.28`** | `0.9738` | **`-2.62%`** | `100.04` | **`103.96`** | `6/6` | `21.19 → 20.73 ms` | **`-2.20%`** |
| `code_512` (`T=1, k=0, p=1`) | `1,234.03` | **`1,198.21`** | `0.9718` | **`-2.82%`** | `103.73` | **`106.83`** | `6/6` | `18.06 → 17.60 ms` | **`-2.54%`** |
| `json_512` (`T=1, k=0, p=1`) | `1,181.91` | **`1,160.09`** | `0.9957` | `-0.43%` | `108.31` | **`110.34`** | `5/6` | `17.62 → 17.42 ms` | **`-1.13%`** |
| `conv_4096` (`T=1, k=0, p=1`) | `1,232.28` | **`1,202.80`** | `0.9720` | **`-2.80%`** | `103.88` | **`106.42`** | `6/6` | `17.77 → 17.29 ms` | **`-2.66%`** |
| `code_4096` (`T=1, k=0, p=1`) | `1,201.89` | **`1,175.38`** | `0.9883` | `-1.17%` | `106.50` | **`108.91`** | `5/6` | `17.73 → 17.29 ms` | **`-2.50%`** |
| `json_4096` (`T=1, k=0, p=1`) | `1,214.49` | **`1,195.22`** | `0.9812` | **`-1.88%`** | `105.40` | **`107.10`** | `6/6` | `17.95 → 17.62 ms` | **`-1.82%`** |
| **Dedicated `N=6` Main Geomean** | — | — | **`0.9804`** | **`-1.96%`** | — | — | **`34/36`** | Pair `CI95`: **`[0.9725, 0.9901]`** | Seed `CI95`: **`[0.9724, 0.9892]`** |
| **Pooled `N=12` (Run A + Run B)** | — | — | **`0.9772`** | **`-2.28%`** | — | — | **`68/72`** | — | All `p95 < 0%` |
| `ctrl_k32_p95` (`T=0.8, k=32, p=0.95`) | `768.16` | `768.60` | `0.9995` | `-0.05%` | `166.64` | `166.54` | `4/6` | `11.30 → 11.12 ms` | `-1.58%` |
| `ctrl_k64_p95` (`T=0.8, k=64, p=0.95`) | `789.40` | `789.15` | `0.9994` | `-0.06%` | `162.16` | `162.21` | `4/6` | `10.40 → 10.38 ms` | `-0.18%` |
| `ctrl_k0_p95` (`T=1.0, k=0, p=0.95`) | `1,135.99` | `1,126.33` | `0.9858` | `-1.42%` | `112.73` | `113.68` | `6/6` | `21.54 → 21.38 ms` | `-0.76%` |
| `ctrl_greedy` (`T=0.0`) | `724.25` | `725.05` | `1.0010` | `+0.10%` | `176.73` | `176.54` | `1/6` | `17.07 → 17.10 ms` | `+0.15%` |
| `ctrl_short16` (`16` gen, `T=1, k=0, p=1`) | `203.02` | **`199.42`** | **`0.9813`** | **`-1.87%`** | `78.85` | **`80.26`** | **`6/6`** | `39.31 → 38.31 ms` | **`-2.53%`** |

---

## 4. `0-ULP` Exact Parity & Memory Stability
- **`0-ULP` Parity**: `64/64` real logit rows exact on every `(token_id, f64::to_bits())` & confidence `f32::to_bits()`, `12/12` fixed `k=3` and deterministic natural-width `1..3` 128-gen GPU replays (`conv/code/json × 512/4096`, seeds `1560..=1565`) exact on tokens, widths, accept counts, rollback rows, `mtp_pos`, `last_conf_bits`, and final logits SHA-256, plus CPU edge-case tests (`qwen38_mtp_norm_reuse_1646` `2/2`, including `top_p=0.5` truncation counterexample).
- **Memory**: `+0 B` VRAM, `0` extra CUDA Graphs, `0` extra vocab-length host buffers, `1,000`-iteration RSS `62,581,876 → 62,581,876 KiB` (**`delta = 0 KiB`**).

## 5. Reproduction Command
```bash
cargo test --release -p leansonic-core --test qwen38_mtp_norm_reuse_1646 -- --nocapture
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 BENCH_1646_MODEL=/models/canonical/qwen38-z24 \
  BENCH_1646_FULL_PARITY=1 cargo test --release -p leansonic-core --test gpu_1646_qwen38_mtp_norm_reuse \
  gpu_1646_preceding_gate_and_0ulp_parity -- --ignored --nocapture
```
