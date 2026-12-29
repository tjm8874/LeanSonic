# Issue `#1653` Receipt — Qwen3.8 `top_k = 0, 0.5 <= top_p < 1` AVX2 Prefilter (Arm B) & Exact `u128` Excluded-Mass Bound (Arm C)

- **Date**: `2026-12-29`
- **Hardware**: `NVIDIA RTX PRO 5000 72GB Blackwell` ×1 (`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1`) + `AMD Ryzen 9 9900X` (AVX2 + POPCNT, standard IEEE-754 MXCSR), Rust `1.96.1` `--release`
- **Model**: `Qwen3.8-Flash-Next Z24` (`Group-32 4-bit affine`, `48/48` layers VRAM resident, `27.6 GiB` HostPinned THP Engram, built-in 1-layer MTP drafter, `LEANSONIC_Q38_COMPACT=0`, `C = 1`, `ctx = 8192`, `k_max = 3`)
- **Workloads**: 6 canonical prompts (`conv/code/json × 512/4096`), `128` generated tokens, seeds `1560..=1565`
- **Lean 4 Proofs**: [`spec/LeanSonic/Proofs/Qwen38TopPExactBound1653.lean`](../../spec/LeanSonic/Proofs/Qwen38TopPExactBound1653.lean) (`12,777` theorems / `226` modules, `0 sorry`, `0` custom axioms, `0` faithfulness violations, Critical Domain `100.0%` / `0` magic, Aeneas `3/3` PASS)

---

## 1. Keep-or-Revert Verdict (Strict `#1653` Gate)

| Arm | Mechanism | Main `T=1.0, k=0, p=0.95` Geomean (18 ABBA blocks) | Paired `95% CI` | Hurdle | Decision |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Arm A** | Baseline `Auto` (scalar scan on `k=0, p<1`) | `1.0000` | — | — | Baseline |
| **Arm B** | Extend `#1627` 32-wide AVX2+POPCNT max + ceiling-`f32` prefilter to `k=0, 0.5 <= p < 1, V=248,320` | **`0.8891` (`-11.09%` E2E, `+12.47%` tok/s)** | **`[0.8864, 0.8918]`** | `<= 0.98`, `CI95_hi < 1` | **KEEP (`Auto` default)** |
| **Arm C** | Arm B + exact `u128` excluded-mass bound (`S=2^52, D=2^24, E <= (FD-PH)/P`) before `force_all=1` | `0.9946` vs B (`-0.54%` E2E) | `[0.9905, 0.9988]` | `<= 0.99`, `CI95_hi < 1` | **OPT-IN ONLY (`ExactU128`)** — missed `<= 0.99` on Main `p=0.95`; `-4.39%` (`0.9561`) on Aux `T=0.8, p=0.99` |

Following `#1653` strictly (*"C 未達なら B だけで判断する"*), **Arm B** is adopted as the production `Auto` default (`-11.09%` E2E, `p95 ITL -5.0%..-10.3%`, `0-ULP` exact, `+0 B` VRAM), while **Arm C** (`TruncatedDistToppBoundMode::ExactU128`, Lean 4-verified and `0-ULP` exact) is retained as an explicit opt-in mode without adding fallback overhead to default `Auto`.

---

## 2. Ceilings-First Preceding Gate (Real `Qwen3.8-Flash-Next Z24` Logit Rows)

Measured over all captured `q_draft` and `p_target` logit rows across the 6 canonical workloads (`128` gen, seeds `1560..=1565`):

| Condition | Row Kind | Rows | Avg Init Cands | Fallback (`force_all=1`) | Arm C Pass Rate | Arm A (ms) | Arm B (ms) | Arm C (ms) | Arm B Ceiling (`% E2E`) | Arm C vs B Ceiling (`% E2E`) | Parity Mismatches |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`T=1.0, k=0, p=0.95`** (Main, sum E2E `6,363.1 ms`) | `q_draft` | `690` | `22,598.7` | `13` (`1.88%`) | `10/13` (`76.9%`) | `830.31` | `486.09` | `434.46` | **`+5.41%`** | `+0.81%` | `0 / 0` |
| **`T=1.0, k=0, p=0.95`** (Main) | `p_target` | `766` | `11,104.1` | `3` (`0.39%`) | `2/3` (`66.7%`) | `590.20` | `241.02` | `231.98` | **`+5.49%`** | `+0.14%` | `0 / 0` |
| **`T=0.8, k=0, p=0.90`** (Aux, sum E2E `5,116.2 ms`) | `q_draft` | `703` | `3,344.2` | `1` (`0.14%`) | `1/1` (`100.0%`) | `362.89` | `83.56` | `77.98` | **`+5.46%`** | `+0.11%` | `0 / 0` |
| **`T=0.8, k=0, p=0.90`** (Aux) | `p_target` | `766` | `1,249.9` | `0` (`0.00%`) | `0/0` | `331.64` | `46.44` | `45.97` | **`+5.57%`** | `+0.01%` | `0 / 0` |
| **`T=0.8, k=0, p=0.99`** (Aux, sum E2E `5,960.7 ms`) | `q_draft` | `699` | `3,078.4` | `65` (`9.30%`) | `53/65` (`81.5%`) | `761.90` | `509.43` | `283.80` | **`+4.24%`** | **`+3.79%`** | `0 / 0` |
| **`T=0.8, k=0, p=0.99`** (Aux) | `p_target` | `765` | `1,174.6` | `25` (`3.27%`) | `22/25` (`88.0%`) | `493.73` | `210.42` | `118.93` | **`+4.75%`** | **`+1.53%`** | `0 / 0` |

*Key insight*: On Main (`T=1.0, p=0.95`), Arm B captures **`693.40 ms` (`10.90%` E2E)** because AVX2+POPCNT accelerates all `1,456` rows, whereas `force_all=1` fallback occurs on only `16/1,456` rows (`1.10%`), capping Arm C's additional gain at `60.67 ms` (`0.95%` of Arm A E2E / `1.07%` of Arm B E2E). At `T=0.8, p=0.99`, fallback rises to `9.30%` on `q_draft` / `3.27%` on `p_target`, where Arm C saves **`317.12 ms` (`5.32%` E2E)**.

---

## 3. Physical Blackwell Interleaved ABBA Results (`18` Paired ABBA Blocks / Suite)

### A. Main Condition (`T = 1.0, k = 0, p = 0.95`): Arm A vs Arm B

| Workload | Arm A E2E (ms) | Arm B E2E (ms) | `B / A` Ratio | Arm A `p95 ITL` (ms) | Arm B `p95 ITL` (ms) | `p95` Ratio |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `conv_512` (seed `1560`) | `1,058.47` | `941.93` | **`0.8899`** (`-11.01%`) | `17.273` | `15.841` | `0.9171` |
| `code_512` (seed `1561`) | `932.69` | `831.47` | **`0.8915`** (`-10.85%`) | `14.190` | `12.795` | `0.9017` |
| `json_512` (seed `1562`) | `947.83` | `846.67` | **`0.8933`** (`-10.67%`) | `16.803` | `15.968` | `0.9503` |
| `conv_4096` (seed `1563`) | `1,094.51` | `972.80` | **`0.8888`** (`-11.12%`) | `21.021` | `18.861` | `0.8972` |
| `code_4096` (seed `1564`) | `860.61` | `755.77` | **`0.8782`** (`-12.18%`) | `11.768` | `10.856` | `0.9225` |
| `json_4096` (seed `1565`) | `867.25` | `774.57` | **`0.8931`** (`-10.69%`) | `16.751` | `15.569` | `0.9295` |
| **Geomean (`18` pairs)** | — | — | **`0.8891`** (`-11.09%`, `CI95=[0.8864, 0.8918]`) | — | — | **All improved** |

### B. Main Condition (`T = 1.0, k = 0, p = 0.95`): Arm B vs Arm C

| Workload | Arm B E2E (ms) | Arm C E2E (ms) | `C / B` Ratio | Arm B `p95 ITL` (ms) | Arm C `p95 ITL` (ms) | `p95` Ratio |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `conv_512` | `945.13` | `926.97` | `0.9808` | `15.903` | `15.771` | `0.9917` |
| `code_512` | `834.32` | `830.98` | `0.9960` | `12.925` | `12.886` | `0.9970` |
| `json_512` | `849.03` | `847.90` | `0.9987` | `15.998` | `15.099` | `0.9438` |
| `conv_4096` | `973.13` | `965.28` | `0.9919` | `18.844` | `18.853` | `1.0005` |
| `code_4096` | `757.63` | `758.21` | `1.0008` | `10.893` | `10.885` | `0.9992` |
| `json_4096` | `776.00` | `775.90` | `0.9999` | `15.576` | `15.585` | `1.0006` |
| **Geomean (`18` pairs)** | — | — | **`0.9946`** (`-0.54%`, `CI95=[0.9905, 0.9988]` — **> `0.99` hurdle**) | — | — | `0.9438..1.0006` |

### C. Auxiliary Condition (`T = 0.8, k = 0, p = 0.99`): Arm B vs Arm C

| Workload | Arm B E2E (ms) | Arm C E2E (ms) | `C / B` Ratio | Arm B `p95 ITL` (ms) | Arm C `p95 ITL` (ms) | `p95` Ratio |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `conv_512` | `991.74` | `901.29` | **`0.9088`** (`-9.12%`) | `18.808` | `16.259` | `0.8645` |
| `code_512` | `857.58` | `833.38` | **`0.9718`** (`-2.82%`) | `12.079` | `12.276` | `1.0163` |
| `json_512` | `849.84` | `832.02` | **`0.9790`** (`-2.10%`) | `17.981` | `18.324` | `1.0191` |
| `conv_4096` | `901.37` | `841.75` | **`0.9339`** (`-6.61%`) | `12.551` | `10.307` | `0.8212` |
| `code_4096` | `829.57` | `795.14` | **`0.9585`** (`-4.15%`) | `15.648` | `12.333` | `0.7881` |
| `json_4096` | `785.90` | `775.76` | **`0.9871`** (`-1.29%`) | `11.854` | `11.837` | `0.9985` |
| **Geomean (`18` pairs)** | — | — | **`0.9561`** (`-4.39%`, `CI95=[0.9421, 0.9703]`) | — | — | — |

### D. Controls & Memory Stability

| Check | Arm A (ms) | Arm C (ms) | Ratio | Status |
| :--- | ---: | ---: | ---: | :---: |
| `ctrl_greedy` (`T=0`) | `902.32` | `900.76` | `0.9983` (`-0.17%`) | PASS |
| `ctrl_k32_p95` (`T=0.8, k=32, p=0.95`, vs Scalar) | `912.40` | `823.95` | `0.9031` (`-9.69%`) | PASS |
| `ctrl_k64_p95` (`T=0.8, k=64, p=0.95`, vs Scalar) | `912.97` | `823.88` | `0.9024` (`-9.76%`) | PASS |
| `ctrl_k0_p1` (`T=1.0, k=0, p=1.0`, `#1637/#1646` path) | `1,474.39` | `1,474.55` | `1.0001` (`+0.01%`) | PASS |
| `ctrl_short16` (`16` gen, `T=1.0, k=0, p=0.95`) | `179.15` | `163.90` | `0.9149` (`-8.51%`) | PASS |
| **VRAM / CUDA Graphs / Extra Vocab Buffers** | `+0 B` / `0` / `0` | `+0 B` / `0` / `0` | — | PASS |
| **1,000-Iter Host RSS Delta** | `62,503,136 KiB` | `62,503,136 KiB` | **`0 KiB`** | PASS |

---

## 4. `0-ULP` Correctness & Reproducibility

- **GPU Replay Parity (`A == B == C`)**: `fixed_k3_T1_p95` (`sha=6ac2064799cda842`), `natural_T1_p95` (`sha=1f7222b9c714e8f6`), `natural_T08_p99` (`sha=0ea1079235133e5d`) — exact bit-for-bit match on `out_tokens`, `accept_counts`, `rollback_rows`, `widths`, `mtp_pos_end`, `mtp_last_conf_bits`, and `final_logits_sha`.
- **CPU Oracle & Counterexamples (`crates/leansonic-core/tests/qwen38_1653_topp_exact_bound.rs`)**: `3/3` PASS including `#1013`, `#1020`, `#1030` (`34 -> 33`), `#1653` 3 synthetic rows, adjacent `f32` cutoff boundaries, ties, `NaN`/`-Inf`, `max = ±0.0`, deep underflow (`-999`), `p = 1.0`, and `p = 1 - 2^-24`.

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 LEANSONIC_Q38_COMPACT=0 \
  BENCH_1653_MODEL=/models/canonical/qwen38-z24 \
  cargo test --release -p leansonic-core --test gpu_1653_qwen38_topp_prefilter -- --ignored --nocapture
```
