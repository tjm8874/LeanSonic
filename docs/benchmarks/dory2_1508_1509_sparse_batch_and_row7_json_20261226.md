# Dory2.0-4B Dual-Blackwell Receipt — Issues `#1508` & `#1509` (2026-12-26)

## Scope
1. **Issue `#1508`**: Fused `1,024`-CTA Union-Masked Batched Q8\_0 DP4A LM Head + Direct Masked Argmax (`dory2_q8_dp4a_masked_batch_lmhead_argmax_stage1_1508` + `dory2_argmax_masked_batch_stage2_1024_1508`) for `#1480` grammar verification windows (`2 ≤ B ≤ 7`, `0-ULP` exact vs dense `#1480`, `+0 B` resident GPU VRAM).
2. **Issue `#1509`**: `> 16,384`-token strict-JSON re-request reuse via Target-only GPU Row-7 (`slots 0..56`, `49.22 MiB` D2D, keeping `1,148 MiB` KV `0..14` live in-place) + exact unmasked FP32 host `first_logits` (`512 KiB` single entry, total host footprint `602,688 B ≤ 640 KiB` at `P = 19,600`, `+0 B` GPU VRAM).

## Formal Verification (Gate 1)
- Module: `spec/LeanSonic/Proofs/Dory2SparseBatchAndRow7Json1508_1509.lean`
- Total Lean 4 proofs: **`11,089` theorems across `177` modules** (`0 sorry`, `0` custom axioms, `0` Gate 0 touches).
- Proved invariants:
  - `dory2_union_mask_skip_sound_1508`: OR-union skip never skips any allowed `(b, v)` pair (`0-ULP` sound).
  - `dory2_row7_masks_disjoint_from_logits_rows_1508`: both dense logits rows `0..B` and fused `1,024`-CTA stage-1 `(keys, ids)` scratch `[0, 65536)` are strictly disjoint from Row-7 masks at `[3,670,016, 3,784,704)`.
  - `dory2_row7_spec_and_json_mutually_exclusive_1509`: `#1479` speculative Row-7 (`has_draft = true`) and `#1509` JSON Row-7 (`has_draft = false, need_first_logits = true`) are mutually exclusive on both save and hit paths.
  - `dory2_row7_json_host_footprint_and_d2d_1509`: Target-only D2D = `56 × 921,600 = 51,609,600 B` (`49.22 MiB`), host footprint at `P = 19,600` = `602,688 B ≤ 655,360 B (640 KiB)`.

## Hardware Results (Dual Blackwell, Interleaved ABBA `N=12`, `Dory2.0-4B Q8_K_XL`, `K=4 PerLoop`, BF16 Prefill)

### 1. Issue `#1508`: Fused 1,024-CTA Union-Masked Batched LM Head + Argmax
| GPU | Workload | Arm A (`#1480` dense) | Arm B (`#1508` fused) | Delta | Wins (`N=12`) | E2E Delta | `0-ULP` (Graph ON/OFF) | Steady VRAM Delta |
| :--- | :--- | ---: | ---: | ---: | :---: | ---: | :---: | ---: |
| **RTX PRO 5000 72GB** | `enum_records` (`230` tok) | `268.81 tok/s` | **`274.65 tok/s`** | **`+2.17%`** | **`12/12`** | **`+2.00%`** (`909.62 → 891.40 ms`) | PASS | `0 B` |
| **RTX PRO 5000 72GB** | `city_weather` (`21` tok) | `308.89 tok/s` | **`313.56 tok/s`** | **`+1.51%`** | **`12/12`** | **`+0.81%`** (`121.46 → 120.48 ms`) | PASS | `0 B` |
| **RTX PRO 5000 72GB** | Dense control (`64` tok) | `603.47 ms` | `603.45 ms` | `+0.00%` | — | `+0.00%` | PASS | `0 B` |
| **RTX PRO 4500 32GB** | `enum_records` (`230` tok) | `200.01 tok/s` | **`204.81 tok/s`** | **`+2.40%`** | **`12/12`** | **`+2.25%`** (`1201.64 → 1174.62 ms`) | PASS | `0 B` |
| **RTX PRO 4500 32GB** | `city_weather` (`21` tok) | `225.34 tok/s` | **`229.19 tok/s`** | **`+1.71%`** | **`12/12`** | **`+1.08%`** (`144.43 → 142.87 ms`) | PASS | `0 B` |
| **RTX PRO 4500 32GB** | Dense control (`64` tok) | `809.66 ms` | `809.65 ms` | `+0.00%` | — | `+0.00%` | PASS | `0 B` |

### 2. Issue `#1509`: `P = 19,600` Strict-JSON `X → Y → Y → X` Reuse (Distinct First Token IDs `1123` vs `1091`)
| GPU | Metric | Arm A (`#1509` OFF) | Arm B (`#1509` ON) | Speedup / Delta | Wins (`N=12`) | `0-ULP` (Raw 1st Logits + Next Dense Logits + 4-Item Toks) | GPU VRAM Delta |
| :--- | :--- | ---: | ---: | ---: | :---: | :---: | ---: |
| **RTX PRO 5000 72GB** | Resend TTFT (3 hits, `0` chunks) | `3,113.87 ms` | **`0.36 ms`** | **`+99.99%` (`8,650×`)** | **`12/12`** | PASS (Graph ON/OFF) | `0 B` |
| **RTX PRO 5000 72GB** | 4-Item E2E (`X → Y → Y → X`) | `13,331.43 ms` | **`3,988.31 ms`** | **`+70.08%` (`3.34×`)** | **`12/12`** | PASS (Graph ON/OFF) | `0 B` |
| **RTX PRO 5000 72GB** | Cold 1st Request | `3,250.31 ms` | `3,252.85 ms` | `-0.08%` | — | PASS | `0 B` |
| **RTX PRO 4500 32GB** | Resend TTFT (3 hits, `0` chunks) | `4,319.16 ms` | **`0.37 ms`** | **`+99.99%` (`11,673×`)** | **`12/12`** | PASS (Graph ON/OFF) | `0 B` |
| **RTX PRO 4500 32GB** | 4-Item E2E (`X → Y → Y → X`) | `18,477.75 ms` | **`5,521.89 ms`** | **`+70.12%` (`3.35×`)** | **`12/12`** | PASS (Graph ON/OFF) | `0 B` |
| **RTX PRO 4500 32GB** | Cold 1st Request | `4,515.80 ms` | `4,517.37 ms` | `-0.03%` | — | PASS | `0 B` |

## Compute Sanitizer (RTX PRO 5000 72GB Blackwell)
- Full-model `#1508` + `#1509` (`DORY2_1508_1509_MODE=sanitizer`, `P = 16,385` `X → Y → X` + `enum_records` / `city_weather` Graph ON/OFF):
  - `memcheck --padding 65536`: **`0 errors`**
- Exact-size `#1508` fused Stage-1/Stage-2 probe (`dory2_1508_sparse_batch_sanitizer_probe`, `B = {2, 4, 7}` + empty-mask fallback + `0-ULP` vs dense):
  - `memcheck --padding 65536`: **`0 errors`** (`0.99s`)
  - `racecheck`: **`0 hazards (0 errors, 0 warnings)`** (`4.22s`)
  - `initcheck`: **`0 errors`** (`1.16s`)
  - `synccheck`: **`0 errors`** (`1.02s`)
