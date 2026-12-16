# Issue #968 — JSON `StringBody` Pre-Classification & Post-Quote Suffix Grouping (`0-ULP`)

- **Date**: 2026-12-16
- **Hardware / Model**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`40/40 VRAM`, `FP16 KV`, `max_ctx = 4096`, `C = 1`, `temp = 0`, `forbid_thinking = true`, `Qwen4-35B-A3B Official NVFP4 PresetB-Q6Q8`, 5-layer `DFlash 2 cap = 7`, `#957` + `#958` enabled)
- **Implementation**: `crates/leansonic-core/src/grammar.rs` (`classify_string_body_token_968`, `StringBodyCloseGroup`, `SharedGrammarVocab`, `CompiledGrammar::allow_bitset_for_state`)
- **Formal Proofs**: `LeanSonic.Proofs.GrammarBitset.string_body_grouped_accept_equiv_968` & `string_body_post_quote_suffix_state_equiv_968` (`spec/LeanSonic/Proofs/GrammarBitset.lean`, `0 sorry`)

---

## 1. Real Qwen4 248,320-Token Vocabulary Classification

| Metric | Value |
|---|---:|
| Total vocabulary size (`Q4_VOCAB`) | 248,320 |
| Plain safe tokens (`string_body_safe_mask`, untouched) | 245,270 |
| Special tokens (`string_body_special_tids`, `#942` Arm A) | 1,371 |
| — Pre-quote invalid (`InvalidPreClose`, skipped permanently) | 358 |
| — Valid staying inside string (`StayInString`, 51 unescaped + 69 trailing `\`) | 120 |
| — Valid empty post-quote close (`CloseAt(len)`, unconditionally valid) | 161 |
| — Valid non-empty post-quote close (`close_nonempty`) | 732 |
| Distinct non-empty post-quote suffix groups (`StringBodyCloseGroup`) | **388** (bucketed across 74 first bytes) |
| Shared host index footprint (`Arc`-shared, `0 B` per-request, `0 B` VRAM) | **46,384 B (45.3 KiB)** (`<< 1 MiB` budget) |

---

## 2. Real 248,320-Token CPU `StringBody` Cache-Miss Latency & `0-ULP` Parity

All 4 states verified 100% bit-identical (`as_u32_slice()`, `count_allowed()`, `unique_allowed_token_in_state()`) against full brute-force `advance_bytes` across all `248,320` token IDs (median of 25 cold-cache builds):

| State | Arm A (Legacy) | Arm B (`StayInString` pre-class) | Arm C (`B` + Post-Quote Suffix Grouping + `parent.allowed_bytes()`) | Arm C Speedup | `248,320`-ID Parity |
|---|---:|---:|---:|---:|---|
| `mid_obj_country` (parent expects `, `) | 2,084.5 µs | 1,521.8 µs (`+27.0%`) | **1.7 µs** | **-99.92% (`1,226×`)** | `0-ULP` exact |
| `last_field_tz` (parent expects `}`) | 1,882.5 µs | 1,321.0 µs (`+29.8%`) | **5.4 µs** | **-99.71% (`349×`)** | `0-ULP` exact |
| `array_tag` (parent expects `, ` / `]`) | 1,030.7 µs | 747.5 µs (`+27.5%`) | **108.0 µs** | **-89.52% (`9.5×`)** | `0-ULP` exact |
| `escaped_body` (`escaped=true`, control) | 21,156.5 µs | 21,149.5 µs (`+0.0%`) | 21,147.9 µs (`+0.0%`) | `0.0%` (unchanged) | `0-ULP` exact |

---

## 3. End-to-End GPU Interleaved ABBA (`RTX PRO 5000 72 GB`, `DFlash 2 cap = 7`, `#957` + `#958` ON)

| Workload | Pairs (`N`) | Arm A (tok/s) | Candidate (tok/s) | Median Δ | Paired Mean Δ (`95% CI`) | Wins | `p95 ITL` (ms) | `TTFT` (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **3-City × 6-Field (`A vs B`)** | 10 | 379.87 | 389.08 (Arm B) | **+2.42%** | `+2.36%` `[+2.14%, +2.57%]` | **10/10** | 5.74 → 5.78 | 24.40 → 24.40 |
| **3-City × 6-Field (`A vs C`)** | 10 | 373.36 | **415.35 (Arm C)** | **+11.25%** | **`+11.14%` `[+10.83%, +11.45%]`** | **10/10** | 6.05 → 6.30 | 24.41 → 24.40 |
| Control: Escape/Quote (`A vs C`) | 6 | 303.69 | **306.58 (Arm C)** | **+0.95%** | `+0.97%` `[+0.90%, +1.05%]` | **6/6** | 5.06 → 5.06 | 23.46 → 23.44 |
| Control: Nested Array (`A vs C`) | 6 | 412.15 | **417.09 (Arm C)** | **+1.20%** | `+1.27%` `[+1.09%, +1.44%]` | **6/6** | 5.07 → 5.07 | 23.13 → 23.12 |
| Control: Unconstrained (`A vs C`) | 6 | 273.87 | 273.87 (Arm C) | -0.00% | `-0.00%` `[-0.02%, +0.01%]` | 2/6 | 6.17 → 6.17 | 23.43 → 23.43 |

### Gate 3 `0-ULP` Reference Verification
- `spec=0` (pure mask) `Arm A == Arm C`: 188/188 token IDs identical, 248,320/248,320 final `read_logits()` elements bit-identical (`0-ULP`).
- `spec=7` (`DFlash 2`) `Arm A == Arm B == Arm C == spec=0`: 188/188 token IDs identical, 248,320/248,320 final `read_logits()` elements bit-identical (`0-ULP`).
- Peak VRAM delta: `0 B` (`22.18 GiB` unchanged).
