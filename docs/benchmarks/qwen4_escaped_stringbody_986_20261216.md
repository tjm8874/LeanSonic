# Issue #986 — JSON Escaped `StringBody { escaped: true }` 1-Byte-Stripped Suffix Mask (`0-ULP`)

- **Date**: 2026-12-16
- **Hardware / Model**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`40/40 VRAM`, `FP16 KV`, `max_ctx = 4096`, `C = 1`, `temp = 0`, `forbid_thinking = true`, `Qwen4-35B-A3B Official NVFP4 PresetB-Q6Q8`, 5-layer `DFlash 2 cap = 7`, `#957` + `#958` + `#968` + `#969` enabled)
- **Implementation**: `crates/leansonic-core/src/grammar.rs` (`GrammarState::is_escaped_string_body`, `SharedGrammarVocab::string_body_escaped_always_mask`, `string_body_escaped_close_groups`, `CompiledGrammar::allow_bitset_for_state` / `unique_allowed_token_in_state`)
- **Formal Proofs**: `LeanSonic.Proofs.GrammarBitset.string_body_escaped_grouped_accept_equiv_986` & `string_body_escaped_suffix_state_equiv_986` (`spec/LeanSonic/Proofs/GrammarBitset.lean`, `0 sorry`)

---

## 1. Real Qwen4 248,320-Token Vocabulary Classification (`escaped = true`)

In Qwen4's BPE merge table, `'Ġ \\'` (space + backslash) outranks `'\\ n'`, `'\\ "'`, and `'\\ \\'`, so natural strict-JSON strings containing spaces before escaped quotes/newlines/backslashes naturally land on `Frame::StringBody { escaped: true }` at token boundaries (and speculative DFlash 2 windows probe `escaped = true` states across multiple required fields).

| Metric | Value |
|---|---:|
| Total vocabulary size (`Q4_VOCAB`) | 248,320 |
| Non-empty tokens starting with one of the 8 valid JSON escape bytes (`"`, `\`, `/`, `b`, `f`, `n`, `r`, `t`) | 5,796 |
| — Pre-classified unconditionally valid (`string_body_escaped_always_mask`: `5,736` stay + `23` empty-close) | **5,759** |
| — Invalid pre-close after 1-byte strip (skipped permanently) | 1 |
| — Non-empty post-quote close tokens (`close_nonempty`, offset `pos + 1`) | 36 |
| Distinct non-empty post-quote suffix groups (`string_body_escaped_close_groups`) | **24** |
| Additional `Arc`-shared host index (`0 B` per-request, `0 B` VRAM) | **31,952 B (31.20 KiB)** (`<< 128 KiB` budget) |

---

## 2. Real 248,320-Token CPU Cache-Miss Latency & `0-ULP` Parity

All 4 `escaped = true` states verified 100% bit-identical (`as_u32_slice()`, `count_allowed()`, `unique_allowed_token_in_state()`) against brute-force `advance_bytes` across all `248,320` token IDs (median of 25 cold-cache builds):

| State (`escaped = true`) | Arm A (Legacy) | Arm B (`#986` 1-Byte Strip + Suffix Groups) | Reduction / Speedup | Allowed IDs | `248,320`-ID Parity |
|---|---:|---:|---:|---:|---|
| `mid_obj_escaped` (parent expects `, `) | 3,645.9 µs | **1.00 µs** | **-99.97% (`3,639×`)** | 5,762 | `0-ULP` exact |
| `last_field_escaped` (parent expects `}`) | 3,642.0 µs | **0.90 µs** | **-99.98% (`4,038×`)** | 5,759 | `0-ULP` exact |
| `array_item_escaped` (parent expects `, ` / `]`) | 2,377.0 µs | **15.73 µs** | **-99.34% (`151×`)** | 5,763 | `0-ULP` exact |
| `after_arr_last_escaped` (parent expects `}`) | 2,237.9 µs | **0.66 µs** | **-99.97% (`3,381×`)** | 5,759 | `0-ULP` exact |

---

## 3. End-to-End GPU Interleaved ABBA (`RTX PRO 5000 72 GB`, `DFlash 2 cap = 7`, `#957`+`#958`+`#968`+`#969` ON)

Every request compiles a fresh `CompiledGrammar` sharing `Arc<SharedGrammarVocab>` (`0 B` VRAM delta, `22.18 GiB` unchanged, `0` extra Graph captures):

| Workload | Pairs (`N`) | Arm A (tok/s) | Arm B (tok/s) | Median Δ | Paired Mean Δ (`95% CI`) | Wins | `p95 ITL` (ms) | `TTFT` (ms) | Committed `escaped=true` Visits (`uniq`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Primary (Natural Windows Paths + Code JSON)** | 10 | 351.21 | **365.91** | **+4.18%** | **`+4.21%` `[+3.76%, +4.66%]`** | **10/10** | **8.06 → 7.25** (`-10.0%`) | 29.43 → 29.43 | 2 (1) + draft probes |
| **Primary (Trailing-`\` Replay)** | 10 | 371.22 | **378.08** | **+1.85%** | **`+2.20%` `[+1.67%, +2.74%]`** | **10/10** | 7.72 → 7.68 | **43.83 → 29.78** (`-32.1%`) | 7 (4) |
| Control: 3-City JSON | 6 | 553.12 | 553.39 | +0.05% | `-0.11%` `[-0.55%, +0.33%]` | 2/6 | 16.29 → 16.43 | 24.42 → 24.41 | 0 (0) |
| Control: Normal String JSON | 6 | 370.38 | 370.37 | -0.00% | `-0.01%` `[-0.02%, +0.01%]` | 2/6 | 6.75 → 6.75 | 23.87 → 23.87 | 0 (0) |
| Control: Unconstrained | 6 | 399.87 | 399.80 | -0.02% | `-0.01%` `[-0.03%, +0.00%]` | 2/6 | 7.21 → 7.21 | 23.85 → 23.85 | 0 (0) |

### Gate 3 `0-ULP` & Acceptance Gate Summary
- **Tokens & Logits (EOS-complete, `len = 384`, EOS `248046`)**: `spec=0 Arm A == spec=0 Arm B == spec=7 Arm A == spec=7 Arm B` across all `384/384` generated tokens AND all `248,320/248,320` final `read_logits()` elements (`0-ULP` exact).
- **All Issue `#986` Adoption Criteria Satisfied**:
  - `escaped = true` miss latency `-99.34%..-99.98%` (`>= 90%`)
  - Primary natural workload median tok/s `+4.18%` (`>= 2%`), 95% CI lower bound `+3.76% > 0`, `10/10` wins
  - Controls & `p95 ITL` / `TTFT` all within `<= 1%` (primary `p95 ITL -10.0%`, replay `TTFT -32.1%`)
  - Extra GPU VRAM `0 B`, extra Graph captures `0`, extra `Arc`-shared host index `31.20 KiB <= 128 KiB`.
