# Issue #987 — `Frame::AnyJsonObj` Relative Brace-Depth 3-Mode Fast Mask (`0-ULP`)

- **Date**: 2026-12-16
- **Hardware / Model**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`40/40 VRAM`, `FP16 KV`, `max_ctx = 4096`, `C = 1`, `temp = 0`, `forbid_thinking = true`, `Qwen4-35B-A3B Official NVFP4 PresetB-Q6Q8`, 5-layer `DFlash 2 cap = 7`, `#957` + `#958` + `#968` + `#969` + `#986` + `#988` enabled)
- **Implementation**: `crates/leansonic-core/src/grammar.rs` (`GrammarState::any_json_obj_mode`, `classify_any_json_obj_token_987`, `SharedGrammarVocab::any_json_obj_always_masks` / `any_json_obj_recheck_tids`, `CompiledGrammar::can_accept_any_json_obj_bytes` / `allow_bitset_for_state` / `unique_allowed_token_in_state`)
- **Formal Proofs**: `LeanSonic.Proofs.GrammarBitset.classify_any_json_obj_sound_987`, `any_json_obj_fast_mask_equiv_987`, `any_json_obj_parent_reach_depth_cond_987` (`spec/LeanSonic/Proofs/GrammarBitset.lean`, `0 sorry`)

---

## 1. Real Qwen4 248,320-Token Vocabulary Pre-Classification (`Arc`-Shared, 3 Modes)

Instead of scanning all `246,641+` non-empty vocabulary IDs on every `Frame::AnyJsonObj { depth >= 1, in_str, escaped }` LRU cache miss (across `response_format = json_object` and non-strict `additionalProperties: true` extra keys), `SharedGrammarVocab` classifies each non-empty token ONCE from relative brace depth `0` for all 3 start modes (`out_of_str`, `in_str`, `in_str_escaped`):

| Metric | Value |
|---|---:|
| Total vocabulary size (`Q4_VOCAB`) | 248,320 |
| `SharedGrammarVocab::from_vocab_bytes` one-time server startup build | **10.43 ms** |
| Recheck exception IDs (relative depth drops to `-1` strictly before final byte): `out_of_str` | **151** (0.061%) |
| Recheck exception IDs: `in_str` (unescaped) | **6** (0.002%) |
| Recheck exception IDs: `in_str_escaped` | **1** (0.0004%) |
| Total `Arc`-shared host index (`3 × 31,040 B` masks + `158 × 4 B` recheck IDs, `0 B` per-request, `0 B` VRAM) | **93,752 B (91.55 KiB)** (`<< 256 KiB` budget) |

---

## 2. Real 248,320-Token CPU Cache-Miss Latency & `0-ULP` Parity

All 9 states across depths `1/2/4/8`, all 3 modes (`out`/`str`/`esc`), and both top-level `json_object` and array-nested `[{...}]` verified 100% bit-identical (`as_u32_slice()`, `count_allowed()`, `unique_allowed_token_in_state()`) against brute-force `advance_bytes` across all `248,320` token IDs:

| State (`Frame::AnyJsonObj`) | Allowed IDs | Arm A (Legacy) | Arm B (`#987` 3-Mode Fast Mask) | Reduction / Speedup | `248,320`-ID Parity |
|---|---:|---:|---:|---:|---|
| `root_d1_out` (`depth=1`, out-of-string) | 247,893 | 33,936.8 µs | **4.72 µs** | **-99.986% (`7,192×`)** | `0-ULP` exact |
| `root_d1_str` (`depth=1`, in-string) | 246,498 | 33,773.8 µs | **0.65 µs** | **-99.998% (`51,800×`)** | `0-ULP` exact |
| `root_d1_esc` (`depth=1`, escaped) | 247,729 | 33,824.6 µs | **0.54 µs** | **-99.998% (`62,522×`)** | `0-ULP` exact |
| `root_d2_out` (`depth=2`, out-of-string) | 248,020 | 33,911.5 µs | **1.42 µs** | **-99.996% (`23,831×`)** | `0-ULP` exact |
| `root_d2_str` (`depth=2`, in-string) | 246,504 | 33,839.4 µs | **0.52 µs** | **-99.998% (`64,951×`)** | `0-ULP` exact |
| `root_d4_out` (`depth=4`, out-of-string) | 248,044 | 34,009.5 µs | **1.01 µs** | **-99.997% (`33,639×`)** | `0-ULP` exact |
| `root_d8_out` (`depth=8`, out-of-string) | 248,044 | 34,067.6 µs | **1.00 µs** | **-99.997% (`34,000×`)** | `0-ULP` exact |
| `arr_d1_out` (`[{...}]`, `depth=1`, `}]` valid!) | 247,901 | 41,408.1 µs | **9.17 µs** | **-99.978% (`4,517×`)** | `0-ULP` exact |
| `arr_d2_out` (`[{"x":{...}}]`, `depth=2`) | 248,021 | 41,462.9 µs | **2.44 µs** | **-99.994% (`17,028×`)** | `0-ULP` exact |

---

## 3. End-to-End GPU Interleaved ABBA (`RTX PRO 5000 72 GB`, `DFlash 2 cap = 7`, `#957`+`#958`+`#968`+`#969`+`#986`+`#988` ON)

Every request compiles a fresh `CompiledGrammar::with_shared_vocab` (`0 B` VRAM delta, `22.18 GiB` unchanged, `0` extra Graph captures):

| Workload | Pairs (`N`) | Arm A (tok/s) | Arm B (tok/s) | Median Δ | Paired Mean Δ (`95% CI`) | Wins | First-128 tok/s (A → B) | `p95 ITL` A → B (ms) | `TTFT` A → B (ms) | Cache Misses |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Primary: `json_object` Depth-8 Invoice (`512` tok)** | 10 | 321.36 | **413.79** | **+28.76%** | **`+28.76%` `[+28.54%, +28.99%]`** | **10/10** | **273.0 → 441.5 (`+61.72%`)** | **8.86 → 5.17 (`-41.6%`)** | 26.09 → 26.09 | 13 |
| Control: Flat Depth-1 `json_object` | 6 | 479.12 | **566.58** | **+18.25%** | **`+20.32%` `[+14.98%, +25.66%]`** | **6/6** | **468.6 → 593.2 (`+26.57%`)** | 3.40 → 3.36 | 23.57 → 23.57 | 4 |
| Control: Non-Strict `additionalProperties: true` | 6 | 287.51 | **456.88** | **+58.91%** | **`+59.71%` `[+58.24%, +61.19%]`** | **6/6** | **286.5 → 480.1 (`+67.57%`)** | **9.79 → 5.07 (`-48.2%`)** | 23.91 → 23.91 | 13 |
| Control: Strict 3-City JSON | 6 | 458.96 | 457.39 | -0.34% | `+0.24%` `[-1.05%, +1.52%]` | 3/6 | 459.0 → 457.4 (`-0.34%`) | 5.00 → 5.02 | 23.06 → 23.08 | 45 |
| Control: Unconstrained | 6 | 281.07 | 281.51 | +0.15% | `+0.70%` `[-0.87%, +2.27%]` | 5/6 | 281.1 → 281.5 (`+0.15%`) | 6.30 → 6.24 | 23.05 → 23.06 | 0 |

### Gate 3 `0-ULP` & Acceptance Gate Summary
- **4-Way Token & `read_logits()` Parity**:
  - Depth-8 EOS-complete (`len = 38`, EOS `248046`): `spec=0 Arm A == spec=0 Arm B == spec=7 Arm A == spec=7 Arm B` on all `38/38` tokens, plus `248,320/248,320` exact `read_logits()` parity for `0A == 0B` and `7A == 7B`.
  - Primary 512-token depth-8 invoice (`len = 512`): `spec=0 Arm A == spec=0 Arm B == spec=7 Arm A == spec=7 Arm B` on all `512/512` tokens, plus `248,320/248,320` exact `read_logits()` parity for `0A == 0B` and `7A == 7B`.
- **All Issue `#987` Adoption Criteria Satisfied**:
  - Out-of-string miss latency `-99.978%..-99.997%` (`>= 90%`)
  - Primary depth-8 `json_object` median tok/s **`+28.76%`** (`>= 2%`, first-128 tok **`+61.72%`**), 95% CI lower bound `+28.54% > 0`, `10/10` wins (plus `+58.91%` on non-strict `additionalProperties: true` and `+18.25%` on flat depth-1 `json_object`)
  - Strict & unconstrained controls within `±0.34%` (`<= 1%`), `p95 ITL` `-41.6%` / `-48.2%` on `AnyJsonObj` workloads & flat on controls, `TTFT` flat (`0.00%`)
  - Extra GPU VRAM `0 B`, extra Graph captures `0`, extra `Arc`-shared host index `91.55 KiB <= 256 KiB`.
