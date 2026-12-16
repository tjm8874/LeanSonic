# Issue #1033 — Mixed `anyOf` (1 Unescaped `StringBody` + `Literal`/`LiteralUnion`) Complement-Filtered CPU Mask (`0-ULP`)

- **Date**: 2026-12-16
- **Hardware / Model**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`40/40 VRAM`, `FP16 KV`, `max_ctx = 4096`, `C = 1`, `temp = 0`, `forbid_thinking = true`, `Qwen4-35B-A3B Official NVFP4 PresetB-Q6Q8`, 5-layer `DFlash 2 cap = 7`, all default optimizations enabled)
- **Implementation**: `crates/leansonic-core/src/grammar.rs` (`GrammarState::union_mixed_unescaped_string_body_and_literals`, `CompiledGrammar::allow_bitset_for_state` complement-filtered re-evaluation `F ∨ (¬F ∧ firstAllowed ∧ R) = F ∨ R`)
- **Formal Proofs**: `LeanSonic.Proofs.GrammarBitset.union_mixed_complement_accept_equiv_1033`, `union_mixed_complement_argmax_equiv_1033`, `union_mixed_premature_close_counterexample_1033` (`spec/LeanSonic/Proofs/GrammarBitset.lean`, `0 sorry`)

---

## 1. Real 248,320-Token Vocab Brute-Force Parity & Cold-Mask Latency (`0-ULP`)

Across all 4 mixed states (`{"mode": "`, `"S`, `"SE`, `"SEA`) and `{2, 4, 8}` branches, every single bit of all `248,320` token IDs (`as_u32_slice()`, `count_allowed()`) matched both legacy Arm A and brute-force `advance_bytes` with `0` mismatches:

| Branches | Mixed State | Allowed IDs | Arm A Legacy (`µs`) | **Arm B `#1033` (`µs`)** | Latency Δ | Speedup | `248,320`-ID Parity |
|---:|---|---:|---:|---:|---:|---:|---|
| `2` | `empty` | `245,553` | `209,817.7` | **`16.3`** | **`-99.99%`** | **`12,895×`** | `0-ULP` exact |
| `2` | `S` | `245,553` | `194,621.7` | **`13.6`** | **`-99.99%`** | **`14,274×`** | `0-ULP` exact |
| `2` | `SE` | `245,553` | `194,180.7` | **`13.5`** | **`-99.99%`** | **`14,399×`** | `0-ULP` exact |
| `2` | `SEA` | `245,554` | `195,092.1` | **`150.6`** | **`-99.92%`** | **`1,296×`** | `0-ULP` exact |
| `4` | `empty` | `245,553` | `361,992.6` | **`14.5`** | **`-100.00%`** | **`24,902×`** | `0-ULP` exact |
| `4` | `S` | `245,553` | `193,871.8` | **`13.3`** | **`-99.99%`** | **`14,626×`** | `0-ULP` exact |
| `4` | `SE` | `245,553` | `194,149.5` | **`15.1`** | **`-99.99%`** | **`12,876×`** | `0-ULP` exact |
| `4` | `SEA` | `245,554` | `194,643.1` | **`138.4`** | **`-99.93%`** | **`1,406×`** | `0-ULP` exact |
| `8` | `empty` | `245,553` | `714,106.2` | **`16.2`** | **`-100.00%`** | **`43,999×`** | `0-ULP` exact |
| `8` | `S` | `245,553` | `195,201.8` | **`13.4`** | **`-99.99%`** | **`14,573×`** | `0-ULP` exact |
| `8` | `SE` | `245,553` | `194,633.4` | **`13.7`** | **`-99.99%`** | **`14,190×`** | `0-ULP` exact |
| `8` | `SEA` | `245,554` | `194,737.3` | **`136.6`** | **`-99.93%`** | **`1,426×`** | `0-ULP` exact |

---

## 2. Natural Generation Interleaved ABBA (`N = 10`, `RTX PRO 5000 72 GB`, `DFlash 2 cap = 7`)

Every run compiles a fresh `CompiledGrammar::with_shared_vocab` after warmup (`C = 1`, `temp = 0`, `forbid_thinking = true`, EOS-complete):

| Natural Workload | Output JSON | Pairs | Arm A (`tok/s`) | **Arm B `#1033` (`tok/s`)** | Median Δ | Paired `95% CI` | Wins | `p95 ITL` A → B (`ms`) | `TTFT` A → B (`ms`) |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|
| **`2`-Branch `SEA + port`** | `{"mode": "SEA", "port": "Yokohama"}` | 10 | `36.97` | **`318.23`** | **`+760.79%`** | `[+752.92%, +765.30%]` | **10/10** | **`52.01 → 4.78`** | `23.82 → 23.82` |
| **`2`-Branch `AIR + port`** | `{"mode": "AIR", "port": "Narita"}` | 10 | `32.93` | **`313.87`** | **`+853.04%`** | `[+849.02%, +854.24%]` | **10/10** | **`52.18 → 4.65`** | `23.79 → 23.79` |
| **`2`-Branch Free-Text Only** | `{"mode": "WALK"}` | 10 | `33.00` | **`206.56`** | **`+526.03%`** | `[+521.58%, +529.00%]` | **10/10** | **`42.59 → 3.14`** | `23.23 → 23.22` |
| **`4`-Branch `SEA + port`** | `{"mode": "SEA", "port": "Yokohama"}` | 10 | `27.57` | **`317.78`** | **`+1,052.71%`** | `[+1,047.01%, +1,054.99%]` | **10/10** | **`71.61 → 4.78`** | `23.83 → 23.83` |
| **`8`-Branch `SEA + port`** | `{"mode": "SEA", "port": "Yokohama"}` | 10 | `17.52` | **`317.41`** | **`+1,712.12%`** | `[+1,674.18%, +1,727.00%]` | **10/10** | **`115.84 → 4.78`** | `23.83 → 23.84` |

---

## 3. Gate 3 `0-ULP`, Sanitizer & Resource Summary
- **4-Way EOS-Complete `0-ULP` Parity**: `spec = 0 Arm A == spec = 0 Arm B == spec = 7 Arm A == spec = 7 Arm B` across all generated token IDs AND all `248,320/248,320` final `read_logits()` floats (`0-ULP` exact) on all 5 workloads.
- **Sanitizer**: `compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77` — `0 errors`.
- **Memory & Graph Budget**: Extra GPU VRAM **`0 B`** (`22.18 GiB` unchanged), extra persistent host RAM **`0 B`**, `0` extra CUDA Graph captures.
- **All Issue `#1033` Adoption Criteria Exceeded**: Cold mask `-99.92%..-100.00%` (`>= 90%`), natural E2E **`+526%..+1,712%`** (`>= +2%`, 95% CI lower bound `>= +521% > 0`, `50/50` wins), `p95 ITL` `-90.8%..-95.9%`, `TTFT` unchanged (`<= 0.01 ms`).
