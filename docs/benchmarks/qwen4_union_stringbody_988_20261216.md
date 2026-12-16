# Issue #988 — `anyOf` / `Union` All-`StringBody { escaped: false }` Shared Suffix Mask (`0-ULP`)

- **Date**: 2026-12-16
- **Hardware / Model**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`40/40 VRAM`, `FP16 KV`, `max_ctx = 4096`, `C = 1`, `temp = 0`, `forbid_thinking = true`, `Qwen4-35B-A3B Official NVFP4 PresetB-Q6Q8`, 5-layer `DFlash 2 cap = 7`, `#957` + `#958` + `#968` + `#969` + `#986` enabled)
- **Implementation**: `crates/leansonic-core/src/grammar.rs` (`GrammarState::is_union_all_unescaped_string_body`, `CompiledGrammar::build_unescaped_string_body_mask_c`, `allow_bitset_for_state` / `unique_allowed_token_in_state`)
- **Formal Proofs**: `LeanSonic.Proofs.GrammarBitset.union_parent_allowed_sound_988`, `union_string_body_grouped_accept_equiv_988`, `union_allowed_string_body_equiv_988` (`spec/LeanSonic/Proofs/GrammarBitset.lean`, `0 sorry`)

---

## 1. Real Qwen4 248,320-Token CPU Cache-Miss Latency & `0-ULP` Parity

When a top-level non-empty `Frame::Union(branches)` has EVERY normalized branch sitting in `Frame::StringBody { escaped: false }`, Arm C reuses `#968`'s `Arc`-shared `string_body_always_mask` + `string_body_close_groups` (`0 B` extra host RAM, `0 B` VRAM), closes `"` ONCE on the whole Union to obtain the normalized `parent` (handling collapse to single branch as well as remaining multi-branch unions), and evaluates each distinct post-quote suffix ONCE filtered by `parent.allowed_bytes()`.

All states verified 100% bit-identical (`as_u32_slice()`, `count_allowed()`, `unique_allowed_token_in_state()`) against brute-force `advance_bytes` across all `248,320` token IDs (median of cold-cache builds; Arm A = legacy generic scan, Arm B = per-branch `#968` mask OR, Arm C = `#988` shared single evaluation):

| State | Allowed IDs | Arm A (Legacy) | Arm B (Per-Branch OR) | Arm C (`#988` Shared) | C vs A | C vs B | `248,320`-ID Parity |
|---|---:|---:|---:|---:|---:|---:|---|
| `2branch_shipping` (`anyOf` 2 branches) | 245,595 | 631,230.2 µs | 2.53 µs | **1.54 µs** | **-99.9998% (`409,093×`)** | **`1.64×`** | `0-ULP` exact |
| `4branch_shipping` (`anyOf` 4 branches) | 245,595 | 1,236,534.6 µs | 4.67 µs | **2.31 µs** | **-99.9998% (`536,458×`)** | **`2.03×`** | `0-ULP` exact |
| `8branch_shipping` (`anyOf` 8 branches) | 245,595 | 2,670,008.1 µs | 8.90 µs | **3.90 µs** | **-99.9999% (`685,145×`)** | **`2.28×`** | `0-ULP` exact |
| `2branch_collapse_parent` (collapses to 1 branch) | 245,553 | 418,636.2 µs | 2.31 µs | **1.05 µs** | **-99.9997% (`397,943×`)** | **`2.20×`** | `0-ULP` exact |
| Control: `string \| null` (mixed union fallback) | 276 | 166.2 µs | 164.73 µs | 165.14 µs | -0.66% (`1.01×`) | `1.00×` | `0-ULP` exact |

- **Extra shared host memory**: **`0 B`** (reuses `#968`'s `46,384 B` `Arc<SharedGrammarVocab>` index; `0` per-branch mask allocations).
- **Extra GPU VRAM / Graph captures**: **`0 B`**, **`0`** (`22.18 GiB` unchanged).

---

## 2. End-to-End GPU Interleaved ABBA (`RTX PRO 5000 72 GB`, `DFlash 2 cap = 7`, `#957`+`#958`+`#968`+`#969`+`#986` ON)

Every request compiles a fresh `CompiledGrammar::with_shared_vocab`. On the shipping-record workloads (`anyOf` domestic vs international sharing a long leading `"address"` string before diverging on `"postal_code"`/`"prefecture"` vs `"country"`/`"customs_code"`), **`57` committed token boundaries** landed inside `"address"` while active branches remained in `Union([StringBody, ...])`:

| Workload | Pairs (`N`) | Arm A (tok/s) | Arm B (tok/s) | Arm C (tok/s) | C vs A Median Δ | C vs A Paired Mean Δ (`95% CI`) | Wins | `p95 ITL` A → C (ms) | `TTFT` A → C (ms) | `Union`-`StringBody` Visits (`uniq`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Primary: 2-Branch Shipping `anyOf`** | 10 | 66.67 | 156.41 | **156.47** | **+134.71%** | **`+134.61%` `[+133.56%, +135.67%]`** | **10/10** | **121.39 → 33.46** (`-72.4%`) | 25.61 → 25.64 | 57 (1) |
| **Primary: 4-Branch Shipping `anyOf`** | 10 | 38.00 | 108.39 | **108.34** | **+185.13%** | **`+185.31%` `[+184.34%, +186.29%]`** | **10/10** | **239.79 → 64.77** (`-73.0%`) | 25.71 → 25.70 | 57 (1) |
| **Primary: 8-Branch Shipping `anyOf`** | 10 | 19.24 | 65.48 | **65.49** | **+240.41%** | **`+240.30%` `[+238.46%, +242.14%]`** | **10/10** | **492.86 → 131.66** (`-73.3%`) | 25.81 → 25.81 | 57 (1) |
| Control: `string \| null` | 6 | 264.75 | 264.80 | 264.76 | +0.00% | `+1.68%` `[-2.65%, +6.00%]` | 4/6 | 6.99 → 6.99 | 23.85 → 23.88 | 0 (0) |
| Control: Different Key Order `anyOf` | 6 | 314.02 | 313.61 | 313.00 | -0.32% | `+0.58%` `[-4.37%, +5.54%]` | 3/6 | 6.24 → 6.24 | 24.06 → 24.07 | 0 (0) |
| Control: Strict 3-City JSON | 6 | 455.91 | 455.95 | 457.11 | +0.26% | `+2.80%` `[-3.98%, +9.58%]` | 5/6 | 5.05 → 5.06 | 23.02 → 23.02 | 0 (0) |
| Control: Unconstrained | 6 | 250.36 | 250.33 | 250.37 | +0.00% | `+0.71%` `[-1.07%, +2.50%]` | 4/6 | 6.46 → 6.46 | 23.63 → 23.62 | 0 (0) |

### Gate 3 `0-ULP` & Acceptance Gate Summary
- **6-Way EOS-Complete `0-ULP` Parity (`len = 88`, EOS `248046`)**: `spec=0 Arm A == spec=0 Arm B == spec=0 Arm C == spec=7 Arm A == spec=7 Arm B == spec=7 Arm C` across all `88/88` generated tokens AND all `248,320/248,320` final `read_logits()` floats (`0-ULP` exact).
- **All Issue `#988` Adoption Criteria Satisfied**:
  - Target miss latency `-99.9997%..-99.9999%` (`>= 90%`) AND Arm C strictly faster than Arm B on every union (`1.64×–2.28×`) with `0 B` extra memory.
  - Primary 2-branch median tok/s **`+134.71%`** (`>= 2%`), 95% CI lower bound `+133.56% > 0`, `10/10` wins (4-branch `+185.13%`, 8-branch `+240.41%`).
  - All 4 controls within `±0.32%` (`<= 1%`), `p95 ITL` `-72.4%..-73.3%` on primaries & flat on controls, `TTFT` flat (`<= 0.12%`).
  - Extra GPU VRAM `0 B`, extra Graph captures `0`, extra host memory `0 B`.
