# Issue #1002 — `anyOf` / `Union` Shared 1-Byte `Literal` Second-Byte Index Fast Mask (`0-ULP`)

- **Date**: 2026-12-16
- **Hardware / Model**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`40/40 VRAM`, `FP16 KV`, `max_ctx = 4096`, `C = 1`, `temp = 0`, `forbid_thinking = true`, `Qwen4-35B-A3B Official NVFP4 PresetB-Q6Q8`, 5-layer `DFlash 2 cap = 7`, `#957` + `#958` + `#968` + `#969` + `#986` + `#987` + `#988` enabled)
- **Implementation**: `crates/leansonic-core/src/grammar.rs` (`GrammarState::union_shared_one_byte_literal`, `CompiledGrammar::visit_union_one_byte_literal_allowed`, `CompiledGrammar::can_accept_post_union_bytes`, wired into both `allow_bitset_for_state` and `unique_allowed_token_in_state`)
- **Formal Proofs**: `LeanSonic.Proofs.GrammarBitset.union_one_byte_literal_next_sound_1002`, `union_one_byte_literal_indexed_equiv_1002`, `union_one_byte_literal_unique_equiv_1002` (`spec/LeanSonic/Proofs/GrammarBitset.lean`, `0 sorry`)

---

## 1. Real Qwen4 248,320-Token CPU Cold-Cache Miss Latency & `0-ULP` Parity

When a normalized, non-accepting top-level `Frame::Union(branches)` has EVERY branch sitting on `Frame::Literal { bytes, pos }` with **exactly 1 remaining byte** equal to the same `b0` (such as `' '` after `"{\"address\":"`) and `#957`'s `second_byte_index[b0]` exists:
- **Arm A (Legacy)**: generic first-byte scan over all ~50K+ `' '`-prefixed BPE tokens cloning `Union` per token.
- **Arm B (Per-Branch `#957` OR)**: runs `#957` independently per branch and bitwise-ORs into the mask.
- **Arm C (`#1002` Default Shared)**: calls `post = state.advance_byte(b0)` ONCE, emits `sb.len1_tids` unconditionally (preserving duplicate byte IDs), computes per-branch `allowed_bytes()` once to filter each distinct `b1` to only the surviving branches allowing `b1`, and checks whole-tail consistent single-branch acceptance (`can_accept_post_union_bytes`, zero cross-branch switching, handles collapse to single branch). Both `allow_bitset_for_state` and `unique_allowed_token_in_state` (`hUnique`, early exit on 2nd distinct ID) share the exact same enumerator.

All states verified 100% bit-identical (`as_u32_slice()`, `count_allowed()`, `unique_allowed_token_in_state()`) against brute-force `advance_bytes` across all `248,320` token IDs:

| State | `b0` | Allowed IDs | Arm A (Legacy) | Arm B (Per-Branch OR) | **Arm C (`#1002` Shared)** | C vs A | B / C | `hUnique` A → C | `248,320`-ID Parity |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `2branch_shipping_space` | `' '` (`32`) | 121 | 101,870.8 µs | 49.3 µs | **29.2 µs** | **-99.971% (`3,489×`)** | **`1.69×`** | 32.3 → 0.5 µs | `0-ULP` exact |
| `4branch_shipping_space` | `' '` (`32`) | 121 | 208,583.6 µs | 99.0 µs | **38.3 µs** | **-99.982% (`5,446×`)** | **`2.58×`** | 65.5 → 0.9 µs | `0-ULP` exact |
| `8branch_shipping_space` | `' '` (`32`) | 121 | 441,759.5 µs | 197.8 µs | **56.4 µs** | **-99.987% (`7,833×`)** | **`3.51×`** | 137.7 → 1.9 µs | `0-ULP` exact |
| `2branch_collapse_space` | `' '` (`32`) | 114 | 132,706.2 µs | 104.5 µs | **22.8 µs** | **-99.983% (`5,820×`)** | **`4.59×`** | 42.2 → 0.9 µs | `0-ULP` exact |
| `4branch_mixed_post_space` (`str\|int\|null\|bool`) | `' '` (`32`) | 135 | 165,913.3 µs | 92.6 µs | **94.6 µs** | **-99.943% (`1,754×`)** | `0.98×` | 6.3 → 0.9 µs | `0-ULP` exact |
| Control: `string \| null` (fallback) | `None` | 276 | 177.6 µs | 174.8 µs | 177.3 µs | -0.158% | `0.99×` | 0.5 → 0.5 µs | `0-ULP` exact |

---

## 2. Natural Token-Trace Diagnostics & End-to-End GPU Interleaved ABBA

On `#988`'s shipping-record `anyOf` workload (`66` tokens to EOS `248046`), natural generation hits `union_shared_one_byte_literal() == Some(32)` at committed token `tok[4]` (`" \"` immediately after `"{\"address\":"`) on both `spec = 0` and `spec = 7` (`1` unique boundary hit, `18` total grammar cache misses). Eliminating that single `441.8 ms` stall (on 8-branch) delivers **`+72.85%`** E2E throughput (`10/10` wins) and cuts `max ITL` by **`-80.5%`** (`p95 ITL` reflects the remaining `3` multi-byte `Union(Literal)` key tokens `tok[1..3]`):

| Workload (`RTX PRO 5000 72 GB`) | Pairs (`N`) | Arm A (tok/s) | Arm B (tok/s) | **Arm C (tok/s)** | C vs A Median Δ | C vs A Paired `95% CI` | Wins | `max ITL` A → C (ms) | `p95 ITL` A → C (ms) | `TTFT` A → C (ms) |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| **Primary: 2-Branch Shipping `anyOf`** | 10 | 191.21 | 273.21 | **273.70** | **+43.14%** | `[+42.43%, +43.84%]` | **10/10** | **106.43 → 20.32** (`-80.9%`) | 20.38 → 20.32 | 25.27 → 25.27 |
| **Primary: 4-Branch Shipping `anyOf`** | 10 | 115.89 | 185.78 | **185.83** | **+60.34%** | `[+59.60%, +61.23%]` | **10/10** | **214.10 → 40.80** (`-80.9%`) | 40.99 → 40.80 | 25.31 → 25.31 |
| **Primary: 8-Branch Shipping `anyOf`** | 10 | 63.17 | 109.17 | **109.19** | **+72.85%** | `[+71.38%, +74.54%]` | **10/10** | **441.81 → 86.27** (`-80.5%`) | 85.97 → 86.27 | 25.43 → 25.43 |
| Control: Different Key Order `anyOf` | 6 | 582.88 | 583.16 | 583.51 | +0.11% | `[-0.13%, +0.65%]` | 4/6 | 8.01 → 7.89 | 4.97 → 4.96 | 25.27 → 25.27 |
| Control: `string \| null` | 6 | 174.74 | 174.72 | 174.72 | -0.01% | `[-0.30%, +0.22%]` | 3/6 | 2.86 → 2.86 | 2.86 → 2.86 | 22.37 → 22.37 |
| Control: Strict 3-City JSON | 6 | 264.62 | 264.63 | 264.62 | -0.00% | `[-0.06%, +0.02%]` | 2/6 | 9.14 → 9.14 | 6.12 → 6.12 | 22.87 → 22.87 |
| Control: Unconstrained | 6 | 417.10 | 417.05 | 417.05 | -0.01% | `[-0.03%, +0.01%]` | 2/6 | 9.23 → 9.22 | 5.09 → 5.09 | 25.16 → 25.17 |

---

## 3. Gate 3 `0-ULP` & Resource Summary
- **6-Way EOS-Complete `0-ULP` Parity (`len = 66`, EOS `248046`)**: `spec = 0 Arm A == spec = 0 Arm B == spec = 0 Arm C == spec = 7 Arm A == spec = 7 Arm B == spec = 7 Arm C` across all `66/66` generated tokens AND all `248,320/248,320` final `read_logits()` floats (`0-ULP` exact).
- **Memory & Graph Budget**: Extra GPU VRAM **`0 B`** (`22.18 GiB` unchanged), extra persistent host RAM **`0 B`** (reuses `#957`'s `Arc<SharedGrammarVocab>::second_byte_index`), `0` per-branch mask allocations, `0` extra CUDA Graph captures.
