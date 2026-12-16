# Issue #1018 — `anyOf` / `Union` Shared Multi-Byte `Literal` Prefix (`|P| >= 2`) Direct Comparison & Second-Byte Index (`0-ULP`)

- **Date**: 2026-12-16
- **Hardware / Model**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`40/40 VRAM`, `FP16 KV`, `max_ctx = 4096`, `C = 1`, `temp = 0`, `forbid_thinking = true`, `Qwen4-35B-A3B Official NVFP4 PresetB-Q6Q8`, 5-layer `DFlash 2 cap = 7`, `#957` + `#958` + `#968` + `#969` + `#986` + `#987` + `#988` + `#1002` enabled)
- **Implementation**: `crates/leansonic-core/src/grammar.rs` (`GrammarState::union_shared_multi_byte_literal`, `CompiledGrammar::visit_union_multi_byte_literal_allowed`, wired into both `allow_bitset_for_state` and `unique_allowed_token_in_state`)
- **Formal Proofs**: `LeanSonic.Proofs.GrammarBitset.union_multi_byte_literal_direct_equiv_1018`, `union_multi_byte_literal_indexed_equiv_1018`, `union_multi_byte_literal_unique_equiv_1018` (`spec/LeanSonic/Proofs/GrammarBitset.lean`, `0 sorry`)

---

## 1. Natural Token-Trace Audit & Real 248,320-Token CPU Cold-Cache Miss Latency (`0-ULP`)

When a normalized, non-accepting top-level `Frame::Union(branches)` (not awaiting a control opener) has EVERY branch sitting on `Frame::Literal { bytes, pos }` sharing a common prefix `P` of length `>= 2` — covering both identical remaining literals (`tok[1..3]` inside `"address": `) AND shared multi-byte prefixes before diverging keys (`tok[30]` `" \""` after closing `"address"` and `,`):
- **Arm A (Legacy)**: generic first-byte scan over `first_byte_buckets[P[0]]` cloning the `Union` on every candidate token.
- **Arm B (`#1018` Direct Prefix)**: scans `first_byte_buckets[P[0]]` comparing short (`|t| < |P|`) and exact (`|t| == |P|`) tokens directly against `P` with zero `GrammarState` clones, lazily constructing the post-`P` branch list ONCE only if a crossing token (`|t| > |P| ∧ t.starts_with(P)`) appears, and verifying whole-tail single-branch acceptance (`can_accept_post_union_bytes`, zero cross-branch switching).
- **Arm C (`#1018` Default Direct + Existing Second-Byte Index)**: whenever `#957`'s `Arc`-shared `second_byte_index[P[0]]` exists (`0 B` extra host RAM), unconditionally emits `sb.len1_tids` (`[P[0]]`, preserving duplicate IDs) and evaluates ONLY `sb.slice_for_second_byte(P[1])`; falls back cleanly to Arm B on unindexed buckets (`< 2,048` IDs). Both `allow_bitset_for_state` and `unique_allowed_token_in_state` (`hUnique`, early exit on 2nd distinct ID) share the exact same enumerator.

All 4 natural multi-byte `Union(Literal)` trace states on the 8-branch shipping `anyOf` workload verified 100% bit-identical (`as_u32_slice()`, `count_allowed()`, `unique_allowed_token_in_state()`) against brute-force `advance_bytes` across all `248,320` token IDs:

| Trace Step | Shared Prefix `P` | `|P|` | `2nd-Byte Index` | Candidates (`b0` → `sb`) | Allowed IDs | Arm A (Legacy) | Arm B (Direct) | **Arm C (`#1018` Default)** | C vs A | `hUnique` A → C | `248,320`-ID Parity |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| `tok[1]` | `"\"address\": "` | 11 | `false` | 287 → unindexed | 2 | 1,300.0 µs | 1.6 µs | **1.6 µs** | **-99.88% (`813×`)** | 594.8 → 0.4 µs | `0-ULP` exact |
| `tok[2]` | `"address\": "` | 10 | `true` | 3,740 → **205** | 5 | 17,979.9 µs | 10.6 µs | **1.4 µs** | **-99.992% (`12,843×`)** | 1,354.1 → 0.1 µs | `0-ULP` exact |
| `tok[3]` | `"\": "` | 3 | `false` | 287 → unindexed | 2 | 1,403.9 µs | 1.5 µs | **1.5 µs** | **-99.89% (`936×`)** | 17.7 → 0.1 µs | `0-ULP` exact |
| `tok[30]` | `" \""` (shared prefix before diverging keys) | 2 | `true` | 105,380 → **132** | 2 | 416,742.8 µs | 177.3 µs | **2.7 µs** | **-99.9994% (`154,349×`)** | 1,472.1 → 0.1 µs | `0-ULP` exact |

---

## 2. End-to-End GPU Interleaved ABBA (`RTX PRO 5000 72 GB`, `DFlash 2 cap = 7`, `#1002` ON)

Every run compiles a fresh `CompiledGrammar::with_shared_vocab` after warmup. An initial ablation restricting strictly to equal full literals (`tok[1..3]` only) delivered `+4.07%` E2E (`94.72 → 98.58 tok/s`, `10/10` wins) while revealing that `p95 ITL` (`72.52 ms`) was dominated by the shared 2-byte prefix `" \""` at `tok[30]` (`416.74 ms`, `105,380` `' '`-prefixed candidates). Generalizing the exact same `|P| >= 2` prefix path to the longest common literal prefix eliminates BOTH `tok[1..3]` and `tok[30]`, collapsing `p95 ITL` across all branch widths to the `4.70 ms` GPU decode floor:

| Workload (`RTX PRO 5000 72 GB`) | Pairs (`N`) | Arm A (tok/s) | Arm B (tok/s) | **Arm C (tok/s)** | C vs A Median Δ | C vs A Paired `95% CI` | Wins | `p95 ITL` A → C (ms) | `max ITL` A → C (ms) | `TTFT` A → C (ms) |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| **Primary: 8-Branch Shipping `anyOf`** | 10 | 94.80 | 561.81 | **573.05** | **+504.48%** | `[+493.82%, +510.32%]` | **10/10** | **72.56 → 4.70 (`-93.5%`)** | **72.56 → 4.71 (`-93.5%`)** | 24.57 → 24.58 |
| **Primary: 4-Branch Shipping `anyOf`** | 10 | 172.60 | 632.93 | **632.83** | **+266.64%** | `[+264.06%, +268.31%]` | **10/10** | **34.44 → 4.69 (`-86.4%`)** | **34.44 → 4.71 (`-86.3%`)** | 24.57 → 24.57 |
| **Primary: 2-Branch Shipping `anyOf`** | 10 | 283.63 | 633.52 | **633.60** | **+123.39%** | `[+122.85%, +124.18%]` | **10/10** | **17.03 → 4.69 (`-72.5%`)** | **17.03 → 4.72 (`-72.3%`)** | 24.58 → 24.59 |
| Control: Different Key Order `anyOf` | 6 | 555.80 | 555.77 | 555.73 | -0.01% | `[-0.06%, +0.02%]` | 2/6 | 5.10 → 5.10 | 5.98 → 5.99 | 24.58 → 24.58 |
| Control: `string \| null` | 6 | 377.67 | 377.59 | 377.51 | -0.04% | `[-0.10%, +0.02%]` | 2/6 | 6.26 → 6.26 | 6.26 → 6.26 | 23.38 → 23.36 |
| Control: Strict 3-City JSON | 6 | 465.35 | 466.54 | 464.59 | -0.17% | `[-0.71%, +0.81%]` | 2/6 | 5.26 → 5.27 | 10.39 → 10.40 | 24.51 → 24.50 |
| Control: Unconstrained | 6 | 614.61 | 614.63 | 614.55 | -0.01% | `[-0.03%, +0.00%]` | 1/6 | 4.60 → 4.60 | 9.29 → 9.29 | 24.60 → 24.61 |

---

## 3. Gate 3 `0-ULP` & Resource Summary
- **6-Way EOS-Complete `0-ULP` Parity (`len = 51`, EOS `248046`)**: `spec = 0 Arm A == spec = 0 Arm B == spec = 0 Arm C == spec = 7 Arm A == spec = 7 Arm B == spec = 7 Arm C` across all `51/51` generated tokens AND all `248,320/248,320` final `read_logits()` floats (`0-ULP` exact).
- **Memory & Graph Budget**: Extra GPU VRAM **`0 B`** (`22.18 GiB` unchanged), extra persistent host RAM **`0 B`** (reuses `#957`'s `Arc<SharedGrammarVocab>::second_byte_index`), `0` per-branch mask allocations, `0` extra CUDA Graph captures.
- **All Issue `#1018` Adoption Criteria Satisfied**: Target mask latency `-99.88%..-99.9994%` (`>= 90%`), `p95 ITL` `-93.5%` on 8-branch (`>= 20%`), E2E tok/s `+504.48%` (`>= 2%`, 95% CI lower bound `+493.82% > 0`, `10/10` wins), all 4 controls & TTFT within `0.17%` (`<= 1%`).
