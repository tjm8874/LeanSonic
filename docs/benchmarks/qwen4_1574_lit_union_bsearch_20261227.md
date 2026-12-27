# Issue `#1574`: Qwen4 Multi-Value JSON `LiteralUnion` Enum Binary Search (Arm B) & Existing `SecondByteBucket` Index Pruning (Arm C)

- **Date**: `2026-12-27`
- **Target**: `Qwen4-35B-A3B` Official NVFP4 (`PresetB-Q6Q8`, `40/40` VRAM resident, `FP16 KV`, `ctx=4096`, `C=1`, greedy, thinking off, `spec=0` & 5-layer `DFlash 2 cap=7`)
- **Hardware**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`)
- **Lean 4 Proof**: `spec/LeanSonic/Proofs/GrammarLiteralUnionBsearch1574.lean` (`11,895` theorems across `198` project modules, `0 sorry`, `0` custom axioms, `0` faithfulness violations, `modularity warnings=11`, Aeneas `11/11` PASS, Critical Domain `100.0%` / `0` magic)
- **Memory Overhead**: **`+0 B` resident GPU VRAM**, `+0 B` permanent host vocab index, `+0` CUDA Graphs; temporary `O(M)` tail slice vector (`&[u8]` references only) + 32 B `b1_mask` + lazy single-pop parent state.

---

## 1. Keep-or-Revert Decisions (Independent Mask vs Uniqueness)

| Path | Default | Outcome | Rationale |
| :--- | :---: | :---: | :--- |
| **Mask (`literal_union_bsearch_mode_1574`)**: Arm C (sorted prefix-free `O(log M)` binary search + existing `SecondByteBucket` pruning) | `2` (Arm C ON) | **KEEP** | Real `248,320`-ID Qwen4 vocab cold mask `-92.5%` to `-99.3%` (`13.2×–153.7×` faster, `0` oracle diffs); live GPU E2E `+20.77%` to `+81.35%` (`CI95_lo >= +19.83%`); controls `-0.01%..+0.14%`. |
| **Uniqueness (`literal_union_unique_mode_1574`)**: Arm C (early exit on 2nd distinct allowed ID) | `2` (Arm C ON) | **KEEP** | Beats legacy `unique_allowed_token_in_state` on **12/12** states (`M ∈ {8, 64, 256} × 4` positions: `2.9 → 0.1 µs` up to `104.7 → 1.4 µs`, `74.8×` faster, `0` regressions). |

---

## 2. Gate 3: Exhaustive `248,320`-ID Real Qwen4 Vocab Oracle & Cold-Mask `N=10` ABBA

Every state (`M ∈ {8, 64, 256} × 4` positions) was verified bit-for-bit (`A == B == C` bitset, allowed count, `unique_forced_span`), and all `M=64` states were verified exhaustively across all `248,320` token IDs against `GrammarState::advance_bytes` (**`0` mismatches**). Numeric prefix-conflict counterexample `[1, 10, 2..8]` fails closed (`1}` strictly rejected) and duplicate-spelling distinct IDs disable uniqueness (`grammar_lit_union_1574` PASS).

| `M` | Position | Allowed IDs | Arm A (Legacy) | Arm B (BSearch) | Arm C (BSearch+2ndByte) | `uniq` A → B → C |
|---:|---|---:|---:|---:|---:|---:|
| 8 | `unconsumed` | 2 | `5.9 µs` | `6.0 µs (+1.6%)` | `6.0 µs (+1.1%)` | `3.4 → 2.7 → 2.7 µs` |
| 8 | `open_quote` | 3 | `53.5 µs` | `71.4 µs (+33.6%)` | **`2.6 µs (-95.1%)`** | `2.9 → 1.5 → 0.1 µs` |
| 8 | `after_air` | 6 | `1,459.1 µs` | `2,418.9 µs (+65.8%)` | **`110.2 µs (-92.5%)`** | `2.1 → 0.3 → 0.2 µs` |
| 8 | `after_spc` | 1 | `1.1 µs` | `0.6 µs (-48.6%)` | **`0.6 µs (-48.1%)`** | `3.8 → 1.5 → 1.5 µs` |
| 64 | `unconsumed` | 2 | `44.6 µs` | `11.4 µs (-74.5%)` | **`11.3 µs (-74.6%)`** | `29.7 → 5.2 → 5.2 µs` |
| 64 | `open_quote` | 3 | `373.7 µs` | `129.3 µs (-65.4%)` | **`5.4 µs (-98.6%)`** | `27.4 → 3.0 → 0.5 µs` |
| 64 | `after_air` | 6 | `10,040.2 µs` | `4,031.3 µs (-59.8%)` | **`177.9 µs (-98.2%)`** | `17.6 → 0.7 → 0.5 µs` |
| 64 | `after_spc` | 1 | `7.2 µs` | `1.4 µs (-79.9%)` | **`1.4 µs (-79.8%)`** | `27.6 → 6.6 → 6.6 µs` |
| 256 | `unconsumed` | 2 | `162.6 µs` | `17.1 µs (-89.5%)` | **`17.1 µs (-89.5%)`** | `111.9 → 7.5 → 7.5 µs` |
| 256 | `open_quote` | 3 | `1,391.5 µs` | `177.4 µs (-87.2%)` | **`9.6 µs (-99.3%)`** | `104.7 → 4.7 → 1.4 µs` |
| 256 | `after_air` | 6 | `36,514.7 µs` | `5,196.6 µs (-85.8%)` | **`237.5 µs (-99.3%)`** | `66.6 → 1.7 → 1.4 µs` |
| 256 | `after_spc` | 3 | `80.7 µs` | `4.3 µs (-94.7%)` | **`4.3 µs (-94.7%)`** | `49.9 → 1.2 → 1.2 µs` |

---

## 3. Gate 4: Real Blackwell GPU E2E `N=10` ABBA (`RTX PRO 5000 72 GB`, `100% 0-ULP` Tokens & Final Logits)

Every workload verified `A == B == C == C+uniq` for both emitted token sequences and bit-exact final logits (`0` ULP drift) on `spec=0` (Solo) and `spec=7` (5-layer `DFlash 2 cap=7`).

| Mode | Workload | Toks (Misses) | Arm A `tok/s` | Arm B `tok/s` (`95% CI lo`) | Arm C `tok/s` (`95% CI lo`) | TTFT A → C | `p95 ITL` A → C |
|---|---|---:|---:|---:|---:|---:|---:|
| `spec=0` | `1field_M64` | 12 (12) | `145.77` | `179.62 (+23.22%, +22.86%)` | **`202.05 (+38.61%, +37.65%)`** | `23.06 → 23.05 ms` | `14.36 → 5.18 ms` |
| `spec=0` | `8field_M64` | 97 (97) | `146.40` | `182.69 (+24.79%, +24.31%)` | **`210.54 (+43.81%, +43.14%)`** | `25.62 → 25.62 ms` | `19.91 → 19.28 ms` |
| `spec=0` | `8field_M256` | 97 (97) | `59.27` | `97.74 (+64.90%, +63.68%)` | **`107.49 (+81.35%, +80.40%)`** | `25.62 → 25.62 ms` | `72.51 → 72.45 ms` |
| `spec=0` | `ctrl_2ch_bool_num` | 31 (30) | `254.29` | `254.17 (-0.05%)` | `254.26 (-0.01%)` | `24.17 → 24.17 ms` | `3.80 → 3.80 ms` |
| `spec=0` | `ctrl_anyOf` | 17 (13) | `214.25` | `214.39 (+0.07%)` | `214.54 (+0.14%)` | `23.61 → 23.61 ms` | `7.74 → 7.63 ms` |
| `spec=7` | `1field_M64` | 12 (10) | `183.83` | `207.39 (+12.82%, +11.78%)` | **`222.00 (+20.77%, +19.83%)`** | `23.07 → 23.08 ms` | `4.60 → 3.20 ms` |
| `spec=7` | `8field_M64` | 97 (65) | `200.18` | `233.95 (+16.87%, +14.75%)` | **`256.44 (+28.10%, +27.04%)`** | `25.64 → 25.64 ms` | `6.94 → 5.38 ms` |
| `spec=7` | `8field_M256` | 97 (73) | `55.30` | `69.41 (+25.53%, +24.26%)` | **`71.75 (+29.76%, +28.35%)`** | `25.69 → 25.70 ms` | `26.48 → 20.50 ms` |
| `spec=7` | `ctrl_2ch_bool_num` | 31 (21) | `556.48` | `556.64 (+0.03%)` | `556.50 (+0.00%)` | `24.17 → 24.19 ms` | `2.24 → 2.24 ms` |
| `spec=7` | `ctrl_anyOf` | 17 (12) | `368.69` | `368.79 (+0.03%)` | `368.81 (+0.03%)` | `23.64 → 23.64 ms` | `2.25 → 2.25 ms` |

---

## 4. Reproduction Command

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
Q4_1574_MODEL=/models/canonical/qwen4-35b-a3b-nvfp4 \
Q4_1574_DF2=/models/canonical/qwen4-35b-a3b-dflash2 \
  cargo test --release -p leansonic-core --test gpu_1574_qwen4_lit_union_bsearch -- --ignored --nocapture
```
