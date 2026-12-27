# Issue `#1584`: Qwen4 JSON 13-State Direct Numeric Mask (Arm B) & Unique-ID Early Stop (Arm C)

- **Date**: `2026-12-27`
- **Target**: `Qwen4-35B-A3B` Official NVFP4 (`PresetB-Q6Q8`, `40/40` VRAM resident, `FP16 KV`, `ctx=4096`, `C=1`, greedy, thinking off, `spec=0` & 5-layer `DFlash 2 cap=7`)
- **Hardware**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`)
- **Lean 4 Proof**: `spec/LeanSonic/Proofs/GrammarNumericDirect1584.lean` (`12,027` theorems across `203` project modules, `0 sorry`, `0` custom axioms, `0` faithfulness violations, `modularity warnings=11`, Aeneas `11/11` PASS, Critical Domain `100.0%` / `0` magic)
- **Memory Overhead**: **`+0 B` resident GPU VRAM**, `+0 B` permanent host vocab index, `+0` CUDA Graphs; at most 1 temporary normalized parent `GrammarState` per mask evaluation.

---

## 1. Keep-or-Revert Decisions (Independent Arm B vs Arm C)

| Path | Default | Outcome | Rationale |
| :--- | :---: | :---: | :--- |
| **Arm B (`num_direct_mask_enabled_1584`)**: direct 13-state `rfc8259_num_step_1426_ir` stepping + hoisted `Empty`/`Literal` parent + existing `SecondByteBucket` on parent-only first bytes | `true` | **KEEP** | Real `248,320`-ID Qwen4 vocab cold mask `-92.5%` to **`-99.9%`** (`13.3×–1,363×` faster; `3,973,120` oracle pairs `0` diffs); `32field_num` total mask **`1,604.47 → 31.62 ms (-98.0%)`**; live GPU E2E `spec=0` **`+124.70%`** (`CI95_lo = +124.19%`), `spec=7` **`+174.23%`** (`CI95_lo = +172.24%`); controls `-0.04%..+0.34%`. |
| **Arm C (`num_direct_unique_enabled_1584`)**: shared direct 13-state `unique_allowed_token_in_state` stopping on 2nd distinct ID | `true` | **KEEP** | Real `uniq` latency `-77.6%` to **`-99.9%`** (`5,156.5 → 4.9 µs`); live `DFlash-2 spec=7` E2E vs Arm B: `8field_int` **`+9.77%`**, `32field_int` **`+66.89%`** (`1,029.21 tok/s`), `8field_num` **`+21.22%`**, **`32field_num` `+93.62%` (`1,044.32 tok/s`, `+430.97%` / `5.31×` vs Arm A, `CI95_lo = +92.66%`)**; controls `-0.12%..+0.60%`. |

---

## 2. Gate 3: Exhaustive `3,973,120`-Pair Real Qwen4 Vocab Oracle & 13-State Cold-Mask `N=10` ABBA

All 13 RFC 8259 numeric states (`IntStart..NumExpDigits`) across mid-object (`Literal` `, "v1": `), closing-object (`Literal` `}`), and standalone (`Empty`) parents were checked exhaustively against `GrammarState::advance_bytes` across all `248,320` real Qwen4 token IDs (**`3,973,120` `(state, vocab_id)` pairs -> `0` diffs**), plus duplicate-spelling distinct-ID and wrong-skip negative controls (`grammar_numeric_direct_1584` PASS).

| State & Parent | Allowed IDs | Mask Arm A (Legacy) | Mask Arm B (Direct) | Delta | `uniq` A → C |
|---|---:|---:|---:|---:|---:|
| `IntStart(mid)` | 11 | `5,135.1 µs` | **`3.9 µs`** | **`-99.9%` (`1,317×`)** | `5,156.5 → 4.9 µs (-99.9%)` |
| `IntAfterMinus(mid)` | 10 | `20.6 µs` | **`1.5 µs`** | **`-92.6%` (`13.7×`)** | `4.8 → 1.1 µs (-78.1%)` |
| `IntZero(mid)` | 1 | `847.2 µs` | **`2.5 µs`** | **`-99.7%` (`339×`)** | `835.3 → 6.4 µs (-99.2%)` |
| `IntDigits(mid)` | 11 | `829.6 µs` | **`2.5 µs`** | **`-99.7%` (`332×`)** | `827.7 → 2.1 µs (-99.8%)` |
| `NumStart(mid)` | 11 | `5,119.9 µs` | **`3.9 µs`** | **`-99.9%` (`1,313×`)** | `5,120.3 → 4.3 µs (-99.9%)` |
| `NumAfterMinus(mid)` | 10 | `20.4 µs` | **`1.5 µs`** | **`-92.6%` (`13.6×`)** | `4.8 → 1.0 µs (-78.6%)` |
| `NumZero(mid)` | 4 | `27,641.1 µs` | **`25.4 µs`** | **`-99.9%` (`1,088×`)** | `1,689.4 → 2.6 µs (-99.8%)` |
| `NumDigits(mid)` | 14 | `27,832.6 µs` | **`26.8 µs`** | **`-99.9%` (`1,039×`)** | `1,685.0 → 2.7 µs (-99.8%)` |
| `NumFracFirst(mid)` | 10 | `20.4 µs` | **`1.5 µs`** | **`-92.5%` (`13.6×`)** | `4.8 → 1.1 µs (-77.6%)` |
| `NumFracDigits(mid)` | 13 | `10,783.8 µs` | **`9.6 µs`** | **`-99.9%` (`1,123×`)** | `1,689.9 → 2.3 µs (-99.9%)` |
| `NumExpStart(mid)` | 12 | `5,453.2 µs` | **`4.0 µs`** | **`-99.9%` (`1,363×`)** | `291.9 → 1.2 µs (-99.6%)` |
| `NumExpFirst(mid)` | 10 | `20.4 µs` | **`1.5 µs`** | **`-92.5%` (`13.6×`)** | `4.9 → 1.0 µs (-78.6%)` |
| `NumExpDigits(mid)` | 11 | `821.5 µs` | **`2.5 µs`** | **`-99.7%` (`329×`)** | `812.0 → 2.1 µs (-99.7%)` |
| `IntZero(empty)` | 2 | `4.3 µs` | **`0.2 µs`** | **`-95.2%`** | `0.0 → 0.0 µs` |
| `NumDigits(empty)` | 15 | `458.0 µs` | **`24.3 µs`** | **`-94.7%`** | `0.0 → 0.1 µs` |
| `NumDigits(close})` | 14 | `1,020.8 µs` | **`26.4 µs`** | **`-97.4%`** | `661.6 → 17.8 µs (-97.3%)` |

---

## 3. Gate 4: Real Blackwell GPU E2E `N=10` ABBA (`RTX PRO 5000 72 GB`, `100% 0-ULP` Tokens & Final Logits)

Every workload verified `A == B == C` for emitted token IDs (strictly `< 512` complete JSON, zero truncations) and bit-exact final logits (`0` ULP drift) on both `spec=0` (Solo) and `spec=7` (`DFlash 2 cap=7`).

| Mode | Workload | Toks (`miss/hit`) | Arm A `tok/s` | Arm B `tok/s` (`CI95 lo`) | Arm C `tok/s` (`vs A` / `vs B`, `CI95 lo`) | TTFT A → B | `p95 ITL` A → B |
|---|---|---:|---:|---:|---:|---:|---:|
| `spec=0` | `8field_int` | 69 (`58/11`) | `271.32` | **`288.95 (+6.50%, +6.01%)`** | `288.97 (+6.51% / +0.01%)` | `24.95 → 24.94 ms` | `5.14 → 3.70 ms` |
| `spec=0` | `32field_int` | 284 (`248/36`) | `255.00` | **`305.97 (+19.99%, +19.67%)`** | `305.68 (+19.88% / -0.10%)` | `25.46 → 25.48 ms` | `10.11 → 3.69 ms` |
| `spec=0` | `8field_num` | 90 (`80/10`) | `210.17` | **`294.81 (+40.27%, +38.69%)`** | `294.95 (+40.34% / +0.05%)` | `25.88 → 25.88 ms` | `12.02 → 3.69 ms` |
| `spec=0` | **`32field_num`** | 388 (`340/48`) | `136.93` | **`307.69 (+124.70%, +124.19%)`** | `307.50 (+124.56% / -0.06%)` | `26.61 → 26.60 ms` | **`33.86 → 3.70 ms`** |
| `spec=0` | `ctrl_enum` | 12 (`12/0`) | `207.17` | `207.17 (-0.00%)` | `207.12 (-0.02%)` | `22.94 → 22.94 ms` | `3.69 → 3.68 ms` |
| `spec=0` | `ctrl_anyOf` | 16 (`12/4`) | `210.53` | `210.45 (-0.04%)` | `210.29 (-0.12%)` | `23.49 → 23.48 ms` | `7.59 → 7.66 ms` |
| `spec=0` | `ctrl_array` | 43 (`10/33`) | `275.75` | `275.75 (-0.00%)` | `275.74 (-0.00%)` | `24.92 → 24.92 ms` | `3.33 → 3.33 ms` |
| `spec=0` | `ctrl_string` | 29 (`25/4`) | `254.28` | `254.33 (+0.02%)` | `254.40 (+0.05%)` | `23.84 → 23.84 ms` | `3.70 → 3.70 ms` |
| `spec=0` | `ctrl_unconstrained` | 24 (`0/0`) | `245.35` | `245.38 (+0.01%)` | `245.38 (+0.01%)` | `22.34 → 22.34 ms` | `3.29 → 3.29 ms` |
| `spec=7` | `8field_int` | 69 (`39/11`) | `751.50` | `753.25 (+0.23%)` | **`826.80 (+10.02% / +9.77%, +9.44%)`** | `25.05 → 25.05 ms` | `1.30 → 1.30 ms` |
| `spec=7` | `32field_int` | 284 (`154/38`) | `576.41` | `616.68 (+6.99%, +6.84%)` | **`1,029.21 (+78.55% / +66.89%, +66.21%)`** | `25.58 → 25.59 ms` | `2.28 → 2.13 ms` |
| `spec=7` | `8field_num` | 90 (`66/15`) | `467.51` | `624.11 (+33.50%, +31.84%)` | **`756.53 (+61.82% / +21.22%, +20.32%)`** | `25.95 → 25.95 ms` | `2.77 → 2.70 ms` |
| `spec=7` | **`32field_num`** | 388 (`253/51`) | `196.68` | **`539.36 (+174.23%, +172.24%)`** | **`1,044.32 (+430.97% / +93.62%, +92.66%)`** | `26.67 → 26.70 ms` | **`8.27 → 2.88 ms`** |
| `spec=7` | `ctrl_enum` | 12 (`11/1`) | `347.79` | `347.66 (-0.04%)` | `347.79 (-0.00%)` | `22.94 → 22.94 ms` | `1.28 → 1.28 ms` |
| `spec=7` | `ctrl_anyOf` | 16 (`12/6`) | `348.19` | `349.39 (+0.34%)` | `350.27 (+0.60%)` | `23.49 → 23.50 ms` | `2.02 → 1.98 ms` |
| `spec=7` | `ctrl_array` | 43 (`10/35`) | `674.31` | `674.32 (+0.00%)` | `674.42 (+0.02%)` | `24.93 → 24.93 ms` | `1.32 → 1.32 ms` |
| `spec=7` | `ctrl_string` | 29 (`17/5`) | `547.24` | `547.09 (-0.03%)` | `547.13 (-0.02%)` | `23.84 → 23.84 ms` | `1.32 → 1.32 ms` |
| `spec=7` | `ctrl_unconstrained` | 24 (`0/0`) | `501.05` | `501.14 (+0.02%)` | `501.19 (+0.03%)` | `22.34 → 22.35 ms` | `0.85 → 0.85 ms` |

---

## 4. Reproduction Command

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
Q4_1584_MODEL=/models/canonical/qwen4-35b-a3b-nvfp4 \
Q4_1584_DF2=/models/canonical/qwen4-35b-a3b-dflash2 \
  cargo test --release -p leansonic-core --test gpu_1584_qwen4_numeric_direct -- --ignored --nocapture
```
