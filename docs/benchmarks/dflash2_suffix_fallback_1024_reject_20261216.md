# Issue `#1024` Empirical Stage-1 Reject Receipt: Qwen4 DFlash 2 Batch 7th+ Suffix Fallback

- **Date**: `2026-12-16`
- **Decision**: **REJECT (Stop at Stage-1 Offline Fire-Rate Gate — Do Not Implement / Enable)**
- **GPU**: `NVIDIA RTX PRO 5000 72GB Blackwell (72 GB, 110 SMs)`
- **Configuration**: `Qwen4-35B-A3B` Official NVFP4, `PresetB-Q6Q8`, `NVFP4 KV`, `Q8 DFlash 2`, `CertHead`, greedy (`temp = 0`), `K = 7`, `gen = 256`, `#912` cursor + `#923` partial suffix compaction enabled (default)

---

## 1. Methodology (Exact `#1024` Stage-1 Gate)
Per `#1024`'s specification, before adding any production code or running ABBA, we executed Arm A (current `main`) with real `Qwen4-35B-A3B` BPE tokenization, real `#912` O(1) stateful cursor tracking, and real `Q8 DFlash 2` (`K = 7`, `gen = 256`) across 9 workloads (`12,184` total per-sequence decode windows).

On every `(window, seq)` step where `#912` cursor missed, the probe ran the exact `#841` top-6 matcher (`min_match = 8`, `first_cap = 6`) and, whenever `n_hits == 6` failed consensus, evaluated `#1024`'s exact bounded 7th..32nd fallback:
- Reverse scan over `[max(min_end, e6 - 4096), e6)`, at most `26` extra hits,
- Adopt iff a 7th+ hit is strictly longest with `best_m >= 16` and `best_m >= second_m + 2`.

Synthetic minimal example verification (`P = 1..=16`, `T = 17..=23`, 6 distractors `[100+i] + P[8..16] + [200+i]`): **PASS** (fired stage 3, returned exact `T = [17..=23]`).

---

## 2. Real Blackwell Measurements (`NVIDIA RTX PRO 5000 72GB`)

| Workload | `C` | Total Seq-Windows | `#912` Cursor Hits | `#841` Top-6 Hits | Top-6 Full & Ambig (`#1024` Entry) | **`#1024` 7th..32nd Fires** | `Avg1024Acc` | `AvgDF2Acc` | `NetExtraToks` | `U > 0 -> 0` | `U = 2 -> 1` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `code_edit` (`#841`) | `8` | `432` | `68` | `90` | `0` | **`0`** | `0.00` | `0.00` | `0` | `0` | `0` |
| `multiturn_refactor` (`#841`) | `8` | `416` | `134` | `46` | `0` | **`0`** | `0.00` | `0.00` | `0` | `0` | `0` |
| `shared_boilerplate` (10 identical-guard funcs) | `8` | `272` | `224` | `24` | `0` | **`0`** | `0.00` | `0.00` | `0` | `0` | `0` |
| `real_repo_bcast884` (`bcast_884.rs` verbatim edit) | `8` | `1,256` | `313` | `15` | `0` | **`0`** | `0.00` | `0.00` | `0` | `0` | `0` |
| `real_qwen4_mtp_excerpt` (`qwen4_mtp.rs` ~3.2K tok) | `8` | `1,512` | `141` | `31` | `0` | **`0`** | `0.00` | `0.00` | `0` | `0` | `0` |
| `stress_reacq_9distract` (edit inside func #0 + 9 distractors) | `8` | `1,032` | `163` | `61` | `0` | **`0`** | `0.00` | `0.00` | `0` | `0` | `0` |
| `mixed_24code_8prose` (`#923`) | `32` | `4,896` | `641` | `506` | `3` | **`0`** | `0.00` | `0.00` | `0` | `0` | `0` |
| `neg_prose` (negative control) | `8` | `1,320` | `0` | `0` | `0` | **`0`** | `0.00` | `0.00` | `0` | `0` | `0` |
| `neg_divergent_tmpl` (negative control) | `8` | `1,048` | `62` | `40` | `4` | **`0`** | `0.00` | `0.00` | `0` | `0` | `0` |
| **TOTAL** | — | **`12,184`** | **`1,746` (`14.3%`)** | **`813` (`6.7%`)** | **`7` (`0.057%`)** | **`0` (`0.000%`)** | `0.00` | `0.00` | **`0`** | **`0`** | **`0`** |

---

## 3. Root Cause of Zero Fire Rate vs Stateless Regex Proxy
1. **Stateful `#912` O(1) Cursor Dominance**: Unlike the stateless per-position JS regex proxy in `#1024`, live generation anchors `#912` on the unique function header (`1,746` seq-windows, up to `82.4%` on `shared_boilerplate`) and glides through repeated boilerplate in `O(1)` without re-running top-6 suffix matching.
2. **Real `248,320`-ID Qwen4 BPE Granularity**: Multi-character BPE merges make an 8-token Qwen4 suffix span `~25–45` characters (far more selective than 8 JS regex tokens), eliminating almost all 6-way ties (`Top6Ambig = 7 / 12,184 = 0.057%`).
3. **`DFlash 2` Stride Jumps Past Short Boilerplate**: Even when an intentional edit breaks the `#912` cursor (`stress_reacq_9distract`), `Q8 DFlash 2` advances `5–7` tokens in a single window past the shared guard into unique tokens where `#841` top-6 resolves immediately (`61` top-6 hits, `0` ambiguous).

## 4. Conclusion
Under `#1024`'s Stage-1 stop rule (*"実負荷で発火しなければ打ち切る"*), the bounded 7th+ suffix fallback fires **`0 / 12,184` times (`0.000%`)** across real `Qwen4-35B-A3B` workloads and cannot yield the required `+2%` decode gain. Rejected cleanly with zero runtime code bloat.
