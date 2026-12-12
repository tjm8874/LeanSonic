# Issue #773 — Lone 65,536-Row Prefill Preemption & Acyclic Half-Length Pass Anti-Starvation

- **Date**: 2026-12-12
- **Baseline commit**: `a2e87aa` (`main`)
- **Target GPU**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`, `110 SMs`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`)
- **Model & Serving Config**: `Qwen4-35B-A3B` (`NVFP4`, `PresetB-Q6Q8`), `NVFP4` KV, `DFlash 2` (`--spec 7`), `LEANSONIC_SEQS=4`, greedy (`temperature=0`, `stream=true`).
- **Decision**: **`KEEP`**

## Summary of Changes
1. **Lone Long-Prompt `65,536`-Row Preemption (`min_tail = 16,384`)**:
   - Added `alone_prefill_slice_len` (`crates/leansonic-core/src/serving/prefill_yield.rs`) integrated into `next_prefill_slice_len`: lone prompts `<= 81,920` tokens (including `64K` Cold Prefill) run monolithically (`0%` overhead); lone prompts `> 81,920` tokens yield at `65,536`-row boundaries with guaranteed tail `>= 16,384` so `rx.try_recv()` polls arriving requests without dropping into small-batch kernel divergence.
2. **Overflow-Free Half-Length Pass Rule & Per-Prompt Anti-Starvation (`wait_rounds <= 3`)**:
   - Added `can_pass_yielded_long(cand_orig_len, yielded_orig_len)` (`cand < yielded - cand`, zero `2 * cand` overflow, comparing original total prompt lengths) + `select_next_pending_prefill` + `yielded_reinsert_index` wired into `qwen4_scheduler` (`crates/leansonic-cli/src/serve_qwen4.rs`).
   - Enforces that yielded prompts stay ahead of unstarted same-scale prompts (`2 * len(B) >= len(A)`), medium/short arrivals (`2 * len(R) < len(A)`) pass immediately, and per-prompt `wait_rounds` never resets on bypass/cancel and forces progress at `wait_rounds >= 3`.
3. **Lean 4 Formal Proofs (`spec/LeanSonic/Proofs/ServingAndPrompt.lean`, `2,728` theorems, `0 sorry`, `0` custom axioms)**:
   - `alone_chunk_preserves_min_tail`: exact token conservation `sum(chunks) == promptLen`, every chunk `>= minTail`, and monolithic `[promptLen]` for `promptLen <= aloneChunk + minTail`.
   - `yielded_pass_acyclic_progress`: strict DAG acyclicity (`canPassYieldedLong lenR lenA -> lenR < lenA ∧ ¬canPassYieldedLong lenA lenR`), wait bound `<= maxWait`, and strict potential decrease `(maxWait + 1) * rem + (maxWait - waitRounds)` proving finite completion under arbitrary arrivals.
4. **Critical `0-ULP` Bug Fix Uncovered by `128K`/`256K` Differential Test**:
   - Fixed `pf_launch_w8a8_streamk` (`crates/leansonic-core/src/qwen4_gpu/prefill.rs`) where `#687`'s `ob >= sm_count => eff_split_k = 1` guard silently collapsed explicit `split_k = 4` HC `mix_down` launches at `b = 16,384` (`ob = 128 >= 110 SMs`), leaving slices `1..3` of `pf_hc_low` stale for `launch_hc_low_reduce4` and breaking `0-ULP` chunk-width parity.
   - Hardened `pf_gdn_conv_commit` and `pf_qsa_idx_ring_commit` (`crates/leansonic-core/src/qwen4_gpu/gdn_qsa.rs`) to non-PDL synchronous launches to prevent WAR races on `conv_state` / `idx_raw_k_ring`.

## 1. Gate 3 Differential `0-ULP` Verification (`RTX PRO 5000 72 GB`)

| Prompt Length | Schedule | Full-Vocab Logits SHA-256 (Monolithic == Split+Interrupt) | 9-Token Greedy Sequence | Status |
|---:|---|---|---|:-:|
| **`128K` (`131,072`)** | `[65536]` + `2K` slot-1 interrupt + `[8192 × 8]` interleaved | `1058b596c58ac72fdae6026108d6a962511e331c73f0bdf72dc5b3ee8ea54bfe` | `[3372..3380]` exact | **`0-ULP PASS`** |
| **`256K` (`262,144`)** | `[65536]` + `2K` slot-1 interrupt + `[8192 × 24]` interleaved | `7664ab9616a0a4f25908a210bd4632dbd255f4088a08fc54162892cea7807475` | `[6444..6452]` exact | **`0-ULP PASS`** |

## 2. Gate 4 Live HTTP ABBA (`64K` Non-Regression & `256K` Tail-TTFT)

| Workload | Rounds | Metric | Baseline A (ms) | Candidate B (ms) | Delta / Speedup | Parity |
|---|---:|---|---:|---:|---:|---|
| **Lone `64K` (`65,214` tok) Cold Prefill** | `N = 5` ABBA | Median TTFT | `2,494.66` | `2,495.56` | **`-0.04%`** (`<= 0.5%` bar) | `100%` exact |
| **`256K` (`260,264` tok) + `1K` (`1,012` tok) Chat** | `N = 3` ABBA | **`1K` Chat TTFT Med** | `11,286.7` | **`2,093.1`** | **`5.39× faster` (`-9.19 s`)** | `100%` exact |
| **`256K` (`260,264` tok) + `4K` (`3,916` tok) Chat** | `N = 3` ABBA | **`4K` Chat TTFT Med** | `11,376.0` | **`2,173.5`** | **`5.23× faster` (`-9.20 s`)** | `100%` exact |
| **`256K` (`260,264` tok) Interrupted Long Prompt** | `N = 3` ABBA | `256K` TTFT Med | `11,705.9` | `12,061.0` | `+3.0%` (clean yield) | `100%` exact |
