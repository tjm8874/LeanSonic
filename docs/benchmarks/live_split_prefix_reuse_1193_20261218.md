# Issue `#1193` — Live Split-Aligned Prefix Reuse & `#1032` Tail-Split Mismatch Fix

- **Date**: `2026-12-18`
- **Base Commit**: `305106c` (rebased onto `main`)
- **Hardware**: `NVIDIA RTX PRO 4500 32GB Blackwell` (`sm_120a`, `M = 2048/4096/8192`) & `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`, `M = 18432`)
- **Model & Config**: `Qwen4-35B-A3B` (`Official NVFP4`, `PresetB-Q6Q8`, `INT8` KV, `GDN ExactFp32`, `DFlash2` resident, greedy `32` tokens, `compute_last_logits = true`)
- **Lean 4 Proofs**: `spec/LeanSonic/Proofs/HadamardKvStickySlot/LiveSplitPrefixReuse1193.lean` (`canReuseQwen4LiveSplit1193`, `isQwen4LiveTailSplitMismatch1193`, `q4_pf_1179_step_matches_1193`, `can_reuse_qwen4_live_split_sound_1193`, `live_split_1193_matches_gpu_matrix`, `ir_live_split_prefix_reuse_1193_exact`)

## Summary Verdict: **KEEP (`-92.52%` to `-94.39%` TTFT, `12/12` ABBA wins, `0-ULP` PASS, plus fixes real `#1032` `K=6080, t=80` mismatch)**

## Primary Case ABBA (`K = 6144, t = 16, T = 6160`, `12` interleaved pairs)

| GPU | `Q6` | `M` | Cold Median (`ms`) | Reuse Median (`ms`) | Delta | Wins | `0-ULP` (`s0/tok/se`) |
| :--- | :---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `RTX PRO 4500` | `0` | `8192` | `333.65` | **`18.81`** | **`-94.36%`** | **`12/12`** | `PASS (true/true/true)` |
| `RTX PRO 4500` | `1` | `8192` | `336.57` | **`18.89`** | **`-94.39%`** | **`12/12`** | `PASS (true/true/true)` |
| `RTX PRO 5000` | `1` | `18432` | `245.06` | **`18.34`** | **`-92.52%`** | **`12/12`** | `PASS (true/true/true)` |

## Boundary Control Matrix & Real `#1032` Bug Confirmed

- **`K = 6144`, `t ∈ {3, 16, 31, 32, 33, 64}`**: `0-ULP = PASS` across `M ∈ {2048, 4096, 8192, 18432}` and both `Q6 = 0/1`.
- **`K = 6144`, `t ∈ {1, 2}`**: `0-ULP = FAIL` (suffix enters `forward_token`), remains rejected.
- **Non-`2048`-aligned `K` (`±64` around `2048/4096/6144/8192/10240`) with `t = 16`**: `0-ULP = FAIL`, remains rejected.
- **Real `#1032` soundness bug (`K = 6080, t = 80, T = 6160`)**: Previously allowed by `can_reuse_qwen4_prefix_zero_ulp_1032_ir` for `M ∈ {4096, 8192, 18432}` because `T % M >= 32`, even though `#1179` splits `6160` into `[6144, 16]` (tail `16 < 32` crosses the `b = 32` HC BF16 boundary). Measured **`0-ULP = FAIL (s0=false, tok=false, se=false)`** on every `M ∈ {2048, 4096, 8192, 18432}` and both `Q6 = 0/1`. Now rejected unconditionally by `is_qwen4_live_tail_split_mismatch_1193_ir` across all 3 live `IdleCached` stages (`peek_best_zero_ulp_reuse_len`, `is_live_slot_eligible_1084`, `acquire`).

## Provenance Guard
- New `#1193` reuse is authorized strictly for live `IdleCached` slots with matching creation-time `max_b` recorded in `Q4SlotCacheManager::release_completed` on a pure single prefill from `pos == 0` with `!slot_has_decode_tokens`, `hist.len() % 2048 == 0`, zero cancellation, and zero chunked-serve yield (`has_yielded` clears provenance). RAM/disk/checkpoint paths are unchanged except live mismatch rejection.
