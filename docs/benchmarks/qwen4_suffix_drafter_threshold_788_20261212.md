# Issue #788: `W = 8` (`spec_k = 7`) `SuffixDrafter` Threshold Fix & Multi-Slot Batch DFlash 2 Bypass (`N = 5` Interleaved ABBA)

- **Date**: `2026-12-12`
- **GPU**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`, `110 SMs`, Driver `595.99.02`)
- **Model**: `Qwen4-35B-A3B` (`NVFP4`, `--kv nvfp4`) + `DFlash 2` 5-layer block-diffusion drafter
- **Formal Proof**: `spec/LeanSonic/Proofs/SpecVerify.lean::suffix_fill_threshold_reachable_788` (`2,873` Lean 4 theorems across `42` modules, `0 sorry`, `0` custom axioms)
- **Red→Green Unit Test**: `qwen4_gpu::mtp::tests_788::suffix_fill_threshold_w8_triggers_on_64_token_verbatim_run_788` (verified RED assertion failure `left: [] != right: [1064..1070]` under pre-fix `c.len() >= 8`, GREEN under `c.len() >= suffix_fill_threshold(cap)`)

## Root Cause & Fix
1. For verify window `W = 8` (`spec_k = 7`, `cap = 7`), `SuffixDrafter::copy_run(..., cap)` can return at most `7` tokens, making the previous `c.len() >= 8` guard at both `pos < 2048` (`min_match = 64`) and no-drafter fallback (`min_match = 16`) mathematically unreachable (`7 >= 8` is always false).
2. Unified both guards via `suffix_fill_threshold(cap) = cap.min(8)` (`W = 8 -> 7`, `W >= 9 -> 8`) and wired `spec_decode_batch_slots_with_histories` (`try_batch_suffix_drafts`) into `serve_qwen4.rs` and `multiseq.rs` so multi-slot batches skip `df2.draft_tokens_batch` when every active slot satisfies a high-confidence verbatim match (`min_match = 64` for `pos < 2048`, `copy_consensus(10)` for `pos >= 2048`).

## `N = 5` Interleaved ABBA Results (`100% 0-ULP` Parity)

| Workload | Baseline `A` (Med) | Candidate `B` (Med) | Delta | ABBA Wins | `suffix_win` (`A → B`) | `0-ULP` Parity | Verdict |
|---|---:|---:|---:|---:|---:|:---:|:---:|
| `edit_df2_w8` (`C=1`, `spec=7`, `DFlash 2`, `pos < 2048`) | `973.70 tok/s` | **`1,085.15 tok/s`** | **`+11.45%`** | **`5/5`** | `0 → 17` | `PASS` (`== Solo`) | **KEEP** |
| `edit_nodraft_w8` (`C=1`, `spec=7`, no drafter, `pos < 2048`) | `972.70 tok/s` | **`1,083.75 tok/s`** | **`+11.42%`** | **`5/5`** | `0 → 17` | `PASS` (`== Solo`) | **KEEP** |
| `c4_edit_df2_w8` (`C=4` batch, `spec=7`, `DFlash 2`) | `410.20 tok/s/slot` | **`477.70 tok/s/slot`** | **`+16.46%`** | **`5/5`** | batch bypass | `PASS` (`MULTISEQ`) | **KEEP** |
| `edit_df2_w16` (`C=1`, `spec=15`, control) | `1,148.50 tok/s` | `1,147.80 tok/s` | `-0.06%` | `2/5` | `9 → 9` | `PASS` (`== Solo`) | **CONTROL OK** |
| `ctrl_struct_w8` (`C=1`, `spec=7`, non-repeating control) | `463.60 tok/s` | `463.50 tok/s` | `-0.02%` | `3/5` | `0 → 0` | `PASS` (`tokens+logits`) | **CONTROL OK** |
| `c4_mixed_ctrl_w8` (`C=4` `--mixed`, non-repeating control) | `128.30 tok/s/slot` | `128.30 tok/s/slot` | `+0.00%` | `0/5` | `0` false triggers | `PASS` (`MULTISEQ`) | **CONTROL OK** |
