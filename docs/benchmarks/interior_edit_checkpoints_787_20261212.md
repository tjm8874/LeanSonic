# Issue #787: Recurring Interior-Edit Prefix Checkpoints (`0-ULP`, Live HTTP `N = 5` Interleaved ABBA)

- **Date**: `2026-12-12`
- **GPU**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`, `110 SMs`, Driver `595.99.02`)
- **Model**: `Qwen4-35B-A3B` (`NVFP4`, `--kv nvfp4`, `LEANSONIC_SEQS=2`, `LEANSONIC_CTX=32768`, `--spec 7` + `DFlash 2`)
- **Formal Proof**: `spec/LeanSonic/Proofs/ServingAndPrompt.lean::interior_checkpoint_aligned_and_bounded_787` (`2,883` Lean 4 theorems across `42` modules, `0 sorry`, `0` custom axioms)
- **Clean-Room Attribution**: `ashhart/TensorFold` (`PR #7636`, `TF_EDIT_CACHE`, Apache-2.0 License)

## Implementation Highlights
1. **`EditBoundaryTracker` (`crates/leansonic-core/src/sticky_slot.rs`)**:
   - Bounded `<= 64`-entry LRU ring tracking `(prefix_root_hash, last_div_pos, target_ckpt, hits)` on the first `512` tokens.
   - Confirms recurring interior edits (`hits >= 2` within `|div_pos - prev_div| <= 4096`) and recommends `interior_checkpoint_pos(div_pos, 4096)` (`512 <= aligned_pos <= div_pos`).
   - Completely bypassed (`0` entries, `0` D2H copies, `0%` overhead) whenever any `IdleCached` slot has a strict append-only prefix hit.
2. **Disjoint-Bucket Interior Checkpoint Placement (`multiseq.rs` & `serve_qwen4.rs`)**:
   - During chunked prefill, clamps the chunk boundary to `interior_ckpt_pos` once and calls `save_slot_interior_checkpoint` using a disjoint `turn_bucket` namespace (`high bit set`) so subsequent `save_slot_prompt_end_checkpoint` within the same 512-token bucket (e.g., interior `20,480` vs prompt-end `20,599`) never clobbers the interior checkpoint.
   - Subsequent recurring edits recover immediately via existing `find_and_acquire_checkpoint_slot_respelled` (`#668`/`#682`) at `100% 0-ULP` with QSA KV `[0, aligned_pos)` preserved in VRAM.

## Live HTTP `N = 5` Interleaved ABBA Results (`RTX PRO 5000 72 GB`)

| Workload | Baseline `A` TTFT (Med) | Candidate `B` TTFT (Med) | TTFT Reduction | ABBA Wins | `0-ULP` Parity | Verdict |
|---|---:|---:|---:|---:|:---:|:---:|
| `interior_edit_mid` (`21,235` tok, mid-file edit, ckpt `4,096`) | `850.24 ms` | **`645.39 ms`** | **`-24.09%`** | **`5/5`** | `PASS (40/40)` | **KEEP** |
| `interior_edit_tail` (`20,571` tok, tail-fence edit, ckpt `20,480`) | `832.92 ms` | **`45.60 ms`** | **`-94.53%` (`18.27×`)** | **`5/5`** | `PASS` | **KEEP** |
| Multi-turn `<think>`-strip chat (`12K` base, steady-state Turns 3–4) | `433.4–486.2 ms` | **`167.9–176.9 ms`** | **`-61% to -65%`** | — | `PASS` | **BONUS WIN** |
| Strict append-only (`has_strict_prefix_hit == true`) | `0` ckpts | `0` ckpts (`0%` overhead) | `0.00%` | — | `PASS` | **CONTROL OK** |
