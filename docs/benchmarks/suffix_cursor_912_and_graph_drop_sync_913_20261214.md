# Verification Receipt: Stateful `SuffixCursor` (`#912`) & `CapturedGraphExec::drop` Pre-Destroy Sync (`#913`)

- **Date (UTC)**: `2026-12-14`
- **Hardware**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`, `110 SMs`, Driver `595.99.02`)
- **Model & Drafter**: `Qwen4-35B-A3B` (`NVFP4`, `PresetB-Q6Q8`, `40/40 VRAM`) + `DFlash 2` (`5`-layer block-diffusion drafter)
- **Memory Safety**: `compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77` -> **`ERROR SUMMARY: 0 errors`** on BOTH stress & `Qwen4 + DFlash 2` `512 -> 513` boundary tests

---

## 1. Issue `#913` — `CapturedGraphExec::drop` Pre-Destroy Stream Sync (`TensorFold #8071` Audit)

### Summary of Changes
- Hardened `impl Drop for CapturedGraphExec` (`crates/leansonic-core/src/cuda_ffi.rs`) to call `(self.ctx.api.cuStreamSynchronize)(self.ctx.compute_stream)` before `cuGraphExecDestroy` when `!self.exec.is_null()`, eliminating the async-replay-vs-destroy race while adding **`0%`** overhead on hot-path `CapturedGraphExec::replay()`.
- Proved `cuda_graph_drop_after_sync_safe_913` in `spec/LeanSonic/Proofs/PtxKernelSafety.lean` (including negative witness rejecting `execDestroy` while `inFlight = true`).

### Real Blackwell Verification
| Check | Result |
| :--- | :---: |
| `captured_graph_exec_async_replay_then_drop_race_913` (`64` async replay -> immediate drop cycles, `memcheck --padding 65536 --error-exitcode 77`) | **`PASS` / `ERROR SUMMARY: 0 errors`** |
| `Qwen4 + DFlash 2` `pos = 512 -> 513` graph-key replacement (`memcheck --padding 65536 --error-exitcode 77`) | **`PASS` / `0-ULP` / `ERROR SUMMARY: 0 errors`** |
| Hot-path `novel_prose` (`N = 6` ABBA) | **`371.41 -> 371.49 tok/s` (`+0.02%`, `0%` overhead)** |

---

## 2. Issue `#912` — Stateful `SuffixCursor` (`Basalt #2682` Clean-Room)

### Summary of Changes
- Added stateful `SuffixCursor` to `crates/leansonic-core/src/qwen38_suffix_drafter.rs` (`SuffixDrafter::{propose_with_anchor, arm_cursor, reset_cursor}` with pure read-only idempotent `propose`/`propose_after` and commit-driven `push()` advancement, wired into `qwen38_mtp.rs` and `qwen38_dmtp.rs`).
- Added per-slot `Q4SlotSuffixBank` (`crates/leansonic-core/src/spec_curvek.rs`) and wired `copy_adaptive_burst_912` / `try_batch_suffix_overlay_912` across `qwen4_mtp.rs`, `qwen4_gpu/mod.rs`, `multiseq.rs`, and `multiseq_verify.rs`, with O(1) continuation across `> 32K` early-prompt spans and strict reset on mismatch / slot reset / cooldown.
- Proved `suffix_cursor_bounds_and_draft_cap_912` and `suffix_cursor_stateful_drafter_eq_solo_greedy_912` in `spec/LeanSonic/Proofs/SpecVerify.lean`.
- Added Real Red->Green CPU tests (`stateful_cursor_beats_duplicate_ngram_jump_and_is_idempotent_912` and `q4_stateful_suffix_cursor_duplicate_ngram_and_long_ctx_40k_912`) verifying `0% -> 100%` recovery on duplicate 8-gram jumps and `40K`-back recall.

### Real Blackwell Interleaved `ABBA` (`N = 6`, `0-ULP` Exact Parity vs Solo)

| Workload | Prompt Tokens | Arm A: Stateless (32K window) | Arm B: `#912` Stateful `SuffixCursor` | Median Gain | ABBA Wins | Parity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `40K_COPY` (early-prompt verbatim recall, `> 32K`) | `52,191` | `535.28 tok/s` (`suf=0`, `acc=96`) | **`655.84 tok/s`** (`suf=7`, `acc=103`) | **`+22.52%`** (`+22.6%` warm) | **`5/6`** (`5/5` warm) | **`0-ULP` exact** |
| `copy_heavy_512cross` (short `512->513` boundary) | `~495` | `803.43 tok/s` (`suf=7`, `acc=108`) | **`803.55 tok/s`** (`suf=7`, `acc=108`) | **`+0.02%`** | `4/6` | **`0-ULP` exact** |
| `novel_prose` (non-regression control) | `~50` | `371.41 tok/s` (`suf=0`, `acc=55`) | **`371.49 tok/s`** (`suf=0`, `acc=55`) | **`+0.02%`** | `5/6` | **`0-ULP` exact** |
