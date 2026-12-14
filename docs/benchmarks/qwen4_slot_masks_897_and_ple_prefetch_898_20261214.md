# Verification Receipt: Qwen4 Per-Slot Mask Isolation (`#897`) & Solo DFlash2 Async PLE Anchor Prefetch (`#898`)

- **Date (UTC)**: `2026-12-14`
- **Hardware**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`, `110 SMs`, Driver `595.99.02`)
- **Model & Drafter**: `Qwen4-35B-A3B` (`NVFP4`, `PresetB-Q6Q8`, `40/40 VRAM`) + `DFlash 2` (`5`-layer block-diffusion drafter)
- **Memory Safety**: `compute-sanitizer --tool memcheck --padding 65536 --error-exitcode=1` -> **`0 errors`** on BOTH `#897` and `#898`

---

## 1. Issue `#897` — Qwen4 Continuous-Batch Per-Slot Mask Isolation

### Summary of Changes
- Added `Q4SlotMaskBank` (`crates/leansonic-core/src/qwen4_gpu/slot_masks_897.rs`) tracking per-slot `forbid_thinking` (`[bool; 32]`) and lazy per-slot `AllowBitset` device buffers (`[Option<DeviceBuf>; 32]`, `31,040 B` allocated on demand -> **`0 B`** extra VRAM when unmasked).
- Replaced shared-batch LM-head calls in `forward_batch_decode_slots` and `verify_batch_slots` with `enqueue_batch_slots_lm_head`:
  - **Unmasked fast path (`!any_slot_mask_active(slots)`)**: identical batched `CertHead::enqueue_greedy` / CUDA Graph capture & replay (`0` extra launches, `0 B` extra VRAM).
  - **Masked / mixed-slot path**: isolates each active slot's rows via `CertHead::enqueue_greedy_masked` / `CertHead::enqueue_greedy` (or dense BF16 fallback) and bypasses shared CUDA Graph replay ONLY when a mask is active.
- Wired `Q4Job` / `Q4PendingPrefill` / `Q4Active` in `crates/leansonic-cli/src/serve_qwen4.rs` to carry per-request `forbid_thinking` and `static_allow_bitset` (`ToolChoice::None`), latch `forbid_thinking = true` on `ReasoningBudgetGuard` close, and call `clear_slot_masks(slot)` on every slot release/error.
- Added Lean 4 theorems `qwen4_per_slot_mask_non_interference`, `qwen4_inactive_slot_mask_zero_ulp` (`ServingAndPrompt.lean`), and `qwen4_batch_cert_head_per_slot_mask_exact_897` (`CertifiedHead.lean`).

### Real Blackwell Verification (`q4_per_slot_mask_non_interference_and_cert_head_0ulp_897`)

| Check | Setup | Result |
| :--- | :--- | :---: |
| Mixed-slot `forward_batch_decode_slots` (`C=2`) | Slot 0 `forbid_thinking=true`, Slot 1 unmasked | **`0-ULP` exact vs Solo** (`0` `<think>` on Slot 0, `0` bleed on Slot 1) |
| Mixed-slot `AllowBitset` `CertHead` masked vs dense BF16 | Slot 0 `AllowBitset` + `forbid_thinking=true`, Slot 1 unmasked | **`0-ULP` exact** (`CertHead == dense BF16` on both slots; Slot 1 `== Solo`) |
| Mixed-slot `DFlash2` `verify_batch_slots` (`C=2`) | Slot 0 `forbid_thinking=true`, Slot 1 unmasked | **`0-ULP` exact vs Solo** on both slots |
| Unmasked `C=4` throughput (`N=5` trials) | `any_slot_mask_active == false` | **`657.29 tok/s` median** (`0 B` extra VRAM) |
| `compute-sanitizer --tool memcheck --padding 65536` | Full `#897` mixed-slot + `DFlash2` test | **`ERROR SUMMARY: 0 errors`** |

---

## 2. Issue `#898` — Solo `DFlash2` `--engram-ssd` Async PLE Anchor Prefetch & Parallel Verify-Window Gather

### Summary of Changes
- Added async `SsdWorkerPool::{start_async, finish_async}`, a lazy 4-worker `anchor_pool`, heap-boxed `AnchorPrefetchBuf`, and `EngramSsdStore::{begin_anchor_prefetch, cancel_anchor_prefetch, gather_verify_window_with_anchor_f32}` in `crates/leansonic-core/src/engram_ssd.rs` with fail-closed epoch/key validation and `Drop` / `reset()` drain barriers.
- In `crates/leansonic-core/src/qwen4_mtp.rs`:
  - `spec_decode_step` launches `begin_anchor_prefetch` for the 16 `t = 0` anchor PLE rows `(cur_tok, ple_prev1, ple_prev2)` immediately before `draft_dflash2_with_step0` whenever `--engram-ssd` is active (RAM `mmap` / `--ple-quant` path is 100% untouched).
  - `verify_spec_tree_tokens` gathers the entire Solo verify window `(b * 16` rows) in one call via `gather_verify_window_with_anchor_f32`, reusing the overlapped `t = 0` anchor and parallelizing the remaining `(b - 1) * 16` draft PLE rows through the Linux `io_uring` / `WindowParallel` `O_DIRECT` path.
- Added Lean 4 theorem `engram_anchor_prefetch_state_and_disjoint_offsets_898` (`EngramPrefetch.lean`).

### Real Blackwell Interleaved `ABBA` (`N = 5`) & `0-ULP` Parity (`engram_ssd_solo_anchor_prefetch_abba_0ulp_898`)

- Workload: `Qwen4-35B-A3B` (`NVFP4`, `PresetB-Q6Q8`) + `DFlash 2` (`k = 7`), Solo `C = 1`, `192` generated tokens, `--engram-ssd` (`O_DIRECT = true`, `256 MiB` cache cleared before every trial).
- **RAM `mmap` reference (`--engram-ssd` OFF)**: `382.63 tok/s` median (`win_p50 = 4.706 ms`), parity hash **`0x6ced067e8ca03212`**.

| Pair | Arm A: Pre-`#898` Serial / No Prefetch | Arm B: `#898` Parallel + Async Anchor Prefetch | Speedup | Gather Sum (A -> B) | Parity Hash (`0-ULP`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | `206.09 tok/s` (`8.47 ms/win`) | `322.22 tok/s` (`5.82 ms/win`) | **`+56.34%`** | `347.33 ms -> 20.23 ms` | `0x6ced067e8ca03212` |
| 1 | `208.30 tok/s` (`8.36 ms/win`) | `322.73 tok/s` (`5.80 ms/win`) | **`+54.94%`** | `343.17 ms -> 19.79 ms` | `0x6ced067e8ca03212` |
| 2 | `208.44 tok/s` (`8.37 ms/win`) | `323.22 tok/s` (`5.80 ms/win`) | **`+55.07%`** | `342.57 ms -> 19.64 ms` | `0x6ced067e8ca03212` |
| 3 | `209.49 tok/s` (`8.36 ms/win`) | `323.40 tok/s` (`5.79 ms/win`) | **`+54.38%`** | `339.17 ms -> 19.45 ms` | `0x6ced067e8ca03212` |
| 4 | `210.56 tok/s` (`8.30 ms/win`) | `324.23 tok/s` (`5.77 ms/win`) | **`+53.99%`** | `335.51 ms -> 19.04 ms` | `0x6ced067e8ca03212` |
| **Median** | **`208.44 tok/s`** | **`323.22 tok/s`** | **`+55.07%` (`5/5` wins)** | **`342.57 ms -> 19.64 ms` (`17.44x`)** | **`0x6ced067e8ca03212` (== RAM `0-ULP`)** |

- `compute-sanitizer --tool memcheck --padding 65536 --error-exitcode=1`: **`ERROR SUMMARY: 0 errors`**.
