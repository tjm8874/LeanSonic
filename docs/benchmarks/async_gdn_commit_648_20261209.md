# Issue #648 — Async Persistent-CTA Batched GDN Commit Overlap Beside DFlash 2 (`Qwen4-35B-A3B`)

- **Date**: 2026-12-09
- **GPU**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`, `110` SMs, `300 W`, Driver `595.99.02`)
- **Model**: `Qwen4-35B-A3B` NVFP4 (`PresetB-Q6Q8`, `INT8` QSA KV, `DFlash 2` `--spec 7`, `struct.ids`, `gen = 256`, `cycles = 3`)
- **Clean-room inspiration**: `jesdga95/basalt` (`14e0a6c2`, MIT License) — adapted to LeanSonic's persistent-CTA + cache-streaming (`__ldcs` / `__stcs`) + batched `DFlash 2` architecture.

## Architecture Summary

1. **Dedicated Non-Blocking `commit_stream` + Event Fork/Join** (`crates/leansonic-core/src/qwen4_gpu/multiseq_verify.rs`, `mod.rs`):
   - At the end of `verify_batch_slots`, after `cuMemcpyHtoDAsync_v2(d_commit_keeps, ...)` on `compute_stream`, we record `ev_verify_done` and fork `ms_ple_gate_conv_commit` -> `ms_gdn_conv_commit_all` -> `ms_gdn_ssm_commit_all_persist` onto `commit_stream` (`CU_STREAM_NON_BLOCKING`), then record `ev_commit_done`.
   - `compute_stream` immediately proceeds to `df2.commit_tap_range(...)`, `dst_hc` DtoD copy, and the next step's `df2.draft_tokens_batch(...)` without waiting for GDN commit.
   - `wait_pending_gdn_commit()` (`cuStreamWaitEvent(compute_stream, ev_commit_done, 0)`) executes at the entry of `verify_batch_slots`, `forward_batch_decode_slots`, `forward_token`, `forward_prefill`, and `verify_weaver_tree_tokens`, while `sync_pending_gdn_commit()` drains `commit_stream` before `reset()`, `park_gdn_states_resting()`, `restore_gdn_states_resting()`, and `Drop`.
2. **Bounded Persistent-CTA + Cache-Streaming (`__ldcs` / `__stcs`) Kernel** (`kernels/include/qwen4/03_prefill_moe_and_multiseq.cuh`):
   - `q4_ms_gdn_ssm_commit_all_persist` (`REG:40 STACK:0 SHARED:9280 LOCAL:0`) partitions all `30 * C * 32` `(layer, slot, head)` tasks across `160` CTAs (`C <= 16`) or `220` CTAs (`C > 16`), leaving SM headroom for concurrent `DFlash 2` drafting while streaming `2–4 GB` of FP32 SSM state with `.cs` (evict-first) loads/stores so `DFlash 2` weights and KV stay hot in L2 cache.
   - Runtime toggles: `LEANSONIC_ASYNC_GDN_COMMIT=0` (serial baseline), `LEANSONIC_GDN_COMMIT_CTAS=<n>`.
3. **Latent Blackwell PDL Fix in Batched DFlash 2 Kernels** (`kernels/qwen4_dflash2_sm120.cu`):
   - Multi-stream concurrency surfaced missing `pdl_wait()` (`griddepcontrol.wait`) barriers in all 8 batched DFlash 2 kernels (`q4_df2_block_init_batch`, `q4_df2_conv2_quant_batch`, `q4_df2_conv2_post_batch`, `q4_df2_gemm_sk_batch`, `q4_df2_qk_prep_batch`, `q4_df2_attn_q8_batch`, `q4_df2_silu_quant_batch`, `q4_df2_pack_draft_norm`). Adding `pdl_wait()` restored exact `92.8%` acceptance across all concurrency levels.

## N = 5 Interleaved ABBA Results (`A = ASYNC=0`, `B = ASYNC=1`)

| Concurrency | Baseline Median (`ASYNC=0`) | Candidate Median (`ASYNC=1`) | Delta | ABBA Wins | Acceptance | 0-ULP Parity |
|---|---:|---:|---:|:---:|:---:|:---:|
| **`C = 8`** (`CTAS=160`) | `2,711.1 tok/s` (`752.4 ms`) | **`2,759.9 tok/s` (`739.2 ms`)** | **`+1.80%`** (`+48.8 tok/s`) | **`5 / 5`** | `92.8%` (`1760/1896`) | `100% 0-ULP` |
| **`C = 16`** (`CTAS=160`) | `3,568.2 tok/s` (`1,143.4 ms`) | **`3,664.4 tok/s` (`1,113.4 ms`)** | **`+2.70%`** (`+96.2 tok/s`) | **`5 / 5`** | `92.8%` (`3520/3792`) | `100% 0-ULP` |
| **`C = 32`** (`CTAS=220`) | `3,926.4 tok/s` (`2,078.2 ms`) | **`3,978.7 tok/s` (`2,050.9 ms`)** | **`+1.33%`** (`+52.3 tok/s`) | **`5 / 5`** | `92.8%` (`7040/7584`) | `100% 0-ULP` |

## Correctness, Sanitizer & Formal Verification

- **`0-ULP` SHA-256 Parity (`C = 4, 16, 32`, `gen = 128`, `--spec 7`)**:
  - `first_diff = None`, `logits_0ulp = true` across every slot
  - `tokens_sha256 = 22563b0cab2539f0be682292ee43d6a5364bed959981af5b0392313fd4c4a875`
  - `logits_sha256 = 9c28ef28ab6b38186917574ef1791fb63a588842fedb3d92b1fa4cd444a8bd8b`
- **`cuobjdump --dump-resource-usage` (`sm_120a`)**:
  - `q4_ms_gdn_ssm_commit_all_persist`: `REG:40 STACK:0 SHARED:9280 LOCAL:0`
- **`compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77`**: `0 errors` (`MULTISEQ CHECK PASS`)
- **`compute-sanitizer --tool racecheck`**: `0 hazards displayed (0 errors, 0 warnings)`
- **Lean 4 Proofs** (`spec/LeanSonic/Proofs/Qwen4Dflash2Qsa.lean`):
  - `q4_v2210_async_gdn_commit_kernels_sm120_valid`
  - `q4_async_gdn_commit_persist_bijection`
