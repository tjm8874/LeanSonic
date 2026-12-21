# Issue `#1311` Receipt: `Muse-Glimmer-1.5-30B-NVFP4` Greedy Pattern Extrapolation + Wide Verify (`B=32..64`), `DFlash-2` Draft Bypass & Shared KV Ring-Offset Prefetch (`2026-12-21`)

## 1. Summary

- **Hardware**: `NVIDIA RTX PRO 4500 Blackwell` (`32 GiB`, `82 SMs`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`, resident `52/52` layers `14.67 GiB` + `5L DFlash-2` `1.75 GiB`, `max_ctx=4096`, `cuBLASLt NVFP4` enabled).
- **Lean 4 SSOT (`spec/LeanSonic/Proofs/MuseGlimmerSsot1236.lean`)**:
  - Added `MG_WIDE_VERIFY_MAX_B_1311_SSOT = 64`, `MG_WIDE_VERIFY_BUCKETS_1311_SSOT = 6`, and 3 `LowRustIR` functions (`mg_greedy_wide_verify_cap_1311_ir`, `mg_wide_verify_bucket_width_1311_ir`, `mg_should_skip_next_df2_draft_1311_ir`) with 5 universal soundness proofs (`8,480` Lean 4 theorems, `0 sorry`, `0` custom axioms).
- **Runtime & CUDA Changes**:
  - **Greedy Pattern Extrapolation + Periodic Wrap-Around Suffix Copy (`crates/leansonic-core/src/muse_glimmer_gpu/mod.rs`, `pattern_extrap.rs`)**: Connects `pattern_extrap::extrapolate_pattern_tokens` (`Repeat` / `PeriodicCycle` / `ConstantStep` / `PeriodicStep`) and `pattern_extrap::extrapolate_verbatim_suffix_tokens` (`match_len >= 20`, wrap-around periodic continuation up to `63` tokens, zero cross-model dependency) into `decode_dflash2_n` and `decode_streaming_until`.
  - **Wide Verify CUDA Graphs (`B ∈ {2, 4, 8, 16, 32, 64}`) & Zero-Extra-Logits VRAM (`+384 B` total)**: Expands `verify_graphs` to `6` buckets, pre-warms `n_tune = 32` alongside `48, 64` for `cuBLASLt`, and chunks `lm_head` + `argmax` in `16`-row tiles over `[64, 6656] FP16` `norm_buf` into the existing `16`-row `verify_logits` buffer (`+0 MiB` VRAM).
  - **Full-Accept `DFlash-2` Draft Skip**: When `mg_should_skip_next_df2_draft_1311_ir` approves, skips the 5-layer `df2.draft_block_fused` pass completely and runs wide verify directly, while keeping `df2.commit_context_taps_fused` synced so fallback to `DFlash-2` on non-periodic tokens has `0%` degradation.
  - **Shared KV Ring-Offset Prefetch (`kernels/muse_glimmer_sm120.cu`)**: Precomputes `t_abs % cache_cap` + `kv_off` once per `64`-row tile in `mg_gqa16_flash_attn_prefill_tc` and `mg_gqa16_splitkv_part_tc`, reusing exact offsets for both `sm_k` and `sm_v` (`STACK: 0`, `LOCAL: 0`, `0` odd-UR `LDGSTS`).
- **Clean-room attribution**: Recorded `jesdga95/basalt` (MIT License, PR `#3855`) in `CREDITS.md`.

## 2. Same-Binary Interleaved ABBA Results (`N = 6` Rounds = `12` Samples/Arm, `n_gen = 256`)

| Workload (`n_gen = 256`) | Arm A (`DFlash-2` `B<=16`) | Arm B (`#1311` Wide Verify `B<=64` + Skip DF2) | Delta | ABBA Wins | `tok/cyc` (`A → B`) | `skip_df2` | `0-ULP` Parity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Structured JSON (Periodic)** | `622.82 tok/s` | **`1,108.97 tok/s`** | **`+78.06%`** | **`6 / 6`** | `16.00 → 28.44` | `5 / 9` | **PASS (`256/256`)** |
| **Verbatim Config Copy (YAML)** | `620.31 tok/s` | **`1,113.92 tok/s`** | **`+79.57%`** | **`6 / 6`** | `16.00 → 28.44` | `4 / 9` | **PASS (`256/256`)** |
| **Structured JSON (Incrementing ID)** | `621.55 tok/s` | **`701.26 tok/s`** | **`+12.82%`** | **`6 / 6`** | `16.00 → 18.29` | `3 / 14` | **PASS (`256/256`)** |
| **Conversation** | `95.19 tok/s` | `95.18 tok/s` | `-0.01%` | `0 / 6` | `2.46 → 2.46` | `0 / 104` | **PASS (`256/256`)** |
| **Prose** | `78.94 tok/s` | `78.94 tok/s` | `0.00%` | `2 / 6` | `2.05 → 2.05` | `0 / 125` | **PASS (`256/256`)** |

## 3. Correctness, Memory & SASS Verification

- **SASS Resource Audit (`nvcc -O3 -arch=sm_120a -cubin`)**:
  - `mg_gqa16_splitkv_part_tc`: `REG:214 STACK:0 SHARED:33792 LOCAL:0` (`0` `STL`/`LDL`, `0` odd-UR `LDGSTS`).
  - `mg_gqa16_flash_attn_prefill_tc`: `REG:222 STACK:0 SHARED:33792 LOCAL:0` (`0` `STL`/`LDL`, `0` odd-UR `LDGSTS`).
- **CUDA Sanitizer**:
  - `MG_1311_SANITIZER=1 MG_1311_NGEN=128 compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77` → **`ERROR SUMMARY: 0 errors`** (`Structured JSON Periodic` `skip_df2=3/7` + `Incrementing ID` `skip_df2=2/6`, `0-ULP PASS`).
- **Reproduction Command**:
  ```bash
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
    cargo test --release -p leansonic-core --lib \
    muse_glimmer_gpu::tests::mg_1311_gpu_wide_verify_0ulp_and_abba \
    -- --ignored --nocapture --test-threads=1
  ```
