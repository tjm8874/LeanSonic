# Issue `#1398` Dual-GPU Receipt: NemoChonk Non-Graph Long-Context Greedy `CertHead` (`pos >= 2048` / `--no-graph` / MTP Solo Fallback, `2026-12-23`)

## 1. Summary

- **Root Cause Fixed**: `NemoChonkGpuEngine::record_single_token_on_stream` previously gated `CertHead` on `use_dev_state && self.cert_head_enabled`. Because CUDA Graph capture only applies for `pos < 2048` (`nc_decode_graph_eligible_1387_ir`), all resident `C=1` greedy steps at `pos >= 2048` (plus `--no-graph` and `BF16 KV` MTP solo fallback at `pos >= 2045`) passed `use_dev_state = false` and unnecessarily fell back to full 262K BF16/MXFP8 GEMV (`1,536 MiB` / `792 MiB`) even when the caller only consumed the greedy token ID.
- **Minimal Architectural Decoupling**:
  - Kept `use_dev_state = false` for `pos >= 2048` so the long-context DSA Top-2048 indexer remains 100% intact.
  - Separated output projection mode (`NcOutputProjMode`: `None = 0`, `GreedyIdOnly = 1`, `FullLogits = 2`) in Lean 4 SSOT (`spec/LeanSonic/Proofs/NemoChonkLongCertHead1398.lean`) and emitted `nc_cert_head_single_token_eligible_1398_ir`, `nc_logits_valid_after_single_step_1398_ir`, and `nc_cert_head_uses_dev_pos_1398_ir` to `generated_low_ir.rs`.
  - Routed internal greedy ID-only callers (`decode_streaming` outside CUDA Graph and `decode_mtp_streaming` solo fallback) through `forward_token_greedy_id_only` with `d_pos_dev_ptr = 0` (host alone advances `self.pos += 1`), while preserving `FullLogits` for public `forward_token(_, true)`, prefill, grammar, and logprobs.
  - Added fail-closed `logits_valid` guards on `read_logits()`, `read_argmax_block_vals()`, and `grammar_masked_argmax_u64()` (`0` stale reads).
  - Updated startup telemetry to report the actual `output_weight.format_label()` (`bf16`/`mxfp8`/`nvfp4`), exact `output_weight.vram_bytes()`, and `cert_head_active()` (distinguishing `dense_cfg=mxfp8` with BF16 head from genuine `nvfp4_fp8head` with `830,472,192 B` MXFP8 head).
  - **Bonus P0 Offload Fix Caught by Control Test**: Fixed `NemoChonkClusterSsot1387.lean::ncNumExperts1387` (`64 -> LeanSonic.Proofs.NemoChonk.ncNumExperts = 512`) so `nc_offload_all_resident_1387_ir` restores 32 GB (`PRO 4500`) & 16 GB (`RTX 5070 Ti`) offload loading cleanly, backed by a Real Red->Green regression assertion.
- **Runtime Toggle**: `LEANSONIC_NC_NON_GRAPH_CERT_HEAD=1` (**Default ON** — exceeded `+3%` & `5/6` criteria by `3.4×` on BF16 and `1.4×` on genuine MXFP8 head; `=0` keeps the exact same resident CertHead loaded and disables only the non-graph ID-only route for same-binary ABBA).
- **Extra VRAM**: **`+0 B`** (`vram_AB_delta = +0 B` measured across all arms; reuses existing `453.1 MiB` CertHead proxy table).

---

## 2. Gate 1 & Gate 3/5 Verification (Lean 4 Proofs, `0-ULP`, `compute-sanitizer`)

- **Lean 4 SSOT**: `spec/LeanSonic/Proofs/NemoChonkLongCertHead1398.lean` (10 constructive theorems, `0 sorry`, `0` custom axioms) + `spec/LeanSonic/Proofs/NemoChonkClusterSsot1387.lean` (`ncNumExperts1387 = LeanSonic.Proofs.NemoChonk.ncNumExperts = 512`).
- **Exhaustive CPU Unit Verification (`test_1398_cert_head_long_context_ir_and_state_invariants`)**:
  - Exhaustive truth table over `(resident, cert_head_enabled, proj_mode, use_dev_state, allow_non_graph)` and `logits_valid` transitions.
  - Verified all `1,024,128` steps across `P = 1..=8064` (`gen = 128`) match `clamp(P + 127 - 2048, 0, 127)`.
  - Verified `!nc_offload_all_resident_1387_ir(64)`, `!nc_offload_all_resident_1387_ir(291)`, `!nc_offload_all_resident_1387_ir(511)`, and `nc_offload_all_resident_1387_ir(512)`.
- **Real-Weights Blackwell `0-ULP` & Edge Verification (`RTX PRO 5000 72 GB`)**:
  - **Step-by-step exactness (`P=2050`, 16 steps)**: `100%` exact token IDs, `100%` exact winner FP32 score bits (`d_final_best[0]` vs full-vocab `logits_f32[id]`), `100%` identical 32L GDP recurrent & conv state snapshots, `0` stale `read_logits` / `read_argmax_block_vals` / `grammar_masked_argmax_u64` reads (fail-closed `Err`), and `100%` `0-ULP` 262,144-vocab logits immediately after switching back to `forward_token(_, true)`.
  - **`1,024`-step long-context boundary crossing (`P=2000 -> 3024`, `g_ch=48, ng_ch=975, fv=0`)**: **`0` mismatches** vs full-vocab reference, identical `pos`, exact **forced overflow (`fault_mode=7`)** fallback across 64 boundary-crossing steps, and exact mid-stream **cancel** at step 60.
- **3-Tool `compute-sanitizer` (`RTX PRO 5000 72 GB`, `P=2044 gen=12` boundary crossing + forced overflow + stale logits guard + grammar switch)**:
  - `compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77`: **`ERROR SUMMARY: 0 errors`**
  - `compute-sanitizer --tool racecheck --kernel-name kns=nc_cert_head --error-exitcode 77`: **`RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)`**
  - `compute-sanitizer --tool synccheck --kernel-name kns=nc_cert_head --error-exitcode 77`: **`ERROR SUMMARY: 0 errors`**

---

## 3. Gate 4: Physical Blackwell Interleaved ABBA Results

Hardware: `NVIDIA RTX PRO 5000 72GB Blackwell` (full On-VRAM resident) and `NVIDIA RTX PRO 4500 Blackwell` (`32 GB`, Clock-LFU offload `291/512` slots/layer).
Same binary with identical resident CertHead in both arms; toggling **only** `cert_head_non_graph_enabled` (`A = false`, `B = true`) from the identical post-prefill state (`snapAA` verified `0-ULP` & `<= 0.02%` noise).

### 3a. Primary & Boundary Matrix — `RTX PRO 5000 72 GB`, `BF16` (`output_weight=bf16`, `1,610,612,736 B`), `INT8 KV`, `--spec 0`, `ctx=8192`

| Case | `P` | Graph | Arm A (`tok/s`) | Arm B (`tok/s`) | Gain (Wins) | `p95` ITL (`A → B` ms) | TTFT (`A → B` ms) | Counters `B (g, ng, full)` | VRAM `A→B` | `0-ULP` |
|---|---:|:---:|---:|---:|---:|---:|---:|---|---:|:---:|
| **Primary (`N=6`)** | `4096` | ON | `109.85` | **`121.09`** | **`+10.24%` (`6/6`)** | `9.186 → 8.292` (**`-9.73%`**) | `456.88 → 456.75` (`-0.03%`) | `(0, 127, 0)` | **`+0 B`** | **EXACT** |
| Primary (Run 1, `N=6`) | `4096` | ON | `109.88` | **`120.92`** | **`+10.05%` (`6/6`)** | `9.184 → 8.303` (**`-9.59%`**) | `455.01 → 456.72` (`+0.38%`) | `(0, 127, 0)` | **`+0 B`** | **EXACT** |
| Boundary (`N=3`) | `127` | ON | `128.04` | `128.03` | `-0.01%` (`1/3`) | `7.866 → 7.870` (`+0.05%`) | `80.82 → 80.89` (`+0.09%`) | `(127, 0, 0)` | `+0 B` | **EXACT** |
| Boundary (`N=3`) | `1921` | ON | `126.76` | `126.76` | `+0.00%` (`2/3`) | `7.919 → 7.923` (`+0.05%`) | `217.38 → 216.83` (`-0.26%`) | `(127, 0, 0)` | `+0 B` | **EXACT** |
| Boundary (`N=3`) | `1922` | ON | `126.14` | **`126.27`** | **`+0.10%` (`3/3`)** | `9.599 → 9.597` (`-0.03%`) | `218.24 → 218.47` (`+0.11%`) | `(126, 1, 0)` | `+0 B` | **EXACT** |
| Boundary (`N=3`) | `2047` | ON | `109.90` | **`120.64`** | **`+9.77%` (`3/3`)** | `9.179 → 9.613`* | `227.26 → 226.71` (`-0.24%`) | `(1, 126, 0)` | `+0 B` | **EXACT** |
| Boundary (`N=3`) | `2048` | ON | `109.93` | **`120.00`** | **`+9.16%` (`3/3`)** | `9.178 → 9.982`* | `228.13 → 226.74` (`-0.61%`) | `(0, 127, 0)` | `+0 B` | **EXACT** |
| Boundary (`N=3`) | `7936` | ON | `109.65` | **`119.48`** | **`+8.96%` (`3/3`)** | `9.202 → 10.005`* | `916.28 → 913.68` (`-0.28%`) | `(0, 127, 0)` | `+0 B` | **EXACT** |
| **No-Graph (`N=6`)** | `127` | OFF | `113.75` | **`125.81`** | **`+10.60%` (`6/6`)** | `8.874 → 7.993` (**`-9.92%`**) | `83.79 → 81.69` (`-2.51%`) | `(0, 127, 0)` | `+0 B` | **EXACT** |
| **No-Graph (`N=3`)** | `4096` | OFF | `109.81` | **`121.03`** | **`+10.22%` (`3/3`)** | `9.189 → 8.291` (**`-9.77%`**) | `466.58 → 464.81` (`-0.38%`) | `(0, 127, 0)` | `+0 B` | **EXACT** |

*\*Note: On synthetic random token prompts (`P=2047/2048/7936`), ~5% of high-entropy random steps exceed `16,384` suspects and invoke the exact full-vocab overflow fallback (`~9.9 ms`), placing the 95th-percentile step on a fallback step while median throughput still increases `+8.96%..+9.77%`. On `P=4096` and `NOGRAPH`, `p95` ITL drops `-9.59%..-9.92%`.*

### 3b. Effective `MXFP8` Output Head (`nvfp4_fp8head`, `output_weight=mxfp8`, `830,472,192 B`), MTP Fallback (`BF16 KV` & `INT8 KV`), and Unchanged Controls

| Configuration | GPU | `P` | Arm A (`tok/s`) | Arm B (`tok/s`) | Gain (Wins) | `p95` ITL / Notes | Counters `B (g, ng, full)` | VRAM `A→B` | `0-ULP` |
|---|---|---:|---:|---:|---:|---|---|---:|:---:|
| **Effective MXFP8 Head (`nvfp4_fp8head`)** | `PRO 5000` | `4096` | `210.06` | **`218.90`** | **`+4.21%` (`6/6`)** | `p95 4.809→4.553 ms` (**`-5.33%`**) | `(0, 127, 0)` | **`+0 B`** | **EXACT** |
| **MTP Solo Fallback (`BF16 KV`)** | `PRO 5000` | `2044` | `107.97` | **`118.38`** | **`+9.64%` (`6/6`)** | `1` MTP + `126` solo fallback | `(0, 126, 0)` | **`+0 B`** | **EXACT** |
| **MTP Solo Fallback (`BF16 KV`)** | `PRO 5000` | `2045` | `108.62` | **`119.84`** | **`+10.33%` (`6/6`)** | `127` solo fallback | `(0, 127, 0)` | **`+0 B`** | **EXACT** |
| **MTP Solo Fallback (`BF16 KV`)** | `PRO 5000` | `4096` | `108.01` | **`118.52`** | **`+9.73%` (`6/6`)** | `127` solo fallback | `(0, 127, 0)` | **`+0 B`** | **EXACT** |
| **MTP Normal (`INT8 KV`, control)** | `PRO 5000` | `4096` | `516.04` | `516.09` | `+0.01%` (`4/6`) | Normal MTP verify unaffected | `(0, 0, 0)` | **`+0 B`** | **EXACT** |
| **NVFP4 Head Control (`cert_head=false`)** | `PRO 5000` | `4096` | `224.59` | `224.58` | `-0.01%` (`2/3`) | `output_weight=nvfp4` (`454 MB`) | `(0, 0, 127)` | **`+0 B`** | **EXACT** |
| **32 GB Offload Control (`291/512` slots)** | `PRO 4500` | `4096` | `166.12` | `166.18` | `+0.04%` (`2/3`) | `p95 6.090→6.091 ms` (`+0.00%`) | `(0, 0, 127)` | **`+0 B`** | **EXACT** |

---

## 4. 1-Command Reproduction

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
  LEANSONIC_CTX=8192 LEANSONIC_NC_KV_INT8=1 LEANSONIC_NC_DENSE_QUANT=bf16 \
  NC_1398_SUITE=full NC_1398_PAIRS=6 \
  cargo test --release -p leansonic-core --lib nemochonk_gpu::tests::bench_1398_nc_long_cert_head_0ulp_and_abba -- --ignored --exact --nocapture
```
