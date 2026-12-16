# Issue `#1032`: Qwen4 History `<think></think>`, HTTP Worker Context Binding & `0-ULP` 64-Aligned Prefix Reuse

- **Date**: `2026-12-16`
- **GPU**: `NVIDIA RTX PRO 4500 Blackwell (32 GB, 82 SMs)`
- **Model**: `Qwen4-35B-A3B` NVFP4 (`PresetB-Q6Q8`, `FP16 KV`, `ctx = 8192`, `C = 1`, greedy `temp = 0`, `reasoning_effort = off`)
- **Lean 4 Verification**: `5,526` theorems across `68` modules (`0 sorry`, `0` custom axioms, `0` modularity warnings)
- **Memory Safety**: `compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77` — **`0 errors`**

---

## 1. Root-Cause Isolation (All 3 Issues + 4 Numerical Factors)

### 1.1 Historical `<think></think>` Mismatch vs Official `encoding_qwen4.py#L427-L443`
- Official `Qwen4ChatEncoder._render_assistant` always emits one tight structural `<think>...</think>` block at the start of every historical `assistant` turn (`<think></think>` when reasoning is empty, or `<think>{reasoning.strip()}</think>` when `reasoning_content` is present), regardless of `reasoning_effort` (`off` vs `high`) or presence of `tool_calls`.
- Previously `qwen_bpe.rs` omitted `<think></think>` on historical `assistant` turns, causing Turn 1 (`<|im_start|>assistant\n<think></think>`) and Turn 2 to diverge at the final 2 tokens of Turn 1 (`1,398/1,400`).
- **Fix (`qwen_bpe.rs`, `serving/mod.rs`)**:
  - Shared `push_qwen4_history_turn_segments` helper wired identically into both `encode_qwen4_chat_turns_structured` and `encode_qwen4_chat_turns_structured_cached` (with `reasoning_content` parsed from OpenAI `messages` and keyed in `PrefixTokenCache`).
  - All `user`, `tool`, `assistant.content`, and `assistant.reasoning_content` strings remain strictly isolated inside `PromptSegment::UntrustedText` (zero control-token injection).
- **Existing Client Impact**:
  - Prompt token count increases by `+2` tokens per historical `assistant` turn without reasoning (matching official `encoding_qwen4.py` and HuggingFace reference tokenization).
  - Clients that echo OpenAI `reasoning_content` on historical assistant messages now have it encoded structurally inside `<think>...</think>` (with untrusted text isolation); clients omitting `reasoning_content` receive tight `<think></think>`.

### 1.2 Fresh HTTP Worker Thread `CUDA error 201` (`CUDA_ERROR_INVALID_CONTEXT`)
- Reproduced 100% by spawning a fresh OS thread calling `prefill_slot_chunk` without `reset_slot`: `Err("CUDA error 201 in cuMemcpyDtoH(pf_argmax)")`.
- **Cause**: Only `reset_slot` / checkpoint save/restore called `self.ctx.bind_current()`, while `forward_prefill_impl`, `prefill_slot_chunk`, `prefill_slot`, `forward_token`, `set_allow_bitset`, `read_logits`, `spec_decode_step`, `spec_decode_step_guided`, `park_gdn_states_resting`, and `restore_gdn_states_resting` did not.
- **Fix**: Added `self.ctx.bind_current()?` at all `Qwen4GpuEngine` public GPU entry points and at the start of single-slot request handling in `leansonic-cli`.

### 1.3 Monolithic vs Split vs Strict Prefix Reuse vs Checkpoint Restore (`0-ULP` Diagnosis)
Measured on `NVIDIA RTX PRO 4500 Blackwell` (`248,320`-vocab target logits + `96` greedy decode tokens):

| Path vs Cold Monolithic (`b = 1200` / `64` / `128` / `4561`) | `max_abs` | `max_ulp` | `first_tok_diff` | Root Cause |
|---|---:|---:|---|---|
| `M_repeat_vs_M` (cold repeat) | `0.000000e0` | **`0`** | `None` | Deterministic baseline |
| `Short24_Split12+12` / `13+11` (`N < 32`, both `>= 3`) | `0.000000e0` | **`0`** | `None` | Pure FP32 sequential prefill (`b < 32`) |
| `Short128_Split64+64` (`K % 64 == 0`, both `>= 32`) | `0.000000e0` | **`0`** | `None` | Exact 64-token WY boundary |
| `Split(K=1024)` / `Split(K=floor64=1152)` (`suf >= 32`) | `0.000000e0` | **`0`** | `None` | Exact 64-token WY boundary |
| `CkptFP32(K=1024)` / `CkptFP32(K=floor64=1152)` | `0.000000e0` | **`0`** | `None` | **`ExactFp32` + 64-aligned WY boundary** |
| `4K_Split(K=4480)` / `4K_CkptFP32(K=4480)` (`N = 4561`, QSA sparse) | `0.000000e0` | **`0`** | `None` | **`ExactFp32` + 64-aligned WY + 4-block QSA** |
| `Short64_Split32+32` / `Short128_Split60+68, 65+63, 96+32` | `1.65..2.39` | non-zero | `None` | **Factor 1**: Split inside 64-token FP16 WY chunk (`q4_pack_f16x2(S)`) |
| `Short40_Split20+20` / `Split(K=N-16, suf=16)` | `2.14..6.86` | non-zero | `Some(4)` | **Factor 2**: Crossing `b >= 32` (WY-64 + W8A8/NVFP4) vs `b < 32` (seq FP32) |
| `Short64_TokByTok` / `Split_tokbytok` (post-decode live reuse) | `1.97..6.20` | non-zero | `Some(0)` | **Factor 3**: `forward_token` GEMV decode != `forward_prefill` batched GEMM |
| `CkptINT8(K=1024)` / `CkptINT8(K=floor64)` (`RestingInt8ValueAxis`) | `6.20..8.68` | non-zero | `Some(0)` | **Factor 4**: Default `FP16 KV` resting INT8 GDN quantization |

---

## 2. Lean 4 SSOT Architecture & Zero-Extra-Pass In-Prefill `K_64` Snapshot

- **Formalized in `spec/LeanSonic/Proofs/HadamardKvStickySlot.lean`** and emitted via `LowRustIR` (`crates/leansonic-core/src/generated_low_ir.rs`):
  - `qwen4_aligned_snap_pos_1032_ir(N)`: returns `0` for `N < 512`, otherwise `((N - 32) / 64) * 64` (proved `K_64 % 64 = 0`, `K_64 % 4 = 0`, `64 ≤ K_64`, `32 ≤ N - K_64 ≤ 95`).
  - `can_reuse_qwen4_prefix_zero_ulp_1032_ir(prompt_len, reuse_len, max_b, is_exact_fp32, has_decode_tokens)`: enforces strict prefix (`0 < reuse_len < prompt_len`), `ExactFp32`, zero post-decode GEMV contamination, and exact WY-64 + `max_b` chunk-regime parity. Every non-qualifying path **fails closed to cold recompute (`reuse_len = 0`)**.
- **Zero-Extra-Pass In-Prefill Snapshot (`qwen4_gpu/align64_snap_1032.rs`)**:
  - Uses existing `q4_pf_gdn_wy_scan_*` `chunk_base = (b_count >> 18) & 0xFFF` + `q4_pf_gdn_conv_commit` + `q4_pf_ple_conv_commit` (`0` CUDA kernel edits, `0` extra weight reads) to capture an async D2D `ExactFp32` snapshot at `K_64` during Turn 1's single prefill pass (`~0.11 ms`), drained D2H after Token 0 delivery.

---

## 3. Real Blackwell Verification & 6-Cycle Interleaved ABBA (`NVIDIA RTX PRO 4500 32 GB`)

### 3.1 `0-ULP` & Fresh Worker Thread Parity (`memcheck 0 errors`)
| Check | Target Logits `max_ulp` | Diff Elems / `248,320` | Greedy Tokens Match |
|---|---:|---:|---|
| `1K_WorkerThread_FollowUp_K64` (`1,344 / 1,424` reused) | **`0`** | **`0`** | **`96 / 96`** |
| `1K_WorkerThread_Resend_K64` (`1,344 / 1,390` reused) | **`0`** | **`0`** | **`4 / 4`** |
| `1K_FreshThread_LiveStrict_NoReset` (no `reset_slot`) | **`0`** | **`0`** | **`96 / 96`** |
| `4K_WorkerThread_FollowUp_K64` (`4,480 / 4,561` reused) | **`0`** | **`0`** | **`96 / 96`** |
| `4K_WorkerThread_Resend_K64` (`4,480 / 4,527` reused) | **`0`** | **`0`** | **`4 / 4`** |
| `4K_FreshThread_LiveStrict_NoReset` (no `reset_slot`) | **`0`** | **`0`** | **`96 / 96`** |

### 3.2 `6`-Cycle Interleaved `ABBA` (First Turn vs Follow-up vs Resend)
| Scenario | Prompt / Reused | Cold Baseline (Arm A) | `#1032` `0-ULP` Reuse (Arm B) | Speedup / Delta | ABBA Wins |
|---|---:|---:|---:|---:|---:|
| **`1K` First Turn (TTFT to Token 0)** | `1,390` tok | `83.80 ms` | `84.12 ms` | `+0.38%` (`+0.32 ms`) | Neutral |
| `1K` First Turn (Total incl. post-Token-0 D2H save) | `1,390` tok | `86.50 ms` | `90.89 ms` | `+5.06%` (`ExactFp32` vs `INT8` D2H) | Post-TTFT |
| **`1K` Follow-up (`0-ULP`)** | `1,344 / 1,424` (`94.4%`) | `87.21 ms` | **`34.17 ms`** | **`2.55×` (`-60.82%`)** | **`6 / 6`** |
| **`1K` Resend (`0-ULP`)** | `1,344 / 1,390` (`96.7%`) | `83.34 ms` | **`30.77 ms`** | **`2.71×` (`-63.08%`)** | **`6 / 6`** |
| **`4K+` First Turn (TTFT to Token 0)** | `4,527` tok | `281.53 ms` | `282.11 ms` | `+0.20%` (`+0.58 ms`) | Neutral |
| `4K+` First Turn (Total incl. post-Token-0 D2H save) | `4,527` tok | `283.78 ms` | `288.16 ms` | `+1.54%` (`ExactFp32` vs `INT8` D2H) | Post-TTFT |
| **`4K+` Follow-up (`0-ULP`)** | `4,480 / 4,561` (`98.2%`) | `284.71 ms` | **`36.43 ms`** | **`7.81×` (`-87.20%`)** | **`6 / 6`** |
| **`4K+` Resend (`0-ULP`)** | `4,480 / 4,527` (`99.0%`) | `282.31 ms` | **`33.26 ms`** | **`8.49×` (`-88.22%`)** | **`6 / 6`** |
