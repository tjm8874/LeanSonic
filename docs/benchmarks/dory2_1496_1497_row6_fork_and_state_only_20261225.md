# Dory2.0-4B GPU Row-6 Chunk-Boundary Fork Cache (`#1496`) & Layer-50 GDP State-Only Early-Stop (`#1497`)

**Date**: 2026-12-25  
**Model**: `NVIDIA-Nemotron-Labs-Dory2.0-4B-Q8_K_XL.gguf` (`4.00 GiB`, SoA-W8A8, BF16 prefill & KV, `PerLoop`, `K=4`, `d=1`, `chunk=4,096`, `γ=4`, `ctx=24,576`, CUDA Graphs ON/OFF)  
**GPUs**:
- `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120`, PCI GPU 1)
- `NVIDIA RTX PRO 4500 32GB Blackwell` (`sm_120`, PCI GPU 0)

**Lean 4 SSOT**: [`spec/LeanSonic/Proofs/Dory2Row6ForkAndStateOnly1496_1497.lean`](../../spec/LeanSonic/Proofs/Dory2Row6ForkAndStateOnly1496_1497.lean) (`11,010` total Lean 4 theorems / `172` modules, `0 sorry`, `0` custom axioms, `0` faithfulness violations, `11` modularity warnings, `0` Gate 0 touches, `+0 B` extra resident VRAM, `0` new CUDA kernels).

---

## 1. Summary of Changes

### Issue `#1496` — GPU Row-6 Chunk-Boundary Long-Prompt Fork Cache (`+0 B` VRAM)
- **Mechanism**:
  - During cold prefill of `P > 16,384` prompts (`K=4, d=1, PerLoop, BF16, sync_draft=true, !need_first_logits`), saves all `73` active GDP/Conv slots (`64.16 MiB` D2D on the same stream, `+0 B` extra VRAM, `0` host KV copy) into **Row 6** of `verify_gdp_hist`/`verify_conv_hist` at chunk boundary `C = W * floor((P - 1) / W)` (`C = 16,384` for `P ∈ [16,385, 20,480]` at `W = 4,096`).
  - Atomically publishes **Row 7** (`P`) and **Row 6** (`C`) under ONE updated `buffer_gen` with distinct `snapshot_id`s only after end-of-prompt `sync_compute()` succeeds.
  - On follow-up questions over the same `16,384`-token prefix with a different tail (`A → B → B → A`), Row 6 restores `pos = C` (`5 → 1` chunks, `19,600 → 3,216` tokens, `-83.59%` prefill work), publishes fresh Row 7 for `B`, and preserves Row 6 at `C`.
- **Fail-Closed Isolation**:
  - `dory2_hist_write_preserves_row6_1496_ir` preserves Row 6 across normal `g = 4` (`[0, 4)`), fused `#1478` `g = 4` (`[0, 5)`), and `g = 6` (`[0, 6)`), and invalidates **ONLY Row 6** (preserving Row 7!) whenever `g = 7` Suffix writes `[0, 7)` — without restricting speculative width.
  - `dory2_row6_kv_write_preserves_1496_ir` preserves Row 6 on writes at `pos >= C` and invalidates on any write `< C`, config change, `reset`, or save failure.
  - Wired into `serve_dory2.rs` (`est_cached` and `#1491` `has_any_reusable_prefix_or_row7_1491`) and strictly yields to any host `FullState` candidate `>= C`.

### Issue `#1497` — State-Only Early-Stop at Layer 50 GDP State Write (`86.0625 MiB` / call)
- **Mechanism**:
  - Verified at model load that `layers.len() == 52`, `layers[50]` is `Dory2Mixer::Gdp`, and `layers[51]` is `Dory2Mixer::Mlp`.
  - Explicit opt-in `state_only: bool` (`run_recurrent_and_output_dev_ex`, default `false`!) enabled ONLY on pure state-update calls: non-final target prefill chunks (`!is_last`), all draft prefill chunks, `Input14` restore (`!is_last` target + draft), Suffix verify draft sync, standalone catchup, and boundary Solo draft sync.
  - Under Mode `C` (default ON, `dory2_state_only_tail_mode_1497_ir == 2`), Layer 50 executes RMSNorm, Q/K/V/Z/A/B, Conv1d, and GDP recurrence (both direct-hist and WY FP32 state writes) in exact order, invalidates `cuBLASLt` `X` scratch metadata, and stops before Layer-50 gated RMSNorm + `o_proj` (`3,072²`) and Layer-51 MLP (`2 × 3,072 × 12,288`), skipping `84,934,656` Q8_0 parameters (`86.0625 MiB`) per call (`9 × 3 = 27` projections on `P = 19,600` prefill).
  - External `state_s_buf` readers (notably `#1484` sparse masked LM head in both Graph and eager paths) keep `state_only = false` and are formally guaranteed full compute (`mode = 0`).

---

## 2. Correctness (`100% 0-ULP` Parity, Collision Audit & 4-Tool Compute Sanitizer)

| Verification Check | RTX PRO 5000 72GB | RTX PRO 4500 32GB | Status |
| :--- | :--- | :--- | :--- |
| `#1497` `#1484` Sparse Masked LM Head Regression (`Mode 0 == Mode 2`) | `len=20`, `0-ULP` EXACT | `len=20`, `0-ULP` EXACT | **PASS** |
| `#1497` Parity (`P=19,600->128` Graph ON/OFF, `P=4,096` WY OFF, `P=508` Suffix) | `skips=9×3` / `1×3`, `100% 0-ULP` (first/next FP32 logits & toks) | `skips=9×3` / `1×3`, `100% 0-ULP` (first/next FP32 logits & toks) | **PASS** |
| `#1496` `A → B → B → A` (`P=19,600`, `C=16,384`, `128` gen, Graph ON & OFF) | `r6_saves=1, r6_hits=2, r7_hits=1, inv_hist=0`, `100% 0-ULP` | `r6_saves=1, r6_hits=2, r7_hits=1, inv_hist=0`, `100% 0-ULP` | **PASS** |
| `#1496` Edges (`P=16,385`, `P=20,480`, `C-1` miss, `g=7` collision, forced save fail) | `P=16,385/20,480 0-ULP`, `C-1=miss`, `g=7=(r6_inv,r7_ok)`, `fail=closed` | `P=16,385/20,480 0-ULP`, `C-1=miss`, `g=7=(r6_inv,r7_ok)`, `fail=closed` | **PASS** |
| `#1496` 4-Workload Real `g=7` Collision Audit (`128` gen, Suffix ON) | Repetitive: `g7=15, r6_inv=1, r7_ok=true` | `creative_fable`/`eng_log_qa`: `g7=0` (**Row-6 survived** `2/4`); `science_prose` (`g7=1`) & `repetitive_doc` (`g7=15`): **fail-closed `r6_inv=1`, `r7_ok=true` (`4/4`)** | **PASS** |
| 4-Tool Compute Sanitizer (`P=19,600` Row-6 fork + Row-7 + Layer-50 + `#1484`) | `memcheck --padding 65536`: `0`, `synccheck`: `0`, `initcheck`: `0`, `racecheck`: `0 hazards (0 errors)` | Verified via shared `sm_120` kernel binary | **PASS** |

---

## 3. Dual-Blackwell `N = 12` Interleaved ABBA Benchmarks (`96/96` Wins)

### Issue `#1497` (`P = 19,600 → 128`, `K = 4, d = 1`, `chunk = 4,096`, `sync ON`, `skips = 9 × 3`)

| Benchmark (`N = 12` ABBA) | Metric | RTX PRO 5000 72GB | RTX PRO 4500 32GB | Target |
| :--- | :--- | :--- | :--- | :--- |
| **`A (Full) → C (Stop GDP50)`** | Prefill median | `4037.92 → 3997.57 ms` (**`+1.00%`**, **`12/12`**) | `5624.77 → 5563.90 ms` (**`+1.08%`**, **`12/12`**) | `>= 1%`, `>= 10/12` |
| **`A (Full) → C (Stop GDP50)`** | E2E (`128` gen) | `4403.41 → 4361.10 ms` (**`+0.96%`**) | `6155.07 → 6091.50 ms` (**`+1.03%`**) | Improved |
| **`B (Skip MLP51) → C (Stop GDP50)`** | Prefill median | `4054.83 → 4050.15 ms` (**`+0.12%`**, **`12/12`**) | `5629.35 → 5621.69 ms` (**`+0.14%`**, **`12/12`**) | `C < B` |
| **`B (Skip MLP51) → C (Stop GDP50)`** | E2E (`128` gen) | `4422.31 → 4416.48 ms` (**`+0.13%`**) | `6161.81 → 6152.56 ms` (**`+0.15%`**) | `C < B` |

### Issue `#1496` (`P = 19,600`, `C = 16,384`, `128` gen, `A` = Row-7 Only vs `B` = Row-6 + Row-7)

| Benchmark (`N = 12` ABBA) | Metric | RTX PRO 5000 72GB | RTX PRO 4500 32GB | Target |
| :--- | :--- | :--- | :--- | :--- |
| **Fork `B` TTFT (`5 → 1` chunks)** | First-token ms | `4062.20 → 747.70 ms` (**`+81.59%`, `5.43×`, `12/12`**) | `5625.46 → 1010.51 ms` (**`+82.04%`, `5.57×`, `12/12`**) | `>= 60%`, `>= 10/12` |
| **Fork `B` 128-tok E2E** | Total E2E ms | `5274.75 → 1960.17 ms` (**`+62.84%`, `2.69×`, `12/12`**) | `7023.61 → 2408.61 ms` (**`+65.71%`, `2.92×`, `12/12`**) | `>= 40%`, `>= 10/12` |
| **Cold `A` E2E Overhead** | Cold `A` E2E ms | `4498.33 → 4499.46 ms` (`-0.02%`) | `7442.47 → 7442.54 ms` (`-0.00%`) | `<= 2%` |
| **Row-7 Exact Resend E2E** | Resend `B` E2E ms | `1212.37 → 1212.15 ms` (`+0.02%`) | `1398.20 → 1398.22 ms` (`-0.00%`) | `<= 2%` |
| **Post-Warm VRAM Delta** | Extra GPU VRAM | **`0 B`** | **`0 B`** | `0 B` |

---

## 4. Reproduction Command

```bash
DORY2_GGUF=./weights/dory2.0-4b-gguf/NVIDIA-Nemotron-Labs-Dory2.0-4B-Q8_K_XL.gguf \
DORY2_1496_MODE=full DORY2_1496_N=12 \
cargo test --release -p leansonic-core --lib \
  dory2_gpu::sol_bench::tests::gpu_1496_1497_dual_blackwell_verify_and_abba \
  -- --ignored --exact --nocapture
```
