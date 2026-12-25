# Dory2.0-4B Speculative Width Clamping (`#1490`) & Cold Uncacheable Long-Prompt Draft Prefill Skip (`#1491`)

**Date**: 2026-12-25  
**Model**: `NVIDIA-Nemotron-Labs-Dory2.0-4B-Q8_K_XL.gguf` (`4.00 GiB`, SoA-W8A8, BF16 prefill & KV, `PerLoop`, `K=4`, `d=1`, `chunk=4,096`, CUDA Graphs ON/OFF)  
**GPUs**:
- `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120`, PCI GPU 1)
- `NVIDIA RTX PRO 4500 32GB Blackwell` (`sm_120`, PCI GPU 0)

**Lean 4 SSOT**: [`spec/LeanSonic/Proofs/Dory2SpecWidthAndColdDraft1490_1491.lean`](../../spec/LeanSonic/Proofs/Dory2SpecWidthAndColdDraft1490_1491.lean) (`10,985` total Lean 4 theorems / `171` modules, `0 sorry`, `0` custom axioms, `0` faithfulness violations, `11` modularity warnings, `0` Gate 0 touches, `+0 B` extra resident VRAM, `0` new CUDA kernels).

---

## 1. Summary of Changes

### Issue `#1490` — Speculative Width Clamping (`R`, `H`, `T`) & Final-Token Bugfix
- **Root Cause Fixed**:
  1. **Dropped Final Token Bug (`ctx_rem == 0`)**: At `max_ctx = 8,192`, `P = 8,190`, `max_new = 2`, prefill finished at `pos = 8,190` and emitted token 1; legacy `ctx_rem = max_ctx.saturating_sub(pos + 2) = 0` exited early (`len = 1, stop = false`), whereas Solo (`pos + 2 <= max_ctx`) emits token 2 and advances to `pos = 8,191`.
  2. **Wasted `B=2` Verify + 64.16 MiB Rollback (`rem == 1`)**: At `P = 128`, `max_new = 2`, legacy `g = 1` drafted, verified 2 rows, truncated `emit_count = 1 < 2`, and always ran a 73-slot (`64.16 MiB` logical) D2D rollback.
  3. **Split-KV Tier Boundary Thrashing (`512 / 2048 / 8192`)**: At `P = 508`, `max_new = 32`, `γ = 4`, crossing `512` forced 4 consecutive Solo steps (`508..511`) instead of clamping `g = 3` (`Bcap = 4`) to advance all 4 tokens in 1 speculative round.
- **Lean 4 SSOT Implementation**:
  - `dory2_spec_bcap_1490_ir(rem, pos, max_ctx) = min(rem, max_ctx.saturating_sub(pos + 1), dory2_tier_rows_remaining_1490_ir(pos), 8)`.
  - `Bcap == 0` terminates (proved `↔ rem = 0 ∨ max_ctx ≤ pos + 1`, exact Solo parity); `Bcap == 1` flushes any deferred `#1478` catchup and runs 1-step Solo + `#1473` forbidden-ID reselect + headless `d`-loop draft bank sync; `Bcap >= 2` clamps `g <= Bcap - 1` BEFORE both `SuffixDrafter` and `loop_draft` proposals.
  - `dory2_dyn_gamma_can_observe_1490_ir` prevents clamped full-accepts from corrupting dynamic `γ`; `dory2_suffix_index_needed_1490_ir` skips dead `O(P)` Suffix indexing when `max_new <= 3`; post-stop rows skip `#1473` forbidden-ID reselection.

### Issue `#1491` — Skip 38-Layer Draft Cold Prefill on Uncacheable Long Prompts (`P > 16,384`) with `max_new ∈ {1, 2}`
- **Root Cause Fixed**:
  - For cold classification/scoring prompts (`P = 19,600 > 16,384`, `max_new ∈ {1, 2}`, `K = 4, d = 1`, no grammar/tools/thinking, greedy), `serve_dory2.rs` previously passed `use_spec = true` (`sync_draft_bank = true`), running `5 chunks × 38 draft layers = 190` unused `run_layer` calls even though at most 1 post-prefill token remains and `P > 16,384` is excluded from host `FullState`/`Input14` prefix caching.
- **Lean 4 SSOT Implementation**:
  - Shared `dory2_host_prefix_save_eligible_1491_ir(prompt_len)` (`<= 16,384`) governs BOTH `prefix_cache.rs` save registration and `serve_dory2.rs` eligibility.
  - `has_any_reusable_prefix_or_row7_1491` checks host `FullState` (`need_draft = false`), host `Input14`, and GPU `#1479` Row-7 resend BEFORE declaring cold.
  - `dory2_cold_long_short_out_skip_draft_1491_ir` sets `use_spec = false` for BOTH prefill (`sync_draft_bank = false`, `190 → 0` draft layers) and decode (`Solo`); Lean proves `dory2_row7_resend_save_eligible_1479` is `false` whenever `sync_draft = false`, guaranteeing zero unsynced draft reuse on immediate follow-up requests.

---

## 2. Correctness (`100% 0-ULP` Parity & 4-Tool Compute Sanitizer)

| Verification Check | RTX PRO 5000 72GB | RTX PRO 4500 32GB | Status |
| :--- | :--- | :--- | :--- |
| `#1490` Final-Token Bugfix (`P=8,190, ctx=8,192, max_new=2`, Graph ON & OFF) | Legacy A: `1 tok` → Mode B/C: **`2 tok == Solo`** (`pos=8191`, `0-ULP`) | Legacy A: `1 tok` → Mode B/C: **`2 tok == Solo`** (`pos=8191`, `0-ULP`) | **PASS** |
| `#1490` Boundary Parity (`P=128/508/511/2044/8188`, fixed & dyn `γ`, Graph ON & OFF) | `100% 0-ULP` (toks, stop, pos, next-tok & next FP32 logits) | `100% 0-ULP` (toks, stop, pos, next-tok & next FP32 logits) | **PASS** |
| `#1491` `P=19,600, max_new ∈ {1, 2}` Parity (`A == B == C == Solo`) | `0-ULP` first FP32 logits & outputs, `draft_layers: 190 → 0`, `row7_saved=false` | `0-ULP` first FP32 logits & outputs, `draft_layers: 190 → 0`, `row7_saved=false` | **PASS** |
| `#1491` Follow-Up Isolation (same & different `P=19,600`, `max_new=32`, `spec ON`) | `draft_reinit=190`, `0-ULP` toks & next-step FP32 logits | `draft_reinit=190`, `0-ULP` toks & next-step FP32 logits | **PASS** |
| Compute Sanitizer (`memcheck --padding 65536`, `synccheck`, `initcheck`, `racecheck`) | `memcheck`: `0 errors`, `synccheck`: `0 errors`, `racecheck` (`dory2_gqa3`/`dory2_argmax`): `0 hazards (0 errors)` | `initcheck`: `0 errors` | **PASS** |

---

## 3. Dual-Blackwell `N = 12` Interleaved ABBA Benchmarks (`168/168` Wins)

### Issue `#1490` (`ctx = 8,192`, `K = 4, d = 1`, `γ = 4`, Graph ON)

| Benchmark (`N = 12` ABBA) | Metric | RTX PRO 5000 72GB | RTX PRO 4500 32GB | Acceptance Target |
| :--- | :--- | :--- | :--- | :--- |
| **`P=128, max_new=2` (`A → B`)** | Post-1st-token ms | `13.396 → 11.549 ms` (**`+13.78%`**, **`12/12`**) | `18.318 → 15.825 ms` (**`+13.61%`**, **`12/12`**) | `>= 10%`, `>= 10/12`, `rb = 0` |
| **`P=128, max_new=2` Rollbacks** | Rollback count | `1 → 0` (`-64.16 MiB` D2D/req) | `1 → 0` (`-64.16 MiB` D2D/req) | `0` |
| **`P=508, max_new=32` (`B → C`)** | Decode ms | `149.68 → 114.38 ms` (**`+23.59%`**, **`12/12`**) | `203.95 → 157.15 ms` (**`+22.94%`**, **`12/12`**) | `>= 5%`, `>= 10/12` |
| **`P=508, max_new=32` Boundary Solo** | `B=1` steps (`wh`) | `4 → 0` (`[4,1,0,0,2,0,0,2] → [0,1,0,1,2,0,0,2]`) | `4 → 0` (`[4,1,0,0,2,0,0,2] → [0,1,0,1,2,0,0,2]`) | Tier clamp `g = 3` |
| **`P=128, max_new=512` (`A → C`)** | Decode median / p95 | `1145.62 → 1085.91 ms` (**`+5.21%`**, **`12/12`**) / p95 `1147.22 → 1087.43 ms` | `1569.98 → 1491.68 ms` (**`+4.99%`**, **`12/12`**) / p95 `1575.98 → 1496.14 ms` | Reg `<= 2%` (**improved!**) |

### Issue `#1491` (`ctx = 24,576`, `P = 19,600`, `K = 4, d = 1`, `chunk = 4,096`, Cold Empty Cache, Graph ON)

| Benchmark (`N = 12` ABBA) | Draft Layers | RTX PRO 5000 72GB (Prefill / E2E) | RTX PRO 4500 32GB (Prefill / E2E) | Acceptance Target |
| :--- | :--- | :--- | :--- | :--- |
| **`max_new=1`, `A → C`** | `190 → 0` | `4063.65 → 3116.26 ms` (**`+23.31%`**, **`12/12`**) | `5649.36 → 4328.32 ms` (**`+23.38%`**, **`12/12`**) | `>= 10%`, `>= 10/12` |
| **`max_new=1`, `B → C`** | `190 → 0` | `4085.33 → 3131.79 ms` (**`+23.34%`**, **`12/12`**) | `5677.14 → 4349.15 ms` (**`+23.39%`**, **`12/12`**) | `>= 10%`, `>= 10/12` |
| **`max_new=2`, `A → C`** | `190 → 0` | PF `4094.65 → 3137.35` (**`+23.38%`**) / E2E `4107.72 → 3147.42` (**`+23.38%`**, **`12/12`**) | PF `5669.97 → 4341.62` (**`+23.43%`**) / E2E `5687.68 → 4355.26` (**`+23.43%`**, **`12/12`**) | `>= 10%`, `>= 10/12` |
| **`max_new=2`, `B → C`** | `190 → 0` | PF `4095.93 → 3139.16` (**`+23.36%`**) / E2E `4106.00 → 3149.22` (**`+23.30%`**, **`12/12`**) | PF `5672.23 → 4344.89` (**`+23.40%`**) / E2E `5685.88 → 4358.54` (**`+23.34%`**, **`12/12`**) | `>= 10%`, `>= 10/12` |

---

## 4. Reproduction Command

```bash
DORY2_GGUF=./weights/dory2.0-4b-gguf/NVIDIA-Nemotron-Labs-Dory2.0-4B-Q8_K_XL.gguf \
DORY2_1490_MODE=full DORY2_1490_N=12 \
cargo test --release -p leansonic-core --lib \
  dory2_gpu::sol_bench::tests::gpu_1490_1491_dual_blackwell_verify_and_abba \
  -- --ignored --exact --nocapture
```
