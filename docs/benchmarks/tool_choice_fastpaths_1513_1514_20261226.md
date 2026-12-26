# NemoChonk (`#1513`) & Dory2 (`#1514`) Tool-Choice Fast Paths — Dual-Blackwell Receipt (`2026-12-26`)

## Summary

- **Lean 4 Formal SSOT**: `spec/LeanSonic/Proofs/ToolChoiceFastPaths1513_1514.lean` (`11,220` theorems across `182` modules, `0 sorry`, `0` custom axioms, `0` faithfulness violations, `11` modularity warnings).
- **Hardware**: Dual NVIDIA Blackwell GPUs (`NVIDIA RTX PRO 5000 72GB Blackwell` + `NVIDIA RTX PRO 4500 Blackwell` 32 GB), zero-noise sequential execution.
- **Additional Resident GPU VRAM**: **`+0 B`** on both `#1513` and `#1514` (`VRAM delta = +0 B` verified post-warmup on both GPUs).
- **Correctness (`Gate 3`)**: `100% 0-ULP` token & next-dense-logit parity across all arms (`A == B == C`), plus exhaustive `262,144`-ID tile packing & `red_green_1513` / `red_green_1514` CPU regression tests.
- **Memory & Concurrency Safety (`Gate 5`)**: `compute-sanitizer` `memcheck --padding 65536`, `synccheck`, and `initcheck` **`0 errors`** on both `#1513` and `#1514`.

---

## 1. Issue `#1513` — NemoChonk (`Mistral-5-Nano-95B-A7B`) Tool-Choice Fast Paths

- **Weights**: `nemochonk-nano-95b-a7b-preview` (`LEANSONIC_NC_DENSE_QUANT=nvfp4`, `LEANSONIC_NC_KV_INT8=1`, `output_nvfp4=true`).
- **Arm A (Baseline)**: `forward_token(_, true)` + full `1 MiB` `read_logits()` every forced step.
- **Arm B (`mode 0`, `!forbid_thinking`)**: `1 KiB` `block_vals[256]` readback + `#1368` exponent guard (`nc_tool_force_mode0_eligible_1513_ir`).
- **Arm C (`mode 2/4`, single forced token)**: Direct `O(1)` 1-tile `NcSparseTileArg1422` (`tool_force_single_tile_1513`) + `forward_token(_, false)` + 1-tile sparse NVFP4 projection (`8 B` D2H/step).
- **Keep-or-Revert Decision**: **KEEP Arm B + Arm C Default ON** on both Resident (`PRO 5000`) and Offload (`PRO 4500`) — every arm exceeded its acceptance threshold (`>= +2%` decode & `>= 95%` D2H drop for Arm B; `>= 5%` named-span drop for Arm C) with **`12/12` wins** on both GPUs and **`+0 B`** VRAM.

| GPU / Config | Benchmark (`N=12` ABBA) | Arm A → B / B → C (Median) | Speedup / Reduction | ABBA Wins | D2H Bytes | VRAM Delta |
| :--- | :--- | :--- | :---: | :---: | :--- | :---: |
| **RTX PRO 5000 72 GB** (Resident `512/512`) | Thinking `160` tok (`A → B`) | `698.44 → 668.04 ms` (`229.08 → 239.51 tok/s`) | **`+4.55%`** | **`12/12`** | `167.8 MB → 163.8 KB` (**`-99.90%`**) | **`+0 B`** |
| **RTX PRO 5000 72 GB** (Resident `512/512`) | Named `14`-tok span (`B → C`) | `61.63 → 52.96 ms` | **`-14.07%`** | **`12/12`** | `14.68 MB → 112 B` (**`-99.9992%`**) | **`+0 B`** |
| **RTX PRO 4500 32 GB** (Clock-LFU `291/512`) | Thinking `160` tok (`A → B`) | `973.75 → 944.18 ms` (`164.31 → 169.46 tok/s`) | **`+3.13%`** | **`12/12`** | `167.8 MB → 163.8 KB` (**`-99.90%`**) | **`+0 B`** |
| **RTX PRO 4500 32 GB** (Clock-LFU `291/512`) | Named `14`-tok span (`B → C`) | `84.60 → 73.50 ms` | **`-13.12%`** | **`12/12`** | `14.68 MB → 112 B` (**`-99.9992%`**) | **`+0 B`** |

### `#1513` Parity & Sanitizer (`RTX PRO 5000`)

- Same-state per-step `0-ULP`: `160/160` EXACT on both `PRO 5000` and `PRO 4500` (`0` fallbacks).
- Trajectory & next-dense-logits `0-ULP`: `A == B` (`161` tokens + `262,144` logits) and `A == B == C` (`15` named tokens + `262,144` logits) bit-exact on `PRO 5000`.
- `compute-sanitizer`: `memcheck --padding 65536` (`0 errors`), `synccheck` (`0 errors`), `initcheck` (`0 errors`).

---

## 2. Issue `#1514` — Dory2 (`Dory2.0-4B`) NamedFunction Forced-Prefix Batch Verification

- **Weights**: `NVIDIA-Nemotron-Labs-Dory2.0-4B-Q8_K_XL.gguf` (`K=4`, `PerLoop` KV, `max_ctx=8192`).
- **Arm A (Baseline)**: Serial `forward_token_sparse_masked_1484` per forced prefix token.
- **Arm B (`mode = 1`)**: Batch verify `3 <= B <= 7` forced tokens via existing `#1480` `verify_grammar_batch_1480` (`0` extra kernels, `+0 B` VRAM).
- **Arm C (`mode = 2`)**: Shifted 8-slot `draft_toks_dev` + 1-warp/row Q8 DP4A kernel `dory2_q8_dp4a_named_single_batch_1514`.
- **Honest Keep-or-Revert Decision**: **KEEP Arm B (`mode = 1`) as Default**. Arm B cuts the forced span by **`-72.62%` to `-75.54%` (`3.65×–4.09×`)** with **`12/12` wins** on both Blackwell GPUs and cuts E2E by **`-25.52%` to `-52.17%`**. Arm C reduces the span by only `-0.08%` to `-0.11%` beyond Arm B (far below the `>= 5%` Keep threshold in `#1514`, because the 1-row Q8 head is `< 0.03 ms` vs the `10.4 ms` 124-layer `K=4` body). Per `#1514`, Arm B is default (`named_tool_batch_mode_1514 = 1`) while Arm C remains opt-in for reproducible 3-arm comparison.

| GPU | Workload (`N=12` ABBA) | Span `A → B` | Span `B → C` | E2E `A → B` | ABBA Wins (`A → B`) |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **RTX PRO 5000 72 GB** | `med` (`rem=12`) | `111.12 → 30.38 ms` (**`-72.66%`**, `3.66×`) | `30.38 → 30.35 ms` (`-0.10%`, `<5%`) | `313.29 → 232.57 ms` (**`-25.77%`**) | **`12/12`** |
| **RTX PRO 5000 72 GB** | `long` (`rem=24`) | `213.58 → 52.25 ms` (**`-75.54%`**, `4.09×`) | `52.26 → 52.20 ms` (`-0.11%`, `<5%`) | `309.25 → 147.93 ms` (**`-52.17%`**) | **`12/12`** |
| **RTX PRO 4500 32 GB** | `med` (`rem=12`) | `151.79 → 41.56 ms` (**`-72.62%`**, `3.65×`) | `41.64 → 41.61 ms` (`-0.08%`, `<5%`) | `431.77 → 321.58 ms` (**`-25.52%`**) | **`12/12`** |
| **RTX PRO 4500 32 GB** | `long` (`rem=24`) | `291.71 → 71.51 ms` (**`-75.49%`**, `4.08×`) | `71.82 → 71.74 ms` (`-0.11%`, `<5%`) | `426.52 → 206.04 ms` (**`-51.69%`**) | **`12/12`** |

### `#1514` Parity & Sanitizer (`RTX PRO 5000`)

- `0-ULP` parity: `graph=true` and `graph=false` `short+med+long A == B == C EXACT`.
- `compute-sanitizer`: `memcheck --padding 65536` (`0 errors`), `synccheck` (`0 errors`), `initcheck` (`0 errors`), `racecheck` (`0 hazards`).

---

## Reproduction

```bash
# #1513 (NemoChonk Tool-Choice Fast Paths)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 LEANSONIC_NC_DENSE_QUANT=nvfp4 LEANSONIC_NC_KV_INT8=1 \
  NC_TEST_MODEL_DIR=./weights/nemochonk-nano-95b-a7b-preview NC_1513_PAIRS=12 \
  cargo test --release -p leansonic-cli --bin leansonic serve_nemochonk::tests::bench_1513_nc_tool_force_fast_paths -- --ignored --exact --nocapture

# #1514 (Dory2 NamedFunction Forced-Prefix Batch Verification)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
  DORY2_TEST_GGUF=./weights/dory2.0-4b-gguf/NVIDIA-Nemotron-Labs-Dory2.0-4B-Q8_K_XL.gguf DORY2_1514_N=12 \
  cargo test --release -p leansonic-core --lib dory2_gpu::sol_bench::tests::gpu_1514_named_tool_batch_dual_blackwell -- --ignored --exact --nocapture
```
