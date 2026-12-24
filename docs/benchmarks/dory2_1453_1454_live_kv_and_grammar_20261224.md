# Dory2.0-4B Live GPU KV Reuse (`#1453`) & Exact Masked Grammar Argmax (`#1454`) Receipt

- **Date**: `2026-12-24`
- **Model**: `NVIDIA-Nemotron-Labs-Dory2.0-4B-Q8_K_XL` (`K = 4`, `kv = PerLoop`, `sm_120a`)
- **Lean 4 SSOT**: `spec/LeanSonic/Proofs/Dory2LiveKvAndGrammar1453_1454.lean` (`10,208` theorems / `158` modules, `0 sorry`, `0` custom axioms)
- **Extra Device VRAM**: **`+0 B`** (`AllowBitset` `16 KiB` staged in unused row 1 of `logits_buf`)
- **`sm_120a` SASS Audit**:
  - `dory2_argmax_masked_stage1_f32`: `18` regs, `64 B` SMEM, `0 B` stack, `0` spills (`STL/LDL = 0`), `0` `LDG.E.U8`, `0` `CALL`
  - `dory2_argmax_masked_stage2_f32`: `12` regs, `32 B` SMEM, `0 B` stack, `0` spills (`STL/LDL = 0`), `0` `LDG.E.U8`, `0` `CALL`
- **4-Tool `compute-sanitizer`**:
  - `memcheck --padding 65536`: **`0 errors`**
  - Planted-OOB red control (`-16 B` logits): trapped `Invalid __global__ read` (`rc == 77`)
  - `racecheck`: **`0 hazards (0 errors, 0 warnings)`**
  - `synccheck`: **`0 errors`**
  - `initcheck`: **`0 errors`**

## 1. Issue `#1453`: Live GPU KV Reuse on `FullState` Restore (`4,849` Tokens, `359.89 MiB` KV)

All 38 BF16 KV H2D transfers (`359.89 MiB`) are skipped whenever live GPU KV provenance `(engine_id, buffer_gen, num_loops, kv_mode, draft_loops, covered_attn_mask, valid_kv_len >= snap_len)` proves `[0, P)` is untouched. Verified `0-ULP` bit-exact across exact resend (`A -> A`), extension (`A -> A+B`), ancestor branching (`A -> A+B2`), and conservative full-H2D invalidation on `reset()` / config change / cross-engine isolation.

| GPU (`sm_120a`) | Full H2D Restore (`N=12` median) | Live KV Reuse (`N=12` median) | Speedup | Latency Delta | ABBA Wins | Parity |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: |
| **NVIDIA RTX PRO 5000 72GB Blackwell** | `25.617 ms` | **`5.964 ms`** | **`4.30×`** | **`-76.7%`** | **`12/12`** | **`0-ULP`** |
| **NVIDIA RTX PRO 4500 32GB Blackwell** | `25.520 ms` | **`5.905 ms`** | **`4.32×`** | **`-76.9%`** | **`12/12`** | **`0-ULP`** |

## 2. Issue `#1454`: Exact `FullState` First-Logits Fix + Masked 2-Stage Argmax Solo CUDA Graph

- **Correctness Fix**: Eliminated stale `logits_buf` reads on exact `FullState` prefix-cache hits with `response_format` grammar + thinking OFF by storing optional exact `first_logits` (`+512 KiB`, accounted in `byte_len` & tier budget) and failing closed to cold prefill when absent.
- **GPU Masked Argmax**: FTZ-immune `uint32_t` bit-order-key 2-stage reduction (`-0.0 == +0.0`, `NaN`/`-∞` excluded, `+∞` valid, lowest ID tie-break, all-masked -> `DORY2_TOK_IM_END`) inside a dedicated masked Solo CUDA Graph (`4 B` D2H vs `512 KiB` D2H per visible token). Verified across `768` CPU edge cases + `64` GPU random masks + special IEEE 754 values + `60`-token strict JSON Schema decode (`0-ULP` identical token IDs).

| GPU (`sm_120a`) | CPU `512 KiB` D2H (`N=12` median) | GPU Masked Solo Graph (`N=12` median) | Gain | ABBA Wins | Parity |
| :--- | ---: | ---: | ---: | :---: | :---: |
| **NVIDIA RTX PRO 5000 72GB Blackwell** | `111.12 tok/s` | **`114.14 tok/s`** | **`+2.72%`** | **`12/12`** | **`0-ULP` (`60/60`)** |
| **NVIDIA RTX PRO 4500 32GB Blackwell** | `81.29 tok/s` | **`82.85 tok/s`** | **`+1.92%`** | **`12/12`** | **`0-ULP` (`60/60`)** |
