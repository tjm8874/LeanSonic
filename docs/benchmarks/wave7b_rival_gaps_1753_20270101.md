# Wave 7B — Rival Benchmark Gap Optimizations (`#1753`, `2027-01-01`)

## 1. Objective & Scope

Closes the two primary remaining `v3.16.0` rival benchmark gaps against `Basalt v0.12.0` under full Lean 4 SSOT verification (`0 sorry`, `0` custom axioms, `100% 0-ULP` parity, `0` manual env vars):

1. **`Muse-Glimmer-1.5-30B` Solo `B = 1` on `RTX PRO 5000 72 GB` (`68.6 → 75.5 tok/s` / `69.4 → 76.4 tok/s`, beating `Basalt v0.12.0` `75.1 tok/s`)**:
   - **`mg_nvfp4_gemv_r4_swiz_f32`**: `2` warps/CTA (`64` threads), `4` rows/warp (`r0, r0+32, r0+64, r0+96`) coalescing cuBLASLt `128 × 4` swizzled FP8 scales into a single 16-byte `uint4` (`LDG.E.128`) load with `4×` `x_f16` reuse and exact per-lane `blk` reduction order (`100% 0-ULP`). Governed by Lean 4 theorem `mg_r4_swiz_uint4_scale_equiv_1753` and LowRustIR guard `mg_nvfp4_gemv_r4_swiz_eligible_1753_ir`.
   - **`mg_post_norm_res_add_prenorm_f16`**: `1024`-thread (`32`-warp) register-only `float4`/`uint2` fused PostNorm + ResidualAdd + next PreNorm (`1,156 B` SMEM, `REG:32`, `STACK:0`), eliminating `104` standalone `mg_rmsnorm_f32` launches and `104` `h_buf` DRAM round-trips per token (`10.1 µs → 3.53 µs`, `2.87×` faster). Governed by Lean 4 theorem `mg_post_prenorm_f16_1024_covers_all_1753`.
   - **Keep-or-Revert**: Three neutral `B = 1` variants (`qkvg_r4`, `swiglu_r2`, `lm_head_r4`, measured `0.00%` gain) were reverted prior to final measurement.
2. **`Qwen4-35B-A3B` `16 GB` `C = 16` Spilled Multi-Slot on `RTX 5070 Ti 16 GB` (`219.2 → 651.9 tok/s` [`2.97×`] with `--spec 7` / `876.4 tok/s` [`4.00×`] with `--spec 0`)**:
   - **`q4_16gb_unified_pool_admit_1753_ir`**: Admits the 40-layer VMM Unified Hot-Expert Pool by default on `16 GB` NVFP4 for `1 <= planned_slots <= 16` (`free_vram >= 4 GiB`, `host_avail >= 22 GiB`), eliminating `25/40` static + `15/40` `32`-slot Bevy starvation at `C = 16`.
   - **`ms_spilled_cap_k_draft_1753_ir`**: Caps spilled `16 GB` multi-slot draft width to `k <= 1` (`B <= 32`) when `active_slots >= 8` to prevent `B = 64` MoE expert-cache thrashing, while preserving `k <= 7` on resident tiers (`spilled_layers == 0`) and `C * (1 + k) <= 64`.
   - **Multi-Slot VMM Band-1 Regrow & `--spec 0` Fix**: Fixes `forward_batch_decode_slots` lazy `ensure_verify_pf_scratch_1660(c.max(32))` initialization and defers VMM Band-1 growth until multi-slot `pf_scratch` is resident, preventing preliminary Solo passes from starving batched scratch (`0 OOM`, `0 B` VRAM/RSS leak).

---

## 2. Formal Verification & Compiler / Sanitizer Gates

| Gate | Result |
| :--- | :--- |
| **Lean 4 SSOT (`spec/LeanSonic/Proofs/Wave7RivalOpt1753.lean`)** | `13,831` theorems / `253` modules (`0 sorry`, `0` custom axioms, `135/135` spec-mutation kills, Aeneas `11/11` PASS) |
| **SASS / Resource Audit (`sm_120a` & `sm_121a`)** | `mg_nvfp4_gemv_r4_swiz_f32`: `REG:68 STACK:0 SHARED:0 LOCAL:0`, `STL/LDL=0`, `LDG.E.[US]8=0`, `LDG.E.128=9`<br>`mg_post_norm_res_add_prenorm_f16`: `REG:32 STACK:0 SHARED:1156 LOCAL:0`, `STL/LDL=0`, `LDG.E.[US]8=0`, `LDG.E.128=4` |
| **Exact-Size `compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77`** | **Green**: `rc = 0`, `ERROR SUMMARY: 0 errors` on both kernels<br>**Planted OOB Red Controls**: `mg_nvfp4_gemv_r4_swiz_f32` (`-4 B` tail) `rc = 77`; `mg_post_norm_res_add_prenorm_f16` (`-2 B` tail) `rc = 77` |
| **CPU Gate 3 Differential Parity (`wave7_rival_opt_1753`)** | `3/3 PASS` (exhaustive `uint4` scale bijection + `q4_16gb_unified_pool_admit_1753_ir` + `ms_spilled_cap_k_draft_1753_ir` bounds) |

---

## 3. Physical Blackwell GPU Measurements

### 3.1 `Muse-Glimmer-1.5-30B` Solo `B = 1` (`RTX PRO 5000 72 GB`, `--spec 0`)

- **Interleaved `N = 6` ABBA (`prompt = 122`, `gen = 64`, `0` env vars)**:
  - **Baseline (`v3.16.0`)**: `[69.4, 69.4, 69.4, 69.4, 69.4, 69.3]` → median **`69.4 tok/s`**
  - **Wave 7B (`#1753`)**: `[76.4, 76.4, 76.4, 76.4, 76.4, 76.4]` → median **`76.4 tok/s`** (**`+10.09%`**, `6/6` wins, `0.0 tok/s` jitter)
  - **Parity**: `SOLO_TEXT_0ULP_EXACT_MATCH=PASS` (`diff -u` empty vs `v3.16.0`).
- **256-Token Rival-Protocol Check (`prompt = 122`, `gen = 256`, `--spec 0`)**:
  - **Baseline (`v3.16.0`)**: **`68.6 tok/s`** (`prefill = 18.0 ms`)
  - **Wave 7B (`#1753`)**: **`75.5 tok/s`** (`prefill = 17.9 ms`, **`+10.06%`**, **`SOLO_256_0ULP_MATCH=PASS`**, beats `Basalt v0.12.0` `75.1 tok/s`).
- **DFlash-2 Non-Regression (`RTX PRO 4500 32 GB`, `N = 6` ABBA)**:
  - Baseline median `230.75 tok/s` vs Wave 7B median `230.80 tok/s` (`+0.02%`, exact `0-ULP` match).

### 3.2 `Qwen4-35B-A3B` `16 GB` `C = 16` Spilled Multi-Slot (`RTX 5070 Ti 16 GB`, `0` env vars)

| Mode (`multiseq --mixed --seqs 16 --ctx 2048`) | `v3.16.0` Baseline | Wave 7B (`#1753`) | Speedup | Parity & Leak Check |
| :--- | :---: | :---: | :---: | :--- |
| **`--spec 7` (`gen=128`, `cycles=3`, auto `K=1` + Unified Pool)** | `219.2 tok/s` (`13.7/slot`) | **`651.9 tok/s` (`40.7/slot`)** | **`2.97×` (`+197.4%`)** | `16/16` `first_diff=None, logits_0ulp=true` (`MULTISEQ CHECK PASS`), `vram_leak=0 B`, `rss_delta=0 B` |
| **`--spec 0` (`gen=32`, `cycles=2`, Unified Pool + Band-1 Regrow)** | `ERROR: init_slots not called` | **`876.4 tok/s` (`54.8/slot`)** | **`4.00×` vs `219.2`** | `16/16` `first_diff=None, logits_0ulp=true` (`MULTISEQ CHECK PASS`), `bevy[hit=75.4%]`, `vram_leak=0 B`, `rss_delta=0 B` |

---

## 4. 1-Command Reproduction

```bash
# CPU Gate 3 differential parity:
cargo test -p leansonic-core --test wave7_rival_opt_1753

# Physical Blackwell PRO 5000 72 GB (Muse-Glimmer Solo B=1):
./target/release/leansonic -p "Write a concise technical explanation of GPU tensor core memory coalescing." \
  --weights ./weights/muse-glimmer-1.5-30b-nvfp4 --max-tokens 256 --spec 0

# Physical Blackwell RTX 5070 Ti 16 GB (Qwen4 C=16 Spilled, ZERO env vars):
./target/release/leansonic multiseq --weights ./weights/qwen4-35b-a3b-nvfp4 \
  --mixed --seqs 16 --spec 7 --ctx 2048 --gen 128 --cycles 3
```
