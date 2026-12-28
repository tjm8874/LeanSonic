# Qwen4 Zero-Scratch Single-CTA 2-Warp Tensor-Core Fused Multi-Span INT8 QSA Verify (`#1598`)

- **Date**: `2026-12-28`
- **Issue**: `#1598` (clean-room adaptation of `jesdga95/basalt` PR `#5132`, MIT License — recorded in `CREDITS.md`)
- **Opt-In Flag**: `LEANSONIC_Q4_QSA_FUSED_VERIFY=1` (strictly **default OFF** so default `C=1 == C=N` SHA-256 `0-ULP` parity is 100% preserved)
- **Pre-Existing Bugfix Included**: `crates/leansonic-core/src/blocks/gdn_qsa_moe/mod.rs:3430` — fixed missing 14th kernel parameter (`slot_lut = 0`) on `q4_pf_moe_nvfp4_down_w4a4_bm64` when `b >= 64` (`C >= 8, M = 8`), restoring `100% 0-ULP` `MULTISEQ CHECK PASS` across both `INT8` and `NVFP4` KV!
- **Lean 4 SSOT**: [`spec/LeanSonic/Proofs/QsaFusedVerify1598.lean`](../../spec/LeanSonic/Proofs/QsaFusedVerify1598.lean) (`12,167` theorems / `211` modules, `0 sorry`, `0` custom axioms, `0` faithfulness violations, Critical Domain `100.0%`, Aeneas `11/11`)

## 1. SASS / Resource & Sanitizer Audit (`sm_120a`, `RTX PRO 5000 72 GB`)

| Kernel | Block | Regs | Stack / Spills | SMEM | Occupancy (`64 KiB` carveout) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `q4_ms_qsa_attn_i8_fused_f32` | `64` (2 warps) | `162` | `0 B` / **`0` `STL/LDL`** (`HMMA=32`, `I2F=1`) | `9,056 B` (`<= 31 KiB`) | `6 CTAs/SM` (`54,336 B <= 64 KiB`) |
| `q4_ms_qsa_attn_i8_fused_i8` | `64` (2 warps) | `168` | `0 B` / **`0` `STL/LDL`** (`HMMA=32`, `I2F=1`) | `9,056 B` (`<= 31 KiB`) | `6 CTAs/SM` (`54,336 B <= 64 KiB`) |

- `compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77` (`C=32, M=8, 3.6K, INT8, FUSED=1`): **`ERROR SUMMARY: 0 errors`**!
- Default `0-ULP` Check (`FUSED=0`, `C=16, M=8, 3.6K`): **`MULTISEQ CHECK PASS`** (`16/16` `first_diff=None, logits_0ulp=true`) for both `INT8` and `NVFP4` KV!
- `C=1` Control (`FUSED=1` inert): **`MULTISEQ CHECK PASS`** (`0-ULP` bit-exact) + `+0 B` extra VRAM (`sel_blocks` aliased inside unused `16 MiB` `d_split_out`).

## 2. `nsys --cuda-graph-trace=node` Kernel Breakdown (`RTX PRO 5000 72 GB`, `C=32, M=8, 3.6K`)

| Path (`INT8 KV`) | Per-Layer QSA Verify Attention | Delta | Notes |
| :--- | ---: | ---: | :--- |
| Arm A: `q4_ms_qsa_attn_decode_m` (`8` chunks) + `reduce_s32_i8` (`8` launches) | `1,481.4 µs/layer` | baseline | `16` launches/layer + `split_out` scratch |
| Arm B: `q4_ms_qsa_attn_i8_fused_i8` (`1` launch, `Block=64` 2-warp TC, `prmt`+`sub.rn.f16x2`) | **`812.5 µs/layer`** | **`-45.2%`** | `1` launch/layer, `0` `split_out`, `0` `reduce_s32`, `6 CTAs/SM` (`1` wave!) |

- **Keep-or-Revert Finding on `NVFP4 KV` (`kv_mode = 2`)**: `nsys` profiling confirmed that LeanSonic's existing 4-warp `m16n8k16` Split-K (`q4_ms_qsa_attn_decode_m_nvfp4_tc`, `972 µs/layer`, `16 MiB` `d_split_out` 100% L2-resident in `96 MiB` L2) outperforms single-CTA fused NVFP4 (`1,116 µs/layer`, `-1.1%` E2E). Accordingly, `NVFP4` fused kernels were reverted (zero dead code, `0.00%` NVFP4 regression), and `q4_ms_qsa_fused_eligible_1598_ir` strictly targets `INT8` (`kv_mode == 1`).
- **Keep-or-Revert Finding on Wave Threshold (`C=16` vs `C=32`)**: Initial `min_waves = 2` measured `-1.16%` (`0/6`) at `C=16, M=8` (`256` CTAs = `2.3` CTAs/SM < `4` CTAs/SM occupancy). Raising Lean 4 SSOT `q4QsaFusedMinWaves1598` to `4` (`n_rows * n_kv_heads >= 4 * sm_count`) eliminates the `C=16` dip (`0.00%` regression at `C=1..16`) while keeping 100% of the `C=32` win!

## 3. `N = 6` Interleaved `A-B-B-A` E2E Decode Results (`RTX PRO 5000 72 GB`, `Qwen4-35B-A3B` + `DFlash-2`, `INT8 KV`)

| Scenario | `N` | Arm A Median (Split-K) | Arm B Median (Fused `#1598`) | Median Delta | Mean Delta (`CI95_lo`) | Wins |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `C=32, M=8, 3.6K, gen=128` (`--same-prompt`) | 6 | `3,421.80 tok/s` | **`3,756.90 tok/s`** | **`+9.79%`** | `+9.63%` (`+9.11%`) | **`6/6`** |
| `C=32, M=8, --mixed, gen=64` (Code/JSON/Math/Prose) | 6 | `1,990.30 tok/s` | **`2,144.55 tok/s`** | **`+7.75%`** | `+7.99%` (`+7.39%`) | **`6/6`** |
| `C=1, M=8, 3.6K, gen=64` (Control — inert) | 3 | `582.80 tok/s` | `583.80 tok/s` | `+0.17%` | `+0.24%` (`-0.42%`) | `2/3` (`0-ULP`) |

## 4. Reproduction Command

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
LEANSONIC_KV=int8 LEANSONIC_DFLASH2_DIR=/models/canonical/qwen4-35b-a3b-dflash2 \
LEANSONIC_Q4_QSA_FUSED_VERIFY=1 \
  ./target/release/leansonic multiseq --weights /models/canonical/qwen4-35b-a3b-nvfp4 \
  --mixed --seqs 32 --spec 7 --gen 64 --no-check
```
