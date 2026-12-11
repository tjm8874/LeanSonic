# Issue `#730` — Multi-Slot `C=16 / C=32` Batched `DFlash 2` Recovery, `BM=64` HC TC & `seq 0` `0-ULP` Fix (`2026-12-11` UTC)

- **Hardware**: **NVIDIA RTX PRO 5000 72 GB Blackwell** (`sm_120a`, `110` SMs, `96 MiB` L2, `300 W`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`)
- **Model**: `Qwen4-35B-A3B NVFP4` (`PresetB-Q6Q8`, `DFlash 2`, `100% 0-ULP`)
- **JSON Receipt**: [`multiseq_dflash2_730_20261211.json`](./multiseq_dflash2_730_20261211.json)

## 1. Root Causes Fixed
1. **Layer-1 `pf_ple_key` Arena Aliasing (`#719` regression)**: `verify_batch_slots` kept `pf.ple_key` (`phase_arena` `off(32)`) live from Layer 1 through Layer 39 until `ms_ple_gate_conv_commit`, while every QSA layer's `index_qk_proj` wrote `pf.qkv_norm` (`off(32)`) and clobbered `ple_key` for slots `0..19` — causing BOTH the `C=4` `0-ULP` divergence and the `C=16/C=32` acceptance & throughput drop (`5,035 → 2,940 tok/s`). Moving verify PLE keys to a dedicated `Q4MsVerifySnap::ple_key_snap` (`8 MiB`, lazily allocated only in multi-slot verify) restored `100% 0-ULP` across all slots and recovered `4,857 / 5,015 tok/s`.
2. **Per-Slot `reset_slot(0)` Isolation**: `reset_slot` / `prefill_slot` now call `reset_active_slot_only()`, calling `df2.reset_cur_seq()` instead of `df2.reset()` so resetting slot 0 never clears concurrent slots `1..C-1`.
3. **High-Batch `100% 0-ULP` Kernel Optimizations (`nsys`-driven)**:
   - **`q4_vf_fp8_hc_low_reduce_quant` + `q4_vf_fp8_hc_up_mix4_b64`**: Pre-reduces & quantizes `hc_low` once per row into L2-hot `flist_xq`/`flist_xsc` (`256×` less `hc_low` traffic) and caches both `cb=0, 1` `wu_main` blocks in `14,208 B` SMEM (`4 CTAs/SM`, `64 KiB` L1 intact) across `BM=64` rows (`207.2 ms → 36.4 ms`, **`5.7×`**).
   - **`q4_bf16_gemv_small_pair_b8` (`r4m16`)**: `4` output rows × `16` tokens (`4×4` sub-tiles) per CTA for `cols == 2048, B >= 16` (`2×` less `x` L2 traffic, `2×` less BF16 weight reads, `4×` fewer CTAs, exact 256-thread FMA + reduction tree).
   - **Zero-HashMap CPU PLE Gather**: Pre-resolves RAM shard slices once per window in `verify_batch_slots`, removing `4,096` HashMap lookups/window.

## 2. Gate 4 — `N = 5` Interleaved ABBA (`RTX PRO 5000 72 GB`, `struct`, `gen=256`, `spec=7`)

| Condition (`100% 0-ULP`) | Arm A (`main` @ `e0e0fef`) | **Arm B (`#730`)** | **ABBA Delta** | **Wins** | **vs `Basalt v0.7.3 pc=0`** |
| :--- | ---: | ---: | ---: | :---: | :--- |
| **`C = 16` `INT8` KV** | `2,190.3 tok/s` (`76.3%`) | **`4,261.4 tok/s`** (`89.0%`) | **`+94.56%`** | **`5/5`** | **`+44.1%` WIN ★** (`2,956.3`) |
| **`C = 32` `INT8` KV** | `3,023.4 tok/s` (`79.1%`) | **`5,578.1 tok/s`** (`89.0%`) | **`+84.50%`** | **`5/5`** | **`+56.0%` WIN ★** (`3,576.7`) |
| **`C = 16` `NVFP4` KV** | `2,286.8 tok/s` (`79.0%`) | **`4,410.1 tok/s`** (`93.2%`) | **`+92.85%`** | **`5/5`** | **`+60.8%` WIN ★** (`2,741.8`) |
| **`C = 32` `NVFP4` KV** | `2,956.9 tok/s` (`82.1%`) | **`5,779.5 tok/s`** (`93.2%`) | **`+95.46%`** | **`5/5`** | **`+71.6%` WIN ★** (`3,367.8`) |
| **`C = 1` Solo (`NVFP4` KV)** | `275.3 tok/s` | **`274.8 tok/s`** | `-0.18%` (tie) | — | Non-regression PASS |
| **`C = 1` `DFlash 2` `struct` (`NVFP4`)** | `1,002.7 tok/s` | **`1,002.6 tok/s`** | `-0.01%` (tie) | — | Non-regression PASS |

## 3. Verification Gates
- **Gate 1 (Lean 4)**: `q4_multiseq_verify_ple_snap_and_hc_b64_730` (`2,616` theorems, `0 sorry`, `0` custom axioms, `SPEC FAITHFULNESS PASS`, `leanchecker` + `con-ron --verified`).
- **Gate 2 (SASS & Sanitizers)**: All modified/new kernels `STACK: 0`, `LOCAL: 0`, `CALL.REL.NOINC: 0`; `compute-sanitizer --tool memcheck --padding 65536`: **`0 errors`**; `compute-sanitizer --tool synccheck`: **`0 errors`**.
- **Gate 3 (`0-ULP`)**: `C = 1 == C = 4 == C = 16` (`INT8` & `NVFP4` KV) `100% 0-ULP` (`first_diff=None`, `logits_0ulp=true`).
