# Muse-Glimmer-1.5-30B Hybrid Suffix-Lookup + `DFlash-2` Wide `B = 32` Verify Receipt (`#1662`)

- **Date**: `2026-12-30`
- **Issue**: [`#1662`](https://github.com/tjm8874/LeanSonic/issues/1662)
- **Hardware**: Workstation Blackwell `NVIDIA RTX PRO 5000 (72 GB)` (`sm_120a`, `110` SMs, `64 MiB` L2, GDDR7)
- **Model**: `/models/canonical/muse-glimmer-1.5-30b-nvfp4` + `/models/canonical/muse-glimmer-1.5-30b-nvfp4-assistant` (`5L DFlash-2`)
- **Lean 4 Proofs**: [`spec/LeanSonic/Proofs/MuseGlimmerHybridSuffix1662.lean`](../../spec/LeanSonic/Proofs/MuseGlimmerHybridSuffix1662.lean) (`12,947` theorems / `231` modules, `0 sorry`, `0` custom axioms, `0` faithfulness violations, `135/135` spec-mutation kills, `11` modularity warnings, Critical Domain `100.0%` all 4 axes / `0` magic, Aeneas `11/11` PASS)
- **Clean-Room Attribution**: [`CREDITS.md`](../../CREDITS.md) (`jesdga95/basalt` `v0.12.0`, MIT — `--lookup 3` N-gram suffix + `DFlash-2` hybrid wide window motivation; clean-room implementation)

---

## 1. Ceilings-First Diagnosis & Verified Solution

On structured 200-object JSON (`6,181` emitted tokens up to `<|eot|>`) and multi-turn code-edit workloads:
1. **Non-Linear BPE Multi-Digit Integer & Cycling Enum Bottleneck**:
   - In 30-token JSON records (`"id" = 1..200`, `"name" = "item_"+id`, 4-way `"category"`, `"value" = id*7`, 2-way `"active"`, `"tags"`), multi-digit BPE token IDs (`"10", "11", "12", "13"` -> `[580, 825, 738, 974]`) have non-constant deltas, so `#1311` `PeriodicStep` never fires and pure 16-wide `DFlash-2` was hard-capped at `W = 16` (`400` verify cycles, `avg_step = 15.45 tok/cyc`, `816.62 tok/s`).
2. **Gapped Variable-Slot Suffix Re-Synchronization + Local Bound-Variable Substitution ([`pattern_extrap.rs`](../../crates/leansonic-core/src/pattern_extrap.rs))**:
   - `extrapolate_hybrid_suffix_1662` extends `DFlash-2`'s `15` neural draft tokens with `16` zero-drafter suffix tokens (`15 + 16 = 31` drafts -> `B = 32` verify window) using direct `>= 5`-gram longest match, gapped 1/2-token variable-slot template re-synchronization (`a = 1..6` post-gap anchor tokens + `m >= 5` pre-gap template match), and local bound-variable substitution (`<ID>` -> `<ID>` within the same record).
   - `try_propose_pattern_wide` also integrates `SuffixDrafter::copy_consensus` (`4`-gram multi-occurrence consensus copy) to bypass `5L DFlash-2` completely on unique multi-turn code-edit spans (`skip_df2 = 3` on `code_edit_200`).
3. **`100% 0-ULP` Solo `B = 32` Exact `b16` Verify + L2 CTA Pairing ([`muse_glimmer_sm120.cu`](../../kernels/muse_glimmer_sm120.cu), [`dflash2_nvfp4.rs`](../../crates/leansonic-core/src/blocks/swa_gqa_dense_nvfp4/dflash2_nvfp4.rs))**:
   - `mg_solo_verify_b16_exact_1662_ir` routes solo `2 <= B <= 32` verify (`+0 B` extra VRAM: `B <= 32` `x1` rows, `2 * B <= chunk_cap`) through exact 2-term `qkvg_b16` + 2-term `gemm_b16_splitk2` + `swiglu_b16`, and `mg_df2_tap_commit_chunk_1662_ir` slices `> 16`-row accepted `DFlash-2` context-tap commits into `<= 16`-row fused `kv5l` chunks (`100% 0-ULP` assistant KV parity).
   - `mg_b16_l2_pair_cta_1662` pairs `(m_tile, b_tile ∈ {0, 1})` CTAs in Blackwell's `64 MiB` L2 cache when `gridDim.y == 2` (`B = 32`), avoiding double GDDR7 weight reads (`31.4 ms -> 25.79 ms/step`, `-17.9%` step latency) with `STACK: 0`, `STL/LDL: 0`, `CALL.REL.NOINC: 0`, and `LDG.E.[U/S]8: 0` across both `sm_120a` and `sm_121a`.
4. **Zero-Overhead Non-Interference Gate & Exponential Rejection Backoff**:
   - `mg_hybrid_suffix_ext_eligible_1662_ir` requires `base_bucket_idx == 3 && prev_accepted >= 14 && cooldown == 0 && rem_new >= 18 && rem_ctx >= 32` (`0` D2H/H2D probes on `conv_256` and `prose_256`), backed by exponential rejection backoff `1 -> 2 -> 4 -> 8` (`mgHybridMinPayoffAcc1662 = 16`; A/B tested against `21`, where `16` outperformed `21` on both `struct_full_200obj` [`1,019.73` vs `1,006.26 tok/s`] and `struct_256` [`-1.30%` vs `-3.03%`]).

---

## 2. SASS Static Resource Audit & Exact-Size `compute-sanitizer`

- **`sm_120a` & `sm_121a` SASS Audit (`--std=c++17 --use_fast_math`, `ci/audit_sass.py`)**:
  - `mg_nvfp4_w4a4_swiglu_b16`: `REG:88 STACK:0 SHARED:26624 LOCAL:0` (`<= 31,744 B` `32 KiB` tier, `96 KiB` L1)
  - `mg_nvfp4_w4a4_qkvg_b16`: `REG:78 STACK:0 SHARED:21504 LOCAL:0`
  - `mg_nvfp4_w4a4_gemm_b16`: `REG:82 STACK:0 SHARED:21504 LOCAL:0`
  - `mg_nvfp4_w4a4_gemm_b16_splitk`: `REG:88 STACK:0 SHARED:21504 LOCAL:0`
- **Exact-Size `compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77`** (`mg_1662_memcheck_b16_l2_pair_b32` covering all 4 modified kernels + `B = 32` vs `2 × B = 16` `0-ULP` bitwise check):
  - **Green**: `ERROR SUMMARY: 0 errors` (`0-ULP` exact).
  - **Planted-Fault Red Control (`PLANT_FAULT_1662=1`, `b_launch = 48 > b_alloc = 32`)**: `Invalid __global__ write of size 4 bytes`, `RED_CONTROL_RC=77`.

---

## 3. Physical `RTX PRO 5000 (72 GB)` `N = 6` Interleaved ABBA & `0-ULP` Parity

All `60` ABBA pairs (`120` runs across 5 suites) verified **`100% 0-ULP` bit-exact token parity** against Arm A (`B = 16` baseline):

| Suite (`RTX PRO 5000 72 GB`, `N = 6` ABBA) | Emitted Tokens | Arm A (`v3.14.1` `W=16` `DFlash-2`) | Arm B (`#1662` Hybrid `W=32`) | Verify Cycles (`A -> B`) | `(step_ms, accepted_len)` (`A -> B`) | Delta (`Wins`) | `0-ULP` Parity |
| :--- | ---: | ---: | ---: | :---: | :---: | :---: | :---: |
| **`struct_full_200obj` (200-Object JSON, Stop on `<\|eot\|>`)** | `6,181` | `816.62 tok/s` | **`1,019.73 tok/s`** | **`400 -> 235` (`-41.3%`, `hyb_ext=189`)** | `(18.92 ms, 15.45) -> (25.79 ms, 26.30)` | **`+24.87%` (`6/6` wins)** | **`EXACT` (`0-ULP`)** |
| **`code_edit_200` (Multi-Turn Rust Module Edit)** | `200` | `1,203.75 tok/s` | **`1,281.73 tok/s`** | **`9 -> 8` (`skip_df2=3, hyb_ext=1`)** | `(18.37 ms, 22.11) -> (19.41 ms, 24.88)` | **`+6.48%` (`6/6` wins)** | **`EXACT` (`0-ULP`)** |
| **`struct_256` (Truncated 256-Tok Startup Prefix)** | `256` | `454.15 tok/s` | `448.22 tok/s` | `30 -> 29` (`hyb_ext=3`) | `(18.72 ms, 8.50) -> (19.62 ms, 8.79)` | `-1.30%` (115-tok `<\|thought\|>` + 4.6-obj cold startup) | **`EXACT` (`0-ULP`)** |
| **`conv_256` (Technical Conversation Control)** | `256` | `172.44 tok/s` | **`172.43 tok/s`** | `79 -> 79` (`hyb_ext=0`) | `(18.72 ms, 3.23) -> (18.72 ms, 3.23)` | **`-0.01%` (`0` probes)** | **`EXACT` (`0-ULP`)** |
| **`prose_256` (Creative Prose Control)** | `256` | `130.91 tok/s` | **`130.90 tok/s`** | `104 -> 104` (`hyb_ext=0`) | `(18.73 ms, 2.45) -> (18.73 ms, 2.45)` | **`-0.01%` (`0` probes)** | **`EXACT` (`0-ULP`)** |

---

## 4. Repro Commands

```bash
# 1. CPU Red->Green & Lean LowRustIR contract tests
cargo test -p leansonic-core --test mg_1662_hybrid_suffix_wide_verify

# 2. Exact-size compute-sanitizer memcheck (green + planted-fault red control rc==77)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
  compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77 \
  ./target/release/deps/leansonic_core-* mg_1662_memcheck_b16_l2_pair_b32 --ignored --nocapture

# 3. Physical Blackwell N=6 interleaved ABBA & 0-ULP parity across all 5 suites
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
  MG_MODEL_DIR=/models/canonical/muse-glimmer-1.5-30b-nvfp4 MG_1662_ROUNDS=6 \
  cargo test --release -p leansonic-core --lib mg_1662_gpu_hybrid_suffix_0ulp_and_abba -- --ignored --nocapture
```
