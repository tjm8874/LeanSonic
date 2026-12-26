# Issue `#1522` — Muse-Glimmer-1.5 Opt-In 2-Slot Host-RAM SWA-Only Ring Checkpoints

- **Date**: 2026-12-26
- **Model**: `Muse-Glimmer-1.5-30B-NVFP4` (52L: 39 SWA + 13 Global, `W=2048`) + 5L `DFlash-2` assistant (`block=16`)
- **Clean-room inspiration**: `Niko1221/Strata#11759` (MIT, recorded in `CREDITS.md` / Lean 4 module header)
- **Opt-in Flag**: `LEANSONIC_MG_SWA_CHECKPOINTS=<0..2>` / `--swa-checkpoints <0..2>` (default `0`, strictly disabled)
- **Extra GPU VRAM**: **`+0 B`** (`0` new device buffers, `0` new CUDA kernels)

## 1. Formal Verification (Gate 1) & Coverage (Gate 2)

- **Module**: `spec/LeanSonic/Proofs/MuseGlimmerSwaCheckpoints.lean` (`11,155` Lean 4 theorems / `180` modules, `0 sorry`, `0` custom axioms, `0` faithfulness violations, `11` modularity warnings)
- **Proven Theorems**:
  - `mg_swa_ckpt_footprint_constants_1522`: proves `winRows = 2,176`, target SWA-only raw bytes `= 86,900,736 B (82.88 MiB)`, and `DF2_SLACK + 2048 = 2112`.
  - `swa_checkpoint_restores_exact_window`: proves that whenever `mgSwaCkptMatchPlan1522` returns `lcp > 0`, every required SWA key `k` (`lcp <= k + 2047 /\ k < lcp`) lies inside the restored `[snapPos - winRows, snapPos)` window, no first-chunk write `w` (`lcp <= w /\ w + 2048 < lcp + engineSwaRingCap`) aliases `k` modulo `engineSwaRingCap`, and Global KV `[0..lcp)` is strictly intact.
  - `swa_checkpoint_df2_ring_exact_window`: proves that when DFlash-2 is active (`DF2_SWA_RING = 2112`), requiring `snapPos - lcp <= 64` guarantees every required DF2 key `k` lies strictly inside the restored 5-layer DFlash-2 ring.
  - `swa_checkpoint_fail_closed_guards_1522`: proves BasinKV active, Global KV prefix exceeded, GPU capacity exceeded, or SWA ring capacity mismatch ALWAYS fail closed to `0`.
  - `irMgSwaCkptMatchPlan1522_sound`: exports `mg_swa_ckpt_match_plan_ir` to `crates/leansonic-core/src/generated_low_ir.rs`.
- **Aeneas Pilot (`#1499`)**: `11/11` PASS.

## 2. Host-RAM Footprint (Constant Across `16K..262K` Context)

| Component | Raw Size | ExpPack Lossless Size | Compression Ratio | Extra GPU VRAM |
| :--- | ---: | ---: | ---: | ---: |
| Target 39 SWA layers (`2,176` rows, `0 B` Global KV) | `82.88 MiB` | — | — | `+0 B` |
| Target 39 SWA + 5L DFlash-2 ring (`2,112` rows) | `124.12 MiB` | `83.60 MiB` | **`1.48×`** (`0-ULP`) | `+0 B` |

## 3. Physical Dual-Blackwell Verification (`0-ULP`, ABBA `N=6`, Sanitizer)

Scenario: Turn 1 prefills `16,384`-token shared prefix (`LCP = 16,384`) -> captures SWA-only checkpoint -> runs **`4,160` decode tokens** (completely wrapping the `2,048`-token SWA ring `> 2×`) -> Turn 3 branches at `16,384 + 64` new tokens.

| Physical GPU (Blackwell `sm_120a`) | `0-ULP` Solo & DF2 Logits + 16 Toks | Cold Turn-3 TTFT (Median) | SWA-Only Restore TTFT (Median) | Speedup / Delta | ABBA Wins |
| :--- | :---: | ---: | ---: | ---: | :---: |
| **RTX PRO 5000 72 GB Blackwell** | **`100% 0-ULP` (all `202,048` logits + 16 Solo + 16 DF2)** | `1,661.67 ms` | **`33.16 ms`** | **`50.10×` (`-98.00%`)** | **`6/6`** |
| **RTX PRO 4500 32 GB Blackwell** | **`100% 0-ULP` (all `202,048` logits + 16 Solo + 16 DF2)** | `2,215.58 ms` | **`36.02 ms`** | **`61.51×` (`-98.37%`)** | **`6/6`** |

### Compute Sanitizer (Gate 5)

- **Tool**: `compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 1` on `RTX PRO 5000 72 GB Blackwell` (`LCP = 4,096`, `wrap_decode = 2,200`, DFlash-2 ON, full `0-ULP` Solo & DF2 verification):
  - **`ERROR SUMMARY: 0 errors`** (`PASS` in `173.89s`).

## 4. Reproduction

```bash
# Unit + fail-closed negative controls (Gate 3/5)
cargo test -p leansonic-core swa_checkpoints

# Physical Blackwell 0-ULP + N=6 ABBA (requires Muse-Glimmer-1.5-30B-NVFP4 + assistant)
MG_TEST_MODEL_DIR=./weights/muse-glimmer-1.5-30b-nvfp4 \
  cargo test --release -p leansonic-core --lib \
  gpu_1522_swa_checkpoint_0ulp_and_abba -- --ignored --nocapture
```
