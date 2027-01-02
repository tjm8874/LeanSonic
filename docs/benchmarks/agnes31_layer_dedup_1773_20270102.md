# `Agnes-3.1-Flash-NVFP4` Content-Addressed `0-ULP` Cloned-Layer VRAM Deduplication Receipt (`#1773`, `2027-01-02`)

## Summary

Implements **Issue `#1773`**: zero-copy, content-addressed `0-ULP` VRAM weight deduplication for checkpoints containing exact byte-for-byte cloned transformer layers — specifically **`IteraCompute/Agnes-3.1-Flash-NVFP4`**, whose `48`-layer stack repeats layers `16..19` verbatim across `20..23` and `24..27` (`40` unique weight layers + `8` exact cloned layers, `6` GDN + `2` QSA, while keeping all `48` logical recurrent GDN and QSA KV states strictly separate and unaliased).

### Architecture & Formal Verification
1. **Lean 4 Formal Proofs & `LowRustIR` (`spec/LeanSonic/Proofs/Agnes31FlashSupport.lean`)**:
   - Proves `agnes31_cloned_layers_count_exact` (`40 + 8 = 48`), `agnes31_canonical_layer_idempotent`, `agnes31_canonical_preserves_layer_type` (`canonical(l) % 4 = l % 4`), `agnes31_canonical_never_aliases_ple` (`canonical(l) < l -> l ≠ 1`), **`gdn_qsa_logical_state_index_injective`** (State-Weight Non-Aliasing Theorem: logical GDN/QSA mutable state indices remain strictly injective across `0..47`), and `agnes31_dedup_pro4500_unlocks_pf_w8` (`20,600 + 8,192 < 32,122`).
   - Emits `AGNES31_UNIQUE_WEIGHT_LAYERS_SSOT = 40`, `AGNES31_CLONED_WEIGHT_LAYERS_SSOT = 8`, `AGNES31_CLONE_SRC_START_SSOT = 16`, `AGNES31_CLONE_SRC_SPAN_SSOT = 4`, `AGNES31_CLONE_REPEAT_COUNT_SSOT = 3`, and 2 new `LowRustIR` guards (`can_alias_layer_weights_1773_ir`, `dedup_effective_moe_layers_1773_ir`).
   - Total verified specification: **`13,868` theorems across `255` project modules** (`+14` theorems, `0 sorry`, `0` custom axioms, `135/135` spec-mutation kills, Critical Domain `100.0%` verified / `0` unverified magic literals).
2. **Exact Two-Stage Detection & Zero-Copy `Arc` Aliasing**:
   - `detect_canonical_weight_layers_1773` uses Stage-1 fast edge fingerprints (`< 1 ms` on non-cloned checkpoints such as `Qwen4-35B-A3B`) followed by Stage-2 **100% full byte-for-byte tensor equality** across all read-only layer weights, gated by `can_alias_layer_weights_1773_ir`.
   - `DeviceBuf::alias_readonly_shared(&mut self)` promotes canonical read-only weight buffers in-place to `DeviceBufBacking::ArenaSlice(Arc<DeviceBuf>)` (`0 B` extra VRAM, exact-once `cuMemFree_v2` on final `Drop`, fails closed on `VmmCow`), deduplicating dense attention/HC/router/shared-expert weights, `MoeWeightsGpu` (`NVFP4` / `FP8` / `FLIST` / `BF16`), QSA indexer projections, and `FP8`/`NVFP4` prefill planes while allocating all mutable GDN/QSA state buffers strictly fresh per logical layer `0..num_layers`.
   - Diagnostic toggle `LEANSONIC_Q4_DEDUP_LAYERS=0` disables dedup for controlled A/B benchmarking.

---

## Verification Gates

| Gate | Result |
| :--- | :--- |
| **Lean 4 Formal Spec (`lake build` + `check_lean_axioms`)** | **`13,868` theorems / `255` modules**, `0 sorry`, `0` custom axioms, `receipt.v1.json` synced |
| **`compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77`** | **`0 errors`** on `Agnes-3.1-Flash-NVFP4` Native MTP (`--spec auto`) & Multi-Slot `C=4` (`--spec 4`), including `Arc`-aliased `Drop` teardown |
| **`0-ULP` Bit-Exact Parity (`DEDUP=0` vs `DEDUP=1`)** | **`100% 0-ULP`**: identical `prefill_logits_sha256`, `tokens_sha256`, and `final_logits_sha256` on `RTX PRO 5000` (`16K` Prefill, Solo, MTP Prose, MTP Struct, `12/12` `C=16 MULTISEQ CHECK PASS`) and on `RTX PRO 4500` pinned (`PF_W8=0`, `MAX_PF_BATCH=2048` `16K` `d9bec2d0...` + Solo `3b8fdb6d...`) |
| **`Qwen4-35B-A3B` Non-Regression Check** | `40/40` unique (`0` cloned), `22.20 / 71.12 GiB` VRAM unchanged, identical `tokens_sha256=b19e0aec...` & `final_logits_sha256=0d7428fc...` |

---

## Physical Dual-Blackwell Interleaved `N = 6` ABBA Results (`ABBAABBAABBA`, `NVFP4` KV, `PresetB-Q6Q8`)

Baseline **A** = `LEANSONIC_Q4_DEDUP_LAYERS=0` (`48` unique physical weight layers); Candidate **B** = `LEANSONIC_Q4_DEDUP_LAYERS=1` (default, `40/48` unique, `-8` cloned layers). Medians across `N = 6` interleaved pairs.

### 1. NVIDIA RTX PRO 5000 Blackwell (`72 GB` VRAM) — Pure Weight Dedup + L2 Cache Reuse (`100% 0-ULP` Across Every Run)

| Workload | Baseline **A** (`DEDUP=0`) | Dedup **B** (`DEDUP=1`) | Delta | Pair Wins | Parity |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **VRAM Residency (`16K` / `C=16`)** | `26.21` / `26.20 GiB` | **`22.22` / `22.21 GiB`** | **`-3.99 GiB` (`-15.22%`)** | **`6/6`** | Matches `Qwen4-35B` (`22.20 GiB`) |
| **Solo `B=1` Prose (`gen=256`, `spec=0`)** | `262.30 tok/s` | **`265.10 tok/s`** | **`+1.07%`** | **`6/6`** | `100% 0-ULP` (`a07cb1c6...`) |
| **Native MTP Prose (`gen=256`, `spec=auto`)** | `488.00 tok/s` | **`488.40 tok/s`** | `+0.08%` | `5/6` | `100% 0-ULP` (`a07cb1c6...`) |
| **Native MTP JSON Struct (`gen=256`, `spec=auto`)** | `597.60 tok/s` | **`597.70 tok/s`** | `+0.02%` | `5/6` | `100% 0-ULP` (`c1bc37e0...`) |
| **Multi-Slot `C=16` Decode (`spec=4`, `gen=64`)** | `1,222.60 tok/s` | **`1,225.25 tok/s`** | **`+0.22%`** | **`6/6`** | `12/12` `MULTISEQ CHECK PASS` |
| **Multi-Slot `C=16` E2E (`1140` PF + `1008` Dec)** | `778.55 tok/s` | **`780.10 tok/s`** | **`+0.20%`** | **`6/6`** | `16/16 0-ULP` every run |
| **`16K` Warm Prefill (`synth:16384`)** | `22,989.25 tok/s` | `22,948.45 tok/s` | `-0.18%` | `3/6` | `100% 0-ULP` (`8f576cd5...`) |

### 2. NVIDIA RTX PRO 4500 Blackwell (`32 GB` VRAM) — Dedup Unlocks `FP8` Prefill Planes (`build_pf_w8`) & Cross-GPU Parity

On `32 GB` GPUs, `build_pf_w8` (`FP8` prefill planes, `~1.66 GiB`) requires `free_after >= 8 GiB`. Previously `Agnes` left only `7.21 GiB` free (`24.16 / 31.37 GiB`), keeping `FP8` prefill disabled. With `-3.99 GiB` weight dedup, free VRAM jumps to `10.86 GiB` (`20.51 GiB` used with `LEANSONIC_Q4_PF_W8=0`, `-3.65 GiB` and `7.58 → 3.51 s` load), automatically unlocking `build_pf_w8` while **still saving `-1.99 GiB` net VRAM (`22.17 / 31.37 GiB`, `9.20 GiB` free)** and bringing `RTX PRO 4500` into **bit-exact cross-GPU generation parity with `RTX PRO 5000 (72 GB)`** (`a07cb1c6...` & `c1bc37e0...`)!

| Workload (Default Out-of-the-Box) | Baseline **A** (`DEDUP=0`) | Dedup **B** (`DEDUP=1`, `FP8` PF Unlocked) | Delta | Pair Wins | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **VRAM Residency (`16K` / `C=16`)** | `24.16` / `24.15 GiB` | **`22.17` / `22.16 GiB`** (`20.51 GiB` w/ `PF_W8=0`) | **`-1.99 GiB` (`-8.24%`)** (`-3.65 GiB` pure) | **`6/6`** | `9.20 GiB` free (`+1.99 GiB` headroom even w/ `FP8` PF) |
| **`16K` Cold Prefill (`synth:16384`)** | `17,225.15 tok/s` | **`17,687.35 tok/s`** | **`+2.68%`** | **`6/6`** | `FP8` prefill auto-unlocked |
| **`16K` Warm Prefill (`synth:16384`)** | `18,191.25 tok/s` | **`18,593.25 tok/s`** | **`+2.21%`** | **`6/6`** | `FP8` prefill auto-unlocked |
| **Short-Prompt Prefill (`43–46` tok)** | `33.91 ms` | **`29.30 ms`** | **`-13.61%`** | **`6/6`** | `-4.61 ms` TTFT reduction |
| **Solo `B=1` Prose (`gen=256`, `spec=0`)** | `208.05 tok/s` | **`210.20 tok/s`** | **`+1.03%`** | **`6/6`** | Matches `PRO 5000` SHA `a07cb1c6...` |
| **Native MTP Prose (`gen=256`, `spec=auto`)** | `281.40 tok/s` | **`378.95 tok/s`** | **`+34.67%`**\* | **`6/6`** | Matches `PRO 5000` SHA `a07cb1c6...` (`62.7%` acc) |
| **Native MTP JSON Struct (`gen=256`, `spec=auto`)** | `464.90 tok/s` | `460.05 tok/s` | `-1.04%`\* | `0/6` | `8.68 → 8.67 ms/win`; matches `PRO 5000` SHA `c1bc37e0...` |
| **Multi-Slot `C=16` Prefill (`1140` tok)** | `1,956.35 tok/s` | **`2,227.75 tok/s`** | **`+13.87%`** | **`6/6`** | `FP8` prefill auto-unlocked |
| **Multi-Slot `C=16` Decode (`spec=4`, `gen=64`)** | `1,113.40 tok/s` | **`1,114.80 tok/s`** | **`+0.13%`** | **`6/6`** | `12/12` `MULTISEQ CHECK PASS` |
| **Multi-Slot `C=16` E2E (`1140` PF + `1008` Dec)** | `677.40 tok/s` | **`711.90 tok/s`** | **`+5.09%`** | **`6/6`** | `16/16 0-ULP` every run |

*\*On `RTX PRO 4500`, unlocking `FP8` prefill (`build_pf_w8`) changes the initial prefill precision path from `Q6/BF16` to `FP8`, aligning `PRO 4500`'s greedy trajectory bit-for-bit with `PRO 5000 (72 GB)`. On Prose (`a07cb1c6...`), MTP acceptance rises (`62.7%`) yielding `+34.67%`; on JSON Struct (`c1bc37e0...`), window count shifts `63 → 64` while per-window latency improves (`8.68 → 8.67 ms/win`). With `LEANSONIC_Q4_PF_W8=0` and `LEANSONIC_Q4_MAX_PF_BATCH=2048`, `DEDUP=0` and `DEDUP=1` are `100% 0-ULP` bit-exact (`16K` `d9bec2d0...`, Solo `3b8fdb6d...`).*

---

## Reproduction Commands

```bash
# Unit & mutation-guard tests (Lean SSOT IR + exact dedup + 1-byte mutation fail-closed + PLE/layer-type guards)
cargo test -p leansonic-core --test agnes31_flash_nvfp4

# A/B comparison (DEDUP=0 vs default DEDUP=1) on Agnes-3.1-Flash-NVFP4
LEANSONIC_KV=nvfp4 LEANSONIC_CTX=18432 LEANSONIC_Q4_DEDUP_LAYERS=0 \
  ./target/release/leansonic bench --weights ./weights/agnes-3.1-flash-nvfp4 --tokens synth:16384 --gen 1 --spec 0 --repeat 2
LEANSONIC_KV=nvfp4 LEANSONIC_CTX=18432 LEANSONIC_Q4_DEDUP_LAYERS=1 \
  ./target/release/leansonic bench --weights ./weights/agnes-3.1-flash-nvfp4 --tokens synth:16384 --gen 1 --spec 0 --repeat 2

# Multi-Slot C=16 with automatic 16/16 0-ULP check
LEANSONIC_KV=nvfp4 ./target/release/leansonic multiseq \
  --weights ./weights/agnes-3.1-flash-nvfp4 --mixed --seqs 16 --spec 4 --ctx 2048 --gen 64
```
