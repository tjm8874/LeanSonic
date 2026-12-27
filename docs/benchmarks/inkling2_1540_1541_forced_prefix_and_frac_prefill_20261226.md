# Inkling-2-Mini Forced-Prefix Batched Verify (`#1540`) & Fractional Prefill DFlash-2 8-Row Block Skip (`#1541`) — Blackwell Verification Receipt (`2026-12-26`)

## Scope & Verdict

- **Issues**: `#1540` (NamedFunction post-thinking forced JSON prefix batched verify) & `#1541` (Fractional prefill DFlash-2 8-row block skip + remaining-window disconnect retry resume)
- **Hardware**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`, `PCI_BUS_ID` GPU 1)
- **Model & Config**: Official `Inkling-2-Mini` (`NVFP4` + `MXFP8` + `BF16`, `24/24` resident expert layers, `FP16 KV`), `LEANSONIC_SEQS=2`, `LEANSONIC_CTX=40960`, `LEANSONIC_DRAFTER=dflash2`, `spec=7`, greedy
- **Verdict**: **KEEP BOTH (`#1540` + `#1541`)** — `100% 0-ULP` parity, `0` Compute Sanitizer errors (`memcheck --padding 65536`, `synccheck`, `initcheck`), `+0 B` resident VRAM, `6/6` ABBA wins across all target lengths, and `no_normal_contender` + `MAX_SPEC_TOKENS (8)` cliff protection holding `C=2` mixed normal-chat `p95 ITL` at `+0.01%` (`<= +2%`).

## Gate 1 — Formal Verification (Lean 4)

- Module: `spec/LeanSonic/Proofs/Inkling2ForcedPrefixAndFracPrefill1540_1541.lean`
- Totals: **`11,616` theorems across `189` modules**, `0 sorry`, `0` custom axioms, `SPEC FAITHFULNESS PASS (0 violations)`, Aeneas `#1499` positive control `11/11` GREEN, `docs/benchmarks/receipt.v1.json` synced.
- Emitted `LowRustIR` (`crates/leansonic-core/src/generated_low_ir.rs`):
  - `#1540`: `ink2_forced_prefix_batch_eligible_1540_ir`, `ink2_forced_prefix_batch_width_1540_ir`, `ink2_forced_prefix_continue_next_row_1540_ir`, `ink2_forced_prefix_keep_rows_1540_ir`
  - `#1541`: `ink2_prefill_df2_keep_tail_1541_ir`, `ink2_df2_incomplete_reuse_ok_1541_ir`

## Gate 3 — Differential `0-ULP` Parity & Gate 5 — Compute Sanitizer

- **CPU Unit Tests** (`cargo test --bin leansonic serve_batch::tests`): `9/9 PASS` including `#1540` width `1, 3..7` bounds, fair spare-row allocator, EOS/cancel/`<|content_thinking|>`/`<|content_text|>`/`max_new` fault injections, and `#1541` `163,845`-case `(start_pos × add_len)` exhaustive ring completeness + retry matrix (`4095`, `4088`, `4087`, `4096`).
- **GPU `0-ULP` Parity (`RTX PRO 5000 72 GB`)**:
  - `#1541`: `P ∈ {3072, 4095, 4096, 18431}` baseline == fractional (`target logits` bit-exact, initial DFlash-2 draft exact, effective `2048`-token ring exact, `16`-token greedy decode exact).
  - `#1541` Disconnect Retry (`4095` chunk-1 → `ctx_end=2048, lo=2040`): `4095` (`+2047`, resume), `4088` (`+2040`, resume), `4087` (`+2039`, cold reset) ALL `0-ULP` EXACT vs cold prefill.
  - `#1540`: `C=1 1K` (`flen ∈ {3, 7, 8, 12, 24}`) & `C=2 MIXED` (`chat=48`, `tool=40`) `spec=0 == Arm A == Arm B` `0-ULP` EXACT.
- **Compute Sanitizer (`RTX PRO 5000 72 GB`, `INK2_1540_1541_MODE=sanitizer`)**:
  - `compute-sanitizer --tool memcheck --padding 65536`: **`0 errors`**
  - `compute-sanitizer --tool synccheck`: **`0 errors`**
  - `compute-sanitizer --tool initcheck`: **`0 errors`**
- **VRAM**: Resident `+0 B` (reuses existing `verify_round` scratch; runtime free-VRAM delta `2.00 MiB << +16 MiB`, `0 OOM`).

## Gate 4 — Interleaved `N=6` ABBA Performance (`RTX PRO 5000 72 GB`)

### `#1541` — Fractional Prefill DFlash-2 8-Row Block Skip

| Prompt Length | Arm A (`#1524` B1+B2) | Arm B (`#1541` Frac Skip) | Delta | ABBA Wins | Notes |
|---:|---:|---:|---:|---:|---|
| `3,072` | `241.88 ms` | `235.88 ms` | **`-2.48%`** | **`6/6`** | Skips `1,024` out-of-window DF2 rows |
| `4,095` | `325.87 ms` | `313.88 ms` | **`-3.68%`** | **`6/6`** | Skips `2,040` rows (`512 → 257` 8-row blocks) |
| `4,096` (control) | `315.27 ms` | `315.32 ms` | `+0.01%` | `3/6` | Exact `2,048` multiple (neutral control) |
| `18,431` | `1,498.59 ms` | `1,486.49 ms` | **`-0.81%`** | **`6/6`** | Skips `2,040` rows on penultimate chunk (`-12.1 ms`) |

### `#1540` — NamedFunction Post-Thinking Forced JSON Prefix Batched Verify

| Workload | Context | Prefix IDs | Verify Rounds (`A → B`) | Prefix Latency (`A → B`) | Prefix Delta (Wins) | Total Latency (`A → B`) | Total Delta |
|---|---|---:|---:|---:|---:|---:|---:|
| `C=1` control | `1K` | `3` | `6 → 6` | `11.88 → 11.88 ms` | `-0.03%` (`3/6`) | `53.83 → 53.80 ms` | `-0.04%` |
| `C=1` forced | `1K` | `7` | `11 → 6` | `35.22 → 12.09 ms` | **`-65.69%` (`6/6`)** | `82.86 → 59.86 ms` | **`-27.75%`** |
| `C=1` forced | `1K` | `8` | `12 → 6` | `40.94 → 13.58 ms` | **`-66.83%` (`6/6`)** | `88.80 → 61.59 ms` | **`-30.65%`** |
| `C=1` forced | `1K` | `12` | `16 → 7` | `64.30 → 23.42 ms` | **`-63.58%` (`6/6`)** | `118.51 → 77.90 ms` | **`-34.27%`** |
| `C=1` forced | `1K` | `24` | `27 → 9` | `132.88 → 51.46 ms` | **`-61.27%` (`6/6`)** | `175.32 → 93.97 ms` | **`-46.40%`** |
| `C=1` control | `16K` | `3` | `6 → 6` | `12.73 → 12.73 ms` | `-0.01%` (`3/6`) | `83.11 → 83.09 ms` | `-0.03%` |
| `C=1` forced | `16K` | `7` | — | `37.84 → 13.64 ms` | **`-63.95%` (`6/6`)** | `93.96 → 70.08 ms` | **`-25.41%`** |
| `C=1` forced | `16K` | `8` | — | `44.00 → 15.44 ms` | **`-64.92%` (`6/6`)** | `105.05 → 76.82 ms` | **`-26.87%`** |
| `C=1` forced | `16K` | `12` | — | `69.11 → 26.42 ms` | **`-61.76%` (`6/6`)** | `134.12 → 92.06 ms` | **`-31.36%`** |
| `C=1` forced | `16K` | `24` | — | `142.94 → 58.25 ms` | **`-59.25%` (`6/6`)** | `193.77 → 109.84 ms` | **`-43.31%`** |
| `C=2` mixed (`no_normal_contender` guard) | `1K` | `24` | — | `172.25 → 172.26 ms` | `+0.01%` (`2/6`) | Chat `p95 ITL`: `7.94 → 7.94 ms` | **`+0.01%` (`<= 2%`)** |

> **Hardware-Physics Finding (`C=2` Mixed MoE Coupon-Collector Cliff)**: An earlier unguarded `C=2` mixed trial expanded `b_len` from `2` to `8` rows while a normal chat stream was active, which cut forced-prefix latency `-64.96%` and reduced chat total time `-22.6%` (`305.80 → 236.80 ms`), **but** raised single-round MoE unique-expert reads and pushed the co-running chat stream's `p95 ITL` from `7.83 ms` to `15.01 ms` (`+91.74% > +2%`). Adding the Lean-verified `no_normal_contender` guard (plus `MAX_SPEC_TOKENS = 8` fast `verify_moe` cap) keeps `C=2` mixed normal-chat `p95 ITL` at **`+0.01%`** while preserving the full **`-59.25%` to `-66.83%`** (`6/6` wins) speedup on all solo and all-forced rounds.

## Reproduction

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
LEANSONIC_SEQS=2 LEANSONIC_CTX=40960 LEANSONIC_DRAFTER=dflash2 \
LEANSONIC_DFLASH2_DIR=./weights/inkling2-dflash2 \
INK2_TEST_MODEL_DIR=./weights/inkling2-original \
INK2_1540_1541_MODE=all INK2_1540_1541_PAIRS=6 \
cargo test --release -p leansonic-cli --bin leansonic \
  serve_batch::tests::gpu_1540_1541_inkling2_forced_prefix_and_frac_prefill_pro5000 \
  -- --ignored --exact --nocapture
```
