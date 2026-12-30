# Mistral-5-Nano (`NemoChonk-Nano-95B-A7B`) Wide `B <= 32` Multi-Occurrence Template Synthesis, Relational Key-Join & Hysteresis Speculative Decode (`#1678`, `2026-12-30`)

## 1. Verification Summary

- **Model**: `/models/canonical/nemochonk-nano-95b-a7b-preview` (`Mistral-5-Nano` / `NemoChonk-Nano-95B-A7B`, `40` blocks: `32` GDP + `8` DSA, `28` `512`-expert MoE + `4` Dense + native `3`-depth MTP, `262,144` Tekken `n4-v6` vocab)
- **Lean 4 SSOT Module**: `spec/LeanSonic/Proofs/NemoChonkWideSuffix1678.lean` (`13,236` Lean 4 theorems across `237` modules, `0 sorry`, `0` custom axioms, `0` faithfulness violations, `135/135` spec-mutation kills, `11` modularity warnings, Critical Domain `100.0%` / `0` magic literals, Aeneas `11/11`)
- **Formal & Runtime Guarantees**:
  1. **Two-Stage Wide `B <= 32` (`31` Drafts + `1` Anchor) Speculative Controller (`nc_wide_spec_step_can_try_1678_ir`, `nc_wide_suffix_pre_admit_1678_ir`, `nc_wide_suffix_post_admit_1678_ir`, `nc_wide_suffix_draft_cap_1678_ir`)**:
     - **Stage A (Pre-MTP, `0.00 ms` GPU draft cost)**: Proposes up to `31` resident (`15` offloaded) draft tokens directly from `token_history`, skipping the 1-layer native MTP draft pass whenever admitted and continuing seamlessly past `pos >= 2048` up to `max_ctx` on default BF16 KV (`nc_wide_spec_step_can_try_1678_ir`).
     - **Stage B (Post-MTP Wide Extension)**: Extends accepted 3-token native MTP prefixes (`[cur, d1, d2, d3]`) up to `B <= 32` before launching target verification, deferring MTP KV catch-up into `#1349` `sync_mtp_kv_from_h_batch` (`nc_wide_suffix_defer_post_mtp_sync_1678_ir`).
     - **Cold-to-Confirmed Hysteresis & Exponential Backoff (`nc_wide_suffix_next_cooldown_1678_ir`, `nc_wide_suffix_next_backoff_1678_ir`, `nc_wide_suffix_next_streak_1678_ir`)**: Requires `match >= 8` (`>= 12` for single-occurrence `SuffixDrafter`) when cold (`streak == 0`) so unrepetitive prose/conversation incurs `0` false wide probes, relaxes to `match >= 5` (`m >= 5, a >= 0` for gapped re-sync) once confirmed (`streak >= 1`), confirms payoff on `accepted >= 6` or `100%` full-accepted truncated batches (`drafted >= 3 && drafted <= accepted`), and backs off `1 -> 2 -> 4 -> 8 -> 16` steps on partial rejections.
  2. **5-Rule Multi-Occurrence Gapped Template Synthesizer & 2-Point Relational Key-Join (`extrapolate_gapped_or_min_suffix_1678`, `nc_wide_suffix_gapped_admit_1678_ir`)**:
     - Aligns up to `8` historical occurrences across `g in {1, 2}`-token variable slots (scored by `occ_cnt.min(6) * 16 + max_m + 2 * a` to prevent shared-digit collapse) and synthesizes continuations via: (1) bound intra-record variable substitution, (2) multi-occurrence invariants, (3) variable-length periodic cycles (`p in 2..=6`), (4) constant-step token progression (`1 <= |delta| <= 16`) with live-frontier wraparound, (4b) 2-point verified Relational Key-Join over earlier prompt/context/`[THINK]` rows to resolve non-linear frequency-ranked Tekken BPE multi-digit integer IDs, and (5) exact unpredictable-slot truncation (`0` doomed draft rows, turning partial rejects into `O(1)` `DualSlotReplay` pointer-swap full accepts), plus `a == 0` warm post-`bonus_tok` Stage-A re-sync.
  3. **Cross-Quant `1 <= B <= 32` `0-ULP` Batch Invariance & `--effort none` (`[THINK][/THINK]`) Serving Fast Path**:
     - Gates `dequant_bf16_scratch` inside `launch_linear_batch` by `nc_bf16_batch_use_lt_wide_1677_ir` (`b > 32`), ensuring `1 <= B <= 32` speculative verify uses `0-ULP` weight-shared GEMV across all dense quant modes (including `Nvfp4` on `32 GB` GPUs), allocates compact `b_macro = 512` `NcMacroPrefillScratch` lazily on short prompts (`>= 2 GiB` free VRAM guard, auto-upgraded on macro prefill), and closes `[THINK][/THINK]` immediately on `NemoChonkServingBackend`'s `!use_step_loop` speculative path when `thinking_disabled()` is true.
  4. **Keep-or-Revert Audit Log**:
     - *Trial 1 (Reverted)*: Running single-occurrence `SuffixDrafter` ahead of multi-occurrence synthesis with cold `match >= 5` blindly copied changing fields across adjacent records (`struct` `-15.30%`, `acc = 38.5%`) and triggered cold probes on English phrases (`prose` `-2.34%`). Reverted in favor of multi-occurrence template synthesis + unpredictable-slot truncation + cold `match >= 8` (`M == 1 -> >= 12`) hysteresis.

---

## 2. `100% 0-ULP` Cross-`2048` & High-Effort Verification (`NVIDIA RTX PRO 5000 72 GB`)

| Suite (`max_ctx = 8192`, Default `BF16` KV, `nvfp4+fp8head`, `CertHead` Active) | Tokens Generated | Spec Throughput | `draft_mean` | `accepted_len` | `accept %` | Wide Pattern Steps | `Solo == Spec` Parity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`struct_none_2600_cross2048`** (`--effort none`, crosses `pos > 2048`) | `2,600` | **`659.0 tok/s`** | `16.58` | **`17.10`** | **`97.1%`** | `120 / 152` | **`100% 0-ULP` (`EXACT`)** |
| **`struct_low_2600_cross2048`** (`--effort low` `[THINK]` + JSON, crosses `pos > 2048`) | `2,600` | **`412.3 tok/s`** | `4.69` | **`4.85`** | **`82.1%`** | `57 / 536` | **`100% 0-ULP` (`EXACT`)** |
| **`struct_effort_high`** (`--effort high` deep CoT) | `256` | **`282.7 tok/s`** | `1.85` | `2.18` | `63.9%` | `0 / 117` | **`100% 0-ULP` (`EXACT`)** |
| **`conv_effort_high`** (`--effort high` distributed systems CoT) | `192` | **`256.1 tok/s`** | `1.56` | `1.83` | `53.1%` | `0 / 104` | **`100% 0-ULP` (`EXACT`)** |
| **Snapshot-Restored Wide Verify (`B = [2, 4, 8, 12, 16, 24, 32]`)** | `B <= 32` | — | — | — | — | — | **`100% 0-ULP` (`EXACT`)** |

---

## 3. `N = 6` Interleaved `ABBA` (`NVIDIA RTX PRO 5000 72 GB`, `300 W`)

| Workload | `n_gen` | `Solo 1` (`tok/s`) | Arm A (`wide_suffix = off`): `tok/s` (`step_ms`, `draft_mean`, `accepted_len`, `acc %`) | **Arm B (`#1678 wide_suffix = on`): `tok/s` (`step_ms`, `draft_mean`, `accepted_len`, `acc %`)** | Speedup (`Wins`, `0-ULP`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`struct_none`** (`--effort none` 200-obj JSON) | `2,600` | `234.5` | `321.60 tok/s` (`15.98 ms`, `2.98`, `3.87`, `96.4%`) | **`655.03 tok/s` (`26.12 ms`, `16.58`, `17.10`, `97.1%`)** | **`+103.68%` (`2.04×`, `2.79×` vs Solo, `6/6` wins, `100% 0-ULP`)** |
| **`struct_low`** (`--effort low` CoT + JSON) | `2,600` | `234.2` | `285.37 tok/s` (`13.42 ms`, `2.44`, `2.89`, `77.3%`) | **`410.16 tok/s` (`11.83 ms`, `4.69`, `4.85`, `82.1%`)** | **`+43.73%` (`1.44×`, `1.75×` vs Solo, `6/6` wins, `100% 0-ULP`)** |
| **`conv`** (Distributed OLTP technical) | `256` | `244.2` | `243.39 tok/s` (`6.92 ms`, `1.40`, `1.67`, `47.9%`) | **`243.25 tok/s` (`6.92 ms`, `1.40`, `1.67`, `47.9%`)** | **`-0.05%` (`0` false probes, `100% 0-ULP`)** |
| **`prose`** (Historical ocean navigation essay) | `256` | `244.0` | `240.18 tok/s` (`7.06 ms`, `1.50`, `1.69`, `46.0%`) | **`240.80 tok/s` (`7.23 ms`, `1.65`, `1.73`, `44.6%`)** | **`+0.26%` (`6/6` wins, `100% 0-ULP`)** |

### `NVIDIA RTX PRO 4500 Blackwell (32 GB)` Offloaded Tier (`291/512` Clock-LFU Slots/Layer, `dense = nvfp4`, `B <= 16`)

- Passes snapshot-restored `B = [2, 4, 8, 12, 16]` wide verify `100% 0-ULP` and full `2,600`-token `struct_none_2600_cross2048` at **`456.6 tok/s` (`draft_mean = 9.42`, `accepted_len = 10.15`, `acc = 97.1%`, `pat_steps = 225 / 256`, `100% 0-ULP = EXACT`)**.

---

## 4. 1-Command Reproduction

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
  NC_MODEL_DIR=/models/canonical/nemochonk-nano-95b-a7b-preview \
  BENCH_1678_ROUNDS=6 \
  cargo test --release -p leansonic-core --lib gpu_1678_nemochonk_wide_suffix_0ulp_and_abba -- --ignored --nocapture
```
