# Inkling-2-Mini Multi-Slot Chunked Prefill (`#1524`) & Tool-Forced Unconstrained Thinking Speculation (`#1523`) — Blackwell Receipt (`2026-12-26`)

## Summary

- **Lean 4 Formal SSOT**: `spec/LeanSonic/Proofs/Inkling2BatchPrefillAndToolSpec1523_1524.lean` (`11,260` theorems across `183` modules, `0 sorry`, `0` custom axioms, `0` faithfulness violations, `11` modularity warnings, Aeneas `#1499` `11/11` PASS).
- **Hardware & Engine**: `NVIDIA RTX PRO 5000 72GB Blackwell` (quiet `2 MiB / 0%`), official `Inkling-2-Mini` (`24/24` resident layers, `FP16` KV, `LEANSONIC_SEQS=2`, `LEANSONIC_CTX=40960`, `LEANSONIC_DRAFTER=dflash2`, `spec=7`, greedy).
- **Additional Resident GPU VRAM**: **`+0 B`** (zero new persistent GPU allocations).
- **Correctness (`Gate 3`)**:
  - CPU exhaustive Red→Green: `312,500`-case 5-token boundary model (`#1523`) + `163,845`-case `(start_pos, add_len)` DFlash-2 ring model (`#1524`) — **`0` mismatches**.
  - Physical GPU `0-ULP` parity:
    - `#1524`: All `7` boundary lengths `[2048, 2049, 4095, 4096, 16384, 16385, 32768]` (`A == B1 == B1+B2` raw-bit target logits, DFlash-2 initial draft, effective attended ring, 16-tok greedy continuation) + post-disconnect branches (`+1` reset, `+2047` reset, `+2048` reuse) **`100% 0-ULP` EXACT**.
    - `#1523`: `spec=0 == Arm A == Arm B` **`100% 0-ULP` EXACT** across `NamedFunction` and `Required` workloads including natural `<|content_text|>` (`200_004`) thinking close transitioning directly into forced tool prefix (`hit_tool=true`).
- **Memory & Concurrency Safety (`Gate 5`)**: `compute-sanitizer` `memcheck --padding 65536`, `synccheck`, and `initcheck` **`0 errors`**.

---

## 1. Issue `#1524` — Multi-Slot Chunked Prefill `outer_remaining` (`B1` + `B2`)

- **Arm A (Baseline)**: Each `2,048`-token outer chunk calls `prefill_tokens(slice)` with `outer_remaining = 0` (runs `BatchHeadMode::LastOnly` + 4 B D2H + full 2,048-row DFlash-2 tap/FC/KV projection on every intermediate chunk).
- **Arm B1**: Passes `outer_remaining = prompt.len() - end`; skips intermediate LM head (`BatchHeadMode::None`), D2H, and forbid-thinking resample whenever `outer_remaining > 0`, maintaining chunk-boundary `sync_compute()` and clearing `logits_dirty`.
- **Arm B1+B2**: Additionally sets `df2_keep_tail = 0` whenever `outer_remaining >= DF2_WINDOW (2048)` while tracking per-sequence DFlash-2 `(ctx_end, lo)` completeness (`ink2_df2_ring_complete_1524_ir`) and forbidding unsafe `< 2048`-token suffix reuse after disconnect (`ink2_df2_incomplete_reuse_ok_1524_ir`).
- **Keep-or-Revert Decision**: **KEEP `B1+B2` Default ON** (`+0 B` VRAM, `6/6` ABBA wins at `16K` and `32K`, **`-6.03%`** / **`-6.14%`** vs Arm A and **`-5.93%`** / **`-6.00%`** vs Arm B1, `-0.03%` neutral at `2K`).

| Prompt Length (`N=6` ABBA) | Arm A (Median) | Arm B1 (vs A) | Arm B1+B2 (vs B1 / vs A) | ABBA Wins (`B1+B2` vs `B1` / `A`) |
| :--- | :---: | :---: | :---: | :---: |
| `2,048` (short control) | `164.46 ms` | `164.42 ms` (`-0.02%`, `4/6`) | `164.41 ms` (`-0.01%` / `-0.03%`) | `4/6` / `3/6` (neutral) |
| **`16,384` (8 chunks)** | `1,433.17 ms` | `1,431.61 ms` (`-0.11%`, `6/6`) | **`1,346.74 ms`** (**`-5.93%`** / **`-6.03%`**) | **`6/6`** / **`6/6`** |
| **`32,768` (16 chunks)** | `3,068.62 ms` | `3,063.97 ms` (`-0.15%`, `6/6`) | **`2,880.06 ms`** (**`-6.00%`** / **`-6.14%`**) | **`6/6`** / **`6/6`** |

---

## 2. Issue `#1523` — Tool-Forced Unconstrained Thinking Speculative Decode

- **Arm A (Baseline)**: `inkling_spec_rem_budget_1210` returned `0` whenever `tool_enforcer.is_forcing_active()`, forcing 1-row sequential verification throughout the entire `<|content_thinking|>` phase.
- **Arm B (`#1523`)**: Resumes ContextCopy + DFlash-2 (`K=7`) speculation ONLY when `in_thinking && !forbid_thinking && step_mode() == 0 && remaining_thinking().is_none()` (`ink2_tool_force_allow_thinking_spec_1523_ir`), truncates all candidates strictly before `TOK_CONTENT_TEXT (200_004)` without re-proposing when head is close (`clear_draft_sel_pending_1523` on zero-len truncation), and halts verify-slot consumption on natural thinking close (`ink2_tool_force_stop_on_natural_close_1523_ir`) so the next 1-row step runs mode 2/4 forcing identically to `spec=0`.
- **Keep-or-Revert Decision**: **KEEP Default ON** (`+0 B` VRAM, `100% 0-ULP` vs `spec=0`, **`6/6` ABBA wins** across all 3 workloads, **`-39.73%` to `-46.67%`** time-to-first-tool-delta reduction and **`-23.71%` to `-42.31%`** total completion reduction — far above the `>= 5%` & `>= 5/6` gate).

| Workload (`N=6` ABBA, `K=7`) | Thinking Tokens | Tool Close | Verify Rounds (`A → B`) | Time to First Tool Delta (`A → B`) | Total Time (`A → B`) | ABBA Wins |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`math_named_close`** (`NamedFunction`, `low`) | `192` | `true` (`348` tok) | `239 → 112` (**`2.13×`**) | `1,093.57 → 659.11 ms` (**`-39.73%`**, `1.66×`) | `1,529.86 → 1,095.79 ms` (**`-28.37%`**) | **`6/6`** |
| **`code_req_close`** (`Required`, `low`) | `142` | `true` (`370` tok) | `221 → 122` (**`1.81×`**) | `811.86 → 432.94 ms` (**`-46.67%`**, `1.88×`) | `1,589.52 → 1,212.58 ms` (**`-23.71%`**) | **`6/6`** |
| **`search_named_long`** (`NamedFunction`, `high`) | `511` | length (`512` tok) | `511 → 165` (**`3.10×`**) | `2,886.10 → 1,664.87 ms` (**`-42.31%`**, `1.73×`) | `2,886.10 → 1,664.87 ms` (**`-42.31%`**) | **`6/6`** |

---

## Reproduction

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
  LEANSONIC_SEQS=2 LEANSONIC_CTX=40960 LEANSONIC_DRAFTER=dflash2 \
  LEANSONIC_DFLASH2_DIR=./weights/inkling2-dflash2 INK2_TEST_MODEL_DIR=./weights/inkling2-original \
  INK2_1523_1524_PAIRS=6 \
  cargo test --release -p leansonic-cli --bin leansonic serve_batch::tests::gpu_1523_1524_inkling2_prefill_and_tool_spec_pro5000 -- --ignored --exact --nocapture
```
