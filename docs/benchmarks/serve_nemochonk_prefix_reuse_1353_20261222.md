# Issue `#1353`: Mistral-5-Nano OpenAI HTTP `serve` Backend & Cross-Model `C=1` Multi-Turn `0-ULP` Prefix Reuse

- **Date**: `2026-12-22`
- **Target Architecture**: NVIDIA Blackwell (`sm_120a`) — dual-GPU physical verification (`RTX PRO 5000 72 GB` + `RTX PRO 4500 32 GB`)
- **Lean 4 SSOT Proofs**: `spec/LeanSonic/Proofs/NemoChonkVerifyIdxShare1292.lean` (`0 sorry`, `0` custom axioms)
  - `irInk2C1PrefixReuseLen1353Fn` (`ink2_c1_prefix_reuse_len_1353_ir`) + `ink2_c1_prefix_reuse_strict_1353`
  - `irQ38C1PrefixReuseMode1353Fn` (`q38_c1_prefix_reuse_mode_1353_ir`) + `q38_c1_prefix_reuse_mode_safe_1353`
  - `irNcPrefixReuseMode1353Fn` (`nc_prefix_reuse_mode_1353_ir`) + `nc_prefix_reuse_mode_safe_1353`
  - `irNcServeMaxNewClamped1353Fn` (`nc_serve_max_new_clamped_1353_ir`) + `nc_serve_max_new_fits_ctx_1353`
- **Extra VRAM**: **`+0 B`** across all 3 models (NemoChonk `30.21 MiB` 32-layer GDP snapshot and Qwen3.8 PLE+GDN recurrent snapshot live in host RAM; Inkling-2 `C=1` reuses live sticky-slot VRAM in place).
- **Toggles** (all default ON `!= "0"`): `LEANSONIC_NC_PREFIX_REUSE`, `LEANSONIC_Q38_PREFIX_REUSE`, `LEANSONIC_INK2_PREFIX_REUSE`.

## 1. Cross-Model `C=1` Multi-Turn `0-ULP` Prefix Reuse (`N=6` ABBA TTFT, `4096 + 64` Tokens)

| Model | GPU | Reuse Mechanism | Cold TTFT (ms) | Reuse TTFT (ms) | Speedup | ABBA Wins | Parity |
|---|---|---|---:|---:|---:|---:|---|
| **Mistral-5-Nano (`NemoChonk`)** | `RTX PRO 5000 72 GB` | `30.21 MiB` Host 32L GDP Snapshot + 8L DSA KV Retention (`+0 B` VRAM, `DualSlotReplaySSM`-safe) | `532.11` | **`41.53`** | **`12.81×`** | `6/6` | `0-ULP=EXACT` (`1K` Mode1 vs Mode2 `max_diff=0.000e0`, `4K` 16-tok MTP exact) |
| **Qwen3.8-Flash-Next** | `RTX PRO 5000 72 GB` | Host PLE+36L GDN Recurrent Snapshot + 12L QSA KV Retention (`+0 B` VRAM, branching rewind) | `594.45` | **`75.38`** | **`7.89×`** | `6/6` | `0-ULP=EXACT` (first tok + 16 greedy tokens) |
| **Inkling-2-Mini** | `RTX PRO 4500 32 GB` | `C=1` `StickySlotTable` Exact Continuation (skips unconditional `gpu.reset()`) | `366.16` | **`33.39`** | **`10.97×`** | `6/6` | `0-ULP=EXACT` (first tok + 16 greedy tokens) |

## 2. Live OpenAI HTTP `leansonic serve` E2E Verification (`Mistral-5-Nano`, `RTX PRO 5000 72 GB`)

Command: `LEANSONIC_CTX=8192 ./target/release/leansonic serve --weights /models/canonical/nemochonk-nano-95b-a7b-preview` (`is_nemochonk_dir` auto-dispatch, auto `LEANSONIC_NC_KV_INT8=1` when `max_ctx > 2048`):

1. **`GET /v1/models`**: returned `["nemochonk-nano-95b-a7b-preview", "mistral-5-nano"]`.
2. **Turn 1 (Chat + Reasoning)**: `prompt_tokens=28`, `cached_tokens=0`, streamed `[THINK]` into `reasoning_content`.
3. **Turn 2 (Multi-Turn Prefix Reuse)**: `prompt_tokens=38`, **`cached_tokens=28`** (100% Turn 1 prefix restored via Mode 2 host GDP snapshot), `content="6"`, `finish_reason="stop"`.
4. **Turn 3 (`CompiledGrammar` `response_format: {"type":"json_object"}`)**: enforced token-level JSON grammar on `262,144`-vocab Tekken logits -> `content="{\"ans\": 4}"`, `finish_reason="stop"`.
5. **Turn 4 (`ReasoningBudgetGuard(8)` + OpenAI `tools`)**: injected `tools` via `structured_turns_with_tools`, closed `[THINK]` cleanly at 8 tokens (`TOK_THINK_END`), and emitted visible answer `"7 × 8 = 56 because multiplication is repeated addition..."`.
