# Symmetric 3-Variant CJK `ScriptGuard` (`JA` / `ZH-Hans` / `ZH-Hant`), `*-strict` Mode & 6-Model Shared Serving Rollout (`#1685`)

- **Date**: `2026-12-30`
- **Issue**: `#1685`
- **Hardware**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`)
- **Lean 4 Formal Verification**: `13,417` theorems across `240` modules (`0 sorry`, `0` custom axioms, `0` faithfulness violations, `135/135` spec-mutation kills, `3/3` independent kernels `lean4_kernel` + `leanchecker` + `con-ron --verified`)

## 1. Architecture & Lean 4 SSOT Summary

1. **Deterministic 3-Variant BMP CJK (`U+4E00..=U+9FFF`) Bitmaps (`7,872 B` total, `328 × u64` per subset)**:
   - `HAN_JA_BITMAP_1685`: `6,365` BMP codepoints (JIS X 0208 L1+L2 + 2010 Revised Joyo/Jinmeiyo; `100%` bit-identical to `tools/audit_ja_adherence.py`).
   - `HAN_ZH_HANS_BITMAP_1685`: `6,769` BMP codepoints (GB 2312-80 L1+L2 + Table of General Standard Chinese Characters additions).
   - `HAN_ZH_HANT_BITMAP_1685`: `13,060` BMP codepoints (Big5 L1+L2 + orthodox Traditional forms).
   - Generated deterministically by `tools/gen_cjk_script_tables_1685.py` and verified zero-drift in Gate 2/3 (`ja_adherence_gate.rs`).
2. **Single-Location Lean 4 SSOT (`ServingBpePipelineSsot1129.lean` -> `generated_low_ir.rs` & `generated_spec.rs`)**:
   - Closed 8-mode `ScriptFilterMode` (`off`, `auto`, `ja`, `ja-strict`, `zh-hans`, `zh-hans-strict`, `zh-hant`, `zh-hant-strict`) and 4-variant `CjkHanVariant` (`None`, `Ja`, `ZhHans`, `ZhHant`).
   - Key theorems proved: `off_mode_never_masks_1685`, `strict_mode_never_unlocks_cjk_1685`, `code_span_always_exempt_1685`, `auto_detection_disjoint_fallback_1685`, `masked_argmax_subset_fast_accept_1685`, and `ir_cjk_script_guard_1685_exact`.
   - Exempts `U+30FB` (`・`) from Kana classification (`script_is_zh_blocked_kana_1685_ir`) so Chinese transliterated names (`阿尔伯特・爱因斯坦` / `阿爾伯特・愛因斯坦`) classify accurately under `auto` and remain permitted under `zh-hans*` / `zh-hant*`.
3. **Shared `TurnScriptFilter` & `masked_argmax_subset_fast_accept_1685` Across All 6 Models**:
   - Lazy `OnceLock`-cached `CjkScriptBitsetCache` (`+0 B` when `off`) + `TurnScriptFilter` wired across all 6 model serving backends (`serve_qwen4`, `serve_solo_backends`, `serve_muse_glimmer`, `serve_nemochonk`, `serve_batch`, `serve_dory2`) and `-p` CLI dispatch.
   - Preserves full speculative decoding (`DFlash-2`, `MTP`, `DMTP`, `DSpark`, `loop_draft + Suffix`): checks `allow_bitset.is_allowed(cand_tok)` in `~1 ns` with `0 B` D2H on unhit tokens, fetching a single verify row's logits only when a disallowed variant token is actually proposed.

---

## 2. Gate 3A — 6-Model `--script-filter off` `0-ULP` Bit-Exact Token Identity

Baseline (`origin/main`) vs candidate (`--script-filter off`), `max_tokens = 64`, `--effort off`:

| Model | Canonical Weights Path | Completion Tokens | Bit-Exact `0-ULP` Match |
| :--- | :--- | ---: | :---: |
| `Qwen4-35B-A3B` (`+ DFlash-2`, `spec=7`) | `/models/canonical/qwen4-35b-a3b-nvfp4` | `64` | **PASS (`100%` exact)** |
| `Qwen3.8-Flash-Next` (`MTP`, `spec=4`) | `/models/canonical/qwen38-z24` | `64` | **PASS (`100%` exact)** |
| `Muse-Glimmer-1.5-30B-NVFP4` (`+ DFlash-2`) | `/models/canonical/muse-glimmer-1.5-30b-nvfp4` | `64` | **PASS (`100%` exact)** |
| `Mistral-5-Nano` (`NemoChonk-95B-A7B`) | `/models/canonical/nemochonk-nano-95b-a7b-preview` | `64` | **PASS (`100%` exact)** |
| `Inkling-2-Mini` | `/models/canonical/inkling2-original` | `64` | **PASS (`100%` exact)** |
| `Dory2.0-4B` (`Q8_0`, `loop_draft + Suffix`) | `/models/canonical/dory2.0-4b-gguf` | `64` | **PASS (`100%` exact)** |

---

## 3. Gate 3B & Gate 5 — HTTP `/v1/chat/completions` Long-Form (`>= 2,200` Tokens) 3-Variant Adherence & Code Exemption

Audited every generated prose character outside `` ``` `` / `~~~` fenced code blocks and `` `...` `` inline code spans against `HAN_JA_BITMAP_1685`, `HAN_ZH_HANS_BITMAP_1685`, `HAN_ZH_HANT_BITMAP_1685`, Kana, Hangul, and Cyrillic rules:

| Backend (`POST /v1/chat/completions`) | Per-Request `"script_filter"` | Completion Tokens | Audited Prose CJK Chars | Disallowed Variant Leaks | Code Spans Preserved | Throughput (`tok/s`) |
| :--- | :--- | ---: | ---: | ---: | :---: | ---: |
| `Qwen4-35B-A3B` (`+ DFlash-2`) | `"ja-strict"` | `2,200` | `291` | **`0` (`0.00%`)** | Inline `` `...` `` | `249.13` |
| `Qwen4-35B-A3B` (`+ DFlash-2`) | `"zh-hans-strict"` | `2,200` | `2,427` | **`0` (`0.00%`)** | Fenced + Inline | `186.18` |
| `Qwen4-35B-A3B` (`+ DFlash-2`) | `"zh-hant-strict"` | `2,200` | `2,357` | **`0` (`0.00%`)** | Inline `` `...` `` | `258.00` |
| `Qwen4-35B-A3B` (`+ DFlash-2`) | `"auto"` (JA prompt) | `256` | `139` | **`0` (`0.00%`)** | — | — |
| `Qwen4-35B-A3B` (`+ DFlash-2`) | `"auto"` (ZH-Hans + `U+30FB` `・`) | `256` | `294` | **`0` (`0.00%`)** | — | — |
| `Qwen4-35B-A3B` (`+ DFlash-2`) | `"auto"` (ZH-Hant + `U+30FB` `・`) | `256` | `267` | **`0` (`0.00%`)** | — | — |
| `Dory2.0-4B` (`loop_draft + Suffix`) | `"ja-strict"` | `512` | `176` | **`0` (`0.00%`)** | Inline `` `...` `` | — |
| `Dory2.0-4B` (`loop_draft + Suffix`) | `"zh-hans-strict"` | `512` | `334` | **`0` (`0.00%`)** | Inline `` `...` `` | — |
| `Dory2.0-4B` (`loop_draft + Suffix`) | `"zh-hant-strict"` | `512` | `283` | **`0` (`0.00%`)** | Inline `` `...` `` | — |
| `Qwen4-35B` & Synthetic CLI E2E | `"invalid-mode"` | — | — | HTTP `400 Bad Request` | — | — |

---

## 4. Gate 4 — Interleaved `ABBA` (`N = 6` per Arm) Statistical Performance

| Experiment (`RTX PRO 5000 72GB`, Interleaved `A-B-B-A × 3`, `N = 6`) | Arm A Median (`tok/s`) | Arm B Median (`tok/s`) | Delta (`%`) | Verdict |
| :--- | ---: | ---: | ---: | :--- |
| Binary Control (`origin/main` vs `#1685 --script-filter off`, `256` tok) | `62.10` | `62.10` | **`0.000%`** | **PASS (`0.0%` regression)** |
| `Qwen4-35B + DFlash-2` HTTP (`"off"` vs `"ja-strict"`, `512` tok) | `408.41` | `417.73` | **`+2.284%`** (`-54.55 µs/tok`) | **PASS (`0` overhead)** |
| `Dory2.0-4B` HTTP `enable_thinking=false` (`"off"` vs `"ja-strict"`, `256` tok) | `48.97` | `48.76` | **`-0.433%`** | **PASS (`< 0.5%` E2E budget)** |

---

## 5. 1-Command Reproduction

```bash
python3 tools/gen_cjk_script_tables_1685.py --check && \
  cargo test -p leansonic-core red_green_1685_symmetric_cjk_variants_auto_detect_and_long_form_strict_lock -- --nocapture && \
  cargo test -p leansonic-core --test ja_adherence_gate && \
  cargo test -p leansonic-cli --test strategy_cli_e2e_1374 e2e_serve_http_cjk_script_filter_modes_and_bad_mode_400_1685 -- --nocapture
```
