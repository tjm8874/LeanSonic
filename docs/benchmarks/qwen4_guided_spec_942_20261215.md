# Qwen4-35B-A3B Guided Multi-Span Forced-Cursor Speculative Decode (`#942`) — Real Blackwell GPU Receipt (2026-12-15)

## Summary

- **Issue**: `#942` (clean-room adaptation of `kindlingai/tessera#3325`, MIT — attributed in `CREDITS.md`)
- **Hardware**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`, 110 SMs, Driver `595.99.02`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`)
- **Model / Weights**: `Qwen4-35B-A3B` Official NVFP4 (`PresetB-Q6Q8`, `40/40 VRAM`, `kv=FP16`, `max_ctx=4096`) + `DFlash 2` 5-layer block-diffusion drafter
- **Workload**: Strict `response_format: { "type": "json_schema" }` 3-city nested object schema (`tokyo`, `paris`, `cairo`, 6 required fields each; `192` output tokens, deterministic greedy `temp=0.0`, `forbid_thinking=true`)
- **Test Harness**: `crates/leansonic-core/tests/guided_spec_gpu_942.rs::gpu_qwen4_guided_spec_0ulp_and_abba_942`

## Verification Results

### 1. Strict `0-ULP` Parity & Memory Safety

| Check | Result | Notes |
|---|---|---|
| `Ref (--spec 0 + Jump-Forward)` vs `Arm A (single-span)` | **PASS (`0-ULP`)** | `192/192` token IDs bit-identical, valid JSON |
| `Ref (--spec 0 + Jump-Forward)` vs `Arm B (#942 multi-span)` | **PASS (`0-ULP`)** | `192/192` token IDs bit-identical, valid JSON (`nf_acc=61`, `forced_acc=89`) |
| `StringBody` fast bitset vs brute-force scan | **PASS (`0-ULP`)** | `string_body_fast_bitset_matches_bruteforce_0ulp_942` bit-exact |
| `compute-sanitizer --tool memcheck --padding 65536` | **PASS (`0 errors`)** | `Q4_SAN_ONLY=1` (`64` tokens, `Ref == A == B`) |
| Lean 4 Formal Proofs (`GrammarBitset.lean` Section 7) | **PASS (`4,554` theorems)** | `0 sorry`, `0` custom axioms, `leanchecker` + `con-ron` verified |

### 2. Interleaved `N=6` ABBA Throughput (`RTX PRO 5000 72GB`)

| Arm | Description | Verify Steps | Tokens / Step | Median `tok/s` | vs Ref | vs Arm A |
|---|---|---:|---:|---:|---:|---:|
| **Ref** | `--spec 0` + Jump-Forward (`forced_continuation`) | `191` | `1.000` | `175.53` | `1.00×` | — |
| **Arm A** | Pre-`#942` single-span forced splicing + `DFlash 2` | `43` | `4.442` | `302.64` | `1.72×` | baseline |
| **Arm B (`#942`)** | Multi-span cursor-aligned `walk_forced_spec_drafts` + `spec_decode_step_guided` + `StringBody` fast bitset + persistent LRU + Verify Body CUDA Graph | `41` | `4.659` | **`307.23`** | **`1.75×`** | **`+1.52%` (`6/6` wins)** |

## Key Engineering Highlights

1. **Multi-Span Cursor Alignment (`GrammarBitset.lean::walkForcedDrafts942` ↔ `CompiledGrammar::walk_forced_spec_drafts`)**: When a deterministic forced span is spliced into the speculative verify window and matches the drafter's prefix (`drafts[di..].starts_with(&forced_span)`), the draft cursor advances by `di += forced_span.len()` instead of halting at the first forced boundary, reducing verify steps (`43 -> 41`, `+4.89%` tokens/verify step).
2. **Unbiased Acceptance Accounting (`walk_forced_drafts_excludes_forced_from_spec_accepted_942`)**: Deterministically forced tokens (`is_forced = true`) are excluded from `DFlash 2` `gate` / `CurveK` acceptance counters (`nf_acc=61`, `forced_acc=89`).
3. **Guided Serving Acceleration (`0 B` overhead when `response_format` is `None`)**:
   - `SharedGrammarVocab` constructed once at server startup (`Arc`-shared across requests) with precomputed `string_body_safe_mask` + `string_body_special_tids` (`O(special_tokens)` bitset build for `Frame::StringBody { escaped: false }`).
   - `CompiledGrammar::allow_bitset_for_state` reuses `grammar`'s persistent LRU cache across verify rows.
   - `verify_spec_tree_tokens_impl` replays the `verify_prefix_graphs` 40-layer body CUDA Graph during guided verification and runs `CertHead` masked greedy for `<= 3` non-forced rows (`0-ULP`).
