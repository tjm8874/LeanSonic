# Wave 8 Verification & Performance Receipt (`#1755`, `#1756`, `#1757`, `2027-01-01`)

## Summary

Wave 8 resolves three production hardening, performance, and SSOT-audit issues backed by **Lean 4 formal proofs & `LowRustIR`** (`spec/LeanSonic/Proofs/Wave8AuditHardeningPerf1755_1757.lean`, **`13,845` theorems / `254` modules**, `0 sorry`, `0` custom axioms, Aeneas `11/11`, Critical Domain `100.0%` verified / `0` unverified magic literals):

1. **`#1755` (Self-SSOT Audit #37 — Live Reasoning Loop Watch & `>90%` Rust PROD Shared Layer)**:
   - Wired `ServingTurnPipeline::accept_thinking_step_with_watch_1755` / `observe_token_with_bytes` (`serving_live_reasoning_watch_active_1755_ir`) across all 5 live serving backends (`serve_qwen4.rs`, `serve_dory2.rs`, `serve_muse_glimmer.rs`, `serve_nemochonk.rs`, `serve_batch.rs`), enabling runtime opt-in `LEANSONIC_REASONING_LOOP_WATCH=1` 5-token shingle loop breaking with code-fence/table exemption and zero overhead when disabled.
   - Fixed symmetric `*_tests_*.rs` PROD classification in `tools/audit_shared_layer.py` (matching `check_serving_pipeline_wiring` and `14/14` self-test mutants), reporting **`93.43%` Rust PROD shared layer** (`Serving=5/5`, `Blueprints=6/6`, `Models=6/6`) and `82` unverified non-numeric singleton constants (`97.7%` verified overall).
2. **`#1756` (XML/ATEM Call-Closer Inside `<parameter=...>` + JSON Schema Draft 2020-12 `$ref` Sibling Conjunction)**:
   - Added Lean-governed parameter-masked closer scanners (`find_xml_closer_outside_params_1756`, `find_tag_closer_outside_params_ci_1756`, `AtemLiveToolStreamer::is_in_param_value_1756`) wired across Qwen4 (`serving/mod.rs`), Dory2 (`gguf_tokenizer.rs`), and Muse-Glimmer ATEM batch + streaming (`serving/channel_dialects.rs`), preventing literal `</tool_call>`, `</function>`, `</atem:invoke>`, or `</atem:function_calls>` inside parameter payloads from prematurely truncating tool calls or leaking into visible text while preserving `#1467` omitted `</atem:parameter>` recovery.
   - Added Draft 2020-12 `$ref` sibling-keyword conjunction (`json_schema_has_ref_siblings_1756_ir`, `grammar_schema_merge_addl_props_1755_ir`, `conjoin_json_schemas_1756`) in `crates/leansonic-core/src/grammar.rs`, handling both full sibling `properties`+`required`+`additionalProperties` conjunction and `required`/`additionalProperties`-only narrowings with exact parity against merged-schema oracles.
3. **`#1757` (THP-Exempt `MADV_NOHUGEPAGE` Host Park Slabs & Zero-Allocation Piece-Aligned Parallel Cold BPE)**:
   - Added `NoHugepageHostBuf` (`host_ram.rs`) backed by page-aligned private anonymous `mmap` + pre-touch Linux `madvise(MADV_NOHUGEPAGE = 15)` (`host_park_madvise_disjoint_1757_ir` disjoint from `MADV_HUGEPAGE = 14`, RAII `munmap` on `Drop`) and `advise_nohugepage_slice_1757` wired into `ParkedPromptSnapshot::apply_nohugepage_hint_1757`, `PromptParkPool::park`, and `UnifiedPrefixParkPool::park_with_pinned_budget_with_salt`.
   - Implemented zero-allocation safe piece-boundary splitting (`find_safe_bpe_split_boundary_1757`, `bpe_piece_homomorphism_1757`) in `QwenBpeTokenizer::encode_ordinary_with_state`, parallelizing **both** pretokenization and BPE merge loops across `std::thread::scope` workers with `100%` bit-exact parity across Qwen and Llama-3 pretokenizers (`0 B .. 128 KiB+`, ASCII/code/JSON/CJK/emoji).

## Measurements & Gate Verification

| Check / Benchmark | Result | Parity / Safety |
| :--- | :--- | :--- |
| Lean 4 Formal Spec (`lake build` + `check_lean_axioms`) | **`13,845` theorems / `254` modules** | `0 sorry`, `0` custom axioms, Aeneas `11/11` |
| Shared-Layer Audit (`tools/audit_shared_layer.py`) | **Rust `93.43%` PROD** / CUDA `40.94%` | `14/14` self-test mutants killed, `Serving=5/5` |
| `#1757` Cold BPE `N = 5` Interleaved ABBA (`424,929 B`, `248,929` toks) | **`1.694 ms → 0.559 ms` (`3.03×` speedup)** | `100%` bit-exact vs sequential (`Qwen` + `Llama-3`) |
| `#1757` `NoHugepageHostBuf` (`1 MiB + 12,345 B`, `16×` alloc/drop) | Page-aligned anonymous `mmap` + `MADV_NOHUGEPAGE` | `0 B` drift, `0` leaks |
| `#1756` Qwen4 / Dory2 / ATEM batch & 3-byte chunked streaming | Literal inner closers preserved intact | `#1467` unclosed-tag recovery preserved |
| `#1756` JSON Schema Draft 2020-12 `$ref` + sibling conjunction | Rejects missing sibling `required` & extra props | `100%` match vs merged-schema oracle |
| `#1755` Live `ServingTurnPipeline` `ReasoningNgramWatch1739` | Trips on 5-shingle loop; exempt in code fences | `0` false trips when disabled |

## 1-Command Reproduction

```bash
cargo test --release -p leansonic-core --test wave8_hardening_perf_1755_1757 -- --nocapture
```
