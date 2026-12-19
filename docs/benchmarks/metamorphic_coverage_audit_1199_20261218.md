# Issue `#1199` — Metamorphic Audit of `ci/measure_lean_coverage.py` (`MR-1`..`MR-7`)

- **Date**: `2026-12-18`
- **Scope**: Gate 0 test-only addition to `ci/test_scope_drift.py` (requires `human-core-override` PR label; `ci/measure_lean_coverage.py` itself is unchanged in this PR).
- **Clean-Room Inspiration**: *Metamorphic Coverage* (`arXiv:2508.16307` — idea citation only; zero code copied; paper speedups not extrapolated).

## Verdict (`MR-1`..`MR-7` Synthetic Fixture Suite, `ci/test_scope_drift.py`)

| MR | Relation | Expected | Result |
| :--- | :--- | :--- | :---: |
| `MR-1` | Add/paraphrase comments incl. generic prose homonyms (`store`, `FOO_LIMIT_SSOT`) | All counts invariant | **PASS** |
| `MR-2` | Consistent theorem rename (`foo_limit_ok` -> `foo_limit_v2`) in Lean & citation | All counts invariant | **PASS** |
| `MR-3` | Reorder declarations + whitespace/line-wrapping changes | All semantic counts invariant (`loc_*` varies by line wrapping) | **PASS** |
| `MR-4` | Add unrelated theorem & function | Existing verified counts invariant (`total +1`, `unverified +1`) | **PASS** |
| `MR-5` | Remove 1 guard (`FOO_LIMIT_SSOT` -> `64` in `guarded_check`) | `decisions.lean_guarded -1`, `functions.l2_ssot_wired -1`, zero bleed | **PASS** |
| `MR-6` | Add 1 explicit citation (`SharedQ6.store` on `plain_k`) | `functions.l3_theorem_anchored +1`, `decisions.theorem_anchored +2` | **PASS** |
| `MR-7` | Revert 1 constant from SSOT ref to literal (`// FOO_LIMIT_SSOT` comment left) | `constants.ssot_referenced -1`, `constants.unverified +1` | **PASS** |
| Red Control | Temp-dir mutant restoring bare prose-word theorem matching (`store`) | `MR-1` MUST fail (`False`) | **PASS** |
| Determinism | Two consecutive runs of `MR-1`..`MR-7` | Verdicts match identically | **PASS** |

## Measurer Edge Cases Audited (Follow-Up Scope for `ci/measure_lean_coverage.py`)

Read-only probing of `ci/measure_lean_coverage.py` also surfaced concrete edge cases outside the synthetic happy-path fixtures (tracked as **unaudited** caveats until patched in a separate `human-core-override` PR):
1. `_parse_extracted_bindings_from_lean` runs before `strip_lean_comments` (`/- def extractedRustBindings ... -/` still parsed).
2. `_mask_rust_test_blocks` searches raw source instead of masked code (comment containing `#[test]` hides the following production function).
3. Raw C-string `cr#"..."#` (Rust 2021), CUDA `1'000` digit separators, CUDA `R"(...)"`, and CUDA `// ...\` line continuations bypass masking.
4. Lean `section`/`mutual` `end` pops `ns_stack`, and `strip_lean_comments` does not skip string literals (`"/-"` swallows subsequent theorems).
5. `File.lean::thm` ignores filename; lowercase `theorem`/`lemma` prose matches bare theorems; `_nearby_doc` skips blank lines and matches `"--"` in C/CUDA (`--i`).
6. `_extract_magic_literals` only strips `//.*` (leaves `/* 42 */`).
7. Delegation fixed-point cap (`range(4)`) is declaration-order sensitive on chains of length >= 6; duplicate `(file, owner_type, name)` keys overwrite in `fn_class_by_key`.
8. `_strip_rust_unused_bindings` treats struct field names / shadowed rebindings as live uses, and `RUST_DELEGATE_*_RE` accepts `Self::new() + unverified_fn(42)`.
