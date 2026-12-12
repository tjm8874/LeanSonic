# Issue #792 — Per-Call Direct-Mapped BPE Piece Output-Slice Reuse (`2026-12-12`)

## Summary
- **Goal**: Eliminate redundant BPE merge scans/heap passes for repeated ordinary-text pieces (`4..=128 B`, e.g., code identifiers, JSON keys, tool-call schemas) within a single `encode_plain` / `encode_segments` call (`>= 4 KiB`) via a lock-free per-call direct-mapped table storing `(piece_slice, out_start, out_end)` and copying via `Vec::extend_from_within(start..end)` after full-byte equality verification.
- **Configuration**:
  - Activation threshold: `>= 4,096 B` ordinary text (`0 B` allocation, `0.0%` overhead on short prompts).
  - Table sizing: `1,024` slots (`24 KiB`) for `4..32 KiB` texts, `4,096` slots (`96 KiB <= 128 KiB`) for `>= 32 KiB` texts; `0 B` GPU memory, discarded on return.
  - Hashing: 8-byte word multiply-xorshift hash + full-byte equality verification (`0` collision corruption) + 256-miss `< 4`-hit early auto-disable for adversarial 0%-hit random-identifier corpora.
- **Outcome**: **`KEEP` (`-66.5%` on unused real Rust code `33.5K tok`, `-72.1%` on varying-argument tool-call history `51.5K tok`, `0.0%` on 48-token short prompts, `-0.3%` on adversarial 0%-hit random identifiers, `100%` exact token-ID identity across Qwen4 & Qwen3.8)**.

## `N = 5` Interleaved ABBA Results (Real `Qwen4` `248,320` Vocab & `Qwen3.8` Vocab)

### Real `Qwen4-35B-A3B` `tokenizer.json`

| Corpus | Size / Tokens | Baseline (no cache) | `1,024` slots (`24 KiB`) | `4,096` slots (`96 KiB`) | Hit Rate | Parity |
|---|---:|---:|---:|---:|---:|:---:|
| **`real_code_130kB`** (unused `gdn_qsa.rs`) | `132,748 B` / `33,522 tok` | `2,030.8 us` | `691.0 us` (`-66.0%`) | **`680.5 us` (`-66.5%`, `2.98×`)** | `94.5%` (`7,046/7,459`) | `100% EXACT` |
| **`tool_history_120kB`** (varying args) | `137,102 B` / `51,481 tok` | `2,099.2 us` | **`584.7 us` (`-72.1%`, `3.59×`)** | `586.6 us` (`-72.1%`, `3.58×`) | `99.6%` (`15,507/15,567`) | `100% EXACT` |
| **`short_48tok`** (`< 4 KiB`) | `133 B` / `30 tok` | `3.3 us` | **`3.3 us` (`0.0%`)** | **`3.3 us` (`0.0%`)** | bypassed | `100% EXACT` |
| **`random_idents_24kB`** (`0%` hit worst case) | `22,000 B` / `10,888 tok` | `982.3 us` | **`985.3 us` (`-0.3%`)** | `986.1 us` (`-0.4%`) | `0/256` (auto-disabled) | `100% EXACT` |
| **`unseg_cjk_18kB`** (`> 128 B` pieces) | `18,864 B` / `4,176 tok` | `771.1 us` | **`771.1 us` (`0.0%`)** | `773.5 us` (`-0.3%`) | `0/0` | `100% EXACT` |

### Real `Qwen3.8` `tokenizer.json`

| Corpus | Baseline (no cache) | `1,024` slots (`24 KiB`) | `4,096` slots (`96 KiB`) | Parity |
|---|---:|---:|---:|:---:|
| **`real_code_130kB`** | `2,031.6 us` | `687.3 us` (`-66.2%`) | **`676.2 us` (`-66.7%`, `3.00×`)** | `100% EXACT` |
| **`tool_history_120kB`** | `2,101.8 us` | **`584.7 us` (`-72.2%`, `3.59×`)** | `585.7 us` (`-72.1%`, `3.59×`) | `100% EXACT` |
| **`short_48tok`** | `3.3 us` | **`3.3 us` (`0.0%`)** | **`3.3 us` (`0.0%`)** | `100% EXACT` |
| **`random_idents_24kB`** | `977.7 us` | **`984.2 us` (`-0.7%`)** | `984.8 us` (`-0.7%`) | `100% EXACT` |
| **`unseg_cjk_18kB`** | `768.9 us` | `769.3 us` (`-0.1%`) | **`767.9 us` (`+0.1%`)** | `100% EXACT` |

## Formal & Edge-Case Verification
- **Gate 1 (Lean 4)**: `bpe_piece_cache_slice_reuse_exact_792` in `spec/LeanSonic/Proofs/ServingAndPrompt.lean` proves append-only slice-reuse exactness (`out ++ out.extract start stop = out ++ pieceIds`), empty-output vacancy sentinel disjointness (`4 ≤ pieceLen ≤ 128 → pieceLen ≠ 0`), bounded table memory (`≤ 128 KiB`), and control-token isolation (`2,895` audited theorems across `42` modules, `0 sorry`, `0` custom axioms).
- **Differential Edge-Case Suite (`bpe_piece_cache_792_edge_cases_collisions_sparse_and_turns`)**: Verifies forced 4-slot hash collisions, boundary piece lengths `3/4/64/65/128/129 B`, `Vec` reallocation safety, sparse vocabulary empty-output (`start == end`) caching, Japanese + combining diacritics + ZWJ emoji + adversarial special-token literals, and multi-turn `encode_segments` sharing across `Control` boundaries.
