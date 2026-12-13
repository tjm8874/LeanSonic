# Issue #799 — Direct 65,536-Entry Single-Byte BPE Pair Lookup Table (`2026-12-13`)

## Summary
- **Goal**: Build a single contiguous `65,536`-entry `(rank, merged_sym_id)` direct lookup table (`512 KiB / tokenizer`, `u32::MAX` sentinel for absent pairs, fail-closed `None` if `byte_sym_ids[b] != b as u32` for any byte `b`) once at tokenizer load from the final deduplicated `merges` map, bypassing `HashMap<u64, (u32, u32)>::get` in `encode_piece_scan` (`2..=64 B`) for single-byte pairs (`(a | b) < 256`).
- **Arm Comparison (`A` vs `B` vs `C`)**:
  - **Arm A (Baseline)**: `HashMap::get` every round (`main @ e7a67e9`).
  - **Arm B**: Direct LUT on Round 0 only, `HashMap` on Rounds `>= 1`.
  - **Arm C (Selected Winner)**: Direct LUT unconditionally on Round 0 AND on all subsequent rounds whenever `(a | b) < 256`, falling back to `HashMap::get` only when a merged symbol `>= 256` is involved.
- **Outcome**: **`KEEP` (Arm C)** — **`-34.8%` (`random_idents_24kB`, `5/5`)**, **`-31.7%` (`ident_json_68kB`, `5/5`)**, **`-27.8%` (`real_code_130kB`, `5/5`)**, **`-28.1%` (`tool_history_120kB`, `5/5`)**, **`-35.6%` (`short_48tok`, `5/5`)** on real `Qwen4` vocab (`-34.9% / -32.1% / -28.3% / -28.1% / -33.0%` on real `Qwen3.8` vocab), `65,536/65,536` pairs exact, `512 KiB <= 1 MiB` resident host memory, `0` per-request allocs, `0 B` GPU memory, `100%` live Blackwell HTTP parity & `HTTP 400` exact. *(Honest Amdahl note: as measured in `#797`, post-`#792` full 64K encode is already `~0.8–1.7 ms` out of `~189–365 ms` warm 64K HTTP TTFT, so standalone CPU encode is reported separately from end-to-end HTTP parity.)*

## `N = 5` Interleaved ABBA Results (`taskset -c 0-3`)

### Real `Qwen4-35B-A3B` (`248,320` Vocab, `4,203` Active Single-Byte Pairs, Load `188.2 ms`)

| Corpus | Size / Tokens | Arm A (`HashMap`) | Arm B (Round-0 LUT) | Arm C (All-Rounds LUT) | Parity |
|---|---:|---:|---:|---:|:---:|
| **`random_idents_24kB`** | `22,000 B` / `10,888 tok` | `959.1 us` | `815.4 us` (`-14.7%`, `5/5`) | **`625.4 us` (`-34.8%`, `1.53×`, `5/5`)** | `100% EXACT` |
| **`ident_json_68kB`** (unused JSON logs) | `70,890 B` / `36,996 tok` | `1,208.7 us` | `974.8 us` (`-19.1%`, `5/5`) | **`825.3 us` (`-31.7%`, `1.46×`, `5/5`)** | `100% EXACT` |
| **`real_code_130kB`** (`gdn_qsa.rs`) | `133,237 B` / `33,657 tok` | `539.1 us` | `403.4 us` (`-25.1%`, `5/5`) | **`389.3 us` (`-27.8%`, `1.38×`, `5/5`)** | `100% EXACT` |
| **`tool_history_120kB`** | `137,102 B` / `51,481 tok` | `524.3 us` | `383.7 us` (`-26.8%`, `5/5`) | **`377.1 us` (`-28.1%`, `1.39×`, `5/5`)** | `100% EXACT` |
| **`short_48tok`** (`< 4 KiB`) | `133 B` / `30 tok` | `3.2 us` | `2.5 us` (`-20.9%`, `5/5`) | **`2.0 us` (`-35.6%`, `1.55×`, `5/5`)** | `100% EXACT` |
| **`unseg_cjk_18kB`** (`> 64 B` heap) | `18,864 B` / `4,176 tok` | `774.6 us` | `775.0 us` (`0.0%`) | **`774.8 us` (`0.0%`)** | `100% EXACT` |

### Real `Qwen3.8-Flash-Next` Vocab (`4,203` Active Single-Byte Pairs, Load `187.3 ms`)

| Corpus | Arm A (`HashMap`) | Arm B (Round-0 LUT) | Arm C (All-Rounds LUT) | Parity |
|---|---:|---:|---:|:---:|
| **`random_idents_24kB`** | `981.7 us` | `837.0 us` (`-14.5%`, `5/5`) | **`639.1 us` (`-34.9%`, `1.54×`, `5/5`)** | `100% EXACT` |
| **`ident_json_68kB`** | `1,215.3 us` | `980.8 us` (`-18.9%`, `5/5`) | **`825.1 us` (`-32.1%`, `1.47×`, `5/5`)** | `100% EXACT` |
| **`real_code_130kB`** | `536.0 us` | `399.1 us` (`-25.4%`, `5/5`) | **`384.5 us` (`-28.3%`, `1.39×`, `5/5`)** | `100% EXACT` |
| **`tool_history_120kB`** | `523.4 us` | `382.8 us` (`-26.5%`, `5/5`) | **`376.2 us` (`-28.1%`, `1.39×`, `5/5`)** | `100% EXACT` |
| **`short_48tok`** | `3.2 us` | `2.5 us` (`-21.6%`, `5/5`) | **`2.1 us` (`-33.0%`, `1.52×`, `5/5`)** | `100% EXACT` |
| **`unseg_cjk_18kB`** | `783.6 us` | `783.2 us` (`-0.1%`) | **`783.4 us` (`0.0%`)** | `100% EXACT` |

## Live Blackwell `RTX PRO 5000 72 GB` HTTP Parity (`Qwen4-35B-A3B Official NVFP4`, `--kv nvfp4`, `--spec auto` DFlash 2, `C=4`)
- **Server Boot Time**: Arm A `15.23 s` vs Arm C `15.02 s` (`0` startup regression).
- **VRAM Usage**: Arm A `22.23 / 71.12 GiB` vs Arm C `22.23 / 71.12 GiB` (`0 B` extra GPU allocation).
- **Output & Boundary Parity**: `100%` identical greedy SHA-256 outputs & `usage` across `random_idents` (`2,184` prompt tok), `short_en`, `ja_emoji`; `HTTP 400` context-limit boundary `400 == 400`.

## Formal & Edge-Case Verification
- **Gate 1 (Lean 4)**: `byte_pair_lut_lookup_exact_799` in `spec/LeanSonic/Proofs/ServingAndPrompt.lean` proves bijective in-bounds indexing (`a * 256 + b < 65536`), `512 KiB <= 1 MiB` resident host memory, and `u32::MAX` absent-pair sentinel exactness (`¬ (u32Max < bestRank)`) (`3,027` audited theorems across `42` modules, `0 sorry`, `0` custom axioms).
- **Differential Suite (`byte_pair_lut_799_exhaustive_65536_and_edge_cases`)**: Verifies `size_of == 524,288 B`, all `65,536` `(a, b)` pairs against `merges` (with duplicate-rule overrides, intermediate-only symbols, missing vocab entries), Arm A/B/C parity across `1/2/64/65 B`, repeats, JA/EN/emoji, special strings, and fail-closed `byte_pair_merges = None` fallback.
