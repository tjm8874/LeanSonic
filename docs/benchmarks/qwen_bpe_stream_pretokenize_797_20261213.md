# Issue #797 — Zero-Allocation Streaming Qwen BPE Pre-Tokenizer (`2026-12-13`)

## Summary
- **Goal**: Replace materializing `Vec<(usize, char)>` (`text.char_indices().collect()`) and `Vec<&str>` in `split_qwen_pretokenize` with an `O(1)`-stack (`24 B`, `0` heap allocations) streaming iterator `QwenPretokenizeIter<'a>` feeding each piece directly into the existing `#792` per-call piece cache, with an inline ASCII (`b < 0x80`) fast path and exact Unicode fallback (preserving dual-property scalars such as `Ⅻ` U+216B).
- **Outcome**: **`KEEP`** — **`-22.8%` (`code_64k`, `5/5`)** and **`-14.2%` (`tool_64k`, `5/5`)** full `encode` latency on real `Qwen4` vocab (`-21.9%` / `-16.8%`, `5/5` on real `Qwen3.8` vocab), `0` splitter heap allocations (`2.44 MiB → 0 B`), **`-32.1 MiB` live `C=4` server RSS (`5/5` wins)**, `0 B` extra GPU memory, `100%` exact parity across all `299,593` exhaustive 8-char sequences + real Qwen4/Qwen3.8 vocabs + live `RTX PRO 5000 72 GB` HTTP `C=4` serving.
- **Honest Amdahl Note on HTTP Warm 64K TTFT**: Following `#792` (which already reduced 64K tokenization to `~1.2–2.3 ms`), total baseline tokenization represents only `~0.6–1.2%` of warm 64K HTTP TTFT (`~189–365 ms` on `RTX PRO 5000 72 GB`), capping HTTP-level warm TTFT reduction to `~0.2–0.3%` (within run-to-run noise). Both standalone 64K encode targets (`>= 10%`), zero splitter heap, RSS reduction (`-32.1 MiB`), and non-regression across all cold/short/JA/random-identifier workloads (`<= 0.64%`) pass cleanly.

## `N = 5` Interleaved ABBA Results (Real `Qwen4` & `Qwen3.8` Vocabularies)

### Real `Qwen4-35B-A3B` (`248,320` Vocab, `taskset -c 0-3`)

| Corpus | Size / Tokens | Split A (`Vec`) | Split B (Stream) | Split Δ | Encode A | Encode B | Encode Δ | ABBA Wins | Parity |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|
| **`code_64k`** (unused `multiseq`+`ragged`+`weights`) | `300,268 B` / `90,040 tok` | `826.3 us` | **`592.7 us`** | **`-28.3%`** | `2,266.5 us` | **`1,749.8 us`** | **`-22.8%`** | **`5/5`** | `100% EXACT` |
| **`code_32k`** | `150,134 B` / `43,325 tok` | `365.6 us` | **`240.5 us`** | **`-34.2%`** | `1,111.2 us` | **`842.0 us`** | **`-24.2%`** | **`5/5`** | `100% EXACT` |
| **`tool_64k`** (varying-arg tool history) | `274,997 B` / `103,760 tok` | `518.1 us` | **`306.7 us`** | **`-40.8%`** | `1,178.9 us` | **`1,011.6 us`** | **`-14.2%`** | **`5/5`** | `100% EXACT` |
| **`tool_32k`** | `137,498 B` / `51,643 tok` | `276.0 us` | **`153.4 us`** | **`-44.4%`** | `604.8 us` | **`506.2 us`** | **`-16.3%`** | **`5/5`** | `100% EXACT` |
| **`ja_prose_64kB`** | `108,000 B` / `22,050 tok` | `320.3 us` | **`315.5 us`** | **`-1.5%`** | `2,172.3 us` | **`2,154.4 us`** | **`-0.8%`** | **`5/5`** | `100% EXACT` |
| **`random_idents_24kB`** (`0%` piece-cache hit) | `22,000 B` / `10,888 tok` | `22.2 us` | **`10.5 us`** | **`-52.7%`** | `984.8 us` | **`949.2 us`** | **`-3.6%`** | **`5/5`** | `100% EXACT` |
| **`short_48tok`** (`< 4 KiB`) | `133 B` / `30 tok` | `0.3 us` | **`0.1 us`** | **`-62.2%`** | `3.3 us` | **`3.1 us`** | **`-6.4%`** | **`5/5`** | `100% EXACT` |

### Real `Qwen3.8-Flash-Next` Vocab (`taskset -c 0-3`)

| Corpus | Split A | Split B | Split Δ | Encode A | Encode B | Encode Δ | ABBA Wins | Parity |
|---|---:|---:|---:|---:|---:|---:|:---:|:---:|
| **`code_64k`** | `802.6 us` | **`585.5 us`** | **`-27.0%`** | `2,250.5 us` | **`1,757.7 us`** | **`-21.9%`** | **`5/5`** | `100% EXACT` |
| **`code_32k`** | `367.2 us` | **`242.1 us`** | **`-34.1%`** | `1,108.8 us` | **`841.2 us`** | **`-24.1%`** | **`5/5`** | `100% EXACT` |
| **`tool_64k`** | `562.7 us` | **`305.5 us`** | **`-45.7%`** | `1,216.4 us` | **`1,011.9 us`** | **`-16.8%`** | **`5/5`** | `100% EXACT` |
| **`tool_32k`** | `264.7 us` | **`151.8 us`** | **`-42.7%`** | `598.1 us` | **`508.4 us`** | **`-15.0%`** | **`5/5`** | `100% EXACT` |
| **`ja_prose_64kB`** | `320.8 us` | **`316.6 us`** | **`-1.3%`** | `2,171.8 us` | **`2,171.1 us`** | **`0.0%`** | `2/5` | `100% EXACT` |
| **`random_idents_24kB`** | `22.7 us` | **`10.8 us`** | **`-52.6%`** | `971.3 us` | **`944.6 us`** | **`-2.7%`** | **`5/5`** | `100% EXACT` |
| **`short_48tok`** | `0.3 us` | **`0.1 us`** | **`-61.4%`** | `3.3 us` | **`3.1 us`** | **`-6.7%`** | **`5/5`** | `100% EXACT` |

## Live Blackwell `RTX PRO 5000 72 GB` HTTP `serve` `C=4` `N = 5` ABBA (`Qwen4-35B-A3B Official NVFP4`, `--kv nvfp4`, `--spec auto` DFlash 2, `CTX=66560`, `120 req/cond/arm`)

| Metric | Arm A (`main @ 407631d`) | Arm B (`#797` Stream) | Delta | Wins / Parity |
|---|---:|---:|---:|:---:|
| Cold 64K Code `p95` TTFT | `10,794.47 ms` | `10,803.16 ms` | `+0.08%` | `3/5` / `100%` SHA-256 exact |
| Cold 64K Tool `p95` TTFT | `10,466.21 ms` | `10,444.08 ms` | `-0.21%` | `3/5` / `100%` SHA-256 exact |
| Short Prompt `C=1` TTFT / Decode | `126.82 ms` / `286.52 tok/s` | `127.30 ms` / `284.91 tok/s` | `+0.38%` / `-0.56%` | `100%` SHA-256 exact |
| Japanese `C=1` TTFT | `37.68 ms` | **`37.44 ms`** | **`-0.64%`** | **`5/5`** / `100%` SHA-256 exact |
| Random Identifiers `C=1` TTFT | `422.65 ms` | `422.64 ms` | `0.00%` | `100%` SHA-256 exact |
| Live `C=4` Server `VmRSS` | `20,930.85 MiB` | **`20,898.71 MiB`** | **`-32.14 MiB (-0.15%)`** | **`5/5`** |
| Live `C=4` Server `VmHWM` / VRAM | `24,679.75 MiB` / `22.65 GiB` | `24,679.98 MiB` / `22.65 GiB` | `+0.23 MiB` / `0 B` | `0` extra GPU alloc |
| Context-Limit `HTTP 400` Boundary | `400` | `400` | exact | PASS |

## Formal & Edge-Case Verification
- **Gate 1 (Lean 4)**: `streaming_pretokenize_partition_exact_797` in `spec/LeanSonic/Proofs/ServingAndPrompt.lean` proves strict byte-offset progress (`n - nextEnd < n - pos`), strictly positive piece length (`1 ≤ nextEnd - pos`), exact foldl/flatten equivalence (`pieces.foldl (++) [] = pieces.flatten`), and control-token isolation (`3,023` audited theorems across `42` modules, `0 sorry`, `0` custom axioms).
- **Differential Exhaustive Suite (`stream_pretokenize_797_exhaustive_and_edge_cases`)**: Verifies `size_of::<QwenPretokenizeIter<'_>>() == 24 B` (`0` heap allocs), exact ASCII `0..=127` predicate identity (including `0x0B` VT), all `299,593` length `0..=6` sequences over `{'a','3','Ⅻ','!',' ','\t','\r','\n'}`, combining diacritics, ZWJ emoji, NBSP/ideographic spaces, control-token-like literals, `3/4/64/65/128/129/4095/4096 B` boundaries, `65,536` `'7'`s, real repo source files, and exact `BpePieceCache` hit/miss sequence identity.
