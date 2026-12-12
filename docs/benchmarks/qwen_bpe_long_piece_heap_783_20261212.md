# Issue `#783` Benchmark Receipt — Qwen BPE Long-Piece Round-Batched Neighbor-Update Heap (`2026-12-12`)

## Summary

Replaced the `O(L^2)` full-scan BPE loop in `crates/leansonic-core/src/qwen_bpe.rs` for long unsplit pieces (`>= 65 B`, capped at `512 KiB`) with an array-backed doubly-linked list + min-heap `(rank, pos)` using **round-end deferred neighbor re-evaluation** and a lazily allocated reusable `BpeLongScratch`. Short pieces (`<= 64 B`) remain on the exact zero-allocation `[u32; 64]` stack-array path, and tables whose merge ranks are not strictly unique or non-self-looping fail closed to the reference full-scan path.

- **Exactness**: `100%` exact token-ID, usage, greedy text, and HTTP `400 context_length_exceeded` parity across the `aaaa` (`0:(aa,a)->aaa, 1:(a,a)->aa -> [aa,aa]`) counterexample, `10,000` randomized differential fuzz cases, synthetic `N=64/256` CJK, all real `Qwen4-35B-A3B` `tokenizer.json` corpora, and live HTTP `RTX PRO 5000 72 GB` ABBA runs (`0-ULP` unchanged).
- **Real `Qwen4` Vocab Speedup (`th = 65 B`)**: **`+95.1%` (`20.4×`)** on `6.3 KB` unsegmented CJK, **`+94.6%` (`18.4×`)** on `18.9 KB` unsegmented CJK, **`+80.8%` (`5.20×`)** on `4.8 KB` unsegmented English, and **`+51.5%` (`2.06×`)** on normal punctuated Japanese (`16 KB`).
- **Live HTTP `N = 5` Interleaved ABBA (`100` req/arm on `RTX PRO 5000 72 GB`)**:
  - `32K` (`33,099` tok) cold unsegmented TTFT p95: **`1,423.07 → 1,363.86 ms` (`+4.16%`, `5/5` wins)**; median **`1,414.60 → 1,353.74 ms` (`+4.30%`, `5/5` wins)**.
  - `64K` (`62,315` tok) cold unsegmented TTFT p95: **`2,731.91 → 2,622.77 ms` (`+3.99%`, `5/5` wins)**; median **`2,722.05 → 2,610.06 ms` (`+4.11%`, `5/5` wins)**.
  - Controls: normal punctuated JA p95 **`+0.86%`** (`4/5` wins), mixed EN/JSON p95 **`+0.21%`** (`4/5` wins), `48`-tok short median **`-0.01%`**, warm multi-turn Turn-2 **`+3.26%`**, `C=4` concurrent `4K` max TTFT **`+1.44%`**, `gen=128` decode **`+1.16%`**.
  - Memory: **`0 B`** additional GPU allocation; `C=4` Peak Host RSS (`VmHWM`) `24,678.54 → 24,678.69 MiB` (**`+0.15 MiB`**, well within `<= 32 MiB`).

## 1. Real `Qwen4-35B-A3B` `tokenizer.json` Threshold Sweep (`65 / 128 / 256 / 512 B`)

Release binary (`cargo test --release -p leansonic-core bpe_neighbor_heap_783_real_vocab_bench`), `15` iterations/point, median encode latency (`us`), `100%` exact token-ID match on every corpus & threshold:

| Corpus | Pieces | Max Piece | Tokens | Full Scan (`us`) | `th=65 B` (`us`, `Δ`) | `th=128 B` (`us`, `Δ`) | `th=256 B` (`us`, `Δ`) | `th=512 B` (`us`, `Δ`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `unseg_cjk_6kB` | 1 | 6,288 B | 1,392 | `4,833.4` | **`236.9` (`+95.1%`)** | `235.6` (`+95.1%`) | `235.6` (`+95.1%`) | `235.9` (`+95.1%`) |
| `unseg_cjk_18kB` | 1 | 18,864 B | 4,176 | `14,435.8` | **`784.3` (`+94.6%`)** | `780.3` (`+94.6%`) | `779.0` (`+94.6%`) | `780.9` (`+94.6%`) |
| `long_en_4.7kB` | 1 | 4,800 B | 1,080 | `1,370.7` | **`263.4` (`+80.8%`)** | `261.0` (`+81.0%`) | `261.1` (`+81.0%`) | `261.4` (`+80.9%`) |
| `normal_ja_16kB` | 1,440 | 81 B | 4,320 | `2,959.3` | **`1,435.7` (`+51.5%`)** | `2,950.6` (`+0.3%`) | `2,953.2` (`+0.2%`) | `2,951.5` (`+0.3%`) |
| `mixed_en_json_18kB` | 4,920 | 15 B | 5,640 | `336.5` | **`332.2` (`+1.3%`)** | `330.3` (`+1.8%`) | `330.4` (`+1.8%`) | `330.4` (`+1.8%`) |
| `repeat_a_4kB` *(worst-case)* | 1 | 4,096 B | 512 | `52.6` | `178.7` (`-239.6%`) | `178.0` (`-238.3%`) | `178.0` (`-238.3%`) | `178.3` (`-238.8%`) |

`th = 65 B` (`> 64 B`) was selected as default because it aligns cleanly with the existing `<= 64 B` zero-allocation stack-buffer boundary while unlocking `+51.5%` speedup on normal punctuated Japanese (`65–81 B` clauses) alongside `+80.8%–95.1%` on long unsegmented CJK/English pieces.

## 2. Live HTTP `N = 5` Interleaved ABBA (`RTX PRO 5000 72 GB`)

- **Configuration**: `NVIDIA RTX PRO 5000 72GB Blackwell`, `Qwen4-35B-A3B` (`NVFP4`), `--kv nvfp4`, `DFlash 2` (`--spec 7`), greedy (`temperature=0`), `LEANSONIC_SEQS=4`, `LEANSONIC_CTX=66560`, `taskset -c 0-15`, `A = main @ 7bcb284`, `B = #783 (th=65 B, max=512 KiB)`, interleaved `A B / B A / A B / B A / A B`.
- **TTFT definition**: Wall-clock time from HTTP `POST /v1/chat/completions` (`stream: true`) to first non-empty SSE delta token.

| Workload | Req / Arm | Prompt Tokens | Arm A Med (`ms`) | Arm B Med (`ms`) | Med `Δ` | Arm A p95 (`ms`) | Arm B p95 (`ms`) | p95 `Δ` | Pair Wins (p95) | Parity |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `32K` Cold Unseg CJK/EN | 100 | 33,099 | `1,414.60` | **`1,353.74`** | **`+4.30%`** | `1,423.07` | **`1,363.86`** | **`+4.16%`** | **`5 / 5`** | `100%` |
| `64K` Cold Unseg CJK/EN | 100 | 62,315 | `2,722.05` | **`2,610.06`** | **`+4.11%`** | `2,731.91` | **`2,622.77`** | **`+3.99%`** | **`5 / 5`** | `100%` |
| `4K` Cold Unseg CJK/EN | 50 | 3,883 | `202.25` | **`195.42`** | **`+3.38%`** | `272.74` | **`267.86`** | **`+1.79%`** | **`5 / 5`** | `100%` |
| Control: Punctuated JA (`4K`) | 50 | 3,996 | `199.43` | **`198.65`** | `+0.39%` | `209.47` | **`207.67`** | `+0.86%` | `4 / 5` | `100%` |
| Control: Mixed EN/JSON (`4K`) | 50 | 4,030 | `198.61` | `198.94` | `-0.17%` | `205.46` | **`205.03`** | `+0.21%` | `4 / 5` | `100%` |
| Control: Short Prompt (`60` tok) | 50 | 60 | `26.27` | `26.28` | `-0.01%` | `61.29` | `62.10` | `-1.32%` | `3 / 5` | `100%` |

### Additional Checks
- **Decode Throughput (`gen=128`, `DFlash 2`)**: `324.53 → 328.29 tok/s` (`+1.16%`, `0` regression).
- **Warm Multi-Turn (`4K` Turn 2 TTFT)**: `201.71 → 195.14 ms` (`+3.26%`, `100%` exact token/text parity).
- **Concurrent `C = 4` `4K` Unsegmented Max TTFT**: `1,088.30 → 1,072.61 ms` (`+1.44%`, `100%` exact parity).
- **Peak Host RSS (`VmHWM` under `C = 4`)**: `24,678.54 → 24,678.69 MiB` (**`+0.15 MiB`**, within `<= 32 MiB` budget); **`0 B`** additional GPU VRAM.
- **HTTP `400 context_length_exceeded` Boundary (`> 66,560` tok)**: Identical `400` response on both `A` and `B`.
