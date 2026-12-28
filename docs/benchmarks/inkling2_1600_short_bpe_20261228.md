# Issue `#1600`: Inkling-2-Mini Short-Piece (`< 128 B`) BPE Adjacent-Rank Caching

- **Date**: 2026-12-28
- **Hardware**: 1× NVIDIA RTX PRO 5000 72 GB Blackwell (`sm_120a`), Linux `x86_64`
- **Model**: Official `Inkling-2-Mini` (`24/24` VRAM, FP16 KV, `ctx=40960`, `DSpark K=7`, greedy, official `tiktoken/tokenizer.model`)
- **Lean 4 Proofs**: `spec/LeanSonic/Proofs/TiktokenShortMerge1600.lean` (`12,082` theorems / `207` modules, `0 sorry`, `0` custom axioms, `0` faithfulness violations)
- **Implementation**: `crates/leansonic-core/src/tiktoken.rs` (`merge_short_cached_ranks_1600` — `[u8; 128]` bounds + `[u32; 128]` adjacent ranks = `640 B` stack, `0` per-piece heap allocations)
- **Verdict**: **KEEP Arm B (`CachedAdjRanks` `[2..127 B]`)** (`24/24` GPU TTFT ABBA wins, beats both `B8` and `Arm C` lowered-heap across all 6 workloads, `0-ULP` parity, `+0 B` VRAM)

---

## 1. Official `tokenizer.model` Parity & Encode ABBA (`N = 6`)

Zero token-ID or `RoleSpan` diffs across all 6 workloads and all 6 modes (`A`, `B2`, `B8`, `C16`, `C32`, `C64`), plus `8,188` exhaustive binary strings and the `aaaa` (`aaa=0, a=1, aa=3 -> [0, 1]`) counterexample.

| Workload | Tokens | Arm A (Legacy) | **Arm B2 (`[2..127 B]`)** | Arm B8 (`[8..127 B]`) | Arm C (`heap@16`) | Arm C (`heap@32`) | Arm C (`heap@64`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `jp_2k` | 1,645 | `0.905 ms` | **`0.194 ms` (`-78.6%`)** | `0.194 ms` (`-78.5%`) | `0.220 ms` (`-75.7%`) | `0.310 ms` (`-65.7%`) | `0.507 ms` (`-44.0%`) |
| `jp_16k` | 12,570 | `7.001 ms` | **`1.483 ms` (`-78.8%`)** | `1.484 ms` (`-78.8%`) | `1.678 ms` (`-76.0%`) | `2.369 ms` (`-66.2%`) | `3.888 ms` (`-44.5%`) |
| `jp_32k` | 25,110 | `13.978 ms` | **`2.947 ms` (`-78.9%`, 4.74×)** | `2.951 ms` (`-78.9%`) | `3.355 ms` (`-76.0%`) | `4.733 ms` (`-66.1%`) | `7.788 ms` (`-44.3%`) |
| `code_32k` | 25,160 | `3.893 ms` | **`2.374 ms` (`-39.0%`)** | `2.715 ms` (`-30.3%`) | `3.895 ms` (`+0.0%`) | `3.874 ms` (`-0.5%`) | `3.884 ms` (`-0.2%`) |
| `en_32k` | 20,490 | `3.049 ms` | **`1.825 ms` (`-40.1%`)** | `1.886 ms` (`-38.2%`) | `3.052 ms` (`+0.1%`) | `3.048 ms` (`-0.0%`) | `3.041 ms` (`-0.3%`) |
| `edge_utf8_crlf` | 3,358 | `0.439 ms` | **`0.264 ms` (`-39.8%`)** | `0.265 ms` (`-39.6%`) | `0.438 ms` (`-0.2%`) | `0.437 ms` (`-0.3%`) | `0.438 ms` (`-0.1%`) |

---

## 2. Real Blackwell GPU Cached-Resend TTFT Interleaved ABBA (`N = 6`)

All 4 workloads verified `0-ULP` identical GPU generated output token IDs (`A == B2`), `+0 B` VRAM.

| Workload | Encode (A → B2) | Encode Delta | Cached-Resend TTFT (A → B2) | **TTFT Delta** | Wins |
| :--- | ---: | ---: | ---: | ---: | :---: |
| **`jp_32k`** | `13.766 → 2.962 ms` | `-78.5%` | **`36.808 → 26.026 ms`** | **`-29.29%`** | **`6/6`** |
| **`jp_16k`** | `6.895 → 1.486 ms` | `-78.4%` | **`29.473 → 24.050 ms`** | **`-18.40%`** | **`6/6`** |
| **`code_32k`** | `3.840 → 2.375 ms` | `-38.2%` | **`27.000 → 25.550 ms`** | **`-5.37%`** | **`6/6`** |
| **`en_32k`** | `3.001 → 1.853 ms` | `-38.3%` | **`26.204 → 25.050 ms`** | **`-4.41%`** | **`6/6`** |

## 3. Memory & Engineering Takeaways

- **VRAM / Heap**: `+0 B` resident VRAM, `640 B` stack workspace (`[u8; 128]` + `[u32; 128]`), `0` per-piece heap allocations.
- **Arm B2 vs B8 vs C**: Lowering the `BinaryHeap` threshold (Arm C) still incurs `O(n)` heap allocations per piece and fails completely on `code_32k`/`en_32k` (`0%` gain). Using stack-allocated `B2` (`[2..127 B]`) eliminates both quadratic hash lookups on long CJK runs (`-78.9%`) and per-piece `Vec` heap allocations on `2..7 B` words/identifiers (`-39.0%..-40.1%`).
