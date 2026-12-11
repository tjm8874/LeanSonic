# Issue #760 Benchmark Receipt — Integerized `QwenBpeTokenizer` Merge Table & Zero-`String` `encode_piece` (`2026-12-11`)

## Summary

`QwenBpeTokenizer::encode_piece` (`crates/leansonic-core/src/qwen_bpe.rs`) previously converted every input byte into a heap-allocated `String`, cloned adjacent `(String, String)` pairs on every merge scan (`2(n - 1)` `String::clone` calls in round 1 alone), allocated `format!("{target_a}{target_b}")`, and kept both `vocab: HashMap<String, u32>` and `merges: HashMap<(String, String), u32>` resident in host RAM.

### Changes
- **Load-Time Symbol Interning (`QwenBpeTokenizer::from_tokenizer_json`)**:
  - Interns all 256 GPT-2 byte symbols (`byte_sym_ids: [u32; 256]`) and all merge endpoints/results into dense internal `u32` IDs with `internal_to_vocab: Vec<Option<u32>>` (preserving intermediate-only merge symbols not in `vocab`, sparse vocabs, key-order independence, duplicate merge rank overrides, and both `"p0 p1"` and `["p0", "p1"]` JSON formats).
  - Replaces `HashMap<(String, String), u32>` with `HashMap<u64, (u32, u32)>` (`((left as u64) << 32) | (right as u64) -> (rank, merged_id)`), dropping all temporary `String` tables immediately after load (**`-51.7 MiB` steady-state Host RSS**).
- **Zero-`String` / Stack-Scratch `encode_piece`**:
  - Uses a `[u32; 64]` stack buffer for `<= 64`-byte pieces (99.9%+ of BPE pieces: `0` heap allocations, `0` `String` clones) with `Vec<u32>` fallback for `> 64`-byte pieces, and performs in-place left-to-right non-overlapping compaction while preserving exact lowest-rank / leftmost-tie merge order.
- **Differential Parity Unit Test (`integerized_bpe_matches_string_reference_across_edge_cases_760`)**:
  - Verifies exact token-ID identity against the string-based reference across all 256 raw bytes, sparse vocab (missing byte), intermediate-only merge chains, duplicate merge rank overrides, `"p0 p1"` + `["p0", "p1"]` merge formats, `"merges"` before `"vocab"` JSON order, overlapping repeats (`"aaaaaaa"`), `> 64`-byte unsplit pieces (`137` bytes), Japanese / combining chars / emoji, and added special tokens.

## Live HTTP Hardware Verification (`NVIDIA RTX PRO 5000 72GB Blackwell`, `LEANSONIC_SEQS=4`, `NVFP4 KV`, `DFlash 2`, `LEANSONIC_CTX=66560`, `N = 5` Interleaved `ABBA`)

| Workload (`stream=true`, mixed EN/JA/JSON, Cold Unique Prompts) | Prompt Tokens | Samples / Arm | Baseline Median / p95 TTFT | `#760` Median / p95 TTFT | Median / p95 Delta | `ABBA` Wins | Parity |
|---|---:|---:|---:|---:|---:|:---:|:---:|
| `32K_COLD` | `32,682` | `25` (`5 × 5`) | `1,255.45 ms` / `1,334.40 ms` | **`1,241.58 ms`** / **`1,318.30 ms`** | **`-1.11%` (`-13.88 ms`)** / **`-1.21%` (`-16.10 ms`)** | **`5/5`** | `100% Exact` |
| `64K_COLD` | `65,330` | `25` (`5 × 5`) | `2,677.66 ms` / `2,732.02 ms` | **`2,645.18 ms`** / **`2,704.62 ms`** | **`-1.21%` (`-32.48 ms`)** / **`-1.00%` (`-27.39 ms`)** | **`5/5`** | `100% Exact` |
| `SHORT` Control | `48` | `50` (`5 × 10`) | `24.21 ms` / `24.43 ms` | **`24.22 ms`** / **`24.31 ms`** | `+0.03%` / **`-0.49%`** | `3/5` (non-reg) | `100% Exact` |

- **Steady-State Host RSS (`VmRSS`)**: `2,061.7 MiB → 2,010.0 MiB` (**`-51.7 MiB`**, well under `<= +32 MiB` budget).
- **GPU VRAM Delta**: `0 B` additional GPU allocations.
- **Boundary & Gates**: `> max_ctx` returns `HTTP 400 context_length_exceeded` prior to SSE headers; `./tools/check_all_gates.sh` (`2,697` Lean 4 theorems, `0 sorry`, `0` custom axioms) passed cleanly.
