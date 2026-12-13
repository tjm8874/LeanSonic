# Issue #825 — Structured Tool-Call Turn-Level BPE `PrefixTokenCache`

- **Date**: 2026-12-13
- **Hardware**: NVIDIA RTX PRO 5000 72GB Blackwell (`sm_120a`, 110 SMs, Driver 595.99.02)
- **Model**: `Qwen4-35B-A3B` (`NVFP4`, `PresetB-Q6Q8`, `KV = NVFP4`, `DFlash 2 --spec auto`, `SEQS = 1`, `greedy`, `stream = true`, `max_tokens = 32`)
- **Decision**: **KEEP** — clears every Gate 1–5 bar (`64K` warm `encode p50` `-86.69%` to `-98.74%` `5/5`, `prepare_request p95` `-45.50%` to `-93.44%` `5/5`, plain/all-miss/1-char-edit controls `-0.28%` to `+1.89% <= +2%`, live HTTP `64K` `warm TTFT p95` `+0.02%` and `decode tok/s` `-0.05%` within `1%`, `+0.00 GiB` VRAM, `5.05–5.38 MiB <= 16 MiB` structured key storage, `100% 0-ULP` exact parity, `3,037` Lean 4 theorems)

> **Scope Note**: The throughput gain is strictly in CPU prompt encoding and pre-GPU-lock request preparation (`~1–4 ms/req` saved on `64K` agent loops). On live `64K` HTTP turns, end-to-end TTFT (`~2.76 s`) is dominated by GPU execution, so this change is reported as a CPU preparation optimization with verified zero GPU/TTFT/VRAM regression rather than a GPU inference speedup.

## Architecture

- **Unified Structured Key (`PrefixTokenCache` in `crates/leansonic-core/src/qwen_bpe.rs`)**:
  - Replaces the `tool_calls.is_empty()` cache bypass in `encode_qwen4_chat_turns_structured_cached` with exact structural turn keys `(normalized_effort, Vec<(role, content, Vec<ChatToolCall>)>)` comparing all fields (`id`, `name`, `arguments`, ordered `parsed_params`, `recovered_malformed`).
  - Scans entries MRU-first with an `O(1)` non-authoritative cumulative prefix fingerprint filter (`compute_prefix_fingerprints`) strictly followed by full exact structural equality (`cached_turns_exact_match` — zero hash-only matching).
  - Caches committed turns strictly up to `<|im_end|>\n` (`Control(IM_END)` + `UntrustedText("\n")`) and always re-appends the fresh generation tail (`<|im_start|>assistant\n<think>[</think>]`).
  - Enforces triple budget conservation (`max_entries = 64`, `max_cached_tokens = 2,097,152`, `max_key_bytes = 16 MiB` tracking exact `String::capacity()` & nested `Vec` capacities) with oversized non-eviction (`oversized_skips`).

## 1. Real-Vocab Qwen4 CPU Encode & Request Preparation `N = 5` ABBA (`100–128` Reqs/Arm)

Separate counting/parity pass (`100%` bit-exact token IDs vs full `encode_qwen4_chat_turns_structured`) and interleaved `N = 5` ABBA timed pass (`enc` = `Mutex::lock` + cached BPE encode incl. key compare/clone & ID clone; `prep` = `parse_openai_generation_request` + `structured_turns()` + `enc`):

| Workload | Reqs | `enc p50` A → B (µs, Δ, Wins) | `enc p95` A → B (µs, Δ) | `prep p95` A → B (µs, Δ, Wins) | Hits (A → B) | Key Mem (B) | Parity |
|---|---:|---:|---:|---:|---:|---:|:---:|
| **`repro_64k_ascii_32x4`** | `128` | `4,024.7 → 50.6` (**`-98.74%`**, `5/5`) | `4,515.4 → 59.5` (`-98.68%`) | `4,759.2 → 312.1` (**`-93.44%`**, `5/5`) | `0 → 124` | `5.38 MiB` | `100%` |
| **`nonrep_64k_p1_32x4` (1 call)** | `128` | `978.3 → 60.3` (**`-93.84%`**, `5/5`) | `1,041.9 → 70.4` (`-93.24%`) | `1,858.8 → 836.7` (**`-54.99%`**, `5/5`) | `0 → 124` | `5.17 MiB` | `100%` |
| `nonrep_64k_p2_32x4` (2 parallel) | `128` | `1,072.5 → 107.1` (**`-90.01%`**, `5/5`) | `1,197.4 → 135.1` (`-88.72%`) | `2,194.9 → 1,084.3` (**`-50.60%`**, `5/5`) | `0 → 124` | `5.06 MiB` | `100%` |
| `nonrep_64k_p8_32x4` (8 parallel) | `128` | `1,525.0 → 203.0` (**`-86.69%`**, `5/5`) | `2,017.3 → 307.3` (`-84.77%`) | `3,894.8 → 2,122.7` (**`-45.50%`**, `5/5`) | `0 → 124` | `5.37 MiB` | `100%` |
| `nonrep_16k_p1_32x4` (1 call) | `128` | `309.6 → 36.5` (**`-88.22%`**, `5/5`) | `363.3 → 49.5` (`-86.38%`) | `713.0 → 362.0` (**`-49.23%`**, `5/5`) | `0 → 124` | `5.05 MiB` | `100%` |
| Control: `ctrl_plain_64k_32x4` | `128` | `54.8 → 54.9` (`+0.33%`) | `64.7 → 64.2` (`-0.76%`) | `799.1 → 796.8` (`-0.28%`) | `124 → 124` | `5.09 MiB` | `100%` |
| Control: `ctrl_all_miss_16k_100` | `100` | `246.4 → 252.0` (`+2.30%`) | `250.2 → 255.7` (`+2.19%`) | `423.9 → 431.9` (`+1.89%`) | `0 → 0` | `3.75 MiB` | `100%` |
| Control: `ctrl_edit_1char_16k_100` | `100` | `247.0 → 253.1` (`+2.46%`) | `249.0 → 255.4` (`+2.61%`) | `426.4 → 430.4` (`+0.94%`) | `0 → 0` | `3.83 MiB` | `100%` |

## 2. Live `RTX PRO 5000 72GB` HTTP `SEQS = 1` `N = 5` ABBA (`64,365..69,406` Tokens, `100` Reqs/Arm)

| Metric | Arm A (`main`) | Arm B (`#825`) | Delta | Result |
|---|---:|---:|---:|:---:|
| Warm TTFT `p50` (`ms`) | `2,761.49` | `2,757.81` | `-0.13%` | Pass (`<= +1%`) |
| Warm TTFT `p95` (`ms`) | `2,857.81` | `2,858.45` | `+0.02%` | Pass (`<= +1%`) |
| Decode Throughput (`tok/s`) | `275.4` | `275.3` | `-0.05%` | Pass (`<= -1%`) |
| GPU VRAM (`GiB`) | `22.70` | `22.70` | `+0.00 GiB` (`0 B`) | Pass (`<= +16 MiB`) |
| `HTTP 400` Overflow / `usage` / `finish_reason` / Output SHA-256 | Exact | Exact | `0` diffs across `100` reqs/arm | **`100% 0-ULP` PASS** |

## 3. Formal Proofs & Correctness Edge Cases

- **Lean 4 Proof** (`spec/LeanSonic/Proofs/ServingAndPrompt.lean::structured_turn_bpe_prefix_cache_exact_and_bounded_825`, **`3,037` theorems** across `42` modules, `0 sorry`, `0` custom axioms).
- **Integration Tests** (`crates/leansonic-core/tests/structured_bpe_cache_825.rs`): covers growing 16-turn agent loop, parallel call reordering, identical empty `content: ""` with distinct arguments/names/IDs, malformed JSON `_raw` (`recovered_malformed`), control-string injection, `effort` changes, history truncation, 1-char historical argument edit, oversized key skip without evicting valid entries, and 1,000-request bounded key-byte stability.
