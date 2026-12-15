# Qwen4-35B-A3B Guided Literal Second-Byte CSR Mask Index (`#957`) — Real Blackwell GPU Receipt (2026-12-15)

## Summary

- **Issue**: `#957` (clean-room adaptation inspired by `jesdga95/basalt` PR `#2528` MIT, *XGrammar* `arXiv:2411.15100`, *DOMINO* `arXiv:2403.06988` — attributed in `CREDITS.md`)
- **Hardware**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`, 110 SMs, Driver `595.99.02`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`)
- **Model / Weights**: `Qwen4-35B-A3B` Official NVFP4 (`PresetB-Q6Q8`, `40/40 VRAM`, `kv=FP16`, `max_ctx=4096`, `VRAM 22.18/71.12 GiB`) + `DFlash 2` 5-layer block-diffusion drafter
- **Workload**: Strict `response_format: { "type": "json_schema" }` 3-city nested object schema (`tokyo`, `paris`, `cairo`, 6 required fields each; `188` output tokens, `temp=0.0`, `forbid_thinking=true`, pure masked `--spec 0` reference without `forced_continuation()`)
- **Test Harness**: `crates/leansonic-core/tests/guided_spec_gpu_942.rs::gpu_qwen4_guided_spec_0ulp_and_abba_942`

## Verification Results

### 1. Strict `0-ULP` Parity, Formal Proofs & Memory Budget

| Check | Result | Notes |
|---|---|---|
| Lean 4 Formal Proofs (`GrammarBitset.lean` Section 8) | **PASS (`4,610` theorems)** | `literal_one_byte_second_byte_split_equiv_957`, `literal_prefix_shared_next_state_equiv_957` (`0 sorry`, `0` custom axioms) |
| CPU Full-Vocab Brute-Force Equivalence (`literal_second_byte_index_matches_bruteforce_0ulp_957`) | **PASS (`0-ULP`)** | Duplicate 1-byte IDs, boundary-crossing tokens, string/int/bool/EOS, `#952` regression |
| Pure Masked `--spec 0` Token Parity (`Ref == Arm A == Arm B`) | **PASS (`0-ULP`)** | `188/188` tokens bit-identical, valid JSON |
| Full-Vocab `read_logits()` Parity (`non_forced ∈ {2, 3, 4}` × `{full_accept, mid_reject}`) | **PASS (`0-ULP`)** | **6/6 cases**: `0 / 248,320` mask mismatches, `max_abs_diff = 0.000000`, `0` bit diffs |
| Additional GPU VRAM Allocation | **`0 B`** | Peak VRAM identical (`22.18 / 71.12 GiB`) |
| `SharedGrammarVocab` Host Index Overhead (`Arc`-shared, `0` per-request clones) | **`799.5 KiB` (`818,640 B`)** | Strictly `<= 1 MiB` (`SECOND_BYTE_INDEX_MIN_BUCKET = 2048` + `b' '`) |
| `compute-sanitizer --tool memcheck --padding 65536` | **PASS (`0 errors`)** | `Q4_SAN_ONLY=1`, all 6 `read_logits()` cases `0` bit diffs |

### 2. Real Blackwell GPU Throughput (`RTX PRO 5000 72GB`, 3 Interleaved Baseline vs `#957` Pairs + `N=6` ABBA Each)

| Arm | Pre-`#957` (`main @ e991cf7`) | Post-`#957` | Speedup |
|---|---:|---:|---:|
| **Pure Masked `--spec 0` (`Ref`, 187 steps)** | `72.42 tok/s` (`72.18 / 72.44 / 72.42`) | **`203.23 tok/s`** (`203.59 / 203.10 / 203.23`) | **`2.81×` (`+180.6%`)** |
| **Guided `DFlash 2` Single-Span (`Arm A`, 46 steps, `N=6` med)** | `85.37 tok/s` (`85.00 / 85.37 / 85.58`) | **`358.83 tok/s`** (`358.83 / 355.96 / 366.02`) | **`4.20×` (`+320.3%`)** |
| **Guided `DFlash 2` Multi-Span (`Arm B`, 42 steps, `N=6` med)** | `86.02 tok/s` (`85.38 / 86.07 / 86.02`) | **`369.79 tok/s`** (`369.79 / 363.32 / 374.56`) | **`4.30×` (`+329.9%`)** |
| **Multi-Span vs Single-Span (`Arm B vs Arm A`, `N=6` ABBA)** | `+0.51%` | **`+2.33%–+3.05%` (`6/6` wins)** | — |

## Root Cause & Mechanism

In strict JSON schemas (`": "` key suffix), when `Frame::Literal` has a 1-byte trailing space remaining, every space-prefixed BPE token previously reached `can_accept_bytes`'s `self.clone(); stack.pop(); normalize()` path (cloning the full `GrammarState` tens of thousands of times per uncached literal state). Hoisting post-literal `S'` + `S'.allowed_bytes()` once per state and indexing high-fanout first-byte buckets (`b' '` and buckets `>= 2,048`) by second byte eliminates per-token `GrammarState` clones and skips >99% of rejected space-prefixed tokens, lifting pure-masked `--spec 0` by `2.81×` and guided `DFlash 2` by `4.30×` (`86.02 -> 369.79 tok/s`, `0-ULP`).
