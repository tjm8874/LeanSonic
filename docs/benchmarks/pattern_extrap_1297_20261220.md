# `#1297` Repeat / Periodic-Cycle / Constant-Step / Periodic-Step Greedy Pattern Extrapolation Lookup + Wide Greedy Verify

- **Date**: `2026-12-20`
- **Issue**: `#1297` (clean-room attribution to `jesdga95/basalt` PR `#3741`, MIT License; see `CREDITS.md`)
- **Lean 4 SSOT**: [`spec/LeanSonic/Proofs/SpecVerify/PatternExtrap1297.lean`](../../spec/LeanSonic/Proofs/SpecVerify/PatternExtrap1297.lean) (`5` `LowRustIR` functions, `9` constants, `5` constructive theorems, `0 sorry`, `0` custom axioms)
- **Rust Implementation**: [`crates/leansonic-core/src/pattern_extrap.rs`](../../crates/leansonic-core/src/pattern_extrap.rs), wired into `NemoChonkGpuEngine`, `Qwen38` (`SuffixDrafter` / `qwen38_mtp` / `qwen38_dmtp`), and `Qwen4` (`qwen4_mtp`)
- **Runtime Controls**: `LEANSONIC_PATTERN_EXTRAP=1|0` (default enabled), `LEANSONIC_NC_PATTERN_MAX_B` (`4..=32` resident, clamped to `<= min(16, cache_slots / 10)` offloaded)
- **VRAM Overhead**: **`+0 B`** on non-pattern workloads (lazy `NcGdpVerifyCkpt` growth from `cap_b=4` only when wide `B > 4` pattern verify triggers; `verify_graphs` invalidated cleanly on growth)

## 1. Gate 3: `0-ULP` Exact Parity & `compute-sanitizer`

- **Sanitizer (`NVIDIA RTX PRO 5000 72GB Blackwell`, `max_verify_b = 32`)**:
  - Command: `NC_1297_MODE=sanitizer compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77 <leansonic_core-test> nc_1297_gpu_pattern_extrap_0ulp_and_abba --ignored --nocapture`
  - Exercised full `B = 32` wide verify (`acc = 32.00` on `json_seq` and `periodic_csv`, `pat_steps = 0` on `prose`): **`ERROR SUMMARY: 0 errors` (`exit 0`)**.
- **`0-ULP` Exact Greedy Token Match (`Solo == Base MTP == Pattern Extrap`, `gen = 192`)**:
  - `RTX PRO 5000 72 GB` (On-VRAM, `max_verify_b = 32`): **`5/5` prompts `100%` exact (`192/192` tokens)** (`json_seq`, `periodic_csv`, `repeat_line`, `conversation`, `prose`).
  - `RTX PRO 4500 32 GB` (Offload Clock-LFU `231/512` slots, `cpu_cold = off`, `max_verify_b = 16`): **`5/5` prompts `100%` exact (`192/192` tokens)**.
  - `RTX PRO 4500 32 GB` (Offload Clock-LFU + `cpu_cold = 12t/avx512`): **`4/4` A/A-deterministic prompts `100%` exact** (`json_seq`, `periodic_csv`, `repeat_line`, `prose`; `conversation` had `pat_steps = 0` with baseline Clock-LFU CPU/GPU cache placement variance).
- **Non-Greedy & Grammar Bypass (Unit Red→Green)**: `red_green_1297_pattern_extrap_all_modes_and_guards` verifies `is_greedy = false` (`temperature > 0`), `has_grammar_conflict = true`, `rem_ctx < 2`, and vocab-boundary clamping all return `None` / stay strictly inside `[0, vocab_size)`.

## 2. Gate 4: Interleaved `N = 5` ABBA (`NemoChonk-Nano-95B-A7B-Preview`, `gen = 192`, `max_ctx = 4096`)

### A. `NVIDIA RTX PRO 5000 72GB Blackwell` (On-VRAM, `max_verify_b = 32`)

| Workload | Pattern Mode | Base MTP (`tok/s`) | Pattern Extrap (`tok/s`) | Speedup | ABBA Wins | Step (`ms`) | Accepted (`tok/step`) | Pattern Steps / Acc | `0-ULP` |
| :--- | :--- | ---: | ---: | ---: | :---: | ---: | ---: | :---: | :---: |
| `json_seq` | Periodic-Step | `228.30` | **`445.21`** | **`+95.01%` (`1.95×`)** | `5/5` | `16.82 → 19.60` | `3.84 → 8.73` | `4` / `115` | PASS |
| `periodic_csv` | Periodic-Cycle | `192.00` | **`1,110.06`** | **`+478.14%` (`5.78×`)** | `5/5` | `16.67 → 28.83` | `3.20 → 32.00` | `6` / `185` | PASS |
| `repeat_line` | Repeat (`p=1`) | `227.25` | **`972.64`** | **`+328.01%` (`4.28×`)** | `5/5` | `16.25 → 24.68` | `3.69 → 24.00` | `6` / `181` | PASS |
| `conversation` | Non-pattern ctrl | `126.09` | `126.10` | `+0.01%` | `2/5` | `16.73 → 16.73` | `2.11 → 2.11` | `0` / `0` | PASS |
| `prose` | Non-pattern ctrl | `136.20` | `136.19` | `-0.01%` | `2/5` | `16.59 → 16.59` | `2.26 → 2.26` | `0` / `0` | PASS |

### B. `NVIDIA RTX PRO 4500 32GB Blackwell` (Offload Clock-LFU `231/512`, `cpu_cold=12t/avx512`, `max_verify_b = 16`)

| Workload | Pattern Mode | Base MTP (`tok/s`) | Pattern Extrap (`tok/s`) | Speedup | ABBA Wins | Step (`ms`) | Accepted (`tok/step`) | Pattern Steps / Acc | `0-ULP` (GPU Offload) |
| :--- | :--- | ---: | ---: | ---: | :---: | ---: | ---: | :---: | :---: |
| `json_seq` | Periodic-Step | `163.79` | **`279.92`** | **`+70.90%` (`1.71×`)** | `5/5` | `23.16 → 24.50` | `3.80 → 6.86` | `8` / `111` | PASS |
| `periodic_csv` | Periodic-Cycle | `134.15` | **`571.55`** | **`+326.05%` (`4.26×`)** | `5/5` | `21.25 → 27.99` | `2.84 → 16.00` | `12` / `179` | PASS |
| `repeat_line` | Repeat (`p=1`) | `152.17` | **`558.34`** | **`+266.91%` (`3.67×`)** | `5/5` | `20.68 → 24.56` | `3.15 → 13.71` | `12` / `175` | PASS |
| `conversation` | Non-pattern ctrl | `93.56` | `93.56` | `-0.01%` | `3/5` | `20.64 → 20.70` | `1.94 → 1.94` | `0` / `0` | PASS |
| `prose` | Non-pattern ctrl | `106.43` | `106.18` | `-0.23%` | `3/5` | `19.41 → 19.44` | `2.06 → 2.06` | `0` / `0` | PASS |

## 3. Reproduction

```bash
# Unit Red->Green test (all 4 pattern modes + non-greedy / grammar / vocab guards)
cargo test -p leansonic-core --lib red_green_1297_pattern_extrap_all_modes_and_guards

# GPU 0-ULP parity + N=5 interleaved ABBA on NemoChonk
NC_MODEL_DIR=./weights/nemochonk-nano-95b-a7b-preview \
NC_1297_MODE=all NC_1297_ROUNDS=5 \
cargo test --release -p leansonic-core --lib nc_1297_gpu_pattern_extrap_0ulp_and_abba -- --ignored --nocapture
```
