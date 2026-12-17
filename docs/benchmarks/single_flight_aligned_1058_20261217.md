# Issue #1058 — Cold Single-Flight `0-ULP` Aligned Shared Prefix Boundary (`K`) Receipt

- **Date**: `2026-12-17`
- **Issue**: `#1058` (Pre-wait selection of the largest `64`-aligned `0-ULP`-restorable shared prefix boundary `K` for cold single-flight coalescing + `ExactFp32` single-flight checkpoint publication + unified `b >= 32` NVFP4 QSA TC prefill threshold)
- **Hardware**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`, `110 SMs`)
- **Model**: `Qwen4-35B-A3B Official NVFP4` (`PresetB-Q6Q8`, `max_ctx = 40,960`, `max_b = 18,432`, `gen = 128`, greedy)
- **Protocol**: Interleaved `A / B / C` (`N = 6` rounds, cyclic order per round, full cold slot reset before every trial) vs **Arm D** (Cold Solo `0-ULP` reference across all 8 slots):
  - **Arm A (`legacy`)**: Existing `#829` raw `H = min(lcp, len_a - 1, len_b - 1)`
  - **Arm B (`pos`)**: `#1058` pre-wait `0-ULP`-aligned `K` selection using existing `gdn_mode`
  - **Arm C (`pos_fp32`, default)**: `#1058` pre-wait `0-ULP`-aligned `K` selection + `ExactFp32` specifically for the single-flight shared checkpoint (unless `LEANSONIC_GDN_REST_QUANT` was explicitly pinned by the user)

## Summary

1. **Formal Lean 4 Optimality & `LowRustIR`**: Proved `selectSingleFlightSharedPosPair1058` (`O(1)` 4-probe selector `{k0, k0-64, k0-128, (h/maxB)*maxB}`) sound, non-FP32 zero-stall, globally optimal over all `Nat`, and bit-exact with `LowRustIR` (`select_single_flight_shared_pos_pair_1058_ir`, `0` violations, `0` modularity warnings; `5,886` Lean 4 theorems across `80` modules). Exhaustive `25,600`-case CPU test matches brute-force oracle `25,600/25,600` (`raw H = 400`, `max 64-mult = 25,576`, `IR = 25,594`).
2. **Hidden `--kv nvfp4` `b >= 512` Cliff Unified to `>= 32`**: Real-GPU `0-ULP` logits audit caught that `gdn_qsa.rs` still gated NVFP4 QSA TC prefill on `b >= 512` while `#1032` specified `>= 32`, causing `1-ULP` logits divergence on `32..511`-token cached suffixes. Unifying NVFP4 QSA TC prefill to `b >= 32` (both single-slot and ragged) restored `100% 0-ULP` logits & token parity across all 3 KV modes (`NVFP4`, `INT8`, `FP16`).
3. **Massive End-to-End Speedups (`6/6` ABBA Sweeps)**:
   - **`ident_32768` (`C=8` identical `32,768` tok)**: **`-86.8%` to `-87.1%` TTFT p95 (`7.60×–7.77×`)** and **`-79.9%` to `-80.4%` makespan (`4.97×–5.11×`)**, **`6/6` wins**, `7` clones, exact **`33,216`** prefill rows (`262,144 → 33,216`, `-87.3%`).
   - **`real_code_rag_16419` (`C=8` real tokenized Rust source + distinct questions)**: **`-86.5%` to `-86.8%` TTFT p95 (`7.38×–7.59×`)** and **`-67.8%` to `-68.8%` makespan**, **`6/6` wins**, while eliminating Arm A's unaligned-split token drift (`a_drift_slots = 1 → 0`).
   - **Controls (`aligned_32768_128`, `non_shared_8192`)**: **`+0.0%` to `+0.1%`** delta on NVFP4 (and **`-86.9%` to `-87.1%`** gain on INT8/FP16 where Arm C unlocks `0-ULP` sharing!), zero regression (`<= 0.1%`, well inside the `2%` bar).

## Interleaved ABBA Results (`N = 6` Rounds, `RTX PRO 5000 72 GB`)

### 1. `--kv nvfp4` (`default_gdn = ExactFp32`, `max_b = 18,432`)

| Workload (`C = 8`, `gen = 128`) | Arm A p95 / Total | Arm B p95 / Total (`Δ`) | Arm C p95 / Total (`Δ`, Wins) | Clones (`A→C`) | Prefill Rows (`A→C`) | Arm A Drift | Arm B/C `0-ULP` vs Solo |
| :--- | ---: | ---: | ---: | :---: | ---: | :---: | :---: |
| **`ident_32768`** (`K=32,704`) | `10,491.5 / 11,741.6 ms` | `1,355.3 / 2,335.5 ms` (`-87.1% / -80.1%`) | **`1,350.2 / 2,330.8 ms` (`-87.1% / -80.1%`, `6/6`)** | `0 → 7` | `262,144 → 33,216` | `0/8` | **EXACT (`0-ULP`)** |
| **`unaligned_32805_128`** (`K=32,768`) | `11,004.4 / 12,213.4 ms` | `1,418.4 / 2,698.7 ms` (`-87.1% / -77.9%`) | **`1,417.9 / 2,698.6 ms` (`-87.1% / -77.9%`, `6/6`)** | `0 → 7` | `263,464 → 34,088` | `0/8` | **EXACT (`0-ULP`)** |
| **`real_code_rag_16419`** (`K=16,384`) | `5,500.1 / 6,921.0 ms` | `726.0 / 2,215.6 ms` (`-86.8% / -68.0%`) | **`724.6 / 2,214.6 ms` (`-86.8% / -68.0%`, `6/6`)** | `0 → 7` | `131,503 → 16,815` | `1/8` | **EXACT (`0-ULP`)** |
| **`aligned_32768_128`** (Control) | `1,402.0 / 2,776.3 ms` | `1,404.4 / 2,779.7 ms` (`+0.2% / +0.1%`) | **`1,402.6 / 2,778.0 ms` (`+0.0% / +0.1%`, `3/6`)** | `7 → 7` | `33,792 → 33,792` | `0/8` | **EXACT (`0-ULP`)** |
| **`non_shared_8192`** (Control) | `2,682.4 / 4,051.7 ms` | `2,679.3 / 4,050.0 ms` (`-0.1% / -0.0%`) | **`2,679.5 / 4,051.5 ms` (`-0.1% / -0.0%`, `2/6`)** | `0 → 0` | `65,536 → 65,536` | `0/8` | **EXACT (`0-ULP`)** |

### 2. `--kv int8` (`default_gdn = RestingInt8ValueAxis`, `max_b = 18,432`)

| Workload (`C = 8`, `gen = 128`) | Arm A p95 / Total | Arm B p95 / Total (`Δ`) | Arm C p95 / Total (`Δ`, Wins) | Clones (`A→B→C`) | Prefill Rows (`A→C`) | Arm A Drift | Arm B/C `0-ULP` vs Solo |
| :--- | ---: | ---: | ---: | :---: | ---: | :---: | :---: |
| **`ident_32768`** (`K=32,704`) | `10,625.0 / 11,900.7 ms` | `10,673.3 / 11,948.5 ms` (`+0.5% / +0.4%`) | **`1,385.8 / 2,396.4 ms` (`-87.0% / -79.9%`, `6/6`)** | `0 → 0 → 7` | `262,144 → 33,216` | `0/8` | **EXACT (`0-ULP`)** |
| **`unaligned_32805_128`** (`K=32,768`) | `11,202.5 / 12,405.7 ms` | `11,179.4 / 12,382.3 ms` (`-0.2% / -0.2%`) | **`1,451.8 / 2,740.3 ms` (`-87.0% / -77.9%`, `6/6`)** | `0 → 0 → 7` | `263,464 → 34,088` | `0/8` | **EXACT (`0-ULP`)** |
| **`real_code_rag_16419`** (`K=16,384`) | `5,579.9 / 7,024.1 ms` | `5,561.8 / 7,016.2 ms` (`-0.3% / -0.1%`) | **`740.6 / 2,261.0 ms` (`-86.7% / -67.8%`, `6/6`)** | `0 → 0 → 7` | `131,503 → 16,815` | `1/8` | **EXACT (`0-ULP`)** |
| **`aligned_32768_128`** | `11,144.8 / 12,366.0 ms` | `11,118.7 / 12,340.2 ms` (`-0.2% / -0.2%`) | **`1,441.5 / 2,861.6 ms` (`-87.1% / -76.9%`, `6/6`)** | `0 → 0 → 7` | `263,168 → 33,792` | `0/8` | **EXACT (`0-ULP`)** |
| **`non_shared_8192`** (Control) | `2,733.4 / 4,055.2 ms` | `2,732.5 / 4,051.5 ms` (`-0.0% / -0.1%`) | **`2,733.7 / 4,052.6 ms` (`+0.0% / -0.1%`, `4/6`)** | `0 → 0 → 0` | `65,536 → 65,536` | `0/8` | **EXACT (`0-ULP`)** |

### 3. `--kv fp16` (`default_gdn = RestingInt8ValueAxis`, `max_b = 18,432`)

| Workload (`C = 8`, `gen = 128`) | Arm A p95 / Total | Arm B p95 / Total (`Δ`) | Arm C p95 / Total (`Δ`, Wins) | Clones (`A→B→C`) | Prefill Rows (`A→C`) | Arm A Drift | Arm B/C `0-ULP` vs Solo |
| :--- | ---: | ---: | ---: | :---: | ---: | :---: | :---: |
| **`ident_32768`** (`K=32,704`) | `11,665.4 / 12,939.3 ms` | `11,650.3 / 12,924.0 ms` (`-0.1% / -0.1%`) | **`1,535.1 / 2,532.9 ms` (`-86.8% / -80.4%`, `6/6`)** | `0 → 0 → 7` | `262,144 → 33,216` | `0/8` | **EXACT (`0-ULP`)** |
| **`unaligned_32805_128`** (`K=32,768`) | `11,928.6 / 13,137.8 ms` | `11,909.3 / 13,105.8 ms` (`-0.2% / -0.2%`) | **`1,571.1 / 2,843.9 ms` (`-86.8% / -78.4%`, `6/6`)** | `0 → 0 → 7` | `263,464 → 34,088` | `1/8` | **EXACT (`0-ULP`)** |
| **`real_code_rag_16419`** (`K=16,384`) | `5,954.1 / 7,394.9 ms` | `5,931.9 / 7,369.5 ms` (`-0.4% / -0.3%`) | **`806.6 / 2,307.8 ms` (`-86.5% / -68.8%`, `6/6`)** | `0 → 0 → 7` | `131,503 → 16,815` | `1/8` | **EXACT (`0-ULP`)** |
| **`aligned_32768_128`** | `11,868.8 / 13,065.6 ms` | `11,857.6 / 13,053.4 ms` (`-0.1% / -0.1%`) | **`1,557.9 / 2,942.2 ms` (`-86.9% / -77.5%`, `6/6`)** | `0 → 0 → 7` | `263,168 → 33,792` | `0/8` | **EXACT (`0-ULP`)** |
| **`non_shared_8192`** (Control) | `2,888.8 / 4,202.1 ms` | `2,888.9 / 4,201.5 ms` (`+0.0% / -0.0%`) | **`2,888.9 / 4,201.4 ms` (`+0.0% / -0.0%`, `5/6`)** | `0 → 0 → 0` | `65,536 → 65,536` | `0/8` | **EXACT (`0-ULP`)** |

## Safety, Cancellation, CoW, Speculative Parity & Sanitizers

- **Leader + Follower Cancellation (`C=4`)**: `2/2` surviving followers completed (`128` tokens each, `0` stranded followers) across `NVFP4`, `INT8`, and `FP16` KV.
- **VMM CoW Rewind (`--test-cow-rewind`)**: `share_0ulp=true rewind_0ulp=true peer_intact_0ulp=true reset_cont_0ulp=true`.
- **DFlash 2 `K=7` Parity (`verify-parity`, `--kv nvfp4`, `synth:64`)**: `100% 0-ULP` PASS.
- **Sanitizers (`--kv nvfp4`, `synth:64`)**: `compute-sanitizer --tool memcheck --padding 65536` **`0 errors`**; `compute-sanitizer --tool synccheck` **`0 errors`**.
- **Decision**: **KEEP Arm C (`AlignedPosAndExactFp32`) as default** (`LEANSONIC_SINGLE_FLIGHT_MODE=pos_fp32`, honoring explicit `LEANSONIC_GDN_REST_QUANT` overrides).

## Reproduction Command

```bash
LEANSONIC_KV=nvfp4 Q4_1058_ROUNDS=6 Q4_1058_GEN=128 \
  Q4_TEST_WEIGHTS_DIR=./weights/Qwen4-35B-A3B-NVFP4 \
  cargo test --release -p leansonic-cli --bin leansonic \
  bench_single_flight_aligned_1058_abba -- --ignored --nocapture
```
