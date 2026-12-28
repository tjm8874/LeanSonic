# Qwen3.8 Full-Vocab Sampled MTP Parallel Row 0 / Row 1 Distribution Build (`#1596`)

- **Date**: `2026-12-28`
- **Hardware**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`, PCIe, `48/48` Z24 VRAM resident, `compact OFF`, `ctx = 8192`, `C = 1`, `k_max = 3`, `#1560` + `#1569` enabled)
- **Model**: `Qwen3.8-Flash-Next Z24` (`248,320` vocab, 1-layer built-in MTP drafter)
- **Lean 4 SSOT**: `spec/LeanSonic/Proofs/Qwen38MtpParallelRow01_1596.lean` (`12,109` theorems across `208` modules, `0 sorry`, `0` custom axioms, `0` faithfulness violations, Aeneas `11/11`, Critical Domain `100.0%`)
- **Runtime**: `crates/leansonic-core/src/blocks/spec/mtp.rs` (`ParallelRow01Mode1596::{Serial, AlwaysParallel, AdaptiveGated}`), `crates/leansonic-core/src/qwen38_mtp.rs` (default: Arm C `AdaptiveGated`)
- **Memory**: **`+0 B` resident VRAM**, **`0` extra CUDA Graphs**, **`+0 KiB` steady-state RSS delta** across repeated runs (single reusable `248,320 * 4 = 970 KiB` row-1 host buffer).

## 1. Ceilings-First Hardware Measurement (`T=1, k=0, p=1`, 248K Full Vocab)

On real `Qwen3.8-Flash-Next Z24` (`conv_512`, `128` generated tokens):
- Real 248K verify row: `D2H = 0.080 ms`, `dist_build = 6.206 ms` (`77×` larger than D2H).
- Natural cycle trace: `wall = 2,191.9 ms`, `73` cycles, accept histogram `[27, 39, 5, 2]` → row-0 accept rate `46/73 (63.0%)`.
- **Overlap ceiling**: `ideal_overlap_ceil = 13.02%`, `net_ceil = 12.92%` (clears `>= 5.0%` stop rule).

## 2. Real Blackwell `N=6` ABBA Results (`T=1, k=0, p=1`, `128` Generated Tokens)

### A. Fixed-Width `k=2` Production `SpecVerifyRunner` (`18/18` Seeds `0-ULP` Bit-Exact `A == B == C`)

| Prompt | Arm A (Serial) | Arm B (`AlwaysParallel`) | Paired Δ (B vs A) | Wins | Arm C (`AdaptiveGated`, Default) | Paired Δ (C vs A) | Wins |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: | :---: |
| `conv_512` | `2,247.9 ms` | `2,025.6 ms` | **`-10.13%`** | `6/6` | `2,046.3 ms` | **`-9.04%`** | `6/6` |
| `code_512` (short early-EOS) | `164.8 ms` | `151.5 ms` | **`-8.63%`** | `6/6` | `164.2 ms` | `-0.01%` | `3/6` |
| `json_512` | `2,302.2 ms` | `2,085.2 ms` | **`-9.43%`** | `6/6` | `2,113.0 ms` | **`-8.22%`** | `6/6` |

### B. Natural-Width `spec_decode_tokens_sampled` (`N=6` ABBA across 6 Prompts, `512` & `4096` Context)

| Prompt | Arm A (Serial) | Arm A p95 ITL | Arm B (`AlwaysParallel`) | Δ (B vs A) | B p95 / Wins | Arm C (`AdaptiveGated`, Default) | Δ (C vs A) | C p95 / Wins |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | :---: |
| `conv_512` | `2,043.1 ms` | `38.6 ms` | `1,694.6 ms` | **`-17.06%`** | `31.1 ms` / `6/6` | `1,780.2 ms` | **`-12.87%`** | `30.9 ms` / `5/6` |
| `code_512` | `2,017.5 ms` | `32.6 ms` | `1,809.8 ms` | **`-10.30%`** | `28.0 ms` / `5/6` | `1,868.3 ms` | **`-7.40%`** | `28.4 ms` / `5/6` |
| `json_512` | `2,085.6 ms` | `28.8 ms` | `1,768.4 ms` | **`-15.21%`** | `24.5 ms` / `6/6` | `1,883.2 ms` | **`-9.70%`** | `28.5 ms` / `6/6` |
| `conv_4096` | `1,981.0 ms` | `28.9 ms` | `1,680.6 ms` | **`-15.16%`** | `24.4 ms` / `5/6` | `1,782.8 ms` | **`-10.00%`** | `28.6 ms` / `5/6` |
| `code_4096` | `2,011.0 ms` | `29.1 ms` | `1,675.0 ms` | **`-16.71%`** | `24.5 ms` / `6/6` | `1,810.6 ms` | **`-9.96%`** | `28.4 ms` / `6/6` |
| `json_4096` | `2,033.2 ms` | `29.0 ms` | `1,796.4 ms` | **`-11.64%`** | `24.9 ms` / `6/6` | `1,816.9 ms` | **`-10.64%`** | `26.6 ms` / `6/6` |

- **Natural-width seed-replay note (as requested in `#1596`)**: `spec_decode_tokens_sampled` feeds wall-clock `cycle_ms` into `SuffixPolicy::observe`, so even back-to-back **Serial vs Serial (`A vs A`)** runs on `conv_512` match `4/6` seeds verbatim. With deterministic draft widths (fixed `k=2` on GPU: `18/18` seeds; CPU `SpecVerifyRunner` suite across `k ∈ {1,2,3} × 24` seeds: `72/72`), Arm A, Arm B, and Arm C produce **100% `0-ULP` bit-exact** tokens, acceptance counts, bonus draws, and final `row_logits` bits.

### C. Controls & Adversarial Low-Acceptance (`All-Reject 32w`) Non-Regression (`N=6` ABBA)

| Control | Arm A | Arm B (`AlwaysParallel`) | Arm C (`AdaptiveGated`, Default) | Gate (`<= +2%`) |
| :--- | ---: | ---: | ---: | :---: |
| `ctrl_k32_p1` (`T=0.8, k=32, p=1`) | `879.56 ms` (`p95 19.23`) | — | `889.17 ms` (`paired +0.09%`, `p95 19.57`) | **PASS** |
| `ctrl_k0_p95` (`T=0.8, k=0, p=0.95`) | `840.18 ms` (`p95 20.45`) | — | `840.98 ms` (`paired -0.04%`, `p95 19.03`) | **PASS** |
| `ctrl_max1` (`max_new=1`) | `0.01 ms` | — | `0.01 ms` (`paired +1.58%`, `6/6` exact) | **PASS** |
| `all_reject_32w` (`0/32` row-0 accept) | `596.5 ms` | **`+6.02%` (`32/32` wasted)** | **`+0.10%` (`0/32` launches, `0` wasted)** | **Arm C PASS / Arm B FAIL** |

## 3. Keep Decision

- **Kept Arm C (`AdaptiveGated`) as default** for `spec_decode_tokens_sampled`:
  - Clears `>= 5%` median reduction and `>= 5/6` wins on **all 6/6** natural workloads (`-7.40%` to `-12.87%`, `33/36` wins), and `-8.22%` to `-9.04%` (`12/12`) on full-length fixed `k=2`.
  - Avoids Arm B's `+6.02%` regression under adversarial `0%` row-0 acceptance (`+0.10%`, `0` wasted row-1 D2H/builds).
  - Keeps all controls within `-0.04%..+1.58%` (`<= 2%`) and `+0 B` VRAM / `+0 KiB` RSS delta.

## 4. Reproduction

```bash
cargo test -p leansonic-core --test qwen38_mtp_parallel_row01_1596
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 LEANSONIC_Q38_MODEL=./weights/qwen38-z24 \
  cargo test --release -p leansonic-core --test gpu_1596_qwen38_mtp_parallel_row01 -- --ignored --nocapture
```
