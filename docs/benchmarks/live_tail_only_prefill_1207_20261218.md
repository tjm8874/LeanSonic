# Issue `#1207` — Qwen4 `t = 1..2` Tail-Only Prefill & `#1032`/`#1058` Early-Allow Fixes

- **Date**: `2026-12-18`
- **Base Commit**: `5e39e67` (`main`)
- **Hardware**: `NVIDIA RTX PRO 4500 32GB Blackwell` (`sm_120a`, `M = 2048/4096/8192`) & `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`, `M = 18432`)
- **Model & Config**: `Qwen4-35B-A3B` (`Official NVFP4`, `PresetB-Q6Q8`, `GDN ExactFp32`, `DFlash2` resident, no spec verify, `max_ctx = 10752`, `Q6 = 0` with `KV = fp16` & `Q6 = 1` with `KV = int8`, greedy `1` + step-by-step check)
- **Lean 4 Proofs**:
  - `spec/LeanSonic/Proofs/HadamardKvStickySlot/DiskEvictAndPrefixReuse.lean` (`canReuseQwen4PrefixZeroUlp1032`: requires `3 ≤ suffix` inside the `reuseLen % maxB = 0` arm)
  - `spec/LeanSonic/Proofs/HadamardKvStickySlot/SingleFlightAligned1058.lean` (`leaderLen - 3` / `followerLen - 3`, `515`, `3 ≤ len - k` in `irCanReuseSingleExact1058Expr`)
  - `spec/LeanSonic/Proofs/HadamardKvStickySlot/LiveSplitPrefixReuse1193.lean` (`canReuseQwen4LiveTailOnly1207`, `can_reuse_qwen4_live_tail_only_sound_1207`, `live_tail_only_1207_matches_gpu_matrix`, `ir_live_tail_only_1207_exact`)

## Summary Verdict: **FIX ON BY DEFAULT + OPT-IN `LEANSONIC_LIVE_TAIL_ONLY_PREFILL=1` (Default OFF)**

1. **Always-on safety fix**: Closes the `#1032` early-allow bug (`K % max_b == 0` with `t ∈ {1, 2}` previously returned `true`) AND a bonus identical bug in `#1058` single-flight (`saturating_sub(1)` -> `saturating_sub(3)` in `sticky_slot.rs` and `SingleFlightAligned1058.lean`). Across all `48/48` tested `(GPU, Q6, M, K, t)` combinations, `A` (`forward_token`) returned **`0-ULP FAIL (s0=false, se=false)`**.
2. **Opt-in tail-only prefill (`LEANSONIC_LIVE_TAIL_ONLY_PREFILL=1`, default OFF)**: Dispatches `t ∈ {1, 2}` live `IdleCached` suffixes directly through `prefill_slot_chunk_tail_only` (bypassing `forward_token`). Across all `48/48` tested `(GPU, Q6, M, K, t)` combinations, `B` (`tail_pf`) returned **`0-ULP PASS (s0=true, tok=true, se=true, has_dec=false)`**. All `24/24` ABBA suites (`12` interleaved pairs each) won **`12/12`**, reducing TTFT by **`-92.97%` to `-96.69%`**.

## Parity Matrix (`A = forward_token` vs `B = tail_pf`, `K ∈ {2048, 4096, 6144, 8192}`, `t ∈ {1, 2}`)

- **`RTX PRO 4500`, `Q6=0`, `KV=fp16`, `M ∈ {2048, 4096, 8192}`** (`24` cases): `A = 0/24 PASS`, `B = 24/24 PASS (s0=true, tok=true, se=true, has_dec=false)`
- **`RTX PRO 4500`, `Q6=1`, `KV=int8`, `M = 8192`** (`8` cases): `A = 0/8 PASS`, `B = 8/8 PASS`
- **`RTX PRO 5000`, `Q6=0`, `KV=fp16`, `M = 18432`** (`8` cases): `A = 0/8 PASS`, `B = 8/8 PASS`
- **`RTX PRO 5000`, `Q6=1`, `KV=int8`, `M = 18432`** (`8` cases): `A = 0/8 PASS`, `B = 8/8 PASS`

## ABBA TTFT Benchmarks (`12` interleaved pairs, cold vs `prefill_slot_chunk_tail_only`)

| GPU | `Q6` / `KV` | `M` | `K` | `t` | Cold Median (`ms`) | Tail-Only Median (`ms`) | Delta | Wins |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `RTX PRO 4500` | `0` / `fp16` | `2048` | `6144` | `1` | `334.41` | **`15.13`** | **`-95.48%`** | **`12/12`** |
| `RTX PRO 4500` | `0` / `fp16` | `2048` | `6144` | `2` | `339.31` | **`17.63`** | **`-94.80%`** | **`12/12`** |
| `RTX PRO 4500` | `0` / `fp16` | `2048` | `8192` | `1` | `450.56` | **`15.18`** | **`-96.63%`** | **`12/12`** |
| `RTX PRO 4500` | `0` / `fp16` | `2048` | `8192` | `2` | `456.61` | **`18.55`** | **`-95.94%`** | **`12/12`** |
| `RTX PRO 4500` | `0` / `fp16` | `4096` | `6144` | `1` | `344.16` | **`15.22`** | **`-95.58%`** | **`12/12`** |
| `RTX PRO 4500` | `0` / `fp16` | `4096` | `6144` | `2` | `347.27` | **`17.73`** | **`-94.89%`** | **`12/12`** |
| `RTX PRO 4500` | `0` / `fp16` | `4096` | `8192` | `1` | `458.16` | **`15.26`** | **`-96.67%`** | **`12/12`** |
| `RTX PRO 4500` | `0` / `fp16` | `4096` | `8192` | `2` | `462.28` | **`18.62`** | **`-95.97%`** | **`12/12`** |
| `RTX PRO 4500` | `0` / `fp16` | `8192` | `6144` | `1` | `347.80` | **`15.26`** | **`-95.61%`** | **`12/12`** |
| `RTX PRO 4500` | `0` / `fp16` | `8192` | `6144` | `2` | `350.10` | **`17.75`** | **`-94.93%`** | **`12/12`** |
| `RTX PRO 4500` | `0` / `fp16` | `8192` | `8192` | `1` | `461.15` | **`15.26`** | **`-96.69%`** | **`12/12`** |
| `RTX PRO 4500` | `0` / `fp16` | `8192` | `8192` | `2` | `464.56` | **`18.62`** | **`-95.99%`** | **`12/12`** |
| `RTX PRO 4500` | `1` / `int8` | `8192` | `6144` | `1` | `327.40` | **`14.59`** | **`-95.54%`** | **`12/12`** |
| `RTX PRO 4500` | `1` / `int8` | `8192` | `6144` | `2` | `331.09` | **`16.96`** | **`-94.88%`** | **`12/12`** |
| `RTX PRO 4500` | `1` / `int8` | `8192` | `8192` | `1` | `434.68` | **`14.64`** | **`-96.63%`** | **`12/12`** |
| `RTX PRO 4500` | `1` / `int8` | `8192` | `8192` | `2` | `438.78` | **`17.58`** | **`-95.99%`** | **`12/12`** |
| `RTX PRO 5000` | `0` / `fp16` | `18432` | `6144` | `1` | `251.49` | **`15.49`** | **`-93.84%`** | **`12/12`** |
| `RTX PRO 5000` | `0` / `fp16` | `18432` | `6144` | `2` | `255.52` | **`17.96`** | **`-92.97%`** | **`12/12`** |
| `RTX PRO 5000` | `0` / `fp16` | `18432` | `8192` | `1` | `339.74` | **`15.52`** | **`-95.43%`** | **`12/12`** |
| `RTX PRO 5000` | `0` / `fp16` | `18432` | `8192` | `2` | `346.77` | **`18.93`** | **`-94.54%`** | **`12/12`** |
| `RTX PRO 5000` | `1` / `int8` | `18432` | `6144` | `1` | `247.12` | **`14.75`** | **`-94.03%`** | **`12/12`** |
| `RTX PRO 5000` | `1` / `int8` | `18432` | `6144` | `2` | `251.41` | **`17.02`** | **`-93.23%`** | **`12/12`** |
| `RTX PRO 5000` | `1` / `int8` | `18432` | `8192` | `1` | `332.36` | **`14.76`** | **`-95.56%`** | **`12/12`** |
| `RTX PRO 5000` | `1` / `int8` | `18432` | `8192` | `2` | `336.14` | **`17.75`** | **`-94.72%`** | **`12/12`** |

## Guardrails

- `LEANSONIC_LIVE_TAIL_ONLY_PREFILL=1` is **opt-in (default OFF)** and strictly requires `can_reuse_qwen4_live_tail_only_1207_ir`, matching pure-prefill creation provenance `max_b > 2048` (`max_b % 2048 == 0`), exact token IDs (no BPE respell), `!slot_has_decode_tokens`, `!gpu.loop_active()`, `!gpu.bounded_kv_active()`, no MTP/ragged folding, and a single final `1..=2`-token slice.
- `can_reuse_qwen4_prefix_zero_ulp_1032_ir` and `SingleFlightAligned1058` reject `t ∈ {1, 2}` unconditionally even when `K % max_b == 0`.
