# Issue `#1046` — Cost-Aware `IdleCached` Checkpoint Selection vs Short Live Strict-Prefix (`2026-12-17`)

## 1. Objective & Design

When `Q4SlotCacheManager::acquire_and_prepare_respelled` finds an `IdleCached` live strict-prefix match `A` (reusing `live_s` tokens, e.g., `2,048` or `4,096`), the legacy fast path immediately returned slot `A` without checking whether another `IdleCached` slot `B` held a verified `ExactFp32` interior checkpoint at `ckpt_pos` much deeper than `live_s` (e.g., `20,480` or `16,384` tokens), forcing `Q` to re-prefill `12K–18K` redundant tokens.

Issue `#1046` introduces a formally verified, side-effect-free selector backed by Lean 4 `LowRustIR` (`spec/LeanSonic/Proofs/HadamardKvStickySlot/IdleCkptCostSelect1046.lean` → `should_prefer_longer_idle_ckpt_1046_ir`):

1. **Zero-Mutation Peek**: When an exact-ID `IdleCached` live strict-prefix match (`live_s > 0`) exists and `prompt.len() > live_s + Δ` (`LEANSONIC_IDLE_CKPT_PREFER_DELTA`, default `4096`, `0` disables), `StickySlotTable::peek_best_idle_checkpoint_candidate_filtered` checks all `IdleCached` slots for a verified `ExactFp32` checkpoint (`ckpt_pos <= lcp < prompt.len()`, `ckpt_pos <= gpu.slot_pos(slot_id)`, passing `#1032` `can_reuse_qwen4_prefix_zero_ulp_1032_ir`).
2. **Formal Cost Threshold (`LowRustIR`)**: `should_prefer_longer_idle_ckpt_1046_ir` authorizes switching to slot `B` iff `Δ > 0`, `live_s < prompt_len`, `ckpt_pos < prompt_len`, `ckpt_pos <= slot_pos`, `ckpt_pos <= lcp`, `is_exact_fp32`, `zero_ulp_ok`, and `ckpt_pos >= live_s + Δ`.
3. **Single-Slot Targeted Acquire & Isolation**: `acquire_specific_idle_checkpoint_slot` acquires ONLY slot `B` and restores its `ExactFp32` GDN checkpoint; unselected slot `A` remains completely untouched in `IdleCached` (`100% 0-ULP` preserved for subsequent follow-ups).
4. **Zero Extra GPU Memory & Zero Extra Checkpoints**: `0 B` new GPU buffers, `0` new host checkpoints, and `0%` hot-path overhead when no short live match competes with a deeper `ExactFp32` checkpoint.

## 2. Real Blackwell Hardware Verification (`RTX PRO 5000 72 GB`, `N=6` Interleaved ABBA)

- **GPU**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`), `CUDA_DEVICE_ORDER=PCI_BUS_ID`
- **Model**: `Qwen4-35B-A3B` Official NVFP4 (`PresetB-Q6Q8`, `kv=nvfp4`, `max_ctx=32768`, `max_b=18432`, `40/40 VRAM`, `zero_norm=true`, `gen=128`, greedy)
- **Arms**:
  - **Arm A (`Δ=0`, baseline)**: Legacy live-strict-first (always picks Slot 0 `A`).
  - **Arm B (`Δ=4096`, adopted default)**: Prefers deeper `ExactFp32` checkpoint when `ckpt_pos >= live_s + 4096`.
  - **Arm C (`Δ=8192`)**: Higher switching threshold sensitivity arm.
- **Metrics**:
  - **Turn 1 TTFT (`Q`)**: Median TTFT across `N=6` interleaved 3-arm cycles (`[A,B,C]`, `[B,C,A]`, `[C,A,B]`), plus `0-ULP` SHA-256 logits + `128`-token greedy match vs cold solo.
  - **2-Turn Alternating Roundtrip (`rt2 = TTFT(Q) + TTFT(B_turn2)`)**: Measures Turn 1 `Q` followed immediately by returning to conversation `B` (`tok_b + 64`), verifying Slot `B`'s interior checkpoint survives Turn 1 `release_completed` and accelerates Turn 2.
  - **Unselected Slot A Isolation**: Whenever Arm B/C switches to Slot 1 (`B`), Slot 0 (`A`) is subsequently run with `tok_a + 64` and verified `100% 0-ULP` logits + `128`-token greedy parity against cold solo.

| Workload | Arm A (`Δ=0`) TTFT / `rt2` | Arm B (`Δ=4096`, Default) TTFT / `rt2` | Arm B Gain (Wins) | Arm C (`Δ=8192`) TTFT / `rt2` | Chosen Slot / Reuse (A → B) | `0-ULP` Parity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`primary_20571_s2k_d20k`** (`20,571` tok, `A=2K`, `B_ckpt=20K`) | `712.26 ms` / `734.28 ms` | **`27.53 ms`** / **`58.90 ms`** | **`-96.1%` (`25.87×`, `6/6`)** · `rt2` **`-92.0%`** | **`27.52 ms`** / **`58.81 ms`** (`-96.1%`, `6/6`) | `s=0 r=2,048` → **`s=1 r=20,480`** | **PASS (`100%`)** |
| **`tool_branch_16512_s4k_d16k`** (`16,512` tok, `A=4K`, `B_ckpt=16K`) | `482.39 ms` / `504.60 ms` | **`28.40 ms`** / **`59.71 ms`** | **`-94.1%` (`16.99×`, `6/6`)** · `rt2` **`-88.2%`** | **`28.42 ms`** / **`59.77 ms`** (`-94.1%`, `6/6`) | `s=0 r=4,096` → **`s=1 r=16,384`** | **PASS (`100%`)** |
| `short_diff_s16k_d18k` (Control: `d - s = 2K < Δ`) | `95.47 ms` / `95.47 ms` | `95.50 ms` / `95.50 ms` | `+0.0%` (Control) | `95.40 ms` / `95.40 ms` (`-0.1%`) | `s=0 r=16,384` → `s=0 r=16,384` | **PASS (`100%`)** |
| `mismatch_1id_d20k` (Control: 1-ID mismatch before `ckpt`) | `739.07 ms` / `739.07 ms` | `739.07 ms` / `739.07 ms` | `+0.0%` (Control) | `739.24 ms` / `739.24 ms` (`+0.0%`) | `s=0 r=2,048` → `s=0 r=2,048` | **PASS (`100%`)** |
| `int8_ckpt_d20k` (Control: `RestingInt8` ckpt rejected) | `741.68 ms` / `741.68 ms` | `741.97 ms` / `741.97 ms` | `+0.0%` (Control) | `741.88 ms` / `741.88 ms` (`+0.0%`) | `s=0 r=2,048` → `s=0 r=2,048` | **PASS (`100%`)** |
| `single_match_s2k` (Control: only Slot A cached) | `735.69 ms` / `735.69 ms` | `735.81 ms` / `735.81 ms` | `+0.0%` (Control) | `735.96 ms` / `735.96 ms` (`+0.0%`) | `s=0 r=2,048` → `s=0 r=2,048` | **PASS (`100%`)** |

## 3. Acceptance Gate Summary

- **Primary TTFT**: **`-96.1%`** (`25.87×`, `6/6`) and **`-94.1%`** (`16.99×`, `6/6`) — far exceeds the `>= 20%` (`>= 5/6`) bar.
- **2-Turn Alternating Roundtrip**: **`-92.0%`** (`734.28 → 58.90 ms`) and **`-88.2%`** (`504.60 → 59.71 ms`) — massive win rather than regression (`<= 3%` bar easily satisfied).
- **All 4 Controls**: **`+0.0%` to `-0.1%`** (`<= 1%` bar satisfied).
- **Default Adoption (`Δ = 4096`)**: Arm B (`4096`) and Arm C (`8192`) perform identically on `12K–18K` branch gaps while `Δ = 4096` also covers `4K..8K` branch savings with zero control overhead, so `4096` is adopted as the default (`LEANSONIC_IDLE_CKPT_PREFER_DELTA=0` restores legacy behavior).
- **Formal & Sanitizer Verification**:
  - Lean 4: `5,904` audited theorems across `81` modules (`0 sorry`, `0` custom axioms, `0` modularity warnings).
  - CPU Red→Green Matrix: `red_green_1046_idle_ckpt_cost_select_192_matrix_and_isolation` (`192` conditions + unselected slot isolation) PASS.
  - `compute-sanitizer --tool memcheck --padding 65536`: **`0 errors`**.
  - `compute-sanitizer --tool synccheck`: **`0 errors`**.

## 4. Reproduction Command

```bash
LEANSONIC_KV=nvfp4 Q4_1046_ROUNDS=6 Q4_1046_GEN=128 \
  Q4_TEST_WEIGHTS_DIR=./weights/Qwen4-35B-A3B-NVFP4 \
  cargo test --release -p leansonic-cli --bin leansonic \
  bench_idle_ckpt_cost_select_1046_abba -- --ignored --nocapture
```
