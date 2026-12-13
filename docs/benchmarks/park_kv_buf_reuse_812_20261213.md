# Issue #812 — Host KV `kv_bytes` Buffer Reuse for Alternating Long-Context Conversations

- **Date**: 2026-12-13
- **Hardware**: NVIDIA RTX PRO 5000 72GB Blackwell (`sm_120a`, 110 SMs, Driver 595.99.02)
- **Model**: `Qwen4-35B-A3B` (`NVFP4`, `PresetB-Q6Q8`, `40/40 VRAM`) ± `DFlash 2` 5-layer block-diffusion drafter
- **Decision**: **KEEP** (passes all 5 Machine Gates: `3,029` Lean 4 theorems `0 sorry` / `0` custom axioms, `100% 0-ULP` full-vocab logits SHA-256 parity, `compute-sanitizer --tool memcheck --padding 65536` `0 errors`, `5/5` interleaved ABBA wins across every reuse workload, `0 B` extra VRAM, `0` extra pool evictions)

## Mechanism

During alternating single-slot long-context turns (`A <-> B` under `Pop-Before-Park`), each eviction previously allocated a fresh pageable `Vec<u8>` (`vec![0u8; need]`, `~1.32–1.38 GiB` at `64K` FP16 KV), incurring `~340K` Linux `mmap` / 4 KiB zero-fill minor page faults (`~175 ms`) and `munmap` TLB shootdown immediately after `restore_slot_snapshot` dropped the incoming buffer.

Issue `#812` adds a single-slot bounded recycle cache (`PromptParkPool::spare_kv_buf: Option<Vec<u8>>`) with strict budget conservation:
- **Spare cap limit**: `spare_kv_cap_limit = min(2 GiB, budget / 2, budget - used_bytes)` (proved in `HadamardKvStickySlot.lean::host_park_spare_kv_buf_budget_and_non_eviction_812`).
- **Release-before-evict**: `PromptParkPool::park()` drops `spare_kv_buf` before evicting any resident entry so retaining a spare buffer can never trigger an extra LRU eviction.
- **Growth/shrink reuse**: `prepare_reusable_kv_buf()` reuses the warm pages for exact/slight-slack sizes (`cap <= need + max(need/8, 16 MiB)`) and slight turn-to-turn growth (`need - cap <= max(cap/4, 16 MiB)`) via `try_reserve_exact` (`mremap` in place on Linux) while falling back cleanly on large mismatches.
- **Safe handoff**: `Q4SlotCacheManager::acquire_and_prepare_respelled` takes `spare_kv_buf` for Step 2 (`park_slot_snapshot_with_buf`) and recycles `entry.snapshot.kv_bytes` only after synchronous Step 3 `restore_slot_snapshot` succeeds.

## 1. Alternating `Q4SlotCacheManager` `N = 5` Interleaved ABBA (`RTX PRO 5000 72GB`)

Two disjoint conversations (`A`, `B`) alternating on `1` GPU slot (`SEQS=1`), growing by `+128` tokens per turn (`pairs = 10` → `20` turns/round × `5` ABBA rounds = `100` alternating turns/arm, `100%` full-vocab logits SHA-256 `0-ULP` parity):

| Configuration | Pool | `acq` A → B (ms) | `acq` Δ (Wins) | E2E TTFT A → B (ms) | TTFT Δ (Wins) | Steady TTFT Δ | `ru_minflt` A → B | `minflt` Δ | Restores / Evict / Reuses | `0-ULP` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| **`64K` (`62,464`) FP16 + DF2 (Primary)** | `4 GiB` | `341.33 → 161.21` | **`-52.77%` (`5/5`)** | `367.26 → 187.13` | **`-49.05%` (`5/5`)** | **`-49.10%`** | `6,886,140 → 713,141` | **`-89.64%`** | `20 / 0 / 19` | `100%` |
| `64K` (`62,464`) FP16, DF2 OFF | `4 GiB` | `335.90 → 157.61` | **`-53.08%` (`5/5`)** | `361.18 → 182.82` | **`-49.38%` (`5/5`)** | **`-49.43%`** | `6,834,940 → 661,941` | **`-90.32%`** | `20 / 0 / 19` | `100%` |
| `64K` (`62,464`) INT8 + DF2 | `4 GiB` | `190.98 → 97.82` | **`-48.78%` (`5/5`)** | `215.79 → 122.65` | **`-43.16%` (`5/5`)** | **`-43.16%`** | `3,755,585 → 552,168` | **`-85.30%`** | `20 / 0 / 19` | `100%` |
| `64K` (`62,464`) NVFP4 + DF2 | `4 GiB` | `126.00 → 70.09` | **`-44.37%` (`5/5`)** | `157.69 → 101.64` | **`-35.55%` (`5/5`)** | **`-35.55%`** | `2,350,540 → 479,921` | **`-79.58%`** | `20 / 0 / 19` | `100%` |
| `4K` (`4,096`) FP16 + DF2 | `4 GiB` | `53.56 → 39.14` | **`-26.93%` (`5/5`)** | `78.77 → 64.26` | **`-18.42%` (`5/5`)** | **`-18.65%`** | `866,940 → 412,181` | **`-52.46%`** | `20 / 0 / 19` | `100%` |
| **Control: `64K` FP16 + DF2, Tight `2 GiB`** | `2 GiB` | `337.42 → 337.48` | `+0.02%` (`2/5`) | `363.57 → 363.46` | `-0.03%` (`2/5`) | `-0.02%` | `3,426,570 → 3,426,570` | `0.00%` | `10 / 0 / 0` | `100%` |
| **Control: `4K` FP16 + DF2, `0 GiB` Cold** | `0 GiB` | `0.18 → 0.16` | `-12.69%` (`5/5`) | `178.52 → 178.62` | `+0.06%` (`2/5`) | `+0.08%` | `0 → 0` | `0.00%` | `0 / 0 / 0` | `100%` |

- In the tight `2 GiB` control (`budget / 2 = 1.0 GiB < 1.32 GiB` KV), `recycle_kv_buf` safely rejects the oversized spare (`spare_max = 0`, `recycles = 0`, `evictions = 0`, `-0.03%` TTFT).
- On the `4 GiB` primary run, peak `used + spare = 2,767,360,280 B` (`2.58 GiB <= 4.00 GiB`) and peak `spare = 1,343,569,944 B` (`1.25 GiB <= 2.00 GiB`).

## 2. Isolated Capture `N = 5` ABBA (`bench_park_kv_reuse_812`)

Direct `park_slot_snapshot` vs `park_slot_snapshot_with_buf` (`50` captures/arm, `100%` byte-exact SHA-256):

| Workload | `kv_bytes` | Arm A → B Median (ms) | Delta (Wins) | `ru_minflt` A → B | `minflt` Δ |
|---|---:|---:|---:|---:|---:|
| **`64K` FP16 + DF2** | `1,384,120,344 B` | `265.30 → 90.82` | **`-65.77%` (`2.92×`, `5/5`)** | `356,847 → 18,926` | **`-94.70%`** |
| `64K` NVFP4 + DF2 | `419,430,424 B` | `99.24 → 42.70` | **`-56.98%` (`2.32×`, `5/5`)** | `121,327 → 18,926` | **`-84.40%`** |
| `4K` FP16 + DF2 | `86,507,544 B` | `37.43 → 24.88` | **`-33.53%` (`1.50×`, `5/5`)** | `40,047 → 18,926` | **`-52.74%`** |

## 3. Live HTTP `/v1/chat/completions` Control & Honest Observation

On multi-turn `/v1/chat/completions` (`SEQS=1`, `--prompt-park-gib 4`, `FP16` KV + `DFlash 2`), `encode_qwen4_chat_turns_structured` appends `<|im_start|>assistant\n<think>[</think>]` to every prompt while omitting `<think>`/`</think>` on historical assistant turns. Consequently, `PromptParkPool::take_longest_prefix_respelled_matching` records `0` park restores on standard ChatML multi-turn messages (cold-miss control: `-0.18%` / `0` regression, `0 B` VRAM delta, `100%` output SHA-256 exact). Any serving path that exercises `PromptParkPool` prefix hits (such as monotonic token-prefix `/v1/completions` or `Q4SlotCacheManager` alternating prefix restores) realizes the full `-49.05%` alternating TTFT and `-89.64%` minor page fault reductions measured in Section 1.

## 4. Safety & Verification

- **Lean 4 Formal Proof**: `spec/LeanSonic/Proofs/HadamardKvStickySlot.lean::host_park_spare_kv_buf_budget_and_non_eviction_812` (`3,029` total theorems across `42` modules, `0 sorry`, `0` custom axioms).
- **Compute Sanitizer**: `compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77` on `bench_park_kv_reuse_812` (`4K` FP16) → **`ERROR SUMMARY: 0 errors`**.
- **GPU Memory Delta**: **`0 B`** extra VRAM allocation (purely host-side pageable `Vec<u8>` reuse).
