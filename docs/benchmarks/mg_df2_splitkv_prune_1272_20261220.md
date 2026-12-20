# Muse-Glimmer-1.5 Batched DFlash-2 Split-KV Trailing Empty-Split Pruning (`#1272`, 2026-12-20)

## 1. Summary & Blackwell Microarchitectural Finding

- **Target**: `MuseGlimmerGpuEngine::decode_batch_slots_df2` (`C in 2..=16`, `verify_k in {4, 8, 16}`, `BasinKV OFF`, host `spos` known, dynamic launch dims). Solo verify Graph, non-spec batched decode, prefill, and `BasinKV` are untouched.
- **Formal Lean 4 Invariance (`spec/LeanSonic/Proofs/MuseGlimmerSsotV370.lean`, `0 sorry`, `0` custom axioms)**:
  - For every `(slot, offset)` CTA block with `T = ceil(N / 64)` tiles under base split upper bound `S` (`P = ceil(T / S)`, `U = ceil(T / P)`), `mg_splitkv_prune_preserves_tiles_per_1272` proves that **every** common split count `S'` satisfying `U <= S' <= S` preserves `ceil(T / S') = P` identically and guarantees every pruned split `s >= S'` is empty (`s * P >= T`).
  - `mg_splitkv_align4_preserves_tiles_per_1272` extends the same `0-ULP` invariance to the 4-aligned split count `S'' = min(S, ceil4(max U))`.
- **Nsight Systems + `cuobjdump` SASS Discovery**:
  - `nvcc` compiles `mg_gqa16_splitkv_merge`'s two reduction loops with 8× / 4× unrolling plus a serial remainder loop for `num_splits % 4`.
  - Unaligned pruning (`D = max U`) hit the serial remainder loop at `grid.z = 3` (`7.52 us` vs `5.31 us` at `grid.z = 4`) and `grid.z = 11` (`6.37 us` vs `5.57 us` at `grid.z = 16`, causing `+0.10%` regression on `C=2 L=4096`).
  - Rounding up within the proved invariant interval (`D4`: `S'' = min(S, ceil4(max U))`, zero kernel edits) eliminates the serial remainder penalty and wins on **both** short prompts (`C=4 L=155`: `-0.75%` vs `A`, `-0.20%` vs `B`) and long prompts (`C=2 L=4096`: `-0.17%` vs `A`, `-0.16%` vs `B`, `part+merge` `-0.58 us` SWA / `-0.86 us` Global).

## 2. `nsys` Kernel Breakdown (`RTX PRO 5000 72 GB`, `chunk_cap=1024`)

| Workload / Layer | Policy | `grid.z` | `part` med | `merge` med | **`part + merge` med** | vs `A`/`B` |
|---|---|---:|---:|---:|---:|---:|
| `C=4, L=155` | `A` (`FullBase`) | `14` | `9.54 us` | `8.99 us` | `18.53 us` | baseline |
| `C=4, L=155` | `D` (`PrunedExact`) | `3` | `9.41 us` | `7.52 us` | `16.93 us` | `-1.60 us` (`-8.6%`) |
| **`C=4, L=155`** | **`D4` (`PrunedAlign4`)** | **`4`** | `9.47 us` | **`5.31 us`** | **`14.78 us`** | **`-3.75 us` (`-20.2%`)** |
| `C=2, L=4096` SWA | `A`/`B` (`SimpleCap`) | `16` | `16.67 us` | `5.57 us` | `22.24 us` | baseline |
| `C=2, L=4096` SWA | `D` (`PrunedExact`) | `11` | `16.55 us` | `6.37 us` | `22.94 us` | `+0.70 us` (regressed) |
| **`C=2, L=4096` SWA** | **`D4` (`PrunedAlign4`)** | **`12`** | `16.42 us` | **`5.25 us`** | **`21.66 us`** | **`-0.58 us` (`-2.6%`)** |
| `C=2, L=4096` Global | `A`/`B` (`SimpleCap`) | `28` | `29.38 us` | `8.77 us` | `38.14 us` | baseline |
| `C=2, L=4096` Global | `D` (`PrunedExact`) | `22` | `29.18 us` | `8.80 us` | `37.98 us` | `-0.16 us` |
| **`C=2, L=4096` Global** | **`D4` (`PrunedAlign4`)** | **`24`** | `29.38 us` | **`7.90 us`** | **`37.28 us`** | **`-0.86 us` (`-2.3%`)** |

Host planning latency: **`33.1 ns/cycle`** (`PRO 5000`) / **`32.9 ns/cycle`** (`PRO 4500`).

## 3. Dual-GPU Interleaved 6-Round (12-Pair) ABBA Results (`D4` Default)

Conditions: `Muse-Glimmer-1.5-30B-NVFP4` + 5L `DFlash-2`, greedy, prefix cache OFF, `BasinKV` OFF, `chunk_cap=1024`, solo GPU per run.

### `NVIDIA RTX PRO 5000 72 GB Blackwell` (`110` SMs)

| Workload | Arm | Splits `(full, swa)` | `ms/cyc` med | Delta | Wins | `tps` Delta | `p95` Delta |
|---|---|---|---:|---:|---:|---:|---:|
| **`C=4, L=155` (`gen=256` cap, primary)** | **`A -> D4`** | `(14,14)->(4,4)` | `21.176 -> 21.016` | **`-0.75%`** | **`12/12`** | **`+0.76%`** | **`-0.69%`** |
| **`C=4, L=155` (`gen=256` cap)** | **`B -> D4`** | `(3,3)->(4,4)` | `21.132 -> 21.090` | **`-0.20%`** | **`12/12`** | **`+0.20%`** | **`-0.32%`** |
| `C=4, L=155` (all-slots `>=256`) | `A -> D4` | `(14,14)->(4,4)` | `22.013 -> 21.929` | `-0.38%` | `12/12` | `+0.39%` | `-0.29%` |
| **`C=2, L=4096`** | **`A -> D4`** | `(28,16)->(24,12)` | `21.954 -> 21.916` | **`-0.17%`** | **`12/12`** | **`+0.17%`** | **`-0.16%`** |
| **`C=2, L=4096`** | **`B -> D4`** | `(28,16)->(24,12)` | `21.971 -> 21.937` | **`-0.16%`** | **`12/12`** | **`+0.16%`** | **`-0.16%`** |
| `C=2, mixed [1000, 4096]` | `A -> D4` | `(28,16)->(24,16)` | `21.838 -> 21.822` | `-0.07%` | `12/12` | `+0.07%` | `-0.04%` |
| `C=4, L=1024` | `A -> D4` | `(14,14)->(12,12)` | `22.936 -> 22.874` | `-0.27%` | `12/12` | `+0.27%` | `-0.28%` |
| `C=4, L=1024` | `B -> D4` | `(14,14)->(12,12)` | `22.926 -> 22.866` | `-0.26%` | `12/12` | `+0.26%` | `-0.25%` |
| `C=4, L=4096` | `A -> D4` | `(14,14)->(14,12)` | `23.607 -> 23.566` | `-0.17%` | `12/12` | `+0.17%` | `-0.14%` |
| `C=8, L=155` | `A -> D4` | `(14,14)->(4,4)` | `22.875 -> 22.774` | `-0.44%` | `12/12` | `+0.44%` | `+0.04%` |
| `C=16, L=153` | `A -> D4` | `(7,7)->(4,4)` | `24.895 -> 24.882` | `-0.05%` | `11/12` | `+0.05%` | `+0.00%` |

### `NVIDIA RTX PRO 4500 32 GB Blackwell` (`82` SMs)

| Workload | Arm | Splits `(full, swa)` | `ms/cyc` med | Delta | Wins | `tps` Delta | `p95` Delta |
|---|---|---|---:|---:|---:|---:|---:|
| **`C=4, L=155` (`gen=256` cap)** | **`A -> D4`** | `(11,11)->(4,4)` | `28.368 -> 28.204` | **`-0.58%`** | **`12/12`** | **`+0.58%`** | **`-0.53%`** |
| **`C=4, L=155` (`gen=256` cap)** | **`B -> D4`** | `(3,3)->(4,4)` | `28.359 -> 28.287` | **`-0.25%`** | **`12/12`** | **`+0.25%`** | **`-0.49%`** |
| `C=2, L=4096` | `A -> D4` | `(21,16)->(20,12)` | `28.979 -> 28.975` | `-0.01%` | `12/12` | `+0.01%` | `-0.02%` |
| `C=2, L=4096` | `B -> D4` | `(21,16)->(20,12)` | `29.002 -> 28.999` | `-0.01%` | `10/12` | `+0.01%` | `-0.00%` |
| `C=8, L=155` | `A -> D4` | `(11,11)->(4,4)` | `30.290 -> 30.197` | `-0.31%` | `12/12` | `+0.31%` | `-0.00%` |
| `C=16, L=153` | `A -> D4` | `(6,6)->(4,4)` | `32.199 -> 32.167` | `-0.10%` | `12/12` | `+0.10%` | `+0.00%` |

## 4. Correctness, Sanitizers & VRAM

- **Bit-exact `0-ULP` + NaN-poisoned `splitkv_o` parity**: `10/10` PASS on both `RTX PRO 5000` and `RTX PRO 4500` across `64±1`, `2048±1`, mixed `[1000, 4096]`, non-contiguous slots, `C=2..16`, and dynamic leave/rejoin (`4 -> 2 -> 3`).
- **`compute-sanitizer`**: `memcheck` `0 errors`, `synccheck` `0 errors`, `racecheck` `0 hazards`.
- **VRAM**: `+0 B` extra resident or scratch GPU allocations (`weights=16.14 GiB`, `kv=5.18 GiB` @ 16 slots `max_ctx=16896`).
