# Muse-Glimmer-1.5 Live Dual-Ring Exact-Match Reuse (`#1548`) & 64-Row Post-Branch SWA Block Sharing (`#1549`) — Dual-Blackwell Verification Receipt (`2026-12-26`)

## Scope & Verdict

- **Issues**:
  - `#1548`: Skip `124.125 MiB` ExpPack decompression + H2D transfer on exact-match resends after short generations by verifying monotonic Target (`Ht <= N + Ct - 2048`) and DFlash-2 (`Hd <= N + 64`) ring high-water marks.
  - `#1549`: Partition aligned SWA checkpoints (`P >= 2,176`, `64 | P`, `64 <= d <= 256`, `64 | d`) into immutable 64-row `Arc<Vec<u8>>` host blocks (`34` target, `33` DF2) so post-branch children share `[P + d - w, P)` directly and transfer/compress only `[P, P + d)` (`3,866,624 B` for `d = 64`, `-97.03%`).
- **Hardware**: Dual-Blackwell `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`, GPU 1) & `NVIDIA RTX PRO 4500 32GB Blackwell` (`sm_120a`, GPU 0)
- **Model & Config**: `Muse-Glimmer-1.5-30B-NVFP4` (`52/52` resident layers) + 5-layer `DFlash-2` NVFP4 assistant (`block=16`), `BF16 KV`, `ctx=32,768`, `LEANSONIC_MG_MAX_CHUNK=1024` (`swa_ring_cap=3072`), greedy, `ExpPack` ON & OFF
- **Verdict**: **KEEP BOTH (`#1548` + `#1549`)** — `100% 0-ULP` parity, `compute-sanitizer --tool memcheck --padding 65536` **`0 errors`**, **`72/72` ABBA wins** across both GPUs and both ExpPack ON/OFF, `+0 B` resident VRAM, `-46.9%` host-RAM pool footprint.

## Gate 1 — Formal Verification (Lean 4)

- Module: `spec/LeanSonic/Proofs/MuseGlimmerSwaLiveExactAndBlockShare1548_1549.lean`
- Totals: **`11,643` theorems across `190` modules**, `0 sorry`, `0` custom axioms, `SPEC FAITHFULNESS PASS (0 violations)`, Aeneas `#1499` positive control `11/11` GREEN, `docs/benchmarks/receipt.v1.json` + READMEs synced.
- Proved theorems:
  - `mg_swa_ring_mod_disjoint_1548`: exact modular non-overlap `a % C ≠ b % C` for all `a ∈ [N - 2048, N)` and `b ∈ [N, H)` whenever `N <= H <= N + C - 2048`.
  - `mg_swa_rewind_high_water_monotonic_1548`: monotonic `max(h1, h2)` preservation across repeated rewinds.
  - `mg_swa_live_exact_fail_closed_1548`: fail-closed rejection on BasinKV, invalidated epoch, or target/DF2 high-water overflow.
  - `mg_swa_block_share_partition_exact_1549`: exact `(34 - k) + k = 34` target & `(33 - k) + k = 33` DF2 block coverage and zero mid-block wrap (`(absStart % 2112) + 64 <= 2112`).

## Gate 3 — Differential `0-ULP` Parity & Gate 5 — Compute Sanitizer

- **CPU Exhaustive Unit Tests** (`cargo test -p leansonic-core swa_checkpoints`):
  - `#1548`: `5,148`-case dual-write ring survival oracle (`caps ∈ {2112, 2560, 3072, 4096}`, `11` bases × `13 × 9` write pairs) — `100%` match with `mg_swa_live_exact_reuse_ok_1548_ir`.
  - `#1549`: `728+` 64-row block-share + DF2 physical `mod 2112` layout cases + `1,000`-iteration alternating 2-slot churn verifying exact bounded `unique_stored_bytes()` (`0` leak).
- **Dual-Blackwell GPU `0-ULP` Parity (`DF2=1`, `ExpPack=1/0`)**:
  - `#1548`: `N ∈ {2048, 2049, 16384}` short-gen hit + consecutive 2nd resend + invalidated-epoch rejection + overflow fallback to `#1536` ALL `0-ULP` EXACT vs cold prefill.
  - `#1549`: 5-turn `R (16,384) → RX (+256) → RXY (+32 unaligned) → RZ (+64 shared) → RZ+64 (+64 shared from child)` ALL `0-ULP` EXACT (`Monolithic == BlockShared`, Turn 4 `RZ == cold`), exact Turn 4 D2H **`3,866,624 B`** (`-97.03%` vs `130,154,496 B`) and ExpPack compress input **`3,866,624 B`**.
- **Compute Sanitizer (`RTX PRO 5000 72 GB`, `DF2=1`, `ExpPack=1`)**:
  - `compute-sanitizer --tool memcheck --padding 65536`: **`0 errors`**, VRAM delta `0 B`.

## Gate 4 — Dual-Blackwell Interleaved `N=6` ABBA Performance (`DF2=1`)

### `#1548` — Live Dual-Ring Exact-Match Resend (`N = 16,384`, Restore-to-FirstTok)

| GPU | ExpPack | Prior Gen | Arm A (`#1536` H2D) | Arm B (`#1548` Live Rewind) | Speedup / Delta | ABBA Wins |
|---|---|---:|---:|---:|---:|---:|
| `RTX PRO 5000 72 GB` | ON | `16` IDs | `41.650 ms` | **`0.011 ms`** | **`3,894.5×` (`-99.97%`)** | **`6/6`** |
| `RTX PRO 5000 72 GB` | ON | `32` IDs | `43.090 ms` | **`0.011 ms`** | **`4,096.0×` (`-99.98%`)** | **`6/6`** |
| `RTX PRO 5000 72 GB` | OFF | `16` IDs | `21.800 ms` | **`0.018 ms`** | **`1,192.9×` (`-99.92%`)** | **`6/6`** |
| `RTX PRO 5000 72 GB` | OFF | `32` IDs | `22.512 ms` | **`0.019 ms`** | **`1,197.8×` (`-99.92%`)** | **`6/6`** |
| `RTX PRO 4500 32 GB` | ON | `16` IDs | `41.534 ms` | **`0.011 ms`** | **`3,871.0×` (`-99.97%`)** | **`6/6`** |
| `RTX PRO 4500 32 GB` | ON | `32` IDs | `41.933 ms` | **`0.010 ms`** | **`4,009.1×` (`-99.98%`)** | **`6/6`** |
| `RTX PRO 4500 32 GB` | OFF | `16` IDs | `22.220 ms` | **`0.011 ms`** | **`2,096.3×` (`-99.95%`)** | **`6/6`** |
| `RTX PRO 4500 32 GB` | OFF | `32` IDs | `19.315 ms` | **`0.011 ms`** | **`1,828.2×` (`-99.95%`)** | **`6/6`** |

### `#1549` — 64-Row Post-Branch SWA Block Sharing (`R→RX→RXY→RZ→RZ+64`, Turn 4 `RZ` & 5-Turn Total)

| GPU | ExpPack | Turn 4 `RZ` (`A → B`) | Turn 4 Delta (Wins) | 5-Turn Total (`A → B`) | Total Delta | Turn 4 D2H (`A → B`) | Pool Unique Host RAM (`A → B`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `RTX PRO 5000 72 GB` | ON | `113.06 → 71.80 ms` | **`1.57×` (`-36.49%`, `6/6`)** | `3,125.70 → 3,006.57 ms` | **`-3.81%`** | `124.13 → 3.69 MiB` (`-97.03%`) | `166.95 → 88.69 MiB` (`-46.87%`) |
| `RTX PRO 5000 72 GB` | OFF | `66.64 → 47.82 ms` | **`1.39×` (`-28.24%`, `6/6`)** | `2,941.34 → 2,901.04 ms` | **`-1.37%`** | `124.13 → 3.69 MiB` (`-97.03%`) | `248.25 → 131.50 MiB` (`-47.03%`) |
| `RTX PRO 4500 32 GB` | ON | `123.22 → 78.06 ms` | **`1.58×` (`-36.65%`, `6/6`)** | `4,170.79 → 4,034.38 ms` | **`-3.27%`** | `124.13 → 3.69 MiB` (`-97.03%`) | `166.95 → 88.70 MiB` (`-46.87%`) |
| `RTX PRO 4500 32 GB` | OFF | `71.13 → 52.96 ms` | **`1.34×` (`-25.55%`, `6/6`)** | `3,982.88 → 3,947.63 ms` | **`-0.88%`** | `124.13 → 3.69 MiB` (`-97.03%`) | `248.25 → 131.50 MiB` (`-47.03%`) |

## Reproduction

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
LEANSONIC_MG_MAX_CHUNK=1024 \
MG_TEST_MODEL_DIR=./weights/muse-glimmer-1.5-30b-nvfp4 \
MG_1548_1549_PAIRS=6 MG_1548_1549_EXPPACK=1 MG_1548_1549_DF2=1 \
cargo test --release -p leansonic-core --lib \
  gpu_1548_1549_mg_swa_live_exact_and_block_share_0ulp_and_abba \
  -- --ignored --nocapture
```
