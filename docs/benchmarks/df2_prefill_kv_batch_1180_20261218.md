# Issue `#1180` — Batched Single-Sequence `C=1` DFlash2 Prefill KV Ring Updates

- **Date**: `2026-12-18`
- **Hardware**: `NVIDIA RTX PRO 4500 Blackwell` (`32,126.9 MiB` VRAM, `sm_120a`, `82` SMs, `64 MiB` L2)
- **Model**: `Qwen4-35B-A3B` (`Official NVFP4`, `PresetB-Q6Q8`, `INT8 KV`, `DFlash2` + `MTP 1207` resident, `LEANSONIC_Q4_ADAPTIVE_Q6=1`, `max_ctx=10752`)
- **Lean 4 SSOT**: `spec/LeanSonic/Proofs/ServingAndPrompt/Df2PrefillKvBatch1180.lean` (`7,377` theorems across `116` modules, `0 sorry`, `0` custom axioms)
- **Policy Toggle**: Enabled by default when `FC` is `Q8`, `rem >= 8`, and `batch_scr` exists or `total >= 20 GiB && free >= 280 MiB` (`+0 B` resident VRAM on `16 GiB` GPUs); opt-out via `LEANSONIC_DF2_PREFILL_BATCH=0` (documented in `docs/MIGRATION_v2.md`).

## Summary Verdict: **KEEP DEFAULT (reuses `#651` batched kernels, `256` rows/call, `22.66 MiB` lazy scratch)**

- Shared helper `enqueue_commit_batch_body` eliminates duplicate GPU launch code between multi-slot `commit_tap_range_batch` and single-sequence `commit_tap_range`.
- Lazy `Q4Df2CommitBatchScratch` (`23,760,896 B` = `22.66 MiB`, **`+24.00 MiB`** measured free-VRAM delta; `8` × `512 B` meta slots covering all `2,048` rows of `Q4_DF2_WINDOW` with zero inter-batch host sync). Reuses `batch_scr` when already allocated.
- **Direct K/V element-by-element equality**: **`15/15` `K=BITEXACT V=BITEXACT`** across `n=1, 7, 8, 9, 15, 19 (r0=7, ctx0=13), 256, 257, 512 (ctx0=13), 1024, 512 (ctx0=2000 ring wrap), 257 (r0=16, ctx0=2050 wrap+tail), 2048, 2055 (window skip), 2304 (ctx0=1900 window skip+wrap)`, plus unsynced back-to-back `2048 + 512` cursor-wrap commit.
- **`compute-sanitizer --tool memcheck --padding 65536 --error-exitcode=1`** (`#1179 + #1180`, `synth:4096`, `Q6=1`, `--spec auto --gen 16`): **`0 errors`**.

## Interleaved ABBA (`5 × 2 = 10` samples/arm, `RTX PRO 4500 32 GB`)

### Standalone (`#1180`, `LEANSONIC_Q4_PF_CHUNK_32G=0`)

| Prompt Length | Base (`=0`, ms) | Cand (`=1`, ms) | Saved (ms) | Speedup | Wins |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `synth:512` | `42.42` | `40.41` | `2.00` | **`+4.95%`** | **`5/5`** |
| `synth:1024` | `65.74` | `62.94` | `2.80` | **`+4.46%`** | **`5/5`** |
| `synth:2048` | `118.73` | `113.45` | `5.28` | **`+4.65%`** | **`5/5`** |
| `synth:2304` | `146.91` | `141.31` | `5.60` | **`+3.96%`** | **`5/5`** |
| `synth:4096` | `232.72` | `227.15` | `5.57` | **`+2.45%`** | **`5/5`** |
| `synth:6144` | `348.92` | `343.33` | `5.60` | **`+1.63%`** | **`5/5`** |
| `synth:8176` | `467.53` | `462.06` | `5.47` | **`+1.18%`** | **`5/5`** |

### Combined `#1179 + #1180` (`LEANSONIC_Q4_PF_CHUNK_32G=1`, `max_b=8192`)

| Prompt Length | `#1179` Only (`=0`, ms) | `#1179 + #1180` (`=1`, ms) | `#1180` Marginal Saved | `#1180` Speedup | Wins | Total vs `2048 / =0` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `synth:512` | `42.31` | `41.32` | `0.98 ms` | **`+2.38%`** | `4/5` | — |
| `synth:1024` | `66.59` | `63.80` | `2.79 ms` | **`+4.37%`** | **`5/5`** | — |
| `synth:2048` | `120.55` | `114.76` | `5.79 ms` | **`+5.04%`** | **`5/5`** | — |
| `synth:2304` | `132.37` | `126.88` | `5.50 ms` | **`+4.33%`** | **`5/5`** | **`+15.79%`** (`146.91 → 126.88 ms`) |
| `synth:4096` | `222.35` | `217.29` | `5.06 ms` | **`+2.33%`** | **`5/5`** | **`+7.10%`** (`232.72 → 217.29 ms`) |
| `synth:6144` | `321.13` | `315.58` | `5.55 ms` | **`+1.76%`** | **`5/5`** | **`+10.56%`** (`348.92 → 315.58 ms`) |
| `synth:8176` | `424.22` | `418.50` | `5.71 ms` | **`+1.36%`** | **`5/5`** | **`+11.72%`** (`467.53 → 418.50 ms`) |

## CLI `--spec auto --gen 64` End-to-End Parity (`RTX PRO 4500 32 GB`)

| Prompt | Batch=0 Run 0 / Run 1 Prefill | Batch=1 Run 0 / Run 1 Prefill | Decode tok/s (`0` vs `1`) | Windows / Accept / Tree | `0-ULP` SHA Match |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `synth:2048` | `127.87 / 120.58 ms` | **`122.11 / 115.04 ms`** (`-5.54 ms`) | `356.1` vs **`356.2`** | `26` / `37/54 (68.5%)` / `2/26 (1)` | `PASS` (prefill/tokens/final) |
| `synth:4096` | `263.45 / 223.74 ms` | **`258.57 / 218.32 ms`** (`-5.42 ms`) | `249.7` vs **`249.7`** | `38` / `25/58 (43.1%)` / `14/38 (1)` | `PASS` (prefill/tokens/final) |
