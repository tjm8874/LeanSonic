# Muse-Glimmer-1.5-30B-NVFP4 Blackwell Benchmark Receipt (`#1241`, 2026-12-19)

Solo head-to-head evaluation on a dual-Blackwell workstation (`RTX PRO 5000 72GB Blackwell`, `110` SMs & `RTX PRO 4500 Blackwell 32GB`, `82` SMs) against official `muse-inference` (`ExecuTorch CUDA NVFP4`, `--prefix-cache-entries 0 --dflash --concurrency 16`, `temperature=0.0`).
Raw HTTP client measurements: [`muse_glimmer_rival_20261219.json`](muse_glimmer_rival_20261219.json).

## 1. Key Changes in `#1241`

1. **4-Warp 2-CTA/SM Prefill FA2 (`mg_gqa16_flash_attn_prefill_tc`)**: `BQ=4, BK=64, __launch_bounds__(128, 2)`, inline `ex2.approx.ftz.f32`, auto `chunk_cap=2048` on GPUs with `>= 24 GiB` free VRAM (`PRO 5000`).
2. **Wave-Adaptive Split-KV (`C=1` DFlash-2 & `C=4..16` Batched TC)**:
   - `C=1` `verify16`: adaptive `splitkv_splits = ceil(SM/4)` (`28` on `PRO 5000`, `21` on `PRO 4500`) or `ceil(SM/2)` at `max_ctx >= 100K` (`55` / `41`), overridable via `LEANSONIC_MG_SPLITKV_SPLITS`.
   - `C=4..16` `batched_slots`: new `mg_gqa16_batched_splitkv_part_tc` (`mma.m16n8k16` BF16, 4 warps cooperating on `BK=64` with unioned `32 KiB` SMEM, `REG:164 STACK:0 LOCAL:0`, `memcheck`/`racecheck`/`synccheck` `0 errors / 0 hazards`, CPU-ref max error `0.000070`) + Tensor Core `lm_head` for `b >= 4`.
3. **Opt-in `BasinKV` (`LEANSONIC_MG_BASIN_KV=1`, default OFF)** for the 13 Global NoPE layers (`rope_dim = 0`): BF16-native `BasinKvHostSlot` (`INT8` host offload + `SphereIndex` `WHT-INT4` + 1-hop propagation), shared single-slot prefill staging, `O(1)` GPU working set `W` (`gpu_slot = 26.0 MiB` at `W=2048`, **`64x` smaller** than `1,664 MiB` full KV at `128K`).
4. **Llama-3 / Muse-Glimmer Pre-Tokenizer Parity (`Llama3PretokenizeIter`)**: auto-detected when `tokenizer.json` contains `\p{N}{1,3}` (keeping `QwenPretokenizeIter` 100% untouched for Qwen3.8/Qwen4). Eliminated `+12.5–13%` digit token bloat (`147,128 -> 130,890` tokens at `128K`) and fixed `COBALT-7391-OMEGA` splitting.

## 2. Internal Solo ABBA (`leansonic bench`, vs `a5d85b1`)

| GPU | Workload | Baseline `a5d85b1` | `#1241` (`BasinKV=0` exact) | Speedup | Parity |
|---|---|---:|---:|---:|---|
| `PRO 5000 72GB` | `C=1 L=2048` DF2 | pf `206.42 ms` / dec `182.6` | pf `203.69 ms` (`10,055 tok/s`) / dec `183.9` | `+1.3%` pf | `0-ULP` exact |
| `PRO 5000 72GB` | `C=1 L=16384` DF2 | pf `1,955.64 ms` | pf `1,906.80 ms` (`8,592 tok/s`) | `-2.50%` pf | synth drift |
| `PRO 5000 72GB` | `C=1 L=65536` DF2 | pf `10,310.22 ms` | pf `9,879.64 ms` (`6,633 tok/s`) | `-4.18%` pf | synth drift |
| `PRO 5000 72GB` | `C=1 L=131072` DF2 | pf `27,196.28 ms` / dec `35.65` | pf `25,587.80 ms` (`5,122 tok/s`) / dec `36.5` | `-5.91%` pf / `+2.4%` dec | 2-tok synth diff |
| `PRO 5000 72GB` | `C=4 L=256` | `214.5 tok/s` (`18.65 ms/step`) | **`249.9 tok/s`** (`16.01 ms/step`) | **`+16.5%`** | `slot_parity=true` |
| `PRO 5000 72GB` | `C=4 L=2048` | `121.7 tok/s` (`32.87 ms/step`) | **`244.3 tok/s`** (`16.38 ms/step`) | **`2.01x`** | `slot_parity=true` |
| `PRO 5000 72GB` | `C=4 L=16384` | `65.65 tok/s` (`60.94 ms/step`) | **`234.6 tok/s`** (`17.05 ms/step`) | **`3.57x`** | `0-ULP`, `slot_parity=true` |
| `PRO 5000 72GB` | `C=16 L=256` | `688.9 tok/s` (`23.22 ms/step`) | **`963.2 tok/s`** (`16.61 ms/step`) | **`1.40x`** | `slot_parity=true` |
| `PRO 5000 72GB` | `C=16 L=2048` | `432.1 tok/s` (`37.03 ms/step`) | **`888.4 tok/s`** (`18.01 ms/step`) | **`2.06x`** | `slot_parity=true` |
| `PRO 5000 72GB` | `C=16 L=16384` | `246.4 tok/s` (`64.95 ms/step`) | **`758.4 tok/s`** (`21.10 ms/step`) | **`3.08x`** | `0-ULP`, `slot_parity=true` |
| `PRO 4500 32GB` | `C=4 L=256` | `165.8 tok/s` (`24.12 ms/step`) | **`185.6 tok/s`** (`21.55 ms/step`) | **`+11.9%`** | `slot_parity=true` |
| `PRO 4500 32GB` | `C=4 L=2048` | `108.8 tok/s` (`36.78 ms/step`) | **`181.1 tok/s`** (`22.09 ms/step`) | **`1.66x`** | `slot_parity=true` |
| `PRO 4500 32GB` | `C=4 L=16384` | `64.0 tok/s` (`62.54 ms/step`) | **`173.4 tok/s`** (`23.07 ms/step`) | **`2.71x`** | `slot_parity=true` |
| `PRO 4500 32GB` | `C=16 L=256` | `534.4 tok/s` (`29.94 ms/step`) | **`719.3 tok/s`** (`22.24 ms/step`) | **`1.35x`** | `slot_parity=true` |
| `PRO 4500 32GB` | `C=16 L=2048` | `370.8 tok/s` (`43.16 ms/step`) | **`657.9 tok/s`** (`24.32 ms/step`) | **`1.77x`** | `slot_parity=true` |
| `PRO 4500 32GB` | `C=16 L=16384` | `231.9 tok/s` (`69.00 ms/step`) | **`567.4 tok/s`** (`28.20 ms/step`) | **`2.45x`** | `slot_parity=true` |

## 3. Opt-in `BasinKV` (`LEANSONIC_MG_BASIN_KV=1 W=2048`)

- **`L <= W` exactness (`L=2048`, `PRO 5000`)**: `0-ULP` token-identical to `BasinKV=0` (`107.3` vs `107.4 tok/s`).
- **`32K` Needle-in-a-Haystack (`pt=31,970`, `COBALT-7391-OMEGA` @ 33% depth)**:
  - `BasinKV=0`: **`PASS`** (`ttft=4,004.49 ms`, `dec=203.2 tok/s`)
  - `BasinKV=1 W=2048`: **`PASS`** (`ttft=4,182.12 ms`, `dec=183.9 tok/s`, Global KV `16x` smaller)
- **`O(1)` Decode & VRAM Scaling**:
  - `PRO 5000 72GB`, `C=1 128K` DF2: compacted `131,072 -> 2,048` in `644.7 ms` (`gpu_slot=26.0 MiB`, `host=865.7 MiB`), decode **`36.5 -> 58.1 tok/s` (`+59.2%`)**.
  - `PRO 5000 72GB`, `C=16 16K`: `758.4 ->` **`891.5 tok/s`** (`17.95 ms/step`, `kv=2.95 GiB`).
  - `PRO 5000 72GB`, `C=16 64K`: **`884.8 tok/s`** (`18.08 ms/step`, `kv=2.95 GiB` + `0.82 GiB` shared staging).
  - `PRO 4500 32GB`, `C=16 64K` (previously OOM): **`657.4 tok/s`** (`24.34 ms/step`, `kv=2.34 GiB` + `0.82 GiB` shared staging).
  - `PRO 4500 32GB`, `C=16 128K` (**2.1M total concurrent context on one 32 GB GPU**): **`657.8 tok/s`** (`24.32 ms/step`, `kv=2.34 GiB` + `1.63 GiB` shared staging, `slot_parity=true`).

## 4. Official `muse-inference` Head-to-Head (`serve` HTTP, Prefix Cache OFF, `temperature=0.0`)

### RTX PRO 5000 72GB Blackwell

| Workload | LeanSonic (`BasinKV=0` exact) | Official `muse-inference` | Margin |
|---|---:|---:|---|
| `C=1 Short` TTFT | **`55.74 ms`** | `69.51 ms` | **`1.25x` faster** |
| `C=1 16K` TTFT / Prefill | **`1,956.8 ms`** (`8,326 tok/s`) | `2,570.9 ms` (`6,354 tok/s`) | **`1.31x` faster** |
| `C=1 64K` TTFT / Prefill / Wall | **`9,557.9 ms`** (`6,833 tok/s`, `10.50s`) | `12,579.7 ms` (`5,195 tok/s`, `12.86s`) | **`1.32x` TTFT / `1.22x` wall** |
| `C=1 128K` TTFT / Prefill / Wall | **`24,718.2 ms`** (`5,295 tok/s`, `25.56s`) | `31,370.0 ms` (`4,174 tok/s`, `31.70s`) | **`1.27x` TTFT / `1.24x` wall** |
| `C=4 Short` E2E Agg / Max TTFT | `233.7 tok/s` / **`205.7 ms`** | **`359.7 tok/s`** / `399.8 ms` | LS `1.94x` lower TTFT |
| `C=4 16K` E2E Agg / Max TTFT | **`49.4 tok/s`** / **`7,950 ms`** (`10.09s`) | `45.9 tok/s` / `10,764 ms` (`11.16s`) | **`+7.6%` agg / `-26.1%` TTFT** |
| `C=16 Short` E2E Agg / Max TTFT | **`748.2 tok/s`** / **`652.7 ms`** (`2.74s`) | `403.8 tok/s` / `2,539.4 ms` (`5.07s`) | **`1.85x` agg / `3.89x` lower TTFT** |
| `C=16 16K` E2E Agg / Max TTFT | **`56.3 tok/s`** / **`32,005 ms`** (`34.61s`) | `46.7 tok/s` / `43,081 ms` (`43.87s`) | **`+20.6%` agg / `-25.7%` TTFT** |

### RTX PRO 4500 32GB Blackwell

| Workload | LeanSonic (`BasinKV=0` exact) | Official `muse-inference` | Margin |
|---|---:|---:|---|
| `C=1 Short` TTFT | **`74.83 ms`** | `86.88 ms` | **`1.16x` faster** |
| `C=1 16K` TTFT / Prefill | **`2,626.9 ms`** (`6,202 tok/s`) | `3,393.6 ms` (`4,814 tok/s`) | **`1.29x` faster** |
| `C=1 64K` TTFT / Prefill / Wall | **`13,083.5 ms`** (`4,992 tok/s`, `14.24s`) | `16,555.4 ms` (`3,947 tok/s`, `16.94s`) | **`1.27x` TTFT / `1.19x` wall** |
| `C=1 128K` TTFT / Prefill / Wall | **`34,069.8 ms`** (`3,842 tok/s`, `35.47s`) | `41,319.8 ms` (`3,169 tok/s`, `41.76s`) | **`1.21x` TTFT / `1.18x` wall** |
| `C=4 16K` Max TTFT / Wall | **`10,683 ms`** (`13.22s`) | `14,150 ms` (`14.62s`) | **`-24.5%` TTFT / `1.11x` wall** |
| `C=16 Short` E2E Agg / Max TTFT | **`561.8 tok/s`** / **`887.2 ms`** | `HTTP 429 capacity_exhausted` | **LeanSonic only** |
| `C=16 16K` E2E Agg / Max TTFT | **`41.9 tok/s`** / **`42,890 ms`** | `HTTP 429 capacity_exhausted` | **LeanSonic only** |

> **Transparency note on `C=1` decode in the HTTP receipt:** On the numbered `Entry i [topic]: ...` prompt, official `muse-inference` echoed `Entry 1 [compilers]: ...` verbatim (yielding high speculative draft hits `289–562 tok/s`), whereas LeanSonic summarized the prompt (`85–127 tok/s`, completely flat across `16K -> 64K -> 128K` on `PRO 5000`). Even so, LeanSonic finished faster end-to-end on every `64K`, `128K`, `C=4 16K`, and `C=16` workload, and `serve` `C=4/16` ran without DFlash-2 (`--spec 0`).
