# Issue `#1422`: NemoChonk 128 B Sparse-Tile Fused NVFP4 Projection + Grammar Argmax (`2026-12-23`)

- **Model**: `NemoChonk-Nano-95B-A7B-Preview` (`LEANSONIC_NC_DENSE_QUANT=nvfp4 LEANSONIC_NC_KV_INT8=1`, `output_weight=nvfp4`, `454,033,408 B`)
- **Path**: HTTP `response_format` (`serve_nemochonk.rs`), `C=1` greedy, `#1406` eligible normal visible steps, `!force_all_warps`, `1 <= T <= 32` non-empty 16-row tiles (`T == 0`, `T >= 33`, or count mismatch fails closed to `#1406` from the exact same `x_buf` without re-running `forward_token` and without truncation; `0` extra scans on dense/unconstrained steps).
- **Default Policy (`LEANSONIC_NC_GRAMMAR_NVFP4_SPARSE_TILE`)**:
  - **Resident (`!is_offloaded`, e.g., `RTX PRO 5000 72 GB`)**: **Default ON (`1`)** — clears every adoption bar (`long_enum_array` E2E **`+0.78%` [`12/12`]**, isolated selection **`-54.9%` [`12/12`]**, all 4 other workloads/TTFT/p95 `<= 0.07%` regression, `AA/BB/AB/AC` bit-exact).
  - **Offloaded (`is_offloaded`, e.g., `RTX PRO 4500 32 GB`)**: **Opt-in (`0`)** — isolated selection **`-44.2%` (`11/12`)** & E2E **`+0.43%`**, held opt-in strictly because Clock-LFU cold-expert residency drift reduces `long_enum_array` E2E win rate to `8/12 < 10/12`.
- **Device VRAM Delta**: **`+0 B`** (`dsa_out_bf16` reused for `<= 256 B` tile keys; `0 B` explicit H2D mask upload via `128 B` `const __grid_constant__ NcSparseTileArg1422`).

---

## 1. Gate 1 (Lean 4 SSOT) & `sm_120a` SASS / 4-Tool `compute-sanitizer` Audit

- **Lean 4 SSOT (`spec/LeanSonic/Proofs/NemoChonkSparseTile1422.lean`)**:
  - `8` SSOT constants (`NC_SPARSE_TILE_MAX_TILES_1422_SSOT=32`, `ARG_BYTES=128`, `ROWS=16`, `NUM_TILES=16384`, `MAX_IDS=512`, `MAX_D2H_BYTES=256`, `MASK_WORDS=8192`, `VOCAB=262144`), `6` `LowRustIR` functions, and `7` constructive theorems (`dims_exact`, `pack_unpack_bijection`, `row_in_bounds`, `max_reduce_skip_empty_equiv`, `max_reduce_append`, `eligible_sound`, `rejects_empty_or_overflow`).
  - Gate 1 audit: **`9,994` theorems across `149` modules (`0 sorry`, `0` custom axioms)**.
- **`sm_120a` `nvcc` / `cuobjdump` SASS Audit (`nc_nvfp4_gemv_2r_sparse_tile_argmax_1422`)**:
  - `REG: 44`, `STACK: 0`, `LOCAL: 0`, `0 bytes stack frame / 0 bytes spill stores / 0 bytes spill loads`, `SHARED: 9280 B` (`8256 B` user + `1024 B` driver-reserved, `< 20,821 B` 3-CTA/SM tier), `CONSTANT[0]: 1080 B` (`+124 B` over `#1406`'s `956 B`).
  - **`STL/LDL` count: `0`** — `__grid_constant__ NcSparseTileArg1422` (`128 B`) is read directly from constant bank (`LDC R24, c[0x0][R24+0x380]`) with **`0` local copies**.
- **Exact-Size 4-Tool `compute-sanitizer` & `7/7` `0-ULP` Kernel Edge Cases (`gpu_1422_nc_sparse_tile_nvfp4_0ulp_edges_and_sanitizer`)**:
  - Planted OOB red control (`NC_1422_SAN_PLANT_OOB=1`, `grid.x = 34` past exact `256 B` `d_out`): **`rc == 77`** (`Invalid __global__ write of size 8 bytes ... 1 bytes after nearest allocation of size 256 bytes`).
  - Clean `memcheck --padding 65536`: **`0 errors`**
  - Clean `racecheck`: **`0 hazards (0 errors, 0 warnings)`**
  - Clean `synccheck`: **`0 errors`**
  - Clean `initcheck`: **`0 errors`**
  - `7/7` synthetic `0-ULP` edge cases (`T=1/31/32`, boundary IDs `15/16`, `31/32`, `262143`, disallowed `+Inf` sibling, `±0` tie, `NaN`/`-Inf`-only EOS fallback, subnormal/tiny-normal FTZ parity, cross-tile ties, stale poisoned `out_tile_keys` untouched): **`PASS`**.

---

## 2. Dual-GPU `N=12` 3-Arm Interleaved ABBA (`ctx=8192`, `max_new=256`)

- **Arm A (`#1406`)**: 2-kernel NVFP4 warp-skip + `#1381` GPU masked argmax (`32 KiB` H2D + `2 KiB` D2H).
- **Arm B (`#1422`)**: Single-kernel `128 B` `__grid_constant__` sparse-tile NVFP4 projection + FTZ-immune `u64` rank-key argmax (`0 B` explicit H2D, `<= 256 B` D2H, zero pre-launch host sync in E2E).
- **Arm C (Control)**: `#1406` + sparse-tile table construction overhead only.
- **Isolated Selection Time (`iso_sel_N12`)**: Separate `N=12` interleaved ABBA where both arms sync before selection start, measuring Arm B (`table + kernel + D2H + CPU decode`) apples-to-apples against Arm A (`#1406` `H2D + 2 kernels + D2H + CPU decode`).

### 2a. `NVIDIA RTX PRO 5000 72 GB Blackwell` (Resident, `!is_offloaded` → **Default ON**)

| Workload | `sparse/N` (`T` med / max) | Arm A (`tok/s`) | Arm C (`tok/s`, `C/A`) | Arm B (`tok/s`) | `B/A` (`wins`) | `B/C` (`wins`) | `iso_sel_N12` (`ms`, `B/A`, `wins`) | Launches (`A→B`) | Bytes `H2D / D2H` (`A→B`) | TTFT (`ms`) | `p95` ITL (`ms`) | `AA/BB/AB/AC` |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: | :---: |
| `free_json_en_ja` | `0/256` (`0/0`) | `240.44` | `240.47` (`+0.01%`) | `240.49` | `+0.02%` (`4/12`) | `+0.01%` (`7/12`) | `0.00→0.00` | `0→0` | `32K/263K → 32K/263K` | `55.78→55.77` | `4.197→4.196` | `true` |
| `strict_schema` | `20/27` (`2/11`) | `235.58` | `235.57` (`-0.01%`) | `236.80` | **`+0.52%`** (`12/12`) | **`+0.52%`** (`12/12`) | `1.07→0.67` (**`-37.7%`**, `12/12`) | `52→32` | `885K/55K → 229K/14.8K` | `49.93→49.94` | `6.024→6.028` | `true` |
| `high_reject_schema` | `32/37` (`2/11`) | `244.15` | `244.19` (`+0.01%`) | `245.75` | **`+0.65%`** (`12/12`) | **`+0.64%`** (`12/12`) | `1.45→0.77` (**`-46.8%`**, `12/12`) | `72→40` | `1.21M/75.8K → 164K/11.0K` | `35.07→35.08` | `6.031→6.025` | `true` |
| **`long_enum_array`** | **`255/256`** (`3/23`) | `260.52` | `260.47` (`-0.02%`) | **`262.55`** | **`+0.78%`** (**`12/12`**) | **`+0.80%`** (**`12/12`**) | **`10.13→4.57`** (**`-54.9%`**, **`12/12`**) | **`510→255`** | **`8.39M/524K → 32.8K/12.2K`** | `36.24→36.26` | `3.868→3.843` | `true` |
| `no_grammar_ctrl` | `0/0` (`0/0`) | `239.85` | `239.84` (`-0.00%`) | `239.83` | `-0.01%` (`4/12`) | `-0.00%` (`5/12`) | `0.00→0.00` | `0→0` | `0/0 → 0/0` | `34.14→34.15` | `4.190→4.189` | `true` |

- `long_enum_array` Arm B pure GPU kernel time: `1,576 µs / 255 = 6.18 µs/step` (`tbl=412 µs`, `d2h=1,480 µs`); VRAM delta: **`+0 B`** (`20,961.00 → 20,961.00 MiB`).

### 2b. `NVIDIA RTX PRO 4500 32 GB Blackwell` (Offload Clock-LFU `291/512`, `12t AVX-512` → **Opt-in**)

| Workload | `sparse/N` (`T` med / max) | Arm A (`tok/s`) | Arm C (`tok/s`, `C/A`) | Arm B (`tok/s`) | `B/A` (`wins`) | `B/C` (`wins`) | `iso_sel_N12` (`ms`, `B/A`, `wins`) | Launches (`A→B`) | Bytes `H2D / D2H` (`A→B`) | TTFT (`ms`) | `p95` ITL (`ms`) | Step `0-ULP` |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: | :---: |
| `free_json_en_ja` | `0/256` (`0/0`) | `164.53` | `164.27` (`-0.16%`) | `164.27` | `-0.16%` (`7/12`) | `+0.00%` (`5/12`) | `0.00→0.00` | `0→0` | `32K/263K → 32K/263K` | `144.07→144.94` | `6.569→6.568` | `EXACT` |
| `strict_schema` | `20/27` (`2/11`) | `174.59` | `174.42` (`-0.10%`) | `175.08` | `+0.28%` (`11/12`) | `+0.37%` (`11/12`) | `1.11→0.70` (**`-37.1%`**, `12/12`) | `52→32` | `885K/55K → 229K/14.8K` | `86.37→79.74` | `7.510→7.516` | `EXACT` (`AA/BB/AB=true`) |
| `high_reject_schema` | `31/38` (`2/11`) | `175.41` | `175.28` (`-0.08%`) | `175.85` | `+0.25%` (`10/12`) | `+0.33%` (`8/12`) | `1.54→1.00` (**`-35.1%`**, `12/12`) | `72→43` | `1.21M/75.8K → 229K/15.0K` | `57.35→57.46` | `7.715→7.785` | `EXACT` |
| `long_enum_array` | `255/256` (`3/23`) | `185.40` | `185.29` (`-0.06%`) | `186.20` | `+0.43%` (`8/12`) | `+0.49%` (`9/12`) | **`11.01→6.14`** (**`-44.2%`**, `11/12`) | **`510→255`** | **`8.39M/524K → 32.8K/12.3K`** | `92.63→91.78` | `5.776→5.781` | `EXACT` |
| `no_grammar_ctrl` | `0/0` (`0/0`) | `163.78` | `164.46` (`+0.42%`) | `163.88` | `+0.06%` (`8/12`) | `-0.35%` (`6/12`) | `0.00→0.00` | `0→0` | `0/0 → 0/0` | `85.88→85.55` | `6.585→6.590` | `EXACT` |

*(On Clock-LFU offloaded `RTX PRO 4500`, cross-run `AA` sequence differences on longer runs reflect normal GPU NVFP4 vs CPU AVX-512 cold-expert residency drift; every single applied `#1422` step was verified `0-ULP` bit-exact from the exact same `x_buf` against full `nc_nvfp4_gemv_2r`. VRAM delta: **`+0 B`** [`2,049.62 → 2,049.62 MiB`].)*

---

## 3. Reproduction

```bash
# 1. Exact-size 4-tool compute-sanitizer + 7/7 0-ULP kernel edges
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
  compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77 \
  ./target/release/deps/leansonic_core-* --ignored --exact \
  nemochonk_gpu::tests::gpu_1422_nc_sparse_tile_nvfp4_0ulp_edges_and_sanitizer --nocapture

# 2. Dual-GPU N=12 3-Arm ABBA & out-of-timing 0-ULP audit (GPU 1 = PRO 5000, GPU 0 = PRO 4500)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
  LEANSONIC_NC_DENSE_QUANT=nvfp4 LEANSONIC_NC_KV_INT8=1 \
  NC_TEST_MODEL_DIR=./weights/nemochonk-nano-95b-a7b-preview \
  NC_1422_CTX=8192 NC_1422_MAX_NEW=256 NC_1422_PAIRS=12 \
  cargo test --release -p leansonic-cli --bin leansonic \
  serve_nemochonk::tests::bench_1422_grammar_nvfp4_sparse_tile -- --ignored --exact --nocapture
```
