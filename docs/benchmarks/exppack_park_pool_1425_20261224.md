# Issue `#1425`: `0-ULP` Lossless `ExpPack` BF16 KV Compression & Multi-Session `PromptParkPool` (`Muse-Glimmer-1.5` & `NemoChonk`) (`2026-12-24`)

## 1. Formal Verification & Codec Summary (Gates 1, 3, 5)

- **Lean 4 SSOT (`spec/LeanSonic/Proofs/ExpPackKv1425.lean`)**: **`10,085` Lean 4 theorems across `152` modules (`0 sorry`, `0` custom axioms)**, proving:
  - `exppack_rotr16_rotl16_id_1425` / `exppack_rotl16_rotr16_id_1425`: `BitVec 16` exact bijection over all `65,536` patterns (`-0.0`, subnormals, `±Inf`, all `NaN` payloads).
  - `exppack_exp_plane_exact_1425` / `exppack_split_rejoin_id_1425`: high byte of `rotl16(x, 1)` is the pure 8-bit IEEE-754 BF16 exponent field, and split+rejoin+`rotr16` is `0-ULP` identity.
  - `exppack_non_expansion_bound_1425`: closed 3-mode selector (`MODE_CONST = 0`, `MODE_HUFF = 1`, `MODE_RAW = 2`) strictly bounds encoded chunk size to `<= 2 * N + 12 B`.
  - `exppack_bounds_check_safe_1425` / `session_park_admit_bounds_1425`: fail-closed decoder slice bounds & multi-session `PromptParkPool` budget conservation.
- **Zero-Dependency Multi-Threaded Codec (`crates/leansonic-core/src/exppack.rs`)**:
  - Length-limited (`<= 10`-bit) canonical Huffman exponent coding with `1,024`-entry 1-lookup decode LUT + 16-bit chunk integrity checksum + `std::thread::scope` parallel chunk encode/decode (`0` external crates).
  - Exhaustive `0..=65535` `u16` round-trip (`0-ULP`), multi-chunk parallel test, and fail-closed corruption tests (bad magic, truncated stream, invalid mode, bitflip checksum catch, oversized chunk) all PASS.

---

## 2. Ceilings-First Real BF16 KV `ExpPack` Compression & Multi-Thread Decode Bandwidth

Measured on live Blackwell GPU KV dumps from real weights (target gates: ratio `>= 1.30x`, CPU decode `>= 4.0 GB/s`, `100% 0-ULP`):

| Model & KV Scope | Context | Raw BF16 KV | `ExpPack` Stored | Compression Ratio | CPU Parallel Decode | `0-ULP` Parity | Ceilings-First Gate |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| **`Muse-Glimmer-1.5-30B-NVFP4` + `DFlash-2`** (`13L` Global + `39L` SWA + `5L` DF2) | `16,384` | `366.25 MiB` | **`245.61 MiB`** | **`1.491x`** | **`4.81 GB/s`** (`79.88 ms`) | **EXACT (`0-ULP`)** | **PASS** |
| **`Mistral-5-Nano` (`NemoChonk-Nano-95B`)** (`8L` DSA + `1L` MTP BF16 KV) | `1,920` | `21.09 MiB` | **`14.00 MiB`** | **`1.507x`** | **`6.41 GB/s`** (`3.45 ms`) | **EXACT (`0-ULP`)** | **PASS** |

---

## 3. Alternating Multi-Session `A -> B -> A` `0-ULP` Parity & Interleaved `N=6` ABBA TTFT

Both `serve_muse_glimmer.rs` (`MgSessionParkPool`) and `serve_nemochonk.rs` (`NcSessionParkPool`) implement bounded LRU Host-RAM parking with `Pop-Before-Park` (`#728`), cgroup-clamped budget (`#683`), `#830` Linux `malloc_trim(0)`, and `ExpPack` compression (`LEANSONIC_EXPPACK_KV`, default ON, `+0 B` VRAM).

| Model & GPU (`sm_120a`) | Workload (`A -> B -> A`) | Cold Prefill TTFT | `PromptParkPool` Restore + Suffix TTFT | Speedup (`ABBA N=6`) | `0-ULP` Parity |
| :--- | :--- | ---: | ---: | ---: | :---: |
| **`Muse-Glimmer-1.5-30B` + `DFlash-2`** (`RTX PRO 4500 32 GB`) | `16,384 + 64` (BF16 `ExpPack` `1.491x`) | `2,139.65 ms` | **`122.85 ms`** | **`17.42x` (`-94.26%`, `6/6` wins)** | **32/32 EXACT** |
| **`Mistral-5-Nano`** (`RTX PRO 5000 72 GB`, BF16 KV) | `1,920 + 64` (BF16 `ExpPack` `1.507x`) | `194.79 ms` | **`77.92 ms`** | **`2.50x` (`-60.00%`, `6/6` wins)** | **24/24 EXACT** |
| **`Mistral-5-Nano`** (`RTX PRO 5000 72 GB`, INT8 KV) | `4,096 + 64` (INT8 KV + `32L` GDP, `53.13 MiB`) | `356.31 ms` | **`39.68 ms`** | **`8.98x` (`-88.86%`, `6/6` wins)** | **24/24 EXACT** |
