# Issue `#611`: Opt-In 4-Bit (`Q4_0` / `IQ4_NL`) Host-Resident PLE Compression (`--ple-quant`)

- **Date**: `2026-12-08`
- **GPU**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`300 W`, Driver `595.99.02`)
- **Model**: `Qwen4-35B-A3B NVFP4` + `Qwen4-35B-A3B-Dflash2` (`INT8` KV, `40/40 VRAM`)
- **Protocol**: `N = 5` interleaved `ABBA` (`q8` vs `iq4_nl` vs `q4`), `VmHWM` measured via `/usr/bin/time -f %M`, `128K` Needle (`canary --long-only`), `compute-sanitizer --tool memcheck --padding 65536` (`0 errors`)

## 1. Host RAM (`VmHWM`), Load Time & `N = 5` ABBA Throughput

| Metric (`RTX PRO 5000 72 GB`, `INT8` KV) | `q8` (Default, `0-ULP`) | **`iq4_nl` (`--ple-quant iq4_nl`)** | `q4` (`--ple-quant q4`) |
|---|---:|---:|---:|
| **Host RAM (`VmHWM`, `8K` KV)** | `24.80 GiB` | **`13.46 GiB` (`-45.7%`, `< 14.2 GiB`)** | **`13.46 GiB` (`-45.7%`)** |
| **Peak Load RAM (`VmHWM`)** | `24.80 GiB` | **`13.46 GiB` (`<= 16.0 GiB`)** | **`13.46 GiB` (`<= 16.0 GiB`)** |
| **THP Table Size (`MADV_HUGEPAGE`)** | mmap (`19.08 GiB`) | **`10.73 GiB`** (`128/128` THP, `0 B` SSD I/O) | **`10.73 GiB`** (`128/128` THP, `0 B` SSD I/O) |
| **Streaming Quantization Time** | `0.00 s` | **`6.50 s`** (branchless 256-entry LUT + LSQ) | **`4.68 s`** |
| **`16K` Cold Prefill (`16,676` tok)** | `24,433.9 tok/s` | **`24,430.1 tok/s` (`-0.02%`)** | `24,431.1 tok/s` (`-0.01%`) |
| **`Solo` (`conv.ids`, `gen 256`)** | `276.5 tok/s` | **`276.7 tok/s` (`+0.07%`)** | `276.8 tok/s` (`+0.11%`) |
| **`C = 1` `DFlash 2` (`struct.ids`, `gen 256`)** | `1,009.2 tok/s` (`34` win) | **`1,003.9 tok/s` (`-0.53%`, `34` win)** | `956.7 tok/s` (`-5.20%`, `36` win) |

- **Why `iq4_nl` is the recommended 4-bit mode**: At identical `13.46 GiB` `VmHWM` (`1.22 GiB` lower than Basalt's `14.68 GiB`), `iq4_nl`'s 16-entry Gaussian-optimal codebook with 1-step least-squares scale refinement preserves DFlash 2 acceptance (`94.1%`, `34` windows, `1,003.9 tok/s`), whereas uniform `q4` drops acceptance to `90.9%` (`36` windows, `956.7 tok/s`).
- **`Qwen3.8-Flash-Next`**: Already stores Engram natively in 4-bit (~4.25 bpw) with dictionary-compressed scales/biases; `--ple-quant iq4_nl` cleanly logs a no-op message and preserves bit-exact parity.

## 2. 5 Machine Gates Summary

- **Gate 1 (Lean 4)**: 3 new theorems in `spec/LeanSonic/Proofs/EngramPrefetch.lean` (`ple_q4_block_packing_bounds`, `ple_iq4_nl_lut_index_bounds`, `ple_streaming_quant_peak_ram_bound`), `0 errors / 0 sorry`.
- **Gate 2 (Static & Hygiene)**: `./tools/check_all_gates.sh` (`[ALL GATES PASSED]`), `LEANSONIC_PLE_QUANT` documented in `docs/MIGRATION_v2.md`.
- **Gate 3 (Differential, 128K Needle & Memcheck)**:
  - `--ple-quant q8` (default): `100% 0-ULP` exact match vs `main` (`struct` `tokens_sha256 = 991ace91d0737bac...`).
  - `--ple-quant iq4_nl`: `128K` Needle `canary --long-only` **`PASS` (`2/2` at `131,072` tokens: `MARSH-527` @ `21,890 tok/s`, `CORAL-841` @ `21,777 tok/s`, `0` nonfinite logits)**; `compute-sanitizer --tool memcheck --padding 65536` → **`ERROR SUMMARY: 0 errors`**.
- **Gate 4 (ABBA)**: `N = 5` interleaved `ABBA` across `16K` Cold Prefill (`-0.02%`), `Solo` (`+0.07%`), and `DFlash 2 struct` (`-0.53%`).
- **Gate 5 (Multi-Feature QA)**: `--ple-quant iq4_nl` × `--kv nvfp4` (`PASS`), `multiseq C=32` (`MULTISEQ CHECK PASS`, `32/32` `0-ULP`), `Qwen3.8-Flash-Next` (`PASS`).
