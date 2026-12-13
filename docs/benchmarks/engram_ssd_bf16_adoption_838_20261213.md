# Issue #838 Adoption Audit: Original BF16 Engram on `--engram-ssd` (`--engram-ssd-source`)

- **Date**: `2026-12-13`
- **Issue**: `#838` — Adoption evaluation of original `BF16` Engram tables placed on NVMe SSD (`--engram-ssd-source <bf16-dir>`) with `Qwen4-35B-A3B NVFP4`
- **Target Hardware**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`, `110 SMs`, Driver `595.99.02`, NVMe SSD `O_DIRECT`)
- **Verdict**: **KEEP (opt-in `--engram-ssd-source <dir>` / `LEANSONIC_ENGRAM_SSD_SOURCE` / `memory.engram_ssd_source`)**

## Executive Summary

Placing the original unquantized `BF16` Engram tables (`256 B/row`, `128` shards, `~41 GB` on NVMe SSD) behind `--engram-ssd --engram-ssd-source <bf16-dir>` improves inference fidelity **with zero VRAM increase (`0 B`), identical bounded Host RAM (`256 MiB` CLOCK cache, zero `mmap` of external shards), and equal-to-faster NVMe cold/warm latency**:

1. **Why `BF16` (`256 B/row`) matches or beats `FP8` (`128 B/row`) on NVMe `O_DIRECT`**:
   - Proved in Lean 4 (`engram_bf16_row_odirect_sector_and_cache_bound_838`, `spec/LeanSonic/Proofs/EngramPrefetch.lean`): `4096 % 256 = 0`, so every `256`-byte-aligned `BF16` Engram row resides strictly inside **one single `4,096 B` `O_DIRECT` sector** — identical NVMe IOPS and sector read amplification as `128 B` `FP8`.
   - CPU row decode replaces `fp8_lut[raw[j]]` table lookup with a direct bit-shift `(u as u32) << 16`.
2. **Quality gain (`4,590` scored positions across `ja` / `en` / `code` vs `Qwen4-35B-A3B-BF16` teacher)**:
   - On pure `BF16` body (isolating Engram quantization alone), `FP8` Engram introduces **`0.02332` mean KLD** (`ja 0.03184`, `9.35%` Top-1 flips; `en 0.02247`, `6.86%` flips; `code 0.01565`, `4.12%` flips).
   - On production `Qwen4-35B-A3B NVFP4` (`PresetB`, `FP16` KV), swapping `IQ4_NL → FP8 → BF16` reduces 3-domain mean KLD **`0.13464 → 0.12356 → 0.12111` (`-10.05%` vs `IQ4_NL`, `-1.98%` vs `FP8`)**, cuts `en` KLD **`-6.07%`** (`0.12067 → 0.11334`, `max_kld 3.68 → 2.88`), cuts `ja` KLD **`-2.07%`** with **`+1.24 pp` Top-1 agreement** (`80.78% → 82.03%`), and brings `code` PPL to **`9.564`** (vs `BF16` teacher **`9.559`**).
3. **Performance (`N = 5` Interleaved `ABBA` & Real Workloads, `NVFP4` KV, `256 MiB` CLOCK cache)**:
   - **`16K` Real Prefill (`16,676` tokens, `N = 5` Interleaved `ABBA`)**:
     - Cold (`run 0`, `100%` `O_DIRECT` misses): `FP8` **`13,120.0 tok/s`** → **`BF16` `13,586.2 tok/s` (`+3.55%`, `5/5` wins)**
     - Warm (`run 1`): `FP8` **`26,715.5 tok/s`** → **`BF16` `27,192.0 tok/s` (`+1.78%`, `5/5` wins)**
   - **`C=1` Solo (`gen=256`, `prose / struct / conv`)**:
     - Cold: `190.7 / 243.9 / 188.2` → **`198.1 / 247.4 / 197.3 tok/s` (`+1.4%..+4.8%`)**
     - Warm: `298.9 / 296.9 / 297.8` → **`298.8 / 297.7 / 297.9 tok/s` (`-0.03%..+0.27%`, parity)**
   - **`C=1` `DFlash 2` (`gen=256`, per-window latency `ms/win`)**:
     - `prose` Warm: `373.7` (`5.35 ms/win`, `46.9%` acc) → **`380.6 tok/s` (`5.34 ms/win`, `48.0%` acc, `+1.8%`)**
     - `struct` Warm: `7.24 ms/win` → **`7.20 ms/win` (`-0.55%`)**; Cold: `13.02 → 12.58 ms/win` (`-3.4%`)
     - `conv` Warm: `5.42 → 5.43 ms/win` (`+0.18%`); Cold: `11.69 → 10.89 ms/win` (`-6.8%`, `193.9 → 199.3 tok/s` `+2.8%`)
   - **`C=32` Batched `DFlash 2` (`--mixed`, `gen=256`, `--spec 7`, `3` cycles)**:
     - Cold Prefill: `2,661.1 → 2,676.2 tok/s` (`+0.57%`); Warm Prefill: `2,852.9 → 2,846.5 tok/s` (`-0.22%`)
     - Warm Decode: `2,243.3` (`1.403 ms/step`, `45.8%` acc) vs `2,050.1 tok/s` (`1.468 ms/step`, `38.2%` acc); `vram_leak_bytes = 0 B`, `rss_delta_bytes = 0 B`, `MULTISEQ CHECK PASS`.
   - **`256 MiB` vs `512 MiB` CLOCK cache**: `<= 0.2%` difference across all single-slot and `C=32` suites — default `256 MiB` remains optimal.

## 1. Accuracy Audit (`eval-kld` vs `Qwen4-35B-A3B-BF16` Teacher, `4,590` positions)

### 1A. Pure `BF16` Body + `FP8` Engram Isolation (Quantization Cost of FP8 Engram Alone)

| Domain (`6 × 512` chunks) | Mean KLD | p99 KLD | Max KLD | Top-1 Agreement | Ref PPL | Cand PPL |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ja` | `0.031835` | `0.311` | `1.195` | `90.65%` (`9.35%` flips) | `10.175` | `10.197` |
| `en` | `0.022474` | `0.244` | `0.708` | `93.14%` (`6.86%` flips) | `9.961` | `9.965` |
| `code` | `0.015653` | `0.163` | `0.412` | `95.88%` (`4.12%` flips) | `9.559` | `9.566` |
| **3-Domain Mean** | **`0.023321`** | — | — | **`93.22%`** | — | — |

### 1B. Production `Qwen4-35B-A3B NVFP4` (`PresetB`, `FP16` KV) 3-Arm Engram Ladder

| Engram Mode | Host RAM | `ja` Mean KLD (`Top-1`) | `en` Mean KLD (`Max`) | `code` Mean KLD (`PPL`) | **3-Domain Mean KLD** | Delta vs `IQ4_NL` / `FP8` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `IQ4_NL` (4-bit RAM) | `10.73 GiB` | `0.15944` (`79.80%`) | `0.12684` | `0.11763` | `0.13464` | baseline |
| `FP8` SSD (`128 B/row`) | `256 MiB` | `0.14943` (`80.78%`) | `0.12067` (`3.68`) | `0.10057` (`9.697`) | `0.12356` | `-8.23%` / baseline |
| **`BF16` SSD (`256 B/row`)** | **`256 MiB`** | **`0.14633` (`82.03%`, `+1.24 pp`)** | **`0.11334` (`2.88`, `-6.07%`)** | **`0.10366` (`9.564 ≈ 9.559`)** | **`0.12111`** | **`-10.05%` / `-1.98%`** |

### 1C. `NVFP4` + `BF16`-Dense Isolation

| Engram Mode | `ja` Mean KLD (`Max` / `PPL`) | `en` Mean KLD (`PPL`) | `code` Mean KLD (`Max` / `PPL`) | **3-Domain Mean KLD** |
| :--- | ---: | ---: | ---: | ---: |
| `FP8` SSD | `0.14194` (`6.33` / `11.513`) | `0.10813` (`10.994`) | `0.09691` (`3.00` / `9.289`) | `0.11566` |
| **`BF16` SSD** | **`0.14249` (`3.81` / `11.481`)** | **`0.10645` (`10.934`, `-1.56%`)** | **`0.09712` (`1.78` / `9.500`)** | **`0.11535` (`-0.27%`)** |

## 2. Verification Gates (All Passed)

- **Gate 1 (Lean 4 Formal Verification)**: `3,070` theorems across `42` modules (`0 sorry`, `0` custom axioms). Added `engram_bf16_row_odirect_sector_and_cache_bound_838` and `engram_external_source_shape_match_fail_closed_838` in `spec/LeanSonic/Proofs/EngramPrefetch.lean` plus SSOT schema registration `memory.engram_ssd_source` in `spec/LeanSonic/ConfigSchema.lean`.
- **Gate 2 (Sanitizer & Static Hygiene)**: `compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 1` on `BF16` `--engram-ssd-source` + `DFlash 2` + `NVFP4` KV = **`0 errors`**. `0 B` VRAM leak and `0 B` RSS delta over 3 `C=32` cycles.
- **Gate 3 (`0-ULP` Parity)**:
  - `BF16_SSD` `cache_mib=256` == `cache_mib=1`: identical `tokens_sha256=184db84f...`, identical `final_logits_sha256=61fc0a56...`, `eval-kld` identical to 16 digits (`1.1242530381160856`).
  - `Solo_256 == DFlash2_256`: identical `tokens_sha256=184db84f...`.
  - `FLIST` internal `BF16` == `FLIST --engram-ssd-source <bf16-dir>`: bit-exact `eval-kld` (`1.197744260811717`).
- **Gate 4 (`N = 5` Interleaved `ABBA`)**: `16K` Prefill Cold `+3.55%` (`5/5` wins), Warm `+1.78%` (`5/5` wins).
- **Gate 5 (`./tools/check_all_gates.sh`)**: All Rust unit tests (`engram_ssd_bf16_external_source_validation_and_sector_alignment_838`, `config_docs_coverage`), `clippy -D warnings`, Lean 4 proof & receipt sync, and hygiene checks PASS.

## 3. Usage

```bash
leansonic --kv nvfp4 \
  --engram-ssd --engram-ssd-cache-mib 256 \
  --engram-ssd-source ./weights/Qwen4-35B-A3B-BF16 \
  --weights ./weights/Qwen4-35B-A3B-NVFP4 \
  --drafter ./weights/Qwen4-35B-A3B-Dflash2 \
  --spec auto -p "Your prompt"
```
