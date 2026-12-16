# Issue #967 — Blackwell `CU_MEM_ALLOCATION_COMP_GENERIC` (L2-ROP Lossless VMM Compression) Probe & Empirical Verdict

- **Date**: 2026-12-16
- **Implementation**:
  - Lean 4 SSOT + `LowRustIR`: `selectVmmCompressionType967`, `select_vmm_compression_type_967_ir`, `vmm_compression_fail_closed_967`, `vmm_compression_granularity_conservation_967`, `vmm_compression_abi_offset_967` (`spec/LeanSonic/Proofs/VramAdmission.lean`, `spec/LeanSonic/Emit.lean`, `crates/leansonic-core/src/generated_low_ir.rs`)
  - CUDA Driver API FFI: `crates/leansonic-core/src/cuda_ffi.rs` (`CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED = 107`, `cuMemGetAllocationPropertiesFromHandle`, opt-in `LEANSONIC_VMM_COMP_GENERIC=0|1`, granted-vs-requested granule telemetry)
- **Default Policy Verdict**: **Keep opt-in (`LEANSONIC_VMM_COMP_GENERIC=0` default)**. Hardware generic compression is verified operational across all 4 Blackwell SKUs with `0-ULP` parity and `0 errors` under `compute-sanitizer`, and delivers `+100%–177%` synthetic low-entropy bandwidth, **but yields `0.00%` to `-1.09%` on real `Qwen4-35B-A3B` 16K/64K Sparse QSA KV workloads** due to high real-world KV entropy and small Top-512 active read working sets.

---

## 1. Critical `<cuda.h>` Attribute Correction & 4-GPU Blackwell Driver Probe

Empirical inspection of CUDA 13.0 `/usr/local/cuda/include/cuda.h:836` established that:
- `CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED = 107` (not `131`).
- `CU_MEM_ALLOCATION_COMP_GENERIC = 1` at `CUmemAllocationProp.alloc_flags.compression_type` nested byte offset `24` (`24 + 0`).

Probed on all 4 Blackwell GPUs (Driver `595.99.02`, single-GPU `requested_handle_types = 0`):

| GPU | `attr 107` (`GENERIC_COMP`) | Base Granule (`comp=0`) | Compressed Granule (`comp=1`) | `cuMemGetAllocationPropertiesFromHandle` Granted |
|---|---:|---:|---:|---:|
| **RTX PRO 5000 72GB** (`sm_120`) | `1` (supported) | `2,097,152 B` (2 MiB) | `2,097,152 B` (2 MiB) | `1` (`COMP_GENERIC` granted) |
| **RTX PRO 4500 32GB** (`sm_120`) | `1` (supported) | `2,097,152 B` (2 MiB) | `2,097,152 B` (2 MiB) | `1` (`COMP_GENERIC` granted) |
| **RTX 5070 Ti 16GB** (`sm_120`) | `1` (supported) | `2,097,152 B` (2 MiB) | `2,097,152 B` (2 MiB) | `1` (`COMP_GENERIC` granted) |
| **RTX 5060 Ti 16GB** (`sm_120`) | `1` (supported) | `2,097,152 B` (2 MiB) | `2,097,152 B` (2 MiB) | `1` (`COMP_GENERIC` granted) |

---

## 2. Synthetic Cold-L2 256 MiB Bandwidth Probe (Upper Bound on Compressible vs Incompressible Data)

| GPU | Payload Pattern | Write Δ (`comp=1` vs `comp=0`) | Read Δ (`comp=1` vs `comp=0`) |
|---|---|---:|---:|
| **RTX PRO 5000 72GB** | Low-entropy `INT8_KV_like` | **+112.2%** (`2,782 GB/s`) | **+177.5%** (`3,750 GB/s`) |
| **RTX PRO 5000 72GB** | Dense `FP16_KV_like` | `+0.5%` | `-0.5%` |
| **RTX PRO 5000 72GB** | High-entropy random | `-0.3%` | `-0.0%` |
| **RTX PRO 4500 32GB** | Low-entropy `INT8_KV_like` | **+99.9%** (`1,722 GB/s`) | **+130.8%** (`2,002 GB/s`) |
| **RTX PRO 4500 32GB** | Dense `FP16_KV_like` | `-0.0%` | `+0.1%` |
| **RTX PRO 4500 32GB** | High-entropy random | `+0.6%` | `-3.1%` |

---

## 3. Real `Qwen4-35B-A3B` Interleaved ABBA (`N = 6`, `RTX PRO 5000 72GB`, `LEANSONIC_VMM_COW_KV=1`)

Each arm ran 3 interleaved `A-B-B-A` pairs (`6` measured runs per arm; `4` inner repetitions per run, discarding `run 0` warmup, taking median of `runs 1..3`) with `prefill_logits_sha256` and `final_logits_sha256` verified `0-ULP` identical on every run:

| KV Mode | Context | Prefill `comp=0` → `comp=1` (tok/s) | Prefill Δ | Decode `comp=0` → `comp=1` (tok/s) | Decode Δ | `0-ULP` SHA-256 |
|---|---:|---:|---:|---:|---:|---|
| `--kv int8` | `16,384` | `27,316.3 → 27,260.5` | -0.20% | `259.65 → 259.40` | -0.10% | PASS |
| `--kv nvfp4` | `16,384` | `27,684.3 → 27,683.9` | -0.00% | `278.60 → 278.10` | -0.18% | PASS |
| `--kv fp16` | `16,384` | `25,328.8 → 25,326.4` | -0.01% | `262.35 → 262.70` | +0.13% | PASS |
| `--kv int8` | `65,536` | `25,143.2 → 25,132.6` | -0.04% | `250.95 → 250.90` | -0.02% | PASS |
| `--kv nvfp4` | `65,536` | `25,572.2 → 25,569.7` | -0.01% | `262.10 → 262.15` | +0.02% | PASS |
| `--kv fp16` | `65,536` | `23,184.3 → 23,177.7` | -0.03% | `252.00 → 249.25` | **-1.09%** | PASS |

---

## 4. Gate 3 & Memory Safety Verification

- `vmm_generic_compression_ssot_fail_closed_and_abi_offset_967`: Exhaustive 32-case truth table over Lean-emitted `select_vmm_compression_type_967_ir` + `offset_of!(CUmemAllocationProp, alloc_flags) + offset_of!(CUmemAllocFlags, compression_type) == 24` -> PASS.
- `vmm_cow_gpu_share_privatize_drop_and_vram_savings_808` (`LEANSONIC_VMM_COMP_GENERIC=1`, `RTX PRO 4500`, `compute-sanitizer --tool memcheck --padding 65536`): PASS, `0 errors`, `0 B` VRAM leak.
- `vmm_generic_compression_gpu_grant_telemetry_and_0ulp_967` (`LEANSONIC_VMM_COMP_GENERIC=1`, `RTX PRO 4500`, `compute-sanitizer --tool memcheck --padding 65536`): PASS (`attr 107 == 1`, `2/2` hardware-granted compressed granules, `0-ULP` round-trip, `0 errors`, `0 B` VRAM leak).

## 5. Conclusion

Per `#967`'s evidence-first falsification protocol, `CU_MEM_ALLOCATION_COMP_GENERIC` is kept **opt-in** (`LEANSONIC_VMM_COMP_GENERIC=1`, default `0`) rather than default-on: real Qwen4 KV workloads exhibit high entropy and small Top-512 sparse decode reads, showing zero net speedup (`-0.20%..+0.13%` on `int8`/`nvfp4`, `-1.09%` decode regression on `64K fp16`). Opt-in infrastructure, Lean 4 SSOT fail-closed selector, and driver grant telemetry remain available for future dense/low-entropy VMM arenas.
