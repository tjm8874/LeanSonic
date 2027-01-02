# `Agnes-3.1-Flash-NVFP4` Native Blackwell Support & Dual-GPU Benchmark Receipt (`2027-01-02`)

## Summary

Adds native LeanSonic support for **`IteraCompute/Agnes-3.1-Flash-NVFP4`** (`Apache-2.0`, `48`-layer `agnes_moe` / `qwen4_exp` hybrid `36` GDN + `12` QSA + `256`-expert Top-`8` MoE + Layer-1 `FP8-E4M3` `19.07 GiB` Host-RAM PLE/Engram + bundled native `1`-layer `mtp.layers.0` drafter) backed by **Lean 4 SSOT formal proofs** (`spec/LeanSonic/Proofs/Agnes31FlashSupport.lean`, **`13,854` theorems / `255` modules**, `0 sorry`, `0` custom axioms, `135/135` spec-mutation kills, Critical Domain `100.0%` verified / `0` unverified magic literals).

### Key Technical Additions
1. **Lean 4 SSOT (`Agnes31FlashSupport.lean`)**: Formally proves `48 = 36 + 12` GDN/QSA partition invariants, disjoint multi-slot `d_slot_ptrs` row layouts (`121` rows / QSA base `61` for `40L`; `145` rows / QSA base `73` for `48L`), speculative rollback `rb_meta_u64` layouts (`240` for `40L`; `284` for `48L`), and `compressed-tensors` `NVFP4` (`group_size = 16`, `U8` E2M1x2 + `F8_E4M3` block scale + reciprocal `F32` `weight_global_scale`) byte-length exactness, emitting `AGNES31_*_SSOT` constants and 6 `LowRustIR` guards.
2. **Zero-ABI-Break `40L`/`48L` CUDA & Rust Generalization**: Parameterizes `q4_vf_ple_gate_conv_batch`, `q4_rb_conv_qsa_all`, `q4_ms_gdn_ssm_commit_all(_persist)`, `q4_ms_bcast_{small,ssm}_regions_884`, `q4_ms_qsa_idx_ring_commit_all`, linear layer scheduling (`build_q4_linear_schedule`), `Q4VerifySnap`, `Q4MsVerifySnap`, ragged prefill, and `Q4RECP01` checkpointing across `40L` (`Qwen4-35B-A3B`) and `48L` (`Agnes-3.1-Flash`) with `0` regressions on `Qwen4-35B-A3B`.
3. **Zero-Copy `compressed-tensors` `NVFP4` + Host-RAM Engram + Bundled Native MTP**:
   - Uploads 3D fused `gate_up_proj` (`[256, 1024, 1024]`) and `down_proj` (`[256, 2048, 256]`) directly to VRAM (`scale_2 = 1.0 / weight_global_scale`), dequantizes dense `compressed-tensors` projections into `PresetB-Q6Q8` (`1.563 GB/tok`) and `FP8` prefill planes with ordered async H2D synchronization (`0.0` max diff vs `compressed-tensors` reference).
   - Streams the `19.07 GiB` `128`-shard `FP8-E4M3` Layer-1 PLE/Engram table directly from Host RAM while evicting `26.55 GiB` of VRAM-weight OS page cache (`POSIX_FADV_DONTNEED`).
   - Skips incompatible `40L` `DFlash-2` auto-discovery on `48L` checkpoints and automatically loads the bundled `mtp.layers.0` native `1`-layer `NVFP4` speculative drafter (`~1.06 s` load, `100% 0-ULP` vs `--spec 0`).

---

## Verification Gates

| Gate | Result |
| :--- | :--- |
| **Lean 4 Formal Spec (`lake build` + `check_lean_axioms`)** | **`13,854` theorems / `255` modules**, `0 sorry`, `0` custom axioms, `135/135` spec-mutation kills |
| **Blackwell `sm_120a` / `sm_121a` SASS + `LDGSTS` + PTX Audit** | `0` stack spills, `0` `STL/LDL`, `0` odd-UR `LDGSTS`, `0` PTX clobber/sync violations |
| **`compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77`** | **`0 errors`** on `Agnes-3.1-Flash-NVFP4` Native MTP (`--spec 4`) & Multi-Slot `C=4` (`--spec 4`) |
| **`0-ULP` Bit-Exact Parity (`--spec 0` == `--spec auto` & `C=1` == `C=16`)** | **`100% 0-ULP`** (`tokens_sha256` & `final_logits_sha256` identical; `16/16` `MULTISEQ CHECK PASS` on both GPUs) |
| **`Qwen4-35B-A3B` Regression Check** | `40/40` resident, exact parity (`The capital of Japan is Tokyo.`) |

---

## Physical Dual-Blackwell Benchmark Results (`NVFP4` KV, `PresetB-Q6Q8`, Host-RAM `19.07 GiB` Engram)

All runs below are **`48/48` layers 100% VRAM resident (`0` spilled layers)** with the **`19.07 GiB` `FP8-E4M3` Engram table resident in Host RAM**.

### 1. NVIDIA RTX PRO 4500 Blackwell (`32 GB` VRAM)

| Benchmark | Residency / VRAM | Throughput | Parity / Details |
| :--- | :--- | :--- | :--- |
| **16K Cold / Warm Prefill (`synth:16384`, `ctx=18432`)** | `48/48` VRAM (`24.16 / 31.37 GiB`) | **`17,334.2 tok/s`** cold / **`18,390.4 tok/s`** warm (`890.9 ms`) | `prefill_logits_sha256` `3/3` identical |
| **Solo `B=1` Decode (`gen=256`, Prose)** | `48/48` VRAM (`24.17 / 31.37 GiB`) | **`208.9 tok/s`** (`4.79 ms/tok`) | `tokens_sha256=3c510a6e...` |
| **Solo `B=1` Decode (`gen=256`, JSON Struct)** | `48/48` VRAM (`24.17 / 31.37 GiB`) | **`208.9 tok/s`** (`4.79 ms/tok`) | `tokens_sha256=d39ea46b...` |
| **Native MTP + Suffix (`--spec auto`, Prose)** | `48/48` + `1L NVFP4 MTP` | **`339.9 tok/s`** (`2.94 ms/tok`, `1.63×`) | **`100% 0-ULP`** (`2.74 tok/win`, `53.5%` acc) |
| **Native MTP + Suffix (`--spec auto`, JSON Struct)** | `48/48` + `1L NVFP4 MTP` | **`468.5 tok/s`** (`2.13 ms/tok`, `2.24×`) | **`100% 0-ULP`** (`4.05 tok/win`, `77.7%` acc) |
| **Multi-Slot `C=8` (`--mixed --seqs 8 --spec 4 --gen 64`)** | `48/48` VRAM (`24.15 / 31.37 GiB`) | **`700.9 tok/s`** (`87.6 tok/s/slot`) | **`8/8 0-ULP`** (`MULTISEQ CHECK PASS`) |
| **Multi-Slot `C=16` (`--mixed --seqs 16 --spec 4 --gen 64`)** | `48/48` VRAM (`24.15 / 31.37 GiB`) | **`1,123.4 tok/s`** (`70.2 tok/s/slot`) | **`16/16 0-ULP`** (`MULTISEQ CHECK PASS`) |

### 2. NVIDIA RTX PRO 5000 Blackwell (`72 GB` VRAM)

| Benchmark | Residency / VRAM | Throughput | Parity / Details |
| :--- | :--- | :--- | :--- |
| **16K Cold / Warm Prefill (`synth:16384`, `ctx=18432`)** | `48/48` VRAM (`26.21 / 71.12 GiB`) | **`21,865.6 tok/s`** cold / **`23,263.7 tok/s`** warm (`704.3 ms`) | `prefill_logits_sha256` `3/3` identical |
| **Solo `B=1` Decode (`gen=256`, Prose)** | `48/48` VRAM (`26.21 / 71.12 GiB`) | **`262.5 tok/s`** (`3.81 ms/tok`) | `tokens_sha256=f5d156e7...` |
| **Solo `B=1` Decode (`gen=256`, JSON Struct)** | `48/48` VRAM (`26.21 / 71.12 GiB`) | **`262.5 tok/s`** (`3.81 ms/tok`) | `tokens_sha256=c1bc37e0...` |
| **Native MTP + Suffix (`--spec auto`, Prose)** | `48/48` + `1L NVFP4 MTP` | **`376.3 tok/s`** (`2.66 ms/tok`, `1.43×`) | **`100% 0-ULP`** (`2.43 tok/win`, `56.6%` acc) |
| **Native MTP + Suffix (`--spec auto`, JSON Struct)** | `48/48` + `1L NVFP4 MTP` | **`596.3 tok/s`** (`1.68 ms/tok`, `2.27×`) | **`100% 0-ULP`** (`3.98 tok/win`, `77.0%` acc) |
| **Multi-Slot `C=16` (`--mixed --seqs 16 --spec 4 --gen 64`)** | `48/48` VRAM (`26.20 / 71.12 GiB`) | **`1,224.1 tok/s`** (`76.5 tok/s/slot`) | **`16/16 0-ULP`** (`MULTISEQ CHECK PASS`) |

---

## Reproduction Commands

```bash
# Unit tests (Lean SSOT layout IR, config detection, compressed-tensors NVFP4 dequant)
cargo test -p leansonic-core --test agnes31_flash_nvfp4

# 16K Cold/Warm Prefill
LEANSONIC_KV=nvfp4 LEANSONIC_CTX=18432 ./target/release/leansonic bench \
  --weights ./weights/agnes-3.1-flash-nvfp4 --tokens synth:16384 --gen 1 --spec 0 --repeat 3

# Native MTP + Suffix Speculative Decode (100% 0-ULP vs --spec 0)
LEANSONIC_KV=nvfp4 LEANSONIC_CTX=4096 ./target/release/leansonic bench \
  --weights ./weights/agnes-3.1-flash-nvfp4 \
  --tokens "chat:Output a JSON array of 60 user objects with id, name, email, role, and active fields." \
  --gen 256 --spec auto --repeat 3

# Multi-Slot C=16 with automatic 0-ULP parity check
LEANSONIC_KV=nvfp4 ./target/release/leansonic multiseq \
  --weights ./weights/agnes-3.1-flash-nvfp4 --mixed --seqs 16 --spec 4 --ctx 2048 --gen 64
```
