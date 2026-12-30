# Qwen4-35B-A3B 16 GB Spilled-MoE Multi-Slot Speculative Verify Fix & Reserve Receipt (`#1660`)

- **Date**: `2026-12-30`
- **Issue**: [`#1660`](https://github.com/tjm8874/LeanSonic/issues/1660)
- **Hardware**: Consumer Blackwell `NVIDIA GeForce RTX 5070 Ti (16 GB)` (`sm_120a`, `15.47 GiB` usable VRAM)
- **Model**: `/models/canonical/qwen4-35b-a3b-nvfp4` + `/models/canonical/qwen4-35b-a3b-dflash2` (`5L DFlash-2`)
- **Lean 4 Proofs**: [`spec/LeanSonic/Proofs/Qwen4SpilledMultiseqVerify1660.lean`](../../spec/LeanSonic/Proofs/Qwen4SpilledMultiseqVerify1660.lean) (`12,916` theorems / `229` modules, `0 sorry`, `0` custom axioms, `0` faithfulness violations, `11` modularity warnings, Critical Domain `100.0%` all 4 axes / `0` magic, Aeneas `11/11` PASS)

---

## 1. Root-Cause Diagnosis & Formal Fixes

1. **`d_logits_c4` Out-of-Bounds Global Write (`CUDA error 700` at `q4_q8_gemv_b8`)**:
   - On 16 GB spilled MoE (`spilled_layers > 0`), `cert_head` is `None` (`-1.15 GiB` VRAM saved) and `init_slots(16)` allocates `d_logits_c4` for `16 * 248,320 * 4 = 15,892,480` bytes (`16` rows).
   - Legacy `!used_cert` fallback in `verify_batch_slots` launched `lm_head_launch` (`q4_q8_gemv_b8`) with `sub = (b - off).min(32)` (`31,784,960` bytes), writing `16` full vocabulary rows past `d_logits_c4`.
   - Fixed via Lean-verified `ms_lm_head_chunk_rows_1660_ir(b, off, logits_byte_len)` (`sub * 993,280 <= logits_byte_len`, `1 <= sub <= 32`, `off += sub`).
2. **Unified `pf_scratch` Non-Compact & Capacity Reallocation + Graph Invalidation (`ensure_verify_pf_scratch_1660`)**:
   - Short 16 GB prefills (`3..=128` tokens) leave `pf_scratch` in `nvfp4_compact_16gb` (`BF16` HC) mode without releasing at prefill exit, while `> 128`-token prefills set `pf_scratch = None`.
   - Unified all 9 speculative verify / MTP commit sites onto `ms_verify_pf_scratch_needs_realloc_1660_ir` with automatic `invalidate_pf_scratch_graphs_1660()`.
3. **Spilled Verify CUDA Graph Capture Guard & Unified Bevy Router Prefetch/Exec (`1 <= b <= 64`)**:
   - Guarded `verify_batch_slots` graph capture with `ms_verify_graph_capture_allowed_1660_ir` (`spilled_layers == 0`), unified `prefetch_bevy_router_async` and `run_spilled_nvfp4_moe_bevy` onto `ms_bevy_verify_eligible_1660_ir` (`1 <= b <= 64`), and right-sized `Q4MsVerifySnap` to `64` rows when `spilled_layers > 0` (`-324 MiB` VRAM) with `ms_spilled_cap_k_draft_1660_ir` (`C * (1 + k) <= 64`).
4. **Multi-Slot & Drafter-Aware 16 GB NVFP4 MoE Reserve (`q4_16gb_moe_reserve_bytes_1660_ir`)**:
   - Preserves exact `1,536 MiB` at `C = 1` (`27/40` VRAM MoE layers + `41 slots/layer × 13 layers` Bevy cache) and automatically reserves `3,168 MiB` at `C = 16, ctx = 2048, kv = nvfp4` (`24/40` VRAM MoE layers + `15` extra slots + `DFlash-2` + `Q4MsVerifySnap(64)` + `31 slots/layer × 16 layers` Bevy cache) with **zero manual `LEANSONIC_VRAM_BUDGET_MIB` flags**.

---

## 2. Exact-Size `compute-sanitizer` Receipt (`--padding 65536 --error-exitcode 77`)

| Mode | Command / Env | Buffer Allocation | `0-ULP` vs `32`-Row Oracle | Sanitizer Result |
| :--- | :--- | ---: | :---: | :---: |
| **Green (Verified Fix)** | `compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77` on `memcheck_1660_spilled_16slot_logits_chunking` | `15,892,480 B` (`16` rows, `b = 32` chunked `16 + 16`) | **`EXACT` (`32/32` IDs)** | **`0 errors` (`rc = 0`)** |
| **Red Control (Planted Legacy Fault)** | `PLANT_FAULT_1660=1` (`sub = (b - off).min(32)`) | `15,892,480 B` (`16` rows, `b = 32` unchunked) | Crash (`CUDA error 719`) | **`778 OOB errors` (`rc = 77`)** |

---

## 3. Out-of-the-Box Physical `RTX 5070 Ti (16 GB)` Parity & Throughput

All runs executed with **zero `LEANSONIC_VRAM_BUDGET_MIB` overrides** (`LEANSONIC_KV=nvfp4`):

| Workload (`RTX 5070 Ti 16 GB`) | Auto Residency & Bevy Pool | `0-ULP` Parity (`first_diff` / `logits_0ulp`) | Steady Decode Throughput | 4-Cycle Leak (`VRAM` / `RSS`) |
| :--- | :--- | :---: | ---: | :---: |
| **`C = 16, spec = 7` (`--mixed`, `ctx = 2048`, `gen = 32`)** | `24/40 VRAM + 16/40 HostPinned`, `31 slots/layer × 16` (`837.0 MiB`) | **`16/16` `None` / `true` (`MULTISEQ CHECK PASS`)** | `143.4 tok/s` (cold cyc 1) | — |
| **`C = 16, spec = 7` (`--mixed`, `ctx = 2048`, `gen = 64`, `4` cycles)** | `24/40 VRAM + 16/40 HostPinned`, `31 slots/layer × 16` (`837.0 MiB`) | `0` CUDA / OOM errors across all `4` cycles | **`219.2 tok/s` (`13.7 tok/s/slot`)** (`46.0%` accept) | **`0 B` / `0 B`** |
| **`C = 1, spec = 7` (`--mixed` short `56..97`-tok prompts, `gen = 32`)** | `27/40 VRAM + 13/40 HostPinned`, `41 slots/layer × 13` (`899.4 MiB`) | **`4/4` `None` / `true` (`MULTISEQ CHECK PASS`)** | `138.6 tok/s` (short `32`-tok burst) | — |

---

## 4. Repro Commands

```bash
# 1. Exact-size compute-sanitizer green + planted-fault red control
compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77 \
  ./target/release/deps/leansonic_core-* --ignored --exact \
  qwen4_gpu::tests_memcheck_1660::memcheck_1660_spilled_16slot_logits_chunking

# 2. Out-of-the-box 16 GB C=16 DFlash-2 0-ULP parity & 4-cycle throughput
LEANSONIC_KV=nvfp4 ./target/release/leansonic multiseq \
  --weights /models/canonical/qwen4-35b-a3b-nvfp4 --mixed --seqs 16 --spec 7 --ctx 2048 --gen 32
LEANSONIC_KV=nvfp4 ./target/release/leansonic multiseq \
  --weights /models/canonical/qwen4-35b-a3b-nvfp4 --mixed --seqs 16 --spec 7 --ctx 2048 --gen 64 --cycles 4 --no-check
```
