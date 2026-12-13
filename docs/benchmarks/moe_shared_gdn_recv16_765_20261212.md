# Issue `#765`: Dual-Stream Shared-Expert Overlap + Epilogue Join & `sm_120` GDN `REC_V = 16` Audit

- **Date:** `2026-12-12`
- **Scope:** NVIDIA Blackwell (`sm_120a` / `sm_121a`), `Qwen4-35B-A3B` & `Qwen3.8-Flash-Next`
- **Clean-Room Inspirations:**
  - Track 1: `Lesilva/quasar` (`Apache-2.0`, `0050` / `4ba7d4d87` / `3dbbbf037`) — **KEEP**
  - Track 2: `kindlingai/tessera` (`MIT`, `PR #3001`) — **REVERT** (existing `96`-CTA `1`-wave Chunk-64 WY strictly faster by `+0.50%` to `+3.52%`)

---

## 1. Track 1 — Dual-Stream Shared-Expert Overlap + Fused `down_reduce` Epilogue (`KEEP`)

LeanSonic's `Qwen4` `q4_moe_{nvfp4,fp8,bf16}_down_reduce` and `q4_vf_moe_reduce8_shared` kernels already fuse `branch_out = fmaf(sigmoid(sh_gate), sh_out, routed_total)` in-epilogue with zero extra HBM round-trip. However, `shared_gate_up_swiglu` (`3.7–3.8 us/L`) and `shared_down_proj` (`3.5–3.9 us/L`) previously executed serially on `compute_stream` prior to Routed MoE (`router` + `1`-CTA `moe_router_top8` + `moe_up`).

**Implementation:** Added a dedicated non-blocking `sh_stream` + `ev_sh_fork` / `ev_sh_join` CUDA Graph capture-safe fork/join in `Qwen4GpuEngine` (`decode.rs`, `qwen4_mtp.rs`, `multiseq.rs`), overlapping Shared Expert execution with Routed MoE and joining strictly before `down_reduce` / `vf_moe_reduce8_shared` (excluding `FLIST 3.0 bpw` Solo where concurrent SMEM/L1 contention was `-0.22%`).

### `N = 5` Interleaved ABBA — `RTX PRO 5000 72 GB` (`sm_120a`, `Qwen4-35B-A3B` Official NVFP4, `--kv nvfp4`)

| Workload | Baseline (`ov=0`) Median | Track 1 (`ov=1`) Median | Delta | ABBA Wins | `0-ULP` Parity |
|---|---:|---:|---:|:---:|:---:|
| **`C = 1` Solo (`g=256`)** | `279.5 tok/s` (`3.578 ms/tok`) | **`295.3 tok/s` (`3.386 ms/tok`)** | **`+5.65%` (`-0.192 ms/tok`)** | **`5/5`** | **100% SHA-256** |
| **`C = 1` DFlash 2 `struct` (`spec=15`, `g=256`)** | `657.2 tok/s` (`7.213 ms/win`) | **`660.3 tok/s` (`7.180 ms/win`)** | **`+0.47%` (`-0.033 ms/win`)** | **`5/5`** | **100% SHA-256 (`202/306`)** |
| **`C = 16` Multi-Seq (`g=64`)** | `1,221.1 tok/s` (`76.3 /slot`) | **`1,221.9 tok/s` (`76.4 /slot`)** | **`+0.07%` (non-reg)** | `3/5` | **16/16 `0-ULP`** |
| **`C = 1` FLIST `3.0 bpw` Solo (`g=256`, guarded off)** | `195.3 tok/s` | `195.3 tok/s` (bypassed) | `0.00%` | — | **100% SHA-256** |

### `N = 5` Interleaved ABBA — `RTX 5070 Ti 16 GB` (`sm_120a`, `26/40` VRAM + `14/40` HostPinned Bevy, `0 OOM`)

| Workload | VRAM | Baseline (`ov=0`) Median | Track 1 (`ov=1`) Median | Delta | ABBA Wins | `0-ULP` Parity |
|---|---:|---:|---:|---:|:---:|:---:|
| **`C = 1` Solo (`g=128`)** | `13.63 / 15.47 GiB` | `171.25 tok/s` (`5.84 ms/tok`) | **`172.30 tok/s` (`5.80 ms/tok`)** | **`+0.61%`** | **`5/5`** | **100% SHA-256** |

### Additional `0-ULP` Bit-Exact Parity Checks (`RTX PRO 5000 72 GB`)
- `C = 1` DFlash 2 `conv` (`spec=15`): `tokens_sha256=e04910ac2423cac3...`, `final_logits_sha256=715fa356c57c1e19...`, `accepted=61/127` (**100% 0-ULP**)
- `C = 1` DFlash 2 `prose` (`spec=15`): `tokens_sha256=333007a014460c19...`, `final_logits_sha256=f13a40533a6f381f...`, `accepted=56/141` (**100% 0-ULP**)
- `16K` Cold Prefill (`--kv int8` & `--kv nvfp4`): **100% 0-ULP** (`d02dc852628803e3...`, `50feb7f029eb6d92...`)

---

## 2. Track 2 — `sm_120` GDN Recurrent Prefill `REC_V = 16` / `32` Audit (`REVERT`)

Clean-room `REC_V = 16` (`2` warps, `256` CTAs on `Qwen4` / `384` CTAs on `Qwen3.8`) and `REC_V = 32` (`4` warps, `128` / `192` CTAs) prototypes achieved `100% 0-ULP` SHA-256 parity across all 4 workloads, but consistently trailed LeanSonic's existing `96`-CTA (`1`-wave on `110` SMs) Chunk-64 WY Tensor Core kernels due to `2.67x–4.0x` L2 chunk-matrix (`W/Qd/Ket/M`) read amplification:

| Workload (`RTX PRO 5000 72 GB`) | Baseline (`REC_V=48/64`) | `REC_V=32` | `REC_V=16` | Decision |
|---|---:|---:|---:|:---:|
| `Qwen4` Official NVFP4 `16K` (FP16 WY) | **`579.70 ms` (`28,262.9 tok/s`)** | `583.05 ms` (`-0.57%`) | `600.88 ms` (`-3.52%`) | **REVERT** |
| `Qwen4` FLIST `3.0 bpw` `16K` (FP8 WY) | **`984.39 ms` (`16,643.8 tok/s`)** | `987.59 ms` (`-0.32%`) | `989.31 ms` (`-0.50%`) | **REVERT** |
| `Qwen4` Official NVFP4 `64K` (FP16 WY) | **`2,482.03 ms` (`26,404.2 tok/s`)** | `2,479.32 ms` (flat) | `2,547.50 ms` (`-2.57%`) | **REVERT** |
| `Qwen3.8` FLIST `3.5 bpw` `16K` | **`2,080.60 ms` (`7,874.6 tok/s`)** | `2,089.93 ms` (`-0.45%`) | `2,104.61 ms` (`-1.15%`) | **REVERT** |

---

## 3. Verification Gates
- **Gate 1 (Lean 4):** `q4_sh_overlap_event_order_race_free_765` & `gdn_recv_tile_partition_bounds_765` in `spec/LeanSonic/Proofs/Qwen4Dflash2Qsa.lean`; `2,970` theorems across `42` modules (`0 sorry`, `0` custom axioms, `leanchecker` + `con-ron --verified` PASS).
- **Gate 2 (SASS & Sanitizer):** `ci/audit_sass.py` PASS on `sm_120a` & `sm_121a` (`STACK: 0`, `0` `CALL.REL.NOINC`, `0` odd UR `LDGSTS`); `compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77` `0 errors` (Solo + DFlash 2); `--tool synccheck` `0 errors` (Solo CUDA Graph).
- **Gate 3–5:** `100% 0-ULP` across Solo, DFlash 2 (`struct`/`conv`/`prose`), `C = 16` Multi-Seq, `16K` Prefill (`INT8`/`NVFP4`), and `RTX 5070 Ti 16 GB` (`0 OOM`); `./tools/check_all_gates.sh` PASS.
