# Independent Red-Team Surprise Audit (`#602`) — `v2.19.1`–`v2.21.0+` (`#584`–`#598`, `main @ 9ebd721`)

- **Audit Date (UTC)**: `2026-12-08`
- **Target Scope**: `v2.19.1`–`v2.21.0+` (`main @ 9ebd721`, covering `#584`, `#585`, `#587`, `#588`, `#591`, `#595`, `#596`, `#597`, `#598`)
- **Hardware**:
  - `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`, `110` SMs, `72 GB`)
  - `NVIDIA GeForce RTX 5070 Ti` (`sm_120a`, `70` SMs, `16 GB`)
- **Result**: **ALL PILLARS (A, B, C) PASSED — `0` bugs, `0` memory errors, `0` regressions, `100%` Cross-SKU token parity.**

---

## Pillar A — Long-Context Non-Standard Depth Audit (`128K` & `256K`, `--kv nvfp4`)

| Context Length | Depths Tested | KV Mode | Result | Prefill Throughput | Non-Finite / Repeat Loops |
|---:|---|---|---|---:|---|
| **`128K` (`131,072` tok)** | `7%`, `33%`, `67%`, `91%` | `--kv nvfp4` | **`4/4 HIT` (`100%`)** (`CYPRESS-526`, `ALDER-760`, `MAPLE-167`, `MAPLE-383`) | `20,430.8–20,592.0 tok/s` | `0` / `0` |
| **`256K` (`262,144` tok)** | `7%`, `91%` | `--kv nvfp4` | **`2/2 HIT` (`100%`)** (`CYPRESS-889`, `MAPLE-746`) | `18,038.5–18,089.3 tok/s` | `0` / `0` |

- Sticky `</think>` + `ScriptGuard` (`#585`) & SALT (`#588`) unit/HTTP/SSE soak tests verified in workspace suite (`0` unclosed tags, `0` script leakage, `0` repeat loops).

---

## Pillar B — Multi-Feature Combo Audit (`0-ULP` + `compute-sanitizer --tool memcheck --padding 65536`)

| Combo | Features Exercised | Parity / Accuracy | `memcheck --padding 65536` |
|---|---|---|---|
| **Combo 1 (`Qwen4-35B-A3B` Concurrent)** | `C = 16` Batched `DFlash 2` × `65K` FR-Spec Ring (`#595`) × `8192`-Row Chunked Prefill Yield (`#596`) × `SALT` (`#588`) | **`16/16` slots `logits_0ulp=true`**, `tokens_sha256=6845875c...` (`MULTISEQ CHECK PASS`) | **`0 errors`** |
| **Combo 2 (`Qwen4-35B-A3B` GDN × MoE × StateTier × MTP)** | `GDN Conv PDL` (`#597`) × `MoE r2+PDL` (`#595`) × `StateTier` `16` Park→Restore cycles (`FP16 KV` INT8 + `--kv nvfp4` `ExactFp32` failsafe) × `MTP 1207` | `fp32_self_kld=0.00000000`, **`ΔKLD=0.0566 < 0.08`**, `top1_match=true`, `MTP 1207` `tokens_sha256=6845875c...` (`0-ULP == C=16 DFlash 2`) | **`0 errors`** |
| **Combo 3 (`Qwen3.8-Flash-Next` & `Inkling-2-Mini`)** | `Qwen3.8-Flash-Next` (`H = 2560` Wide GEMM `#598`, `FLIST 3.5 bpw`) & `Inkling-2-Mini` (`24/24` Resident / `20/24` Spilled) | `100% 0-ULP` (`tokens_sha256` exact) | **`0 errors`** (both models) |

---

## Pillar C — Cross-SKU `16 GB` (`RTX 5070 Ti`) vs `72 GB` (`RTX PRO 5000`) `0-ULP` Parity & Speed Floor

| Model / Tier | `RTX 5070 Ti 16 GB` | `RTX PRO 5000 72 GB` | Token Parity (`SHA-256`) | Speed Floor (`>= 160 tok/s`) |
|---|---|---|---|---|
| **`Qwen4-35B-A3B` FLIST `3.0 bpw`** | **`40/40 VRAM` Zero-Spill** (`14.73 / 15.47 GiB`), **`162.8 tok/s`** (`N = 3`: `162.8 / 162.8 / 162.8`) | `40/40 VRAM` (`17.01 / 71.12 GiB`), `194.1 tok/s` | **`100% 0-ULP` EXACT** (`8ff81e44...`) | **PASS** (`162.8 >= 160 tok/s`, `0` PCIe spill) |
| **`Inkling-2-Mini`** | `20/24 VRAM + 4 Spilled` (`15.42 / 15.47 GiB`), `86.1 tok/s` | `24/24 VRAM` (`17.06 / 71.12 GiB`), `221.0 tok/s` | **`100% 0-ULP` EXACT** (`ae4d1bd1...`) | — |
