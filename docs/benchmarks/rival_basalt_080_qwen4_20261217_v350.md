# Rival Benchmark Showdown (`v3.5.0`) — `LeanSonic v3.5.0` (`8762712`) vs `Basalt v0.8.0` (`bb70ebecd4`) on `RTX PRO 4500 32 GB` & `RTX PRO 5000 72 GB` (`2026-12-17` UTC)

- **Measurement Date (UTC)**: `2026-12-17` (Fresh Dual-Workstation Blackwell re-measurement on `main @ 8762712` covering all **`27` PRs** since `v3.4.0`: `#1065`–`#1111`, highlighted by **PR `#1108` shared 8×128 Q6 tiles + adaptive tree verification**, `#1058`–`#1098` `0-ULP` serving/cache/NVMe breakthroughs, Plan A parallel self-hosted CI (`12m 25s → ~4m 10s`), `#1107` affine PTX stride audit, and **`6,605` Lean 4 theorems across `96` modules**).
- **Hardware**:
  - **NVIDIA RTX PRO 4500 32 GB Blackwell** (`sm_120a`, `82` SMs, `64 MiB` L2, Driver `595.112.07`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`)
  - **NVIDIA RTX PRO 5000 72 GB Blackwell** (`sm_120a`, `110` SMs, `96 MiB` L2, `300 W`, Driver `595.112.07`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`)
- **LeanSonic Target**: **`v3.5.0` (`8762712`, MIT)** — `Qwen4-35B-A3B` Official `NVFP4` (`MTP 1207` + `DFlash 2`, `PresetB-Q6Q8`, `100% 0-ULP` verified via `verify-parity` + `MULTISEQ CHECK PASS` + bit-exact `tokens_sha256` / `final_logits_sha256` match across `LEANSONIC_Q4_ADAPTIVE_Q6=0/1`; **`6,605` Lean 4 theorems across `96` modules**, `0 sorry`, `0` custom axioms, `0` modularity warnings, Critical Domain `100.0%` consts/fns/loops & `95.4%` Lean-guarded / `98.7%` verified decisions, `0` unverified magic literals).
- **Basalt Target**: **[`jesdga95/basalt`](https://github.com/jesdga95/basalt) `v0.8.0` (`bb70ebecd4`, latest official Linux x64 release, MIT)** — Official `Qwen4-35B-A3B-NVFP4.basalt` (`34.38 GB`, `--ple-io ram`, `--drafter dflash2` / `--spec 0`).
- **JSON Receipt**: [`rival_basalt_080_qwen4_20261217_v350.json`](./rival_basalt_080_qwen4_20261217_v350.json)

---

## 1. `RTX PRO 4500 32 GB Blackwell` Head-to-Head (`INT8` KV, `N = 5` Warm Median, PR `#1108` Opt-In)

| Workload (`Qwen4-35B-A3B`, `INT8` KV, `gen=256`) | `LeanSonic v3.5.0` (Default) | `LeanSonic v3.5.0` (`ADAPTIVE_Q6=1`) | `Basalt v0.8.0` (`bb70ebecd4`) | Winner & Fair Delta |
| :--- | ---: | ---: | ---: | :--- |
| **`C = 1` `DFlash 2` (`struct`) ★NEW** | `827.1` (`100.0%`) | **`878.6 tok/s`** (`95.2%`) | `826.3` (`97.4%`) | **LeanSonic `+6.2%` vs def · `+6.3%` vs Basalt WIN ★** |
| **`C = 1` `DFlash 2` (`prose`) ★NEW** | `358.3` (`53.5%`) | **`398.4 tok/s`** (`57.7%`) | `340.6` (`53.7%`) | **LeanSonic `+11.2%` vs def · `+17.0%` vs Basalt WIN ★** |
| **`C = 1` `DFlash 2` (`conv`) ★NEW** | `336.2` (`53.2%`) | **`387.4 tok/s`** (`62.8%`) | **`396.6`** (`63.1%`) | **LeanSonic `+15.2%` vs def** (Basalt gap cut **`18.0% → 2.3%`**) |
| **`C = 1` Solo (`conv / struct / prose`)** | **`244.0 / 243.5 / 244.3`** | `243.9 / 243.3 / 244.0` | `213.2 / 212.9 / 213.0` | **LeanSonic `+14.3%–+14.6%` vs Basalt (`3/3` WIN ★)** |

- **Verification (`RTX PRO 4500`, PR `#1108`)**:
  - `LEANSONIC_Q4_ADAPTIVE_Q6=0` vs `=1` produced **100% bit-exact identical SHA-256** (`prefill_logits_sha256=869cb2ec...`, `tokens_sha256=d88f5d65...`, `final_logits_sha256=b3058156...`).
  - `tools/qwen4_shared_q6_memcheck.cu` passed `compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77` with **`0 errors`**, and all **7/7** planted 16-byte output shifts (`q4_share_b1`, `q4_share_input`, `q4_share_output`, `q4_share_one`, `q4_share_many`, `q4_share_unpack`, `q4_reuse_plan`) exited with `rc=77`.
  - Expanded PTX `#1107` audit (`tools/audit_ptx_lean.py`) passed on `kernels/qwen4_sm120.cu`.
  - **Scoreboard (`RTX PRO 4500 32 GB`)**: **`5 / 6` cells WON** at `100% 0-ULP` and `+0 MiB` VRAM.

---

## 2. `RTX PRO 5000 72 GB Blackwell` Head-to-Head (`N = 5` Median, `2026-12-17`)

| Workload / Metric (`Qwen4-35B-A3B NVFP4`) | `LeanSonic v3.5.0` (`8762712`) | `Basalt v0.8.0` (`bb70ebecd4`) | Winner & Fair Delta |
| :--- | ---: | ---: | :--- |
| **`16K` Cold Prefill (`NVFP4` KV, `16,676` tok) ★RECORD** | **`29,760.2`** (`auto`, `+1.9%` vs `v3.4.0`) · `27,775.2` (`0-ULP` def, `+3.0%`) | `27,928.3` | **LeanSonic `auto` `+6.6%` NEW RECORD WIN ★** |
| **`64K` Cold Prefill (`NVFP4` KV, `65,828` tok) ★RECORD** | **`28,089.3`** (`auto`, `+1.3%` vs `v3.4.0`) · `26,185.2` (`0-ULP` def, `+1.8%`) | `26,980.9` | **LeanSonic `auto` `+4.1%` NEW RECORD WIN ★** |
| **`16K` Cold Prefill (`INT8` KV, `16,676` tok) ★RECORD** | **`28,523.9`** (`auto`) · `26,465.8` (`0-ULP` def) | `26,853.5` | **LeanSonic `auto` `+6.2%` NEW RECORD WIN ★** |
| **`64K` Cold Prefill (`INT8` KV, `65,828` tok)** | **`27,087.2`** (`auto`, cold `27,123.3`) · **`25,097.0`** (`0-ULP` def) | `24,711.1` | **LeanSonic `+1.6%` def `0-ULP` / `+9.6%` `auto` BOTH WIN ★** |
| **`C = 32` Batched `DFlash 2` (`INT8`, `pc=0` / `pc=6`) ★RECORD** | **`6,518.9`** (`pc=0` dec) · **`6,486.6` dec / `6,335.5` E2E** (`pc=6`, `96.1%`) | `4,563.6` (`pc=0`) / `5,266.3` (`pc=6`) | **LeanSonic `+20.3%` E2E (`+23.2%` dec) `pc=6` & `+42.8%` `pc=0` RECORD WIN ★** |
| **`C = 32` Batched `DFlash 2` (`NVFP4`, `pc=0` / `pc=6`)** | **`6,298.8`** (`pc=0` dec) · **`6,278.3` dec / `6,136.7` E2E** (`pc=6`, `93.2%`) | `4,447.3` (`pc=0`) / `5,341.6` (`pc=6`) | **LeanSonic `+14.9%` E2E (`+17.5%` dec) `pc=6` & `+41.6%` `pc=0` WIN ★** |
| **`C = 16` Batched `DFlash 2` (`INT8`, `pc=0` / `pc=6`) ★RECORD** | **`5,007.7`** (`pc=0` dec) · **`5,012.2` dec / `4,846.9` E2E** (`pc=6`, `96.1%`) | `4,082.2` (`pc=0`) / `4,600.5` (`pc=6`) | **LeanSonic `+5.4%` E2E (`+8.9%` dec) `pc=6` & `+22.7%` `pc=0` RECORD WIN ★** |
| **`C = 16` Batched `DFlash 2` (`NVFP4`, `pc=0` / `pc=6`)** | **`4,865.4`** (`pc=0` dec) · **`4,869.5` dec / `4,713.8` E2E** (`pc=6`, `93.2%`) | `3,978.4` (`pc=0`) / `4,653.2` (`pc=6`) | **LeanSonic `+1.3%` E2E (`+4.6%` dec) `pc=6` & `+22.3%` `pc=0` WIN ★** |
| **`C = 1` `DFlash 2` (`struct`, `INT8` KV)** | **`1,145.7`** (`auto`, `100.0%`) · **`1,099.1`** (`k=7`, `95.2%`) | `1,073.2` (`97.4%`) | **LeanSonic `+6.8%` (`auto`) / `+2.4%` (`k=7`) WIN ★** |
| **`C = 1` `DFlash 2` (`struct`, `NVFP4` KV)** | **`1,104.3`** (`k=7`, `96.5%`) · **`1,101.4`** (`auto`, `96.5%`) | `1,051.1` (`96.1%`) | **LeanSonic `+5.1%` WIN ★** |
| **`C = 1` `DFlash 2` (`prose`, `INT8` KV)** | **`452.9`** (`auto`) · **`450.9`** (`k=7`, `60.9%`) | `431.9` (`53.4%`) | **LeanSonic `+4.9%` WIN ★** |
| **`C = 1` `DFlash 2` (`prose`, `NVFP4` KV)** | `398.7` (`auto`) · `397.5` (`k=7`) | **`449.3`** (`56.9%`) | `Basalt v0.8.0` `+12.7%` |
| **`C = 1` `DFlash 2` (`conv`, `NVFP4` / `INT8` KV)** | `434.1` (`auto`) / `422.5` (`auto`) | **`481.1` / `513.2`** | `Basalt v0.8.0` `+10.8%` (`NVFP4`) / `+21.5%` (`INT8`) |
| **`C = 1` Solo Decode (`NVFP4` KV, `conv / struct / prose`)** | **`306.1 / 304.3 / 306.2 tok/s`** (`0-ULP`) | `275.8 / 275.5 / 275.9 tok/s` | **LeanSonic `+11.0% / +10.5% / +11.0%` WIN ★** |
| **`C = 1` Solo Decode (`INT8` KV, `conv / struct / prose`)** | **`304.3 / 304.3 / 305.3 tok/s`** (`0-ULP`) | `271.9 / 271.5 / 272.0 tok/s` | **LeanSonic `+11.9% / +12.1% / +12.2%` WIN ★** |
| **Multi-Turn / Serving / NVMe `0-ULP` Prefix Caching (`#1045`–`#1098`)** | **TTFT up to `-96.6%` (`29.40×` RAM `#1098`), `-96.4%` multi-idle (`#1084`), `-96.2%` active ckpt (`#1085`), `-90.2%` bimodal single-flight (`#1045`/`#1075`), `-60.6%` tight-budget NVMe (`#1097`)** | — | **LeanSonic Exclusive (`100% 0-ULP` & Lean-verified) ★** |
| **Formal Verification & Critical-Domain Lean SSOT (`v3.5.0`)** | **`6,605` Lean 4 theorems (`96` modules, `0 sorry`, Critical Domain `100%` consts/fns/loops & `95.4%` guarded / `98.7%` verified, `0` magic)** | None | **LeanSonic Exclusive (`leanchecker` + `con-ron --verified`) ★** |

*(Notes: On `NVFP4` KV, `#1058` unified the `>= 32` QSA parity kernel, lifting `16K`/`64K` Cold Prefill to new all-time records (`29,760` / `28,089` `auto`; `27,775` / `26,185` `0-ULP`) while adjusting the exact `NVFP4` greedy token trajectory slightly (`DFlash 2` `struct` `96.5%` / `C=32` `93.2%`, still winning all `C=16/32` and `struct` cells at `100% 0-ULP`). On `INT8` KV, `C=32 pc=6` climbed to a new all-time record **`6,486.6 dec / 6,335.5 E2E` (`+20.3%` E2E)** and `C=16 pc=6` hit **`5,012.2 dec / 4,846.9 E2E` (`+5.4%` E2E)**.)*
