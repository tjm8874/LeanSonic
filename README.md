# LeanSonic

LeanSonic is a Lean 4-verified, zero-dependency Rust and CUDA inference engine for NVIDIA Blackwell GPUs (`sm_120a` / `sm_121a`). It pairs formal hardware proofs with an autonomous optimization pipeline to run next-generation hybrid MoE and looped LLMs — **`Qwen4-35B-A3B`**, **`Inkling-2-Mini`**, and **`Qwen3.8-Flash-Next`** — at bit-exact (`0-ULP`) parity.

[English](./README.md) | **[日本語ドキュメント](./README.ja.md)** | **[Latest Release (`v2.23.0`)](https://github.com/tjm8874/LeanSonic/releases/tag/v2.23.0)** | **[Release Archive (`v0.1.0`–`v2.23.0`)](./docs/releases/INDEX.md)** | **[Kernel & Architecture Map](./docs/ARCHITECTURE_AND_KERNEL_MAP.md)**

---

## Latest Blackwell Benchmarks (`v2.23.0`, `sm_120a`)

Verified with `compute-sanitizer --padding 65536` (`0 errors`), `2,619` Lean 4 theorems (`0 sorry`, `0` custom axioms), **`0-ULP` greedy parity** (`Solo == MTP == DFlash2 == C=1..32 == --engram-ssd`), and same-hardware head-to-head receipts against `Basalt v0.7.2+ (14e0a6c21)` (`#644`, `2026-12-09`).
*Glossary:* **NVFP4** = 4-bit Blackwell FP4 weights/KV · **DFlash2** = 5-layer block-diffusion speculative drafter · **MTP** = native 1-layer multi-token prediction head · **Engram SSD** = `O_DIRECT` NVMe offload for N-gram embeddings · **0-ULP** = bit-exact output match vs solo decode.

### 1. Workstation Tier (`NVIDIA RTX PRO 5000 72 GB` / `32 GB` Blackwell)

![RTX PRO 5000 72GB v2.23.0 Benchmark Infographic](./docs/benchmarks/rtx_pro5000_72gb_v2230.svg)

| Model & Profile | Resident VRAM | `16K` Prefill | Solo (`B=1`) | Speculative (`C=1`) | Peak Parallel (`C=32`, `gen 256`) | Max Context |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **`Qwen4-35B-A3B NVFP4` ★** | **`20.1 GiB`** | **`25,285 tok/s`** (`INT8` KV; `24,288` `NVFP4`) | **`277.0 tok/s`** | **`1,016 tok/s`** (`DFlash2` `struct`) | **`5,036 tok/s`** (`NVFP4` KV / **`5,029`** `INT8`, peak `5,114`, `0-ULP`) | **`1M`** (`28.6 GiB` VRAM) |
| **`Inkling-2-Mini NVFP4`** | **`18.4 GiB`** | **`15,881 tok/s`** | `194.2 tok/s` | `713 tok/s` (`DFlash2`) | — | `512K` (`BasinKV`) |
| **`Qwen3.8-Flash-Next` (`3.5 bpw`)** | **`40.0 GiB`** | `8,080 tok/s` | `161.5 tok/s` | `432 tok/s` (`MTP`) | — | `256K+` (`NVFP4` KV) |

- **Secondary points & fair-comparison notes (`#644`–`#704`, `RTX PRO 5000 72 GB`, `Qwen4-35B-A3B NVFP4` vs `Basalt v0.7.2+ 14e0a6c21`)**:
  - **Where LeanSonic leads**: `C=1` `Solo` (`276.3 / 275.8 / 276.8` vs `261.8 / 265.5 / 265.9`, **`+3.9%–5.5%`**), `C=16`/`C=32` Batched `DFlash2` vs `Basalt pc=0` (`C=16` **`4,130.8`** vs `4,040.3` [`+2.2%`]; `C=32` **`5,028.7`** `INT8` / **`5,035.8`** `NVFP4` [peak `5,114.2`, up from `3,940.3` in `v2.21.0` `#621`] vs `4,553.8` [**`+10.4%–10.6%`**], `100% 0-ULP`), **Long-Context `DFlash2` Recall & Sparse Verify (`v2.22.0`–`v2.23.0`, `#693`/`#704`, `0-ULP`)**: `16K` Recall **`732.2 tok/s`** (`+50.7%`), `64K` Recall **`319.0`** (`+39.0%`), `128K` Recall **`250.8`** (`+41.3%`, zero bimodal variance), `64K` Non-Recall **`555.0`** (`+12.3%`), `C=16 4K` Sparse QSA Verify **`+8.39%`**, exclusive `NVFP4` KV Prefill (`16K` **`24,287.7`** / `25,270.5` opt-in, `64K` **`22,268.9`** / `23,594.4` opt-in, `5,760 B/tok`, `1M` in `28.6 GiB`), Host RAM & VRAM efficiency (`CU_LIMIT_STACK_SIZE` **`+122–144 MiB`** free VRAM, `POSIX_FADV_DONTNEED` **`-24.6 GiB`** OS page cache, `--ple-quant iq4_nl` **`13.46 GiB`** / `--engram-ssd` **`0.25 GiB`**), and **`2,619` Lean 4 theorems across `41` modules** including the `#698` PTX `mbarrier`/SMEM/TMA safety gate (`leanchecker` + `con-ron --verified`).
  - **Where `Basalt 14e0a6c21` leads**: `INT8` KV Cold Prefill (`16K` `27,106.3` vs LeanSonic **`25,285.3`** [peak `25,395.2`, `#662`+`#663`] / `25,892.1` opt-in; `64K` `25,338.6` vs **`23,486.6`** [`#662`] / `24,270.4` opt-in), `C=1` `DFlash2` (`struct` `1,038.6` vs `1,015.7` [`-2.2%`], `conv` `495.0` vs `387.9`, `prose` `421.7` vs `374.5`), and `pc=6` Batched `DFlash2` (`C=16` `4,912.6`, `C=32` `5,639.9`).
- **Reproduce & Full Receipts**: **[1-Command Repro (`tools/repro_headline.sh`)](./docs/benchmarks/README.md)** · [**Adaptive Suffix `DFlash2` (`#704`)**](./docs/benchmarks/adaptive_suffix_704_20261210.md) · [**16 GB `Official NVFP4` `2.6–3.7×` (`#703`)**](./docs/benchmarks/rtx5070ti_16gb_int8_dflash2_20261210.md) · [**High-Concurrency `C=16/32` (`#651`)**](./docs/benchmarks/high_concurrency_c16_c32_20261209.md) · [**Head-to-Head vs `Basalt v0.7.2+` (`#644`)**](./docs/benchmarks/rival_basalt_qwen4_20261209.md) · [16 GB Ceiling (`v2.19.0`)](./docs/benchmarks/qwen4_16gb_ceiling_562_563_20261207.md) · [`PRO 5000` `cuda_next.py` v0.5.0 (`v2.21.0`)](./docs/benchmarks/cuda_next_578_20261208.md).

### 2. Real 16 GB Consumer Tier (`NVIDIA GeForce RTX 5070 Ti 16 GB`, `v2.23.0`)

Two verified modes on physical `RTX 5070 Ti 16 GB` (`100% 0-ULP`, `memcheck 0 errors`): **Max-Accuracy & Ultra-Long Context Mode (`Official NVFP4` `KLD 0.0015` — `#703` auto-profile: `Q8 lm_head` `-509 MiB` + `BevyRunaheadCache` for Solo & `DFlash2` → Solo `155.5–163.6 tok/s` `2.61×–2.75×`, `DFlash2` `struct` `184.9 tok/s` `2.11×` / `conv` `110.3` `3.05×` / `prose` `131.1` `3.74×`, `0` OOM, + In-Place NVFP4 BasinKV `5,760 B/tok` + `ExactFp32` Resting GDN default [`#570`](./docs/benchmarks/statetier_nvfp4_kv_audit_570_20261207.md) + `--engram-ssd` `O_DIRECT` freeing `20.3–38.1 GiB` RAM)** and **Zero-Spill Speed Mode (`FLIST 3.0 bpw`, `40/40 VRAM` Zero-Spill — `11,497 tok/s` `16K` Cold Prefill `5.17×` [`#719`](./docs/benchmarks/rtx5070ti_flist_prefill16k_719_20261210.md), `162.6`/`169.0 tok/s` Solo, `448.0 tok/s` `C=4`)**:

![RTX 5070 Ti 16GB v2.23.0 Benchmark Infographic](./docs/benchmarks/rtx5070ti_16gb_v2230.svg)

| Host RAM | Engram in Host RAM | Engram on NVMe SSD (`--engram-ssd`) | Recommended Multi-Slot Parallel (`512K` / `1M`) |
| :---: | :---: | :---: | :--- |
| **32 GB** | OOM / Swap (`33.2 > 32 GB`) | **`18.5 GiB` KV → `~3.2M` tok** | **`512K × 4 = 2M`** (`11.25 GiB` KV, zero swap) |
| **64 GB** | `30.2 GiB` KV → `~5.4M` tok | **`50.5 GiB` KV → `~9.0M` tok** | **`1M × 8 = 8M`** / **`512K × 16 = 8M`** |
| **96 GB** | `62.2 GiB` KV → `~11.1M` tok | **`82.5 GiB` KV → `~14.6M` tok** | **`1M × 10 = 10M`** (RAM) / **`1M × 14`** (SSD) |
| **128 GB** | `94.2 GiB` KV → `~16.8M` tok | **`114.5 GiB` KV → `~20.3M` tok** | **`1M × 16 = 16M`** (RAM) / **`1M × 20`** (SSD) |

| Real `RTX 5070 Ti` Speed (`FLIST 3.0 bpw`, `#719`) | **`11,497 tok/s`** (`16K` Cold Prefill, `5.17×`) | **`169.0 tok/s`** Code Decode | **`448.0 tok/s`** `C=4` Code |
| :--- | :---: | :---: | :---: |
| Real `RTX 5070 Ti` Speed (`Official NVFP4`, `#703`) | **`163.6 tok/s`** Solo (`2.75×`, `0-ULP`) | **`184.9 tok/s`** `DFlash2` `struct` (`2.11×`) | **`219.5 tok/s`** `C=8` (`0` OOM) |

*(Note: Context columns reflect `Official NVFP4` Bevy Spill + BasinKV, now accelerated `2.61×–3.74×` by `#703` (`155.5–163.6 tok/s` Solo, `110.3–184.9 tok/s` `DFlash2`, `5/5` ABBA wins, `0-ULP` — [receipt](./docs/benchmarks/rtx5070ti_16gb_int8_dflash2_20261210.md)); `FLIST 3.0 bpw` runs `40/40 VRAM` Zero-Spill with even more Host RAM free.)*

---

## Why `LeanSonic`?

1. **Formal Guardrails Against Blackwell Hardware Cliffs**: Hand-tuned CUDA kernels on `sm_120` routinely hit discrete cliffs—crossing the `64 KiB → 100 KiB` SMEM carveout boundary (shrinking L1 from `64 KiB` to `28 KiB`), `union Smem` stage aliasing, register spills (`STACK > 0`), or `1-ULP` reduction drift across looped/recurrent layers. Layer 1 (`spec/`) proves resource, non-aliasing, `O_DIRECT` alignment, and `0-ULP` laws across **`2,619` Lean 4 theorems** (`0 sorry`, `0` custom axioms) and generates Rust/CUDA headers directly.
2. **Zero-Human-Review Autonomous Optimization**: Locking human intent into an **Immutable Trust Core** (`Gate 0`: `Axioms.lean`, `ci/`, `.github/`, `CODEOWNERS`) allows AI agents to run an unattended **`Issue → PR → 5 Machine Gates → Merge → Release`** loop without reward hacking or cross-model regressions (`ChangeImpactAndNonInterference.lean`).
3. **Zero Third-Party Rust Dependencies**: Pure Rust `std` workspace (`leansonic-core`, `leansonic-tuner`, `leansonic-cli`) with native CUDA Driver/NVRTC loading and opt-in zero-overhead NVTX v3 instrumentation (`--features nvtx`).

> *"I designed this architecture so humans only participate in defining the Lean specification (Major releases), while AI agents automatically improve everything else (Minor releases)—continuously optimizing for as long as tokens last. All I wanted as a human was to toss Issues into that autonomous improvement loop."*

---

## Requirements & 3-Step Quickstart

### Requirements
- **GPU (for inference)**: NVIDIA Blackwell only (`sm_120a` / `sm_121a`, e.g., RTX 5070 Ti 16 GB, RTX 5090, RTX PRO 4500 32 GB, RTX PRO 5000 72 GB).
- **OS & Software**: Linux `x86_64`, NVIDIA driver (`595+`) with CUDA 13 NVRTC (`libnvrtc.so.13`, overridable via `LEANSONIC_NVRTC_PATH`), and **Rust `>= 1.89`** if building from source (`~43 GB` disk for `Qwen4-35B-A3B-NVFP4` + `Dflash2`).
- **Contributors / Formal Proofs Only**: Lean 4 (`spec/lean-toolchain`: `leanprover/lean4:v4.36.0` via `elan`) — **not required** to build or run inference.

### 3-Step Quickstart
```bash
# 1. Get the binary: download prebuilt Linux x86_64 tarball (+ .sha256) from GitHub Releases, OR build from source
git clone https://github.com/tjm8874/LeanSonic.git && cd LeanSonic
cargo build --release -p leansonic-cli

# 2. Download weights (~42 GB NVFP4 + ~0.8 GB DFlash2 drafter; requires `pip install -U huggingface_hub`)
hf download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir ./weights/Qwen4-35B-A3B-NVFP4
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ./weights/Qwen4-35B-A3B-Dflash2

# 3. Run inference (`-p`) or launch the OpenAI-compatible HTTP + SSE server (add `--engram-ssd` on 16 GB GPU / 32–64 GB RAM)
./target/release/leansonic --weights ./weights/Qwen4-35B-A3B-NVFP4 --drafter ./weights/Qwen4-35B-A3B-Dflash2 \
  --kv nvfp4 --spec auto -p "Implement an iterative quicksort in Rust." --max-tokens 256
./target/release/leansonic serve --weights ./weights/Qwen4-35B-A3B-NVFP4 --drafter ./weights/Qwen4-35B-A3B-Dflash2 \
  --kv nvfp4 --spec auto --host 127.0.0.1 --port 8080
```

### What You Can Run Without a Blackwell GPU (5-Minute CPU Verification)
No Blackwell GPU or weights required — verify LeanSonic's formal specs, `0-ULP` CPU parity invariants, SKU portability, and unit tests immediately after building:
```bash
./target/release/leansonic info
./target/release/leansonic verify-parity
./target/release/leansonic --audit-sku-portability
./target/release/leansonic impact --trace-kernel q4_pf_moe_nvfp4_up_w4a4_bm64
cargo test --workspace
```
*(Contributors with Lean 4 installed can run the full Gate 0–3 suite via `./tools/check_all_gates.sh`; without `lake` on `PATH`, Gate 1 cleanly skips kernel replay while running Gates 0, 2, and 3.)*

Query the running server or run companion GPU verification suites (`canary`, `eval-kld`, `repro_headline.sh`):
```bash
curl -N http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Hello Blackwell"}],"max_tokens":64,"stream":true}'

./target/release/leansonic canary --weights ./weights/Qwen4-35B-A3B-NVFP4 --long
./tools/repro_headline.sh ./weights/Qwen4-35B-A3B-NVFP4
```

---

## Model Preparation

Full VRAM-tiered setup, lossless text-only repacking (`python3 tools/pack_inkling_text.py`), and troubleshooting: **[docs/MODEL_PREPARATION.md](./docs/MODEL_PREPARATION.md)** ([日本語ガイド](./docs/MODEL_PREPARATION.ja.md)). Standalone `3.0` / `3.5` / `5.0 bpw` quantization (`leansonic quantize-flist`): **[docs/FLIST_QUANTIZATION.md](./docs/FLIST_QUANTIZATION.md)** ([日本語ガイド](./docs/FLIST_QUANTIZATION.ja.md)). Reference KLD checksums: **[docs/inkling-reference.md](./docs/inkling-reference.md)**.

| Model / Drafter | Official Hugging Face Source | Native Format / Notes | Target VRAM |
| :--- | :--- | :--- | :---: |
| **Qwen4-35B-A3B-NVFP4** | https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4 | ModelOpt NVFP4 MoE + `Preset B`/`A` (`20.09 GiB` VRAM; `16 GB` Bevy Spill + `--engram-ssd`, `1M` ctx on `32 GB` via `--kv nvfp4`) | **16 – 32 GB+** |
| **Qwen4-35B-A3B-Dflash2** | https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2 | 5-layer Block-Diffusion drafter (`--drafter <dir>` + `TAPS`/`CurveK` `--spec auto`, Batched `C=1..32`, `0-ULP`) | +0.8 GB |
| **Qwen4-35B-A3B-FP8 (Official)** | https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8 | Official OCP FP8 E4M3fn MoE + FP8 PLE Engram (`40/40` VRAM, up to `1M` FP16/NVFP4 KV on 72 GB) | 48 – 96 GB |
| **Qwen4-35B-A3B (BF16 Source)** | https://huggingface.co/Qwen/Qwen4-35B-A3B | Unquantized BF16 input for `leansonic quantize-flist` (`5.0 bpw` / `3.0 bpw`) | 16 GB+ (FLIST) |
| **Inkling-2-Mini (Official)** | https://huggingface.co/thinkingmachines/Inkling-2-Mini | NVFP4 + MXFP8 + BF16 (`24 → 48` Looped visits, `tiktoken/`, `mtp.safetensors`) | 24 – 32 GB+ |
| **Inkling-2-Mini DFlash 2** | https://huggingface.co/incoai/Inkling-2-Mini-DFlash2 | 5-layer Block-Diffusion drafter (`LEANSONIC_DFLASH2_DIR` / `--drafter`) | +1.0 GB |
| **Inkling-2-Mini (BF16 Source)** | https://huggingface.co/orcarouter/Inkling-2-Mini-abliterated | Unquantized BF16 input for `leansonic quantize-flist` → `13 GB` 16 GB Zero-Spill pack | 16 GB+ (FLIST) |
| **Qwen3.8-Flash-Next (Official)** | https://huggingface.co/Qwen/Qwen3.8-Flash-Next | `3:1` GDN + QSA + `512`-Expert MoE + `51B` Engram (`quantize-flist --bpw 3.5` → `40 GiB` VRAM) | 48 – 72 GB+ |

---

## Unified Self-Documented `config.json` & Ready-to-Use 16 GB Profiles

Runtime configuration is unified into a **Lean 4-verified, zero-dependency Self-Documented `config.json`** (`schema_version: "2.0"`), generated from [`spec/LeanSonic/ConfigSchema.lean`](./spec/LeanSonic/ConfigSchema.lean) with proved precedence (`CLI > config.json > Default`).

```bash
# Generate a Self-Documented preset (16gb-qwen4 | 16gb-inkling | 32gb-inkling | 72gb-qwen38)
./target/release/leansonic init-config --preset 16gb-qwen4 --output leansonic.json

# Launch with config.json (add `--engram-ssd` for 32/64 GB Host RAM) & inspect SHA-256 receipt
./target/release/leansonic --config leansonic.json --engram-ssd serve
./target/release/leansonic dump-config --config leansonic.json
```

- **Tuned `RTX 5070 Ti 16 GB` Configs**: [`docs/configs/qwen4_16gb_rtx5070ti_server.json`](./docs/configs/qwen4_16gb_rtx5070ti_server.json) & Japanese anti-Simplified-Chinese profile [`docs/configs/qwen4_16gb_rtx5070ti_jp_no_simplified.json`](./docs/configs/qwen4_16gb_rtx5070ti_jp_no_simplified.json)
- **Parameter Reference & Migration**: [`docs/CONFIG_REFERENCE.md`](./docs/CONFIG_REFERENCE.md) • [`docs/MIGRATION_v2.md`](./docs/MIGRATION_v2.md) ([日本語](./docs/MIGRATION_v2.ja.md))

---

## Three-Layer Hybrid Architecture & 5 Machine Gates

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│ Layer 1: Lean 4 Formal Specification & Verified Codegen (`spec/`)            │
│  • 2,619 theorems across 41 modules (`0 sorry`, `0` custom axioms)           │
│  • SM120 carveout, BasinKV, StateTier, O_DIRECT alignment, & 0-ULP proofs    │
│  • `lake exe leansonic-gen ..` -> `generated_*.rs`, `.cuh`, & SSOT Markdown  │
└──────────────────────────────────────┬───────────────────────────────────────┘
                                       ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ Layer 2: Discrete Cliff Pruner & Whole-Model Roofline (`leansonic-tuner`)    │
│  • Rejects L1-starving carveouts, register spills, & cluster tail traps      │
└──────────────────────────────────────┬───────────────────────────────────────┘
                                       ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ Layer 3: Minimalist Rust Runtime & Blackwell PTX (`crates/`, `kernels/`)     │
│  • Isolated model backends (`inkling2` / `qwen38` / `qwen4`, `0` cross-edges)│
│  • W4A4/W8A8 Stream-K, NVFP4 QSA KV, Bevy Runahead, StateTier, & Engram SSD  │
└──────────────────────────────────────────────────────────────────────────────┘
```

| Gate | Scope | Script / Command | Enforced Machine Invariant |
| :--- | :--- | :--- | :--- |
| **Gate 0** | Immutable Core | `ci/check_immutable_core.py` | Blocks autonomous PRs from modifying `Axioms.lean`, `ci/`, `.github/`, `CODEOWNERS`, or `benches/goldens/`. |
| **Gate 1** | Formal Proofs | `lake build` + `ci/check_lean_axioms.py` | Zero `sorry`, zero `native_decide`, zero custom `axiom`; exact sync across all `8` Lean-generated SSOT files. |
| **Gate 2** | SASS & Hygiene | `ci/audit_sass.py` + `tools/check_hygiene.py` | `STACK: 0` (`sm_120a`/`sm_121a`), `odd_UR_LDGSTS: 0`, `clippy -D warnings`, `> 500 KiB` bloat & link/privacy guards. |
| **Gate 3** | Numerical Parity | `leansonic verify-parity` + `memcheck` | `0-ULP` parity (`Solo == MTP == DFlash2`, `C=1 == C=64`, `-p == serve`) + `compute-sanitizer --padding 65536` (`0 errors`). |
| **Gate 4** | Hardware Perf | `ci/abba_stat_gate.py` | Interleaved `ABBA × N` paired bootstrap 95% CI non-regression on isolated Blackwell runners. |
| **Gate 5** | Release Loop | `.github/workflows/autonomous_loop.yml` | Serialized merge queue validation + automated Linux `x86_64` binary packaging & GitHub Release publication. |

---

## Latest Releases (Top 5)

Full engineering archive (`v0.1.0` – `v2.23.0`): **[GitHub Releases](https://github.com/tjm8874/LeanSonic/releases)** • **[`docs/releases/INDEX.md`](./docs/releases/INDEX.md)** ([日本語索引](./docs/releases/INDEX.ja.md)).

| Release | Date (UTC) | Highlights | Report |
| :--- | :---: | :--- | :---: |
| **`v2.23.0`** | `2026-12-10` | **16 GB `Official NVFP4` `2.61×–3.74×` (`#703`) + Long-Context Recall `+39–51%` (`#704`) + PTX Lean 4 Safety Gate (`#698`) + `AuthorityKV` (`#697`) + Zero-Copy `PromptParkPool` (`#701`)**: Physical `RTX 5070 Ti 16 GB` `Official NVFP4` Solo `155.5–163.6 tok/s`, `DFlash2` `184.9` (`struct`) / `110.3–131.1` (`conv`/`prose`, `0` OOM); `PRO 5000` `16K/64K/128K` Recall `732.2/319.0/250.8 tok/s` (`0-ULP`); `2,619` Lean 4 theorems (`41` modules), `memcheck 0 errors` | [EN](./docs/releases/v2.23.0_report.md) / [JA](./docs/releases/v2.23.0_report.ja.md) |
| **`v2.22.0`** | `2026-12-10` | **Sparse QSA Verify (`#693`) + GDN Persistent-State Fusion (`#694`) + DFlash2 BasinKV (`#696`)**: `C=16 4K` Sparse QSA Verify `+8.39%`, `C=1 64K` `+3.09%`, `C=1 32K` drafter BasinKV `+4.2%`, `C=32` Batched `DFlash2` `5,036 tok/s` (`0-ULP`), `memcheck 0 errors` | [EN](./docs/releases/v2.22.0_report.md) / [JA](./docs/releases/v2.22.0_report.ja.md) |
| **`v2.21.0`** | `2026-12-08` | **`RTX PRO 5000 72 GB` × `cuda_next.py` v0.5.0 2-Track Loop (`#578`)**: Hardware `cvt.rn.f16x2.e2m1x2` NVFP4 QSA TC Prefill (`16K` `22,974 tok/s` `2.77×`, `64K` `21,460` `2.73×`, `0 B` SMEM), `16×`/`8×` CTA-coarsened GDN, `M=64` `0-ULP` proxy LM head (`C=32` `4,002 tok/s` `+6.97%`, `5/5` ABBA wins), `CALL.REL.NOINC: 0` | [EN](./docs/releases/v2.21.0_report.md) / [JA](./docs/releases/v2.21.0_report.ja.md) |
| **`v2.20.0`** | `2026-12-08` | **2-Config `cuda_next.py` v0.3.0 Audit (`#576`)**: Fixed FLIST L0 VRAM over-estimate (`40/40 VRAM` Zero-Spill on real 16 GB `RTX 5070 Ti`: Solo `162.6`/`169.0 tok/s` `7.4×`, `16K` `2,225 tok/s`, `C=4` `439.5`, `0-ULP`) + FLIST MoE PDL (`5/5` ABBA wins) | [EN](./docs/releases/v2.20.0_report.md) / [JA](./docs/releases/v2.20.0_report.ja.md) |
| **`v2.19.3`** | `2026-12-07` | **Onboarding DX & Benchmark Reproducibility Audit (`#573`, `#574`)**: Prebuilt binary + `hf download` Quickstart, GPU-less verification guide, `rust-version = "1.89"`, fail-closed `--weights`, `lake`-optional `check_all_gates.sh`, 1-command `tools/repro_headline.sh` | [EN](./docs/releases/v2.19.3_report.md) / [JA](./docs/releases/v2.19.3_report.ja.md) |

---

## Contributing, Versioning & Credits

- **Contributing & Agent Skill**: See **[CONTRIBUTING.md](./CONTRIBUTING.md)** for local 5-Gate verification and SM120 resource rules, and **[`.agents/skills/leansonic_contribute/SKILL.md`](./.agents/skills/leansonic_contribute/SKILL.md)** for the autonomous coding agent skill.
- **Versioning Policy (`vX.Y.Z`)**: **Major (`X`)** = Lean formal spec / Trust Core changes or new LLM family support; **Minor (`Y`)** = integrated autonomous optimization milestones; **Patch (`Z`)** = pinned single-PR / hygiene snapshots.
- **Acknowledgments**: `Qwen3.8` hybrid speculative decoding, side-stream Engram overlap, and wide prefill are clean-room implementations informed by MIT-licensed **[Basalt (`jesdga95/basalt`)](https://github.com/jesdga95/basalt)** and **[Strata (`Niko1221/Strata`)](https://github.com/Niko1221/Strata)**; see **[CREDITS.md](./CREDITS.md)** for subsystem attributions and Lean 4 proof coverage.
- **License**: MIT License — see **[LICENSE](./LICENSE)**.
