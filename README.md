# LeanSonic

LeanSonic is a Lean 4-verified, zero-dependency Rust and CUDA inference engine for NVIDIA Blackwell GPUs (`sm_120a` / `sm_121a`). It pairs formal hardware proofs with an autonomous optimization pipeline to run next-generation hybrid MoE and looped LLMs — **`Qwen4-35B-A3B`**, **`Inkling-2-Mini`**, and **`Qwen3.8-Flash-Next`** — at bit-exact (`0-ULP`) parity.

[English](./README.md) | **[日本語ドキュメント](./README.ja.md)** | **[Latest Release (`v3.2.0`)](https://github.com/tjm8874/LeanSonic/releases/tag/v3.2.0)** | **[`v3.0.0` Architecture](./docs/V3_ARCHITECTURE.md)** | **[Release Archive (`v0.1.0`–`v3.2.0`)](./docs/releases/INDEX.md)** | **[Kernel & Architecture Map](./docs/ARCHITECTURE_AND_KERNEL_MAP.md)**

---

## Latest Blackwell Benchmarks (`v2.26.0`, `sm_120a`)

Verified with `compute-sanitizer --padding 65536` (`0 errors`), `4,903` Lean 4 theorems (`0 sorry`, `0` custom axioms, `50/50` faithfulness mutations killed), **`0-ULP` greedy/Top-K parity** (`Solo == MTP == DFlash2 == C=1..32 pc=6 == DMTP == --engram-ssd`), and same-hardware head-to-head receipts against `Basalt v0.7.3 (fc721dec25)` on BOTH `RTX PRO 5000 72 GB` and physical `RTX 5070 Ti 16 GB` ([`v2.26.0` Showdown](./docs/benchmarks/rival_basalt_073_qwen4_20261214.md), `2026-12-14`; `v3.2.0` Solo **`306.4 tok/s`** [`+2.78%`, `94.75%` SOL] in [`qwen4_sol_map_v320_20261215.md`](./docs/benchmarks/qwen4_sol_map_v320_20261215.md)).
*Glossary:* **NVFP4** = 4-bit Blackwell FP4 weights/KV · **DFlash2** = 5-layer block-diffusion speculative drafter · **DMTP** = `Qwen3.8` block-diffusion drafter (`0 B` extra head VRAM) · **Engram SSD** = `O_DIRECT`/`io_uring` NVMe offload for N-gram embeddings · **0-ULP** = bit-exact output match vs solo decode.

### 1. Workstation Tier (`NVIDIA RTX PRO 5000 72 GB` / `32 GB` Blackwell)

![RTX PRO 5000 72GB v2.26.0 Benchmark Infographic](./docs/benchmarks/rtx_pro5000_72gb_v2260.svg)

| Model & Profile | Resident VRAM | `16K` Prefill | Solo (`B=1`) | Speculative (`C=1`) | Peak Parallel (`C=32`, `gen 256`) | Max Context |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **`Qwen4-35B-A3B NVFP4` ★** | **`20.1 GiB`** | **`27,391 tok/s`** (`NVFP4` `0-ULP`; **`29,752`** / cold `29,937` `auto`) | **`298.7 tok/s`** | **`1,038.8 tok/s`** (`k=7` **`1,040.6`**, `DFlash2`) | **`6,380 tok/s`** (`INT8` `pc=6` / **`6,282`** `NVFP4`, E2E `6,203`, `0-ULP`) | **`1M`** (`28.6 GiB`) / `#871` `O(1)` |
| **`Inkling-2-Mini NVFP4`** | **`18.4 GiB`** | **`15,881 tok/s`** | `194.2 tok/s` | `713 tok/s` (`DFlash2`) | — | `512K` (`BasinKV` / `#871` `64K +27.7%`) |
| **`Qwen3.8-Flash-Next` (`3.5 bpw`)** | **`40.0 GiB`** | `8,080 tok/s` | `161.5 tok/s` | `432` (`MTP`) · **`336.0`** (`#845` `DMTP` JSON `+18.3%`) | — | `256K+` (`NVFP4` KV) |

- **Fair head-to-head notes (`2026-12-14`, `Qwen4-35B-A3B NVFP4` vs `Basalt v0.7.3 fc721dec25`)**:
  - **Where LeanSonic leads (`RTX PRO 5000 72 GB`)**: **Cold Prefill (`100% 0-ULP`)** (`16K NVFP4` **`27,391`** def [`+3.0%`] / **`29,752`** [cold `29,937`, **`+11.9%`**]; `64K NVFP4` **`26,365`** def [`+3.8%`] / **`28,274`** [cold `28,389`, **`+11.4%`**]; `16K INT8` **`29,045`** [`+6.9%`]; `64K INT8` **`27,657`** [`+11.8%`]), **`C=1` Solo** (`298.3 / 297.6 / 298.2` `INT8` & `298.3 / 297.8 / 298.7` `NVFP4`, **`+13.4%–15.1%`**), **`16K` NVFP4 TC QSA (`#870`)** (`269.2` Solo `+4.3%` / `686.2` `DF2` `+3.4%` / `611.1` `C=4` `+5.6%`), **`C=1` `DFlash2`** `INT8 struct` (**`1,038.8`** / `k=7` **`1,040.6`**, `+4.2%`) & `NVFP4 prose` (**`374.0`**, `+3.1%`), **`C=16/32` Batched `DFlash2` (`#770` `pc=0` & `pc=6`)** (`C=32` **`6,342` `INT8` / `6,259` `NVFP4`** `pc=0` [**`+77.3%–85.9%`** vs `Basalt pc=0`]; **`6,380` / `6,282`** `pc=6` dec, E2E `6,203` / `6,108`, `25.2×` prefill, within `-0.4%–-2.0%` of `Basalt pc=6`, `0-ULP`), **Bounded KV Merge (`#871`, `128K +17.8%`, `54.1×` KV)**, **Single-Flight + VMM CoW (`#829`/`#808`, `13.3×` TTFT / `-84%` KV)**, **Original `BF16` Engram SSD (`#838`, KLD `-10.1%`) & `io_uring` (`#834`, `+10.4%`)**, **`Qwen3.8` DMTP (`#845`, `0 B` head VRAM)**, and **`4,903` Lean 4 theorems (`56` modules)**.
  - **Where `Basalt v0.7.3` leads**: Short-prompt `C=1` `DFlash2` `conv` (`473.7–490.2` vs `358.0–418.8`), `prose INT8` (`372.9` vs `362.8`), `NVFP4 struct` (`1,003.7` vs `987.3`), `pc=6` `C=16` (`5,455–5,618` vs `4,861–4,951`), and 16 GB `16K` Prefill (`20,149` eng / `17,088` wall) & 16 GB `DFlash2` (`750` `struct`).
- **Reproduce & Full Receipts**: **[1-Command Repro (`tools/repro_headline.sh`)](./docs/benchmarks/README.md)** · [**Head-to-Head vs `Basalt v0.7.3` (`PRO 5000` + `5070 Ti 16 GB`)**](./docs/benchmarks/rival_basalt_073_qwen4_20261214.md) ([Chart](./docs/benchmarks/rival_basalt_073_qwen4_20261214.svg)) · [**`pc=6` `#770`**](./docs/benchmarks/multiseq_prefix_cache_pc6_20261214.md) · [**TC QSA `#870`**](./docs/benchmarks/nvfp4_tc_qsa_decode_870_20261214.md) · [**KV Merge `#871`**](./docs/benchmarks/bounded_kv_merge_recall_871_20261214.md) · [**`Qwen3.8` DMTP `#845`**](./docs/benchmarks/qwen38_dmtp_845_20261214.md).

### 2. Real 16 GB Consumer Tier (`NVIDIA GeForce RTX 5070 Ti 16 GB`, `v2.26.0`)

Two verified modes on physical `RTX 5070 Ti 16 GB` (`100% 0-ULP`, `0 OOM`, `memcheck 0 errors`): **Max-Accuracy & Ultra-Long Context (`Official NVFP4` `KLD 0.0015` — Solo climbs to `195.6 tok/s`, beating physical 16 GB `Basalt v0.7.3` `180–183` by `+6.9%–+7.5%`, `DFlash2` `238.8` `struct` [`+7.4%`] / `200.8` `prose` [`+7.6%`], `16K` Cold Prefill `12,025` `0-ULP` / `12,262` `auto`, `C=4` `379.8` distinct / `556.6` shared, `#808` VMM CoW `C=4 32K` `9.56×` TTFT, `#870` TC QSA `1.70×–2.10×`, `#838` `BF16` Engram SSD KLD `-10.1%` + BasinKV `2M–20M`)** and **Zero-Spill Speed (`FLIST 3.0 bpw`, `40/40 VRAM` Zero-Spill — `DFlash2` `450.0 tok/s` `struct` / `247.7` `prose` / `220.4` `conv`, `C=4` `477.2 tok/s`, Solo `179.5`, `16K` Cold Prefill `11,770 tok/s`)**:

![RTX 5070 Ti 16GB v2.26.0 Benchmark Infographic](./docs/benchmarks/rtx5070ti_16gb_v2260.svg)

| Host RAM | Engram in Host RAM | Engram on NVMe SSD (`--engram-ssd`) | Recommended Multi-Slot Parallel (`512K` / `1M`) |
| :---: | :---: | :---: | :--- |
| **32 GB** | OOM / Swap (`33.2 > 32 GB`) | **`18.5 GiB` KV → `~3.2M` tok** | **`512K × 4 = 2M`** (`11.25 GiB` KV, zero swap) |
| **64 GB** | `30.2 GiB` KV → `~5.4M` tok | **`50.5 GiB` KV → `~9.0M` tok** | **`1M × 8 = 8M`** / **`512K × 16 = 8M`** |
| **96 GB** | `62.2 GiB` KV → `~11.1M` tok | **`82.5 GiB` KV → `~14.6M` tok** | **`1M × 10 = 10M`** (RAM) / **`1M × 14`** (SSD) |
| **128 GB** | `94.2 GiB` KV → `~16.8M` tok | **`114.5 GiB` KV → `~20.3M` tok** | **`1M × 16 = 16M`** (RAM) / **`1M × 20`** (SSD) |

| Real `RTX 5070 Ti` Speed (`FLIST 3.0 bpw`, `40/40 VRAM`) | **`11,770 tok/s`** (`16K` Cold Prefill) | **`450.0 tok/s`** `DFlash2` `struct` (Zero-Spill) | **`477.2 tok/s`** `C=4` (`119.3/slot`) |
| :--- | :---: | :---: | :---: |
| Real `RTX 5070 Ti` Speed (`Official NVFP4`, `v2.26.0`) | **`12,262 tok/s`** (`16K` `auto` / `12,025` `0-ULP`) | **`195.6 tok/s`** Solo (`+7.5%` vs Basalt) | **`556.6`** shared / **`379.8`** distinct `C=4` (`0 OOM`) |

*(Note: Context columns reflect `Official NVFP4` Bevy Spill + BasinKV + `--engram-ssd`; see full receipts in [`rival_basalt_073_qwen4_20261214.md`](./docs/benchmarks/rival_basalt_073_qwen4_20261214.md) and [`rtx5070ti_16gb_comprehensive_768_20261213.md`](./docs/benchmarks/rtx5070ti_16gb_comprehensive_768_20261213.md). `FLIST 3.0 bpw` runs `40/40 VRAM` Zero-Spill with even more Host RAM free.)*

---

## Why `LeanSonic`?

1. **Formal Guardrails Against Blackwell Hardware Cliffs**: Hand-tuned CUDA kernels on `sm_120` routinely hit discrete cliffs—crossing the `64 KiB → 100 KiB` SMEM carveout boundary (shrinking L1 from `64 KiB` to `28 KiB`), `union Smem` stage aliasing, register spills (`STACK > 0`), or `1-ULP` reduction drift across looped/recurrent layers. Layer 1 (`spec/`) proves resource, non-aliasing, `O_DIRECT` alignment, and `0-ULP` laws across **`4,903` Lean 4 theorems** (`0 sorry`, `0` custom axioms) and generates Rust/CUDA headers directly.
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
│  • 4,903 theorems across 56 modules (`0 sorry`, `0` custom axioms)           │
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

Full engineering archive (`v0.1.0` – `v2.26.1`): **[GitHub Releases](https://github.com/tjm8874/LeanSonic/releases)** • **[`docs/releases/INDEX.md`](./docs/releases/INDEX.md)** ([日本語索引](./docs/releases/INDEX.ja.md)).

| Release | Date (UTC) | Highlights | Report |
| :--- | :---: | :--- | :---: |
| **`v2.26.1`** | `2026-12-14` | **Per-Slot Mask Isolation (`#897`, `0 B` unmasked VRAM, `0-ULP`) + Solo `DFlash 2` `--engram-ssd` Async PLE Anchor Prefetch (`#898`, `208.44 → 323.22 tok/s` `+55.07%`, `17.44×` gather) + CUDA VMM C ABI / RNG / Low-Temp SSOT (`#899`/`#900`/`#907`/`#908`) + DMTP `-700 MiB` (`#901`) & EMA Fix (`+6.58%`, `#902`) + Red-Team & Drift Audits (`#774`, `#875`–`#906`)**: `10` PRs, `47` Lean 4 modules (`+291` theorems, `50/50` mutations killed), `memcheck 0 errors` | [EN](./docs/releases/v2.26.1_report.md) / [JA](./docs/releases/v2.26.1_report.ja.md) |
| **`v2.26.0`** | `2026-12-14` | **Zero-Copy `pc=6` (`C=32` `6,380` dec / `6,203` E2E, `25.2×` PF, `#770`) + NVFP4 TC QSA (`1.68×–2.10×`, `#870`) + Cosine KV Merge (`128K +17.8%` / `64K +27.7%`, `#871`) + `Qwen3.8` DMTP (`336.0`, `0 B` head VRAM, `#845`) + `BF16` Engram SSD (`-10.1%` KLD, `#838`) & `io_uring` (`+10.4%`, `#834`) + Single-Flight/VMM CoW (`13.3×` TTFT / `-84%` KV, `#829`/`#808`)**: `27` PRs, physical `RTX 5070 Ti` Solo `195.6` (`+7.5%` vs Basalt), `47` Lean 4 modules (`50/50` mutations killed), `memcheck 0 errors` | [EN](./docs/releases/v2.26.0_report.md) / [JA](./docs/releases/v2.26.0_report.ja.md) |
| **`v2.25.0`** | `2026-12-13` | **`PRO 5000` Solo `298.8` (`+15.4%`) & `DFlash2` Reversal (`#765`/`#767`) + `C=32` `5,834` (`+73.2%`) + Physical 16 GB Overhaul (`#768`: Official `NVFP4` `2.80×` Prefill `12,262` & Solo `192.5` `+5.8%` vs Basalt; Zero-Spill FLIST `DFlash2` `450.0` / `C=4` `477.2`) + `0-ULP` Top-K (`#816`) & Ragged Fold (`-78%` TTFT, `#801`)**: `30` PRs (`#741`–`#816`), Certunda/BitVec/PTX barrier audit, `memcheck 0 errors` | [EN](./docs/releases/v2.25.0_report.md) / [JA](./docs/releases/v2.25.0_report.ja.md) |
| **`v2.24.0`** | `2026-12-11` | **`30K+` Cold Prefill & Default `0-ULP` Basalt `v0.7.3` Reversal (`#731`, `#757`) + `C=32` `5,802 tok/s` (`#730`) + 16 GB `FLIST 3.0 bpw` `11,497 tok/s` `5.17×` (`#716`/`#719`)**: `PRO 5000` `16K NVFP4` `27,813` default `0-ULP` / `29,899` (`30,242` cold) `auto`, `64K` `28,148`, `C=32` `5,802`, `v0.8.0`/`v0.9.0` Gate Sync, `memcheck 0 errors` | [EN](./docs/releases/v2.24.0_report.md) / [JA](./docs/releases/v2.24.0_report.ja.md) |
| **`v2.23.0`** | `2026-12-10` | **16 GB `Official NVFP4` `2.61×–3.74×` (`#703`) + Long-Context Recall `+39–51%` (`#704`) + PTX Lean 4 Safety Gate (`#698`) + `AuthorityKV` (`#697`) + Zero-Copy `PromptParkPool` (`#701`)**: Physical `RTX 5070 Ti 16 GB` `Official NVFP4` Solo `155.5–163.6 tok/s`, `DFlash2` `184.9` (`struct`) / `110.3–131.1` (`conv`/`prose`, `0` OOM); `PRO 5000` `16K/64K/128K` Recall `732.2/319.0/250.8 tok/s` (`0-ULP`), `memcheck 0 errors` | [EN](./docs/releases/v2.23.0_report.md) / [JA](./docs/releases/v2.23.0_report.ja.md) |

---

## Contributing, Versioning & Credits

- **Contributing & Agent Skill**: See **[CONTRIBUTING.md](./CONTRIBUTING.md)** for local 5-Gate verification and SM120 resource rules, and **[`.agents/skills/leansonic_contribute/SKILL.md`](./.agents/skills/leansonic_contribute/SKILL.md)** for the autonomous coding agent skill.
- **Versioning Policy (`vX.Y.Z`)**: **Major (`X`)** = Lean formal spec / Trust Core changes or new LLM family support; **Minor (`Y`)** = integrated autonomous optimization milestones; **Patch (`Z`)** = pinned single-PR / hygiene snapshots.
- **Acknowledgments**: `Qwen3.8` hybrid speculative decoding, side-stream Engram overlap, and wide prefill are clean-room implementations informed by MIT-licensed **[Basalt (`jesdga95/basalt`)](https://github.com/jesdga95/basalt)** and **[Strata (`Niko1221/Strata`)](https://github.com/Niko1221/Strata)**; see **[CREDITS.md](./CREDITS.md)** for subsystem attributions and Lean 4 proof coverage.
- **License**: MIT License — see **[LICENSE](./LICENSE)**.
