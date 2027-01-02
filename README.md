# LeanSonic

LeanSonic is a Lean 4-verified, zero-dependency Rust and CUDA inference engine for NVIDIA Blackwell GPUs (`sm_120a` / `sm_121a`). It pairs formal hardware proofs with an autonomous optimization pipeline to run 6 next-generation hybrid MoE, dense SWA/NoPE, and looped LLMs — **`Mistral-5-Nano` (`NemoChonk-Nano-95B-A7B`)**, **`Qwen4-35B-A3B`**, **`Muse-Glimmer-1.5-30B`**, **`Inkling-2-Mini`**, **`Qwen3.8-Flash-Next`**, and **`Dory2.0-4B`** — at bit-exact (`0-ULP`) parity.

[English](./README.md) | **[日本語ドキュメント](./README.ja.md)** | **[Latest Release (`v3.16.2`)](https://github.com/tjm8874/LeanSonic/releases/tag/v3.16.2)** | **[`v3.14` Architecture](./docs/V3_ARCHITECTURE.md)** | **[Release Archive (`v0.1.0`–`v3.16.2`)](./docs/releases/INDEX.md)** | **[Kernel & Architecture Map](./docs/ARCHITECTURE_AND_KERNEL_MAP.md)**

---

## Latest Blackwell Benchmarks (`v3.14.1`, `sm_120a`)

Verified through `v3.16.2` (**`13,868` Lean 4 theorems / `255` modules**; see [`v3.16.2` Release Report](./docs/releases/v3.16.2_report.md) for **`Agnes-3.1-Flash-NVFP4`** content-addressed `0-ULP` cloned-layer VRAM dedup [`-3.99 GiB` on `PRO 5000` + `FP8` prefill auto-unlock on `PRO 4500`] & [`v3.16.1`](./docs/releases/v3.16.1_report.md) for [`Qwen4-35B` vs `Agnes-3.1-Flash` Coding/Agentic & Dual-GPU Head-to-Head](./docs/benchmarks/qwen4_vs_agnes31_coding_agent_20270102.md), `Muse-Glimmer` Solo `76.4` & 16 GB `FITQ 2.0` `96.0` / `C=2` `540.9`, `Qwen4` 16 GB `C=16` `651.9–876.4`, and `3.03×` parallel cold BPE) with `compute-sanitizer --padding 65536` (`0 errors`, `0 sorry`, `0` custom axioms, `11` modularity warnings, Critical Domain `100.0%` guarded & verified / `0` magic literals, `135/135` faithfulness mutations killed) and **`100% 0-ULP` parity** across all models and 4 physical Blackwell GPUs ([`v3.14.1` 6-Model × 3-GPU Receipt](./docs/benchmarks/v3141_6model_3gpu_benchmark_20261229.md) · [1-Command Repro](./docs/benchmarks/README.md)).
*Glossary:* **NVFP4** = Blackwell 4-bit FP4 weights/KV · **DFlash2** = 5-layer block-diffusion drafter · **MTP/DMTP** = native/block-diffusion multi-token drafter · **Engram SSD** = `O_DIRECT`/`io_uring` NVMe N-gram offload · **0-ULP** = bit-exact output match vs solo decode.

### 1. Workstation Tier (`RTX PRO 5000 72 GB` & `RTX PRO 4500 32 GB`)

![Workstation Tier v3.14.1 6-Model Benchmark Infographic](./docs/benchmarks/workstation_tier_v3141.svg)

*Headline numbers below show **`RTX PRO 5000 72 GB`** (`v3.14.1` live sweep, `tok/s`). Expand the section underneath for `RTX PRO 4500 32 GB`, `C=16–32` concurrency, and head-to-head rival receipts.*

| Model | VRAM | 16K Prefill | Solo (B=1) | Spec (C=1) | Max Ctx |
| :--- | :---: | ---: | ---: | ---: | :---: |
| **Qwen4-35B-A3B NVFP4** ★ | 20.1 GiB | **30,462** | **311.8** | **1,140.7** *(DF2)* | 1M |
| **Mistral-5-Nano (95B)** ★ | 48.5 GiB | **12,924** | — *(MTP)* | **266.0** *(peak 378.2)* | 64K |
| **Muse-Glimmer-1.5 30B** ★ | 16.4 GiB | **10,319** | — *(DF2)* | **329.1** *(JSON 439)* | 128K / 2.1M |
| **Inkling-2-Mini NVFP4** | 17.8 GiB | **15,448** | **220.8** | **314.8** *(peak 713)* | 512K |
| **Qwen3.8-Flash-Next 3.5b** | 40.0 GiB | **7,728** | **170.8** | **268.9** *(DMTP 336)* | 256K+ |
| **Dory2.0-4B-Q8 (K=1..4)** ★ | 4.0 GiB | **6,669** | **260.5** *(K=1)* | **182.0** *(K=4 Loop)* | 32K |

<details>
<summary><b>Expand Workstation Details: RTX PRO 4500 (32 GB), C=16/32 Concurrency &amp; Fair Rival Notes</b></summary>

#### `RTX PRO 4500 32 GB` & High-Concurrency (`v3.14.1` Live + Verified Concurrency Receipts)

| Model | 32 GB VRAM | 16K Prefill (32 GB) | Solo / Spec (32 GB) | Peak Parallel (`PRO 5000` / `PRO 4500`) |
| :--- | :---: | ---: | ---: | :--- |
| **Qwen4-35B-A3B NVFP4** | 20.1 GiB | **21,215** | **246.4** / **888.6** *(DF2)* | `C=32` INT8 **6,485.8** dec (**6,316.8** E2E) · NVFP4 **6,224.1** |
| **Mistral-5-Nano (95B)** | 27.8 GiB *(291/512)* | **9,157** *(64K 8,500)* | — / **210.1** *(peak 299.6)* | `+20.9%` vs Basalt `#run-490` (`6/6` clean sweep) |
| **Muse-Glimmer-1.5 30B** | 16.4 GiB | **7,665** *(128K 4,137)* | — / **439.0** *(3-way 239.6)* | `C=16` **1,488.9** (**1,310** E2E) / **1,132.7** (**997.5** E2E) |
| **Inkling-2-Mini NVFP4** | 17.8 GiB | **11,185** | **173.0** / **249.2** *(DF2)* | `0-ULP` cross-GPU `tokens_sha256` exact |
| **Dory2.0-4B-Q8 (K=1..4)** | 4.0 GiB | **4,744** *(FP8 6,493)* | **188.2** *(K=1)* / **131.5** *(Loop)* | `K=4` Solo **114.3** / **83.2** · `4.8K` Hit **4.06 ms** (`349×`) |

- **`v3.7.0` `Muse-Glimmer-1.5-30B-NVFP4` 3-Way Showdown (`2026-12-19`, vs Official `muse-inference v0.1.0rc6` & `Basalt v0.10.0`)**: **`17/17` clean sweep** across `RTX PRO 5000 72 GB` (`9/9`: `C=1` `329.1 tok/s` / `42.5 ms` TTFT, `16K/64K/128K` `9,743 / 7,571 / 5,665`, `C=1 128K` `229.5`, `C=4` `536.4`, `C=16` `1,488.9` dec / `1,310.0` E2E, `C=16 16K` Avg TTFT `14.57 s`) and `RTX PRO 4500 32 GB` (`8/8`: `C=1` `239.6` / `58.0 ms`, `C=16` `1,132.7` dec / `997.5` E2E in `26.2 GiB`). *(Official delays long-prompt SSE first-token emission past an initial reasoning burst while trailing LeanSonic on end-to-end wall clock in every case.)*
- **`v3.6.0` `Qwen4-35B-A3B NVFP4` Head-to-Head (`2026-12-18`, vs `Basalt v0.8.0 bb70ebecd4`)**: LeanSonic sweeps `PRO 5000 NVFP4` **`8/8`** (`struct` `1,139.4` [`+8.3%`], `prose` `453.6`, `conv` `482.3`, Solo `310.1` [`+12.4%`], `16K/64K` `auto` `29,802 / 28,130`), `INT8` **`7/8`** (`prose` `492.1` [`+14.2%`], `C=32` `6,495` dec / `6,342` E2E), and `PRO 4500` **`5/6`** (`struct` `882.3`, `prose` `400.3`, Solo `244.7`). Where `Basalt v0.8.0` led: `INT8` `conv` (`511.9` vs `488.3` on PRO 5000; `396.8` vs `389.8` on PRO 4500), default `0-ULP` `16K/64K NVFP4` (`27,766` vs `27,720`), and `16 GB` `Official NVFP4`.
- **Full Receipts**: [`v3.14.1` 6-Model × 3-GPU](./docs/benchmarks/v3141_6model_3gpu_benchmark_20261229.md) · [`v3.8.0` `Mistral-5-Nano`](./docs/releases/v3.8.0_report.md) ([Receipt](./docs/benchmarks/nemochonk_pro4500_basalt490_20261220.md)) · [`v3.7.0` Muse-Glimmer](./docs/releases/v3.7.0_report.md) ([`PRO 5000`](./docs/benchmarks/muse_glimmer_3way_v370_pro5000.json) / [`PRO 4500`](./docs/benchmarks/muse_glimmer_3way_v370_pro4500.json)) · [`v3.6.0` `Qwen4`](./docs/benchmarks/rival_basalt_080_qwen4_20261218.md) · [`v3.5.0`](./docs/benchmarks/rival_basalt_080_qwen4_20261217_v350.md) · [`v3.4.0`](./docs/benchmarks/rival_basalt_080_qwen4_20261217.md).

</details>

### 2. Real 16 GB Consumer Tier (`RTX 5070 Ti 16 GB`)

![RTX 5070 Ti 16GB v3.14.1 5-Model Benchmark Infographic](./docs/benchmarks/consumer_16gb_v3141.svg)

All 5 consumer-ready models run on a single physical **`RTX 5070 Ti 16 GB`** with zero OOM, `memcheck 0 errors`, and **`100% 0-ULP`** cross-SKU parity:

| Model (`RTX 5070 Ti 16 GB`) | VRAM / Residency | 16K Prefill | Decode (`tok/s`) | Mode / Highlights |
| :--- | :---: | ---: | :--- | :--- |
| **Qwen4 Official NVFP4** ★ | 13.6 GiB *(27/40)* | **10,481** | **317.5** DF2 · **197.3** Solo | Bevy + `--engram-ssd` (2M–20M Ctx) |
| **Qwen4 FLIST 3.0 bpw**\* | 14.7 GiB *(40/40)* | **11,499** | **499.4** DF2 · **510.5** C=4 | Zero-Spill (`v3.3` receipt) |
| **Mistral-5-Nano (95B)** ★ | 13.2 GiB *(124/512)* | **6,446** | **129.8** Conv · **124.1** JSON | Elastic VMM + Dual-Bus + AVX2 |
| **Dory2.0-4B-Q8 (K=1..4)** ★ | 4.0 GiB *(52/52)* | **3,907** | **193.2** K=1 · **135.2** Loop | Full-Resident · `348×` Prefix Hit |
| **Muse-Glimmer-1.5 30B** | 13.8 GiB *(43/52)* | **3,674** | **51.5** JSON · **31.1** Code | [16 GB Recipe](./docs/MUSE_GLIMMER_16GB_RECIPE.md) + BasinKV |
| **Inkling-2-Mini Official** | 15.5 GiB *(22/24)* | **7,419** | **139.1** Solo | `0-ULP` == `PRO 5000` 72 GB |

<details>
<summary><b>Expand 16 GB Context Matrix by Host RAM (32–128 GB, up to 20M tokens) &amp; Receipts</b></summary>

| Host RAM | Engram in RAM | Engram on NVMe SSD (`--engram-ssd`) | Recommended Multi-Slot Parallel |
| :---: | :---: | :---: | :--- |
| **32 GB** | OOM / Swap | **18.5 GiB** KV → **~3.2M tok** | **512K × 4 = 2M** (zero swap) |
| **64 GB** | ~5.4M tok | **50.5 GiB** KV → **~9.0M tok** | **1M × 8** / **512K × 16 = 8M** |
| **96 GB** | ~11.1M tok | **82.5 GiB** KV → **~14.6M tok** | **1M × 10** (RAM) / **1M × 14** (SSD) |
| **128 GB** | ~16.8M tok | **114.5 GiB** KV → **~20.3M tok** | **1M × 16** (RAM) / **1M × 20** (SSD) |

*Notes:* Context ceilings reflect `Official NVFP4` Bevy Spill + `BasinKV` + `--engram-ssd` (opt-in `#1628` BasinKV NVMe Cold Tier cuts Host RAM another `-96.1%`). Full 16 GB receipts: [`v3.14.1` 3-GPU Sweep](./docs/benchmarks/v3141_6model_3gpu_benchmark_20261229.md) · [`rival_basalt_080_qwen4_20261216.md`](./docs/benchmarks/rival_basalt_080_qwen4_20261216.md) · [`rtx5070ti_16gb_comprehensive_768_20261213.md`](./docs/benchmarks/rtx5070ti_16gb_comprehensive_768_20261213.md) · [`nc_1313`](./docs/benchmarks/nc_1313_16gb_tuning_loop_20261221.md) / [`nc_1319`](./docs/benchmarks/nc_1319_dual_bus_resident_first_20261221.md) (`146.8 tok/s` warm `N=3` JSON ABBA) · [Muse-Glimmer 16 GB Recipe](./docs/MUSE_GLIMMER_16GB_RECIPE.md).

</details>

---

## Why `LeanSonic`?

1. **Formal Guardrails Against Blackwell Hardware Cliffs**: Hand-tuned CUDA kernels on `sm_120` routinely hit discrete cliffs—crossing the `64 KiB → 100 KiB` SMEM carveout boundary (shrinking L1 from `64 KiB` to `28 KiB`), `union Smem` stage aliasing, register spills (`STACK > 0`), or `1-ULP` reduction drift across looped/recurrent layers. Layer 1 (`spec/`) proves resource, non-aliasing, `O_DIRECT` alignment, and `0-ULP` laws across **`13,868` Lean 4 theorems** (`0 sorry`, `0` custom axioms) and generates Rust/CUDA headers directly.
2. **Zero-Human-Review Autonomous Optimization**: Locking human intent into an **Immutable Trust Core** (`Gate 0`: `Axioms.lean`, `ci/`, `.github/`, `CODEOWNERS`) allows AI agents to run an unattended **`Issue → PR → 5 Machine Gates → Merge → Release`** loop without reward hacking or cross-model regressions (`ChangeImpactAndNonInterference.lean`).
3. **Zero Third-Party Rust Dependencies**: Pure Rust `std` workspace (`leansonic-fitq2`, `leansonic-core`, `leansonic-tuner`, `leansonic-cli`) with native CUDA Driver/NVRTC loading and opt-in zero-overhead NVTX v3 instrumentation (`--features nvtx`).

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

| Model / Drafter | Hugging Face Repo | Key Format / Features | VRAM |
| :--- | :--- | :--- | :---: |
| **Mistral-5-Nano (95B-A7B)** | [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) | `MXFP4→NVFP4`, 512 MoE, built-in MTP, Elastic VMM | 16–72 GB |
| **Qwen4-35B-A3B-NVFP4** | [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) | ModelOpt NVFP4 MoE, Bevy Spill, 1M ctx (`--kv nvfp4`) | 16–32 GB+ |
| **Agnes-3.1-Flash-NVFP4** | [IteraCompute/Agnes-3.1-Flash-NVFP4](https://huggingface.co/IteraCompute/Agnes-3.1-Flash-NVFP4) | `48L` `compressed-tensors` `W4A16` NVFP4, Host-RAM `19.1 GiB` Engram, bundled `1L MTP` | 32–72 GB+ |
| **Qwen4-35B-A3B-Dflash2** | [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) | 5-layer Block-Diffusion drafter (`C=1..32`, `0-ULP`) | +0.8 GB |
| **Qwen4-35B-A3B-FP8 / BF16** | [FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) · [BF16](https://huggingface.co/Qwen/Qwen4-35B-A3B) | Official FP8 MoE (48 GB+) or BF16 source for FLIST 3–5 bpw | 16–96 GB |
| **Muse-Glimmer-1.5-30B** | [Model](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) · [DFlash-2](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) | 52L SWA+NoPE NVFP4, `C=1..16`, [16 GB Recipe](./docs/MUSE_GLIMMER_16GB_RECIPE.md) | 16–32 GB+ |
| **Inkling-2-Mini** | [Official](https://huggingface.co/thinkingmachines/Inkling-2-Mini) · [DFlash-2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) · [BF16](https://huggingface.co/orcarouter/Inkling-2-Mini-abliterated) | 24→48 Looped NVFP4/MXFP8 (`13 GB` FLIST Zero-Spill) | 16–32 GB+ |
| **Qwen3.8-Flash-Next** | [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) | 3:1 GDN+QSA, 512 MoE, 51B Engram (`3.5 bpw` → `40 GiB`) | 48–72 GB+ |
| **Dory2.0-4B (`Q8_K_XL`)** | [nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B) | Elastic loops `K=1..4` + `0 B` `loop_draft` (`4.0 GiB`) | 8–16 GB+ |

---

## Unified Self-Documented `config.json` & Ready-to-Use 16 GB Profiles

Runtime configuration is unified into a **Lean 4-verified, zero-dependency Self-Documented `config.json`** (`schema_version: "2.0"`), generated from [`spec/LeanSonic/ConfigSchema.lean`](./spec/LeanSonic/ConfigSchema.lean) with proved precedence (`CLI > config.json > Default`).

```bash
# Generate a Self-Documented preset (16gb-qwen4 | 16gb-inkling | 16gb-dory2 | 32gb-inkling | 32gb-muse-glimmer | 32gb-mistral5 | 72gb-qwen38 | 72gb-mistral5)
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
│  • 13,868 theorems across 255 modules (`0 sorry`, `0` custom axioms)         │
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
│  • 6 isolated backends (`inkling2`/`qwen38`/`qwen4`/`muse_glimmer`/`nemochonk`/`dory2`) │
│  • W4A4/W8A8 Stream-K, NVFP4 QSA KV, Bevy Runahead, StateTier, & Engram SSD  │
└──────────────────────────────────────────────────────────────────────────────┘
```

| Gate | Scope | Script / Command | Enforced Machine Invariant |
| :--- | :--- | :--- | :--- |
| **Gate 0** | Immutable Core | `ci/check_immutable_core.py` | Blocks autonomous PRs from touching `Axioms.lean`, `ci/`, `.github/`, `CODEOWNERS`, or goldens. |
| **Gate 1** | Formal Proofs | `lake build` + `ci/check_lean_axioms.py` | Zero `sorry`, zero custom `axiom`, exact sync across all Lean-generated SSOT files. |
| **Gate 2** | SASS & Hygiene | `ci/audit_sass.py` + `tools/check_hygiene.py` | `STACK: 0` (`sm_120a`/`sm_121a`), `clippy -D warnings`, bloat & link/privacy guards. |
| **Gate 3** | Parity & Safety | `leansonic verify-parity` + `memcheck` | `0-ULP` parity (`Solo == MTP == DFlash2`, `C=1 == C=64`) + `compute-sanitizer` `0 errors`. |
| **Gate 4** | Hardware Perf | `ci/abba_stat_gate.py` | Interleaved `ABBA × N` paired bootstrap 95% CI non-regression on isolated Blackwell GPUs. |
| **Gate 5** | Release Loop | `.github/workflows/autonomous_loop.yml` | Serialized merge queue validation + automated Linux `x86_64` GitHub Release packaging. |

---

## Latest Releases (Top 5)

Full engineering archive (`v0.1.0` – `v3.16.2`): **[GitHub Releases](https://github.com/tjm8874/LeanSonic/releases)** • **[`docs/releases/INDEX.md`](./docs/releases/INDEX.md)** ([日本語索引](./docs/releases/INDEX.ja.md)).

| Release | Date (UTC) | Highlights | Report |
| :--- | :---: | :--- | :---: |
| **`v3.16.2`** | `2027-01-02` | **`Agnes-3.1-Flash-NVFP4` Content-Addressed `0-ULP` Cloned-Layer VRAM Weight Dedup (`#1773`)**: Zero-copy `Arc` aliasing (`40/48` unique layers, `-8` cloned layers, `48` disjoint GDN/QSA states); `PRO 5000` VRAM `26.21 → 22.22 GiB` (`-3.99 GiB`), Solo `265.1` (`+1.07%` `6/6` L2 reuse), `C=16` `+0.22%` (`100% 0-ULP`); `PRO 4500 32 GB` auto-unlocks `FP8` prefill (`24.16 → 22.17 GiB` net / `20.51` w/ `PF_W8=0`, `16K +2.68%/+2.21%`, short PF `-13.61%`, `C=16` E2E `711.9` `+5.09%`, bit-exact w/ `PRO 5000`) — **`13,868` proved** | [EN](./docs/releases/v3.16.2_report.md) / [JA](./docs/releases/v3.16.2_report.ja.md) |
| **`v3.16.1`** | `2027-01-02` | **Native `Agnes-3.1-Flash-NVFP4` (`48L` + `19.07 GiB` Host-RAM Engram + Bundled `1L NVFP4 MTP`) & `Qwen4-35B` vs `Agnes-3.1-Flash` Coding/Agentic + Dual-GPU Head-to-Head** (`effort=off` `Agnes 16/24` vs `Qwen4 15/24`, Coding `8/12` vs `7/12`; `effort=medium` `Qwen4 7/12` vs `Agnes 3/12`; `PRO 4500` MTP Prose `339.9` vs `345.0`, `C=16` `1,123.4` vs `1,125.1`; `PRO 5000` `16K` `23,264` vs `26,546`, MTP `596.3` vs `701.7`), `Muse-Glimmer` Solo `76.4` (`+10.09%`, beats Basalt `75.1`), `Qwen4` 16 GB `C=16` `651.9–876.4` (`2.97×–4.00×`), `3.03×` Parallel Cold BPE & Shared Rust PROD `93.43%` — **`13,854` proved** | [EN](./docs/releases/v3.16.1_report.md) / [JA](./docs/releases/v3.16.1_report.ja.md) |
| **`v3.16.0`** | `2027-01-01` | **Standalone `FITQ 2.0` (`3.24 bpw`) & `Muse-Glimmer` 16 GB `52/52` Resident + `MT32` (`5060 Ti` `67.4` `5.81×` / `C=2` `344.6`, `5070 Ti` `96.0` `3.36×` / `C=2` `540.9`)**, Multi-Slot Suffix-Skip & `0-ULP` `C=2` 32-Row Tree (`+20.71%`), `Qwen3.8` Wide `B<=32` (`551.1`) & `C=16` (`353.5` `+103.4%`), `Inkling-2` `C=16` (`818.9`) & 16 GB (`147.9`), `Dory2` `C=16` (`862.6` / 16 GB JSON `742.8`), `Mistral-5` `C=16` DSA (`865.2`) & 16 GB (`196.8` / `334.2`), PTX `volatile+"memory"` & `100.0%` CUDA Consts — **`13,735` proved** | [EN](./docs/releases/v3.16.0_report.md) / [JA](./docs/releases/v3.16.0_report.ja.md) |
| **`v3.15.0`** | `2026-12-31` | **`Mistral-5` & `Dory2` `C=2..16` Multi-Slot (`750.1` / `742.1 tok/s`)**, `Mistral-5` `Fp8Head` (`-5.1 GiB`, Solo `244.2`) & `B<=32` (`655.0`), `Qwen4` 16 GB Dual-Tier Pool (`18,603` PF / `763.8` DF2), `Muse-Glimmer` 16 GB `52/52` (`5.16×`) & `B=32`/`4-period` (`1,172.6`), Symmetric 3-CJK `ScriptGuard` (`#1685`), CUDA FFI Contracts & Shared `blocks/` (`89.66%` PROD) — **`13,535` proved** | [EN](./docs/releases/v3.15.0_report.md) / [JA](./docs/releases/v3.15.0_report.ja.md) |
| **`v3.14.1`** | `2026-12-29` | **6-Model × 3-GPU Live Re-Benchmark & SVG Refresh**, `Qwen3.8` Sampled MTP (`#1627`/`#1637`/`#1646`: AVX2 `7.15×`, radix sort `-34.6%`, `sum_all` `-2.3%`), `Qwen4` Shared JSON `ObjectFields` (`#1630`: `+368.8%`), `BasinKV` NVMe Cold Tier (`#1628`: `-96.1%` RAM), `#1387` `8192`-tile fix, SSOT #30 (`95.6%`) — **`12,713` proved** | [EN](./docs/releases/v3.14.1_report.md) / [JA](./docs/releases/v3.14.1_report.ja.md) |

---

## Contributing, Versioning & Credits

- **Contributing & Agent Skill**: See **[CONTRIBUTING.md](./CONTRIBUTING.md)** for local 5-Gate verification and SM120 resource rules, and **[`.agents/skills/leansonic_contribute/SKILL.md`](./.agents/skills/leansonic_contribute/SKILL.md)** for the autonomous coding agent skill.
- **Versioning Policy (`vX.Y.Z`)**: **Major (`X`)** = Lean formal spec / Trust Core changes or new LLM family support; **Minor (`Y`)** = integrated autonomous optimization milestones; **Patch (`Z`)** = pinned single-PR / hygiene / re-benchmark snapshots.
- **Acknowledgments**: `Qwen3.8` hybrid speculative decoding, side-stream Engram overlap, and wide prefill are clean-room implementations informed by MIT-licensed **[Basalt (`jesdga95/basalt`)](https://github.com/jesdga95/basalt)** and **[Strata (`Niko1221/Strata`)](https://github.com/Niko1221/Strata)**; see **[CREDITS.md](./CREDITS.md)** for subsystem attributions and Lean 4 proof coverage.
- **License**: MIT License — see **[LICENSE](./LICENSE)**.
