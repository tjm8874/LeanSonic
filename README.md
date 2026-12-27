# LeanSonic

LeanSonic is a Lean 4-verified, zero-dependency Rust and CUDA inference engine for NVIDIA Blackwell GPUs (`sm_120a` / `sm_121a`). It pairs formal hardware proofs with an autonomous optimization pipeline to run 6 next-generation hybrid MoE, dense SWA/NoPE, and looped LLMs — **`Mistral-5-Nano` (`NemoChonk-Nano-95B-A7B`)**, **`Qwen4-35B-A3B`**, **`Muse-Glimmer-1.5-30B`**, **`Inkling-2-Mini`**, **`Qwen3.8-Flash-Next`**, and **`Dory2.0-4B`** — at bit-exact (`0-ULP`) parity.

[English](./README.md) | **[日本語ドキュメント](./README.ja.md)** | **[Latest Release (`v3.12.0`)](https://github.com/tjm8874/LeanSonic/releases/tag/v3.12.0)** | **[`v3.12` Architecture](./docs/V3_ARCHITECTURE.md)** | **[Release Archive (`v0.1.0`–`v3.12.0`)](./docs/releases/INDEX.md)** | **[Kernel & Architecture Map](./docs/ARCHITECTURE_AND_KERNEL_MAP.md)**

---

## Latest Blackwell Benchmarks (`v3.12.0` / `main`, `sm_120a`)

Verified on `v3.12.0` (`11,821` Lean 4 theorems / `196` modules) with `compute-sanitizer --padding 65536` (`0 errors`, `0 sorry`, `0` custom axioms, `11` modularity warnings, Critical Domain consts/fns/branches/loops `100.0%` guarded & verified / `0` magic literals, `135/135` faithfulness mutations killed), **`0-ULP` greedy/Top-K parity** (`Solo == MTP == DFlash2 == loop_draft == C=1..32 pc=6 == DMTP == ExpPack == --engram-ssd == JSON Grammar`), **`v3.7.0` `Muse-Glimmer-1.5-30B-NVFP4` `17/17` 3-way clean sweep** vs Official `muse-inference v0.1.0rc6` & `Basalt v0.10.0` (`RTX PRO 5000 72 GB` **`9/9`** & `RTX PRO 4500 32 GB` **`8/8`**, [`v3.7.0` Report](./docs/releases/v3.7.0_report.md), `2026-12-19`), and same-day `Qwen4-35B-A3B` head-to-head receipts vs **`Basalt v0.8.0 (bb70ebecd4)`** on `RTX PRO 5000 72 GB` (`NVFP4` **`8/8`**, `INT8` **`7/8`**, total **`15/16`**) & `RTX PRO 4500 32 GB` (**`5/6`**) ([`v3.6.0` Showdown](./docs/benchmarks/rival_basalt_080_qwen4_20261218.md), `2026-12-18`) plus physical `RTX 5070 Ti 16 GB` ([`2026-12-16` receipt](./docs/benchmarks/rival_basalt_080_qwen4_20261216.md)).
*Glossary:* **NVFP4** = 4-bit Blackwell FP4 weights/KV · **DFlash2** = 5-layer block-diffusion speculative drafter · **DMTP** = `Qwen3.8` block-diffusion drafter (`0 B` extra head VRAM) · **Engram SSD** = `O_DIRECT`/`io_uring` NVMe offload for N-gram embeddings · **0-ULP** = bit-exact output match vs solo decode.

### 1. Workstation Tier (`NVIDIA RTX PRO 5000 72 GB` / `32 GB` Blackwell)

![RTX PRO 5000 72GB v3.4.0 Benchmark Infographic](./docs/benchmarks/rtx_pro5000_72gb_v340.svg)

| Model & Profile | Resident VRAM | `16K` Prefill | Solo (`B=1`) | Speculative (`C=1`) | Peak Parallel (`C=16–32`) | Max Context |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **`Mistral-5-Nano` (`95B-A7B`) ★** | **`28.5 GiB`** (`32 GB` offload) / **`48.5 GiB`** (`72 GB`) | **`12,842 tok/s`** (`PRO 5000`) / **`9,097`** (`PRO 4500` `+20.1%`; `64K` **`8,517`**) | — *(Native MTP)* | **`378.2 tok/s`** (`PRO 5000`) / **`299.6`** (`PRO 4500` JSON `+9.5%`, `Conv 191.5`, `Prose 196.3`) | — | **`64K`** (`INT8` KV `< 330 MiB`) |
| **`Qwen4-35B-A3B NVFP4` ★** | **`20.1 GiB`** | **`29,802.2 tok/s`** (`NVFP4` `auto`, `27,720` `0-ULP`; `64K` `28,130`) | **`310.1 tok/s`** (`NVFP4` `prose`, `+12.4%`) | **`1,139.4 tok/s`** (`PRO 5000` `NVFP4`, `k=7`: `1,148.7` / **`882.3`** `PRO 4500`) | **`6,495 tok/s`** (`C=32` `INT8` `pc=6` E2E **`6,342`** / **`6,281`** `NVFP4`, `0-ULP`) | **`1M`** (`28.6 GiB`) / `#871` `O(1)` |
| **`Muse-Glimmer-1.5-30B NVFP4` ★** | **`16.1 GiB`** (`21.2 GiB` @ `128K`) | **`9,743 tok/s`** (`PRO 5000` / **`7,197`** `PRO 4500`; `128K` `5,665` / `4,137`) | — *(DFlash-2 default)* | **`329.1 tok/s`** (`PRO 5000` `42.5 ms` TTFT / **`239.6`** `PRO 4500` `58.0 ms`; `128K` `229.5`) | **`1,488.9 tok/s`** (`C=16` E2E **`1,310.0`** `PRO 5000` / **`1,132.7`** dec `997.5` E2E `PRO 4500`) | **`128K`** (`2.1M` opt-in `BasinKV` on `32 GB`) |
| **`Inkling-2-Mini NVFP4`** | **`18.4 GiB`** | **`15,881 tok/s`** | `194.2 tok/s` | `713 tok/s` (`DFlash2`) | — | `512K` (`BasinKV` / `#871` `64K +27.7%`) |
| **`Qwen3.8-Flash-Next` (`3.5 bpw`)** | **`40.0 GiB`** | `8,210 tok/s` | `161.5 tok/s` | `432` (`MTP`) · **`336.0`** (`#845` `DMTP` JSON `+18.3%`) | — | `256K+` (`NVFP4` KV) |
| **`Dory2.0-4B-Q8` (`K=1..4`) ★** | **`4.00 GiB`** (`6.8 GiB` @ `24K`) | **`6,828`** `BF16` / **`8,735`** `FP8` (`PRO 4500` **`4,807`** / **`6,493`**) | **`114.4`** (`K=4`; `16K` **`102.9`**, JSON **`114.0`**) / **`260.7`** (`K=1`; `PRO 4500` **`188.3`** `98.2%` SOL) | **`169.6–206.4 tok/s`** (`PRO 5000` / **`122.8–155.7`** `PRO 4500`, `0-ULP` `Suffix+loop_draft`, `tool=none` **`+25–31%`**) | — | **`32K`** (`4.8K` hit **`4.1–4.6 ms`**, ΔKV **`-99.3%`**) |

- **Fair head-to-head notes (`v3.7.0` `Muse-Glimmer-1.5-30B-NVFP4` 3-Way & `v3.6.0` `Qwen4-35B-A3B NVFP4` vs `Basalt`)**:
  - **`v3.7.0` `Muse-Glimmer-1.5-30B-NVFP4` (`2026-12-19`, vs Official `muse-inference v0.1.0rc6` & `Basalt v0.10.0`)**: **`17/17` clean sweep** across `RTX PRO 5000 72 GB` (`9/9`: `C=1` **`329.1 tok/s`** / **`42.5 ms`** TTFT, `16K/64K/128K` **`9,743 / 7,571 / 5,665`**, `C=1 128K` **`229.5`**, `C=4` **`536.4`** dec / `511.1` E2E, `C=16` **`1,488.9`** dec / `1,310.0` E2E, `C=16 16K` Avg TTFT **`14.57 s`**) & `RTX PRO 4500 32 GB` (`8/8`: `C=1` **`239.6`** / **`58.0 ms`**, `16K/64K/128K` **`7,197 / 5,499 / 4,137`**, `C=4` **`405.9`**, `C=16` **`1,132.7`** dec / `997.5` E2E, `C=16 16K` Avg TTFT **`19.66 s`** in `26.2 GiB`). *(Official delays long-prompt SSE first-token emission past an initial reasoning burst, inflating post-TTFT decode while trailing LeanSonic on end-to-end wall clock in every case.)*
  - **`v3.6.0` `Qwen4-35B-A3B NVFP4` (`2026-12-18`, vs `Basalt v0.8.0 bb70ebecd4`) — LeanSonic leads (`PRO 5000` `NVFP4` `8/8` & `INT8` `7/8`; `PRO 4500` `5/6`)**: **Adaptive Q6 (`#1188`) + `HC` `sm9k`/`sm7k` `.cs` (`#1194`)** sweep `PRO 5000 NVFP4` **`8/8`** (`struct` **`1,139.4`** [`+8.3%`], `prose` **`453.6`**, `conv` **`482.3`**, `Solo` **`310.1`** [`+12.4%`], `16K/64K` `auto` **`29,802 / 28,130`**) and lift `INT8` to `7/8` (`prose` **`492.1`** [`+14.2%`], `C=32` **`6,495` dec / `6,342` E2E**), plus `PRO 4500` `struct` **`882.3`**, `prose` **`400.3`**, Solo **`244.7`**.
  - **Where `Basalt v0.8.0` leads (`Qwen4-35B-A3B`)**: `PRO 5000 INT8` `conv` (`511.9` vs `488.3`, `-4.6%`; window time `5.02` vs `5.23 ms/w`, gap is window count `105w` vs `94–101w`), `PRO 4500 INT8` `conv` (`396.8` vs `389.8`), default `0-ULP` `16K/64K NVFP4` (`27,766` vs `27,720` / `26,560` vs `26,096`), and `16 GB` `Official NVFP4` (`#1191` opt-in unified cache).
- **Reproduce & Full Receipts**: **[1-Command Repro (`tools/repro_headline.sh`)](./docs/benchmarks/README.md)** · [**`v3.8.0` `Mistral-5-Nano` Report**](./docs/releases/v3.8.0_report.md) ([Receipt](./docs/benchmarks/nemochonk_pro4500_basalt490_20261220.md)) · [**`v3.7.0` Muse-Glimmer 3-Way**](./docs/releases/v3.7.0_report.md) ([`PRO 5000`](./docs/benchmarks/muse_glimmer_3way_v370_pro5000.json) / [`PRO 4500`](./docs/benchmarks/muse_glimmer_3way_v370_pro4500.json)) · [**`v3.6.0` `Qwen4`**](./docs/benchmarks/rival_basalt_080_qwen4_20261218.md) · [**`v3.5.0`**](./docs/benchmarks/rival_basalt_080_qwen4_20261217_v350.md) · [**`v3.4.0`**](./docs/benchmarks/rival_basalt_080_qwen4_20261217.md).

### 2. Real 16 GB Consumer Tier (`NVIDIA GeForce RTX 5070 Ti 16 GB`, `v3.3.0–v3.8.2`)

Four verified modes on physical `RTX 5070 Ti 16 GB` (`583 MiB` active desktop VRAM, `100% 0-ULP`, `0 OOM`, `memcheck 0 errors`): **Zero-Spill Speed (`Qwen4 FLIST 3.0 bpw`, `40/40 VRAM` — `DFlash2` `499.4 tok/s` `struct`, `C=4` `510.5`, `16K` Prefill `11,499`, Solo `177.5`)**, **Max-Accuracy & Ultra-Long Context (`Qwen4 Official NVFP4`, `26/40 VRAM` — Solo `190.9`, `C=4` `497.9`, `16K` `10,195`, VMM CoW `C=4 32K` `9.56×`, `BF16` Engram SSD + BasinKV `2M–20M`)**, **`Muse-Glimmer-1.5-30B-NVFP4` ([16 GB Recipe](./docs/MUSE_GLIMMER_16GB_RECIPE.md): `41/52` async offload + `DFlash2` + `BasinKV`, peak `14.56 GiB`, `16K` `3,165` / `64K` `2,273 tok/s`, `#1298` `64K` decode `91.8–121.8 tok/s`)**, and **`Mistral-5-Nano` (`95B-A7B`, Elastic VMM + Dual-Bus + `#1319` Resident-First: `12.86 GiB`, `119/512` slots, `16K` `6,256` / `64K` `6,094 tok/s`, `7.88×` cold speedup)**:

![RTX 5070 Ti 16GB v3.3.0 Benchmark Infographic](./docs/benchmarks/rtx5070ti_16gb_v330.svg)

| Host RAM | Engram in Host RAM | Engram on NVMe SSD (`--engram-ssd`) | Recommended Multi-Slot Parallel (`512K` / `1M`) |
| :---: | :---: | :---: | :--- |
| **32 GB** | OOM / Swap (`33.2 > 32 GB`) | **`18.5 GiB` KV → `~3.2M` tok** | **`512K × 4 = 2M`** (`11.25 GiB` KV, zero swap) |
| **64 GB** | `30.2 GiB` KV → `~5.4M` tok | **`50.5 GiB` KV → `~9.0M` tok** | **`1M × 8 = 8M`** / **`512K × 16 = 8M`** |
| **96 GB** | `62.2 GiB` KV → `~11.1M` tok | **`82.5 GiB` KV → `~14.6M` tok** | **`1M × 10 = 10M`** (RAM) / **`1M × 14`** (SSD) |
| **128 GB** | `94.2 GiB` KV → `~16.8M` tok | **`114.5 GiB` KV → `~20.3M` tok** | **`1M × 16 = 16M`** (RAM) / **`1M × 20`** (SSD) |

| Real `RTX 5070 Ti` Speed (`FLIST 3.0 bpw`, `40/40 VRAM`) | **`11,499 tok/s`** (`16K` Cold Prefill) | **`499.4 tok/s`** `DFlash2` `struct` (`+11.0%`) | **`510.5 tok/s`** `C=4` (`127.6/slot`) |
| :--- | :---: | :---: | :---: |
| Real `RTX 5070 Ti` Speed (`Official NVFP4`, `v3.3.0`) | **`10,195 tok/s`** (`16K` `auto` / `10,167` `0-ULP`) | **`190.9 tok/s`** Solo (`583 MiB` desktop) | **`497.9 tok/s`** shared `C=4` (`0 OOM`) |
| **`Muse-Glimmer-1.5-30B`** + `DFlash2` + `BasinKV` ([**16 GB Recipe**](./docs/MUSE_GLIMMER_16GB_RECIPE.md)) | **`3,165 tok/s`** (`16K`) / **`2,273`** (`64K`) | **`35.9–43.2 tok/s`** Code · **`64.0–77.8`** JSON | **`14.56 GiB`** peak (`41/52`, `0-ULP`) |
| **`Mistral-5-Nano` (`95B-A7B`)** + Elastic VMM ([`#1313`](./docs/benchmarks/nc_1313_16gb_tuning_loop_20261221.md) / [`#1319`](./docs/benchmarks/nc_1319_dual_bus_resident_first_20261221.md)) | **`6,256 tok/s`** (`16K`) / **`6,094`** (`64K`) | **`124.9`** Conv · **`146.8`** JSON · **`128.9`** Prose *(warm `N=3` ABBA; cold `120.5/134.7/119.4`)* | **`12.86 GiB`** (`119/512`, Dual-Bus + Resident-First) |

*(Note: Context columns reflect `Official NVFP4` Bevy Spill + BasinKV + `--engram-ssd`; see full receipts in [`rival_basalt_080_qwen4_20261216.md`](./docs/benchmarks/rival_basalt_080_qwen4_20261216.md) and [`rtx5070ti_16gb_comprehensive_768_20261213.md`](./docs/benchmarks/rtx5070ti_16gb_comprehensive_768_20261213.md). `FLIST 3.0 bpw` runs `40/40 VRAM` Zero-Spill with even more Host RAM free. For `Mistral-5-Nano` 16 GB, prefill uses [`#1313`](./docs/benchmarks/nc_1313_16gb_tuning_loop_20261221.md) (`16K`/`64K` steady) and decode uses the final `v3.8.2` idle `N=3` ABBA receipt [`#1319`](./docs/benchmarks/nc_1319_dual_bus_resident_first_20261221.md) (`27/27` wins over `#1313` baseline; single-run `#1313` tuning sweep peaked at `127.0`/`151.5`/`118.4`).)*

---

## Why `LeanSonic`?

1. **Formal Guardrails Against Blackwell Hardware Cliffs**: Hand-tuned CUDA kernels on `sm_120` routinely hit discrete cliffs—crossing the `64 KiB → 100 KiB` SMEM carveout boundary (shrinking L1 from `64 KiB` to `28 KiB`), `union Smem` stage aliasing, register spills (`STACK > 0`), or `1-ULP` reduction drift across looped/recurrent layers. Layer 1 (`spec/`) proves resource, non-aliasing, `O_DIRECT` alignment, and `0-ULP` laws across **`11,821` Lean 4 theorems** (`0 sorry`, `0` custom axioms) and generates Rust/CUDA headers directly.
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
| **Mistral-5-Nano (`NemoChonk-Nano-95B-A7B`)** | https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview | Algebraic `MXFP4→NVFP4` (`32` GDP + `8` DSA, `512` MoE + built-in 3-tok `MTP` + Elastic VMM, `INT8` 64K KV; `12.9 GiB` 16 GB / `28.5 GiB` 32 GB / `48.5 GiB` 72 GB) | **16 – 72 GB+** |
| **Qwen4-35B-A3B-NVFP4** | https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4 | ModelOpt NVFP4 MoE + `Preset B`/`A` (`20.09 GiB` VRAM; `16 GB` Bevy Spill + `--engram-ssd`, `1M` ctx on `32 GB` via `--kv nvfp4`) | **16 – 32 GB+** |
| **Qwen4-35B-A3B-Dflash2** | https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2 | 5-layer Block-Diffusion drafter (`--drafter <dir>` + `TAPS`/`CurveK` `--spec auto`, Batched `C=1..32`, `0-ULP`) | +0.8 GB |
| **Qwen4-35B-A3B-FP8 (Official)** | https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8 | Official OCP FP8 E4M3fn MoE + FP8 PLE Engram (`40/40` VRAM, up to `1M` FP16/NVFP4 KV on 72 GB) | 48 – 96 GB |
| **Qwen4-35B-A3B (BF16 Source)** | https://huggingface.co/Qwen/Qwen4-35B-A3B | Unquantized BF16 input for `leansonic quantize-flist` (`5.0 bpw` / `3.0 bpw`) | 16 GB+ (FLIST) |
| **Muse-Glimmer-1.5-30B-NVFP4** | https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4 | Native ModelOpt NVFP4 52L (`3:1` SWA + Global NoPE, `14.67 GiB` unified weights, `C=1..16`, `BasinKV` `2.1M` ctx; [16 GB Recipe](./docs/MUSE_GLIMMER_16GB_RECIPE.md)) | **16 – 32 GB+** |
| **Muse-Glimmer-1.5-30B-NVFP4-assistant** | https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant | 5-layer NVFP4 `DFlash-2` drafter (`block=16`, auto-discovered from sibling `*-assistant` dir or `LEANSONIC_DFLASH2_DIR`, Batched `C=1..16`) | +~2 GiB |
| **Inkling-2-Mini (Official)** | https://huggingface.co/thinkingmachines/Inkling-2-Mini | NVFP4 + MXFP8 + BF16 (`24 → 48` Looped visits, `tiktoken/`, `mtp.safetensors`) | 24 – 32 GB+ |
| **Inkling-2-Mini DFlash 2** | https://huggingface.co/incoai/Inkling-2-Mini-DFlash2 | 5-layer Block-Diffusion drafter (`LEANSONIC_DFLASH2_DIR` / `--drafter`) | +1.0 GB |
| **Inkling-2-Mini (BF16 Source)** | https://huggingface.co/orcarouter/Inkling-2-Mini-abliterated | Unquantized BF16 input for `leansonic quantize-flist` → `13 GB` 16 GB Zero-Spill pack | 16 GB+ (FLIST) |
| **Qwen3.8-Flash-Next (Official)** | https://huggingface.co/Qwen/Qwen3.8-Flash-Next | `3:1` GDN + QSA + `512`-Expert MoE + `51B` Engram (`quantize-flist --bpw 3.5` → `40 GiB` VRAM) | 48 – 72 GB+ |
| **Dory2.0-4B (`Q8_K_XL`)** | https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B | Elastic recurrent loops (`K=1..4`) + `0 B` extra-weight `0-ULP` `loop_draft` (`4.00 GiB` weights, `BF16` `KLD < 0.002`) | **8 – 16 GB+** |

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
│  • 11,821 theorems across 196 modules (`0 sorry`, `0` custom axioms)         │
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
| **Gate 0** | Immutable Core | `ci/check_immutable_core.py` | Blocks autonomous PRs from modifying `Axioms.lean`, `ci/`, `.github/`, `CODEOWNERS`, or `benches/goldens/`. |
| **Gate 1** | Formal Proofs | `lake build` + `ci/check_lean_axioms.py` | Zero `sorry`, zero `native_decide`, zero custom `axiom`; exact sync across all `8` Lean-generated SSOT files. |
| **Gate 2** | SASS & Hygiene | `ci/audit_sass.py` + `tools/check_hygiene.py` | `STACK: 0` (`sm_120a`/`sm_121a`), `odd_UR_LDGSTS: 0`, `clippy -D warnings`, `> 500 KiB` bloat & link/privacy guards. |
| **Gate 3** | Numerical Parity | `leansonic verify-parity` + `memcheck` | `0-ULP` parity (`Solo == MTP == DFlash2`, `C=1 == C=64`, `-p == serve`) + `compute-sanitizer --padding 65536` (`0 errors`). |
| **Gate 4** | Hardware Perf | `ci/abba_stat_gate.py` | Interleaved `ABBA × N` paired bootstrap 95% CI non-regression on isolated Blackwell runners. |
| **Gate 5** | Release Loop | `.github/workflows/autonomous_loop.yml` | Serialized merge queue validation + automated Linux `x86_64` binary packaging & GitHub Release publication. |

---

## Latest Releases (Top 5)

Full engineering archive (`v0.1.0` – `v3.12.0`): **[GitHub Releases](https://github.com/tjm8874/LeanSonic/releases)** • **[`docs/releases/INDEX.md`](./docs/releases/INDEX.md)** ([日本語索引](./docs/releases/INDEX.ja.md)).

| Release | Date (UTC) | Highlights | Report |
| :--- | :---: | :--- | :---: |
| **`v3.12.0`** | `2026-12-26` | **Composable Model-Block Architecture & Lean 4 `ModelBlueprint` (`#1529`), Cross-Model Shared Layer (`#1527`), `Muse-Glimmer` SWA Checkpoints/Reuse (`#1522`/`#1535`/`#1536`), `Dory2` Masked Head/JSON Row-7/WY-Suffix (`#1508`/`#1509`/`#1518`/`#1519`), Tool Fast Paths (`#1502`/`#1513`/`#1514`/`#1523`/`#1524`), `kraken` `BitVec 64` (`#1533`), SSOT #23–#24 (`#1501`/`#1520`) & Hive Phase 3 (`#1498`)**: Plan A `Muse-Glimmer` (`~67 LOC`) + DFlash-2 CUDA Graph (`686.96`/`507.38 tok/s`, `+0 B`) & Plan B `Dory2` (`~54 LOC`, TTFT `-81.6%/-82.0%`) on `blocks/` + `BlueprintEngine`; Shared Rust `46.37%`/`49.57%` & CUDA `15.63%`; CUDA Const SSOT `84.5%`; **`11,525` proved (`186` modules, `0 sorry`)** | [EN](./docs/releases/v3.12.0_report.md) / [JA](./docs/releases/v3.12.0_report.ja.md) |
| **`v3.11.0`** | `2026-12-25` | **LeanSonic Private Hive (`#1498` Phase 1+2), Independent Aeneas/Charon Refinement Pilot (`#1499`), `Dory2.0-4B` Strict JSON `2.72×` / `19.6K` Resend `13,507×` / Row-6 Fork `5.57×` / Spec Clamp `+23.6%` (`#1477`–`#1497`), & SSOT Audit #22 + `trust-lean`/`KernelArmor`/`SafeFFI` (`#1481`/`#1488`)**: Private Hive (`serve-coord`/`worker`/`sync`/`watch`/`publish`, `0` Gate 0 touches, `0` external crates, `6/6` E2E, concurrent Dual-Blackwell `12` trials `0%` dup, `PRO 5000` `+3.64%`/`+1.81%` Gate 4 PASS); Aeneas/Charon `7` prod fns → `11/11` theorems + `7/7` real mutation kills; `Dory2.0-4B` strict JSON `308.2`/`224.8` (`2.70×`/`2.72×`), `19.6K` resend `0.394/0.413 ms`, Row-6 fork `5.43×/5.57×`; **`11,056` proved (`174` modules, `0 sorry`)** | [EN](./docs/releases/v3.11.0_report.md) / [JA](./docs/releases/v3.11.0_report.ja.md) |
| **`v3.10.4`** | `2026-12-24` | **`Dory2.0-4B` Multi-Turn Prefix Cache (`227×–344×` Live KV `#1453` + `-99.3%` Host KV Δ-Share `#1472`), `tool_choice="none"` Spec Decode (`+25–31%`, `#1473`), GPU Masked JSON (`99.7%` Solo, `#1454`), `BF16` Prefill Default + Opt-In FP8 MLP Cache (`#1457`–`#1459`), Lachesis PTX/IEEE 754 (`#1450`), & SSOT Audits #20–21 (`#1442`/`#1465`)**: `4,849` exact hit `4.64/4.10 ms`, `4,849+32` save `-92.7%`/`-92.4%` (`nsys -377.4 MB`, `+0 B` VRAM); `tool=none` `512→512` `PRO 5000` `+25.4%` / `PRO 4500` `+30.9%` (`0-ULP`, `auto` `-0.00%`); `BF16` `4K/16K` `7,392/6,828` & opt-in FP8 `9,668/8,735`; **`10,559` proved (`165` modules, `0 sorry`)** | [EN](./docs/releases/v3.10.4_report.md) / [JA](./docs/releases/v3.10.4_report.ja.md) |
| **`v3.10.3`** | `2026-12-24` | **`Dory2.0-4B` `3.0×–3.3×` Prefill Compute SOL (`9,821` / `8,844` / `8,464 tok/s`), `16K–32K` GQA-3 `uint4` Split-KV (`+61.5%` / `102.6 tok/s`), & `98.1%` Copy SOL `192`-CTA GDP (`#1452`)**: Dynamic chunk (`512..4096`), `HMMA.16816` FP16 WY-GDP (`3×3` exact FP32 `(I+L)^-1`, `s_kt[64][50]` 0 bank conflicts), `BQ=64, BK_KV=32` FA2, Spatial Conv1d, & `cuBLASLt` FP8/BF16 (`PRO 5000` `4K/16K/19.6K` `9,821/8,844/8,464`; `PRO 4500` `7,261/6,541/6,282`); GQA-3 `uint4` Split-KV (`16K` `102.6` / `75.9`, `32K` `91.7` / `68.2`, `36/36` ABBA, `0-ULP`); `192`-CTA GDP (`24/24` wins: `PRO 5000` `260.6`/`114.3`/`169.3`; `PRO 4500` `188.2` **`98.1%` SOL**); `STL_LDL=0`, 4-tool sanitizer `0 errors`, **`10,158` proved (`156` modules, `0 sorry`)** | [EN](./docs/releases/v3.10.3_report.md) / [JA](./docs/releases/v3.10.3_report.ja.md) |
| **`v3.10.2`** | `2026-12-24` | **`Dory2.0-4B` Recurrent-Depth SOL (`96.4%` Copy SOL), Seam/Adapter Fusion, Zero-Weight `SuffixDrafter` (`+27.8%` / `206.4 tok/s`), & Zero-Clone Tiered Prefix Cache (`97.5×`, Closes `#1447`)**: `ad_up_res_q8` (`-192` launches @ `K=4`) + `bf16_state_update_exit` + `seam_entry(512)` (`PRO 5000`: `K=1` `253.4`, `K=4` `110.9`/`165.0`, `struct` `199.2` / `DynG` `206.4`; `PRO 4500`: `K=1` `184.8` **`96.4%` SOL**, `K=4` `81.5` **`95.3%` SOL**, Fixed **`98.0%` SOL**, `struct` `149.8` / `155.7`); Zero-Clone Prefix Cache **`80.8×–97.5×`** (`26 ms`) + `Input-14` tier (`4.24×` less RAM); `100% 0-ULP`, `STL_LDL=0`, **`10,136` proved (`155` modules, `0 sorry`)** | [EN](./docs/releases/v3.10.2_report.md) / [JA](./docs/releases/v3.10.2_report.ja.md) |

---

## Contributing, Versioning & Credits

- **Contributing & Agent Skill**: See **[CONTRIBUTING.md](./CONTRIBUTING.md)** for local 5-Gate verification and SM120 resource rules, and **[`.agents/skills/leansonic_contribute/SKILL.md`](./.agents/skills/leansonic_contribute/SKILL.md)** for the autonomous coding agent skill.
- **Versioning Policy (`vX.Y.Z`)**: **Major (`X`)** = Lean formal spec / Trust Core changes or new LLM family support; **Minor (`Y`)** = integrated autonomous optimization milestones; **Patch (`Z`)** = pinned single-PR / hygiene snapshots.
- **Acknowledgments**: `Qwen3.8` hybrid speculative decoding, side-stream Engram overlap, and wide prefill are clean-room implementations informed by MIT-licensed **[Basalt (`jesdga95/basalt`)](https://github.com/jesdga95/basalt)** and **[Strata (`Niko1221/Strata`)](https://github.com/Niko1221/Strata)**; see **[CREDITS.md](./CREDITS.md)** for subsystem attributions and Lean 4 proof coverage.
- **License**: MIT License — see **[LICENSE](./LICENSE)**.
