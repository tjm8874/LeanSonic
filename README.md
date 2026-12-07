# LeanSonic

**Lean 4-Verified Minimalist NVIDIA Blackwell Inference Engine & Zero-Human-Review Autonomous Optimization Pipeline** for next-generation Hybrid Linear/Sparse MoE & Looped LLMs (**`Qwen4-35B-A3B`**, **`Inkling-2-Mini`**, and **`Qwen3.8-Flash-Next`**).

[English](./README.md) | **[日本語ドキュメント](./README.ja.md)** | **[Latest Release (`v2.19.0`)](https://github.com/tjm8874/LeanSonic/releases/tag/v2.19.0)** | **[Release Archive](./docs/releases/INDEX.md)** | **[Kernel & Architecture Map](./docs/ARCHITECTURE_AND_KERNEL_MAP.md)**

---

## Latest Blackwell Benchmarks (`v2.19.0`, `sm_120a`)

Measured with interleaved `ABBA` rounds, `compute-sanitizer --padding 65536` (`0 errors`), `2,158` Lean 4 theorems (`0 sorry`, `0` custom axioms), and **`100% 0-ULP` greedy parity** (`Solo == MTP == DFlash2 == C=1..32 == --engram-ssd`).
Receipts: **[Rival Watch `v2.16.0` vs `Basalt v0.7.1`](./docs/benchmarks/rival_basalt_v071_qwen4_20261207_v2160.md)** • **[`MTP 1207` ABBA (`v2.18.1`)](./docs/benchmarks/qwen4_mtp_1207_abba_20261207.md)** • **[16 GB `RTX 5070 Ti` Ceiling (`v2.19.0`)](./docs/benchmarks/qwen4_16gb_ceiling_562_563_20261207.md)** • **[3-Model Roofline](./docs/benchmarks/pro5000_3model_16k_2k_step5.md)**.

### 1. High-Throughput Workstation Tier (`NVIDIA RTX PRO 5000 72 GB` / `32 GB` Blackwell)

| Model & Profile | Resident VRAM (+ Engram) | `16K` / `64K` Prefill (`tok/s`) | Solo Decode (`B=1`, `tok/s`) | Speculative `C=1` (`tok/s`) | Batched `C=4 / 8 / 32` (`tok/s`) | Max Context (`--kv nvfp4`) |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **`Qwen4-35B-A3B NVFP4` (`v2.16–2.19`) ★** | **`20.09–22.5 GiB`** (+ `20.3 GiB` RAM or **`0.25 GiB` SSD**) | **`23,767.9` / `22,349.3`** (`FP16`: **`23,218.9` / `21,721.3` `#1`**) | **`275.7` (`#1`, `+6.4%` vs Basalt)** | **`875–920`** (`DFlash2`) / **`+7.6%` (`MTP 1207`)** | **`1,960.7` / `2,600.8` / `3,841.3`** (`#1`, `+39.1%`) | **`1M` in `28.57 GiB` VRAM** (`32 GB` GPU) |
| **`Inkling-2-Mini` (Official `NVFP4`)** | **`18.38 GiB`** (`0 B` Engram, `48` Looped visits) | **`15,881.0`** / — | `194.2` | `713.2` (`DFlash2`) | `402.4` (`16 GB` `C=8`) | `512K` (`BasinKV`) |
| **`Qwen3.8-Flash-Next` (`FLIST 3.5 bpw`)** | **`~40.0 GiB`** (+ `27.6 GiB` `HostPinned` Engram) | `8,080.3` / — | `161.5` | `432.2` (`MTP+Suffix`) | — | `256K+` (`NVFP4` KV) |

### 2. Real 16 GB Consumer Tier (`NVIDIA GeForce RTX 5070 Ti 16 GB`, `v2.19.0`)

With **In-Place NVFP4 QSA KV (`5,760 B/tok`, `-71.9%` vs FP16)**, **BasinKV (`11.25 MiB/slot` VRAM Hot Basin)**, **StateTier INT8 (`-74.22%` parked GDN state)**, and **Engram NVMe SSD `O_DIRECT` (`--engram-ssd`, freeing `20.3–38.1 GiB` RAM at `-0.3%` Decode / `-4.3%` 32.7K Prefill)**:

![RTX 5070 Ti 16GB Practical Ceiling Infographic](./docs/benchmarks/rtx5070ti_16gb_ceiling_v2190.svg)

| Host RAM | Engram in Host RAM | Engram on NVMe SSD (`--engram-ssd`) | Recommended Multi-Slot Parallel (`512K` / `1M`) | Real `RTX 5070 Ti` Speed (`Qwen4 NVFP4`) |
| :---: | :---: | :---: | :--- | :--- |
| **32 GB** | OOM / Swap (`33.2 > 32 GB`) | **`18.5 GiB` KV → `~3.2M` tok** | **`512K × 4 = 2M`** (`11.25 GiB` KV, zero swap) | **`60.3 tok/s`** (`2K`/`16K` Solo, `0-ULP`) |
| **64 GB** | `30.2 GiB` KV → `~5.4M` tok | **`50.5 GiB` KV → `~9.0M` tok** | **`1M × 8 = 8M`** / **`512K × 16 = 8M`** | **`56.7 tok/s`** (`64K` Solo, `-6.0%`) |
| **96 GB** | `62.2 GiB` KV → `~11.1M` tok | **`82.5 GiB` KV → `~14.6M` tok** | **`1M × 10 = 10M`** (RAM) / **`1M × 14`** (SSD) | **`148.6 tok/s`** (`C=4`, `37.1 tok/s/slot`) |
| **128 GB** | `94.2 GiB` KV → `~16.8M` tok | **`114.5 GiB` KV → `~20.3M` tok** | **`1M × 16 = 16M`** (RAM) / **`1M × 20`** (SSD) | **`219.5 tok/s`** (`C=8`, `27.4 tok/s/slot`) |

---

## Why `LeanSonic`?

1. **Formal Guardrails Against Blackwell Hardware Cliffs**: Hand-tuned CUDA kernels on `sm_120` routinely hit discrete cliffs—crossing the `64 KiB → 100 KiB` SMEM carveout boundary (shrinking L1 from `64 KiB` to `28 KiB`), `union Smem` stage aliasing, register spills (`STACK > 0`), or `1-ULP` reduction drift across looped/recurrent layers. Layer 1 (`spec/`) proves resource, non-aliasing, `O_DIRECT` alignment, and `0-ULP` laws across **`2,158` Lean 4 theorems** (`0 sorry`, `0` custom axioms) and generates Rust/CUDA headers directly.
2. **Zero-Human-Review Autonomous Optimization**: Locking human intent into an **Immutable Trust Core** (`Gate 0`: `Axioms.lean`, `ci/`, `.github/`, `CODEOWNERS`) allows AI agents to run an unattended **`Issue → PR → 5 Machine Gates → Merge → Release`** loop without reward hacking or cross-model regressions (`ChangeImpactAndNonInterference.lean`).
3. **Zero Third-Party Rust Dependencies**: Pure Rust `std` workspace (`leansonic-core`, `leansonic-tuner`, `leansonic-cli`) with native CUDA Driver/NVRTC loading and opt-in zero-overhead NVTX v3 instrumentation (`--features nvtx`).

> *"I designed this architecture so humans only participate in defining the Lean specification (Major releases), while AI agents automatically improve everything else (Minor releases)—continuously optimizing for as long as tokens last. All I wanted as a human was to toss Issues into that autonomous improvement loop."*

---

## 3-Command Quickstart

```bash
# 1. Build the zero-dependency Rust CLI & run all local verification gates (Gates 0–3 + Hygiene)
git clone https://github.com/tjm8874/LeanSonic.git && cd LeanSonic
cargo build --release -p leansonic-cli
./tools/check_all_gates.sh

# 2. Run single-shot inference (`-p`) or reproducible 16K->2K benchmark (`bench`)
./target/release/leansonic --weights ./weights/Qwen4-35B-A3B-NVFP4 --drafter ./weights/Qwen4-35B-A3B-Dflash2 \
  --kv nvfp4 --spec auto -p "Implement an iterative quicksort in Rust." --max-tokens 256
./target/release/leansonic bench --weights ./weights/Qwen4-35B-A3B-NVFP4 --drafter ./weights/Qwen4-35B-A3B-Dflash2 \
  --kv nvfp4 --spec auto --tokens synth:16384 --gen 2048 --repeat 3

# 3. Launch OpenAI-compatible HTTP + SSE server (add `--engram-ssd --basin-kv` on 16 GB GPU / 32–64 GB RAM)
./target/release/leansonic serve --weights ./weights/Qwen4-35B-A3B-NVFP4 --drafter ./weights/Qwen4-35B-A3B-Dflash2 \
  --kv nvfp4 --spec auto --host 127.0.0.1 --port 8080
```

Query the running server or run companion verification suites (`canary`, `eval-kld`, `multiseq`, `impact`):

```bash
curl -N http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Hello Blackwell"}],"max_tokens":64,"stream":true}'

# Long-context 128K needle canary, teacher-forced KLD audit, and Lean 4 kernel impact lookup
./target/release/leansonic canary --weights "$MODEL_DIR" --long
./target/release/leansonic eval-kld --weights "$MODEL_DIR" --ref "$REF_KLD" --q4-mode prefill-all
./target/release/leansonic impact --trace-kernel q4_pf_moe_nvfp4_up_w4a4_bm64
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
leansonic init-config --preset 16gb-qwen4 --output leansonic.json

# Launch with config.json (add `--engram-ssd` for 32/64 GB Host RAM) & inspect SHA-256 receipt
leansonic --config leansonic.json --engram-ssd serve
leansonic dump-config --config leansonic.json
```

- **Tuned `RTX 5070 Ti 16 GB` Configs**: [`docs/configs/qwen4_16gb_rtx5070ti_server.json`](./docs/configs/qwen4_16gb_rtx5070ti_server.json) & Japanese anti-Simplified-Chinese profile [`docs/configs/qwen4_16gb_rtx5070ti_jp_no_simplified.json`](./docs/configs/qwen4_16gb_rtx5070ti_jp_no_simplified.json)
- **Parameter Reference & Migration**: [`docs/CONFIG_REFERENCE.md`](./docs/CONFIG_REFERENCE.md) • [`docs/MIGRATION_v2.md`](./docs/MIGRATION_v2.md) ([日本語](./docs/MIGRATION_v2.ja.md))

---

## Three-Layer Hybrid Architecture & 5 Machine Gates

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│ Layer 1: Lean 4 Formal Specification & Verified Codegen (`spec/`)            │
│  • 2,158 theorems across 36 modules (`0 sorry`, `0` custom axioms)           │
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

Full engineering archive (`v0.1.0` – `v2.19.0`): **[GitHub Releases](https://github.com/tjm8874/LeanSonic/releases)** • **[`docs/releases/INDEX.md`](./docs/releases/INDEX.md)** ([日本語索引](./docs/releases/INDEX.ja.md)).

| Release | Date (UTC) | Highlights | Receipt / Tag |
| :--- | :---: | :--- | :---: |
| **`v2.19.0`** | `2026-12-07` | **16 GB Blackwell Practical Ceiling (`#562` + `#563`)**: Zero-transcode `Nvfp4QsaBasinStore` (`5,760 B/tok`, `11.25 MiB/slot` Hot Basin) + `--engram-ssd` NVMe `O_DIRECT` parallel `pread` (`-20.3..38.1 GiB` RAM, `-0.3%` Decode / `-4.3%` 32.7K Prefill, `0-ULP`, `memcheck 0 errors`); verified on real **`RTX 5070 Ti 16 GB`** (`60.3 tok/s` `16K`, `56.7 tok/s` `64K`, `148.6` `C=4`, `219.5 tok/s` `C=8`) + `16gb-qwen4` preset & Japanese anti-Simplified-Chinese configs | [Release](https://github.com/tjm8874/LeanSonic/releases/tag/v2.19.0) / [Receipt](./docs/benchmarks/qwen4_16gb_ceiling_562_563_20261207.md) |
| **`v2.18.1`** | `2026-12-07` | **Upstream `Qwen4-35B-A3B` MTP `1207` (`b5e5f103d0`) Verification (`#559`)**: N=5 interleaved `ABBA` vs old `1203` & `DFlash 2` — **`+7.56%`** 5-domain mean, **`struct_json +20.84%`**, **`long_16k +8.91%`** (beating `DFlash 2`), `0-ULP` parity, `memcheck 0 errors` | [Release](https://github.com/tjm8874/LeanSonic/releases/tag/v2.18.1) / [Receipt](./docs/benchmarks/qwen4_mtp_1207_abba_20261207.md) |
| **`v2.18.0`** | `2026-12-07` | **StateTier (`arXiv:2612.07603`, `#554`)**: Run Exact, Rest Compressed GDN resting value-axis `INT8` (`-74.22%` / `3.879×` parked slots, `0.0478 ms/slot` VRAM restore, **`20.47×`** `16K` multi-turn speedup, `REG:20 STACK:0`, `memcheck 0 errors`) | [Release](https://github.com/tjm8874/LeanSonic/releases/tag/v2.18.0) |
| **`v2.17.0`** | `2026-12-07` | **In-Place NVFP4 QSA Sparse KV (`#543`)**: `5,760 B/tok` (`-44.2%` vs INT8 / `-71.9%` vs FP16), **`1M` context in `28.57 GiB` VRAM** on `32 GB` GPU, `128K` Needle `2/2 PASS`, `Solo == MTP == DFlash2` `0-ULP`, `memcheck 0 errors` | [Release](https://github.com/tjm8874/LeanSonic/releases/tag/v2.17.0) |
| **`v2.16.0`** | `2026-12-07` | **`Qwen4` Surpass Wave (`#530`–`#534`, `v2.12.0` → `v2.16.0`)**: `W8A8` Stream-K / `W4A4` 1-Term Prefill (**`23,767.9 tok/s` `16K` / `22,349.3` `64K`**), Batched `C=32` `DFlash 2` (**`3,841.3 tok/s`**, `+39.1%` vs `Basalt v0.7.1`), Rollback-Free Weaver Tree, `TAPS`/`CurveK`, and `16 GB` Bevy Runahead (`2.36×` `C=4`) | [Release](https://github.com/tjm8874/LeanSonic/releases/tag/v2.16.0) / [Receipt](./docs/benchmarks/rival_basalt_v071_qwen4_20261207_v2160.md) |

---

## Contributing, Versioning & Credits

- **Contributing & Agent Skill**: See **[CONTRIBUTING.md](./CONTRIBUTING.md)** for local 5-Gate verification and SM120 resource rules, and **[`.agents/skills/leansonic_contribute/SKILL.md`](./.agents/skills/leansonic_contribute/SKILL.md)** for the autonomous coding agent skill.
- **Versioning Policy (`vX.Y.Z`)**: **Major (`X`)** = Lean formal spec / Trust Core changes or new LLM family support; **Minor (`Y`)** = integrated autonomous optimization milestones; **Patch (`Z`)** = pinned single-PR / hygiene snapshots.
- **Acknowledgments**: `Qwen3.8` hybrid speculative decoding, side-stream Engram overlap, and wide prefill are clean-room implementations informed by MIT-licensed **[Basalt (`jesdga95/basalt`)](https://github.com/jesdga95/basalt)** and **[Strata (`Niko1221/Strata`)](https://github.com/Niko1221/Strata)**; see **[CREDITS.md](./CREDITS.md)** for subsystem attributions and Lean 4 proof coverage.
- **License**: MIT License — see **[LICENSE](./LICENSE)**.
