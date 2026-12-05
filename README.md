# LeanSonic

**Lean 4-Verified Minimalist NVIDIA Blackwell Inference Engine & Zero-Human-Review Autonomous Optimization Pipeline** for next-generation Hybrid Linear/Sparse MoE & Looped LLMs (**`Qwen4-35B-A3B`**, **`Inkling-2-Mini`**, and **`Qwen3.8-Flash-Next`**).

[English](./README.md) | **[日本語ドキュメント](./README.ja.md)** | **[Release Archive (`v0.1.0`–`v2.9.1`)](./docs/releases/INDEX.md)** | **[Kernel & Architecture Map](./docs/ARCHITECTURE_AND_KERNEL_MAP.md)**

![RTX PRO 5000 Step 5 Roofline Infographic](./docs/benchmarks/pro5000_3model_16k_2k_step5.svg)

---

## Latest 3-Model Benchmark (`NVIDIA RTX PRO 5000 72 GB Blackwell`, `sm_120a`)

Measured with interleaved `ABBA` rounds, `compute-sanitizer --padding 65536` (`0 errors`), and `100% 0-ULP` greedy parity (`Solo == MTP == DFlash2`) on `RTX PRO 5000 72 GB` (`1,229.0 GB/s` GDDR7, `1,160.1 TFLOPS` NVFP4 Tensor Core). Full receipts: [`docs/benchmarks/pro5000_3model_16k_2k_step5.md`](./docs/benchmarks/pro5000_3model_16k_2k_step5.md) • [`pro5000_3model_16k_2k_step5.json`](./docs/benchmarks/pro5000_3model_16k_2k_step5.json) • **[Rival Watch (`LeanSonic` vs `Basalt`, `2026-12-05`)](./docs/benchmarks/rival_basalt_qwen4_20261205.md)**.

| Model & Precision Profile | Resident VRAM (+ Host Engram) | `16K` Cold / Warm Prefill (`tok/s`) | `64K` / `128K` Prefill (`tok/s`) | Solo Decode (`B=1`, `tok/s`) | Real Code `16K→2K` (`tok/s`) | Speculative Peak `16K→2K` (`tok/s`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **`Qwen4-35B-A3B` (`NVFP4 + Preset A`, `v2.9.0`) ★** | **`20.39 GiB`** (+ `19.07 GiB` Engram `mmap`) | **`13,708.6` / `14,301.7`** | **`13,101.1` / `12,045.6`** | **`207.3` (`#1`)** | **`349.4` auto / `353.3` k=4 (`#1`)** | **`797.3–809.6` (`DFlash2` `#1`) / `604.5` (`MTP`)** |
| **`Qwen4-35B-A3B` (`NVFP4 + Preset B`, `v2.9.0`)** | **`20.09 GiB`** (`22.32 GiB` @ `128K` FP16 KV) | **`12,534.6`** / — | — | `204+` | **`305.7`** | **`784.6` (`DFlash2`)** |
| **`Inkling-2-Mini` (Official `NVFP4`)** | **`18.38 GiB`** (`0 B` Engram, `48` Looped visits) | **`15,881.0` (`#1`)** / — | — | `194.2` | `238.8` | `713.2` (`DFlash2`) |
| **`Qwen3.8-Flash-Next` (`FLIST 3.5 bpw`)** | **`~40.0 GiB`** (+ `27.6 GiB` `HostPinned` Engram) | `7,911.6–8,080.3` / — | — | `161.5` | `235.3` | `410.5–432.2` (`MTP+Suffix`) |
| **16 GB Consumer Tier (`FLIST 3.0 bpw` Zero-Spill)** | **`13.07–14.64 GiB`** (`RTX 5070 Ti` / `5060 Ti 16GB`) | All layers in GDDR7 (`0` PCIe expert spills) | Up to `128K` (`BasinKV` / `INT8`) | — | — | **`274.5`** (`Qwen4`) / **`402.4`** (`Inkling-2 C=8`) |

---

## Why `LeanSonic`?

1. **Formal Guardrails Against Blackwell Hardware Cliffs**: Hand-tuned CUDA kernels on `sm_120` routinely hit discrete cliffs—crossing the `64 KiB → 100 KiB` SMEM carveout boundary (shrinking L1 from `64 KiB` to `28 KiB`), `union Smem` stage aliasing, register spills (`STACK > 0`), or `1-ULP` reduction drift across looped/recurrent layers. Layer 1 (`spec/`) proves resource, non-aliasing, and `0-ULP` laws in **Lean 4** (`0 sorry`, `0` custom axioms) and generates Rust/CUDA headers directly.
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

# 2. Run single-shot inference (`-p`) or reproducible 16K->2K speculative benchmark (`bench`)
./target/release/leansonic --weights ./weights/Qwen4-35B-A3B-NVFP4 --drafter ./weights/Qwen4-35B-A3B-Dflash2 \
  --spec auto -p "Implement an iterative quicksort in Rust." --max-tokens 256
./target/release/leansonic bench --weights ./weights/Qwen4-35B-A3B-NVFP4 --drafter ./weights/Qwen4-35B-A3B-Dflash2 \
  --spec auto --tokens synth:16384 --gen 2048 --repeat 3

# 3. Launch the OpenAI-compatible HTTP + SSE server (`GET /v1/models`, `POST /v1/chat/completions`, `0-ULP == -p`)
./target/release/leansonic serve --weights ./weights/Qwen4-35B-A3B-NVFP4 --drafter ./weights/Qwen4-35B-A3B-Dflash2 \
  --spec auto --host 127.0.0.1 --port 8080
```

Query the running server or run companion verification suites (`canary`, `eval-kld`, `multiseq`, `impact`):

```bash
curl -N http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Hello Blackwell"}],"max_tokens":64,"stream":true}'

# Long-context 128K needle canary, teacher-forced KLD audit, and Lean 4 kernel impact lookup
./target/release/leansonic canary --weights "$MODEL_DIR" --long
./target/release/leansonic eval-kld --weights "$MODEL_DIR" --ref "$REF_KLD" --q4-mode prefill-all
./target/release/leansonic impact --trace-kernel q4_pf_moe_nvfp4_up_mxf4
```

---

## Model Preparation

Full VRAM-tiered setup, lossless text-only repacking (`python3 tools/pack_inkling_text.py`), and troubleshooting: **[docs/MODEL_PREPARATION.md](./docs/MODEL_PREPARATION.md)** ([日本語ガイド](./docs/MODEL_PREPARATION.ja.md)). Standalone `3.0` / `3.5` / `5.0 bpw` quantization (`leansonic quantize-flist`): **[docs/FLIST_QUANTIZATION.md](./docs/FLIST_QUANTIZATION.md)** ([日本語ガイド](./docs/FLIST_QUANTIZATION.ja.md)). Reference KLD checksums: **[docs/inkling-reference.md](./docs/inkling-reference.md)**.

| Model / Drafter | Official Hugging Face Source | Native Format / Notes | Target VRAM |
| :--- | :--- | :--- | :---: |
| **Qwen4-35B-A3B-NVFP4** | https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4 | ModelOpt NVFP4 MoE + auto `Preset A` (`Q8` Dense+Shared / `FP8` HC, `LSQ4DQC1` cached, `20.39 GiB` VRAM) | 24 – 32 GB+ |
| **Qwen4-35B-A3B-Dflash2** | https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2 | 5-layer Block-Diffusion drafter (`--drafter <dir>` + `CurveK` `--spec auto`, `0-ULP` verified) | +0.8 GB |
| **Qwen4-35B-A3B-FP8 (Official)** | https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8 | Official OCP FP8 E4M3fn MoE + FP8 PLE Engram (`40/40` VRAM, up to `1M` FP16 KV on 72 GB) | 48 – 96 GB |
| **Qwen4-35B-A3B (BF16 Source)** | https://huggingface.co/Qwen/Qwen4-35B-A3B | Unquantized BF16 input for `leansonic quantize-flist` (`5.0 bpw` 32 GB / `3.0 bpw` 16 GB Zero-Spill) | 16 GB+ (FLIST) |
| **Inkling-2-Mini (Official)** | https://huggingface.co/thinkingmachines/Inkling-2-Mini | NVFP4 + MXFP8 + BF16 (`24 → 48` Looped visits, `tiktoken/`, `mtp.safetensors`) | 24 – 32 GB+ |
| **Inkling-2-Mini DFlash 2** | https://huggingface.co/incoai/Inkling-2-Mini-DFlash2 | 5-layer Block-Diffusion drafter (`LEANSONIC_DFLASH2_DIR` / `--drafter`) | +1.0 GB |
| **Inkling-2-Mini (BF16 Source)** | https://huggingface.co/orcarouter/Inkling-2-Mini-abliterated | Unquantized BF16 input for `leansonic quantize-flist` → `13 GB` 16 GB Zero-Spill pack | 16 GB+ (FLIST) |
| **Qwen3.8-Flash-Next (Official)** | https://huggingface.co/Qwen/Qwen3.8-Flash-Next | `3:1` GDN + QSA + `512`-Expert MoE + `51B` Engram (`quantize-flist --bpw 3.5` → `40 GiB` VRAM) | 48 – 72 GB+ |

---

## Unified Self-Documented `config.json` (`v2.0.0`)

Runtime configuration is unified into a **Lean 4-verified, zero-dependency Self-Documented `config.json`** (`schema_version: "2.0"`), generated from [`spec/LeanSonic/ConfigSchema.lean`](./spec/LeanSonic/ConfigSchema.lean). Every knob carries `Description`, `Range`, `Default`, and `Setting`, with typo-aware validation and proved precedence (`CLI > config.json > Default`).

```bash
# Generate a Self-Documented preset (16gb-inkling | 32gb-inkling | 72gb-qwen38)
leansonic init-config --preset 16gb-inkling --output leansonic.json

# Launch with config.json and inspect resolved Effective Config + SHA-256 receipt
leansonic --config leansonic.json serve
leansonic dump-config --config leansonic.json
```

- **Auto-Generated Parameter Reference**: [`docs/CONFIG_REFERENCE.md`](./docs/CONFIG_REFERENCE.md)
- **`v1.x → v2.0.0` Migration & Complete `LEANSONIC_*` Inventory**: [`docs/MIGRATION_v2.md`](./docs/MIGRATION_v2.md) ([日本語](./docs/MIGRATION_v2.ja.md))

---

## Three-Layer Hybrid Architecture & 5 Machine Gates

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│ Layer 1: Lean 4 Formal Specification & Verified Codegen (`spec/`)            │
│  • SM120 `{0,8,16,32,64,100} KiB` carveout, register, & non-aliasing proofs  │
│  • Cross-model `0-ULP` non-interference (`ChangeImpactAndNonInterference`)   │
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
│  • Native `mxf4nvf4` / Planar Block-128 / FLIST TC, Split-KV, & CUDA Graphs  │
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

Full `73`-release engineering archive (`v0.1.0` – `v2.9.3`): **[`docs/releases/INDEX.md`](./docs/releases/INDEX.md)** ([日本語索引](./docs/releases/INDEX.ja.md)).

| Release | Date (UTC) | Highlights | Report |
| :--- | :---: | :--- | :---: |
| **`v2.9.3`** | `2026-12-05` | **Rival Benchmark Watch (`#518`) — `LeanSonic v2.9.2 (10f28c5)` vs `Basalt main@89c9403421 (v0.6.2)` (`Qwen4-35B-A3B NVFP4`)**: Interleaved `ABBA` head-to-head on `RTX PRO 5000 72 GB` (`LeanSonic` leads `16K` `FP16` Prefill `+4.3%` `13,822` vs `13,256 tok/s`, `-50.6%` Host RAM `23.7` vs `47.9 GiB`, & `0-ULP` formal proofs; `Basalt` leads `DFlash 2` `899` vs `575` `struct` / `401` vs `327` `19K` Code, `MTP`, & `C=8..32` `970 tok/s`) + dated infographic [`rival_basalt_qwen4_20261205.svg`](./docs/benchmarks/rival_basalt_qwen4_20261205.svg) | [EN](./docs/releases/v2.9.3_report.md) / [JA](./docs/releases/v2.9.3_report.ja.md) |
| **`v2.9.2`** | `2026-12-05` | **`Qwen4-35B-A3B` Short-Chunk (`m = 2..31`) `BlockQuant` Prefill Tail Fix & Fail-Closed Guard**: Pre-quantizes `x` into `(pf.flist_xq, pf.flist_xsc)` before `gemv_bq_launch` on `m in 2..=31` prefill tails (`Preset A`/`B`), adds `check_gemv_bq_prequant_invariant` + unit test, and verifies `memcheck --padding 65536` `0 errors` (`0-ULP` identical on `m == 1` & `m >= 32`) | [EN](./docs/releases/v2.9.2_report.md) / [JA](./docs/releases/v2.9.2_report.ja.md) |
| **`v2.9.1`** | `2026-12-05` | **External DX, CI Sync & Hygiene Audit (`#515`)**: GitHub Releases `0`-404 link/image rewriter ([`tools/render_release_notes.py`](./tools/render_release_notes.py), `22/22` live URLs `HTTP 200`), CI enforcement of all `8` Lean SSOT outputs + `06_dense_hc_quant.cuh` / `dense_quant.rs` kernel map, `README` diet (`62–64 KiB → < 20 KiB`, `<= 30 KiB` gate) + [`INDEX.md`](./docs/releases/INDEX.md), and `> 500 KiB` binary bloat guard (`0%` runtime diff) | [EN](./docs/releases/v2.9.1_report.md) / [JA](./docs/releases/v2.9.1_report.ja.md) |
| **`v2.9.0`** | `2026-12-05` | **`Qwen4-35B-A3B` Step 5 Roofline Acceleration (`#516`)**: Native SM120a 2-term `mxf4nvf4.block_scale` Prefill MoE (`0 B` extra VRAM, `Top-1 = 85.04%`) → **`13,708.6 / 14,301.7 tok/s` `16K` Cold/Warm (`+34.6%`)** & **`13,101.1 tok/s` `64K`**; fused `multi4` GEMV + CUDA-graphed `DFlash2` + `Zero-SSM-Copy` `rollback_graphs` hit **`#1` on ALL 3 `16K→2K` Decode metrics** (**`207.3` Solo**, **`349.4–353.3` Real Code**, **`797.3–809.6 tok/s` Peak**, `100% 0-ULP`) | [EN](./docs/releases/v2.9.0_report.md) / [JA](./docs/releases/v2.9.0_report.ja.md) |
| **`v2.8.1`** | `2026-12-05` | **Agent Prose Diet (`SKILL.md` `-66.5%`), Public Hygiene CI & 1-Command Gate Runner (`#511`)**: Automated privacy/Trojan-bidi/artifact scan in [`tools/check_hygiene.py`](./tools/check_hygiene.py), unified [`./tools/check_all_gates.sh`](./tools/check_all_gates.sh), and `SKILL.md <= 3.5 KiB` context-rot budget | [EN](./docs/releases/v2.8.1_report.md) / [JA](./docs/releases/v2.8.1_report.ja.md) |

---

## Contributing, Versioning & Credits

- **Contributing & Agent Skill**: See **[CONTRIBUTING.md](./CONTRIBUTING.md)** for local 5-Gate verification and SM120 resource rules, and **[`.agents/skills/leansonic_contribute/SKILL.md`](./.agents/skills/leansonic_contribute/SKILL.md)** for the autonomous coding agent skill.
- **Versioning Policy (`vX.Y.Z`)**: **Major (`X`)** = Lean formal spec / Trust Core changes or new LLM family support; **Minor (`Y`)** = integrated autonomous optimization milestones; **Patch (`Z`)** = pinned single-PR / hygiene snapshots.
- **Acknowledgments**: `Qwen3.8` hybrid speculative decoding, side-stream Engram overlap, and wide prefill are clean-room implementations informed by MIT-licensed **[Basalt (`jesdga95/basalt`)](https://github.com/jesdga95/basalt)** and **[Strata (`Niko1221/Strata`)](https://github.com/Niko1221/Strata)**; see **[CREDITS.md](./CREDITS.md)** for subsystem attributions and Lean 4 proof coverage.
- **License**: MIT License — see **[LICENSE](./LICENSE)**.
