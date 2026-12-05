# LeanSonic

**Lean 4-Verified Minimalist NVIDIA Blackwell Inference Engine & Zero-Human-Review Autonomous Optimization Pipeline** for next-generation Looped & Hybrid Linear/Sparse MoE LLMs (`Inkling-2-mini` → `Future Inkling-2-Flash??` and `Qwen3.8-Flash-Next` → `Future Qwen4`).

[English](./README.md) | **[日本語ドキュメント](./README.ja.md)**

---

## Why `LeanSonic`?

Conventional LLM inference engines struggle with two opposing failure modes:
1. **Unverified Manual Kernel Tuning**: Hand-written CUDA kernels routinely hit discrete hardware cliffs on NVIDIA Blackwell (`sm_120`)—such as crossing the `64 KiB → 100 KiB` Shared Memory carveout boundary (shrinking L1 from `64 KiB` to `28 KiB`), silent `union Smem` stage aliasing, register spills (`STACK > 0`), or `1-ULP` reduction tree mismatches that cascade across 48 looped layers.
2. **Untrusted Autonomous Code Generation**: Letting AI coding agents optimize kernels without formal boundaries leads to *reward hacking* (loosening KLD tolerances, injecting `sorry` into proofs, or regressing tail concurrency) and exposes self-hosted GPU runners to untrusted code execution.

**`LeanSonic`** solves both by combining a **Three-Layer Hybrid Architecture** with an **Immutable Trust Core** designed from day one for **autonomous `Issue → PR → 5 Machine Gates → Merge → Release` operation**:

* **Target Hardware**: Exclusively **NVIDIA Blackwell (`sm_120` / `sm_100`)** — zero legacy architecture baggage.
* **Target Model Lineage**:
  * **`Inkling-2-mini` → `Future Inkling-2-Flash??`**: `24` physical layers executed across `48` looped visits (`6` Prelude + `3 × 12` Loop Core + `6` Coda), `12` Global Full Attention + `36` Sliding-Window Attention (`window = 1024`), `128` experts (`top-8`), `NVFP4` / `MXFP8` / `Q8` Planar SoA, `W = 16` hybrid speculative verification.
  * **`Qwen3.8-Flash-Next` → `Future Qwen4`**: `3:1` macro-blocks (`3×` **Gated DeltaNet** linear recurrent layers + `1×` **Qwen Sparse Attention** block-selected layer), **4-Branch Gated Residual (GR)**, `512` routed experts (`top-10`) + shared expert, and **51B `Engram` host N-gram table** asynchronous PCIe prefetching.
* **Zero Third-Party Rust Dependencies**: Pure Rust standard library workspace (`leansonic-core`, `leansonic-tuner`, `leansonic-cli`)—sub-second incremental builds and minimal supply-chain surface.

### Why Start From Lean? (Author's Motivation)

> *"I designed this architecture so humans only participate in defining the Lean specification (Major releases), while AI agents automatically improve everything else (Minor releases)—continuously optimizing for as long as tokens last. All I wanted as a human was to toss Issues into that autonomous improvement loop."*
>
> Starting from machine-checked Lean 4 definitions is not merely an exercise in formal methods: by locking human intent into the **Immutable Trust Core**, AI agents can run an unattended `Issue → PR → Gate → Merge` loop indefinitely without human code review, reward hacking, or silent numerical drift.

---

## Three-Layer Hybrid Architecture

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│ Layer 1: Lean 4 Formal Specification & Verified Codegen (`spec/`)            │
│  • Constructive `sm_120` laws: {0,8,16,32,64,100} KiB carveouts & 65,536 regs│
│  • Stage-disjoint `union Smem` non-aliasing & 128B TMA alignment proofs      │
│  • Exhaustive 16-code NVFP4 (`E2M1`) -> `2x int8` lossless `__byte_perm` LUT │
│  • Non-associative IEEE-754 `0-ULP` SIMT <-> `16Bx2` MMA butterfly identity  │
│  • `lake exe leansonic-gen` -> `generated_spec.rs` & `leansonic_verified.cuh`│
└──────────────────────────────────────┬───────────────────────────────────────┘
                                       ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ Layer 2: Discrete Cliff Pruner & Whole-Model Roofline (`leansonic-tuner`)    │
│  • Rejects L1-starving carveouts, register spills & wide cluster tail traps  │
│  • Ranks valid tile knobs by whole-model streaming & speculative ceilings    │
└──────────────────────────────────────┬───────────────────────────────────────┘
                                       ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ Layer 3: Minimalist Rust Runtime & Blackwell PTX Templates (`crates/`,`kernels/`)
│  • `VisitBytecode`     : Unified 48-visit Looped & 3:1 GDN/QSA + 4-branch GR │
│  • `HybridSlotPool`    : 64-key KV/SWA ring + `C*(1+W)` O(1) GDN rollback    │
│  • `attn_blocklist_tc` : 22-bit (`hi+lo/2048`) FP16 TC Split-KV (Full/SWA/QSA)│
│  • `moe_dual_regime`   : `REG:64` SIMT (<128 pairs) <-> `2xE2M1` MMA (>=128) │
│  • `Async HtoD`        : Late-wait staging for Spilled Experts & 51B Engram  │
└──────────────────────────────────────────────────────────────────────────────┘
```

---

## Zero-Human-Review 5-Gate Autonomous CI/CD

To run **`Issue → PR → Merge → Release` without human code review** safely on a public GitHub repository, `LeanSonic` physically separates its **Immutable Trust Core** (frozen to human owners via `CODEOWNERS` and Gate 0) from its **Mutable Engine & Proofs**:

| Gate | Runner | Script / Tool | Enforced Machine Invariant |
| :--- | :--- | :--- | :--- |
| **Gate 0** | GitHub CPU | `ci/check_immutable_core.py` | Blocks autonomous PRs from touching `Axioms.lean`, `ci/`, `.github/`, `CODEOWNERS`, or `benches/goldens/` (prevents reward hacking). |
| **Gate 1** | GitHub CPU | `lake build` + `ci/check_lean_axioms.py` | Zero `sorry`, zero `sorryAx`, zero `native_decide`, zero custom `axiom` across all 10+ theorems; `git diff --exit-code` on generated `.rs`/`.cuh` headers. |
| **Gate 2** | CPU / CUDA | `ci/audit_sass.py` + `clippy -D warnings` | `STACK: 0` (zero local-memory spills), zero `CALL.REL.NOINC` in hot loops, zero unvectorized 8-bit `LDG`, strict Rust formatting & lint cleanliness. |
| **Gate 3** | CPU & GPU | `leansonic verify-parity` | **48-visit `0-ULP BATCH IDENTICAL` parity** (`C = 1` `SimtReg64` bit-exact with `C = 64` `GroupedMmaInt8`), or strict 100-chunk KLD bounds on quantized PRs. |
| **Gate 4** | Ephemeral Blackwell | `ci/abba_stat_gate.py` | Same-session interleaved `ABBA × N` paired bootstrap 95% CI check (never triggered on external fork PRs; egress-isolated runner). |
| **Gate 5** | GitHub Merge Queue | `.github/workflows/autonomous_loop.yml` | Serialized merge queue validation + automated SemVer binary packaging and GitHub Release publication. |

---

## Unified Self-Documented `config.json` (`v2.0.0`, Issue `#410`)

LeanSonic `v2.0.0` unifies runtime configuration into a **Lean 4-verified, zero-dependency, Self-Documented `config.json`** (`schema_version: "2.0"`), auto-generated from [`spec/LeanSonic/ConfigSchema.lean`](./spec/LeanSonic/ConfigSchema.lean). Every parameter carries `Description`, `Range`, `Default`, and `Setting`, with strict typo-aware schema validation and Lean-proved precedence (`CLI > config.json > Default`).

```bash
# Generate a Self-Documented preset config (16gb-inkling | 32gb-inkling | 72gb-qwen38)
leansonic init-config --preset 16gb-inkling --output leansonic.json

# Run or serve with config.json (CLI flags override Setting)
leansonic --config leansonic.json serve

# Dump resolved Effective Config JSON + deterministic SHA-256 receipt
leansonic dump-config --config leansonic.json
```

- **Full Auto-Generated Parameter Reference:** [`docs/CONFIG_REFERENCE.md`](./docs/CONFIG_REFERENCE.md)
- **v1.x → v2.0.0 Migration Guide & Complete `LEANSONIC_*` Inventory:** [`docs/MIGRATION_v2.md`](./docs/MIGRATION_v2.md) ([日本語](./docs/MIGRATION_v2.ja.md))

---

## Repository Layout

```text
LeanSonic/
├── spec/
│   ├── LeanSonic/Axioms.lean               # [Phase 0 Immutable Core] SM120, 0-ULP & OpenAI SSE/Serve laws
│   ├── LeanSonic/Proofs/Inkling2Mini.lean  # [Phase 1 Verified Proofs] Inkling-2 & Qwen3.8 schedules + SM120 suite
│   ├── LeanSonic/Proofs/ServingAndPrompt.lean # [Phase 1 Verified Proofs] Inductive SSE completeness & `-p`==`serve` 0-ULP
│   ├── LeanSonic/Proofs/SpilledAndEngram.lean # [Phase 1 Verified Proofs] Spilled Ping-Pong & Qwen3.8 Engram 0-ULP
│   └── LeanSonic/Emit.lean                 # Verified constant codegen -> Rust & CUDA headers
├── kernels/
│   ├── include/leansonic_verified.cuh      # Auto-generated from Lean 4 proofs
│   ├── include/sm120_ptx.cuh               # PTX: cp.async.cg, mma.m16n8k16/k32, PDL, 3-op E2M1 LUT
│   ├── attn_blocklist_tc.cu                # Unified Full + SWA + QSA Multi-Row Tensor Core Split-KV
│   ├── moe_dual_regime.cu                  # Dual-regime SIMT <-> Grouped MMA 0-ULP MoE
│   └── loop_residual_blend.cu              # Fused RMSNorm + Loop / 4-Branch GR Blend + Planar Q8
├── crates/
│   ├── leansonic-core/                     # Bytecode, HybridSlotPool, Planar SoA, `-p` & OpenAI `serve`
│   ├── leansonic-tuner/                    # Layer 2 SM120 discrete cliff pruner & roofline ranker
│   └── leansonic-cli/                      # `leansonic` CLI (`-p`, `serve`, `info`, `schedules`, `verify-parity`, `tune`)
└── ci/                                     # [Phase 0 Immutable Core] Gates 0, 1, 2 & 4 verification scripts
```

---

## Model Preparation

See the complete step-by-step guide in **[docs/MODEL_PREPARATION.md](./docs/MODEL_PREPARATION.md)** ([日本語ガイド](./docs/MODEL_PREPARATION.ja.md)) for VRAM-tiered recommendations, lossless text-only repacking, and drafter setup, and **[docs/FLIST_QUANTIZATION.md](./docs/FLIST_QUANTIZATION.md)** ([日本語ガイド](./docs/FLIST_QUANTIZATION.ja.md)) for standalone FLIST (`3.0` / `3.5 bpw`, Loop-Aware 16 GB) quantization instructions.

| Model / Drafter | Official Hugging Face URL | Format | Recommended VRAM |
| :--- | :--- | :--- | :---: |
| **Qwen4-35B-A3B-FP8 (Official)** | https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8 | OCP FP8 E4M3fn MoE + BF16 Dense + FP8 PLE Engram (`40/40` VRAM, `1M` FP16 KV on 72 GB) | 48 – 96 GB |
| **Qwen4-35B-A3B-NVFP4** | https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4 | ModelOpt NVFP4 (`4`-bit E2M1 + E4M3fn group-16 scales, `21.8 GiB` VRAM) | 24 – 32 GB+ |
| **Qwen4-35B-A3B (BF16 Source)** | https://huggingface.co/Qwen/Qwen4-35B-A3B | Unquantized BF16 (input for `leansonic quantize-flist` → `5.0 bpw` 32 GB / `3.0 bpw` 16 GB Zero-Spill) | 16 GB+ (after FLIST) |
| **Qwen4-35B-A3B-Dflash2** | https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2 | 5-layer Block-Diffusion drafter (`--drafter <dir>` / `--spec auto` with `CurveK`) | +0.8 GB |
| **Inkling-2-Mini (Official)** | https://huggingface.co/thinkingmachines/Inkling-2-Mini | NVFP4 + MXFP8 + BF16 (incl. `tiktoken/` & DSpark `mtp.safetensors`) | 24 – 32 GB+ |
| **Inkling-2-Mini (BF16 Source)** | https://huggingface.co/orcarouter/Inkling-2-Mini-abliterated | Unquantized BF16 (input for `leansonic quantize-flist` → `13 GB` FLIST) | 16 GB+ (after FLIST) |
| **Inkling-2-Mini DFlash 2** | https://huggingface.co/incoai/Inkling-2-Mini-DFlash2 | 5-layer Block-Diffusion drafter (`LEANSONIC_DFLASH2_DIR`) | +1 GB |
| **Qwen3.8-Flash-Next (Official)** | https://huggingface.co/Qwen/Qwen3.8-Flash-Next | Full BF16 (source for `leansonic quantize-flist --base` → `76 GiB` FLIST) | 48 – 72 GB+ |

```bash
# Shortest path: Inkling-2-Mini FLIST 3.0 bpw (16 GB zero-spill)
hf download orcarouter/Inkling-2-Mini-abliterated --local-dir ./weights/Inkling-2-Mini-BF16
leansonic quantize-flist --input ./weights/Inkling-2-Mini-BF16 --output ./weights/Inkling-2-Mini-flist-3.0bpw --bpw 3.0 --beam 8
leansonic --weights ./weights/Inkling-2-Mini-flist-3.0bpw -p "What is the capital of Japan?" --max-tokens 64

# Shortest path: Qwen3.8-Flash-Next FLIST 3.0 bpw (76 GiB, 42.8 GiB MoE VRAM)
leansonic quantize-flist --input ./weights/Qwen3.8-Flash-Next-BF16 --base ./weights/Qwen3.8-Flash-Next-q4-base --output ./weights/qwen38-flist-3.0bpw --bpw 3.0
```

---

## Quick Start

### 1. Build & Run the Minimalist Rust Engine (Zero Dependencies)

```bash
git clone https://github.com/tjm8874/LeanSonic.git
cd LeanSonic

# Run all workspace unit tests & 48-visit 0-ULP batch-invariance checks
cargo test --workspace

# Inspect Lean-verified SM120 & Hybrid Slot Pool constants
cargo run --release -p leansonic-cli -- info

# Validate Inkling-2-Mini (24->48 looped) & Qwen3.8-Flash-Next (3:1 GDN+QSA+Engram) schedules
cargo run --release -p leansonic-cli -- schedules

# Execute Gate 3 (48-visit C=1 == C=64 AND `-p` == `serve` 0-ULP check)
cargo run --release -p leansonic-cli -- verify-parity

# Single-shot prompt (`-p` / `--prompt`) — streaming stdout or structured `--json`
cargo run --release -p leansonic-cli -- -p "Explain Looped Transformers on Blackwell" --max-tokens 16
cargo run --release -p leansonic-cli -- -p "Hello Qwen4 hybrid GDN+QSA" --model qwen3.8-flash-next --max-tokens 12 --json

# Launch zero-dependency OpenAI-compatible HTTP + SSE server (`serve`)
cargo run --release -p leansonic-cli -- serve --host 127.0.0.1 --port 8080 --model inkling-2-mini

# Run Layer 2 Blackwell RTX PRO 5000 cliff pruning & streaming ceiling estimator
cargo run --release -p leansonic-cli -- tune
```

To compare real Inkling-2-Mini logits with a llama.cpp `_logits_` reference on a Blackwell GPU, run:

```bash
leansonic eval-kld --weights "$MODEL_DIR" --ref inkling2-bf16-base.kld
```

The command prints JSON with model and reference perplexity, mean/median/p99/maximum per-position KL divergence, and top-1 agreement. It resets the GPU engine for each reference chunk, prefills through its midpoint, and scores each remaining next token using the reference prefix. KL uses the reference log-probability cutoff of −16. Use `--chunks N` to score the first N chunks. Use `--start-chunk I --chunks 1` to replay a zero-based chunk. The `ref_ppl` field uses the probabilities stored in the reference file. Its lowest code covers logits at least 16 below the row maximum when the row is clipped. The `ref_floor_targets` field counts scored next tokens with code zero. See the [reference build and checksums](docs/inkling-reference.md) to reproduce the 100-chunk file and compare with the generator’s perplexity.

Inkling chooses its prefill chunk at load time from 64, 128, 256, 512 and 1024 tokens. It widens the chunk when scratch space and the local KV rings fit alongside the expert matrices selected for GPU memory. The startup log reports the selected width. Set `LEANSONIC_PREFILL_CHUNK=64` to use the smallest scratch allocation, or set it to one of the larger widths to cap automatic selection. External cubins without wide grouping use 64.

For a single Inkling prompt, `-p` and `bench` use its token count to limit the workspace. For example, a 65-token prompt needs at most 128 rows. The HTTP server sizes its workspace for future requests. An explicit `LEANSONIC_PREFILL_CHUNK` takes precedence in all three modes.

For Inkling-2-Mini on Blackwell, set `LEANSONIC_GPU_SCALES=packed` to keep eligible expert scale planes compressed in VRAM. This works with the official checkpoint and with a shard produced by `--prepack-scales`. The MoE kernels reconstruct the original scale bytes as they read them. Each plane falls back to raw storage if its values exceed the supported range. A cubin without the packed-scale kernels uses raw storage throughout. The default is `packed` (set `LEANSONIC_GPU_SCALES=raw` to keep uncompressed scales). On a 16 GB card, the loader can use the released memory for a wider prompt chunk and additional resident weights. Benchmark your prompt and completion lengths together when choosing a chunk cap.

Inkling stores KV in FP16 by default. `LEANSONIC_KV=int8` stores the four full-attention (global) layers as INT8 with one FP32 scale per row and KV head, and `LEANSONIC_KV=int8-all` also stores the sliding-window rings as INT8. On GPUs with at most 16.5 GiB of memory, a context above 8,192 tokens (the CLI default) selects `int8` automatically when `LEANSONIC_KV` is unset, because the FP16 global KV would otherwise displace resident expert layers. The startup log shows `int8 (auto, ...)` in that case. Set `LEANSONIC_KV=fp16` to keep FP16.

#### Prepare a smaller text-only Inkling checkpoint

For a text-only deployment, omit the vision tower and keep the language tensors at their original precision. The converter needs Python 3.9+ and about 19 GB of free disk space for the output.

```bash
src=/path/to/official/Inkling-2-Mini
dst=inkling-text
shard=model-00001-of-00001.safetensors
mkdir "$dst" && python3 tools/pack_inkling_text.py "$src/$shard" "$dst/$shard" && cp -R "$src/tiktoken" "$dst/"
```

Pass the new directory to `--weights`. To use the DSpark drafter, also copy `mtp.safetensors` from the official model into that directory. Image inference requires the original checkpoint.

Add `--prepack-head` to the packing command to save another 436,576,496 bytes with the official checkpoint. The packer uses Cargo on the CPU to store the vocabulary projection as the same Q8 codes and FP32 scales the Inkling GPU loader normally computes at startup. This package requires a LeanSonic version that supports the native output head. Keep the original BF16 weights for other engines or future quantization experiments.

To prepack the 176 attention projections as well, run the same command with `--prepack-head --prepack-attention`. The official text shard then occupies 17,847,272,800 bytes. If the head is already packed, pass that shard as the source and use `--prepack-attention` alone. Both options require Cargo while building the package.

Add `--prepack-scales` to store the 48 expert scale tensors losslessly. With all three packing flags, the official text shard occupies 17,240,610,424 bytes. You can also run `--prepack-scales` on the head-and-attention package. The loader restores the original scale bytes in 1 MiB tiles before inference. This option reduces on-disk size and requires a reader that supports the packed scales.

Use `--prepack-embedding` to store the BF16 input embedding losslessly. You can pass all four flags when converting the official checkpoint or add just this flag when converting the three-flag package. The resulting official text shard occupies **16,932,881,536 bytes**. The loader restores the original BF16 bytes directly into pinned host memory at startup. This format requires a LeanSonic reader with input embedding support.

Add `--prepack-mxfp8` to losslessly encode the eight MXFP8 expert weight tensors. It can be applied to the previous package or combined with the other flags on the official checkpoint. With all five flags the text shard occupies **16,195,210,184 bytes**. This format requires a compatible reader. At startup the loader places the restored weights using their original byte counts. Weights assigned to host memory decode into their pinned allocation. GPU-resident weights decode in batches of up to 16 MiB before upload.

Use `--entropy-scales` in place of `--prepack-scales` when converting the official checkpoint with `--prepack-head --prepack-attention --prepack-embedding --prepack-mxfp8`. This stores the same expert scale bytes in rANS frames and produces a **16,086,645,336-byte** shard. It requires a reader with entropy-scale support. In five warm-file ABBA rounds, mean load time changed from 2.73 to 2.61 seconds on the Ryzen 9 9900X / RTX PRO 4500 and from 4.65 to 4.86 seconds on the Core i5-14400 / RTX 5060 Ti. Both formats restore the original GPU scale values.

Add `--compact-q8-scales` to that command to store the attention and output-head Q8 scales in per-matrix dictionaries. You can also pass this flag alone when repacking the native Q8 shard. The loader restores every F32 bit before GPU upload. On Inkling-2-Mini this reduces the shard to **16,035,182,496 bytes**. The tokenizer is distributed separately. This format requires a reader with Q8 scale dictionary support.

To also compress the signed Q8 code bytes, add `--compact-q8-codes` or apply it to the dictionary package. Each matrix falls back to raw storage if rANS would expand it. With both Q8 options and the earlier packing flags the text shard is **15,978,753,408 bytes**. Including the original tokenizer brings the distribution to **15,982,139,902 bytes**. A compatible loader restores the same native Q8 codes before inference, staging at most 16 MiB of decoded codes at once. On an RTX 5060 Ti, this saved 56,429,088 distribution bytes and increased mean model load time from 5.181 to 5.785 seconds across 20 fresh processes with warm files. See [timings and reproduction commands](docs/benchmarks/inkling-rans-q8-codes.json).

### 2. Query the OpenAI-Compatible Server (`GET /v1/models`, `POST /v1/chat/completions`, SSE)

```bash
# List verified models
curl -s http://127.0.0.1:8080/v1/models

# Non-streaming Chat Completions (`0-ULP` bit-exact with `leansonic -p`)
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"inkling-2-mini","messages":[{"role":"user","content":"Hello Blackwell"}],"max_tokens":12}'

# Streaming SSE (`text/event-stream`, guarded by Lean-verified `SseProtocolGuard`)
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen3.8-flash-next","messages":[{"role":"user","content":"Stream GDN+QSA"}],"max_tokens":12,"stream":true}'
```

### 3. Benchmarking & Quality Verification Guide (`leansonic bench`)

`leansonic bench` measures real GPU prefill throughput (`tok/s`), top-5 vocabulary logits + logit checksum, and autoregressive / speculative decode throughput (`tok/s` & `ms/tok`) across both **`Inkling-2-Mini`** (`16g` Speed Pack / `32g` Precision Pack) and **`Qwen3.8-Flash-Next`** (`106 GB` 22-shard checkpoint). Model architecture is auto-detected from `config.json`.

#### `leansonic bench` Command Reference

```bash
leansonic bench \
  --weights <model_dir> \
  --tokens <synth:N | chat:<text> | chat:@prompt.txt | id1,id2,... | @ids.csv> \
  [--gen N] \
  [--repeat R] \
  [--spec 0..7|auto] \
  [--no-graph]
```

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-w`, `--weights <dir>` | *(required)* | Model directory containing `.safetensors` shards and tokenizer (`tiktoken/` for Inkling, `tokenizer.json` for Qwen3.8). |
| `-t`, `--tokens <spec>` | *(required)* | Prompt input specification (see the 4 formats below). |
| `-g`, `--gen <N>` | `32` | Number of greedy completion tokens to generate (`0` = prefill + first-step logits only). |
| `-r`, `--repeat <R>` | `1` | Repeat `reset() -> prefill -> decode` `R` times in the same process (`run 0` includes cold graph/buffer warmup; `run >= 1` measures warm steady-state). |
| `--spec <K\|auto>` | `0` | Speculative draft depth (`0` = Solo Decode; `1..7` = `0-ULP` verified speculative decode via `DFlash 2` / `DSpark` / `Qwen3.8 MTP`). `auto`: on `Qwen4-35B-A3B` (with `DFlash 2`) and `Inkling-2-Mini`, runs `CurveK` online throughput-curve estimation (`k* ∈ {0, 1, 2, 4, 7}`) to dynamically pick discrete CUDA-Graph-compatible draft widths (automatically falling back to `k* = 0` on low-acceptance creative prose); on `Qwen3.8`, each verify cycle picks either a zero-weight suffix draft of up to 7 tokens copied from the prompt/history or MTP drafts added one at a time while the drafter's top-1 probability says they will pay, up to the full `W = 8` window, followed by copied tokens that continue the drafted context. In all cases, the output is `0-ULP` identical to Solo greedy decode. |
| `--no-graph` | *(enabled)* | Disable CUDA Graph replay for single-step decode debugging / `nsys` kernel profiling. |

#### `--tokens` Input Formats
1. **`synth:N`** (e.g. `--tokens synth:2048`): Generates `N` deterministic synthetic token IDs (`(i * 7 + 100) % 50000`) for standardized prefill and KV-scaling benchmarks without external prompt files.
2. **`chat:<text>`** (e.g. `--tokens "chat:Explain Gated DeltaNet in three bullet points."`): Formats a single user turn with the checkpoint's native chat template (`effort = none`) and tokenizes on the fly.
3. **`chat:@file.txt`** (e.g. `--tokens chat:@benches/prompts/code.txt`): Reads UTF-8 prompt text from `file.txt` and formats it as a single user chat turn.
4. **`id1,id2,...` or `@ids.csv`** (e.g. `--tokens 100,107,114` or `--tokens @fixture.ids`): Feeds exact comma-separated token IDs directly into `prefill_tokens`.

#### Practical `leansonic bench` Examples

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0

# 1. Inkling-2-Mini (32g Precision Pack or 16g Speed Pack): 2K prefill + 128-token Solo vs DFlash 2 Speculative Decode
leansonic bench --weights /path/to/inkling-32g --tokens synth:2048 --gen 128 --repeat 3
leansonic bench --weights /path/to/inkling-32g --tokens "chat:Write an iterative quicksort in Rust." --spec 7 --gen 128 --repeat 3

# 2. Qwen3.8-Flash-Next (106 GB Hybrid GDN + QSA + 512-Expert MoE + 30 GiB Engram): Batched Prefill & Solo Decode
leansonic bench --weights /path/to/qwen3.8-flash-next --tokens synth:512 --gen 64 --repeat 3
leansonic bench --weights /path/to/qwen3.8-flash-next --tokens synth:2048 --gen 64 --repeat 3

# 3. Long-context decode timing at 32K KV depth without waiting to prefill 32K tokens (timing-only jump)
LEANSONIC_CTX=36864 LEANSONIC_BENCH_DECODE_AT=32768 \
  leansonic bench --weights /path/to/qwen3.8-flash-next --tokens synth:64 --gen 64 --repeat 3
```

#### Environment Variables for `bench`, `-p`, and `serve`

| Variable | Applies To | Purpose |
| :--- | :--- | :--- |
| `CUDA_DEVICE_ORDER=PCI_BUS_ID` | All GPU runs | Ensures `CUDA_VISIBLE_DEVICES` matches `nvidia-smi` PCIe indices on multi-GPU hosts. |
| `LEANSONIC_CTX=<tokens>` | Inkling & Qwen3.8 | Sets maximum KV/QSA context capacity (auto-grows on Qwen3.8 up to `LEANSONIC_CTX`). |
| `Q38_PREFILL_CHUNK=<tokens>` | Qwen3.8 | Wide prompt chunk limit (512–1024, default 1024). Set 64 for the legacy path. Smaller prompts use their actual length. On allocation pressure the engine halves the chunk size until it fits or returns to 64. Verification remains capped at 8 tokens. |
| `LEANSONIC_Q38_KV=int8\|fp16` | Qwen3.8 | QSA KV cache format (default `int8`: group-32 affine 8-bit + FP16 `(scale, min)`, ~44% lower QSA KV VRAM and bandwidth; set `fp16` for FP16 QSA KV). |
| `LEANSONIC_BENCH_DECODE_AT=<pos>` | `bench` | Jumps decode position to `<pos>` after prefill to benchmark long-context decode latency directly. |
| `LEANSONIC_EVAL_DUMP=<file.f32>` | `bench` | Writes raw full-vocabulary FP32 logits (`[1 + forced.len(), vocab]`) for offline KLD / `0-ULP` parity audits (pair with `LEANSONIC_EVAL_FORCE=id1,id2,...`). |
| `LEANSONIC_PREFILL_CHUNK=<64..1024>` | Inkling | Caps or forces the batched prefill chunk width. |
| `LEANSONIC_GATE_CACHE_MIB=<MiB>` | Inkling | VRAM budget for a second NVFP4 gate/up layout for faster prefill. Default 0. Each plane uses 324 MiB. [Measured trade-offs](docs/benchmarks/inkling-gate-stage-cache/README.md) |
| `LEANSONIC_KV=<fp16\|int8\|int8-all>` | Inkling | Selects KV cache precision (`int8` auto-activates above `8K` context on `<= 16.5 GiB` GPUs). |
| `LEANSONIC_DFLASH2_DIR=<dir>` | Inkling `--spec` | Explicit path to the 5-layer `DFlash 2` block-diffusion drafter directory. |
| `LEANSONIC_CUBIN_PATH` / `LEANSONIC_QWEN38_CUBIN_PATH` | Inkling / Qwen3.8 | Overrides automatic `.cubin` discovery next to the `leansonic` binary. |

#### Companion Suite Commands (`bench-matrix`, `multiseq`, `canary`, `eval-kld`)

```bash
# Multi-GPU bootstrap benchmark matrix (scores median + 95% CI against docs/benchmarks/targets.json)
leansonic bench-matrix --weights "$MODEL_DIR" --gpus all --n 5 --out host_results.json

# Multi-sequence continuous batching & C=1 == C=N state-isolation verification (Inkling-2-Mini)
leansonic multiseq --weights "$INKLING_DIR" --tokens synth:256 --seqs 16 --gen 64

# Check Tokyo, 16K retrieval and greedy token IDs with drafting (Inkling K=7, Qwen3.8 K=1)
leansonic canary --weights "$MODEL_DIR"
leansonic canary --weights "$INKLING_DIR" --robust70k  # 72K non-collapse + 72K spec7 0-ULP + 8-gram loop guard (#363)
leansonic canary --weights "$INKLING_DIR" --long       # Adds 128K ("MARSH-527" / "CORAL-841") retrieval gate

# Teacher-forced 100-chunk KL-divergence & Perplexity audit against BF16 reference
leansonic eval-kld --weights "$MODEL_DIR" --ref "$REF_KLD"
```

#### FLIST Quantization (`Inkling-2-Mini` 16 GB Loop-Aware & `Qwen3.8-Flash-Next` `3.0`/`3.5 bpw`)

FLIST quantization workflows (`leansonic quantize-flist` on CUDA GPU / CPU, Loop-Aware 16 GB VRAM profiles, and `Qwen3.8` `3.5 bpw` conversion) have been moved to their own standalone guide: **[docs/FLIST_QUANTIZATION.md](./docs/FLIST_QUANTIZATION.md)** ([日本語ガイド](./docs/FLIST_QUANTIZATION.ja.md)).

The short canary reports the tested draft depth in `spec_k` and exact greedy token-ID agreement in `spec_token_ids_match`. Both are null if the check was skipped. The legacy `spec7_0ulp` field mirrors the token-ID result.

### 4. Re-Verify Layer 1 Lean 4 Proofs & Regenerate Headers

```bash
cd spec
lake build
lake exe leansonic-gen ..
cd ..
python3 ci/check_lean_axioms.py
```

---

## Contributing & AI Agent Skill

Contributions from both human engineers and autonomous coding agents follow the 5-Gate Immutable Trust Core workflow:
- **[CONTRIBUTING.md](./CONTRIBUTING.md)**: Full guide to the 5 Machine Gates (`Gates 0–4`), SM120 discrete resource laws, mandatory exact-size `compute-sanitizer --padding 65536` + planted-fault red controls, shared GPU `flock` etiquette, and public-repo privacy rules.
- **[`.agents/skills/leansonic_contribute/SKILL.md`](./.agents/skills/leansonic_contribute/SKILL.md)** (`leansonic_contribute`): Ready-to-use workspace skill for Antigravity, Claude Code, and Codex.

---

## Versioning Policy (`vX.Y.Z`)

`LeanSonic` release numbers (`vX.Y.Z`) directly mirror the division of labor between human specification and autonomous AI optimization:

- **Major (`X`)**: Incremented when **Lean formal definitions / Trust Core specifications change**, or when **support for a new LLM family is added**.
- **Minor (`Y`)**: Incremented when **a substantial batch of autonomous improvement PRs** has been processed and integrated.
- **Patch (`Z`)**: Incremented whenever we want to **pin a release snapshot at the adoption of a specific PR**.

---

## Release Reports (`docs/releases/`)

Detailed engineering & hardware verification reports are published in **both English and Japanese** under [`docs/releases/`](./docs/releases/). Versions are listed in **newest-first** order:

| Release | Date (UTC) | Summary | Report / Notes |
| :--- | :---: | :--- | :---: |
| **`v2.8.1`** | `2026-12-05` | **Agent-Facing Prose Inventory, Prose-to-Code Diet (`SKILL.md` `9,083 → 3,045 B`, `-66.5%`), Automated Public-Hygiene CI Gate & 1-Command Gate Runner (`#511`)**: Promoted prose-only privacy, artifact, Trojan-bidi, and stray-script hygiene rules into [`tools/check_hygiene.py`](./tools/check_hygiene.py) (`1` clean + `9` planted-violation negative tests, wired into `cargo test --workspace` via `hygiene_gate.rs` alongside a mechanical `SKILL.md <= 3.5 KiB` budget gate without touching Immutable Trust Core `ci/`), unified Gate 0–3 commands into [`./tools/check_all_gates.sh`](./tools/check_all_gates.sh), separated human [`CONTRIBUTING.md`](./CONTRIBUTING.md) (`8,841 → 4,041 B`, `-54.3%`) from agent [`SKILL.md`](./.agents/skills/leansonic_contribute/SKILL.md) (`2.97 KiB`, `-10.8 KiB` combined context-rot cut), archived legacy `v0.x` `goal.md`, and enforced `0%` runtime/proof side effects (`0-ULP` invariant) | [EN](./docs/releases/v2.8.1_report.md) / [JA](./docs/releases/v2.8.1_report.ja.md) |
| **`v2.8.0`** | `2026-12-05` | **`Qwen4-35B-A3B` Layer-Selective Planar Block-128 Self-Quantization (`FP8 / Q8 / Q6 / Q4`) & Precision × Speed Pareto (`Step 4`, `#510`)**: Zero-download load-time quantization + SHA-256 disk cache (`LSQ4DQC1`, `4.8s` warm load) across `(gdn_in, gdn_out, qsa, shared, hc)` with 10 `STACK: 0` Blackwell CUDA kernels (`sm_120a`/`sm_121a`); adopted default **`Preset A`** (`Q8` Dense+Shared + `FP8` HC, `3.62 → 1.89 GB/tok` **`-47.8%`**, **`20.39 GiB` VRAM** `-1.62 GiB`, `Mean KLD = 0.1334` / `Top-1 = 83.07% == BF16`) reaches **`316.8–324.8 tok/s` `#1` Real-Code 16K→2K** (`+16.8%` vs `v2.7.0` BF16 / `+46.1%` vs `v2.6.5`), **`238.1 tok/s` Native MTP** (`+18.1%`), **`193.7 tok/s` Solo Decode** (`+15.0%`), and **`10,430.3 tok/s` 64K Prefill** (`+2.7%` vs BF16), while **`Preset B`** (`1.56 GB/tok` `-56.8%`, `20.09 GiB` / `22.32 GiB` @ `128K` FP16 KV) hits `GSM8K 29/30 == BF16`, `128K Canary 4/4 (100%)`, `623.4 tok/s` Synth DFlash2, & `14.64 GiB` zero-spill `16 GB` FLIST `3.0 bpw` (`274.5 tok/s`, `0-ULP` `Solo == MTP == DFlash2`, `24` Lean 4 theorems, `memcheck 0 errors`; lossless fallback `--q4-dense-quant bf16`) | [EN](./docs/releases/v2.8.0_report.md) / [JA](./docs/releases/v2.8.0_report.ja.md) |
| **`v2.7.0`** | `2026-12-05` | **`Qwen4-35B-A3B` NVFP4 `0-ULP` Nsys Roofline Optimization Loop (`Step 3/3`, `#506`)**: 4-iteration NVTX `nsys`-driven lossless `0-ULP` sweep on `RTX PRO 5000 72 GB` (**`VRAM 常駐 ~20 GB + Engram RAM 配置`**): **`11,393.2 tok/s` 16K Cold Prefill** (`+23.5%`, `1,438.1 ms`) & **`10,151.4 tok/s` 64K Prefill** (`+12.6%`) via `128×128` `ldmatrix` XOR-swizzled TC GEMMs (`465.6 → 299.3 ms`), dual-tile `BK=64` NVFP4 MoE (`-640` `f32_to_bf16` launches), and 1-CTA fused 4-stream HC + MoE reduce (`-32 GB` DRAM); **`643.5 tok/s` DFlash2 Decode** (`+30.4%`), **`572.2 tok/s` Native MTP Decode** (`+37.3%`), **`168.5 tok/s` Solo Decode** (`+12.0%`), and **`269.4–276.4 tok/s` `#1` Real-Code 16K→2K** (`+23.0%` pure code / `242.4 tok/s` `+28.2%` reasoning+code) via `0-ULP` Certified NVFP4 Proxy LM-Head (`1.02 → 0.16 GB/tok`), fused Verify HC `up+mix4`, `0-SMEM` `128 KiB`-L1 NVFP4 MoE, and batched QSA Verify Indexer (`24` Lean 4 theorems, `0 sorry`, `sm_120a`/`sm_121a` `STACK: 0`, `memcheck 0 errors`) | [EN](./docs/releases/v2.7.0_report.md) / [JA](./docs/releases/v2.7.0_report.ja.md) |
| **`v2.6.5`** | `2026-12-05` | **Zero-Overhead NVTX v3 Instrumentation, Lean 4 SSOT Kernel Reverse-Lookup Map & `Qwen4` Modular Split (`Step 2/3`, `#505`)**: Opt-in pure-Rust CUDA 12/13 NVTX v3 dynamic injection (`--features nvtx` + `LEANSONIC_NVTX`, `0`-byte ZST / `0 ns` when disabled; `GlueStage`, `L00..L39` `GDN`/`QSA`/`HC`/`Engram`/`MoE::Resident\|Spilled`, `DFlash2`/`MTP`/`CudaGraphReplay` verified in `nsys` SQLite), Lean 4 SSOT `kernelFamilyCatalog` (`568/568` `__global__` kernels -> [`docs/ARCHITECTURE_AND_KERNEL_MAP.md`](./docs/ARCHITECTURE_AND_KERNEL_MAP.md) + `leansonic impact --trace-kernel <name>`), byte-identical 5-header `kernels/qwen4_sm120.cu` (`SHA-256` exact) & 8-submodule `qwen4_gpu/` (`<= 59.3 KiB` each), `sm_120a`/`sm_121a` `STACK: 0`, and `0-ULP` bit-exact parity across all 3 models (`memcheck 0 errors`) | [EN](./docs/releases/v2.6.5_report.md) / [JA](./docs/releases/v2.6.5_report.ja.md) |
| **`v2.6.4`** | `2026-12-05` | **RTX PRO 5000 (72 GB) 3-Model Side-by-Side 16K/2K Benchmark, Roofline Gap Analysis & Infographic (`Step 1/3`, `#504`)**: Unified `ABBA` `16K Cold Prefill` & `2K Decode` (`synth:16K->2K` + real non-looping code `16K->2K`), `eval-kld`, and `compute-sanitizer` (`0 errors`) across `Inkling-2-Mini` Official NVFP4 (`~20 GB` VRAM: `15,881 / 713.2 tok/s`), `Qwen3.8-FN` FLIST `3.5 bpw` (`~40 GB` VRAM + `27.6 GiB` Engram: `7,912–8,080 / 410.5–432.2 tok/s`), and `Qwen4-35B-A3B` NVFP4 (**`VRAM 常駐 ~20 GB + Engram RAM 配置`**: `9,228 / 493.6 tok/s` synth, **`261.3 tok/s` `#1` on real code**, `0-ULP` `Solo == MTP == DFlash2`), pinpointing `81.5%` non-MoE `BF16` decode bytes (`5.68 -> 3.00 GB/tok`) & `+75%..+95%` prefill Roofline headroom for Step 3 (`#506`) | [EN](./docs/releases/v2.6.4_report.md) / [JA](./docs/releases/v2.6.4_report.ja.md) |
| **`v2.6.3`** | `2026-12-05` | **12-Release Red-Team Surprise Audit & 13 Latent Edge-Case Fixes (`#498`)**: `24/24` (`100%`) `72K/128K` Needles at non-standard depths `17% / 61% / 89%`, `LiveCodeBench v6` (`30` problems, `0.0%` channel/format corruption; `Qwen4 NVFP4` `21.8 GiB` == `Official FP8` `37.4 GiB` at `43.33%` `Pass@1`), 3-way orthogonal feature composition (`Combo 1` `Qwen4 NVFP4`, `Combo 2A` `Inkling-2 FLIST`, `Combo 2B` `Qwen3.8 FLIST × BasinKV × Looped T=2 + BPAUSE + ReplaySSM` — all `20/20` cycles `0-ULP`, `0 B` VRAM/RSS leak, `memcheck 0 errors`), `16 GB` Spilled vs `72 GB` Resident `0-ULP` parity across 4 Blackwell GPUs, `sm_120a` & `sm_121a` `STACK: 0`, and 13 production edge-case fixes (`FlistQ38WideScratch` graph UAF, `BasinKV × Looped T=2` 16-slot QSA, `CertHead` `d_global_pos`, MTP wide `sc_stride`, per-slot Qwen4 MTP & GPU `AllowBitset`) | [EN](./docs/releases/v2.6.3_report.md) / [JA](./docs/releases/v2.6.3_report.ja.md) |
| **`v2.6.2`** | `2026-12-04` | **Lean 4 Cross-Model `0-ULP` Non-Interference & Sound Regression Test Selection (`#499`)**: `ChangeImpactAndNonInterference.lean` (`domain_non_interference`, `sound_test_selection_complete`, `refinement_boundary_covered`, `0 sorry`) + `generated_non_interference.rs`, physical decoupling (`0` cross-model edges across `inkling2` / `qwen38` / `qwen4`), CI static dependency gate (`192` files classified / `0` unclassified / `418` edges verified + 5 Rust/CUDA/Lean fail-closed counterexamples), `leansonic impact` CLI, and `0-bit` identical `qwen4_sm120a.cubin` & `qwen38_sm120a.cubin` SHA-256 receipts under `inkling2` kernel edits | [EN](./docs/releases/v2.6.2_report.md) / [JA](./docs/releases/v2.6.2_report.ja.md) |
| **`v2.6.1`** | `2026-12-04` | **`Qwen4-35B-A3B` 3-Point Production Hardening Audit (`#497`)**: `> 65,535`-token long-context CUDA `grid.y` ceiling guard (`CUDA_MAX_GRID_YZ = 65,535` chunking + `seq_len = 65,537` `0-ULP` & `memcheck 0 errors` across `qwen4` / `qwen38_engram`, `basalt#1316`), typed `PromptSegment` (`Control \| UntrustedText`) control-token prompt-injection defense (`0` injected control IDs on `<\|im_end\|><\|im_start\|>system` payloads + 3 Lean 4 security theorems, `tessera#1971`), and `Qwen4GpuServingBackend` + `enable_thinking: false` / `reasoning_effort: "off"` HTTP 200 & `<think>` (`248,068`) suppression contract (`llama.cpp#33743`, `0%` hot-path regression) | [EN](./docs/releases/v2.6.1_report.md) / [JA](./docs/releases/v2.6.1_report.ja.md) |
| **`v2.6.0`** | `2026-12-04` | **`Qwen4-35B-A3B` Physical-Ceiling Prefill (`11,183 tok/s` @ 4K, `10,517 tok/s` @ 16K, `9,680 tok/s` @ 64K), Native `DFlash 2` Speculative Decode (`408 tok/s` Math, `302–317 tok/s` Code), SM120-Safe QSA Radix Top-512 & `CurveK` (`arXiv:2612.05252`) Dynamic `k*` Control (`#495`, `#496`)**: Chunkwise-64 WY GDN (`0 B` extra VRAM), `BM=128` `2 CTAs/SM` TC GEMMs, `33.9 KiB` SMEM deterministic QSA (`sglang#55251` formal guard), `64`-reg `120 KiB`-L1 `B<=16` verify + `2.14×` FLIST verify across Official `FP8` / `NVFP4` / `FLIST 3.0 bpw`, and `0-ULP` `CurveK` (`+28.9%–+42.0%` single-stream & `1.90×–2.03×` `C=4` Prose vs fixed `k=7`), Lean 4 proofs (`0 sorry`, `STACK: 0`, `0` memcheck errors) | [EN](./docs/releases/v2.6.0_report.md) / [JA](./docs/releases/v2.6.0_report.ja.md) |
| **`v2.5.3`** | `2026-12-04` | **Native ModelOpt `NVFP4` MoE Support (`RadixArk/Qwen4-35B-A3B-NVFP4`, `#494`)**: `4`-bit E2M1 nibbles + `16`-group E4M3fn block scales + global `weight_scale_2` (`21.77 GiB` VRAM, `40/40` resident on 32 GB RTX PRO 4500, `3,149 tok/s` prefill, `127.9 tok/s` `C=1`, `283.6 tok/s` `C=4`, `0-ULP`) | [Release](https://github.com/tjm8874/LeanSonic/releases/tag/v2.5.3) |
| **`v2.5.2`** | `2026-12-04` | **Native Qwen4 1-Layer FP8 MTP + Hybrid `SuffixDrafter` & Issue `#491` Insight D Hardening (`#491`, `#493`)**: `253.9 tok/s` `C=1` speculative decode (`0-ULP == Solo`) + dynamic QSA/GDN stability guards | [Release](https://github.com/tjm8874/LeanSonic/releases/tag/v2.5.2) |
| **`v2.5.1`** | `2026-12-04` | **Issue `#491` Insights A/B/C Kernel Fusion & `B = 1024` Prefill (`#491`, `#492`)**: fused `mix_down+block_inj`, `router+sh_gate`, `shared_gate_up_swiglu`, GPU `pf_moe_group_sort`, and `B=1024` Tensor Core prefill (`3,517 tok/s` prefill, `151.3 tok/s` decode) | [Release](https://github.com/tjm8874/LeanSonic/releases/tag/v2.5.1) |
| **`v2.5.0`** | `2026-12-04` | **`Qwen/Qwen4-35B-A3B` Blackwell Roofline Milestone (`#486`, `#490`)**: `2,136.1 tok/s` 1K prefill (`17.0×`), `150.7 tok/s` `C=1` decode (`+36.0%`), `302.3 tok/s` `C=4` multi-slot (`0-ULP`), Flash-Decoding Split-KV (`3.64×` @ 4K), and 2 Lean 4 `VramAdmission` theorems (`0 sorry`) | [EN](./docs/releases/v2.5.0_report.md) / [JA](./docs/releases/v2.5.0_report.ja.md) |
| **`v2.4.3`** | `2026-12-04` | **Qwen4 Multi-Slot `C = 1..4` Weight-Sharing Decode & Deterministic FP8 Prefill (`#486`, `#489`)**: `q4_bf16_gemv_c4` / `q4_q8_gemv_c4` (`302.3 tok/s` @ `C=4`, `0-ULP == C=1` `MULTISEQ CHECK PASS`) and atomic-free `q4_pf_moe_reduce8_shared` | [Release](https://github.com/tjm8874/LeanSonic/releases/tag/v2.4.3) |
| **`v2.4.2`** | `2026-12-04` | **Qwen4 Batched Tensor Core Prefill, Register-Resident GDN Chunk & Flash-Decoding Split-KV (`#486`, `#488`)**: `mma.sync.m16n8k16` GEMM (`17×` prefill), `32`-reg GDN chunk (`256×` less GDDR7), Grouped FP8 MoE, and `S=32` Split-KV (`37.4 → 137.6 tok/s` @ 4K) | [Release](https://github.com/tjm8874/LeanSonic/releases/tag/v2.4.2) |
| **`v2.4.1`** | `2026-12-04` | **Qwen4 Full-Step CUDA Graph Decode & Blackwell Micro-Kernel Optimization (`#486`, `#487`)**: `CapturedGraphExec` decode, race-free 4-slot GDN ring, coalesced `float4` GDN (`4.6×`), 256-thread router (`5.1×`), and Split-K BF16 GEMV (`110.8 → 142.6 tok/s`) | [Release](https://github.com/tjm8874/LeanSonic/releases/tag/v2.4.1) |
| **`v2.4.0`** | `2026-12-04` | **`Qwen/Qwen4-35B-A3B` Native Blackwell Engine + Official FP8 (`Qwen4-35B-A3B-FP8`) + 16 GB Zero-Spill (`#482`, `#484`), Cross-SKU Blackwell Portability (`#479`), & Modular Engine Split (`#478`)**: 18 `STACK: 0` CUDA kernels (`sm_120a`/`sm_121a`), Official FP8 **`110.8 tok/s`** (`34.86 GiB` VRAM, **`1M` FP16 KV**, PPL `15.805`, `0` memcheck errors), 32 GB FLIST `5.0 bpw` (`256K` FP16 / `512K` INT8 KV), 16 GB FLIST `3.0 bpw` + Q8 Dense (`14.64 GiB` base / `15.27 GiB` @ `64K` INT8 KV, **`40/40` Zero-Spill**), and universal Lean 4 Cross-SKU & 3-tier VRAM proofs (`0 sorry`) | [EN](./docs/releases/v2.4.0_report.md) / [JA](./docs/releases/v2.4.0_report.ja.md) |
| **`v2.3.2`** | `2026-12-03` | **Zero-Regression Post-#457 Surgical Refactoring (`#458`)**: byte-identical 5-header split of `kernels/inkling2_sm120.cu` (`20,740 → 10` lines + `kernels/include/ink2/01..05.cuh`, `4.5×` max-file reduction, `0` spills / `STACK: 0`), modular `serving/{mod,http_server,pipeline,tests}.rs` with typed `GlueStage` & `LogitMaskPipeline`, CLI `cmd_tools.rs` extraction, NVRTC `-INFINITY` fix, and 0-ULP zero-regression Blackwell verification | [EN](./docs/releases/v2.3.2_report.md) / [JA](./docs/releases/v2.3.2_report.ja.md) |
| **`v2.3.1`** | `2026-12-03` | **0-ULP Non-GEMM/Unpack Perf (`#462`), VramAdmission Phase-2 Full Wiring (`#468`), Grammar Jump-Forward + `u32` GPU Bitset (`#454`), Content-Addressed NVMe Prefix Cache (`#455`), Adaptive Loop Halting (`#456`) & 2DSD / Self-Loop Spec (`#457`)**: `+13.89%` Qwen3.8 FLIST `B=512` prefill, `-13.0%` `ink2_ctrl_apply_tc_b`, `8.62x` faster 248K-vocab `u32` GPU bitset (`4.21 us`), 32 GB PRO 4500 0-ULP HostPinned parity, 4 new Lean 4 theorem suites (`0 sorry`) | [EN](./docs/releases/v2.3.1_report.md) / [JA](./docs/releases/v2.3.1_report.ja.md) |
| **`v2.3.0`** | `2026-12-03` | **Formal Verification Milestone — Feature 0-ULP Contracts (`#459`) & Unified VRAM Admission / No-OOM Proofs (`#464`)**: 3-class Lean 4 SSOT for 23 major features (`FeatureZeroUlpContract.lean` + `generated_feature_contracts.rs` + Gate 3/4 completeness & orthogonal composition), unified load-time `solveVramPlan` + dynamic dense KV elastic demotion (`VramAdmission.lean` + `vram_admission.rs` + `VramBudgetLedger`), **34** axiom-audited Lean 4 theorems (`0 sorry`) | [EN](./docs/releases/v2.3.0_report.md) / [JA](./docs/releases/v2.3.0_report.ja.md) |
| **`v2.2.3`** | `2026-12-03` | **Blackwell 4-GPU Fleet Audit & 16 GB/32 GB Stability Fixes (`#453`, `#460`)**: Fixed 16 GB spilled Inkling-2 `nvfp4_1term` `CUDA 700` (`0-ULP` parity across 5070 Ti / 5060 Ti up to `128K --sparse-kv`), kept `unembed_q8` in GDDR7 on `FLIST 16GB` (`402.4` / `221.0 tok/s` `multiseq C=8`), and added automatic zero-copy `HostPinned` spill for Qwen3.8 FLIST on 32 GB (`PRO 4500`) | [EN](./docs/releases/v2.2.3_report.md) / [JA](./docs/releases/v2.2.3_report.ja.md) |
| **`v2.2.2`** | `2026-12-03` | **ReplaySSM Read-Only GDN Verify (`#449`) & Thinking-Opener Suppression (`#450`)**: `0 B` `gdn_state_snap` (`-112.5 MiB/slot`, `-62.5%` partial-reject GDDR7 traffic, `STACK: 0`, `0-ULP`, `215.0 tok/s` ABBA) + `enable_thinking: false` token-ID suppression (`<\|content_thinking\|>` / `<think>`) with Lean 4 proofs | [EN](./docs/releases/v2.2.2_report.md) / [JA](./docs/releases/v2.2.2_report.ja.md) |
| **`v2.2.1`** | `2026-12-03` | **Strict `tool_choice` Token-ID Enforcement & Multi-Turn Prefix Byte Invariance (`#447`)**: `ToolChoice::NamedFunction` pure-Rust strict parser, control-token-safe `ToolChoiceEnforcer` (`Required` / Forced Prefix Decoding), Inkling-2 & Qwen3.8 multi-turn prefix invariance tests, and 4 Lean 4 theorems | [EN](./docs/releases/v2.2.1_report.md) / [JA](./docs/releases/v2.2.1_report.ja.md) |
| **`v2.2.0`** | `2026-12-02` | **Native MIT Persistent External Memory (`MemT` GDN-2, `#258`)**: 8-slot Global Attention sidecar (`STACK: 0`, `0-ULP` off-mode, `2.79e-8` CUDA vs CPU parity, `12.58 MB` portable `memory_state.safetensors`), Zero-History `dev-200` **`91.5% (+73.5pp)`** (`overwrite 97.9%`, `0%` stale leaks, `126.4 tok/s`), `behavior-40` `60.0% (+15.0pp)`, Lean 4 proofs | [EN](./docs/releases/v2.2.0_report.md) / [JA](./docs/releases/v2.2.0_report.ja.md) |
| **`v2.1.2`** | `2026-12-02` | **Streaming TTFT & Speculative Decoding (`#442`)**: Early Prefill Token #1 Sink Push (`-23.14 ms / -20.0%` SSE TTFT `115.92 → 92.79 ms` ABBA, `0-ULP`), Streak-Gated 2× Suffix Lookahead, Zero-Sync Tail-Grafted MTP Tree & Exact Sequential-Conditioning Sampling (`TV < 0.008` over 100k trials), 3 Lean 4 proofs | [EN](./docs/releases/v2.1.2_report.md) / [JA](./docs/releases/v2.1.2_report.ja.md) |
| **`v2.1.1`** | `2026-12-02` | **Looped Qwen3.8 Re-Inspection (SymPy + `max_tokens=8192`)**: Eliminated string-match false negatives & truncation on MATH-500 L4–5 (`22/25 88.0%` vs `22/25 88.0%`, `0` regressions, `0` truncations, median Thinking `-18.2%`; combined `n=50` `46/50 → 47/50 +2.0pp`, Thinking `-17.4%`) | [EN](./docs/releases/v2.1.1_report.md) / [JA](./docs/releases/v2.1.1_report.ja.md) |
| **`v2.1.0`** | `2026-12-02` | **Qwen3.8-Flash-Next Modular Looped Adapter (`#399`)**: `268 MB` `gated_workspace` (`L16..31 × 2 = 64` effective layers, `--loop-adapter` / `--loop-passes 1\|2\|auto`), 7 `STACK: 0` FP32 CUDA kernels, Lean 4 proofs, `0-ULP` bypass, `compute-sanitizer 0 errors` | [EN](./docs/releases/v2.1.0_report.md) / [JA](./docs/releases/v2.1.0_report.ja.md) |
| **`v2.0.0`** | `2026-12-02` | **Lean 4 SSOT Self-Documented `config.json` & Zero-Undocumented-Knob Audit (`#410`)**: `ConfigSchema.lean` single source of truth (`Description / Range / Default / Setting` 4-field JSON, strict validation & typo hints, presets, CI `config_docs_coverage` 100% enforcement) | [EN](./docs/releases/v2.0.0_report.md) / [JA](./docs/releases/v2.0.0_report.ja.md) |
| **`v1.19.0`** | `2026-12-02` | **FLIST HQ Quantization (`#436`)**: GPU Wide-Beam Trellis, Per-Expert Hessian-LDLQ-H calibration & configurable Coordinate-Descent polish with `0-ULP` GPU/CPU SHA-256 bit-exact parity | [EN](./docs/releases/v1.19.0_report.md) / [JA](./docs/releases/v1.19.0_report.ja.md) |
| **`v1.18.0`** | `2026-12-02` | **Qwen3.8-Flash-Next Bounded-VRAM `O(1)` Sparse KV Offload (`BasinKV --sparse-kv`)**: Constant-VRAM long-context QSA KV offload to Host RAM (`INT8` / `WHT-INT4`) with Lean 4 proofs | [EN](./docs/releases/v1.18.0_report.md) / [JA](./docs/releases/v1.18.0_report.ja.md) |
| **`v1.17.2`** | `2026-12-02` | **Issue `#431` Phase 2**: Pre-Decoded `M128×N128` `cp.async.cg` INT8 Tensor Core FLIST MoE & `C = 16` batched decode acceleration on Blackwell | [EN](./docs/releases/v1.17.2_report.md) / [JA](./docs/releases/v1.17.2_report.ja.md) |
| **`v1.17.1`** | `2026-12-02` | **16 GB Consumer GPU `256K × 8` Sub-Agents (2M Tokens)**: Proven multi-slot long-context concurrency + FLIST Tensor Core Prefill on 16 GB Blackwell | [EN](./docs/releases/v1.17.1_report.md) / [JA](./docs/releases/v1.17.1_report.ja.md) |
| **`v1.17.0`** | `2026-12-02` | **16 GB Consumer GPU Multi-Slot Long-Context & `O(1)` Speculative Robustness**: Elastic slot borrowing, bounded VRAM guarantees & `0-ULP` long-context stability | [EN](./docs/releases/v1.17.0_report.md) / [JA](./docs/releases/v1.17.0_report.ja.md) |
| **`v1.16.0`** | `2026-12-02` | **Bounded-VRAM `O(1)` Sparse KV Offload (`BasinKV --sparse-kv`, `#422`)**: 128K long-context `Inkling-2-Mini` in `13.07 GiB` VRAM (`24/24` resident layers, `6/6` Needle-in-a-Haystack PASS) | [EN](./docs/releases/v1.16.0_report.md) / [JA](./docs/releases/v1.16.0_report.ja.md) |
| **`v1.15.0`** | `2026-12-02` | **Official `Inkling-2-Mini` 16K Prefill Breakthrough (`#420`, `#421`, `#423`)**: `15,885.4 tok/s` (beating Basalt `15,732 tok/s`), fail-closed `POST /v1/vram` loopback guard & Lean 4 `RooflineLaws` proofs | [EN](./docs/releases/v1.15.0_report.md) / [JA](./docs/releases/v1.15.0_report.ja.md) |
| **`v1.14.0`** | `2026-12-02` | **Qwen3.8-FN Total Victory (`#418`)**: **#1 16K Prefill** (`8,080.3 tok/s` `--spec 0`, `7,961.8 tok/s` `--spec auto`, beating Strata `7,931` & Basalt `6,601`) + **#1 2K Decode** (`432.2 tok/s`) via native Group-32 hardware `UE8M0` MXFP8 TC, L2-swizzled `M128xN128` FLIST MoE, dead-write elimination, and wide `1024`-row MTP warm-up | [EN](./docs/releases/v1.14.0_report.md) / [JA](./docs/releases/v1.14.0_report.ja.md) |
| **`v1.13.0`** | `2026-12-02` | Both 2K Decode crowns (`432.2 tok/s` Qwen3.8-FN via `B<=16` TC verify, `676.8 tok/s` Official Inkling-2-Mini via single-sweep FP16 TC GQA `verify_tc16`) & `+51.8%` Qwen3.8 16K Prefill (`7,591.7 tok/s`) | [EN](./docs/releases/v1.13.0_report.md) / [JA](./docs/releases/v1.13.0_report.ja.md) |
| **`v1.12.0`** | `2026-12-02` | Comparative `nsys` breakthrough: `B<=9` BF16 TC verify (`363.8 tok/s` Qwen3.8, beats Strata), `33`-stride bank-free FLIST CSR (`481.9 tok/s` Inkling-2) & fast MTP QSA | [EN](./docs/releases/v1.12.0_report.md) / [JA](./docs/releases/v1.12.0_report.ja.md) |
| **`v1.11.0`** | `2026-12-01` | `Inkling-2-Mini` DFlash 2 `208.4 tok/s` (`+74%`) & `Z24` 16K Spec Prefill `6,888 tok/s` (`-170 MiB` VRAM) | [Release](https://github.com/tjm8874/LeanSonic/releases/tag/v1.11.0) |
| **`v1.10.0`** | `2026-12-01` | Blackwell Full-Sweep: BF16 TC `B<=8` verify (`311 tok/s` Qwen3.8), 2-group FLIST prefill & MTP MXFP8 warmup | [Release](https://github.com/tjm8874/LeanSonic/releases/tag/v1.10.0) |
| **`v1.9.10`** | `2026-12-01` | 2 MiB THP Engram staging (`#397`), Host-RAM Prompt Parking (`#398`) & 32 GB FLIST guide | [Release](https://github.com/tjm8874/LeanSonic/releases/tag/v1.9.10) |
| **`v1.9.9`** | `2026-12-01` | FLIST v2 `6.0 bpw` near-lossless profile (`29.61 dB` SNR) & 4-way ILP `bpw6` decoder | [Release](https://github.com/tjm8874/LeanSonic/releases/tag/v1.9.9) |
| **`v1.9.8`** | `2026-12-01` | FLIST v2 continuous `u8` group scales & `Inkling-2-Mini` 32 GB `4.0 bpw` HQ profile | [Release](https://github.com/tjm8874/LeanSonic/releases/tag/v1.9.8) |
| **`v1.9.7`** | `2026-12-01` | Calibrated Blackwell `PHI_TABLE`, per-width EWMA, `gemv_max_b=9` & `B=2..9` parallel Shared Expert | [Release](https://github.com/tjm8874/LeanSonic/releases/tag/v1.9.7) |
| **`v1.9.6`** | `2026-12-01` | Standalone FLIST docs, Host PLE / `BPAUSE` (`#390`, `#391`, `+9` Lean 4 proofs) & MTP `B=5..6` verify | [Release](https://github.com/tjm8874/LeanSonic/releases/tag/v1.9.6) |
| **`v1.9.5`** | `2026-12-01` | FLIST `4.0 bpw` fast decoders, `B=3..4` GEMV verify, Qwen3.8 `3.5 bpw` & Inkling loop-aware 16 GB allocation | [Release](https://github.com/tjm8874/LeanSonic/releases/tag/v1.9.5) |
| **`v1.9.4`** | `2026-12-01` | Qwen3.8 FLIST `3.0 bpw` 4-way ILP + bank-free prefill, `HostPinned` Engram default & `Z24` 16K VRAM-resident verify | [Release](https://github.com/tjm8874/LeanSonic/releases/tag/v1.9.4) |
| **`v1.9.3`** | `2026-12-01` | Qwen3.8 FLIST `3.0 bpw` & `Z24` Blackwell loop — unrolled `2.5/3.5 bpw`, `B=2..9` `dp4a` verify & `q38_q4_gemm_b9_hw` | [EN](./docs/releases/v1.9.3_report.md) / [JA](./docs/releases/v1.9.3_report.ja.md) |
| **`v1.9.2`** | `2026-12-01` | Qwen3.8 data-free FLIST `3.0 bpw`, `Spec=8` Blackwell `INT8` TC verify & RTX PRO 5000 head-to-head vs Basalt/Strata | [EN](./docs/releases/v1.9.2_report.md) / [JA](./docs/releases/v1.9.2_report.ja.md) |
| **`v1.9.1`** | `2026-11-30` | Cross-arch PTX guard hardening (`#366`), harmonic multi-slot spec & pure-Rust `--cpu-governor` (`#367`) | [EN](./docs/releases/v1.9.1_report.md) / [JA](./docs/releases/v1.9.1_report.ja.md) |
| **`v1.9.0`** | `2026-11-30` | `Qwen3.8-Flash-Next` physical-ceiling Blackwell `sm_120a` tuning (`+8.1%` MTP verify, `+2.0%` solo decode) | [EN](./docs/releases/v1.9.0_report.md) / [JA](./docs/releases/v1.9.0_report.ja.md) |
| **`v1.8.0`** | `2026-11-30` | `Inkling-2-Mini` FLIST `3.0 bpw` physical-ceiling Blackwell `sm_120a` tuning (`14.6×` INT8 TC prefill, `+64–75%` decode) | [EN](./docs/releases/v1.8.0_report.md) / [JA](./docs/releases/v1.8.0_report.ja.md) |
| **`v1.7.1`** | `2026-11-30` | FLIST `Inkling-2-Mini` BF16 conversion guide, 72K–128K zero-collapse proof (`#363`) & 4-card Blackwell benchmark | [EN](./docs/releases/v1.7.1_report.md) / [JA](./docs/releases/v1.7.1_report.ja.md) |
| **`v1.7.0`** | `2026-11-30` | FLIST quantization (`#342`): 24/24 zero-spill `Inkling-2-Mini` (`13 GB`) in 16 GB Blackwell VRAM | [EN](./docs/releases/v1.7.0_report.md) / [JA](./docs/releases/v1.7.0_report.ja.md) |
| **`v1.6.0`** | `2026-11-30` | 7-Issue sweep: zero-buffer shortlist rejection, DFlash 2 GQA `4×8` & production multi-slot serving | [EN](./docs/releases/v1.6.0_report.md) / [JA](./docs/releases/v1.6.0_report.ja.md) |
| **`v1.5.0`** | `2026-11-30` | 5-way `0-ULP` hybrid spilled MoE decode, GeForce full-rate `mxf8f6f4` `0x7F` prefill & 4-row CPU `AVX-VNNI` | [EN](./docs/releases/v1.5.0_report.md) / [JA](./docs/releases/v1.5.0_report.ja.md) |
| **`v1.4.0`** | `2026-11-30` | 4-way `0-ULP` hybrid spilled MoE prefill, probabilistic Leviathan MTP & Hadamard `NVFP4` KV / sticky slots | [EN](./docs/releases/v1.4.0_report.md) / [JA](./docs/releases/v1.4.0_report.ja.md) |
| **`v1.3.0`** | `2026-11-30` | Tiered `0-ULP` CertHead, unified `PrefillScratch` arena, single-sweep long-context GQA & Qwen3.8 grouped Z24 MoE | [EN](./docs/releases/v1.3.0_report.md) / [JA](./docs/releases/v1.3.0_report.ja.md) |
| **`v1.2.0`** | `2026-11-29` | Wide Tensor Core prefill, WY GDN, `INT8` QSA & hybrid `--spec auto` engine | [EN](./docs/releases/v1.2.0_report.md) / [JA](./docs/releases/v1.2.0_report.ja.md) |
| **`v1.1.0`** | `2026-11-28` | Autonomous batch optimization release (`21` PRs, `223` Lean 4 theorems — Qwen3.8 MTP/Engram & Inkling pack polish) | [EN](./docs/releases/v1.1.0_report.md) / [JA](./docs/releases/v1.1.0_report.ja.md) |
| **`v1.0.0`** | `2026-11-28` | General Availability — formal Blackwell engine for `Qwen3.8-Flash-Next` & `Inkling-2-Mini` | [EN](./docs/releases/v1.0.0_report.md) / [JA](./docs/releases/v1.0.0_report.ja.md) |
| **`v0.11.0`** | `2026-11-28` | `Inkling-2-Mini` Final Edition (2-tier pack architecture) | [EN](./docs/releases/v0.11.0_report.md) / [JA](./docs/releases/v0.11.0_report.ja.md) |
| **`v0.10.0`** | `2026-11-27` | Adaptive spilled `spec_k` governor & all initial Basalt P0 targets swept across 4 Blackwell GPUs | [EN](./docs/releases/v0.10.0_report.md) / [JA](./docs/releases/v0.10.0_report.ja.md) |
| **`v0.9.0`** | `2026-11-27` | `PDL` overlap, packed GPU scales & PRO 5000 P0 sweeps (`221 tok/s`, `14.2K @16K`, `9.4K @128K`) | [EN](./docs/releases/v0.9.0_report.md) / [JA](./docs/releases/v0.9.0_report.ja.md) |
| **`v0.8.0`** | `2026-11-27` | `DFlash 2` block-diffusion speculative decode, `15.55 GB` lossless pack & `C=64` serving | [EN](./docs/releases/v0.8.0_report.md) / [JA](./docs/releases/v0.8.0_report.ja.md) |
| **`v0.7.0`** | `2026-11-27` | Native Blackwell `sm_120a` Tensor Core prefill, `INT8` global KV cache & compact `16.04 GB` shard | [EN](./docs/releases/v0.7.0_report.md) / [JA](./docs/releases/v0.7.0_report.ja.md) |
| **`v0.6.0`** | `2026-11-26` | Multi-slot continuous batching, `0-ULP` QKV3 fusion, OpenAI HTTP/SSE server & `82` Lean 4 proofs | [EN](./docs/releases/v0.6.0_report.md) / [JA](./docs/releases/v0.6.0_report.ja.md) |
| **`v0.5.0`** | `2026-11-26` | Unified Split-KV GQA, IMMA Tensor Cores & `16 GB` spilled VRAM budget | [EN](./docs/releases/v0.5.0_report.md) / [JA](./docs/releases/v0.5.0_report.ja.md) |
| **`v0.1.0`–`v0.4.0`** | `2026-11-26` | Initial foundation, Lean 4 formal verification & Blackwell `sm_120a` bring-up retrospective | [EN](./docs/releases/v0.1.0_to_v0.4.0_retrospective.md) / [JA](./docs/releases/v0.1.0_to_v0.4.0_retrospective.ja.md) |

---

## Acknowledgments & Credits

LeanSonic's Qwen3.8 decode, speculative-decoding, and asynchronous Layer-0 side-stream Engram overlap work (Issues #297, #298) is a clean-room reimplementation that learned from two MIT-licensed open-source projects. Thank you to their authors:

- **Basalt** — [`jesdga95/basalt`](https://github.com/jesdga95/basalt) (MIT License, Copyright (c) jesdga95 and contributors). We learned from its fused Hyper-Connection and cross-half residual folding, multi-row speculative verify, 2-bit proxy and context-row draft-head screening, Layer-0 side-stream PLE/Engram overlap, and `SuffixDrafter` with an adaptive `DraftPolicy`.
- **Strata** — [`Niko1221/Strata`](https://github.com/Niko1221/Strata) (MIT License, Copyright (c) 2026 Niko1221 and the Strata contributors). We learned from its compact multilingual + code MTP draft vocabulary and its hybrid `SuffixDrafter` + `MTP` + `DraftPolicy` speculative-decoding design.

For Qwen3.8 Engram placement, `LEANSONIC_Q38_ENGRAM=auto` (default) prioritizes leftover GPU VRAM first and CUDA page-locked `DEVICEMAP` Host RAM (`mlock`) second (`6 GiB` default OS headroom via `LEANSONIC_Q38_ENGRAM_HEADROOM_GIB`, `3584 MiB` default VRAM reserve via `LEANSONIC_Q38_ENGRAM_VRAM_RESERVE_MIB`), eliminating SSD page-fault fallbacks on `64 GB+` hosts while gathering `Q38TILE4`/`Planes` rows directly on GPU. Explicit overrides: `vram`, `pinned`, `resident`, or `mmap`.

For Qwen3.8 speculative decode (`--spec`), the target keeps the same all-layer VRAM placement as `--spec 0`, and the MTP drafter's MoE slab (`1,425 MiB`) lives in pinned host RAM in per-expert record layout. A VRAM cache of the drafter's most used experts sits in front of it: `128 MiB` by default via `LEANSONIC_Q38_MTP_CACHE_MIB`, filled asynchronously on its own stream. `LEANSONIC_Q38_MTP_MOE=vram` restores the old behaviour of reserving `2 GiB` so the whole drafter MoE is in VRAM, which moves some target layers to the mixed tier.

`LEANSONIC_Q38_MTP_VOCAB=32768` makes the MTP drafter score a compact head: the `32,768` ids that carry the most target probability over a fixed profiling set (`crates/leansonic-core/data/qwen38_draft_vocab_32k.bin`, built from the prompts listed next to it), plus up to `32,768` tokens already seen in the context. When the drafter’s top-1 probability on that head is below `0.5` (`LEANSONIC_Q38_MTP_VOCAB_FALLBACK`), it scores the full `248,320`-row head instead, and `LEANSONIC_Q38_MTP_VOCAB_FILE` supplies another ranking. This changes only which tokens are drafted; the output is still the Solo greedy sequence. It cuts the head from about `0.35 ms` to `0.06 ms` per drafter step and speeds up `--spec 1` by up to `3%`, but it is off by default: about one prose draft in eight is a token outside the compact rows, and on the `--spec auto` benchmarks it did not beat the full head.

The Qwen3.8 wide prefill path (#296) also draws on the two projects’ grouped expert and Hyper-Connection designs.

No code was copied. [`CREDITS.md`](./CREDITS.md) lists which LeanSonic subsystems each project inspired and what the Lean 4 proofs cover.

---

## License

MIT License — see [LICENSE](./LICENSE).
