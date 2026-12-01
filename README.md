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

See the complete step-by-step guide in **[docs/MODEL_PREPARATION.md](./docs/MODEL_PREPARATION.md)** ([日本語ガイド](./docs/MODEL_PREPARATION.ja.md)) for VRAM-tiered recommendations, lossless text-only repacking, FLIST `3.0 bpw` quantization, drafter setup, and troubleshooting.

| Model / Drafter | Official Hugging Face URL | Format | Recommended VRAM |
| :--- | :--- | :--- | :---: |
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
| `--spec <K\|auto>` | `0` | Speculative draft depth (`0` = Solo Decode; `1..7` = `0-ULP` verified speculative decode via `DFlash 2` / `DSpark` / `Qwen3.8 MTP`). `auto` (Qwen3.8 only): each verify cycle picks either a zero-weight suffix draft of up to 7 tokens copied from the prompt/history or MTP drafts added one at a time while the drafter's top-1 probability says they will pay, up to the full `W = 8` window, followed by copied tokens that continue the drafted context. The choices use online acceptance and cycle-time estimates, and the drafting depth is capped by how many verify checkpoints fit in VRAM. The output is still the Solo greedy sequence. |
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

#### Generating FLIST `Inkling-2-Mini` (`13 GB`, 24/24 Zero-Spill in 16 GB VRAM) from Official BF16 / Orcarouter BF16

Convert any original unquantized **BF16** `Inkling-2-Mini` checkpoint (Official BF16 or `orcarouter/Inkling-2-Mini-abliterated`, `53.49 GB`) into a deterministic single-file **`13 GB` FLIST `3.0 bpw`** pack (`8.65 GiB` MoE + `422` untouched `model.visual.*` vision tensors = `607 MiB`; fits **24/24 Zero-Spill** on `RTX 5070 Ti 16GB` & `RTX 5060 Ti 16GB eGPU` with `4.4–5.0 GiB` free VRAM):

```bash
# 1. Download an unquantized BF16 checkpoint (do NOT pass the pre-quantized 19 GB NVFP4 pack)
hf download orcarouter/Inkling-2-Mini-abliterated --local-dir ./Inkling-2-Mini-BF16

# 2. Convert BF16 -> 3.0 bpw FLIST single-file pack (~18 min on CPU, deterministic SHA-256)
leansonic quantize-flist \
  --input  ./Inkling-2-Mini-BF16 \
  --output ./inkling2-flist-3.0bpw \
  --bpw 3.0 --beam 8

# 3. Run immediately (auto-detects FLIST v1) & verify 72K–128K zero-collapse
leansonic --weights ./inkling2-flist-3.0bpw -p "What is the capital of Japan?" -n 64
leansonic canary --weights ./inkling2-flist-3.0bpw --robust70k
```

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

Detailed engineering & hardware verification reports are published in **both English and Japanese** under [`docs/releases/`](./docs/releases/):

- **`v0.1.0` – `v0.4.0` Retrospective**: [English](./docs/releases/v0.1.0_to_v0.4.0_retrospective.md) | [日本語](./docs/releases/v0.1.0_to_v0.4.0_retrospective.ja.md) — Immutable Trust Core, Batched Prefill, `DSpark` Speculative Decode, and Initial `106 GB` `Qwen3.8-Flash-Next` Engine
- **`v0.5.0`**: [English](./docs/releases/v0.5.0_report.md) | [日本語](./docs/releases/v0.5.0_report.ja.md) — `16 GB` Spilled VRAM Budgeting & Lossless `Inkling-2-Mini` Shard Packing
- **`v0.6.0`**: [English](./docs/releases/v0.6.0_report.md) | [日本語](./docs/releases/v0.6.0_report.ja.md) — Multi-Slot Continuous Batching (`C = 1..64`) & `128K` Long-Context Split-KV
- **`v0.7.0`**: [English](./docs/releases/v0.7.0_report.md) | [日本語](./docs/releases/v0.7.0_report.ja.md) — `INT8` Global KV Cache & Wide `B = 1024` Grouped MoE Prefill
- **`v0.8.0`**: [English](./docs/releases/v0.8.0_report.md) | [日本語](./docs/releases/v0.8.0_report.ja.md) — `DFlash 2` Block-Diffusion Speculative Decoding & Exact-Size Sanitizer Gate
- **`v0.9.0`**: [English](./docs/releases/v0.9.0_report.md) | [日本語](./docs/releases/v0.9.0_report.ja.md) — `PDL` Overlap, Packed GPU Expert Scales & `4`-Card Blackwell Matrix
- **`v0.10.0`**: [English](./docs/releases/v0.10.0_report.md) | [日本語](./docs/releases/v0.10.0_report.ja.md) — Adaptive Spilled `spec_k` Governor & Unified `DFlash 2` Default Drafter
- **`v0.11.0` (`Inkling-2-Mini` Final Edition)**: [English](./docs/releases/v0.11.0_report.md) | [日本語](./docs/releases/v0.11.0_report.ja.md) — Two-Tier `16g` Speed (`10,222 tok/s` Prefill / `235.9 tok/s` Spec, `0` Spill) & `32g` Precision (`15,057 tok/s` Prefill / `313.9 tok/s` Spec / `mean_kld = 0.002989`) Packs
- **`v1.0.0` (General Availability — `Qwen3.8-Flash-Next` & `Inkling-2-Mini`)**: [English](./docs/releases/v1.0.0_report.md) | [日本語](./docs/releases/v1.0.0_report.ja.md) — Full `106 GB` `Qwen3.8-Flash-Next` (`48/48` `Z24` VRAM, `7.9s` Load, `504.4 tok/s` Batched Prefill, `179.6–200.8 tok/s` Full-VRAM `MTP` `--spec 1`, `68.7 tok/s` `PRO 4500` `CalibratedMixed`, `212` Lean 4 Theorems)
- **`v1.1.0` (Autonomous Batch Optimization — `Qwen3.8` Quality/MTP/Engram & `Inkling` Pack Polish)**: [English](./docs/releases/v1.1.0_report.md) | [日本語](./docs/releases/v1.1.0_report.ja.md) — 20-PR Integration: Folded RMSNorm Fix (`KL -55.6%`, `93.9%` Code MTP Acceptance `191.1–201.9 tok/s`), Native Dense `Q8/Q4` (`KL 0.02293`), `Resident Engram` (`2.06s`), `16K` Elastic `Mixed` KV, Stage-Major `Inkling` Prefill (`+10.3–11.5%`) & `223` Lean 4 Theorems
- **`v1.2.0` (Wide Tensor Core Prefill, WY GDN, `INT8` QSA & Hybrid `--spec auto`)**: [English](./docs/releases/v1.2.0_report.md) | [日本語](./docs/releases/v1.2.0_report.ja.md) — 12-PR Integration: `16.8×` `Qwen3.8` Prefill (`8,489 tok/s` `@4K`, `8,050 tok/s` `@16K`), `175.0 tok/s` Solo Decode (`r32` GDN + `INT8` QSA Radix Top-512), `--spec auto` (`SuffixDrafter` + `DraftPolicy` + Pinned MTP Hot-Expert Cache + `3,400+ tok/s` Spec Prefill), GPU `Q38TILE4` Engram & `261` Lean 4 Theorems
- **`v1.9.3` (`Qwen3.8` FLIST `3.0 bpw` & `Z24` Blackwell Optimization Loop — Unrolled `2.5/3.5 bpw`, `B=2..9` `dp4a` Verify, `q38_q4_gemm_b9_hw`, Batched MTP `Q8` Warm-Up & Wide-Prefill Fix)**: [English](./docs/releases/v1.9.3_report.md) | [日本語](./docs/releases/v1.9.3_report.ja.md) — `406` Lean 4 Theorems (`+2`, `0` external crates): Fixed `FLIST` wide-prefill `mixed_f32_cap` overflow (`b > 256`, restoring 100% clean `0-ULP` spec-invariant `16K`–`128K` prefill), added `STACK: 0` branchless `__funnelshift_r` unrolled `2.5/3.5 bpw` decoders (`kernels/inkling2_flist_sm120.cu`), dispatched `flist_q38_moe_gemv_i8_dp4a` for `B = 2..9` verify (**`B = 2` `16.6 → 9.1 ms`**, **`--spec 1` `111.9 → 168.9 tok/s` (`+50.9%`)**, **`--spec auto` `119.2 → 164.6 tok/s` (`+38.1%`)** at `16K/2K` on `RTX PRO 5000`, surpassing `Z24` Solo `167.4 tok/s`), added high-occupancy half-warp `q38_q4_gemm_b9_hw` (`22,032 B` SMEM, `3 CTAs/SM`, single-pass `B <= 9`), enabled batched `Q8` embedding warm-up in `MTP` prefill (`Z24` `--spec` `16K` prefill `3,443 → 3,911 tok/s`), excluded cold CUDA Graph captures from `DraftPolicy`, and upgraded `quantize-flist` to per-layer normalized U-shape `[2.5, 3.5] bpw` allocation.
- **`v1.9.2` (`Qwen3.8-Flash-Next` Data-Free FLIST `3.0 bpw`, `Spec = 8` Blackwell `INT8` TC Verify & `RTX PRO 5000` Head-to-Head vs `Basalt`/`Strata`)**: [English](./docs/releases/v1.9.2_report.md) | [日本語](./docs/releases/v1.9.2_report.ja.md) — `404` Lean 4 Theorems (`+4`, `0` external crates): Data-Free `FLIST 3.0000 bpw` quantizer (`leansonic quantize-flist --base`) compressing `120.8B` `Qwen3.8` MoE to **`42.80 GiB` VRAM / `76 GiB` self-contained pack** (`-4.04 GiB` smaller MoE than `Basalt IQ3_S`, **`7.2 s`** cold load = `3.3×` faster than `Basalt`, `95/128` Engram + `100%` MTP VRAM-resident) with **Top-1 `81.25%`** (ties `imatrix` `Basalt IQ3_S`) and **Median KLD `0.09701`** (beats `Basalt IQ3_S` `0.09761`, Mean KLD `0.12494`), plus 6 new `STACK: 0` Blackwell `sm_120a` `Qwen3.8` FLIST kernels (`0-ULP` verified under `compute-sanitizer --padding 65536` with `0 errors`), `Spec = 8` (`B = 9`), and full `RTX PRO 5000` `16K/2K` head-to-head table (`LeanSonic FLIST` `5,258` / `152.5 tok/s`; `LeanSonic Z24` `7,997` / `93.75%` Top-1; `Basalt IQ3_S` `7,354` / `255.9 tok/s`; `Strata IQ3_S` `5,680` / `139.5 tok/s`).
- **`v1.9.1` (Cross-Arch PTX Guard Hardening `#366`, Harmonic Multi-Slot Spec & Pure-Rust `--cpu-governor` `#367`)**: [English](./docs/releases/v1.9.1_report.md) | [日本語](./docs/releases/v1.9.1_report.ja.md) — `PR #374` & `PR #375` (`400` Lean 4 Theorems, `+4`, `0` external crates): guarded all `sm_89+`/`sm_90+`/`sm_120a` inline PTX (`cvt.e4m3x2`, `mma.mxf8f6f4`, `bf16x2`) with **20/20** `sm_86/sm_89/sm_120/sm_120a` cubin compiles, **5/5** `sm_120a` `STACK: 0` SASS audits, and static `ptx_arch_guards` regression test (`#366`); upgraded `serve_batch::choose_batch_k` to **Harmonic Mean** per-slot throughput maximization (preventing slow-stream starvation while preserving `C = 1` solo identity) and added opt-in pure-Rust `std` **`--cpu-governor`** (`/proc/stat` minus `/proc/self/stat` & `kswapd`/`kcompactd`/`khugepaged`, `600 ms` 3-sample median hysteresis, lock-free `AtomicUsize` `active_workers` preserving `5-Way 0-ULP` determinism) (`#367`).
- **`v1.9.0` (`Qwen3.8-Flash-Next` Physical-Ceiling Blackwell `sm_120a` Tuning)**: [English](./docs/releases/v1.9.0_report.md) | [日本語](./docs/releases/v1.9.0_report.ja.md) — 7 measured `nsys`/SASS iterations (`PR #372`): MTP Speculative Decode (`--spec 1`) **`178.8 → 193.3 tok/s`** (**`+8.1%`**, `verify 8.6 → 7.9 ms`) via dynamic-SMEM branchless `q38_moe_verify_grouped_z24_down81` (**`36.22 → 21.92 µs` `1.65×`**, `5,760 B` SMEM at `B = 2`) & interleaved `q38_q4_gemv_2560_b2` (**`1.16 TB/s`**, `86%` GDDR7); Solo Decode **`173.3 → 176.7 tok/s`** (**`+2.0%`**) via `320`-CTA `4`-warp `q38_moe_down_combine11_z24` (`16.03 → 14.13 µs` **`-11.9%`** across all `110` SMs), `2`-row `q38_hc_down_inj_10k_fast` (`-7.0%`), fused `(gate, up)` `q38_moe_up_swiglu11_z24`, and `q38_q4_gemv_2560_r2` confirmed at **`1.30 TB/s` (`97%` GDDR7)**; `@2048` Prefill confirmed at **`7,901 tok/s`** (TC + `95%` GDDR7 ceiling); plus NVRTC MTP JIT fix, `STACK: 0`, `0` memcheck/racecheck hazards, `spec7_0ulp: true` ([Infographic](./docs/releases/assets/v1.9.0_infographic.jpg)).
- **`v1.8.0` (`Inkling-2-Mini` FLIST `3.0 bpw` Physical-Ceiling Blackwell `sm_120a` Tuning)**: [English](./docs/releases/v1.8.0_report.md) | [日本語](./docs/releases/v1.8.0_report.ja.md) — 6 measured `nsys`/SASS iterations (`PR #370`): Blackwell `INT8` Tensor Core `M64×N128×K128` Prefill (**`4,457.6 tok/s`** `@2048` on `RTX PRO 5000`, **`14.6×`** end-to-end / `18.0×` kernel, `100%` RF at `128 regs × 256 thr × 2 CTAs/SM`, `1.16 Tweights/s` Weyl decode; **`3,578.2 tok/s`** on `RTX PRO 4500`), `288`-thread `100%`-active Solo Decode (**`189.4 tok/s`** `+63.7%` on `PRO 5000`, **`160.1 tok/s`** `+75.2%` on `PRO 4500` = `90.3%` of Official NVFP4 with `-5.5 GiB` VRAM), and dedicated `flist_moe_verify_tc_i8` `DSpark(K=7)` (**`224.3 tok/s`** `2.13×` on `PRO 5000`; **`202.0 tok/s`** `2.48×` on `PRO 4500`, beating Official NVFP4 `Suffix(K=7)` by `+8.1%`), all `STACK: 0`, `0-ULP`, `396` Lean 4 Theorems ([Infographic](./docs/releases/assets/v1.8.0_infographic.jpg)).
- **`v1.7.1` (FLIST `Inkling-2-Mini` Conversion Guide, 72K–128K Zero-Collapse Proof `#363` & 4-Card Blackwell Benchmark)**: [English](./docs/releases/v1.7.1_report.md) | [日本語](./docs/releases/v1.7.1_report.ja.md) — Step-by-step Official/Orcarouter BF16 → `13 GB` FLIST `3.0 bpw` guide, `flist_moe_grouped_i8_dp4a` (`+73%` Prefill), `leansonic canary --robust70k` (`8-gram` loop guard + **`spec7_0ulp: true` AT `72K`**), **16 GB `RTX 5070 Ti` @ `72K` Zero-Spill (`11.58 GiB`, `2/2 PASS`)**, **`128K` `FP16` KV (`15.41 GiB`, `2/2 PASS`)**, and dual English infographics ([Zero-Collapse](./docs/releases/assets/v1.7.1_robustness_infographic.jpg) & [4-Card Benchmark](./docs/releases/assets/v1.7.1_4gpu_flist_bench.jpg)).
- **`v1.7.0` (FLIST Quantization `#342`: 24/24 Zero-Spill `Inkling-2-Mini` in 16 GB Blackwell VRAM)**: [English](./docs/releases/v1.7.0_report.md) | [日本語](./docs/releases/v1.7.0_report.ja.md) — Dedicated single-issue release (`396` Lean 4 Theorems, `+8`, closes `#342`): Clean-room `FWHT-128` × LDLQ × Weyl golden-angle (`0x61C88647u`) 16-bit Open-Start `INT8`-codebook trellis × Shifter (`span <= 3`, proved `s32` overflow-free) + `0.5 bpw` Data-Free MoE Heat Ranking (`leansonic quantize-flist`, `53.49 GB` BF16 → `13 GB` / `8.65 GiB` MoE, `15.674 dB` SNR, `mean_kld = 0.1201`) + 5 Blackwell `sm_120a` `dp4a` kernels (`STACK: 0`, `<= 4,480 B` SMEM, `6 CTAs/SM`). Verified **24/24 Zero-Spill** on **RTX 5070 Ti 16GB** (`10.58 GiB` / `91.8 tok/s`) and **RTX 5060 Ti 16GB Gen4×4 eGPU** (`10.49 GiB` / `47.8 tok/s`), cutting VRAM by **`-31.4% to -32.6%`** vs Official NVFP4 with `spec7_0ulp: true` across all 4 Blackwell GPUs.
- **`v1.6.0` (7-Issue Sweep: Zero-Buffer Shortlist Rejection, DFlash 2 GQA `4×8` & Production Multi-Slot Serving)**: [English](./docs/releases/v1.6.0_report.md) | [日本語](./docs/releases/v1.6.0_report.ja.md) — 5-PR Integration (`388` Lean 4 Theorems, `+18`, closes `#354`, `#352`, `#348`, `#326`, `#347`, `#317`, `#322`): Zero-Buffer Single-Pass Shortlist Leviathan Rejection + 64-bit `__clzll` Gumbel-Max ($e^{-44}$) + `C = 16..64` `BatchDFlash2` (`#317`), DFlash 2 GQA `4×8` Fused Window Attention (32× fewer KV ring reads) + Single-Barrier Top-16 (`17→1`) + `<= 16 KiB` SMEM 4-Row ILP `0-ULP` Router Sweep (`#322`), Chunked Prefill Decode Yielding (`#326`), MoE Coupon-Collector Adaptive Spec Allocation (`#347`), OpenAI SSE `stream_options` + Cancel-Safe Prefix + Agentic Guards (`#352`, `#348`), and Inter-Layer L3 `pool-warm` Prefetch (`#354`).
- **`v1.5.0` (5-Way `0-ULP` Hybrid Spilled MoE Decode, GeForce Full-Rate `mxf8f6f4` `0x7F` Prefill, 4-Row CPU `AVX-VNNI` & Serving Hardening)**: [English](./docs/releases/v1.5.0_report.md) | [日本語](./docs/releases/v1.5.0_report.ja.md) — 5-PR Integration (`370` Lean 4 Theorems, `+12`): 5-Way `0-ULP` (`AVX-512 VNNI == AVX-VNNI == AVX2+FMA == Scalar == Blackwell dp4a`) Hybrid Spilled Decode (`RTX PRO 4500`: `47.7 → 68.8 tok/s` **`1.44×`**; `RTX 5070 Ti`: `17.8 → 34.6 tok/s` **`1.94×`**; `RTX 5060 Ti eGPU`: `7.1 → 24.5 tok/s` **`3.45×`**), GeForce Full-Rate `mxf8f6f4` Unit-Scale `0x7F` Dense Prefill (`RTX 5070 Ti @2K`: **`1,467.9 tok/s` `+18.7%`**; `RTX 5060 Ti eGPU @2K`: **`621.4 tok/s` `+19.8%`**; 128K Canary `2/2 PASS`), 4-Row CPU Blocking + VEX `AVX-VNNI`, and `InklingChannelDecoder` hardening (`#333`).
- **`v1.4.0` (4-Way `0-ULP` Hybrid Spilled MoE Prefill, Probabilistic Leviathan MTP & Hadamard `NVFP4` KV / Sticky Slots)**: [English](./docs/releases/v1.4.0_report.md) | [日本語](./docs/releases/v1.4.0_report.ja.md) — 3-PR Integration (`358` Lean 4 Theorems, `+33`): 4-Way `0-ULP` (`AVX-512 VNNI == AVX2 == Scalar == Blackwell sm_120a`) Hybrid Spilled Prefill (`RTX PRO 4500 @2K`: `847.5 → 2,602.9 tok/s`, **`3.07×`**, `+22.7%` vs Strata; `RTX 5070 Ti @2K`: **`1,236.2 tok/s`** `~27×`; `RTX 5060 Ti @2K`: **`518.5 tok/s`** `~26×`), Temperature-Sampling Leviathan MTP + Monotone Parametric `DraftPolicy` (`0.4%` probe), and Hadamard `NVFP4` QSA KV (`576 B/tok`, `-45.5%` VRAM) + Zero-Copy Multi-Turn Sticky Slots
- **`v1.3.0` (Formal Blackwell Physical-Ceiling Breakthroughs: Tiered `0-ULP` CertHead, Unified Prefill Arena, Single-Sweep Long-Ctx GQA & Grouped Z24 MoE)**: [English](./docs/releases/v1.3.0_report.md) | [日本語](./docs/releases/v1.3.0_report.ja.md) — 7-PR Integration (`325` Lean 4 Theorems): `Inkling-2` 16GB Tiered `0-ULP` CertHead (`-215 MiB` VRAM, `+4.2%–4.7%` Solo Decode), Unified `PrefillScratch` Arena (`+29.5%–31.4%` 16GB Prefill), `L2::evict_first` + `Pre-pdl_wait` Verify MoE (`+3.3%–3.5%` Spec Decode), Single-Sweep Long-Ctx GQA (`+2.6% @64K`, `+3.9% @96K`), and `Qwen3.8` Grouped Z24 MoE (`2.57×` Resident `@128`, `+36.1%` Spilled `@2K`)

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
