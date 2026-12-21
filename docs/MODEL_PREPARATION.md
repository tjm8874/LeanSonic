# LeanSonic Model Preparation Guide

[English](./MODEL_PREPARATION.md) | **[日本語ガイド](./MODEL_PREPARATION.ja.md)**

This guide lists every official upstream model URL supported by **LeanSonic** (`v3.8.1`), how to choose the optimal pack for your GPU VRAM, and copy-paste commands from download through smoke testing.

---

## 1. Official Upstream Models & Drafters

| Model / Component | Official Repository URL | Precision / Format | Approx. Disk Size | Purpose |
| :--- | :--- | :--- | :---: | :--- |
| **Mistral-5-Nano (`NemoChonk-Nano-95B-A7B-Preview`)** | https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview | Official MXFP4 MoE (`512` experts, algebraic `MXFP4→NVFP4` on load) + `32` GDP + `8` DSA + built-in 3-tok `MTP` + Elastic VMM + Tekken | ~59 GB | **16–72 GB+ GPUs** (`12.86 GiB` 16 GB auto-recipe `119/512` + Elastic VMM + AVX2/AVX-512 cold MoE / `28.5 GiB` 32 GB / `48.5 GiB` 72 GB, `INT8` 64K KV `< 330 MiB`) |
| **Qwen4-35B-A3B-FP8 (Official FP8)** | https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8 | Native OCP FP8 E4M3fn (`128×128` block scales) + BF16 dense + FP8 Engram | ~57 GB | **Recommended for 48–96 GB GPUs** (`34.9 GiB` VRAM, `1M` FP16 KV on 72 GB, `10K+ tok/s` prefill, zero self-quantization) |
| **Qwen4-35B-A3B-NVFP4 (ModelOpt)** | https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4 | Native ModelOpt NVFP4 (`4`-bit E2M1 + `16`-group E4M3fn + `weight_scale_2`) + BF16 dense | ~42 GB | **Recommended for 24–32 GB GPUs** (`21.8 GiB` VRAM, `40/40` resident, zero self-quantization) |
| **Qwen4-35B-A3B (Official BF16)** | https://huggingface.co/Qwen/Qwen4-35B-A3B | Full BF16 (33 shards, incl. 38.15 GiB Engram) | ~106 GB | Direct BF16 reference (`~64.6 GiB` VRAM) and source for `leansonic quantize-flist` (`5.0 bpw` for 32 GB, `3.0 bpw` for 16 GB Zero-Spill) |
| **Qwen4-35B-A3B-Dflash2 Drafter** | https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2 | 5-layer Block-Diffusion BF16 (`model.safetensors`, `395M` params) | ~0.8 GB | Parallel 8-token block-diffusion drafter (`--drafter <dir> --spec auto`) with `0-ULP` `CurveK` dynamic control |
| **Muse-Glimmer-1.5-30B-NVFP4 (Official)** | https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4 | Native ModelOpt NVFP4 52L (`3:1` SWA `W=2048` + Global NoPE, GQA 16:1, `CenteredRMSNorm`) | ~17 GB | **Recommended for 16–72 GB+ GPUs** (`14.67 GiB` unified weights / `16 GB` via [16 GB GPU Recipe](./MUSE_GLIMMER_16GB_RECIPE.md) / `21.2–21.7 GiB` @ `128K`, `C=1..16`, `BasinKV` `2.1M` ctx on 32 GB) |
| **Muse-Glimmer-1.5-30B-NVFP4-assistant** | https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant | 5-layer NVFP4 `DFlash-2` (`model.safetensors`, `block=16`, targets `[1,13,25,37,49]`) | ~2 GB | Auto-discovered from sibling `<weights_dir>-assistant` (or `LEANSONIC_DFLASH2_DIR`); batched `C=1..16` with adaptive `verify_k` (`16/8/4`) |
| **Inkling-2-Mini (Official)** | https://huggingface.co/thinkingmachines/Inkling-2-Mini | NVFP4 + MXFP8 + BF16 (multimodal) | ~20 GB | Direct inference, text-only repacking (`tools/pack_inkling_text.py`), includes `tiktoken/` and `mtp.safetensors` (DSpark) |
| **Inkling-2-Mini (Unquantized BF16)** | https://huggingface.co/orcarouter/Inkling-2-Mini-abliterated | Full BF16 | ~53.5 GB | Unquantized BF16 input source for `leansonic quantize-flist` (produces 13–15 GB FLIST `3.0–3.5 bpw` zero-spill packs) |
| **Inkling-2-Mini DFlash 2 Drafter** | https://huggingface.co/incoai/Inkling-2-Mini-DFlash2 | 5-layer Block-Diffusion BF16 (`model.safetensors`) | ~1.0 GB | High-acceptance speculative drafter (`K = 7`) for Inkling-2-Mini via `LEANSONIC_DFLASH2_DIR` |
| **Qwen3.8-Flash-Next (Official)** | https://huggingface.co/Qwen/Qwen3.8-Flash-Next | Full BF16 (131 shards, incl. 51B Engram + MTP) | ~360 GB | Official upstream weights & BF16 source for `leansonic quantize-flist --base` (`76–83 GiB` FLIST `3.0–3.5 bpw` pack) |

> **Note:** Official `Inkling-2-Mini` bundles `mtp.safetensors` (~636 MB) for **DSpark**; `Qwen3.8-Flash-Next` bundles its 1-layer **MTP** drafter inside the main checkpoint; `Qwen4-35B-A3B` ships its tokenizer at `tokenizer-compat/tokenizer.json`, which LeanSonic auto-detects; `Muse-Glimmer-1.5-30B-NVFP4` ships `tokenizer.json` (Llama-3 pretokenizer auto-detected) and auto-discovers its `DFlash-2` drafter from the sibling `<weights_dir>-assistant` directory or `LEANSONIC_DFLASH2_DIR`.

---

## 2. Recommended Pack by GPU VRAM

| GPU VRAM Tier | Example Blackwell GPUs | Recommended Model & Pack | Resident VRAM / Host RAM |
| :--- | :--- | :--- | :--- |
| **16 GB** | RTX 5070 Ti, RTX 5060 Ti 16 GB, RTX 5080 | **Mistral-5-Nano (`NemoChonk-Nano-95B-A7B`)** (auto `119/512` `23.2%` VRAM + Elastic VMM live OS resize + `AVX2`/`AVX-512` cold MoE + `NVFP4` dense, `8K` `5,426 tok/s`, `code 66.4–77.3`, `JSON 70.0–72.4 tok/s`, `0 OOM`, [`#1303`](./benchmarks/nc_1303_16gb_elastic_vram_20261220.md))<br>**Muse-Glimmer-1.5-30B-NVFP4 + 5L `DFlash-2` + `BasinKV`** ([**16 GB GPU Recipe**](./MUSE_GLIMMER_16GB_RECIPE.md): auto `41/52` VRAM + `11` async double-buffered offload, `35.9–43.2 tok/s` code, `64.0–77.8 tok/s` JSON, `16K` `3,165 tok/s` / `64K` `2,273 tok/s` prefill, `0-ULP`)<br>**Qwen4-35B-A3B-NVFP4 (Recommended, 3.75× faster than FLIST 3.0 bpw)** (`27/40` VRAM + `13/40` Bevy Spill + `--kv nvfp4 --engram-ssd`, `60.3 tok/s` `16K`, `219.5 tok/s` `C=8`)<br>**Inkling-2-Mini FLIST `3.0 / 3.5 bpw`** (`24/24` Zero-Spill) | `12.86 GiB` VRAM (+ `~64 GB` Host RAM for pinned cold experts)<br>`14.56–14.97 GiB` peak VRAM (`BasinKV` Host RAM `93–433 MiB`)<br>`14.6 GiB` VRAM (+ `0.25 GiB` SSD cache; `512K×4=2M` on 32 GB RAM)<br>`11.3–14.0 GiB` VRAM |
| **24 – 32 GB** | RTX 5090, RTX PRO 4500 32 GB | **Mistral-5-Nano (`NemoChonk-Nano-95B-A7B`)** (`300/512` Clock-LFU offload + 12t AVX-512 cold MoE + native 3-tok `MTP`, `16K` `9,097 tok/s`, `64K` `8,517 tok/s`, JSON `299.6 tok/s`, `Conv 191.5`, `Prose 196.3`)<br>**Muse-Glimmer-1.5-30B-NVFP4 + 5L `DFlash-2`** (`239.6 tok/s` `C=1` / `58.0 ms` TTFT, `7,197 tok/s` `16K` prefill, `1,132.7 tok/s` `C=16`, `2.1M` ctx via `LEANSONIC_MG_BASIN_KV=1`)<br>**Qwen4-35B-A3B-NVFP4** (`40/40` VRAM, `1M` NVFP4 KV) / **FLIST `5.0 bpw`**<br>**Inkling-2-Mini Official / FLIST-v2 `4.0 / 6.0 bpw`** | `28.5 GiB` VRAM (+ `~64 GB` Host RAM for pinned cold experts)<br>`14.67 GiB` weights / `21.29 GiB` @ `128K` / `26.17 GiB` @ `C=16 16K`<br>`20.1–23.95 GiB` VRAM (+ Host RAM for Engram)<br>`14.7–21.2 GiB` VRAM |
| **48 – 72 GB+** | RTX PRO 5000 72 GB, RTX PRO 6000 96 GB | **Mistral-5-Nano (`NemoChonk-Nano-95B-A7B`)** (`512/512` On-VRAM + native 3-tok `MTP`, `16K` `12,842 tok/s`, `64K` `11,888 tok/s`, JSON `378.2 tok/s`)<br>**Muse-Glimmer-1.5-30B-NVFP4 + 5L `DFlash-2`** (`329.1 tok/s` `C=1` / `42.5 ms` TTFT, `9,743 tok/s` `16K` prefill, `1,488.9 tok/s` `C=16`, `14.57 s` Avg TTFT `C=16 16K`)<br>**Qwen4-35B-A3B-NVFP4 / FP8** (`40/40` Full VRAM, `1M` KV)<br>**Qwen3.8-Flash-Next FLIST `3.5 bpw`** (`83 GiB` disk) or **Z24 Q4** | `48.5 GiB` VRAM (`512/512` full resident)<br>`14.67 GiB` weights / `21.66 GiB` @ `128K`<br>`20.1–34.86 GiB` VRAM (`54.70 GiB` @ `1M` FP16 KV)<br>`43–64 GiB` VRAM (+ Host RAM for Engram) |

---

## 3. Prerequisites

- **GPU & Drivers**: NVIDIA Blackwell GPU (`sm_120a` / `sm_121a`: e.g., RTX 5070 Ti 16 GB, RTX 5090, RTX PRO 4500 32 GB, RTX PRO 5000 72 GB), Linux `x86_64`, NVIDIA Driver (`595+`), and CUDA 13 NVRTC (`libnvrtc.so.13`, overridable via `LEANSONIC_NVRTC_PATH`).
- **Prebuilt Binary or Rust `>= 1.89`** (zero external crates):
  ```bash
  git clone https://github.com/tjm8874/LeanSonic.git
  cd LeanSonic
  cargo build --release -p leansonic-cli
  ```
- **Hugging Face CLI (`hf`)** (`pip install -U huggingface_hub`) and **Python 3.9+** (for optional `tools/pack_inkling_text.py`).
- Authenticate if required by a gated repo: `hf auth login`.

---

## 4. Step-by-Step Preparation

### A. Inkling-2-Mini

#### Option A1 — Official Checkpoint (Fastest Setup, 24 GB+ VRAM)
```bash
hf download thinkingmachines/Inkling-2-Mini --local-dir ./weights/Inkling-2-Mini
```
Run directly with `--weights ./weights/Inkling-2-Mini`.

#### Option A2 — Text-Only Compact Pack (`~16.0 GB`, Lossless Language Weights)
Omits the vision tower and losslessly prepacks the output head, attention, scales, and embeddings:
```bash
src=./weights/Inkling-2-Mini
dst=./weights/Inkling-2-Mini-text
shard=model-00001-of-00001.safetensors

mkdir -p "$dst"
python3 tools/pack_inkling_text.py \
  --prepack-head --prepack-attention --prepack-embedding --prepack-mxfp8 \
  --entropy-scales --compact-q8-scales --compact-q8-codes \
  "$src/$shard" "$dst/$shard"
cp -R "$src/tiktoken" "$dst/"
cp "$src/config.json" "$dst/"
# Optional: copy DSpark drafter
cp "$src/mtp.safetensors" "$dst/"
```

#### Option A3 — Data-Free FLIST `3.0 bpw` (`~13.0 GB`, 16 GB Zero-Spill)
Requires an **unquantized BF16** source checkpoint (not the pre-quantized 19 GB NVFP4 shard):
```bash
# 1. Download unquantized BF16 source (~53.5 GB)
hf download orcarouter/Inkling-2-Mini-abliterated --local-dir ./weights/Inkling-2-Mini-BF16

# 2. Quantize to FLIST 3.0 bpw (~13.0 GB, deterministic SHA-256)
./target/release/leansonic quantize-flist \
  --input ./weights/Inkling-2-Mini-BF16 \
  --output ./weights/Inkling-2-Mini-flist-3.0bpw \
  --bpw 3.0 --beam 8

# 3. Ensure tokenizer & optional DSpark drafter are present
cp -R ./weights/Inkling-2-Mini-BF16/tiktoken ./weights/Inkling-2-Mini-flist-3.0bpw/
# cp ./weights/Inkling-2-Mini/mtp.safetensors ./weights/Inkling-2-Mini-flist-3.0bpw/
```

---

### B. Qwen3.8-Flash-Next

#### Option B1 — Official Checkpoint Download
```bash
hf download Qwen/Qwen3.8-Flash-Next --local-dir ./weights/Qwen3.8-Flash-Next-BF16
```

#### Option B2 — Data-Free FLIST `3.0 bpw` (`76 GiB` Disk, `42.8 GiB` MoE VRAM, `7.3s` Load)
Combines a packed `Qwen3.8` base directory (dense Q4/Q8 projections, 51B Engram, MTP, tokenizer) with freshly quantized `3.0000 bpw` FLIST MoE experts from the official BF16 shards:
```bash
./target/release/leansonic quantize-flist \
  --input ./weights/Qwen3.8-Flash-Next-BF16 \
  --base ./weights/Qwen3.8-Flash-Next-q4-base \
  --output ./weights/qwen38-flist-3.0bpw \
  --bpw 3.0 --beam 6
```
On a 72 GB GPU (e.g., RTX PRO 5000), LeanSonic automatically places `48/48` MoE layers, `100%` of the MTP drafter, and `95/128` of the 51B Engram table in VRAM, keeping the remaining Engram shards in pinned host RAM.

---

### B2. Qwen4-35B-A3B (Official NVFP4 / Official FP8 / FLIST)

#### Option B2-0 — Official ModelOpt NVFP4 (Recommended for 16–32 GB+ GPUs, Fastest Default)
`RadixArk/Qwen4-35B-A3B-NVFP4` (~42 GB disk) runs 40/40 resident on 24–32 GB+ GPUs (`20.1 GiB` VRAM, `1M` ctx in `28.6 GiB` with `--kv nvfp4`) and runs at `60.3 tok/s` (`219.5 tok/s` `C=8`) on 16 GB RTX 5070 Ti with `--kv nvfp4 --engram-ssd`:
```bash
# 1. Download Official NVFP4 (~42 GB) & optional DFlash2 drafter (~0.8 GB)
hf download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir ./weights/Qwen4-35B-A3B-NVFP4
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ./weights/Qwen4-35B-A3B-Dflash2

# 2. Run on 24–72 GB GPUs (add `--engram-ssd` on 16 GB GPU / 32–64 GB Host RAM)
./target/release/leansonic --weights ./weights/Qwen4-35B-A3B-NVFP4 \
  --drafter ./weights/Qwen4-35B-A3B-Dflash2 --kv nvfp4 --spec auto \
  -p "Implement an iterative quicksort in Rust." --max-tokens 256
```

#### Option B2-1 — Official FP8 (Recommended for 48–96 GB GPUs, Zero Self-Quantization)
`Qwen/Qwen4-35B-A3B-FP8` uses native OCP FP8 E4M3fn (`128×128` block `weight_scale_inv`) for MoE experts, FP8 E4M3 with a global scalar scale for the PLE Engram table (`~19.1 GiB` Host RAM), and lossless BF16 for all dense/attention/Hyper-Connection layers:
```bash
# 1. Download Official FP8 (~57 GB)
hf download Qwen/Qwen4-35B-A3B-FP8 --local-dir ./weights/Qwen4-35B-A3B-FP8

# 2. Run directly (40/40 VRAM, 34.86 GiB @ 4K, 150.7 tok/s decode / 2,136 tok/s prefill on RTX PRO 5000 72GB)
./target/release/leansonic --weights ./weights/Qwen4-35B-A3B-FP8 \
  --prompt "Write a short Python function to compute Fibonacci numbers." --max-tokens 128

# 3. 1M FP16 KV on 72 GB GPU (54.70 / 71.12 GiB VRAM, 40/40 resident)
LEANSONIC_CTX=1048576 ./target/release/leansonic --weights ./weights/Qwen4-35B-A3B-FP8 \
  --prompt "The capital of France is" --max-tokens 16
```

#### Option B2-2 — FLIST-v2 `5.0 bpw` (32 GB Target) & `3.0 bpw` (16 GB Zero-Spill)
Requires the official BF16 checkpoint (`~106 GB`) as `--input` and `--base` (untouched Engram shards are hardlinked automatically):
```bash
# 1. Download Official BF16 (~106 GB)
hf download Qwen/Qwen4-35B-A3B --local-dir ./weights/Qwen4-35B-A3B-BF16

# 2a. 32 GB Target: FLIST-v2 5.0 bpw (19.10 GiB MoE, 23.95 GiB VRAM @ 4K, 256K FP16 / 512K INT8 KV)
./target/release/leansonic quantize-flist \
  --input  ./weights/Qwen4-35B-A3B-BF16 \
  --base   ./weights/Qwen4-35B-A3B-BF16 \
  --output ./weights/qwen4-35b-a3b-flist-5bpw \
  --bpw 5.0 --scale-mode u8 --device cuda --beam 16 --cd-iters 2 --max-layers 40

# 2b. 16 GB Zero-Spill Target: FLIST-v2 3.0 bpw (11.60 GiB MoE, auto Q8 Dense on <=20 GiB GPUs:
#     14.64 GiB base / 15.27 GiB @ 64K INT8 KV, 40/40 Full VRAM Zero-Spill)
./target/release/leansonic quantize-flist \
  --input  ./weights/Qwen4-35B-A3B-BF16 \
  --base   ./weights/Qwen4-35B-A3B-BF16 \
  --output ./weights/qwen4-35b-a3b-flist-3bpw \
  --bpw 3.0 --scale-mode u8 --device cuda --beam 16 --cd-iters 2 --max-layers 40
```

---

### B3. Muse-Glimmer-1.5-30B-NVFP4 (+ 5L `DFlash-2` Assistant)

`meta-models/Muse-Glimmer-1.5-30B-NVFP4` is a 52-layer dense Blackwell-native NVFP4 model (`16.14 GiB` weights, `3:1` hybrid 39 SWA `W=2048` + 13 Global NoPE, GQA 16:1). LeanSonic auto-detects `Muse-Glimmer-1.5` from `config.json` (no dedicated `init-config --preset` is required; current `init-config` presets are `16gb-qwen4`, `16gb-inkling`, `32gb-inkling`, `72gb-qwen38`) and auto-discovers the 5-layer `DFlash-2` drafter from the sibling `<weights_dir>-assistant` directory (or `LEANSONIC_DFLASH2_DIR`).

```bash
# 1. Download model (~17 GB) and sibling 5L DFlash-2 assistant (~2 GB)
#    Keep the `<name>-assistant` sibling naming for automatic DFlash-2 discovery:
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4 \
  --local-dir ./weights/Muse-Glimmer-1.5-30B-NVFP4
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --local-dir ./weights/Muse-Glimmer-1.5-30B-NVFP4-assistant

# 2. Single-prompt inference (DFlash-2 auto-enabled; pass `--spec 0` to disable)
./target/release/leansonic --weights ./weights/Muse-Glimmer-1.5-30B-NVFP4 \
  -p "Implement an iterative quicksort in Rust." --max-tokens 256

# 3. OpenAI-compatible HTTP + SSE server (batched C=1..16 DFlash-2; fits C=16 16K in 26.2 GiB on 32 GB GPUs)
LEANSONIC_SEQS=16 LEANSONIC_CTX=16896 \
  ./target/release/leansonic serve --weights ./weights/Muse-Glimmer-1.5-30B-NVFP4 \
  --host 127.0.0.1 --port 8080

# 4. Query the running server (model ID: `muse-glimmer-1.5-30b-nvfp4`)
curl -N http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"muse-glimmer-1.5-30b-nvfp4","messages":[{"role":"user","content":"Hello Blackwell"}],"max_tokens":64,"stream":true}'

# 5. Throughput benchmark (C=1 DFlash-2 with `--spec auto`, or multi-slot `LEANSONIC_MG_CONCURRENCY=16`)
LEANSONIC_CTX=131584 ./target/release/leansonic bench \
  --weights ./weights/Muse-Glimmer-1.5-30B-NVFP4 --tokens synth:16384 --spec auto --gen 128 --repeat 2

# 6. Optional: Opt-in BasinKV for O(1) Global KV (`C=16 128K` = 2.1M aggregate ctx on 32 GB GPUs)
LEANSONIC_MG_BASIN_KV=1 LEANSONIC_SEQS=16 LEANSONIC_CTX=131584 \
  ./target/release/leansonic serve --weights ./weights/Muse-Glimmer-1.5-30B-NVFP4 --port 8080
```

*(If you store the assistant outside the sibling `<name>-assistant` path, set `LEANSONIC_DFLASH2_DIR=/path/to/assistant` containing `model.safetensors`. For 16 GB consumer GPUs such as `RTX 5070 Ti 16 GB`, see [`docs/MUSE_GLIMMER_16GB_RECIPE.md`](./MUSE_GLIMMER_16GB_RECIPE.md). For `v3.7.0` 3-way rival receipts on `RTX PRO 5000` & `RTX PRO 4500`, see [`docs/releases/v3.7.0_report.md`](./releases/v3.7.0_report.md).)*

---

### B4. Mistral-5-Nano (`NemoChonk-Nano-95B-A7B-Preview`)

`mistralai/NemoChonk-Nano-95B-A7B-Preview` (~59 GB disk) is a 40-block hybrid MoE (`32` GDP rank-3 Householder linear-attention + `8` DSA sparse-attention, `512` routed experts top-10, built-in 3-token native MTP drafter, Tekken tokenizer). LeanSonic loads the official MXFP4 checkpoint directly without offline re-quantization via algebraic `MXFP4→NVFP4` packing (`99.30%` exact), automatically scaling across **72 GB+** (`48.5 GiB`, `512/512` On-VRAM), **32 GB** (`28.5 GiB`, `300/512` Clock-LFU offload + AVX-512 cold-MoE), and **16 GB consumer GPUs** (`12.86 GiB`, `119/512` `23.2%` VRAM + `NVFP4` dense + `INT8` KV + AVX2/AVX-512 cold-MoE + live OS free-VRAM **Elastic VMM** resizing, requires `>= 64 GB` Host RAM):

```bash
# 1. Download official MXFP4 checkpoint (~59 GB)
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --local-dir ./weights/nemochonk-nano-95b-a7b-preview

# 2. Single-prompt inference (auto-detects NemoChonk, native 3-token MTP + DualSlotReplaySSM)
./target/release/leansonic --weights ./weights/nemochonk-nano-95b-a7b-preview \
  -p "Implement an iterative quicksort in Rust." --max-tokens 256

# 3. 64K long-context with INT8 DSA KV (< 330 MiB KV VRAM) & NVFP4 dense projections
LEANSONIC_NC_DENSE_QUANT=nvfp4 LEANSONIC_NC_KV_INT8=1 LEANSONIC_CTX=65536 \
  ./target/release/leansonic serve --weights ./weights/nemochonk-nano-95b-a7b-preview \
  --host 127.0.0.1 --port 8080
```

*(See [`docs/releases/v3.8.0_report.md`](./releases/v3.8.0_report.md) and [`docs/benchmarks/nemochonk_pro4500_basalt490_20261220.md`](./benchmarks/nemochonk_pro4500_basalt490_20261220.md) for `RTX PRO 4500 32 GB` & `RTX PRO 5000 72 GB` receipts.)*

---

### C. Speculative Decoding Setup (`DFlash 2` / `CurveK` / `DSpark` / `MTP`)

1. **Mistral-5-Nano (`NemoChonk-Nano-95B-A7B`) + Built-in 3-Token `MTP` + Pattern Extrapolation (`#1297`)**:
   Bundled inside the official checkpoint — enabled automatically via `DualSlotReplaySSM` (`0-ULP` exact; `#1297` adds zero-weight Repeat/Periodic/Constant-Step wide verify up to `B=32` resident / `B=16` offload).
2. **Muse-Glimmer-1.5-30B-NVFP4 + 5L `DFlash-2` (`block=16`, Batched `C=1..16` with Adaptive `verify_k = 16/8/4`)**:
   Place `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` next to `--weights` as `<weights_dir>-assistant` (or set `LEANSONIC_DFLASH2_DIR`). `-p` and `serve` enable `DFlash-2` automatically unless `--spec 0` is passed; `bench` enables it with `--spec auto`.
2. **Qwen4-35B-A3B + `DFlash 2` + `CurveK` (5-layer Block-Diffusion, `K <= 7`, `0-ULP`)**:
   ```bash
   hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ./weights/Qwen4-35B-A3B-Dflash2
   ./target/release/leansonic --weights ./weights/Qwen4-35B-A3B-FP8 \
     --drafter ./weights/Qwen4-35B-A3B-Dflash2 --spec auto \
     -p "Implement a generic B-tree map in Rust." --max-tokens 256
   ```
3. **Inkling-2-Mini + `DFlash 2` (5-layer Block-Diffusion, `K = 7`)**:
   ```bash
   hf download incoai/Inkling-2-Mini-DFlash2 --local-dir ./weights/Inkling-2-Mini-DFlash2
   LEANSONIC_DFLASH2_DIR=./weights/Inkling-2-Mini-DFlash2 \
     ./target/release/leansonic --weights ./weights/Inkling-2-Mini-flist-3.0bpw --spec 7 -p "Explain Blackwell Tensor Cores."
   ```
4. **Inkling-2-Mini + `DSpark` (`mtp.safetensors`)**:
   Place `mtp.safetensors` inside the `--weights` directory and pass `--spec 7` (or `--spec auto`).
5. **Qwen3.8-Flash-Next + Built-in `MTP` + `SuffixDrafter`**:
   Bundled automatically inside the checkpoint — pass `--spec auto` (adaptive) or `--spec 1`..`--spec 8`.

---

### D. Smoke Test & Quality Verification

```bash
# Quick single-prompt smoke test (Muse-Glimmer-1.5 with auto-discovered DFlash-2)
./target/release/leansonic --weights ./weights/Muse-Glimmer-1.5-30B-NVFP4 \
  -p "What is the capital of Japan?" --max-tokens 64

# Quick single-prompt smoke test (Inkling-2-Mini)
./target/release/leansonic --weights ./weights/Inkling-2-Mini-flist-3.0bpw \
  -p "What is the capital of Japan?" --max-tokens 64

# Built-in canary suite (checks 0-ULP spec parity and long-context stability)
./target/release/leansonic canary --weights ./weights/Inkling-2-Mini-flist-3.0bpw

# Benchmark prefill & decode throughput
./target/release/leansonic bench --weights ./weights/qwen38-flist-3.0bpw \
  --tokens synth:16384 --spec auto --gen 256
```

---

## 5. Troubleshooting

- **`Muse-Glimmer-1.5` runs solo without `DFlash-2`**: Verify the assistant folder is named `<weights_dir>-assistant` (or set `LEANSONIC_DFLASH2_DIR`) and contains `model.safetensors`. Note that `Muse-Glimmer-1.5` uses sibling auto-discovery / `LEANSONIC_DFLASH2_DIR` rather than `--drafter`, and `bench` requires `--spec auto` to enable `DFlash-2`.
- **`Muse-Glimmer-1.5` multi-slot `serve` concurrency or `32 GB` VRAM OOM**: `serve` defaults to `LEANSONIC_SEQS=1` (`LEANSONIC_CTX=16384`). Set `LEANSONIC_SEQS=16` (up to `16`) for continuous batching; on `32 GB` GPUs, `C=16` with `LEANSONIC_CTX=16896` fits in `26.2 GiB`, and for `C=16` at `64K–128K` enable opt-in `LEANSONIC_MG_BASIN_KV=1`.
- **`quantize-flist` fails or produces poor SNR on Inkling-2-Mini**: Make sure `--input` points to an **unquantized BF16** directory (`~53.5 GB`), not the pre-quantized `~19 GB` NVFP4 shard.
- **Missing tokenizer / `tiktoken` error**: Copy the `tiktoken/` folder (Inkling) or `tokenizer.json` / `tokenizer_config.json` (Muse-Glimmer / Qwen3.8) alongside `config.json` in your `--weights` directory.
- **Speculative decoding silently disabled**: Verify `mtp.safetensors` is inside `--weights` (for DSpark) or `LEANSONIC_DFLASH2_DIR` / sibling `*-assistant` points to a directory containing `model.safetensors` (for DFlash 2).
- **Disk space / auth**: Keep at least `2×` output size free during repacking (`~20 GB` for Inkling text pack, `~80 GB` for Qwen3.8 FLIST). Run `hf auth login` if Hugging Face returns HTTP 401/403.
