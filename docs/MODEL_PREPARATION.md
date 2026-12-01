# LeanSonic Model Preparation Guide

[English](./MODEL_PREPARATION.md) | **[日本語ガイド](./MODEL_PREPARATION.ja.md)**

This guide lists every official upstream model URL supported by **LeanSonic** (`v1.9.3+`), how to choose the optimal pack for your GPU VRAM, and copy-paste commands from download through smoke testing.

---

## 1. Official Upstream Models & Drafters

| Model / Component | Official Repository URL | Precision / Format | Approx. Disk Size | Purpose |
| :--- | :--- | :--- | :---: | :--- |
| **Inkling-2-Mini (Official)** | https://huggingface.co/thinkingmachines/Inkling-2-Mini | NVFP4 + MXFP8 + BF16 (multimodal) | ~20 GB | Direct inference, text-only repacking (`tools/pack_inkling_text.py`), includes `tiktoken/` and `mtp.safetensors` (DSpark) |
| **Inkling-2-Mini (Unquantized BF16)** | https://huggingface.co/orcarouter/Inkling-2-Mini-abliterated | Full BF16 | ~53.5 GB | Unquantized BF16 input source for `leansonic quantize-flist` (produces 13 GB FLIST `3.0 bpw` zero-spill pack) |
| **Inkling-2-Mini DFlash 2 Drafter** | https://huggingface.co/incoai/Inkling-2-Mini-DFlash2 | 5-layer Block-Diffusion BF16 (`model.safetensors`) | ~1.0 GB | High-acceptance speculative drafter (`K = 7`) for Inkling-2-Mini via `LEANSONIC_DFLASH2_DIR` |
| **Qwen3.8-Flash-Next (Official)** | https://huggingface.co/Qwen/Qwen3.8-Flash-Next | Full BF16 (131 shards, incl. 51B Engram + MTP) | ~360 GB | Official upstream weights & BF16 source for `leansonic quantize-flist --base` (`76 GiB` FLIST `3.0 bpw` pack) |

> **Note:** Official `Inkling-2-Mini` also bundles `mtp.safetensors` (~636 MB) for the built-in **DSpark** speculative drafter, and `Qwen3.8-Flash-Next` bundles its 1-layer **MTP** drafter inside the main checkpoint.

---

## 2. Recommended Pack by GPU VRAM

| GPU VRAM Tier | Example Blackwell GPUs | Recommended Model & Pack | Resident VRAM / Disk |
| :--- | :--- | :--- | :--- |
| **16 GB** | RTX 5070 Ti, RTX 5060 Ti 16 GB, RTX 5080 | **Inkling-2-Mini FLIST `3.0 bpw`** | `~13.0 GB` (24/24 layers zero-spill in VRAM) |
| **24 – 32 GB** | RTX 5090, RTX PRO 4500 32 GB | **Inkling-2-Mini Official / Compact Text Pack** (or FLIST `3.0 bpw` + DFlash 2) | `16–19 GB` VRAM (full precision + wide prefill) |
| **48 – 72 GB+** | RTX PRO 5000 72 GB, RTX PRO 6000 96 GB | **Qwen3.8-Flash-Next FLIST `3.0 bpw`** (`76 GiB` disk, `42.8 GiB` MoE VRAM, `95/128` Engram + `100%` MTP VRAM) or **Z24 Q4** (`104 GiB` disk, `93.75%` Top-1) | `43–64 GiB` VRAM (+ Host RAM for Engram) |

---

## 3. Prerequisites

- **Rust toolchain** (zero external crates):
  ```bash
  git clone https://github.com/tjm8874/LeanSonic.git
  cd LeanSonic
  cargo build --release --bin leansonic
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

### C. Speculative Decoding Setup (`DFlash 2` / `DSpark` / `Qwen3.8 MTP`)

1. **Inkling-2-Mini + `DFlash 2` (5-layer Block-Diffusion, `K = 7`)**:
   ```bash
   hf download incoai/Inkling-2-Mini-DFlash2 --local-dir ./weights/Inkling-2-Mini-DFlash2
   LEANSONIC_DFLASH2_DIR=./weights/Inkling-2-Mini-DFlash2 \
     ./target/release/leansonic --weights ./weights/Inkling-2-Mini-flist-3.0bpw --spec 7 -p "Explain Blackwell Tensor Cores."
   ```
2. **Inkling-2-Mini + `DSpark` (`mtp.safetensors`)**:
   Place `mtp.safetensors` inside the `--weights` directory and pass `--spec 7` (or `--spec auto`).
3. **Qwen3.8-Flash-Next + Built-in `MTP` + `SuffixDrafter`**:
   Bundled automatically inside the checkpoint — pass `--spec auto` (adaptive) or `--spec 1`..`--spec 8`.

---

### D. Smoke Test & Quality Verification

```bash
# Quick single-prompt smoke test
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

- **`quantize-flist` fails or produces poor SNR on Inkling-2-Mini**: Make sure `--input` points to an **unquantized BF16** directory (`~53.5 GB`), not the pre-quantized `~19 GB` NVFP4 shard.
- **Missing tokenizer / `tiktoken` error**: Copy the `tiktoken/` folder (Inkling) or `tokenizer.json` / `tokenizer_config.json` (Qwen3.8) alongside `config.json` in your `--weights` directory.
- **Speculative decoding silently disabled**: Verify `mtp.safetensors` is inside `--weights` (for DSpark) or `LEANSONIC_DFLASH2_DIR` points to a directory containing `model.safetensors` (for DFlash 2).
- **Disk space / auth**: Keep at least `2×` output size free during repacking (`~20 GB` for Inkling text pack, `~80 GB` for Qwen3.8 FLIST). Run `hf auth login` if Hugging Face returns HTTP 401/403.
