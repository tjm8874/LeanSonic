# FLIST Quantization Guide (`leansonic quantize-flist`)

> [日本語ガイドはこちら (Japanese Guide)](./FLIST_QUANTIZATION.ja.md)

**FLIST (`flist_v1`)** is LeanSonic's data-free, deterministic MoE quantization format built on `FWHT-128` × LDLQ × 16-bit Open-Start Weyl golden-angle (`0x61C88647u`) `INT8`-codebook trellis × group shifter (`span <= 3`, Lean 4 proved `s32` overflow-free) with per-expert `0.5 bpw` mixed-bit allocation.

Both CPU and CUDA GPU (`--device cuda`, bit-exact `SHA-256` identical to CPU) backends are supported with **zero external crates** and **zero calibration dataset required**.

---

## 1. Quick Reference: Recommended Profiles

| Model | Target BPW | Pack Size | MoE VRAM | Recommended GPU | Key Properties |
|---|---:|---:|---:|---|---|
| **Inkling-2-Mini** | `3.0` | `13 GiB` | `8.65 GiB` | 16 GB VRAM (`RTX 5070 Ti` / `5060 Ti`) | `11.27 GiB` solo / `12.58 GiB` w/ DFlash 2, `24/24` Zero-Spill |
| **Inkling-2-Mini (Loop-Aware)** | **`3.5`** | **`15 GiB`** | `10.07 GiB` | **16 GB VRAM (`RTX 5070 Ti`)** | **4× looped `L8..15` at `4.0 bpw`**, 1-pass `>= 3.0 bpw`; Mean KLD `-18.1%`, Max KLD `-65.3%`, Top-1 `87.75%`; **`14.01 GiB` w/ DFlash 2 (`0` spilled)** |
| **Qwen3.8-Flash-Next** | `3.0` | `76 GiB` | `42.80 GiB` | 48–72 GB VRAM + 64 GB RAM | U-shape `[2.5, 3.5] bpw`, Engram 100% HostPinned RAM |
| **Qwen3.8-Flash-Next** | **`3.5`** | **`83 GiB`** | `49.83 GiB` | **72 GB VRAM (`RTX PRO 5000`) + 64 GB RAM** | U-shape `[3.0, 4.0] bpw` (`L0..3`/`L42..47` at `4.0 bpw`), Top-1 **`87.50%`** (ties `IQ3_S`), Weight + MTP in VRAM, Engram 100% HostPinned RAM |

---

## 2. Quantizing `Inkling-2-Mini` (16 GB VRAM Zero-Spill)

Use any unquantized **BF16** checkpoint (e.g., `orcarouter/Inkling-2-Mini-abliterated`, `53.49 GB`). Do **not** pass the pre-quantized 19 GB NVFP4 checkpoint as `--input`.

```bash
# 1. Download unquantized BF16 source
hf download orcarouter/Inkling-2-Mini-abliterated --local-dir ./Inkling-2-Mini-BF16

# 2. Recommended (16 GB VRAM fit, best quality): Loop-Aware FLIST 3.50 bpw
#    - 4× looped middle cycle (L8..15) boosted 1.60× -> 4.0 bpw
#    - Entry/Exit boundaries (L0, L23) boosted 1.25×
#    - 1-pass outer layers (L1..7, L16..22) clamped >= 3.0 bpw (zero 2.5 bpw outliers)
#    - ~9.5 min on CUDA GPU (`--device cuda`), bit-exact SHA-256 with CPU
leansonic quantize-flist \
  --input  ./Inkling-2-Mini-BF16 \
  --output ./inkling2-flist-loop350 \
  --bpw 3.5 --beam 8 --device cuda

# 2b. Ultra-compact alternative (3.0 bpw, 13 GiB pack)
leansonic quantize-flist \
  --input  ./Inkling-2-Mini-BF16 \
  --output ./inkling2-flist-3.0bpw \
  --bpw 3.0 --beam 8 --device cuda

# 3. Run immediately (auto-detects flist_v1) & verify 72K–128K zero-collapse
leansonic --weights ./inkling2-flist-loop350 -p "What is the capital of Japan?" -n 64
leansonic canary --weights ./inkling2-flist-loop350 --robust70k
```

---

## 3. Quantizing `Qwen3.8-Flash-Next` (Weight + MTP in VRAM, Engram in HostPinned RAM)

`Qwen3.8-Flash-Next` requires both the official BF16 source (`--input`) and a Q4/Z24 base directory (`--base`) for dense/attention/MTP/Engram weights:

```bash
# 1. Recommended (83 GiB pack, Top-1 87.50%, Weight+MTP VRAM + Engram HostPinned RAM)
#    - U-shape [3.0, 3.5, 4.0] bpw protecting L0..3 & L42..47 at 4.0 bpw
#    - ~49 min on CUDA GPU (`--device cuda`), bit-exact SHA-256 with CPU
leansonic quantize-flist \
  --input  ./Qwen3.8-Flash-Next-BF16 \
  --base   ./Qwen3.8-Flash-Next-q4-base \
  --output ./qwen38-flist-3.5bpw \
  --bpw 3.5 --beam 8 --device cuda

# 1b. Compact alternative (76 GiB pack, 42.80 GiB MoE VRAM)
leansonic quantize-flist \
  --input  ./Qwen3.8-Flash-Next-BF16 \
  --base   ./Qwen3.8-Flash-Next-q4-base \
  --output ./qwen38-flist-3.0bpw \
  --bpw 3.0 --beam 8 --device cuda

# 2. Run with Engram 100% HostPinned RAM (default since v1.9.4) and speculative MTP
leansonic --weights ./qwen38-flist-3.5bpw --spec auto -p "Explain Blackwell Tensor Cores." -n 256
```

---

## 4. CLI Options & Verification

```text
leansonic quantize-flist \
  --input  <bf16_dir> \
  [--base  <q38_q4_base_dir>] \
  --output <out_dir> \
  [--bpw   2.5|3.0|3.25|3.5] \
  [--beam  8] \
  [--device auto|cuda|cpu] \
  [--max-layers N] \
  [--threads N]
```

- **Quality Verification**:
  ```bash
  leansonic eval-kld --weights <flist_dir> --ref <bf16_reference.kld>
  ```
- **Determinism**: Every run emits `flist_manifest.json` with `avg_bpw`, `snr_db`, `total_moe_bytes`, and `sha256`. `--device cuda` and `--device cpu` produce identical bit-exact `SHA-256` digests.
