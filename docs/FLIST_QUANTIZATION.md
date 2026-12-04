# FLIST Quantization Guide (`leansonic quantize-flist`)

> [日本語ガイドはこちら (Japanese Guide)](./FLIST_QUANTIZATION.ja.md)

**FLIST (`flist_v1` / `flist_v2`)** is LeanSonic's data-free, deterministic MoE quantization format built on `FWHT-128` × LDLQ × 16-bit Open-Start Weyl golden-angle (`0x61C88647u`) `INT8`-codebook trellis × Lean 4 proved `s32` overflow-free per-128-group scaling (`shift2` in `flist_v1` or continuous `u8 ∈ 1..255` in `flist_v2`, auto-detected at load time) with per-expert `0.5 bpw` mixed-bit allocation.

Both CPU and CUDA GPU (`--device cuda`, bit-exact `SHA-256` identical to CPU) backends are supported with **zero external crates** and **zero calibration dataset required**.

---

## 1. Quick Reference: Recommended Profiles

| Model | Target BPW | Scale Mode | Pack Size | MoE VRAM | Recommended GPU | Key Properties |
|---|---:|---|---:|---:|---|---|
| **Inkling-2-Mini** | `3.0` | `shift2` | `13 GiB` | `8.65 GiB` | 16 GB VRAM (`RTX 5070 Ti` / `5060 Ti`) | `11.27 GiB` solo / `12.58 GiB` w/ DFlash 2, `24/24` Zero-Spill |
| **Inkling-2-Mini (Loop-Aware)** | `3.5` | `shift2` | `15 GiB` | `10.07 GiB` | **16 GB VRAM (`RTX 5070 Ti`)** | 4× looped `L8..15` at `4.0 bpw`, 1-pass `>= 3.0 bpw`; Mean KLD `0.1002`, Max KLD `1.858`, Top-1 `87.75%`; `14.01 GiB` w/ DFlash 2 (`0` spilled) |
| **Inkling-2-Mini (32 GB HQ)** | `4.0` | `u8` (`flist_v2`) | `16 GiB` | `11.62 GiB` | 32 GB VRAM (`RTX PRO 4500 32GB` / `RTX 5090`) | 100% experts at `4.0 bpw` + continuous `u8` scales (`SNR 20.86 dB`); Mean KLD `0.0910`, Max KLD `1.462`, Top-1 `88.14%`; **`161.5 tok/s` Solo** on `RTX PRO 4500 32GB` (`14.65 GiB` solo / `15.49 GiB` w/ DFlash 2) |
| **Inkling-2-Mini (32 GB Near-Lossless)** | **`6.0`** | **`u8` (`flist_v2`)** | **`22 GiB`** | `17.32 GiB` | **32 GB VRAM (`RTX PRO 4500 32GB` / `RTX 5090`)** | **100% experts at `6.0 bpw` + `u8` scales (`SNR 29.61 dB`, near-lossless vs BF16!)**; Mean KLD **`0.0896`**, Median KLD **`0.0407`**, `122.0 tok/s` Solo on `RTX PRO 4500 32GB` (`20.37 GiB` solo / `21.21 GiB` w/ DFlash 2, `~10 GiB` free for 64K–128K KV) |
| **Qwen3.8-Flash-Next** | `3.0` | `shift2` | `76 GiB` | `42.80 GiB` | 48–72 GB VRAM + 64 GB RAM | U-shape `[2.5, 3.5] bpw`, Engram 100% HostPinned RAM |
| **Qwen3.8-Flash-Next** | **`3.5`** | **`shift2`** | **`83 GiB`** | `49.83 GiB` | **72 GB VRAM (`RTX PRO 5000`) + 64 GB RAM** | U-shape `[3.0, 4.0] bpw` (`L0..3`/`L42..47` at `4.0 bpw`), Top-1 **`87.50%`**, **`279.8 tok/s`** (`16K→2K`), Weight + MTP in VRAM, Engram 100% HostPinned RAM |
| **Qwen4-35B-A3B (32 GB HQ)** | **`5.0`** | **`u8` (`flist_v2`)** | `~62 GiB`* | `19.10 GiB` | **32 GB VRAM (`RTX PRO 4500 32GB` / `RTX 5090`)** | `26.033 dB` SNR, `23.95 GiB` VRAM @ 4K (`40/40` resident), Mean KLD **`0.0797`**, Top-1 **`87.4%`**, `256K` FP16 / `512K` INT8 KV |
| **Qwen4-35B-A3B (16 GB Zero-Spill)** | **`3.0`** | **`u8` (`flist_v2`)** | `~55 GiB`* | `11.60 GiB` | **16 GB VRAM (`RTX 5070 Ti` / `5060 Ti 16GB`)** | `16.077 dB` SNR, auto Q8 Dense on `<= 20 GiB` GPUs (`14.64 GiB` base / `15.27 GiB` @ `64K` INT8 KV, `40/40` Zero-Spill), PPL **`15.530`** (vs BF16 `15.912`), Mean KLD `0.228`, Top-1 `81.5%`, `82.4 tok/s` (`PRO 4500`) |

> \* For `Qwen4-35B-A3B`, untouched Engram shards (`38.15 GiB`) are hardlinked from `--base` to avoid duplicating disk space. For **72 GB / 96 GB GPUs (`RTX PRO 5000` / `PRO 6000`)**, use **Official FP8 (`Qwen/Qwen4-35B-A3B-FP8`)** directly — zero self-quantization, `34.86 GiB` VRAM (`1M` FP16 KV = `54.70 GiB`), `110.8 tok/s` decode, PPL `15.805`, Mean KLD `0.0699`, Top-1 `87.8%`.

---

## 2. Quantizing `Inkling-2-Mini` (16 GB VRAM Zero-Spill)

Use any unquantized **BF16** checkpoint (e.g., `orcarouter/Inkling-2-Mini-abliterated`, `53.49 GB`). Do **not** pass the pre-quantized 19 GB NVFP4 checkpoint as `--input`.

```bash
# 1. Download unquantized BF16 source
hf download orcarouter/Inkling-2-Mini-abliterated --local-dir ./Inkling-2-Mini-BF16

# 2. Recommended (32 GB VRAM HQ): FLIST-v2 4.0 bpw + continuous u8 group scales
#    - 100% experts at 4.0 bpw, SNR 20.86 dB, Mean KLD 0.0910, Max KLD 1.462, Top-1 88.14%
#    - ~8.2 min on CUDA GPU (`--device cuda`), 161.5 tok/s Solo on RTX PRO 4500 32GB
leansonic quantize-flist \
  --input  ./Inkling-2-Mini-BF16 \
  --output ./inkling2-flist-v2-4.0bpw \
  --bpw 4.0 --scale-mode u8 --beam 8 --device cuda

# 2b. Recommended (16 GB VRAM fit): Loop-Aware FLIST 3.50 bpw
#    - 4× looped middle cycle (L8..15) boosted 1.60× -> 4.0 bpw
#    - Entry/Exit boundaries (L0, L23) boosted 1.25×
#    - 1-pass outer layers (L1..7, L16..22) clamped >= 3.0 bpw (zero 2.5 bpw outliers)
leansonic quantize-flist \
  --input  ./Inkling-2-Mini-BF16 \
  --output ./inkling2-flist-loop350 \
  --bpw 3.5 --scale-mode shift2 --beam 8 --device cuda

# 2b. Ultra-compact alternative (3.0 bpw, 13 GiB pack)
leansonic quantize-flist \
  --input  ./Inkling-2-Mini-BF16 \
  --output ./inkling2-flist-3.0bpw \
  --bpw 3.0 --beam 8 --device cuda

# 3. Run immediately (auto-detects flist_v1 / flist_v2) & verify 72K–128K zero-collapse
leansonic --weights ./inkling2-flist-loop350 -p "What is the capital of Japan?" -n 64
leansonic canary --weights ./inkling2-flist-loop350 --robust70k
```

### Choosing Between `4.0 bpw` and `6.0 bpw` on 32 GB Cards (`RTX PRO 4500 32GB` / `RTX 5090`)

When quantizing an unquantized / abliterated BF16 checkpoint derived from `Inkling-2-Mini` (`NVFP4 -> abliterated BF16 -> FLIST-v2`), measurements on **`RTX PRO 4500 Blackwell 32GB`** show:

| Profile | MoE SNR | Pack Size | VRAM (Solo / DFlash 2) | Free VRAM (32 GB) | Mean KLD | Median KLD | Solo Speed (PRO 4500) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`FLIST-v2 4.0 bpw`** | `20.86 dB` | `16 GiB` | `14.65 / 15.49 GiB` | `~16 GiB` (128K KV) | `0.0910` | `0.0455` | **`154.0–161.5 tok/s`** |
| **`FLIST-v2 6.0 bpw`** | **`29.61 dB`** | `22 GiB` | `20.37 / 21.21 GiB` | `~10 GiB` (64K–128K KV) | **`0.0896`** | **`0.0407`** | `117.6–122.0 tok/s` |

- **Choose `6.0 bpw` (`--bpw 6.0 --scale-mode u8`)** when you want **near-lossless fidelity to the BF16 source** (`SNR 29.61 dB`, `< 0.1%` weight RMS error, `Median KLD 0.0407`, `22 GiB` pack) and still retain `~10 GiB` VRAM headroom for DFlash 2 + long-context KV.
- **Choose `4.0 bpw` (`--bpw 4.0 --scale-mode u8`)** when you want **maximum decode speed (`161.5 tok/s` Solo, `+32%` faster)** and **maximum 128K KV / multi-slot headroom (`~16 GiB` free)** — it already sits within `0.0014` Mean KLD of the `6.0 bpw` near-lossless floor (`0.0910` vs `0.0896`).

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

## 3b. Quantizing `Qwen4-35B-A3B` (`5.0 bpw` for 32 GB / `3.0 bpw` for 16 GB Zero-Spill)

For `Qwen4-35B-A3B` (`40` layers, `256` experts, `D = 2048`, `moe_inter = 512`, `38.15 GiB` PLE Engram), pass the official BF16 directory to both `--input` and `--base` (untouched Engram shards are hardlinked automatically):

```bash
# 1. 32 GB GPU Target (RTX PRO 4500 32GB / RTX 5090): FLIST-v2 5.0 bpw
#    - MoE 19.10 GiB, SNR 26.033 dB, VRAM 23.95 GiB @ 4K (40/40 resident, 256K FP16 / 512K INT8 KV)
#    - Mean KLD 0.0797, PPL 16.771, Top-1 87.4%
leansonic quantize-flist \
  --input  ./Qwen4-35B-A3B-BF16 \
  --base   ./Qwen4-35B-A3B-BF16 \
  --output ./qwen4-35b-a3b-flist-5bpw \
  --bpw 5.0 --scale-mode u8 --beam 16 --cd-iters 2 --max-layers 40 --device cuda

# 2. 16 GB GPU Zero-Spill Target (RTX 5070 Ti / RTX 5060 Ti 16GB): FLIST-v2 3.0 bpw
#    - MoE 11.60 GiB, SNR 16.077 dB, auto Q8 Dense on <=20 GiB GPUs (14.64 GiB base / 15.27 GiB @ 64K INT8 KV)
#    - PPL 15.530 (vs BF16 15.912), Mean KLD 0.228, Top-1 81.5%, 82.4 tok/s (PRO 4500)
leansonic quantize-flist \
  --input  ./Qwen4-35B-A3B-BF16 \
  --base   ./Qwen4-35B-A3B-BF16 \
  --output ./qwen4-35b-a3b-flist-3bpw \
  --bpw 3.0 --scale-mode u8 --beam 16 --cd-iters 2 --max-layers 40 --device cuda

# 3. Build BF16 KLD reference once and verify quantized packs
leansonic eval-kld --weights ./Qwen4-35B-A3B-BF16 --build-ref ./qwen4_35b_bf16.ref
leansonic eval-kld --weights ./qwen4-35b-a3b-flist-5bpw --ref ./qwen4_35b_bf16.ref
leansonic eval-kld --weights ./qwen4-35b-a3b-flist-3bpw --ref ./qwen4_35b_bf16.ref
```

> **72 GB / 96 GB GPUs (`RTX PRO 5000` / `PRO 6000`)**: No FLIST quantization is needed — download `Qwen/Qwen4-35B-A3B-FP8` directly (`34.86 GiB` VRAM, `1M` FP16 KV, `110.8 tok/s` decode, PPL `15.805`, Mean KLD `0.0699`).

---

## 4. CLI Options & Verification

```text
leansonic quantize-flist \
  --input  <bf16_dir> \
  [--base  <base_dir>] \
  --output <out_dir> \
  [--bpw   2.5|3.0|3.25|3.5|4.0|5.0|6.0] \
  [--scale-mode u8|shift2] \
  [--beam  8|16] \
  [--cd-iters 0|2|4] \
  [--device auto|cuda|cpu] \
  [--max-layers N] \
  [--threads N]
```

- **Quality Verification**:
  ```bash
  leansonic eval-kld --weights <flist_dir> --ref <bf16_reference.kld>
  ```
- **Determinism**: Every run emits `flist_manifest.json` with `avg_bpw`, `snr_db`, `total_moe_bytes`, and `sha256`. `--device cuda` and `--device cpu` produce identical bit-exact `SHA-256` digests.

---

## v1.11.0 Full-Sweep Benchmarks (RTX PRO 5000 72GB & RTX PRO 4500 32GB)

### Qwen3.8-Flash-Next (`16K → 2K`, RTX PRO 5000 72GB, 100% HostPinned THP Engram)

| Engine / Pack | Size / VRAM | 16K Prefill | 2K Decode (`--spec auto`) | Quality (16-row / 176-row Mean KLD & Top-1) |
| :--- | :---: | :---: | :---: | :---: |
| **LeanSonic `v1.11.0` `FLIST 3.5 bpw`** | `~36.9 GiB` VRAM | **`5,100+ tok/s`** (`+397 tok/s` vs Basalt) | **`300.8 – 311.3 tok/s`** (`B=8: 24.0 ms`) | `0.1014` (`87.5%`) / `FLIST-v2` hybrid `u8`: `18.13 dB` SNR (`+1.2 dB` vs v1) |
| **LeanSonic `v1.11.0` `Z24`** | `~56.7 GiB` VRAM | **`8,018 tok/s`** (solo) / **`6,888 tok/s`** (`spec`, `+580`) | `180–221.7 tok/s` (`B=8: 26.6 ms`) | **`0.0826` (`93.75%`) / `0.1209` (`87.50%`, `154/176`)** |
| Basalt `main` (`81a624d`, `IQ3_S`) | `51.3 GiB` | `4,703 ± 92 tok/s` | `186` (prose) / `217` (conv) / `369` (struct) | `0.0885` (`87.50%`, 16-row) |
| Strata (`IQ3_S`) | `~81 GiB` | `3,401 tok/s` | `141.3 tok/s` | — |

### Inkling-2-Mini DFlash 2 CSR Weight-Reuse `dp4a` Verify (`RTX PRO 4500 32GB`, `0-ULP`)

| Pack | Solo Decode | DFlash 2 (`v1.9.10`) | DFlash 2 (`v1.10.0`) | **DFlash 2 `K=5` (`v1.11.0`)** | Gain vs `v1.9.10` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `FLIST-v2 4.0 bpw` (32 GB HQ) | `161.5 tok/s` | `119.7 tok/s` | `164.5 tok/s` | **`208.4 tok/s`** (`+29.0%` vs Solo!) | **`+74.1%`** |
| `FLIST-v2 6.0 bpw` (32 GB Near-Lossless) | `122.0 tok/s` | `109.4 tok/s` | `135.8 tok/s` | **`148.2 tok/s`** (`+21.5%` vs Solo!) | **`+35.5%`** |
| `FLIST-v1 3.5 bpw` (Loop-Aware 16 GB) | `167.2 tok/s` | `146.3 tok/s` | `172.6 tok/s` | **`181.6 tok/s`** (`+8.6%` vs Solo!) | **`+24.1%`** |
