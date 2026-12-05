# RTX PRO 5000 (72 GB) 3-Model Side-by-Side 16K/2K Benchmark & Roofline Gap Analysis (`Step 1 / 3`, `#504`)

![3-Model 16K/2K Benchmark & Roofline Infographic](./pro5000_3model_16k_2k_step1.svg)

- **Release**: `v2.6.4` (`2026-12-05` UTC)
- **Hardware**: **NVIDIA RTX PRO 5000 72 GB Blackwell** (`sm_120a`, `110` SMs, `96 MiB` L2, `300 W` board power cap)
- **Measured Hardware Ceilings on Same Device**:
  - Sustained GDDR7 Streaming Read (`LDG.E.128` `.cs` over `2 GiB` slab): **`1,229.0 GB/s`** (`85%` practical serving ceiling = **`1,044.7 GB/s`**)
  - Sustained Tensor Core (`FP32` accumulate): **BF16 `290.3 TFLOPS`** / **MXFP8 `579.5 TFLOPS`** / **NVFP4 `1,160.1 TFLOPS`**
- **Machine-Readable Receipt**: [`pro5000_3model_16k_2k_step1.json`](./pro5000_3model_16k_2k_step1.json)

---

## 1. Unified 3-Model Memory Placement & 16K/2K `ABBA` Results

> **`Qwen4-35B-A3B NVFP4` Memory Placement Clarification**:
> Although the Hugging Face `RadixArk/Qwen4-35B-A3B-NVFP4` directory totals `~44 GB` on disk, **`19.07 GiB` is the Layer-1 Engram (`ngram_embedding`, 128 shards) mapped in Host RAM (`mmap`)** and **`0.95 GiB` is `embed_tokens` in `HostPinned` RAM** (`0 B` GPU VRAM). The **GPU VRAM resident footprint is `~20 GB`** (`21.19 GiB` static weights = `16.88 GiB` `40/40` NVFP4 MoE + `4.32 GiB` BF16 Dense/Shared/HC/LM-head; `22.01 GiB` loaded with `18.5K` FP16 KV), placing `Qwen4-35B-A3B NVFP4` in the exact same **`~20 GB` VRAM resident tier** as `Inkling-2-Mini Official NVFP4` (`18.38 GiB` loaded).

### 1.1 Canonical `synth:16384 -> 2048` (`ABBA` Interleaved Forward + Reverse Passes)

| Model | Quantization & Placement | VRAM Resident (Loaded / 16K Peak) | Host RAM (RSS / Engram) | 16K Cold Prefill (`tok/s` / `ms`) | 2K Decode (`tok/s` / `ms/tok`) | Speculative Mode & Acceptance | `eval-kld` (Mean KLD / Top-1) | Quality (`LCB v6` / `128K Needle`) |
| :--- | :--- | :--- | :--- | ---: | ---: | :--- | :---: | :---: |
| **Inkling-2-Mini** | Official NVFP4 (`24/24` MoE VRAM + `Q8_64` Dense + CertHead) | **`~20 GB`** (`17.53 GiB` / `23.00 GiB`) | `4.51 GiB` (`0 B` Engram) | **`15,881.0`** cold / `15,529.4` med (`1,055.6 ms`) | **`194.2`** (`5.15 ms/tok`) | Solo (`--spec 0`) | `0.0029` / `97.4%` | `40.0%` / `100%` |
| **Inkling-2-Mini** | Official NVFP4 + **DFlash2** | **`~20 GB`** (`18.38 GiB` / `24.13 GiB`) | `4.52 GiB` (`0 B` Engram) | **`15,565.3`** cold / `15,285.7` med (`1,072.1 ms`) | **`713.2`** (`1.40 ms/tok`) | `DFlash2 K=7 + Copy` (`100.0%`, `15.78 tok/step`) | `0.0029` / `97.4%` | `40.0%` / `100%` |
| **Qwen3.8-Flash-Next** | FLIST `3.5 bpw` (`48/48` MoE VRAM + `Z24` Dense + CertHead) | **`~40 GB`** (`~44 GiB` / `60.01 GiB`) | `109.0 GiB` (`+27.6 GiB` Pinned Engram) | **`7,911.6`** (`nvcc` cold, `8,080.3` ref) / `7,213.9` NVRTC (`2,070.9 ms`) | **`161.5`** (`6.19 ms/tok`) | Solo (`--spec 0`) | `0.1026` / `87.5–93.8%` | `43.3%` / `100%` |
| **Qwen3.8-Flash-Next** | FLIST `3.5 bpw` + **MTP + Suffix** | **`~40 GB`** (`~46 GiB` / `61.87 GiB`) | `110.8 GiB` (`+27.6 GiB` Pinned Engram) | **`7,831.8`** (`nvcc` cold, `7,961.8` ref) / `7,122.9` NVRTC (`2,092.0 ms`) | **`410.5`** (`nvcc`, `432.2` ref) / `328.4` NVRTC (`2.44 ms/tok`) | `MTP + Suffix` (`--spec auto`, `92.7%`, `7.39 tok/win`) | `0.1026` / `87.5–93.8%` | `43.3%` / `100%` |
| **Qwen4-35B-A3B** | **NVFP4（VRAM 常駐 `~20 GB` + Engram RAM 配置）** | **`~20 GB`** (`22.01 GiB` / `23.55 GiB`) | `34.17 GiB` (`+19.07 GiB` Engram `mmap` + `0.95 GiB` Embed Pinned) | **`9,228.0`** (`1,775.5 ms`) | **`150.5`** (`6.64 ms/tok`) | Solo (`--spec 0`) | `0.0641` (`Med 0.0117`) / `89.6%` | **`43.3%` / `100%`** |
| **Qwen4-35B-A3B** | **NVFP4（VRAM 常駐 `~20 GB` + Engram RAM）+ Native MTP** | **`~20 GB`** (`22.01 GiB` / `24.46 GiB`) | `34.21 GiB` (`+19.07 GiB` Engram `mmap`) | **`9,164.0`** (`1,787.9 ms`) | **`416.9`** (`2.40 ms/tok`) | `MTP K=4 + Suffix` (`99.3%`, `4.97 tok/win`, `11.92 ms/win`) | `0.0641` / `89.6%` | **`43.3%` / `100%`** |
| **Qwen4-35B-A3B** | **NVFP4（VRAM 常駐 `~20 GB` + Engram RAM）+ DFlash2** | **`~20 GB`** (`22.01 GiB` / `24.46 GiB`) | `34.22 GiB` (`+19.07 GiB` Engram `mmap`) | **`9,150.4`** (`1,790.5 ms`) | **`493.6`** (`2.03 ms/tok`) | `DFlash2 K=7 + Suffix` (`98.8%`, `7.90 tok/win`, `16.02 ms/win`) | `0.0641` / `89.6%` | **`43.3%` / `100%`** |

### 1.2 Non-Looping Real Technical / Rust+Lean Code `16,384 -> 2,048` (`0` 8-gram Degeneracy, Unique 8-gram Ratio `92.0%–98.3%`)

Because synthetic `synth:16384` prompts induce periodic suffix/copy loops during greedy `2K` generation (`15.78 tok/step` on `Inkling-2`), all 3 models were simultaneously benchmarked in the same `ABBA` session on exact `16,384`-token real technical code prompts (with unique cold nonces per model) generating `2,048` tokens of non-looping Rust systems code:

| Model (`VRAM Tier`) | Speculative Configuration | 16K Cold Prefill (`tok/s` / `ms`) | 2K Real-Code Decode (`tok/s` / `ms/tok`) | Neural Acceptance (`acc%`, `tok/win`, `ms/win`) | Unique 8-gram Ratio | `Solo == Spec` `2,048`-tok `0-ULP` |
| :--- | :--- | ---: | ---: | :--- | :---: | :---: |
| **Inkling-2-Mini** (`~20 GB`) | `DFlash2 K=7` (`--spec 7`) | `14,664.2` (`1,117.3 ms`) | `238.8` (`4.19 ms/tok`) | `63.0%` (`1293/2054`), `2.80 tok/win` | `98.3%` | `canary 0-ULP PASS` |
| **Qwen3.8-Flash-Next** (`~40 GB`) | `MTP + Suffix` (`--spec auto`) | `6,605.9` (`2,480.2 ms`) | `235.3` (`4.25 ms/tok`) | `83.4%` (`1346/1613`), `2.92 tok/win` | `94.7%` | `canary 0-ULP PASS` |
| **Qwen4-35B-A3B NVFP4** (`~20 GB + Engram RAM`) | **`DFlash2 CurveK` (`--spec auto`)** | **`9,026.4`** (`1,815.1 ms`) | **`261.3` (`3.83 ms/tok` — `#1`!)** | **`63.2%` (`1366/2163`), `3.00 tok/win`, `11.48 ms/win`** | `93.8%` | **`100%` Exact (`e2cdb02d...`)** |
| **Qwen4-35B-A3B NVFP4** (`~20 GB + Engram RAM`) | **`Native MTP` (`--spec 4`)** | **`9,041.9`** (`1,812.0 ms`) | **`259.4` (`3.86 ms/tok`)** | **`60.6%` (`1373/2267`), `3.03 tok/win`, `11.69 ms/win`** | `93.8%` | **`100%` Exact (`e2cdb02d...`)** |

---

## 2. Quantitative Theoretical Roofline Gap Analysis (Input to Step 3 `#506`)

### 2.1 Solo & Speculative Decode (`2K Decode @ 16K Context`)

| Component Read per Step (`B = 1`) | `Inkling-2-Mini` (`~20 GB`) | `Qwen3.8-FN` (`~40 GB`) | `Qwen4 NVFP4` (**Current `v2.6.4`**) | `Qwen4 NVFP4` (**Step 3 Architectural Target**) |
| :--- | ---: | ---: | ---: | ---: |
| **Dense Attn / GDN / QSA + Shared Expert** | `1.361 GB` (`Q8_64`) | `1.158 GB` (`Z24` 4.75b) | **`2.931 GB` (`BF16` — `51.6%`!)** | **`1.550 GB`** (`Q8_64` / `FP8`) |
| **Hyper-Connections (`80` / `96` blocks)** | `—` | *(in Dense above)* | **`0.686 GB` (`BF16` — `12.1%`!)** | **`0.370 GB`** (`Q8` / fused) |
| **LM Head (`[V, D]`)** | `0.130 GB` (`CertHead`) | `0.165 GB` (`CertHead`) | **`1.017 GB` (Full `BF16` — `17.9%`!)** | **`0.160 GB`** (`Certified Head`) |
| **Routed Active MoE (`Top-8` / `Top-10`)** | `1.720 GB` (`NVFP4`) | `1.106 GB` (`FLIST` 3.5b) | **`0.566 GB` (`NVFP4` — only `10.0%`!)** | **`0.566 GB`** (`NVFP4`) |
| **KV Cache + GDN Recurrent State @ `17K`** | `0.619 GB` (`8` Global + `40` SWA) | `0.310 GB` (`GDN` + `Top-512` QSA) | **`0.483 GB`** (`30` GDN + `10` FP16 QSA) | **`0.354 GB`** (`GDN` + `Top-512` / `INT8` QSA) |
| **Total Read Bytes / Token (`B = 1`)** | **`3.830 GB`** | **`2.739 GB`** | **`5.683 GB`** (`81.5%` non-MoE BF16!) | **`3.000 GB` (`-47.2%` bytes!)** |
| **`100%` GDDR7 Ceiling (`1,229.0 GB/s`)** | `320.9 tok/s` (`3.12 ms`) | `448.7 tok/s` (`2.23 ms`) | `216.3 tok/s` (`4.62 ms`) | **`409.7 tok/s` (`2.44 ms`)** |
| **`85%` Practical BW Ceiling (`1,044.7 GB/s`)** | `272.8 tok/s` (`3.67 ms`) | `381.4 tok/s` (`2.62 ms`) | `183.8 tok/s` (`5.44 ms`) | **`348.2 tok/s` (`2.87 ms`)** |
| **Measured Solo (`B = 1`) Throughput** | **`194.2 tok/s`** (`5.15 ms`) | **`161.5 tok/s`** (`6.19 ms`) | **`150.5 tok/s`** (`6.64 ms`) | **Target: `>= 260–300 tok/s` Solo** |
| **% of Target `85%` Practical BW Roofline** | `71.2%` | `42.3%` *(Weyl compute + PCIe)* | **`43.2%`** (`69.6%` of current `5.68 GB` ceiling) | **Target: `>= 80–85%` (`+73%..+99%` Solo, `~720+ tok/s` Spec synth / `~390+ tok/s` Real Code)** |

**Key Decode Finding for Step 3 (`#506`)**:
1. Despite `Qwen4-35B-A3B` having **`3.0x` smaller active MoE read volume (`0.566 GB`) than `Inkling-2-Mini` (`1.720 GB`)**, its Solo Decode (`150.5 tok/s`, `6.64 ms/tok`) is slower than `Inkling-2` (`194.2 tok/s`, `5.15 ms/tok`) for two concrete reasons:
   - **Work Denominator Inflation (`5.683 GB` vs `3.000 GB`)**: `use_q8_dense` in `qwen4_gpu.rs` is currently gated off for `is_nvfp4`, leaving `3.62 GB` of Dense + Shared + HC weights in `BF16`, and `Qwen4` reads the entire `1.017 GB` `BF16` `lm_head` `[248,320 × 2,048]` on every token (`0` `Certified Head` shortlist yet). Together, **`81.5%` (`4.634 GB/tok`)** of all Solo Decode traffic is uncompressed `BF16` non-MoE weights!
   - **Speculative Verify Width (`K <= 7` vs `verify_tc16` `W = 16`) & Multi-Row Kernel Overhead**: On `synth:16384`, `Inkling-2` verifies `15.78 tok/step` (`B = 16` single-sweep TC) at `4.0 ms/step` (`713.2 tok/s`), whereas `Qwen4` `DFlash2 K=7` caps at `7.90 tok/win` taking `16.02 ms/win` (`493.6 tok/s`, `2.41x` Solo verify cost at `B = 8`!).

### 2.2 Cold Prefill (`16,384` Tokens)

| Metric | `Inkling-2-Mini` (`~20 GB`) | `Qwen3.8-FN` (`~40 GB`) | `Qwen4-35B-A3B NVFP4` (`~20 GB + Engram RAM`) |
| :--- | ---: | ---: | ---: |
| **Linear Dense + Shared + HC FLOPs (`16K`)** | `42.0 TFLOPs` (`MXFP8`/`INT8`) | `64.0 TFLOPs` (`MXFP8` `UE8M0`) | **`59.24 TFLOPs`** *(currently `BF16` TC!)* |
| **Routed Active MoE FLOPs (`16K`)** | `100.2 TFLOPs` (`NVFP4` `mxf4nvf4`) | `77.3 TFLOPs` (`FLIST` `INT8` TC) | **`32.99 TFLOPs`** (`NVFP4`) |
| **Attention + GDN WY FLOPs (`16K`)** | `48.0 TFLOPs` (`8` Global + `40` SWA) | `18.5 TFLOPs` (`12` QSA + `36` GDN) | **`15.50 TFLOPs`** (`10` QSA + `30` GDN) |
| **Total `16K` Compute Work** | **`190.2 TFLOPs`** | **`159.8 TFLOPs`** | **`107.73 TFLOPs` (`43.4%` LESS than `Inkling-2`!)** |
| **Ideal `100%` Tensor Core Time** | `324 ms` | `268 ms` *(+ FLIST unpack)* | **`184.0 ms`** (`102.2 ms` MXFP8 + `28.4 ms` NVFP4 + `53.4 ms` BF16) |
| **Practical E2E Roofline Ceiling** | `~18,800 tok/s` (`~870 ms`) | `~10,000 tok/s` (`~1,638 ms`) | **`~18,000 tok/s` (`~910 ms`)** |
| **Measured `16K` Cold Prefill** | **`15,881.0 tok/s`** (`1,031.7 ms`) | **`7,911.6–8,080.3 tok/s`** (`2,027–2,071 ms`) | **`9,228.0 tok/s` (`1,775.5 ms`)** |
| **Practical Roofline Achieved** | **`84.5%`** | **`79.1%–80.8%`** | **`51.3%` (`+865 ms` / `+95%` Headroom!)** |

**Key Prefill Finding for Step 3 (`#506`)**:
- `Qwen4-35B-A3B NVFP4` executes **`43.4%` fewer total FLOPs (`107.7 TFLOPs`) than `Inkling-2-Mini` (`190.2 TFLOPs`)** at the same `~20 GB` VRAM residency, yet takes **`1,775.5 ms` vs `1,031.7 ms` (`+743.8 ms` slower)**.
- Primary Roofline Gap Drivers to verify & eliminate with NVTX `nsys` in Step 3 (`#506`):
  1. `pf_bf16_gemm_tc` runs `59.24 TFLOPs` of dense projections at `BF16` TC rate (`290.3 TFLOPS` -> `204 ms` ideal) instead of `MXFP8` `UE8M0` TC (`579.5 TFLOPS` -> `102 ms` ideal) while reading `2x` weight & activation bytes.
  2. `80` Hyper-Connection blocks (`attn_hc` + `mlp_hc` × `40` layers) materialize `[16384, 8192]` intermediate tensors in DRAM (**`~86 GB`** of HBM read/write traffic across `40` layers).
  3. Unfused GDN chunk loop / MoE sort-gather-scatter activation staging (`pf_moe_nvfp4_*`).

---

## 3. Verification & Reproduction Commands

### 3.1 `compute-sanitizer --tool memcheck --padding 65536` (`Gate 3`)
- `Inkling-2-Mini` Official NVFP4 (`--spec 7` + DFlash2): `ERROR SUMMARY: 0 errors`
- `Qwen3.8-Flash-Next` FLIST `3.5 bpw` (`--spec auto` + MTP): `ERROR SUMMARY: 0 errors`
- `Qwen4-35B-A3B` NVFP4 (`--spec 7` + DFlash2): `ERROR SUMMARY: 0 errors`

### 3.2 Exact CLI Reproduction Commands (`RTX PRO 5000 72 GB`)
```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1   # Select RTX PRO 5000 72 GB

# 1. Inkling-2-Mini Official NVFP4 (~20 GB VRAM) — 16K Cold Prefill & 2K Decode
LEANSONIC_CTX=18496 ./target/release/leansonic bench \
  --weights "$INKLING2_NVFP4_DIR" --tokens synth:16384 --gen 2048 --repeat 3 --spec 0
LEANSONIC_CTX=18496 LEANSONIC_DFLASH2_DIR="$INKLING2_DFLASH2_DIR" ./target/release/leansonic bench \
  --weights "$INKLING2_NVFP4_DIR" --tokens synth:16384 --gen 2048 --repeat 4 --spec 7

# 2. Qwen3.8-Flash-Next FLIST 3.5 bpw (~40 GB VRAM + 27.6 GiB HostPinned Engram)
nvcc -O3 -arch=sm_120a -I kernels -cubin kernels/qwen38_sm120.cu -o target/release/qwen38_sm120a.cubin
nvcc -O3 -arch=sm_120a -I kernels -cubin kernels/inkling2_flist_sm120.cu -o target/release/flist_sm120a.cubin
LEANSONIC_QWEN38_CUBIN_PATH=target/release/qwen38_sm120a.cubin \
LEANSONIC_FLIST_CUBIN_PATH=target/release/flist_sm120a.cubin \
  ./target/release/leansonic bench --weights "$QWEN38_FLIST35_DIR" --tokens synth:16384 --gen 2048 --repeat 3 --spec auto

# 3. Qwen4-35B-A3B NVFP4 (VRAM 常駐 ~20 GB + Engram RAM 配置)
LEANSONIC_CTX=18496 ./target/release/leansonic bench \
  --weights "$QWEN4_NVFP4_DIR" --tokens synth:16384 --gen 2048 --repeat 3 --spec 0
LEANSONIC_CTX=18496 ./target/release/leansonic bench \
  --weights "$QWEN4_NVFP4_DIR" --tokens synth:16384 --gen 2048 --repeat 4 --spec 4
LEANSONIC_CTX=18496 ./target/release/leansonic bench \
  --weights "$QWEN4_NVFP4_DIR" --drafter "$QWEN4_DFLASH2_DIR" --tokens synth:16384 --gen 2048 --repeat 4 --spec 7
```
