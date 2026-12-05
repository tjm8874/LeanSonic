# RTX PRO 5000 (72 GB) 3-Model Side-by-Side 16K/2K Benchmark: Step 3 `0-ULP` Nsys Optimization (`#506`, `v2.7.0`)

![3-Model 16K/2K Benchmark: Step 3 Before vs After Infographic](./pro5000_3model_16k_2k_step3.svg)

- **Release**: `v2.7.0` (`2026-12-05` UTC) — **Closes `#506`** (`Step 3 / 3`, *Unblocks Step 4 `#510`*)
- **Hardware**: **NVIDIA RTX PRO 5000 72 GB Blackwell** (`sm_120a`, `110` SMs, `96 MiB` L2, `300 W` board power cap; measured `1,229.0 GB/s` GDDR7 streaming read & `290.3` BF16 / `579.5` MXFP8 / `1,160.1` NVFP4 TFLOPS)
- **Machine-Readable Receipt**: [`pro5000_3model_16k_2k_step3.json`](./pro5000_3model_16k_2k_step3.json)
- **Step 1 Baseline (`v2.6.4`)**: [`pro5000_3model_16k_2k_step1.md`](./pro5000_3model_16k_2k_step1.md)

---

## 1. Unified 3-Model `16K Cold Prefill / 2K Decode` `ABBA` Results (`Before v2.6.4` → `After v2.7.0`)

> **Scope Boundary Between Step 3 (`#506`, `v2.7.0`) and Step 4 (`#510`, `v2.8.0`)**:
> Step 3 (`#506`) exhausts **100% lossless `0-ULP` optimizations without changing weight precision** (`BF16` Dense + Shared + HC weights preserved bit-for-bit, `0-ULP` Certified NVFP4 Proxy LM-Head, fused HC HBM round-trips, zero-SMEM `128 KiB` L1 MoE/QSA decode, and `128×128` `ldmatrix` XOR-swizzled Tensor Core Prefill). Compressing the remaining `3.617 GB/tok` of `BF16` Dense + Shared + HC weights via layer-selective `FP8 / Q8 / Q6 / Q4` self-quantization is the dedicated scope of **Step 4 (`#510`)**.

### 1.1 Canonical `synth:16384 -> 2048` & `synth:65536` (`ABBA` Interleaved Passes)

| Model | Memory Placement | 16K Cold Prefill (`tok/s` / `ms`) | 64K Cold Prefill (`tok/s`) | 2K Decode `synth:16K->2K` (`tok/s` / `ms/tok`) | Solo Decode (`B = 1`) | `0-ULP` SHA-256 Parity |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| **Inkling-2-Mini** (Official NVFP4 + DFlash2) | **`~20 GB` VRAM** (`18.38 GiB` loaded, `0 B` Engram) | **`15,881.0`** (`1,031.7 ms`) | — | **`713.2`** (`1.40 ms`, `DFlash2 K=7`) | `194.2` (`5.15 ms`) | Non-Interfering (`0-bit` diff) |
| **Qwen3.8-Flash-Next** (FLIST `3.5 bpw` + MTP) | **`~40 GB` VRAM** + `27.6 GiB` HostPinned Engram | **`7,911.6–8,080.3`** (`2,027–2,071 ms`) | — | **`410.5–432.2`** (`2.44 ms`, `MTP+Suffix`) | `161.5` (`6.19 ms`) | Non-Interfering (`0-bit` diff) |
| **Qwen4-35B-A3B NVFP4 (`v2.6.4` Before)** | **VRAM 常駐 `~20 GB`** (`22.01 GiB`) **+ Engram RAM (`19.07 GiB` `mmap`)** | `9,228.0` (`1,775.5 ms`) | `9,013.0` | `493.6` (`DFlash2 K=7`) / `416.9` (`MTP K=4`) | `150.5` (`6.64 ms`) | Baseline (`a384aa27...` / `366cf755...`) |
| **Qwen4-35B-A3B NVFP4 (`v2.7.0` After)** | **VRAM 常駐 `~20 GB`** (`22.01 GiB`) **+ Engram RAM (`19.07 GiB` `mmap`)** | **`11,393.2` (`1,438.1 ms`, `+23.5%`!)** | **`10,151.4` (`+12.6%`!)** | **`643.5` (`1.55 ms`, `DFlash2 +30.4%`!) / `572.2` (`1.75 ms`, `MTP +37.3%`!)** | **`168.5` (`5.93 ms`, `+12.0%`!)** | **`100%` Exact `0-ULP` (`a384aa27...` / `366cf755...`)** |

### 1.2 Real Technical Rust+CUDA Code `16,384 -> 2,048` (`ABBA`: `v2.6.5` vs `v2.7.0`)

| Workload (`16,384 -> 2,048`) | Engine Version & Mode | 16K Prefill (`tok/s` / `ms`) | 2K Decode (`tok/s` / `ms/tok`) | Speculative Window (`ms/win`, `acc%`) | `0-ULP` SHA-256 Receipt |
| :--- | :--- | ---: | ---: | :--- | :---: |
| **Pure Code (`effort="none"`, `52.3%` acc)** | `v2.6.5` (`DFlash2 CurveK --spec auto`) | `9,358.2` (`1,751.0 ms`) | `219.0–225.4` (`4.56 ms/tok`) | `10.31 ms/win` (`52.6%`–`53.7%`) | `177f4e84d77cafcb...` |
| **Pure Code (`effort="none"`, `52.3%` acc)** | **`v2.7.0` (`DFlash2 CurveK --spec auto`)** | **`11,117.2` (`1,473.8 ms`, `+18.8%`!)** | **`269.4–276.4` (`3.62–3.71 ms/tok`, `+23.0%` — `#1`!)** | **`8.78 ms/win` (`-14.8%`, `52.3%`)** | **`177f4e84d77cafcb...` (`== MTP == Solo`!)** |
| **Reasoning + Code (`effort="high"`, `44.0%` acc)** | `v2.6.5` (`DFlash2 CurveK --spec auto`) | `9,354.3` (`1,751.8 ms`) | `189.1` (`5.29 ms/tok`) | `9.76 ms/win` (`44.4%`) | `7295846f40e208b1...` (prefill) |
| **Reasoning + Code (`effort="high"`, `44.0%` acc)** | **`v2.7.0` (`DFlash2 CurveK --spec auto`)** | **`11,105.2` (`1,475.4 ms`, `+18.7%`!)** | **`242.4` (`4.13 ms/tok`, `+28.2%`!)** | **`9.04 ms/win` (`43.8%`, fewer `k=0` fallbacks)** | **`7295846f40e208b1...` (`0-ULP` prefill)** |

> **Comparison vs Pro 5000-Scaled RTX 5090 Reference (`#506` Comment)**:
> Even while retaining **100% uncompressed `BF16` Dense + Shared + HC weights (`0-ULP`)**, `LeanSonic v2.7.0` on `RTX PRO 5000` (`300 W`, `1,344 GB/s` peak) **already surpasses the `0.75×` bandwidth-scaled RTX 5090 `basalt` speculative decode benchmarks** (`DFlash2`: **`643.5`** vs `~588 tok/s`; `MTP`: **`572.2`** vs `~500 tok/s`) and lands squarely inside the `0.65–0.75×` scaled `16K` Prefill band (**`11,393.2 tok/s`** vs `~9,900–13,300 tok/s`, beating `vLLM` scaled `~8,600–9,900 tok/s`).

---

## 2. 4-Iteration `nsys`-Driven Scientific Loop (`Before` → `After` & Revert Log)

### 2.1 E2E `NVTX_EVENTS` SQLite Receipt (`2×` `synth:16384 -> 128`, `DFlash2 K=7`)

| NVTX Range (`nsys profile --trace=cuda,nvtx`) | Count | `v2.6.5` Before (`ms` / `avg`) | `v2.7.0` After (`ms` / `avg`) | Delta |
| :--- | ---: | ---: | ---: | ---: |
| `Qwen4::Prefill` | `2` | `3,775.10 ms` (`1,887.55 ms`) | **`3,172.65 ms` (`1,586.33 ms`)** | **`-602.45 ms` (`-16.0%`)** |
| `Qwen4::Spec::Verify_B8` | `36` | `556.00 ms` (`15.44 ms/win`) | **`428.04 ms` (`11.89 ms/win`)** | **`-127.96 ms` (`-23.0%` / `1.30×`)** |
| `Qwen4::Spec::Verify_B5` | `2` | `24.50 ms` (`12.25 ms/win`) | **`19.56 ms` (`9.78 ms/win`)** | **`-4.94 ms` (`-20.2%`)** |
| `Qwen4::Spec::DFlash2_Draft` | `38` | `35.90 ms` (`0.94 ms/win`) | **`35.59 ms` (`0.94 ms/win`)** | `-0.9%` |

### 2.2 Per-`16K`-Prefill Top CUDA Kernel Breakdown (`nsys` `CUPTI_ACTIVITY_KIND_KERNEL`)

| Kernel Family (`16,384` Tokens) | `v2.6.5` (`ms`) | `v2.7.0` (`ms`) | Architectural Lever Applied (`0-ULP`) |
| :--- | ---: | ---: | :--- |
| `q4_pf_bf16_gemm_tc_{128,128x128}` | `465.60 ms` | **`299.32 ms` (`-35.7%`)** | `BM=128, BN=128, BK=32` `ldmatrix.m8n8.x4` + zero-padding XOR swizzle (`32 KiB` SMEM, `REG:124`, `2 CTAs/SM`) |
| `q4_pf_moe_nvfp4_up_grouped` | `291.07 ms` | **`253.22 ms` (`-13.0%`)** | Dual-tile `BM=128, BK=64` + `ldmatrix` XOR swizzle (`33 KiB`, `2 CTAs/SM`, `110` persistent slots) + fused `mid_bf16` |
| `q4_pf_moe_nvfp4_down_grouped` | `204.51 ms` | **`163.76 ms` (`-19.9%`)** | Dual-tile `BM=128, BK=32` (`21 KiB` SMEM, `REG:88`, `3 CTAs/SM`) |
| `q4_pf_hc_norm4` + `moe_reduce8_shared` | `183.30 ms` | **`177.35 ms` (`-160` launches)** | Single-CTA 4-stream `hc_norm4` (`Grid (B, 1)`) fusing 8-expert + shared MoE reduction (`-32+ GB` DRAM) |
| `q4_pf_f32_to_bf16_vec` (`640/648` calls) | `~35.0 ms` | **`0.4 ms` (`-640` launches)** | Fused `out_bf16` into `hc_up_mix4_tc`, `gdn_out_norm`, `qsa_flash_attn`, `shared_swiglu`, & `moe_nvfp4_up` (`-43 GiB` DRAM) |
| `q4_pf_qsa_flash_attn` | `142.35 ms` | **`138.45 ms` (`-2.7%`)** | Coalesced `uint2` `V` loads + fused `out_bf16` epilogue |

### 2.3 Audited Revert Log (Hypotheses Tested & Rejected)
1. **`BK = 32` + `nvfp4_up_slots = 55` on `q4_pf_moe_nvfp4_up_grouped`** (`it4_after.sqlite`): Halving `BK` from `64` to `32` doubled `__syncthreads()` barriers (`64 → 128`), and `55` persistent slots amplified expert-bucket stragglers (`291.1 → 309.9 ms` regression). **Reverted** in favor of `BK = 64` zero-padding XOR swizzle (`33.00 KiB`, `2 CTAs/SM`) + `110` wave-aligned slots (`253.2 ms`).
2. **`BF16` `xb_cached` on `shared_gate` (`N = 1`)**: Routing `shared_gate` (`[1, 2048]`) through `BF16`-rounded `x_bf16` shifted `prefill_logits_sha256` by `1 ULP` relative to Solo `q4_bf16_gemv_small` (which reads `FP32` `x`). **Fixed** (`if n == 1 { 0 }`), restoring `100.000%` `0-ULP` SHA-256 identity across `16K`, `64K`, and Real-Code prompts.

---

## 3. Remaining Physical Ceiling & Direct Handoff to Step 4 (`#510`)

- **Solo Decode (`168.5 tok/s`, `5.93 ms/tok`)**: With `Certified Head` cutting `lm_head` traffic from `1.017 GB` to `~0.160 GB/tok`, Solo Decode now reads **`4.826 GB/tok`** (`2.931 GB` `BF16` Dense/Shared + `0.686 GB` `BF16` HC + `0.566 GB` `NVFP4` MoE + `0.483 GB` KV/SSM + `0.160 GB` CertHead), sustaining **`812.6 GB/s`** across `40` hybrid layers (**`77.8%` of the `85%` practical GDDR7 ceiling**). Because **`74.9%` (`3.617 GB/tok`)** of remaining bytes are `BF16` Dense + Shared + HC weights, further Solo & Prefill acceleration requires weight compression — directly addressed in **Step 4 (`#510`, `FP8 / Q8 / Q6 / Q4` Layer-Selective Self-Quantization)**.
