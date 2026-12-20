# NemoChonk-Nano-95B-A7B (`Mistral-5-Nano`) RTX PRO 4500 32GB & RTX PRO 5000 72GB Benchmark Receipt (`2026-12-20`)

Target reference: **Basalt Community `#run-490`** (`Mistral-5-Nano`, `MXFP4`, `KV cache: int8`, `RTX PRO 4500 32 GiB`, `200 W`, PCIe 4.0 x16 `28.3 GB/s`, AMD Ryzen Threadripper PRO 3975WX 32c / `133.5 GB/s` RAM).

## Testbed

- **Host**: Blackwell Linux workstation — AMD Ryzen 9 9900X (12c/24t, AVX-512), `186 GiB` DDR5
- **GPU 0**: `NVIDIA RTX PRO 4500 Blackwell` (`32 GiB`, `200 W`, `896 GB/s` GDDR7, PCIe 4.0 x16 `26.25 GB/s` measured H2D)
- **GPU 1**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`72 GiB`, `300 W`, `1,344 GB/s` GDDR7, On-VRAM)
- **Model**: `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`72` sublayers: `32` GDP `r=3` + `8` DSA NoPE MQA `topk=2048` + `4` Dense + `28` Latent MoE `512x10` + Native MTP)
- **LeanSonic Config**: `LEANSONIC_NC_DENSE_QUANT=nvfp4`, `LEANSONIC_NC_KV_INT8=1`, Host-Mapped Embeddings (`1.50 GiB` VRAM saved -> `297–300/512` resident expert slots/layer), Hybrid 12-thread AVX-512 CPU Cold-MoE (`cpu_cold=12t/avx512`), Adaptive MTP (`default tau=3.5` on offloaded / `0.0` on-VRAM), Stage 4C Macro Prefill (`b_macro=16384`, `cuBLASLt` NVFP4, Chunked WY TF32 GDP `r=3`, 6–8-slot interleaved H2D cold ring, shared-`s_kv` 16-head-fused INT8 DSA MQA).

## Results: `RTX PRO 4500 32GB` vs Basalt `#run-490` (`6/6` Clean Sweep)

| Benchmark | Basalt `#run-490` (32c TR PRO) | LeanSonic Baseline | LeanSonic Stage 4C (12c 9900X, `N=3`) | Delta vs Basalt |
|---|---:|---:|---:|---:|
| **Prefill 16K** (`synth:16384`) | `7,572 tok/s` | `76 tok/s` | **`9,097.3 tok/s`** (`8939.9 / 9097.3 / 9097.2`, `1.801 s`) | **`+20.1%` WIN** (`120x`) |
| **Prefill 64K** (`synth:65536`) | `7,769 tok/s` | `76 tok/s` | **`8,517.1 tok/s`** (`8500.0 / 8543.6 / 8517.1`, `7.67 s`) | **`+9.6%` WIN** (`112x`) |
| **Decode: Conversation** | `180.1 tok/s` (`49.6%` acc) | `76.5 tok/s` | **`191.5 tok/s`** (`163.9 / 186.8 / 191.5`, `51.2%` acc) | **`+6.3%` WIN** |
| **Decode: Structured (JSON)** | `273.7 tok/s` (`85.6%` acc) | `83.1 tok/s` | **`299.6 tok/s`** (`227.6 / 296.9 / 299.6`, `89.5%` acc, `3.34 ms/tok`) | **`+9.5%` WIN** |
| **Decode: Prose** | `166.5 tok/s` (`47.2%` acc) | `72.2 tok/s` | **`196.3 tok/s`** (`168.0 / 186.2 / 196.3`, `53.7%` acc) | **`+17.9%` WIN** |
| **Decode: General Structured** | — | `83.1 tok/s` | **`267.0 tok/s`** (`231.1 / 266.1 / 267.0`, `81.5%` acc) | — |

## Results: `RTX PRO 5000 72GB` (On-VRAM)

| Benchmark | LeanSonic Stage 4C (`N=3` / `N=2`) |
|---|---:|
| **Prefill 16K** (`synth:16384`) | **`12,841.9 tok/s`** (`12713.0 / 12841.9 / 12838.2`, `1.276 s`) |
| **Prefill 64K** (`synth:65536`) | **`11,888.1 tok/s`** (`11868.6 / 11888.1`, `5.513 s`) |
| **Decode: Conversation** | **`213.4 tok/s`** (`212.3 / 213.4 / 213.4`, `4.69 ms/tok`, `30.7%` acc) |
| **Decode: Prose** | **`204.8 tok/s`** (`203.8 / 204.8 / 204.8`, `4.88 ms/tok`, `27.6%` acc) |
| **Decode: Structured (JSON)** | **`378.2 tok/s`** (`375.4 / 378.2 / 378.2`, `2.64 ms/tok`, `81.1%` acc) |

## Verification & Gates

- **Interleaved A-B-B-A (`cpu_cold=0` vs `cpu_cold=1`, `N=4` pairs, Pro 4500)**:
  - Cold `d=2`: `167.5 / 167.6 -> 216.1 / 215.8 tok/s` (`+28.9%`), **100% identical `out_ids`** (`md5sum = 460c14042155d45f91ecfcf4c0fb06d0`).
- **Interleaved A-B-B-A (`LEANSONIC_NC_ABBA=rollback`, `bf16`, `N=3` pairs)**:
  - `solo=114.63 A(Naive)=153.63 B(DualSlot)=155.06 tok/s (B vs A: +0.93%, B vs solo: 1.35x, 0-ULP=PASS)`.
- **Compute Sanitizer (`RTX PRO 4500`, macro prefill + decode + `cold_ring=8` + `cublaslt_nvfp4` + `cpu_cold=12t`)**:
  - `compute-sanitizer --tool memcheck`: **`0 errors`**.
  - `compute-sanitizer --tool synccheck`: **`0 errors`**.
- **SASS / Register Spills (`nvcc -arch=sm_120a -Xptxas -v`)**: **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`** across all new kernels.
- **Lean 4 Formal Verification (Gate 1)**: `lake build` (`351` jobs), **`8,087` theorems** across `125` modules, `0 sorry`, `0` custom axioms, `0` faithfulness violations.
