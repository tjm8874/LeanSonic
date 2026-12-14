# Issue #803 — Blackwell NVENC 13.0 `YUV444 + HEVC Lossless` Resting KV Swap-Out Audit (Ceilings-First)

- **Date**: 2026-12-14
- **Hardware**:
  - Real `Qwen4-35B-A3B` 16K QSA KV capture & 10-layer Shannon entropy audit: **NVIDIA RTX PRO 5000 72GB Blackwell** (`sm_120a`)
  - Real 9th-Gen Blackwell Hardware NVENC 13.0 (`support_lossless_encode=1`, `support_yuv444_encode=1`, `8192×8192`) + NVDEC roundtrip & bitstream audit: **NVIDIA GeForce RTX 5070 Ti 16GB Blackwell** (`sm_120a`, Driver `595.99.02`, same 9th-gen Blackwell NVENC/NVDEC silicon)
- **Model**: `Qwen4-35B-A3B` (`NVFP4`, `PresetB-Q6Q8`, `40/40 VRAM`), canonical `16,384`-token `prose` prompt, all `10` QSA layers (`K` & `V`)
- **Decision**: **REVERT / WITHDRAW PRODUCTION NVENC SWAP-OUT PATH** (fails `#803` Keep bar `compression >= 1.50×`: real Blackwell NVENC 13.0 `YUV444 + HEVC lossless` **expands** real Qwen4 KV by **`+7.7% to +28.0%`** (`0.781×–0.929×`), and even the theoretical Shannon entropy ceiling is `< 1.50×` on both `FP16` [`1.182×`] and `BF16` [`1.495×`]). Retain Gate 1 Lean 4 bijection proof (`NvencKvBijection.lean`), `bench_nvenc_kv_ceilings_803`, and this audit receipt; keep raw `StreamingDiskEvictor` (`#846`) + Hadamard `--kv nvfp4` as the sole production paths.

## 1. Gate 1 Formal Verification (`spec/LeanSonic/Proofs/NvencKvBijection.lean`)

100% kernel-checked Lean 4 proofs (`0 sorry`, `0 native_decide`, `0` custom axioms, accepted by `leanchecker` & `con-ron --verified`):
- `kv16_byte_plane_roundtrip_803` & `kv16_byte_plane_inverse_803`: exact bijection `BitVec 16 ↔ BitVec 8 × BitVec 8` (`Y = hi`, `U = lo`, zero color conversion, no 4:2:0/4:2:2/NV12/10-bit loss).
- `yuv444_kv16_pack_unpack_exact_803`: equal-length `(Y, U, V=0)` YUV 4:4:4 packing and exact list-level roundtrip.
- `chunk_split_reassemble_exact_803`: exact multi-engine chunk split and reassembly invariance (`k > 0`).
- `detectable_zero_ulp_transport_803`: models NVENC/NVDEC explicitly as an **untrusted transport** (hardware equivalence is NOT axiomatized), admitting decoded chunks iff per-chunk SHA-256 matches and failing closed to cold prefill on any mismatch.

## 2. Information-Theoretic Shannon Ceilings (All 10 `Qwen4-35B-A3B` QSA Layers, `16,384` Tokens)

Measured across all `10` QSA layers (`K` and `V`, `20` tensors, `335.5 MiB` total real `FP16` KV + exact RNE `BF16` cast):

| KV Format | Transform | Mean `H(hi)` (bits/B) | Mean `H(lo)` (bits/B) | Theoretical Shannon Ceiling (`16 / (H_hi + H_lo)`) | Meets `>= 1.50×` Keep Bar? |
|---|---|---:|---:|---:|:---:|
| **`Qwen4` Native `FP16`** | Raw byte-plane split | `5.542` | `7.998` | **`1.182×`** | **NO** |
| `Qwen4` Native `FP16` | Token-axis delta (`t - (t-1)`) | `5.744` | `8.000` | `1.164×` (worse) | **NO** |
| **`Qwen4` `BF16`-cast** | Raw byte-plane split | `2.743` | `7.959` | **`1.495×`** | **NO** (`< 1.50×`) |
| `Qwen4` `BF16`-cast | Token-axis delta (`t - (t-1)`) | `2.924` | `7.992` | `1.466×` (worse) | **NO** |

> **Key physical reason**: In bit-exact floating-point KV (`FP16`: 10 mantissa bits; `BF16`: 7 mantissa bits), the low byte is essentially uniform random noise (`7.96–8.00 bits/byte`, `~1.00×` incompressible), and token-to-token differences across sequential RoPE/attention states *increase* entropy rather than reducing it. Thus even an ideal infinite-order arithmetic coder cannot reach `1.50×` on real `Qwen4-35B-A3B` KV without lossy quantization.

## 3. Real 9th-Gen Blackwell Hardware NVENC 13.0 (`YUV444 + HEVC Lossless`) + NVDEC Measurements

Measured on real `Qwen4-35B-A3B` QSA Layer-4 `16K` `K`/`V` tensors (`16,777,216 B` each, `32 × 512×512` YUV444 frames) and a `4 MiB` uniform random control (`NV_ENC_CAPS_SUPPORT_LOSSLESS_ENCODE = 1`, `NV_ENC_CAPS_SUPPORT_YUV444_ENCODE = 1`):

| Tensor (`16K` QSA L4) | Codec / Layout | Input (MB) | Output (MB) | **Real Ratio** | Encode (GB/s) | Decode (GB/s) | CPU `zlib-6` Split Ref |
|---|---|---:|---:|---:|---:|---:|---:|
| `random_4MB` (control) | NVENC HEVC Lossless `P4` `Y=hi,U=lo,V=0` | `4.19` | `5.64` | **`0.7443×`** (`+34.5%`) | `0.249` | `0.072` | `0.9997×` |
| `Q4_L4_K_FP16` | NVENC HEVC Lossless `P4` `Y=hi,U=lo,V=0` | `16.78` | `20.66` | **`0.8121×`** (`+23.1%`) | `0.321` | `0.201` | `1.1634×` |
| `Q4_L4_K_FP16` | NVENC HEVC Lossless `P1` `Y=hi,U=lo,V=0` | `16.78` | `19.47` | **`0.8615×`** (`+16.1%`) | `0.340` | `0.197` | `1.1634×` |
| `Q4_L4_K_FP16` | NVENC HEVC Lossless `P4` `3-plane packed` | `16.52` | `20.51` | **`0.8053×`** (`+24.2%`) | `0.325` | `0.196` | `1.1634×` |
| `Q4_L4_V_FP16` | NVENC HEVC Lossless `P4` `Y=hi,U=lo,V=0` | `16.78` | `21.47` | **`0.7814×`** (`+28.0%`) | `0.320` | `0.189` | `1.1629×` |
| `Q4_L4_K_BF16` | NVENC HEVC Lossless `P4` `Y=hi,U=lo,V=0` | `16.78` | `18.51` | **`0.9066×`** (`+10.3%`) | `0.361` | `0.190` | `1.4349×` |
| `Q4_L4_K_BF16` | NVENC HEVC Lossless `P1` `Y=hi,U=lo,V=0` | `16.78` | `18.07` | **`0.9285×`** (`+7.7%`) | `0.377` | `0.211` | `1.4349×` |
| `Q4_L4_K_BF16` | NVENC HEVC Lossless `P4` `3-plane packed` | `16.52` | `19.04` | **`0.8672×`** (`+15.3%`) | `0.355` | `0.200` | `1.4349×` |
| `Q4_L4_V_BF16` | NVENC HEVC Lossless `P4` `Y=hi,U=lo,V=0` | `16.78` | `20.48` | **`0.8190×`** (`+22.1%`) | `0.340` | `0.195` | `1.4179×` |

- **Bit-Exactness & Planted-Fault Detection**: NVENC 13.0 → NVDEC `Pixel_Format.YUV444` roundtrip verified **`Y_exact=True, U_exact=True, V_exact=True, SHA256_exact=True`**, and planted 1-bit flip verified **`flip_detected=True`**.
- **Why HEVC Lossless Expands Bit-Exact KV**: HEVC lossless bypasses DCT/quantization and encodes per-block spatial intra/inter residuals via CABAC tuned for smooth natural images. On near-uniform 8-bit mantissa planes (`H_lo ≈ 7.96–8.00 b/B`), spatial prediction residuals + HEVC CU/TU/SAO/slice syntax overhead expand the payload above 8 bits/byte (`0.78×–0.93×`), confirming SplitZip (`arXiv:2605.01708`) and demonstrating that prior `2.7–11.9×` NVENC KV claims rely strictly on lossy integer quantization before video encoding.
- **Driver/SDK Fragility Observed**: Minor userspace/kernel driver skew (`libnvidia-encode.so.595.112.07` vs kernel `595.99.02`) caused `nvEncOpenEncodeSessionEx` to fail with `NV_ENC_ERR_UNSUPPORTED_DEVICE (2)` even while CUDA inference (`libcuda.so.1`) worked normally, independently confirming `#803`'s driver-stability Revert risk.

## 4. Conclusion

Per `#803`'s Ceilings-First Keep-or-Revert criteria (`compression >= 1.50×`), production NVENC lossless KV swap-out is **withdrawn cleanly**. LeanSonic retains:
- Raw `0-ULP` `StreamingDiskEvictor` (`#846`) + Direct-D2H `Q4RECP01` (`#843`) + `#812` warm `kv_bytes` reuse for resting sessions.
- Native Hadamard `--kv nvfp4` (`3.30×` actual resting KV reduction at `> 20 GB/s`, `4/4` 215K NIAH).
- `spec/LeanSonic/Proofs/NvencKvBijection.lean` + `bench_nvenc_kv_ceilings_803` + this receipt as permanent falsification evidence.
