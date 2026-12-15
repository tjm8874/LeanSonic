# Blackwell kernel measurements on four GPUs (historical)

> **INT8 correction.** The original probe used a scale pitch of 40 instead of 4096. Adjacent groups overlapped, and uniform scales masked the error. Keep these records for provenance only. The [corrected measurements and Lean policy](blackwell_kernel_policy_20261215.md) use independent scale groups, nonuniform scale data and a full-output reference. The offline analysis excludes these historical kernel measurements.

For a 16,480-row Qwen3.8 Q4 GEMV, R2 reduced median latency by **9.64–13.09%** on repeated inputs across all four GPUs. With a separate 128 MiB write before each single launch, R2 tied or trailed R1 at that shape. The 64×128 INT8 prefill tile reduced latency by **4.93–10.50%** at M=N=4096, K=2560. All four devices favored the smaller tile in every paired round. These results motivate testing a policy that considers shape and input reuse. Default dispatch remains unchanged.

## Evidence captured on 2026-12-15 UTC

The four runs used LeanSonic kernel inputs from `ae8ddf051c76a26b1444a99102435415069e50eb`, CUDA 13.0.88, target `sm_120a` and Driver API 13020. The source, collector, host executable and three cubin SHA-256 hashes match across all four runs. A preliminary PRO build had different hashes and was excluded. The PRO results below were collected again using the matching binaries. GPU boards, host platforms, driver builds and PCIe links differ.

Each bundle contains a device attribute record, 21 kernel cases across 13 symbols and three copy cases. Each timed case includes 16 raw samples, their median and median absolute deviation. The four GPUs contribute **84 kernel measurements and 12 copy measurements**.

- [NVIDIA RTX PRO 5000 72GB Blackwell](../../evidence/blackwell_rtx_pro_5000_72gb_cc120_drv13020_20261215T170002.v1.json)
- [NVIDIA RTX PRO 4500 Blackwell](../../evidence/blackwell_rtx_pro_4500_32gb_cc120_drv13020_20261215T170007.v1.json)
- [NVIDIA GeForce RTX 5070 Ti](../../evidence/blackwell_rtx_5070_ti_16gb_cc120_drv13020_20261215T155110.v1.json)
- [NVIDIA GeForce RTX 5060 Ti](../../evidence/blackwell_rtx_5060_ti_16gb_cc120_drv13020_20261215T155115.v1.json)

## Four-way comparison

GEMV shapes use batch × rows × depth. GEMMs use M × N × K. Stream-K launches one block per SM, so its grid follows each GPU's SM count. All times are CUDA event medians in microseconds per launch. The two host transfer rates use pinned memory. D2D read + write counts twice the payload. [Lean estimates](../../spec/LeanSonic/Core/Hypotheses.lean) use that convention in decimal MB/s for prediction only.

| Device or transfer | RTX PRO 5000 72GB | RTX PRO 4500 | RTX 5070 Ti | RTX 5060 Ti |
| --- | ---: | ---: | ---: | ---: |
| Driver | 595.112.07 | 595.112.07 | 595.99.02 | 595.99.02 |
| SMs | 110 | 82 | 70 | 36 |
| L2 (MiB) | 96 | 64 | 48 | 32 |
| Max CTAs/SM | 24 | 24 | 24 | 24 |
| Reserved bytes/CTA | 1024 | 1024 | 1024 | 1024 |
| Memory bus (bits) | 384 | 256 | 256 | 128 |
| PCIe after run | Gen 5 ×8 | Gen 5 ×8 | Gen 5 ×16 | Gen 4 ×4 |
| D2D 256 MiB payload (GB/s) | 551.79 | 364.10 | 385.52 | 192.98 |
| D2D 256 MiB read + write (GB/s) | 1103.58 | 728.21 | 771.05 | 385.96 |
| H2D 64 MiB payload (GB/s) | 28.73 | 28.73 | 24.74 | 7.15 |
| D2H 64 MiB payload (GB/s) | 28.57 | 28.64 | 25.18 | 7.15 |

### Repeated inputs

| Kernel and shape (µs per launch) | RTX PRO 5000 72GB | RTX PRO 4500 | RTX 5070 Ti | RTX 5060 Ti |
| --- | ---: | ---: | ---: | ---: |
| `q38_q4_gemv_2560` 1×16480×2560 | 14.31 | 17.41 | 18.06 | 35.75 |
| `q38_q4_gemv_2560_r2` 1×16480×2560 | 12.93 | 15.40 | 15.99 | 31.07 |
| `q38_q4_gemv_2560_b2` 2×16480×2560 | 20.03 | 24.30 | 26.36 | 51.95 |
| `q38_q4_gemv_2560_b4` 4×16480×2560 | 36.56 | 45.12 | 48.48 | 97.73 |
| `q38_prefill_i8_gemm_128` 4096×4096×2560 | 352.54 | 424.23 | 459.17 | 945.76 |
| `q38_prefill_i8_gemm_64x128` 4096×4096×2560 | 315.54 | 403.32 | 422.25 | 865.39 |
| `q4_pf_bf16_gemm_tc_128x128` 4096×4096×4096 | 613.63 | 756.58 | 1394.04 | 3953.40 |
| `q4_pf_nvfp4_streamk_gemm` 4096×4096×4096 | 277.34 | 333.85 | 365.17 | 744.84 |
| `q4_mtp_rmsnorm` 256×2048 | 2.94 | 3.09 | 3.02 | 5.49 |
| `q4_mtp_fuse_hc` 256×4×2048 | 9.00 | 8.52 | 8.54 | 14.02 |
| `q4_mtp_embed_f32` 256×2048 | 2.92 | 2.78 | 2.80 | 3.49 |
| `ink2_quant_mxfp8_b` 1024×2304 | 10.02 | 9.47 | 9.70 | 18.87 |
| `ink2_quant_q8_16_2t_b` 1024×2304 | 36.90 | 34.83 | 35.28 | 46.43 |

### Single launch after a separate 128 MiB write

| Kernel and shape (µs per launch) | RTX PRO 5000 72GB | RTX PRO 4500 | RTX 5070 Ti | RTX 5060 Ti |
| --- | ---: | ---: | ---: | ---: |
| `q38_q4_gemv_2560` 1×4096×2560 | 12.29 | 16.38 | 14.34 | 22.53 |
| `q38_q4_gemv_2560_r2` 1×4096×2560 | 12.29 | 16.38 | 14.34 | 22.53 |
| `q38_q4_gemv_2560` 1×8192×2560 | 18.43 | 26.62 | 22.53 | 38.93 |
| `q38_q4_gemv_2560_r2` 1×8192×2560 | 18.43 | 26.62 | 22.53 | 40.96 |
| `q38_q4_gemv_2560` 1×16480×2560 | 30.72 | 43.01 | 40.96 | 75.78 |
| `q38_q4_gemv_2560_r2` 1×16480×2560 | 30.72 | 43.01 | 43.01 | 75.81 |
| `q38_q4_gemv_2560` 1×32768×2560 | 53.25 | 79.87 | 77.82 | 144.38 |
| `q38_q4_gemv_2560_r2` 1×32768×2560 | 55.30 | 79.87 | 79.87 | 145.41 |

### Median latency reduction and paired wins

| B relative to A | RTX PRO 5000 72GB | RTX PRO 4500 | RTX 5070 Ti | RTX 5060 Ti |
| --- | ---: | ---: | ---: | ---: |
| R2 vs R1, 16480 rows, repeated | +9.64% (8/8) | +11.52% (8/8) | +11.44% (8/8) | +13.09% (8/8) |
| R2 vs R1, 4096 rows, after write | +0.00% (1/8) | +0.00% (5/8) | +0.00% (3/8) | +0.00% (2/8) |
| R2 vs R1, 8192 rows, after write | +0.00% (2/8) | +0.00% (1/8) | +0.00% (1/8) | -5.22% (1/8) |
| R2 vs R1, 16480 rows, after write | +0.00% (2/8) | +0.00% (4/8) | -5.00% (2/8) | -0.04% (2/8) |
| R2 vs R1, 32768 rows, after write | -3.85% (0/8) | +0.00% (0/8) | -2.63% (1/8) | -0.71% (0/8) |
| INT8 64×128 vs 128×128 | +10.50% (8/8) | +4.93% (8/8) | +8.04% (8/8) | +8.50% (8/8) |

The percentages use `100 × (1 − median(B) / median(A))`. A win requires the sum of B's two times in a round to be strictly lower than A's. Ties count as zero wins. The 128 MiB write precedes the start event. This protocol uses one launch per sample while the repeated-input protocol averages ten. Several single-launch samples tie or fall on discrete time steps. Cache residency was not measured, so these runs cannot isolate the effect of eviction.

## Protocol and limits

- The collector takes a nonblocking per-device lock and selects a single GPU by UUID. It stores no UUID. It discards one complete pass, then performs an output check and 12 warmup launches per kernel before recording CUDA events. Copies use three warmups and one copy per sample.
- The R1/R2 and INT8 pairs use eight ABBA rounds. The remaining kernels run independently.
- Deterministic, uniform inputs allow full output checks against analytic expectations, including both Inkling quantization planes and scales. RMSNorm uses absolute tolerance 1e-5. Other checks require exact equality. This smoke test gives no guarantee about nonuniform model inputs, model parity or end-to-end token throughput.
- Compute Sanitizer memcheck with 65536 bytes of padding reported zero errors on all four devices. NCU access checks returned `ERR_NVGPUCTRPERM`. Observed DRAM bytes remain null. Timings exclude profiling and verification.
- The binary SASS audit passed on both Qwen4 and Inkling2. All six measured Qwen3.8 functions passed the scoped audit. The full Qwen3.8 cubin failed the call check with two `CALL.REL.NOINC` instructions each in `q38_loop_sh_swiglu_f32` and `q38_loop_grouped_rmsnorm_entry_f32`. The same two functions failed after recompiling with the standard Gate 2b flags without line information. Neither was launched. The odd-UR LDGSTS audit passed on all three cubins.
- The per-kernel occupancy field is the CUDA API maximum for the launch configuration. Achieved occupancy is unknown. The 24-block limit applies to the four queried devices. No new global hardware axiom follows from this comparison.

## Reproduction

The checked-in [collector](../../tools/blackwell_evidence/collect.py) and [driver client](../../tools/blackwell_evidence/probe.cpp) now reproduce the corrected protocol on Linux with Python 3.10+, g++, a compatible NVIDIA driver and nvcc on PATH. Check indices with `nvidia-smi` first. The collector expects a clean kernel tree and records its Git revision and source hashes. The optional diagnostics require Compute Sanitizer and test NCU access if available.

Run the command for each host separately. Use the same absolute checkout and toolkit paths for both builds because `-lineinfo` includes paths. The [comparison tool](../../tools/blackwell_evidence/compare.py) refuses mixed binary hashes, mismatched cases or inconsistent launch settings. Retain a single matching build across hosts when paths differ.

```sh
python3 -B tools/blackwell_evidence/collect.py \
  --device '1=RTX PRO 5000' --device '0=RTX PRO 4500' \
  --out /tmp/blackwell-results --diagnostics
python3 -B tools/blackwell_evidence/collect.py \
  --device '0=RTX 5070 Ti' --device '1=RTX 5060 Ti' \
  --out /tmp/blackwell-results --diagnostics
```

To reproduce the tables from the checked-in bundles without GPU access, run the following from the repository root.

```sh
python3 -B tools/blackwell_evidence/compare.py \
  evidence/blackwell_rtx_pro_5000_*_20261215T*.v1.json \
  evidence/blackwell_rtx_pro_4500_*_20261215T*.v1.json \
  evidence/blackwell_rtx_5070_ti_*_20261215T*.v1.json \
  evidence/blackwell_rtx_5060_ti_*_20261215T*.v1.json
python3 -B -m unittest discover -s tools/blackwell_evidence
```
