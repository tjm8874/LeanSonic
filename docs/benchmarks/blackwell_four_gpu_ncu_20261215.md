# Blackwell kernel profiles on four GPUs, 2026-12-15

Across all four GPUs, a 1×16480×2560 Q4 GEMV read **0–0.863 MiB** from DRAM on repeated inputs and **25.166–25.182 MiB** after writing 128 MiB to a separate buffer. Long scoreboard stalls increased from 15.68–20.61% to 64.37–74.99%. In the independent [CUDA event measurements](blackwell_kernel_policy_20261215.md), R2 reduced repeated-input median latency by 9.37–13.45% and tied or trailed R1 after the write. Keep these input protocols separate when selecting a variant.

The largest device difference for repeated INT8 prefill was on the RTX PRO 5000. The two tiles read 3,840 and 15,104 bytes from DRAM, respectively, while the other GPUs read 10.637–11.419 MiB per launch. The 64×128 tile had a higher L2 hit rate and a lower median time on every device. Establishing the cause would require more captures with varying input reuse. The [offline Lean policy](blackwell_kernel_policy_20261215.md#counter-checks-in-lean) now uses the L2 comparison to corroborate an INT8 timing win.

## Coverage and interpretation

| GPU and raw profiles | Driver | Cases | L2 rates excluded |
|---|---|---:|---:|
| [RTX PRO 5000 72GB](../../evidence/ncu_blackwell_rtx_pro_5000_72gb_cc120_drv13020_20261215T171356.v1.json) | 595.112.07 | 21 | 4 |
| [RTX PRO 4500](../../evidence/ncu_blackwell_rtx_pro_4500_32gb_cc120_drv13020_20261215T171353.v1.json) | 595.112.07 | 21 | 3 |
| [RTX 5070 Ti](../../evidence/ncu_blackwell_rtx_5070_ti_16gb_cc120_drv13020_20261215T171342.v1.json) | 595.99.02 | 21 | 4 |
| [RTX 5060 Ti 16GB](../../evidence/ncu_blackwell_rtx_5060_ti_16gb_cc120_drv13020_20261215T171347.v1.json) | 595.99.02 | 21 | 4 |

Each GPU ran 13 kernel symbols with repeated inputs and eight additional Q4 cases after a separate 128 MiB write. The [collector](../../tools/blackwell_evidence/profile_ncu.py) used the same Nsight Compute 2025.3.1.0 application replay settings, host executable and three cubins as in the [GeForce capture](blackwell_geforce_ncu_20261215.md). The PRO host required elevated access for the profiler. Driver builds and host platforms differ. Stream-K uses one block per SM.

Each profile describes one logical kernel launch across replay passes. The times below come from 16 separate CUDA event samples per case. The [comparison tool](../../tools/blackwell_evidence/compare_ncu.py) checks build hashes, timing protocol, profiler version and options, then joins each launch by evidence ID, symbol, shape, write size and invocation. The timestamp in the filename identifies the timing bundle. See `capturedUtc` for the profiling start time.

A dash marks an L2 hit rate above 100%. The JSON retains each reported value in `rejectedRatios` and stores the hit and miss counts separately. DRAM values below 0.0005 MiB round to 0.000. The CSV export includes exact bytes, all 14 warp stall metrics, active warps, L2 counts and rates, timing median and median absolute deviation, and both evidence IDs.

## Reproduce the tables and export all 20 counters

Run from the repository root in Bash. The input order determines the column order.

```bash
profiles=(evidence/ncu_blackwell_rtx_{pro_5000,pro_4500,5070,5060}_*_20261215T*.v1.json)
python3 -B tools/blackwell_evidence/compare_ncu.py "${profiles[@]}"
python3 -B tools/blackwell_evidence/compare_ncu.py --csv "${profiles[@]}" > profiles.csv
```

## CUDA event median (µs)

| Kernel · shape · protocol | RTX PRO 5000 72GB | RTX PRO 4500 | RTX 5070 Ti | RTX 5060 Ti |
| --- | ---: | ---: | ---: | ---: |
| `q38_q4_gemv_2560` 1×16480×2560 · repeated | 14.139 | 17.379 | 18.046 | 35.794 |
| `q38_q4_gemv_2560_r2` 1×16480×2560 · repeated | 12.814 | 15.402 | 16.008 | 30.978 |
| `q38_q4_gemv_2560_b2` 2×16480×2560 · repeated | 19.978 | 24.502 | 26.354 | 52.133 |
| `q38_q4_gemv_2560_b4` 4×16480×2560 · repeated | 36.426 | 45.002 | 48.493 | 97.768 |
| `q38_prefill_i8_gemm_128` 4096×4096×2560 · repeated | 350.838 | 421.389 | 458.602 | 945.890 |
| `q38_prefill_i8_gemm_64x128` 4096×4096×2560 · repeated | 312.544 | 400.595 | 422.368 | 865.766 |
| `q4_pf_bf16_gemm_tc_128x128` 4096×4096×4096 · repeated | 610.970 | 753.267 | 1394.165 | 3958.311 |
| `q4_pf_nvfp4_streamk_gemm` 4096×4096×4096 · repeated | 275.390 | 331.706 | 365.165 | 745.008 |
| `q4_mtp_rmsnorm` 256×2048 · repeated | 2.902 | 3.027 | 3.019 | 5.621 |
| `q4_mtp_fuse_hc` 256×4×2048 · repeated | 9.011 | 8.437 | 8.541 | 13.987 |
| `q4_mtp_embed_f32` 256×2048 · repeated | 2.987 | 2.810 | 2.802 | 3.488 |
| `ink2_quant_mxfp8_b` 1024×2304 · repeated | 9.952 | 9.458 | 9.686 | 18.819 |
| `ink2_quant_q8_16_2t_b` 1024×2304 · repeated | 36.573 | 34.630 | 35.261 | 46.333 |
| `q38_q4_gemv_2560` 1×4096×2560 · after write | 12.288 | 16.064 | 14.336 | 22.528 |
| `q38_q4_gemv_2560_r2` 1×4096×2560 · after write | 12.288 | 14.336 | 14.336 | 22.528 |
| `q38_q4_gemv_2560` 1×8192×2560 · after write | 18.432 | 24.576 | 22.528 | 38.912 |
| `q38_q4_gemv_2560_r2` 1×8192×2560 · after write | 18.432 | 24.576 | 23.552 | 40.928 |
| `q38_q4_gemv_2560` 1×16480×2560 · after write | 30.720 | 40.960 | 40.960 | 75.776 |
| `q38_q4_gemv_2560_r2` 1×16480×2560 · after write | 30.720 | 42.688 | 43.008 | 75.808 |
| `q38_q4_gemv_2560` 1×32768×2560 · after write | 54.112 | 77.504 | 77.824 | 145.408 |
| `q38_q4_gemv_2560_r2` 1×32768×2560 · after write | 55.296 | 79.872 | 79.872 | 145.440 |

## DRAM read (MiB)

| Kernel · shape · protocol | RTX PRO 5000 72GB | RTX PRO 4500 | RTX 5070 Ti | RTX 5060 Ti |
| --- | ---: | ---: | ---: | ---: |
| `q38_q4_gemv_2560` 1×16480×2560 · repeated | 0.000 | 0.000 | 0.000 | 0.863 |
| `q38_q4_gemv_2560_r2` 1×16480×2560 · repeated | 0.000 | 0.000 | 0.000 | 0.017 |
| `q38_q4_gemv_2560_b2` 2×16480×2560 · repeated | 0.000 | 0.000 | 0.000 | 0.225 |
| `q38_q4_gemv_2560_b4` 4×16480×2560 · repeated | 0.000 | 0.000 | 0.000 | 0.060 |
| `q38_prefill_i8_gemm_128` 4096×4096×2560 · repeated | 0.004 | 10.763 | 10.641 | 10.857 |
| `q38_prefill_i8_gemm_64x128` 4096×4096×2560 · repeated | 0.014 | 10.637 | 10.746 | 11.419 |
| `q4_pf_bf16_gemm_tc_128x128` 4096×4096×4096 · repeated | 32.009 | 32.219 | 37.213 | 598.606 |
| `q4_pf_nvfp4_streamk_gemm` 4096×4096×4096 · repeated | 0.032 | 6.059 | 9.369 | 10.537 |
| `q4_mtp_rmsnorm` 256×2048 · repeated | 0.000 | 0.000 | 0.000 | 0.004 |
| `q4_mtp_fuse_hc` 256×4×2048 · repeated | 0.000 | 0.000 | 0.000 | 0.000 |
| `q4_mtp_embed_f32` 256×2048 · repeated | 0.000 | 0.000 | 0.000 | 0.000 |
| `ink2_quant_mxfp8_b` 1024×2304 · repeated | 0.000 | 0.000 | 0.000 | 0.000 |
| `ink2_quant_q8_16_2t_b` 1024×2304 · repeated | 0.000 | 0.000 | 0.000 | 0.000 |
| `q38_q4_gemv_2560` 1×4096×2560 · after write | 6.268 | 6.268 | 6.268 | 6.270 |
| `q38_q4_gemv_2560_r2` 1×4096×2560 · after write | 6.271 | 6.271 | 6.271 | 6.272 |
| `q38_q4_gemv_2560` 1×8192×2560 · after write | 12.519 | 12.519 | 12.519 | 12.521 |
| `q38_q4_gemv_2560_r2` 1×8192×2560 · after write | 12.521 | 12.522 | 12.522 | 12.523 |
| `q38_q4_gemv_2560` 1×16480×2560 · after write | 25.166 | 25.167 | 25.168 | 25.170 |
| `q38_q4_gemv_2560_r2` 1×16480×2560 · after write | 25.182 | 25.169 | 25.170 | 25.170 |
| `q38_q4_gemv_2560` 1×32768×2560 · after write | 50.023 | 50.024 | 50.026 | 50.030 |
| `q38_q4_gemv_2560_r2` 1×32768×2560 · after write | 50.024 | 50.026 | 50.027 | 50.141 |

## DRAM write (MiB)

| Kernel · shape · protocol | RTX PRO 5000 72GB | RTX PRO 4500 | RTX 5070 Ti | RTX 5060 Ti |
| --- | ---: | ---: | ---: | ---: |
| `q38_q4_gemv_2560` 1×16480×2560 · repeated | 0.214 | 0.087 | 0.306 | 1.926 |
| `q38_q4_gemv_2560_r2` 1×16480×2560 · repeated | 0.002 | 0.046 | 0.013 | 0.121 |
| `q38_q4_gemv_2560_b2` 2×16480×2560 · repeated | 0.001 | 0.145 | 0.297 | 0.352 |
| `q38_q4_gemv_2560_b4` 4×16480×2560 · repeated | 0.003 | 0.045 | 0.019 | 0.192 |
| `q38_prefill_i8_gemm_128` 4096×4096×2560 · repeated | 61.969 | 61.879 | 61.736 | 63.238 |
| `q38_prefill_i8_gemm_64x128` 4096×4096×2560 · repeated | 65.655 | 65.857 | 65.416 | 64.741 |
| `q4_pf_bf16_gemm_tc_128x128` 4096×4096×4096 · repeated | 63.580 | 63.101 | 63.303 | 64.215 |
| `q4_pf_nvfp4_streamk_gemm` 4096×4096×4096 · repeated | 63.455 | 63.067 | 63.219 | 63.713 |
| `q4_mtp_rmsnorm` 256×2048 · repeated | 0.003 | 0.041 | 0.196 | 0.276 |
| `q4_mtp_fuse_hc` 256×4×2048 · repeated | 0.000 | 0.047 | 0.061 | 0.074 |
| `q4_mtp_embed_f32` 256×2048 · repeated | 0.000 | 0.007 | 0.010 | 0.022 |
| `ink2_quant_mxfp8_b` 1024×2304 · repeated | 0.000 | 0.000 | 0.000 | 0.016 |
| `ink2_quant_q8_16_2t_b` 1024×2304 · repeated | 0.017 | 0.012 | 0.016 | 0.021 |
| `q38_q4_gemv_2560` 1×4096×2560 · after write | 2.683 | 2.457 | 2.161 | 0.977 |
| `q38_q4_gemv_2560_r2` 1×4096×2560 · after write | 3.932 | 2.204 | 2.196 | 1.538 |
| `q38_q4_gemv_2560` 1×8192×2560 · after write | 3.566 | 2.063 | 2.221 | 1.438 |
| `q38_q4_gemv_2560_r2` 1×8192×2560 · after write | 3.935 | 3.461 | 2.871 | 2.063 |
| `q38_q4_gemv_2560` 1×16480×2560 · after write | 4.065 | 2.758 | 2.827 | 1.934 |
| `q38_q4_gemv_2560_r2` 1×16480×2560 · after write | 6.537 | 3.956 | 5.057 | 3.520 |
| `q38_q4_gemv_2560` 1×32768×2560 · after write | 5.937 | 5.994 | 4.196 | 2.487 |
| `q38_q4_gemv_2560_r2` 1×32768×2560 · after write | 7.906 | 7.137 | 8.627 | 6.503 |

## L2 sector hit rate (%)

| Kernel · shape · protocol | RTX PRO 5000 72GB | RTX PRO 4500 | RTX 5070 Ti | RTX 5060 Ti |
| --- | ---: | ---: | ---: | ---: |
| `q38_q4_gemv_2560` 1×16480×2560 · repeated | — | — | — | 97.68 |
| `q38_q4_gemv_2560_r2` 1×16480×2560 · repeated | — | 99.99 | 99.99 | — |
| `q38_q4_gemv_2560_b2` 2×16480×2560 · repeated | — | 99.92 | — | 99.13 |
| `q38_q4_gemv_2560_b4` 4×16480×2560 · repeated | 99.92 | 100.00 | 99.98 | 99.86 |
| `q38_prefill_i8_gemm_128` 4096×4096×2560 · repeated | 91.38 | 89.98 | 89.96 | 89.92 |
| `q38_prefill_i8_gemm_64x128` 4096×4096×2560 · repeated | 98.52 | 97.54 | 97.55 | 97.57 |
| `q4_pf_bf16_gemm_tc_128x128` 4096×4096×4096 · repeated | 95.45 | 95.41 | 95.18 | 68.63 |
| `q4_pf_nvfp4_streamk_gemm` 4096×4096×4096 · repeated | — | 89.11 | 88.63 | 88.39 |
| `q4_mtp_rmsnorm` 256×2048 · repeated | 99.97 | — | — | — |
| `q4_mtp_fuse_hc` 256×4×2048 · repeated | 100.00 | 99.96 | 99.82 | 99.91 |
| `q4_mtp_embed_f32` 256×2048 · repeated | 99.91 | — | — | — |
| `ink2_quant_mxfp8_b` 1024×2304 · repeated | 99.99 | 99.85 | 99.99 | — |
| `ink2_quant_q8_16_2t_b` 1024×2304 · repeated | 99.99 | 100.00 | 99.98 | 100.00 |
| `q38_q4_gemv_2560` 1×4096×2560 · after write | 17.62 | 15.67 | 20.41 | 27.91 |
| `q38_q4_gemv_2560_r2` 1×4096×2560 · after write | 17.30 | 13.38 | 11.54 | 11.93 |
| `q38_q4_gemv_2560` 1×8192×2560 · after write | 21.70 | 27.16 | 28.39 | 33.70 |
| `q38_q4_gemv_2560_r2` 1×8192×2560 · after write | 9.90 | 12.30 | 12.21 | 15.58 |
| `q38_q4_gemv_2560` 1×16480×2560 · after write | 30.49 | 33.97 | 32.83 | 35.89 |
| `q38_q4_gemv_2560_r2` 1×16480×2560 · after write | 13.63 | 15.44 | 16.59 | 21.65 |
| `q38_q4_gemv_2560` 1×32768×2560 · after write | 33.81 | 34.88 | 36.00 | 37.95 |
| `q38_q4_gemv_2560_r2` 1×32768×2560 · after write | 18.75 | 19.86 | 22.23 | 24.13 |

## Active warps (% of peak)

| Kernel · shape · protocol | RTX PRO 5000 72GB | RTX PRO 4500 | RTX 5070 Ti | RTX 5060 Ti |
| --- | ---: | ---: | ---: | ---: |
| `q38_q4_gemv_2560` 1×16480×2560 · repeated | 83.97 | 86.27 | 87.07 | 89.60 |
| `q38_q4_gemv_2560_r2` 1×16480×2560 · repeated | 66.85 | 69.38 | 70.43 | 74.93 |
| `q38_q4_gemv_2560_b2` 2×16480×2560 · repeated | 31.68 | 31.65 | 31.66 | 31.65 |
| `q38_q4_gemv_2560_b4` 4×16480×2560 · repeated | 60.87 | 62.79 | 62.38 | 64.16 |
| `q38_prefill_i8_gemm_128` 4096×4096×2560 · repeated | 33.25 | 33.25 | 33.24 | 33.26 |
| `q38_prefill_i8_gemm_64x128` 4096×4096×2560 · repeated | 32.46 | 32.64 | 32.72 | 32.95 |
| `q4_pf_bf16_gemm_tc_128x128` 4096×4096×4096 · repeated | 31.69 | 32.09 | 32.21 | 32.94 |
| `q4_pf_nvfp4_streamk_gemm` 4096×4096×4096 · repeated | 16.66 | 16.66 | 16.66 | 16.67 |
| `q4_mtp_rmsnorm` 256×2048 · repeated | 37.32 | 49.30 | 56.26 | 76.96 |
| `q4_mtp_fuse_hc` 256×4×2048 · repeated | 36.55 | 47.00 | 53.43 | 63.69 |
| `q4_mtp_embed_f32` 256×2048 · repeated | 37.87 | 39.79 | 39.31 | 53.42 |
| `ink2_quant_mxfp8_b` 1024×2304 · repeated | 14.57 | 19.34 | 25.41 | 32.20 |
| `ink2_quant_q8_16_2t_b` 1024×2304 · repeated | 12.50 | 13.20 | 13.62 | 17.95 |
| `q38_q4_gemv_2560` 1×4096×2560 · after write | 66.44 | 83.95 | 77.62 | 84.28 |
| `q38_q4_gemv_2560_r2` 1×4096×2560 · after write | 35.80 | 47.21 | 55.88 | 66.11 |
| `q38_q4_gemv_2560` 1×8192×2560 · after write | 78.59 | 85.12 | 83.04 | 87.22 |
| `q38_q4_gemv_2560_r2` 1×8192×2560 · after write | 70.89 | 67.78 | 65.59 | 74.35 |
| `q38_q4_gemv_2560` 1×16480×2560 · after write | 85.15 | 86.60 | 86.39 | 88.13 |
| `q38_q4_gemv_2560_r2` 1×16480×2560 · after write | 72.04 | 71.98 | 72.84 | 74.03 |
| `q38_q4_gemv_2560` 1×32768×2560 · after write | 87.32 | 88.17 | 85.89 | 89.10 |
| `q38_q4_gemv_2560_r2` 1×32768×2560 · after write | 73.01 | 74.93 | 73.01 | 74.27 |

## Long scoreboard stalls (%)

| Kernel · shape · protocol | RTX PRO 5000 72GB | RTX PRO 4500 | RTX 5070 Ti | RTX 5060 Ti |
| --- | ---: | ---: | ---: | ---: |
| `q38_q4_gemv_2560` 1×16480×2560 · repeated | 19.56 | 19.29 | 18.95 | 17.05 |
| `q38_q4_gemv_2560_r2` 1×16480×2560 · repeated | 17.95 | 19.62 | 20.61 | 15.68 |
| `q38_q4_gemv_2560_b2` 2×16480×2560 · repeated | 17.76 | 17.11 | 17.15 | 15.09 |
| `q38_q4_gemv_2560_b4` 4×16480×2560 · repeated | 9.02 | 7.69 | 9.39 | 7.16 |
| `q38_prefill_i8_gemm_128` 4096×4096×2560 · repeated | 3.11 | 3.09 | 3.25 | 2.67 |
| `q38_prefill_i8_gemm_64x128` 4096×4096×2560 · repeated | 4.89 | 5.10 | 5.09 | 4.77 |
| `q4_pf_bf16_gemm_tc_128x128` 4096×4096×4096 · repeated | 2.66 | 2.49 | 1.06 | 29.93 |
| `q4_pf_nvfp4_streamk_gemm` 4096×4096×4096 · repeated | 6.19 | 6.94 | 7.86 | 5.43 |
| `q4_mtp_rmsnorm` 256×2048 · repeated | 63.47 | 64.70 | 67.84 | 56.06 |
| `q4_mtp_fuse_hc` 256×4×2048 · repeated | 64.32 | 63.84 | 64.87 | 62.08 |
| `q4_mtp_embed_f32` 256×2048 · repeated | 43.57 | 38.30 | 35.15 | 26.45 |
| `ink2_quant_mxfp8_b` 1024×2304 · repeated | 42.09 | 41.12 | 41.37 | 37.52 |
| `ink2_quant_q8_16_2t_b` 1024×2304 · repeated | 31.74 | 31.54 | 32.12 | 29.83 |
| `q38_q4_gemv_2560` 1×4096×2560 · after write | 74.45 | 62.72 | 60.46 | 63.60 |
| `q38_q4_gemv_2560_r2` 1×4096×2560 · after write | 79.48 | 85.59 | 78.64 | 70.85 |
| `q38_q4_gemv_2560` 1×8192×2560 · after write | 64.58 | 64.87 | 64.35 | 64.13 |
| `q38_q4_gemv_2560_r2` 1×8192×2560 · after write | 70.19 | 72.12 | 71.58 | 71.42 |
| `q38_q4_gemv_2560` 1×16480×2560 · after write | 64.85 | 67.19 | 65.93 | 64.37 |
| `q38_q4_gemv_2560_r2` 1×16480×2560 · after write | 68.61 | 70.83 | 73.50 | 74.99 |
| `q38_q4_gemv_2560` 1×32768×2560 · after write | 65.48 | 69.06 | 68.06 | 65.14 |
| `q38_q4_gemv_2560_r2` 1×32768×2560 · after write | 72.12 | 75.51 | 75.78 | 75.66 |
