# GeForce Blackwell counter profiles, 2026-12-15

Each device has 13 repeated-input cases and eight Q4 GEMV cases after a 128 MiB write. The [offline analysis](blackwell_kernel_policy_20261215.md) still uses CUDA event timings. These profiles provide additional evidence for the two GeForce devices only.

## What changed with the input protocol

For 1×16480×2560 Q4 GEMV, both variants on both devices read about 25.17 MiB from DRAM after a write to a separate buffer. With repeated inputs, the RTX 5070 Ti reported zero bytes for both variants and the RTX 5060 Ti reported 0.863 MiB for R1 and 0.017 MiB for R2. The long scoreboard metric rose from 15.68–20.61% to 64.37–74.99% across those four comparisons. This supports keeping the protocols separate. One profiled launch cannot establish how often the inputs will be reused in inference or which variant will be faster.

## Measurement and validation

The [collector](../../tools/blackwell_evidence/profile_ncu.py) ran as an unprivileged user with Nsight Compute 2025.3.1.0 and driver 595.99.02. It verified the SHA-256 digests of the [probe](../../tools/blackwell_evidence/probe.cpp) executable and all three cubins against the corrected timing records. Each sample links to its original timing case via `sourceEvidenceId`. The filename identifies the source bundle and `capturedUtc` records the start of profiling.

Application replay preserved the probe's launch sequence with profiler clock and cache controls disabled. We selected one logical launch per case, the first timed invocation after verification and 12 warmups. Per-symbol indices were 14 for repeated inputs and 187, 216, 245 and 274 for the four after-write row counts in ascending order. The collector checked the kernel name, compute capability, grid, block and counter units.

The tables show DRAM traffic per profiled launch rounded to 0.001 MiB, L2 sector hit rate, active warps relative to peak during active cycles and long scoreboard stalls per active warp. Small nonzero byte counts can round to zero. The JSON files include byte and sector counts and all 14 selected warp stall metrics. Eight L2 hit rates exceeded 100% (four per device). A dash marks those cells. The corresponding JSON value is `null` and `rejectedRatios` preserves the reported number. We retained the separate hit and miss counts without substituting a derived ratio.

## Repeating a capture

Use the physical GPU indices for the host, with `ncu` on PATH and access to performance counters. Set `BUILD` to a directory containing the matching probe and cubins and `RESULTS` to a fresh output directory. The collector rejects mismatched binaries, including rebuilds with different embedded source paths.

```sh
python3 -B tools/blackwell_evidence/profile_ncu.py --index 0 --reference evidence/strided_blackwell_rtx_5070_ti_16gb_cc120_drv13020_20261215T171342.v1.json --folder "$BUILD" --out "$RESULTS"
python3 -B tools/blackwell_evidence/profile_ncu.py --index 1 --reference evidence/strided_blackwell_rtx_5060_ti_16gb_cc120_drv13020_20261215T171347.v1.json --folder "$BUILD" --out "$RESULTS"
```

## RTX 5070 Ti

[Nsight Compute records](../../evidence/ncu_blackwell_rtx_5070_ti_16gb_cc120_drv13020_20261215T171342.v1.json) · [CUDA event measurements](../../evidence/strided_blackwell_rtx_5070_ti_16gb_cc120_drv13020_20261215T171342.v1.json)

| Kernel | Shape | Input protocol | DRAM read (MiB) | DRAM write (MiB) | L2 sector hits (%) | Active warps (% of peak) | Long scoreboard (%) |
|---|---|---|---:|---:|---:|---:|---:|
| `q38_q4_gemv_2560` | 1×16480×2560 | repeated | 0.000 | 0.306 | — | 87.07 | 18.95 |
| `q38_q4_gemv_2560_r2` | 1×16480×2560 | repeated | 0.000 | 0.013 | 99.99 | 70.43 | 20.61 |
| `q38_q4_gemv_2560_b2` | 2×16480×2560 | repeated | 0.000 | 0.297 | — | 31.66 | 17.15 |
| `q38_q4_gemv_2560_b4` | 4×16480×2560 | repeated | 0.000 | 0.019 | 99.98 | 62.38 | 9.39 |
| `q38_prefill_i8_gemm_128` | 4096×4096×2560 | repeated | 10.641 | 61.736 | 89.96 | 33.24 | 3.25 |
| `q38_prefill_i8_gemm_64x128` | 4096×4096×2560 | repeated | 10.746 | 65.416 | 97.55 | 32.72 | 5.09 |
| `q4_pf_bf16_gemm_tc_128x128` | 4096×4096×4096 | repeated | 37.213 | 63.303 | 95.18 | 32.21 | 1.06 |
| `q4_pf_nvfp4_streamk_gemm` | 4096×4096×4096 | repeated | 9.369 | 63.219 | 88.63 | 16.66 | 7.86 |
| `q4_mtp_rmsnorm` | 256×2048 | repeated | 0.000 | 0.196 | — | 56.26 | 67.84 |
| `q4_mtp_fuse_hc` | 256×4×2048 | repeated | 0.000 | 0.061 | 99.82 | 53.43 | 64.87 |
| `q4_mtp_embed_f32` | 256×2048 | repeated | 0.000 | 0.010 | — | 39.31 | 35.15 |
| `ink2_quant_mxfp8_b` | 1024×2304 | repeated | 0.000 | 0.000 | 99.99 | 25.41 | 41.37 |
| `ink2_quant_q8_16_2t_b` | 1024×2304 | repeated | 0.000 | 0.016 | 99.98 | 13.62 | 32.12 |
| `q38_q4_gemv_2560` | 1×4096×2560 | after 128 MiB write | 6.268 | 2.161 | 20.41 | 77.62 | 60.46 |
| `q38_q4_gemv_2560_r2` | 1×4096×2560 | after 128 MiB write | 6.271 | 2.196 | 11.54 | 55.88 | 78.64 |
| `q38_q4_gemv_2560` | 1×8192×2560 | after 128 MiB write | 12.519 | 2.221 | 28.39 | 83.04 | 64.35 |
| `q38_q4_gemv_2560_r2` | 1×8192×2560 | after 128 MiB write | 12.522 | 2.871 | 12.21 | 65.59 | 71.58 |
| `q38_q4_gemv_2560` | 1×16480×2560 | after 128 MiB write | 25.168 | 2.827 | 32.83 | 86.39 | 65.93 |
| `q38_q4_gemv_2560_r2` | 1×16480×2560 | after 128 MiB write | 25.170 | 5.057 | 16.59 | 72.84 | 73.5 |
| `q38_q4_gemv_2560` | 1×32768×2560 | after 128 MiB write | 50.026 | 4.196 | 36.0 | 85.89 | 68.06 |
| `q38_q4_gemv_2560_r2` | 1×32768×2560 | after 128 MiB write | 50.027 | 8.627 | 22.23 | 73.01 | 75.78 |

## RTX 5060 Ti

[Nsight Compute records](../../evidence/ncu_blackwell_rtx_5060_ti_16gb_cc120_drv13020_20261215T171347.v1.json) · [CUDA event measurements](../../evidence/strided_blackwell_rtx_5060_ti_16gb_cc120_drv13020_20261215T171347.v1.json)

| Kernel | Shape | Input protocol | DRAM read (MiB) | DRAM write (MiB) | L2 sector hits (%) | Active warps (% of peak) | Long scoreboard (%) |
|---|---|---|---:|---:|---:|---:|---:|
| `q38_q4_gemv_2560` | 1×16480×2560 | repeated | 0.863 | 1.926 | 97.68 | 89.6 | 17.05 |
| `q38_q4_gemv_2560_r2` | 1×16480×2560 | repeated | 0.017 | 0.121 | — | 74.93 | 15.68 |
| `q38_q4_gemv_2560_b2` | 2×16480×2560 | repeated | 0.225 | 0.352 | 99.13 | 31.65 | 15.09 |
| `q38_q4_gemv_2560_b4` | 4×16480×2560 | repeated | 0.060 | 0.192 | 99.86 | 64.16 | 7.16 |
| `q38_prefill_i8_gemm_128` | 4096×4096×2560 | repeated | 10.857 | 63.238 | 89.92 | 33.26 | 2.67 |
| `q38_prefill_i8_gemm_64x128` | 4096×4096×2560 | repeated | 11.419 | 64.741 | 97.57 | 32.95 | 4.77 |
| `q4_pf_bf16_gemm_tc_128x128` | 4096×4096×4096 | repeated | 598.606 | 64.215 | 68.63 | 32.94 | 29.93 |
| `q4_pf_nvfp4_streamk_gemm` | 4096×4096×4096 | repeated | 10.537 | 63.713 | 88.39 | 16.67 | 5.43 |
| `q4_mtp_rmsnorm` | 256×2048 | repeated | 0.004 | 0.276 | — | 76.96 | 56.06 |
| `q4_mtp_fuse_hc` | 256×4×2048 | repeated | 0.000 | 0.074 | 99.91 | 63.69 | 62.08 |
| `q4_mtp_embed_f32` | 256×2048 | repeated | 0.000 | 0.022 | — | 53.42 | 26.45 |
| `ink2_quant_mxfp8_b` | 1024×2304 | repeated | 0.000 | 0.016 | — | 32.2 | 37.52 |
| `ink2_quant_q8_16_2t_b` | 1024×2304 | repeated | 0.000 | 0.021 | 100.0 | 17.95 | 29.83 |
| `q38_q4_gemv_2560` | 1×4096×2560 | after 128 MiB write | 6.270 | 0.977 | 27.91 | 84.28 | 63.6 |
| `q38_q4_gemv_2560_r2` | 1×4096×2560 | after 128 MiB write | 6.272 | 1.538 | 11.93 | 66.11 | 70.85 |
| `q38_q4_gemv_2560` | 1×8192×2560 | after 128 MiB write | 12.521 | 1.438 | 33.7 | 87.22 | 64.13 |
| `q38_q4_gemv_2560_r2` | 1×8192×2560 | after 128 MiB write | 12.523 | 2.063 | 15.58 | 74.35 | 71.42 |
| `q38_q4_gemv_2560` | 1×16480×2560 | after 128 MiB write | 25.170 | 1.934 | 35.89 | 88.13 | 64.37 |
| `q38_q4_gemv_2560_r2` | 1×16480×2560 | after 128 MiB write | 25.170 | 3.520 | 21.65 | 74.03 | 74.99 |
| `q38_q4_gemv_2560` | 1×32768×2560 | after 128 MiB write | 50.030 | 2.487 | 37.95 | 89.1 | 65.14 |
| `q38_q4_gemv_2560_r2` | 1×32768×2560 | after 128 MiB write | 50.141 | 6.503 | 24.13 | 74.27 | 75.66 |
