# Offline analysis of Blackwell kernel measurements

The [offline Lean policy](../../tools/blackwell_evidence/KernelHypotheses.lean) evaluates 84 [timing estimates](../../tools/blackwell_evidence/BlackwellTimings.lean) for 13 kernel symbols across four devices. Each estimate records an exact shape, protocol, median and median absolute deviation in nanoseconds, paired wins, lifecycle status and source evidence ID. Each timing also carries a separately retractable counter hypothesis from one [Nsight Compute application replay](blackwell_four_gpu_ncu_20261215.md). These are empirical predictions. They provide no hardware upper bound or guaranteed inference speedup.

This analysis runs offline and leaves inference unchanged. The kernel sources used for the measurements come from [ae8ddf0](https://github.com/tjm8874/LeanSonic/tree/ae8ddf051c76a26b1444a99102435415069e50eb). Recheck the results on the target revision before applying any preference.

## Adoption rule

Lean considers only two pairs of interchangeable implementations, within the same device, shape and protocol. A candidate must have eight wins in eight ABBA rounds, at least 3% lower median latency than its peer and non-overlapping median ± MAD intervals. The median used for this decision is rounded to nanoseconds. Other entries retain their timing estimates. An absent, inactive or ambiguous record cannot win. The Lean proofs concern the selection rule on recorded inputs. They cannot prove the GPU will reproduce the result.

### Counter checks in Lean

An eight-round timing win is necessary. A single replay can veto a substitution when the counters contradict its hypothesis. It cannot promote a timing loser. These checks are conservative policy choices for this snapshot.

| Candidate protocol | Additional check for the two implementations |
|---|---|
| Q4 repeated | For each symbol, DRAM reads and long scoreboard stalls must both be lower than in the same SKU and shape after the separate write. Missing or ambiguous controls fail this check. |
| Q4 after write | For each symbol, reported DRAM reads must reach the packed 4-bit code size (1,280 bytes per row at depth 2,560). This screens the intended traffic pattern. It does not prove which data were read. |
| INT8 repeated | Both L2 hit rates must be valid and the timing winner must have the higher rate. |

The [exporter](../../tools/blackwell_evidence/export_lean.py) checks the four reviewed profile digests and joins records by timing ID, launch ordinal, SKU, build, kernel, shape and protocol. Unreviewed or incomplete files stop generation. Ratios use integer basis points. The 15 rejected L2 readings remain absent. They do not affect Q4 decisions. A counter retraction disables that substitution while preserving the separate timing estimate.

Nine preferences qualify. Each GPU favors Q4 R2 at 16,480 rows and INT8 64×128 for repeated inputs. Only the PRO 4500 also favors R2 at 4,096 rows after the write. The other 75 rows remain estimates without a preference. The [Lean checks](../../tools/blackwell_evidence/CheckPolicy.lean) change only the counters and verify that the same timing winners then lose their preference.

### Time bounds

`floorTicks` takes an active, SKU-matched `BandwidthUpperBound`, an operation ceiling and unavoidable work measured in a common tick unit. It returns the maximum of the memory, compute and dependency bounds, rounding division upward to whole ticks. `floorTicks_sound` proves that this value cannot exceed elapsed ticks **if** the work requirements, ceilings and critical path hold for the execution. This permits overlap. It does not establish that all three bounds can be attained together.

On the PRO 5000, the repeated 16,480-row Q4 R2 case had a median of 12.814 µs per launch. The fastest of its 16 ten-launch averages was 12.794 µs. Neither number establishes a minimum. The repeated profile reported zero DRAM reads, while the same implementation after a write read 25.182 MiB. A traffic requirement must account for the allowed initial cache state and the algorithms being compared. Neither observed bytes nor a D2D median establishes a universal requirement or ceiling. The [per-SKU time bounds](blackwell_floors_20261215.md) estimate both a layout-specific floor and a second floor conditional on the observed work of each implementation. To prove optimality over a class of implementations, establish a common lower bound and exhibit a feasible implementation attaining it under the same assumptions.

## Corrected measurements

The [earlier run](blackwell_four_gpu_20261215.md) supplied the K-group count as both scale pitches. Each kernel indexes the scale planes by group × pitch + token or row. Both pitches must be 4096 in this case. We varied scales across groups, tokens and rows, and checked every output against the analytic result. A negative control using the old pitch failed at output zero (2560 vs 5760). Both kernels passed with the corrected layout on all four GPUs.

All four runs below use matching cubins, collector and host executable hashes. Each GPU passed memcheck with 65536 bytes of padding. Performance counters were unavailable at capture. Subsequent [Nsight Compute profiles](blackwell_four_gpu_ncu_20261215.md) cover all 21 cases on each of the four devices. The measured times come from CUDA events. The write protocol times one launch and excludes the preceding write, while the repeated protocol averages ten launches per sample. Ties do not count as wins. The percentages below use raw medians, with positive values indicating shorter time for the first named variant. Host PCIe links and driver builds differ.

- [NVIDIA RTX PRO 5000 72GB Blackwell](../../evidence/strided_blackwell_rtx_pro_5000_72gb_cc120_drv13020_20261215T171356.v1.json)
- [NVIDIA RTX PRO 4500 Blackwell](../../evidence/strided_blackwell_rtx_pro_4500_32gb_cc120_drv13020_20261215T171353.v1.json)
- [NVIDIA GeForce RTX 5070 Ti](../../evidence/strided_blackwell_rtx_5070_ti_16gb_cc120_drv13020_20261215T171342.v1.json)
- [NVIDIA GeForce RTX 5060 Ti](../../evidence/strided_blackwell_rtx_5060_ti_16gb_cc120_drv13020_20261215T171347.v1.json)

| Device or transfer | RTX PRO 5000 72GB | RTX PRO 4500 | RTX 5070 Ti | RTX 5060 Ti |
| --- | ---: | ---: | ---: | ---: |
| Driver | 595.112.07 | 595.112.07 | 595.99.02 | 595.99.02 |
| SMs | 110 | 82 | 70 | 36 |
| L2 (MiB) | 96 | 64 | 48 | 32 |
| Max CTAs/SM | 24 | 24 | 24 | 24 |
| Reserved bytes/CTA | 1024 | 1024 | 1024 | 1024 |
| Memory bus (bits) | 384 | 256 | 256 | 128 |
| PCIe after run | Gen 5 ×8 | Gen 5 ×8 | Gen 5 ×16 | Gen 4 ×4 |
| D2D 256 MiB payload (GB/s) | 557.98 | 370.68 | 385.51 | 193.33 |
| D2D 256 MiB read + write (GB/s) | 1115.95 | 741.35 | 771.01 | 386.67 |
| H2D 64 MiB payload (GB/s) | 28.87 | 28.87 | 23.18 | 7.15 |
| D2H 64 MiB payload (GB/s) | 28.65 | 28.65 | 25.17 | 7.15 |

### Repeated inputs

| Kernel and shape (µs per launch) | RTX PRO 5000 72GB | RTX PRO 4500 | RTX 5070 Ti | RTX 5060 Ti |
| --- | ---: | ---: | ---: | ---: |
| `q38_q4_gemv_2560` 1×16480×2560 | 14.14 | 17.38 | 18.05 | 35.79 |
| `q38_q4_gemv_2560_r2` 1×16480×2560 | 12.81 | 15.40 | 16.01 | 30.98 |
| `q38_q4_gemv_2560_b2` 2×16480×2560 | 19.98 | 24.50 | 26.35 | 52.13 |
| `q38_q4_gemv_2560_b4` 4×16480×2560 | 36.43 | 45.00 | 48.49 | 97.77 |
| `q38_prefill_i8_gemm_128` 4096×4096×2560 | 350.84 | 421.39 | 458.60 | 945.89 |
| `q38_prefill_i8_gemm_64x128` 4096×4096×2560 | 312.54 | 400.60 | 422.37 | 865.77 |
| `q4_pf_bf16_gemm_tc_128x128` 4096×4096×4096 | 610.97 | 753.27 | 1394.16 | 3958.31 |
| `q4_pf_nvfp4_streamk_gemm` 4096×4096×4096 | 275.39 | 331.71 | 365.16 | 745.01 |
| `q4_mtp_rmsnorm` 256×2048 | 2.90 | 3.03 | 3.02 | 5.62 |
| `q4_mtp_fuse_hc` 256×4×2048 | 9.01 | 8.44 | 8.54 | 13.99 |
| `q4_mtp_embed_f32` 256×2048 | 2.99 | 2.81 | 2.80 | 3.49 |
| `ink2_quant_mxfp8_b` 1024×2304 | 9.95 | 9.46 | 9.69 | 18.82 |
| `ink2_quant_q8_16_2t_b` 1024×2304 | 36.57 | 34.63 | 35.26 | 46.33 |

### Single launch after a separate 128 MiB write

| Kernel and shape (µs per launch) | RTX PRO 5000 72GB | RTX PRO 4500 | RTX 5070 Ti | RTX 5060 Ti |
| --- | ---: | ---: | ---: | ---: |
| `q38_q4_gemv_2560` 1×4096×2560 | 12.29 | 16.06 | 14.34 | 22.53 |
| `q38_q4_gemv_2560_r2` 1×4096×2560 | 12.29 | 14.34 | 14.34 | 22.53 |
| `q38_q4_gemv_2560` 1×8192×2560 | 18.43 | 24.58 | 22.53 | 38.91 |
| `q38_q4_gemv_2560_r2` 1×8192×2560 | 18.43 | 24.58 | 23.55 | 40.93 |
| `q38_q4_gemv_2560` 1×16480×2560 | 30.72 | 40.96 | 40.96 | 75.78 |
| `q38_q4_gemv_2560_r2` 1×16480×2560 | 30.72 | 42.69 | 43.01 | 75.81 |
| `q38_q4_gemv_2560` 1×32768×2560 | 54.11 | 77.50 | 77.82 | 145.41 |
| `q38_q4_gemv_2560_r2` 1×32768×2560 | 55.30 | 79.87 | 79.87 | 145.44 |

### Median latency reduction and paired wins

| B relative to A | RTX PRO 5000 72GB | RTX PRO 4500 | RTX 5070 Ti | RTX 5060 Ti |
| --- | ---: | ---: | ---: | ---: |
| R2 vs R1, 16480 rows, repeated | +9.37% (8/8) | +11.38% (8/8) | +11.30% (8/8) | +13.45% (8/8) |
| R2 vs R1, 4096 rows, after write | +0.00% (3/8) | +10.76% (8/8) | +0.00% (2/8) | +0.00% (3/8) |
| R2 vs R1, 8192 rows, after write | +0.00% (5/8) | +0.00% (4/8) | -4.55% (2/8) | -5.18% (3/8) |
| R2 vs R1, 16480 rows, after write | +0.00% (3/8) | -4.22% (1/8) | -5.00% (1/8) | -0.04% (1/8) |
| R2 vs R1, 32768 rows, after write | -2.19% (1/8) | -3.06% (0/8) | -2.63% (1/8) | -0.02% (1/8) |
| INT8 64×128 vs 128×128 | +10.92% (8/8) | +4.93% (8/8) | +7.90% (8/8) | +8.47% (8/8) |

## Reproduction and validation

Build and collect as in the [host commands](blackwell_four_gpu_20261215.md#reproduction). Compare only matched builds and retain the timestamped evidence. The reviewed filenames in this snapshot carry a `strided_` prefix to separate them from the previous run. Review the source hashes, scale metadata and paired samples before changing `SNAPSHOT` in [export_lean.py](../../tools/blackwell_evidence/export_lean.py). Regenerate the Lean data by running the exporter without `--check`.

```sh
python3 -B tools/blackwell_evidence/export_lean.py --check
bash tools/blackwell_evidence/check_offline.sh
```
