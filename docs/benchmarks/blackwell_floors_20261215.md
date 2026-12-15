# Conditional kernel time bounds on four Blackwell GPUs

The [Lean report](blackwell_floors_20261215.csv) contains two conditional bounds for each of the 84 [timed cases](blackwell_kernel_policy_20261215.md). The [model](../../tools/blackwell_evidence/KernelFloors.lean) rules out halving median time in 31 cases under the layout and arithmetic assumptions. Keeping the minimum observed work of the current implementation raises that count to 43. For the other cases the test is inconclusive. A lower bound alone cannot establish a realizable minimum.

| GPU and new replay evidence | Max SM MHz | Max memory MHz | Warp inst/cycle | L2 sectors/cycle | DRAM bytes/cycle | 2× excluded, algorithm | 2× excluded, binary |
|---|---:|---:|---:|---:|---:|---:|---:|
| [RTX PRO 5000 72GB](../../evidence/resources_blackwell_rtx_pro_5000_72gb_cc120_drv13020_20261215T171356.v1.json) | 3090 | 14001 | 440 | 96 | 96 | 7/21 | 8/21 |
| [RTX PRO 4500](../../evidence/resources_blackwell_rtx_pro_4500_32gb_cc120_drv13020_20261215T171353.v1.json) | 3090 | 14001 | 328 | 64 | 64 | 8/21 | 10/21 |
| [RTX 5070 Ti](../../evidence/resources_blackwell_rtx_5070_ti_16gb_cc120_drv13020_20261215T171342.v1.json) | 3210 | 14001 | 280 | 48 | 64 | 8/21 | 13/21 |
| [RTX 5060 Ti 16GB](../../evidence/resources_blackwell_rtx_5060_ti_16gb_cc120_drv13020_20261215T171347.v1.json) | 3090 | 14001 | 144 | 32 | 32 | 8/21 | 12/21 |

## Interpreting the numbers

For a resource serving W units at R units per cycle and F MHz, the model charges ⌈W × 10⁶ / (R × F)⌉ whole picoseconds. It takes the maximum across resources to allow overlap. The selected resource is the largest modeled term. A causal diagnosis still requires a controlled intervention. No launch latency, synchronization cost or critical path is added without a separate proof.

- **Algorithm** assumes the measured layout, data dependencies and arithmetic family. It requires at least one transfer of each distinct input and output through the global load/store interface, in 32-byte sectors. Cache hits may satisfy these requests. This term uses L1TEX sector capacity, not DRAM bandwidth.
- **Binary** adds warp and load/store instructions, L1TEX and L2 sectors, and DRAM reads. Each demand is the minimum across three independent application replays of the same logical launch. For DRAM reads we also include the [earlier matching counter](blackwell_four_gpu_ncu_20261215.md). These minima can come from different runs. Applying this bound to another run assumes at least that much work. Rewrites, different data, concurrent work or changed cache state can invalidate that assumption. Writebacks can fall outside the kernel, so the model keeps total DRAM bytes as diagnostics only.
- **Attainment** is floor divided by CUDA event median, truncated to basis points. **Gap** is median minus floor. It caps possible savings per launch under the assumptions. It is neither a predicted saving nor an end-to-end estimate. A more efficient algorithm may have a lower floor and a lower attainment percentage. Choose variants by measured latency and correctness.
- **2× excluded** means twice the lower bound strictly exceeds the median. Equality remains open. The event median and minimum are rounded upward from microseconds to integer picoseconds for the calculation. This unit carries arithmetic precision only. Repeated-input samples average ten launches, while after-write samples time one launch. The profiler's duration is used only for consistency checks.

### Work assumptions

| Family | Work included in the algorithm bound |
|---|---|
| Q4 GEMV including B2 and B4 | 1,280 packed bytes, 160 scale bytes and 160 bias bytes per row plus FP32 input and output. The scalar dot products require at least batch × rows × 2,560 / 32 warp instructions if one instruction handles at most one product per lane. Only the after-write model assumes all 1,600 bytes per weight row must come from DRAM. The separate 128 MiB write is outside the timed region. |
| INT8, BF16 and NVFP4 GEMM | 2MNK dense tensor operations using the rate of the matching precision, including two operations per multiply-accumulate. The layout includes matrix inputs, outputs, INT8 FP32 scales per group of 64, and NVFP4 scale bytes per group of 16 plus global scales where applicable. |
| MTP | RMSNorm reads one FP32 input and one shared BF16 gamma vector, then stores FP32. HC fusion reads four streams and a shared embedding projection and writes four streams. The embedding probe repeats one token ID, so only one distinct BF16 vector is charged. |
| Inkling quantizers | FP32 inputs, MXFP8 codes with one scale byte per 32 values, or two Q8 planes with an FP32 scale per 16 values per plane. |

The formulas describe [this probe](../../tools/blackwell_evidence/probe.cpp). For short elementwise kernels the layout bound can be very loose. A write to a separate buffer is not proof of complete cache eviction. The after-write assumption is screened against all four DRAM read observations per case.

### Evidence and trust boundary

The same probe and three cubin hashes, per-device drivers, shape, launch ordinal and protocol were checked against the prior capture. Nsight Compute 2025.3.1.0 replayed the application with cache and clock controls disabled. Each file contains 21 cases with three vectors per case, their column names, identifiers, nine device-wide rates, and clock information. The exporter checks each replay against its profiled duration, measured clocks and expected GPU. Profiling time never replaces the independent 16-sample CUDA event median.

NVIDIA describes [peak sustained rates](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) as long-run values which can be exceeded on short workloads. [Maximum clocks](https://docs.nvidia.com/deploy/nvidia-smi/index.html) are design values. We treat their product as a retractable ceiling hypothesis. DRAM uses the memory domain. SM, L1TEX and tensor terms use the maximum SM clock. L2 uses the maximum SM clock as an explicit proxy ceiling. The exporter rejects observed clock or duration counterexamples. The GPU and driver builds differ across hosts.

Lean proves the maximum bound conditional on each work and rate premise. No new hardware axiom is introduced. The [generated input](../../tools/blackwell_evidence/BlackwellFloors.lean) is checked against pinned evidence. An invalid rate, mismatched scope, inactive hypothesis, insufficient measured work or a bound above the fastest timing sample withholds the affected estimate. The report fails on missing rows. This offline report does not change dispatch.

## Where to investigate

For 4,096³ BF16 GEMM on the 5060 Ti, DRAM reads ranged from 598.61 to 874.49 MiB across four profiles. The 5070 Ti reported about 37 MiB. See [issue #976](https://github.com/tjm8874/LeanSonic/issues/976) for the four-device comparison. Check locality and tile traversal on the 5060 Ti before interpreting its large gap as recoverable. A cache optimization may change the assumed read count itself. For 32,768-row Q4 R1 after a write, all four devices had binary-model attainment between 72% and 81%. Reducing mandatory traffic is a separate experiment from tuning scheduling at fixed work.

## Reproduction

Use a fresh directory for each capture group. Run the first block on each host with the same matched binaries, an idle physical device index, profiler access, and the corrected timing JSON for that device. Gather all four outputs under each of the three run directories. The pack step writes new evidence exclusively. Review digests and assumptions before changing the pins.

```sh
for i in 1 2 3; do
  python3 -B tools/blackwell_evidence/profile_ncu.py --resources --index "$GPU" --reference "$REFERENCE" --folder "$BUILD" --out "$RESULTS/run$i"
done
python3 -B tools/blackwell_evidence/resource_evidence.py --pack "$RESULTS"
```

Reproduce the checked-in report offline from the repository root.

```sh
python3 -B tools/blackwell_evidence/resource_evidence.py --check
bash tools/blackwell_evidence/check_offline.sh
```
