# Resolving NVFP4 expert tiles with one warp

The official PRO 5000 prefill profile spent 46.38 ms of an 89.49 ms GPU span in the packed NVFP4 gate/up and down kernels. In the release, each thread block resolves its expert and sorted-row offset with a four-warp scan and a shared-memory binary search. This experiment assigns four adjacent expert counts to each lane of one warp. The lane covering the requested tile publishes one four-integer descriptor, or the last lane publishes a sentinel for an idle tile.

On official Inkling-2-Mini, release aa4d429, commit b847923 produced byte-identical outputs for all 26,407,656 FP32 logits of the four 1,024+32 replay fixtures. Five mirrored rounds on PRO 5000 used one sequence, FP16 KV, G1, PDL and automatic prefill width. Each of 20 fresh processes ran one warmup and seven timed requests on the README prefix with fixed decode history. Prefill fell from **11,521.13 to 11,279.82 tokens/s**; duration increased **2.139%** (paired 95% interval **2.124–2.153%**). Decode was 140.826 versus 140.824 tokens/s. Keep the release resolver. [All timings, output IDs, peaks and hashes](pro5000.json.gz)

For the isolated resolver, `check_tiles.cu` compares every thread's descriptor with an independent host enumeration. It covers 129 distributions, including zero-token experts, partially filled tiles, all-empty input, warp boundaries, 8,192 rows in one expert and spare launch slots. RTX 5070 Ti, RTX 5060 Ti and RTX PRO 4500 each matched 3,024,896 descriptors. Compute Sanitizer memcheck, racecheck and synccheck on PRO 4500 reported zero errors or hazards. Gate/up and down both have zero stack and local allocation in the measured cubin. To build the isolated harness from this checkout:

```sh
d=docs/benchmarks/inkling-warp-expert-tile
work=$(mktemp -d)
sed -n '/^__device__ __forceinline__ int4 nvfp4_tile_128(/,/^}/p' kernels/inkling2_sm120.cu > "$work/tile_helper.cuh"
nvcc -I"$work" -arch=sm_120a -std=c++17 -O3 -lineinfo "$d/check_tiles.cu" -o "$work/check_tiles"
"$work/check_tiles"
compute-sanitizer --error-exitcode 88 --tool racecheck "$work/check_tiles"
```

A separate release diagnostic recorded all 128 expert counts for each of 44 NVFP4 layer visits on each of four fixed prompts. All 26,407,656 logits still matched the ordinary release. The 128-row schedule launched 33,792 expert tiles before multiplying by the number of output-channel blocks. **8,737 slots were idle**. Of 25,055 nonempty tiles, 15,138 held at most 64 rows. A hypothetical 64-row schedule would raise nonempty tiles to 34,972 and mean occupancy of those tiles from 45.0% to 64.4%. That occupancy estimate omits the repeated weight traffic of the extra tiles. [All observed route counts and alternative-width estimates](route-counts.json.gz)

To reproduce timings, compile and run [the release replay and the four-input FP32 check](https://github.com/tjm8874/LeanSonic/tree/af66602/docs/benchmarks/inkling-gate-up-scale-pairs) with the baseline and trial cubins. For counts, run `capture_counts.py` from a clean aa4d429 scratch checkout before building the four-input checker. Run the checker on the original weights with the release cubin, and pass its stderr log and a new destination path to `tile_counts.py`.
