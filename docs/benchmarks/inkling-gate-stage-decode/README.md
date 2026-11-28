# Decode from the stage-major NVFP4 gate/up weight layout

The direct decode kernel reads the same physical plane as the coalesced prefill kernel. Its address calculation recovers the K stage, the interleaved gate/up row and the half-stage from the original element index. It preserves the activation quantizer and the accumulation order.

This probe isolates the fused NVFP4 half-warp gate/up and Q8 epilogue. The two layouts held the same deterministic 128-expert weights and used the same scales. The driver generated 64 deterministic sets of eight distinct experts. Each GPU matched all 147,456 packed Q8 words and 36,864 positive finite output scales byte for byte.

| GPU | Row-major, 64 launches (ms) | Stage-major (ms) | Time change |
| --- | ---: | ---: | ---: |
| [5060ti](5060ti.txt) | 3.5764 | 3.6237 | +1.32% |
| [5070ti](5070ti.txt) | 1.8002 | 1.8716 | +3.97% |
| [pro4500](pro4500.txt) | 1.7355 | 1.8016 | +3.81% |
| [pro5000](pro5000.txt) | 1.1556 | 1.2247 | +5.98% |

The table averages CUDA-event durations over six mirrored four-pass rounds after one warmup round. Cache behavior, expert selection and surrounding GPU work in full inference can differ. The isolated decode kernel is slower on these measurements. A single-copy engine also needs to handle the other prefill widths, scalar/verify kernels, speculative decoding and spilled weights before this can replace the two-layout engine. The release engine retains the ordinary decode layout.

Build the cubin at this commit with `nvcc -Ikernels -arch=sm_120a -std=c++17 -O3 --cubin kernels/inkling2_sm120.cu -o decode.cubin`. Build and run the driver with `nvcc -arch=sm_120a -std=c++17 -O3 check_decode.cu -L/usr/local/cuda/lib64/stubs -lcuda -o check_decode` and `./check_decode decode.cubin`. The real pack kernel permutes distinct weights before both the equality and performance checks.

## Full-engine cost of directly reading the prefill layout

Commit `8bd92dc` selects the new decode symbol when a cached packed plane is available. Both comparison arms kept 20 cached planes and their ordinary copies so the only variable was which plane greedy decode read. This experiment does not yet reclaim the ordinary storage. On RTX PRO 5000, the same official weights, fixed 1,024+32 history, FP16 KV and five mirrored rounds produced the following results:

- Decode changed from 139.112 to 138.187 tok/s. Mean paired latency change was +0.6694% (95% interval +0.6280 to +0.7084%).
- Prefill measured 12823.24 versus 12823.78 tok/s. All 26,407,656 full-vocabulary logits and all 33 predictions on all 160 native requests were identical. [Per-process phase times, predictions and statistics](full-pro5000.json.gz)
- Nsight Systems confirmed all 44 NVFP4 gate/up calls in one warm greedy decode step used the new kernel (1.052 ms summed kernel duration in this capture). PDL permits overlap, so summed kernel times are not additive wall-clock contributions. [Per-kernel counts and durations](one-step-profile.json)
