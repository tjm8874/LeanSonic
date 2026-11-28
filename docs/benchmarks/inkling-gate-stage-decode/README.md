# Decode from the stage-major NVFP4 gate/up weight layout

The direct decode kernel reads the same physical plane as the coalesced prefill kernel. Its address calculation recovers the K stage, the interleaved gate/up row and the half-stage from the original element index. It preserves the activation quantizer and the accumulation order.

This probe isolates the fused NVFP4 half-warp gate/up and Q8 epilogue. The two layouts held the same deterministic 128-expert weights and used the same scales. The driver generated 64 deterministic sets of eight distinct experts. Each GPU matched all 147,456 packed Q8 words and 36,864 positive finite output scales byte for byte.

| GPU | Row-major, 64 launches (ms) | Stage-major (ms) | Time change |
| --- | ---: | ---: | ---: |
| [5060ti](5060ti.txt) | 3.5764 | 3.6237 | +1.32% |
| [5070ti](5070ti.txt) | 1.8002 | 1.8716 | +3.97% |
| [pro4500](pro4500.txt) | 1.7355 | 1.8016 | +3.81% |
| [pro5000](pro5000.txt) | 1.1556 | 1.2247 | +5.98% |

The table averages CUDA-event durations over six mirrored four-pass rounds after one warmup round. Cache behavior, expert selection and surrounding GPU work in full inference can differ. The isolated decode kernel is slower on these measurements. A single-copy engine also needs to handle the other prefill widths, scalar/verify kernels, speculative decoding and spilled weights before this can replace the two-layout engine. No production path selects the experimental decode symbol.

Build the cubin at this commit with `nvcc -Ikernels -arch=sm_120a -std=c++17 -O3 --cubin kernels/inkling2_sm120.cu -o decode.cubin`. Build and run the driver with `nvcc -arch=sm_120a -std=c++17 -O3 check_decode.cu -L/usr/local/cuda/lib64/stubs -lcuda -o check_decode` and `./check_decode decode.cubin`. The real pack kernel permutes distinct weights before both the equality and performance checks.
