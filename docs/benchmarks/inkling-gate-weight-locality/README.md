# NVFP4 gate/up weight locality on four Blackwell GPUs

The replay uses all 176 routing vectors (four prompts, 44 NVFP4 visits each) from the [official-weight route capture](https://github.com/tjm8874/LeanSonic/tree/e429192/docs/benchmarks/inkling-warp-expert-tile). The direct kernel harness uses deterministic synthetic codes and scales. Each launch uses all 128 experts, 8,192 routed rows, nine output tiles, 192 routing slots, 512 threads and 62,976 bytes of dynamic shared memory. Each timing covers the 44 gate/up launches for one prompt. It excludes all other engine work.

| GPU | Stock, distinct expert weights (ms) | Stage-major, distinct (ms) | Stock, repeated values (ms) | Read one expert's codes for all (ms) | Stage-major, repeated values (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| [PRO 5000](pro5000.txt) | 31.767 | 23.221 | 31.763 | 22.858 | 23.218 |
| [PRO 4500](pro4500.txt) | 42.195 | 32.988 | 42.143 | 31.917 | 32.853 |
| [5070 Ti](5070ti.txt) | 41.559 | 31.303 | 41.560 | 31.444 | 31.345 |
| [5060 Ti](5060ti.txt) | 98.112 | 64.189 | 98.103 | 64.536 | 64.158 |

The stage-major layout permutes the packed 16-byte vectors so all 512 loads of a K=64 stage read consecutive addresses. The single-expert diagnostic reuses one physical weight plane across all 128 experts and retains separate scale addresses. It is valid only when all expert codes have the same values. The distinct-expert test used the ordinary and stage-major layouts with distinct codes for each expert. Every comparison matched all 9,437,184 finite FP32 outputs per launch across all 176 routing vectors. The runner checks a minimum nonzero count and fills both outputs with NaN sentinels before each comparison.

Numbers are arithmetic means over four fixtures, six timed CUDA-event passes per arm (one warmup per fixture and arm). Passes rotate and reverse arm order. Each arm uses the same scale and activation buffers. The weight allocations are reused between visits. This measures sensitivity to code locality on the observed routing distributions. It does not directly measure DRAM traffic or time spent solely in matrix multiplication.

To reproduce from this checkout, download and decompress the linked route-count JSON, then run:

```sh
d=docs/benchmarks/inkling-gate-weight-locality
jq -r '.captures[] | .counts | join(" ")' route-counts.json > routes.txt
python3 "$d/build_probe.py" kernels/inkling2_sm120.cu probe.cu
nvcc -Ikernels -arch=sm_120a -std=c++17 -O3 --cubin kernels/inkling2_sm120.cu -o base.cubin
nvcc -Ikernels -arch=sm_120a -std=c++17 -O3 --cubin probe.cu -o probe.cubin
nvcc -arch=sm_120a -std=c++17 -O3 "$d/measure.cu" -L/usr/local/cuda/lib64/stubs -lcuda -o measure
./measure probe.cubin base.cubin routes.txt
```

Stock kernel commit `aa4d429`. SHA-256 for the measured base cubin was `96f7b35bdbceee2b8359c6e87adcd9babd0ab3368c23785c3a0ad0afabf7167b`, for the probe `053aba85d7f6c2d82b2409cc6f15b8363bc52c7f0aebbe5bb4ed8051882c7f42`, and for the text routes `5eeb83e15ba7165bb4db49c21a5c03f0a145327219fb0868f403cb9b4355945a`.
