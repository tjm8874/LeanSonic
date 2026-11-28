# Adjacent six-bit scale loads in Inkling packed gate/up

The official 1,024-token prefill spent 33.089 ms of an 89.493 ms GPU span in 44 packed NVFP4 gate/up launches on RTX PRO 5000. Commit `01407ea` tests a narrower change to this kernel. Each producer expands two adjacent groups of four six-bit scales. The eight scales occupy six bytes, which the aligned even group index places within two consecutive 32-bit loads. Both groups retain the same finite-value sanitization, shared-memory layout and matrix operations.

Five mirrored four-process rounds on the release kernel (`aa4d429`) and the candidate ran with the original publisher's model, one sequence, context 2,048, FP16 KV, G1 attention and automatic prefill width. Each fresh process processed the same 1,024 prompt IDs followed by the 32 fixed SGLang continuation IDs, once for warmup and seven times for timing. All 33 predictions matched on all 160 requests. An independent four-fixture comparison matched all 26,407,656 finite full-vocabulary FP32 logits byte for byte. The targeted kernel used 127 registers/thread and zero stack/local bytes in both cubins. The candidate passed the repository SASS audit.

| Phase | Official tok/s | Candidate tok/s | Mean duration reduction (paired 95% interval) |
| --- | ---: | ---: | ---: |
| Prefill | 11,500.88 | 11,516.92 | 0.1393% (0.1236–0.1612%) |
| Decode | 140.766 | 140.775 | 0.0061% (−0.0225–0.0344%) |

Retain as a measured experiment. The prefill speed difference fell short of the 1% gate used for this change. The same-GPU public SGLang comparison was 12,100.65 prefill and 130.36 decode tok/s on the same history. [Per-process timing, IDs, peaks, cubin hashes and gate](official-pro5000.json.gz) · [Public engine and baseline profile](https://github.com/tjm8874/LeanSonic/tree/de33afd/docs/benchmarks/inkling-calibrated-wo#automatic-prefill-on-the-official-inkling-release).

Build the release and candidate cubins with `nvcc -Ikernels -arch=sm_120a -std=c++17 -O3 --cubin kernels/inkling2_sm120.cu -o engine.cubin`. Use [the original public replay example and 1,024-token prefix](../inkling-sglang/README.md#reproduce) with release `aa4d429`, the official Inkling target, explicit FP16 KV, PDL, PDL_ALL, G1 and one sequence. Leave `LEANSONIC_PREFILL_CHUNK` unset. Alternate the cubin selected by `LEANSONIC_CUBIN_PATH` in mirrored order. The four parity inputs and full-logit runner come from [the fixed-input tile regression](https://github.com/tjm8874/LeanSonic/tree/78def8f/docs/benchmarks/inkling-class-frames/three-engines/prefill-tiles).
