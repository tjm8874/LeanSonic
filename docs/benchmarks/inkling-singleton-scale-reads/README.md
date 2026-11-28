# Inkling-2-Mini NVFP4 gate/up scale reads on Blackwell

PR #288 shares resident gate/up weights between prefill and decode. Its [four-card release comparison](../inkling-single-gate/row-lanes/README.md) left a 0.0852% decode latency increase on PRO 5000. These experiments pin the PR's row-lane reader and change how scale codes reach it. A separate experiment evaluates the tensor-core prefill reader. All runs use the official model files. The on-disk distribution is 20,191,643,333 bytes for every arm.

## Warm end-to-end results

In each pair the first rate is the control. Rates are tokens per second. A positive percentage means lower wall time. The interval is the deterministic paired bootstrap interval across five alternating ABBA/BAAB rounds. Peak process VRAM is the highest sampled value across ten processes per arm. Sampled peaks include allocator and sampling variation. Compare rows within the same pair.

| Reader and GPU | Prefill tok/s | Decode tok/s | Target phase latency gain, % (95% CI) | Peak process bytes |
| --- | ---: | ---: | ---: | ---: |
| [Cooperative, PRO 5000](cta-pro5000.json.gz) | 12,827.47 → 12,826.77 | 139.093 → 138.442 | -0.4704 (-0.4788 to -0.4633) | 18,538,823,680 → 18,540,920,832 |
| [Two codes, PRO 5000](pair-pro5000.json.gz) | 12,787.22 → 12,786.55 | 138.946 → 138.872 | -0.0533 (-0.0728 to -0.0338) | 18,532,532,224 → 18,545,115,136 |
| [FP32 fields, PRO 5000](float-pro5000.json.gz) | 12,779.45 → 12,779.49 | 138.961 → 138.869 | -0.0660 (-0.1047 to -0.0132) | 18,524,143,616 → 18,545,115,136 |
| [FP32 fields, 5070 Ti](float-5070ti.json.gz) | 6,875.53 → 6,870.82 | 96.318 → 96.277 | -0.0426 (-0.0706 to -0.0077) | 16,559,112,192 → 16,559,112,192 |
| [Packed cache, PRO 5000](cache-pro5000.json.gz) | 12,813.44 → 12,816.59 | 139.050 → 138.273 | -0.5623 (-0.5858 to -0.5440) | 18,545,115,136 → 19,186,843,648 |
| [Packed cache, PRO 4500](cache-pro4500.json.gz) | 9,760.18 → 9,764.70 | 120.833 → 120.151 | -0.5677 (-0.6329 to -0.5002) | 18,385,731,584 → 19,119,734,784 |
| [Aligned cache, PRO 5000](words-pro5000.json.gz) | 12,801.13 → 12,810.31 | 139.025 → 138.239 | -0.5690 (-0.5846 to -0.5536) | 18,545,115,136 → 19,367,198,720 |
| [Prefill cache, PRO 5000](prefill-pro5000.json.gz) | 12,810.23 → 12,787.21 | 139.024 → 139.050 | -0.1800 (-0.1999 to -0.1601) | 18,538,823,680 → 19,419,627,520 |
| [Prefill cache, PRO 4500](prefill-pro4500.json.gz) | 9,786.96 → 9,768.93 | 120.876 → 120.841 | -0.1846 (-0.2207 to -0.1493) | 18,448,646,144 → 19,329,449,984 |

Keep the current PR #288 reader. All six alternatives increased latency for the phase they were designed to accelerate. The aligned cache also reproduced the control’s full BF16 score on PRO 5000. Across 25,500 WikiText-2 positions its mean/worst KL was 0.00298876/0.49989027, top-1 was 24,909/25,500 and PPL was 7.069446. In every timed experiment all 26,407,656 fixture logits matched per GPU. [Independent aligned-cache BF16 readback](word-cache-pro5000-bf16.json)

The non-cache experiments use control cubin `1a70232`. Cache experiments use the same host and cubin on both arms, with the cache disabled or enabled. Each cache-on process had to log 20 cached planes, each control had to log zero and both had to retain all 24 layers. We discarded a preliminary run whose flag handling did not enable the cache. The 16 GB GeForce tests for the arithmetic change used their normal 21 resident layers, including 17 reordered planes.

## What changed

* [Cooperative tile](https://github.com/tjm8874/LeanSonic/commit/9badfb8) loads each block's 32 × 108 bytes of packed scales into shared memory. [Source-level address enumeration](address_check.py) gives 2,304 repeated 32-byte sector references per block for the original reader and 108 for cooperative loading. The original references cover just 109 distinct sectors including the guard. These counts precede caching. They do not measure DRAM traffic. Static shared memory increased from 6,144 to 7,440 bytes with 64 registers per thread. The [second-step Nsight capture](cta-timeline.json) measured 44 gate/up launches totaling 1,003.654 µs on v1.0.0, 1,019.527 µs on the PR control and 1,043.941 µs with cooperative loading.
* [Two-code extraction](https://github.com/tjm8874/LeanSonic/commit/dea2dac) reads just the twelve packed bits needed by each half group. [Direct FP32 construction](https://github.com/tjm8874/LeanSonic/commit/19a1f6d) constructs the normalized half-scale using its exponent and mantissa bits. The CPU check exhausts all 32,768 pair/alignment cases and 64 half-scale values.
* [Physically ordered packed cache](https://github.com/tjm8874/LeanSonic/commit/167c359) adds 637,010,000 allocated bytes for twenty decoder planes, including their end guards. The [32-bit word cache](https://github.com/tjm8874/LeanSonic/commit/a00fdc8) stores four expanded scale codes in one aligned word per record. The additional payload is 849,346,560 bytes for twenty planes. The physical layout reduces the estimated repeated sector references to 324 and 144 respectively. The control weight reader has 1,152. Both experiments keep the original row-major scale plane available to other readers.
* [Prefill-only word cache](https://github.com/tjm8874/LeanSonic/commit/dfec53d) gives the expanded scale words to the resident 128/160-wide stage-major tensor-core prefill readers. Singleton decode keeps its ordinary reader. The experimental flag still has the decode name in this branch.

## Reproduction

Use the [published harness, input files and build recipe](../inkling-gate-stage-cache/README.md). For each link above, use a separate checkout at that commit. From the checkout root, put the two Rust harnesses in the examples directory and compile the source from that checkout.

```sh
d=docs/benchmarks/inkling-gate-stage-cache
cp "$d/replay.rs" crates/leansonic-core/examples/inkling_matched_replay.rs
cp "$d/parity.rs" crates/leansonic-core/examples/inkling_pair_check.rs
gzip -dc "$d/fixtures.ids.gz" > fixtures.ids
cargo build --release -p leansonic-core --example inkling_matched_replay --example inkling_pair_check
nvcc -Ikernels -arch=sm_120a -std=c++17 -O3 --cubin kernels/inkling2_sm120.cu -o trial.cubin
python3 ci/audit_sass.py --cubin trial.cubin
export LEANSONIC_CUBIN_PATH="$PWD/trial.cubin" LEANSONIC_GATE_SINGLE_LAYOUT=1
export LEANSONIC_PDL=1 LEANSONIC_PDL_ALL=1 LEANSONIC_G1_ATTN=1 LEANSONIC_KV=fp16 LEANSONIC_SEQS=1
unset LEANSONIC_PREFILL_CHUNK
# For the three optional cache experiments, repeat with 0 and 1.
export LEANSONIC_GATE_DECODE_SCALE_CACHE=1
target/release/examples/inkling_pair_check "$MODEL" fixtures.ids trial.f32
target/release/examples/inkling_matched_replay "$MODEL" "$d/inkling-readme1024.ids" "$d/continuation.ids"
```

Pin the same GPU for both arms. Run five alternating rounds of four fresh processes using the same 1,024-token prompt and 32 forced continuation IDs. The harness uses context 2,048, one sequence, automatic prefill width, FP16 KV and no speculative decoding. Discard the first of eight requests per process. Divide tokens by the mean of the process medians. The compressed JSON files contain every phase duration, token readback, process peak, binary hash and input hash. GeForce fixture parity on both cards is also recorded in [the digest readback](float-geforce-parity.txt).

On PRO 4500, the [cooperative tile test](../inkling-single-gate/row-lanes/check_decode.cu) compared all 2,304 packed output words and 576 group scales. Memcheck, initcheck, racecheck and synccheck passed. The [independent scale packer test](check_layout.cu) compared 18,432 records across tile boundaries against a CPU bytewise transpose. Both formats matched with zero memcheck errors. [Tile sanitizer output](cta-sanitizer.txt) · [Packer memcheck output](layout-check.txt)

```sh
python3 address_check.py
nvcc -arch=sm_120a -std=c++17 -O3 check_layout.cu -L/usr/local/cuda/lib64/stubs -lcuda -o check_layout
compute-sanitizer --error-exitcode 88 --tool memcheck ./check_layout packed.cubin aligned.cubin
```
