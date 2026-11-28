# Loading contextual NVFP4 expert weights

The 16,218,112,750-byte Inkling-2-Mini text package takes longer to open than the publisher's target on the same PRO 5000. Timers inside the existing Rust loader located most of the difference in twenty NVFP4 expert layers. The times below are mean wall-clock milliseconds in four fresh processes per arm after one discarded warmup per arm. They include CPU decoding, allocations and synchronous CUDA copies in each marked region.

| PRO 5000 phase | Official target | Native text package |
| --- | ---: | ---: |
| NVFP4 expert placement | 836.64 | 2,966.08 |
| Expert scale loading | 181.26 | 833.98 |
| MXFP8 expert placement | 343.59 | 657.83 |
| Whole instrumented load | 2,678.96 | 5,697.16 |

An experiment reordered arithmetic in the CPU normalization loop for the four rANS states. Whole-load time was 5,719 → 5,733 ms. We dropped it. The selected experiment instead decodes four 128 KiB tiles per worker buffer, returning them to the loader's CUDA thread in offset order. Decoding proceeds while that thread uploads earlier bytes. There are at most 24 buffers, or 12 MiB of decoded staging, compared with the prior 16 MiB serial staging chunk. Only large resident context-coded NVFP4 weights enter this path. Host-pinned planes and other formats retain their existing decoder. Timed builds below omit the phase probe. [Instrumented samples and phase totals](phases.json.gz)

## Complete load in fresh processes

Baseline commit `108e560` and candidate `92fecb3` opened the same two-file package. Each process binds one GPU, uses context 2,048 and one sequence, and returns after construction of a non-speculative engine with CUDA graphs enabled. The same SM120a cubin from `1a70232`, FP16 KV, and runtime switches were used in both arms. The test runs one warmup process per arm, then five alternating ABBA/BAAB rounds (ten timed processes per arm). The table uses arithmetic means of full load time and paired bootstrap intervals on per-round reductions. Load time includes model mapping and CUDA setup. It ends before engine destruction. These are warm-filesystem loads. Peak RSS is the OS process maximum and includes file-mapped pages. VRAM peaks are process-tree NVML polls during load.

| GPU | Load, seconds (prior → streaming) | Paired time reduction, 95% interval | Peak VRAM bytes (prior → streaming) | Peak RSS bytes (prior → streaming) |
| --- | ---: | ---: | ---: | ---: |
| [RTX PRO 5000](pro5000.json.gz) | 5.942 → 5.398 | 9.15% (7.95–10.28%) | 17,947,426,816 → 17,947,426,816 | 3,540,041,728 → 3,540,746,240 |
| [RTX PRO 4500](pro4500.json.gz) | 6.289 → 5.716 | 8.79% (6.27–12.68%) | 17,863,540,736 → 17,863,540,736 | 3,540,561,920 → 3,540,856,832 |
| [RTX 5070 Ti](5070ti.json.gz) | 11.391 → 10.420 | 8.32% (4.54–11.42%) | 16,559,112,192 → 16,559,112,192 | 3,541,499,904 → 3,541,417,984 |
| [RTX 5060 Ti](5060ti.json.gz) | 11.994 → 10.562 | 11.94% (11.13–12.69%) | 16,557,015,040 → 16,557,015,040 | 3,541,323,776 → 3,541,254,144 |

The 26,407,656 FP32 logits per card from four fixed histories matched the official-weight control in each card's normal configuration. On PRO 5000 the full WikiText-2 test JSON also equaled that of the official weights, over 25,500 positions, with mean/worst BF16 KL 0.00298876/0.49989027, 24,909 top-1 matches and PPL 7.069446. The model bytes, inference kernels and on-device layout are shared by the two loader arms. [Official-weight reference and corpus methods](../inkling-single-gate/row-lanes/README.md)

## A faster-loading package

The existing packer can also keep the publisher's forty NVFP4 expert planes in their raw representation. Build with the [16.22 GB recipe](../inkling-single-gate/row-lanes/README.md#text-package-retaining-official-attention-precision), omitting `--canonical-nvfp4-zeros`. In the resulting shard the forty raw planes matched the publisher, the remaining 783 tensors matched the smaller package, and the tokenizer matched both. Shard SHA-256 is `8fcf772f12e2745b7e3a9268f2772ff06f8dc48d4ba8b68d025147f36551c834`.

| PRO 5000, previous loader | 16,218,112,750 bytes | 16,522,864,382 bytes |
| --- | ---: | ---: |
| Load, s | 5.955 | 3.870 |
| Prefill, tok/s | 12,860.81 | 12,860.44 |
| Decode, tok/s | 139.117 | 139.104 |
| Peak process VRAM, bytes | 18,465,423,360 | 18,398,314,496 |

This comparison used one raw / compact / compact / raw cycle on the same host binary, the same 1,024-token prompt and the same 32-token fixed history. The four fixed-input logits matched on PRO 5000, as did the complete 25,500-position BF16 score file. The 304,751,632 additional bytes saved 2.085 seconds at startup in this measurement. [Exact timings, peak samples, hashes and BF16 results](raw-experts.json.gz)

## Reproduce

Build the [published precision-preserving package](../inkling-single-gate/row-lanes/README.md#text-package-retaining-official-attention-precision) and verify both file hashes. In two clean checkouts, compile the same load-only example against `108e560` and `92fecb3`. Use the same Rust toolchain in both. Run each timed invocation as a new process on an idle GPU with the model pages warm. Choose the matching SM120a cubin and set `CUDA_VISIBLE_DEVICES` to that device's UUID.

```sh
cp "$BENCH/load_bench.rs" crates/leansonic-core/examples/
cargo build --release -p leansonic-core --example load_bench
export LEANSONIC_CUBIN_PATH="$CUBIN" LEANSONIC_KV=fp16 LEANSONIC_SEQS=1
export LEANSONIC_GATE_SINGLE_LAYOUT=1 LEANSONIC_G1_ATTN=1 LEANSONIC_PDL=1 LEANSONIC_PDL_ALL=1
/usr/bin/time -f '%M' target/release/examples/load_bench "$MODEL"
```

The example emits elapsed nanoseconds. GNU time reports maximum RSS in KiB. Use the [NVML sampler](https://github.com/tjm8874/LeanSonic/blob/4d40691/docs/benchmarks/inkling-class-frames/three-engines/peak.py) on the spawned PID. To reproduce the diagnostic breakdown only, use `gzip -dc "$BENCH/profile.patch.gz" | git apply -` before building the example. Workspace tests include a multi-worker ordering check, a partial final block, an injected upload error and a corrupt encoded tile.
