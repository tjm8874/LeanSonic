# Inkling NVFP4 gate/up prefill cache

On v1.0.0, the ordinary NVFP4 expert weights are arranged by output row. Threads loading a prefill K stage read separated 32-byte pieces of many rows. The optional cache holds those pieces consecutively in a second, lossless layout. Decode continues to use its original weights. Each eligible layer costs 339,738,624 bytes (324 MiB). Recurrent layers 6–17 have priority because each is visited three times per prompt. The loader caps the cache at the requested budget and available memory after the placement reserve and any pending prefill workspace growth. It skips spilled models, two-bit planes and unavailable kernel symbols. Default budget is zero. [Four-card locality experiment](https://github.com/tjm8874/LeanSonic/tree/ab56977/docs/benchmarks/inkling-gate-weight-locality)

## Same-history engine timings

Native source `03cc602` compared with v1.0.0 `6ea4d68` using the same host binary, original official target, one sequence, context 2,048, FP16 KV, G1, PDL and PDL_ALL, automatic prefill width and speculation off. The control used the stock v1.0.0 cubin with no cache. Five alternating ABBA/BAAB rounds per GPU used 20 fresh processes with one warmup and seven timed requests each. Each request prefills the same 1,024 tokens and advances 32 steps on the first 32 public-engine output IDs. Each process contributes its median timed latency. All 33 native predictions were unchanged on every request.

| GPU / engine | Prefill (tok/s) | Decode (tok/s) | Largest sampled process VRAM (bytes) |
| --- | ---: | ---: | ---: |
| PRO 5000, v1.0.0 | 11,503.43 | 139.189 | 18,534,629,376 |
| PRO 5000, 20 cached planes | 12,824.47 | 139.144 | 25,339,887,616 |
| PRO 5000, public SGLang | 12,118.85 | 130.345 | 24,012,390,400 |
| PRO 4500, v1.0.0 | 8,766.67 | 120.641 | 18,452,840,448 |
| PRO 4500, 20 cached planes | 9,730.39 | 120.640 | 25,256,001,536 |

Native prefill latency fell 10.3009% (paired 95% interval 10.2814–10.3188%) on PRO 5000 and 9.9043% (9.8371–9.9830%) on PRO 4500. PRO 5000 decode latency grew 0.0321% (0.0139–0.0553%). PRO 4500 decode was within noise. [PRO 5000 raw data](pro5000.json.gz) · [PRO 4500 raw data](pro4500.json.gz)

The SGLang run used public commit `9c64454`, FA4, BF16 runtime dtype, greedy sampling, one request at a time, radix caching disabled, context 2,048 and one warmup plus seven measured requests. We report its own prefill latency and decode throughput. Native phase times span the synchronous Rust API calls. Its generated history was stable and native replay used exactly that history, with 31/33 next-token predictions agreeing between engines. The 20-plane mode had 5.82% higher prefill throughput and 6.75% higher decode throughput than SGLang under these conditions, with 1,327,497,216 bytes more peak VRAM. All three runs used the same official 14-file distribution at `b85c3cf` (20,191,643,333 bytes, of which 19,526,019,168 bytes are the target model shard). [Public settings, requests, predictions, per-file sizes and peak](sglang.json.gz)

## Cache budget on PRO 5000

A separate screening series ran each budget twice in reverse order. The 323 MiB case is just below one plane. The 3,888 MiB budget holds all 12 recurrent planes, covering 36 of the 44 packed gate/up prefill launches. In this series it achieved 12,552.27 tok/s with 1,524,629,504 bytes less peak VRAM than SGLang on the same GPU. The two-process measurements do not have the precision of the five-round control above.

| Budget (MiB) | Planes | Prefill (tok/s) | Decode (tok/s) | Largest sampled VRAM (bytes) |
| ---: | ---: | ---: | ---: | ---: |
| 323 | 0 | 11,496.15 | 139.106 | 18,352,177,152 |
| 324 | 1 | 11,577.74 | 139.138 | 18,826,133,504 |
| 1,944 | 6 | 12,014.18 | 139.077 | 20,583,546,880 |
| 3,888 | 12 | 12,552.27 | 139.132 | 22,487,760,896 |

[Per-process phase times and peaks](partial-budgets.json)

A subsequent **five-round matched comparison** on PRO 5000 confirmed the 12-layer setting. Stock versus 12 layers was **11,514.08 → 12,571.26 tok/s** prefill, **139.239 → 139.158 tok/s** decode and **18,528,337,920 → 22,529,703,936 bytes** peak. Prefill latency fell 8.4095% (95% interval 8.3996–8.4226%) and decode latency grew 0.0586% (0.0225–0.0961%). All four full-logit fixtures and every replay prediction matched the control. Against the public SGLang run this setting improved prefill throughput by 3.73%, improved decode throughput by 6.76% and used 1,482,686,464 fewer peak bytes. [Raw timings, gate, IDs and hashes](recurrent-pro5000.json.gz)

## Quality and safety checks

The four fixed histories contain 26,407,656 finite FP32 logits per run. Cache off and on returned byte-identical files on both PRO cards (24/24 resident layers). On both 16 GB cards the 6,480 MiB request correctly skipped the cache and kept 21/24 resident layers with three mixed layers. Their files were byte-identical to their respective stock controls. The PRO outputs hashed to `5fa27af7846e2b1e86645f9d00753ddbaf3537d13b078f05623ad177f4a3c493`; the GeForce files hashed to `c94102655deda83f5d243db7cbb49096a0098858eecf3cfb4cee04faccc5e675`. Setting only `LEANSONIC_ATTN_Q8_16=0` on stock v1.0.0 on PRO 4500 reproduced the GeForce hash. This separates the release's hardware-dependent attention precision default from the effect of the cache.

The full **100-chunk, 25,500-position WikiText-2 test split** gave identical baseline and 20-plane results in all ten batches of ten chunks on RTX PRO 4500. Mean BF16 KL was **0.0029888**, worst KL **0.499890** (chunk 36, position 375), top-1 agreement **24,909/25,500 (97.682%)** and PPL **7.069446**. Both arms read the original reconstructed BF16 test oracle. The result file includes each ten-chunk score; equality here is equality of every reported batch metric. [Full test corpus results](bf16-test.json)

On PRO 4500 the official-weight control and cached engine had identical BF16-oracle scores on the two WikiText-2 test chunks identified in issue #35. Across 510 positions, mean KL was 0.00387607, worst KL 0.18659934, BF16 top-1 agreement 500/510 (98.04%) and PPL 7.70575. [Per-chunk scores and worst positions](bf16-chunks.json)

On the two GeForce cards the same 512-token corpus check used 22 resident and two mixed layers with no cache. Both cards gave identical test results: on chunk 29, mean/worst KL 0.004889/0.203306 and top-1 250/255; on chunk 69, 0.005268/0.608355 and top-1 252/255. [GeForce BF16 scores](bf16-geforce-chunks.json)

The permutation test checked 84,934,656 distinct 32-bit values across an entire gate/up plane on PRO 4500 with exact-size source and target allocations. Compute Sanitizer memcheck, initcheck, racecheck and synccheck each reported zero errors and zero race hazards. The Lean proof verifies the row permutation's inverse on all 256 rows and the resource limits of both CUDA kernels. The packed projection uses 125 registers per thread, the one-time pack uses 16, and both have zero stack and local memory in the measured cubin.

The earlier compact research target plus tokenizer (13,407,193,392 bytes, weights SHA-256 `240faa710451b1d311f3648cd5cc22b2952ae47a569c41b77037f0718b76e20c`) also ran on both 16 GB cards. At the 1,024-token prompt length all 24 expert layers fit. Requesting 6,480 MiB actually cached **one plane on each card**, respecting remaining workspace headroom. Each card's cache-off/on run agreed on all 33 predictions. These are capacity and output checks on different research weights; the SGLang comparison above uses the official distribution. [Compact-package smoke results](compact-smoke.json.gz)

## Reproduce

Use an official Inkling-2-Mini directory with target shard SHA-256 `65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1`. Select the same physical GPU for both arms. Build the cubin once from each checked-out source revision. In the candidate checkout:

```sh
bench=docs/benchmarks/inkling-gate-stage-cache
nvcc -Ikernels -arch=sm_120a -std=c++17 -O3 --cubin kernels/inkling2_sm120.cu -o trial.cubin
mkdir -p crates/leansonic-core/examples
cp "$bench/replay.rs" crates/leansonic-core/examples/stage_replay.rs
cp "$bench/parity.rs" crates/leansonic-core/examples/stage_parity.rs
cargo build --release -p leansonic-core --example stage_replay --example stage_parity
gzip -dc "$bench/fixtures.ids.gz" > fixtures.ids
export LEANSONIC_SEQS=1 LEANSONIC_KV=fp16 LEANSONIC_G1_ATTN=1 LEANSONIC_PDL=1 LEANSONIC_PDL_ALL=1
unset LEANSONIC_PREFILL_CHUNK
export LEANSONIC_CUBIN_PATH="$PWD/trial.cubin" LEANSONIC_GATE_CACHE_MIB=6480
target/release/examples/stage_parity "$MODEL" fixtures.ids trial.f32
target/release/examples/stage_replay "$MODEL" "$bench/inkling-readme1024.ids" "$bench/continuation.ids"
nvcc -arch=sm_120a -std=c++17 -O3 "$bench/check_pack.cu" -L/usr/local/cuda/lib64/stubs -lcuda -o check_pack
compute-sanitizer --error-exitcode 88 --tool memcheck ./check_pack trial.cubin
```

For the control set `LEANSONIC_CUBIN_PATH` to the stock cubin and unset `LEANSONIC_GATE_CACHE_MIB`. Write the control parity output to a separate file, compare with `cmp`, and alternate fresh replay processes as described above. For the corpus checks use `leansonic eval-kld --weights "$MODEL" --ref "$ORACLE" --start-chunk 69 --chunks 1` and repeat with start chunk 29. Kernel and fixture digests are in both native data files.

Run `python sglang_replay.py "$MODEL"` from this benchmark directory in the pinned SGLang environment for its phase counters. The recorded public session also exercised four independent prompts before the timing warmup. Use the same GPU and an idle server for separate fresh-process comparisons.

## Reclaiming cache planes under pressure

If growing the prefill workspace or sliding-window KV rings fails with CUDA allocation error 2, the engine synchronizes the compute stream, releases the lowest-priority cached plane, and retries the same width. It can reduce chunk width once all cached planes have been released. The existing workspace and rings remain valid until the replacement allocations succeed.

On both PRO 4500 and PRO 5000, the regression test loaded 20 cache planes, then temporarily held device memory until only 128 MiB was free. The pre-change PRO 4500 control processed the 1,024-token fixture at width 64. The new path on both cards released layers 19 and 18 (679,477,248 bytes), reached width 1,024 and retained all 12 recurrent planes. For prefill and four greedy decode steps, each next-token ID and all 1,000,290 FP32 logits matched the unpressured control on the same GPU.

Run on an idle GPU with the official model and candidate cubin. Set `INKLING_TEST_MODEL` to the model directory, `LEANSONIC_GATE_CACHE_MIB=6480`, `LEANSONIC_SEQS=1`, `LEANSONIC_KV=fp16`, `LEANSONIC_G1_ATTN=1`, `LEANSONIC_PDL=1` and `LEANSONIC_PDL_ALL=1`. Leave prefill chunk width automatic.

```sh
cargo test --release -p leansonic-core --lib gate_cache_yields_to_real_prefill_allocation_pressure -- --ignored --nocapture
```
