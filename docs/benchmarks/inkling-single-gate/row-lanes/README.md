# Reading adjacent gate/up rows in singleton decode

The first single-layout reader assigned each warp to one gate/up pair. Its lanes fetched pieces of eight different K stages at once. Kernel `1a70232` assigns each warp the 32 adjacent 16-byte words of one stage. Eight warps divide the K work. Each thread computes the same partial dot product as before, stores that FP32 partial in a shared 32 × 17 tile, then reads back in the original XOR-reduction order. The model's weight bytes, scale reader and quantization arithmetic are unchanged. The compiler reports 64 registers, 6,144 bytes static shared memory including the driver reservation, and zero local/stack bytes. Lean checks both transpose directions on all 512 threads and models two CTAs per SM at the 16 KiB shared carveout.

## Four-card comparison against v1.0.0

Same official distribution (20,191,643,333 bytes), 1,024 input IDs, 32 fixed-history decode steps, context 2,048, one sequence, FP16 KV, G1/PDL/PDL_ALL on, automatic prefill width and speculation off. The stock cubin is `6ea4d68`. There are five alternating ABBA/BAAB rounds, 20 processes, one warmup and seven timed requests per process per card. Rates divide the token count by the mean of the warm per-process median latencies. Peaks are the largest sampled per-process values across the ten processes per arm.

| GPU | Prefill tok/s, stock → row lanes | Decode tok/s, stock → row lanes | Peak process bytes, stock → row lanes |
| --- | ---: | ---: | ---: |
| RTX PRO 5000 | 11,513.56 → 12,843.18 | 139.253 → 139.134 | 18,486,394,880 → 18,538,823,680 |
| RTX PRO 4500 | 8,723.04 → 9,672.17 | 120.503 → 120.575 | 18,402,508,800 → 18,431,868,928 |
| RTX 5070 Ti | 6,413.66 → 6,869.38 | 96.230 → 96.251 | 16,559,112,192 → 16,559,112,192 |
| RTX 5060 Ti | 2,810.35 → 3,099.98 | 46.045 → 46.088 | 16,557,015,040 → 16,557,015,040 |

The first row-lane trial restored 0.6254% of end-to-end decode latency relative to the previous single-layout reader on PRO 5000 (paired 95% interval 0.6170–0.6327%). Prefill was within noise. Against stock, the remaining PRO 5000 decode latency increase is 0.0852% (0.0548–0.1081%). Decode passed the repository's gate on the other three cards. All four prefill comparisons passed. There is no additional persistent weight allocation. Both 16 GB cards kept 21/24 resident layers and reordered 17 planes. Both PRO cards kept 24/24 and reordered 20. [PRO 5000 versus parent](parent-pro5000.json.gz) · [PRO 5000 versus stock](pro5000.json.gz) · [PRO 4500](pro4500.json.gz) · [5070 Ti](5070ti.json.gz) · [5060 Ti](5060ti.json.gz)

In separate Nsight Systems captures, all three readers ran 44 times in the second greedy decode step. Summed device duration was 1,004.323 µs for stock, 1,058.761 µs for the previous single-layout reader, and 1,013.922 µs for the transposed reader. These are one-step diagnostics. The timing table uses uninstrumented runs. [Nsight kernel records](timeline.json) · [Capture range](profile.rs)

The previous public SGLang `9c64454` single-sequence run on the identical 1,024+32 history measured 12,118.85 prefill tok/s, 130.345 decode tok/s and 24,012,390,400 peak bytes on PRO 5000. The row-lane measurement has 5.98% higher prefill throughput, 6.74% higher decode throughput and 5,473,566,720 fewer peak bytes. The engines produced different predictions on 2 of 33 positions. [Public timing, IDs, counter definitions and file sizes](../../inkling-gate-stage-cache/sglang.json.gz)

## Reproduce the GPU checks

Use the [single-layout build and replay instructions](../README.md#reproduce) with the cubin compiled from `1a70232`. For the stock comparison, keep the v1.0.0 cubin and unset the layout flag on the stock arm. For the parent comparison compile `2e992f0` and enable the layout flag on both arms. Use the published 1,024 IDs and fixed continuation. For the Nsight comparison, compile `profile.rs` as a leansonic-core example and run it with `nsys profile --sample=none --cpuctxsw=none --trace=cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop`.

The standalone test launches the two readers with exactly sized buffers and nonuniform random data in two experts over the actual 72 × 8 grid. It compares all 2,304 output words and 576 group scales. On the RTX PRO 4500, memcheck, initcheck, racecheck and synccheck reported zero errors and zero race hazards. To reproduce:

```sh
nvcc -arch=sm_120a -std=c++17 -O3 check_decode.cu -L/usr/local/cuda/lib64/stubs -lcuda -o check_decode
for tool in memcheck initcheck racecheck synccheck; do
  compute-sanitizer --error-exitcode 88 --tool "$tool" ./check_decode parent.cubin candidate.cubin
done
```

## Public-engine quality procedure

Use the pinned SGLang `9c64454` environment, its official `b85c3cf` model directory, the 512-token WikiText-2 BF16 test oracle, a release LeanSonic CLI with `eval-kld --logits-f32`, and an idle PRO 5000. The measured native configuration uses FP16 KV; SGLang's dictionary selects BF16 runtime dtype and its default KV dtype. The model has a 201,024-wide SGLang output head and 200,058 real vocabulary IDs in the oracle. Both probes record the probability assigned to the remaining 966 IDs before passing the common vocabulary to the same Rust scorer.

* **Autoregressive teacher forcing.** Prefill exactly 257 IDs and force the other 255 in order. Capture the full logits before each forced choice, verify the returned history equals all 255 targets, and compare the first row of each chunk with an independent public greedy request with the same prefix. This matches the native evaluator's sequence of model inputs.
* **Prompt scoring.** Feed the first 511 IDs in one uncached request using the normal public input-logprob API. The diagnostic wrapper copies the returned output-head tensor without altering it. Score output positions 256 through 510. Validate their alignment against public token log-probabilities at seven locations including the final greedy prediction. This measures the public batched prefill path.

```sh
export HF_HUB_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
# Set CUDA_VISIBLE_DEVICES to the selected GPU UUID.
args=(--model "$MODEL" --oracle "$ORACLE" --cli "$CLI" --config sglang-config.json)
python sglang_decode_quality.py "${args[@]}" --output decode-scores --chunks $(seq 0 99)
python sglang_quality.py "${args[@]}" --output prefill-scores --chunks $(seq 0 99)
```

The scripts keep temporary raw logits for just the current chunk. `QUALITY_SCRATCH_DIR` selects scratch storage. Run from this directory within the checkout so that the existing [capture processor](../../inkling-sglang/quality/trace_processor.py) can be imported by the scheduler. Collect uninstrumented timings separately.

The instrumented teacher-forced SGLang run on all 100 chunks reproduced the earlier public result. Mean and worst BF16 KL were **0.01037276 and 3.70277364**, top-1 **24,375/25,500 (95.588%)**, PPL **7.084607**. The largest KL occurred at chunk 23, position 330. Every chunk's first pre-sampling row also matched an independent greedy request on the selected token, with at most 0.00000036 absolute error on its returned log-probability. None of the 25,500 teacher-forced rows assigned measurable mass to the 966 padded IDs. [Per-chunk scores and readbacks](sglang-decode-bf16.json.gz) · [Prior full-corpus result](../../inkling-sglang/quality/wiki.md)

## Row-major fallback regression

After the resident weight plane has been overwritten, host `3da02e9` clears its scalar, full DP4A, half-warp and host-staging row-major readers. Both scalar and DP4A paths check that the required reader is present before launch. An ignored device test deliberately removes the valid stage reader, visits both incorrect fallbacks without CUDA graph capture, and checks the exact returned error. On RTX PRO 4500 this test passed and the guarded host's normal output matched all 26,407,656 fixture logits. Run with the official `INKLING_TEST_MODEL`, candidate `LEANSONIC_CUBIN_PATH`, `LEANSONIC_GATE_SINGLE_LAYOUT=1` and `cargo test --release -p leansonic-core reordered_gate_rejects_row_major_decode_fallbacks -- --ignored --nocapture`.

The guarded host also reproduced the stock outputs on PRO 5000 for the normal scalar and raw-scale paths, which keep their original weight layout.

On the same PRO 5000, the guarded native engine scored **0.00298876 mean KL**, **0.49989027 worst KL**, **24,909/25,500 top-1 (97.682%)**, and **PPL 7.069446** in a single 100-chunk run. [Full native score record](native-pro5000-bf16.json)

On 5070 Ti, the two packages were also scored natively over all 25,500 test positions. With the 512-token context the official model kept 22/24 layers resident, the 13.41 GB research package kept 24/24. Official → compact mean KL was **0.00320411 → 0.00768454**, worst KL **0.676308 → 1.598130**, top-1 **24,896 → 24,525**, and PPL **7.070718 → 7.086873**. Counting just target and tokenizer gives **19,529,405,662 → 13,407,193,392 bytes**. Keep these smaller weights as a separate quality trade-off. [Both full-corpus scores](geforce-corpus.json)

SGLang's one-pass **prompt** scores differed from its incremental decode scores on the same held-out positions. Mean/worst KL were **0.01042314/1.79400097** (worst at chunk 36, position 319), top-1 **24,331/25,500**, PPL **7.089377**. With the capture taken after the model-specific vocabulary mask, all 25,500 output-head rows assigned zero mass to padded IDs. For the 25,400 public input rows with a known next ID inside the prompt, the returned target and top log-probabilities agreed with the reconstructed logits to within 0.00000143. Public autoregressive decode is the matched protocol for comparing with native eval-kld. [Per-chunk prompt scores and public API readback](sglang-prefill-bf16.json.gz)

The PRO 4500 native CLI reran all ten batches with the new reader. Every result file equaled the v1.0.0 control. On PRO 5000 seven additional comparisons covered variable widths, wide and grouped kernels, multi-sequence verify/commit, DSpark K=2 and two disabled-layout controls. Each token/logit file matched the original. [Route hashes, corpus digests and sanitizer summaries](validation.json)

## Native vLLM timing on its own fixed history

On PRO 5000 we ran fresh processes in public / native / native / public order. vLLM `8c17e469` and LeanSonic `3da02e9` opened the same official directory. vLLM used BF16 weights, FP16 KV, a fixed 2,304 MiB KV reservation, no prefix reuse and no speculation. The input contains the same 1,024 IDs as the SGLang experiment. vLLM's greedy 32-ID continuation differs from SGLang's, so native replay followed vLLM's continuation for this comparison. Native and public next-token predictions agreed on 30 of the 33 positions. One warmup per process was discarded. The table uses token counts divided by the arithmetic mean latency across 14 measured requests per arm. vLLM reports scheduled-to-first and first-to-last token intervals, and native times its synchronous calls.

| Engine | Prefill tok/s | Decode tok/s | Peak process-tree VRAM, bytes |
| --- | ---: | ---: | ---: |
| vLLM | 12,320.77 | 138.361 | 22,861,053,952 |
| LeanSonic | 12,802.29 | 138.967 | 18,448,646,144 |

This single four-process cycle measured +3.91% prefill throughput, +0.44% decode throughput and 4,412,407,808 fewer peak bytes against vLLM. [Per-process phases, IDs, peaks and input hashes](vllm.json.gz). Use the [public native runner](https://github.com/tjm8874/LeanSonic/blob/4d40691/docs/benchmarks/inkling-class-frames/three-engines/native.py) to write the anchor IDs, then [replay](../../inkling-gate-stage-cache/replay.rs) the first 32 as the native continuation. The earlier pinned vLLM full-corpus measurement on the same GPU reports mean/worst BF16 KL 0.0109014/7.3723311, top-1 95.553%, PPL 7.098681. [vLLM quality data and reproduction](../../inkling-lossless-rank/measured-widths/pro5000/README.md#bf16-quality-on-pro-5000)

## Shared-memory follow-up

Kernel [`fa84fa8`](https://github.com/tjm8874/LeanSonic/commit/fa84fa8) replaces the padded 32 × 17 shared tile with 32 × 16 and XORs three row bits into the K index. Enumerating the lane addresses gives 32 distinct 32-bit banks for both reads and writes per warp, up from 31. Compiler resources change from 64 to 62 registers and from 6,144 to 6,016 static shared bytes including the driver reservation, with no stack/local bytes. Against the row-lane PR on PRO 5000, decode increased from 138.995 to 139.070 tok/s (0.0536% lower latency, paired 95% interval 0.0230–0.0743%). Prefill was within noise. All fixed-history logits matched. On RTX 5070 Ti the independent five-round replication went the other way, from 96.282 to 96.243 decode tok/s (0.0403% higher latency, paired 95% interval 0.0023–0.0907%). Peak VRAM stayed at 16,559,112,192 bytes. Keep the XOR variant on its experiment branch. [PRO 5000 samples](xor-pro5000.json.gz) · [5070 Ti samples](xor-5070ti.json.gz)

## Text package retaining official attention precision

The native text-only variant stores all 176 attention matrices in their original BF16 form. This preserves the release loader's GPU-dependent attention precision choice. An independent reader reopened all 823 tensors, checked the 176 against the publisher and the other 647 against the [canonical native encoding](../../inkling-zero-codes.md), and compared both tokenizer files byte for byte. The output head uses the native runtime's Q8 precision and the NVFP4 representation canonicalizes signed zeros. This package covers text inference without the vision encoder or speculative drafter.

| Target shard and tokenizer | Official | Native text |
| --- | ---: | ---: |
| Bytes on disk | 19,529,405,662 | 16,218,112,750 |
| PRO 5000 mean load, seconds | 2.71 | 5.85 |
| PRO 5000 prefill, tok/s | 12,814.98 | 12,820.56 |
| PRO 5000 decode, tok/s | 138.984 | 138.992 |
| PRO 5000 peak process VRAM, bytes | 18,524,143,616 | 18,469,617,664 |

The 3,311,292,912-byte (16.96%) reduction costs 3.14 seconds at startup in the measured configuration. The timing sample consists of one official / text / text / official cycle with the same host, kernel and 1,024+32 history as the SGLang comparison. It establishes similar warm throughput in this run. On all four GPUs, every one of the 26,407,656 fixed-history FP32 logits per card matched that card's official-weight control. On PRO 5000 the full 25,500-position BF16 score file was byte-identical to the official-weight result, including worst position and PPL. The 13.41 GB research package above trades away quality. [File hashes, four GPU readbacks, quality and timings](precision-text.json.gz)

Rebuild from the pinned official model directory. Run from the repository root with the packer's helper build toolchain available. Use an empty destination directory. To repeat the independent payload audit set `CANONICAL` to the prior canonical package linked above.

```sh
shard=model-00001-of-00001.safetensors
mkdir -p "$OUT/tiktoken"
python3 tools/pack_inkling_text.py "$OFFICIAL/$shard" "$OUT/$shard" \
  --prepack-head --compact-q8-scales --compact-q8-codes --prepack-embedding \
  --prepack-mxfp8 --canonical-nvfp4-zeros --averaged-scales --compact-controls
cp "$OFFICIAL/tiktoken/tokenizer.model" "$OUT/tiktoken/tokenizer.model"
sha256sum "$OUT/$shard" "$OUT/tiktoken/tokenizer.model"
python3 docs/benchmarks/inkling-single-gate/row-lanes/audit_package.py "$OFFICIAL" "$CANONICAL" "$OUT"
```

The expected shard SHA-256 is `8c07997da8e94a162956a22a2d978388725f58d6b3530835d7e19c6b9bd9ed31`. For the model-level check, use the same evaluator and environment for both directories and compare the JSON outputs of `leansonic eval-kld --weights "$OUT" --ref "$ORACLE" --chunks 100`.
