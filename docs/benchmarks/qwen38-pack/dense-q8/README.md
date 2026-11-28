# Group-32 Q8 dense matrices with Q4 experts and Engram

The packer starts from the compact 103,556,334,617-byte expert-frame and four-row tiled Engram checkpoint. It replaces the 726 target decoder matrices with signed INT8 codes (weights are stored row-major) and one BF16 scale for every 32 columns. Each scale is the group's maximum absolute official BF16 weight divided by 127, rounded to BF16. Codes are rounded to nearest even against that stored scale and clipped to [-127, 127]. There is no bias plane. Routed experts, the large Engram table and MTP stay in their original format.

The resulting self-contained directory totals **105,692,126,511 bytes** including its index and auxiliary files. It is 2,135,791,894 bytes larger than the compact MLX Q4 source and 9,615,434,665 bytes smaller than the 115,307,561,176-byte Basalt v0.5.7 UD-Q4_K_XL file. A separate NumPy implementation read every code and scale back from the safetensors files and recomputed them from the original BF16 bits. It verified all 4,882,227,200 codes, 152,569,600 scales and 1,313 other tensor payloads or hard-linked originals. [Converter result](build.json) · [Complete audit](audit.json)

Use a new destination on the same filesystem as the compact source. The new directory hard-links untouched files and rewrites the seventeen affected shards. Files with the same name retain their own safetensors headers. The numeric dtype I8 and scale shape identify the dense encoding. The package contains model parameters; upstream Python inference and native CUDA dispatch are separate validations. The native Q4 release predates this dense encoding.

```sh
d=docs/benchmarks/qwen38-pack/dense-q8
python3 "$d/pack.py" "$COMPACT_Q4" "$OFFICIAL_BF16" "$Q8"
python3 "$d/audit.py" "$COMPACT_Q4" "$OFFICIAL_BF16" "$Q8"
python3 "$d/packed_teacher.py" "$Q8" "$FIXTURES" "$NEW_OUTPUT"
```

The teacher requires the same Transformers Qwen4Exp implementation, CUDA-enabled PyTorch and reference dependencies as the repository BF16 teacher, plus zstandard. It reads its configuration and all stored parameters from the new directory, unpacks selected expert frames and Engram rows, and expands dense Q8 to BF16. An [independent precision study](https://github.com/tjm8874/LeanSonic/tree/experiment/q38-embedding-quality/docs/benchmarks/qwen38-pack/input-embedding) uses the original MLX and official checkpoints for comparison.

## Measured quality of the stored model

The upstream eager teacher on an RTX PRO 5000 72 GB loaded the completed directory with the reader above. Each comparison uses identical teacher-forced inputs and the original BF16 reference. The new and extended fixtures contain eight and sixteen prompts respectively.

| All-vocabulary fixture | Mean KL | Worst KL | Top-1 match | Candidate PPL | BF16 PPL |
|---|---:|---:|---:|---:|---:|
| Original, 49 positions | 0.13954 | 2.71342 | 43/49 | 26.7287 | 28.0382 |
| New, 233 positions | 0.02806 | 0.30415 | 215/233 | 18.5824 | 18.5885 |
| Extended, 494 positions | 0.02393 | 0.33591 | 460/494 | 11.4001 | 11.3821 |

On the common 104-position Basalt protocol, the stored Q8 model reached mean/worst truncated KL 0.03379/0.30399, top-1 92/104 and PPL 9.2392. The published Basalt fixed-placement measurement was 0.03287/0.65464, 98/104 and 9.1700. The original 49-position fixture had a much higher worst KL than the dense-Q8 simulation using the official residual norms. The experimental package retains the MLX residual norms. Attribution is being tested with a separate official-norm overlay. These measurements use the Python teacher for the packed candidate. [Full fixture and common-protocol results, comparison against the mixed-source simulation and hashes](packed-quality.json)

## Restoring the 148 official residual norms

Keeping every Q8 code, scale, routed expert, Engram row and input unchanged, replacing only the 148 residual decoder norms with their official BF16 values exactly reproduced the original mixed-source Q8 experiment. All 49 and 233 rows of full-vocabulary FP32 logits and every corresponding eight-token continuation were byte-identical. In the original fixture, relative to BF16, mean/worst KL fell from 0.13954/2.71342 to 0.02296/0.18979 and top-1 agreement rose from 43 to 46 of 49. PPL increased from 26.7287 to 28.7123 (BF16 28.0382). On the 233-position fixture, mean/worst KL changed from 0.02806/0.30415 to 0.02989/0.42574, while top-1 increased from 215 to 216. This control used an auxiliary shard. [Paired scores, byte-equality checks and hashes](official-norms-control.json)

A standalone distribution can store the same values in the existing BF16 slots. The converter reads the affected official tensors, updates their original offsets in seventeen shards, and independently compares the complete destination files with the sources. It verifies the original header and every byte outside the replacements and compares the replacement bytes directly to the official weights. Exactly 2,066,432 bytes of tensor slots were rewritten and the directory is still **105,692,126,511 bytes**. [Per-file SHA-256, total size and tensor counts](official-norms-build.json)

```sh
python3 "$d/restore_norms.py" "$Q8" "$OFFICIAL_BF16" "$Q8_OFFICIAL_NORMS"
python3 "$d/packed_teacher.py" "$Q8_OFFICIAL_NORMS" "$FIXTURES" "$OUTPUT"
```

Reloading the physical seventeen-shard replacement through the upstream packed teacher gave the same full-vocabulary FP32 logits as the mixed-source simulation at every original (49) and new (233) position. The independent 494-position set scored mean/worst KL 0.02345/0.25815, 461/494 top-1 matches and PPL 11.3706 (BF16 11.3821). [Stored checkpoint results and common public-engine protocol](official-norms-packed.json)

### Lossless signed Q8 storage

The optional format stores the 726 signed code planes and their 726 BF16 scale planes as checksummed Zstandard frames. A scale plane places all low bytes before all high bytes prior to compression. The loader restores the original byte order before creating the ordinary pinned embedding and device projections. It reads the rest of the checkpoint through the existing loaders.

Each stored plane uses Safetensors dtype U8 and a one-dimensional physical shape. It begins with an eight-byte tag (`Q8ZC0001` for codes or `Q8ZS0001` for scales), followed by little-endian 32-bit logical row count, logical column count and compressed frame length. The frame follows, with zero padding up to an eight-byte boundary. Allocation size comes from the expected model tensor shape. The loader checks the header, padding, checksum and decoded byte count.

Create a destination on the source filesystem so unmodified shards can be hard-linked. Build the native runtime with the existing `q38-zstd-weights` feature and libzstd. Install Python's `zstandard` package for conversion and audit.

```sh
python pack_lossless.py "$RAW_Q8" "$PACKED_Q8"
python audit_lossless.py "$RAW_Q8" "$PACKED_Q8"
cargo build --release -p leansonic-cli --features leansonic-core/q38-zstd-weights
```

The 16 GB cross-device fixture keeps the Q4 expert/Engram checkpoint and the same 726 Q8 matrices and official norms from #277. Its supplemental shard fell from 5,189,662,472 to 4,810,531,512 bytes (379,130,960 bytes saved, including headers). On RTX 5070 Ti, 233 held-out positions produced identical full-vocabulary FP32 logits, row metadata and eight-token continuations to the native uncompressed Q8 control. The logit file SHA-256 was `e43a38a76e84901d8d74a8e12cb133817759e5897db4ee96cd835ad875f47d9e`. On that fixture native Q8 vs BF16 had mean/worst KL 0.034525/0.789893, 215/233 top-1, and PPL 18.49915. The supplemental shard and standalone distribution have different layouts. [Q8 reference scores](../../qwen38-dense-q8/full-native.json)

The complete 22-shard package occupies **105,318,120,721 bytes** versus **105,692,126,511 bytes** for raw Q8: **374,005,790 bytes saved** (0.354%). Counts include all top-level shard, index, tokenizer, config and ancillary file bytes. In the supplemental-shard fixture, RTX 5060 Ti also reproduced all 494 full-vocabulary rows, row metadata and greedy canaries byte for byte. These rows score mean/worst KL 0.02293/0.32195 against BF16, with 458/494 top-1 and PPL 11.4317. [Physical byte counts and raw/packed-matching SHA-256 digests on both consumer cards](lossless-q8.json)

The 22-shard standalone model reproduced the same two logit, row and canary hashes on RTX PRO 5000 72GB (727 positions, 248,320 logits each). Using reader `afb38a3`, a single raw/packed/packed/raw cycle ran four fresh processes on the same filesystem with OS page cache retained. Each process generated 128 greedy tokens for each of four prompts (33, 30, 23, 43 input tokens), once for warmup and three times for timing. All 64 requests returned the same IDs as their corresponding controls. Each process placed 24,077 hot experts on the GPU, with two mixed layers.

| 22-shard package | Launch to ready, seconds (both launches) | Warm prompt tokens/s through first token | Warm decode tokens/s | Sampled peak process VRAM, bytes |
| --- | ---: | ---: | ---: | ---: |
| Raw Q8 | 18.142, 16.778 | 380.23 | 103.77 | 76,055,314,432 |
| Lossless Q8 | 19.649, 19.624 | 379.87 | 103.75 | 76,055,314,432 |

Packing saved 374,005,790 distribution bytes at the cost of 2.18 seconds of mean launch time in this run. The phase rates pool tokens and elapsed phase times from the 24 warm requests per format. Decode counts the 127 intervals after the first token. One cycle measures this workload and does not establish a speed ranking. [Per-launch results](lossless-standalone-timing.json) · [Every prompt, output ID and phase timing](lossless-standalone-requests.json.gz)

Build the stream example from the ordinary CUDA comparison instructions with the feature enabled, then replay each format twice in the order above. Select the same sm_120a cubin and physical GPU UUID for all four processes. Use a new log and result file for each invocation.

```sh
d=docs/benchmarks/qwen38-pack/dense-q8
cp docs/benchmarks/qwen38-engine-comparison/q38_stream.rs crates/leansonic-core/examples/
cargo build --release -p leansonic-core --features q38-zstd-weights --example q38_stream
python3 docs/benchmarks/qwen38-engine-comparison/compare_stream.py --held-out-routing --generation-length 128 \
  "$d/lossless-stream.ids" "$LOG" "$RESULT" target/release/examples/q38_stream "$WEIGHTS" 256
```

### Parallel startup probe for the two largest Q8 matrices

The full packed loader showed a mean 2.18 s startup cost on the PRO 5000 above. A separate CPU-only probe used the 16 GB fixture's real 635,699,200-byte embedding and output head on an i5-14400. The input and output buffers were already in host memory. Both matrices were encoded at Zstandard level 3 with checksums, first as one frame and then as independent 4 MiB frames. The latter were decoded into disjoint slices of one preallocated destination. Every timed iteration was followed by a full SHA-256 check. Medians exclude warmup and use five repetitions, alternating the arm order.

| Plane | Single frame | 4 MiB frames, one worker | 4 MiB frames, four workers | Extra compressed payload |
| --- | ---: | ---: | ---: | ---: |
| Embedding | 470.58 ms | 474.24 ms | 137.37 ms | 3,619 B |
| Output head | 470.61 ms | 473.18 ms | 136.07 ms | 43,361 B |

Run `python3 screen_block_decode.py /path/to/q8-projections.safetensors` on the native signed Q8 supplemental shard. This measures CPU decompression only. The byte deltas exclude any outer block index and depend on the Zstd build. [All samples including a smaller attention projection](block-decode-i5.jsonl)

The optional follow-up stores only the two large code planes (embedding and output head) in independent blocks. A plane has the 20-byte outer header used above with tag `Q8BC0001`. Its payload begins with one little-endian u32 frame length for every 4 MiB of logical codes, rounding the count up. The checksummed frames follow in logical order. The loader validates the index and frame bounds and decodes contiguous destination slices with up to four CPU workers. Scale planes use the existing layout.

```sh
python pack_lossless.py --block-large-codes "$PACKED_Q8" "$BLOCKED_Q8"
python audit_lossless.py "$RAW_Q8" "$BLOCKED_Q8"
```

The standalone package occupies **105,317,647,515 bytes**, 473,206 fewer bytes than the one-frame package and 374,478,996 fewer than raw Q8. The independent reader verified 726 signed code planes, 726 scale planes, 1,313 other tensors and the ancillary files against raw Q8. The SHA-256 fingerprint of the named logical tensor digests matches the one-frame distribution. [Standalone audit](blocked-standalone-audit.json)

The RTX PRO 5000 standalone reader reproduced every FP32 logit, row record and greedy canary of the one-frame Q8 model on the 233- and 494-position fixtures. Four new processes placed 24,077 hot experts on the device and reached the same sampled peak of 76,055,314,432 B. Each returned the same 128 greedy tokens per prompt. Pooled warm one-frame versus blocked prefill measured 379.98 versus 379.38 tok/s and decode 103.83 versus 103.76 tok/s. Launch times in recorded order were 29.713 s (one frame), 20.984 s and 19.741 s (blocked), and 19.606 s (one frame). The two one-frame startup samples differed by over ten seconds. A repeated startup-only comparison excludes each format's warmup and keeps the same expert placement. [Four complete processes and all 727 parity hashes](blocked-standalone.json) · [All requests with IDs and timing](blocked-standalone-requests.json.gz)

On the Ryzen 9 9900X / RTX PRO 5000, the separate startup experiment warmed each model once and then ran five mirrored four-process rounds. All 20 processes had 24,077 hot experts, 46 fully resident layers and two mixed layers. From process launch to `READY 256`, the one-frame format averaged **19.997 s** and the blocked format **19.393 s**. Across rounds the latency reduction averaged **3.015%** (paired 95% bootstrap interval **2.258–4.163%**). Linux page cache was retained. These startup measurements exclude inference and process shutdown. [All 22 recorded launches, placement and gate input](blocked-startup-rounds.json)

Reproduce with `python3 check_startup.py /absolute/path/to/q38_stream "$WEIGHTS" "$UNUSED_LOG"` and the same visible GPU and cubin as the streaming comparison. Alternate single/blocked/blocked/single and its reverse on successive rounds. The gate can also be rerun directly with `python3 ci/abba_stat_gate.py --json docs/benchmarks/qwen38-pack/dense-q8/blocked-startup-rounds.json --min-speedup-pct 1`.

A second machine reproduced the blocked loader on the supplemental-shard fixture: all 233 held-out positions on RTX 5070 Ti and all 494 on RTX 5060 Ti matched the native raw-Q8 SHA-256s for the FP32 logits, row metadata and greedy canaries. This repeats the standalone PRO 5000 parity comparison with 16 GB expert placement. [Per-GPU hashes](blocked-standalone.json)
