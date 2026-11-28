# Compressing the publisher's BF16 attention matrices

The native Inkling-2-Mini loader chooses its attention quantization at startup. A package can preserve both group-16 and group-64 choices by shipping the publisher's exact BF16 values. The opt-in `--compact-bf16-attention` packer flag separates each projection into low and high bytes, applies the existing lossless codec, and keeps a compressed frame only when it is smaller. The loader restores BF16 before the usual quantization. It keeps mixed sets of raw and encoded BF16 projections eligible for group-16. A conflicting BF16 and native Q8 representation is an error.

| Model and tokenizer for text inference | Actual bytes |
| --- | ---: |
| Official target and tokenizer | 19,529,405,662 |
| Native text with raw BF16 attention | 16,218,112,750 |
| Native text with lossless BF16 attention | 15,788,121,894 |

The complete new directory has a 15,784,735,400-byte target shard and the same 3,386,494-byte tokenizer. This saves 429,990,856 bytes compared with native raw attention and 3,741,283,768 bytes (19.16%) compared with the official target and tokenizer. These counts cover text inference without the vision encoder or speculative drafter. During inference the runtime still has to keep its selected weight representation, workspace and KV cache in memory.

All 176 BF16 projections compressed. Their payloads went from 1,292,009,472 to 862,017,008 bytes. A native CPU check opened the published and packed shards and compared the actual reconstructed 16-bit patterns of all 176 projections. A separate build of the encoder produced the same 176 encoded payload hashes. The other 647 tensor payloads, dtypes and shapes matched the prior native package. The greater reduction in payload than in final file size comes from the safetensors header.

## Verify the package

Start from [the 16,218,112,750-byte text package and its pinned hashes](../inkling-single-gate/row-lanes/README.md#text-package-retaining-official-attention-precision), with the source shard in `BASE` and a fresh output location in `OUT`. Use source commit `c1129e5`. The final two hashes below identify the package.

```sh
shard=model-00001-of-00001.safetensors
mkdir -p "$OUT/tiktoken"
python3 tools/pack_inkling_text.py "$BASE/$shard" "$OUT/$shard" --compact-bf16-attention
cp "$BASE/tiktoken/tokenizer.model" "$OUT/tiktoken/tokenizer.model"
sha256sum "$OUT/$shard" "$OUT/tiktoken/tokenizer.model"
INKLING_OFFICIAL_MODEL="$OFFICIAL" INKLING_PACKED_MODEL="$OUT" \
  cargo test --release -p leansonic-core packed_attention_restores_all_publisher_projections -- --ignored
```

* Shard SHA-256 `c43d0dd4be926edfd3da64155c65d5254c06ad26c54b1cae7f13ff5dd1db922f`
* Tokenizer SHA-256 `f170372dd655728909228220d77cf6b8104a59f38a91262a7d2c4027906ec0d8`

## Runtime measurements

The 26,407,656 FP32 logits from four fixed inputs matched byte for byte on each GPU against its own stock reference. Both PRO cards had 24/24 expert layers resident. The 5070 Ti and 5060 Ti had 21/24 at context 2,048. A separate PRO 4500 run selected group-16 only on the layers in mask `0x240893`. Both packages again returned exactly the same logits (SHA-256 `7d27789e9c23361a4a5d14a328692664fca1094d940872f7e13b21ee84e5d996`).

| WikiText-2 test relative to BF16, 25,500 positions | Mean KL | Worst KL | Top-1 matches | PPL |
| --- | ---: | ---: | ---: | ---: |
| PRO 5000, packaged attention | 0.00298876 | 0.49989027 | 24,909 | 7.069446 |
| 5070 Ti, packaged attention and streaming loader | 0.00320411 | 0.67630786 | 24,896 | 7.070718 |

Both score files matched their respective official-weight controls, including the worst position, chunk 36 at 375. The GeForce used integration `af8c682` with [the streaming loader](https://github.com/tjm8874/LeanSonic/pull/289). PRO 5000 used the attention package commit on its own.

| PRO 5000, 1,024 prompt IDs and 32 fixed steps | Bytes on disk | Mean startup, s | Prefill tok/s | Decode tok/s | Peak GPU bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prior native package | 16,218,112,750 | 5.850 | 12,833.93 | 139.108 | 18,356,371,456 |
| Lossless attention package | 15,788,121,894 | 6.355 | 12,831.56 | 139.009 | 18,377,342,976 |

This alternating four-process cycle used one warmup and seven timed requests per process. Rates divide the token count by the mean of the warm per-process median phase lengths. The smaller package takes longer to initialize on this reader. The warm throughputs are close on the measured history.

On this same public SGLang continuation the earlier PRO 5000 run of SGLang `9c64454` measured 12,118.85 prefill tok/s, 130.345 decode tok/s and 24,012,390,400 peak bytes. The smaller native package here measured 12,831.56 / 139.009 tok/s and 18,377,342,976 peak bytes. Native uses FP16 KV and SGLang uses BF16 KV. SGLang's earlier autoregressive BF16 quality run measured mean/worst KL 0.01037276/3.70277364, 24,375/25,500 top-1 and PPL 7.084607. [Public SGLang run and quality protocol](../inkling-single-gate/row-lanes/README.md)

### Native vLLM and LeanSonic integration

Two fresh processes per arm ran in public / native / native / public order, one warmup and seven measured requests each. The public engine loaded the official publishing directory. LeanSonic integration `af8c682` combined lossless attention and streaming expert upload and loaded the 15,788,121,894-byte package. Both used the same 1,024 prompt IDs, FP16 KV, a single sequence and no speculation. Native followed vLLM's 32 greedy output IDs, so both engines processed the same history through divergences. Native next-token predictions agreed with vLLM on 30 of 33 positions. vLLM used commit `8c17e469`, BF16 runtime, fixed 2,304 MiB KV and prefix caching off.

| Engine | Target and tokenizer bytes | Prefill tok/s | Decode tok/s | Peak GPU bytes |
| --- | ---: | ---: | ---: | ---: |
| vLLM | 19,529,405,662 | 12,317.19 | 138.389 | 22,861,053,952 |
| LeanSonic | 15,788,121,894 | 12,835.64 | 139.059 | 18,419,286,016 |

On this single cycle LeanSonic measured 4.21% higher prefill throughput, 0.48% higher decode throughput and 4,441,767,936 fewer peak GPU bytes. This comparison uses the mean of 14 warm request latencies per arm. vLLM reports scheduler-to-first-token and first-to-last-token phase counters and LeanSonic times synchronous engine calls. [Per-process samples, IDs, peaks and input hashes](vllm.json.gz) · [Public engine runner and fixed-history replay instructions](../inkling-single-gate/row-lanes/README.md#native-vllm-timing-on-its-own-fixed-history)

Use the [four-GPU inputs, release cubin and replay procedure](../inkling-single-gate/row-lanes/README.md#reproduce-the-gpu-checks). For WikiText-2, use the published test BF16 oracle, context 512, and run `leansonic eval-kld --weights "$OUT" --ref "$ORACLE" --chunks 100`. Use each GPU's default attention precision. Whole-vocabulary logits on fixed inputs and the teacher-forced corpus scores measure different properties. [Per-tensor hashes, runtime measurements and BF16 results](package.json.gz)
