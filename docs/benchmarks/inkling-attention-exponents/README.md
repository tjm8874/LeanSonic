# Lossless BF16 exponent planes for Inkling-2-Mini attention

Storing sign and fraction in one byte and the eight exponent bits in another reduces the native text package by **9,682,288 bytes** compared with [PR #290's byte planes](../inkling-bf16-attention/README.md). Both paths use the existing lossless rANS codec. The packer measures each eligible raw attention tensor and takes the smaller frame. A tie retains the byte-plane encoding. It stores raw BF16 when neither encoding saves bytes. Existing encoded projections pass through unchanged.

| Text inference files | PR #290 | Exponent planes |
| --- | ---: | ---: |
| Target shard | 15,784,735,400 | 15,775,053,112 |
| Tokenizer | 3,386,494 | 3,386,494 |
| **Total bytes on disk** | **15,788,121,894** | **15,778,439,606** |
| Payload of the 176 BF16 projections | 862,017,008 | 852,334,720 |

The official target shard and tokenizer total 19,529,405,662 bytes. This native text package omits the vision encoder and speculative drafter. It uses the same runtime precision choices as the prior package. Every attention projection was smaller with the new format. The real-model CPU test restored all 176 tensors and compared every BF16 bit to the publisher's original values. A separate file audit checked all 647 other tensors and the tokenizer byte for byte against #290. [Complete package audit](package.json) · [Individual projection sizes](projection-sizes.json.gz)

## Reproduce

Take source `7fe5e78`. Build from the [native text package with raw BF16 attention](../inkling-single-gate/row-lanes/README.md#text-package-retaining-official-attention-precision). Set `BASE` to that model directory, `PREVIOUS` to the PR #290 directory, `OFFICIAL` to the publisher's target, and `OUT` to a fresh directory. The original BF16 matrices are required when selecting among representations.

```sh
shard=model-00001-of-00001.safetensors
mkdir -p "$OUT/tiktoken"
python3 tools/pack_inkling_text.py "$BASE/$shard" "$OUT/$shard" --compact-bf16-attention
cp "$BASE/tiktoken/tokenizer.model" "$OUT/tiktoken/tokenizer.model"
sha256sum "$OUT/$shard" "$OUT/tiktoken/tokenizer.model"
python3 docs/benchmarks/inkling-attention-exponents/verify_package.py "$PREVIOUS" "$OUT"
INKLING_OFFICIAL_MODEL="$OFFICIAL" INKLING_PACKED_MODEL="$OUT" \
  cargo test --release -p leansonic-core packed_attention_restores_all_publisher_projections -- --ignored
```

The expected shard SHA-256 is `b34551d585f8d5a189b8a1954bb9b55e0da7f1469596a1c49ed6d0cdf027f164`. The tokenizer SHA-256 is `f170372dd655728909228220d77cf6b8104a59f38a91262a7d2c4027906ec0d8`.

## GPU results

All 26,407,656 fixed-history FP32 logits matched each GPU’s official-model control on PRO 5000, PRO 4500, 5070 Ti and 5060 Ti. Context 2,048 kept 24 of 24 expert layers resident on the PRO cards and 21 on both GeForce cards. Each BF16 corpus score file also matched its own official-weight control byte for byte. [Four-GPU hashes, sizes, timings and BF16 results](gpu.json.gz)

| 25,500 positions, context 512 | Mean KL | Worst KL | Top-1 matches | PPL |
| --- | ---: | ---: | ---: | ---: |
| PRO 5000 | 0.00298876 | 0.49989027 | 24,909/25,500 | 7.069446 |
| 5070 Ti | 0.00320411 | 0.67630786 | 24,896/25,500 | 7.070718 |

We compared PR #290 and the new encoding with the same host and cubin on PRO 5000. Each process loaded the model once. The order was old/new/new/old, with one warmup and seven timed requests per process. Each request used the published 1,024 prompt IDs and 32 fixed continuation IDs, automatic width, single sequence and FP16 KV. Peak bytes are the maximum sampled across the two processes. Startup is the arithmetic mean across those two loads.

| Text package | Mean startup, s | Prefill tok/s | Decode tok/s | Peak GPU bytes |
| --- | ---: | ---: | ---: | ---: |
| PR #290 byte planes | 6.330 | 12,769.85 | 138.903 | 18,536,726,528 |
| Exponent planes | 6.370 | 12,771.94 | 138.859 | 18,482,200,576 |

## Matched vLLM run

On the same PRO 5000 we ran vLLM/native/native/vLLM, with 14 warm requests per engine. vLLM loaded the official model, using version `8c17e469`, FP16 KV, 2,304 MiB reserved KV, one sequence, prefix caching off and speculation off. LeanSonic loaded the exponent-plane text package. Both processed the same 1,024 prompt IDs and 32 continuation IDs from vLLM. vLLM used its scheduler-to-first and first-to-last-token metrics. LeanSonic timed its synchronous engine calls. The public model and its native runtime precision choices differ from LeanSonic’s.

| Engine | Target and tokenizer bytes | Prefill tok/s | Decode tok/s | Peak GPU bytes |
| --- | ---: | ---: | ---: | ---: |
| vLLM | 19,529,405,662 | 12,324.05 | 138.409 | 22,861,053,952 |
| LeanSonic | 15,778,439,606 | 12,820.63 | 139.041 | 18,545,115,136 |

The engines agreed on 30 of 33 next-token decisions on this fixed history. The paired public measurement covers this model, GPU and workload. [Raw public comparison](vllm.json.gz) · [Public runner, corpus and reproduction details](../inkling-single-gate/row-lanes/README.md#native-vllm-timing-on-its-own-fixed-history)
