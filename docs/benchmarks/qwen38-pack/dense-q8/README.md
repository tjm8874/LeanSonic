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

## Group-32 six-bit distribution

Starting from the official-norm Q8 directory, pack_q6.py re-quantizes each original official BF16 matrix with symmetric range −31 to 31. Four signed six-bit codes occupy three little-endian bytes. Each group retains one BF16 scale. All 726 eligible matrices use this encoding. The resulting self-contained package occupies **104,471,569,199 bytes**, saving **1,220,557,312 bytes** versus Q8. It is 915,234,582 bytes larger than the compact Q4 baseline. The 512 bytes beyond the code-payload savings come from metadata and header length differences.

An independent NumPy audit decoded all 4,882,227,200 code fields and all 152,569,600 scales back from disk and recomputed each from the original BF16 matrix. It also checked all 1,313 unchanged tensor payloads or file identities against the official-norm Q8 package. [Model bytes](q6-build.json) · [Complete bit and scale audit](q6-audit.json)

```sh
python3 "$d/pack_q6.py" "$Q8_OFFICIAL_NORMS" "$OFFICIAL_BF16" "$Q6"
python3 "$d/audit.py" "$Q8_OFFICIAL_NORMS" "$OFFICIAL_BF16" "$Q6"
python3 "$d/packed_teacher.py" "$Q6" "$FIXTURES" "$OUTPUT"
```

Using the upstream PyTorch teacher to read each complete package on an RTX PRO 5000 72GB, the 1.22 GB reduction has a measurable quality cost. Both runs used the same official residual norms, fixed input IDs, BF16 reference logits, and eight-token greedy continuations. Each KL uses all 248,320 vocabulary entries. PPL uses the supplied next tokens.

| Positions | Precision | Mean KL | Worst KL | Top-1 vs BF16 | PPL |
|---|---|---:|---:|---:|---:|
| 49 | Q8 | 0.02296 | 0.18979 | 46/49 | 28.7123 |
| 49 | Q6 | 0.03150 | 0.38954 | 44/49 | 28.3928 |
| 233 | Q8 | 0.02989 | 0.42574 | 216/233 | 18.3350 |
| 233 | Q6 | 0.03862 | 0.30087 | 209/233 | 18.5011 |
| 494 | Q8 | 0.02345 | 0.25815 | 461/494 | 11.3706 |
| 494 | Q6 | 0.03090 | 0.33570 | 456/494 | 11.5541 |

The shorter 233-position set shows the trade-off particularly clearly. Q6 improves the single worst KL, while Q8 stays closer to BF16 on 163 of 233 positions. In the independent 494-position set Q8 has lower mean KL on all 16 prompts. The physical Q6 pack reproduced the simulated Q6 full logits and greedy canaries exactly on both the 49- and 233-position sets. [Scores and output hashes](q6-packed-quality.json) · [Per-position data](q6-worst-rows.json.gz). Each row in the per-position file contains the position, Q8 KL, Q6 KL, Q8 top-1 agreement and Q6 top-1 agreement. Native Rust/CUDA measurements are tracked separately in issue #272.

### Native CUDA replay

The loader at `37fbee4` expands signed Q6 to I8 once while loading. The RTX PRO 4500 (32 GB) replay used the same 33-, 30-, 23- and 43-token prompts as the Q8 benchmark, greedy target-only generation, 128 generated IDs per request and four cycles. The table shows each prompt's median over the last three cycles. Prefill includes the first token. Decode measures the remaining 127 tokens.

| Prompt tokens | Q8 prefill | Q6 prefill | Q8 decode | Q6 decode |
|---:|---:|---:|---:|---:|
| 33 | 100.69 | 101.13 | 41.02 | 42.52 |
| 30 | 64.33 | 72.58 | 24.33 | 25.18 |
| 23 | 62.83 | 69.51 | 24.73 | 24.60 |
| 43 | 90.80 | 97.62 | 32.64 | 31.93 |

All rates are tokens/s. Both runs reached **33,390,854,144 bytes** of sampled process VRAM. The four prompts produced different greedy continuations between precisions, so changes in expert routing can contribute to the decode timings. The runs were taken at different times. [All request IDs, timings and peak readings](q6-native-pro4500.json.gz)

For the native Q6 engine, the 494-position set on the PRO 4500 scored mean/worst full-vocabulary BF16 KL **0.02943/0.31572**, top-1 **455/494** and PPL **11.6023**. The separate 233-position set on the RTX 5070 Ti scored **0.04180/0.58470**, **212/233**, PPL **18.2754**. [Scores, reference identities and logit hashes](q6-native-quality.json)

The same matched benchmark on RTX PRO 5000 72GB had 46 full expert layers and 24,077 of 24,576 experts resident in both precisions. Across the four prompt medians, Q8 prefill/decode reached 295.46–331.03 / 98.73–104.89 tokens/s and Q6 reached 298.16–331.35 / 99.28–105.06 tokens/s. Both reached **76,055,314,432 bytes** sampled process VRAM. The peak savings are zero on both tested capacities. Each of the four prompts generated different 128-token continuations between precisions. [Complete PRO 5000 requests](q6-native-pro5000.json.gz)

On PRO 5000 the earlier compact Q4 loader control remains bit-exact at all 233 positions. For Q6, the 233-position logits, row records and eight-token continuations matched RTX 5070 Ti byte-for-byte, while the 494-position files matched PRO 4500. The separate 49-position native Q6 fixture scored mean/worst KL 0.03359/0.31407, top-1 42/49 and PPL 28.7016.

RTX 5060 Ti independently reproduced the same 494-position native Q6 logits, row records and canaries as both RTX PRO cards. The three-file hashes are included in the quality receipt above.
