# Inkling-2-Mini with one resident gate/up layout

Setting `LEANSONIC_GATE_SINGLE_LAYOUT=1` lets prefill and decode share the same physical NVFP4 gate/up weights. The loader reorders a few experts at a time in existing prefill scratch, copies them back into their original device allocation, then selects the matching readers before graph capture. Each eligible layer still holds a single 339,738,624-byte weight plane. There is no new device allocation for the permutation. The flag takes precedence over the optional duplicate gate cache. Unsupported cubins, raw scales, scalar decode, ternary up weights and host-backed gate weights keep the original layout. The default remains off.

The [updated four-GPU measurements](row-lanes/README.md) cover the current reader and fallback guards. The current reader passes the decode timing gate on three cards. The original measurements below identify the regression that prompted the change.

## Four-card measurements of the original reader

The official target, identical host executable per A/B pair, v1.0.0 control cubin (`6ea4d68`) and single-layout kernels (`2e992f0`) ran on two Blackwell workstations with driver 595.99.02. Each request prefills 1,024 fixed IDs and advances 32 decode steps on a fixed public-engine continuation. One sequence, context 2,048, FP16 KV, automatic chunk width, G1, PDL and PDL_ALL enabled, speculation off. Each card ran five alternating ABBA/BAAB rounds, four fresh processes per round. Each process contributes its median latency from seven requests after one warmup. Throughputs use the mean of those process medians. Peaks are the largest sampled per-process GPU memory measurements across ten processes per arm.

| GPU | Reordered planes | Prefill tok/s (stock → single) | Decode tok/s (stock → single) | Peak bytes (stock → single) |
| --- | ---: | ---: | ---: | ---: |
| RTX PRO 5000 | 20 | 11,524.82 → 12,861.83 | 139.278 → 138.297 | 18,538,823,680 → 18,534,629,376 |
| RTX PRO 4500 | 20 | 8,779.19 → 9,752.46 | 120.712 → 119.945 | 18,444,451,840 → 18,461,229,056 |
| GeForce RTX 5070 Ti | 17 | 6,423.04 → 6,873.62 | 96.299 → 95.732 | 16,559,112,192 → 16,559,112,192 |
| GeForce RTX 5060 Ti | 17 | 2,810.76 → 3,101.08 | 46.044 → 45.971 | 16,557,015,040 → 16,557,015,040 |

The PRO cards kept 24/24 resident expert layers. On the 16 GB cards 21/24 remained resident and three mixed layers continued using their existing paths. The prefill latency reductions were 10.40%, 9.98%, 6.56% and 9.36% in table order. Decode latency increased by 0.71%, 0.64%, 0.59% and 0.16%. All four prefill comparisons passed the repository's paired gate at a 1% target. All four decode comparisons failed its zero-regression target. Median load times changed by +0.015, +0.015, +0.005 and +0.070 seconds. The fixed 33 predictions matched the control on every one of 160 requests per GPU. The compressed files contain all eight phase pairs per process, NVML peaks, paired bootstrap intervals, token IDs and fixture/cubin hashes. [PRO 5000](pro5000.json.gz) · [PRO 4500](pro4500.json.gz) · [5070 Ti](5070ti.json.gz) · [5060 Ti](5060ti.json.gz)

The earlier public SGLang `9c64454` run on PRO 5000 used the same official weights and history, with FA4, BF16 runtime dtype and radix caching disabled. It measured **12,118.85 tok/s prefill, 130.345 tok/s decode, and 24,012,390,400 peak bytes**. The single-layout run delivered 6.13% higher prefill throughput, 6.10% higher decode throughput and 5,477,761,024 fewer peak bytes. Native uses synchronous engine-call timings and SGLang uses its reported phase counters. Their predictions agreed at 31/33 positions. SGLang quality relative to the native BF16 oracle was not established by this timing run. The shared 14-file distribution is **20,191,643,333 bytes**, including the 19,526,019,168-byte target shard. The v1.0.0 and candidate SM120a cubins occupy 4,906,336 and 5,088,232 bytes respectively, separate from the model distribution. [Public-engine samples and distribution manifest](../inkling-gate-stage-cache/sglang.json.gz)

## Output quality

The four fixed histories contributed 26,407,656 finite FP32 logits per card. Stock and single-layout outputs were byte-identical on each GPU. The PRO output SHA-256 is `5fa27af7846e2b1e86645f9d00753ddbaf3537d13b078f05623ad177f4a3c493` and the GeForce output SHA-256 is `c94102655deda83f5d243db7cbb49096a0098858eecf3cfb4cee04faccc5e675`. The release chooses a different default attention precision on the 16 GB cards. [Attention precision control](../inkling-gate-stage-cache/README.md#quality-and-safety-checks)

On RTX PRO 4500 the single-layout CLI ran the 100-chunk WikiText-2 test oracle (25,500 scored positions). Each ten-chunk result file matched the v1.0.0 control byte for byte. Mean BF16 KL was **0.00298876**, worst KL **0.49989027** (chunk 36, position 375), top-1 agreement **24,909/25,500 (97.682%)** and PPL **7.069446**. On RTX PRO 5000 all eight paired route and fallback checks produced byte-identical token/logit records, including DSpark K=2 generation and two-sequence verify/commit. [Ten batch digests and eight route comparisons](quality.json) · [Per-batch scores](../inkling-gate-stage-cache/bf16-test.json)

## Compact research weights on the 16 GB cards

With the existing **13,407,193,392-byte** target-plus-tokenizer package (target SHA-256 `240faa710451b1d311f3648cd5cc22b2952ae47a569c41b77037f0718b76e20c`), both cards kept 24/24 expert layers resident and reordered all 20 NVFP4 gate planes. Stock-layout and single-layout outputs again matched on all four fixed histories, with the same FP32 file hash on both cards. The package uses different weights from the official build.

A screening run with one process per arm, one warmup and seven fixed-history requests measured 8,389 → 9,231 prefill tok/s and 127.90 → 126.89 decode tok/s on 5070 Ti. On 5060 Ti the rates were 3,968 → 4,608 and 82.32 → 82.06 tok/s. Both cards gave the same BF16 results on the two issue #35 chunks (510 positions). Against the earlier official-weight GeForce control, compact mean KL increased from **0.0050783 to 0.0097005**, worst KL from **0.60836 to 0.98621**, top-1 fell from **502 to 494/510**, and PPL changed from **7.70484 to 7.63898**. This small corpus does not establish equal quality across packages. [Compact inputs, both GPU runs, hashes and scores](compact.json.gz) · [Official two-chunk measurements](../inkling-gate-stage-cache/bf16-geforce-chunks.json)

## Reproduce

Follow the [cubin build, model digest and fixed-input instructions](../inkling-gate-stage-cache/README.md#reproduce). Use the same host for both arms. Set `LEANSONIC_CUBIN_PATH` to the corresponding cubin. Unset both gate flags for the control. Set only `LEANSONIC_GATE_SINGLE_LAYOUT=1` for the candidate. Use `cmp` on the parity output and run the replay separately for timing. Rebuild a v1.0.0 cubin from the v1.0.0 CUDA source for the control.

For the route checks, build the probe from this directory and use distinct, previously unused output paths. Run each configuration twice, switching cubin and layout flag between runs, and compare the saved bytes.

```sh
bench=docs/benchmarks/inkling-gate-stage-cache
cp docs/benchmarks/inkling-single-gate/routes.rs crates/leansonic-core/examples/layout_routes.rs
cargo build --release -p leansonic-core --example layout_routes
target/release/examples/layout_routes "$MODEL" "$bench/inkling-readme1024.ids" widths trial.bin
```

Use the `widths` probe with default settings, with `LEANSONIC_NVFP4_T160_MIN=32`, and with `LEANSONIC_TC_NVFP4=0`. It records prefill and post-verify/decode logits at 12 input widths from 2 to 1,024. Pass route `spec` for a 24-token speculative generation or `multi` with `LEANSONIC_SEQS=2` for interleaved prefill, decode and verify/commit. Use the widths probe again with raw scales, scalar decode, or the legacy cubin for disabled-layout controls.

For the BF16 test use the WikiText-2 512-token test oracle from issue #35 and run `leansonic eval-kld --weights "$MODEL" --ref "$ORACLE" --start-chunk "$START" --chunks 10` for starts 0, 10, …, 90. Use a PRO card for the recorded full-resident attention configuration.

## Singleton decode follow-up

A [32-bit weight-index experiment](https://github.com/tjm8874/LeanSonic/commit/222b736) reduced the disassembled singleton kernel from 824 to 792 instruction slots with 64 registers and no stack or local memory in either version. All fixed-history logits still matched. On RTX PRO 5000 the same five-round ABBA protocol against the single-layout PR showed **138.265 → 137.951 tok/s**, a 0.228% decode latency increase (95% paired interval 0.201–0.254%). Prefill changed by less than 0.01%. The PR retains its original reader. [Matched raw samples, cubin hashes and gate](index32-pro5000.json.gz)
