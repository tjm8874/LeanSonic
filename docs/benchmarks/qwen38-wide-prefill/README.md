# Qwen3.8 wide prefill on Blackwell

Wave 1 of #296 compares main `7fca109` (A) with `eeb45d3` (B), using the same Qwen3.8-Flash-Next model pack and Engram GPU gather implementation. All 48 expert layers fit in VRAM on the RTX PRO 5000 72 GB in the throughput runs. The 128 Engram shards used 27.6 GiB of pinned host memory. The timing harness disables the MTP drafter.

## Prefill throughput

| Input tokens | A ms | B ms | A tok/s | B tok/s | Throughput ratio | Paired time reduction (95% CI) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 1,090.6 | 267.3 | 469.5 | 1,915.1 | 4.08× | 75.49% (+75.45% to +75.52%) |
| 1,024 | 2,194.9 | 515.5 | 466.5 | 1,986.2 | 4.26× | 76.51% (+76.49% to +76.55%) |
| 2,048 | 4,448.4 | 1,079.4 | 460.4 | 1,897.3 | 4.12× | 75.73% (+75.70% to +75.77%) |

## Decode after prefill

All arms consumed the same 32 continuation tokens. Positive percentages indicate less elapsed time.

| Input tokens | A ms / 32 tokens | B ms / 32 tokens | Paired time reduction (95% CI) |
| ---: | ---: | ---: | ---: |
| 512 | 218.22 | 218.13 | 0.04% (+0.01% to +0.08%) |
| 1,024 | 240.35 | 240.18 | 0.07% (+0.04% to +0.11%) |
| 2,048 | 358.19 | 357.36 | 0.23% (+0.09% to +0.48%) |

At 512 and 2,048 tokens the first greedy IDs matched across all measured runs. At 1,024 the baseline first picked 2354 in 20/20 warm measurements. The candidate picked 2354 in 18/20, 523 once and 278 once. The final ID was 248046 throughout. The first prediction can vary on repeated runs of the same prompt. [Raw warm timings for all 20 arms](abba.json).

## BF16 reference and hardware canaries

Each long-context row covers the same 510 scored token positions. Lower KL divergence and perplexity are better. The top-1 count is the number of predictions that agree with the upstream BF16 reference.

| GPU / build | Mean KL | p99 KL | Maximum KL | Perplexity | Top-1 / 510 |
| --- | ---: | ---: | ---: | ---: | ---: |
| PRO 5000 / base | 0.040914 | 0.686356 | 2.317483 | 1.109098 | 498 |
| PRO 5000 / wide | 0.035492 | 0.560819 | 2.390418 | 1.100423 | 495 |
| PRO 4500 / base | 0.040914 | 0.686356 | 2.317483 | 1.109098 | 498 |
| PRO 4500 / wide | 0.036248 | 0.559741 | 2.390391 | 1.100396 | 496 |

Mean and p99 KL fell on both GPUs. Maximum KL rose, and top-1 agreement fell on both GPUs. On the four short fixtures (16 scored positions), the baseline and candidate metrics were identical on each card.

The PRO 5000 returned `Tokyo` with speculative token-ID parity and found `RAVEN-731` midway through the 16,384-token prompt. Both builds returned zero nonfinite logits. The needle case took 49.21 s in A and 14.37 s in B. These are single canary runs.

## Resource and correctness checks

- The Qwen cubin grew from 1,473,504 to 1,676,216 bytes. The highest GPU memory readings from two-second hardware samples during timing were 72,112 MiB (A) and 72,614 MiB (B). These samples can miss short allocation peaks.
- Lean checked the new resource, indexing, and chunk bounds. The immutable-core and axiom checks, Rust formatting, Clippy, workspace tests, and four portable 0-ULP invariants passed.
- The compiled Qwen and Engram cubins passed the SASS audit. The 14 new kernels had zero stack bytes and spill traffic. The three-stage packed GEMM had 6 LDGSTS, 12 LDSM and 16 HMMA instructions in the compiled image.
- On the RTX PRO 4500 32 GB, Compute Sanitizer reported zero errors for all 14 exact-size cases and returned the expected 77 for all 14 deliberately undersized controls. The RTX 5070 Ti and RTX 5060 Ti (16 GB each) passed all 14 positive kernel cases. Full-model results here cover the PRO cards only.
- The 512-token serial comparison on both PRO cards produced finite logits and greedy token 198 in both paths (maximum absolute logit difference 1.12751, KL from serial to wide 0.03040). Last logits and position survived KV growth from 4,096 to 8,192. The PRO 4500 also passed with host-resident Engram.

## CLI benchmark

The standard `bench --tokens synth:512 --gen 64 --repeat 3` command gave warm mean prefill 1089.80 → 268.88 ms and greedy decode 430.92 → 430.88 ms for 64 output tokens. The first 33 generated IDs matched. Output first diverged at token 34 (47739 vs 4055). The throughput table uses fixed histories to keep the measured decode workload comparable.

## Measurement method

The comparison uses the same 22-shard Qwen3.8-Flash-Next pack, driver 595.99.02 and CUDA 13.0.88. The config SHA-256 is `4efd5f41c47e8de9f55c678df4a237cbbc78e4d517dad42a906889f7d94f79a2`. The safetensors index SHA-256 is `0b37487255d00aaedc4645c250ace38527ee8ebc17cbb758a6e869289ca510db`.

For throughput, build `crates/leansonic-core/examples/qwen38_prefill_abba.rs` against each revision. Copy the example into the baseline checkout before building it. Compile `kernels/qwen38_sm120.cu` with `nvcc -O3 -arch=sm_120a -I kernels -cubin` and select the matching output with `LEANSONIC_QWEN38_CUBIN_PATH`. Supply the common Engram cubin from `kernels/qwen38_engram_sm120.cu` through `LEANSONIC_QWEN38_ENGRAM_CUBIN_PATH`. Run under the physical GPU lock with `CUDA_DEVICE_ORDER=PCI_BUS_ID` and the matching `CUDA_VISIBLE_DEVICES`.

```sh
cargo build --release --workspace --bins --tests
cargo build --release -p leansonic-core --example qwen38_prefill_abba
target/release/examples/qwen38_prefill_abba "$MODEL_DIR"
```

Each of the five rounds starts a fresh process for each arm in baseline, candidate, candidate, baseline order. Within one process the example tests 512, 1,024 and 2,048 input tokens. It resets the engine before every repeat, discards repeat zero, and reports both measured repeats. Every arm consumes the same 32 teacher-forced decode token IDs. Prefill includes host staging and synchronization. Model load time is excluded. The paired confidence intervals use the repository's `ci/abba_stat_gate.py` and describe reduction in elapsed time.

## Quality fixtures

The four short cases use the existing upstream BF16 reference (`1138516f0ffa3779c6b66633b0b56f58640310f8d210eb364a6dbf167686c7ae`). Their 10-token contexts exercise the narrow path. The wide-path comparison uses two 512-token sequences with 510 scored distributions. The upstream BF16 model and tokenizer revision is `812d96e10a0dd82b69d749e68693698cf6c36daa`. The reference SHA-256 is `549a9f8e3c9a032cf8f5b48ff5fef84ba67379f792e6640a9b7ea58190f391ca`.

For each of the following texts, append a single space, repeat 20 times, tokenize without special tokens, and keep the first 512 IDs. The reference uses full-vocabulary upstream BF16 logits from causal forward passes. The evaluator prefills IDs 0 through 256 and then scores positions 256 through 510 with teacher forcing.

- English fixture — An observatory recorded the time, the instrument, and the brightness of each star. The morning shift noticed a difference between two exposures and checked both the weather and the calibration notes.
- Japanese fixture — 各駅の時刻表を確認して、乗り換えに必要な時間を調べた。午前の列車は予定通りに発車したが、午後の列車は強い風の影響で遅れた。駅員は最新の運行情報を案内した。

The report includes mean and p99 KL, perplexity and top-1 counts. These two repetitive fixtures cover the wide execution path and provide a limited sample of generation quality.
