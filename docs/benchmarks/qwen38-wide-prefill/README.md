# Qwen3.8 wide prefill on Blackwell

Wave 1 of #296 compares main `7fca109` (A) with `564cf0c` (B), using the same Qwen3.8-Flash-Next model pack and Engram GPU gather implementation. All 48 expert layers fit in VRAM on the RTX PRO 5000 72 GB in the throughput runs. The 128 Engram shards used 27.6 GiB of pinned host memory. The timing harness disables the MTP drafter.

## Prefill throughput

| Input tokens | A ms | B ms | A tok/s | B tok/s | Throughput ratio | Paired time reduction (95% CI) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 1,091.0 | 267.5 | 469.3 | 1,914.1 | 4.08× | 75.48% (+75.45% to +75.52%) |
| 1,024 | 2,195.5 | 516.0 | 466.4 | 1,984.5 | 4.25× | 76.50% (+76.46% to +76.54%) |
| 2,048 | 4,449.5 | 1,081.2 | 460.3 | 1,894.3 | 4.12× | 75.70% (+75.68% to +75.73%) |

## Decode after prefill

All arms consumed the same 32 continuation tokens. Positive percentages indicate less elapsed time.

| Input tokens | A ms / 32 tokens | B ms / 32 tokens | Paired time reduction (95% CI) |
| ---: | ---: | ---: | ---: |
| 512 | 218.14 | 218.13 | 0.00% (-0.01% to +0.02%) |
| 1,024 | 240.30 | 240.60 | -0.13% (-0.52% to +0.07%) |
| 2,048 | 357.76 | 357.35 | 0.11% (+0.08% to +0.15%) |

After the 1,024-token prefill, 32 decode steps took 0.31 ms longer on average (0.13%). Its paired time-reduction interval crossed zero and its lower end was below the repository threshold of −0.50%. The separate decode diagnostic therefore failed at this length. All three prefill comparisons passed.

The first greedy ID at 1,024 tokens was 2354 in 20/20 baseline and 20/20 candidate warm runs. In a separate candidate process, 120/120 resets with the same prompt produced 2354. [Raw warm timings for all 20 arms](abba.json).

## BF16 reference and hardware canaries

Each long-context row covers the same 510 scored token positions. Lower KL divergence and perplexity are better. The top-1 count is the number of predictions that agree with the upstream BF16 reference.

| GPU / build | Mean KL | p99 KL | Maximum KL | Perplexity | Top-1 / 510 |
| --- | ---: | ---: | ---: | ---: | ---: |
| PRO 5000 / base | 0.040914 | 0.686356 | 2.317483 | 1.109098 | 498 |
| PRO 5000 / wide | 0.035492 | 0.560819 | 2.390418 | 1.100423 | 495 |
| PRO 4500 / base | 0.040914 | 0.686356 | 2.317483 | 1.109098 | 498 |
| PRO 4500 / wide | 0.036248 | 0.559741 | 2.390391 | 1.100396 | 496 |

Mean and p99 KL fell on both GPUs. Maximum KL rose, and top-1 agreement fell on both GPUs. On the four short fixtures (16 scored positions), the baseline and candidate metrics were identical on each card.

The PRO 5000 returned `Tokyo` with speculative token-ID parity and found `RAVEN-731` midway through the 16,384-token prompt. Both builds returned zero nonfinite logits. The needle case took 49.15 s in A and 13.12 s in B. These are single canary runs.

## Resource and correctness checks

- Compute Sanitizer Racecheck reported a read/write race in the batched router softmax before the fix (28 read/write hazards grouped into one error). A CTA barrier now separates the shared maximum read from reuse of the reduction slot. Racecheck on the same compiled-kernel fixture reported zero errors and zero warnings after the fix.
- The Qwen cubin grew from 1,473,504 to 1,676,232 bytes. The highest GPU memory readings from two-second hardware samples during timing were 72,112 MiB (A) and 72,614 MiB (B). These samples can miss short allocation peaks.
- Lean checked the new resource, indexing, and chunk bounds. The immutable-core and axiom checks, Rust formatting, Clippy, workspace tests, and four portable 0-ULP invariants passed.
- The compiled Qwen and Engram cubins passed the SASS audit. The 14 new kernels had zero stack bytes and spill traffic. The three-stage packed GEMM had 6 LDGSTS, 12 LDSM and 16 HMMA instructions in the compiled image.
- On the RTX PRO 4500 32 GB, Compute Sanitizer reported zero errors for all 14 exact-size cases and returned the expected 77 for all 14 deliberately undersized controls. The RTX 5070 Ti and RTX 5060 Ti (16 GB each) passed all 14 positive kernel cases. Full-model results here cover the PRO cards only.
- The 512-token serial comparison on both PRO cards produced finite logits and greedy token 198 in both paths (maximum absolute logit difference 1.12751, KL from serial to wide 0.03040). Last logits and position survived KV growth from 4,096 to 8,192. The PRO 4500 also passed with host-resident Engram.

## CLI benchmark

The standard `bench --tokens synth:512 --gen 64 --repeat 3` command gave warm mean prefill 1090.00 → 266.03 ms and greedy decode 430.94 → 430.69 ms for 64 output tokens. The first 33 generated IDs matched. Output first diverged at token 34 (47739 vs 4055). The throughput table uses fixed histories to keep the measured decode workload comparable.

## Router repeatability check

For the repeatability run, use the same release-mode harness and model as the ABBA comparison. Set the input-length loop to `[1024]` and the repeat loop to `0..120`. Reset before each prompt and record the first greedy token. The pre-fix candidate produced three different first IDs in an independent 30-run check.

To check the shared-memory fix independently, build the CUDA-enabled release test binary for `leansonic-core`, select the matching Qwen cubin and run the batched softmax fixture under the physical GPU lock. Set `TEST_BIN` to the executable printed by `cargo test --release -p leansonic-core --lib --no-run`.

```sh
LEANSONIC_EXACT_ONLY=q38_softmax_topk10_batch compute-sanitizer --tool racecheck --racecheck-report analysis --error-exitcode 77 "$TEST_BIN" qwen38_gpu::tests::exact_size::exact_size_qwen38_kernels --exact --ignored --nocapture
```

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
