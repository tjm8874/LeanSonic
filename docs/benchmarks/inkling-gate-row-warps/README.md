# Assigning the packed NVFP4 gate/up warps by output row

Of 25,055 nonempty 128-token tiles on four Inkling prompts, 15,138 held at most 64 tokens. In the release mapping, short tiles can leave a warp with no MMA work. Commit `ce20b18` assigns each of two warps to an output-row group across all 16 token groups. The weight file, per-output accumulation order and down projection are unchanged. [Observed expert counts](https://github.com/tjm8874/LeanSonic/tree/e429192/docs/benchmarks/inkling-warp-expert-tile)

**Keep the release kernel.** The mean paired prefill latency reduction was 0.1483% (95% interval 0.1435–0.1545%), below the 1% adoption threshold. The 32-step decode result is a control for this prefill-only change.

| RTX PRO 5000 72 GB | Release aa4d429 | Candidate ce20b18 |
| --- | ---: | ---: |
| Prefill, tokens/s | 11,502.47 | 11,519.56 |
| Decode, tokens/s | 140.749 | 140.790 |
| Largest sampled process VRAM, bytes | 18,050,187,264 | 18,056,478,720 |

The official Inkling-2-Mini target shard had SHA-256 `65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1`. Replay used the same README 1,024-token prefix and forced 32-token history, one sequence, context 2,048, FP16 KV, G1, PDL and PDL_ALL, automatic prefill chunk and speculation off. Five alternating ABBA/BAAB rounds used 20 fresh processes, with a warmup and seven timed requests each. All 160 requests produced the same 33 predicted IDs. Timings use the per-process medians of seven timed requests. [Raw phases, predictions, peak samples and paired gate](pro5000.json.gz)

On four full-history fixtures the two cubins returned identical files of 26,407,656 finite FP32 logits on PRO 5000, RTX 5070 Ti and RTX 5060 Ti. SHA-256 was `c94102655deda83f5d243db7cbb49096a0098858eecf3cfb4cee04faccc5e675` for all six files. PRO 5000 held 24/24 expert layers on device. Each GeForce used 21 resident and three mixed layers. This checks equality to the stock quantized engine on these fixtures. No new BF16 corpus evaluation was run.

For reproduction, build baseline and candidate cubins separately and select each from the same stock host with `LEANSONIC_CUBIN_PATH`. The [fixed-history runner, full-vocabulary checker and fixture generation](https://github.com/tjm8874/LeanSonic/tree/af66602/docs/benchmarks/inkling-gate-up-scale-pairs) give the inputs and build commands. Both cubin hashes and input digests are in the raw data. On PRO 4500, the [direct ragged-tile harness](https://github.com/tjm8874/LeanSonic/blob/4d79879/docs/benchmarks/inkling-interleaved-gate-up/check.cu) compared 18 token counts, 1,456,128 finite outputs and 41,472 guards. The two-count quick set compared 158,976 outputs and 4,608 guards under each of memcheck, racecheck, initcheck and synccheck, with zero errors and zero reported race hazards. The trial cubin passed the repository SASS audit.
