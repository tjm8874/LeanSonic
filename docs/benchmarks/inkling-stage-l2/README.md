# Singleton gate/up weight cache policy on PRO 5000

The stage-major packed-scale singleton reader touches five contiguous 16-byte weight words per lane across its K iterations. Candidate `7715855` used `__ldcg` for those loads, leaving raw scales on the original path. In the packed entry point, five SASS `LDG.E.128.CONSTANT` instructions became `LDG.E.128.STRONG.GPU`. The eleven scalar `LDG.E.CONSTANT` instructions were unchanged. The compiler still used 64 registers, 6,144 shared bytes including the driver reservation and zero stack bytes in the packed entry point. Applying the policy to the raw-scale entry point too had previously introduced an eight-byte stack frame. The final cubin passed the repository's SASS check.

Both arms ran the official Inkling-2-Mini on the same PRO 5000 72 GB, driver 595.99.02. Baseline: `1a70232`. One sequence, FP16 KV, context 2,048, speculation off, G1/PDL/PDL_ALL on, the same 1,024 input IDs and 32 forced history steps. Five alternating ABBA/BAAB rounds with four fresh processes per round and seven timed requests per process after one warmup. The four fixed-input outputs were bit-identical (26,407,656 FP32 logits) and the fixed replay predictions matched on every request.

| Reader | Prefill tok/s | Decode tok/s | Peak GPU bytes |
| --- | ---: | ---: | ---: |
| Parent | 12,795.91 | 139.010 | 18,545,115,136 |
| L2-only weight loads | 12,796.32 | 138.278 | 18,524,143,616 |

The paired decode latency increased 0.5298% (95% interval 0.5154–0.5457%). This experiment stays off the PR. The timing measures the complete engine and does not estimate cache hit rates. [Per-process samples, binary hashes and fixed predictions](pro5000.json.gz) · [Build, fixture and paired-run instructions](../inkling-single-gate/row-lanes/README.md#reproduce-the-gpu-checks)
