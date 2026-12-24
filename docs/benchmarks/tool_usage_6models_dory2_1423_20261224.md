# Issue `#1423`: `NVIDIA-Nemotron-Labs-Dory2.0-4B` (`sm_120a`) Verification & 6-Model Tool Usage Cross-Benchmark (`2026-12-24`)

## 1. Hardware & Verification Summary

- **GPUs**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`) & `NVIDIA RTX PRO 4500 32GB Blackwell` (`sm_120a`), exclusive `flock`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`.
- **Lean 4 SSOT (Gate 1)**: `spec/LeanSonic/Proofs/Dory2LoopSpec1423.lean` — **`10,057` theorems across `151` modules (`0 sorry`, `0` custom axioms)**, proving 52-physical / 124-logical (`K=4`) loop architecture, disjoint Target vs Draft GDP (`73` slots) & Attention (`19` slots) state banks, `0-ULP` shared Input-14 seam, GGUF pre-negated `ssm_a` invariant, and `O(1)` rollback bounds.
- **Blackwell `sm_120a` SASS Audit**: All `19/19` kernels in `kernels/dory2_sm120.cu` compiled cleanly with **`STACK: 0`**, **`LOCAL: 0`**, **`0` spills (`ZERO_STL_LDL`)**, and `userSmem <= 2,560 B`.
- **4-Tool `compute-sanitizer` (Exact-Size)**:
  - `memcheck --padding 65536 --error-exitcode 77`: **`0 errors`** (planted OOB red control `rc == 77` confirmed).
  - `synccheck --error-exitcode 77`: **`0 errors`**.
  - `initcheck --error-exitcode 77`: **`0 errors`**.
  - `racecheck --error-exitcode 77`: **`0 hazards displayed (0 errors, 0 warnings)`**.
- **Quantization Fidelity (`Q8_K_XL` `4.00 GiB` vs Official `BF16.gguf` `7.50 GiB`)**:
  - `K = 1`: Top-1 token match `1049 == 1049`, **`KLD = 0.000638`** (`< 0.01`).
  - `K = 4`: Top-1 token match `1049 == 1049`, **`KLD = 0.001753`** (`< 0.01`).
- **`0-ULP` Self-Speculative Parity (`Solo(K) == loop_draft(d=1 -> K)`)**: **`exact_0ulp = true`** across all `K ∈ {2, 3, 4}`; HTTP `vllm_xargs.num_loops == top-level num_loops` verified bit-identically.

---

## 2. `Dory2.0-4B-Q8_K_XL` Interleaved `N=6` ABBA (`K=4`, `gen=128`, `Solo` vs `loop_draft(d=1, gamma=4)`)

| GPU (`sm_120a`) | Weights VRAM | `Solo` (`K=4`) | `loop_draft` (`d=1, gamma=4`) | Speedup (`ABBA N=6`) | Step Decomposition (`ms/rnd`) | Avg Emit |
| :--- | ---: | ---: | ---: | ---: | :--- | ---: |
| **RTX PRO 5000 72 GB** | `4.00 GiB` | `88.76 tok/s` | **`127.44 tok/s`** | **`+43.58%` (`1.44x`, `6/6` wins)** | `37.20 ms` (`draft=22.25, verify=14.39, rb=0.55`) | `4.70 tok/rnd` |
| **RTX PRO 4500 32 GB** | `4.00 GiB` | `69.52 tok/s` | **`99.50 tok/s`** | **`+43.12%` (`1.43x`, `6/6` wins)** | `47.68 ms` (`draft=28.75, verify=18.38, rb=0.55`) | `4.70 tok/rnd` |

### Dynamic Elastic Loop Sweep over OpenAI HTTP (`/v1/chat/completions`, `RTX PRO 5000 72 GB`, `128` tok)

| `num_loops` (`K`) | Logical Layers | `Solo` HTTP (`tok/s`) | `loop_draft` HTTP (`tok/s`) | Gain | Notes |
| :---: | :---: | ---: | ---: | ---: | :--- |
| **`K = 1`** | `52` | `196.72` | `197.20` | `+0.2%` | Auto-disables draft (`dory2_solo_when_k1_1423`) |
| **`K = 2`** | `76` | `70.03` | **`115.90`** | **`+65.5%` (`1.66x`)** | `0-ULP` identical to `K=2 Solo` |
| **`K = 3`** | `100` | `70.18` | **`119.48`** | **`+70.2%` (`1.70x`)** | Best accuracy/speed sweet spot in tool suite |
| **`K = 4`** | `124` | `54.96` | **`90.33`** | **`+64.4%` (`1.64x`)** | Default full-reasoning depth (`0-ULP` parity) |

---

## 3. 6-Model Tool Usage Cross-Benchmark (`RTX PRO 5000 72 GB`, Live OpenAI HTTP `/v1/chat/completions`)

Harness: [`tools/bench_tool_usage_6models_1423.py`](../../tools/bench_tool_usage_6models_1423.py) (`temperature=0.0`, `reasoning_effort="off"`, `LEANSONIC_CTX=24576`).
6 AST-strict categories: (1) Single-Tool Exact Schema, (2) Parallel Tool Calling, (3) Multi-Turn Agentic Loop, (4) Abstention & `tool_choice="none"`, (5) Missing Required Parameter Clarify, (6) `13.7K–19.6K` Long-Context Grounded Tool Extraction.

| Model (LeanSonic Native Backend) | VRAM (incl. 24K KV) | Tool Accuracy | Schema Validity | Short E2E Eff. (`tok/s`) | Long-Ctx Prompt / Time | Total Wall (`s`) | `sec / solved` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Mistral-5-Nano` (`95B-A7B NVFP4 + MTP-3`)** | `50.75 GiB` | **`6/6` (`100.0%`)** | **`100.0%`** | **`255.5`** | `13,872 tok / 2.36 s` | **`5.63 s`** | **`0.94 s`** |
| **`Dory2.0-4B Q8` (`K=3, loop_draft`)** | **`6.80 GiB`** | **`5/6` (`83.3%`)** | **`100.0%`** | `45.2` *(decode `119.5`)* | `19,599 tok / 64.97 s`\* | `75.22 s` | `15.04 s` |
| **`Dory2.0-4B Q8` (`K=4, loop_draft`)** | **`6.80 GiB`** | `4/6` (`66.7%`) | **`100.0%`** | `40.3` *(decode `90.3`)* | `19,599 tok / 74.40 s`\* | `86.22 s` | `21.55 s` |
| **`Dory2.0-4B Q8` (`K=4, Solo`)** | **`6.80 GiB`** | `4/6` (`66.7%`) | **`100.0%`** | `34.0` *(decode `55.0`)* | `19,599 tok / 71.41 s`\* | `85.43 s` | `21.36 s` |
| **`Dory2.0-4B Q8` (`K=2, loop_draft`)** | **`6.80 GiB`** | `4/6` (`66.7%`) | **`100.0%`** | `53.4` *(decode `115.9`)* | `19,599 tok / 53.31 s`\* | `62.27 s` | `15.57 s` |
| **`Dory2.0-4B Q8` (`K=1, Solo`)** | **`6.80 GiB`** | `4/6` (`66.7%`) | `83.3%` | `98.4` *(decode `197.2`)* | `19,599 tok / 27.90 s`\* | `32.95 s` | `8.24 s` |
| **`Muse-Glimmer-1.5-30B` (`NVFP4 + DFlash2`)** | `18.11 GiB` | `4/6` (`66.7%`) | `66.7%` | `194.0` | `13,668 tok / 1.71 s` | `16.32 s` | `4.08 s` |
| **`Inkling-2-Mini` (`NVFP4 + DFlash2`)** | `18.08 GiB` | `2/6` (`33.3%`)\*\* | `33.3%`\*\* | **`268.6`** | `14,415 tok / 1.91 s` | `5.25 s` | `2.62 s` |
| **`Qwen4-35B-A3B` (`NVFP4 + DFlash2`)** | `27.99 GiB` | `2/6` (`33.3%`)\*\* | `33.3%`\*\* | `121.0` | `19,031 tok / 1.75 s` | `5.87 s` | `2.94 s` |
| **`Qwen3.8-Flash-Next` (`3.5bpw + DMTP`)** | `56.28 GiB` | `2/6` (`33.3%`)\*\* | `33.3%`\*\* | `132.9` | `19,024 tok / 3.56 s` | `6.78 s` | `3.39 s` |

### Key Takeaways & Engineering Findings
1. **Ultra-Compact Tool-Calling Champion (`6.80 GiB` VRAM)**: At **`7.5x` smaller VRAM** than `Mistral-5-Nano` (`6.80 GiB` vs `50.75 GiB`, weights `4.00 GiB`), `Dory2.0-4B-Q8` (`K=3`, `loop_draft`) reaches **`5/6` (`83.3%`) exact tool accuracy** and **`100.0%` schema validity**, passing Parallel Tool Calling, Multi-Turn Agentic Loop, Abstention, Missing-Parameter Clarification, and `19.6K` Long-Context Incident Extraction in one compact GGUF.
2. **Frontier Tool-Calling Champion (`50.75 GiB` VRAM)**: `Mistral-5-Nano (95B-A7B NVFP4 + MTP-3)` sweeps **`6/6` (`100.0%`)** at **`255.5 tok/s`** and **`0.94 s / solved task`**.
3. **\*Follow-Up Optimization Identified (`Dory2` Long-Context Prefill)**: `Dory2.0-4B` v1 prefill runs un-tiled NoPE GQA + sequential token-by-token 3-Householder GDP across up to `152` logical layers (`K=4` Target + `K=1` Draft), taking `65–74 s` at `19.6K` tokens; adding SMEM-tiled FA2 + chunkwise WY-GDP prefill is a clean follow-up target.
4. **\*\*Follow-Up Serving Gap Identified (`Qwen4` / `Qwen3.8` / `Inkling-2` OpenAI `tool_calls`)**: Single-slot `Qwen4GpuServingBackend` / `QwenGpuServingBackend` currently leave `tool_calls_json` empty (passing the 2 abstention/clarification tasks, `0/4` on structured `tool_calls` extraction), and `Inkling-2-Mini` under `--effort off` emitted plain text instead of Harmony `<|call|>` tokens. Wiring native `<tool_call>` extraction for single-slot Qwen4/Qwen3.8 backends is cleanly tracked as a follow-up.
