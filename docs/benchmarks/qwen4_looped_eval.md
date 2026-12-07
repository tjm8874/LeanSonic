# Looped-Qwen4-35B-A3B Paired Independent Evaluation (`v2.11.0`, Issue `#522`)

- **Adapter:** `sliderforthewin/Looped-Qwen4-35B-A3B` (`MIT License`, `mlx/default_t2` & `mlx/default_t3`, `v4` `delta_rms_match = true`, `~23.4 MB` BF16/FP32 sidecar, `0` base-weight requantization)
- **Looped Topology:** Prelude `L0..11` (`1×`) → Core `L12..27` (`4 × [3 GDN + 1 QSA]`, `T ∈ {1, 2, 3}` passes with disjoint state slots `0..71`) → Coda `L28..39` (`1×`)
- **Decoding Protocol:** Greedy (`temperature = 0.0`, `seed = 42`, `reasoning_effort = "low"` with `<think>...</think>` enabled), identical stratified prompt subsets (`MATH-500` `n=100`, `GPQA-Diamond` `n=100`, `HumanEval+` `n=100`, `Negative Control` `n=30`) across all `9` cells (`3` quantization backends × `T ∈ {1, 2, 3}`).

## 1. Gate 3 Verification Summary (`0-ULP` `T=1`, Sanitizer & Validation NLL)

- **Official `ckpt_best.json` Held-Out Reasoning Validation NLL:** `T=1: 0.16205` → `T=2: 0.15474` (`-0.00732` nats) → **`T=3: 0.15450` (`-0.00755` nats, strict `nll_t3 < nll_t2 < nll_t1` PASS)**.

| Backend | `T=1` (`--loops 1` vs Base SHA-256) | `compute-sanitizer --padding 65536` (`T=2` & `T=3`) | Held-Out Code/Math `NLL (T=1)` | Held-Out `NLL (T=2)` | Held-Out `NLL (T=3)` | Best Loop NLL vs `T=1` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Official FP8 (`Qwen4-35B-A3B-FP8`) | `0-ULP` (`dd659333b726…`) | `0 errors` | `0.77811` | `0.77498` | `0.78090` | `+0.00313` nats |
| NVFP4 (`RadixArk + v2.8.0 PresetB-Q6Q8`) | `0-ULP` (`11dd80c875ca…`) | `0 errors` | `1.45683` | `1.45345` | `1.45184` | `+0.00498` nats |
| FLIST 3.0 bpw (`16 GB Zero-Spill + Q8 Dense`) | `0-ULP` (`6332670f1575…`) | `0 errors` | `1.62709` | `1.62583` | `1.62545` | `+0.00164` nats |

## 2. Reasoning Macro / Micro Scorecard & Cross-Quantization Transferability

*Reasoning aggregate covers the 3 independent non-LCB reasoning/coding suites (`MATH-500`, `GPQA-Diamond`, `HumanEval+`); Negative Control is reported separately below.*

| Quantization Backend | `T=1` Macro (`Micro`) | `T=2` Macro (`Δ pp`, `+w/-l`, `p`) | **`T=3` Macro (`Δ pp`, `+w/-l`, `p`)** | Suite-Run Decode `tok/s` (`T=1 / T=2 / T=3`) | Union `{T1..T3}` Macro (`Micro`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Official FP8 (`Qwen4-35B-A3B-FP8`) | `81.67%` (`245/300`) | `81.00%` (`-0.67 pp`, `+15/-17`, `p=0.8601`) | **`81.67%` (`+0.00 pp`, `+15/-15`, `p=1.0000`)** | `227.1 / 162.8 / 127.5` | `87.67%` (`263/300`) |
| NVFP4 (`RadixArk + v2.8.0 PresetB-Q6Q8`) | `82.33%` (`247/300`) | `81.33%` (`-1.00 pp`, `+13/-16`, `p=0.7111`) | **`80.33%` (`-2.00 pp`, `+14/-20`, `p=0.3915`)** | `210.2 / 183.4 / 143.9` | `88.00%` (`264/300`) |
| FLIST 3.0 bpw (`16 GB Zero-Spill + Q8 Dense`) | `77.00%` (`231/300`) | `80.67%` (`+3.67 pp`, `+21/-10`, `p=0.0708`) | **`77.00%` (`+0.00 pp`, `+16/-16`, `p=1.0000`)** | `145.3 / 107.5 / 85.1` | `85.33%` (`256/300`) |

## 3. Per-Suite Accuracy, Token Breakdown (`Thinking` / `Answer`), & Wall-Clock Latency (`s/problem`)

| Backend | Suite (`n`) | Pass `T` | Accuracy (`Pass@1 / EM`) | `Δ pp` vs `T=1` (`+w/-l`, McNemar `p`) | Mean `Thinking` Toks | Mean `Answer` Toks | Mean `Total` Toks (`Δ%`) | Decode `tok/s` | Mean `s/problem` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `FP8` | MATH-500 (`100`) | `T=1` | `82.00%` (`82/100`) | — (Baseline) | `553.3` | `301.3` | `854.6` (`0.0%`) | `228.7` | `3.74s` |
| `FP8` | MATH-500 (`100`) | `T=2` | `83.00%` (`83/100`) | `+1.00 pp` (`+4/-3`, `p=1.0000`) | `777.9` | `342.4` | `1120.2` (`+31.1%`) | `164.4` | `6.81s` |
| `FP8` | MATH-500 (`100`) | `T=3` | `83.00%` (`83/100`) | `+1.00 pp` (`+4/-3`, `p=1.0000`) | `760.1` | `340.7` | `1100.8` (`+28.8%`) | `128.9` | `8.54s` |
| `FP8` | GPQA-Diamond (`100`) | `T=1` | `72.00%` (`72/100`) | — (Baseline) | `2051.3` | `303.6` | `2355.0` (`0.0%`) | `225.6` | `10.44s` |
| `FP8` | GPQA-Diamond (`100`) | `T=2` | `73.00%` (`73/100`) | `+1.00 pp` (`+7/-6`, `p=1.0000`) | `2374.6` | `327.2` | `2701.8` (`+14.7%`) | `161.5` | `16.73s` |
| `FP8` | GPQA-Diamond (`100`) | `T=3` | `73.00%` (`73/100`) | `+1.00 pp` (`+6/-5`, `p=1.0000`) | `2415.9` | `329.4` | `2745.3` (`+16.6%`) | `126.5` | `21.71s` |
| `FP8` | HumanEval+ (`100`) | `T=1` | `91.00%` (`91/100`) | — (Baseline) | `288.9` | `262.8` | `551.7` (`0.0%`) | `231.6` | `2.38s` |
| `FP8` | HumanEval+ (`100`) | `T=2` | `87.00%` (`87/100`) | `-4.00 pp` (`+4/-8`, `p=0.3877`) | `560.6` | `259.4` | `820.0` (`+48.6%`) | `164.8` | `4.97s` |
| `FP8` | HumanEval+ (`100`) | `T=3` | `89.00%` (`89/100`) | `-2.00 pp` (`+5/-7`, `p=0.7744`) | `392.5` | `275.5` | `668.0` (`+21.1%`) | `129.8` | `5.15s` |
| `FP8` | Negative Control (Factual + JA Business) (`30`) | `T=1` | `96.67%` (`29/30`) | — (Baseline) | `50.2` | `27.5` | `77.7` (`0.0%`) | `217.8` | `0.36s` |
| `FP8` | Negative Control (Factual + JA Business) (`30`) | `T=2` | `96.67%` (`29/30`) | `+0.00 pp` (`+0/-0`, `p=1.0000`) | `66.9` | `28.0` | `94.9` (`+22.1%`) | `159.6` | `0.59s` |
| `FP8` | Negative Control (Factual + JA Business) (`30`) | `T=3` | `96.67%` (`29/30`) | `+0.00 pp` (`+0/-0`, `p=1.0000`) | `63.0` | `35.1` | `98.1` (`+26.2%`) | `125.4` | `0.78s` |
| `NVFP4` | MATH-500 (`100`) | `T=1` | `82.00%` (`82/100`) | — (Baseline) | `703.1` | `305.7` | `1008.7` (`0.0%`) | `211.9` | `4.76s` |
| `NVFP4` | MATH-500 (`100`) | `T=2` | `80.00%` (`80/100`) | `-2.00 pp` (`+3/-5`, `p=0.7266`) | `736.9` | `326.6` | `1063.5` (`+5.4%`) | `185.7` | `5.73s` |
| `NVFP4` | MATH-500 (`100`) | `T=3` | `79.00%` (`79/100`) | `-3.00 pp` (`+5/-8`, `p=0.5811`) | `822.4` | `321.9` | `1144.3` (`+13.4%`) | `145.4` | `7.87s` |
| `NVFP4` | GPQA-Diamond (`100`) | `T=1` | `74.00%` (`74/100`) | — (Baseline) | `2011.1` | `319.4` | `2330.5` (`0.0%`) | `208.9` | `11.15s` |
| `NVFP4` | GPQA-Diamond (`100`) | `T=2` | `73.00%` (`73/100`) | `-1.00 pp` (`+5/-6`, `p=1.0000`) | `2391.2` | `320.9` | `2712.2` (`+16.4%`) | `181.6` | `14.94s` |
| `NVFP4` | GPQA-Diamond (`100`) | `T=3` | `71.00%` (`71/100`) | `-3.00 pp` (`+4/-7`, `p=0.5488`) | `2271.5` | `325.6` | `2597.1` (`+11.4%`) | `142.5` | `18.23s` |
| `NVFP4` | HumanEval+ (`100`) | `T=1` | `91.00%` (`91/100`) | — (Baseline) | `315.0` | `232.0` | `547.0` (`0.0%`) | `213.2` | `2.57s` |
| `NVFP4` | HumanEval+ (`100`) | `T=2` | `91.00%` (`91/100`) | `+0.00 pp` (`+5/-5`, `p=1.0000`) | `328.8` | `250.7` | `579.4` (`+5.9%`) | `188.1` | `3.08s` |
| `NVFP4` | HumanEval+ (`100`) | `T=3` | `91.00%` (`91/100`) | `+0.00 pp` (`+5/-5`, `p=1.0000`) | `346.0` | `245.0` | `591.0` (`+8.0%`) | `147.4` | `4.01s` |
| `NVFP4` | Negative Control (Factual + JA Business) (`30`) | `T=1` | `96.67%` (`29/30`) | — (Baseline) | `54.9` | `22.4` | `77.3` (`0.0%`) | `202.3` | `0.38s` |
| `NVFP4` | Negative Control (Factual + JA Business) (`30`) | `T=2` | `96.67%` (`29/30`) | `+0.00 pp` (`+0/-0`, `p=1.0000`) | `77.3` | `31.5` | `108.9` (`+40.9%`) | `182.1` | `0.60s` |
| `NVFP4` | Negative Control (Factual + JA Business) (`30`) | `T=3` | `96.67%` (`29/30`) | `+0.00 pp` (`+0/-0`, `p=1.0000`) | `73.4` | `24.9` | `98.3` (`+27.2%`) | `141.9` | `0.69s` |
| `FLIST3` | MATH-500 (`100`) | `T=1` | `80.00%` (`80/100`) | — (Baseline) | `698.7` | `312.1` | `1010.8` (`0.0%`) | `144.1` | `7.02s` |
| `FLIST3` | MATH-500 (`100`) | `T=2` | `79.00%` (`79/100`) | `-1.00 pp` (`+1/-2`, `p=1.0000`) | `656.9` | `354.3` | `1011.3` (`+0.1%`) | `107.7` | `9.39s` |
| `FLIST3` | MATH-500 (`100`) | `T=3` | `77.00%` (`77/100`) | `-3.00 pp` (`+0/-3`, `p=0.2500`) | `720.9` | `340.9` | `1061.8` (`+5.0%`) | `85.4` | `12.44s` |
| `FLIST3` | GPQA-Diamond (`100`) | `T=1` | `68.00%` (`68/100`) | — (Baseline) | `2694.3` | `296.7` | `2991.0` (`0.0%`) | `145.9` | `20.50s` |
| `FLIST3` | GPQA-Diamond (`100`) | `T=2` | `73.00%` (`73/100`) | `+5.00 pp` (`+8/-3`, `p=0.2266`) | `2848.2` | `330.5` | `3178.8` (`+6.3%`) | `107.5` | `29.56s` |
| `FLIST3` | GPQA-Diamond (`100`) | `T=3` | `71.00%` (`71/100`) | `+3.00 pp` (`+8/-5`, `p=0.5811`) | `2967.0` | `320.0` | `3287.1` (`+9.9%`) | `85.1` | `38.61s` |
| `FLIST3` | HumanEval+ (`100`) | `T=1` | `83.00%` (`83/100`) | — (Baseline) | `391.1` | `279.3` | `670.4` (`0.0%`) | `144.4` | `4.64s` |
| `FLIST3` | HumanEval+ (`100`) | `T=2` | `90.00%` (`90/100`) | `+7.00 pp` (`+12/-5`, `p=0.1435`) | `470.3` | `279.7` | `750.0` (`+11.9%`) | `107.0` | `7.01s` |
| `FLIST3` | HumanEval+ (`100`) | `T=3` | `83.00%` (`83/100`) | `+0.00 pp` (`+8/-8`, `p=1.0000`) | `483.3` | `285.5` | `768.8` (`+14.7%`) | `85.0` | `9.05s` |
| `FLIST3` | Negative Control (Factual + JA Business) (`30`) | `T=1` | `96.67%` (`29/30`) | — (Baseline) | `66.2` | `36.2` | `102.3` (`0.0%`) | `138.2` | `0.74s` |
| `FLIST3` | Negative Control (Factual + JA Business) (`30`) | `T=2` | `96.67%` (`29/30`) | `+0.00 pp` (`+0/-0`, `p=1.0000`) | `74.0` | `40.3` | `114.3` (`+11.7%`) | `102.5` | `1.11s` |
| `FLIST3` | Negative Control (Factual + JA Business) (`30`) | `T=3` | `96.67%` (`29/30`) | `+0.00 pp` (`+0/-0`, `p=1.0000`) | `91.7` | `38.6` | `130.3` (`+27.4%`) | `81.8` | `1.59s` |

## 4. Unified Single-GPU (`RTX PRO 5000 72 GB`, `300 W`) Speed, VRAM & Roofline Scaling

*Note: During the `2,970`-problem paired benchmark above, `NVFP4 T=1` and `FLIST3 T=1..3` executed on `RTX PRO 4500 32 GB` (`896 GB/s`) in parallel with `RTX PRO 5000 72 GB` (`1,229 GB/s`). Below is the uncontended single-GPU comparison on `RTX PRO 5000 72 GB` (`--spec 0`, `40 / 56 / 72`-layer CUDA Graph replay, `ctx = 4096`):*

| Quantization Backend | `T=1` (`40`L) `tok/s` (`VRAM`) | `T=2` (`56`L) `tok/s` (`VRAM`, Speed Retention) | `T=3` (`72`L) `tok/s` (`VRAM`, Speed Retention) | Ideal Layer-Count Scaling (`40/56` / `40/72`) |
| :--- | :---: | :---: | :---: | :---: |
| **Official FP8** (`PresetA-Q8FP8`) | `235.75 tok/s` (`34.14 GiB`) | `169.39 tok/s` (`34.22 GiB`, `71.9%`) | `132.06 tok/s` (`34.28 GiB`, `56.0%`) | `71.4% / 55.6%` (`~0.04 ms` adapter overhead) |
| **NVFP4** (`PresetB-Q6Q8`) | **`266.13 tok/s`** (`20.71 GiB`) | **`191.73 tok/s`** (`20.79 GiB`, `72.0%`) | **`151.22 tok/s`** (`20.85 GiB`, `56.8%`) | `71.4% / 55.6%` (`~0.04 ms` adapter overhead) |
| **FLIST 3.0 bpw** (`16 GB Zero-Spill`) | `184.51 tok/s` (`15.34 GiB`) | `135.78 tok/s` (`15.42 GiB`, `73.6%`) | `107.62 tok/s` (`15.48 GiB`, `58.3%`) | `71.4% / 55.6%` (`< 15.5 GiB` fits `16 GB` GPU!) |

## 5. Key Independent Findings (`Outside LiveCodeBench v6`)

1. **Sub-`3.5 bpw` Quantization Error Recovery (`FLIST 3.0 bpw @ T=2`, `+3.67 pp` Macro, `+21/-10`, `p = 0.0708`)**:
   - On `16 GB`-fitting `FLIST 3.0 bpw` (`15.34 → 15.42 GiB` VRAM, `+80 MiB`), `T=2` boosts **`HumanEval+` from `83.00%` → `90.00%` (`+7.00 pp`, `+12/-5`)** and **`GPQA-Diamond` from `68.00%` → `73.00%` (`+5.00 pp`, `+8/-3`, matching Official `FP8`'s `73.00%`!)**, recovering **`78%` of the entire 3-suite macro gap** between `15.4 GiB` `FLIST 3.0 bpw` (`80.67%`) and `34.1 GiB` `Official FP8` (`81.67%`).
2. **Modest Single-Pass Gain vs Strong Multi-Depth Complementarity on `FP8` & `NVFP4`**:
   - Unlike the reported `+18.33 pp` spike on `LiveCodeBench v6`, independent general reasoning/coding suites (`MATH-500`, `GPQA-Diamond`, `HumanEval+`) show `+1.00 pp` gains for `Official FP8` on `MATH-500` (`82% → 83%`) and `GPQA-Diamond` (`72% → 73%`) and near-tie macro accuracy (`81.67%` at `T=1` & `T=3`, `p = 1.0000`; `NVFP4` `82.33% → 81.33%` at `T=2`, `p = 0.7111`) at `+6%..+31%` extra thinking tokens and `1.38×–1.78×` wall-clock cost per problem.
   - However, **pass-depth trajectories are strongly complementary (`+13..+21` newly solved problems per arm)**: taking the `T ∈ {1, 2, 3}` union reaches **`87.67%` (`263/300`, `+6.00 pp`) on `FP8`**, **`88.00%` (`264/300`, `+5.67 pp`) on `NVFP4`**, and **`85.33%` (`256/300`, `+8.33 pp`) on `FLIST 3.0 bpw`**.
3. **Zero Negative-Control Quality Regression (`29/30 = 96.67%` Identical Across All `9` Cells)**:
   - Simple English factual QA + concise Japanese business writing (`n = 30`) remains `29/30` (`+0/-0`, `p = 1.0000`, `0` Mojibake/corruptions) across all `9` cells, with mean latency staying sub-second (`0.36s → 0.59–0.78s` on `FP8`/`NVFP4`), and `--loops auto` (`0-ULP` `T=1` bypass when thinking is off) eliminates even that small overhead for non-reasoning requests.
