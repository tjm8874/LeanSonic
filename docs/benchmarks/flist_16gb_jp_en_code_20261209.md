# `Qwen4-35B-A3B` `16GB-JP-EN-Code` FLIST-v2 Non-Uniform `{2.5, 3.0, 3.5, 4.0} bpw` Receipt (`#622`, `2026-12-09` UTC)

- **Date (UTC)**: `2026-12-09`
- **Issue**: `#622`
- **Model**: `Qwen/Qwen4-35B-A3B` (`40` layers, `256` experts/layer = `10,240` experts, `hidden = 2048`, `moe_ff = 512`, `top_k = 8`)
- **Format**: `flist_v2` (`--scale-mode u8`, `half_bpw ∈ {5, 6, 7, 8}` = `{2.5, 3.0, 3.5, 4.0} bpw`, 100% compatible with existing `sm_120a` kernels)
- **Quantization Parameters**: `--profile 16gb-jp-en-code --calib <qwen4_jp_en_code.fcal> --scale-mode u8 --beam 64 --cd-iters 4 --device cuda`
- **Calibration**: `16,384` tokens (`~33%` Japanese, `~33%` English, `~34%` Code; permissive MIT corpus disjoint from eval fixtures) captured directly from `Qwen4-35B-A3B-BF16` (`40/40 VRAM` on `RTX PRO 5000 72 GB`, `44.12 s`, `2,570 MiB` `.fcal`)
- **Allocation Breakdown**: `2.5 bpw = 4,094` (`40.0%`), `3.0 bpw = 3,280` (`32.0%`), `3.5 bpw = 1,638` (`16.0%`), `4.0 bpw = 1,228` (`12.0%`) → exact **`avg_bpw = 3.0000`**, **`total_moe_bytes = 11.602 GiB <= 11.65 GiB`**, overall quantization SNR **`16.000 dB`** (`L00–L03`: `17.33–17.96 dB`, `L36–L39`: `17.39–18.52 dB`), pack SHA-256 `36ffce188866ff490e470b16f78863071120fdc46a3f18e85e8b28badc23aefb`
- **JSON Receipt**: [`flist_16gb_jp_en_code_20261209.json`](./flist_16gb_jp_en_code_20261209.json)

---

## 1. 3-Domain BF16 `eval-kld` Comparison (Before Uniform `3.0 bpw` vs After `16GB-JP-EN-Code`)

Evaluated against `Qwen4-35B-A3B-BF16` teacher references (`--ctx 512`, `FP16` KV, `PresetA-Q8FP8` dense, identical non-MoE weights):

| Domain (Held-Out) | Metric | Before (Uniform `3.0 bpw`) | After (`16GB-JP-EN-Code`) | Delta |
| :--- | :--- | ---: | ---: | :--- |
| **Japanese (`ja_multi`, `1,020` rows)** | **Mean KLD** | `0.31180` | **`0.20889`** | **`-33.0%` WIN ★** |
| | **Median KLD** | `0.13028` | **`0.08106`** | **`-37.8%` WIN ★** |
| | **p99 KLD** | `2.22108` | **`1.46657`** | **`-34.0%` WIN ★** |
| | **Top-1 Agreement** | `80.10%` (`817/1020`) | **`84.31%` (`860/1020`)** | **`+4.22 pp` WIN ★** |
| | **PPL (BF16 ref `9.125`)** | `11.326` (`+24.1%`) | **`10.286` (`+12.7%`)** | **Nearly `-50%` PPL distortion** |
| **English (`en_eval`, `765` rows)** | **Mean KLD** | `0.03315` | `0.03793` | `+14.4%` (small abs `+0.0048`) |
| | **Median KLD** | `0.000166` | **`0.000159`** | **`-4.4%`** |
| | **Top-1 Agreement** | `98.17%` (`751/765`) | `97.78%` (`748/765`) | `-0.39 pp` |
| | **PPL (BF16 ref `1.2175`)** | `1.1925` (`-2.06%`) | **`1.2181` (`+0.05%`)** | **`40×` closer to BF16 PPL ★** |
| **Code (`real_code_16k`, `1,020` rows)** | **Mean KLD** | `0.001381` | **`0.001152`** | **`-16.6%` WIN ★** |
| | **Median KLD** | `0.0000141` | **`0.0000106`** | **`-24.7%` WIN ★** |
| | **Max KLD** | `0.4035` | **`0.2113`** | **`-47.6%` WIN ★** |
| | **Top-1 Agreement** | `99.90%` (`1019/1020`) | `99.71%` (`1017/1020`) | `-0.19 pp` |
| **3-Domain Mean KLD (Unweighted)** | **Mean KLD** | `0.11544` | **`0.08266`** | **`-28.4%` WIN ★** |

---

## 2. Physical `RTX 5070 Ti 16 GB` Zero-Spill & `N = 3` ABBA Speed Trade-Off

| Hardware / Workload | Before (Uniform `3.0 bpw`) | After (`16GB-JP-EN-Code`) | Notes |
| :--- | ---: | ---: | :--- |
| **`RTX 5070 Ti 16 GB` (`8K` `PresetB` + `--kv nvfp4` + `--ple-quant iq4_nl`)** | `40/40 VRAM` | **`40/40 VRAM` (`14.39 / 15.47 GiB`, `0` spill)** | `10.73 GiB` THP Host PLE (`128/128`), `0 B` SSD I/O |
| **`RTX 5070 Ti 16 GB` (`16K` `PresetB` + `--kv nvfp4`)** | `40/40 VRAM` | **`40/40 VRAM` (`14.48 / 15.47 GiB`, `0` spill)** | `16K` Prefill `1,820.7 tok/s`, Decode `139.5 tok/s` |
| **`RTX 5070 Ti 16 GB` Solo (`synth:64`, `PresetB`, `--kv nvfp4`)** | — | **`143.2 tok/s`** (`6.98 ms/tok`, `run 0..2` `0-ULP`) | Same-GPU `tokens_sha256 = ae00620f...` (`3/3` identical) |
| **`RTX PRO 5000 72 GB` `N = 3` Interleaved `ABBA` (`synth:256`, `PresetB`, `--kv nvfp4`)** | **`197.4 tok/s`** (`5.07 ms/tok`) | **`172.3 tok/s`** (`5.80 ms/tok`, `-12.7%`) | Expected physics: hot routed experts run at `3.5–4.0 bpw` (`~3.65 bpw` dynamic avg vs `3.00 bpw` static) |

> **Speed vs Quality Trade-Off Note**: Because `16GB-JP-EN-Code` places `4.0 bpw` (`12%`) and `3.5 bpw` (`16%`) on the hottest/most-frequently-routed JP/EN/Code experts and `2.5 bpw` (`40%`) on cold experts, static VRAM stays exact at `11.602 GiB` (`40/40 VRAM` Zero-Spill on `16 GB`), while average **dynamic routed bitrate per decode token** rises from `3.00 bpw` to `~3.65 bpw` (`-12.7%` Solo tok/s on `N = 3` ABBA in exchange for **`-33.0%` Japanese KLD** and **`-28.4%` 3-domain KLD**). Users prioritizing maximum raw tok/s can keep uniform `3.0 bpw`, while users prioritizing JP/EN/Code quality within `16 GB` Zero-Spill select `--profile 16gb-jp-en-code`.

---

## 3. Gates 1–5 Verification Summary

- **Gate 1 (Formal)**: Added `flist_16gb_nonuniform_byte_conservation` and `flist_16gb_four_rung_tile_alignment` in `spec/LeanSonic/Proofs/FlistQuant.lean` (`2,292` Lean 4 theorems, `0 sorry`, `0` custom axioms).
- **Gate 2 (Static & Hygiene)**: `./tools/check_all_gates.sh` `[ALL GATES PASSED]`, `tools/check_hygiene.py` `0 violations`.
- **Gate 3 (Parity, Needle & Memcheck)**:
  - `compute-sanitizer --tool memcheck --padding 65536` (`16GB-JP-EN-Code` × `--kv nvfp4` × `--ple-quant iq4_nl`): **`0 errors`**.
  - `128K` 4-depth Needle (`--kv nvfp4`, `canary --long`): **`4/4 HIT`** (`short_tokyo`, `needle_16k_50`, `needle_128k_50` `8,960 tok/s`, `needle_128k_90` `8,941 tok/s`, `0` non-finite logits, `0` repeat loops).
  - Same-GPU determinism: `3/3` bit-exact `0-ULP` SHA-256 (`tokens_sha256` & `final_logits_sha256`) on `RTX 5070 Ti 16 GB`.
- **Gate 5 (Multi-Feature QA)**: `16GB-JP-EN-Code` × `--kv nvfp4` × `--ple-quant iq4_nl` × `DFlash 2 --spec auto` 10-turn JP / EN / Rust / Python / JSON / SQL / CUDA / TypeScript generation completed with `0` mojibake and `0` repetition collapse.
