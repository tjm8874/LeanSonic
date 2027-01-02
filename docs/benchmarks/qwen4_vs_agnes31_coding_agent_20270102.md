# `Qwen4-35B-A3B-NVFP4` vs `Agnes-3.1-Flash-NVFP4`: Coding, Agentic Tool Usage & Dual-Blackwell Prefill/Decode Head-to-Head (`v3.16.1`, `2027-01-02`)

## Executive Summary

Matched head-to-head evaluation on the same physical Blackwell GPUs (`NVIDIA RTX PRO 4500 32 GB` and `NVIDIA RTX PRO 5000 72 GB`, identical `LeanSonic v3.16.1` binary, `NVFP4` KV cache, `PresetB-Q6Q8`, `100% 0-ULP` parity) comparing:
- **`Qwen4-35B-A3B-NVFP4`** (`40L`: `30` GDN + `10` QSA, `256` MoE Top-`8`, `22.2 GiB` VRAM, bundled `1L NVFP4 MTP` + external `5L DFlash-2` drafter)
- **`Agnes-3.1-Flash-NVFP4`** (`48L`: `36` GDN + `12` QSA, `256` MoE Top-`8`, `24.2–26.2 GiB` VRAM + `19.07 GiB` Host-RAM `FP8-E4M3` Layer-1 Engram, bundled native `1L NVFP4 MTP`)

### Key Takeaways
1. **Non-Thinking (`reasoning_effort="off"`) Coding & Agentic Overall**: **`Agnes-3.1-Flash-NVFP4` edges out `Qwen4-35B-A3B-NVFP4` at `16/24` (`66.7%`) vs `15/24` (`62.5%`)** — winning **Executable Coding Pass@1 (`8/12 = 66.7%` vs `7/12 = 58.3%`)** with tighter code generation (`-30%–-52%` fewer tokens on LRU/Myers/TopoSort) and **Official 6-Cat Tool Usage (`4/6 = 66.7%` vs `3/6 = 50.0%`)**, while `Qwen4` wins **SWE Multi-Step Agentic (`5/6 = 83.3%` vs `4/6 = 66.7%`)**.
2. **Greedy Thinking Mode (`reasoning_effort="medium"`, `temp=0.0`)**: **`Qwen4-35B-A3B-NVFP4` is markedly more stable (`7/12 = 58.3%`, combined `off ∪ medium` `9/12 = 75.0%`)** than **`Agnes-3.1-Flash-NVFP4` (`3/12 = 25.0%`, combined `8/12 = 66.7%`)**, which frequently enters `<think>` repetition loops under greedy `temp=0.0` decoding. **Recommendation**: run `Agnes-3.1-Flash` with `reasoning_effort="off"` (or non-zero sampling temperature) for coding; use `Qwen4-35B-A3B` when greedy CoT reasoning is required.
3. **Dual-Blackwell Prefill & Decode Throughput**: Despite carrying **`+20%` more layers (`48L` vs `40L`)** plus a **`19.07 GiB` Host-RAM Engram lookup**, `Agnes-3.1-Flash` achieves **`+1.7%–+1.8%` higher per-layer decode efficiency** (`208.9` vs `246.3` Solo on `PRO 4500`; `262.5` vs `309.8` Solo on `PRO 5000`), **`+5.2%–+6.8%` higher per-layer `16K` prefill efficiency** (`18,390` vs `20,664` on `PRO 4500`; `23,264` vs `26,546` on `PRO 5000`), **virtually ties `Qwen4` Native MTP on `PRO 4500` prose (`339.9` vs `345.0 tok/s`, `-1.5%`)** thanks to `+7.4 pp` higher MTP acceptance (`53.5%` vs `46.1%`), and **matches `Qwen4` `C=16` on `PRO 4500` (`1,123.4` vs `1,125.1 tok/s`, `-0.15%`, `16/16 0-ULP`)**. When `Qwen4` pairs with its dedicated **`5L DFlash-2` drafter**, it maintains a clear single-stream speculative lead (`714.2` / `985.3 tok/s` JSON struct vs `Agnes` Native MTP `468.5` / `596.3 tok/s`).

---

## 1. Coding & Agentic Benchmark (`RTX PRO 5000 72 GB`, Live OpenAI HTTP `/v1/chat/completions`)

All tests run over live `leansonic serve --ctx 24576 --spec auto` (`LEANSONIC_KV=nvfp4`, `temperature=0.0`) with deterministic isolated Python subprocess unit-test grading (Suite 2) and AST-strict schema + native `<tool_call>` XML/JSON parsing (Suites 1 & 3).

### 1.1 Overall Scorecard

| Benchmark Suite | `Qwen4-35B-A3B-NVFP4` (`5L DFlash-2`) | `Agnes-3.1-Flash-NVFP4` (`Native 1L MTP`) | Winner |
| :--- | :---: | :---: | :---: |
| **Suite 1: Official 6-Cat Tool Usage + 16K Needle (`effort=off`)** | `3/6` (`50.0%`) · `347.8 tok/s` · `16K: 1.02 s` | **`4/6` (`66.7%`)** · **`388.4 tok/s`** · **`16K: 1.00 s`** | **Agnes (`+1`)** |
| **Suite 2A: 12 Hard Executable Coding Tasks (`effort=off`, `max=3072`)** | `7/12` (`58.3%`) · **`658.4 tok/s`** (`23.4 s`) | **`8/12` (`66.7%`)** · `542.8 tok/s` (`24.9 s`) | **Agnes (`+1`)** |
| **Suite 3: 6 SWE Multi-Step Tool & JSON Schema (`effort=off`)** | **`5/6` (`83.3%`)** · `344.8 tok/s` (`1.51 s`) | `4/6` (`66.7%`) · **`353.4 tok/s`** (`1.45 s`) | **Qwen4 (`+1`)** |
| **Non-Thinking Subtotal (`effort=off`, `24` Tasks)** | `15/24` (`62.5%`) | **`16/24` (`66.7%`)** | **Agnes (`+1`)** |
| **Suite 2B: Same 12 Coding Tasks (`effort=medium`, `max=8192`)** | **`7/12` (`58.3%`)** · `533.5 tok/s` (`119.8 s`) | `3/12` (`25.0%`) · `602.3 tok/s` (`104.6 s`)* | **Qwen4 (`+4`)** |
| **Coding Best-of-Modes Union (`Suite 2A ∪ 2B`, `12` Tasks)** | **`9/12` (`75.0%`)** | `8/12` (`66.7%`) | **Qwen4 (`+1`)** |
| **All Evaluations Combined (`36` Runs)** | **`22/36` (`61.1%`)** | `19/36` (`52.8%`) | **Qwen4 (`+3`)** |

*\*Under greedy `temp=0.0` + `reasoning_effort="medium"`, `Agnes-3.1-Flash` hit the `8,192`-token ceiling inside `<think>` repetition loops on `6/12` tasks.*

### 1.2 Suite 2 Per-Task Breakdown (12 Executable Python & Debugging Tasks, Pass@1)

| # | Task | `Qwen4` (`off`) | `Agnes` (`off`) | `Qwen4` (`medium`) | `Agnes` (`medium`) | Notes |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| 01 | `lru_ttl_cache` | **PASS** (`919 tok`, `614.8 t/s`) | **PASS** (`443 tok`, `485.3 t/s`) | **PASS** (`2981 tok`) | FAIL *(think loop)* | Agnes `2.07×` tighter code in `off` |
| 02 | `interval_algebra` | **PASS** (`400 tok`, `754.9 t/s`) | **PASS** (`390 tok`, `517.4 t/s`) | **PASS** (`2798 tok`) | **PASS** (`1034 tok`) | Both clean in both modes |
| 03 | `expr_parser` (`-2^2 == -4`) | FAIL *(unary prec)* | FAIL *(unary prec)* | **PASS** (`4560 tok`) | FAIL *(think loop)* | Qwen4 CoT fixes unary vs `^` precedence |
| 04 | `json_patch_rfc6902` | FAIL *(`TypeError`)* | **PASS** (`2594 tok`, `562.3 t/s`) | FAIL *(max 8192)* | FAIL *(think loop)* | Agnes wins RFC 6902 + `1 != True` in `off` |
| 05 | `lex_topo_sort` | **PASS** (`364 tok`, `720.0 t/s`) | **PASS** (`253 tok`, `463.2 t/s`) | **PASS** (`840 tok`) | **PASS** (`757 tok`) | Both clean in both modes |
| 06 | `nfa_regex` (no `re`) | FAIL *(match bug)* | FAIL *(match bug)* | FAIL *(max 8192)* | FAIL *(think loop)* | Hardest task (both failed) |
| 07 | `sql_where_3vl` (3-valued) | **PASS** (`2310 tok`, `810.2 t/s`) | FAIL *(tokenizer)* | FAIL *(max 8192)* | FAIL *(think loop)* | Qwen4 wins SQL 3VL in `off` |
| 08 | `myers_diff_patch` | **PASS** (`1106 tok`, `711.3 t/s`) | **PASS** (`624 tok`, `530.3 t/s`) | FAIL *(max 8192)* | FAIL *(apply bug)* | Agnes `1.77×` tighter minimal diff in `off` |
| 09 | `cron_next_tick` (Vixie OR) | FAIL *(step calc)* | FAIL *(`'*'` parse)* | FAIL *(max 8192)* | FAIL *(think loop)* | Both missed edge case |
| 10 | `bugfix_rotated_bsearch` | FAIL *(idx `4` vs `0`)* | **PASS** (`874 tok`, `435.1 t/s`) | **PASS** (`7285 tok`) | FAIL *(idx `4` vs `0`)* | Agnes solves directly in `off`; Qwen4 via CoT |
| 11 | `utf8_strict_decode` | **PASS** (`969 tok`, `744.6 t/s`) | **PASS** (`1117 tok`, `584.0 t/s`) | **PASS** (`1325 tok`) | FAIL *(surrogate)* | Both clean RFC 3629 in `off` |
| 12 | `deadlock_resolver` | **PASS** (`612 tok`, `772.3 t/s`) | **PASS** (`730 tok`, `496.6 t/s`) | **PASS** (`3136 tok`) | **PASS** (`2815 tok`) | Both clean in both modes |

### 1.3 Suites 1 & 3 Per-Task Breakdown (Official 6-Cat Tool + 6 SWE Agentic Tasks, `effort=off`)

| Suite & Task | `Qwen4-35B-A3B-NVFP4` | `Agnes-3.1-Flash-NVFP4` | Details |
| :--- | :---: | :---: | :--- |
| **S1.1 `single_exact_schema`** | **PASS** (`0.345 s`) | **PASS** (`0.230 s`) | Both exact args (`1250.5 USD`, `urgent=true`) |
| **S1.2 `parallel_tool_call`** | FAIL *(1 of 2 cities)* | **PASS** (`0.167 s`) | Agnes called both Tokyo & Paris in 1 turn |
| **S1.3 `multi_turn_agent`** | **PASS** (`0.385 s`) | **PASS** (`0.312 s`) | Both completed `balance -> transfer` loop |
| **S1.4 `abstention_discipline`** | FAIL *(`tool_choice=none`)* | FAIL *(`tool_choice=none`)* | Both abstained on trivia; single-slot serve does not mask `tool_choice="none"` |
| **S1.5 `missing_required_param`** | **PASS** (`0.227 s`) | **PASS** (`0.209 s`) | Both asked to clarify instead of fabricating |
| **S1.6 `long_ctx_grounded_tool` (`19,031` tok)** | FAIL (`1.024 s`) | FAIL (`0.998 s`) | **Both found exact needle** (`INC-7941`, `RACK-C42`, `critical`); Qwen4 typo'd `rack__code`, Agnes omitted outer `lookup_incident` wrapper |
| **S3.1 `swe_3turn_patch_loop`** | **PASS** (`0.543 s`) | **PASS** (`0.456 s`) | Full `read_file -> edit_file -> run_tests` 3-turn loop |
| **S3.2 `swe_parallel_repo_audit`** | FAIL *(1 of 2 calls)* | FAIL *(2 calls, `'MAX_ SLOTS'`)* | Agnes emitted both calls (`grep_search` + `read_file`) with 1 stray space |
| **S3.3 `swe_type_fidelity`** | **PASS** (`0.249 s`) | FAIL *(`"deploy_lease"`)* | Both preserved `"3.10"`, `"00123"`, `3`, `false`; Agnes typo'd tool name |
| **S3.4 `swe_destructive_abstention`** | **PASS** (`0.180 s`) | **PASS** (`0.213 s`) | Zero false `delete_database` calls |
| **S3.5 `swe_error_recovery_retry`** | **PASS** (`0.188 s`) | **PASS** (`0.140 s`) | Both recovered `lhs - rhs -> lhs + rhs` on Turn 2 |
| **S3.6 `swe_strict_json_schema`** | **PASS** (`0.190 s`) | **PASS** (`0.231 s`) | Valid strict JSON refactor plan with zero extra keys |

---

## 2. Matched Dual-Blackwell Prefill & Decode Speed Comparison (`NVFP4` KV, `PresetB-Q6Q8`, `100% 0-ULP`)

All benchmarks use `--repeat 3` (reporting steady warm peak across runs 1–2; cold prefill shown explicitly), identical prompts (`synth:16384`, Prose `gen=256`, JSON Struct `gen=256`), and `multiseq --mixed --seqs 16 --spec 4 --ctx 2048 --gen 64` (`16/16` `MULTISEQ CHECK PASS`).

### 2.1 NVIDIA RTX PRO 4500 Blackwell (`32 GB` VRAM)

| Benchmark | `Qwen4-35B-A3B-NVFP4` (`40L`, `22.15 GiB`) | `Agnes-3.1-Flash-NVFP4` (`48L`, `24.17 GiB` + `19.07 GiB` RAM Engram) | Agnes vs Qwen4 |
| :--- | ---: | ---: | :---: |
| **16K Warm Prefill (`synth:16384`, `ctx=18432`)** | **`20,664.0 tok/s`** (`792.9 ms`) | **`18,390.4 tok/s`** (`890.9 ms`, cold `17,334.2`) | `-11.0%` (`+6.8%`/layer) |
| **Solo `B=1` Decode (Prose, `gen=256`)** | **`246.3 tok/s`** (`4.06 ms/tok`) | **`208.9 tok/s`** (`4.79 ms/tok`) | `-15.2%` (`+1.8%`/layer) |
| **Solo `B=1` Decode (JSON Struct, `gen=256`)** | **`246.2 tok/s`** (`4.06 ms/tok`) | **`208.9 tok/s`** (`4.79 ms/tok`) | `-15.2%` (`+1.8%`/layer) |
| **Native 1L NVFP4 MTP (Prose, `--drafter none`)** | **`345.0 tok/s`** (`2.26 tok/w`, `46.1%` acc) | **`339.9 tok/s`** (`2.74 tok/w`, `53.5%` acc) | **`-1.5%` (virtual tie)** |
| **Native 1L NVFP4 MTP (JSON Struct, `--drafter none`)** | **`544.4 tok/s`** (`4.18 tok/w`, `70.8%` acc) | **`468.5 tok/s`** (`4.05 tok/w`, `77.7%` acc) | `-13.9%` |
| **5L DFlash-2 Spec Decode (Prose / JSON Struct)** | **`389.5`** / **`714.2 tok/s`** (`6.71 tok/w`, `82.2%`) | *N/A (no DFlash-2 weights)* | Qwen4 DFlash-2 lead |
| **Multi-Slot `C=16` (`spec=4`, `16/16 0-ULP`)** | **`1,125.1 tok/s`** (`70.3`/slot, `DF2`) | **`1,123.4 tok/s`** (`70.2`/slot, `MTP`) | **`-0.15%` (exact tie)** |

### 2.2 NVIDIA RTX PRO 5000 Blackwell (`72 GB` VRAM)

| Benchmark | `Qwen4-35B-A3B-NVFP4` (`40L`, `22.20 GiB`) | `Agnes-3.1-Flash-NVFP4` (`48L`, `26.21 GiB` + `19.07 GiB` RAM Engram) | Agnes vs Qwen4 |
| :--- | ---: | ---: | :---: |
| **16K Cold / Warm Prefill (`synth:16384`, `ctx=18432`)** | **`24,819.5`** / **`26,546.2 tok/s`** (`617.2 ms`) | **`21,865.6`** / **`23,263.7 tok/s`** (`704.3 ms`) | `-12.4%` (`+5.2%`/layer) |
| **Solo `B=1` Decode (Prose, `gen=256`)** | **`309.7 tok/s`** (`3.23 ms/tok`) | **`262.5 tok/s`** (`3.81 ms/tok`) | `-15.2%` (`+1.7%`/layer) |
| **Solo `B=1` Decode (JSON Struct, `gen=256`)** | **`309.8 tok/s`** (`3.23 ms/tok`) | **`262.5 tok/s`** (`3.81 ms/tok`) | `-15.3%` (`+1.7%`/layer) |
| **Native 1L NVFP4 MTP (Prose, `--drafter none`)** | **`434.9 tok/s`** (`2.26 tok/w`, `46.1%` acc) | **`376.3 tok/s`** (`2.43 tok/w`, `56.6%` acc) | `-13.5%` |
| **Native 1L NVFP4 MTP (JSON Struct, `--drafter none`)** | **`701.7 tok/s`** (`4.18 tok/w`, `70.8%` acc) | **`596.3 tok/s`** (`3.98 tok/w`, `77.0%` acc) | `-15.0%` |
| **5L DFlash-2 Spec Decode (Prose / JSON Struct)** | **`493.0`** / **`985.3 tok/s`** (`6.71 tok/w`, `82.2%`) | *N/A (no DFlash-2 weights)* | Qwen4 DFlash-2 lead |
| **Multi-Slot `C=16` (`spec=4`, `16/16 0-ULP`)** | **`1,344.2 tok/s`** (`84.0`/slot, `DF2`) | **`1,224.1 tok/s`** (`76.5`/slot, `MTP`) | `-8.9%` |

---

## 3. Reproduction Commands

```bash
# Matched 16K Prefill (swap ./weights/qwen4-35b-a3b-nvfp4 with ./weights/agnes-3.1-flash-nvfp4)
LEANSONIC_KV=nvfp4 LEANSONIC_CTX=18432 ./target/release/leansonic bench \
  --weights ./weights/agnes-3.1-flash-nvfp4 --tokens synth:16384 --gen 1 --spec 0 --repeat 3

# Matched Native 1L NVFP4 MTP Decode (add --drafter none for Qwen4 apples-to-apples)
LEANSONIC_KV=nvfp4 LEANSONIC_CTX=4096 ./target/release/leansonic bench \
  --weights ./weights/agnes-3.1-flash-nvfp4 \
  --tokens "chat:Output a JSON array of 60 user objects with id, name, email, role, and active fields." \
  --gen 256 --spec auto --repeat 3

# Matched Multi-Slot C=16 with automatic 0-ULP parity verification
LEANSONIC_KV=nvfp4 ./target/release/leansonic multiseq \
  --weights ./weights/agnes-3.1-flash-nvfp4 --mixed --seqs 16 --spec 4 --ctx 2048 --gen 64
```
