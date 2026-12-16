# Community Benchmark Feedback — Colab G4 (`NVIDIA RTX PRO 6000 Blackwell Server Edition`) — LeanSonic `v3.3.0` (`#1038`)

- **Source Issue**: `#1038` (`[COMPLETED] BenchMark Community FeedBack (Colab G4): LeanSonic v3.3.0 — Qwen4-35B-A3B & Inkling-2-Mini`, referencing `#544`)
- **Release Tag**: `v3.3.0` (Tarball SHA-256 `d7570dfc3283b38ba43d5bb1646692325bc64b4f8899c789267bd9b1934967be`, `sha256sum -c` PASS, `ldd` 0 missing)
- **GPU**: `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`97,887 MiB`, Compute Cap `12.0`, Power Limit `600.00 W`)
- **Driver / CUDA**: Driver `580.82.07` / CUDA `13.0`
- **Host**: `48` vCPU, `176.9 GiB` RAM
- **Measured At (UTC)**: `2026-12-16T19:26:10Z` (total elapsed `609.1 s`, `0` errors)
- **Receipt SHA-256**: `6130ee574f9c97b60c772c00cdfa68dc005a4bbf4806084ec9ced12591d88fd3`

---

## 1. `Qwen4-35B-A3B` (`RadixArk/Qwen4-35B-A3B-NVFP4` + `RadixArk/Qwen4-35B-A3B-Dflash2`)

### A. Prefill (`synth:16384` / `synth:65536`, `repeat = 2`)

| Workload | Cold Prefill (`tok/s`) | Warm Prefill (`tok/s`) | Prefill Logits SHA-256 (prefix) |
|---|---:|---:|---|
| `16K` Uncached Prefill (`FP16` KV) | `34,346.1` | `40,197.4` | `e8d60d0ffe3eefa6` |
| `16K` Uncached Prefill (`INT8` KV) | `36,672.8` | `42,631.7` | `d02dc852628803e3` |
| `64K` Uncached Prefill (`FP16` KV) | `36,407.7` | `38,318.9` | `200820c98fe50620` |
| `64K` Uncached Prefill (`INT8` KV) | `39,127.6` | `40,939.4` | `897a04cd7e33c6be` |

### B. Single-Stream Decode (`INT8` KV, `gen = 512`, `repeat = 2`, Greedy `Token SHA-256`)

| Prompt | `Solo` (`--spec 0`) | `MTP` (`--spec auto`) | `DFlash 2` (`--spec auto`) | `Token SHA-256` Parity (`Solo == MTP == DF2`) |
|---|---:|---:|---:|:---:|
| `struct` | `312.6 tok/s` | `776.9 tok/s` (`70.2%`) | `1,015.5 tok/s` (`78.9%`) | **PASS** (`6db16837b2ee907b`) |
| `conv` | `312.7 tok/s` | `422.5 tok/s` (`49.3%`) | `473.9 tok/s` (`61.3%`) | **PASS** (`8e89916ce78b1124`) |
| `prose` | `312.7 tok/s` | `359.8 tok/s` (`44.7%`) | `346.6 tok/s` (`44.4%`) | **PASS** (`bc68146e85b15957`) |

### C. Concurrent Multi-Slot Batched `DFlash 2` (`INT8` KV, `gen = 256`, `cycles = 2`)

| Concurrency / Workload | Total Throughput (`tok/s`) | Per-Slot (`tok/s/slot`) | Acceptance |
|---|---:|---:|---:|
| `C = 4` JSON (`--spec 7` Batched `DFlash 2`) | `1,472.6` | `368.1` | `69.4%` |
| `C = 8` JSON (`--spec 7` Batched `DFlash 2`) | `2,013.8` | `251.7` | `67.5%` |
| `C = 32` JSON (`--spec 7` Batched `DFlash 2`) | `4,238.4` | `132.4` | `66.4%` |
| `C = 32` Mixed (`--spec 7 --curvek`) | `2,370.2` | `74.1` | `40.2%` |

---

## 2. `Inkling-2-Mini` (`thinkingmachines/Inkling-2-Mini` + `incoai/Inkling-2-Mini-DFlash2`)

### A. Prefill & Canonical Replay (`FP16` KV, `LEANSONIC_PDL = 1`)

| Workload | Cold Prefill (`tok/s`) | Warm Prefill (`tok/s`) | Decode (`tok/s`) |
|---|---:|---:|---:|
| Canonical `1K` (`inkling-readme1024.ids`, `gen = 32`, `spec = 0`) | `15,684.9` | `18,016.1` | `234.6` |
| `16K` Prefill (`synth:16384`, `gen = 1`, `spec = 0`) | `23,280.9` | `24,090.5` | — |

### B. Single-Stream Decode (`struct`, `gen = 512`, `repeat = 2`, Greedy `Token SHA-256`)

| Mode | Decode (`tok/s`) | Acceptance | Tokens SHA-256 (prefix) |
|---|---:|---:|---|
| `Solo` (`--spec 0`) | `239.8` | — | `d7e99fcbb1d20acb` |
| `MTP` (`--spec 4`) | `325.0` | `66.1%` | `d7e99fcbb1d20acb` |
| `DFlash 2` (`--spec 7`) | `330.4` | `63.1%` | `d7e99fcbb1d20acb` |

- **Token SHA-256 Parity (`Solo == MTP == DFlash 2`)**: **PASS**

### C. Concurrent Multi-Slot (`--mixed`, `gen = 256`, `spec = 0`, `cycles = 2`)

| Concurrency | Total Throughput (`tok/s`) |
|---|---:|
| `C = 4` Mixed | `464.1` |
| `C = 8` Mixed | `748.8` |
| `C = 32` Mixed | `748.4` |
