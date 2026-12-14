# Community Benchmark Feedback — Colab G4 (`NVIDIA RTX PRO 6000 Blackwell Server Edition`) — LeanSonic `v2.26.0` (`#906`)

- **Source Issue**: `#906` (`[PARTIAL] BenchMark Community FeedBack (Colab G4): LeanSonic v2.26.0 — Qwen4-35B-A3B & Inkling-2-Mini`, referencing `#544`)
- **Release Tag**: `v2.26.0` (Tarball SHA-256 `20a32f8eb5e5ab946acec7c6fb5d95ff0d37e79b89e42842dc73203f9f4660f4`, `sha256sum -c` PASS, `ldd` 0 missing)
- **GPU**: `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`97,887 MiB`, Compute Cap `12.0`, Power Limit `600.00 W`)
- **Driver / CUDA**: Driver `580.82.07` / CUDA `13.0`
- **Host**: `48` vCPU, `176.9 GiB` RAM
- **Measured At (UTC)**: `2026-12-14T19:42:03Z` (total elapsed `614.6 s`)
- **Receipt SHA-256**: `08f281bb4236fb2497c11410797bbdb96a62e7e99b1874c1db5fb15ca10ff404`

---

## 1. `Qwen4-35B-A3B` (`RadixArk/Qwen4-35B-A3B-NVFP4` + `RadixArk/Qwen4-35B-A3B-Dflash2`)

### A. Prefill (`synth:16384` / `synth:65536`, `repeat = 2`)

| Workload | Cold Prefill (`tok/s`) | Warm Prefill (`tok/s`) | Prefill Logits SHA-256 (prefix) |
|---|---:|---:|---|
| `16K` Uncached Prefill (`FP16` KV) | `34,919.4` | `40,353.3` | `e8d60d0ffe3eefa6` |
| `16K` Uncached Prefill (`INT8` KV) | `37,171.3` | `42,849.0` | `d02dc852628803e3` |
| `64K` Uncached Prefill (`FP16` KV) | `36,585.4` | `38,363.3` | `200820c98fe50620` |
| `64K` Uncached Prefill (`INT8` KV) | `39,253.9` | `40,993.8` | `897a04cd7e33c6be` |

### B. Single-Stream Decode (`INT8` KV, `gen = 512`, `repeat = 2`, Greedy `Token SHA-256`)

| Prompt | `Solo` (`--spec 0`) | `MTP` (`--spec auto`) | `DFlash 2` (`--spec auto`) | `Token SHA-256` Parity (`Solo == MTP == DF2`) |
|---|---:|---:|---:|:---:|
| `struct` | `302.3 tok/s` | `786.7 tok/s` (`70.2%`) | `1,035.5 tok/s` (`78.9%`) | **PASS** (`6db16837b2ee907b`) |
| `conv` | `302.5 tok/s` | `429.2 tok/s` (`49.4%`) | `478.9 tok/s` (`61.3%`) | **PASS** (`8e89916ce78b1124`) |
| `prose` | `302.5 tok/s` | `368.1 tok/s` (`44.8%`) | `351.7 tok/s` (`44.5%`) | **PASS** (`bc68146e85b15957`) |

### C. Concurrent Multi-Slot Batched `DFlash 2` (`INT8` KV, `gen = 256`, `cycles = 2`)

| Concurrency / Workload | Total Throughput (`tok/s`) | Per-Slot (`tok/s/slot`) | Acceptance |
|---|---:|---:|---:|
| `C = 4` JSON (`--spec 7` Batched `DFlash 2`) | `1,488.0` | `372.0` | `69.4%` |
| `C = 8` JSON (`--spec 7` Batched `DFlash 2`) | `2,046.7` | `255.8` | `67.5%` |
| `C = 32` JSON (`--spec 7` Batched `DFlash 2`) | *partial (`rc = 1` on cycle 2; cycle 1 decode `4,158.4 tok/s`)* | — | — |
| `C = 32` Mixed (`--spec 7 --curvek`) | `2,416.0` | `75.5` | `40.2%` |

---

## 2. `Inkling-2-Mini` (`thinkingmachines/Inkling-2-Mini` + `incoai/Inkling-2-Mini-DFlash2`)

### A. Prefill & Canonical Replay (`FP16` KV, `LEANSONIC_PDL = 1`)

| Workload | Cold Prefill (`tok/s`) | Warm Prefill (`tok/s`) | Decode (`tok/s`) |
|---|---:|---:|---:|
| Canonical `1K` (`inkling-readme1024.ids`, `gen = 32`, `spec = 0`) | `15,968.2` | `18,211.2` | `235.8` |
| `16K` Prefill (`synth:16384`, `gen = 1`, `spec = 0`) | `23,670.1` | `24,302.7` | — |

### B. Single-Stream Decode (`struct`, `gen = 512`, `repeat = 2`, Greedy `Token SHA-256`)

| Mode | Decode (`tok/s`) | Acceptance | Tokens SHA-256 (prefix) |
|---|---:|---:|---|
| `Solo` (`--spec 0`) | `240.8` | — | `d7e99fcbb1d20acb` |
| `MTP` (`--spec 4`) | `328.9` | `66.1%` | `d7e99fcbb1d20acb` |
| `DFlash 2` (`--spec 7`) | `337.8` | `63.1%` | `d7e99fcbb1d20acb` |

- **Token SHA-256 Parity (`Solo == MTP == DFlash 2`)**: **PASS**

### C. Concurrent Multi-Slot (`--mixed`, `gen = 256`, `spec = 0`, `cycles = 2`)

| Concurrency | Total Throughput (`tok/s`) |
|---|---:|
| `C = 4` Mixed | `464.0` |
| `C = 8` Mixed | `750.2` |
| `C = 32` Mixed | `749.7` |
