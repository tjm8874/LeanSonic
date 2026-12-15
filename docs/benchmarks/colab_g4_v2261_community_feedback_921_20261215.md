# Community Benchmark Feedback (Colab G4): LeanSonic `v2.26.1` (`#921`)

- **Source Issue**: `tjm8874/LeanSonic#921` (status: `PARTIAL` — `Qwen4-35B-A3B` `C=32 JSON DFlash 2` failed on cycle 2 after cycle 1 achieved `4,074.9 tok/s`, likely prior to `#913` `CapturedGraphExec::drop` stream-sync hardening which merged after `v2.26.1`)
- **Release Tested**: `v2.26.1` (`leansonic-linux-x86_64.tar.gz`, SHA-256 `47dabf4820bf6a2efcea5886db74d10359828d038200b660e677ecf47f432793`, `sha256sum -c` PASS, `ldd` `0` missing)
- **Hardware**: `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`97,887 MiB`, `sm_120`, `600 W`, Driver `580.82.07`, CUDA `13.0`, `48` vCPU, `176.9 GiB` RAM)
- **Measured At (UTC)**: `2026-12-15T03:04:53Z` (elapsed `614.4 s`)

---

## 1. `Qwen4-35B-A3B` (`NVFP4` + `DFlash 2`)

### A. Uncached Prefill (`synth:16384` / `synth:65536`, `repeat=2`)
| Workload | Cold Prefill (`tok/s`) | Warm Prefill (`tok/s`) | Prefill Logits SHA-256 (prefix) |
| :--- | ---: | ---: | :--- |
| `16K` (`FP16` KV) | `34,070.9` | `40,143.6` | `e8d60d0ffe3eefa6` |
| `16K` (`INT8` KV) | `36,561.9` | `42,331.5` | `d02dc852628803e3` |
| `64K` (`FP16` KV) | `36,326.8` | `38,333.4` | `200820c98fe50620` |
| `64K` (`INT8` KV) | `39,085.7` | `40,985.5` | `897a04cd7e33c6be` |

### B. Single-Stream Decode (`INT8` KV, `gen=512`, `repeat=2`, Greedy `Token SHA-256`)
| Prompt | `Solo` (`--spec 0`) | `MTP` (`--spec auto`) | `DFlash 2` (`--spec auto`) | Parity (`Solo==MTP==DF2`) |
| :--- | ---: | ---: | ---: | :---: |
| `struct` | `302.3 tok/s` | `783.2 tok/s` (`70.2%`) | `1,027.7 tok/s` (`78.9%`) | **PASS** (`6db16837b2ee907b`) |
| `conv` | `302.3 tok/s` | `429.2 tok/s` (`49.3%`) | `478.7 tok/s` (`61.3%`) | **PASS** (`8e89916ce78b1124`) |
| `prose` | `302.4 tok/s` | `365.7 tok/s` (`44.7%`) | `352.3 tok/s` (`44.4%`) | **PASS** (`bc68146e85b15957`) |

### C. Concurrent Multi-Slot Batched `DFlash 2` (`INT8` KV, `gen=256`, `cycles=2`)
| Concurrency / Workload | Total Throughput (`tok/s`) | Per-Slot (`tok/s/slot`) | Acceptance |
| :--- | ---: | ---: | ---: |
| `C = 4` JSON (`--spec 7`) | `1,475.5` | `368.9` | `69.4%` |
| `C = 8` JSON (`--spec 7`) | `2,022.2` | `252.8` | `67.5%` |
| `C = 32` JSON (`--spec 7`) | `4,074.9` (cycle 1; `rc=1` on cycle 2) | — | — |
| `C = 32` Mixed (`--spec 7 --curvek`) | `2,361.4` | `73.8` | `40.2%` |

---

## 2. `Inkling-2-Mini` (`DFlash 2` + `MTP`)

### A. Prefill & Canonical Replay (`FP16` KV, `LEANSONIC_PDL=1`)
| Workload | Cold Prefill (`tok/s`) | Warm Prefill (`tok/s`) | Decode (`tok/s`) |
| :--- | ---: | ---: | ---: |
| Canonical `1K` (`gen=32`, `spec=0`) | `15,866.4` | `18,148.4` | `236.1` |
| `16K` Prefill (`synth:16384`, `gen=1`) | `23,203.0` | `23,939.1` | — |

### B. Single-Stream Decode (`struct`, `gen=512`, `repeat=2`, Greedy `Token SHA-256`)
| Mode | Decode (`tok/s`) | Acceptance | Tokens SHA-256 (prefix) |
| :--- | ---: | ---: | :--- |
| `Solo` (`--spec 0`) | `241.0` | — | `d7e99fcbb1d20acb` |
| `MTP` (`--spec 4`) | `327.2` | `66.1%` | `d7e99fcbb1d20acb` |
| `DFlash 2` (`--spec 7`) | `332.4` | `63.1%` | `d7e99fcbb1d20acb` |

### C. Concurrent Multi-Slot (`--mixed`, `gen=256`, `spec=0`, `cycles=2`)
| Concurrency | Total Throughput (`tok/s`) |
| :--- | ---: |
| `C = 4` Mixed | `464.2` |
| `C = 8` Mixed | `748.7` |
| `C = 32` Mixed | `749.9` |
