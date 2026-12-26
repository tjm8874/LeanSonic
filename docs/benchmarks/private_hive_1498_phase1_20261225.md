# LeanSonic Private Hive Phase 1 MVP — Dual-Blackwell Hardware & Formal Receipt (`Issue #1498`, `2026-12-25`)

> **Scope**: Phase 1 single-host opt-in CLI MVP (`leansonic hive <plan|status|run|verify|draft|stop|probe-dory2>`) for opportunistic idle-GPU research-to-Issue loops with Lean 4 SSOT control-plane safety proofs, unified physical GPU `flock` locking, durable SHA-256-sealed ledgers, fresh bounded subprocess trials, independent held-out `ABBA` verification, and dry-run bilingual Issue draft generation (zero GitHub write tokens on GPU workers, zero Gate 0 touches, zero external Rust crate dependencies).

---

## 1. Architecture & Lean 4 SSOT Guarantees (`11,040` Theorems / `173` Modules)

| Layer | Implementation | Formal / Machine Guarantee |
| :--- | :--- | :--- |
| **Lean 4 SSOT** | [`spec/LeanSonic/Proofs/PrivateHive1498.lean`](../../spec/LeanSonic/Proofs/PrivateHive1498.lean) | `7` constructive theorems + `5` `LowRustIR` soundness proofs (`0 sorry`, `0` custom axioms, `0` faithfulness violations): allowlisted schedule families, single live lease, stale epoch rejection, terminal state immutability, daily budget monotonicity, canonical target-digest binding, one-shot idempotent promotion. |
| **Pure State Machine** | [`crates/leansonic-tuner/src/hive_core.rs`](../../crates/leansonic-tuner/src/hive_core.rs) | Consumes generated `hive_*_1498_ir` functions & `rank_valid_candidates` SM120 discrete-cliff pruner (`6/6` unit tests PASS). |
| **Unified GPU Lock** | [`crates/leansonic-cli/src/bench_matrix.rs`](../../crates/leansonic-cli/src/bench_matrix.rs) | Deterministic sorted non-blocking `flock` spanning legacy `/tmp/gpu<idx>.lock`, `/tmp/leansonic-gpu-<host>-<idx>.lock`, and `/tmp/leansonic-pci-<bus>.lock` (prevents collision with `bench-matrix`, `repro_headline.sh`, and foreground jobs). |
| **Hive CLI Runtime** | [`crates/leansonic-cli/src/hive.rs`](../../crates/leansonic-cli/src/hive.rs) | Fail-closed `nvidia-smi` idle/thermal (`<= 70 °C`) / VRAM (`<= 512 MiB`) / foreign-process (`0`) checks, atomic temp+fsync+rename ledger + SHA-256 sidecar seal, fresh bounded child subprocess `probe-dory2` with `STOP` sentinel & timeout kill, deterministic paired-bootstrap ABBA matching `ci/abba_stat_gate.py`, privacy-clean EN/JA dry-run drafts (`4/4` unit tests + `3/3` compiled-binary E2E tests PASS). |

---

## 2. Real Dual-Blackwell Hardware Validation (`Dory2.0-4B-Q8_K_XL`, Driver `595.112.07`)

All trials ran in fresh bounded subprocesses (`CUDA_DEVICE_ORDER=PCI_BUS_ID`, deterministic synthetic prompts, discovery seed `1498`, held-out verification disjoint seed `9417`, CUDA graph capture outside the timed window, `N = 6` discovery / `N = 12` held-out verify, Gate 4 bar `+1.50%` mean & 95% CI lower bound `> 0%` & `0-ULP` exact SHA-256).

### 2.1 `RTX PRO 5000 72GB Blackwell` (`rtx_pro_5000_72gb_cc120`, `300 W`, GPU 1)

| Candidate | Role | Canonical Target ID (prefix) | Discovery (`N=6`, seed `1498`) | Held-Out Verify (`N=12`, seed `9417`) | `0-ULP` SHA-256 | `ci/abba_stat_gate.py` (`--min-speedup-pct 1.5`) | Final State & Draft |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| `dory2_prefill_chunk_2048_to_4096_pos_ctrl` (`#1452` Track 1) | `positive_control` *(excluded from novel KPI)* | `da57407e6937f106` | **`+3.66%`** `[+3.63%, +3.69%]` (`6/6`) | **`+3.67%`** `[+3.65%, +3.70%]` (`12/12`) | **EXACT** (`94f75dbc1dde0fb4`) | **PASS** (`+3.6714%`, CI `[+3.6529%, +3.6984%]`) | `validated` → `1` dry-run EN/JA draft (2nd `draft` call emitted `0`) |
| `dory2_gdp_cta_192_noise_ctrl` (A vs A) | `noise_control` | `f7f17494fffaee77` | **`+0.00%`** `[-0.00%, +0.01%]` (`2/6`) | *(not queued)* | **EXACT** | Rejected at discovery | `rejected` (`0` drafts) |
| `dory2_prefill_chunk_2048_vs_4096` (`4096 → 2048`) | `novel_candidate` | `35f949935f307211` | **`-3.81%`** `[-3.83%, -3.79%]` (`0/6`) | *(not queued)* | **EXACT** | Rejected at discovery | `rejected` (negative result retained, `0` drafts) |

- **Empirical Novel KPI (strictly excluding positive control)**: `novel_validated = 0`, `pos_ctrl_validated = 1`, `novel_winners_per_gpu_hr = 0.000`, `foreground_regressions = 0`, `daily_drafts = 1/2`.
- **Live Thermal Guard Proof**: Immediately after the `N = 12` held-out run, GPU 1 temperature reached `75 °C > 70 °C`, and `hive status` / `hive verify` automatically reported `idle_admit=false` and failed closed without touching the GPU.
- **Live `flock` Contention Proof**: Holding `/tmp/gpu1.lock` via `flock -x /tmp/gpu1.lock` caused `leansonic hive run --allow-gpus 1` to fail closed immediately with `flock /tmp/gpu1.lock failed (busy/contended)`.

### 2.2 `RTX PRO 4500 32GB Blackwell` (`rtx_pro_4500_32gb_cc120`, `200 W`, GPU 0)

| Candidate | Role | Canonical Target ID (prefix) | Discovery (`N=6`, seed `1498`) | `0-ULP` SHA-256 | Final State & Draft |
| :--- | :--- | :--- | :--- | :---: | :--- |
| `dory2_prefill_chunk_2048_to_4096_pos_ctrl` (`#1452` Track 1) | `positive_control` | `215e238d5bfff0a6` | **`+0.06%`** `[+0.03%, +0.10%]` (`6/6`) | **EXACT** | `rejected` (`< 1.5%` bar, `0` drafts) |
| `dory2_gdp_cta_192_noise_ctrl` (A vs A) | `noise_control` | `ece5be9eaf570afe` | **`+0.00%`** `[-0.00%, +0.00%]` (`4/6`) | **EXACT** | `rejected` (`0` drafts) |
| `dory2_prefill_chunk_2048_vs_4096` (`4096 → 2048`) | `novel_candidate` | `0d9a52b315b7591b` | **`-0.22%`** `[-0.24%, -0.20%]` (`0/6`) | **EXACT** | `rejected` (`0` drafts) |

> **Key Architectural Proof (SKU-Bound Target Digests)**: The exact same `0-ULP` knob (`prefill_chunk 2048 → 4096` on `Dory2.0-4B-Q8_K_XL`) yields **`+3.67%` Gate 4 PASS** on `RTX PRO 5000 72GB (300 W)` but only **`+0.06%` (below the `1.5%` promotion bar)** on `RTX PRO 4500 32GB (200 W)` because the 200 W power ceiling already saturates at `chunk = 2048`. This empirically validates LeanSonic's Lean 4 `target_digest_match` invariant (`da57407e6937f106` vs `215e238d5bfff0a6`) — winners are never extrapolated across SKUs without independent re-measurement.

---

## 3. Fault-Injection & Privacy Verification Matrix

| Fault / Security Check | Test Coverage | Result |
| :--- | :--- | :---: |
| Missing `--allow-gpus` opt-in | `e2e_hive_fail_closed_allowlist_stop_sentinel_and_tamper_seal` | **PASS** (fail-closed) |
| `hive stop` sentinel blocks `hive run` | `e2e_hive_fail_closed_allowlist_stop_sentinel_and_tamper_seal` | **PASS** (fail-closed) |
| 1-byte ledger tamper without `.sha256` seal update | `e2e_hive_fail_closed_allowlist_stop_sentinel_and_tamper_seal` + unit test | **PASS** (`SHA-256 mismatch`) |
| Legacy `/tmp/gpu<idx>.lock` & `/tmp/leansonic-gpu-<host>-<idx>.lock` contention | `unified_gpu_lock_blocks_both_legacy_lock_conventions` + live `flock -x /tmp/gpu1.lock` | **PASS** (fail-closed) |
| Unverified task promotion / duplicate `hive draft` emission | `issue_draft_contains_zero_private_fields_and_blocks_unverified_promotion` + live double-`draft` | **PASS** (0 unverified / 0 duplicates) |
| Privacy redaction (no GPU UUID, hostname, local home path, prompts) | Unit test + live inspection of `issue_draft_da57407e6937f106.md` | **PASS** (`0` leaks) |
| Gate 4 receipt schema parity with `ci/abba_stat_gate.py` | `e2e_hive_abba_receipt_compatible_with_ci_abba_stat_gate` + live GPU receipt | **PASS** (`3.6714%` exact match) |

---

## 4. Reproduction Commands

```bash
# Offline unit + compiled-binary E2E + Gate 4 receipt compatibility tests
cargo test -p leansonic-tuner
cargo test -p leansonic-cli --test private_hive_1498_cli
cargo test -p leansonic-cli --bin leansonic hive::tests

# Real GPU single-host Phase 1 MVP run (opt-in GPU 1)
./target/release/leansonic hive plan --allow-gpus 1 --weights ./weights/dory2.0-4b-gguf/NVIDIA-Nemotron-Labs-Dory2.0-4B-Q8_K_XL.gguf --ledger /tmp/hive_ledger
./target/release/leansonic hive run --ledger /tmp/hive_ledger --allow-gpus 1 --weights ./weights/dory2.0-4b-gguf/NVIDIA-Nemotron-Labs-Dory2.0-4B-Q8_K_XL.gguf --max-trials 3 --abba-rounds 6
./target/release/leansonic hive verify --ledger /tmp/hive_ledger --allow-gpus 1 --weights ./weights/dory2.0-4b-gguf/NVIDIA-Nemotron-Labs-Dory2.0-4B-Q8_K_XL.gguf --max-trials 3 --abba-rounds 12
./target/release/leansonic hive draft --ledger /tmp/hive_ledger --out-dir /tmp/hive_drafts
python3 ci/abba_stat_gate.py --json /tmp/hive_drafts/abba_receipt_*.json --min-speedup-pct 1.5
```

---

## 5. Phase 2 Roadmap (Data-Driven Go/No-Go)

Phase 1 intentionally excludes multi-host coordination, automatic GitHub Issue posting, and cross-model expansion until real 24-hour idle-GPU telemetry proves positive ROI:
1. **24-Hour Idle-GPU Pilot**: Expand eligible schedule families across `Dory2`, `NemoChonk`, `Qwen4`, and `Muse-Glimmer` (`prefill_chunk`, `split-KV`, `persistent CTA`, `spec width`) under strict daily GPU-time budgets and measure real `novel_winners / GPU-hour`.
2. **Optional Multi-Host Coordinator & Isolated Publisher**: Only if Phase 2a proves positive novel-winner yield with `0` foreground regressions, add authenticated single-operator multi-host coordination (dual-Blackwell host + `RTX 5070 Ti` workstation) and a separate dry-run-default GitHub Issue publisher isolated from GPU workers.
