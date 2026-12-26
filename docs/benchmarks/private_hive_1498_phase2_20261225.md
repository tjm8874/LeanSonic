# LeanSonic Private Hive Phase 2 — Multi-Host Coordinator, 24/7 Watchdog & Isolated Publisher Receipt (`Issue #1498`, `2026-12-25`)

> **Scope**: Phase 2 completes **Issue `#1498`** with Lean 4 formal proofs for multi-worker coordination, reboot-safe lease reclamation, 24/7 opportunistic watchdog admission, and isolated opt-in Issue publishing — implemented in pure Rust `std` with **zero Gate 0 changes**, **zero external crates**, and **zero GitHub write credentials on GPU workers**.

---

## 1. Phase 2 Lean 4 SSOT & Architecture (`11,056` Theorems / `174` Modules)

| Component | File | Formal / Runtime Guarantee |
| :--- | :--- | :--- |
| **Phase 2 Lean 4 SSOT** | [`spec/LeanSonic/Proofs/PrivateHivePhase2_1498.lean`](../../spec/LeanSonic/Proofs/PrivateHivePhase2_1498.lean) | `8` constructive safety theorems + `5` `LowRustIR` soundness proofs (`0 sorry`, `0` custom axioms, `0` faithfulness violations): active same-boot lease non-stealing, expiry/reboot reclamation, idempotent monotonic merge (cross-target rejected, terminal `Validated`/`Rejected` never regress or flip, `promoted` never reverts), strict `Worker` vs `Publisher` role isolation, opt-in publisher dedup/cap/hygiene, watchdog fail-closed admission. |
| **Pure Rust Core** | [`crates/leansonic-tuner/src/hive_core.rs`](../../crates/leansonic-tuner/src/hive_core.rs) | Wires `hive_lease_reclaimable_1498_ir`, `hive_merge_take_incoming_1498_ir`, `hive_auth_role_admit_1498_ir`, `hive_publish_admit_1498_ir`, `hive_watchdog_admit_1498_ir`, constant-time bearer auth, and 5-candidate Phase 2 SM120 cliff-pruned planner (`7/7` unit tests PASS). |
| **Coordinator / Worker / Watchdog / Publisher** | [`crates/leansonic-cli/src/hive_phase2.rs`](../../crates/leansonic-cli/src/hive_phase2.rs) | `leansonic hive serve-coord` (loopback HTTP/1.1 `std::net` + constant-time Bearer auth + `/v1/health`, `/v1/claim`, `/v1/heartbeat`, `/v1/report`, `/v1/sync`, `/v1/shutdown`), `leansonic hive worker` (unified GPU `flock` + offline fallback ledger), `leansonic hive sync` (idempotent reconnect merge), `leansonic hive watch` (foreground HTTP probe + `df -Pm` disk quota + thermal cooldown + `watch_receipt.json`), and `leansonic hive publish` (dry-run default, explicit `--execute` + `LEANSONIC_HIVE_PUBLISH_OPT_IN=1` or `--mock-gh-dir`, existing open/closed Issue digest search, pre-publish hygiene check). |
| **Compiled-Binary Fault & Mock-Publish E2E** | [`crates/leansonic-cli/tests/private_hive_1498_cli.rs`](../../crates/leansonic-cli/tests/private_hive_1498_cli.rs) | `6/6` E2E tests PASS on both macOS and Linux/CUDA: `401` unauthenticated rejection, disjoint claims (`0%` duplicate lease), reboot `boot_id` reclaim (`epoch 1 → 2`), stale-epoch `409` heartbeat rejection, idempotent offline `hive sync`, busy foreground server watchdog skip (`skipped_foreground = 2`), `STOP` sentinel immediate halt, opt-in failure without env var, and crash-safe mock-GitHub publisher dedup (`1` Issue filed, `0` duplicates on retry or ledger reset). |

---

## 2. Concurrent Dual-Blackwell Coordinated Validation (`Dory2.0-4B-Q8_K_XL`, Driver `595.112.07`)

One shared coordinator ledger (`10` Phase 2 tasks: `5` per Blackwell SKU) was served by `leansonic hive serve-coord` while **GPU 1 (`RTX PRO 5000 72GB`, `300 W`)** and **GPU 0 (`RTX PRO 4500 32GB`, `200 W`)** ran **concurrently in parallel** as authenticated workers (`N = 6` discovery, `N = 12` disjoint-seed held-out verification, Gate 4 bar `+1.50%` mean & 95% CI lower `> 0%` & `0-ULP`).

- **Coordinator Summary**: `claims_served = 12`, `reports_merged = 12`, `syncs_served = 2`, **`0` duplicate claims (`0.0%`)**, `budget_used = 1,440 / 3,600 s`, **total concurrent wall-clock = `420 s`** (vs ~`700 s` sequential, `~1.67×` wall-clock compression), `foreground_regressions = 0`, `100% 0-ULP` across all 12 GPU trials.

### 2.1 `RTX PRO 5000 72GB` (`rtx_pro_5000_72gb_cc120`, `300 W`, GPU 1 — `7` Trials)

| Candidate | Role | Discovery (`N=6`, seed `1498`) | Held-Out Verify (`N=12`, seed `9417`) | `0-ULP` | `ci/abba_stat_gate.py` (`--min-speedup-pct 1.5`) | Final State & Publisher |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| `dory2_prefill_chunk_2048_to_4096_pos_ctrl` (`#1452` Track 1) | `positive_control` | **`+3.64%`** `[+3.61%, +3.67%]` (`6/6`) | **`+3.64%`** `[+3.62%, +3.66%]` (`12/12`) | **EXACT** | **PASS** (`+3.6404%`, CI `[+3.6241%, +3.6590%]`) | `validated` → `mock://tjm8874/LeanSonic#1` |
| `dory2_cuda_graph_off_to_on_ctrl` (Decode Graph) | `positive_control` | **`+1.75%`** `[+1.74%, +1.77%]` (`6/6`) | **`+1.81%`** `[+1.80%, +1.81%]` (`12/12`) | **EXACT** | **PASS** (`+1.8064%`, CI `[+1.7983%, +1.8119%]`) | `validated` → `mock://tjm8874/LeanSonic#2` |
| `dory2_gdp_cta_192_noise_ctrl` (A vs A) | `noise_control` | **`+0.01%`** `[-0.00%, +0.04%]` (`4/6`) | — | **EXACT** | Rejected | `rejected` |
| `dory2_prefill_chunk_2048_vs_4096` (`4096 → 2048`) | `novel_candidate` | **`-3.81%`** `[-3.84%, -3.79%]` (`0/6`) | — | **EXACT** | Rejected | `rejected` (negative retained) |
| `dory2_prefill_chunk_4096_to_1024_sweep` (`4096 → 1024`) | `novel_candidate` | **`-7.04%`** `[-7.06%, -7.03%]` (`0/6`) | — | **EXACT** | Rejected | `rejected` (negative retained) |

### 2.2 `RTX PRO 4500 32GB` (`rtx_pro_4500_32gb_cc120`, `200 W`, GPU 0 — `5` Trials)

| Candidate | Role | Discovery (`N=6`, seed `1498`) | `0-ULP` | Final State |
| :--- | :--- | :--- | :---: | :--- |
| `dory2_prefill_chunk_2048_to_4096_pos_ctrl` | `positive_control` | **`+0.06%`** `[+0.02%, +0.09%]` (`5/6`) | **EXACT** | `rejected` (`< 1.50%`) |
| `dory2_cuda_graph_off_to_on_ctrl` | `positive_control` | **`+1.37%`** `[+1.36%, +1.38%]` (`6/6`) | **EXACT** | `rejected` (`< 1.50%`) |
| `dory2_gdp_cta_192_noise_ctrl` | `noise_control` | **`-0.01%`** `[-0.02%, -0.00%]` (`1/6`) | **EXACT** | `rejected` |
| `dory2_prefill_chunk_2048_vs_4096` | `novel_candidate` | **`-0.21%`** `[-0.21%, -0.20%]` (`0/6`) | **EXACT** | `rejected` |
| `dory2_prefill_chunk_4096_to_1024_sweep` | `novel_candidate` | **`-10.13%`** `[-10.15%, -10.10%]` (`0/6`) | **EXACT** | `rejected` |

---

## 3. Fixed-Budget Coordination Comparison, Watchdog & Isolated Publisher Receipts

1. **Coordinated vs Independent Queues (Fixed Total Trial Budget)**:
   - Under `2` workers targeting a shared 5-task SKU queue with `2` trials each (`4` total trials): independent local queues execute the same first 2 tasks twice (**`50.0%` duplicate trial rate**, `2` unique tasks evaluated), whereas `leansonic hive serve-coord` enforces single-live-lease claiming (**`0.0%` duplicate trial rate**, `4` unique tasks evaluated — **`2.0×` unique-hypothesis coverage per GPU-minute**).
   - Across the live 10-task dual-Blackwell run, coordinated dual-GPU workers achieved `0/12` (`0.0%`) duplicate claims in `420 s` wall-clock with `0` foreground regressions.
2. **Honest Novel Research KPI**:
   - `pos_ctrl_validated = 2` (both strictly excluded from novel KPI), `novel_validated = 0` (both `4096 → 2048` and `4096 → 1024` honestly confirmed slower than `#1452`'s `4096` default on both Blackwell SKUs and retained as negative results to prevent redundant re-testing), `novel_winners_per_gpu_hr = 0.000`.
3. **Live Watchdog & Thermal Safety**:
   - `leansonic hive watch --allow-gpus 0,1 --dry-run` verified live disk quota (`167,439 MiB >= 2,048 MiB`), emitted `watch_receipt.json` (`cycles = 2`, `admitted = 2`, `skipped_stop = 0`), and post-run `hive status` automatically gated GPU 1 (`79 °C > 70 °C` → `idle_admit=false`) while keeping cool GPU 0 (`45 °C`) available.
4. **Isolated Opt-In Publisher (`hive publish`)**:
   - 1st `--execute --mock-gh-dir` call filed exactly `2` privacy-clean mock Issues (`mock://tjm8874/LeanSonic#1`, `#2`, hitting `daily_cap = 2/2`).
   - 2nd retry call filed **`0` duplicates** (`skipped_existing = 2`, `published = 0`).

---

## 4. Reproduction Commands

```bash
# Offline Lean 4 + Rust unit + compiled-binary Phase 1 & Phase 2 E2E tests
cargo test -p leansonic-tuner
cargo test -p leansonic-cli --test private_hive_1498_cli
cargo test -p leansonic-cli --bin leansonic hive

# Live dual-GPU coordinated run + watchdog + isolated mock-GitHub publisher
export LEANSONIC_HIVE_TOKEN="<owner-local-secret>"
./target/release/leansonic hive plan --phase2 --allow-gpus 1 --weights ./weights/dory2.0-4b-gguf/NVIDIA-Nemotron-Labs-Dory2.0-4B-Q8_K_XL.gguf --ledger /tmp/hive_p2
./target/release/leansonic hive serve-coord --ledger /tmp/hive_p2 --bind 127.0.0.1:18498 --token-env LEANSONIC_HIVE_TOKEN &
./target/release/leansonic hive worker --coord http://127.0.0.1:18498 --token-env LEANSONIC_HIVE_TOKEN --allow-gpus 1 --weights ./weights/dory2.0-4b-gguf/NVIDIA-Nemotron-Labs-Dory2.0-4B-Q8_K_XL.gguf
./target/release/leansonic hive publish --ledger /tmp/hive_p2 --out-dir /tmp/hive_pub --mock-gh-dir /tmp/hive_mock_gh --execute
```
