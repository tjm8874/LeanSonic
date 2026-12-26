# LeanSonic Private Hive Phase 3 — 15-Minute Continuous Idle Auto-Probe Watchdog & 4-GPU Wave 2 Receipt (`#1498`, 2026-12-26)

## Scope
1. **Lean 4 SSOT Continuous 15-Minute Idle Auto-Release State Machine (`PrivateHivePhase2_1498.lean`)**:
   - Added `hiveDefaultIdleTriggerSecs1498 = 900` (`HIVE_DEFAULT_IDLE_TRIGGER_SECS_1498_SSOT = 900`), `hiveIdleStreakNext1498`, and `hiveIdleTriggerReady1498` exported via `LowRustIR` (`hive_idle_streak_next_1498_ir`, `hive_idle_trigger_ready_1498_ir`).
   - Proved 3 constructive safety theorems (`hive_idle_streak_resets_on_activity_1498`, `hive_idle_trigger_never_fires_early_1498`, `hive_idle_streak_advances_when_idle_1498`) + IR soundness proofs (`11,100` Lean 4 theorems across `178` modules, `0 sorry`, `0` custom axioms, `0` Gate 0 touches).
2. **24/7 Watchdog & `systemd --user` Deployment (`hive watch` & `hive systemd-unit`)**:
   - Upgraded `leansonic hive watch` with `--idle-trigger-secs <N>` / `--auto-15m` (`900s`), `--auto-replan <phase2|extended|wave2>`, `--forever`, and persisted `watch_state.json` / enriched `watch_receipt.json`.
   - Any GPU activity, foreign compute process, thermal/VRAM breach, foreground serving demand, or `STOP` sentinel resets `idle_streak_secs = 0` immediately; after releasing 1 bounded probe, the streak resets to `0` so the next probe waits a fresh continuous idle window.
   - Added `leansonic hive systemd-unit` generating ready-to-enable `leansonic-hive-watch.service` units (installed on both Blackwell hosts with `--idle-trigger-secs 900 --interval-secs 30 --cooldown-secs 120 --abba-rounds 8 --auto-replan wave2 --forever`).
3. **Wave 2 Exact 8-Candidate Matrix (`leansonic hive plan --wave2`)**:
   - 3-point `GQA3 Split-KV` context sweep (`p=1024, 2048, 8192`) to root-cause the Wave 1 `RTX 5060 Ti` `p=4096` `0ulp=false` anomaly, elastic `K=2`/`K=3` decode CTA & prefill chunk sweeps, `K=2` CUDA Graph positive control, and `16K` WY-GDP probe.

## Live Multi-GPU Wave 2 Results (4 Blackwell SKUs, `N=8` Discovery → `N=12` Held-Out Verify)

| Candidate | RTX PRO 5000 72GB | RTX PRO 4500 32GB | RTX 5070 Ti 16GB | RTX 5060 Ti 16GB |
| :--- | :--- | :--- | :--- | :--- |
| `dory2_w2_wy_gdp_off_to_on_p16k` | **`+49.82%`** (`12/12`, `0-ULP`, **VALIDATED**) | **`+35.43%`** (`12/12`, `0-ULP`, **VALIDATED**) | **`+32.01%`** (`12/12`, `0-ULP`, **VALIDATED**) | queued (budget/timeout stop) |
| `dory2_w2_gqa3_splitkv_p1024` | **`+14.80%`** (`12/12`, `0-ULP`, **VALIDATED**) | **`+10.11%`** (`12/12`, `0-ULP`, **VALIDATED**) | `+9.86%` (`0ulp=false`, rejected) | **`+5.49%`** (`12/12`, `0-ULP`, **VALIDATED**) |
| `dory2_w2_gqa3_splitkv_p2048` | `+14.63%` (`0ulp=false`, rejected) | `+9.83%` (`0ulp=false`, rejected) | **`+9.64%`** (`12/12`, `0-ULP`, **VALIDATED**) | `+5.28%` (`0ulp=false`, rejected) |
| `dory2_w2_gqa3_splitkv_p8192` | `+42.04%` (`0ulp=false`, rejected) | `+31.60%` (`0ulp=false`, rejected) | `+31.06%` (`0ulp=false`, rejected) | `+16.95%` (`8/8`, `0-ULP`, 300s child cap) |
| `dory2_w2_prefill_chunk_2048_to_4096_k3_p16k` | **`+3.60%`** (`12/12`, `0-ULP`, **VALIDATED**) | `+0.60%` (`8/8`, `0-ULP`, rejected) | `+1.48%` (`8/8`, `0-ULP`, rejected) | queued |
| `dory2_w2_prefill_chunk_2048_to_4096_k2_p8k` | **`+3.57%`** (`12/12`, `0-ULP`, **VALIDATED**) | `+0.29%` (`8/8`, `0-ULP`, rejected) | `+1.34%` (`8/8`, `0-ULP`, rejected) | queued |
| `dory2_w2_cuda_graph_k2_ctrl` | **`+1.79%`** (`12/12`, `0-ULP`, **VALIDATED**) | `+1.30%` (`8/8`, `0-ULP`, rejected) | **`+1.52%`** (`12/12`, `0-ULP`, **VALIDATED**) | queued |
| `dory2_w2_gdp_cta_192_to_96_k2` | `-0.17%` (`0/8`, rejected) | `-0.11%` (`1/8`, `0-ULP`, rejected) | `-0.13%` (`0/8`, rejected) | queued |

### Key Scientific & Safety Findings Verified Live
1. **Root-Cause of Wave 1 `RTX 5060 Ti` `GQA3 Split-KV` `0ulp=false`**: Proven across all 4 Blackwell SKUs (`36..110` SMs) to be a **cross-SKU floating-point associative reduction difference** in `GQA3 Split-KV` multi-split tree softmax merge (whose split count depends on GPU SM count), NOT a 5060 Ti hardware fault. Private Hive's `0-ULP` gate caught every single flip deterministically.
2. **Live Continuous Idle-Trigger Verification (`PRO 4500`, `--idle-trigger-secs 10 --interval-secs 5 --max-cycles 3`)**: `cycle 1` accumulated `5/10s` (`skipped_idle_streak=1`), `cycle 2` hit `10/10s` and released 1 bounded GPU probe (`admitted=1`) then reset streak to `0`, and `cycle 3` restarted fresh `5/10s` accumulation (`watch_state.json` & `watch_receipt.json` persisted cleanly).
3. **Live Fail-Closed Guards**: Thermal guard paused `PRO 5000` at `75 °C > 70 °C`, foreign-process guard refused to collide with an active process on GPU 1, and bounded `300s` subprocess timeout cleanly killed a slow `5060 Ti` `8K` verify trial with zero orphan processes.
