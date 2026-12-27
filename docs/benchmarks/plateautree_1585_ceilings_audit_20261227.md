# Issue `#1585` Ceilings-First Audit: `PlateauTree` Adaptation on Blackwell (`sm_120a`)

- **Date**: `2026-12-27`
- **Target Issue**: `#1585` (`PlateauTree: Hardware-Tile-Aligned Draft-Tree Speculative Decoding on Ascend NPUs`, Yetkin et al., `arXiv:2612.40521`)
- **Hardware**: `NVIDIA RTX PRO 5000 72GB Blackwell` (`sm_120a`, `1.79 TB/s` GDDR7 HBM-class bandwidth, CUDA Graphs active)
- **Models Audited**: `Qwen4-35B-A3B NVFP4` (`PresetB-Q6Q8`, `FP16 KV`, `40/40` VRAM, 5-layer `DFlash-2` + `WeaverTree` + `OnlineSpec`) & `Qwen3.8-Flash-Next` (`z24` `48/48` VRAM + 1-layer `MTP`)
- **Verdict**: **CEILINGS-FIRST NO-GO (Audit-Only Close — `0` runtime code changes, `0` opt-in flags)**

---

## 1. Executive Summary (Stop-Rule Evaluation)

Issue `#1585` requires measuring `(i) verify latency discontinuities across tree budgets B = 2..16` and `(ii) rejected-branch KV & GDN write-byte share` before implementation, and **closing audit-only if the combined E2E ceiling is `< 3.0%`**.

Physical `RTX PRO 5000 72 GB` telemetry establishes a combined E2E ceiling of **`< 0.02%`** (**`> 150×` below** the `3.0%` stop rule):

1. **LeanSonic Already Sits Strictly Below the Single Blackwell Verify Cliff (`B = 8 → 9`)**:
   - Real `verify_spec_tokens` latency is smooth across `B = 2..8` and exhibits a single discrete jump at **`B = 8 → 9`** (`+23.3%` at `P = 128`: `7.473 → 9.211 ms`; `+27.4%` at `P = 32,768`: `9.604 → 12.237 ms`).
   - LeanSonic ALREADY enforces `B <= 6` for tree verification (`q4_spec_tree_max_b_1366_ir` + `TAPS_GRAPH_BUCKETS_C1`) and `B <= 8` (`cap = 7`) for `DFlash-2` linear verification — never crossing `B = 8 → 9`.
   - `q4_gdn_verify_8col` and `q4_qsa_attn_verify_dense_2q` use zero additional SMEM per tree node (`128 KiB` L1 carveout preserved across `B = 1..16`), unlike Ascend NPU's Unified Buffer tile steps.
2. **Rejected-Branch KV & GDN Write Traffic Is `< 0.003%` at `C = 1` (`< 0.02%` at `C = 32`)**:
   - `q4_gdn_verify_8col` ALREADY holds fork states in 4 zero-SMEM register slots (`s_fork..s_fork3`) and commits ONLY the accepted path — **`0 B` rejected GDN HBM writes**.
   - `Qwen4-35B-A3B` has `10` QSA layers (`4` KV heads × `256` head_dim × `2` K/V × `2 B` FP16 = `40 KiB/tok`). Even in the worst case where all `d = 7` draft tokens at `B = 8` are rejected, total KV write volume is `280 KiB` (`286,720 B`), taking **`0.16 µs`** at `1.79 TB/s` = **`0.0021%`** of a `7.473 ms` verify step (`0.0017%` of a `9.604 ms` `32K` step; `~0.014%` across `C = 32` simultaneous full-reject slots).
   - Combined with prior `nsys --cuda-graph-trace=node` evidence (`docs/benchmarks/pastree_1461_ceilings_audit_20261224.md`: total `GDN + QSA` share `7.63%–11.31%` capped at sparse `eff_len = 2048` for `32K+`, `6.31%` on `Qwen3.8`), read-only split-KV verify + deferred single-launch commit cannot recover `>= 3.0%` E2E.

---

## 2. Empirical `RTX PRO 5000 72 GB` Verify Plateau Sweep (`B = 2..16`, `P = 128` & `P = 32,768`)

Measured warm (`1` warmup + `8` repeats, median `verify_spec_tokens(cur, draft)`):

| `B` (`1+d`) | `d` Drafts | `P = 128` Verify (`ms`) | Step `Δ` | `P = 32,768` Verify (`ms`) | Step `Δ` | Worst-Case Rejected KV Writes (`KiB`) | HBM Write Time (`@1.79 TB/s`) | Share of Verify (`128` / `32K`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `2` | `1` | `5.078` | — | `4.832` | — | `40.0` | `0.023 µs` | `0.0004%` / `0.0005%` |
| `3` | `2` | `5.325` | `+4.9%` | `6.012` | `+24.4%` | `80.0` | `0.046 µs` | `0.0009%` / `0.0008%` |
| `4` | `3` | `6.087` | `+14.3%` | `6.800` | `+13.1%` | `120.0` | `0.069 µs` | `0.0011%` / `0.0010%` |
| `5` | `4` | `6.521` | `+7.1%` | `7.451` | `+9.6%` | `160.0` | `0.092 µs` | `0.0014%` / `0.0012%` |
| `6` | `5` | `6.992` | `+7.2%` | `8.011` | `+7.5%` | `200.0` | `0.114 µs` | `0.0016%` / `0.0014%` |
| `7` | `6` | `7.382` | `+5.6%` | `8.667` | `+8.2%` | `240.0` | `0.137 µs` | `0.0019%` / `0.0016%` |
| **`8`** | **`7`** | **`7.473`** | **`+1.2%`** | **`9.604`** | **`+10.8%`** | **`280.0`** | **`0.160 µs`** | **`0.0021%` / `0.0017%`** |
| **`9`** | **`8`** | **`9.211`** | **`+23.3%` CLIFF** | **`12.237`** | **`+27.4%` CLIFF** | `320.0` | `0.183 µs` | `0.0020%` / `0.0015%` |
| `10` | `9` | `9.740` | `+5.7%` | `13.241` | `+8.2%` | `360.0` | `0.206 µs` | `0.0021%` / `0.0016%` |
| `12` | `11` | `11.438` | — | `14.041` | — | `440.0` | `0.252 µs` | `0.0022%` / `0.0018%` |
| `14` | `13` | `12.569` | — | `15.983` | — | `520.0` | `0.298 µs` | `0.0024%` / `0.0019%` |
| `16` | `15` | `13.632` | — | `17.042` | — | `600.0` | `0.343 µs` | `0.0025%` / `0.0020%` |

Live `32K` (`32,768` tok) E2E decode on `RTX PRO 5000 72 GB` (`128` gen tokens, `0-ULP` sha256 identical):
- `Solo (spec=0)`: **`3.81 ms/tok` (`262.4 tok/s`)**
- `DFlash-2 (spec=7, B <= 8)`: **`6.72 ms/win` (`680.3 tok/s`, `4.54 tok/win`, `87.6%` accept)**

---

## 3. Clean-Room Attribution & Decision

- **Idea Reference**: Yetkin et al., *PlateauTree: Hardware-Tile-Aligned Draft-Tree Speculative Decoding on Ascend NPUs*, `arXiv:2612.40521` (2026-12-24). Zero external code referenced or copied.
- **Decision**: Closed **audit-only** per `#1585` stop rule (`< 0.02% << 3.0%` E2E ceiling). Zero runtime changes or opt-in flags added.
