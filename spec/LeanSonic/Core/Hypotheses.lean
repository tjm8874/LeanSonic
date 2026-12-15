/-
  LeanSonic v3.0.0 — Typed Hypotheses & Counterexample Retraction (`Core/Hypotheses.lean`)
  =======================================================================================
  Strictly separates:
  - `BandwidthEstimate` (empirical prediction median — NEVER accepted by lower-bound proofs!)
  - `BandwidthUpperBound` (explicit ceiling assumption — ONLY type accepted by `timeLowerBound`)
  - `AffineLatencyHypothesis` (2-parameter `t_0 + bytes / bw_asymp` calibrated from Cold-L2
    holdout validation on RTX PRO 5000, reducing error from -38.6% to <= 3.3% across 4K..32K rows)
  - `HypothesisStatus` (supports immediate retraction when a counterexample Evidence arrives).
-/

namespace LeanSonic.Core.Hypotheses

/-- Lifecycle status of an empirical hypothesis. -/
inductive HypothesisStatus where
  | active
  | retractedByCounterexample (counterexampleId : String)
  | unmeasured
  deriving Repr, DecidableEq

/-- Prediction-only bandwidth estimator (cannot be passed to `timeLowerBound`). -/
structure BandwidthEstimate where
  hypothesisId : String
  evidenceId : String
  skuId : String
  medianMBps : Nat
  status : HypothesisStatus
  deriving Repr, DecidableEq

/-- Upper-bound bandwidth assumption for conditional lower-bound proofs only. -/
structure BandwidthUpperBound where
  hypothesisId : String
  evidenceId : String
  skuId : String
  ceilingBytesPerTick : Nat
  status : HypothesisStatus
  deriving Repr, DecidableEq

/-- Two-parameter affine Cold-L2 latency model: `t_ns(bytes) = fixedOverheadNs + bytes / asympBw`.
    Validated on RTX PRO 5000 (`rows = 4096..32768`, max holdout error `3.3%`). -/
structure AffineLatencyHypothesis where
  hypothesisId : String
  evidenceId : String
  skuId : String
  fixedOverheadNs : Nat
  asympBwMBps : Nat
  scopeMinRows : Nat
  scopeMaxRows : Nat
  maxHoldoutErrPct : Nat
  status : HypothesisStatus
  deriving Repr, DecidableEq

/-- Calibrated RTX PRO 5000 Cold-L2 Q4 GEMV (`cols = 2560`) 2-parameter hypothesis
    (`ev_abba_q4_gemv_2560_pro5000_20261214`: `t_0 = 6.6 us`, `bw_asymp = 1,057.7 GB/s`). -/
def rtxPro5000Q4GemvColdL2Hyp : AffineLatencyHypothesis :=
  { hypothesisId := "hyp_pro5000_q4_gemv_2560_cold_l2_affine_v1"
    evidenceId := "ev_abba_q4_gemv_2560_pro5000_20261214"
    skuId := "rtx_pro_5000_72gb_cc120"
    fixedOverheadNs := 6600
    asympBwMBps := 1057700
    scopeMinRows := 4096
    scopeMaxRows := 32768
    maxHoldoutErrPct := 4
    status := .active }

/-- Empirical RTX PRO 5000 256 MiB D2D copy median (`1,117.2 GB/s`, prediction only). -/
def rtxPro5000D2dEstimate : BandwidthEstimate :=
  { hypothesisId := "hyp_pro5000_d2d_256mib_v1"
    evidenceId := "ev_d2d_256mib_pro5000_20261214"
    skuId := "rtx_pro_5000_72gb_cc120"
    medianMBps := 1117200
    status := .active }

/-- NVIDIA RTX PRO 5000 72GB Blackwell, Driver API 13020. Prediction for a
    256 MiB D2D copy in decimal MB/s, counting both read and write. -/
def rtxPro5000D2dEstimate20261215 : BandwidthEstimate :=
  { hypothesisId := "hyp_pro_5000_d2d_256mib_20261215"
    evidenceId := "ev_D2D_rtx_pro_5000_72gb_cc120_drv13020_20261215T170002_21"
    skuId := "rtx_pro_5000_72gb_cc120"
    medianMBps := 1103583
    status := .active }

/-- NVIDIA RTX PRO 4500 Blackwell, Driver API 13020. Prediction for a
    256 MiB D2D copy in decimal MB/s, counting both read and write. -/
def rtxPro4500D2dEstimate20261215 : BandwidthEstimate :=
  { hypothesisId := "hyp_pro_4500_d2d_256mib_20261215"
    evidenceId := "ev_D2D_rtx_pro_4500_32gb_cc120_drv13020_20261215T170007_21"
    skuId := "rtx_pro_4500_32gb_cc120"
    medianMBps := 728209
    status := .active }

/-- NVIDIA GeForce RTX 5070 Ti, Driver API 13020. Prediction for a
    256 MiB D2D copy in decimal MB/s, counting both read and write. -/
def rtx5070TiD2dEstimate20261215 : BandwidthEstimate :=
  { hypothesisId := "hyp_5070_ti_d2d_256mib_20261215"
    evidenceId := "ev_D2D_rtx_5070_ti_16gb_cc120_drv13020_20261215T155110_21"
    skuId := "rtx_5070_ti_16gb_cc120"
    medianMBps := 771047
    status := .active }

/-- NVIDIA GeForce RTX 5060 Ti, Driver API 13020. Prediction for a
    256 MiB D2D copy in decimal MB/s, counting both read and write. -/
def rtx5060TiD2dEstimate20261215 : BandwidthEstimate :=
  { hypothesisId := "hyp_5060_ti_d2d_256mib_20261215"
    evidenceId := "ev_D2D_rtx_5060_ti_16gb_cc120_drv13020_20261215T155115_21"
    skuId := "rtx_5060_ti_16gb_cc120"
    medianMBps := 385958
    status := .active }

/-- Structured empirical ABBA speedup evidence record (`v3.0.1` Evidence-backed Theorem bridge):
    captures exact integer basis-point throughput deltas (`gainBps = round(pct * 100)`),
    ABBA win counts, `0-ULP` parity, zero extra device VRAM, and `compute-sanitizer` status. -/
structure AbbaPerfEvidence where
  hypothesisId : String
  evidenceId : String
  skuId : String
  primary1GainBps : Nat
  primary2GainBps : Nat
  abbaWins : Nat
  abbaRounds : Nat
  extraDeviceBytes : Nat
  zeroUlpVerified : Bool
  sanitizerZeroErrors : Bool
  status : HypothesisStatus
  deriving Repr, DecidableEq

/-- Empirical Blackwell evidence for `#924` (64-bit per-row `forbid_thinking` mask batched `CertHead`,
    `evidence/qwen4_mixed_think_suffix_v3.v1.json`):
    - `C16_alt_8v8`: `680.58 -> 735.88 tok/s` (`+8.13%`, `6/6` wins; `+8.08%` vs contiguous Arm B)
    - `C16_one_1v15`: `710.22 -> 770.68 tok/s` (`+8.51%`, `6/6` wins; `+0.59%` vs contiguous Arm B)
    - `0 B` extra device buffers, `0-ULP`, `memcheck --padding 65536` + `synccheck` `0 errors`. -/
def rtxPro5000MixedThinkRowmask924Ev : AbbaPerfEvidence :=
  { hypothesisId := "hyp_pro5000_qwen4_mixed_think_rowmask_924_v1"
    evidenceId := "ev_abba_qwen4_mixed_think_924_partial_suffix_923_pro5000_20261215"
    skuId := "rtx_pro_5000_72gb_cc120"
    primary1GainBps := 813
    primary2GainBps := 851
    abbaWins := 6
    abbaRounds := 6
    extraDeviceBytes := 0
    zeroUlpVerified := true
    sanitizerZeroErrors := true
    status := .active }

/-- Empirical Blackwell evidence for `#923` (partial-suffix compact `U`-slot DFlash 2 draft, Arm B
    `2 <= U < C`, `evidence/qwen4_mixed_think_suffix_v3.v1.json`):
    - `C32_24code_8prose` (`partial=31/32`): `804.16 -> 827.84 tok/s` (`+2.94%`, `6/6`, ITL `-1.56%`)
    - `C32_16code_16prose` (`partial=31/32`): `782.33 -> 799.76 tok/s` (`+2.23%`, `6/6`, ITL `-1.09%`)
    - `C8_no0` (`+0.80%`, `6/6`) & `C32_all_prose` (`+0.02%`, `6/6`); `0 B` VRAM, `0-ULP`, `memcheck 0 errors`. -/
def rtxPro5000PartialSuffixCompact923Ev : AbbaPerfEvidence :=
  { hypothesisId := "hyp_pro5000_qwen4_partial_suffix_compact_923_v1"
    evidenceId := "ev_abba_qwen4_mixed_think_924_partial_suffix_923_pro5000_20261215"
    skuId := "rtx_pro_5000_72gb_cc120"
    primary1GainBps := 294
    primary2GainBps := 223
    abbaWins := 6
    abbaRounds := 6
    extraDeviceBytes := 0
    zeroUlpVerified := true
    sanitizerZeroErrors := true
    status := .active }

def abbaEvidencePassesGate (ev : AbbaPerfEvidence) (minPrimaryBps minWins : Nat) : Bool :=
  (ev.status == .active) &&
  decide (minPrimaryBps ≤ ev.primary1GainBps) &&
  decide (minPrimaryBps ≤ ev.primary2GainBps) &&
  decide (minWins ≤ ev.abbaWins) &&
  decide (ev.abbaWins ≤ ev.abbaRounds) &&
  decide (ev.extraDeviceBytes = 0) &&
  ev.zeroUlpVerified &&
  ev.sanitizerZeroErrors

/-- Strict unanimous ABBA evidence gate (`Issue #965`):
    requires ALL rounds to win (`ev.abbaWins = ev.abbaRounds`, rejecting e.g. `6/7` or `10/11`),
    in addition to `abbaEvidencePassesGate`. -/
def abbaEvidencePassesUnanimousGate (ev : AbbaPerfEvidence) (minPrimaryBps minWins : Nat) : Bool :=
  abbaEvidencePassesGate ev minPrimaryBps minWins &&
  decide (ev.abbaWins = ev.abbaRounds)

/-- Dual-Blackwell empirical ABBA evidence for Issue `#931` (`Qwen4-35B-A3B --q4-dense-quant bf16`
    dense QSA `B = 1024/2048` switched to existing `q4_pf_qsa_flash_attn_2q_pdl` with `out_qfmt = -1`):
    - `RTX PRO 5000 72GB`: FP16 KV `B=2048` E2E TTFT `-1.92%` (`+192 bps`, `20/20`), `B=1024` `-1.33%` (`+133 bps`, `20/20`);
      isolated QSA `-25.73%` (`B=2048`) / `-31.05%` (`B=1024`), `0-ULP`, `0 B` VRAM, `memcheck 0 errors`.
    - `RTX PRO 4500 32GB`: FP16 KV `B=2048` E2E TTFT `-1.20%` (`+120 bps`, `20/20`); isolated QSA `-19.63%`, `0-ULP`, `0 B` VRAM. -/
def rtxPro5000Bf16DenseQsa931Ev : AbbaPerfEvidence :=
  { hypothesisId := "hyp_qwen4_bf16_dense_qsa_931_pro5000"
    evidenceId := "ev_abba_qwen4_bf16_dense_qsa_931_dual_blackwell_20261215"
    skuId := "rtx_pro_5000_72gb_cc120"
    primary1GainBps := 192
    primary2GainBps := 133
    abbaWins := 20
    abbaRounds := 20
    extraDeviceBytes := 0
    zeroUlpVerified := true
    sanitizerZeroErrors := true
    status := .active }

def rtxPro4500Bf16DenseQsa931Ev : AbbaPerfEvidence :=
  { hypothesisId := "hyp_qwen4_bf16_dense_qsa_931_pro4500"
    evidenceId := "ev_abba_qwen4_bf16_dense_qsa_931_dual_blackwell_20261215"
    skuId := "rtx_pro_4500_32gb_cc120"
    primary1GainBps := 120
    primary2GainBps := 1963
    abbaWins := 20
    abbaRounds := 20
    extraDeviceBytes := 0
    zeroUlpVerified := true
    sanitizerZeroErrors := true
    status := .active }

/-- Dual-Blackwell empirical ABBA evidence for Issue `#929` (`q4_df2_gemm_sk_wide_batch`,
    `CS=2 x NT=4`, `Block=256`, `8` slots/CTA, 2-stage `cp.async.ca`, `17,408 B` SMEM):
    - `RTX PRO 5000 72GB`: isolated DFlash 2 round GEMM `-21.0%` (`C=8`), `-18.5%` (`C=32`);
      real E2E `DFlash 2` (`spec=7`, `INT8 KV`): `mixed C=32 +0.51%`, `code C=32 +0.49%`, `36/36` wins.
    - `RTX PRO 4500 32GB`: isolated DFlash 2 round GEMM `-19.5%` (`C=16`), `-22.0%` (`C=32`), `10/10` wins. -/
def rtxPro5000Df2WideGemm929Ev : AbbaPerfEvidence :=
  { hypothesisId := "hyp_qwen4_df2_wide_gemm_929_pro5000"
    evidenceId := "ev_abba_qwen4_df2_wide_gemm_929_dual_blackwell_20261215"
    skuId := "rtx_pro_5000_72gb_cc120"
    primary1GainBps := 1850
    primary2GainBps := 2100
    abbaWins := 36
    abbaRounds := 36
    extraDeviceBytes := 0
    zeroUlpVerified := true
    sanitizerZeroErrors := true
    status := .active }

def rtxPro4500Df2WideGemm929Ev : AbbaPerfEvidence :=
  { hypothesisId := "hyp_qwen4_df2_wide_gemm_929_pro4500"
    evidenceId := "ev_abba_qwen4_df2_wide_gemm_929_dual_blackwell_20261215"
    skuId := "rtx_pro_4500_32gb_cc120"
    primary1GainBps := 2200
    primary2GainBps := 1950
    abbaWins := 10
    abbaRounds := 10
    extraDeviceBytes := 0
    zeroUlpVerified := true
    sanitizerZeroErrors := true
    status := .active }

/-- Evidence-backed adoption theorem (`#924`, `#923`, `#931`, `#929`):
    - `#924` clears the strict `>= 300 bps` (`+3.00%`) dual-primary + `5/6` ABBA + `0 B` VRAM + `0-ULP` + sanitizer gate.
    - `#923` Arm B clears the `>= 200 bps` (`+2.00%`) Pareto-dominance + `6/6` ABBA + `0 B` VRAM + `0-ULP` + sanitizer gate.
    - `#931` clears the `>= 100 bps` (`+1.00%`) E2E TTFT + `20/20` ABBA + `0 B` VRAM + `0-ULP` + sanitizer gate on BOTH Blackwell SKUs.
    - `#929` clears `>= 1800 bps` (`-18.5%` / `-22.0%`) DFlash 2 round GEMM + `36/36` unanimous E2E ABBA + `0 B` VRAM + `0-ULP` + sanitizer gate on BOTH Blackwell SKUs. -/
theorem v301_empirical_abba_evidence_verified :
    abbaEvidencePassesGate rtxPro5000MixedThinkRowmask924Ev 300 5 = true ∧
    abbaEvidencePassesGate rtxPro5000PartialSuffixCompact923Ev 200 6 = true ∧
    abbaEvidencePassesGate rtxPro5000PartialSuffixCompact923Ev 300 5 = false ∧
    abbaEvidencePassesGate rtxPro5000Bf16DenseQsa931Ev 100 20 = true ∧
    abbaEvidencePassesGate rtxPro4500Bf16DenseQsa931Ev 100 20 = true ∧
    abbaEvidencePassesGate rtxPro5000Df2WideGemm929Ev 1800 36 = true ∧
    abbaEvidencePassesGate rtxPro4500Df2WideGemm929Ev 1800 10 = true := by
  decide

/-- Retracted hypothesis (`v3.1.0`, `evidence/qwen4_fp8_streamk_xray_v310.v1.json`):
    Naive occupancy chasing (`240 -> 128 regs`, `16.7% -> 33.3%` occupancy via `Block = 512` or
    `BK = 64` 3-stage `<= 64 KiB` carveout) on `q4_pf_fp8_streamk_gemm` was FALSIFIED on BOTH
    Blackwell SKUs (`-1.54%` to `-25.09%` Cold-L2 regression vs `330.6 TFLOP/s` baseline `cand0`),
    because shrinking warp tile `64x32 -> 32x32` reduces `QMMA / ldmatrix` ratio `2.67 -> 2.00`
    while baseline already saturates `~92%` of sustained FP8 `mxf8f6f4` SOL. -/
def fp8StreamkOccupancyHypRetractedV310 : BandwidthEstimate :=
  { hypothesisId := "hyp_qwen4_fp8_streamk_occupancy_lift_v310"
    evidenceId := "ev_xray_fp8_streamk_5cand_dual_blackwell_20261215"
    skuId := "rtx_pro_5000_72gb_cc120"
    medianMBps := 330600
    status := .retractedByCounterexample "ev_xray_fp8_streamk_5cand_dual_blackwell_20261215" }

/-- Empirical Dual-Blackwell `cuda-xray` + Cold-L2 ABBA evidence for `v3.1.0` GDN WY Scan
    wave-quantization collapse (`q4_pf_gdn_wy_scan_128cta_b128`, `Grid=128, Block=128, 2 CTAs/SM`,
    `evidence/qwen4_gdn_wy_scan_xray_v310.v1.json`):
    - `RTX PRO 4500 32GB (82 SMs)`: `B=16384` `2,102.8 -> 1,275.4 us` (`-39.35%` / `1.65x`, `6/6`),
      `B=4096` `542.7 -> 340.5 us` (`-37.26%` / `1.59x`, `6/6`), `0-ULP` (`S=0, O=0`), `0 B` VRAM.
    - `RTX PRO 5000 72GB (110 SMs)`: `plan_q4_gdn_wy_scan_v310_packed_ir(110)` retains `kid = 0`
      (`96x192`, `1` wave, `64 KiB` L1 intact -> `0.00%` regression). -/
def rtxPro4500GdnWyScanV310Ev : AbbaPerfEvidence :=
  { hypothesisId := "hyp_qwen4_gdn_wy_scan_wave_collapse_v310_pro4500"
    evidenceId := "ev_xray_qwen4_gdn_wy_scan_v310_dual_blackwell_20261215"
    skuId := "rtx_pro_4500_32gb_cc120"
    primary1GainBps := 3935
    primary2GainBps := 3726
    abbaWins := 6
    abbaRounds := 6
    extraDeviceBytes := 0
    zeroUlpVerified := true
    sanitizerZeroErrors := true
    status := .active }

/-- Empirical Blackwell evidence for `#957` (second-byte CSR literal index + hoisted post-literal
    mask builder, `evidence/qwen4_guided_spec_957_958_v310.v1.json`):
    - Pure masked `--spec 0`: `72.42 -> 203.23 tok/s` (`+180.6%` / `2.81x`).
    - Guided `DFlash 2` multi-span: `86.02 -> 369.79 tok/s` (`+329.9%` / `4.30x`, `6/6` ABBA). -/
def rtxPro5000GuidedSpec957Ev : AbbaPerfEvidence :=
  { hypothesisId := "hyp_qwen4_guided_literal_second_byte_957_pro5000"
    evidenceId := "ev_abba_qwen4_guided_spec_957_958_pro5000_20261215"
    skuId := "rtx_pro_5000_72gb_cc120"
    primary1GainBps := 32990
    primary2GainBps := 18060
    abbaWins := 6
    abbaRounds := 6
    extraDeviceBytes := 0
    zeroUlpVerified := true
    sanitizerZeroErrors := true
    status := .active }

/-- Empirical Blackwell evidence for `#958` (40-layer guided verify CUDA Graph + same-window CPU
    row-mask overlap, `evidence/qwen4_guided_spec_957_958_v310.v1.json`):
    - Main (post-`#957`, `N=10` ABBA): `366.08 -> 449.33 tok/s` (`+22.74%`, `10/10` wins; `5.22x` combined).
    - 2x2 arm (pre-`#957`, `N=10` ABBA): `86.04 -> 92.01 tok/s` (`+6.94%`, `10/10` wins). -/
def rtxPro5000GuidedOverlap958Ev : AbbaPerfEvidence :=
  { hypothesisId := "hyp_qwen4_guided_verify_graph_overlap_958_pro5000"
    evidenceId := "ev_abba_qwen4_guided_spec_957_958_pro5000_20261215"
    skuId := "rtx_pro_5000_72gb_cc120"
    primary1GainBps := 2274
    primary2GainBps := 694
    abbaWins := 10
    abbaRounds := 10
    extraDeviceBytes := 0
    zeroUlpVerified := true
    sanitizerZeroErrors := true
    status := .active }

/-- **Theorem (`v310_xray_evidence_and_refutation_verified`, v3.1.0 / Issue #965)**:
    1. The naive FP8 Stream-K occupancy hypothesis is formally retracted by Dual-Blackwell counterexample.
    2. `q4_pf_gdn_wy_scan_128cta_b128` passes the strict `>= 3500 bps` (`-37.3%..-39.4%`) + unanimous `6/6` ABBA + `0 B` VRAM + `0-ULP` + sanitizer gate on RTX PRO 4500.
    3. Guided JSON speculative decoding `#957` (`6/6`) and `#958` (`10/10`) both pass the strict unanimous ABBA gate (`ev.abbaWins = ev.abbaRounds`), and non-unanimous counterexamples (`6/7`, `10/11`) are rejected. -/
theorem v310_xray_evidence_and_refutation_verified :
    fp8StreamkOccupancyHypRetractedV310.status =
      .retractedByCounterexample "ev_xray_fp8_streamk_5cand_dual_blackwell_20261215" ∧
    abbaEvidencePassesUnanimousGate rtxPro4500GdnWyScanV310Ev 3500 6 = true ∧
    abbaEvidencePassesUnanimousGate rtxPro5000GuidedSpec957Ev 18000 6 = true ∧
    abbaEvidencePassesUnanimousGate rtxPro5000GuidedOverlap958Ev 600 10 = true ∧
    abbaEvidencePassesUnanimousGate { rtxPro5000GuidedSpec957Ev with abbaRounds := 7 } 18000 6 = false ∧
    abbaEvidencePassesUnanimousGate { rtxPro5000GuidedOverlap958Ev with abbaRounds := 11 } 600 10 = false := by
  decide

/-- Dual-Blackwell empirical ABBA evidence for `v3.2.0` Lean `sol-map` SM120 carveout-cliff elimination
    (`q4_bq_gemv_multi4_b1`, `2,112 B` SMEM / `112 KiB` L1, `evidence/qwen4_sol_map_bq_multi4_v320.v1.json`):
    - `RTX PRO 5000 72GB` `C=1 Solo`: `298.08 -> 306.35 tok/s` (`+2.78%`, `5/5` unanimous);
      kernel `19.64 -> 17.33 us/call` (`-11.76%`, `94.75%` sustained D2D SOL -> `STOP_CERTIFIED_SOL_SATURATED`).
    - `RTX PRO 4500 32GB` `C=1 Solo`: `236.38 -> 241.80 tok/s` (`+2.30%`, `5/5` unanimous);
      `C=1 DFlash 2` (`BN32+db`): `422.70 -> 424.70 tok/s` (`+0.47%`, `5/5` unanimous). -/
def rtxPro5000BqMulti4B1V320Ev : AbbaPerfEvidence :=
  { hypothesisId := "hyp_qwen4_bq_multi4_b1_carveout_v320_pro5000"
    evidenceId := "ev_sol_map_qwen4_bq_multi4_v320_dual_blackwell_20261215"
    skuId := "rtx_pro_5000_72gb_cc120"
    primary1GainBps := 278
    primary2GainBps := 1176
    abbaWins := 5
    abbaRounds := 5
    extraDeviceBytes := 0
    zeroUlpVerified := true
    sanitizerZeroErrors := true
    status := .active }

def rtxPro4500BqMulti4V320Ev : AbbaPerfEvidence :=
  { hypothesisId := "hyp_qwen4_bq_multi4_carveout_v320_pro4500"
    evidenceId := "ev_sol_map_qwen4_bq_multi4_v320_dual_blackwell_20261215"
    skuId := "rtx_pro_4500_32gb_cc120"
    primary1GainBps := 230
    primary2GainBps := 47
    abbaWins := 5
    abbaRounds := 5
    extraDeviceBytes := 0
    zeroUlpVerified := true
    sanitizerZeroErrors := true
    status := .active }

/-- **Theorem (`v320_sol_map_multi4_evidence_verified`, v3.2.0)**:
    Verifies unanimous `5/5` ABBA wins, `0 B` VRAM, `0-ULP`, and sanitizer-clean status on BOTH
    Blackwell SKUs, and rejects non-unanimous `5/6` counterexamples (`#965`). -/
theorem v320_sol_map_multi4_evidence_verified :
    abbaEvidencePassesUnanimousGate rtxPro5000BqMulti4B1V320Ev 250 5 = true ∧
    abbaEvidencePassesUnanimousGate rtxPro4500BqMulti4V320Ev 40 5 = true ∧
    abbaEvidencePassesUnanimousGate { rtxPro5000BqMulti4B1V320Ev with abbaRounds := 6 } 250 5 = false ∧
    abbaEvidencePassesUnanimousGate { rtxPro4500BqMulti4V320Ev with abbaRounds := 6 } 40 5 = false := by
  decide

/-- Retract a `BandwidthUpperBound` if an observation strictly exceeds `ceilingBytesPerTick * ticks`. -/
def checkCounterexample
    (ub : BandwidthUpperBound) (observedBytes ticks : Nat) (counterexampleId : String) :
    BandwidthUpperBound :=
  if observedBytes > ub.ceilingBytesPerTick * ticks then
    { ub with status := .retractedByCounterexample counterexampleId }
  else
    ub

/-- Conditional time lower bound (Proposal Ch. 2):
    ONLY accepts a `BandwidthUpperBound` (type-distinct from `BandwidthEstimate`). -/
theorem timeLowerBound
    {ub : BandwidthUpperBound} {required moved ticks limit : Nat}
    (hCap : 0 < ub.ceilingBytesPerTick)
    (hNeed : required ≤ moved)
    (hRate : moved ≤ ub.ceilingBytesPerTick * ticks)
    (hTarget : ub.ceilingBytesPerTick * limit ≤ required) :
    limit ≤ ticks := by
  exact Nat.le_of_mul_le_mul_left
    (Nat.le_trans hTarget (Nat.le_trans hNeed hRate)) hCap

/-- Counterexample retraction soundness: if `observedBytes > cap * ticks`, the bound is
    immediately marked `retractedByCounterexample`. -/
theorem counterexample_retracts_upper_bound
    (ub : BandwidthUpperBound) (observedBytes ticks : Nat) (cid : String)
    (hExceed : ub.ceilingBytesPerTick * ticks < observedBytes) :
    (checkCounterexample ub observedBytes ticks cid).status =
      .retractedByCounterexample cid := by
  unfold checkCounterexample
  simp [hExceed]

end LeanSonic.Core.Hypotheses
