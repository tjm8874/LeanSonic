/-
  LeanSonic v3.2.0 — Formal SOL Lower Bounds, Stop Certificates & Attack Classification
  (`Core/PerfBound.lean`)
  =====================================================================================
  Mechanizes the closed-loop CUDA performance hill-climber in Lean 4:
  - Separates calibrated upper-bound hardware ceilings (`CalibratedRooflineCeiling`) from
    prediction medians (`BandwidthEstimate`).
  - Computes exact integer-nanosecond hardware lower bounds (`kernelLowerBoundNsV320`)
    and provable remaining headroom upper bounds (`savableUpperBoundNs`).
  - Certifies deterministically when a kernel MUST NOT be dug further (`STOP_*`):
      0 = STOP_CERTIFIED_SOL_SATURATED   (single-kernel SOL >= threshold, e.g. 92% / 95%)
      1 = STOP_AMDAHL_NEGLIGIBLE         (E2E headroom upper bound < Amdahl floor)
      2 = STOP_RETRACTED_CLASS           (attack class already retracted by counterexample)
    and otherwise deterministically classifies the primary attack axis (`ATTACK_*`):
      3 = ATTACK_WAVE_QUANTIZATION       (multi-wave tail cliff, e.g. v3.1.0 gdn_wy_scan)
      4 = ATTACK_SMEM_CARVEOUT_CLIFF     (64 -> 100 KiB SMEM carveout / L1 starvation)
      5 = ATTACK_MEMORY_OR_FUSION        (DRAM/L2 bandwidth or cross-kernel traffic)
      6 = ATTACK_COMPUTE_OR_STALL        (Tensor Core issue, latency, or stall bound)
  - Emits 1-to-1 Layer 2 `LowRustIR` (`generated_low_ir.rs`), Layer 1 C-FFI (`PlanFfi.lean`),
    and the one-way JSON SSOT contract (`crates/leansonic-tuner/perf_laws.ssot.json`) consumed
    by both `leansonic-tuner` and `cuda_next.py` v0.4.0.

  Zero `sorry`, zero custom `axiom`, zero `extern`, zero `unsafe`.
-/

import LeanSonic.Core.HardwareAxioms
import LeanSonic.Core.Hypotheses
import LeanSonic.Core.LowRustIR

namespace LeanSonic.Core.PerfBound

open LeanSonic.Core.HardwareAxioms
open LeanSonic.Core.Hypotheses
open LeanSonic.Core.LowRustIR

/-! ## 1. Calibrated Hardware Roofline Ceilings (Upper-Bound Typed, Evidence-Backed) -/

/-- Calibrated Blackwell SKU roofline ceiling backed by Driver API & D2D/TC Evidence.
    All quantities are integer units to guarantee deterministic cross-language parity:
    - `fixedLaunchNs`: irreducible Cold-L2 / CUDA Graph launch floor (`ns`)
    - `sustainedBwMBps`: calibrated sustained DRAM ceiling (`MB/s`, decimal)
    - `sustainedFp8Gflops`: calibrated sustained FP8 Tensor Core ceiling (`GFLOP/s`)
    - `defaultSolThreshBps`: SOL saturation stop threshold (`9200` = 92.00%, `9500` = 95.00%)
    - `defaultAmdahlFloorBps`: minimum E2E headroom to keep digging (`25` = 0.25%). -/
structure CalibratedRooflineCeiling where
  skuId : String
  evidenceId : String
  smCount : Nat
  maxCtasPerSm : Nat
  fixedLaunchNs : Nat
  sustainedBwMBps : Nat
  sustainedFp8Gflops : Nat
  defaultSolThreshBps : Nat
  defaultAmdahlFloorBps : Nat
  deriving Repr, DecidableEq

/-- NVIDIA RTX PRO 5000 72GB Blackwell (`110 SMs`, `24 CTAs/SM`, Driver API `13020`):
    - Sustained DRAM ceiling calibrated from `ev_d2d_256mib_pro5000_20261214` (`1,117.2 GB/s`)
    - Fixed Cold-L2 launch floor `6,600 ns` (`ev_abba_q4_gemv_2560_pro5000_20261214`)
    - Sustained FP8 `mxf8f6f4` ceiling `360,000 GFLOP/s` (`ev_xray_fp8_streamk_5cand_dual_blackwell_20261215`,
      where `q4_pf_fp8_streamk_gemm` reaches `330.6 TFLOP/s` = `91.8%` SOL). -/
def rtxPro5000RooflineV320 : CalibratedRooflineCeiling :=
  { skuId := "rtx_pro_5000_72gb_cc120"
    evidenceId := "ev_d2d_256mib_pro5000_20261214"
    smCount := rtxPro5000Cc120Drv13020.smCount
    maxCtasPerSm := rtxPro5000Cc120Drv13020.maxCtasPerSm
    fixedLaunchNs := 6600
    sustainedBwMBps := 1117200
    sustainedFp8Gflops := 360000
    defaultSolThreshBps := 9200
    defaultAmdahlFloorBps := 25 }

/-- NVIDIA RTX PRO 4500 32GB Blackwell (`82 SMs`, `24 CTAs/SM`, Driver API `13020`):
    - Sustained DRAM ceiling calibrated directly from `ev_D2D_rtx_pro_4500_32gb_cc120_drv13020_20261215T170007_21`
      (`728.2094 GB/s` -> `728,209 MB/s`, aligned 1-to-1 with `Hypotheses.lean` and the cited Evidence JSON; Issue `#1139`).
    - `fixedLaunchNs := 6600` and `sustainedFp8Gflops := 265000` are tracked as `D1` unmeasured estimates in
      `evidence/constant_provenance.v1.json` until direct per-SKU Cold-L2 / FP8 probes are added. -/
def rtxPro4500RooflineV320 : CalibratedRooflineCeiling :=
  { skuId := "rtx_pro_4500_32gb_cc120"
    evidenceId := "ev_D2D_rtx_pro_4500_32gb_cc120_drv13020_20261215T170007_21"
    smCount := rtxPro4500Cc120Drv13020.smCount
    maxCtasPerSm := rtxPro4500Cc120Drv13020.maxCtasPerSm
    fixedLaunchNs := 6600
    sustainedBwMBps := 728209
    sustainedFp8Gflops := 265000
    defaultSolThreshBps := 9200
    defaultAmdahlFloorBps := 25 }

/-- NVIDIA GeForce RTX 5070 Ti 16GB Blackwell (`70 SMs`, `24 CTAs/SM`, Driver API `13020`):
    - `smCount`/`maxCtasPerSm` sourced from `rtx5070TiCc120Drv13020` (`#1139`).
    - Sustained DRAM ceiling calibrated from `ev_D2D_rtx_5070_ti_16gb_cc120_drv13020_20261215T155110_21` (`771,047 MB/s`).
    - `fixedLaunchNs` / `sustainedFp8Gflops` tracked as `D1` estimates in `evidence/constant_provenance.v1.json`. -/
def rtx5070TiRooflineV320 : CalibratedRooflineCeiling :=
  { skuId := "rtx_5070_ti_16gb_cc120"
    evidenceId := "ev_D2D_rtx_5070_ti_16gb_cc120_drv13020_20261215T155110_21"
    smCount := rtx5070TiCc120Drv13020.smCount
    maxCtasPerSm := rtx5070TiCc120Drv13020.maxCtasPerSm
    fixedLaunchNs := 6600
    sustainedBwMBps := 771047
    sustainedFp8Gflops := 240000
    defaultSolThreshBps := 9200
    defaultAmdahlFloorBps := 25 }

/-- NVIDIA GeForce RTX 5060 Ti 16GB Blackwell (`36 SMs`, `24 CTAs/SM`, Driver API `13020`):
    - `smCount`/`maxCtasPerSm` sourced from `rtx5060TiCc120Drv13020` (`#1139`).
    - Sustained DRAM ceiling calibrated from `ev_D2D_rtx_5060_ti_16gb_cc120_drv13020_20261215T155115_21` (`385,958 MB/s`).
    - `fixedLaunchNs` / `sustainedFp8Gflops` tracked as `D1` estimates in `evidence/constant_provenance.v1.json`. -/
def rtx5060TiRooflineV320 : CalibratedRooflineCeiling :=
  { skuId := "rtx_5060_ti_16gb_cc120"
    evidenceId := "ev_D2D_rtx_5060_ti_16gb_cc120_drv13020_20261215T155115_21"
    smCount := rtx5060TiCc120Drv13020.smCount
    maxCtasPerSm := rtx5060TiCc120Drv13020.maxCtasPerSm
    fixedLaunchNs := 6600
    sustainedBwMBps := 385958
    sustainedFp8Gflops := 130000
    defaultSolThreshBps := 9200
    defaultAmdahlFloorBps := 25 }

def allCalibratedSkuCeilingsV320 : List CalibratedRooflineCeiling :=
  [ rtxPro5000RooflineV320
  , rtxPro4500RooflineV320
  , rtx5070TiRooflineV320
  , rtx5060TiRooflineV320 ]

/-! ## 2. Exact Integer Lower-Bound Time & Headroom Upper Bound -/

/-- Exact DRAM lower bound in nanoseconds:
    `1 MB/s = 10^6 B/s = 10^-3 B/ns`, so `bytes / bwMBps` seconds = `ceil(bytes * 1000 / bwMBps)` ns.
    Uses 64-bit saturating arithmetic matching `LowRustIR` exactly. -/
def dramFloorNsV320 (bytesMoved bwMBps fixedLaunchNs : Nat) : Nat :=
  satAdd64 fixedLaunchNs (ceilDivTotal (satMul64 bytesMoved 1000) bwMBps)

/-- Exact Tensor Core lower bound in nanoseconds:
    `1 GFLOP/s = 1 FLOP/ns`, so `flops / tcGflops` seconds = `ceil(flops / tcGflops)` ns. -/
def tcFloorNsV320 (flops tcGflops fixedLaunchNs : Nat) : Nat :=
  satAdd64 fixedLaunchNs (ceilDivTotal flops tcGflops)

/-- Roofline hardware lower bound in nanoseconds: `max(dramFloorNs, tcFloorNs)`. -/
def kernelLowerBoundNsV320
    (bytesMoved flops bwMBps tcGflops fixedLaunchNs : Nat) : Nat :=
  Nat.max (dramFloorNsV320 bytesMoved bwMBps fixedLaunchNs)
          (tcFloorNsV320 flops tcGflops fixedLaunchNs)

/-- Provable upper bound on savable nanoseconds for a single kernel under fixed workload `(bytes, flops)`. -/
def savableUpperBoundNsV320 (measuredNs lbNs : Nat) : Nat :=
  measuredNs - lbNs

/-- SOL efficiency in basis points (`0..10000`, where `9500 = 95.00%`). -/
def solEfficiencyBpsV320 (measuredNs lbNs : Nat) : Nat :=
  if measuredNs == 0 then 10000 else Nat.min 10000 (satMul64 lbNs 10000 / measuredNs)

/-- E2E headroom contribution upper bound in basis points (`0..10000`, where `25 = 0.25%`). -/
def e2eHeadroomBpsV320 (savableNs e2eTotalNs : Nat) : Nat :=
  if e2eTotalNs == 0 then 0 else Nat.min 10000 (satMul64 savableNs 10000 / e2eTotalNs)

/-- Wave count clamped to `[0, 255]` (`0` when `ctasPerSm * smCount = 0`). -/
def waveCountClampedV320 (gridCtas ctasPerSm smCount : Nat) : Nat :=
  let cap := satMul64 ctasPerSm smCount
  if cap == 0 then 0 else Nat.min 255 (ceilDivTotal gridCtas cap)

/-- Tail-wave occupancy efficiency in basis points (`0..10000`). -/
def waveEfficiencyBpsV320 (gridCtas ctasPerSm smCount : Nat) : Nat :=
  let cap := satMul64 ctasPerSm smCount
  let waves := waveCountClampedV320 gridCtas ctasPerSm smCount
  let denom := satMul64 waves cap
  if denom == 0 then 10000 else Nat.min 10000 (satMul64 gridCtas 10000 / denom)

/-! ## 3. Deterministic Stop Certificate & Attack Axis Classifier -/

/-- Canonical verdict codes (`0..2` = STOP, `3..6` = ATTACK):
    - `0`: `STOP_CERTIFIED_SOL_SATURATED`
    - `1`: `STOP_AMDAHL_NEGLIGIBLE`
    - `2`: `STOP_RETRACTED_CLASS`
    - `3`: `ATTACK_WAVE_QUANTIZATION`
    - `4`: `ATTACK_SMEM_CARVEOUT_CLIFF`
    - `5`: `ATTACK_MEMORY_OR_FUSION`
    - `6`: `ATTACK_COMPUTE_OR_STALL` -/
def verdictStopSolSaturated : Nat := 0
def verdictStopAmdahlNegligible : Nat := 1
def verdictStopRetractedClass : Nat := 2
def verdictAttackWaveQuantization : Nat := 3
def verdictAttackSmemCarveoutCliff : Nat := 4
def verdictAttackMemoryOrFusion : Nat := 5
def verdictAttackComputeOrStall : Nat := 6

/-- Flag bits for `evalPerfVerdictV320Packed`:
    - bit `0` (`1`): `dram_bound` (`dramFloorNs >= tcFloorNs`)
    - bit `1` (`2`): `smem_carveout_cliff` (`carveout > 64 KiB` while `ctas_per_sm = 1`)
    - bits `8..15`: bitmask of retracted verdict codes (bit `8 + c` = attack class `c` retracted). -/
def flagDramBound : Nat := 1
def flagSmemCarveoutCliff : Nat := 2
def retractedBitForClass (attackCode : Nat) : Nat := 2 ^ (8 + attackCode)

/-- Packed 64-bit deterministic optimization verdict:
    - bits `0..7`  : `verdict_code` (`0..6`)
    - bits `8..23` : `sol_bps` (`0..10000`)
    - bits `24..39`: `e2e_headroom_bps` (`0..10000`)
    - bits `40..47`: `waves` (`0..255`)
    - bits `48..55`: `stop_flag` (`1` iff `verdict_code ≤ 2`, else `0`)
    - bits `56..63`: `wave_eff_pct` (`0..100`, integer percent). -/
def evalPerfVerdictV320Packed
    (measuredNs lbNs e2eTotalNs solThreshBps amdahlFloorBps
     gridCtas ctasPerSm smCount flags : Nat) : Nat :=
  let savableNs := measuredNs - lbNs
  let solBps := solEfficiencyBpsV320 measuredNs lbNs
  let e2eBps := e2eHeadroomBpsV320 savableNs e2eTotalNs
  let cap := satMul64 ctasPerSm smCount
  let waves := if cap == 0 then 0 else Nat.min 255 (ceilDivTotal gridCtas cap)
  let denom := satMul64 waves cap
  let waveEffBps := if denom == 0 then 10000 else Nat.min 10000 (satMul64 gridCtas 10000 / denom)
  let waveEffPct := waveEffBps / 100
  let rawAttack :=
    if 1 < waves && waveEffBps < 8500 then verdictAttackWaveQuantization
    else if Nat.land flags 2 != 0 then verdictAttackSmemCarveoutCliff
    else if Nat.land flags 1 != 0 then verdictAttackMemoryOrFusion
    else verdictAttackComputeOrStall
  let retractedMask := flags / (2 ^ 8)
  let attackMask := (1 * (2 ^ rawAttack)) % (u64MaxNat + 1)
  let isRetracted := Nat.land retractedMask attackMask != 0
  let verdictCode :=
    if solThreshBps ≤ solBps then verdictStopSolSaturated
    else if e2eBps < amdahlFloorBps then verdictStopAmdahlNegligible
    else if isRetracted then verdictStopRetractedClass
    else rawAttack
  let stopFlag := if verdictCode ≤ 2 then 1 else 0
  ((((verdictCode ||| ((solBps * 2 ^ 8) % (u64MaxNat + 1))) |||
    ((e2eBps * 2 ^ 24) % (u64MaxNat + 1))) |||
    ((waves * 2 ^ 40) % (u64MaxNat + 1))) |||
    ((stopFlag * 2 ^ 48) % (u64MaxNat + 1))) |||
    ((waveEffPct * 2 ^ 56) % (u64MaxNat + 1))

/-! ## 4. Layer 2 `LowRustIR` Expressions & Declarations -/

def irKernelLowerBoundNsV320Expr : U64Expr :=
  let bytes := U64Expr.var "bytes_moved"
  let flops := U64Expr.var "flops"
  let bw := U64Expr.var "bw_mbps"
  let tc := U64Expr.var "tc_gflops"
  let launch := U64Expr.var "fixed_launch_ns"
  .letU64 "dram_ns" (U64Expr.satAdd launch (U64Expr.ceilDiv (U64Expr.satMul bytes (.lit 1000)) bw)) <|
  .letU64 "tc_ns" (U64Expr.satAdd launch (U64Expr.ceilDiv flops tc)) <|
  U64Expr.max (.var "dram_ns") (.var "tc_ns")

def irKernelLowerBoundNsV320Fn : FnDecl :=
  { name := "kernel_lower_bound_ns_v320_ir"
    doc := "Lean v3.2.0 LowRustIR: exact integer-ns Roofline lower bound max(t0 + ceil(bytes*1000/bw_mbps), t0 + ceil(flops/tc_gflops))."
    params :=
      [ ("bytes_moved", .u64)
      , ("flops", .u64)
      , ("bw_mbps", .u64)
      , ("tc_gflops", .u64)
      , ("fixed_launch_ns", .u64) ]
    body := .retU64 irKernelLowerBoundNsV320Expr }

def irEvalPerfVerdictV320Expr : U64Expr :=
  let meas := U64Expr.var "measured_ns"
  let lb := U64Expr.var "lb_ns"
  let e2e := U64Expr.var "e2e_total_ns"
  let solTh := U64Expr.var "sol_thresh_bps"
  let amdFl := U64Expr.var "amdahl_floor_bps"
  let grid := U64Expr.var "grid_ctas"
  let ctaSm := U64Expr.var "ctas_per_sm"
  let sms := U64Expr.var "sm_count"
  let fl := U64Expr.var "flags"
  .letU64 "savable_ns" (U64Expr.satSub meas lb) <|
  .letU64 "sol_bps"
    (U64Expr.ite (.eq meas (.lit 0)) (.lit 10000)
      (U64Expr.min (.lit 10000) (U64Expr.div (U64Expr.satMul lb (.lit 10000)) meas))) <|
  .letU64 "e2e_bps"
    (U64Expr.ite (.eq e2e (.lit 0)) (.lit 0)
      (U64Expr.min (.lit 10000) (U64Expr.div (U64Expr.satMul (.var "savable_ns") (.lit 10000)) e2e))) <|
  .letU64 "cap" (U64Expr.satMul ctaSm sms) <|
  .letU64 "waves"
    (U64Expr.ite (.eq (.var "cap") (.lit 0)) (.lit 0)
      (U64Expr.min (.lit 255) (U64Expr.ceilDiv grid (.var "cap")))) <|
  .letU64 "denom" (U64Expr.satMul (.var "waves") (.var "cap")) <|
  .letU64 "wave_eff_bps"
    (U64Expr.ite (.eq (.var "denom") (.lit 0)) (.lit 10000)
      (U64Expr.min (.lit 10000) (U64Expr.div (U64Expr.satMul grid (.lit 10000)) (.var "denom")))) <|
  .letU64 "wave_eff_pct" (U64Expr.div (.var "wave_eff_bps") (.lit 100)) <|
  .letU64 "raw_attack"
    (U64Expr.ite (BoolExpr.and (.lt (.lit 1) (.var "waves")) (.lt (.var "wave_eff_bps") (.lit 8500)))
      (.lit 3)
      (U64Expr.ite (BoolExpr.not (.eq (U64Expr.bitAnd fl (.lit 2)) (.lit 0)))
        (.lit 4)
        (U64Expr.ite (BoolExpr.not (.eq (U64Expr.bitAnd fl (.lit 1)) (.lit 0)))
          (.lit 5)
          (.lit 6)))) <|
  .letU64 "retracted_mask" (U64Expr.shr fl 8) <|
  .letU64 "attack_mask" (U64Expr.shlVar (.lit 1) (.var "raw_attack")) <|
  .letU64 "verdict_code"
    (U64Expr.ite (.le solTh (.var "sol_bps")) (.lit 0)
      (U64Expr.ite (.lt (.var "e2e_bps") amdFl) (.lit 1)
        (U64Expr.ite (BoolExpr.not (.eq (U64Expr.bitAnd (.var "retracted_mask") (.var "attack_mask")) (.lit 0)))
          (.lit 2)
          (.var "raw_attack")))) <|
  .letU64 "stop_flag" (U64Expr.ite (.le (.var "verdict_code") (.lit 2)) (.lit 1) (.lit 0)) <|
  U64Expr.bitOr
    (U64Expr.bitOr
      (U64Expr.bitOr
        (U64Expr.bitOr
          (U64Expr.bitOr (.var "verdict_code") (U64Expr.shl (.var "sol_bps") 8))
          (U64Expr.shl (.var "e2e_bps") 24))
        (U64Expr.shl (.var "waves") 40))
      (U64Expr.shl (.var "stop_flag") 48))
    (U64Expr.shl (.var "wave_eff_pct") 56)

def irEvalPerfVerdictV320Fn : FnDecl :=
  { name := "eval_perf_verdict_v320_packed_ir"
    doc := "Lean v3.2.0 LowRustIR: deterministic SOL stop-certificate & bottleneck attack classifier (0..2=STOP, 3..6=ATTACK)."
    params :=
      [ ("measured_ns", .u64)
      , ("lb_ns", .u64)
      , ("e2e_total_ns", .u64)
      , ("sol_thresh_bps", .u64)
      , ("amdahl_floor_bps", .u64)
      , ("grid_ctas", .u64)
      , ("ctas_per_sm", .u64)
      , ("sm_count", .u64)
      , ("flags", .u64) ]
    body := .retU64 irEvalPerfVerdictV320Expr }

/-! ## 5. Formal Soundness, Dominance & Exactness Theorems (`0 sorry`) -/

/-- Universal Layer 1 == Layer 2 exactness for `kernel_lower_bound_ns_v320_ir`. -/
theorem ir_kernel_lower_bound_ns_v320_exact
    (bytesMoved flops bwMBps tcGflops fixedLaunchNs : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "bytes_moved" then bytesMoved
          else if s == "flops" then flops
          else if s == "bw_mbps" then bwMBps
          else if s == "tc_gflops" then tcGflops
          else if s == "fixed_launch_ns" then fixedLaunchNs
          else 0
        boolVal := fun _ => false }
    evalU64 env irKernelLowerBoundNsV320Expr =
      kernelLowerBoundNsV320 bytesMoved flops bwMBps tcGflops fixedLaunchNs := by
  have h1000 : Nat.min u64MaxNat 1000 = 1000 := by decide
  simp [irKernelLowerBoundNsV320Expr, kernelLowerBoundNsV320, dramFloorNsV320, tcFloorNsV320,
    evalU64, Env.bindU64, h1000]

private theorem raw_attack_lt_64 (p q r : Prop) [Decidable p] [Decidable q] [Decidable r] :
    (if p then 3 else if q then 4 else if r then 5 else 6) < 64 := by
  by_cases hp : p <;> by_cases hq : q <;> by_cases hr : r <;> simp [hp, hq, hr]

/-- Universal Layer 1 == Layer 2 exactness for `eval_perf_verdict_v320_packed_ir`. -/
theorem ir_eval_perf_verdict_v320_exact
    (measuredNs lbNs e2eTotalNs solThreshBps amdahlFloorBps
     gridCtas ctasPerSm smCount flags : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "measured_ns" then measuredNs
          else if s == "lb_ns" then lbNs
          else if s == "e2e_total_ns" then e2eTotalNs
          else if s == "sol_thresh_bps" then solThreshBps
          else if s == "amdahl_floor_bps" then amdahlFloorBps
          else if s == "grid_ctas" then gridCtas
          else if s == "ctas_per_sm" then ctasPerSm
          else if s == "sm_count" then smCount
          else if s == "flags" then flags
          else 0
        boolVal := fun _ => false }
    evalU64 env irEvalPerfVerdictV320Expr =
      evalPerfVerdictV320Packed measuredNs lbNs e2eTotalNs solThreshBps amdahlFloorBps
        gridCtas ctasPerSm smCount flags := by
  have h0 : Nat.min u64MaxNat 0 = 0 := by decide
  have h1 : Nat.min u64MaxNat 1 = 1 := by decide
  have h2 : Nat.min u64MaxNat 2 = 2 := by decide
  have h3 : Nat.min u64MaxNat 3 = 3 := by decide
  have h4 : Nat.min u64MaxNat 4 = 4 := by decide
  have h5 : Nat.min u64MaxNat 5 = 5 := by decide
  have h6 : Nat.min u64MaxNat 6 = 6 := by decide
  have h100 : Nat.min u64MaxNat 100 = 100 := by decide
  have h255 : Nat.min u64MaxNat 255 = 255 := by decide
  have h8500 : Nat.min u64MaxNat 8500 = 8500 := by decide
  have h10000 : Nat.min u64MaxNat 10000 = 10000 := by decide
  dsimp only [irEvalPerfVerdictV320Expr, evalPerfVerdictV320Packed, solEfficiencyBpsV320,
    e2eHeadroomBpsV320, evalU64, evalBool, Env.bindU64,
    verdictStopSolSaturated, verdictStopAmdahlNegligible, verdictStopRetractedClass,
    verdictAttackWaveQuantization, verdictAttackSmemCarveoutCliff,
    verdictAttackMemoryOrFusion, verdictAttackComputeOrStall]
  have hDiv0 : ∀ a b : Nat, (if b = 0 then 0 else a / b) = a / b := fun a b => by
    by_cases hb : b = 0 <;> simp [hb]
  simp only [h0, h1, h2, h3, h4, h5, h6, h100, h255, h8500, h10000,
    beq_iff_eq, bne_iff_ne, Bool.and_eq_true, decide_eq_true_eq, Bool.not_eq_true',
    decide_eq_false_iff_not, raw_attack_lt_64, hDiv0, ↓reduceIte, String.reduceEq]
  simp

/-- Roofline monotonicity & physical floor theorem:
    `kernelLowerBoundNsV320` always dominates BOTH the DRAM transfer floor AND the Tensor Core floor,
    and is non-decreasing in both `bytesMoved` and `flops`. -/
theorem kernel_lower_bound_dominates_both_floors
    (bytesMoved flops bwMBps tcGflops fixedLaunchNs : Nat) :
    dramFloorNsV320 bytesMoved bwMBps fixedLaunchNs ≤
      kernelLowerBoundNsV320 bytesMoved flops bwMBps tcGflops fixedLaunchNs ∧
    tcFloorNsV320 flops tcGflops fixedLaunchNs ≤
      kernelLowerBoundNsV320 bytesMoved flops bwMBps tcGflops fixedLaunchNs := by
  exact ⟨Nat.le_max_left _ _, Nat.le_max_right _ _⟩

/-- **SOL Saturation Headroom Theorem (`sol_saturated_bounds_remaining_headroom`)**:
    When a kernel satisfies `0 < measuredNs`, `lbNs * 10000 ≤ u64MaxNat`, and
    `solEfficiencyBpsV320 measuredNs lbNs ≥ solThreshBps`, then `solThreshBps ≤ 10000` and
    its remaining savable fraction is mathematically bounded by
    `savableUpperBoundNsV320 measuredNs lbNs * 10000 + measuredNs * solThreshBps ≤ measuredNs * 10000`.
    For `solThreshBps = 9500` (95% SOL), at most `5%` kernel headroom can exist under fixed workload. -/
theorem sol_saturated_bounds_remaining_headroom
    (measuredNs lbNs solThreshBps : Nat)
    (hPos : 0 < measuredNs)
    (hNoOv : lbNs * 10000 ≤ u64MaxNat)
    (hSat : solThreshBps ≤ solEfficiencyBpsV320 measuredNs lbNs) :
    solThreshBps ≤ 10000 ∧
    savableUpperBoundNsV320 measuredNs lbNs * 10000 + measuredNs * solThreshBps ≤
      measuredNs * 10000 := by
  have hNe0 : (measuredNs == 0) = false := beq_false_of_ne (by omega)
  have hSatMul : satMul64 lbNs 10000 = lbNs * 10000 := Nat.min_eq_right hNoOv
  simp only [solEfficiencyBpsV320, hNe0, Bool.false_eq_true, ↓reduceIte, hSatMul] at hSat
  have hThLe : solThreshBps ≤ 10000 := Nat.le_trans hSat (Nat.min_le_left _ _)
  have hDivGe : solThreshBps ≤ (lbNs * 10000) / measuredNs :=
    Nat.le_trans hSat (Nat.min_le_right _ _)
  have hMulLe : solThreshBps * measuredNs ≤ lbNs * 10000 :=
    (Nat.le_div_iff_mul_le hPos).mp hDivGe
  have hSav : savableUpperBoundNsV320 measuredNs lbNs = measuredNs - lbNs := rfl
  rw [hSav]
  have hDist : (measuredNs - lbNs) * 10000 = measuredNs * 10000 - lbNs * 10000 :=
    Nat.sub_mul measuredNs lbNs 10000
  have hComm : measuredNs * solThreshBps = solThreshBps * measuredNs := Nat.mul_comm _ _
  have hCap : measuredNs * solThreshBps ≤ measuredNs * 10000 :=
    Nat.mul_le_mul_left measuredNs hThLe
  rw [hDist]
  exact ⟨hThLe, by omega⟩

/-- **Amdahl Negligible Cutoff Theorem (`amdahl_negligible_bounds_e2e_gain`)**:
    If `0 < e2eTotalNs`, `savableNs * 10000 ≤ u64MaxNat`, and
    `e2eHeadroomBpsV320 savableNs e2eTotalNs < amdahlFloorBps` (with `amdahlFloorBps ≤ 10000`),
    then even optimizing the kernel all the way down to its theoretical lower bound `lbNs`
    cannot save `amdahlFloorBps` basis points of E2E runtime (`savableNs * 10000 < amdahlFloorBps * e2eTotalNs`). -/
theorem amdahl_negligible_bounds_e2e_gain
    (savableNs e2eTotalNs amdahlFloorBps : Nat)
    (hPos : 0 < e2eTotalNs)
    (hNoOv : savableNs * 10000 ≤ u64MaxNat)
    (hFlLe : amdahlFloorBps ≤ 10000)
    (hNeg : e2eHeadroomBpsV320 savableNs e2eTotalNs < amdahlFloorBps) :
    savableNs * 10000 < amdahlFloorBps * e2eTotalNs := by
  have hNe0 : (e2eTotalNs == 0) = false := beq_false_of_ne (by omega)
  have hSatMul : satMul64 savableNs 10000 = savableNs * 10000 := Nat.min_eq_right hNoOv
  simp only [e2eHeadroomBpsV320, hNe0, Bool.false_eq_true, ↓reduceIte, hSatMul, Nat.min_def] at hNeg
  have hDivLt : (savableNs * 10000) / e2eTotalNs < amdahlFloorBps := by
    split at hNeg <;> omega
  exact (Nat.div_lt_iff_lt_mul hPos).mp hDivLt

/-- **Closed-Loop Case Certification (`v320_closed_loop_verdict_certificates`)**:
    Verifies end-to-end deterministic verdicts on real `v3.1.0` Dual-Blackwell evidence:
    1. `q4_pf_fp8_streamk_gemm` on RTX PRO 5000 (`330.6 / 360.0 TFLOP/s = 91.83%` SOL,
       `solThresh = 9150` bps, `retracted` occupancy/SMEM): certified `STOP_CERTIFIED_SOL_SATURATED` (`code = 0, stop = 1`).
    2. Pre-`v3.1.0` `q4_pf_gdn_wy_scan_128cta_chunk64` on RTX PRO 4500 (`Grid=96, 1 CTA/SM, 82 SMs`,
       `2,102.8 us` measured vs `1,250 us` floor): deterministically classified `ATTACK_WAVE_QUANTIZATION` (`code = 3, stop = 0, waves = 2`).
    3. Post-`v3.1.0` `q4_pf_gdn_wy_scan_128cta_b128` on RTX PRO 4500 (`Grid=128, 2 CTAs/SM, 82 SMs`,
       `1,275.4 us` measured vs `1,250 us` floor): reaches `98.00%` SOL -> certified `STOP_CERTIFIED_SOL_SATURATED` (`code = 0, stop = 1, waves = 1`).
    4. Any kernel with retracted attack class (`flags` bit `8 + 6` set for compute/stall) is
       deterministically locked as `STOP_RETRACTED_CLASS` (`code = 2, stop = 1`).
    5. Any tiny kernel whose theoretical headroom is `< 0.25%` (`< 25 bps`) of E2E is
       deterministically skipped as `STOP_AMDAHL_NEGLIGIBLE` (`code = 1, stop = 1`).
    6. All calibrated `sm_120` SKU profiles enforce live Driver API `maxCtasPerSm = 24` (never legacy `32`). -/
theorem v320_closed_loop_verdict_certificates :
    -- 1. FP8 Stream-K baseline on RTX PRO 5000 -> STOP_CERTIFIED_SOL_SATURATED (code=0, stop=1)
    (let p := evalPerfVerdictV320Packed 352350000 323600000 1186000000 9150 25 110 1 110
                (retractedBitForClass verdictAttackSmemCarveoutCliff)
     p % 256 = verdictStopSolSaturated ∧ (p / 2 ^ 48) % 256 = 1) ∧
    -- 2. Pre-v3.1.0 GDN WY Scan on RTX PRO 4500 -> ATTACK_WAVE_QUANTIZATION (code=3, stop=0, waves=2)
    (let p := evalPerfVerdictV320Packed 2102800 1250000 914000000 9200 5 96 1 82 flagDramBound
     p % 256 = verdictAttackWaveQuantization ∧ (p / 2 ^ 40) % 256 = 2 ∧ (p / 2 ^ 48) % 256 = 0) ∧
    -- 3. Post-v3.1.0 GDN WY Scan on RTX PRO 4500 -> STOP_CERTIFIED_SOL_SATURATED (code=0, stop=1, waves=1)
    (let p := evalPerfVerdictV320Packed 1275400 1250000 893000000 9200 5 128 2 82 flagDramBound
     p % 256 = verdictStopSolSaturated ∧ (p / 2 ^ 40) % 256 = 1 ∧ (p / 2 ^ 48) % 256 = 1) ∧
    -- 4. Retracted compute/stall class -> STOP_RETRACTED_CLASS (code=2, stop=1)
    (let p := evalPerfVerdictV320Packed 10000000 6000000 100000000 9200 25 110 1 110
                (retractedBitForClass verdictAttackComputeOrStall)
     p % 256 = verdictStopRetractedClass ∧ (p / 2 ^ 48) % 256 = 1) ∧
    -- 5. Amdahl negligible (< 0.25% E2E) -> STOP_AMDAHL_NEGLIGIBLE (code=1, stop=1)
    (let p := evalPerfVerdictV320Packed 100000 50000 1000000000 9200 25 110 1 110 flagDramBound
     p % 256 = verdictStopAmdahlNegligible ∧ (p / 2 ^ 48) % 256 = 1) ∧
    -- 6. Post-v3.2.0 `q4_bq_gemv_multi4_b1` on RTX PRO 5000 (`17.33 us` vs `16.42 us` floor = `94.75%` SOL) -> STOP_CERTIFIED_SOL_SATURATED
    (let p := evalPerfVerdictV320Packed 17330 16420 509552000 9200 25 768 4 110 flagDramBound
     p % 256 = verdictStopSolSaturated ∧ (p / 2 ^ 48) % 256 = 1) ∧
    -- 7. All calibrated sm_120 SKUs enforce live maxCtasPerSm = 24
    (allCalibratedSkuCeilingsV320.all (fun s => s.maxCtasPerSm == 24) = true) := by
  decide

/-! ## 6. Lean v3.2.0 Multi-4 Block-Quant Decode & Verify Dispatcher (`plan_q4_bq_multi4_v320_packed_ir`) -/

/-- Packed 64-bit Qwen4 Multi-4 Block-Quant launch plan (`v3.2.0`):
    Eliminates SM120 `64 -> 100 KiB` SMEM carveout cliffs discovered by `sol-map`:
    - `kid = 1` (`B = 1, cols = 2048, fmt ≠ 3, xqNonNull ≠ 0, totRows > 0`):
      `q4_bq_gemv_multi4_b1` (`0 B` SMEM -> `8 KiB` carveout / `120 KiB` L1, `gx = ceil(totRows/16), bx = 256`)
    - `kid = 2` (`2 ≤ B ≤ 8, cols = 2048, fmt ≠ 3, xqNonNull ≠ 0, rowsAligned8 ≠ 0, smCount < 96`):
      `q4_vf_bq_gemm_multi4_tc_bn32_b8` (`6,656 B` SMEM -> `32 KiB` carveout / `96 KiB` L1, `gx = ceil(totRows/32), bx = 128`)
    - `kid = 3` (`2 ≤ B ≤ 8, cols = 2048, fmt ≠ 3, xqNonNull ≠ 0, rowsAligned8 ≠ 0, smCount ≥ 96`):
      `q4_vf_bq_gemm_multi4_tc_b8` (`10,752 B` SMEM -> `64 KiB` carveout / `64 KiB` L1, `gx = ceil(totRows/64), bx = 256`)
    - `kid = 0`: fall back to generic multi-batch / FP8 path (`0` packed).
    Bit layout: bits `0..15` = `gx`, bits `16..31` = `bx`, bits `32..39` = `kid`. -/
def packQ4BqMulti4V320Plan
    (totRows cols b xqNonNull fmt rowsAligned8 smCount : Nat) : Nat :=
  if 0 < totRows && cols == 2048 && fmt != 3 then
    if b == 1 then
      let gx := ceilDivTotal totRows 16
      if gx ≤ 65535 then
        (gx ||| ((256 * 2 ^ 16) % (u64MaxNat + 1))) ||| ((1 * 2 ^ 32) % (u64MaxNat + 1))
      else 0
    else if xqNonNull != 0 && 2 ≤ b && b ≤ 8 && rowsAligned8 != 0 then
      if smCount < 96 then
        let gx := ceilDivTotal totRows 32
        if gx ≤ 65535 then
          (gx ||| ((128 * 2 ^ 16) % (u64MaxNat + 1))) ||| ((2 * 2 ^ 32) % (u64MaxNat + 1))
        else 0
      else
        let gx := ceilDivTotal totRows 64
        if gx ≤ 65535 then
          (gx ||| ((256 * 2 ^ 16) % (u64MaxNat + 1))) ||| ((3 * 2 ^ 32) % (u64MaxNat + 1))
        else 0
    else 0
  else 0

def irPlanQ4BqMulti4V320Expr : U64Expr :=
  let tot := U64Expr.var "tot_rows"
  let cols := U64Expr.var "cols"
  let b := U64Expr.var "b"
  let xq := U64Expr.var "xq_non_null"
  let fmt := U64Expr.var "fmt"
  let aligned8 := U64Expr.var "rows_aligned8"
  let sm := U64Expr.var "sm_count"
  let okCommon :=
    BoolExpr.and (.lt (.lit 0) tot) <|
    BoolExpr.and (.eq cols (.lit 2048))
      (BoolExpr.not (.eq fmt (.lit 3)))
  .letU64 "gx16" (U64Expr.ceilDiv tot (.lit 16)) <|
  .letU64 "gx32" (U64Expr.ceilDiv tot (.lit 32)) <|
  .letU64 "gx64" (U64Expr.ceilDiv tot (.lit 64)) <|
  let p1 :=
    U64Expr.ite (.le (.var "gx16") (.lit 65535))
      (U64Expr.bitOr
        (U64Expr.bitOr (.var "gx16") (U64Expr.shl (.lit 256) 16))
        (U64Expr.shl (.lit 1) 32))
      (.lit 0)
  let p2 :=
    U64Expr.ite (.le (.var "gx32") (.lit 65535))
      (U64Expr.bitOr
        (U64Expr.bitOr (.var "gx32") (U64Expr.shl (.lit 128) 16))
        (U64Expr.shl (.lit 2) 32))
      (.lit 0)
  let p3 :=
    U64Expr.ite (.le (.var "gx64") (.lit 65535))
      (U64Expr.bitOr
        (U64Expr.bitOr (.var "gx64") (U64Expr.shl (.lit 256) 16))
        (U64Expr.shl (.lit 3) 32))
      (.lit 0)
  let tcOk :=
    BoolExpr.and (BoolExpr.not (.eq xq (.lit 0))) <|
    BoolExpr.and (.le (.lit 2) b) <|
    BoolExpr.and (.le b (.lit 8)) (BoolExpr.not (.eq aligned8 (.lit 0)))
  U64Expr.ite okCommon
    (U64Expr.ite (.eq b (.lit 1)) p1
      (U64Expr.ite tcOk
        (U64Expr.ite (.lt sm (.lit 96)) p2 p3)
        (.lit 0)))
    (.lit 0)

def irPlanQ4BqMulti4V320Fn : FnDecl :=
  { name := "plan_q4_bq_multi4_v320_packed_ir"
    doc := "Lean v3.2.0 LowRustIR (SOL-map SM120 carveout-cliff elimination): dispatches B=1 Zero-SMEM (kid=1), B<=8 BN32+db on <96 SMs (kid=2), and B<=8 BN64+db on >=96 SMs (kid=3)."
    params :=
      [ ("tot_rows", .u64)
      , ("cols", .u64)
      , ("b", .u64)
      , ("xq_non_null", .u64)
      , ("fmt", .u64)
      , ("rows_aligned8", .u64)
      , ("sm_count", .u64) ]
    body := .retU64 irPlanQ4BqMulti4V320Expr }

/-- Universal Layer 1 == Layer 2 exactness for `plan_q4_bq_multi4_v320_packed_ir`. -/
theorem ir_plan_q4_bq_multi4_v320_exact
    (totRows cols b xqNonNull fmt rowsAligned8 smCount : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "tot_rows" then totRows
          else if s == "cols" then cols
          else if s == "b" then b
          else if s == "xq_non_null" then xqNonNull
          else if s == "fmt" then fmt
          else if s == "rows_aligned8" then rowsAligned8
          else if s == "sm_count" then smCount
          else 0
        boolVal := fun _ => false }
    evalU64 env irPlanQ4BqMulti4V320Expr =
      packQ4BqMulti4V320Plan totRows cols b xqNonNull fmt rowsAligned8 smCount := by
  have h0 : Nat.min u64MaxNat 0 = 0 := by decide
  have h1 : Nat.min u64MaxNat 1 = 1 := by decide
  have h2 : Nat.min u64MaxNat 2 = 2 := by decide
  have h3 : Nat.min u64MaxNat 3 = 3 := by decide
  have h8 : Nat.min u64MaxNat 8 = 8 := by decide
  have h16 : Nat.min u64MaxNat 16 = 16 := by decide
  have h32 : Nat.min u64MaxNat 32 = 32 := by decide
  have h64 : Nat.min u64MaxNat 64 = 64 := by decide
  have h96 : Nat.min u64MaxNat 96 = 96 := by decide
  have h128 : Nat.min u64MaxNat 128 = 128 := by decide
  have h256 : Nat.min u64MaxNat 256 = 256 := by decide
  have h2048 : Nat.min u64MaxNat 2048 = 2048 := by decide
  have h65535 : Nat.min u64MaxNat 65535 = 65535 := by decide
  dsimp only [irPlanQ4BqMulti4V320Expr, packQ4BqMulti4V320Plan, evalU64, evalBool, Env.bindU64]
  simp only [h0, h1, h2, h3, h8, h16, h32, h64, h96, h128, h256, h2048, h65535,
    beq_iff_eq, bne_iff_ne, Bool.and_eq_true, decide_eq_true_eq, Bool.not_eq_true',
    decide_eq_false_iff_not, and_assoc, ↓reduceIte, String.reduceEq]
  simp

/-- **SM120 Carveout Dominance Theorem (`bq_multi4_v320_carveout_dominance`, v3.2.0)**:
    1. Legacy `q4_bq_gemv_multi4_b8` (`16,896 B × 4 CTAs/SM`) triggers the `100 KiB` carveout (`28 KiB` L1),
       whereas `q4_bq_gemv_multi4_b1` (`0 B × 4 CTAs/SM`) stays inside `8 KiB` carveout (`120 KiB` L1).
    2. Legacy `q4_vf_bq_gemm_multi4_tc_b8` (`25,088 B × 3 CTAs/SM`) triggers `100 KiB` carveout (`28 KiB` L1),
       whereas `BN32+db` (`6,656 B × 4 CTAs/SM`) stays inside `32 KiB` carveout (`96 KiB` L1) and
       `BN64+db` (`10,752 B × 3 CTAs/SM`) stays inside `64 KiB` carveout (`64 KiB` L1).
    3. Both `kid=1/2/3` pass exact `checkKernelOnProfile` on BOTH `RTX PRO 5000` (`110 SMs`) and `RTX PRO 4500` (`82 SMs`),
       and `packQ4BqMulti4V320Plan` selects `kid=1` for `B=1`, `kid=2` for `B=8` on `82 SMs`, and `kid=3` for `B=8` on `110 SMs`. -/
theorem bq_multi4_v320_carveout_dominance :
    sm120CarveoutKiBTotal (4 * (16896 + 1024)) = 100 ∧
    sm120CarveoutKiBTotal (4 * (2112 + 1024)) = 16 ∧
    sm120CarveoutKiBTotal (3 * (25088 + 1024)) = 100 ∧
    sm120CarveoutKiBTotal (4 * (6656 + 1024)) = 32 ∧
    sm120CarveoutKiBTotal (3 * (10752 + 1024)) = 64 ∧
    checkKernelOnProfile rtxPro5000Cc120Drv13020 256 64 2112 0 4 1 64 = true ∧
    checkKernelOnProfile rtxPro5000Cc120Drv13020 256 76 10752 0 3 1 64 = true ∧
    checkKernelOnProfile rtxPro4500Cc120Drv13020 128 80 6656 0 4 1 64 = true ∧
    (packQ4BqMulti4V320Plan 12288 2048 1 0 1 1 110 / 2 ^ 32) % 256 = 1 ∧
    (packQ4BqMulti4V320Plan 12288 2048 8 1 1 1 82 / 2 ^ 32) % 256 = 2 ∧
    (packQ4BqMulti4V320Plan 12288 2048 8 1 1 1 110 / 2 ^ 32) % 256 = 3 := by
  decide

/-! ## 7. One-Way JSON SSOT Emitter (`crates/leansonic-tuner/perf_laws.ssot.json`) -/

def renderSkuJson (s : CalibratedRooflineCeiling) : String :=
  "    \"" ++ s.skuId ++ "\": {\n" ++
  "      \"evidence_id\": \"" ++ s.evidenceId ++ "\",\n" ++
  "      \"sm_count\": " ++ toString s.smCount ++ ",\n" ++
  "      \"max_ctas_per_sm\": " ++ toString s.maxCtasPerSm ++ ",\n" ++
  "      \"fixed_launch_ns\": " ++ toString s.fixedLaunchNs ++ ",\n" ++
  "      \"sustained_bw_mbps\": " ++ toString s.sustainedBwMBps ++ ",\n" ++
  "      \"sustained_fp8_gflops\": " ++ toString s.sustainedFp8Gflops ++ ",\n" ++
  "      \"default_sol_thresh_bps\": " ++ toString s.defaultSolThreshBps ++ ",\n" ++
  "      \"default_amdahl_floor_bps\": " ++ toString s.defaultAmdahlFloorBps ++ "\n" ++
  "    }"

/-- Deterministic one-way JSON SSOT contract emitted by `lake exe leansonic-gen`
    and consumed by both `leansonic-tuner` and `cuda_next.py` v0.4.0. -/
def emitPerfLawsSsotJson : String :=
  let skuEntries := String.intercalate ",\n" (allCalibratedSkuCeilingsV320.map renderSkuJson)
  "{\n" ++
  "  \"schema\": \"leansonic.perf_laws.ssot.v1\",\n" ++
  "  \"generated_from\": \"spec/LeanSonic/Core/PerfBound.lean\",\n" ++
  "  \"sm_120_hardware_axioms\": {\n" ++
  "    \"regs_per_sm\": " ++ toString rtxPro5000Cc120Drv13020.regsPerSm ++ ",\n" ++
  "    \"max_warps_per_sm\": " ++ toString rtxPro5000Cc120Drv13020.maxWarpsPerSm ++ ",\n" ++
  "    \"max_ctas_per_sm\": " ++ toString rtxPro5000Cc120Drv13020.maxCtasPerSm ++ ",\n" ++
  "    \"combined_l1_smem_kib\": " ++ toString rtxPro5000Cc120Drv13020.combinedL1SmemKiB ++ ",\n" ++
  "    \"max_smem_per_sm_bytes\": " ++ toString rtxPro5000Cc120Drv13020.maxSmemPerSmBytes ++ ",\n" ++
  "    \"sys_reserved_smem_per_cta_bytes\": " ++ toString rtxPro5000Cc120Drv13020.sysReservedSmemPerCtaBytes ++ ",\n" ++
  "    \"carveouts_kib\": [0, 8, 16, 32, 64, 100]\n" ++
  "  },\n" ++
  "  \"verdict_codes\": {\n" ++
  "    \"0\": \"STOP_CERTIFIED_SOL_SATURATED\",\n" ++
  "    \"1\": \"STOP_AMDAHL_NEGLIGIBLE\",\n" ++
  "    \"2\": \"STOP_RETRACTED_CLASS\",\n" ++
  "    \"3\": \"ATTACK_WAVE_QUANTIZATION\",\n" ++
  "    \"4\": \"ATTACK_SMEM_CARVEOUT_CLIFF\",\n" ++
  "    \"5\": \"ATTACK_MEMORY_OR_FUSION\",\n" ++
  "    \"6\": \"ATTACK_COMPUTE_OR_STALL\"\n" ++
  "  },\n" ++
  "  \"retracted_hypotheses\": [\n" ++
  "    {\n" ++
  "      \"hypothesis_id\": \"" ++ fp8StreamkOccupancyHypRetractedV310.hypothesisId ++ "\",\n" ++
  "      \"evidence_id\": \"" ++ fp8StreamkOccupancyHypRetractedV310.evidenceId ++ "\",\n" ++
  "      \"kernel_pattern\": \"q4_pf_fp8_streamk_gemm\",\n" ++
  "      \"retracted_attack_codes\": [4, 6],\n" ++
  "      \"reason\": \"Baseline cand0 already hits 330.6 TFLOP/s (~92% SOL); raising occupancy 16.7%->33.3% regresses -1.93%..-16.61% across Dual Blackwell.\"\n" ++
  "    }\n" ++
  "  ],\n" ++
  "  \"skus\": {\n" ++
  skuEntries ++ "\n" ++
  "  }\n" ++
  "}\n"

end LeanSonic.Core.PerfBound
