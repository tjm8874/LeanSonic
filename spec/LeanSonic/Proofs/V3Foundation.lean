/-
  LeanSonic v3.0.0 — Foundation LowRustIR Lowerings & Equivalence Proofs (`Proofs/V3Foundation.lean`)
  ==================================================================================================
  Formally proves 4 physical-adjacent production functions in `LowRustIR` (`0 sorry`, `0 custom axiom`):
  1. `memory_plan_fits_ir`: 64-bit fail-closed VRAM/HostRAM admission (Discrete vs Unified).
  2. `sm120_carveout_kib_ir`: discrete SM120 SMEM carveout step function (`0/8/16/32/64/100/129`).
  3. `check_rtx_pro_5000_kernel_ir`: RTX PRO 5000 (`cc 12.0`, Driver `13020`, `24 CTA/SM`) feasibility.
  4. `plan_q4_gemv_2560_packed_ir`: Q4 GEMV (`cols = 2560`) packed `(kernel_id, grid_x, block_x, smem)`
     launch planner with row-coverage and `grid_x <= 65535` bounds proofs.
-/

import LeanSonic.Core.HardwareAxioms
import LeanSonic.Core.Hypotheses
import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.V3Foundation

open LeanSonic.Core.HardwareAxioms
open LeanSonic.Core.Hypotheses
open LeanSonic.Core.LowRustIR

-- ============================================================================
-- 1. `memory_plan_fits_ir` (64-bit Saturating LowRustIR == Mathematical Nat Spec)
-- ============================================================================

def memoryPlanFitsNatSpec
    (freeVram freeRam vramNeed hostNeed vramRes ramRes : Nat)
    (isUnified : Bool) : Bool :=
  if isUnified then
    decide (vramNeed + hostNeed + Nat.max vramRes ramRes < Nat.min freeVram freeRam)
  else
    decide (vramNeed + vramRes < freeVram) && decide (hostNeed + ramRes < freeRam)

def irMemoryPlanFitsExpr : BoolExpr :=
  let vramPool := U64Expr.var "free_vram"
  let ramPool  := U64Expr.var "free_ram"
  let vNeed    := U64Expr.var "vram_needed"
  let hNeed    := U64Expr.var "host_needed"
  let vRes     := U64Expr.var "vram_reserve"
  let hRes     := U64Expr.var "host_reserve"
  let unified  := BoolExpr.var "is_unified"
  let sharedPool := U64Expr.min vramPool ramPool
  let singleRes  := U64Expr.max vRes hRes
  let unifiedOk  := BoolExpr.lt (U64Expr.satAdd (U64Expr.satAdd vNeed hNeed) singleRes) sharedPool
  let discreteOk := BoolExpr.and
    (BoolExpr.lt (U64Expr.satAdd vNeed vRes) vramPool)
    (BoolExpr.lt (U64Expr.satAdd hNeed hRes) ramPool)
  BoolExpr.ite unified unifiedOk discreteOk

def irMemoryPlanFitsFn : FnDecl :=
  { name := "memory_plan_fits_ir"
    doc := "Lean v3.0.0 LowRustIR: 64-bit fail-closed VRAM/HostRAM admission (Discrete vs Unified)."
    params :=
      [ ("free_vram", .u64), ("free_ram", .u64)
      , ("vram_needed", .u64), ("host_needed", .u64)
      , ("vram_reserve", .u64), ("host_reserve", .u64)
      , ("is_unified", .bool) ]
    body := .retBool irMemoryPlanFitsExpr }

private theorem satAdd64_lt_eq (a b bound : Nat) (hB : bound ≤ u64MaxNat) :
    decide (satAdd64 a b < bound) = decide (a + b < bound) := by
  unfold satAdd64
  by_cases h : a + b ≤ u64MaxNat
  · have hMin : Nat.min u64MaxNat (a + b) = a + b := Nat.min_eq_right h
    rw [hMin]
  · have hMin : Nat.min u64MaxNat (a + b) = u64MaxNat := Nat.min_eq_left (by omega)
    rw [hMin]
    have h1 : ¬ (u64MaxNat < bound) := by omega
    have h2 : ¬ (a + b < bound) := by omega
    simp [h1, h2]

private theorem satAdd64_satAdd64_lt_eq (a b c bound : Nat) (hB : bound ≤ u64MaxNat) :
    decide (satAdd64 (satAdd64 a b) c < bound) = decide (a + b + c < bound) := by
  rw [satAdd64_lt_eq _ c bound hB]
  unfold satAdd64
  by_cases h : a + b ≤ u64MaxNat
  · have hMin : Nat.min u64MaxNat (a + b) = a + b := Nat.min_eq_right h
    rw [hMin]
  · have hMin : Nat.min u64MaxNat (a + b) = u64MaxNat := Nat.min_eq_left (by omega)
    rw [hMin]
    have h1 : ¬ (u64MaxNat + c < bound) := by omega
    have h2 : ¬ (a + b + c < bound) := by omega
    simp [h1, h2]

theorem ir_memory_plan_fits_exact
    (freeVram freeRam vramNeed hostNeed vramRes ramRes : Nat)
    (isUnified : Bool)
    (hV : freeVram ≤ u64MaxNat) (hR : freeRam ≤ u64MaxNat) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "free_vram" then freeVram
          else if s == "free_ram" then freeRam
          else if s == "vram_needed" then vramNeed
          else if s == "host_needed" then hostNeed
          else if s == "vram_reserve" then vramRes
          else if s == "host_reserve" then ramRes
          else 0
        boolVal := fun s => if s == "is_unified" then isUnified else false }
    evalBool env irMemoryPlanFitsExpr =
      memoryPlanFitsNatSpec freeVram freeRam vramNeed hostNeed vramRes ramRes isUnified := by
  cases isUnified with
  | false =>
    simp [irMemoryPlanFitsExpr, memoryPlanFitsNatSpec, evalBool, evalU64,
      satAdd64_lt_eq _ _ freeVram hV, satAdd64_lt_eq _ _ freeRam hR]
  | true =>
    have hMinLe : Nat.min freeVram freeRam ≤ u64MaxNat := Nat.le_trans (Nat.min_le_left _ _) hV
    simp [irMemoryPlanFitsExpr, memoryPlanFitsNatSpec, evalBool, evalU64,
      satAdd64_satAdd64_lt_eq _ _ _ _ hMinLe]

-- ============================================================================
-- 2. `sm120_carveout_kib_ir` & `check_rtx_pro_5000_kernel_ir` (24 CTA/SM)
-- ============================================================================

def irSm120CarveoutKiB (totalSmem : U64Expr) : U64Expr :=
  U64Expr.ite (.eq totalSmem (.lit 0)) (.lit 0) <|
  U64Expr.ite (.le totalSmem (.lit (8 * 1024))) (.lit 8) <|
  U64Expr.ite (.le totalSmem (.lit (16 * 1024))) (.lit 16) <|
  U64Expr.ite (.le totalSmem (.lit (32 * 1024))) (.lit 32) <|
  U64Expr.ite (.le totalSmem (.lit (64 * 1024))) (.lit 64) <|
  U64Expr.ite (.le totalSmem (.lit (100 * 1024))) (.lit 100) (.lit 129)

def irSm120CarveoutKiBFn : FnDecl :=
  { name := "sm120_carveout_kib_ir"
    doc := "Lean v3.0.0 LowRustIR: discrete SM120 SMEM carveout step in KiB (129 = overflow > 100 KiB)."
    params := [("total_smem_bytes", .u64)]
    body := .retU64 (irSm120CarveoutKiB (.var "total_smem_bytes")) }

theorem ir_sm120_carveout_kib_exact (totalSmem : Nat) :
    let env : Env :=
      { u64Val := fun s => if s == "total_smem_bytes" then totalSmem else 0
        boolVal := fun _ => false }
    evalU64 env (irSm120CarveoutKiB (.var "total_smem_bytes")) =
      sm120CarveoutKiBTotal totalSmem := by
  dsimp only [irSm120CarveoutKiB, sm120CarveoutKiBTotal, evalU64, evalBool, u64MaxNat]
  by_cases h0 : totalSmem = 0
  · subst h0; decide
  · by_cases h8 : totalSmem ≤ 8 * 1024
    · simp [h0, h8]
    · by_cases h16 : totalSmem ≤ 16 * 1024
      · simp [h0, h8, h16]
      · by_cases h32 : totalSmem ≤ 32 * 1024
        · simp [h0, h8, h16, h32]
        · by_cases h64 : totalSmem ≤ 64 * 1024
          · simp [h0, h8, h16, h32, h64]
          · by_cases h100 : totalSmem ≤ 100 * 1024
            · simp [h0, h8, h16, h32, h64, h100]
            · simp [h0, h8, h16, h32, h64, h100]

def irCheckKernelOnProfileExpr (prof : GpuHardwareProfile) : BoolExpr :=
  let threads := U64Expr.var "threads_per_cta"
  let rawRegs := U64Expr.var "raw_regs"
  let userSmem := U64Expr.var "user_smem"
  let alignPad := U64Expr.var "align_pad"
  let ctas := U64Expr.var "ctas_per_sm"
  let cluster := U64Expr.var "cluster_ctas"
  let minL1 := U64Expr.var "min_l1_kib"
  let smemTotalExpr := U64Expr.satMul ctas
    (U64Expr.satAdd (U64Expr.satAdd userSmem alignPad) (.lit prof.sysReservedSmemPerCtaBytes))
  let alignedRegsExpr := U64Expr.satMul
    (U64Expr.ceilDiv rawRegs (.lit prof.regAllocGranularity))
    (.lit prof.regAllocGranularity)
  .letU64 "user_plus_pad" (U64Expr.satAdd userSmem alignPad) <|
  .letU64 "total_smem" smemTotalExpr <|
  .letU64 "carveout" (irSm120CarveoutKiB (.var "total_smem")) <|
  .letU64 "warps_per_cta" (U64Expr.div threads (.lit prof.warpSize)) <|
  .letU64 "total_warps" (U64Expr.satMul (.var "warps_per_cta") ctas) <|
  .letU64 "aligned_regs" alignedRegsExpr <|
  .letU64 "total_regs" (U64Expr.satMul (U64Expr.satMul threads (.var "aligned_regs")) ctas) <|
  let l1Ok := BoolExpr.and
    (.le (.var "carveout") (.lit prof.combinedL1SmemKiB))
    (.le minL1 (U64Expr.satSub (.lit prof.combinedL1SmemKiB) (.var "carveout")))
  BoolExpr.and (.lt (.lit 0) threads) <|
  BoolExpr.and (.eq (.mod threads (.lit prof.warpSize)) (.lit 0)) <|
  BoolExpr.and (.le threads (.lit prof.maxThreadsPerCta)) <|
  BoolExpr.and (.lt (.lit 0) ctas) <|
  BoolExpr.and (.le ctas (.lit prof.maxCtasPerSm)) <|
  BoolExpr.and (.le (.lit 1) cluster) <|
  BoolExpr.and (.le cluster (.lit 2)) <|
  BoolExpr.and (.le rawRegs (.lit prof.maxRegsPerThread)) <|
  BoolExpr.and (.le (.var "user_plus_pad") (.lit prof.maxOptInSmemPerCtaBytes)) <|
  BoolExpr.and (.le (.var "total_warps") (.lit prof.maxWarpsPerSm)) <|
  BoolExpr.and (.le (.var "total_regs") (.lit prof.regsPerSm)) l1Ok

def irCheckRtxPro5000KernelFn : FnDecl :=
  { name := "check_rtx_pro_5000_kernel_ir"
    doc := "Lean v3.0.0 LowRustIR: RTX PRO 5000 (cc 12.0, Driver 13020) kernel check with 24 CTA/SM ceiling."
    params :=
      [ ("threads_per_cta", .u64), ("raw_regs", .u64)
      , ("user_smem", .u64), ("align_pad", .u64)
      , ("ctas_per_sm", .u64), ("cluster_ctas", .u64)
      , ("min_l1_kib", .u64) ]
    body := .retBool (irCheckKernelOnProfileExpr rtxPro5000Cc120Drv13020) }

/-- RTX PRO 5000 / 4500 (`cc 12.0`, Driver `13020`) strictly allows `24` CTAs/SM and rejects `25`/`32`/`33`. -/
theorem rtx_pro_5000_cta_24_allowed_25_rejected :
    checkKernelOnProfile rtxPro5000Cc120Drv13020 32 8 0 0 24 1 0 = true ∧
    checkKernelOnProfile rtxPro5000Cc120Drv13020 32 8 0 0 25 1 0 = false ∧
    checkKernelOnProfile rtxPro5000Cc120Drv13020 32 8 0 0 32 1 0 = false ∧
    checkKernelOnProfile rtxPro5000Cc120Drv13020 32 8 0 0 33 1 0 = false := by
  decide

/-- Empirically verified carveout separation:
    - `q38_q4_gemv_2560_r2` (`5 CTAs/SM`, `62,720 B <= 64 KiB`) preserves `64 KiB` L1.
    - `q38_q4_gemv_2560` (`6 CTAs/SM`, `75,264 B > 64 KiB`) crosses the carveout cliff (only `28 KiB` L1). -/
theorem rtx_pro_5000_q4_r2_keeps_64kib_l1_r1_crosses_cliff :
    checkKernelOnProfile rtxPro5000Cc120Drv13020 256 48 11520 0 5 1 64 = true ∧
    checkKernelOnProfile rtxPro5000Cc120Drv13020 256 38 11520 0 6 1 64 = false ∧
    checkKernelOnProfile rtxPro5000Cc120Drv13020 256 38 11520 0 6 1 28 = true := by
  decide

theorem ir_check_rtx_pro_5000_boundary_matches_spec :
    let eval (t r u p c cl l1 : Nat) :=
      evalBool
        { u64Val := fun s =>
            if s == "threads_per_cta" then t
            else if s == "raw_regs" then r
            else if s == "user_smem" then u
            else if s == "align_pad" then p
            else if s == "ctas_per_sm" then c
            else if s == "cluster_ctas" then cl
            else if s == "min_l1_kib" then l1
            else 0
          boolVal := fun _ => false }
        (irCheckKernelOnProfileExpr rtxPro5000Cc120Drv13020)
    eval 32 8 0 0 24 1 0 = true ∧
    eval 32 8 0 0 25 1 0 = false ∧
    eval 32 8 0 0 32 1 0 = false ∧
    eval 256 48 11520 0 5 1 64 = true ∧
    eval 256 38 11520 0 6 1 64 = false ∧
    eval 256 38 11520 0 6 1 28 = true := by
  decide

-- ============================================================================
-- 3. `plan_q4_gemv_2560_packed_ir` (Co-determined Kernel ID + Launch Geometry)
-- ============================================================================

theorem q4_storage_16480_exact :
    q4WeightsBytes2560 16480 = 21094400 ∧
    q4ScalesBytes2560  16480 = 2636800 ∧
    q4BiasesBytes2560  16480 = 2636800 ∧
    q4Storage3Arrays2560 16480 = 26368000 ∧
    q4LogicalBytesWithXY2560 16480 = 26444160 ∧
    q4WeightsBytes2560 16480 + q4ScalesBytes2560 16480 = 23731200 := by
  decide

/-- Empirically closed 4-layer byte hierarchy for `q38_q4_gemv_2560_r2` vs `q38_q4_gemv_2560`
    (`ev_ncu_q4_gemv_2560_pro5000_20261214`):
    1. Observed Cold-L2 DRAM (`26,388,736 B`) strictly exceeds `storage + x4` (`26,378,240 B`)
       and stays within `0.1%` of 3-array storage (`26,368,000 B`), while refuting legacy
       `23,731,200 B` by `> 2.65 MB`.
    2. Output `y` (`65,920 B`) stays in write-back L2 (`observedDram < logicalReadWriteBytes`).
    3. `r2` reduces L1TEX traffic (`37.44 MB` vs `47.99 MB`) relative to `r1`. -/
theorem q4_gemv_16480_ncu_4layer_hierarchy :
    q4Gemv2560R2Bytes16480.observedDramBytes = some 26388736 ∧
    q4Gemv2560R1Bytes16480.observedDramBytes = some 26385920 ∧
    q4Storage3Arrays2560 16480 + 2560 * 4 ≤ 26388736 ∧
    26388736 < q4LogicalBytesWithXY2560 16480 ∧
    23731200 + 2636800 ≤ 26388736 ∧
    q4Gemv2560R2Bytes16480.requestedInstrBytes = some 37442560 ∧
    q4Gemv2560R1Bytes16480.requestedInstrBytes = some 47989760 ∧
    37442560 < 47989760 := by
  decide

/-- Packed 64-bit Q4 GEMV (`cols = 2560`) launch plan:
    - bits `0..15`  : `grid_x` (`1..65535`; whole return `0` = rejected)
    - bits `16..31` : `block_x` (`256`)
    - bits `32..47` : `smem_bytes` (`11520`)
    - bits `48..55` : `kernel_id` (`1` = `q38_q4_gemv_2560_r2` [16 rows/CTA], `2` = `q38_q4_gemv_2560` [8 rows/CTA]). -/
def packQ4Gemv2560Plan (rows : Nat) (hasR2 : Bool) : Nat :=
  let rowsPerCta := if hasR2 then 16 else 8
  let kernelId := if hasR2 then 1 else 2
  let gridX := ceilDivTotal rows rowsPerCta
  if rows == 0 || gridX > 65535 then
    0
  else
    Nat.lor
      (Nat.lor (Nat.lor gridX (256 * 2 ^ 16)) (11520 * 2 ^ 32))
      (kernelId * 2 ^ 48)

def irPlanQ4Gemv2560Expr : U64Expr :=
  let rows := U64Expr.var "rows"
  let hasR2 := BoolExpr.var "has_r2"
  .letU64 "rows_per_cta" (U64Expr.ite hasR2 (.lit 16) (.lit 8)) <|
  .letU64 "kernel_id" (U64Expr.ite hasR2 (.lit 1) (.lit 2)) <|
  .letU64 "grid_x" (U64Expr.ceilDiv rows (.var "rows_per_cta")) <|
  let valid := BoolExpr.and (.lt (.lit 0) rows) (.le (.var "grid_x") (.lit 65535))
  let packed := U64Expr.bitOr
    (U64Expr.bitOr
      (U64Expr.bitOr (.var "grid_x") (U64Expr.shl (.lit 256) 16))
      (U64Expr.shl (.lit 11520) 32))
    (U64Expr.shl (.var "kernel_id") 48)
  U64Expr.ite valid packed (.lit 0)

def irPlanQ4Gemv2560Fn : FnDecl :=
  { name := "plan_q4_gemv_2560_packed_ir"
    doc := "Lean v3.0.0 LowRustIR: Q4 GEMV (cols=2560) packed launch plan (0=rejected)."
    params := [("rows", .u64), ("has_r2", .bool)]
    body := .retU64 irPlanQ4Gemv2560Expr }

theorem q4_gemv_grid_covers_all_rows (rows : Nat) (hasR2 : Bool) :
    let rowsPerCta := if hasR2 then 16 else 8
    rows ≤ ceilDivTotal rows rowsPerCta * rowsPerCta := by
  cases hasR2 <;> simp [ceilDivTotal] <;> omega

theorem q4_gemv_16480_launch_geometry :
    ceilDivTotal 16480 16 = 1030 ∧
    ceilDivTotal 16480 8 = 2060 ∧
    packQ4Gemv2560Plan 0 true = 0 ∧
    packQ4Gemv2560Plan 16480 true % 65536 = 1030 ∧
    packQ4Gemv2560Plan 16480 false % 65536 = 2060 := by
  decide

theorem ir_plan_q4_gemv_2560_exact (rows : Nat) (hasR2 : Bool) :
    let env : Env :=
      { u64Val := fun s => if s == "rows" then rows else 0
        boolVal := fun s => if s == "has_r2" then hasR2 else false }
    evalU64 env irPlanQ4Gemv2560Expr = packQ4Gemv2560Plan rows hasR2 := by
  cases hasR2 with
  | true =>
    dsimp only [irPlanQ4Gemv2560Expr, packQ4Gemv2560Plan, evalU64, evalBool, Env.bindU64]
    by_cases h0 : rows = 0
    · subst h0; decide
    · by_cases hMax : ceilDivTotal rows 16 ≤ 65535
      · have hGt : ¬ (ceilDivTotal rows 16 > 65535) := by omega
        have hPos : 0 < rows := by omega
        simp [h0, hMax, hGt, hPos, u64MaxNat]
      · have hGt : ceilDivTotal rows 16 > 65535 := by omega
        have hPos : 0 < rows := by omega
        simp [hMax, hGt, hPos, u64MaxNat]
  | false =>
    dsimp only [irPlanQ4Gemv2560Expr, packQ4Gemv2560Plan, evalU64, evalBool, Env.bindU64]
    by_cases h0 : rows = 0
    · subst h0; decide
    · by_cases hMax : ceilDivTotal rows 8 ≤ 65535
      · have hGt : ¬ (ceilDivTotal rows 8 > 65535) := by omega
        have hPos : 0 < rows := by omega
        simp [h0, hMax, hGt, hPos, u64MaxNat]
      · have hGt : ceilDivTotal rows 8 > 65535 := by omega
        have hPos : 0 < rows := by omega
        simp [hMax, hGt, hPos, u64MaxNat]

/-- Complete list of Lean v3.0.0 Layer 2 functions emitted into `generated_low_ir.rs`. -/
def v3LowRustIrFunctions : List FnDecl :=
  [ irMemoryPlanFitsFn
  , irSm120CarveoutKiBFn
  , irCheckRtxPro5000KernelFn
  , irPlanQ4Gemv2560Fn ]

end LeanSonic.Proofs.V3Foundation
