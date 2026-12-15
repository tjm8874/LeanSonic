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
import LeanSonic.Core.MathAndIsa
import LeanSonic.Core.Hypotheses
import LeanSonic.Core.LowRustIR
import LeanSonic.Core.PerfBound
import LeanSonic.Policy.ModelAndServingPolicy

namespace LeanSonic.Proofs.V3Foundation

open LeanSonic.Core.HardwareAxioms
open LeanSonic.Core.MathAndIsa
open LeanSonic.Core.Hypotheses
open LeanSonic.Core.LowRustIR
open LeanSonic.Core.PerfBound
open LeanSonic.Policy.ModelAndServing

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

def irCheckRtxPro4500KernelFn : FnDecl :=
  { name := "check_rtx_pro_4500_kernel_ir"
    doc := "Lean v3.0.0 LowRustIR: RTX PRO 4500 (cc 12.0, Driver 13020, 82 SMs) kernel check with 24 CTA/SM ceiling."
    params :=
      [ ("threads_per_cta", .u64), ("raw_regs", .u64)
      , ("user_smem", .u64), ("align_pad", .u64)
      , ("ctas_per_sm", .u64), ("cluster_ctas", .u64)
      , ("min_l1_kib", .u64) ]
    body := .retBool (irCheckKernelOnProfileExpr rtxPro4500Cc120Drv13020) }

/-- Cross-SKU Prefill Tensor Core validity on BOTH RTX PRO 5000 (110 SMs) and RTX PRO 4500 (82 SMs):
    `q38_prefill_i8_gemm_128` (`512t, 120r, 52,224 B smem, 1 CTA/SM`) keeps `64 KiB` L1 on both SKUs. -/
theorem dual_blackwell_prefill_i8_tc_valid :
    checkKernelOnProfile rtxPro5000Cc120Drv13020 512 120 52224 0 1 1 64 = true ∧
    checkKernelOnProfile rtxPro4500Cc120Drv13020 512 120 52224 0 1 1 64 = true ∧
    checkKernelOnProfile rtxPro4500Cc120Drv13020 32 8 0 0 24 1 0 = true ∧
    checkKernelOnProfile rtxPro4500Cc120Drv13020 32 8 0 0 25 1 0 = false := by
  decide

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

-- ============================================================================
-- 4. Prefill INT8 Tensor Core 2D Launch Planner (`128x128` vs `64x128`)
-- ============================================================================

/-- Packed 64-bit Prefill INT8 Tensor Core GEMM launch plan:
    - bits `0..15`  : `grid_x = ceil(rows / 128)` (`1..65535`)
    - bits `16..31` : `grid_y = ceil(tokens / tile_m)` (`1..65535`, hardware `MAX_GRID_DIM_Y` guard `#497`)
    - bits `32..47` : `block_x` (`512` for `128x128`, `256` for `64x128`)
    - bits `48..55` : `kernel_id` (`1` = `q38_prefill_i8_gemm_128`, `2` = `q38_prefill_i8_gemm_64x128`)
    - bit  `56`     : `needs_smem_optin` (`1` for `52,224 B > 48 KiB`, `0` for `64x128`)
    - returns `0` if `rows == 0`, `tokens == 0`, `grid_x > 65535`, or `grid_y > 65535`.
    `minTokens128` is an explicit Hypothesis parameter (dual-GPU NCU evidence showed `64x128` beats
    `128x128` at `4096×4096×2560` while `128x128` cuts L2 traffic by 31% for narrow projections). -/
def packPrefillI8GemmPlan (rows tokens minTokens128 : Nat) : Nat :=
  let use128 := decide (minTokens128 ≤ tokens)
  let tileM := if use128 then 128 else 64
  let blockX := if use128 then 512 else 256
  let kernelId := if use128 then 1 else 2
  let optIn := if use128 then 1 else 0
  let gridX := ceilDivTotal rows 128
  let gridY := ceilDivTotal tokens tileM
  if rows == 0 || tokens == 0 || gridX > 65535 || gridY > 65535 then
    0
  else
    Nat.lor
      (Nat.lor
        (Nat.lor (Nat.lor gridX (gridY * 2 ^ 16)) (blockX * 2 ^ 32))
        (kernelId * 2 ^ 48))
      (optIn * 2 ^ 56)

def irPlanPrefillI8GemmExpr : U64Expr :=
  let rows := U64Expr.var "rows"
  let tokens := U64Expr.var "tokens"
  let min128 := U64Expr.var "min_tokens_128"
  let use128 := BoolExpr.le min128 tokens
  .letU64 "tile_m" (U64Expr.ite use128 (.lit 128) (.lit 64)) <|
  .letU64 "block_x" (U64Expr.ite use128 (.lit 512) (.lit 256)) <|
  .letU64 "kernel_id" (U64Expr.ite use128 (.lit 1) (.lit 2)) <|
  .letU64 "opt_in" (U64Expr.ite use128 (.lit 1) (.lit 0)) <|
  .letU64 "grid_x" (U64Expr.ceilDiv rows (.lit 128)) <|
  .letU64 "grid_y" (U64Expr.ceilDiv tokens (.var "tile_m")) <|
  let valid :=
    BoolExpr.and (.lt (.lit 0) rows) <|
    BoolExpr.and (.lt (.lit 0) tokens) <|
    BoolExpr.and (.le (.var "grid_x") (.lit 65535)) (.le (.var "grid_y") (.lit 65535))
  let packed :=
    U64Expr.bitOr
      (U64Expr.bitOr
        (U64Expr.bitOr
          (U64Expr.bitOr (.var "grid_x") (U64Expr.shl (.var "grid_y") 16))
          (U64Expr.shl (.var "block_x") 32))
        (U64Expr.shl (.var "kernel_id") 48))
      (U64Expr.shl (.var "opt_in") 56)
  U64Expr.ite valid packed (.lit 0)

def irPlanPrefillI8GemmFn : FnDecl :=
  { name := "plan_prefill_i8_gemm_packed_ir"
    doc := "Lean v3.0.0 LowRustIR: Prefill INT8 TC 2D launch plan (128x128 vs 64x128 + SMEM opt-in flag; 0=rejected)."
    params := [("rows", .u64), ("tokens", .u64), ("min_tokens_128", .u64)]
    body := .retU64 irPlanPrefillI8GemmExpr }

theorem prefill_i8_gemm_2d_tile_coverage (rows tokens minTokens128 : Nat) :
    let tileM := if decide (minTokens128 ≤ tokens) then 128 else 64
    rows ≤ ceilDivTotal rows 128 * 128 ∧
    tokens ≤ ceilDivTotal tokens tileM * tileM := by
  by_cases h : minTokens128 ≤ tokens <;> simp [h, ceilDivTotal] <;> omega

theorem prefill_i8_gemm_4096_and_324_geometry :
    packPrefillI8GemmPlan 0 4096 2560 = 0 ∧
    packPrefillI8GemmPlan 4096 0 2560 = 0 ∧
    packPrefillI8GemmPlan 4096 4096 2560 % 65536 = 32 ∧
    (packPrefillI8GemmPlan 4096 4096 2560 / 65536) % 65536 = 32 ∧
    (packPrefillI8GemmPlan 4096 4096 2560 / 2 ^ 48) % 256 = 1 ∧
    (packPrefillI8GemmPlan 4096 4096 2560 / 2 ^ 56) % 2 = 1 ∧
    packPrefillI8GemmPlan 324 1024 2560 % 65536 = 3 ∧
    (packPrefillI8GemmPlan 324 1024 2560 / 65536) % 65536 = 16 ∧
    (packPrefillI8GemmPlan 324 1024 2560 / 2 ^ 48) % 256 = 2 ∧
    (packPrefillI8GemmPlan 324 1024 2560 / 2 ^ 56) % 2 = 0 := by
  decide

-- ============================================================================
-- 5. MoE Dual-Regime Selector, VisitOp Check, StatePool Policy & VRAM Ledger
-- ============================================================================

def irSelectMoeRegimeExpr : U64Expr :=
  let pairs := U64Expr.var "token_pairs"
  let thresh := U64Expr.var "min_mma_pairs"
  let simt := U64Expr.bitOr (U64Expr.bitOr (.lit 1) (U64Expr.shl (.lit 256) 8)) (U64Expr.shl (.lit 4) 24)
  let mma  := U64Expr.bitOr (U64Expr.bitOr (.lit 2) (U64Expr.shl (.lit 256) 8)) (U64Expr.shl (.lit 2) 24)
  U64Expr.ite (.eq pairs (.lit 0)) (.lit 0) (U64Expr.ite (.lt pairs thresh) simt mma)

def irSelectMoeRegimeFn : FnDecl :=
  { name := "select_moe_regime_packed_ir"
    doc := "Lean v3.0.0 LowRustIR: MoE dual-regime selector (0=empty, 1=SIMT 256t/4CTA, 2=GroupedMMA 256t/2CTA)."
    params := [("token_pairs", .u64), ("min_mma_pairs", .u64)]
    body := .retU64 irSelectMoeRegimeExpr }

theorem ir_select_moe_regime_exact (tokenPairs minMmaPairs : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "token_pairs" then tokenPairs
          else if s == "min_mma_pairs" then minMmaPairs
          else 0
        boolVal := fun _ => false }
    evalU64 env irSelectMoeRegimeExpr = selectMoeRegimePacked tokenPairs minMmaPairs := by
  dsimp only [irSelectMoeRegimeExpr, selectMoeRegimePacked, evalU64, evalBool, u64MaxNat]
  by_cases h0 : tokenPairs = 0
  · subst h0; simp
  · by_cases hLt : tokenPairs < minMmaPairs
    · simp [h0, hLt]
    · simp [h0, hLt]

def irCheckVisitOpExpr : BoolExpr :=
  let vIdx := U64Expr.var "visit_index"
  let expIdx := U64Expr.var "expected_index"
  let physId := U64Expr.var "physical_layer_id"
  let physCnt := U64Expr.var "physical_layers"
  let topK := U64Expr.var "top_k_experts"
  let numExp := U64Expr.var "num_experts"
  BoolExpr.and (.eq vIdx expIdx) <|
  BoolExpr.and (.lt physId physCnt) <|
  BoolExpr.and (.lt (.lit 0) topK) (.le topK numExp)

def irCheckVisitOpFn : FnDecl :=
  { name := "check_visit_op_ir"
    doc := "Lean v3.0.0 LowRustIR: per-visit VisitProgram schedule invariant (Policy/ModelAndServingPolicy)."
    params :=
      [ ("visit_index", .u64), ("expected_index", .u64)
      , ("physical_layer_id", .u64), ("physical_layers", .u64)
      , ("top_k_experts", .u64), ("num_experts", .u64) ]
    body := .retBool irCheckVisitOpExpr }

theorem ir_check_visit_op_exact
    (vIdx expIdx physId physCnt topK numExp : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "visit_index" then vIdx
          else if s == "expected_index" then expIdx
          else if s == "physical_layer_id" then physId
          else if s == "physical_layers" then physCnt
          else if s == "top_k_experts" then topK
          else if s == "num_experts" then numExp
          else 0
        boolVal := fun _ => false }
    evalBool env irCheckVisitOpExpr =
      checkSingleVisitValid vIdx expIdx physId physCnt topK numExp := by
  simp [irCheckVisitOpExpr, checkSingleVisitValid, evalBool, evalU64, Bool.and_assoc]

def irCheckHybridStatePoolExpr : BoolExpr :=
  let maxSlots := U64Expr.var "max_concurrent_slots"
  let specWin := U64Expr.var "spec_verify_window"
  let maxBatch := U64Expr.var "max_batch_rows"
  let kvAlign := U64Expr.var "kv_block_align_tokens"
  let swaWin := U64Expr.var "swa_window_tokens"
  let swaRing := U64Expr.var "swa_ring_capacity_tokens"
  let recSlots := U64Expr.var "recurrent_state_slots"
  let margin := U64Expr.var "suffix_margin_percent"
  BoolExpr.and (.le (.lit 1) maxSlots) <|
  BoolExpr.and (.le (.lit 16) specWin) <|
  BoolExpr.and (.le maxSlots maxBatch) <|
  BoolExpr.and (.eq kvAlign (.lit 64)) <|
  BoolExpr.and (.eq (.mod swaRing kvAlign) (.lit 0)) <|
  BoolExpr.and (.le (U64Expr.satAdd swaWin maxBatch) swaRing) <|
  BoolExpr.and (.le (U64Expr.satMul maxSlots (U64Expr.satAdd (.lit 1) specWin)) recSlots) <|
  BoolExpr.lt (U64Expr.satMul (.lit 8) (U64Expr.satAdd (.lit 100) margin))
    (U64Expr.satMul specWin (.lit 100))

def irCheckHybridStatePoolFn : FnDecl :=
  { name := "check_hybrid_state_pool_ir"
    doc := "Lean v3.0.0 LowRustIR: HybridStatePool no-clobber & speculative window policy check."
    params :=
      [ ("max_concurrent_slots", .u64), ("spec_verify_window", .u64)
      , ("max_batch_rows", .u64), ("kv_block_align_tokens", .u64)
      , ("swa_window_tokens", .u64), ("swa_ring_capacity_tokens", .u64)
      , ("recurrent_state_slots", .u64), ("suffix_margin_percent", .u64) ]
    body := .retBool irCheckHybridStatePoolExpr }

theorem ir_check_hybrid_state_pool_phase1_ok :
    let env : Env :=
      { u64Val := fun s =>
          if s == "max_concurrent_slots" then 64
          else if s == "spec_verify_window" then 16
          else if s == "max_batch_rows" then 64
          else if s == "kv_block_align_tokens" then 64
          else if s == "swa_window_tokens" then 1024
          else if s == "swa_ring_capacity_tokens" then 1088
          else if s == "recurrent_state_slots" then 1088
          else if s == "suffix_margin_percent" then 5
          else 0
        boolVal := fun _ => false }
    evalBool env irCheckHybridStatePoolExpr = true := by
  decide

/-- Overflow-safe VRAM ledger reservation (`#761`):
    returns `true` iff `delta ≤ budget - currentUsed` AND `currentUsed ≤ budget`
    (prevents `u64::MAX` saturation over-reservation even when `currentUsed + delta` overflows!). -/
def vramLedgerCanReserveNat (currentUsed delta budget : Nat) : Bool :=
  decide (currentUsed + delta ≤ budget)

def irVramLedgerCanReserveExpr : BoolExpr :=
  let used := U64Expr.var "current_used"
  let delta := U64Expr.var "delta"
  let budget := U64Expr.var "budget"
  BoolExpr.and (.le used budget) (.le delta (U64Expr.satSub budget used))

def irVramLedgerCanReserveFn : FnDecl :=
  { name := "vram_ledger_can_reserve_ir"
    doc := "Lean v3.0.0 LowRustIR: overflow-safe VRAM ledger reservation check (kills u64::MAX saturation bug #761)."
    params := [("current_used", .u64), ("delta", .u64), ("budget", .u64)]
    body := .retBool irVramLedgerCanReserveExpr }

theorem ir_vram_ledger_can_reserve_exact (currentUsed delta budget : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "current_used" then currentUsed
          else if s == "delta" then delta
          else if s == "budget" then budget
          else 0
        boolVal := fun _ => false }
    evalBool env irVramLedgerCanReserveExpr = vramLedgerCanReserveNat currentUsed delta budget := by
  dsimp only [irVramLedgerCanReserveExpr, vramLedgerCanReserveNat, evalBool, evalU64]
  by_cases h1 : currentUsed ≤ budget
  · by_cases h2 : delta ≤ budget - currentUsed
    · have hSum : currentUsed + delta ≤ budget := by omega
      simp [h1, h2, hSum]
    · have hNot : ¬ (currentUsed + delta ≤ budget) := by omega
      simp [h1, h2, hNot]
  · have hNot : ¬ (currentUsed + delta ≤ budget) := by omega
    simp [h1, hNot]

-- ============================================================================
-- 6. Qwen4 Mainline Prefill TC Planners (`NVFP4 Stream-K` & `BF16 TC`)
-- ============================================================================

/-- Dual-Blackwell Cold-L2 NCU empirical theorem (`evidence/qwen4_dual_blackwell_v3.v1.json`):
    At `4096×4096×4096` (`137.44 GFLOP`), native NVFP4 Stream-K achieves `> 2.2x` speedup over
    BF16 TC on BOTH RTX PRO 5000 (`280.5 µs` vs `617.9 µs`) and RTX PRO 4500 (`334.4 µs` vs `757.8 µs`),
    while reading exact 1× compressed weights+activations (`18.94 MB` vs `67.15 MB`, `> 3.5x` DRAM reduction). -/
theorem q4_bf16_vs_nvfp4_dual_blackwell_ncu_speedup :
    280512 * 22 < 617856 * 10 ∧
    334368 * 22 < 757792 * 10 ∧
    18935808 * 35 < 67146752 * 10 ∧
    18939904 * 35 < 67174144 * 10 ∧
    checkKernelOnProfile rtxPro5000Cc120Drv13020 256 178 55296 0 1 1 64 = true ∧
    checkKernelOnProfile rtxPro4500Cc120Drv13020 256 178 55296 0 1 1 64 = true := by
  decide

/-- Packed 64-bit Qwen4 NVFP4 Stream-K GEMM launch plan (`q4_pf_nvfp4_streamk_gemm`):
    - bits `0..15`  : `grid_x = min(sm_count, ceil(m/128) * (n_tot/128))` (`1..65535`)
    - bits `16..31` : `block_x` (`256`)
    - bits `32..47` : `dynamic_smem_bytes` (`55296`)
    - bit  `48`     : `needs_smem_optin` (`1`, since `55296 > 49152`)
    - returns `0` if `m == 0`, `n_tot == 0`, `n_tot % 128 != 0`, `sm_count == 0`, or `sm_count > 65535`. -/
def packQ4Nvfp4StreamKPlan (m nTot smCount : Nat) : Nat :=
  let mnTiles := satMul64 (ceilDivTotal m 128) (nTot / 128)
  let gridX := Nat.min smCount mnTiles
  if m == 0 || nTot == 0 || nTot % 128 != 0 || smCount == 0 || smCount > 65535 || gridX == 0 || gridX > 65535 then
    0
  else
    Nat.lor
      (Nat.lor (Nat.lor gridX (256 * 2 ^ 16)) (55296 * 2 ^ 32))
      (1 * 2 ^ 48)

def irPlanQ4Nvfp4StreamKExpr : U64Expr :=
  let m := U64Expr.var "m"
  let nTot := U64Expr.var "n_tot"
  let smCount := U64Expr.var "sm_count"
  .letU64 "m_tiles" (U64Expr.ceilDiv m (.lit 128)) <|
  .letU64 "n_tiles" (U64Expr.div nTot (.lit 128)) <|
  .letU64 "mn_tiles" (U64Expr.satMul (.var "m_tiles") (.var "n_tiles")) <|
  .letU64 "grid_x" (U64Expr.min smCount (.var "mn_tiles")) <|
  let valid :=
    BoolExpr.and (.lt (.lit 0) m) <|
    BoolExpr.and (.lt (.lit 0) nTot) <|
    BoolExpr.and (.eq (.mod nTot (.lit 128)) (.lit 0)) <|
    BoolExpr.and (.lt (.lit 0) smCount) <|
    BoolExpr.and (.le smCount (.lit 65535)) <|
    BoolExpr.and (.lt (.lit 0) (.var "grid_x")) (.le (.var "grid_x") (.lit 65535))
  let packed :=
    U64Expr.bitOr
      (U64Expr.bitOr
        (U64Expr.bitOr (.var "grid_x") (U64Expr.shl (.lit 256) 16))
        (U64Expr.shl (.lit 55296) 32))
      (U64Expr.shl (.lit 1) 48)
  U64Expr.ite valid packed (.lit 0)

def irPlanQ4Nvfp4StreamKFn : FnDecl :=
  { name := "plan_q4_nvfp4_streamk_packed_ir"
    doc := "Lean v3.0.0 LowRustIR: Qwen4 NVFP4 Stream-K launch plan (grid=min(sm_count, tiles), 55296B opt-in SMEM; 0=rejected)."
    params := [("m", .u64), ("n_tot", .u64), ("sm_count", .u64)]
    body := .retU64 irPlanQ4Nvfp4StreamKExpr }

theorem q4_nvfp4_streamk_grid_bounds
    (m nTot smCount : Nat)
    (hm : 0 < m) (hn : 0 < nTot) (hAlign : nTot % 128 = 0) (hSm : 0 < smCount) :
    let mnTiles := satMul64 (ceilDivTotal m 128) (nTot / 128)
    let gridX := Nat.min smCount mnTiles
    1 ≤ gridX ∧ gridX ≤ smCount ∧ gridX ≤ mnTiles := by
  have hmTiles : 1 ≤ ceilDivTotal m 128 := by simp [ceilDivTotal]; omega
  have hnTiles : 1 ≤ nTot / 128 := by omega
  have hProd : 1 ≤ ceilDivTotal m 128 * (nTot / 128) := Nat.mul_pos hmTiles hnTiles
  have hSat : 1 ≤ satMul64 (ceilDivTotal m 128) (nTot / 128) := by
    unfold satMul64 u64MaxNat
    exact Nat.le_min.mpr ⟨by omega, hProd⟩
  refine ⟨Nat.le_min.mpr ⟨hSm, hSat⟩, Nat.min_le_left _ _, Nat.min_le_right _ _⟩

theorem q4_nvfp4_streamk_dual_sku_geometry :
    packQ4Nvfp4StreamKPlan 4096 4096 110 % 65536 = 110 ∧
    packQ4Nvfp4StreamKPlan 4096 4096 82 % 65536 = 82 ∧
    packQ4Nvfp4StreamKPlan 64 256 110 % 65536 = 2 ∧
    (packQ4Nvfp4StreamKPlan 4096 4096 110 / 2 ^ 32) % 65536 = 55296 ∧
    (packQ4Nvfp4StreamKPlan 4096 4096 110 / 2 ^ 48) % 2 = 1 ∧
    packQ4Nvfp4StreamKPlan 0 4096 110 = 0 ∧
    packQ4Nvfp4StreamKPlan 4096 100 110 = 0 ∧
    packQ4Nvfp4StreamKPlan 4096 4096 0 = 0 := by
  decide

/-- Packed 64-bit Qwen4 BF16 Tensor Core 2D launch plan (`q4_pf_bf16_gemm_tc_128x128` vs `tc_128`):
    - bits `0..15`  : `grid_x = n / 128` (`1..65535`)
    - bits `16..31` : `grid_y = ceil(m / tile_m)` (`1..65535`)
    - bits `32..47` : `block_x` (`256` for `128x128`, `128` for `64x128`)
    - bits `48..55` : `kernel_id` (`1` = `pf_bf16_gemm_tc_128x128`, `2` = `pf_bf16_gemm_tc_128`)
    - returns `0` if `m == 0`, `n == 0`, `n % 128 != 0`, `grid_x > 65535`, or `grid_y > 65535`. -/
def packQ4Bf16TcPlan (m n minTiles128x128 : Nat) : Nat :=
  let gridX := n / 128
  let gy128 := ceilDivTotal m 128
  let use128 := decide (96 ≤ m) && decide (minTiles128x128 ≤ satMul64 gridX gy128)
  let gridY := if use128 then gy128 else ceilDivTotal m 64
  let blockX := if use128 then 256 else 128
  let kernelId := if use128 then 1 else 2
  if m == 0 || n == 0 || n % 128 != 0 || gridX == 0 || gridX > 65535 || gridY == 0 || gridY > 65535 then
    0
  else
    Nat.lor
      (Nat.lor (Nat.lor gridX (gridY * 2 ^ 16)) (blockX * 2 ^ 32))
      (kernelId * 2 ^ 48)

def irPlanQ4Bf16TcExpr : U64Expr :=
  let m := U64Expr.var "m"
  let n := U64Expr.var "n"
  let minTiles := U64Expr.var "min_tiles_128x128"
  .letU64 "grid_x" (U64Expr.div n (.lit 128)) <|
  .letU64 "gy128" (U64Expr.ceilDiv m (.lit 128)) <|
  .letU64 "tiles128" (U64Expr.satMul (.var "grid_x") (.var "gy128")) <|
  let use128 := BoolExpr.and (.le (.lit 96) m) (.le minTiles (.var "tiles128"))
  .letU64 "grid_y" (U64Expr.ite use128 (.var "gy128") (U64Expr.ceilDiv m (.lit 64))) <|
  .letU64 "block_x" (U64Expr.ite use128 (.lit 256) (.lit 128)) <|
  .letU64 "kernel_id" (U64Expr.ite use128 (.lit 1) (.lit 2)) <|
  let valid :=
    BoolExpr.and (.lt (.lit 0) m) <|
    BoolExpr.and (.lt (.lit 0) n) <|
    BoolExpr.and (.eq (.mod n (.lit 128)) (.lit 0)) <|
    BoolExpr.and (.lt (.lit 0) (.var "grid_x")) <|
    BoolExpr.and (.le (.var "grid_x") (.lit 65535)) <|
    BoolExpr.and (.lt (.lit 0) (.var "grid_y")) (.le (.var "grid_y") (.lit 65535))
  let packed :=
    U64Expr.bitOr
      (U64Expr.bitOr
        (U64Expr.bitOr (.var "grid_x") (U64Expr.shl (.var "grid_y") 16))
        (U64Expr.shl (.var "block_x") 32))
      (U64Expr.shl (.var "kernel_id") 48)
  U64Expr.ite valid packed (.lit 0)

def irPlanQ4Bf16TcFn : FnDecl :=
  { name := "plan_q4_bf16_tc_packed_ir"
    doc := "Lean v3.0.0 LowRustIR: Qwen4 BF16 TC 2D launch plan (128x128 vs 64x128; 0=rejected)."
    params := [("m", .u64), ("n", .u64), ("min_tiles_128x128", .u64)]
    body := .retU64 irPlanQ4Bf16TcExpr }

theorem q4_bf16_tc_2d_tile_coverage (m n : Nat) (hAlign : n % 128 = 0) :
    n = (n / 128) * 128 ∧
    m ≤ ceilDivTotal m 128 * 128 ∧
    m ≤ ceilDivTotal m 64 * 64 := by
  simp [ceilDivTotal]
  omega

theorem q4_bf16_tc_4096_and_small_geometry :
    packQ4Bf16TcPlan 4096 4096 110 % 65536 = 32 ∧
    (packQ4Bf16TcPlan 4096 4096 110 / 65536) % 65536 = 32 ∧
    (packQ4Bf16TcPlan 4096 4096 110 / 2 ^ 32) % 65536 = 256 ∧
    (packQ4Bf16TcPlan 4096 4096 110 / 2 ^ 48) % 256 = 1 ∧
    packQ4Bf16TcPlan 64 4096 110 % 65536 = 32 ∧
    (packQ4Bf16TcPlan 64 4096 110 / 65536) % 65536 = 1 ∧
    (packQ4Bf16TcPlan 64 4096 110 / 2 ^ 32) % 65536 = 128 ∧
    (packQ4Bf16TcPlan 64 4096 110 / 2 ^ 48) % 256 = 2 ∧
    packQ4Bf16TcPlan 4096 100 110 = 0 ∧
    packQ4Bf16TcPlan 0 4096 110 = 0 := by
  decide

-- ============================================================================
-- 7. Domain-Separated SplitMix64 Counter RNG in LowRustIR (`#907` Migration)
-- ============================================================================

def irRngDomainKeyScalarExpr : U64Expr :=
  U64Expr.bitAnd (.var "subkey") (.lit (v3RngDomainGumbelBit - 1))

def irRngDomainKeyScalarFn : FnDecl :=
  { name := "rng_domain_key_scalar_ir"
    doc := "Lean v3.0.0 LowRustIR: domain-tagged scalar RNG key (bit 63 = 0, replaces Emit.lean string template)."
    params := [("subkey", .u64)]
    body := .retU64 irRngDomainKeyScalarExpr }

def irRngDomainKeyGumbelExpr : U64Expr :=
  U64Expr.bitOr
    (U64Expr.bitOr
      (.lit v3RngDomainGumbelBit)
      (U64Expr.shl (U64Expr.bitAnd (.var "row") (.lit (v3RngMaxRows - 1))) 32))
    (U64Expr.bitAnd (.var "vocab_id") (.lit (v3RngMaxVocab - 1)))

def irRngDomainKeyGumbelFn : FnDecl :=
  { name := "rng_domain_key_gumbel_ir"
    doc := "Lean v3.0.0 LowRustIR: domain-tagged Gumbel RNG key (bit 63 = 1, replaces Emit.lean string template)."
    params := [("row", .u64), ("vocab_id", .u64)]
    body := .retU64 irRngDomainKeyGumbelExpr }

def irSplitMix64FromLaneKeyExpr : U64Expr :=
  let seed := U64Expr.var "seed"
  let step := U64Expr.var "step"
  let laneKey := U64Expr.var "lane_key"
  .letU64 "z0"
    (U64Expr.wrapAdd
      (U64Expr.wrapAdd seed (U64Expr.wrapMul step (.lit v3RngStepMul)))
      (U64Expr.wrapMul laneKey (.lit v3RngLaneMul))) <|
  .letU64 "z1"
    (U64Expr.wrapMul (U64Expr.bitXor (.var "z0") (U64Expr.shr (.var "z0") 30)) (.lit v3RngLaneMul)) <|
  .letU64 "z2"
    (U64Expr.wrapMul (U64Expr.bitXor (.var "z1") (U64Expr.shr (.var "z1") 27)) (.lit v3RngMix2Mul)) <|
  U64Expr.bitXor (.var "z2") (U64Expr.shr (.var "z2") 31)

def irSplitMix64FromLaneKeyFn : FnDecl :=
  { name := "splitmix64_from_lane_key_ir"
    doc := "Lean v3.0.0 LowRustIR: 64-bit SplitMix64 counter avalanche (replaces Emit.lean string template)."
    params := [("seed", .u64), ("step", .u64), ("lane_key", .u64)]
    body := .retU64 irSplitMix64FromLaneKeyExpr }

private theorem v3_rng_lit_min_eq :
    Nat.min u64MaxNat (v3RngDomainGumbelBit - 1) = v3RngDomainGumbelBit - 1 ∧
    Nat.min u64MaxNat v3RngDomainGumbelBit = v3RngDomainGumbelBit ∧
    Nat.min u64MaxNat (v3RngMaxRows - 1) = v3RngMaxRows - 1 ∧
    Nat.min u64MaxNat (v3RngMaxVocab - 1) = v3RngMaxVocab - 1 ∧
    Nat.min u64MaxNat v3RngStepMul = v3RngStepMul ∧
    Nat.min u64MaxNat v3RngLaneMul = v3RngLaneMul ∧
    Nat.min u64MaxNat v3RngMix2Mul = v3RngMix2Mul ∧
    u64MaxNat + 1 = v3RngWordMod ∧
    (2 : Nat) ^ 32 = v3RngMaxVocab := by
  unfold u64MaxNat v3RngDomainGumbelBit v3RngMaxRows v3RngMaxVocab v3RngStepMul v3RngLaneMul v3RngMix2Mul v3RngWordMod
  refine ⟨Nat.min_eq_right (by omega), Nat.min_eq_right (by omega), Nat.min_eq_right (by omega),
          Nat.min_eq_right (by omega), Nat.min_eq_right (by omega), Nat.min_eq_right (by omega),
          Nat.min_eq_right (by omega), by omega, by decide⟩

theorem ir_rng_domain_key_scalar_exact (subkey : Nat) :
    let env : Env :=
      { u64Val := fun s => if s == "subkey" then subkey else 0
        boolVal := fun _ => false }
    evalU64 env irRngDomainKeyScalarExpr = v3RngDomainKeyScalar subkey := by
  have h := v3_rng_lit_min_eq
  simp only [irRngDomainKeyScalarExpr, v3RngDomainKeyScalar, evalU64, beq_self_eq_true, ↓reduceIte, h.1]

theorem ir_rng_domain_key_gumbel_exact (row vocabId : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "row" then row
          else if s == "vocab_id" then vocabId
          else 0
        boolVal := fun _ => false }
    evalU64 env irRngDomainKeyGumbelExpr = v3RngDomainKeyGumbel row vocabId := by
  have h := v3_rng_lit_min_eq
  have hNe : ("vocab_id" == "row") = false := by decide
  simp only [irRngDomainKeyGumbelExpr, v3RngDomainKeyGumbel, evalU64,
    beq_self_eq_true, hNe, ↓reduceIte, Bool.false_eq_true,
    h.2.1, h.2.2.1, h.2.2.2.1, h.2.2.2.2.2.2.2.1, h.2.2.2.2.2.2.2.2]

theorem ir_splitmix64_from_lane_key_exact (seed step laneKey : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "seed" then seed
          else if s == "step" then step
          else if s == "lane_key" then laneKey
          else 0
        boolVal := fun _ => false }
    evalU64 env irSplitMix64FromLaneKeyExpr = v3SplitMix64FromLaneKey seed step laneKey := by
  have h := v3_rng_lit_min_eq
  have hStep : ("step" == "seed") = false := by decide
  have hLane1 : ("lane_key" == "seed") = false := by decide
  have hLane2 : ("lane_key" == "step") = false := by decide
  dsimp only [irSplitMix64FromLaneKeyExpr, v3SplitMix64FromLaneKey]
  simp only [evalU64, Env.bindU64, beq_self_eq_true, hStep, hLane1, hLane2,
    ↓reduceIte, Bool.false_eq_true,
    h.2.2.2.2.1, h.2.2.2.2.2.1, h.2.2.2.2.2.2.1, h.2.2.2.2.2.2.2.1]

-- ============================================================================
-- 8. Qwen4 W8A8/FP8 Stream-K (`#773`), QSA FlashAttn & Shortlist Bound LowRustIR
-- ============================================================================

/-- Dual-Blackwell Cold-L2 NCU empirical theorem (`evidence/qwen4_fp8_qsa_dual_blackwell_v3.v1.json`):
    - NVFP4 Stream-K (`55,296 B + 1,024 B -> 64 KiB` carveout, `64 KiB` L1) runs `> 2.4x` faster
      than FP8 Stream-K (`67,584 B + 1,024 B -> 100 KiB` carveout, `28 KiB` L1) on Pro 5000 and
      `> 2.6x` faster on Pro 4500.
    - Both FP8/W8A8 Stream-K (`67,584 B`) remain valid at `1 CTA/SM` with `minL1 = 28 KiB` on both SKUs. -/
theorem q4_fp8_w8a8_qsa_dual_blackwell_ncu_verified :
    280512 * 24 < 680928 * 10 ∧
    334368 * 26 < 892800 * 10 ∧
    sm120CarveoutKiBTotal (55296 + 1024) = 64 ∧
    sm120CarveoutKiBTotal (67584 + 1024) = 100 ∧
    checkKernelOnProfile rtxPro5000Cc120Drv13020 256 240 67584 0 1 1 28 = true ∧
    checkKernelOnProfile rtxPro4500Cc120Drv13020 256 240 67584 0 1 1 28 = true ∧
    checkKernelOnProfile rtxPro5000Cc120Drv13020 256 240 67584 0 1 1 64 = false := by
  decide

/-- Packed 64-bit Qwen4 W8A8/FP8 Stream-K GEMM launch plan (`#773` explicit `split_k` contract):
    - bits `0..15`  : `grid_x = min(sm_count, max(split_k, 1) * ceil(m/128) * (n_tot/128))` (`1..65535`)
    - bits `16..31` : `eff_split_k = max(split_k, 1)` (`1..65535`; NEVER silently collapses `4 -> 1`!)
    - bits `32..47` : `block_x` (`256`)
    - bits `48..55` : `kernel_id` (`1` = `pf_fp8_streamk_gemm`, `2` = `pf_w8a8_streamk_gemm`)
    - bit  `56`     : `needs_smem_optin` (`1`, `67,584 B > 48 KiB`)
    - returns `0` if invalid (`m=0`, `n_tot=0`, `n_tot%128!=0`, `sm_count=0`, or overflow `> 65535`). -/
def packQ4W8A8Fp8StreamKPlan (m nTot splitK smCount : Nat) (isFp8 : Bool) : Nat :=
  let ob := satMul64 (ceilDivTotal m 128) (nTot / 128)
  let effSplitK := Nat.max splitK 1
  let totalJobs := satMul64 effSplitK ob
  let gridX := Nat.min smCount totalJobs
  let kernelId := if isFp8 then 1 else 2
  if m == 0 || nTot == 0 || nTot % 128 != 0 || smCount == 0 || smCount > 65535 ||
     effSplitK > 65535 || gridX == 0 || gridX > 65535 then
    0
  else
    Nat.lor
      (Nat.lor
        (Nat.lor (Nat.lor gridX (effSplitK * 2 ^ 16)) (256 * 2 ^ 32))
        (kernelId * 2 ^ 48))
      (1 * 2 ^ 56)

def irPlanQ4W8A8Fp8StreamKExpr : U64Expr :=
  let m := U64Expr.var "m"
  let nTot := U64Expr.var "n_tot"
  let splitK := U64Expr.var "split_k"
  let smCount := U64Expr.var "sm_count"
  let isFp8 := BoolExpr.var "is_fp8"
  .letU64 "m_tiles" (U64Expr.ceilDiv m (.lit 128)) <|
  .letU64 "n_tiles" (U64Expr.div nTot (.lit 128)) <|
  .letU64 "ob" (U64Expr.satMul (.var "m_tiles") (.var "n_tiles")) <|
  .letU64 "eff_split_k" (U64Expr.max splitK (.lit 1)) <|
  .letU64 "total_jobs" (U64Expr.satMul (.var "eff_split_k") (.var "ob")) <|
  .letU64 "grid_x" (U64Expr.min smCount (.var "total_jobs")) <|
  .letU64 "kernel_id" (U64Expr.ite isFp8 (.lit 1) (.lit 2)) <|
  let valid :=
    BoolExpr.and (.lt (.lit 0) m) <|
    BoolExpr.and (.lt (.lit 0) nTot) <|
    BoolExpr.and (.eq (.mod nTot (.lit 128)) (.lit 0)) <|
    BoolExpr.and (.lt (.lit 0) smCount) <|
    BoolExpr.and (.le smCount (.lit 65535)) <|
    BoolExpr.and (.le (.var "eff_split_k") (.lit 65535)) <|
    BoolExpr.and (.lt (.lit 0) (.var "grid_x")) (.le (.var "grid_x") (.lit 65535))
  let packed :=
    U64Expr.bitOr
      (U64Expr.bitOr
        (U64Expr.bitOr
          (U64Expr.bitOr (.var "grid_x") (U64Expr.shl (.var "eff_split_k") 16))
          (U64Expr.shl (.lit 256) 32))
        (U64Expr.shl (.var "kernel_id") 48))
      (U64Expr.shl (.lit 1) 56)
  U64Expr.ite valid packed (.lit 0)

def irPlanQ4W8A8Fp8StreamKFn : FnDecl :=
  { name := "plan_q4_w8a8_fp8_streamk_packed_ir"
    doc := "Lean v3.0.0 LowRustIR: Qwen4 W8A8/FP8 Stream-K launch plan preserving explicit split_k (#773; 0=rejected)."
    params :=
      [ ("m", .u64), ("n_tot", .u64), ("split_k", .u64)
      , ("sm_count", .u64), ("is_fp8", .bool) ]
    body := .retU64 irPlanQ4W8A8Fp8StreamKExpr }

/-- Issue `#773` formal invariant: `eff_split_k = max(split_k, 1)` NEVER silently collapses
    caller's explicit `split_k = 4` even when `ob >= sm_count`, and `grid_x` is bounded by `sm_count`. -/
theorem q4_w8a8_fp8_streamk_splitk_contract_773 :
    let p4 := packQ4W8A8Fp8StreamKPlan 16384 4096 4 110 true
    let p1 := packQ4W8A8Fp8StreamKPlan 4096 4096 0 82 false
    p4 % 65536 = 110 ∧
    (p4 / 65536) % 65536 = 4 ∧
    (p4 / 2 ^ 48) % 256 = 1 ∧
    (p4 / 2 ^ 56) % 2 = 1 ∧
    p1 % 65536 = 82 ∧
    (p1 / 65536) % 65536 = 1 ∧
    (p1 / 2 ^ 48) % 256 = 2 ∧
    packQ4W8A8Fp8StreamKPlan 0 4096 1 110 true = 0 ∧
    packQ4W8A8Fp8StreamKPlan 4096 100 1 110 true = 0 := by
  decide

/-- Packed 64-bit Qwen4 Dense QSA FlashAttention prefill launch plan (`q4_pf_qsa_flash_attn`):
    - bits `0..15`  : `grid_x = 2` (KV heads)
    - bits `16..31` : `grid_y = ceil(b_tokens / 4)` (`1..65535`)
    - bits `32..47` : `block_x = 256` (`8 warps`, `30,292 B` static SMEM -> `2 CTAs/SM`)
    - returns `0` if `b_tokens == 0` or `grid_y > 65535`. -/
def packQ4QsaFlashAttnPlan (bTokens : Nat) : Nat :=
  let gridY := ceilDivTotal bTokens 4
  if bTokens == 0 || gridY > 65535 then
    0
  else
    Nat.lor (Nat.lor 2 (gridY * 2 ^ 16)) (256 * 2 ^ 32)

def irPlanQ4QsaFlashAttnExpr : U64Expr :=
  let b := U64Expr.var "b_tokens"
  .letU64 "grid_y" (U64Expr.ceilDiv b (.lit 4)) <|
  let valid := BoolExpr.and (.lt (.lit 0) b) (.le (.var "grid_y") (.lit 65535))
  let packed := U64Expr.bitOr
    (U64Expr.bitOr (.lit 2) (U64Expr.shl (.var "grid_y") 16))
    (U64Expr.shl (.lit 256) 32)
  U64Expr.ite valid packed (.lit 0)

def irPlanQ4QsaFlashAttnFn : FnDecl :=
  { name := "plan_q4_qsa_flash_attn_packed_ir"
    doc := "Lean v3.0.0 LowRustIR: Qwen4 QSA FlashAttention prefill launch plan (grid=(2, ceil(B/4)), block=256; 0=rejected)."
    params := [("b_tokens", .u64)]
    body := .retU64 irPlanQ4QsaFlashAttnExpr }

theorem q4_qsa_flash_attn_4tok_coverage (bTokens : Nat) :
    bTokens ≤ ceilDivTotal bTokens 4 * 4 := by
  simp [ceilDivTotal]; omega

/-- Shortlist support scan bound (`#900`): `min(min(k_sup, support_len), 16)`. -/
def shortlistBoundKSupNat (kSup supportLen : Nat) : Nat :=
  Nat.min (Nat.min kSup supportLen) 16

def irShortlistBoundKSupExpr : U64Expr :=
  U64Expr.min (U64Expr.min (.var "k_sup") (.var "support_len")) (.lit 16)

def irShortlistBoundKSupFn : FnDecl :=
  { name := "shortlist_bound_k_sup_ir"
    doc := "Lean v3.0.0 LowRustIR: bounded shortlist support scan limit min(k_sup, support_len, 16) (#900)."
    params := [("k_sup", .u64), ("support_len", .u64)]
    body := .retU64 irShortlistBoundKSupExpr }

theorem ir_shortlist_bound_k_sup_exact (kSup supportLen : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "k_sup" then kSup
          else if s == "support_len" then supportLen
          else 0
        boolVal := fun _ => false }
    evalU64 env irShortlistBoundKSupExpr = shortlistBoundKSupNat kSup supportLen ∧
    shortlistBoundKSupNat kSup supportLen ≤ kSup ∧
    shortlistBoundKSupNat kSup supportLen ≤ supportLen ∧
    shortlistBoundKSupNat kSup supportLen ≤ 16 := by
  have hNe : ("support_len" == "k_sup") = false := by decide
  have hMin16 : Nat.min u64MaxNat 16 = 16 := by decide
  refine ⟨?_, ?_, ?_, ?_⟩
  · simp only [irShortlistBoundKSupExpr, shortlistBoundKSupNat, evalU64,
      beq_self_eq_true, hNe, ↓reduceIte, Bool.false_eq_true, hMin16]
  · unfold shortlistBoundKSupNat
    exact Nat.le_trans (Nat.min_le_left _ _) (Nat.min_le_left _ _)
  · unfold shortlistBoundKSupNat
    exact Nat.le_trans (Nat.min_le_left _ _) (Nat.min_le_right _ _)
  · unfold shortlistBoundKSupNat
    exact Nat.min_le_right _ _

/-- #924 Wave slot-mask 4-class classifier (Lean LowRustIR SSOT):
    - `0` = `UniformUnmasked` (all slots unmasked, or empty)
    - `1` = `UniformForbidThink` (all slots forbid_thinking, zero AllowBitset)
    - `2` = `MixedForbidThinkOnly` (0 < forbidCount < activeCount, zero AllowBitset)
    - `3` = `HeterogeneousBitset` (any AllowBitset active, or invalid count fail-closed). -/
def classifyBatchSlotMasks924Nat (anyBitset : Bool) (forbidCount activeCount : Nat) : Nat :=
  if activeCount == 0 then 0
  else if anyBitset then 3
  else if forbidCount == 0 then 0
  else if forbidCount == activeCount then 1
  else if forbidCount < activeCount then 2
  else 3

def irClassifyBatchSlotMasks924Expr : U64Expr :=
  let anyB := BoolExpr.var "any_bitset"
  let fCnt := U64Expr.var "forbid_count"
  let aCnt := U64Expr.var "active_count"
  U64Expr.ite (.eq aCnt (.lit 0)) (.lit 0) <|
  U64Expr.ite anyB (.lit 3) <|
  U64Expr.ite (.eq fCnt (.lit 0)) (.lit 0) <|
  U64Expr.ite (.eq fCnt aCnt) (.lit 1) <|
  U64Expr.ite (.lt fCnt aCnt) (.lit 2) (.lit 3)

def irClassifyBatchSlotMasks924Fn : FnDecl :=
  { name := "classify_batch_slot_masks_924_ir"
    doc := "Lean v3.0.0+ LowRustIR (#924): 4-class wave mask classifier (0=Unmasked, 1=UniformForbid, 2=MixedForbidOnly, 3=Bitset/FailClosed)."
    params := [("any_bitset", .bool), ("forbid_count", .u64), ("active_count", .u64)]
    body := .retU64 irClassifyBatchSlotMasks924Expr }

theorem ir_classify_batch_slot_masks_924_exact
    (anyBitset : Bool) (forbidCount activeCount : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "forbid_count" then forbidCount
          else if s == "active_count" then activeCount
          else 0
        boolVal := fun s => if s == "any_bitset" then anyBitset else false }
    evalU64 env irClassifyBatchSlotMasks924Expr =
      classifyBatchSlotMasks924Nat anyBitset forbidCount activeCount := by
  have hNe : ("active_count" == "forbid_count") = false := by decide
  have h0 : Nat.min u64MaxNat 0 = 0 := by decide
  have h1 : Nat.min u64MaxNat 1 = 1 := by decide
  have h2 : Nat.min u64MaxNat 2 = 2 := by decide
  have h3 : Nat.min u64MaxNat 3 = 3 := by decide
  simp only [irClassifyBatchSlotMasks924Expr, classifyBatchSlotMasks924Nat, evalU64, evalBool,
    beq_self_eq_true, hNe, ↓reduceIte, Bool.false_eq_true, h0, h1, h2, h3]
  by_cases ha : activeCount = 0
  · simp [ha]
  · cases anyBitset <;> by_cases hf0 : forbidCount = 0 <;> by_cases hfe : forbidCount = activeCount <;>
      by_cases hlt : forbidCount < activeCount <;> simp [ha, hf0, hfe, hlt]

/-- #924 Chunk row -> participating slot index (`(chunkOff + localRow) / mPer`, zero-safe). -/
def forbidChunkRowSlotIdx924Nat (chunkOff localRow mPer : Nat) : Nat :=
  if mPer == 0 then 0 else satAdd64 chunkOff localRow / mPer

def irForbidChunkRowSlotIdx924Expr : U64Expr :=
  U64Expr.div (U64Expr.satAdd (.var "chunk_off") (.var "local_row")) (.var "m_per")

def irForbidChunkRowSlotIdx924Fn : FnDecl :=
  { name := "forbid_chunk_row_slot_idx_924_ir"
    doc := "Lean v3.0.0+ LowRustIR (#924): exact slot index (chunk_off + local_row) / m_per across split-slot chunk boundaries."
    params := [("chunk_off", .u64), ("local_row", .u64), ("m_per", .u64)]
    body := .retU64 irForbidChunkRowSlotIdx924Expr }

theorem ir_forbid_chunk_row_slot_idx_924_exact
    (chunkOff localRow mPer : Nat) (hNoOv : chunkOff + localRow ≤ u64MaxNat) (hM : 0 < mPer) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "chunk_off" then chunkOff
          else if s == "local_row" then localRow
          else if s == "m_per" then mPer
          else 0
        boolVal := fun _ => false }
    evalU64 env irForbidChunkRowSlotIdx924Expr = (chunkOff + localRow) / mPer := by
  have h1 : ("local_row" == "chunk_off") = false := by decide
  have h2 : ("m_per" == "chunk_off") = false := by decide
  have h3 : ("m_per" == "local_row") = false := by decide
  have hNe0 : (mPer == 0) = false := by
    simp only [beq_eq_false_iff_ne]; omega
  simp only [irForbidChunkRowSlotIdx924Expr, evalU64, beq_self_eq_true, h1, h2, h3,
    ↓reduceIte, Bool.false_eq_true, hNe0, satAdd64, Nat.min_eq_right hNoOv]

/-- #924 Shift-safe full-chunk bitmask for `subRows` rows (`0` -> `0`, `>= 64` -> `u64MaxNat`,
    `1..63` -> `2^subRows - 1`), completely eliminating `1u64 << 64` shift-overflow UB. -/
def certHeadChunkFullMask924Nat (subRows : Nat) : Nat :=
  if subRows == 0 then 0
  else if subRows < 64 then ((1 * 2 ^ subRows) % (u64MaxNat + 1)) - 1
  else u64MaxNat

def irCertHeadChunkFullMask924Expr : U64Expr :=
  let sub := U64Expr.var "sub_rows"
  U64Expr.ite (.eq sub (.lit 0)) (.lit 0) <|
  U64Expr.ite (.lt sub (.lit 64))
    (U64Expr.satSub (U64Expr.shlVar (.lit 1) sub) (.lit 1))
    (.lit u64MaxNat)

def irCertHeadChunkFullMask924Fn : FnDecl :=
  { name := "cert_head_chunk_full_mask_924_ir"
    doc := "Lean v3.0.0+ LowRustIR (#924): shift-safe all-ones bitmask for sub_rows <= 64 (0->0, 64->u64::MAX)."
    params := [("sub_rows", .u64)]
    body := .retU64 irCertHeadChunkFullMask924Expr }

theorem ir_cert_head_chunk_full_mask_924_exact (subRows : Nat) :
    let env : Env :=
      { u64Val := fun s => if s == "sub_rows" then subRows else 0
        boolVal := fun _ => false }
    evalU64 env irCertHeadChunkFullMask924Expr = certHeadChunkFullMask924Nat subRows := by
  have h0 : Nat.min u64MaxNat 0 = 0 := by decide
  have h1 : Nat.min u64MaxNat 1 = 1 := by decide
  have h64 : Nat.min u64MaxNat 64 = 64 := by decide
  have hMax : Nat.min u64MaxNat u64MaxNat = u64MaxNat := Nat.min_self _
  simp only [irCertHeadChunkFullMask924Expr, certHeadChunkFullMask924Nat, evalU64, evalBool,
    beq_self_eq_true, ↓reduceIte, h0, h1, h64, hMax]
  by_cases hz : subRows = 0
  · simp [hz]
  · simp only [hz, beq_iff_eq, ↓reduceIte, decide_eq_true_eq]
    by_cases hlt : subRows < 64 <;> simp [hlt]

/-- #924 Per-chunk `CertHead` dispatcher over masked 64-bit `rowMask`:
    - `subRows == 0 || subRows > 64` -> `3` (fail-closed)
    - `eff == 0` -> `0` (uniform unmasked existing `enqueue_greedy(-1)`)
    - `eff == fullMask(subRows)` -> `1` (uniform forbid existing `enqueue_greedy(forbid_id)`)
    - otherwise -> `2` (mixed 64-bit row-mask batched `enqueue_greedy_rowmask`). -/
def certHeadMixedChunkDispatch924Nat (rowMask subRows : Nat) : Nat :=
  if subRows == 0 || subRows > 64 then 3
  else
    let fm := certHeadChunkFullMask924Nat subRows
    let eff := Nat.land rowMask fm
    if eff == 0 then 0
    else if eff == fm then 1
    else 2

def irCertHeadMixedChunkDispatch924Expr : U64Expr :=
  let rm := U64Expr.var "row_mask"
  let sub := U64Expr.var "sub_rows"
  let badSub := BoolExpr.or (.eq sub (.lit 0)) (.lt (.lit 64) sub)
  U64Expr.ite badSub (.lit 3) <|
  .letU64 "full_mask"
    (U64Expr.ite (.lt sub (.lit 64))
      (U64Expr.satSub (U64Expr.shlVar (.lit 1) sub) (.lit 1))
      (.lit u64MaxNat)) <|
  .letU64 "eff" (U64Expr.bitAnd rm (.var "full_mask")) <|
  U64Expr.ite (.eq (.var "eff") (.lit 0)) (.lit 0) <|
  U64Expr.ite (.eq (.var "eff") (.var "full_mask")) (.lit 1) (.lit 2)

def irCertHeadMixedChunkDispatch924Fn : FnDecl :=
  { name := "cert_head_mixed_chunk_dispatch_924_ir"
    doc := "Lean v3.0.0+ LowRustIR (#924): chunk dispatch (0=unmasked, 1=uniform_forbid, 2=mixed_rowmask, 3=invalid_fail_closed)."
    params := [("row_mask", .u64), ("sub_rows", .u64)]
    body := .retU64 irCertHeadMixedChunkDispatch924Expr }

/-- #924 Per-row predicate shared identically across all 4 CertHead stages
    (proxy16/proxy64, seed_cutoff, prune_ballot, exact_verify/overflow). -/
def forbidMaskRowActive924Nat (rowMask localRow subRows : Nat) : Bool :=
  decide (localRow < subRows) &&
  decide (subRows ≤ 64) &&
  decide (Nat.land (if localRow < 64 then rowMask / 2 ^ localRow else 0) 1 = 1)

def irForbidMaskRowActive924Expr : BoolExpr :=
  let rm := U64Expr.var "row_mask"
  let row := U64Expr.var "local_row"
  let sub := U64Expr.var "sub_rows"
  BoolExpr.and
    (BoolExpr.and (.lt row sub) (.le sub (.lit 64)))
    (.eq (U64Expr.bitAnd (U64Expr.shrVar rm row) (.lit 1)) (.lit 1))

def irForbidMaskRowActive924Fn : FnDecl :=
  { name := "forbid_mask_row_active_924_ir"
    doc := "Lean v3.0.0+ LowRustIR (#924): exact per-row forbid predicate matching CUDA ((mask >> row) & 1) across all 4 CertHead stages."
    params := [("row_mask", .u64), ("local_row", .u64), ("sub_rows", .u64)]
    body := .retBool irForbidMaskRowActive924Expr }

theorem cert_head_rowmask_boundaries_and_4stage_exact_924 :
    certHeadChunkFullMask924Nat 0 = 0 ∧
    certHeadChunkFullMask924Nat 1 = 1 ∧
    certHeadChunkFullMask924Nat 16 = 65535 ∧
    certHeadChunkFullMask924Nat 32 = 4294967295 ∧
    certHeadChunkFullMask924Nat 63 = 9223372036854775807 ∧
    certHeadChunkFullMask924Nat 64 = u64MaxNat ∧
    certHeadMixedChunkDispatch924Nat 0 64 = 0 ∧
    certHeadMixedChunkDispatch924Nat u64MaxNat 64 = 1 ∧
    certHeadMixedChunkDispatch924Nat 65535 16 = 1 ∧
    certHeadMixedChunkDispatch924Nat (1 * 2 ^ 31 + 1 * 2 ^ 32 + 1 * 2 ^ 63) 64 = 2 ∧
    certHeadMixedChunkDispatch924Nat 0 0 = 3 ∧
    certHeadMixedChunkDispatch924Nat 0 65 = 3 ∧
    forbidMaskRowActive924Nat (1 * 2 ^ 31) 31 64 = true ∧
    forbidMaskRowActive924Nat (1 * 2 ^ 32) 32 64 = true ∧
    forbidMaskRowActive924Nat (1 * 2 ^ 63) 63 64 = true ∧
    forbidMaskRowActive924Nat (1 * 2 ^ 63) 63 63 = false ∧
    -- Split-slot chunking for M = 3, 5, 6, 7 across 64-row boundary
    forbidChunkRowSlotIdx924Nat 64 0 3 = 21 ∧
    forbidChunkRowSlotIdx924Nat 64 2 3 = 22 ∧
    forbidChunkRowSlotIdx924Nat 64 0 5 = 12 ∧
    forbidChunkRowSlotIdx924Nat 64 1 5 = 13 ∧
    forbidChunkRowSlotIdx924Nat 64 0 6 = 10 ∧
    forbidChunkRowSlotIdx924Nat 64 2 6 = 11 ∧
    forbidChunkRowSlotIdx924Nat 64 0 7 = 9 ∧
    forbidChunkRowSlotIdx924Nat 64 6 7 = 10 := by
  decide

/-- #923 Partial suffix hit -> DFlash 2 neural drafter compaction dispatch:
    - `0` = All suffix hit (or empty batch): skip neural draft completely
    - `1` = Full batch `C` neural draft (`U = 1`, `U = C`, `U > maxUCompact`, or fail-closed `U > C`)
    - `2` = Compact `U`-slot neural draft (`2 <= U < C` and `U <= maxUCompact`). -/
def dflash2PartialSuffixDispatch923Nat (cActive uMiss maxUCompact : Nat) : Nat :=
  if cActive == 0 || uMiss == 0 then 0
  else if 2 ≤ uMiss && uMiss < cActive && uMiss ≤ maxUCompact then 2
  else 1

def irDflash2PartialSuffixDispatch923Expr : U64Expr :=
  let c := U64Expr.var "c_active"
  let u := U64Expr.var "u_miss"
  let m := U64Expr.var "max_u_compact"
  let allHit := BoolExpr.or (.eq c (.lit 0)) (.eq u (.lit 0))
  let doCompact := BoolExpr.and
    (BoolExpr.and (.le (.lit 2) u) (.lt u c))
    (.le u m)
  U64Expr.ite allHit (.lit 0) (U64Expr.ite doCompact (.lit 2) (.lit 1))

def irDflash2PartialSuffixDispatch923Fn : FnDecl :=
  { name := "dflash2_partial_suffix_dispatch_923_ir"
    doc := "Lean v3.0.0+ LowRustIR (#923): DFlash 2 partial suffix draft dispatch (0=skip_all_hit, 1=full_C, 2=compact_U)."
    params := [("c_active", .u64), ("u_miss", .u64), ("max_u_compact", .u64)]
    body := .retU64 irDflash2PartialSuffixDispatch923Expr }

theorem ir_dflash2_partial_suffix_dispatch_923_exact
    (cActive uMiss maxUCompact : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "c_active" then cActive
          else if s == "u_miss" then uMiss
          else if s == "max_u_compact" then maxUCompact
          else 0
        boolVal := fun _ => false }
    evalU64 env irDflash2PartialSuffixDispatch923Expr =
      dflash2PartialSuffixDispatch923Nat cActive uMiss maxUCompact := by
  have h1 : ("u_miss" == "c_active") = false := by decide
  have h2 : ("max_u_compact" == "c_active") = false := by decide
  have h3 : ("max_u_compact" == "u_miss") = false := by decide
  have h0 : Nat.min u64MaxNat 0 = 0 := by decide
  have h1m : Nat.min u64MaxNat 1 = 1 := by decide
  have h2m : Nat.min u64MaxNat 2 = 2 := by decide
  simp only [irDflash2PartialSuffixDispatch923Expr, dflash2PartialSuffixDispatch923Nat,
    evalU64, evalBool, beq_self_eq_true, h1, h2, h3, ↓reduceIte, Bool.false_eq_true,
    h0, h1m, h2m]
  by_cases hc0 : cActive = 0
  · simp [hc0]
  · by_cases hu0 : uMiss = 0
    · simp [hc0, hu0]
    · by_cases h2u : 2 ≤ uMiss <;> by_cases huc : uMiss < cActive <;> by_cases hum : uMiss ≤ maxUCompact
        <;> simp [hc0, hu0, h2u, huc, hum]

/-- #923 Compaction index extraction & inverse scatter/gather uniqueness law:
    Filtering `List.range c` by unmatched predicate `isMiss` preserves strict order (hence
    injectivity: no duplicate logical indices, no cross-slot collision) and every compact slot `j`
    maps back to a unique unmatched logical index `< c`. -/
def compactMissIndices923 (isMiss : Nat → Bool) (c : Nat) : List Nat :=
  (List.range c).filter isMiss

theorem compact_miss_indices_923_subset_and_miss (isMiss : Nat → Bool) (c i : Nat)
    (hMem : i ∈ compactMissIndices923 isMiss c) :
    i < c ∧ isMiss i = true := by
  unfold compactMissIndices923 at hMem
  rw [List.mem_filter, List.mem_range] at hMem
  exact hMem

theorem compact_miss_indices_923_nodup (isMiss : Nat → Bool) (c : Nat) :
    (compactMissIndices923 isMiss c).Nodup := by
  unfold compactMissIndices923 List.Nodup
  exact List.Pairwise.filter isMiss List.nodup_range

theorem compact_miss_indices_923_len_le (isMiss : Nat → Bool) (c : Nat) :
    (compactMissIndices923 isMiss c).length ≤ c := by
  unfold compactMissIndices923
  calc (List.filter isMiss (List.range c)).length
      ≤ (List.range c).length := List.length_filter_le isMiss (List.range c)
    _ = c := List.length_range

-- ============================================================================
-- #928: `spec_curvek.rs` `adaptive_burst_k` & `Q4SlotSuffixBank` LowRustIR
-- ============================================================================

/-- Pure match-length-adaptive suffix burst width (`#841` / `#928`), bounded by
    `SPEC_VERIFY_WINDOW - 1 = 15` and `maxBurstK`. -/
def adaptiveSuffixBurstK928Nat
    (matchLen minMatch maxBurstK cSlots maxC : Nat) : Nat :=
  if matchLen < minMatch || cSlots > maxC || maxBurstK == 0 then 0
  else
    let raw :=
      if matchLen ≥ 16 then 15
      else if matchLen ≥ 12 then 12
      else if matchLen ≥ 8 then 8
      else 7
    Nat.min raw (Nat.min maxBurstK 15)

def irAdaptiveSuffixBurstK928Expr : U64Expr :=
  let ml := U64Expr.var "match_len"
  let mm := U64Expr.var "min_match"
  let mb := U64Expr.var "max_burst_k"
  let cs := U64Expr.var "c_slots"
  let mc := U64Expr.var "max_c"
  let reject := BoolExpr.or
    (BoolExpr.or (.lt ml mm) (.lt mc cs))
    (.eq mb (.lit 0))
  let raw :=
    U64Expr.ite (.le (.lit 16) ml) (.lit 15) <|
    U64Expr.ite (.le (.lit 12) ml) (.lit 12) <|
    U64Expr.ite (.le (.lit 8) ml) (.lit 8) (.lit 7)
  let cap := U64Expr.min mb (.lit 15)
  U64Expr.ite reject (.lit 0) (U64Expr.min raw cap)

def irAdaptiveSuffixBurstK928Fn : FnDecl :=
  { name := "adaptive_suffix_burst_k_928_ir"
    doc := "Lean v3.0.0+ LowRustIR (#928): match-length-adaptive suffix burst width bounded by SPEC_VERIFY_WINDOW - 1 = 15."
    params :=
      [ ("match_len", .u64), ("min_match", .u64), ("max_burst_k", .u64)
      , ("c_slots", .u64), ("max_c", .u64) ]
    body := .retU64 irAdaptiveSuffixBurstK928Expr }

theorem adaptive_suffix_burst_k_928_bounded_and_monotone
    (m1 m2 minMatch maxBurstK cSlots maxC : Nat) (hLe : m1 ≤ m2) :
    adaptiveSuffixBurstK928Nat m1 minMatch maxBurstK cSlots maxC ≤ 15 ∧
    adaptiveSuffixBurstK928Nat m1 minMatch maxBurstK cSlots maxC ≤ maxBurstK ∧
    adaptiveSuffixBurstK928Nat m1 minMatch maxBurstK cSlots maxC ≤
      adaptiveSuffixBurstK928Nat m2 minMatch maxBurstK cSlots maxC := by
  unfold adaptiveSuffixBurstK928Nat
  by_cases h1 : (decide (m1 < minMatch) || decide (cSlots > maxC) || maxBurstK == 0) = true
  · simp [h1]
  · have h2 : (decide (m2 < minMatch) || decide (cSlots > maxC) || maxBurstK == 0) = false := by
      simp only [Bool.or_eq_true, decide_eq_true_eq, beq_iff_eq, not_or] at h1
      simp only [Bool.or_eq_false_iff, decide_eq_false_iff_not, beq_eq_false_iff_ne]
      omega
    simp only [h1, h2, ↓reduceIte, Bool.false_eq_true]
    have hRawLe :
        (if m1 ≥ 16 then 15 else if m1 ≥ 12 then 12 else if m1 ≥ 8 then 8 else 7) ≤
        (if m2 ≥ 16 then 15 else if m2 ≥ 12 then 12 else if m2 ≥ 8 then 8 else 7) := by
      by_cases a1 : m1 ≥ 16 <;> by_cases a2 : m1 ≥ 12 <;> by_cases a3 : m1 ≥ 8 <;>
      by_cases b1 : m2 ≥ 16 <;> by_cases b2 : m2 ≥ 12 <;> by_cases b3 : m2 ≥ 8 <;>
        simp [a1, a2, a3, b1, b2, b3] <;> omega
    refine ⟨Nat.le_trans (Nat.min_le_right _ _) (Nat.min_le_right _ _),
            Nat.le_trans (Nat.min_le_right _ _) (Nat.min_le_left _ _),
            Nat.le_min.mpr ⟨Nat.le_trans (Nat.min_le_left _ _) hRawLe, Nat.min_le_right _ _⟩⟩

/-- #928 `Q4SlotSuffixBank::arm` precondition guard (`enabled && slot < 32 && srcPos < anchoredN`). -/
def q4SuffixArmValid928Nat (enabled : Bool) (slot srcPos anchoredN : Nat) : Bool :=
  enabled && decide (slot < 32) && decide (srcPos < anchoredN)

def irQ4SuffixArmValid928Expr : BoolExpr :=
  BoolExpr.and
    (BoolExpr.and (.var "enabled") (.lt (.var "slot") (.lit 32)))
    (.lt (.var "src_pos") (.var "anchored_n"))

def irQ4SuffixArmValid928Fn : FnDecl :=
  { name := "q4_suffix_arm_valid_928_ir"
    doc := "Lean v3.0.0+ LowRustIR (#928): Q4SlotSuffixBank::arm precondition guard (enabled && slot < 32 && src_pos < anchored_n)."
    params := [("enabled", .bool), ("slot", .u64), ("src_pos", .u64), ("anchored_n", .u64)]
    body := .retBool irQ4SuffixArmValid928Expr }

/-- #928 `Q4SlotSuffixBank::peek_continuation` bounds & slice-safety planner:
    Returns `0` on rejection, or packed 64-bit word:
    - bits `0..31`  (32b): `take = min(min(maxK, 4294967295), historyLen - newSrc)` (`1..=historyLen - newSrc`)
    - bits `32..39` (8b) : `delta = (historyLen + 1) - anchoredN` (`1..=32`)
    - bits `40..47` (8b) : `newM = min(matchLen + delta, 64)` (`1..=64`)
    - bit  `48`     (1b) : `1` (valid flag). -/
def q4SuffixPeekBounds928Nat
    (enabled : Bool) (slot srcPos matchLen anchoredN historyLen maxK : Nat) : Nat :=
  let n := satAdd64 historyLen 1
  if !enabled || maxK == 0 || slot ≥ 32 || n ≤ anchoredN then 0
  else
    let delta := n - anchoredN
    if delta > 32 then 0
    else
      let newSrc := satAdd64 srcPos delta
      if newSrc ≥ historyLen then 0
      else
        let avail := historyLen - newSrc
        let take := Nat.min (Nat.min maxK 4294967295) avail
        if take == 0 then 0
        else
          let newM := Nat.min (satAdd64 matchLen delta) 64
          Nat.lor
            (Nat.lor
              (Nat.lor take ((delta * 2 ^ 32) % (u64MaxNat + 1)))
              ((newM * 2 ^ 40) % (u64MaxNat + 1)))
            (1 * 2 ^ 48)

def irQ4SuffixPeekBounds928Expr : U64Expr :=
  let en := BoolExpr.var "enabled"
  let sl := U64Expr.var "slot"
  let sp := U64Expr.var "src_pos"
  let ml := U64Expr.var "match_len"
  let an := U64Expr.var "anchored_n"
  let hl := U64Expr.var "history_len"
  let mk := U64Expr.var "max_k"
  .letU64 "n" (U64Expr.satAdd hl (.lit 1)) <|
  let badPre := BoolExpr.or
    (BoolExpr.or (BoolExpr.not en) (.eq mk (.lit 0)))
    (BoolExpr.or (.le (.lit 32) sl) (.le (.var "n") an))
  U64Expr.ite badPre (.lit 0) <|
  .letU64 "delta" (U64Expr.satSub (.var "n") an) <|
  U64Expr.ite (.lt (.lit 32) (.var "delta")) (.lit 0) <|
  .letU64 "new_src" (U64Expr.satAdd sp (.var "delta")) <|
  U64Expr.ite (.le hl (.var "new_src")) (.lit 0) <|
  .letU64 "avail" (U64Expr.satSub hl (.var "new_src")) <|
  .letU64 "take" (U64Expr.min (U64Expr.min mk (.lit 4294967295)) (.var "avail")) <|
  U64Expr.ite (.eq (.var "take") (.lit 0)) (.lit 0) <|
  .letU64 "new_m" (U64Expr.min (U64Expr.satAdd ml (.var "delta")) (.lit 64)) <|
  U64Expr.bitOr
    (U64Expr.bitOr
      (U64Expr.bitOr (.var "take") (U64Expr.shl (.var "delta") 32))
      (U64Expr.shl (.var "new_m") 40))
    (U64Expr.shl (.lit 1) 48)

def irQ4SuffixPeekBounds928Fn : FnDecl :=
  { name := "q4_suffix_peek_bounds_928_ir"
    doc := "Lean v3.0.0+ LowRustIR (#928): Q4SlotSuffixBank::peek_continuation OOB-safe bounds planner (0=reject; packed take|delta<<32|new_m<<40|1<<48)."
    params :=
      [ ("enabled", .bool), ("slot", .u64), ("src_pos", .u64), ("match_len", .u64)
      , ("anchored_n", .u64), ("history_len", .u64), ("max_k", .u64) ]
    body := .retU64 irQ4SuffixPeekBounds928Expr }

/-- #928 Safety theorem: whenever `q4SuffixPeekBounds928Nat` returns non-zero (valid),
    `0 < delta ≤ 32`, `srcPos + delta < historyLen`, and `srcPos + delta + take ≤ historyLen`
    (guaranteed zero out-of-bounds slice panic on `history[new_src .. new_src + take]`). -/
theorem q4_suffix_peek_bounds_928_oob_safe
    (enabled : Bool) (slot srcPos matchLen anchoredN historyLen maxK : Nat)
    (hHist : historyLen < u64MaxNat)
    (hSrc : srcPos + 32 ≤ u64MaxNat)
    (hValid : q4SuffixPeekBounds928Nat enabled slot srcPos matchLen anchoredN historyLen maxK ≠ 0) :
    let delta := (historyLen + 1) - anchoredN
    let newSrc := srcPos + delta
    let avail := historyLen - newSrc
    let take := Nat.min (Nat.min maxK 4294967295) avail
    enabled = true ∧ slot < 32 ∧ 0 < delta ∧ delta ≤ 32 ∧
    newSrc < historyLen ∧ newSrc + take ≤ historyLen := by
  unfold q4SuffixPeekBounds928Nat at hValid
  have hSatN : satAdd64 historyLen 1 = historyLen + 1 := by
    unfold satAdd64; exact Nat.min_eq_right (by omega)
  rw [hSatN] at hValid
  dsimp only at hValid ⊢
  by_cases hPre : (!enabled || maxK == 0 || decide (slot ≥ 32) || decide (historyLen + 1 ≤ anchoredN)) = true
  · simp [hPre] at hValid
  · simp only [hPre] at hValid
    by_cases hDelta : (historyLen + 1) - anchoredN > 32
    · simp [hDelta] at hValid
    · simp only [hDelta, ↓reduceIte] at hValid
      have hSatSrc : satAdd64 srcPos ((historyLen + 1) - anchoredN) =
          srcPos + ((historyLen + 1) - anchoredN) := by
        unfold satAdd64; exact Nat.min_eq_right (by omega)
      rw [hSatSrc] at hValid
      by_cases hNewSrc : srcPos + ((historyLen + 1) - anchoredN) ≥ historyLen
      · simp [hNewSrc] at hValid
      · have hEn : enabled = true := by
          cases enabled
          · simp at hPre
          · rfl
        have hPreF : (!enabled || maxK == 0 || decide (slot ≥ 32) || decide (historyLen + 1 ≤ anchoredN)) = false :=
          Bool.eq_false_iff.mpr hPre
        simp only [Bool.or_eq_false_iff, Bool.not_eq_false', beq_eq_false_iff_ne, decide_eq_false_iff_not] at hPreF
        have hSl : slot < 32 := by omega
        have hGt : anchoredN < historyLen + 1 := by omega
        have hNewLt : srcPos + ((historyLen + 1) - anchoredN) < historyLen := by omega
        have hTakeLe : Nat.min (Nat.min maxK 4294967295) (historyLen - (srcPos + ((historyLen + 1) - anchoredN)))
            ≤ historyLen - (srcPos + ((historyLen + 1) - anchoredN)) := Nat.min_le_right _ _
        refine ⟨hEn, hSl, by omega, by omega, hNewLt, by omega⟩

/-- Concrete boundary verification for `#928` planted faults (`delta=33`, `srcPos >= anchoredN`,
    `newSrc >= historyLen`, `matchLen < minMatch`). -/
theorem q4_suffix_928_planted_faults_rejected :
    q4SuffixArmValid928Nat true 0 10 20 = true ∧
    q4SuffixArmValid928Nat true 0 20 20 = false ∧
    q4SuffixArmValid928Nat true 32 10 20 = false ∧
    q4SuffixArmValid928Nat false 0 10 20 = false ∧
    q4SuffixPeekBounds928Nat true 0 10 4 20 52 7 = 0 ∧
    q4SuffixPeekBounds928Nat true 0 45 4 20 50 7 = 0 ∧
    q4SuffixPeekBounds928Nat true 0 10 4 20 23 7 ≠ 0 ∧
    adaptiveSuffixBurstK928Nat 3 4 15 1 32 = 0 ∧
    adaptiveSuffixBurstK928Nat 16 4 15 1 32 = 15 := by
  decide

-- ============================================================================
-- #935: Universal `ir_*_exact` Equivalence Proofs for ALL 13 Remaining
-- Layer 2 `LowRustIR` Functions (27/27 = 100% Layer 1 <-> Layer 2 Coverage)
-- ============================================================================

private theorem eval_irSm120CarveoutKiB_any (env : Env) (e : U64Expr) :
    evalU64 env (irSm120CarveoutKiB e) = sm120CarveoutKiBTotal (evalU64 env e) := by
  unfold irSm120CarveoutKiB sm120CarveoutKiBTotal
  have h0 : Nat.min u64MaxNat 0 = 0 := by decide
  have h8 : Nat.min u64MaxNat 8 = 8 := by decide
  have h16 : Nat.min u64MaxNat 16 = 16 := by decide
  have h32 : Nat.min u64MaxNat 32 = 32 := by decide
  have h64 : Nat.min u64MaxNat 64 = 64 := by decide
  have h100 : Nat.min u64MaxNat 100 = 100 := by decide
  have h129 : Nat.min u64MaxNat 129 = 129 := by decide
  have h8k : Nat.min u64MaxNat (8 * 1024) = 8 * 1024 := by decide
  have h16k : Nat.min u64MaxNat (16 * 1024) = 16 * 1024 := by decide
  have h32k : Nat.min u64MaxNat (32 * 1024) = 32 * 1024 := by decide
  have h64k : Nat.min u64MaxNat (64 * 1024) = 64 * 1024 := by decide
  have h100k : Nat.min u64MaxNat (100 * 1024) = 100 * 1024 := by decide
  simp only [evalU64, evalBool, h0, h8, h16, h32, h64, h100, h129, h8k, h16k, h32k, h64k, h100k]
  by_cases c0 : evalU64 env e = 0
  · simp [c0]
  · by_cases c8 : evalU64 env e ≤ 8 * 1024
    · simp [c0, c8]
    · by_cases c16 : evalU64 env e ≤ 16 * 1024
      · simp [c0, c8, c16]
      · by_cases c32 : evalU64 env e ≤ 32 * 1024
        · simp [c0, c8, c16, c32]
        · by_cases c64 : evalU64 env e ≤ 64 * 1024
          · simp [c0, c8, c16, c32, c64]
          · by_cases c100 : evalU64 env e ≤ 100 * 1024 <;> simp [c0, c8, c16, c32, c64, c100]

/-- 1 & 2 (#935): Universal exactness for `check_rtx_pro_5000_kernel_ir` and `check_rtx_pro_4500_kernel_ir`. -/
theorem ir_check_kernel_on_profile_exact
    (prof : GpuHardwareProfile)
    (hWarpPos : prof.warpSize > 0)
    (hRegGranPos : prof.regAllocGranularity > 0)
    (hWarpLe : prof.warpSize ≤ u64MaxNat)
    (hRegGranLe : prof.regAllocGranularity ≤ u64MaxNat)
    (hSysLe : prof.sysReservedSmemPerCtaBytes ≤ u64MaxNat)
    (hCombLe : prof.combinedL1SmemKiB ≤ u64MaxNat)
    (hMaxThLe : prof.maxThreadsPerCta ≤ u64MaxNat)
    (hMaxCtaLe : prof.maxCtasPerSm ≤ u64MaxNat)
    (hMaxRegLe : prof.maxRegsPerThread ≤ u64MaxNat)
    (hMaxOptLe : prof.maxOptInSmemPerCtaBytes ≤ u64MaxNat)
    (hMaxWLe : prof.maxWarpsPerSm ≤ u64MaxNat)
    (hRegsSmLe : prof.regsPerSm ≤ u64MaxNat)
    (threads rawRegs userSmem alignPad ctas cluster minL1 : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "threads_per_cta" then threads
          else if s == "raw_regs" then rawRegs
          else if s == "user_smem" then userSmem
          else if s == "align_pad" then alignPad
          else if s == "ctas_per_sm" then ctas
          else if s == "cluster_ctas" then cluster
          else if s == "min_l1_kib" then minL1
          else 0
        boolVal := fun _ => false }
    evalBool env (irCheckKernelOnProfileExpr prof) =
      checkKernelOnProfile prof threads rawRegs userSmem alignPad ctas cluster minL1 := by
  have hWNe0 : (prof.warpSize == 0) = false := by
    simp only [beq_eq_false_iff_ne]; omega
  have hRGNe0 : (prof.regAllocGranularity == 0) = false := by
    simp only [beq_eq_false_iff_ne]; omega
  have h0 : Nat.min u64MaxNat 0 = 0 := by decide
  have h1 : Nat.min u64MaxNat 1 = 1 := by decide
  have h2 : Nat.min u64MaxNat 2 = 2 := by decide
  simp only [irCheckKernelOnProfileExpr, checkKernelOnProfile, roundUp64, hRGNe0,
    evalBool, evalU64, Env.bindU64, eval_irSm120CarveoutKiB_any,
    Nat.min_eq_right hWarpLe, Nat.min_eq_right hRegGranLe, Nat.min_eq_right hSysLe,
    Nat.min_eq_right hCombLe, Nat.min_eq_right hMaxThLe, Nat.min_eq_right hMaxCtaLe,
    Nat.min_eq_right hMaxRegLe, Nat.min_eq_right hMaxOptLe, Nat.min_eq_right hMaxWLe,
    Nat.min_eq_right hRegsSmLe, h0, h1, h2, hWNe0, Bool.false_eq_true, ↓reduceIte,
    Bool.and_assoc]
  rfl

theorem ir_check_rtx_pro_5000_kernel_exact
    (threads rawRegs userSmem alignPad ctas cluster minL1 : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "threads_per_cta" then threads
          else if s == "raw_regs" then rawRegs
          else if s == "user_smem" then userSmem
          else if s == "align_pad" then alignPad
          else if s == "ctas_per_sm" then ctas
          else if s == "cluster_ctas" then cluster
          else if s == "min_l1_kib" then minL1
          else 0
        boolVal := fun _ => false }
    evalBool env (irCheckKernelOnProfileExpr rtxPro5000Cc120Drv13020) =
      checkKernelOnProfile rtxPro5000Cc120Drv13020 threads rawRegs userSmem alignPad ctas cluster minL1 :=
  ir_check_kernel_on_profile_exact rtxPro5000Cc120Drv13020
    (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
    (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
    threads rawRegs userSmem alignPad ctas cluster minL1

theorem ir_check_rtx_pro_4500_kernel_exact
    (threads rawRegs userSmem alignPad ctas cluster minL1 : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "threads_per_cta" then threads
          else if s == "raw_regs" then rawRegs
          else if s == "user_smem" then userSmem
          else if s == "align_pad" then alignPad
          else if s == "ctas_per_sm" then ctas
          else if s == "cluster_ctas" then cluster
          else if s == "min_l1_kib" then minL1
          else 0
        boolVal := fun _ => false }
    evalBool env (irCheckKernelOnProfileExpr rtxPro4500Cc120Drv13020) =
      checkKernelOnProfile rtxPro4500Cc120Drv13020 threads rawRegs userSmem alignPad ctas cluster minL1 :=
  ir_check_kernel_on_profile_exact rtxPro4500Cc120Drv13020
    (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
    (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
    threads rawRegs userSmem alignPad ctas cluster minL1

/-- 3 (#935): Universal exactness for `plan_prefill_i8_gemm_packed_ir`. -/
theorem ir_plan_prefill_i8_gemm_exact (rows tokens minTokens128 : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "rows" then rows
          else if s == "tokens" then tokens
          else if s == "min_tokens_128" then minTokens128
          else 0
        boolVal := fun _ => false }
    evalU64 env irPlanPrefillI8GemmExpr = packPrefillI8GemmPlan rows tokens minTokens128 := by
  have h0 : Nat.min u64MaxNat 0 = 0 := by decide
  have h1 : Nat.min u64MaxNat 1 = 1 := by decide
  have h2 : Nat.min u64MaxNat 2 = 2 := by decide
  have h64 : Nat.min u64MaxNat 64 = 64 := by decide
  have h128 : Nat.min u64MaxNat 128 = 128 := by decide
  have h256 : Nat.min u64MaxNat 256 = 256 := by decide
  have h512 : Nat.min u64MaxNat 512 = 512 := by decide
  have h65535 : Nat.min u64MaxNat 65535 = 65535 := by decide
  simp [irPlanPrefillI8GemmExpr, packPrefillI8GemmPlan, evalU64, evalBool, Env.bindU64,
    h0, h1, h2, h64, h128, h256, h512, h65535]
  by_cases hu : minTokens128 ≤ tokens
  · simp [hu]
    by_cases hr : rows = 0
    · simp [hr]
    · by_cases ht : tokens = 0
      · simp [hr, ht]
      · by_cases hgx : ceilDivTotal rows 128 ≤ 65535
        · by_cases hgy : ceilDivTotal tokens 128 ≤ 65535
          · have hgyM : ceilDivTotal tokens 128 * 2 ^ 16 % (u64MaxNat + 1) = ceilDivTotal tokens 128 * 2 ^ 16 :=
              Nat.mod_eq_of_lt (by unfold u64MaxNat; omega)
            have h512M : 512 * 2 ^ 32 % (u64MaxNat + 1) = 512 * 2 ^ 32 := by decide
            have h1M : 1 * 2 ^ 48 % (u64MaxNat + 1) = 1 * 2 ^ 48 := by decide
            have h1M56 : 1 * 2 ^ 56 % (u64MaxNat + 1) = 1 * 2 ^ 56 := by decide
            have hrp : 0 < rows := by omega
            have htp : 0 < tokens := by omega
            have hgxF : ¬(ceilDivTotal rows 128 > 65535) := by omega
            have hgyF : ¬(ceilDivTotal tokens 128 > 65535) := by omega
            simp [hr, ht, hrp, htp, hgx, hgy, hgxF, hgyF, hgyM, h512M, h1M, h1M56]
          · have hgyG : ceilDivTotal tokens 128 > 65535 := by omega
            simp [hr, ht, hgx, hgy, hgyG]
        · have hgxG : ceilDivTotal rows 128 > 65535 := by omega
          simp [hr, ht, hgx, hgxG]
  · simp [hu]
    by_cases hr : rows = 0
    · simp [hr]
    · by_cases ht : tokens = 0
      · simp [hr, ht]
      · by_cases hgx : ceilDivTotal rows 128 ≤ 65535
        · by_cases hgy : ceilDivTotal tokens 64 ≤ 65535
          · have hgyM : ceilDivTotal tokens 64 * 2 ^ 16 % (u64MaxNat + 1) = ceilDivTotal tokens 64 * 2 ^ 16 :=
              Nat.mod_eq_of_lt (by unfold u64MaxNat; omega)
            have h256M : 256 * 2 ^ 32 % (u64MaxNat + 1) = 256 * 2 ^ 32 := by decide
            have h2M : 2 * 2 ^ 48 % (u64MaxNat + 1) = 2 * 2 ^ 48 := by decide
            have hrp : 0 < rows := by omega
            have htp : 0 < tokens := by omega
            have hgxF : ¬(ceilDivTotal rows 128 > 65535) := by omega
            have hgyF : ¬(ceilDivTotal tokens 64 > 65535) := by omega
            simp [hr, ht, hrp, htp, hgx, hgy, hgxF, hgyF, hgyM, h256M, h2M]
          · have hgyG : ceilDivTotal tokens 64 > 65535 := by omega
            simp [hr, ht, hgx, hgy, hgyG]
        · have hgxG : ceilDivTotal rows 128 > 65535 := by omega
          simp [hr, ht, hgx, hgxG]

/-- 4 (#935): Universal exactness for `check_hybrid_state_pool_ir` over all non-overflowing 64-bit inputs. -/
theorem ir_check_hybrid_state_pool_exact
    (maxSlots specWin maxBatch kvAlign swaWin swaRing recSlots margin : Nat)
    (hSwa : swaWin + maxBatch ≤ u64MaxNat)
    (hSpec1 : 1 + specWin ≤ u64MaxNat)
    (hRec : maxSlots * (1 + specWin) ≤ u64MaxNat)
    (hMarg100 : 100 + margin ≤ u64MaxNat)
    (hMarg8 : 8 * (100 + margin) ≤ u64MaxNat)
    (hSpec100 : specWin * 100 ≤ u64MaxNat) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "max_concurrent_slots" then maxSlots
          else if s == "spec_verify_window" then specWin
          else if s == "max_batch_rows" then maxBatch
          else if s == "kv_block_align_tokens" then kvAlign
          else if s == "swa_window_tokens" then swaWin
          else if s == "swa_ring_capacity_tokens" then swaRing
          else if s == "recurrent_state_slots" then recSlots
          else if s == "suffix_margin_percent" then margin
          else 0
        boolVal := fun _ => false }
    evalBool env irCheckHybridStatePoolExpr =
      checkHybridStatePoolPolicy maxSlots specWin maxBatch kvAlign swaWin swaRing recSlots margin := by
  have h0 : Nat.min u64MaxNat 0 = 0 := by decide
  have h1 : Nat.min u64MaxNat 1 = 1 := by decide
  have h8 : Nat.min u64MaxNat 8 = 8 := by decide
  have h16 : Nat.min u64MaxNat 16 = 16 := by decide
  have h64 : Nat.min u64MaxNat 64 = 64 := by decide
  have h100 : Nat.min u64MaxNat 100 = 100 := by decide
  have hSwaSat : satAdd64 swaWin maxBatch = swaWin + maxBatch := by
    unfold satAdd64; exact Nat.min_eq_right hSwa
  have hSpec1Sat : satAdd64 1 specWin = 1 + specWin := by
    unfold satAdd64; exact Nat.min_eq_right hSpec1
  have hRecSat : satMul64 maxSlots (1 + specWin) = maxSlots * (1 + specWin) := by
    unfold satMul64; exact Nat.min_eq_right hRec
  have hMarg100Sat : satAdd64 100 margin = 100 + margin := by
    unfold satAdd64; exact Nat.min_eq_right hMarg100
  have hMarg8Sat : satMul64 8 (100 + margin) = 8 * (100 + margin) := by
    unfold satMul64; exact Nat.min_eq_right hMarg8
  have hSpec100Sat : satMul64 specWin 100 = specWin * 100 := by
    unfold satMul64; exact Nat.min_eq_right hSpec100
  simp [irCheckHybridStatePoolExpr, checkHybridStatePoolPolicy, evalBool, evalU64,
    h0, h1, h8, h16, h64, h100, hSwaSat, hSpec1Sat, hRecSat, hMarg100Sat, hMarg8Sat, hSpec100Sat,
    Bool.and_assoc]
  by_cases hk64 : kvAlign = 64
  · subst hk64; simp
  · simp [hk64]

private theorem nat_min_eq_zero_iff (a b : Nat) (ha : a ≠ 0) :
    Nat.min a b = 0 ↔ b = 0 := by
  by_cases h : a ≤ b
  · simp [h, ha]; omega
  · simp [Nat.min_def, h]

/-- 5 (#935): Universal exactness for `plan_q4_nvfp4_streamk_packed_ir`. -/
theorem ir_plan_q4_nvfp4_streamk_exact (m nTot smCount : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "m" then m
          else if s == "n_tot" then nTot
          else if s == "sm_count" then smCount
          else 0
        boolVal := fun _ => false }
    evalU64 env irPlanQ4Nvfp4StreamKExpr = packQ4Nvfp4StreamKPlan m nTot smCount := by
  have h0 : Nat.min u64MaxNat 0 = 0 := by decide
  have h1 : Nat.min u64MaxNat 1 = 1 := by decide
  have h128 : Nat.min u64MaxNat 128 = 128 := by decide
  have h256 : Nat.min u64MaxNat 256 = 256 := by decide
  have h55296 : Nat.min u64MaxNat 55296 = 55296 := by decide
  have h65535 : Nat.min u64MaxNat 65535 = 65535 := by decide
  have h256M : 256 * 2 ^ 16 % (u64MaxNat + 1) = 256 * 2 ^ 16 := by decide
  have h55296M : 55296 * 2 ^ 32 % (u64MaxNat + 1) = 55296 * 2 ^ 32 := by decide
  have h1M48 : 1 * 2 ^ 48 % (u64MaxNat + 1) = 1 * 2 ^ 48 := by decide
  simp [irPlanQ4Nvfp4StreamKExpr, packQ4Nvfp4StreamKPlan, evalU64, evalBool, Env.bindU64,
    h0, h1, h128, h256, h55296, h65535, h256M, h55296M, h1M48]
  by_cases hm : m = 0
  · simp [hm]
  · by_cases hn : nTot = 0
    · simp [hm, hn]
    · by_cases hmod : nTot % 128 = 0
      · by_cases hsm0 : smCount = 0
        · simp [hm, hn, hmod, hsm0]
        · by_cases hsmMax : smCount ≤ 65535
          · by_cases hgx0 : Nat.min smCount (satMul64 (ceilDivTotal m 128) (nTot / 128)) = 0
            · have hMn0 : satMul64 (ceilDivTotal m 128) (nTot / 128) = 0 :=
                (nat_min_eq_zero_iff smCount _ hsm0).mp hgx0
              simp [hm, hn, hmod, hsm0, hsmMax, hMn0]
            · have hMnNe : satMul64 (ceilDivTotal m 128) (nTot / 128) ≠ 0 := by
                intro h0
                exact hgx0 ((nat_min_eq_zero_iff smCount _ hsm0).mpr h0)
              have hgxMax : Nat.min smCount (satMul64 (ceilDivTotal m 128) (nTot / 128)) ≤ 65535 :=
                Nat.le_trans (Nat.min_le_left _ _) hsmMax
              have hmp : 0 < m := by omega
              have hnp : 0 < nTot := by omega
              have hsmp : 0 < smCount := by omega
              have hgxp : 0 < Nat.min smCount (satMul64 (ceilDivTotal m 128) (nTot / 128)) := by omega
              have hsmF : ¬(smCount > 65535) := by omega
              have hgxF : ¬(Nat.min smCount (satMul64 (ceilDivTotal m 128) (nTot / 128)) > 65535) := by omega
              simp [hm, hn, hmod, hsm0, hsmMax, hMnNe, hgxMax, hmp, hnp, hsmp, hgxp, hsmF, hgxF]
          · have hsmG : smCount > 65535 := by omega
            simp [hm, hn, hmod, hsm0, hsmMax, hsmG]
      · simp [hm, hn, hmod]

/-- 6 (#935): Universal exactness for `plan_q4_bf16_tc_packed_ir`. -/
theorem ir_plan_q4_bf16_tc_exact (m n minTiles128x128 : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "m" then m
          else if s == "n" then n
          else if s == "min_tiles_128x128" then minTiles128x128
          else 0
        boolVal := fun _ => false }
    evalU64 env irPlanQ4Bf16TcExpr = packQ4Bf16TcPlan m n minTiles128x128 := by
  have h0 : Nat.min u64MaxNat 0 = 0 := by decide
  have h1 : Nat.min u64MaxNat 1 = 1 := by decide
  have h2 : Nat.min u64MaxNat 2 = 2 := by decide
  have h64 : Nat.min u64MaxNat 64 = 64 := by decide
  have h96 : Nat.min u64MaxNat 96 = 96 := by decide
  have h128 : Nat.min u64MaxNat 128 = 128 := by decide
  have h256 : Nat.min u64MaxNat 256 = 256 := by decide
  have h65535 : Nat.min u64MaxNat 65535 = 65535 := by decide
  simp [irPlanQ4Bf16TcExpr, packQ4Bf16TcPlan, evalU64, evalBool, Env.bindU64,
    h0, h1, h2, h64, h96, h128, h256, h65535]
  by_cases hu : 96 ≤ m ∧ minTiles128x128 ≤ satMul64 (n / 128) (ceilDivTotal m 128)
  · simp [hu.1, hu.2]
    have h256M : 256 * 2 ^ 32 % (u64MaxNat + 1) = 256 * 2 ^ 32 := by decide
    have h1M48 : 1 * 2 ^ 48 % (u64MaxNat + 1) = 1 * 2 ^ 48 := by decide
    by_cases hm : m = 0
    · simp [hm]
    · by_cases hn : n = 0
      · simp [hm, hn]
      · by_cases hmod : n % 128 = 0
        · by_cases hgx0 : n / 128 = 0
          · have hlt128 : n < 128 := by omega
            have hge128 : ¬(128 ≤ n) := by omega
            simp [hm, hn, hmod, hgx0, hlt128, hge128]
          · have hge128 : 128 ≤ n := by omega
            have hlt128 : ¬(n < 128) := by omega
            by_cases hgxMax : n / 128 ≤ 65535
            · by_cases hgy0 : ceilDivTotal m 128 = 0
              · simp [hm, hn, hmod, hge128, hlt128, hgxMax, hgy0]
              · by_cases hgyMax : ceilDivTotal m 128 ≤ 65535
                · have hgyM : ceilDivTotal m 128 * 2 ^ 16 % (u64MaxNat + 1) = ceilDivTotal m 128 * 2 ^ 16 :=
                    Nat.mod_eq_of_lt (by unfold u64MaxNat; omega)
                  have hmp : 0 < m := by omega
                  have hnp : 0 < n := by omega
                  have hgyp : 0 < ceilDivTotal m 128 := by omega
                  have hgxF : ¬(n / 128 > 65535) := by omega
                  have hgyF : ¬(ceilDivTotal m 128 > 65535) := by omega
                  simp [hm, hn, hmod, hge128, hlt128, hgxMax, hgy0, hgyMax, hmp, hnp, hgyp, hgxF, hgyF, hgyM, h256M, h1M48]
                · have hgyG : ceilDivTotal m 128 > 65535 := by omega
                  simp [hm, hn, hmod, hge128, hlt128, hgxMax, hgy0, hgyMax, hgyG]
            · have hgxG : n / 128 > 65535 := by omega
              simp [hm, hn, hmod, hge128, hlt128, hgxMax, hgxG]
        · simp [hm, hn, hmod]
  · have hnot : ¬(96 ≤ m ∧ minTiles128x128 ≤ satMul64 (n / 128) (ceilDivTotal m 128)) := hu
    simp [hnot]
    have h128M : 128 * 2 ^ 32 % (u64MaxNat + 1) = 128 * 2 ^ 32 := by decide
    have h2M48 : 2 * 2 ^ 48 % (u64MaxNat + 1) = 2 * 2 ^ 48 := by decide
    by_cases hm : m = 0
    · simp [hm]
    · by_cases hn : n = 0
      · simp [hm, hn]
      · by_cases hmod : n % 128 = 0
        · by_cases hgx0 : n / 128 = 0
          · have hlt128 : n < 128 := by omega
            have hge128 : ¬(128 ≤ n) := by omega
            simp [hm, hn, hmod, hgx0, hlt128, hge128]
          · have hge128 : 128 ≤ n := by omega
            have hlt128 : ¬(n < 128) := by omega
            by_cases hgxMax : n / 128 ≤ 65535
            · by_cases hgy0 : ceilDivTotal m 64 = 0
              · simp [hm, hn, hmod, hge128, hlt128, hgxMax, hgy0]
              · by_cases hgyMax : ceilDivTotal m 64 ≤ 65535
                · have hgyM : ceilDivTotal m 64 * 2 ^ 16 % (u64MaxNat + 1) = ceilDivTotal m 64 * 2 ^ 16 :=
                    Nat.mod_eq_of_lt (by unfold u64MaxNat; omega)
                  have hmp : 0 < m := by omega
                  have hnp : 0 < n := by omega
                  have hgyp : 0 < ceilDivTotal m 64 := by omega
                  have hgxF : ¬(n / 128 > 65535) := by omega
                  have hgyF : ¬(ceilDivTotal m 64 > 65535) := by omega
                  simp [hm, hn, hmod, hge128, hlt128, hgxMax, hgy0, hgyMax, hmp, hnp, hgyp, hgxF, hgyF, hgyM, h128M, h2M48]
                · have hgyG : ceilDivTotal m 64 > 65535 := by omega
                  simp [hm, hn, hmod, hge128, hlt128, hgxMax, hgy0, hgyMax, hgyG]
            · have hgxG : n / 128 > 65535 := by omega
              simp [hm, hn, hmod, hge128, hlt128, hgxMax, hgxG]
        · simp [hm, hn, hmod]

/-- 7 (#935): Universal exactness for `plan_q4_w8a8_fp8_streamk_packed_ir`. -/
theorem ir_plan_q4_w8a8_fp8_streamk_exact (m nTot splitK smCount : Nat) (isFp8 : Bool) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "m" then m
          else if s == "n_tot" then nTot
          else if s == "split_k" then splitK
          else if s == "sm_count" then smCount
          else 0
        boolVal := fun s => if s == "is_fp8" then isFp8 else false }
    evalU64 env irPlanQ4W8A8Fp8StreamKExpr = packQ4W8A8Fp8StreamKPlan m nTot splitK smCount isFp8 := by
  have h0 : Nat.min u64MaxNat 0 = 0 := by decide
  have h1 : Nat.min u64MaxNat 1 = 1 := by decide
  have h2 : Nat.min u64MaxNat 2 = 2 := by decide
  have h128 : Nat.min u64MaxNat 128 = 128 := by decide
  have h256 : Nat.min u64MaxNat 256 = 256 := by decide
  have h65535 : Nat.min u64MaxNat 65535 = 65535 := by decide
  have h256M : 256 * 2 ^ 32 % (u64MaxNat + 1) = 256 * 2 ^ 32 := by decide
  have h1M56 : 1 * 2 ^ 56 % (u64MaxNat + 1) = 1 * 2 ^ 56 := by decide
  have h1M48 : 1 * 2 ^ 48 % (u64MaxNat + 1) = 1 * 2 ^ 48 := by decide
  have h2M48 : 2 * 2 ^ 48 % (u64MaxNat + 1) = 2 * 2 ^ 48 := by decide
  simp [irPlanQ4W8A8Fp8StreamKExpr, packQ4W8A8Fp8StreamKPlan, evalU64, evalBool, Env.bindU64,
    h0, h1, h2, h128, h256, h65535, h256M, h1M56]
  by_cases hm : m = 0
  · simp [hm]
  · by_cases hn : nTot = 0
    · simp [hm, hn]
    · by_cases hmod : nTot % 128 = 0
      · by_cases hsm0 : smCount = 0
        · simp [hm, hn, hmod, hsm0]
        · by_cases hsmMax : smCount ≤ 65535
          · by_cases hsk : Nat.max splitK 1 ≤ 65535
            · by_cases hgx0 : Nat.min smCount (satMul64 (Nat.max splitK 1) (satMul64 (ceilDivTotal m 128) (nTot / 128))) = 0
              · have hTot0 : satMul64 (Nat.max splitK 1) (satMul64 (ceilDivTotal m 128) (nTot / 128)) = 0 :=
                  (nat_min_eq_zero_iff smCount _ hsm0).mp hgx0
                simp [hm, hn, hmod, hsm0, hsmMax, hsk, hTot0]
              · have hTotNe : satMul64 (Nat.max splitK 1) (satMul64 (ceilDivTotal m 128) (nTot / 128)) ≠ 0 := by
                  intro h0
                  exact hgx0 ((nat_min_eq_zero_iff smCount _ hsm0).mpr h0)
                have hgxMax : Nat.min smCount (satMul64 (Nat.max splitK 1) (satMul64 (ceilDivTotal m 128) (nTot / 128))) ≤ 65535 :=
                  Nat.le_trans (Nat.min_le_left _ _) hsmMax
                have hskM : Nat.max splitK 1 * 2 ^ 16 % (u64MaxNat + 1) = Nat.max splitK 1 * 2 ^ 16 :=
                  Nat.mod_eq_of_lt (by unfold u64MaxNat; omega)
                have hmp : 0 < m := by omega
                have hnp : 0 < nTot := by omega
                have hsmp : 0 < smCount := by omega
                have hgxp : 0 < Nat.min smCount (satMul64 (Nat.max splitK 1) (satMul64 (ceilDivTotal m 128) (nTot / 128))) := by omega
                have hsmF : ¬(smCount > 65535) := by omega
                have hskF : ¬(Nat.max splitK 1 > 65535) := by omega
                have hgxF : ¬(Nat.min smCount (satMul64 (Nat.max splitK 1) (satMul64 (ceilDivTotal m 128) (nTot / 128))) > 65535) := by omega
                cases isFp8 <;>
                  simp [hm, hn, hmod, hsm0, hsmMax, hsk, hTotNe, hgxMax, hmp, hnp, hsmp, hgxp, hsmF, hskF, hgxF,
                    hskM, h1M48, h2M48]
            · have hskG : Nat.max splitK 1 > 65535 := by omega
              simp [hm, hn, hmod, hsm0, hsmMax, hsk, hskG]
          · have hsmG : smCount > 65535 := by omega
            simp [hm, hn, hmod, hsm0, hsmMax, hsmG]
      · simp [hm, hn, hmod]

/-- 8 (#935): Universal exactness for `plan_q4_qsa_flash_attn_packed_ir`. -/
theorem ir_plan_q4_qsa_flash_attn_exact (bTokens : Nat) :
    let env : Env :=
      { u64Val := fun s => if s == "b_tokens" then bTokens else 0
        boolVal := fun _ => false }
    evalU64 env irPlanQ4QsaFlashAttnExpr = packQ4QsaFlashAttnPlan bTokens := by
  have h0 : Nat.min u64MaxNat 0 = 0 := by decide
  have h2 : Nat.min u64MaxNat 2 = 2 := by decide
  have h4 : Nat.min u64MaxNat 4 = 4 := by decide
  have h256 : Nat.min u64MaxNat 256 = 256 := by decide
  have h65535 : Nat.min u64MaxNat 65535 = 65535 := by decide
  have h256M : 256 * 2 ^ 32 % (u64MaxNat + 1) = 256 * 2 ^ 32 := by decide
  simp [irPlanQ4QsaFlashAttnExpr, packQ4QsaFlashAttnPlan, evalU64, evalBool, Env.bindU64,
    h0, h2, h4, h256, h65535, h256M]
  by_cases hb : bTokens = 0
  · simp [hb]
  · by_cases hgy : ceilDivTotal bTokens 4 ≤ 65535
    · have hgyM : ceilDivTotal bTokens 4 * 2 ^ 16 % (u64MaxNat + 1) = ceilDivTotal bTokens 4 * 2 ^ 16 :=
        Nat.mod_eq_of_lt (by unfold u64MaxNat; omega)
      have hbp : 0 < bTokens := by omega
      have hgyF : ¬(ceilDivTotal bTokens 4 > 65535) := by omega
      simp [hb, hgy, hbp, hgyF, hgyM]
    · have hgyG : ceilDivTotal bTokens 4 > 65535 := by omega
      simp [hb, hgy, hgyG]

/-- 9 (#935): Universal exactness for `cert_head_mixed_chunk_dispatch_924_ir`. -/
theorem ir_cert_head_mixed_chunk_dispatch_924_exact (rowMask subRows : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "row_mask" then rowMask
          else if s == "sub_rows" then subRows
          else 0
        boolVal := fun _ => false }
    evalU64 env irCertHeadMixedChunkDispatch924Expr =
      certHeadMixedChunkDispatch924Nat rowMask subRows := by
  have h0 : Nat.min u64MaxNat 0 = 0 := by decide
  have h1 : Nat.min u64MaxNat 1 = 1 := by decide
  have h2 : Nat.min u64MaxNat 2 = 2 := by decide
  have h3 : Nat.min u64MaxNat 3 = 3 := by decide
  have h64 : Nat.min u64MaxNat 64 = 64 := by decide
  have hMax : Nat.min u64MaxNat u64MaxNat = u64MaxNat := Nat.min_self _
  simp [irCertHeadMixedChunkDispatch924Expr, certHeadMixedChunkDispatch924Nat,
    certHeadChunkFullMask924Nat, evalU64, evalBool, Env.bindU64,
    h0, h1, h2, h3, h64, hMax]
  by_cases hs0 : subRows = 0
  · simp [hs0]
  · by_cases hs64 : 64 < subRows
    · simp [hs0, hs64]
    · by_cases hlt : subRows < 64
      · simp [hs0, hs64, hlt]
      · simp [hs0, hs64, hlt]

/-- 10 (#935): Universal exactness for `forbid_mask_row_active_924_ir`. -/
theorem ir_forbid_mask_row_active_924_exact (rowMask localRow subRows : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "row_mask" then rowMask
          else if s == "local_row" then localRow
          else if s == "sub_rows" then subRows
          else 0
        boolVal := fun _ => false }
    evalBool env irForbidMaskRowActive924Expr =
      forbidMaskRowActive924Nat rowMask localRow subRows := by
  have h1 : Nat.min u64MaxNat 1 = 1 := by decide
  have h64 : Nat.min u64MaxNat 64 = 64 := by decide
  simp [irForbidMaskRowActive924Expr, forbidMaskRowActive924Nat, evalBool, evalU64, h1, h64]

/-- 11 (#935): Universal exactness for `adaptive_suffix_burst_k_928_ir`. -/
theorem ir_adaptive_suffix_burst_k_928_exact
    (matchLen minMatch maxBurstK cSlots maxC : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "match_len" then matchLen
          else if s == "min_match" then minMatch
          else if s == "max_burst_k" then maxBurstK
          else if s == "c_slots" then cSlots
          else if s == "max_c" then maxC
          else 0
        boolVal := fun _ => false }
    evalU64 env irAdaptiveSuffixBurstK928Expr =
      adaptiveSuffixBurstK928Nat matchLen minMatch maxBurstK cSlots maxC := by
  have h0 : Nat.min u64MaxNat 0 = 0 := by decide
  have h7 : Nat.min u64MaxNat 7 = 7 := by decide
  have h8 : Nat.min u64MaxNat 8 = 8 := by decide
  have h12 : Nat.min u64MaxNat 12 = 12 := by decide
  have h15 : Nat.min u64MaxNat 15 = 15 := by decide
  have h16 : Nat.min u64MaxNat 16 = 16 := by decide
  simp [irAdaptiveSuffixBurstK928Expr, adaptiveSuffixBurstK928Nat, evalU64, evalBool,
    h0, h7, h8, h12, h15, h16]

/-- 12 (#935): Universal exactness for `q4_suffix_arm_valid_928_ir`. -/
theorem ir_q4_suffix_arm_valid_928_exact
    (enabled : Bool) (slot srcPos anchoredN : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "slot" then slot
          else if s == "src_pos" then srcPos
          else if s == "anchored_n" then anchoredN
          else 0
        boolVal := fun s => if s == "enabled" then enabled else false }
    evalBool env irQ4SuffixArmValid928Expr =
      q4SuffixArmValid928Nat enabled slot srcPos anchoredN := by
  have h32 : Nat.min u64MaxNat 32 = 32 := by decide
  simp [irQ4SuffixArmValid928Expr, q4SuffixArmValid928Nat, evalBool, evalU64, h32]

/-- 13 (#935): Universal exactness for `q4_suffix_peek_bounds_928_ir`. -/
theorem ir_q4_suffix_peek_bounds_928_exact
    (enabled : Bool) (slot srcPos matchLen anchoredN historyLen maxK : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "slot" then slot
          else if s == "src_pos" then srcPos
          else if s == "match_len" then matchLen
          else if s == "anchored_n" then anchoredN
          else if s == "history_len" then historyLen
          else if s == "max_k" then maxK
          else 0
        boolVal := fun s => if s == "enabled" then enabled else false }
    evalU64 env irQ4SuffixPeekBounds928Expr =
      q4SuffixPeekBounds928Nat enabled slot srcPos matchLen anchoredN historyLen maxK := by
  have h0 : Nat.min u64MaxNat 0 = 0 := by decide
  have h1 : Nat.min u64MaxNat 1 = 1 := by decide
  have h32 : Nat.min u64MaxNat 32 = 32 := by decide
  have h64 : Nat.min u64MaxNat 64 = 64 := by decide
  have hU32 : Nat.min u64MaxNat 4294967295 = 4294967295 := by decide
  have h1M48 : 1 * 2 ^ 48 % (u64MaxNat + 1) = 1 * 2 ^ 48 := by decide
  simp [irQ4SuffixPeekBounds928Expr, q4SuffixPeekBounds928Nat, evalU64, evalBool, Env.bindU64,
    h0, h1, h32, h64, hU32, h1M48, or_assoc]

/-- Direct Layer 2 IR OOB-safety corollary (`#935`): any non-zero output of the emitted
    `q4_suffix_peek_bounds_928_ir` expression guarantees `slot < 32`, `1 ≤ delta ≤ 32`,
    `srcPos + delta + draftLen ≤ historyLen`, and `draftLen ≤ maxK`. -/
theorem ir_q4_suffix_peek_bounds_928_oob_safe
    (enabled : Bool) (slot srcPos matchLen anchoredN historyLen maxK : Nat)
    (hHistSmall : historyLen < u64MaxNat)
    (hSrcSmall : srcPos + 32 ≤ u64MaxNat)
    (hOk :
      let env : Env :=
        { u64Val := fun s =>
            if s == "slot" then slot
            else if s == "src_pos" then srcPos
            else if s == "match_len" then matchLen
            else if s == "anchored_n" then anchoredN
            else if s == "history_len" then historyLen
            else if s == "max_k" then maxK
            else 0
          boolVal := fun s => if s == "enabled" then enabled else false }
      evalU64 env irQ4SuffixPeekBounds928Expr ≠ 0) :
    let delta := (historyLen + 1) - anchoredN
    let newSrc := srcPos + delta
    let avail := historyLen - newSrc
    let take := Nat.min (Nat.min maxK 4294967295) avail
    enabled = true ∧
    slot < 32 ∧
    0 < delta ∧
    delta ≤ 32 ∧
    newSrc < historyLen ∧
    newSrc + take ≤ historyLen := by
  dsimp only at hOk
  rw [ir_q4_suffix_peek_bounds_928_exact] at hOk
  exact q4_suffix_peek_bounds_928_oob_safe
    enabled slot srcPos matchLen anchoredN historyLen maxK hHistSmall hSrcSmall hOk

/-- **Issue #931**: Reverse-CTA 4-row tile base index (`q4_pf_qsa_flash_attn_2q_pdl`):
    `qt_base(y) = (ceil(B / 4) - 1 - y) * 4` so heavy long-causal tiles launch first. -/
def reverseCtaRowBase931 (bTokens blockIdxY : Nat) : Nat :=
  (ceilDivTotal bTokens 4 - 1 - blockIdxY) * 4

/-- **Theorem (`reverse_cta_bijection_and_exact_row_coverage_931`, Issue #931)**:
    For every `bTokens > 0` (`gridY = ceil(bTokens / 4)`):
    1. `y ↦ gridY - 1 - y` is an involution on `0 ..< gridY`.
    2. Every valid query row `qt < bTokens` is hit by `(y = gridY - 1 - qt / 4, r = qt % 4)`
       with `y < gridY` and `r < 4`.
    3. Distinct `(y, r)` pairs with `y < gridY` and `r < 4` map to strictly distinct rows
       (zero duplicate writes, zero gaps, zero OOB writes under `qt < bTokens`). -/
theorem reverse_cta_bijection_and_exact_row_coverage_931
    (bTokens y y1 y2 r1 r2 qt : Nat)
    (_hb : 0 < bTokens)
    (hy : y < ceilDivTotal bTokens 4)
    (hqt : qt < bTokens)
    (hy1 : y1 < ceilDivTotal bTokens 4) (hr1 : r1 < 4)
    (hy2 : y2 < ceilDivTotal bTokens 4) (hr2 : r2 < 4) :
    let gridY := ceilDivTotal bTokens 4
    (gridY - 1 - (gridY - 1 - y) = y) ∧
    (gridY - 1 - qt / 4 < gridY ∧ qt % 4 < 4 ∧
      reverseCtaRowBase931 bTokens (gridY - 1 - qt / 4) + qt % 4 = qt) ∧
    (reverseCtaRowBase931 bTokens y1 + r1 = reverseCtaRowBase931 bTokens y2 + r2 →
      y1 = y2 ∧ r1 = r2) := by
  simp [reverseCtaRowBase931, ceilDivTotal] at *
  refine ⟨by omega, ⟨by omega, by omega, by omega⟩, ?_⟩
  intro hEq
  omega

/-- Packed 64-bit Lean v3.0.1+ launch plan for Qwen4 BF16 `o_proj` dense QSA (`#931`):
    - Returns `grid_y | (256 << 16) | (1 << 32)` (selects `q4_pf_qsa_flash_attn_2q_pdl`
      with `out_qfmt = -1`, `out_bf16 = x_bf16`, `grid = (2, ceil(b/4))`, `block = 256`)
      iff `sm_maj == 12`, `kv_mode != 2` (FP16/INT8 KV only), `sel_ptr == 0` (dense),
      `0 < b_tokens`, and `satAdd64 start_pos b_tokens ≤ 2048`.
    - Returns `0` (legacy fallback) otherwise. -/
def packQ4Bf16DenseQsa931Plan (kvMode selPtr startPos bTokens smMaj : Nat) : Nat :=
  let endPos := satAdd64 startPos bTokens
  let gy := ceilDivTotal bTokens 4
  if smMaj == 12 && kvMode < 2 && selPtr == 0 && 0 < bTokens && endPos ≤ 2048 then
    Nat.lor (Nat.lor gy (256 * 2 ^ 16)) (1 * 2 ^ 32)
  else
    0

def irPlanQ4Bf16DenseQsa931Expr : U64Expr :=
  let kvMode := U64Expr.var "kv_mode"
  let selPtr := U64Expr.var "sel_ptr"
  let startPos := U64Expr.var "start_pos"
  let bTokens := U64Expr.var "b_tokens"
  let smMaj := U64Expr.var "sm_maj"
  .letU64 "end_pos" (U64Expr.satAdd startPos bTokens) <|
  .letU64 "gy" (U64Expr.ceilDiv bTokens (.lit 4)) <|
  let valid :=
    BoolExpr.and (.eq smMaj (.lit 12)) <|
    BoolExpr.and (.lt kvMode (.lit 2)) <|
    BoolExpr.and (.eq selPtr (.lit 0)) <|
    BoolExpr.and (.lt (.lit 0) bTokens) (.le (.var "end_pos") (.lit 2048))
  let packed :=
    U64Expr.bitOr
      (U64Expr.bitOr (.var "gy") (U64Expr.shl (.lit 256) 16))
      (U64Expr.shl (.lit 1) 32)
  U64Expr.ite valid packed (.lit 0)

def irPlanQ4Bf16DenseQsa931Fn : FnDecl :=
  { name := "plan_q4_bf16_dense_qsa_931_packed_ir"
    doc := "Lean v3.0.1+ LowRustIR (#931): Qwen4 BF16 o_proj dense QSA -> q4_pf_qsa_flash_attn_2q_pdl launch plan (0=fallback)."
    params :=
      [ ("kv_mode", .u64), ("sel_ptr", .u64), ("start_pos", .u64)
      , ("b_tokens", .u64), ("sm_maj", .u64) ]
    body := .retU64 irPlanQ4Bf16DenseQsa931Expr }

/-- Universal exactness for `plan_q4_bf16_dense_qsa_931_packed_ir` (`#931`, `#935`). -/
theorem ir_plan_q4_bf16_dense_qsa_931_exact (kvMode selPtr startPos bTokens smMaj : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "kv_mode" then kvMode
          else if s == "sel_ptr" then selPtr
          else if s == "start_pos" then startPos
          else if s == "b_tokens" then bTokens
          else if s == "sm_maj" then smMaj
          else 0
        boolVal := fun _ => false }
    evalU64 env irPlanQ4Bf16DenseQsa931Expr =
      packQ4Bf16DenseQsa931Plan kvMode selPtr startPos bTokens smMaj := by
  have h0 : Nat.min u64MaxNat 0 = 0 := by decide
  have h1 : Nat.min u64MaxNat 1 = 1 := by decide
  have h2 : Nat.min u64MaxNat 2 = 2 := by decide
  have h4 : Nat.min u64MaxNat 4 = 4 := by decide
  have h12 : Nat.min u64MaxNat 12 = 12 := by decide
  have h256 : Nat.min u64MaxNat 256 = 256 := by decide
  have h2048 : Nat.min u64MaxNat 2048 = 2048 := by decide
  have h256M : 256 * 2 ^ 16 % (u64MaxNat + 1) = 256 * 2 ^ 16 := by decide
  have h1M32 : 1 * 2 ^ 32 % (u64MaxNat + 1) = 1 * 2 ^ 32 := by decide
  simp [irPlanQ4Bf16DenseQsa931Expr, packQ4Bf16DenseQsa931Plan, evalU64, evalBool, Env.bindU64,
    h0, h1, h2, h4, h12, h256, h2048, h256M, h1M32, and_assoc]

/-- Soundness & guard invariants for `#931`: any non-zero plan guarantees `sm_maj = 12`,
    `kv_mode ≠ 2` (FP16/INT8 only), `sel_ptr = 0` (dense), `1 ≤ bTokens ≤ 2048`,
    `startPos + bTokens ≤ 2048`, and `1 ≤ ceil(bTokens / 4) ≤ 512`. -/
theorem q4_bf16_dense_qsa_931_guard_sound
    (kvMode selPtr startPos bTokens smMaj : Nat)
    (hOk : packQ4Bf16DenseQsa931Plan kvMode selPtr startPos bTokens smMaj ≠ 0) :
    smMaj = 12 ∧
    kvMode < 2 ∧
    selPtr = 0 ∧
    0 < bTokens ∧
    startPos + bTokens ≤ 2048 ∧
    1 ≤ ceilDivTotal bTokens 4 ∧
    ceilDivTotal bTokens 4 ≤ 512 := by
  unfold packQ4Bf16DenseQsa931Plan at hOk
  by_cases hCond : smMaj = 12 ∧ kvMode < 2 ∧ selPtr = 0 ∧ 0 < bTokens ∧ satAdd64 startPos bTokens ≤ 2048
  · rcases hCond with ⟨hSm, hKv, hSel, hB, hEnd⟩
    have hSum : startPos + bTokens ≤ 2048 := by
      by_cases hBig : u64MaxNat ≤ startPos + bTokens
      · simp [satAdd64, hBig] at hEnd
        unfold u64MaxNat at hEnd
        omega
      · simp [satAdd64, Nat.min_def, hBig] at hEnd
        exact hEnd
    have hGy : 1 ≤ ceilDivTotal bTokens 4 ∧ ceilDivTotal bTokens 4 ≤ 512 := by
      simp [ceilDivTotal]
      omega
    exact ⟨hSm, hKv, hSel, hB, hSum, hGy.1, hGy.2⟩
  · have hZero :
        (if (smMaj == 12 && decide (kvMode < 2) && selPtr == 0 && decide (0 < bTokens) &&
            decide (satAdd64 startPos bTokens ≤ 2048)) = true
         then Nat.lor (Nat.lor (ceilDivTotal bTokens 4) (256 * 2 ^ 16)) (1 * 2 ^ 32)
         else 0) = 0 := by
      simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq, ite_eq_right_iff]
      intro ⟨⟨⟨⟨hSm, hKv⟩, hSel⟩, hB⟩, hEnd⟩
      exact False.elim (hCond ⟨hSm, hKv, hSel, hB, hEnd⟩)
    exact False.elim (hOk hZero)

/-- **Issue #929**: Wide batched DFlash 2 INT8 TC Split-K GEMM (`q4_df2_gemm_sk_wide_batch`)
    static shared memory footprint:
    `sA[2][4][16][16]` (`8,192 B`) + `sB[2][8][8][16]` (`8,192 B`) +
    `sws[2][4][16]` (`512 B`) + `sxs[2][8][8]` (`512 B`) = `17,408 B` (`17.0 KiB`). -/
def df2WideGemm929SmemBytes : Nat := 17408

/-- Packed 64-bit Lean v3.0.1+ launch plan for batched DFlash 2 INT8 TC Split-K GEMM (`#929`):
    - bits `0..15`  : `grid_x = rows / 64` (`1..65535`)
    - bits `16..31` : `grid_y = ceil(c / 8)` if `minWideC ≤ c` else `ceil(c / 4)` (`1..65535`)
    - bits `32..47` : `block_x` (`256` for wide `8`-slot/CTA `CS=2 x NT=4`, `128` for narrow `4`-slot/CTA)
    - bits `48..55` : `kernel_id` (`2` = `q4_df2_gemm_sk_wide_batch`, `1` = `q4_df2_gemm_sk_batch`)
    - returns `0` if invalid (`rows=0`, `rows%64!=0`, `cols=0`, `cols%64!=0`, `c=0`, `c>64`,
      `slices=0`, `slices>65535`, `(cols/64)%slices!=0`, or `grid_x > 65535`). -/
def packDf2WideGemm929Plan (rows cols c slices minWideC : Nat) : Nat :=
  let gx := rows / 64
  let useWide := decide (minWideC ≤ c)
  let gy := if useWide then ceilDivTotal c 8 else ceilDivTotal c 4
  let bx := if useWide then 256 else 128
  let kid := if useWide then 2 else 1
  if 0 < rows && rows % 64 == 0 && 0 < cols && cols % 64 == 0 &&
     0 < c && c ≤ 64 && 0 < slices && slices ≤ 65535 &&
     (cols / 64) % slices == 0 && 0 < gx && gx ≤ 65535 then
    Nat.lor (Nat.lor (Nat.lor gx (gy * 2 ^ 16)) (bx * 2 ^ 32)) (kid * 2 ^ 48)
  else
    0

def irPlanDf2WideGemm929Expr : U64Expr :=
  let rows := U64Expr.var "rows"
  let cols := U64Expr.var "cols"
  let c := U64Expr.var "c"
  let slices := U64Expr.var "slices"
  let minWideC := U64Expr.var "min_wide_c"
  .letU64 "gx" (U64Expr.div rows (.lit 64)) <|
  .letU64 "cols64" (U64Expr.div cols (.lit 64)) <|
  let useWide := BoolExpr.le minWideC c
  .letU64 "gy" (U64Expr.ite useWide (U64Expr.ceilDiv c (.lit 8)) (U64Expr.ceilDiv c (.lit 4))) <|
  .letU64 "bx" (U64Expr.ite useWide (.lit 256) (.lit 128)) <|
  .letU64 "kid" (U64Expr.ite useWide (.lit 2) (.lit 1)) <|
  let valid :=
    BoolExpr.and (.lt (.lit 0) rows) <|
    BoolExpr.and (.eq (.mod rows (.lit 64)) (.lit 0)) <|
    BoolExpr.and (.lt (.lit 0) cols) <|
    BoolExpr.and (.eq (.mod cols (.lit 64)) (.lit 0)) <|
    BoolExpr.and (.lt (.lit 0) c) <|
    BoolExpr.and (.le c (.lit 64)) <|
    BoolExpr.and (.lt (.lit 0) slices) <|
    BoolExpr.and (.le slices (.lit 65535)) <|
    BoolExpr.and (.eq (.mod (.var "cols64") slices) (.lit 0)) <|
    BoolExpr.and (.lt (.lit 0) (.var "gx")) (.le (.var "gx") (.lit 65535))
  let packed :=
    U64Expr.bitOr
      (U64Expr.bitOr
        (U64Expr.bitOr (.var "gx") (U64Expr.shl (.var "gy") 16))
        (U64Expr.shl (.var "bx") 32))
      (U64Expr.shl (.var "kid") 48)
  U64Expr.ite valid packed (.lit 0)

def irPlanDf2WideGemm929Fn : FnDecl :=
  { name := "plan_df2_wide_gemm_929_packed_ir"
    doc := "Lean v3.0.1+ LowRustIR (#929): Batched DFlash 2 wide cp.async GEMM launch planner (kid=2 wide 8-slot/CTA vs kid=1 narrow; 0=rejected)."
    params :=
      [ ("rows", .u64), ("cols", .u64), ("c", .u64)
      , ("slices", .u64), ("min_wide_c", .u64) ]
    body := .retU64 irPlanDf2WideGemm929Expr }

/-- Universal exactness for `plan_df2_wide_gemm_929_packed_ir` (`#929`, `#935`). -/
theorem ir_plan_df2_wide_gemm_929_exact (rows cols c slices minWideC : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          if s == "rows" then rows
          else if s == "cols" then cols
          else if s == "c" then c
          else if s == "slices" then slices
          else if s == "min_wide_c" then minWideC
          else 0
        boolVal := fun _ => false }
    evalU64 env irPlanDf2WideGemm929Expr =
      packDf2WideGemm929Plan rows cols c slices minWideC := by
  have h0 : Nat.min u64MaxNat 0 = 0 := by decide
  have h1 : Nat.min u64MaxNat 1 = 1 := by decide
  have h2 : Nat.min u64MaxNat 2 = 2 := by decide
  have h4 : Nat.min u64MaxNat 4 = 4 := by decide
  have h8 : Nat.min u64MaxNat 8 = 8 := by decide
  have h64 : Nat.min u64MaxNat 64 = 64 := by decide
  have h128 : Nat.min u64MaxNat 128 = 128 := by decide
  have h256 : Nat.min u64MaxNat 256 = 256 := by decide
  have h65535 : Nat.min u64MaxNat 65535 = 65535 := by decide
  simp [irPlanDf2WideGemm929Expr, packDf2WideGemm929Plan, evalU64, evalBool, Env.bindU64,
    h0, h1, h2, h4, h8, h64, h128, h256, h65535]
  by_cases hw : minWideC ≤ c
  · have h256M : 256 * 2 ^ 32 % (u64MaxNat + 1) = 256 * 2 ^ 32 := by decide
    have h2M48 : 2 * 2 ^ 48 % (u64MaxNat + 1) = 2 * 2 ^ 48 := by decide
    by_cases hc64 : c ≤ 64
    · have hgyM : ceilDivTotal c 8 * 2 ^ 16 % (u64MaxNat + 1) = ceilDivTotal c 8 * 2 ^ 16 := by
        have hlt : ceilDivTotal c 8 * 2 ^ 16 < u64MaxNat + 1 := by
          simp [ceilDivTotal, u64MaxNat]; omega
        exact Nat.mod_eq_of_lt hlt
      by_cases hs0 : slices = 0
      · simp [hs0]
      · simp [hw, hc64, hs0, hgyM, h256M, h2M48, and_assoc]
    · simp [hc64]
  · have h128M : 128 * 2 ^ 32 % (u64MaxNat + 1) = 128 * 2 ^ 32 := by decide
    have h1M48 : 1 * 2 ^ 48 % (u64MaxNat + 1) = 1 * 2 ^ 48 := by decide
    by_cases hc64 : c ≤ 64
    · have hgyM : ceilDivTotal c 4 * 2 ^ 16 % (u64MaxNat + 1) = ceilDivTotal c 4 * 2 ^ 16 := by
        have hlt : ceilDivTotal c 4 * 2 ^ 16 < u64MaxNat + 1 := by
          simp [ceilDivTotal, u64MaxNat]; omega
        exact Nat.mod_eq_of_lt hlt
      by_cases hs0 : slices = 0
      · simp [hs0]
      · simp [hw, hc64, hs0, hgyM, h128M, h1M48, and_assoc]
    · simp [hc64]

/-- **Theorem (`df2_wide_gemm_929_smem_and_weight_read_bounds`, Issue #929)**:
    1. `q4_df2_gemm_sk_wide_batch` static SMEM (`17,408 B`) fits `3 CTAs/SM` strictly inside
       Blackwell's `64 KiB` carveout (`52,224 ≤ 65,536`, `17,408 ≤ 20,821`, zero opt-in needed).
    2. Wide `8`-slot/CTA `grid.y = ceil(c / 8)` NEVER exceeds narrow `ceil(c / 4)` for any `c`,
       strictly halves weight-read passes for `c = 8, 16, 32` (`2→1`, `4→2`, `8→4`), and strictly
       reduces weight-read passes for every `c ≥ 5`. -/
theorem df2_wide_gemm_929_smem_and_weight_read_bounds (c : Nat) :
    df2WideGemm929SmemBytes * 3 ≤ 65536 ∧
    df2WideGemm929SmemBytes ≤ 20821 ∧
    df2WideGemm929SmemBytes ≤ 49152 ∧
    ceilDivTotal c 8 ≤ ceilDivTotal c 4 ∧
    (5 ≤ c → ceilDivTotal c 8 < ceilDivTotal c 4) ∧
    (ceilDivTotal 8 8 = 1 ∧ ceilDivTotal 8 4 = 2 ∧
     ceilDivTotal 16 8 = 2 ∧ ceilDivTotal 16 4 = 4 ∧
     ceilDivTotal 32 8 = 4 ∧ ceilDivTotal 32 4 = 8) := by
  simp [df2WideGemm929SmemBytes, ceilDivTotal]
  omega

/-- **Theorem (`df2_wide_gemm_929_valid_implies_slice64_exact_947`, Issue #947)**:
    Whenever `packDf2WideGemm929Plan` accepts `(rows, cols, c, slices, minWideC)` (returns `≠ 0`),
    the CUDA kernels' `slice16 = (cols / 16) / slices` and `slice64 = slice16 >> 2` satisfy:
    1. `slice16 % 4 = 0` (zero fractional-64-column K truncation),
    2. `0 < slice16 / 4` (`slice64 ≥ 1`; loop never runs 0 iterations),
    3. `(slice16 / 4) * 64 * slices = cols` (exact full-K coverage across all Split-K slices). -/
theorem df2_wide_gemm_929_valid_implies_slice64_exact_947
    (rows cols c slices minWideC : Nat)
    (hValid : packDf2WideGemm929Plan rows cols c slices minWideC ≠ 0) :
    let slice16 := (cols / 16) / slices
    slice16 % 4 = 0 ∧ 0 < slice16 / 4 ∧ (slice16 / 4) * 64 * slices = cols := by
  dsimp only [packDf2WideGemm929Plan] at hValid
  split at hValid
  · rename_i hCond
    simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hCond
    rcases hCond with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨_, _⟩, hColsPos⟩, hCols64⟩, _⟩, _⟩, hSlicesPos⟩, _⟩, hDiv64⟩, _⟩, _⟩
    have hColsEq : cols = (cols / 64) * 64 := by omega
    have hCols64Pos : 0 < cols / 64 := by omega
    have hQMul : (cols / 64) / slices * slices = cols / 64 := by
      have hdm := Nat.div_add_mod (cols / 64) slices
      rw [hDiv64, Nat.add_zero, Nat.mul_comm] at hdm
      exact hdm
    generalize (cols / 64) / slices = q at hQMul
    have hQPos : 0 < q := by
      by_cases hq0 : q = 0
      · rw [hq0, Nat.zero_mul] at hQMul
        omega
      · omega
    have hColsQ : cols = q * 64 * slices := by
      calc
        cols = (cols / 64) * 64 := hColsEq
        _ = (q * slices) * 64 := by rw [hQMul]
        _ = q * 64 * slices := by rw [Nat.mul_right_comm]
    have hCols16Eq : cols / 16 = (q * 4) * slices := by
      have h1 : cols = ((q * 4) * slices) * 16 := by
        calc
          cols = q * 64 * slices := hColsQ
          _ = q * (4 * 16) * slices := by rfl
          _ = ((q * 4) * slices) * 16 := by
            rw [← Nat.mul_assoc q 4 16, Nat.mul_right_comm (q * 4) 16 slices]
      rw [h1, Nat.mul_div_cancel _ (by decide : 0 < 16)]
    have hSlice16Eq : (cols / 16) / slices = q * 4 := by
      rw [hCols16Eq, Nat.mul_div_cancel _ hSlicesPos]
    dsimp only
    rw [hSlice16Eq]
    refine ⟨by omega, ?_, ?_⟩
    · rw [Nat.mul_div_cancel _ (by decide : 0 < 4)]
      exact hQPos
    · rw [Nat.mul_div_cancel _ (by decide : 0 < 4)]
      exact hColsQ.symm
  · exact absurd rfl hValid

/-!
## 18. `v3.1.0` `Nsys -> cuda-xray -> Evidence` Driven GDN WY Scan Wave-Quantization Planner
    (`plan_q4_gdn_wy_scan_v310_packed_ir`)

`cuda-xray` SASS/occupancy analysis on `sm_120a` established that:
- `q4_pf_gdn_wy_scan_128cta_chunk64` (`Grid = 96`, `Block = 192`, `196` regs, `45,824 B` SMEM)
  fits `1 CTA/SM` (`46,848 B <= 65,536 B`, `64 KiB` L1 intact), taking `waves_96 = ceil(96 / smCount)`.
  On `smCount >= 96` (`RTX PRO 5000` `110 SMs`, `RTX 5090` `170 SMs`), `waves_96 = 1` (single wave).
  On `64 <= smCount < 96` (`RTX PRO 4500` `82 SMs`, `RTX 5080` `84 SMs`, `RTX 5070 Ti` `70 SMs`),
  `waves_96 = 2` (2-wave cliff!).
- `q4_pf_gdn_wy_scan_128cta_b128` (`Grid = 128`, `Block = 128`, `254` regs, `41,984 B` SMEM,
  `0` wasted warps, `0-ULP` identical) fits `2 CTAs/SM` (`2 * (41,984 + 1,024) = 86,016 B <= 102,400 B`),
  taking `waves_128 = ceil(128 / (2 * smCount)) = ceil(64 / smCount)` — collapsing `2 -> 1` wave
  on Pro 4500 / 5080 / 5070 Ti (`-39.35%` / `1.65x` kernel latency on RTX PRO 4500) and `3 -> 2`
  waves on RTX 5060 Ti (`36 SMs`), while preserving `kid = 0` (`Grid = 96, Block = 192`) on
  `smCount >= 96` (`0%` regression on Pro 5000).

Packed 64-bit return format (`0` = rejected invalid `smCount`):
- bits `0..15`:  `gx` (`128` if `kid = 1` else `96`)
- bits `16..31`: `bx` (`128` if `kid = 1` else `192`)
- bits `32..39`: `kid` (`1` = `q4_pf_gdn_wy_scan_128cta_b128`, `0` = `q4_pf_gdn_wy_scan_128cta_chunk64`)
- bits `40..55`: `selected_waves` (`waves_128` if `kid = 1` else `waves_96`)
-/

def gdnWyScan96SmemBytes : Nat := 45824
def gdnWyScan128SmemBytes : Nat := 41984

def gdnWyScanWaves96 (smCount : Nat) : Nat := ceilDivTotal 96 smCount
def gdnWyScanWaves128 (smCount : Nat) : Nat := ceilDivTotal 64 smCount

def packQ4GdnWyScanV310Plan (smCount : Nat) : Nat :=
  if 0 < smCount && smCount ≤ 65535 then
    let w96 := gdnWyScanWaves96 smCount
    let w128 := gdnWyScanWaves128 smCount
    if w128 < w96 then
      ((128 ||| (128 * 2 ^ 16)) ||| (1 * 2 ^ 32)) ||| (w128 * 2 ^ 40)
    else
      (96 ||| (192 * 2 ^ 16)) ||| (w96 * 2 ^ 40)
  else
    0

def irPlanQ4GdnWyScanV310Expr : U64Expr :=
  let sm := U64Expr.var "sm_count"
  let valid := BoolExpr.and (.lt (.lit 0) sm) (.le sm (.lit 65535))
  .letU64 "w96" (U64Expr.ceilDiv (.lit 96) sm) <|
  .letU64 "w128" (U64Expr.ceilDiv (.lit 64) sm) <|
  let use128 := BoolExpr.lt (.var "w128") (.var "w96")
  let p128 :=
    U64Expr.bitOr
      (U64Expr.bitOr
        (U64Expr.bitOr (.lit 128) (U64Expr.shl (.lit 128) 16))
        (U64Expr.shl (.lit 1) 32))
      (U64Expr.shl (.var "w128") 40)
  let p96 :=
    U64Expr.bitOr
      (U64Expr.bitOr (.lit 96) (U64Expr.shl (.lit 192) 16))
      (U64Expr.shl (.var "w96") 40)
  U64Expr.ite valid (U64Expr.ite use128 p128 p96) (.lit 0)

def irPlanQ4GdnWyScanV310Fn : FnDecl :=
  { name := "plan_q4_gdn_wy_scan_v310_packed_ir"
    doc := "Lean v3.1.0 LowRustIR (Nsys + cuda-xray wave-quantization theorem): selects 128-CTA 2-CTAs/SM GDN WY scan (kid=1) iff waves_128 < waves_96, else 96-CTA 64KiB-L1 (kid=0); 0=rejected."
    params := [ ("sm_count", .u64) ]
    body := .retU64 irPlanQ4GdnWyScanV310Expr }

/-- Universal Layer 1 == Layer 2 exactness for `plan_q4_gdn_wy_scan_v310_packed_ir` (`v3.1.0`). -/
theorem ir_plan_q4_gdn_wy_scan_v310_exact (smCount : Nat) :
    let env : Env :=
      { u64Val := fun s => if s == "sm_count" then smCount else 0
        boolVal := fun _ => false }
    evalU64 env irPlanQ4GdnWyScanV310Expr = packQ4GdnWyScanV310Plan smCount := by
  have h0 : Nat.min u64MaxNat 0 = 0 := by decide
  have h1 : Nat.min u64MaxNat 1 = 1 := by decide
  have h64 : Nat.min u64MaxNat 64 = 64 := by decide
  have h96 : Nat.min u64MaxNat 96 = 96 := by decide
  have h128 : Nat.min u64MaxNat 128 = 128 := by decide
  have h192 : Nat.min u64MaxNat 192 = 192 := by decide
  have h65535 : Nat.min u64MaxNat 65535 = 65535 := by decide
  have h128M16 : 128 * 2 ^ 16 % (u64MaxNat + 1) = 128 * 2 ^ 16 := by decide
  have h192M16 : 192 * 2 ^ 16 % (u64MaxNat + 1) = 192 * 2 ^ 16 := by decide
  have h1M32 : 1 * 2 ^ 32 % (u64MaxNat + 1) = 1 * 2 ^ 32 := by decide
  simp [irPlanQ4GdnWyScanV310Expr, packQ4GdnWyScanV310Plan, gdnWyScanWaves96, gdnWyScanWaves128,
    evalU64, evalBool, Env.bindU64, h0, h1, h64, h96, h128, h192, h65535,
    h128M16, h192M16, h1M32]
  by_cases hPos : 0 < smCount
  · by_cases hLe : smCount ≤ 65535
    · have hNe0 : smCount ≠ 0 := by omega
      have hW96Le : ceilDivTotal 96 smCount ≤ 96 := by
        simp [ceilDivTotal, hNe0]
        exact Nat.div_le_of_le_mul (by omega)
      have hW128Le : ceilDivTotal 64 smCount ≤ 64 := by
        simp [ceilDivTotal, hNe0]
        exact Nat.div_le_of_le_mul (by omega)
      have hw96M : ceilDivTotal 96 smCount * 2 ^ 40 % (u64MaxNat + 1) =
          ceilDivTotal 96 smCount * 2 ^ 40 := by
        have hlt : ceilDivTotal 96 smCount * 2 ^ 40 < u64MaxNat + 1 := by
          simp [u64MaxNat]; omega
        exact Nat.mod_eq_of_lt hlt
      have hw128M : ceilDivTotal 64 smCount * 2 ^ 40 % (u64MaxNat + 1) =
          ceilDivTotal 64 smCount * 2 ^ 40 := by
        have hlt : ceilDivTotal 64 smCount * 2 ^ 40 < u64MaxNat + 1 := by
          simp [u64MaxNat]; omega
        exact Nat.mod_eq_of_lt hlt
      simp [hPos, hLe, hw96M, hw128M]
    · simp [hPos, hLe]
  · simp [hPos]

/-- **Theorem (`gdn_wy_scan_v310_smem_and_wave_dominance`, v3.1.0)**:
    1. `q4_pf_gdn_wy_scan_128cta_b128` (`41,984 B` + `1,024 B` reserved = `43,008 B`) fits
       `2 CTAs/SM` strictly inside SM120's `100 KiB` (`102,400 B`) SMEM budget (`86,016 ≤ 102,400`).
    2. `q4_pf_gdn_wy_scan_128cta_chunk64` (`45,824 B` + `1,024 B` = `46,848 B`) fits `1 CTA/SM`
       strictly inside SM120's `64 KiB` (`65,536 B`) carveout (`64 KiB` L1 intact).
    3. Exact equivalence `ceilDivTotal 128 (2 * smCount) = gdnWyScanWaves128 smCount` for all `smCount > 0`.
    4. For every Blackwell GPU with `64 ≤ smCount ≤ 95` (`RTX PRO 4500 82 SMs`, `RTX 5080 84 SMs`,
       `RTX 5070 Ti 70 SMs`), `gdnWyScanWaves128 smCount = 1 < 2 = gdnWyScanWaves96 smCount`.
    5. For `RTX 5060 Ti` (`36 SMs`), `gdnWyScanWaves128 36 = 2 < 3 = gdnWyScanWaves96 36`.
    6. For every GPU with `smCount ≥ 96` (`RTX PRO 5000 110 SMs`, `RTX 5090 170 SMs`),
       `gdnWyScanWaves96 smCount = 1` and `¬(gdnWyScanWaves128 smCount < gdnWyScanWaves96 smCount)`. -/
theorem gdn_wy_scan_v310_smem_and_wave_dominance (smCount : Nat) :
    2 * (gdnWyScan128SmemBytes + 1024) ≤ 102400 ∧
    gdnWyScan96SmemBytes + 1024 ≤ 65536 ∧
    (0 < smCount → ceilDivTotal 128 (2 * smCount) = gdnWyScanWaves128 smCount) ∧
    (64 ≤ smCount ∧ smCount ≤ 95 →
      gdnWyScanWaves128 smCount = 1 ∧ gdnWyScanWaves96 smCount = 2 ∧
      gdnWyScanWaves128 smCount < gdnWyScanWaves96 smCount) ∧
    (gdnWyScanWaves128 36 = 2 ∧ gdnWyScanWaves96 36 = 3) ∧
    (96 ≤ smCount →
      gdnWyScanWaves96 smCount = 1 ∧ gdnWyScanWaves128 smCount = 1 ∧
      ¬(gdnWyScanWaves128 smCount < gdnWyScanWaves96 smCount)) := by
  refine ⟨by decide, by decide, ?_, ?_, by decide, ?_⟩
  · intro hPos
    have hSmB : (smCount == 0) = false := beq_false_of_ne (by omega)
    have h2SmB : (2 * smCount == 0) = false := beq_false_of_ne (by omega)
    simp only [gdnWyScanWaves128, ceilDivTotal, hSmB, h2SmB, Bool.false_eq_true, ↓reduceIte]
    have hEq : 128 + 2 * smCount - 1 = (64 + smCount - 1) * 2 + 1 := by omega
    rw [hEq, ← Nat.div_div_eq_div_mul]
    have hDiv2 : ((64 + smCount - 1) * 2 + 1) / 2 = 64 + smCount - 1 := by omega
    rw [hDiv2]
  · intro ⟨hLo, hHi⟩
    have hSmB : (smCount == 0) = false := beq_false_of_ne (by omega)
    simp only [gdnWyScanWaves128, gdnWyScanWaves96, ceilDivTotal, hSmB, Bool.false_eq_true, ↓reduceIte]
    have h1 : (64 + smCount - 1) / smCount = 1 :=
      Nat.le_antisymm
        (Nat.le_of_lt_succ (Nat.div_lt_iff_lt_mul (by omega) |>.mpr (by omega)))
        (Nat.le_div_iff_mul_le (by omega) |>.mpr (by omega))
    have h2 : (96 + smCount - 1) / smCount = 2 :=
      Nat.le_antisymm
        (Nat.le_of_lt_succ (Nat.div_lt_iff_lt_mul (by omega) |>.mpr (by omega)))
        (Nat.le_div_iff_mul_le (by omega) |>.mpr (by omega))
    omega
  · intro h96
    have hSmB : (smCount == 0) = false := beq_false_of_ne (by omega)
    simp only [gdnWyScanWaves128, gdnWyScanWaves96, ceilDivTotal, hSmB, Bool.false_eq_true, ↓reduceIte]
    have h1 : (96 + smCount - 1) / smCount = 1 :=
      Nat.le_antisymm
        (Nat.le_of_lt_succ (Nat.div_lt_iff_lt_mul (by omega) |>.mpr (by omega)))
        (Nat.le_div_iff_mul_le (by omega) |>.mpr (by omega))
    have h2 : (64 + smCount - 1) / smCount = 1 :=
      Nat.le_antisymm
        (Nat.le_of_lt_succ (Nat.div_lt_iff_lt_mul (by omega) |>.mpr (by omega)))
        (Nat.le_div_iff_mul_le (by omega) |>.mpr (by omega))
    omega

/-- Complete list of Lean v3.0.0+ Layer 2 functions emitted into `generated_low_ir.rs` (33 functions). -/
def v3LowRustIrFunctions : List FnDecl :=
  [ irMemoryPlanFitsFn
  , irSm120CarveoutKiBFn
  , irCheckRtxPro5000KernelFn
  , irCheckRtxPro4500KernelFn
  , irPlanQ4Gemv2560Fn
  , irPlanPrefillI8GemmFn
  , irSelectMoeRegimeFn
  , irCheckVisitOpFn
  , irCheckHybridStatePoolFn
  , irVramLedgerCanReserveFn
  , irPlanQ4Nvfp4StreamKFn
  , irPlanQ4Bf16TcFn
  , irRngDomainKeyScalarFn
  , irRngDomainKeyGumbelFn
  , irSplitMix64FromLaneKeyFn
  , irPlanQ4W8A8Fp8StreamKFn
  , irPlanQ4QsaFlashAttnFn
  , irShortlistBoundKSupFn
  , irClassifyBatchSlotMasks924Fn
  , irForbidChunkRowSlotIdx924Fn
  , irCertHeadChunkFullMask924Fn
  , irCertHeadMixedChunkDispatch924Fn
  , irForbidMaskRowActive924Fn
  , irDflash2PartialSuffixDispatch923Fn
  , irAdaptiveSuffixBurstK928Fn
  , irQ4SuffixArmValid928Fn
  , irQ4SuffixPeekBounds928Fn
  , irPlanQ4Bf16DenseQsa931Fn
  , irPlanDf2WideGemm929Fn
  , irPlanQ4GdnWyScanV310Fn
  , irKernelLowerBoundNsV320Fn
  , irEvalPerfVerdictV320Fn
  , irPlanQ4BqMulti4V320Fn ]

end LeanSonic.Proofs.V3Foundation
