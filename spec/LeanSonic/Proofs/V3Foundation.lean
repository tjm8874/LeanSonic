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
import LeanSonic.Policy.ModelAndServingPolicy

namespace LeanSonic.Proofs.V3Foundation

open LeanSonic.Core.HardwareAxioms
open LeanSonic.Core.MathAndIsa
open LeanSonic.Core.Hypotheses
open LeanSonic.Core.LowRustIR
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

/-- Complete list of Lean v3.0.0 Layer 2 functions emitted into `generated_low_ir.rs` (18 functions). -/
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
  , irShortlistBoundKSupFn ]

end LeanSonic.Proofs.V3Foundation
