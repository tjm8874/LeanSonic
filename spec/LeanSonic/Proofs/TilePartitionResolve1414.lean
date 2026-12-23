/-
  LeanSonic — Static Tile Ownership Disjointness (`cuTile Rust`) & Timing-Perturbation /
  Two-Layer Algebraic-vs-Rounding Proof Separation (`RESOLVE`) (`#1414`)
  ======================================================================================
  Clean-room formal verification inspired by:
    1. RESOLVE (`arXiv:2610.05683`, Ashkan Vedadi Gargary et al., Oct 2026, CC BY 4.0):
       timing-perturbation race detection, minimal counterexample reduction, and explicit
       separation of exact algebraic fusion equivalence (Layer A) from floating-point
       round-off error envelopes (Layer B).
    2. Fearless Concurrency on the GPU / `cuTile Rust` (`arXiv:2606.15991`, Jun 2026;
       Apache-2.0 License): ownership-based static multi-dimensional tile partition
       exclusivity across CTAs and warps.
  Zero external code copied.

  All proofs are constructive (`0 sorry`, `0 native_decide`, `0` custom axioms) and live
  strictly in `CommonSpec` (importing only `LeanSonic.Core.LowRustIR`).
-/

import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.TilePartitionResolve1414

open LeanSonic.Core.LowRustIR
open LeanSonic.Core.HardwareAxioms

-- ============================================================================
-- 1. Single-Source Constants (exported to `generated_spec.rs`)
-- ============================================================================

def tilePartitionMinSeeds1414 : Nat := 16
def tilePartitionMaxDims1414 : Nat := 4
def resolveReduceMaxSteps1414 : Nat := 64
def resolveMinRaceWarps1414 : Nat := 2
def resolveMaxUlpTight1414 : Nat := 0
def resolveDefaultScheduleSeeds1414 : Nat := 32

-- ============================================================================
-- 2. Pillar 1 (`cuTile Rust`): Static Multi-Dimensional Tile Partition SSOT
-- ============================================================================

/-- Pure 2D tile partition validity predicate (overflow-free on `u64`). -/
def validateTilePartition2D1414
    (rows cols tileR tileC strideR : Nat) : Bool :=
  decide (0 < rows) &&
  decide (0 < cols) &&
  decide (0 < tileR) &&
  decide (0 < tileC) &&
  decide (cols ≤ strideR) &&
  decide (rows ≤ u64MaxNat / strideR)

/-- Two half-open intervals `[lo1, hi1)` and `[lo2, hi2)` are valid and strictly disjoint. -/
def tileRangesDisjoint1414 (lo1 hi1 lo2 hi2 : Nat) : Bool :=
  decide (lo1 < hi1) &&
  decide (lo2 < hi2) &&
  (decide (hi1 ≤ lo2) || decide (hi2 ≤ lo1))

/-- Linear index of `(r, c)` inside a row-major buffer with row stride `strideR`. -/
def tileLinearIdx1414 (r c strideR : Nat) : Nat :=
  r * strideR + c

/-- Constructive proof that `tileRangesDisjoint1414` guarantees strict element-level
    exclusivity (no element `x` can lie in both half-open ranges) and symmetry. -/
theorem tile_ranges_disjoint_exclusive_1414
    (lo1 hi1 lo2 hi2 : Nat)
    (hDisj : tileRangesDisjoint1414 lo1 hi1 lo2 hi2 = true) :
    (∀ x, ¬(lo1 ≤ x ∧ x < hi1 ∧ lo2 ≤ x ∧ x < hi2)) ∧
    tileRangesDisjoint1414 lo2 hi2 lo1 hi1 = true := by
  unfold tileRangesDisjoint1414 at hDisj ⊢
  simp only [Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq] at hDisj ⊢
  rcases hDisj with ⟨⟨h1, h2⟩, hSep⟩
  constructor
  · intro x hx
    rcases hx with ⟨a1, b1, a2, b2⟩
    rcases hSep with hLe | hLe <;> omega
  · refine ⟨⟨h2, h1⟩, ?_⟩
    rcases hSep with hLe | hLe
    · exact Or.inr hLe
    · exact Or.inl hLe

/-- **Theorem (`tile_partition_2d_disjoint_and_covering_1414`, `cuTile Rust` adaptation)**:
    Whenever `validateTilePartition2D1414 rows cols tileR tileC strideR = true`:
    1. Every valid 2D coordinate `(r < rows, c < cols)` belongs to a unique tile
       `(gr = r / tileR, gc = c / tileC)` at local offset `(dr = r % tileR, dc = c % tileC)`
       with `gr < ceil(rows / tileR)` and `gc < ceil(cols / tileC)`.
    2. Distinct 2D grid tiles `(gr1, gc1) ≠ (gr2, gc2)` map every in-bounds local coordinate
       to strictly distinct linear addresses (`tileLinearIdx1414 r1 c1 strideR ≠ tileLinearIdx1414 r2 c2 strideR`),
       eliminating inter-CTA / inter-warp write aliasing by construction.
    3. Every linear address is strictly `< rows * strideR ≤ u64MaxNat` (zero `u64` wraparound). -/
theorem tile_partition_2d_disjoint_and_covering_1414
    (rows cols tileR tileC strideR : Nat)
    (hOk : validateTilePartition2D1414 rows cols tileR tileC strideR = true) :
    (∀ r c, r < rows → c < cols →
      let gridR := (rows + tileR - 1) / tileR
      let gridC := (cols + tileC - 1) / tileC
      r / tileR < gridR ∧
      c / tileC < gridC ∧
      (r / tileR) * tileR + r % tileR = r ∧
      (c / tileC) * tileC + c % tileC = c ∧
      tileLinearIdx1414 r c strideR < rows * strideR ∧
      rows * strideR ≤ u64MaxNat) ∧
    (∀ gr1 gc1 dr1 dc1 gr2 gc2 dr2 dc2,
      dr1 < tileR → dc1 < tileC →
      dr2 < tileR → dc2 < tileC →
      gr1 * tileR + dr1 < rows → gc1 * tileC + dc1 < cols →
      gr2 * tileR + dr2 < rows → gc2 * tileC + dc2 < cols →
      (gr1 ≠ gr2 ∨ gc1 ≠ gc2) →
      tileLinearIdx1414 (gr1 * tileR + dr1) (gc1 * tileC + dc1) strideR ≠
        tileLinearIdx1414 (gr2 * tileR + dr2) (gc2 * tileC + dc2) strideR) := by
  unfold validateTilePartition2D1414 at hOk
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hOk
  rcases hOk with ⟨⟨⟨⟨⟨hRows, hCols⟩, hTr⟩, hTc⟩, hStride⟩, hU64⟩
  have hStridePos : 0 < strideR := by omega
  have hMulU64 : rows * strideR ≤ u64MaxNat := (Nat.le_div_iff_mul_le hStridePos).mp hU64
  constructor
  · intro r c hr hc
    dsimp only [tileLinearIdx1414]
    have hGr : r / tileR < (rows + tileR - 1) / tileR := by
      have h1 : r + tileR ≤ rows + tileR - 1 := by omega
      have h2 : (r + tileR) / tileR ≤ (rows + tileR - 1) / tileR := Nat.div_le_div_right h1
      rw [Nat.add_div_right r hTr] at h2
      omega
    have hGc : c / tileC < (cols + tileC - 1) / tileC := by
      have h1 : c + tileC ≤ cols + tileC - 1 := by omega
      have h2 : (c + tileC) / tileC ≤ (cols + tileC - 1) / tileC := Nat.div_le_div_right h1
      rw [Nat.add_div_right c hTc] at h2
      omega
    have hLin : r * strideR + c < rows * strideR := by
      have h1 : (r + 1) * strideR ≤ rows * strideR := Nat.mul_le_mul_right strideR (by omega)
      have h2 : (r + 1) * strideR = r * strideR + strideR := Nat.succ_mul r strideR
      omega
    refine ⟨hGr, hGc, ?_, ?_, hLin, hMulU64⟩
    · have := Nat.div_add_mod r tileR
      rw [Nat.mul_comm] at this
      exact this
    · have := Nat.div_add_mod c tileC
      rw [Nat.mul_comm] at this
      exact this
  · intro gr1 gc1 dr1 dc1 gr2 gc2 dr2 dc2 hdr1 hdc1 hdr2 hdc2 hr1 hc1 hr2 hc2 hNeq hEq
    unfold tileLinearIdx1414 at hEq
    have hR1EqR2 : gr1 * tileR + dr1 = gr2 * tileR + dr2 := by
      by_cases hLt : gr1 * tileR + dr1 < gr2 * tileR + dr2
      · have h1 : (gr1 * tileR + dr1 + 1) * strideR ≤ (gr2 * tileR + dr2) * strideR :=
          Nat.mul_le_mul_right strideR (by omega)
        have h2 : (gr1 * tileR + dr1 + 1) * strideR = (gr1 * tileR + dr1) * strideR + strideR :=
          Nat.succ_mul (gr1 * tileR + dr1) strideR
        omega
      · by_cases hGt : gr2 * tileR + dr2 < gr1 * tileR + dr1
        · have h1 : (gr2 * tileR + dr2 + 1) * strideR ≤ (gr1 * tileR + dr1) * strideR :=
            Nat.mul_le_mul_right strideR (by omega)
          have h2 : (gr2 * tileR + dr2 + 1) * strideR = (gr2 * tileR + dr2) * strideR + strideR :=
            Nat.succ_mul (gr2 * tileR + dr2) strideR
          omega
        · omega
    have hC1EqC2 : gc1 * tileC + dc1 = gc2 * tileC + dc2 := by
      rw [hR1EqR2] at hEq
      omega
    have hGrEq : gr1 = gr2 := by
      have hd1 : (gr1 * tileR + dr1) / tileR = gr1 := by
        rw [Nat.mul_comm gr1 tileR, Nat.mul_add_div hTr, Nat.div_eq_of_lt hdr1, Nat.add_zero]
      have hd2 : (gr2 * tileR + dr2) / tileR = gr2 := by
        rw [Nat.mul_comm gr2 tileR, Nat.mul_add_div hTr, Nat.div_eq_of_lt hdr2, Nat.add_zero]
      have hDiv := congrArg (· / tileR) hR1EqR2
      rw [hd1, hd2] at hDiv
      exact hDiv
    have hGcEq : gc1 = gc2 := by
      have hd1 : (gc1 * tileC + dc1) / tileC = gc1 := by
        rw [Nat.mul_comm gc1 tileC, Nat.mul_add_div hTc, Nat.div_eq_of_lt hdc1, Nat.add_zero]
      have hd2 : (gc2 * tileC + dc2) / tileC = gc2 := by
        rw [Nat.mul_comm gc2 tileC, Nat.mul_add_div hTc, Nat.div_eq_of_lt hdc2, Nat.add_zero]
      have hDiv := congrArg (· / tileC) hC1EqC2
      rw [hd1, hd2] at hDiv
      exact hDiv
    rcases hNeq with hne | hne
    · exact hne hGrEq
    · exact hne hGcEq

-- ============================================================================
-- 3. Pillar 2 (`RESOLVE`): Two-Layer Algebraic vs Round-Off Separation
-- ============================================================================

/-- Exact integer inner product (Layer A — zero floating-point rounding noise). -/
def dotInt1414 : List Int → List Int → Int
  | [], _ => 0
  | _, [] => 0
  | a :: as, b :: bs => a * b + dotInt1414 as bs

/-- Exact integer list sum for multi-warp reduction models. -/
def sumInt1414 : List Int → Int
  | [] => 0
  | x :: xs => x + sumInt1414 xs

/-- **Layer A Theorem (`resolve_layer_a_tiled_dot_equiv_1414`)**:
    Splitting a fused GEMM/Attention dot product across any K-tile boundary `(a1 ++ a2, b1 ++ b2)`
    with matching tile lengths (`a1.length = b1.length`) is algebraically exact over `Int`. -/
theorem resolve_layer_a_tiled_dot_equiv_1414 :
    ∀ (a1 a2 b1 b2 : List Int), a1.length = b1.length →
      dotInt1414 (a1 ++ a2) (b1 ++ b2) = dotInt1414 a1 b1 + dotInt1414 a2 b2
  | [], a2, [], b2, _ => by simp [dotInt1414]
  | a :: as, a2, b :: bs, b2, hLen => by
    have hSub : as.length = bs.length := by simpa using hLen
    simp only [List.cons_append, dotInt1414]
    rw [resolve_layer_a_tiled_dot_equiv_1414 as a2 bs b2 hSub]
    omega
  | [], _, _ :: _, _, hLen => by simp at hLen
  | _ :: _, _, [], _, hLen => by simp at hLen

/-- **Layer A Theorem (`resolve_layer_a_fused_affine_equiv_1414`)**:
    Fusing a K-tiled dot product with a linear scale + bias (`scale * (s1 + s2) + bias`)
    is algebraically identical to accumulating scaled tiles and adding `bias`. -/
theorem resolve_layer_a_fused_affine_equiv_1414 (scale bias s1 s2 : Int) :
    scale * (s1 + s2) + bias = scale * s1 + (scale * s2 + bias) := by
  rw [Int.mul_add]
  omega

/-- **Layer A Theorem (`resolve_layer_a_warp_perm_invariant_1414`)**:
    Multi-warp reduction over `Int` is invariant under splitting and swapping sub-schedules
    (`sumInt1414 (xs ++ ys) = sumInt1414 (ys ++ xs)`). -/
theorem resolve_layer_a_sum_append_1414 :
    ∀ (xs ys : List Int), sumInt1414 (xs ++ ys) = sumInt1414 xs + sumInt1414 ys
  | [], ys => by simp [sumInt1414]
  | x :: xs, ys => by
    simp only [List.cons_append, sumInt1414, resolve_layer_a_sum_append_1414 xs ys]
    omega

theorem resolve_layer_a_warp_perm_invariant_1414 (xs ys : List Int) :
    sumInt1414 (xs ++ ys) = sumInt1414 (ys ++ xs) := by
  rw [resolve_layer_a_sum_append_1414, resolve_layer_a_sum_append_1414]
  omega

/-- **Layer B Theorem (`resolve_layer_b_error_separation_1414`)**:
    Clean separation of structural equivalence (Layer A) from rounding error bounds (Layer B):
    1. If Layer A holds (`algFused = algRef`) and each implementation stays within its
       certified rounding envelope (`|fpFused - algFused| ≤ eps1`, `|fpRef - algRef| ≤ eps2`),
       then `|fpFused - fpRef| ≤ eps1 + eps2`.
    2. Conversely, if a structural bug creates an algebraic gap `|algFused - algRef| > eps1 + eps2`
       (even when both stay within their rounding envelopes `eps1, eps2`), then
       `|fpFused - fpRef| > 0`, proving no zero-tolerance check can falsely pass. -/
theorem resolve_layer_b_error_separation_1414
    (algFused algRef fpFused fpRef eps1 eps2 : Int)
    (hB1 : Int.natAbs (fpFused - algFused) ≤ eps1.toNat)
    (hB2 : Int.natAbs (fpRef - algRef) ≤ eps2.toNat) :
    (algFused = algRef → Int.natAbs (fpFused - fpRef) ≤ eps1.toNat + eps2.toNat) ∧
    (eps1.toNat + eps2.toNat < Int.natAbs (algFused - algRef) →
      0 < Int.natAbs (fpFused - fpRef)) := by
  constructor
  · intro hAlg
    subst hAlg
    omega
  · intro hGap
    omega

-- ============================================================================
-- 4. Emitted `LowRustIR` Guards (`generated_low_ir.rs`) & Equivalence Proofs
-- ============================================================================

def irTilePartition2DValid1414Expr : BoolExpr :=
  .and (.lt (.lit 0) (.var "rows"))
    (.and (.lt (.lit 0) (.var "cols"))
      (.and (.lt (.lit 0) (.var "tile_r"))
        (.and (.lt (.lit 0) (.var "tile_c"))
          (.and (.le (.var "cols") (.var "stride_r"))
            (.le (.var "rows") (.div (.lit u64MaxNat) (.var "stride_r")))))))

def irTilePartition2DValid1414Fn : FnDecl :=
  { name := "tile_partition_2d_valid_1414_ir"
    doc := "SSOT #1414 (cuTile Rust): validates non-empty, overflow-free 2D static tile partition."
    params :=
      [ ("rows", .u64), ("cols", .u64)
      , ("tile_r", .u64), ("tile_c", .u64)
      , ("stride_r", .u64) ]
    body := .retBool irTilePartition2DValid1414Expr }

def irTilePartitionGridDim1414Expr : U64Expr :=
  .ite (.eq (.var "tile") (.lit 0))
    (.lit 0)
    (.div (.satAdd (.var "extent") (.satSub (.var "tile") (.lit 1))) (.var "tile"))

def irTilePartitionGridDim1414Fn : FnDecl :=
  { name := "tile_partition_grid_dim_1414_ir"
    doc := "SSOT #1414 (cuTile Rust): fail-closed tile grid dimension ceil(extent / tile), returning 0 if tile == 0."
    params := [("extent", .u64), ("tile", .u64)]
    body := .retU64 irTilePartitionGridDim1414Expr }

def irTileRangesDisjoint1414Expr : BoolExpr :=
  .and (.lt (.var "lo1") (.var "hi1"))
    (.and (.lt (.var "lo2") (.var "hi2"))
      (.or (.le (.var "hi1") (.var "lo2")) (.le (.var "hi2") (.var "lo1"))))

def irTileRangesDisjoint1414Fn : FnDecl :=
  { name := "tile_ranges_disjoint_1414_ir"
    doc := "SSOT #1414 (cuTile Rust): strict half-open tile range disjointness [lo1,hi1) ∩ [lo2,hi2) = ∅."
    params := [("lo1", .u64), ("hi1", .u64), ("lo2", .u64), ("hi2", .u64)]
    body := .retBool irTileRangesDisjoint1414Expr }

def irTile2DLinearInBounds1414Expr : BoolExpr :=
  .and (.lt (.var "r") (.var "rows"))
    (.and (.lt (.var "c") (.var "cols"))
      (.and (.le (.var "cols") (.var "stride_r"))
        (.lt (.satAdd (.satMul (.var "r") (.var "stride_r")) (.var "c")) (.var "total_elems"))))

def irTile2DLinearInBounds1414Fn : FnDecl :=
  { name := "tile_2d_linear_in_bounds_1414_ir"
    doc := "SSOT #1414 (cuTile Rust): checks (r, c) fits within 2D tile shape and flat buffer length."
    params :=
      [ ("r", .u64), ("c", .u64), ("rows", .u64)
      , ("cols", .u64), ("stride_r", .u64), ("total_elems", .u64) ]
    body := .retBool irTile2DLinearInBounds1414Expr }

def irResolveErrorWithinEnvelope1414Expr : BoolExpr :=
  .le (.var "observed_ulp") (.var "bound_ulp")

def irResolveErrorWithinEnvelope1414Fn : FnDecl :=
  { name := "resolve_error_within_envelope_1414_ir"
    doc := "SSOT #1414 (RESOLVE Layer B): checks observed ULP/error sits within certified bound."
    params := [("observed_ulp", .u64), ("bound_ulp", .u64)]
    body := .retBool irResolveErrorWithinEnvelope1414Expr }

def irResolveBarrierOrderValid1414Expr : BoolExpr :=
  .and (.le (.var "writer_epoch") (.var "barrier_epoch"))
    (.le (.var "barrier_epoch") (.var "reader_epoch"))

def irResolveBarrierOrderValid1414Fn : FnDecl :=
  { name := "resolve_barrier_order_valid_1414_ir"
    doc := "SSOT #1414 (RESOLVE timing perturbation): shared-memory read is race-free iff writer_epoch <= barrier_epoch <= reader_epoch."
    params := [("writer_epoch", .u64), ("barrier_epoch", .u64), ("reader_epoch", .u64)]
    body := .retBool irResolveBarrierOrderValid1414Expr }

def irResolveSeedCountSufficient1414Expr : BoolExpr :=
  .le (.lit tilePartitionMinSeeds1414) (.var "n_seeds")

def irResolveSeedCountSufficient1414Fn : FnDecl :=
  { name := "resolve_seed_count_sufficient_1414_ir"
    doc := "SSOT #1414 (RESOLVE): requires >= 16 deterministic timing-perturbation schedule seeds."
    params := [("n_seeds", .u64)]
    body := .retBool irResolveSeedCountSufficient1414Expr }

def irResolveStepInBudget1414Expr : BoolExpr :=
  .lt (.var "step") (.var "limit")

def irResolveStepInBudget1414Fn : FnDecl :=
  { name := "resolve_step_in_budget_1414_ir"
    doc := "SSOT #1414 (RESOLVE): bounded loop / reduction step guard step < limit."
    params := [("step", .u64), ("limit", .u64)]
    body := .retBool irResolveStepInBudget1414Expr }

theorem ir_tile_ranges_disjoint_exact_1414 (env : Env) :
    evalBool env irTileRangesDisjoint1414Expr =
      tileRangesDisjoint1414
        (env.u64Val "lo1") (env.u64Val "hi1")
        (env.u64Val "lo2") (env.u64Val "hi2") := by
  apply Bool.eq_iff_iff.mpr
  simp [irTileRangesDisjoint1414Expr, tileRangesDisjoint1414, evalBool, evalU64, and_assoc]
  exact ⟨fun ⟨h1, h2, h3⟩ =>
      ⟨of_decide_eq_true h1, of_decide_eq_true h2, h3.imp of_decide_eq_true of_decide_eq_true⟩,
    fun ⟨h1, h2, h3⟩ =>
      ⟨decide_eq_true h1, decide_eq_true h2, h3.imp decide_eq_true decide_eq_true⟩⟩

theorem ir_tile_partition_2d_valid_exact_1414 (env : Env) :
    evalBool env irTilePartition2DValid1414Expr =
      validateTilePartition2D1414
        (env.u64Val "rows") (env.u64Val "cols")
        (env.u64Val "tile_r") (env.u64Val "tile_c")
        (env.u64Val "stride_r") := by
  apply Bool.eq_iff_iff.mpr
  have hMin0 : Nat.min u64MaxNat 0 = 0 := by decide
  have hMinMax : Nat.min u64MaxNat u64MaxNat = u64MaxNat := by decide
  by_cases hS : env.u64Val "stride_r" = 0
  · simp [irTilePartition2DValid1414Expr, validateTilePartition2D1414, evalBool, evalU64,
      hMin0, hS, and_assoc]
  · simp [irTilePartition2DValid1414Expr, validateTilePartition2D1414, evalBool, evalU64,
      hMin0, hMinMax, hS, and_assoc]
    intro _ _ _ _ _
    exact ⟨of_decide_eq_true, decide_eq_true⟩

/-- Constructive race witness: if a shared-memory barrier is missing (`barrier_epoch < writer_epoch`
    or `reader_epoch < barrier_epoch`), `resolve_barrier_order_valid_1414_ir` rejects the trace. -/
theorem resolve_missing_barrier_race_witness_1414 (env : Env) :
    (env.u64Val "barrier_epoch" < env.u64Val "writer_epoch" ∨
      env.u64Val "reader_epoch" < env.u64Val "barrier_epoch") →
    evalBool env irResolveBarrierOrderValid1414Expr = false := by
  intro hRace
  apply Bool.eq_false_iff.mpr
  simp [irResolveBarrierOrderValid1414Expr, evalBool, evalU64]
  intro h1
  have h1' := of_decide_eq_true h1
  exact decide_eq_false (by rcases hRace with ha | hb <;> omega)

def tilePartitionResolve1414Fns : List FnDecl :=
  [ irTilePartition2DValid1414Fn
  , irTilePartitionGridDim1414Fn
  , irTileRangesDisjoint1414Fn
  , irTile2DLinearInBounds1414Fn
  , irResolveErrorWithinEnvelope1414Fn
  , irResolveBarrierOrderValid1414Fn
  , irResolveSeedCountSufficient1414Fn
  , irResolveStepInBudget1414Fn ]

end LeanSonic.Proofs.TilePartitionResolve1414
