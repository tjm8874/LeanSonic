/-
  LeanSonic — Rust ⇄ CUDA/C FFI Pointer Provenance & Tree Borrows Non-Aliasing Contract (`#1318`)
  ===============================================================================================
  Clean-room Lean 4 SSOT formalization inspired by BorrowSanitizer (`arXiv:2612.19480`, CC BY 4.0):
    1. Algebraic Tree Borrows pointer-tag permission states (`Reserved`, `Active`, `Frozen`,
       `Disabled`) and async FFI transfer spans `(baseAddr, byteLen, isMut, inFlightStream)`.
    2. Disjointness invariant: concurrent FFI spans where either is mutable (`isMut = true`)
       must not overlap in byte address space, while concurrent read-only spans may overlap.
    3. In-flight async protection invariant: before stream/event synchronization completes
       (`inFlight = true`), any conflicting foreign/Rust reborrow transitions the tag to
       `Disabled` or is rejected by `ffiReborrowAllowedSpec`.
    4. Exact `LowRustIR` emission (`generated_low_ir.rs`) with machine-checked spec equivalence.
-/

import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.FfiBorrowContract

open LeanSonic.Core.HardwareAxioms
open LeanSonic.Core.LowRustIR

-- ============================================================================
-- 1. SSOT Constants (`#1318`)
-- ============================================================================

/-- Tree Borrows `Reserved` permission code (`0`: created from `&mut`, not yet written). -/
def ffiBorrowPermReserved1318 : Nat := 0

/-- Tree Borrows `Active` permission code (`1`: uniquely written / active mutable FFI target). -/
def ffiBorrowPermActive1318 : Nat := 1

/-- Tree Borrows `Frozen` permission code (`2`: shared read-only after foreign read). -/
def ffiBorrowPermFrozen1318 : Nat := 2

/-- Tree Borrows `Disabled` permission code (`3`: invalidated / UB on further access). -/
def ffiBorrowPermDisabled1318 : Nat := 3

/-- Maximum concurrent tracked in-flight FFI DMA spans in the CPU provenance probe (`64`). -/
def ffiBorrowMaxInflightSpans1318 : Nat := 64

-- ============================================================================
-- 2. Algebraic Data Types & Pure Mathematical Specifications
-- ============================================================================

/-- Tree Borrows permission lattice for an FFI-exposed Rust pointer tag (`#1318`). -/
inductive BorrowPerm where
  | reserved
  | active
  | frozen
  | disabled
  deriving Repr, DecidableEq

def BorrowPerm.toCode : BorrowPerm → Nat
  | .reserved => ffiBorrowPermReserved1318
  | .active   => ffiBorrowPermActive1318
  | .frozen   => ffiBorrowPermFrozen1318
  | .disabled => ffiBorrowPermDisabled1318

def BorrowPerm.ofCode (c : Nat) : BorrowPerm :=
  if c = ffiBorrowPermReserved1318 then .reserved
  else if c = ffiBorrowPermActive1318 then .active
  else if c = ffiBorrowPermFrozen1318 then .frozen
  else .disabled

/-- Byte-addressed host/device FFI transfer span (`#1318`). -/
structure FfiTransferSpan where
  baseAddr : Nat
  byteLen : Nat
  isMut : Bool
  inFlightStream : Nat
  deriving Repr, DecidableEq

/-- Valid FFI byte span: empty slices are always valid; non-empty slices require a non-null
    base pointer and non-wrapping `baseAddr + byteLen ≤ u64MaxNat`. -/
def ffiSpanValidSpec (baseAddr byteLen : Nat) : Bool :=
  decide (byteLen = 0 ∨ (baseAddr ≠ 0 ∧ byteLen ≤ u64MaxNat - baseAddr))

/-- Non-aliasing predicate between two concurrent FFI spans:
    - Two read-only spans (`!mutA && !mutB`) may overlap freely.
    - Empty spans (`lenA = 0` or `lenB = 0`) never alias.
    - Otherwise (at least one mutable write target, both non-empty), the half-open intervals
      `[baseA, baseA + lenA)` and `[baseB, baseB + lenB)` must be disjoint (`endA ≤ baseB ∨ endB ≤ baseA`)
      and both must be valid non-wrapping spans. -/
def ffiSpansNonAliasingSpec
    (baseA lenA : Nat) (mutA : Bool) (baseB lenB : Nat) (mutB : Bool) : Bool :=
  if !mutA && !mutB then
    true
  else if lenA = 0 || lenB = 0 then
    true
  else
    decide (
      baseA ≠ 0 ∧ baseB ≠ 0 ∧
      lenA ≤ u64MaxNat - baseA ∧ lenB ≤ u64MaxNat - baseB ∧
      (baseA + lenA ≤ baseB ∨ baseB + lenB ≤ baseA)
    )

/-- Clean-room Tree Borrows single-step state transition (`#1318`). -/
def treeBorrowTransition
    (perm : BorrowPerm) (isWrite isForeign isProtected : Bool) : BorrowPerm :=
  match perm, isForeign, isWrite with
  | .disabled, _, _         => .disabled
  | .reserved, false, false => .reserved
  | .reserved, false, true  => .active
  | .reserved, true,  false => .reserved
  | .reserved, true,  true  => .disabled
  | .active,   false, false => .active
  | .active,   false, true  => .active
  | .active,   true,  false => if isProtected then .disabled else .frozen
  | .active,   true,  true  => .disabled
  | .frozen,   false, false => .frozen
  | .frozen,   false, true  => .disabled
  | .frozen,   true,  false => .frozen
  | .frozen,   true,  true  => .disabled

/-- Numeric-code transition mirroring `treeBorrowTransition`. -/
def ffiTreeBorrowStepSpec (permCode : Nat) (isWrite isForeign isProtected : Bool) : Nat :=
  (treeBorrowTransition (BorrowPerm.ofCode permCode) isWrite isForeign isProtected).toCode

/-- Reborrow admission predicate under an FFI span's tag (`#1318`). -/
def ffiReborrowAllowedSpec
    (permCode : Nat) (inFlight spanIsMut reborrowIsMut : Bool) : Bool :=
  if permCode ≥ ffiBorrowPermDisabled1318 then
    false
  else if inFlight && (spanIsMut || reborrowIsMut) then
    false
  else if reborrowIsMut && permCode = ffiBorrowPermFrozen1318 then
    false
  else
    true

-- ============================================================================
-- 3. Universal Safety & Non-Aliasing Theorems (`0 sorry`, `0` custom axioms)
-- ============================================================================

theorem borrowPerm_roundtrip (p : BorrowPerm) : BorrowPerm.ofCode p.toCode = p := by
  cases p <;> rfl

theorem ffiSpansNonAliasing_shared_reads_ok
    (baseA lenA baseB lenB : Nat) :
    ffiSpansNonAliasingSpec baseA lenA false baseB lenB false = true := by
  simp [ffiSpansNonAliasingSpec]

theorem ffiSpansNonAliasing_symm
    (baseA lenA : Nat) (mutA : Bool) (baseB lenB : Nat) (mutB : Bool) :
    ffiSpansNonAliasingSpec baseA lenA mutA baseB lenB mutB =
    ffiSpansNonAliasingSpec baseB lenB mutB baseA lenA mutA := by
  unfold ffiSpansNonAliasingSpec
  cases mutA <;> cases mutB
  · rfl
  all_goals
    by_cases hA : lenA = 0 <;> by_cases hB : lenB = 0
    · simp [hA, hB]
    · simp [hA, hB]
    · simp [hA, hB]
    · simp only [Bool.not_true, Bool.not_false, Bool.and_false, Bool.false_and,
        Bool.false_eq_true, ↓reduceIte, hA, hB, decide_false, Bool.or_self]
      by_cases h :
        baseA ≠ 0 ∧ baseB ≠ 0 ∧ lenA ≤ u64MaxNat - baseA ∧ lenB ≤ u64MaxNat - baseB ∧
          (baseA + lenA ≤ baseB ∨ baseB + lenB ≤ baseA)
      · have h' :
          baseB ≠ 0 ∧ baseA ≠ 0 ∧ lenB ≤ u64MaxNat - baseB ∧ lenA ≤ u64MaxNat - baseA ∧
            (baseB + lenB ≤ baseA ∨ baseA + lenA ≤ baseB) :=
          ⟨h.2.1, h.1, h.2.2.2.1, h.2.2.1, h.2.2.2.2.symm⟩
        simp [h, h']
      · have h' :
          ¬ (baseB ≠ 0 ∧ baseA ≠ 0 ∧ lenB ≤ u64MaxNat - baseB ∧ lenA ≤ u64MaxNat - baseA ∧
            (baseB + lenB ≤ baseA ∨ baseA + lenA ≤ baseB)) :=
          fun hc => h ⟨hc.2.1, hc.1, hc.2.2.2.1, hc.2.2.1, hc.2.2.2.2.symm⟩
        simp [h, h']

theorem ffiSpansNonAliasing_sound_disjoint
    (baseA lenA : Nat) (mutA : Bool) (baseB lenB : Nat) (mutB : Bool)
    (hMut : mutA = true ∨ mutB = true)
    (hLenA : lenA > 0) (hLenB : lenB > 0)
    (hOk : ffiSpansNonAliasingSpec baseA lenA mutA baseB lenB mutB = true) :
    baseA + lenA ≤ baseB ∨ baseB + lenB ≤ baseA := by
  have hNotBothFalse : (!mutA && !mutB) = false := by
    rcases hMut with rfl | rfl <;> simp
  have hNeA : lenA ≠ 0 := Nat.ne_of_gt hLenA
  have hNeB : lenB ≠ 0 := Nat.ne_of_gt hLenB
  simp only [ffiSpansNonAliasingSpec, hNotBothFalse, Bool.false_eq_true, ↓reduceIte,
    hNeA, hNeB, decide_false, Bool.or_self, decide_eq_true_eq] at hOk
  exact hOk.2.2.2.2

theorem ffiSpansNonAliasing_overlap_mut_rejected
    (baseA lenA : Nat) (mutA : Bool) (baseB lenB : Nat) (mutB : Bool)
    (hMut : mutA = true ∨ mutB = true)
    (hLenA : lenA > 0) (hLenB : lenB > 0)
    (hOverlap1 : baseB < baseA + lenA) (hOverlap2 : baseA < baseB + lenB) :
    ffiSpansNonAliasingSpec baseA lenA mutA baseB lenB mutB = false := by
  cases h : ffiSpansNonAliasingSpec baseA lenA mutA baseB lenB mutB with
  | false => rfl
  | true =>
    have hDisj :=
      ffiSpansNonAliasing_sound_disjoint baseA lenA mutA baseB lenB mutB hMut hLenA hLenB h
    omega

theorem treeBorrow_disabled_absorbing (isWrite isForeign isProtected : Bool) :
    treeBorrowTransition .disabled isWrite isForeign isProtected = .disabled := by
  cases isWrite <;> cases isForeign <;> cases isProtected <;> rfl

theorem treeBorrow_protected_inflight_foreign_read_ub :
    treeBorrowTransition .active false true true = .disabled := rfl

theorem treeBorrow_protected_inflight_foreign_write_ub (p : BorrowPerm) :
    treeBorrowTransition p true true true = .disabled := by
  cases p <;> rfl

theorem treeBorrow_frozen_local_write_ub (isProtected : Bool) :
    treeBorrowTransition .frozen true false isProtected = .disabled := by
  cases isProtected <;> rfl

theorem ffiReborrow_inflight_mut_span_rejected
    (permCode : Nat) (reborrowIsMut : Bool) :
    ffiReborrowAllowedSpec permCode true true reborrowIsMut = false := by
  unfold ffiReborrowAllowedSpec
  by_cases h : permCode ≥ ffiBorrowPermDisabled1318 <;> simp [h]

theorem ffiReborrow_inflight_mut_reborrow_rejected
    (permCode : Nat) (spanIsMut : Bool) :
    ffiReborrowAllowedSpec permCode true spanIsMut true = false := by
  unfold ffiReborrowAllowedSpec
  by_cases h : permCode ≥ ffiBorrowPermDisabled1318 <;> simp [h]

theorem ffiReborrow_post_sync_active_allowed (spanIsMut reborrowIsMut : Bool) :
    ffiReborrowAllowedSpec ffiBorrowPermActive1318 false spanIsMut reborrowIsMut = true := by
  cases spanIsMut <;> cases reborrowIsMut <;> rfl

theorem ffiReborrow_disabled_always_rejected (inFlight spanIsMut reborrowIsMut : Bool) :
    ffiReborrowAllowedSpec ffiBorrowPermDisabled1318 inFlight spanIsMut reborrowIsMut = false := by
  cases inFlight <;> cases spanIsMut <;> cases reborrowIsMut <;> rfl

-- ============================================================================
-- 4. LowRustIR Codegen Functions (`generated_low_ir.rs`)
-- ============================================================================

def irFfiSpanValid1318Expr : BoolExpr :=
  .or (.eq (.var "byte_len") (.lit 0))
      (.and (.not (.eq (.var "base_addr") (.lit 0)))
            (.le (.var "byte_len") (.satSub (.lit u64MaxNat) (.var "base_addr"))))

def irFfiSpanValid1318Fn : FnDecl :=
  { name := "ffi_span_valid_1318_ir"
    doc := "SSOT #1318: validates that an FFI host/device byte span is empty or non-null and non-wrapping in u64."
    params := [("base_addr", .u64), ("byte_len", .u64)]
    body := .retBool irFfiSpanValid1318Expr }

def irFfiSpansNonAliasing1318Expr : BoolExpr :=
  .or (.and (.not (.var "mut_a")) (.not (.var "mut_b")))
    (.or (.or (.eq (.var "len_a") (.lit 0)) (.eq (.var "len_b") (.lit 0)))
      (.and (.not (.eq (.var "base_a") (.lit 0)))
        (.and (.not (.eq (.var "base_b") (.lit 0)))
          (.and (.le (.var "len_a") (.satSub (.lit u64MaxNat) (.var "base_a")))
            (.and (.le (.var "len_b") (.satSub (.lit u64MaxNat) (.var "base_b")))
              (.or (.le (.satAdd (.var "base_a") (.var "len_a")) (.var "base_b"))
                   (.le (.satAdd (.var "base_b") (.var "len_b")) (.var "base_a"))))))))

def irFfiSpansNonAliasing1318Fn : FnDecl :=
  { name := "ffi_spans_non_aliasing_1318_ir"
    doc := "SSOT #1318: verifies two concurrent FFI spans are non-aliasing (shared reads or disjoint valid byte ranges)."
    params :=
      [ ("base_a", .u64)
      , ("len_a", .u64)
      , ("mut_a", .bool)
      , ("base_b", .u64)
      , ("len_b", .u64)
      , ("mut_b", .bool) ]
    body := .retBool irFfiSpansNonAliasing1318Expr }

def irFfiTreeBorrowStep1318Expr : U64Expr :=
  .ite (.le (.lit ffiBorrowPermDisabled1318) (.var "perm_code"))
    (.lit ffiBorrowPermDisabled1318)
    (.ite (.var "is_foreign")
      (.ite (.var "is_write")
        (.lit ffiBorrowPermDisabled1318)
        (.ite (.eq (.var "perm_code") (.lit ffiBorrowPermActive1318))
          (.ite (.var "is_protected") (.lit ffiBorrowPermDisabled1318) (.lit ffiBorrowPermFrozen1318))
          (.var "perm_code")))
      (.ite (.var "is_write")
        (.ite (.eq (.var "perm_code") (.lit ffiBorrowPermFrozen1318))
          (.lit ffiBorrowPermDisabled1318)
          (.lit ffiBorrowPermActive1318))
        (.var "perm_code")))

def irFfiTreeBorrowStep1318Fn : FnDecl :=
  { name := "ffi_tree_borrow_step_1318_ir"
    doc := "SSOT #1318: Tree Borrows single-step pointer-tag permission transition for FFI provenance tracking."
    params :=
      [ ("perm_code", .u64)
      , ("is_write", .bool)
      , ("is_foreign", .bool)
      , ("is_protected", .bool) ]
    body := .retU64 irFfiTreeBorrowStep1318Expr }

def irFfiReborrowAllowed1318Expr : BoolExpr :=
  .and (.lt (.var "perm_code") (.lit ffiBorrowPermDisabled1318))
    (.and (.not (.and (.var "in_flight") (.or (.var "span_is_mut") (.var "reborrow_is_mut"))))
          (.not (.and (.var "reborrow_is_mut") (.eq (.var "perm_code") (.lit ffiBorrowPermFrozen1318)))))

def irFfiReborrowAllowed1318Fn : FnDecl :=
  { name := "ffi_reborrow_allowed_1318_ir"
    doc := "SSOT #1318: verifies whether a Rust reborrow under an FFI tag is permitted given in-flight DMA state."
    params :=
      [ ("perm_code", .u64)
      , ("in_flight", .bool)
      , ("span_is_mut", .bool)
      , ("reborrow_is_mut", .bool) ]
    body := .retBool irFfiReborrowAllowed1318Expr }

def ffiBorrowContract1318Fns : List FnDecl :=
  [ irFfiSpanValid1318Fn
  , irFfiSpansNonAliasing1318Fn
  , irFfiTreeBorrowStep1318Fn
  , irFfiReborrowAllowed1318Fn ]

-- ============================================================================
-- 5. LowRustIR ↔ Lean Specification Refinement Proofs
-- ============================================================================

theorem ir_ffi_span_valid_matches_spec_1318 (env : Env) :
    evalBool env irFfiSpanValid1318Expr =
      ffiSpanValidSpec (env.u64Val "base_addr") (env.u64Val "byte_len") := by
  have h0 : Nat.min u64MaxNat 0 = 0 := by decide
  have hMax : Nat.min u64MaxNat u64MaxNat = u64MaxNat := Nat.min_self u64MaxNat
  unfold irFfiSpanValid1318Expr ffiSpanValidSpec
  simp only [evalBool, evalU64, h0, hMax]
  by_cases hLen : env.u64Val "byte_len" = 0 <;>
    by_cases hBase : env.u64Val "base_addr" = 0 <;>
    by_cases hFit : env.u64Val "byte_len" ≤ u64MaxNat - env.u64Val "base_addr" <;>
    simp [hLen, hBase, hFit]

theorem ir_ffi_spans_non_aliasing_matches_spec_1318 (env : Env) :
    evalBool env irFfiSpansNonAliasing1318Expr =
      ffiSpansNonAliasingSpec
        (env.u64Val "base_a") (env.u64Val "len_a") (env.boolVal "mut_a")
        (env.u64Val "base_b") (env.u64Val "len_b") (env.boolVal "mut_b") := by
  have h0 : Nat.min u64MaxNat 0 = 0 := by decide
  have hMax : Nat.min u64MaxNat u64MaxNat = u64MaxNat := Nat.min_self u64MaxNat
  unfold irFfiSpansNonAliasing1318Expr ffiSpansNonAliasingSpec
  simp only [evalBool, evalU64, satAdd64, h0, hMax]
  cases hMA : env.boolVal "mut_a" <;> cases hMB : env.boolVal "mut_b"
  · simp
  all_goals
    by_cases hLA : env.u64Val "len_a" = 0 <;> by_cases hLB : env.u64Val "len_b" = 0
    · simp [hLA, hLB]
    · simp [hLA, hLB]
    · simp [hLA, hLB]
    · by_cases hBA : env.u64Val "base_a" = 0 <;> by_cases hBB : env.u64Val "base_b" = 0
      · simp [hLA, hLB, hBA, hBB]
      · simp [hLA, hLB, hBA, hBB]
      · simp [hLA, hLB, hBA, hBB]
      · by_cases hFA : env.u64Val "len_a" ≤ u64MaxNat - env.u64Val "base_a" <;>
          by_cases hFB : env.u64Val "len_b" ≤ u64MaxNat - env.u64Val "base_b"
        · have hSumA : u64MaxNat.min (env.u64Val "base_a" + env.u64Val "len_a") =
              env.u64Val "base_a" + env.u64Val "len_a" := Nat.min_eq_right (by omega)
          have hSumB : u64MaxNat.min (env.u64Val "base_b" + env.u64Val "len_b") =
              env.u64Val "base_b" + env.u64Val "len_b" := Nat.min_eq_right (by omega)
          simp [hLA, hLB, hBA, hBB, hFA, hFB, hSumA, hSumB]
        · simp [hLA, hLB, hBA, hBB, hFA, hFB]
        · simp [hLA, hLB, hBA, hBB, hFA, hFB]
        · simp [hLA, hLB, hBA, hBB, hFA, hFB]

theorem ir_ffi_tree_borrow_step_matches_spec_1318 (env : Env) :
    evalU64 env irFfiTreeBorrowStep1318Expr =
      ffiTreeBorrowStepSpec
        (env.u64Val "perm_code") (env.boolVal "is_write")
        (env.boolVal "is_foreign") (env.boolVal "is_protected") := by
  have h1 : Nat.min u64MaxNat ffiBorrowPermActive1318 = ffiBorrowPermActive1318 := by decide
  have h2 : Nat.min u64MaxNat ffiBorrowPermFrozen1318 = ffiBorrowPermFrozen1318 := by decide
  have h3 : Nat.min u64MaxNat ffiBorrowPermDisabled1318 = ffiBorrowPermDisabled1318 := by decide
  unfold irFfiTreeBorrowStep1318Expr ffiTreeBorrowStepSpec BorrowPerm.ofCode
  simp only [evalU64, evalBool, h1, h2, h3]
  generalize hp : env.u64Val "perm_code" = p
  match p with
  | 0 =>
    cases env.boolVal "is_write" <;> cases env.boolVal "is_foreign" <;>
      cases env.boolVal "is_protected" <;> rfl
  | 1 =>
    cases env.boolVal "is_write" <;> cases env.boolVal "is_foreign" <;>
      cases env.boolVal "is_protected" <;> rfl
  | 2 =>
    cases env.boolVal "is_write" <;> cases env.boolVal "is_foreign" <;>
      cases env.boolVal "is_protected" <;> rfl
  | n + 3 =>
    have hGe : ffiBorrowPermDisabled1318 ≤ n + 3 := by
      unfold ffiBorrowPermDisabled1318; omega
    have hNe0 : n + 3 ≠ ffiBorrowPermReserved1318 := by
      unfold ffiBorrowPermReserved1318; omega
    have hNe1 : n + 3 ≠ ffiBorrowPermActive1318 := by
      unfold ffiBorrowPermActive1318; omega
    have hNe2 : n + 3 ≠ ffiBorrowPermFrozen1318 := by
      unfold ffiBorrowPermFrozen1318; omega
    simp [hGe, hNe0, hNe1, hNe2, treeBorrowTransition, BorrowPerm.toCode]

theorem ir_ffi_reborrow_allowed_matches_spec_1318 (env : Env) :
    evalBool env irFfiReborrowAllowed1318Expr =
      ffiReborrowAllowedSpec
        (env.u64Val "perm_code") (env.boolVal "in_flight")
        (env.boolVal "span_is_mut") (env.boolVal "reborrow_is_mut") := by
  have h2 : Nat.min u64MaxNat ffiBorrowPermFrozen1318 = ffiBorrowPermFrozen1318 := by decide
  have h3 : Nat.min u64MaxNat ffiBorrowPermDisabled1318 = ffiBorrowPermDisabled1318 := by decide
  unfold irFfiReborrowAllowed1318Expr ffiReborrowAllowedSpec
  simp only [evalBool, evalU64, h2, h3]
  by_cases hGe : env.u64Val "perm_code" ≥ ffiBorrowPermDisabled1318
  · have hNotLt : ¬ (env.u64Val "perm_code" < ffiBorrowPermDisabled1318) := by omega
    simp [hGe, hNotLt]
  · have hLt3 : env.u64Val "perm_code" < 3 := by unfold ffiBorrowPermDisabled1318 at hGe; omega
    have hNotGe3 : ¬ (3 ≤ env.u64Val "perm_code") := by omega
    cases env.boolVal "in_flight" <;> cases env.boolVal "span_is_mut" <;>
      cases env.boolVal "reborrow_is_mut" <;>
      by_cases hEq2 : env.u64Val "perm_code" = 2 <;>
      simp [ffiBorrowPermFrozen1318, ffiBorrowPermDisabled1318, hLt3, hNotGe3, hEq2]

end LeanSonic.Proofs.FfiBorrowContract
