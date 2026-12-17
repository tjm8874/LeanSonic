/-
  LeanSonic — Auto-Park Purity Guard & NVMe Provenance Alignment (`#1113`)
  ========================================================================
  Constructive Lean 4 proofs (`0 sorry`, `0 native_decide`, `0` custom axioms) for:
    1. Pure `Auto` eviction eligibility `canAutoParkZeroUlp1113Spec` extending `#1067`
       (`canAutoParkZeroUlp1067`) with `purePrefillVerified` (`!slot_has_decode_tokens`).
    2. Pure NVMe provenance-aligned restore gate `shouldRestoreNvmeEntry1113Spec` aligning
       normal disk restore, `peek_best_zero_ulp_reuse_len`, and `#1097` tight-swap pre-pop
       on the same verified pure-prefill + `ExactFp32` + `#1032` law.
    3. Exact impossibility (`auto_park_decoded_rejected_by_1098_1113`): any decoded slot
       (`purePrefillVerified = false`, even when `heldLen = 65536` is `64`-aligned and
       `isExactFp32 = true`) is rejected by `canAutoParkZeroUlp1113Spec` AND can NEVER pass
       `#1098` `shouldTakeParkedRamFull1098Spec` under any future prompt length, respelling,
       or `max_b`.
    4. Zero hit loss on valid pure-prefill & cancelled pure-prefill slots
       (`auto_park_1113_preserves_pure_prefill_1113`).
    5. Unselected RAM pool state invariance & end-to-end `P` preservation under a `2 GiB`
       budget (`auto_park_decoded_preserves_ram_pool_and_revisit_1113`): when decoded `D`
       (`65,536` tok, `1.45 GiB`) is evicted while pure-prefill `P` (`65,536` tok, `1.45 GiB`)
       is parked in a `2 GiB` pool, `ramAutoParkStep1113` performs `0 B` D2H, leaves `entries`,
       `usedBytes`, `spareBytes`, `tick`, `restores`, and `evictions` IDENTICAL (no eviction
       of `P`), and a subsequent `P + 128` revisit restores `P` via `#1098`.
    6. Fail-closed NVMe provenance discipline (`nvme_restore_rejects_decoded_1113`).
    7. Universal `LowRustIR` equivalence for `can_auto_park_zero_ulp_1113_ir` and
       `should_restore_nvme_entry_1113_ir`.
-/

import LeanSonic.Core.LowRustIR
import LeanSonic.Proofs.HadamardKvStickySlot.PreEvictZeroUlp1067
import LeanSonic.Proofs.HadamardKvStickySlot.RamPreTakeGuard1098

namespace LeanSonic.Proofs.AutoParkPurityGuard1113

open LeanSonic.Core.LowRustIR
open LeanSonic.Proofs
open LeanSonic.Proofs.RamPreTakeGuard1098

-- ============================================================================
-- 1. Pure Specifications
-- ============================================================================

/-- Issue `#1113`: Pre-eviction `Auto` parking gate combining `#1067` (`heldLen` alignment +
    `ExactFp32`) with source slot purity (`purePrefillVerified = !slot_has_decode_tokens`). -/
def canAutoParkZeroUlp1113Spec
    (heldLen : Nat) (isExactFp32 purePrefillVerified : Bool) : Bool :=
  canAutoParkZeroUlp1067 heldLen isExactFp32 && purePrefillVerified

/-- Issue `#1113`: Unified NVMe provenance + mode + `#1032` restore gate aligning normal disk
    restore, pre-wait peek, and `#1097` pre-pop. -/
def shouldRestoreNvmeEntry1113Spec
    (entryPurePrefill currentGdnExactFp32 zeroUlp1032Ok : Bool) : Bool :=
  entryPurePrefill && currentGdnExactFp32 && zeroUlp1032Ok

-- ============================================================================
-- 2. Auto-Eviction RAM Pool State Transition (`#1113` + `#1098` + `#728`)
-- ============================================================================

structure AutoParkOutcome1113 where
  pool : RamParkPoolState1098
  parked : Bool
  d2hBytes : Nat
  skippedDecoded : Bool
  deriving Repr, DecidableEq

/-- Models `PromptParkMode::Auto` eviction of slot `d` into `RamParkPoolState1098`:
    - If `canAutoParkZeroUlp1113Spec` is `false`, returns BEFORE D2H / `drop_superseded` /
      LRU eviction (`d2hBytes = 0`, `pool` IDENTICAL).
    - Otherwise performs D2H (`d.residentBytes`) and inserts via `ramParkAfterPop1098`. -/
def ramAutoParkStep1113
    (s : RamParkPoolState1098) (d : RamParkedEntry1098) (isExactFp32 : Bool) :
    AutoParkOutcome1113 :=
  if canAutoParkZeroUlp1113Spec d.tokenLen isExactFp32 d.purePrefillVerified then
    let res := ramParkAfterPop1098 s d
    { pool := res.1
      parked := res.2
      d2hBytes := d.residentBytes
      skippedDecoded := false }
  else
    { pool := s
      parked := false
      d2hBytes := 0
      skippedDecoded := canAutoParkZeroUlp1067 d.tokenLen isExactFp32 && !d.purePrefillVerified }

-- ============================================================================
-- 3. Constructive Mathematical Theorems
-- ============================================================================

/-- Theorem 1 (`#1113` Decoded Rejection & `#1098` Unrestorability): Any decoded full slot
    (`purePrefillVerified = false`), even when `heldLen` is `64`-aligned and `isExactFp32 = true`,
    is rejected by `canAutoParkZeroUlp1113Spec` AND can NEVER pass `#1098`
    `shouldTakeParkedRamFull1098Spec` under any future prompt length, respelling, or `max_b`. -/
theorem auto_park_decoded_rejected_by_1098_1113
    (heldLen effPromptLen maxB : Nat)
    (isExactFp32 entryGdnExactFp32 currentGdnExactFp32 loopMatches : Bool) :
    canAutoParkZeroUlp1113Spec heldLen isExactFp32 false = false ∧
    shouldTakeParkedRamFull1098Spec
      effPromptLen heldLen maxB false entryGdnExactFp32 currentGdnExactFp32 loopMatches = false := by
  constructor
  · simp [canAutoParkZeroUlp1113Spec]
  · simp [shouldTakeParkedRamFull1098Spec, shouldTakeParkedRamEntry1098Spec]

/-- Theorem 2 (`#1113` Zero Hit Loss on Valid Pure-Prefill / Cancelled Pure-Prefill):
    Whenever `purePrefillVerified = true`, `#1113` agrees identically with `#1067`. -/
theorem auto_park_1113_preserves_pure_prefill_1113
    (heldLen : Nat) (isExactFp32 : Bool) :
    canAutoParkZeroUlp1113Spec heldLen isExactFp32 true =
      canAutoParkZeroUlp1067 heldLen isExactFp32 := by
  simp [canAutoParkZeroUlp1113Spec]

/-- Theorem 3 (`#1113` Unselected Pool State Invariance): Skipping a `64`-aligned decoded slot `d`
    under `Auto` performs `0 B` D2H, does not park `d`, sets `skippedDecoded = true`, and leaves
    the entire `RamParkPoolState1098` (`entries`, `usedBytes`, `spareBytes`, `tick`, `restores`,
    `evictions`) bit-for-bit unchanged. -/
theorem auto_park_decoded_preserves_pool_state_1113
    (s : RamParkPoolState1098) (d : RamParkedEntry1098)
    (hAligned : canAutoParkZeroUlp1067 d.tokenLen true = true)
    (hDec : d.purePrefillVerified = false) :
    let out := ramAutoParkStep1113 s d true
    out.pool = s ∧ out.parked = false ∧ out.d2hBytes = 0 ∧ out.skippedDecoded = true := by
  simp [ramAutoParkStep1113, canAutoParkZeroUlp1113Spec, hAligned, hDec]

/-- Theorem 4 (`#1113` End-to-End `2 GiB` Survival & `P + 128` Recovery): With `P` (`65,536` tok,
    pure prefill, `ExactFp32`, `1,451,151,576 B`) parked in a `2 GiB` (`2,147,483,648 B`) pool,
    evicting decoded `D` (`65,536` tok, `purePrefillVerified = false`, `1,451,151,576 B`) skips
    D2H (`0 B`), causes `0` evictions of `P`, and lets a subsequent `P + 128` revisit restore `P`
    via `#1098` (`restores = 1`, `usedBytes = 0`). -/
theorem auto_park_decoded_preserves_ram_pool_and_revisit_1113 :
    let pBytes : Nat := 1451151576
    let budget : Nat := 2147483648
    let p : RamParkedEntry1098 :=
      { entryId := 1
        tokenLen := 65536
        residentBytes := pBytes
        lastUsed := 1
        purePrefillVerified := true
        gdnExactFp32 := true
        loopPasses := 1 }
    let d : RamParkedEntry1098 :=
      { entryId := 2
        tokenLen := 65536
        residentBytes := pBytes
        lastUsed := 0
        purePrefillVerified := false
        gdnExactFp32 := true
        loopPasses := 1 }
    let s0 : RamParkPoolState1098 :=
      { entries := [p]
        budgetBytes := budget
        usedBytes := pBytes
        spareBytes := 0
        tick := 1
        restores := 0
        preTakeRejects := 0
        evictions := 0 }
    let ev := ramAutoParkStep1113 s0 d true
    let rev := ramPreTakeStep1098 ev.pool 0 (65536 + 128) 18432 1 true
    ev.d2hBytes = 0 ∧
    ev.parked = false ∧
    ev.skippedDecoded = true ∧
    ev.pool = s0 ∧
    rev.2 = some p ∧
    rev.1.entries = [] ∧
    rev.1.restores = 1 ∧
    rev.1.evictions = 0 := by
  decide

/-- Theorem 5 (`#1113` NVMe Provenance Fail-Closed): Any NVMe entry with `entryPurePrefill = false`
    is rejected by `shouldRestoreNvmeEntry1113Spec` regardless of runtime GDN mode or `#1032`. -/
theorem nvme_restore_rejects_decoded_1113
    (currentGdnExactFp32 zeroUlp1032Ok : Bool) :
    shouldRestoreNvmeEntry1113Spec false currentGdnExactFp32 zeroUlp1032Ok = false := by
  simp [shouldRestoreNvmeEntry1113Spec]

-- ============================================================================
-- 4. LowRustIR Codegen + Universal Equivalence
-- ============================================================================

def irCanAutoParkZeroUlp1113Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .and irCanAutoParkZeroUlp1067Expr (.var "pure_prefill_verified")

def irCanAutoParkZeroUlp1113Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "can_auto_park_zero_ulp_1113_ir"
    doc := "SSOT #1113 pre-eviction Auto-park gate: #1067 alignment/ExactFp32 AND pure_prefill_verified (!slot_has_decode_tokens)."
    params :=
      [ ("held_len", .u64)
      , ("is_exact_fp32", .bool)
      , ("pure_prefill_verified", .bool) ]
    body := .retBool irCanAutoParkZeroUlp1113Expr }

def irShouldRestoreNvmeEntry1113Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .and (.var "entry_pure_prefill")
    (.and (.var "current_gdn_exact_fp32") (.var "zero_ulp_1032_ok"))

def irShouldRestoreNvmeEntry1113Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "should_restore_nvme_entry_1113_ir"
    doc := "SSOT #1113 NVMe restore/peek provenance gate: verified pure-prefill AND ExactFp32 AND #1032."
    params :=
      [ ("entry_pure_prefill", .bool)
      , ("current_gdn_exact_fp32", .bool)
      , ("zero_ulp_1032_ok", .bool) ]
    body := .retBool irShouldRestoreNvmeEntry1113Expr }

def autoParkPurityGuard1113Fns : List LeanSonic.Core.LowRustIR.FnDecl :=
  [ irCanAutoParkZeroUlp1113Fn, irShouldRestoreNvmeEntry1113Fn ]

/-- Theorem 6 (`#1113` Universal LowRustIR Equivalence for `can_auto_park_zero_ulp_1113_ir`). -/
theorem ir_can_auto_park_zero_ulp_1113_exact
    (heldLen : Nat) (isExactFp32 purePrefillVerified : Bool) :
    let env : LeanSonic.Core.LowRustIR.Env :=
      { u64Val := fun s => if s = "held_len" then heldLen else 0
        boolVal := fun s =>
          match s with
          | "is_exact_fp32" => isExactFp32
          | "pure_prefill_verified" => purePrefillVerified
          | _ => false }
    LeanSonic.Core.LowRustIR.evalBool env irCanAutoParkZeroUlp1113Expr =
      canAutoParkZeroUlp1113Spec heldLen isExactFp32 purePrefillVerified := by
  have h0 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 0 = 0 := by decide
  have h64 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 64 = 64 := by decide
  have h64Ne : ((64 : Nat) == 0) = false := by decide
  unfold irCanAutoParkZeroUlp1113Expr irCanAutoParkZeroUlp1067Expr
    canAutoParkZeroUlp1113Spec canAutoParkZeroUlp1067
  simp only [LeanSonic.Core.LowRustIR.evalBool, LeanSonic.Core.LowRustIR.evalU64,
    h0, h64, h64Ne, Bool.false_eq_true, ↓reduceIte]

/-- Theorem 7 (`#1113` Universal LowRustIR Equivalence for `should_restore_nvme_entry_1113_ir`). -/
theorem ir_should_restore_nvme_entry_1113_exact
    (entryPurePrefill currentGdnExactFp32 zeroUlp1032Ok : Bool) :
    let env : LeanSonic.Core.LowRustIR.Env :=
      { u64Val := fun _ => 0
        boolVal := fun s =>
          match s with
          | "entry_pure_prefill" => entryPurePrefill
          | "current_gdn_exact_fp32" => currentGdnExactFp32
          | "zero_ulp_1032_ok" => zeroUlp1032Ok
          | _ => false }
    LeanSonic.Core.LowRustIR.evalBool env irShouldRestoreNvmeEntry1113Expr =
      shouldRestoreNvmeEntry1113Spec entryPurePrefill currentGdnExactFp32 zeroUlp1032Ok := by
  unfold irShouldRestoreNvmeEntry1113Expr shouldRestoreNvmeEntry1113Spec
  cases entryPurePrefill <;> cases currentGdnExactFp32 <;> cases zeroUlp1032Ok <;> rfl

end LeanSonic.Proofs.AutoParkPurityGuard1113
