/-
  Issue `#1568`: NemoChonk `max_tokens = 1` Exact-Resend Live GPU GDP Reuse
  ==========================================================================
  Clean-room Lean 4 SSOT & LowRustIR formalization (`0 sorry`, `0` custom axioms):

  - Models the monotonic GPU state generation (`gpuGen`), pinned slot binding (`slotGen`),
    position (`gpuPos`, `slotPos`), content (`gpuContent`, `slotContent`), and single-use
    reusability latch (`liveReusable`) across all 6 engine transitions:
      1. `opColdSaveMax1`: cold prefill + 66-region save + clean `max_new = 1`
      2. `opRestoreMax1`: full 66-region H2D restore + clean `max_new = 1`
      3. `opLiveSkipMax1`: live-GDP skip reuse (`0 B` H2D) + clean `max_new = 1`
      4. `opDecodeAdvance`: forward/verify decode step mutating GPU GDP state
      5. `opCorruptResetPos`: adversarial GDP mutation that rewinds `gpuPos` back to `slotPos`
      6. `opCancelOrEvict`: cancel / error / park / reset / slot eviction
  - Proves `GenSoundInv1568` is an inductive invariant across all 6 transitions, so whenever
    `ncExactResendLiveGdpSkipEligible1568 = true`, all 66 GPU GDP regions (`31,672,320 B`) are
    guaranteed bit-identical to the pinned slot (`gpuContent = slotContent ∧ gpuPos = slotPos`).
  - Proves by constructive counterexample (`position_only_check_unsound_counterexample_1568`)
    that checking `gpuPos = slotPos` without `gpuGen = slotGen` admits stale state under
    `opCorruptResetPos`.
-/

import LeanSonic.Core.HardwareAxioms
import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.NemoChonkLiveGdpReuse1568

open LeanSonic.Core.HardwareAxioms
open LeanSonic.Core.LowRustIR

-- ============================================================================
-- 1. Abstract State Machine & Generation-Invariant Proofs
-- ============================================================================

structure LiveGdpState1568 where
  gpuContent : Nat
  slotContent : Nat
  gpuGen : Nat
  slotGen : Nat
  gpuPos : Nat
  slotPos : Nat
  slotValid : Bool
  liveReusable : Bool
  deriving DecidableEq, Repr

/-- Safety invariant: whenever the slot is valid, marked live-reusable, and bound to a non-zero
    matching GPU generation, the live 66 GPU GDP regions and position equal the pinned slot. -/
def GenSoundInv1568 (s : LiveGdpState1568) : Prop :=
  s.slotValid = true →
  s.liveReusable = true →
  s.gpuGen ≠ 0 →
  s.gpuGen = s.slotGen →
  s.gpuContent = s.slotContent ∧ s.gpuPos = s.slotPos

def initState1568 : LiveGdpState1568 :=
  { gpuContent := 0
    slotContent := 0
    gpuGen := 1
    slotGen := 0
    gpuPos := 0
    slotPos := 0
    slotValid := false
    liveReusable := false }

def opColdSaveMax1 (s : LiveGdpState1568) (content pos : Nat) : LiveGdpState1568 :=
  let g := s.gpuGen + 1
  { gpuContent := content
    slotContent := content
    gpuGen := g
    slotGen := g
    gpuPos := pos
    slotPos := pos
    slotValid := true
    liveReusable := true }

def opRestoreMax1 (s : LiveGdpState1568) : LiveGdpState1568 :=
  if s.slotValid then
    let g := s.gpuGen + 1
    { s with
      gpuContent := s.slotContent
      gpuGen := g
      slotGen := g
      gpuPos := s.slotPos
      liveReusable := true }
  else
    { s with liveReusable := false }

def opLiveSkipMax1 (s : LiveGdpState1568) : LiveGdpState1568 :=
  if s.slotValid && s.liveReusable && decide (s.gpuGen ≠ 0) &&
     decide (s.gpuGen = s.slotGen) && decide (s.gpuPos = s.slotPos) then
    { s with liveReusable := true }
  else
    { s with liveReusable := false }

def opDecodeAdvance (s : LiveGdpState1568) (newContent delta : Nat) : LiveGdpState1568 :=
  { s with
    gpuContent := newContent
    gpuGen := s.gpuGen + 1
    gpuPos := s.gpuPos + delta
    liveReusable := false }

def opCorruptResetPos (s : LiveGdpState1568) (corruptContent : Nat) : LiveGdpState1568 :=
  { s with
    gpuContent := corruptContent
    gpuGen := s.gpuGen + 1
    gpuPos := s.slotPos
    liveReusable := false }

def opCancelOrEvict (s : LiveGdpState1568) (evictSlot : Bool) : LiveGdpState1568 :=
  { s with
    slotValid := if evictSlot then false else s.slotValid
    slotGen := if evictSlot then 0 else s.slotGen
    liveReusable := false }

inductive Op1568 where
  | coldSaveMax1 (content pos : Nat)
  | restoreMax1
  | liveSkipMax1
  | decodeAdvance (newContent delta : Nat)
  | corruptResetPos (corruptContent : Nat)
  | cancelOrEvict (evictSlot : Bool)

def step1568 (s : LiveGdpState1568) (op : Op1568) : LiveGdpState1568 :=
  match op with
  | .coldSaveMax1 c p => opColdSaveMax1 s c p
  | .restoreMax1 => opRestoreMax1 s
  | .liveSkipMax1 => opLiveSkipMax1 s
  | .decodeAdvance c d => opDecodeAdvance s c d
  | .corruptResetPos c => opCorruptResetPos s c
  | .cancelOrEvict e => opCancelOrEvict s e

/-- **Theorem 1 (`init_satisfies_inv_1568`)**: The initial engine state satisfies `GenSoundInv1568`. -/
theorem init_satisfies_inv_1568 : GenSoundInv1568 initState1568 := by
  intro hValid _ _ _
  simp [initState1568] at hValid

/-- **Theorem 2 (`step_preserves_inv_1568`)**: All 6 engine transitions preserve `GenSoundInv1568`. -/
theorem step_preserves_inv_1568 (s : LiveGdpState1568) (op : Op1568)
    (hInv : GenSoundInv1568 s) : GenSoundInv1568 (step1568 s op) := by
  cases op with
  | coldSaveMax1 c p => intro _ _ _ _; simp [step1568, opColdSaveMax1]
  | restoreMax1 =>
    simp only [step1568, opRestoreMax1]
    cases s.slotValid
    · intro _ hReuse _ _; simp at hReuse
    · intro _ _ _ _; simp
  | liveSkipMax1 =>
    simp only [step1568, opLiveSkipMax1]
    by_cases hC : (s.slotValid && s.liveReusable && decide (s.gpuGen ≠ 0) &&
      decide (s.gpuGen = s.slotGen) && decide (s.gpuPos = s.slotPos)) = true
    · simp only [hC, ite_true]
      simp only [Bool.and_eq_true, decide_eq_true_eq] at hC
      intro _ _ _ _; exact hInv hC.1.1.1.1 hC.1.1.1.2 hC.1.1.2 hC.1.2
    · simp only [hC]; intro _ hReuse _ _; simp at hReuse
  | decodeAdvance c d => intro _ hReuse _ _; simp [step1568, opDecodeAdvance] at hReuse
  | corruptResetPos c => intro _ hReuse _ _; simp [step1568, opCorruptResetPos] at hReuse
  | cancelOrEvict e => intro _ hReuse _ _; simp [step1568, opCancelOrEvict] at hReuse

/-- **Theorem 3 (`trace_preserves_inv_1568`)**: Any finite sequence of operations preserves `GenSoundInv1568`. -/
theorem trace_preserves_inv_1568 (ops : List Op1568) :
    GenSoundInv1568 (ops.foldl step1568 initState1568) := by
  have hAux : ∀ (s : LiveGdpState1568) (l : List Op1568),
      GenSoundInv1568 s → GenSoundInv1568 (l.foldl step1568 s) := by
    intro s l
    induction l generalizing s with
    | nil => intro h; exact h
    | cons hd tl ih =>
        intro h
        exact ih (step1568 s hd) (step_preserves_inv_1568 s hd h)
  exact hAux initState1568 ops init_satisfies_inv_1568

/-- **Theorem 4 (`position_only_check_unsound_counterexample_1568`)**:
    Checking `slotValid ∧ gpuPos = slotPos` without checking `gpuGen = slotGen` falsely
    accepts corrupted GPU state after `opCorruptResetPos`, whereas generation matching rejects it. -/
theorem position_only_check_unsound_counterexample_1568 :
    let s1 := opColdSaveMax1 initState1568 42 127
    let s2 := opCorruptResetPos s1 999
    s2.slotValid = true ∧
    s2.gpuPos = s2.slotPos ∧
    s2.gpuContent ≠ s2.slotContent ∧
    s2.gpuGen ≠ s2.slotGen ∧
    s2.liveReusable = false := by
  decide

-- ============================================================================
-- 2. Decision Predicates & Concrete Boundary Proofs
-- ============================================================================

def ncExactResendLiveGdpSkipEligible1568
    (exactResend1390Ok liveReusable : Bool)
    (gpuGen slotGen curPos slotPos : Nat)
    (liveTokensEq mtpKvPosEq pendingEmpty parityAndPtrsEq historyEq : Bool) : Bool :=
  exactResend1390Ok &&
  liveReusable &&
  decide (0 < gpuGen) &&
  decide (gpuGen = slotGen) &&
  decide (curPos = slotPos) &&
  liveTokensEq &&
  mtpKvPosEq &&
  pendingEmpty &&
  parityAndPtrsEq &&
  historyEq

def ncExactResendLiveGdpRepublish1568
    (slotValid allowReuse notCancelled notStepLoop : Bool)
    (clampedMaxNew gpuGen slotGen : Nat) : Bool :=
  slotValid &&
  allowReuse &&
  notCancelled &&
  notStepLoop &&
  decide (clampedMaxNew = 1) &&
  decide (0 < gpuGen) &&
  decide (gpuGen = slotGen)

/-- **Theorem 5 (`skip_eligible_implies_exact_match_1568`)**:
    On any state satisfying `GenSoundInv1568`, `ncExactResendLiveGdpSkipEligible1568 = true`
    guarantees `gpuContent = slotContent ∧ gpuPos = slotPos`. -/
theorem skip_eligible_implies_exact_match_1568
    (s : LiveGdpState1568)
    (hInv : GenSoundInv1568 s)
    (hSlotValid : s.slotValid = true)
    (exactResend1390Ok liveTokensEq mtpKvPosEq pendingEmpty parityAndPtrsEq historyEq : Bool)
    (hElig : ncExactResendLiveGdpSkipEligible1568
      exactResend1390Ok s.liveReusable s.gpuGen s.slotGen s.gpuPos s.slotPos
      liveTokensEq mtpKvPosEq pendingEmpty parityAndPtrsEq historyEq = true) :
    s.gpuContent = s.slotContent ∧ s.gpuPos = s.slotPos := by
  unfold ncExactResendLiveGdpSkipEligible1568 at hElig
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hElig
  have hGenNe : s.gpuGen ≠ 0 := by omega
  exact hInv hSlotValid hElig.1.1.1.1.1.1.1.1.2 hGenNe hElig.1.1.1.1.1.1.2

theorem live_gdp_reuse_concrete_boundaries_1568 :
    ncExactResendLiveGdpSkipEligible1568 true true 5 5 127 127 true true true true true = true ∧
    ncExactResendLiveGdpSkipEligible1568 true true 0 0 127 127 true true true true true = false ∧
    ncExactResendLiveGdpSkipEligible1568 true true 6 5 127 127 true true true true true = false ∧
    ncExactResendLiveGdpSkipEligible1568 true false 5 5 127 127 true true true true true = false ∧
    ncExactResendLiveGdpSkipEligible1568 true true 5 5 127 127 true true false true true = false ∧
    ncExactResendLiveGdpSkipEligible1568 true true 5 5 127 127 true true true false true = false ∧
    ncExactResendLiveGdpRepublish1568 true true true true 1 5 5 = true ∧
    ncExactResendLiveGdpRepublish1568 true true true true 2 5 5 = false ∧
    ncExactResendLiveGdpRepublish1568 true true true true 0 5 5 = false ∧
    ncExactResendLiveGdpRepublish1568 true true false true 1 5 5 = false ∧
    ncExactResendLiveGdpRepublish1568 true true true false 1 5 5 = false ∧
    ncExactResendLiveGdpRepublish1568 true true true true 1 6 5 = false := by
  decide

-- ============================================================================
-- 3. LowRustIR Verified Codegen Exports
-- ============================================================================

def irNcExactResendLiveGdpSkipEligible1568Fn : FnDecl :=
  { name := "nc_exact_resend_live_gdp_skip_eligible_1568_ir"
    doc := "SSOT #1568: authorize 0 B H2D live GPU GDP reuse on exact resend iff #1390 holds, live_reusable was set by clean max_new=1, gpu_gen==slot_gen>0, and pos/tokens/mtp/pending/parity+ptrs/history all match."
    params :=
      [ ("exact_resend_1390_ok", .bool)
      , ("live_reusable", .bool)
      , ("gpu_gen", .u64)
      , ("slot_gen", .u64)
      , ("cur_pos", .u64)
      , ("slot_pos", .u64)
      , ("live_tokens_eq", .bool)
      , ("mtp_kv_pos_eq", .bool)
      , ("pending_empty", .bool)
      , ("parity_and_ptrs_eq", .bool)
      , ("history_eq", .bool) ]
    body := .retBool
      (.and (.var "exact_resend_1390_ok")
        (.and (.var "live_reusable")
          (.and (.lt (.lit 0) (.var "gpu_gen"))
            (.and (.eq (.var "gpu_gen") (.var "slot_gen"))
              (.and (.eq (.var "cur_pos") (.var "slot_pos"))
                (.and (.var "live_tokens_eq")
                  (.and (.var "mtp_kv_pos_eq")
                    (.and (.var "pending_empty")
                      (.and (.var "parity_and_ptrs_eq")
                            (.var "history_eq")))))))))) }

def irNcExactResendLiveGdpRepublish1568Fn : FnDecl :=
  { name := "nc_exact_resend_live_gdp_republish_1568_ir"
    doc := "SSOT #1568: re-publish live GPU GDP reusability ONLY after clean non-cancelled non-step-loop clamped max_new == 1 with unchanged gpu_gen == slot_gen > 0."
    params :=
      [ ("slot_valid", .bool)
      , ("allow_reuse", .bool)
      , ("not_cancelled", .bool)
      , ("not_step_loop", .bool)
      , ("clamped_max_new", .u64)
      , ("gpu_gen", .u64)
      , ("slot_gen", .u64) ]
    body := .retBool
      (.and (.var "slot_valid")
        (.and (.var "allow_reuse")
          (.and (.var "not_cancelled")
            (.and (.var "not_step_loop")
              (.and (.eq (.var "clamped_max_new") (.lit 1))
                (.and (.lt (.lit 0) (.var "gpu_gen"))
                      (.eq (.var "gpu_gen") (.var "slot_gen")))))))) }

def nemoChonkLiveGdpReuse1568Fns : List FnDecl :=
  [ irNcExactResendLiveGdpSkipEligible1568Fn
  , irNcExactResendLiveGdpRepublish1568Fn ]

end LeanSonic.Proofs.NemoChonkLiveGdpReuse1568
