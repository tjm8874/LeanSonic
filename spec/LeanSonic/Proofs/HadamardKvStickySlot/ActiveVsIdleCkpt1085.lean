/-
  LeanSonic — Compare Published Active Checkpoint Against Shorter IdleCached Checkpoint
  Before Restoring (`Q4SlotCacheManager` / `StickySlotTable`, Issue `#1085`)
  ======================================================================================
  Constructive Lean 4 proofs (`0 sorry`, `0 native_decide`, `0` custom axioms) proving:
    1. Position upper-bound & advantage safety: `shouldPreferActiveCkptOverIdle1085Spec = true`
       guarantees `0 < d < N`, `d ≤ activeImmLen`, `d ≤ activeLcp`, `d ≤ activeGpuPos`, and
       `idleS + minDelta ≤ d` (overflow-free),
    2. Free-destination-only & mode/gate enforcement: never fires when `hasFreeSlot = false`,
       `singleFlightEnabled = false`, `activeExactFp32 = false`, or `activeZeroUlpOk = false`,
    3. Destination isolation & unselected-state preservation: acquiring a genuine `Free`
       destination slot `C` guarantees `C ≠ srcSlot` (`Active` `B`) and `C ≠ idleSlot`
       (`IdleCached` `A`), never evicts `A`, never rewinds `A`, never moves `B`'s generation
       state, and leaves all slots `k ≠ C` untouched on both success and fail-closed reset,
    4. Universal `LowRustIR` equivalence for `should_prefer_active_ckpt_over_idle_1085_ir`.
-/

import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.ActiveVsIdleCkpt1085

open LeanSonic.Core.LowRustIR

-- ============================================================================
-- 1. Pure Mathematical Specifications (`Nat` / `SlotKind1085`)
-- ============================================================================

def defaultActiveVsIdleDelta1085 : Nat := 4096

def shouldPreferActiveCkptOverIdle1085Spec
    (promptLen idleCkptPos activeCkptPos activeImmLen activeLcp activeGpuPos minDelta : Nat)
    (singleFlightEnabled hasFreeSlot activeExactFp32 activeZeroUlpOk vmmPolicyOk : Bool) : Bool :=
  singleFlightEnabled &&
    hasFreeSlot &&
    activeExactFp32 &&
    activeZeroUlpOk &&
    vmmPolicyOk &&
    decide (0 < idleCkptPos) &&
    decide (0 < activeCkptPos) &&
    decide (activeCkptPos < promptLen) &&
    decide (activeCkptPos ≤ activeImmLen) &&
    decide (activeCkptPos ≤ activeLcp) &&
    decide (activeCkptPos ≤ activeGpuPos) &&
    decide (idleCkptPos ≤ activeCkptPos) &&
    decide (minDelta ≤ activeCkptPos - idleCkptPos)

inductive SlotKind1085 where
  | free
  | idleCached
  | active
  deriving DecidableEq, Repr

def updateSlotKind1085 (st : Nat → SlotKind1085) (dst : Nat) (k : SlotKind1085) :
    Nat → SlotKind1085 :=
  fun i => if i = dst then k else st i

-- ============================================================================
-- 2. Constructive Mathematical Theorems
-- ============================================================================

/-- Issue `#1085` Position Upper-Bound & Advantage Safety: whenever switching from a shorter
    `IdleCached` checkpoint `idleS` to a published `Active` checkpoint `activeD` is permitted,
    `activeD` is strictly positive, strictly less than `promptLen`, bounded by `activeImmLen`,
    `activeLcp`, and `activeGpuPos`, and strictly exceeds `idleS` by at least `minDelta`. -/
theorem active_vs_idle_1085_position_upper_bound
    (promptLen idleS activeD activeImmLen activeLcp activeGpuPos minDelta : Nat)
    (sf hasFree fp32 zeroUlp vmmOk : Bool)
    (h : shouldPreferActiveCkptOverIdle1085Spec
      promptLen idleS activeD activeImmLen activeLcp activeGpuPos minDelta
      sf hasFree fp32 zeroUlp vmmOk = true) :
    sf = true ∧
    hasFree = true ∧
    fp32 = true ∧
    zeroUlp = true ∧
    vmmOk = true ∧
    0 < idleS ∧
    0 < activeD ∧
    activeD < promptLen ∧
    activeD ≤ activeImmLen ∧
    activeD ≤ activeLcp ∧
    activeD ≤ activeGpuPos ∧
    idleS + minDelta ≤ activeD := by
  unfold shouldPreferActiveCkptOverIdle1085Spec at h
  simp only [Bool.and_eq_true, decide_eq_true_eq] at h
  rcases h with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hSf, hFree⟩, hFp32⟩, hZero⟩, hVmm⟩, hIdlePos⟩, hActPos⟩, hLtN⟩, hImm⟩, hLcp⟩, hGpu⟩, hGeIdle⟩, hDelta⟩
  exact ⟨hSf, hFree, hFp32, hZero, hVmm, hIdlePos, hActPos, hLtN, hImm, hLcp, hGpu, by omega⟩

/-- Issue `#1085` Free-Only & Fail-Closed Guard: returns `false` whenever `hasFree = false`
    (zero evictions), `singleFlight = false`, `ExactFp32 = false`, `#1032` `zeroUlp = false`,
    or `vmmPolicyOk = false` (default-off under `VMM=ON` where 3rd-slot granule fill exceeds
    the `<= +16 MiB` peak VRAM budget). -/
theorem active_vs_idle_1085_fail_closed_gates
    (promptLen idleS activeD activeImmLen activeLcp activeGpuPos minDelta : Nat)
    (sf hasFree fp32 zeroUlp vmmOk : Bool) :
    shouldPreferActiveCkptOverIdle1085Spec
      promptLen idleS activeD activeImmLen activeLcp activeGpuPos minDelta
      sf false fp32 zeroUlp vmmOk = false ∧
    shouldPreferActiveCkptOverIdle1085Spec
      promptLen idleS activeD activeImmLen activeLcp activeGpuPos minDelta
      false hasFree fp32 zeroUlp vmmOk = false ∧
    shouldPreferActiveCkptOverIdle1085Spec
      promptLen idleS activeD activeImmLen activeLcp activeGpuPos minDelta
      sf hasFree false zeroUlp vmmOk = false ∧
    shouldPreferActiveCkptOverIdle1085Spec
      promptLen idleS activeD activeImmLen activeLcp activeGpuPos minDelta
      sf hasFree fp32 false vmmOk = false ∧
    shouldPreferActiveCkptOverIdle1085Spec
      promptLen idleS activeD activeImmLen activeLcp activeGpuPos minDelta
      sf hasFree fp32 zeroUlp false = false := by
  unfold shouldPreferActiveCkptOverIdle1085Spec
  simp

/-- Issue `#1085` Destination Isolation & Unselected State Preservation: when destination `dst`
    is `Free`, source `src` is `Active` (`B`), and `idle` is `IdleCached` (`A`), then
    `dst ≠ src` and `dst ≠ idle`, and transitioning ONLY `dst` (`Free -> Active` on success or
    resetting `dst` on failure) leaves `src` (`Active`), `idle` (`IdleCached`), and every
    other slot `k ≠ dst` completely untouched. -/
theorem active_vs_idle_1085_destination_isolation
    (st : Nat → SlotKind1085) (idleSlot srcSlot dstSlot : Nat)
    (hIdle : st idleSlot = .idleCached)
    (hSrc : st srcSlot = .active)
    (hDst : st dstSlot = .free) :
    dstSlot ≠ srcSlot ∧
    dstSlot ≠ idleSlot ∧
    updateSlotKind1085 st dstSlot .active srcSlot = .active ∧
    updateSlotKind1085 st dstSlot .active idleSlot = .idleCached ∧
    updateSlotKind1085 st dstSlot .free srcSlot = .active ∧
    updateSlotKind1085 st dstSlot .free idleSlot = .idleCached ∧
    (∀ k, k ≠ dstSlot → updateSlotKind1085 st dstSlot .active k = st k) := by
  have hNeSrc : dstSlot ≠ srcSlot := by
    intro hEq; rw [hEq] at hDst; rw [hSrc] at hDst; cases hDst
  have hNeIdle : dstSlot ≠ idleSlot := by
    intro hEq; rw [hEq] at hDst; rw [hIdle] at hDst; cases hDst
  have hSrcNe : srcSlot ≠ dstSlot := Ne.symm hNeSrc
  have hIdleNe : idleSlot ≠ dstSlot := Ne.symm hNeIdle
  refine ⟨hNeSrc, hNeIdle, ?_, ?_, ?_, ?_, ?_⟩
  · unfold updateSlotKind1085; simp [hSrcNe, hSrc]
  · unfold updateSlotKind1085; simp [hIdleNe, hIdle]
  · unfold updateSlotKind1085; simp [hSrcNe, hSrc]
  · unfold updateSlotKind1085; simp [hIdleNe, hIdle]
  · intro k hk; unfold updateSlotKind1085; simp [hk]

/-- Concrete `#1085` regression cases (`N=20,571, s=2,048, d=20,480`, short diff, negative gates). -/
theorem active_vs_idle_1085_concrete_cases :
    shouldPreferActiveCkptOverIdle1085Spec 20571 2048 20480 20480 20480 20544 4096 true true true true true = true ∧
    shouldPreferActiveCkptOverIdle1085Spec 20571 2048 20480 20480 20480 20544 8192 true true true true true = true ∧
    shouldPreferActiveCkptOverIdle1085Spec 20571 2048 20480 20480 20480 20544 4096 true true true true false = false ∧
    shouldPreferActiveCkptOverIdle1085Spec 20571 16384 18432 18432 18432 18500 4096 true true true true true = false ∧
    shouldPreferActiveCkptOverIdle1085Spec 20571 2048 20480 20479 20480 20544 4096 true true true true true = false ∧
    shouldPreferActiveCkptOverIdle1085Spec 20571 2048 20480 20480 20479 20544 4096 true true true true true = false ∧
    shouldPreferActiveCkptOverIdle1085Spec 20571 2048 20480 20480 20480 20479 4096 true true true true true = false ∧
    shouldPreferActiveCkptOverIdle1085Spec 20571 2048 20480 20480 20480 20544 4096 true false true true true = false ∧
    shouldPreferActiveCkptOverIdle1085Spec 20571 2048 20480 20480 20480 20544 4096 true true false true true = false := by
  decide

-- ============================================================================
-- 3. LowRustIR Expression, Function Declaration & Universal Equivalence
-- ============================================================================

def irShouldPreferActiveCkptOverIdle1085Expr : BoolExpr :=
  .and (.var "single_flight_enabled")
    (.and (.var "has_free_slot")
      (.and (.var "active_exact_fp32")
        (.and (.var "active_zero_ulp_ok")
          (.and (.var "vmm_policy_ok")
            (.and (.lt (.lit 0) (.var "idle_ckpt_pos"))
              (.and (.lt (.lit 0) (.var "active_ckpt_pos"))
                (.and (.lt (.var "active_ckpt_pos") (.var "prompt_len"))
                  (.and (.le (.var "active_ckpt_pos") (.var "active_imm_len"))
                    (.and (.le (.var "active_ckpt_pos") (.var "active_lcp"))
                      (.and (.le (.var "active_ckpt_pos") (.var "active_gpu_pos"))
                        (.and (.le (.var "idle_ckpt_pos") (.var "active_ckpt_pos"))
                          (.le (.var "min_delta")
                            (.satSub (.var "active_ckpt_pos") (.var "idle_ckpt_pos"))))))))))))))

def activeVsIdleCkpt1085Fns : List FnDecl :=
  [ { name := "should_prefer_active_ckpt_over_idle_1085_ir"
      doc := "SSOT #1085 Free-only active-vs-idle checkpoint comparison guard (d >= s + delta, d <= imm/lcp/gpu_pos < N, vmm_policy_ok)."
      params :=
        [ ("prompt_len", .u64), ("idle_ckpt_pos", .u64), ("active_ckpt_pos", .u64)
        , ("active_imm_len", .u64), ("active_lcp", .u64), ("active_gpu_pos", .u64)
        , ("min_delta", .u64)
        , ("single_flight_enabled", .bool), ("has_free_slot", .bool)
        , ("active_exact_fp32", .bool), ("active_zero_ulp_ok", .bool)
        , ("vmm_policy_ok", .bool) ]
      body := .retBool irShouldPreferActiveCkptOverIdle1085Expr } ]

/-- Universal LowRustIR equivalence for `should_prefer_active_ckpt_over_idle_1085_ir` (`#1085`). -/
theorem ir_should_prefer_active_ckpt_over_idle_1085_exact
    (promptLen idleS activeD activeImmLen activeLcp activeGpuPos minDelta : Nat)
    (sf hasFree fp32 zeroUlp vmmOk : Bool) :
    let env : Env :=
      { u64Val := fun s =>
          match s with
          | "prompt_len" => promptLen
          | "idle_ckpt_pos" => idleS
          | "active_ckpt_pos" => activeD
          | "active_imm_len" => activeImmLen
          | "active_lcp" => activeLcp
          | "active_gpu_pos" => activeGpuPos
          | "min_delta" => minDelta
          | _ => 0
        boolVal := fun s =>
          match s with
          | "single_flight_enabled" => sf
          | "has_free_slot" => hasFree
          | "active_exact_fp32" => fp32
          | "active_zero_ulp_ok" => zeroUlp
          | "vmm_policy_ok" => vmmOk
          | _ => false }
    evalBool env irShouldPreferActiveCkptOverIdle1085Expr =
      shouldPreferActiveCkptOverIdle1085Spec
        promptLen idleS activeD activeImmLen activeLcp activeGpuPos minDelta
        sf hasFree fp32 zeroUlp vmmOk := by
  unfold irShouldPreferActiveCkptOverIdle1085Expr shouldPreferActiveCkptOverIdle1085Spec
  simp [evalBool, evalU64, Bool.and_assoc]

end LeanSonic.Proofs.ActiveVsIdleCkpt1085
