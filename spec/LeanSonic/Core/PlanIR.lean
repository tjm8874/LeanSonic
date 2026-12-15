/-
  LeanSonic v3.0.0 — Layer 1 Verified Execution Plan Bytecode (`Core/PlanIR.lean`)
  ================================================================================
  Upper-layer declarative Execution Plan IR compiled & causally verified in Lean 4,
  exported to Rust via static C-FFI (`Export/PlanFfi.lean`) as fixed-width 64-bit
  opcodes (`encodePlanOp`) so the thin Layer 3 CUDA shell executes only proved schedules.

  Guarantees proved in Lean 4 (`0 sorry`, `0 custom axiom`, `0 partial`):
  - Every `waitEvent(e)` has a causally prior `recordEvent(e)`.
  - Every `engramInject` has a causally prior `engramPrefetch`.
  - Visit indices are monotonically non-decreasing.
  - Every compute kernel op has valid hardware grid/block bounds (`1..65535`, `1..1024`).
  - Planted-fault mutants (missing `recordEvent`, `engramInject` before `engramPrefetch`,
    non-monotonic visit) are provably rejected (`verifyPlanCausalOrder = false`).
-/

import LeanSonic.Core.HardwareAxioms
import LeanSonic.Policy.ModelAndServingPolicy

namespace LeanSonic.Core.PlanIR

open LeanSonic.Core.HardwareAxioms
open LeanSonic.Policy.ModelAndServing

/-- Closed opcode table for Layer 1 -> Layer 3 verified Execution Plans. -/
inductive PlanOpKind where
  | prefillBf16Tc
  | prefillNvfp4StreamK
  | prefillI8Tc
  | decodeQ4Gemv
  | moeDualRegime
  | recordEvent
  | waitEvent
  | engramPrefetch
  | engramInject
  deriving DecidableEq, Repr

def PlanOpKind.code : PlanOpKind → Nat
  | .prefillBf16Tc       => 1
  | .prefillNvfp4StreamK => 2
  | .prefillI8Tc         => 3
  | .decodeQ4Gemv        => 4
  | .moeDualRegime       => 5
  | .recordEvent         => 6
  | .waitEvent           => 7
  | .engramPrefetch      => 8
  | .engramInject        => 9

def PlanOpKind.isCompute : PlanOpKind → Bool
  | .prefillBf16Tc       => true
  | .prefillNvfp4StreamK => true
  | .prefillI8Tc         => true
  | .decodeQ4Gemv        => true
  | .moeDualRegime       => true
  | _                    => false

/-- A single verified execution-plan instruction. -/
structure PlanOp where
  opKind : PlanOpKind
  visitIdx : Nat
  layerId : Nat
  eventOrParam : Nat
  gridX : Nat
  blockX : Nat
  smemOptIn : Bool
  deriving DecidableEq, Repr

/-- Compact 64-bit C-ABI instruction encoding (`0` is reserved for invalid / EOF, `#926`):
    - bits `0..3`   (4b)  : `opKind.code` (`1..9`)
    - bits `4..9`   (6b)  : `visitIdx % 64`
    - bits `10..15` (6b)  : `layerId % 64`
    - bits `16..23` (8b)  : `eventOrParam % 256`
    - bits `24..39` (16b) : `gridX % 65536`
    - bits `40..50` (11b) : `blockX % 2048` (losslessly encodes full `0..=1024` Blackwell CTA ceiling!)
    - bit  `51`     (1b)  : `smemOptIn` (`0` or `1`) -/
def encodePlanOp (op : PlanOp) : Nat :=
  op.opKind.code +
    16 * (
      (op.visitIdx % 64)
      + (op.layerId % 64) * 64
      + (op.eventOrParam % 256) * 4096
      + (op.gridX % 65536) * 1048576
      + (op.blockX % 2048) * 68719476736
      + (if op.smemOptIn then 1 else 0) * 140737488355328
    )

def decodePlanOpKindCode (word : Nat) : Nat :=
  word % 16

def decodePlanOpVisitIdx (word : Nat) : Nat :=
  (word / 2 ^ 4) % 64

def decodePlanOpLayerId (word : Nat) : Nat :=
  (word / 2 ^ 10) % 64

def decodePlanOpEventOrParam (word : Nat) : Nat :=
  (word / 2 ^ 16) % 256

def decodePlanOpGridX (word : Nat) : Nat :=
  (word / 2 ^ 24) % 65536

def decodePlanOpBlockX (word : Nat) : Nat :=
  (word / 2 ^ 40) % 2048

def decodePlanOpSmemOptIn (word : Nat) : Bool :=
  (word / 2 ^ 51) % 2 = 1

theorem encode_plan_op_kind_roundtrip (op : PlanOp) :
    decodePlanOpKindCode (encodePlanOp op) = op.opKind.code := by
  unfold decodePlanOpKindCode encodePlanOp
  rw [Nat.add_mul_mod_self_left]
  cases op.opKind <;> decide

/-- Full-field lossless roundtrip theorem (`#926`): for ANY valid `PlanOp` including
    `blockX = 1024` (full Blackwell CTA ceiling), every field decodes identically after packing. -/
theorem encode_plan_op_full_roundtrip_926 (op : PlanOp)
    (hV : op.visitIdx < 64)
    (hL : op.layerId < 64)
    (hE : op.eventOrParam < 256)
    (hG : op.gridX < 65536)
    (hB : op.blockX ≤ 1024) :
    let w := encodePlanOp op
    decodePlanOpKindCode w = op.opKind.code ∧
    decodePlanOpVisitIdx w = op.visitIdx ∧
    decodePlanOpLayerId w = op.layerId ∧
    decodePlanOpEventOrParam w = op.eventOrParam ∧
    decodePlanOpGridX w = op.gridX ∧
    decodePlanOpBlockX w = op.blockX ∧
    decodePlanOpSmemOptIn w = op.smemOptIn := by
  have hCode : op.opKind.code < 16 := by cases op.opKind <;> decide
  have hB2048 : op.blockX < 2048 := Nat.lt_of_le_of_lt hB (by decide)
  have hSm : (if op.smemOptIn then 1 else 0) < 2 := by cases op.smemOptIn <;> decide
  dsimp only
  unfold encodePlanOp decodePlanOpKindCode decodePlanOpVisitIdx decodePlanOpLayerId
    decodePlanOpEventOrParam decodePlanOpGridX decodePlanOpBlockX decodePlanOpSmemOptIn
  rw [Nat.mod_eq_of_lt hV, Nat.mod_eq_of_lt hL, Nat.mod_eq_of_lt hE,
      Nat.mod_eq_of_lt hG, Nat.mod_eq_of_lt hB2048]
  have h_horner : op.opKind.code + 16 * (op.visitIdx + op.layerId * 64 + op.eventOrParam * 4096 +
        op.gridX * 1048576 + op.blockX * 68719476736 +
        (if op.smemOptIn then 1 else 0) * 140737488355328)
      = op.opKind.code + 2 ^ 4 * (op.visitIdx + 64 * (op.layerId + 64 * (op.eventOrParam +
          256 * (op.gridX + 65536 * (op.blockX + 2048 * (if op.smemOptIn then 1 else 0)))))) := by
    omega
  have h_div4 : (op.opKind.code + 16 * (op.visitIdx + op.layerId * 64 + op.eventOrParam * 4096 +
        op.gridX * 1048576 + op.blockX * 68719476736 +
        (if op.smemOptIn then 1 else 0) * 140737488355328)) / 2 ^ 4
      = op.visitIdx + 64 * (op.layerId + 64 * (op.eventOrParam +
          256 * (op.gridX + 65536 * (op.blockX + 2048 * (if op.smemOptIn then 1 else 0))))) := by
    rw [h_horner, Nat.add_mul_div_left _ _ (by decide), Nat.div_eq_of_lt hCode, Nat.zero_add]
  have h_div10 : (op.opKind.code + 16 * (op.visitIdx + op.layerId * 64 + op.eventOrParam * 4096 +
        op.gridX * 1048576 + op.blockX * 68719476736 +
        (if op.smemOptIn then 1 else 0) * 140737488355328)) / 2 ^ 10
      = op.layerId + 64 * (op.eventOrParam +
          256 * (op.gridX + 65536 * (op.blockX + 2048 * (if op.smemOptIn then 1 else 0)))) := by
    have h2 : (2 ^ 10 : Nat) = 2 ^ 4 * 64 := by decide
    rw [h2, ← Nat.div_div_eq_div_mul, h_div4, Nat.add_mul_div_left _ _ (by decide), Nat.div_eq_of_lt hV, Nat.zero_add]
  have h_div16 : (op.opKind.code + 16 * (op.visitIdx + op.layerId * 64 + op.eventOrParam * 4096 +
        op.gridX * 1048576 + op.blockX * 68719476736 +
        (if op.smemOptIn then 1 else 0) * 140737488355328)) / 2 ^ 16
      = op.eventOrParam +
          256 * (op.gridX + 65536 * (op.blockX + 2048 * (if op.smemOptIn then 1 else 0))) := by
    have h2 : (2 ^ 16 : Nat) = 2 ^ 10 * 64 := by decide
    rw [h2, ← Nat.div_div_eq_div_mul, h_div10, Nat.add_mul_div_left _ _ (by decide), Nat.div_eq_of_lt hL, Nat.zero_add]
  have h_div24 : (op.opKind.code + 16 * (op.visitIdx + op.layerId * 64 + op.eventOrParam * 4096 +
        op.gridX * 1048576 + op.blockX * 68719476736 +
        (if op.smemOptIn then 1 else 0) * 140737488355328)) / 2 ^ 24
      = op.gridX + 65536 * (op.blockX + 2048 * (if op.smemOptIn then 1 else 0)) := by
    have h2 : (2 ^ 24 : Nat) = 2 ^ 16 * 256 := by decide
    rw [h2, ← Nat.div_div_eq_div_mul, h_div16, Nat.add_mul_div_left _ _ (by decide), Nat.div_eq_of_lt hE, Nat.zero_add]
  have h_div40 : (op.opKind.code + 16 * (op.visitIdx + op.layerId * 64 + op.eventOrParam * 4096 +
        op.gridX * 1048576 + op.blockX * 68719476736 +
        (if op.smemOptIn then 1 else 0) * 140737488355328)) / 2 ^ 40
      = op.blockX + 2048 * (if op.smemOptIn then 1 else 0) := by
    have h2 : (2 ^ 40 : Nat) = 2 ^ 24 * 65536 := by decide
    rw [h2, ← Nat.div_div_eq_div_mul, h_div24, Nat.add_mul_div_left _ _ (by decide), Nat.div_eq_of_lt hG, Nat.zero_add]
  have h_div51 : (op.opKind.code + 16 * (op.visitIdx + op.layerId * 64 + op.eventOrParam * 4096 +
        op.gridX * 1048576 + op.blockX * 68719476736 +
        (if op.smemOptIn then 1 else 0) * 140737488355328)) / 2 ^ 51
      = (if op.smemOptIn then 1 else 0) := by
    have h2 : (2 ^ 51 : Nat) = 2 ^ 40 * 2048 := by decide
    rw [h2, ← Nat.div_div_eq_div_mul, h_div40, Nat.add_mul_div_left _ _ (by decide), Nat.div_eq_of_lt hB2048, Nat.zero_add]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hCode]
  · rw [h_div4, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hV]
  · rw [h_div10, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hL]
  · rw [h_div16, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hE]
  · rw [h_div24, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hG]
  · rw [h_div40, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hB2048]
  · rw [h_div51, Nat.mod_eq_of_lt hSm]
    cases op.smemOptIn <;> rfl

/-- Causal DAG & launch-bounds verifier for an Execution Plan instruction list. -/
def verifyPlanCausalOrderAux
    (recordedEvents : List Nat)
    (engramPrefetched : Bool)
    (lastVisit : Nat)
    (started : Bool) : List PlanOp → Bool
  | [] => true
  | op :: rest =>
    let monoOk := (!started) || decide (lastVisit ≤ op.visitIdx)
    let dimsOk :=
      if op.opKind.isCompute then
        decide (0 < op.gridX) && decide (op.gridX ≤ 65535) &&
        decide (0 < op.blockX) && decide (op.blockX ≤ 1024)
      else
        true
    let causalOk :=
      match op.opKind with
      | .waitEvent    => recordedEvents.contains op.eventOrParam
      | .engramInject => engramPrefetched
      | _             => true
    if !(monoOk && dimsOk && causalOk) then
      false
    else
      let nextEvents :=
        match op.opKind with
        | .recordEvent => op.eventOrParam :: recordedEvents
        | _            => recordedEvents
      let nextEngram :=
        match op.opKind with
        | .engramPrefetch => true
        | _               => engramPrefetched
      verifyPlanCausalOrderAux nextEvents nextEngram op.visitIdx true rest

def verifyPlanCausalOrder (ops : List PlanOp) : Bool :=
  verifyPlanCausalOrderAux [] false 0 false ops

/-- Compiled verified Inkling-2-Mini decode+MoE ping-pong schedule segment (parameterized by `smCount`). -/
def compileInkling2MiniPlan (smCount : Nat) : List PlanOp :=
  let gGemv := ceilDivTotal 16480 16
  let gMoe := Nat.min smCount 128
  [ { opKind := .recordEvent,   visitIdx := 0, layerId := 0,  eventOrParam := 1, gridX := 0,     blockX := 0,   smemOptIn := false }
  , { opKind := .decodeQ4Gemv,  visitIdx := 0, layerId := 0,  eventOrParam := 1, gridX := gGemv, blockX := 256, smemOptIn := false }
  , { opKind := .waitEvent,     visitIdx := 0, layerId := 0,  eventOrParam := 1, gridX := 0,     blockX := 0,   smemOptIn := false }
  , { opKind := .moeDualRegime, visitIdx := 0, layerId := 0,  eventOrParam := 2, gridX := gMoe,  blockX := 256, smemOptIn := false }
  , { opKind := .recordEvent,   visitIdx := 1, layerId := 1,  eventOrParam := 2, gridX := 0,     blockX := 0,   smemOptIn := false }
  , { opKind := .decodeQ4Gemv,  visitIdx := 1, layerId := 1,  eventOrParam := 1, gridX := gGemv, blockX := 256, smemOptIn := false }
  , { opKind := .waitEvent,     visitIdx := 1, layerId := 1,  eventOrParam := 2, gridX := 0,     blockX := 0,   smemOptIn := false }
  , { opKind := .moeDualRegime, visitIdx := 1, layerId := 1,  eventOrParam := 2, gridX := gMoe,  blockX := 256, smemOptIn := false }
  ]

/-- Compiled verified Qwen4 3:1 GDN+QSA + Engram prefill schedule (parameterized by `smCount`).
    Issues `engramPrefetch` at visit `0` (`ENGRAM_PREFETCH_ISSUE_VISIT = 0`), overlaps NVFP4
    Stream-K (`grid_x = smCount`, `55,296 B` dynamic SMEM opt-in) & BF16 TC (`32x32` tiles),
    and synchronizes via `event 1` before `engramInject` at visit `1` (`ENGRAM_RESIDUAL_INJECT_VISIT = 1`). -/
def compileQwen4EngramPlan (smCount : Nat) : List PlanOp :=
  [ { opKind := .engramPrefetch,      visitIdx := 0, layerId := 0, eventOrParam := 1, gridX := 0,       blockX := 0,   smemOptIn := false }
  , { opKind := .recordEvent,         visitIdx := 0, layerId := 0, eventOrParam := 1, gridX := 0,       blockX := 0,   smemOptIn := false }
  , { opKind := .prefillNvfp4StreamK, visitIdx := 0, layerId := 0, eventOrParam := 0, gridX := smCount, blockX := 256, smemOptIn := true  }
  , { opKind := .prefillBf16Tc,       visitIdx := 0, layerId := 1, eventOrParam := 1, gridX := 32,      blockX := 256, smemOptIn := false }
  , { opKind := .waitEvent,           visitIdx := 1, layerId := 1, eventOrParam := 1, gridX := 0,       blockX := 0,   smemOptIn := false }
  , { opKind := .engramInject,        visitIdx := 1, layerId := 1, eventOrParam := 1, gridX := 0,       blockX := 0,   smemOptIn := false }
  , { opKind := .moeDualRegime,       visitIdx := 1, layerId := 1, eventOrParam := 2, gridX := smCount, blockX := 256, smemOptIn := false }
  ]

def compileModelPlan (modelId smCount : Nat) : List PlanOp :=
  if smCount == 0 || smCount > 65535 then
    []
  else if modelId == 0 then
    compileInkling2MiniPlan smCount
  else if modelId == 1 then
    compileQwen4EngramPlan smCount
  else
    []

def listGetOpt {α : Type} : List α → Nat → Option α
  | [], _ => none
  | x :: _, 0 => some x
  | _ :: xs, n + 1 => listGetOpt xs n

def compileModelPlanOpPacked (modelId smCount opIdx : Nat) : Nat :=
  match listGetOpt (compileModelPlan modelId smCount) opIdx with
  | some op => encodePlanOp op
  | none    => 0

def verifyModelPlan (modelId smCount : Nat) : Bool :=
  let ops := compileModelPlan modelId smCount
  (!ops.isEmpty) && verifyPlanCausalOrder ops

/-- Planted-fault test plans for Red-Control runtime & formal verification:
    - `faultKind = 0`: missing `recordEvent(1)` before `waitEvent(1)`
    - `faultKind = 1`: `engramInject` issued before `engramPrefetch`
    - `faultKind = 2`: non-monotonic visit index (`visit 2` followed by `visit 1`)
    - `_`: zero-grid compute op (`gridX = 0`). -/
def faultInjectedPlan (faultKind : Nat) : List PlanOp :=
  if faultKind == 0 then
    [ { opKind := .waitEvent, visitIdx := 0, layerId := 0, eventOrParam := 1, gridX := 0, blockX := 0, smemOptIn := false } ]
  else if faultKind == 1 then
    [ { opKind := .engramInject, visitIdx := 0, layerId := 0, eventOrParam := 1, gridX := 0, blockX := 0, smemOptIn := false }
    , { opKind := .engramPrefetch, visitIdx := 1, layerId := 1, eventOrParam := 1, gridX := 0, blockX := 0, smemOptIn := false } ]
  else if faultKind == 2 then
    [ { opKind := .recordEvent, visitIdx := 2, layerId := 2, eventOrParam := 1, gridX := 0, blockX := 0, smemOptIn := false }
    , { opKind := .waitEvent,   visitIdx := 1, layerId := 1, eventOrParam := 1, gridX := 0, blockX := 0, smemOptIn := false } ]
  else
    [ { opKind := .prefillNvfp4StreamK, visitIdx := 0, layerId := 0, eventOrParam := 0, gridX := 0, blockX := 256, smemOptIn := true } ]

def verifyFaultInjectedPlan (faultKind : Nat) : Bool :=
  verifyPlanCausalOrder (faultInjectedPlan faultKind)

/-- Both compiled model schedules pass causal verification on BOTH RTX PRO 5000 (`110 SMs`)
    and RTX PRO 4500 (`82 SMs`), while `smCount = 0` or unknown `modelId` fails closed. -/
theorem dual_blackwell_compiled_plans_verified :
    verifyModelPlan 0 110 = true ∧
    verifyModelPlan 0 82 = true ∧
    verifyModelPlan 1 110 = true ∧
    verifyModelPlan 1 82 = true ∧
    verifyModelPlan 0 0 = false ∧
    verifyModelPlan 1 0 = false ∧
    verifyModelPlan 2 110 = false := by
  decide

/-- Red-Control formal theorem: every planted causal/order/grid fault is rejected (`false`). -/
theorem planted_plan_faults_all_rejected :
    verifyFaultInjectedPlan 0 = false ∧
    verifyFaultInjectedPlan 1 = false ∧
    verifyFaultInjectedPlan 2 = false ∧
    verifyFaultInjectedPlan 3 = false := by
  decide

/-- Qwen4 Stream-K op in the compiled schedule carries the exact target SM count & opt-in SMEM bit. -/
theorem qwen4_compiled_plan_streamk_op_exact :
    let op5000 := compileModelPlanOpPacked 1 110 2
    let op4500 := compileModelPlanOpPacked 1 82 2
    decodePlanOpKindCode op5000 = PlanOpKind.prefillNvfp4StreamK.code ∧
    (op5000 / 2 ^ 24) % 65536 = 110 ∧
    (op5000 / 2 ^ 40) % 2048 = 256 ∧
    (op5000 / 2 ^ 51) % 2 = 1 ∧
    (op4500 / 2 ^ 24) % 65536 = 82 ∧
    compileModelPlanOpPacked 1 110 99 = 0 := by
  decide

/-- Regression theorem (`#926`): a valid `blockX = 1024` compute op passes `verifyPlanCausalOrder`
    and encodes/decodes without wrapping to `0` (preserving `smemOptIn = true` on bit 51). -/
theorem plan_op_blockx_1024_roundtrip_and_verified_926 :
    let op : PlanOp :=
      { opKind := .prefillNvfp4StreamK, visitIdx := 3, layerId := 7,
        eventOrParam := 42, gridX := 110, blockX := 1024, smemOptIn := true }
    let w := encodePlanOp op
    verifyPlanCausalOrder [op] = true ∧
    decodePlanOpBlockX w = 1024 ∧
    decodePlanOpSmemOptIn w = true ∧
    decodePlanOpGridX w = 110 := by
  decide

end LeanSonic.Core.PlanIR
