import LeanSonic.Core.LowRustIR

/-!
  LeanSonic — Issue `#1423`: `NVIDIA-Nemotron-Labs-Dory2.0-4B` Elastic Latent Recurrence SSOT
  ============================================================================================
  Single-Location Lean 4 SSOT (`CommonSpec`) formalizing:
    1. Exact physical/logical layer dimensions (`52` physical = `14` Input + `24` Recurrent +
       `14` Output -> `28 + 24 * K` logical visits for `K ∈ {1, 2, 3, 4}`, default `K = 4`).
    2. `per_loop` vs `last_loop` asymmetric cache slot layout:
       - Full Attention (`6` physical: Input `2` + Recurrent `3` + Output `1`) shares ONLY the
         `3` recurrent layers (`19, 26, 33`) in `last_loop` mode.
       - 3-Householder rectangular GDP (`23` physical: Input `6` + Recurrent `11` + Output `6`)
         ALWAYS keeps independent per-loop slots (`11 * K`) even in `last_loop` mode!
       - `1-Loop Draft State Bank` (`17` GDP + `4` Attn slots) is strictly disjoint from target
         bank slots, while Input-14 (`6` GDP + `2` Attn) are `0-ULP` shared between draft & target.
    3. Built-in `loop_draft` self-speculative admission (`1 <= draft_k < k <= 4`, auto-fallback
       to `Solo` when `k = 1`) and `O(1)` Input-14 rollback position bounds.
    4. `GdpDecayEncoding` (`is_gguf = true` -> pre-negated `ssm_a = -exp(A_log)`, preventing
       double `-exp` at the type/IR boundary).
-/

namespace LeanSonic.Proofs.Dory2LoopSpec1423

open LeanSonic.Core.LowRustIR

-- ============================================================================
-- 1. Model Dimensions & Architectural Constants (SSOT)
-- ============================================================================

def dory2Vocab1423 : Nat := 131072
def dory2Hidden1423 : Nat := 3072
def dory2Ffn1423 : Nat := 12288
def dory2MaxPos1423 : Nat := 262144
def dory2PhysLayers1423 : Nat := 52
def dory2InputLayers1423 : Nat := 14
def dory2RecurrentLayers1423 : Nat := 24
def dory2OutputLayers1423 : Nat := 14
def dory2MaxLoops1423 : Nat := 4
def dory2DefaultLoops1423 : Nat := 4
def dory2CondDim1423 : Nat := 256
def dory2AdapterRank1423 : Nat := 256
def dory2AttnHeads1423 : Nat := 24
def dory2AttnKvHeads1423 : Nat := 8
def dory2AttnHeadDim1423 : Nat := 128
def dory2GdpVHeads1423 : Nat := 96
def dory2GdpVHeadDim1423 : Nat := 32
def dory2GdpKHeads1423 : Nat := 8
def dory2GdpKHeadDim1423 : Nat := 64
def dory2GdpHouseholder1423 : Nat := 3
def dory2ConvKernel1423 : Nat := 4
def dory2ConvChannels1423 : Nat := 11264
def dory2GdpInputCount1423 : Nat := 6
def dory2GdpRecCount1423 : Nat := 11
def dory2GdpOutputCount1423 : Nat := 6
def dory2AttnInputCount1423 : Nat := 2
def dory2AttnRecCount1423 : Nat := 3
def dory2AttnOutputCount1423 : Nat := 1
def dory2MaxTargetGdpSlots1423 : Nat := 56   -- 6 + 4*11 + 6
def dory2TotalGdpSlots1423 : Nat := 73       -- 56 target + 17 draft (11 rec + 6 out)
def dory2MaxTargetAttnSlots1423 : Nat := 15  -- 2 + 4*3 + 1
def dory2TotalAttnSlots1423 : Nat := 19      -- 15 target + 4 draft (3 rec + 1 out)
def dory2Q8Block1423 : Nat := 32

-- Block kind encoding: 0 = Input (0..13), 1 = Recurrent (14..37), 2 = Output (38..51)

-- ============================================================================
-- 2. Pure Mathematical Specifications
-- ============================================================================

def dory2ValidNumLoops1423 (k : Nat) : Bool :=
  decide (1 ≤ k) && decide (k ≤ dory2MaxLoops1423)

def dory2LogicalLayers1423 (k : Nat) : Nat :=
  dory2InputLayers1423 + dory2OutputLayers1423 + dory2RecurrentLayers1423 * k

def dory2LoopDraftEnabled1423 (numLoops draftLoops : Nat) (wantSpec : Bool) : Bool :=
  wantSpec && decide (1 ≤ draftLoops) && decide (draftLoops < numLoops) &&
    decide (numLoops ≤ dory2MaxLoops1423)

/-- GDP slot index (`0..72`):
    - `blockKind = 0` (Input): ALWAYS `localIdx` (`0..5`), shared `0-ULP` between target and draft.
    - `bankIsDraft = false`: Recurrent -> `6 + loopK * 11 + localIdx`; Output -> `6 + numLoops * 11 + localIdx`.
    - `bankIsDraft = true` (1-loop draft bank): Recurrent -> `56 + localIdx`; Output -> `67 + localIdx`.
    NOTE: `last_loop` does NOT collapse GDP slots (Trap 3)! -/
def dory2GdpSlotIdx1423
    (bankIsDraft : Bool) (blockKind localIdx loopK numLoops : Nat) : Nat :=
  if blockKind == 0 then
    localIdx
  else if bankIsDraft then
    if blockKind == 1 then
      dory2MaxTargetGdpSlots1423 + localIdx
    else
      dory2MaxTargetGdpSlots1423 + dory2GdpRecCount1423 + localIdx
  else if blockKind == 1 then
    dory2GdpInputCount1423 + loopK * dory2GdpRecCount1423 + localIdx
  else
    dory2GdpInputCount1423 + numLoops * dory2GdpRecCount1423 + localIdx

/-- Attention KV slot index (`0..18`):
    - `blockKind = 0` (Input): ALWAYS `localIdx` (`0..1`), shared `0-ULP` between target and draft.
    - `bankIsDraft = false`:
      - Recurrent: `2 + (if lastLoop then 0 else loopK * 3) + localIdx`
      - Output: `2 + (if lastLoop then 3 else numLoops * 3) + localIdx`
    - `bankIsDraft = true`: Recurrent -> `15 + localIdx`; Output -> `18 + localIdx`. -/
def dory2AttnSlotIdx1423
    (bankIsDraft lastLoop : Bool) (blockKind localIdx loopK numLoops : Nat) : Nat :=
  if blockKind == 0 then
    localIdx
  else if bankIsDraft then
    if blockKind == 1 then
      dory2MaxTargetAttnSlots1423 + localIdx
    else
      dory2MaxTargetAttnSlots1423 + dory2AttnRecCount1423 + localIdx
  else if blockKind == 1 then
    dory2AttnInputCount1423 + (if lastLoop then 0 else loopK * dory2AttnRecCount1423) + localIdx
  else
    dory2AttnInputCount1423 + (if lastLoop then dory2AttnRecCount1423 else numLoops * dory2AttnRecCount1423) + localIdx

/-- Trap 1: GGUF `ssm_a` already stores `-exp(A_log) <= 0`; only raw safetensors needs `-exp`. -/
def dory2GdpNeedsNegExp1423 (isGguf : Bool) : Bool :=
  !isGguf

/-- Rollback position after verifying a `gamma`-draft (`B = gamma + 1`) round with `accepted` tokens. -/
def dory2RollbackPos1423 (posBefore accepted : Nat) : Nat :=
  posBefore + accepted

-- ============================================================================
-- 3. Constructive Theorems (0 sorry, 0 custom axioms)
-- ============================================================================

theorem dory2_dims_exact_1423 :
    dory2InputLayers1423 + dory2RecurrentLayers1423 + dory2OutputLayers1423 = dory2PhysLayers1423 ∧
    dory2GdpInputCount1423 + dory2GdpRecCount1423 + dory2GdpOutputCount1423 = 23 ∧
    dory2AttnInputCount1423 + dory2AttnRecCount1423 + dory2AttnOutputCount1423 = 6 ∧
    23 + 6 + 23 = dory2PhysLayers1423 ∧
    dory2GdpHouseholder1423 * dory2GdpVHeads1423 * dory2GdpVHeadDim1423 +
      dory2GdpHouseholder1423 * dory2GdpKHeads1423 * dory2GdpKHeadDim1423 +
      dory2GdpKHeads1423 * dory2GdpKHeadDim1423 = dory2ConvChannels1423 ∧
    dory2LogicalLayers1423 1 = 52 ∧
    dory2LogicalLayers1423 4 = 124 := by
  decide

/-- When `numLoops = 1`, `loop_draft` ALWAYS degrades automatically to `Solo` (`false`). -/
theorem dory2_solo_when_k1_1423 (draftLoops : Nat) (wantSpec : Bool) :
    dory2LoopDraftEnabled1423 1 draftLoops wantSpec = false := by
  unfold dory2LoopDraftEnabled1423
  cases wantSpec <;> simp
  omega

/-- Target and Draft GDP slots are strictly disjoint for every Recurrent/Output layer and valid `K <= 4`. -/
theorem dory2_gdp_target_draft_disjoint_1423
    (bk1 bk2 loc1 loc2 lk1 numLoops : Nat)
    (hK : 1 ≤ numLoops ∧ numLoops ≤ 4)
    (hLk : lk1 < numLoops)
    (hBk1 : bk1 = 1 ∨ bk1 = 2)
    (hBk2 : bk2 = 1 ∨ bk2 = 2)
    (hLoc1 : (bk1 = 1 → loc1 < 11) ∧ (bk1 = 2 → loc1 < 6))
    (hLoc2 : (bk2 = 1 → loc2 < 11) ∧ (bk2 = 2 → loc2 < 6)) :
    dory2GdpSlotIdx1423 false bk1 loc1 lk1 numLoops < dory2MaxTargetGdpSlots1423 ∧
    dory2MaxTargetGdpSlots1423 ≤ dory2GdpSlotIdx1423 true bk2 loc2 0 numLoops ∧
    dory2GdpSlotIdx1423 true bk2 loc2 0 numLoops < dory2TotalGdpSlots1423 := by
  unfold dory2GdpSlotIdx1423 dory2MaxTargetGdpSlots1423 dory2TotalGdpSlots1423
    dory2GdpInputCount1423 dory2GdpRecCount1423
  rcases hBk1 with rfl | rfl <;> rcases hBk2 with rfl | rfl <;> simp <;> omega

/-- Distinct recurrent loops `lk1 ≠ lk2` NEVER collide in GDP slot space (Trap 3 invariant). -/
theorem dory2_gdp_recurrent_loops_disjoint_1423
    (loc1 loc2 lk1 lk2 numLoops : Nat)
    (hLoc1 : loc1 < 11) (hLoc2 : loc2 < 11) (hNe : lk1 ≠ lk2) :
    dory2GdpSlotIdx1423 false 1 loc1 lk1 numLoops ≠
      dory2GdpSlotIdx1423 false 1 loc2 lk2 numLoops := by
  unfold dory2GdpSlotIdx1423 dory2GdpInputCount1423 dory2GdpRecCount1423
  simp
  omega

/-- Target and Draft Attention KV slots are strictly disjoint for every Recurrent/Output layer
    under BOTH `per_loop` (`lastLoop = false`) and `last_loop` (`lastLoop = true`). -/
theorem dory2_attn_target_draft_disjoint_1423
    (lastLoop : Bool) (bk1 bk2 loc1 loc2 lk1 numLoops : Nat)
    (hK : 1 ≤ numLoops ∧ numLoops ≤ 4)
    (hLk : lk1 < numLoops)
    (hBk1 : bk1 = 1 ∨ bk1 = 2)
    (hBk2 : bk2 = 1 ∨ bk2 = 2)
    (hLoc1 : (bk1 = 1 → loc1 < 3) ∧ (bk1 = 2 → loc1 < 1))
    (hLoc2 : (bk2 = 1 → loc2 < 3) ∧ (bk2 = 2 → loc2 < 1)) :
    dory2AttnSlotIdx1423 false lastLoop bk1 loc1 lk1 numLoops < dory2MaxTargetAttnSlots1423 ∧
    dory2MaxTargetAttnSlots1423 ≤ dory2AttnSlotIdx1423 true lastLoop bk2 loc2 0 numLoops ∧
    dory2AttnSlotIdx1423 true lastLoop bk2 loc2 0 numLoops < dory2TotalAttnSlots1423 := by
  unfold dory2AttnSlotIdx1423 dory2MaxTargetAttnSlots1423 dory2TotalAttnSlots1423
    dory2AttnInputCount1423 dory2AttnRecCount1423
  cases lastLoop <;> rcases hBk1 with rfl | rfl <;> rcases hBk2 with rfl | rfl <;> simp <;> omega

/-- Input-14 slots (`blockKind = 0`) are bit-identical between target and draft (`0-ULP` share). -/
theorem dory2_input_block_shared_1423
    (lastLoop : Bool) (locGdp locAttn lk numLoops : Nat) :
    dory2GdpSlotIdx1423 false 0 locGdp lk numLoops =
      dory2GdpSlotIdx1423 true 0 locGdp 0 numLoops ∧
    dory2AttnSlotIdx1423 false lastLoop 0 locAttn lk numLoops =
      dory2AttnSlotIdx1423 true lastLoop 0 locAttn 0 numLoops := by
  unfold dory2GdpSlotIdx1423 dory2AttnSlotIdx1423
  simp

/-- GGUF decay never double-applies `-exp(A_log)` (Trap 1). -/
theorem dory2_gguf_no_double_neg_exp_1423 :
    dory2GdpNeedsNegExp1423 true = false ∧ dory2GdpNeedsNegExp1423 false = true := by
  decide

/-- Rollback position stays within `[posBefore + 1, posBefore + gamma + 1]` for valid acceptance. -/
theorem dory2_rollback_bounds_1423 (posBefore accepted gamma : Nat)
    (hMin : 1 ≤ accepted) (hMax : accepted ≤ gamma + 1) :
    posBefore + 1 ≤ dory2RollbackPos1423 posBefore accepted ∧
    dory2RollbackPos1423 posBefore accepted ≤ posBefore + gamma + 1 := by
  unfold dory2RollbackPos1423
  omega

-- ============================================================================
-- 4. Layer 2 `LowRustIR` One-Way Codegen
-- ============================================================================

def irDory2ValidNumLoops1423Expr : BoolExpr :=
  let k := U64Expr.var "k"
  .and (.le (.lit 1) k) (.le k (.lit dory2MaxLoops1423))

def irDory2LogicalLayers1423Expr : U64Expr :=
  .satAdd (.lit (dory2InputLayers1423 + dory2OutputLayers1423))
    (.satMul (.lit dory2RecurrentLayers1423) (.var "k"))

def irDory2LoopDraftEnabled1423Expr : BoolExpr :=
  let nl := U64Expr.var "num_loops"
  let dl := U64Expr.var "draft_loops"
  let ws := BoolExpr.var "want_spec"
  .and (.and (.and ws (.le (.lit 1) dl)) (.lt dl nl)) (.le nl (.lit dory2MaxLoops1423))

def irDory2GdpSlotIdx1423Expr : U64Expr :=
  let draft := BoolExpr.var "bank_is_draft"
  let bk := U64Expr.var "block_kind"
  let loc := U64Expr.var "local_idx"
  let lk := U64Expr.var "loop_k"
  let nl := U64Expr.var "num_loops"
  .ite (.eq bk (.lit 0)) loc
    (.ite draft
      (.ite (.eq bk (.lit 1))
        (.satAdd (.lit dory2MaxTargetGdpSlots1423) loc)
        (.satAdd (.lit (dory2MaxTargetGdpSlots1423 + dory2GdpRecCount1423)) loc))
      (.ite (.eq bk (.lit 1))
        (.satAdd (.satAdd (.lit dory2GdpInputCount1423) (.satMul lk (.lit dory2GdpRecCount1423))) loc)
        (.satAdd (.satAdd (.lit dory2GdpInputCount1423) (.satMul nl (.lit dory2GdpRecCount1423))) loc)))

def irDory2AttnSlotIdx1423Expr : U64Expr :=
  let draft := BoolExpr.var "bank_is_draft"
  let last := BoolExpr.var "last_loop"
  let bk := U64Expr.var "block_kind"
  let loc := U64Expr.var "local_idx"
  let lk := U64Expr.var "loop_k"
  let nl := U64Expr.var "num_loops"
  .ite (.eq bk (.lit 0)) loc
    (.ite draft
      (.ite (.eq bk (.lit 1))
        (.satAdd (.lit dory2MaxTargetAttnSlots1423) loc)
        (.satAdd (.lit (dory2MaxTargetAttnSlots1423 + dory2AttnRecCount1423)) loc))
      (.ite (.eq bk (.lit 1))
        (.satAdd (.satAdd (.lit dory2AttnInputCount1423)
          (.ite last (.lit 0) (.satMul lk (.lit dory2AttnRecCount1423)))) loc)
        (.satAdd (.satAdd (.lit dory2AttnInputCount1423)
          (.ite last (.lit dory2AttnRecCount1423) (.satMul nl (.lit dory2AttnRecCount1423)))) loc)))

def irDory2GdpNeedsNegExp1423Expr : BoolExpr :=
  .not (.var "is_gguf")

def irDory2RollbackPos1423Expr : U64Expr :=
  .satAdd (.var "pos_before") (.var "accepted")

def dory2LoopSpec1423Fns : List FnDecl :=
  [ { name := "dory2_valid_num_loops_1423_ir"
      doc := "Lean #1423 LowRustIR: true iff `1 <= k <= 4`."
      params := [("k", .u64)]
      body := .retBool irDory2ValidNumLoops1423Expr }
  , { name := "dory2_logical_layers_1423_ir"
      doc := "Lean #1423 LowRustIR: logical visited layers `28 + 24 * k`."
      params := [("k", .u64)]
      body := .retU64 irDory2LogicalLayers1423Expr }
  , { name := "dory2_loop_draft_enabled_1423_ir"
      doc := "Lean #1423 LowRustIR: true iff `want_spec && 1 <= draft_loops < num_loops <= 4`."
      params := [("num_loops", .u64), ("draft_loops", .u64), ("want_spec", .bool)]
      body := .retBool irDory2LoopDraftEnabled1423Expr }
  , { name := "dory2_gdp_slot_idx_1423_ir"
      doc := "Lean #1423 LowRustIR: disjoint GDP slot index (`0..72`, per-loop even in `last_loop` mode)."
      params :=
        [ ("bank_is_draft", .bool), ("block_kind", .u64), ("local_idx", .u64)
        , ("loop_k", .u64), ("num_loops", .u64) ]
      body := .retU64 irDory2GdpSlotIdx1423Expr }
  , { name := "dory2_attn_slot_idx_1423_ir"
      doc := "Lean #1423 LowRustIR: disjoint Attention KV slot index (`0..18`, collapsing only recurrent layers in `last_loop` mode)."
      params :=
        [ ("bank_is_draft", .bool), ("last_loop", .bool), ("block_kind", .u64)
        , ("local_idx", .u64), ("loop_k", .u64), ("num_loops", .u64) ]
      body := .retU64 irDory2AttnSlotIdx1423Expr }
  , { name := "dory2_gdp_needs_neg_exp_1423_ir"
      doc := "Lean #1423 LowRustIR: false for GGUF (`ssm_a` already stores `-exp(A_log)`), true for raw safetensors."
      params := [("is_gguf", .bool)]
      body := .retBool irDory2GdpNeedsNegExp1423Expr }
  , { name := "dory2_rollback_pos_1423_ir"
      doc := "Lean #1423 LowRustIR: exact post-verify rollback position `pos_before + accepted`."
      params := [("pos_before", .u64), ("accepted", .u64)]
      body := .retU64 irDory2RollbackPos1423Expr } ]

theorem ir_dory2_valid_num_loops_1423_exact (k : Nat) :
    let env : Env := { u64Val := fun s => if s == "k" then k else 0, boolVal := fun _ => false }
    evalBool env irDory2ValidNumLoops1423Expr = dory2ValidNumLoops1423 k := by
  simp only [irDory2ValidNumLoops1423Expr, dory2ValidNumLoops1423, dory2MaxLoops1423,
    evalBool, evalU64, LeanSonic.Core.HardwareAxioms.u64MaxNat]
  have h1 : Nat.min (2 ^ 64 - 1) 1 = 1 := by decide
  have h4 : Nat.min (2 ^ 64 - 1) 4 = 4 := by decide
  simp only [h1, h4, beq_self_eq_true, ↓reduceIte]
  rfl

theorem ir_dory2_loop_draft_enabled_1423_exact (nl dl : Nat) (ws : Bool) :
    let env : Env :=
      { u64Val := fun s => if s == "num_loops" then nl else if s == "draft_loops" then dl else 0
        boolVal := fun s => if s == "want_spec" then ws else false }
    evalBool env irDory2LoopDraftEnabled1423Expr = dory2LoopDraftEnabled1423 nl dl ws := by
  simp only [irDory2LoopDraftEnabled1423Expr, dory2LoopDraftEnabled1423, dory2MaxLoops1423,
    evalBool, evalU64, LeanSonic.Core.HardwareAxioms.u64MaxNat]
  have h1 : Nat.min (2 ^ 64 - 1) 1 = 1 := by decide
  have h4 : Nat.min (2 ^ 64 - 1) 4 = 4 := by decide
  simp only [h1, h4, beq_self_eq_true, ↓reduceIte]
  rfl

end LeanSonic.Proofs.Dory2LoopSpec1423
