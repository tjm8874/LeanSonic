/-
  Issues `#1513` & `#1514`: Tool-Choice Forcing Fast Paths for NemoChonk (`#1513`) & Dory2 (`#1514`).
  ==================================================================================================
  1. `#1513` (NemoChonk `Required` / `NamedFunction` without grammar or reasoning budget):
     - Arm B: When `forcingActive && stepMode == 0 && !forbidThinking`, `apply_logits_mask` is a
       no-op, so `1 KiB` `block_vals` + `#1368` IEEE-754 exponent check (`1 <= exp <= 254`)
       replaces `1 MiB` full-vocab D2H with `0-ULP` parity.
     - Arm C: When `forcingActive && (stepMode == 2 || stepMode == 4)` with a single forced
       token `v < 262144` not conflicting with `forbidThinking`, encodes `(v / 16, 1 << (v % 16))`
       directly as a `1`-tile (`1` pair, `16,383` empty CTAs, `8 B` key) sparse NVFP4 LM-head
       call without building/scanning an `8,192`-word bitset and without full-vocab projection.
  2. `#1514` (Dory2 `NamedFunction` forced prefix):
     - Shares the existing `8`-slot `draft_toks_dev` buffer as `[cur, f_1, ..., f_B]` (`3 <= B <= 7`),
       feeding `[0..B)` into Input-14 + Target (`K=4`) and projecting ONLY row `j`'s unique allowed
       ID `draft_toks_dev[j + 1]` via 1 warp/row Q8 DP4A (`x_i8 + j*3072`, `x_scale + j*96`),
       leaving Row 6 & Row 7 untouched (`g = B - 1 <= 6`) and adding `+0 B` resident VRAM.
-/
import LeanSonic.Core.HardwareAxioms
import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.ToolChoiceFastPaths1513_1514

open LeanSonic.Core.HardwareAxioms
open LeanSonic.Core.LowRustIR

-- ============================================================================
-- 1. `#1513` NemoChonk Tool-Choice Forcing SSOT
-- ============================================================================

def ncToolForceVocab1513 : Nat := 262144
def ncToolForceTotalTiles1513 : Nat := 16384
def ncToolForceSingleEmptyCtas1513 : Nat := 16383
def ncToolForceSingleBuiltTiles1513 : Nat := 1
def ncToolForceSingleKeyBytes1513 : Nat := 8

def ncToolForceMode0Eligible1513
    (enabled forcingActive : Bool) (stepMode : Nat) (forbidThinking : Bool) : Bool :=
  enabled && forcingActive && decide (stepMode = 0) && (!forbidThinking)

def ncToolForceSingleTileEligible1513
    (enabled forcingActive : Bool) (stepMode : Nat)
    (hasSingleTok : Bool) (tokId vocab : Nat)
    (conflictForbidThink outputIsNvfp4 : Bool)
    (dsaOutBytes dsaOutAlign8 : Nat) : Bool :=
  enabled &&
    forcingActive &&
    (decide (stepMode = 2) || decide (stepMode = 4)) &&
    hasSingleTok &&
    decide (tokId < vocab) &&
    decide (vocab = ncToolForceVocab1513) &&
    (!conflictForbidThink) &&
    outputIsNvfp4 &&
    decide (ncToolForceSingleKeyBytes1513 ≤ dsaOutBytes) &&
    decide (dsaOutAlign8 = 0)

theorem nc_tool_force_single_tile_roundtrip_1513 (tokId : Nat)
    (hLt : tokId < ncToolForceVocab1513) :
    tokId / 16 < ncToolForceTotalTiles1513 ∧
    tokId % 16 < 16 ∧
    (tokId / 16) * 16 + (tokId % 16) = tokId ∧
    ncToolForceTotalTiles1513 = ncToolForceSingleEmptyCtas1513 + ncToolForceSingleBuiltTiles1513 := by
  dsimp only [ncToolForceVocab1513, ncToolForceTotalTiles1513,
    ncToolForceSingleEmptyCtas1513, ncToolForceSingleBuiltTiles1513] at *
  refine ⟨by omega, by omega, by omega, by decide⟩

theorem nc_tool_force_mode0_fail_closed_1513
    (enabled forcingActive : Bool) (stepMode : Nat) (forbidThinking : Bool)
    (hBad : enabled = false ∨ forcingActive = false ∨ stepMode ≠ 0 ∨ forbidThinking = true) :
    ncToolForceMode0Eligible1513 enabled forcingActive stepMode forbidThinking = false := by
  unfold ncToolForceMode0Eligible1513
  rcases hBad with h | h | h | h <;> simp [h]

theorem nc_tool_force_single_tile_fail_closed_1513
    (enabled forcingActive : Bool) (stepMode : Nat)
    (hasSingleTok : Bool) (tokId vocab : Nat)
    (conflictForbidThink outputIsNvfp4 : Bool)
    (dsaOutBytes dsaOutAlign8 : Nat)
    (hBad : conflictForbidThink = true ∨ outputIsNvfp4 = false ∨ hasSingleTok = false ∨
            (stepMode ≠ 2 ∧ stepMode ≠ 4)) :
    ncToolForceSingleTileEligible1513 enabled forcingActive stepMode hasSingleTok tokId vocab
      conflictForbidThink outputIsNvfp4 dsaOutBytes dsaOutAlign8 = false := by
  unfold ncToolForceSingleTileEligible1513
  rcases hBad with h | h | h | ⟨h2, h4⟩
  · simp [h]
  · simp [h]
  · simp [h]
  · simp [h2, h4]

-- ============================================================================
-- 2. `#1514` Dory2 Named Tool-Choice Single-Row Q8 Batch SSOT
-- ============================================================================

def dory2NamedBatchMinB1514 : Nat := 3
def dory2NamedBatchMaxB1514 : Nat := 7
def dory2NamedBatchBufCap1514 : Nat := 8
def dory2NamedBatchXi8Stride1514 : Nat := 3072
def dory2NamedBatchXScaleStride1514 : Nat := 96

def dory2NamedToolBatchLen1514 (remForced remOut : Nat) : Nat :=
  min (min remForced remOut) dory2NamedBatchMaxB1514

def dory2NamedToolBatchEligible1514
    (enabled : Bool) (stepMode batchB numLoops : Nat)
    (specEnabled allIdsValid isQ8 : Bool)
    (pos0 maxCtx tier0 tierEnd : Nat) : Bool :=
  enabled &&
    decide (stepMode = 4) &&
    decide (dory2NamedBatchMinB1514 ≤ batchB) &&
    decide (batchB ≤ dory2NamedBatchMaxB1514) &&
    decide (numLoops = 4) &&
    specEnabled &&
    allIdsValid &&
    isQ8 &&
    decide (pos0 + batchB < maxCtx) &&
    decide (tier0 = tierEnd)

theorem dory2_named_tool_batch_buf_and_stride_bounds_1514
    (batchB j : Nat)
    (hLo : dory2NamedBatchMinB1514 ≤ batchB)
    (hHi : batchB ≤ dory2NamedBatchMaxB1514)
    (hj : j < batchB) :
    batchB + 1 ≤ dory2NamedBatchBufCap1514 ∧
    j + 1 < dory2NamedBatchBufCap1514 ∧
    batchB ≤ 7 ∧
    j * dory2NamedBatchXi8Stride1514 + dory2NamedBatchXi8Stride1514 ≤
      dory2NamedBatchMaxB1514 * dory2NamedBatchXi8Stride1514 ∧
    j * dory2NamedBatchXScaleStride1514 + dory2NamedBatchXScaleStride1514 ≤
      dory2NamedBatchMaxB1514 * dory2NamedBatchXScaleStride1514 := by
  dsimp only [dory2NamedBatchMinB1514, dory2NamedBatchMaxB1514, dory2NamedBatchBufCap1514,
    dory2NamedBatchXi8Stride1514, dory2NamedBatchXScaleStride1514] at *
  refine ⟨by omega, by omega, by omega, by omega, by omega⟩

theorem dory2_named_tool_batch_cursor_conservation_1514
    (remForced remOut emitCount accepted : Nat)
    (hB : dory2NamedBatchMinB1514 ≤ dory2NamedToolBatchLen1514 remForced remOut)
    (hEmitPos : 1 ≤ emitCount)
    (hEmitLe : emitCount ≤ dory2NamedToolBatchLen1514 remForced remOut)
    (hAcc : accepted + 1 = emitCount) :
    emitCount ≤ remForced ∧
    emitCount ≤ remOut ∧
    accepted < dory2NamedBatchMaxB1514 ∧
    (emitCount - 1) + 1 = emitCount := by
  dsimp only [dory2NamedToolBatchLen1514, dory2NamedBatchMinB1514, dory2NamedBatchMaxB1514] at *
  omega

-- ============================================================================
-- 3. LowRustIR Verified Codegen Exports (`#1513` + `#1514`)
-- ============================================================================

def irNcToolForceMode0Eligible1513Expr : BoolExpr :=
  .and
    (.and
      (.and (.var "enabled") (.var "forcing_active"))
      (.eq (.var "step_mode") (.lit 0)))
    (.not (.var "forbid_thinking"))

def irNcToolForceSingleTileEligible1513Expr : BoolExpr :=
  .and
    (.and
      (.and
        (.and
          (.and
            (.and
              (.and
                (.and
                  (.and (.var "enabled") (.var "forcing_active"))
                  (.or (.eq (.var "step_mode") (.lit 2)) (.eq (.var "step_mode") (.lit 4))))
                (.var "has_single_tok"))
              (.lt (.var "tok_id") (.var "vocab")))
            (.eq (.var "vocab") (.lit ncToolForceVocab1513)))
          (.not (.var "conflict_forbid_think")))
        (.var "output_is_nvfp4"))
      (.le (.lit ncToolForceSingleKeyBytes1513) (.var "dsa_out_bytes")))
    (.eq (.var "dsa_out_align8") (.lit 0))

def irDory2NamedToolBatchLen1514Expr : U64Expr :=
  .min (.min (.var "rem_forced") (.var "rem_out")) (.lit dory2NamedBatchMaxB1514)

def irDory2NamedToolBatchEligible1514Expr : BoolExpr :=
  .and
    (.and
      (.and
        (.and
          (.and
            (.and
              (.and
                (.and
                  (.and (.var "enabled") (.eq (.var "step_mode") (.lit 4)))
                  (.le (.lit dory2NamedBatchMinB1514) (.var "batch_b")))
                (.le (.var "batch_b") (.lit dory2NamedBatchMaxB1514)))
              (.eq (.var "num_loops") (.lit 4)))
            (.var "spec_enabled"))
          (.var "all_ids_valid"))
        (.var "is_q8"))
      (.lt (.satAdd (.var "pos0") (.var "batch_b")) (.var "max_ctx")))
    (.eq (.var "tier0") (.var "tier_end"))

theorem irNcToolForceMode0Eligible1513_sound
    (enabled forcingActive : Bool) (stepMode : Nat) (forbidThinking : Bool) :
    evalBool
      { u64Val := fun k => if k == "step_mode" then stepMode else 0
        boolVal := fun k =>
          if k == "enabled" then enabled
          else if k == "forcing_active" then forcingActive
          else if k == "forbid_thinking" then forbidThinking
          else false }
      irNcToolForceMode0Eligible1513Expr =
    ncToolForceMode0Eligible1513 enabled forcingActive stepMode forbidThinking := by
  dsimp only [irNcToolForceMode0Eligible1513Expr, ncToolForceMode0Eligible1513]
  simp [evalBool, evalU64, Nat.min_eq_right (by decide : 0 ≤ u64MaxNat)]

theorem irNcToolForceSingleTileEligible1513_sound
    (enabled forcingActive : Bool) (stepMode : Nat)
    (hasSingleTok : Bool) (tokId vocab : Nat)
    (conflictForbidThink outputIsNvfp4 : Bool)
    (dsaOutBytes dsaOutAlign8 : Nat) :
    evalBool
      { u64Val := fun k =>
          if k == "step_mode" then stepMode
          else if k == "tok_id" then tokId
          else if k == "vocab" then vocab
          else if k == "dsa_out_bytes" then dsaOutBytes
          else if k == "dsa_out_align8" then dsaOutAlign8
          else 0
        boolVal := fun k =>
          if k == "enabled" then enabled
          else if k == "forcing_active" then forcingActive
          else if k == "has_single_tok" then hasSingleTok
          else if k == "conflict_forbid_think" then conflictForbidThink
          else if k == "output_is_nvfp4" then outputIsNvfp4
          else false }
      irNcToolForceSingleTileEligible1513Expr =
    ncToolForceSingleTileEligible1513 enabled forcingActive stepMode hasSingleTok tokId vocab
      conflictForbidThink outputIsNvfp4 dsaOutBytes dsaOutAlign8 := by
  dsimp only [irNcToolForceSingleTileEligible1513Expr, ncToolForceSingleTileEligible1513,
    ncToolForceVocab1513, ncToolForceSingleKeyBytes1513]
  simp [evalBool, evalU64,
    Nat.min_eq_right (by decide : 0 ≤ u64MaxNat),
    Nat.min_eq_right (by decide : 2 ≤ u64MaxNat),
    Nat.min_eq_right (by decide : 4 ≤ u64MaxNat),
    Nat.min_eq_right (by decide : 8 ≤ u64MaxNat),
    Nat.min_eq_right (by decide : 262144 ≤ u64MaxNat)]
  rfl

theorem irDory2NamedToolBatchLen1514_sound (remForced remOut : Nat) :
    evalU64
      { u64Val := fun k =>
          if k == "rem_forced" then remForced
          else if k == "rem_out" then remOut
          else 0
        boolVal := fun _ => false }
      irDory2NamedToolBatchLen1514Expr =
    dory2NamedToolBatchLen1514 remForced remOut := by
  dsimp only [irDory2NamedToolBatchLen1514Expr, dory2NamedToolBatchLen1514, dory2NamedBatchMaxB1514]
  simp [evalU64, Nat.min_eq_right (by decide : 7 ≤ u64MaxNat)]

theorem irDory2NamedToolBatchEligible1514_sound
    (enabled : Bool) (stepMode batchB numLoops : Nat)
    (specEnabled allIdsValid isQ8 : Bool)
    (pos0 maxCtx tier0 tierEnd : Nat)
    (hNoOv : pos0 + batchB ≤ u64MaxNat) :
    evalBool
      { u64Val := fun k =>
          if k == "step_mode" then stepMode
          else if k == "batch_b" then batchB
          else if k == "num_loops" then numLoops
          else if k == "pos0" then pos0
          else if k == "max_ctx" then maxCtx
          else if k == "tier0" then tier0
          else if k == "tier_end" then tierEnd
          else 0
        boolVal := fun k =>
          if k == "enabled" then enabled
          else if k == "spec_enabled" then specEnabled
          else if k == "all_ids_valid" then allIdsValid
          else if k == "is_q8" then isQ8
          else false }
      irDory2NamedToolBatchEligible1514Expr =
    dory2NamedToolBatchEligible1514 enabled stepMode batchB numLoops
      specEnabled allIdsValid isQ8 pos0 maxCtx tier0 tierEnd := by
  dsimp only [irDory2NamedToolBatchEligible1514Expr, dory2NamedToolBatchEligible1514,
    dory2NamedBatchMinB1514, dory2NamedBatchMaxB1514]
  simp [evalBool, evalU64, satAdd64,
    Nat.min_eq_right hNoOv,
    Nat.min_eq_right (by decide : 3 ≤ u64MaxNat),
    Nat.min_eq_right (by decide : 4 ≤ u64MaxNat),
    Nat.min_eq_right (by decide : 7 ≤ u64MaxNat)]
  rfl

def toolChoiceFastPaths1513_1514Fns : List FnDecl :=
  [ { name := "nc_tool_force_mode0_eligible_1513_ir"
      doc := "Issue #1513 Arm B: Returns true iff NemoChonk tool-forcing step is unconstrained thinking (mode 0, !forbid_thinking) eligible for 1 KiB block-max fast-path."
      params :=
        [ ("enabled", .bool)
        , ("forcing_active", .bool)
        , ("step_mode", .u64)
        , ("forbid_thinking", .bool)
        ]
      body := .retBool irNcToolForceMode0Eligible1513Expr }
  , { name := "nc_tool_force_single_tile_eligible_1513_ir"
      doc := "Issue #1513 Arm C: Dedicated fail-closed eligibility guard for 1-tile sparse NVFP4 projection on mode 2/4 single forced token (never faking grammar flags)."
      params :=
        [ ("enabled", .bool)
        , ("forcing_active", .bool)
        , ("step_mode", .u64)
        , ("has_single_tok", .bool)
        , ("tok_id", .u64)
        , ("vocab", .u64)
        , ("conflict_forbid_think", .bool)
        , ("output_is_nvfp4", .bool)
        , ("dsa_out_bytes", .u64)
        , ("dsa_out_align8", .u64)
        ]
      body := .retBool irNcToolForceSingleTileEligible1513Expr }
  , { name := "dory2_named_tool_batch_len_1514_ir"
      doc := "Issue #1514: Bounded batch size B = min(rem_forced, rem_out, 7) for Dory2 NamedFunction verification."
      params := [("rem_forced", .u64), ("rem_out", .u64)]
      body := .retU64 irDory2NamedToolBatchLen1514Expr }
  , { name := "dory2_named_tool_batch_eligible_1514_ir"
      doc := "Issue #1514: Fail-closed eligibility guard for Dory2 NamedFunction B-position single-row Q8 batch verification (3 <= B <= 7, mode 4, K=4, same tier)."
      params :=
        [ ("enabled", .bool)
        , ("step_mode", .u64)
        , ("batch_b", .u64)
        , ("num_loops", .u64)
        , ("spec_enabled", .bool)
        , ("all_ids_valid", .bool)
        , ("is_q8", .bool)
        , ("pos0", .u64)
        , ("max_ctx", .u64)
        , ("tier0", .u64)
        , ("tier_end", .u64)
        ]
      body := .retBool irDory2NamedToolBatchEligible1514Expr }
  ]

end LeanSonic.Proofs.ToolChoiceFastPaths1513_1514
