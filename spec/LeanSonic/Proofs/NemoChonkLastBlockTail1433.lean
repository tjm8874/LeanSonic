/-
  LeanSonic — NemoChonk Last-Block GDP State Update & Tail-Subbatch Pruning (`#1433`)
  ============================================================================
  Clean-room Lean 4 SSOT specification and formal proofs for Issue `#1433`:
    On Block 39 (the final `M-` block: `GDP + Dense`), when `prefill_early_stop = true`
    and MTP KV sync is inactive (`!(sync_mtp_kv && has_mtp)`):
      1. GDP recurrent & conv states are updated across ALL prompt rows `[0, prompt_len)`.
      2. Output gating/RMSNorm, `Wo` projection, wide residual writeback, and final-macro
         Dense FFN (`w1/w2`) are restricted strictly to the final tail sub-batch
         `[s0, cur_b)` where `s0 = ((cur_b - 1) / sub_b) * sub_b` (`<= 512` rows).
      3. Proves `s0 <= cur_b - 1 < s0 + sub_b`, `0 < cur_b - s0 <= sub_b`, exact sub-batch
         width preservation, and unconditional bypass when MTP sync is active or `bi + 1 < n_blocks`.
-/

import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.NemoChonkLastBlockTail1433

open LeanSonic.Core.HardwareAxioms
open LeanSonic.Core.LowRustIR

def ncLastBlockTailPrune1433 (prefillEarlyStop : Bool) (bi nBlocks : Nat) (mtpSync : Bool) : Bool :=
  prefillEarlyStop && !mtpSync && decide (0 < nBlocks) && decide (bi + 1 = nBlocks)

def ncLastBlockKeepSubbatch1433
    (pruneActive isLastMacro : Bool) (s sb curB : Nat) : Bool :=
  !pruneActive || (isLastMacro && decide (s + sb = curB))

def ncLastBlockDenseStart1433 (pruneActive : Bool) (curB subB : Nat) : Nat :=
  if pruneActive && decide (0 < curB) && decide (0 < subB) then
    ((curB - 1) / subB) * subB
  else
    0

def irNcLastBlockTailPrune1433Expr : BoolExpr :=
  .and (.var "prefill_early_stop")
    (.and (.not (.var "mtp_sync"))
      (.and (.lt (.lit 0) (.var "n_blocks"))
        (.eq (.satAdd (.var "bi") (.lit 1)) (.var "n_blocks"))))

def irNcLastBlockTailPrune1433Fn : FnDecl :=
  { name := "nc_last_block_tail_prune_1433_ir"
    doc := "SSOT #1433: enable NemoChonk Block-39 tail-subbatch output/Dense pruning iff prefill_early_stop && !mtp_sync && bi + 1 == n_blocks."
    params :=
      [ ("prefill_early_stop", .bool)
      , ("bi", .u64)
      , ("n_blocks", .u64)
      , ("mtp_sync", .bool) ]
    body := .retBool irNcLastBlockTailPrune1433Expr }

def irNcLastBlockKeepSubbatch1433Expr : BoolExpr :=
  .or (.not (.var "prune_active"))
    (.and (.var "is_last_macro")
      (.eq (.satAdd (.var "s") (.var "sb")) (.var "cur_b")))

def irNcLastBlockKeepSubbatch1433Fn : FnDecl :=
  { name := "nc_last_block_keep_subbatch_1433_ir"
    doc := "SSOT #1433: keep Block-39 GDP output projection & wide writeback only for the final tail sub-batch of the final macro-chunk when pruning is active."
    params :=
      [ ("prune_active", .bool)
      , ("is_last_macro", .bool)
      , ("s", .u64)
      , ("sb", .u64)
      , ("cur_b", .u64) ]
    body := .retBool irNcLastBlockKeepSubbatch1433Expr }

def irNcLastBlockDenseStart1433Expr : U64Expr :=
  .ite (.and (.var "prune_active") (.and (.lt (.lit 0) (.var "cur_b")) (.lt (.lit 0) (.var "sub_b"))))
    (.satMul (.div (.satSub (.var "cur_b") (.lit 1)) (.var "sub_b")) (.var "sub_b"))
    (.lit 0)

def irNcLastBlockDenseStart1433Fn : FnDecl :=
  { name := "nc_last_block_dense_start_1433_ir"
    doc := "SSOT #1433: start offset for Block-39 final-macro Dense FFN (`((cur_b - 1) / sub_b) * sub_b` when pruning, preserving exact tail sub-batch shape)."
    params :=
      [ ("prune_active", .bool)
      , ("cur_b", .u64)
      , ("sub_b", .u64) ]
    body := .retU64 irNcLastBlockDenseStart1433Expr }

theorem nc_last_block_tail_covers_final_row_1433
    (curB subB : Nat) (hB : 0 < curB) (hS : 0 < subB) :
    let s0 := ncLastBlockDenseStart1433 true curB subB
    s0 ≤ curB - 1 ∧ curB - 1 < s0 + subB := by
  simp only [ncLastBlockDenseStart1433, hB, hS, decide_true, Bool.and_self, ↓reduceIte]
  have hMod : (curB - 1) % subB < subB := Nat.mod_lt (curB - 1) hS
  have hDiv : subB * ((curB - 1) / subB) + (curB - 1) % subB = curB - 1 :=
    Nat.div_add_mod (curB - 1) subB
  have hComm : ((curB - 1) / subB) * subB = subB * ((curB - 1) / subB) :=
    Nat.mul_comm _ _
  omega

theorem nc_last_block_tail_width_bounds_1433
    (curB subB : Nat) (hB : 0 < curB) (hS : 0 < subB) :
    let s0 := ncLastBlockDenseStart1433 true curB subB
    s0 < curB ∧ curB - s0 ≤ subB := by
  have hCov := nc_last_block_tail_covers_final_row_1433 curB subB hB hS
  omega

theorem nc_last_block_mtp_sync_disables_prune_1433
    (early : Bool) (bi nBlocks : Nat) :
    ncLastBlockTailPrune1433 early bi nBlocks true = false := by
  cases early <;> rfl

theorem nc_last_block_non_final_disables_prune_1433
    (early mtp : Bool) (bi nBlocks : Nat) (hLt : bi + 1 < nBlocks) :
    ncLastBlockTailPrune1433 early bi nBlocks mtp = false := by
  simp only [ncLastBlockTailPrune1433]
  have hNe : bi + 1 ≠ nBlocks := by omega
  simp [hNe]

theorem nc_last_block_keep_final_subbatch_1433
    (prune : Bool) (s sb curB : Nat) (hEnd : s + sb = curB) :
    ncLastBlockKeepSubbatch1433 prune true s sb curB = true := by
  cases prune <;> simp [ncLastBlockKeepSubbatch1433, hEnd]

theorem nc_last_block_discard_non_final_macro_1433
    (s sb curB : Nat) :
    ncLastBlockKeepSubbatch1433 true false s sb curB = false := rfl

theorem ir_nc_last_block_tail_prune_1433_exact
    (early mtp : Bool) (bi nBlocks : Nat) (hFit : bi + 1 ≤ u64MaxNat) :
    evalBool
      { u64Val := fun k => if k == "bi" then bi else if k == "n_blocks" then nBlocks else 0
        boolVal := fun k => if k == "prefill_early_stop" then early else if k == "mtp_sync" then mtp else false }
      irNcLastBlockTailPrune1433Expr =
      ncLastBlockTailPrune1433 early bi nBlocks mtp := by
  have h1 : u64MaxNat.min 1 = 1 := by decide
  have hAdd : satAdd64 bi 1 = bi + 1 := Nat.min_eq_right hFit
  cases early <;> cases mtp <;>
    simp [evalBool, evalU64, irNcLastBlockTailPrune1433Expr, ncLastBlockTailPrune1433, h1, hAdd]

theorem ir_nc_last_block_keep_subbatch_1433_exact
    (prune lastM : Bool) (s sb curB : Nat) (hFit : s + sb ≤ u64MaxNat) :
    evalBool
      { u64Val := fun k => if k == "s" then s else if k == "sb" then sb else if k == "cur_b" then curB else 0
        boolVal := fun k => if k == "prune_active" then prune else if k == "is_last_macro" then lastM else false }
      irNcLastBlockKeepSubbatch1433Expr =
      ncLastBlockKeepSubbatch1433 prune lastM s sb curB := by
  have hAdd : satAdd64 s sb = s + sb := Nat.min_eq_right hFit
  cases prune <;> cases lastM <;>
    simp [evalBool, evalU64, irNcLastBlockKeepSubbatch1433Expr, ncLastBlockKeepSubbatch1433, hAdd]

theorem ir_nc_last_block_dense_start_1433_exact
    (prune : Bool) (curB subB : Nat) (hFit : curB ≤ u64MaxNat) :
    evalU64
      { u64Val := fun k => if k == "cur_b" then curB else if k == "sub_b" then subB else 0
        boolVal := fun k => if k == "prune_active" then prune else false }
      irNcLastBlockDenseStart1433Expr =
      ncLastBlockDenseStart1433 prune curB subB := by
  have h1 : u64MaxNat.min 1 = 1 := by decide
  cases prune
  · rfl
  · by_cases hB : 0 < curB
    · by_cases hS : 0 < subB
      · have hSubLe : ((curB - 1) / subB) * subB ≤ curB - 1 := by
          have hDiv := Nat.div_add_mod (curB - 1) subB
          have hComm : ((curB - 1) / subB) * subB = subB * ((curB - 1) / subB) := Nat.mul_comm _ _
          omega
        have hMul : satMul64 ((curB - 1) / subB) subB = ((curB - 1) / subB) * subB :=
          Nat.min_eq_right (by omega)
        have hNe : subB ≠ 0 := by omega
        simp [evalU64, evalBool, irNcLastBlockDenseStart1433Expr, ncLastBlockDenseStart1433,
              hB, hS, hNe, h1, hMul]
      · have hSz : subB = 0 := by omega
        subst hSz
        simp [evalU64, evalBool, irNcLastBlockDenseStart1433Expr, ncLastBlockDenseStart1433]
    · have hBz : curB = 0 := by omega
      subst hBz
      simp [evalU64, evalBool, irNcLastBlockDenseStart1433Expr, ncLastBlockDenseStart1433]

def nemoChonkLastBlockTail1433Fns : List FnDecl :=
  [ irNcLastBlockTailPrune1433Fn
  , irNcLastBlockKeepSubbatch1433Fn
  , irNcLastBlockDenseStart1433Fn ]

end LeanSonic.Proofs.NemoChonkLastBlockTail1433
