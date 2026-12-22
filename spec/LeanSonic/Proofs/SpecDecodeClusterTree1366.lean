/-
  LeanSonic — Speculative Tree Verification & Adaptive Dispatch SSOT (`#1366` Part 2)
  ===================================================================================
  Constructive Lean 4 proofs (`0 sorry`, `0 native_decide`, `0` custom axioms) for
  `verify_spec_tree_tokens_impl`, `record_verify_forward_range_with_head`, and
  `spec_decode_step` in `crates/leansonic-core/src/qwen4_mtp.rs`.
-/

import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.SpecDecodeClusterTree1366

open LeanSonic.Core.LowRustIR
open LeanSonic.Core.HardwareAxioms

def irQ4VerifyTreeValid1366Expr : BoolExpr :=
  .and (.not (.var "is_guided"))
    (.and (.not (.var "is_sampling"))
      (.and (.not (.var "allow_bitset"))
        (.and (.eq (.var "active_slot") (.lit 0))
          (.and (.lt (.satAdd (.var "split_parent") (.lit 1)) (.var "split_m"))
            (.lt (.var "split_m") (.var "b"))))))

def irQ4VerifyTreeValid1366Fn : FnDecl :=
  { name := "q4_verify_tree_valid_1366_ir"
    doc := "SSOT #1366: validates 2-branch speculative tree geometry (split_parent + 1 < split_m < b)."
    params :=
      [ ("is_guided", .bool), ("is_sampling", .bool), ("allow_bitset", .bool)
      , ("active_slot", .u64), ("split_parent", .u64), ("split_m", .u64), ("b", .u64) ]
    body := .retBool irQ4VerifyTreeValid1366Expr }

def irQ4VerifyRopePos1366Expr : U64Expr :=
  .ite (.lt (.var "t") (.var "eff_split_m"))
    (.satAdd (.var "base_pos") (.var "t"))
    (.satAdd (.satAdd (.satAdd (.var "base_pos") (.var "eff_parent")) (.lit 1))
      (.satSub (.var "t") (.var "eff_split_m")))

def irQ4VerifyRopePos1366Fn : FnDecl :=
  { name := "q4_verify_rope_pos_1366_ir"
    doc := "SSOT #1366: computes exact RoPE position for linear and 2-branch verify rows."
    params := [("base_pos", .u64), ("t", .u64), ("eff_parent", .u64), ("eff_split_m", .u64)]
    body := .retU64 irQ4VerifyRopePos1366Expr }

def irQ4VerifyTreeRowOf1366Expr : U64Expr :=
  .ite (.and (.var "win_m") (.lt (.var "eff_parent") (.var "j")))
    (.satAdd (.var "eff_split_m") (.satSub (.satSub (.var "j") (.var "eff_parent")) (.lit 1)))
    (.var "j")

def irQ4VerifyTreeRowOf1366Fn : FnDecl :=
  { name := "q4_verify_tree_row_of_1366_ir"
    doc := "SSOT #1366: maps accepted position j to its winning branch row index."
    params := [("win_m", .bool), ("j", .u64), ("eff_parent", .u64), ("eff_split_m", .u64)]
    body := .retU64 irQ4VerifyTreeRowOf1366Expr }

def irQ4VerifyWantSparse1366Expr : BoolExpr :=
  .lt (.lit 2048) (.satAdd (.var "base_pos") (.var "b"))

def irQ4VerifyWantSparse1366Fn : FnDecl :=
  { name := "q4_verify_want_sparse_1366_ir"
    doc := "SSOT #1366: guards QSA sparse verify switch at base_pos + b > 2048."
    params := [("base_pos", .u64), ("b", .u64)]
    body := .retBool irQ4VerifyWantSparse1366Expr }

def irQ4VerifyFullLinearAccept1366Expr : BoolExpr :=
  .and (.not (.var "is_tree")) (.eq (.var "acc") (.var "d_len"))

def irQ4VerifyFullLinearAccept1366Fn : FnDecl :=
  { name := "q4_verify_full_linear_accept_1366_ir"
    doc := "SSOT #1366: guards zero-copy dual-parity SSM pointer swap on full linear acceptance."
    params := [("is_tree", .bool), ("acc", .u64), ("d_len", .u64)]
    body := .retBool irQ4VerifyFullLinearAccept1366Expr }

def irQ4VerifyIsSlot01366Expr : BoolExpr :=
  .eq (.var "active_slot") (.lit 0)

def irQ4VerifyIsSlot01366Fn : FnDecl :=
  { name := "q4_verify_is_slot0_1366_ir"
    doc := "SSOT #1366: guards slot-0 fast path for CUDA graph & dual-parity SSM swap."
    params := [("active_slot", .u64)]
    body := .retBool irQ4VerifyIsSlot01366Expr }

def irQ4VerifyGuidedFewAllowedOk1366Expr : BoolExpr :=
  .and (.var "is_greedy")
    (.and (.not (.var "cert_rounding"))
      (.and (.eq (.var "spilled_layers") (.lit 0))
        (.and (.le (.var "b") (.lit 8)) (.not (.eq (.var "mode") (.lit 0))))))

def irQ4VerifyGuidedFewAllowedOk1366Fn : FnDecl :=
  { name := "q4_verify_guided_few_allowed_ok_1366_ir"
    doc := "SSOT #1366: guards #969 few-allowed exact BF16 head fast path (greedy, resident, b <= 8)."
    params :=
      [ ("is_greedy", .bool), ("cert_rounding", .bool), ("spilled_layers", .u64)
      , ("b", .u64), ("mode", .u64) ]
    body := .retBool irQ4VerifyGuidedFewAllowedOk1366Expr }

def irQ4VerifyGuidedIdentOk1366Expr : BoolExpr :=
  .and (.var "is_greedy")
    (.and (.not (.var "cert_rounding"))
      (.and (.eq (.var "spilled_layers") (.lit 0)) (.not (.eq (.var "mode") (.lit 0)))))

def irQ4VerifyGuidedIdentOk1366Fn : FnDecl :=
  { name := "q4_verify_guided_ident_ok_1366_ir"
    doc := "SSOT #1366: guards #1019 identical-window masked CertHead fast path."
    params := [("is_greedy", .bool), ("cert_rounding", .bool), ("spilled_layers", .u64), ("mode", .u64)]
    body := .retBool irQ4VerifyGuidedIdentOk1366Expr }

def irQ4VerifyAccMatch1366Expr : BoolExpr :=
  .and (.lt (.var "acc") (.var "limit")) (.var "tok_eq")

def irQ4VerifyAccMatch1366Fn : FnDecl :=
  { name := "q4_verify_acc_match_1366_ir"
    doc := "SSOT #1366: bounded linear/trunk speculative acceptance step guard (acc < limit && tok_eq)."
    params := [("acc", .u64), ("limit", .u64), ("tok_eq", .bool)]
    body := .retBool irQ4VerifyAccMatch1366Expr }

def irQ4VerifyBranchMatch1366Expr : BoolExpr :=
  .and (.lt (.satAdd (.var "r") (.lit 1)) (.var "limit")) (.var "tok_eq")

def irQ4VerifyBranchMatch1366Fn : FnDecl :=
  { name := "q4_verify_branch_match_1366_ir"
    doc := "SSOT #1366: bounded branch acceptance step guard (r + 1 < limit && tok_eq)."
    params := [("r", .u64), ("limit", .u64), ("tok_eq", .bool)]
    body := .retBool irQ4VerifyBranchMatch1366Expr }

def irQ4VerifyMtpBranchCommitSplit1366Expr : BoolExpr :=
  .and (.var "win_m") (.lt (.satAdd (.var "eff_parent") (.lit 1)) (.var "acc"))

def irQ4VerifyMtpBranchCommitSplit1366Fn : FnDecl :=
  { name := "q4_verify_mtp_branch_commit_split_1366_ir"
    doc := "SSOT #1366: guards two-segment MTP pending commit when winning branch extends past fork."
    params := [("win_m", .bool), ("acc", .u64), ("eff_parent", .u64)]
    body := .retBool irQ4VerifyMtpBranchCommitSplit1366Expr }

def irQ4SpecMtpNeuralCap1366Expr : U64Expr :=
  .min (.var "cap") (.ite (.le (.lit 512) (.var "pos")) (.lit 4) (.lit 3))

def irQ4SpecMtpNeuralCap1366Fn : FnDecl :=
  { name := "q4_spec_mtp_neural_cap_1366_ir"
    doc := "SSOT #1366: bounds standalone MTP neural draft length to min(cap, 4 if pos>=512 else 3)."
    params := [("pos", .u64), ("cap", .u64)]
    body := .retU64 irQ4SpecMtpNeuralCap1366Expr }

def irQ4SpecMtpHybridMin1366Expr : U64Expr :=
  .ite (.le (.lit 2) (.var "d_neural")) (.lit 3) (.lit 4)

def irQ4SpecMtpHybridMin1366Fn : FnDecl :=
  { name := "q4_spec_mtp_hybrid_min_1366_ir"
    doc := "SSOT #1366: selects hybrid suffix min-match (3 when d_neural >= 2 else 4)."
    params := [("d_neural", .u64)]
    body := .retU64 irQ4SpecMtpHybridMin1366Expr }

def irQ4SpecTreeMaxB1366Expr : U64Expr :=
  .min (.satAdd (.var "cap") (.lit 1)) (.ite (.lt (.var "ema_milli") (.lit 3100)) (.lit 6) (.lit 16))

def irQ4SpecTreeMaxB1366Fn : FnDecl :=
  { name := "q4_spec_tree_max_b_1366_ir"
    doc := "SSOT #1366: bounds verify tree width to <= 6 on low/mid EMA and <= 16 on high EMA."
    params := [("ema_milli", .u64), ("cap", .u64)]
    body := .retU64 irQ4SpecTreeMaxB1366Expr }

def irQ4SpecDf2KMode1366Expr : U64Expr :=
  .ite (.var "fixed_k") (.lit 0)
    (.ite (.and (.lt (.lit 0) (.var "spilled_layers"))
                (.and (.le (.lit 6) (.var "windows")) (.lt (.var "ema_milli") (.lit 850)))) (.lit 1)
      (.ite (.and (.le (.lit 3) (.var "windows"))
                  (.or (.lt (.var "ema_milli") (.lit 1300))
                       (.and (.var "is_sampling") (.lt (.var "ema_milli") (.lit 2650))))) (.lit 2)
        (.ite (.and (.le (.lit 3) (.var "windows")) (.lt (.var "ema_milli") (.lit 2550))) (.lit 3)
          (.lit 0))))

def irQ4SpecDf2KMode1366Fn : FnDecl :=
  { name := "q4_spec_df2_k_mode_1366_ir"
    doc := "SSOT #1366: closed 4-way DFlash-2 k_rec regime selector (0=cap7, 1=spilled_gate, 2=cap3, 3=cap4)."
    params :=
      [ ("fixed_k", .bool), ("spilled_layers", .u64), ("windows", .u64)
      , ("is_sampling", .bool), ("ema_milli", .u64) ]
    body := .retU64 irQ4SpecDf2KMode1366Expr }

def irQ4SpecTreeRescueCounted1366Expr : BoolExpr :=
  .or (.and (.lt (.var "sp_m") (.var "b_ver")) (.var "win_m"))
      (.and (.le (.var "b_ver") (.var "sp_m")) (.le (.lit 1) (.var "acc")))

def irQ4SpecTreeRescueCounted1366Fn : FnDecl :=
  { name := "q4_spec_tree_rescue_counted_1366_ir"
    doc := "SSOT #1366: counts MTP tree rescue when alternate branch wins or linear MTP accepts >= 1."
    params := [("sp_m", .u64), ("b_ver", .u64), ("win_m", .bool), ("acc", .u64)]
    body := .retBool irQ4SpecTreeRescueCounted1366Expr }

def irQ4SpecSharedPrefixSplit1366Expr : U64Expr :=
  .ite (.and (.eq (.var "shared_p") (.var "d_df2")) (.lt (.var "d_df2") (.var "mtp_len"))) (.lit 1)
    (.ite (.and (.lt (.var "shared_p") (.var "mtp_len")) (.lt (.var "shared_p") (.var "d_df2"))) (.lit 2)
      (.lit 0))

def irQ4SpecSharedPrefixSplit1366Fn : FnDecl :=
  { name := "q4_spec_shared_prefix_split_1366_ir"
    doc := "SSOT #1366: classifies MTP/DF2 prefix agreement (1=MTP extends DF2, 2=fork at shared_p, 0=none)."
    params := [("shared_p", .u64), ("mtp_len", .u64), ("d_df2", .u64)]
    body := .retU64 irQ4SpecSharedPrefixSplit1366Expr }

def irQ4VfMoeNextLayerJoin1366Expr : BoolExpr :=
  .and (.lt (.satAdd (.var "l") (.lit 1)) (.var "l_end")) (.not (.var "next_has_ple"))

def irQ4VfMoeNextLayerJoin1366Fn : FnDecl :=
  { name := "q4_vf_moe_next_layer_join_1366_ir"
    doc := "SSOT #1366: defers shared-expert join into next layer hc_norm4_join when next layer has no PLE."
    params := [("l", .u64), ("l_end", .u64), ("next_has_ple", .bool)]
    body := .retBool irQ4VfMoeNextLayerJoin1366Expr }

def irQ4VfShDownSpecial1366Expr : BoolExpr :=
  .and (.var "fast_b8") (.and (.var "paired") (.not (.var "is_fp8")))

def irQ4VfShDownSpecial1366Fn : FnDecl :=
  { name := "q4_vf_sh_down_special_1366_ir"
    doc := "SSOT #1366: guards reuse_shared persistent down-projection dispatch."
    params := [("fast_b8", .bool), ("paired", .bool), ("is_fp8", .bool)]
    body := .retBool irQ4VfShDownSpecial1366Expr }

def irQ4VfShWaitBeforeDown1366Expr : BoolExpr :=
  .and (.var "sh_forked") (.not (.var "split"))

def irQ4VfShWaitBeforeDown1366Fn : FnDecl :=
  { name := "q4_vf_sh_wait_before_down_1366_ir"
    doc := "SSOT #1366: joins forked shared-expert stream before combined MoE down reduction."
    params := [("sh_forked", .bool), ("split", .bool)]
    body := .retBool irQ4VfShWaitBeforeDown1366Expr }

def irQ4VerifyTreeForkAtSplit1366Expr : BoolExpr :=
  .and (.var "is_tree") (.eq (.var "t") (.var "eff_split_m"))

def irQ4VerifyTreeForkAtSplit1366Fn : FnDecl :=
  { name := "q4_verify_tree_fork_at_split_1366_ir"
    doc := "SSOT #1366: restores PLE rolling history at tree fork boundary t == eff_split_m."
    params := [("is_tree", .bool), ("t", .u64), ("eff_split_m", .u64)]
    body := .retBool irQ4VerifyTreeForkAtSplit1366Expr }

def irQ4VerifyMtpNeedsSync1366Expr : BoolExpr :=
  .and (.var "has_mtp") (.le (.lit 1) (.var "base_pos"))

def irQ4VerifyMtpNeedsSync1366Fn : FnDecl :=
  { name := "q4_verify_mtp_needs_sync_1366_ir"
    doc := "SSOT #1366: guards MTP pending/ring sync prior to verify when base_pos >= 1."
    params := [("has_mtp", .bool), ("base_pos", .u64)]
    body := .retBool irQ4VerifyMtpNeedsSync1366Expr }

-- ============================================================================
-- Formal Theorems
-- ============================================================================

theorem q4_spec_mtp_neural_cap_bounds_1366 (pos cap : Nat) :
    let env : Env :=
      { u64Val := fun
          | "pos" => pos
          | "cap" => cap
          | _ => 0
        boolVal := fun _ => false }
    let out := evalU64 env irQ4SpecMtpNeuralCap1366Expr
    out ≤ cap ∧ out ≤ 4 := by
  simp only [irQ4SpecMtpNeuralCap1366Expr, evalU64, evalBool]
  have h3 : Nat.min u64MaxNat 3 = 3 := by decide
  have h4 : Nat.min u64MaxNat 4 = 4 := by decide
  simp only [h3, h4]
  constructor
  · exact Nat.min_le_left _ _
  · refine Nat.le_trans (Nat.min_le_right _ _) ?_
    split <;> omega

theorem q4_spec_tree_max_b_bounded_1366 (ema cap : Nat) :
    let env : Env :=
      { u64Val := fun
          | "ema_milli" => ema
          | "cap" => cap
          | _ => 0
        boolVal := fun _ => false }
    evalU64 env irQ4SpecTreeMaxB1366Expr ≤ 16 := by
  simp only [irQ4SpecTreeMaxB1366Expr, evalU64, evalBool]
  have h6 : Nat.min u64MaxNat 6 = 6 := by decide
  have h16 : Nat.min u64MaxNat 16 = 16 := by decide
  simp only [h6, h16]
  refine Nat.le_trans (Nat.min_le_right _ _) ?_
  split <;> omega

theorem q4_spec_df2_k_mode_closed_1366 (fixedK isSamp : Bool) (sp win ema : Nat) :
    let env : Env :=
      { u64Val := fun
          | "spilled_layers" => sp
          | "windows" => win
          | "ema_milli" => ema
          | _ => 0
        boolVal := fun
          | "fixed_k" => fixedK
          | "is_sampling" => isSamp
          | _ => false }
    evalU64 env irQ4SpecDf2KMode1366Expr ≤ 3 := by
  simp only [irQ4SpecDf2KMode1366Expr, evalU64, evalBool]
  have h0 : Nat.min u64MaxNat 0 = 0 := by decide
  have h1 : Nat.min u64MaxNat 1 = 1 := by decide
  have h2 : Nat.min u64MaxNat 2 = 2 := by decide
  have h3 : Nat.min u64MaxNat 3 = 3 := by decide
  simp only [h0, h1, h2, h3]
  cases fixedK <;> simp only [Bool.false_eq_true, ↓reduceIte] <;>
    (try split) <;> (try split) <;> (try split) <;> omega

theorem q4_verify_tree_valid_implies_geometry_1366
    (isGuided isSamp allowBs : Bool) (slot sp sm b : Nat)
    (hNoOv : sp + 1 ≤ u64MaxNat) :
    let env : Env :=
      { u64Val := fun
          | "active_slot" => slot
          | "split_parent" => sp
          | "split_m" => sm
          | "b" => b
          | _ => 0
        boolVal := fun
          | "is_guided" => isGuided
          | "is_sampling" => isSamp
          | "allow_bitset" => allowBs
          | _ => false }
    evalBool env irQ4VerifyTreeValid1366Expr = true →
      isGuided = false ∧ isSamp = false ∧ allowBs = false ∧ slot = 0 ∧ sp + 1 < sm ∧ sm < b := by
  simp only [irQ4VerifyTreeValid1366Expr, evalBool, evalU64, satAdd64]
  have h0 : Nat.min u64MaxNat 0 = 0 := by decide
  have h1 : Nat.min u64MaxNat 1 = 1 := by decide
  have heq : Nat.min u64MaxNat (sp + 1) = sp + 1 := Nat.min_eq_right hNoOv
  simp [h0, h1, heq, Bool.and_eq_true, decide_eq_true_eq]

theorem q4_spec_shared_prefix_split_closed_1366 (sp ml df : Nat) :
    let env : Env :=
      { u64Val := fun
          | "shared_p" => sp
          | "mtp_len" => ml
          | "d_df2" => df
          | _ => 0
        boolVal := fun _ => false }
    evalU64 env irQ4SpecSharedPrefixSplit1366Expr ≤ 2 := by
  simp only [irQ4SpecSharedPrefixSplit1366Expr, evalU64, evalBool]
  have h0 : Nat.min u64MaxNat 0 = 0 := by decide
  have h1 : Nat.min u64MaxNat 1 = 1 := by decide
  have h2 : Nat.min u64MaxNat 2 = 2 := by decide
  simp only [h0, h1, h2]
  (try split) <;> (try split) <;> omega

def specDecodeClusterTree1366Fns : List FnDecl :=
  [ irQ4VerifyTreeValid1366Fn
  , irQ4VerifyRopePos1366Fn
  , irQ4VerifyTreeRowOf1366Fn
  , irQ4VerifyWantSparse1366Fn
  , irQ4VerifyFullLinearAccept1366Fn
  , irQ4VerifyIsSlot01366Fn
  , irQ4VerifyGuidedFewAllowedOk1366Fn
  , irQ4VerifyGuidedIdentOk1366Fn
  , irQ4VerifyAccMatch1366Fn
  , irQ4VerifyBranchMatch1366Fn
  , irQ4VerifyMtpBranchCommitSplit1366Fn
  , irQ4SpecMtpNeuralCap1366Fn
  , irQ4SpecMtpHybridMin1366Fn
  , irQ4SpecTreeMaxB1366Fn
  , irQ4SpecDf2KMode1366Fn
  , irQ4SpecTreeRescueCounted1366Fn
  , irQ4SpecSharedPrefixSplit1366Fn
  , irQ4VfMoeNextLayerJoin1366Fn
  , irQ4VfShDownSpecial1366Fn
  , irQ4VfShWaitBeforeDown1366Fn
  , irQ4VerifyTreeForkAtSplit1366Fn
  , irQ4VerifyMtpNeedsSync1366Fn ]

end LeanSonic.Proofs.SpecDecodeClusterTree1366
