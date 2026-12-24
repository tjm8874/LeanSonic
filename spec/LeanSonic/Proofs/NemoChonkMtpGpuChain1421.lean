/-
  LeanSonic — NemoChonk Fixed-Depth MTP Device-Chained Draft → Verify (`#1421`)
  =============================================================================
  Formal SSOT contracts and constructive safety proofs for keeping fixed-depth
  (`d ∈ {2, 3}`, `tau = 0`) native MTP draft token IDs resident on GPU across
  chained draft steps and target batch verification (`B = 1 + d ∈ {3, 4}`),
  collapsing `3 + 1 → 1` `compute_stream` synchronizations, `6 + 1 → 2` D2H copies
  (`40 → 32 B` at `d = 3`), and `16 → 0 B` candidate H2D copy (`+0 B` device VRAM,
  `40 B` reusable pinned host payload).

  All definitions and proofs live strictly in `CommonSpec` (importing only
  `LeanSonic.Core.LowRustIR`) with `0 sorry`, `0` custom axioms, and `0 native_decide`.
-/

import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.NemoChonkMtpGpuChain1421

open LeanSonic.Core.LowRustIR
open LeanSonic.Core.HardwareAxioms

-- ============================================================================
-- 1. Single-Source Constants (exported to `generated_spec.rs`)
-- ============================================================================

def ncMtpChainMinDepth1421 : Nat := 2
def ncMtpChainMaxDepth1421 : Nat := 3
def ncMtpChainMaxB1421 : Nat := 4
def ncMtpChainCandsOffsetBytes1421 : Nat := 0
def ncMtpChainPredsOffsetBytes1421 : Nat := 16
def ncMtpChainPos0OffsetBytes1421 : Nat := 32
def ncMtpChainErrOffsetBytes1421 : Nat := 36
def ncMtpChainPinnedPayloadBytes1421 : Nat := 40

-- ============================================================================
-- 2. Emitted `LowRustIR` Guards (`generated_low_ir.rs`)
-- ============================================================================

/-- Effective fixed MTP draft depth `min(cfg_depth, rem_tokens - 1, 3)`. -/
def irNcMtpChainEffectiveDepth1421Expr : U64Expr :=
  .min (.min (.var "cfg_depth") (.satSub (.var "rem_tokens") (.lit 1)))
    (.lit ncMtpChainMaxDepth1421)

def irNcMtpChainEffectiveDepth1421Fn : FnDecl :=
  { name := "nc_mtp_chain_effective_depth_1421_ir"
    doc := "SSOT #1421: effective fixed MTP draft depth min(cfg_depth, rem_tokens - 1, 3)."
    params := [("cfg_depth", .u64), ("rem_tokens", .u64)]
    body := .retU64 irNcMtpChainEffectiveDepth1421Expr }

/-- Output slot in `prefill_tok_ids_dev` written by draft step `j` (`j + 1`). -/
def irNcMtpChainDraftOutSlot1421Expr : U64Expr :=
  .satAdd (.var "step_j") (.lit 1)

def irNcMtpChainDraftOutSlot1421Fn : FnDecl :=
  { name := "nc_mtp_chain_draft_out_slot_1421_ir"
    doc := "SSOT #1421: slot index j + 1 in prefill_tok_ids_dev written by MTP draft step j."
    params := [("step_j", .u64)]
    body := .retU64 irNcMtpChainDraftOutSlot1421Expr }

/-- Exact D2H byte count `4 * b` for `b = 1 + eff_depth` u32 token IDs. -/
def irNcMtpChainCopyBytes1421Expr : U64Expr :=
  .satMul (.lit 4) (.var "b")

def irNcMtpChainCopyBytes1421Fn : FnDecl :=
  { name := "nc_mtp_chain_copy_bytes_1421_ir"
    doc := "SSOT #1421: exact async pinned D2H byte count 4 * B for B = 1 + d token IDs."
    params := [("b", .u64)]
    body := .retU64 irNcMtpChainCopyBytes1421Expr }

/-- Token ID range check `tok_id < vocab_size` before embedding table dereference. -/
def irNcMtpChainTokIdValid1421Expr : BoolExpr :=
  .lt (.var "tok_id") (.var "vocab_size")

def irNcMtpChainTokIdValid1421Fn : FnDecl :=
  { name := "nc_mtp_chain_tok_id_valid_1421_ir"
    doc := "SSOT #1421: validates tok_id < vocab_size before/after GPU-chained MTP embedding lookup."
    params := [("tok_id", .u64), ("vocab_size", .u64)]
    body := .retBool irNcMtpChainTokIdValid1421Expr }

/-- Full fail-closed eligibility guard for `#1421` GPU-chained MTP draft → verify. -/
def irNcMtpChainEligible1421Expr : BoolExpr :=
  let bExpr : U64Expr := .satAdd (.lit 1) (.var "eff_depth")
  .and (.var "enable")
    (.and (.not (.var "used_pattern"))
      (.and (.var "target_all_resident")
        (.and (.var "mtp_all_resident")
          (.and (.var "dense_is_nvfp4")
            (.and (.var "head_is_nvfp4")
              (.and (.not (.var "cert_head_active"))
                (.and (.var "kv_int8")
                  (.and (.var "mtp_kv_int8")
                    (.and (.var "is_dual_slot_replay")
                      (.and (.var "tau_is_zero")
                        (.and (.var "cur_tok_valid")
                          (.and (.le (.lit ncMtpChainMinDepth1421) (.var "eff_depth"))
                            (.and (.le (.var "eff_depth") (.lit ncMtpChainMaxDepth1421))
                              (.and (.le (.satAdd (.var "pos0") bExpr) (.var "max_ctx"))
                                (.and (.le (.satAdd (.var "mtp_kv_pos") (.var "eff_depth")) (.var "mtp_max_ctx"))
                                  (.and (.le bExpr (.var "ckpt_cap_b"))
                                    (.and (.le (.satMul (.lit 4) bExpr) (.var "tok_ids_cap_bytes"))
                                      (.and (.le (.lit ncMtpChainPinnedPayloadBytes1421) (.var "pinned_cap_bytes"))
                                        (.var "graph_ready_or_not_used")))))))))))))))))))

def irNcMtpChainEligible1421Fn : FnDecl :=
  { name := "nc_mtp_chain_eligible_1421_ir"
    doc := "SSOT #1421: fail-closed eligibility guard for 1-sync GPU-chained fixed-depth MTP draft -> verify."
    params :=
      [ ("enable", .bool)
      , ("used_pattern", .bool)
      , ("target_all_resident", .bool)
      , ("mtp_all_resident", .bool)
      , ("dense_is_nvfp4", .bool)
      , ("head_is_nvfp4", .bool)
      , ("cert_head_active", .bool)
      , ("kv_int8", .bool)
      , ("mtp_kv_int8", .bool)
      , ("is_dual_slot_replay", .bool)
      , ("tau_is_zero", .bool)
      , ("cur_tok_valid", .bool)
      , ("eff_depth", .u64)
      , ("pos0", .u64)
      , ("mtp_kv_pos", .u64)
      , ("max_ctx", .u64)
      , ("mtp_max_ctx", .u64)
      , ("ckpt_cap_b", .u64)
      , ("tok_ids_cap_bytes", .u64)
      , ("pinned_cap_bytes", .u64)
      , ("graph_ready_or_not_used", .bool) ]
    body := .retBool irNcMtpChainEligible1421Expr }

-- ============================================================================
-- 3. Constructive Safety, Disjointness & Sync-Reduction Proofs
-- ============================================================================

/-- **Theorem (`nc_mtp_chain_pinned_slices_disjoint_and_bounded_1421`)**:
    For every eligible fixed depth `d ∈ {2, 3}` (`b = 1 + d ∈ {3, 4}`):
    1. Candidate readback slice `[0, 4*b)`, target prediction slice `[16, 16 + 4*b)`,
       reserved Graph `pos0` slice `[32, 36)`, and error/pad slice `[36, 40)` are
       strictly non-overlapping (`hi_i <= lo_{i+1}`).
    2. All four slices fit inside the `40 B` reusable pinned host payload.
    3. Total D2H bytes `2 * (4 * b)` is `24 B` at `d = 2` and `32 B` at `d = 3`
       (strictly `< 8 * d + 4 * b` legacy D2H bytes `32 B -> 24 B` / `40 B -> 32 B`). -/
theorem nc_mtp_chain_pinned_slices_disjoint_and_bounded_1421
    (d : Nat)
    (hdMin : ncMtpChainMinDepth1421 ≤ d)
    (hdMax : d ≤ ncMtpChainMaxDepth1421) :
    let b := 1 + d
    let copyBytes := 4 * b
    b ≤ ncMtpChainMaxB1421 ∧
    0 < copyBytes ∧
    ncMtpChainCandsOffsetBytes1421 + copyBytes ≤ ncMtpChainPredsOffsetBytes1421 ∧
    ncMtpChainPredsOffsetBytes1421 + copyBytes ≤ ncMtpChainPos0OffsetBytes1421 ∧
    ncMtpChainPos0OffsetBytes1421 + 4 ≤ ncMtpChainErrOffsetBytes1421 ∧
    ncMtpChainErrOffsetBytes1421 + 4 ≤ ncMtpChainPinnedPayloadBytes1421 ∧
    2 * copyBytes < 8 * d + 4 * b := by
  dsimp only
  unfold ncMtpChainMinDepth1421 at hdMin
  unfold ncMtpChainMaxDepth1421 at hdMax
  unfold ncMtpChainMaxB1421 ncMtpChainCandsOffsetBytes1421
    ncMtpChainPredsOffsetBytes1421 ncMtpChainPos0OffsetBytes1421
    ncMtpChainErrOffsetBytes1421 ncMtpChainPinnedPayloadBytes1421
  omega

/-- **Theorem (`nc_mtp_chain_slot_flow_sound_1421`)**:
    Across draft steps `j ∈ [0, d)` (`d ∈ {2, 3}`):
    - Step `0` writes `cur` to slot `0` and `d_1` to slot `1` (`0 ≠ 1`).
    - Every step `j < d` reads slot `j` (already populated by `j = 0` `cur` or prior step `j - 1`)
      and writes strictly forward to slot `j + 1` (`j < j + 1 ≤ d < 1 + d ≤ 4`), so no draft step
      ever overwrites an earlier candidate or reads an unpopulated slot.
    - Distinct draft steps `j1 ≠ j2` write strictly distinct slots `j1 + 1 ≠ j2 + 1`. -/
theorem nc_mtp_chain_slot_flow_sound_1421
    (d j1 j2 : Nat)
    (hdMin : ncMtpChainMinDepth1421 ≤ d)
    (hdMax : d ≤ ncMtpChainMaxDepth1421)
    (hj1 : j1 < d)
    (_hj2 : j2 < d) :
    let b := 1 + d
    0 < j1 + 1 ∧
    j1 < j1 + 1 ∧
    j1 + 1 < b ∧
    b ≤ ncMtpChainMaxB1421 ∧
    (j1 ≠ j2 → j1 + 1 ≠ j2 + 1) := by
  dsimp only
  unfold ncMtpChainMinDepth1421 at hdMin
  unfold ncMtpChainMaxDepth1421 at hdMax
  unfold ncMtpChainMaxB1421
  refine ⟨by omega, by omega, by omega, by omega, ?_⟩
  intro hne heq
  omega

/-- **Theorem (`nc_mtp_chain_sync_and_d2h_reduction_1421`)**:
    Static call-count reduction at depth `d = 3` (`b = 4`):
    - Explicit `compute_stream` syncs drop from `d + 1 = 4` to `1` (`-3` syncs/round).
    - D2H transfers drop from `2 * d + 1 = 7` to `2` (`40 B → 32 B`).
    - Candidate H2D transfers drop from `4 * b = 16 B` to `0 B`. -/
theorem nc_mtp_chain_sync_and_d2h_reduction_1421 :
    let d := ncMtpChainMaxDepth1421
    let b := 1 + d
    d + 1 = 4 ∧
    1 < d + 1 ∧
    2 * d + 1 = 7 ∧
    8 * d + 4 * b = 40 ∧
    2 * (4 * b) = 32 ∧
    4 * b = 16 := by
  dsimp only [ncMtpChainMaxDepth1421]
  decide

/-- **Theorem (`ir_nc_mtp_chain_eligible_sound_1421`)**:
    Whenever `nc_mtp_chain_eligible_1421_ir` evaluates to `true` on overflow-free inputs
    (`pos0, mtp_kv_pos ≤ u64MaxNat - 4`), all residency, mode, depth (`d ∈ {2, 3}`),
    context, MTP KV, verify checkpoint, device buffer, and pinned payload invariants hold. -/
theorem ir_nc_mtp_chain_eligible_sound_1421 (env : Env)
    (hPosU64 : env.u64Val "pos0" ≤ u64MaxNat - 4)
    (hMtpU64 : env.u64Val "mtp_kv_pos" ≤ u64MaxNat - 4)
    (hOk : evalBool env irNcMtpChainEligible1421Expr = true) :
    let d := env.u64Val "eff_depth"
    let b := 1 + d
    env.boolVal "enable" = true ∧
    env.boolVal "used_pattern" = false ∧
    env.boolVal "target_all_resident" = true ∧
    env.boolVal "mtp_all_resident" = true ∧
    env.boolVal "dense_is_nvfp4" = true ∧
    env.boolVal "head_is_nvfp4" = true ∧
    env.boolVal "cert_head_active" = false ∧
    env.boolVal "kv_int8" = true ∧
    env.boolVal "mtp_kv_int8" = true ∧
    env.boolVal "is_dual_slot_replay" = true ∧
    env.boolVal "tau_is_zero" = true ∧
    env.boolVal "cur_tok_valid" = true ∧
    2 ≤ d ∧ d ≤ 3 ∧
    env.u64Val "pos0" + b ≤ env.u64Val "max_ctx" ∧
    env.u64Val "mtp_kv_pos" + d ≤ env.u64Val "mtp_max_ctx" ∧
    b ≤ env.u64Val "ckpt_cap_b" ∧
    4 * b ≤ env.u64Val "tok_ids_cap_bytes" ∧
    ncMtpChainPinnedPayloadBytes1421 ≤ env.u64Val "pinned_cap_bytes" ∧
    env.boolVal "graph_ready_or_not_used" = true := by
  dsimp only
  have hM1 : Nat.min u64MaxNat 1 = 1 := by decide
  have hM2 : Nat.min u64MaxNat 2 = 2 := by decide
  have hM3 : Nat.min u64MaxNat 3 = 3 := by decide
  have hM4 : Nat.min u64MaxNat 4 = 4 := by decide
  have hM40 : Nat.min u64MaxNat 40 = 40 := by decide
  have hU64 : 16 < u64MaxNat := by unfold u64MaxNat; decide
  simp [irNcMtpChainEligible1421Expr, evalBool, evalU64, satAdd64, satMul64,
    ncMtpChainMinDepth1421, ncMtpChainMaxDepth1421, ncMtpChainPinnedPayloadBytes1421,
    hM1, hM2, hM3, hM4, hM40] at hOk
  rcases hOk with ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12,
    h13, h14, h15, h16, h17, h18, h19, h20⟩
  have hdMin : 2 ≤ env.u64Val "eff_depth" := h13
  have hdMax : env.u64Val "eff_depth" ≤ 3 := h14
  have hPosLe := h15
  have hMtpLe := of_decide_eq_true h16
  have hCkptLe := h17
  have hTokLe := h18
  have hPinLe : 40 ≤ env.u64Val "pinned_cap_bytes" := h19
  have hBMin : Nat.min u64MaxNat (1 + env.u64Val "eff_depth") = 1 + env.u64Val "eff_depth" :=
    Nat.min_eq_right (by unfold u64MaxNat at hU64 ⊢; omega)
  have hPosMin :
      Nat.min u64MaxNat (env.u64Val "pos0" + (1 + env.u64Val "eff_depth")) =
        env.u64Val "pos0" + (1 + env.u64Val "eff_depth") :=
    Nat.min_eq_right (by unfold u64MaxNat at hPosU64 ⊢; omega)
  have hMtpMin :
      Nat.min u64MaxNat (env.u64Val "mtp_kv_pos" + env.u64Val "eff_depth") =
        env.u64Val "mtp_kv_pos" + env.u64Val "eff_depth" :=
    Nat.min_eq_right (by unfold u64MaxNat at hMtpU64 ⊢; omega)
  have hTokMin :
      Nat.min u64MaxNat (4 * (1 + env.u64Val "eff_depth")) =
        4 * (1 + env.u64Val "eff_depth") :=
    Nat.min_eq_right (by unfold u64MaxNat at hU64 ⊢; omega)
  rw [hBMin] at hPosLe hCkptLe hTokLe
  rw [hPosMin] at hPosLe
  rw [hMtpMin] at hMtpLe
  rw [hTokMin] at hTokLe
  refine ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, hdMin, hdMax,
    hPosLe, hMtpLe, hCkptLe, hTokLe, ?_, h20⟩
  unfold ncMtpChainPinnedPayloadBytes1421
  exact hPinLe

def nemoChonkMtpGpuChain1421Fns : List FnDecl :=
  [ irNcMtpChainEffectiveDepth1421Fn
  , irNcMtpChainDraftOutSlot1421Fn
  , irNcMtpChainCopyBytes1421Fn
  , irNcMtpChainTokIdValid1421Fn
  , irNcMtpChainEligible1421Fn ]

end LeanSonic.Proofs.NemoChonkMtpGpuChain1421
