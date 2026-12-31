/-
  Issues `#1668` & `#1694`: Self-SSOT % Audits #32 & #33 (`v3.14.1+`)
  ===================================================================
  Clean-room Lean 4 SSOT constants, `LowRustIR` decision/loop guards, and soundness
  proofs (`0 sorry`, `0` custom axioms):
    1. Remaining non-boilerplate `unvC` items across `inkling2_gpu`, `qwen38_dense_plane`,
       `episodic_recall`, `serving/pipeline`, `serve_dory2`, `nvme_prefix_cache`, and `cuda_ffi`.
    2. Pure `LowRustIR` decision/loop guards for top `unvD` hotspots:
       - `crates/leansonic-cli/src/` (`cli_arg_idx_lt_1668_ir`, `cli_max_tokens_clamp_1668_ir`,
         `cli_seqs_clamp_1668_ir`, `cli_ctx_valid_1668_ir`)
       - `crates/leansonic-core/src/blocks/*` (`swa_ring_slot_in_bounds_1668_ir`,
         `swa_rewind_within_window_1668_ir`, `block_loop_idx_lt_1668_ir`,
         `nvme_verify_worker_can_acquire_1694_ir`).
-/

import LeanSonic.Core.HardwareAxioms
import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.SelfSsotAudit32_33_1668_1694

open LeanSonic.Core.HardwareAxioms
open LeanSonic.Core.LowRustIR

-- ============================================================================
-- 1. SSOT Constants (`#1668`, `#1694`)
-- ============================================================================

abbrev q38DensePlaneFrameMagic1668 : Nat := 0x3146514C -- "LQF1" LE u32
abbrev defaultBlackwellMinor1694 : Nat := 0
abbrev cliMaxConcurrentSeqs1668 : Nat := 64
abbrev cliMinContextTokens1668 : Nat := 64
abbrev cliMaxContextTokens1668 : Nat := 1048576

theorem audit32_33_constants_invariants_1694 :
    q38DensePlaneFrameMagic1668 = 0x3146514C ∧
    defaultBlackwellMinor1694 = 0 ∧
    cliMinContextTokens1668 < cliMaxContextTokens1668 ∧
    0 < cliMaxConcurrentSeqs1668 := by
  decide

-- ============================================================================
-- 2. LowRustIR Guards for CLI, Shared Blocks & NVMe Cache (`#1668`, `#1694`)
-- ============================================================================

def irCliArgIdxLt1668Expr : BoolExpr :=
  .lt (.var "idx") (.var "len")

def irCliArgIdxLt1668Fn : FnDecl :=
  { name := "cli_arg_idx_lt_1668_ir"
    doc := "SSOT #1668: bounded CLI argument cursor guard idx < len."
    params := [("idx", .u64), ("len", .u64)]
    body := .retBool irCliArgIdxLt1668Expr }

def irCliMaxTokensClamp1668Expr : U64Expr :=
  .min (.var "requested") (.var "cap")

def irCliMaxTokensClamp1668Fn : FnDecl :=
  { name := "cli_max_tokens_clamp_1668_ir"
    doc := "SSOT #1668: clamps requested generation budget to model/context capacity."
    params := [("requested", .u64), ("cap", .u64)]
    body := .retU64 irCliMaxTokensClamp1668Expr }

def irCliSeqsClamp1668Expr : U64Expr :=
  .max (.lit 1) (.min (.var "seqs") (.lit cliMaxConcurrentSeqs1668))

def irCliSeqsClamp1668Fn : FnDecl :=
  { name := "cli_seqs_clamp_1668_ir"
    doc := "SSOT #1668: clamps CLI concurrency slot count into 1..=64."
    params := [("seqs", .u64)]
    body := .retU64 irCliSeqsClamp1668Expr }

def irCliCtxValid1668Expr : BoolExpr :=
  .and (.le (.lit cliMinContextTokens1668) (.var "ctx"))
       (.le (.var "ctx") (.lit cliMaxContextTokens1668))

def irCliCtxValid1668Fn : FnDecl :=
  { name := "cli_ctx_valid_1668_ir"
    doc := "SSOT #1668: validates CLI max context length lies in [64, 1,048,576]."
    params := [("ctx", .u64)]
    body := .retBool irCliCtxValid1668Expr }

def irBlockLoopIdxLt1668Expr : BoolExpr :=
  .lt (.var "idx") (.var "limit")

def irBlockLoopIdxLt1668Fn : FnDecl :=
  { name := "block_loop_idx_lt_1668_ir"
    doc := "SSOT #1668: bounded shared-block iteration guard idx < limit."
    params := [("idx", .u64), ("limit", .u64)]
    body := .retBool irBlockLoopIdxLt1668Expr }

def irSwaRingSlotInBounds1668Expr : BoolExpr :=
  .and (.lt (.lit 0) (.var "ring_cap"))
       (.lt (.var "slot") (.var "ring_cap"))

def irSwaRingSlotInBounds1668Fn : FnDecl :=
  { name := "swa_ring_slot_in_bounds_1668_ir"
    doc := "SSOT #1668: certifies SWA ring slot index lies strictly inside [0, ring_cap)."
    params := [("slot", .u64), ("ring_cap", .u64)]
    body := .retBool irSwaRingSlotInBounds1668Expr }

def irSwaRewindWithinWindow1668Expr : BoolExpr :=
  .and (.le (.var "target_pos") (.var "cur_pos"))
       (.le (.satSub (.var "cur_pos") (.var "target_pos")) (.var "window_cap"))

def irSwaRewindWithinWindow1668Fn : FnDecl :=
  { name := "swa_rewind_within_window_1668_ir"
    doc := "SSOT #1668: certifies SWA KV rewind distance cur_pos - target_pos fits inside retained window_cap."
    params := [("target_pos", .u64), ("cur_pos", .u64), ("window_cap", .u64)]
    body := .retBool irSwaRewindWithinWindow1668Expr }

def irNvmeVerifyWorkerCanAcquire1694Expr : BoolExpr :=
  .lt (.var "active_workers") (.var "max_workers")

def irNvmeVerifyWorkerCanAcquire1694Fn : FnDecl :=
  { name := "nvme_verify_worker_can_acquire_1694_ir"
    doc := "SSOT #1694: authorizes reserving an extra SHA-256 NVMe verify worker iff active_workers < max_workers."
    params := [("active_workers", .u64), ("max_workers", .u64)]
    body := .retBool irNvmeVerifyWorkerCanAcquire1694Expr }

def selfSsotAudit32_33_1668_1694Fns : List FnDecl :=
  [ irCliArgIdxLt1668Fn
  , irCliMaxTokensClamp1668Fn
  , irCliSeqsClamp1668Fn
  , irCliCtxValid1668Fn
  , irBlockLoopIdxLt1668Fn
  , irSwaRingSlotInBounds1668Fn
  , irSwaRewindWithinWindow1668Fn
  , irNvmeVerifyWorkerCanAcquire1694Fn ]

-- ============================================================================
-- 3. Soundness Theorems (`0 sorry`, `0` custom axioms)
-- ============================================================================

theorem cli_seqs_clamp_bounds_1668 (env : Env) :
    1 ≤ evalU64 env irCliSeqsClamp1668Expr ∧
    evalU64 env irCliSeqsClamp1668Expr ≤ cliMaxConcurrentSeqs1668 := by
  have h1 : Nat.min u64MaxNat 1 = 1 := by decide
  have h64 : Nat.min u64MaxNat cliMaxConcurrentSeqs1668 = 64 := by decide
  simp only [irCliSeqsClamp1668Expr, evalU64, h1, h64, cliMaxConcurrentSeqs1668,
    Nat.max_def, Nat.min_def]
  split <;> split <;> omega

theorem swa_rewind_and_nvme_worker_sound_1694 (env : Env) :
    (evalBool env irSwaRewindWithinWindow1668Expr = true →
      env.u64Val "target_pos" ≤ env.u64Val "cur_pos" ∧
      env.u64Val "cur_pos" - env.u64Val "target_pos" ≤ env.u64Val "window_cap") ∧
    (evalBool env irNvmeVerifyWorkerCanAcquire1694Expr = true →
      env.u64Val "active_workers" + 1 ≤ env.u64Val "max_workers") := by
  constructor
  · intro hS
    simp only [irSwaRewindWithinWindow1668Expr, evalBool, evalU64, Bool.and_eq_true] at hS
    exact ⟨of_decide_eq_true hS.1, of_decide_eq_true hS.2⟩
  · intro hN
    simp only [irNvmeVerifyWorkerCanAcquire1694Expr, evalBool, evalU64] at hN
    have hLt := of_decide_eq_true hN
    omega

end LeanSonic.Proofs.SelfSsotAudit32_33_1668_1694
