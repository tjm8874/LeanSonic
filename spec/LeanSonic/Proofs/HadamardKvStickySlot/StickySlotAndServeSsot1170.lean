/-
  LeanSonic — StickySlot & ServeQwen4 Control-Plane SSOT (#1170)
  ==============================================================
  Single-source-of-truth constants and `LowRustIR` decision guards for:
  - `crates/leansonic-core/src/sticky_slot.rs`
  - `crates/leansonic-cli/src/serve_qwen4.rs`
  Formalizes BPE respelling scan boundaries, strict-prefix reuse contracts,
  PromptPark / DiskPark / GDN header sizes & caps, ChatML stop-token isolation (`#714`),
  and respelled `max_new` clamping (`eff_len + clamp <= max_ctx`).
-/

import LeanSonic.Core.HardwareAxioms
import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.StickySlotAndServeSsot1170

open LeanSonic.Core.LowRustIR
open LeanSonic.Core.HardwareAxioms

/-! ## StickySlot & PromptPark SSOT Constants -/

def defaultLongContextThresholdSsot1170 : Nat := 4096
def defaultMaxIdleAgeSsot1170 : Nat := 64
def coldPrefixShareMinTokensSsot1170 : Nat := 512
def stickySlotHashChunkSsot1170 : Nat := 64
def defaultPromptParkGibSsot1170 : Nat := 4
def promptParkMinTokensSsot1170 : Nat := 2048
def q4Kvpk01HeaderBytesSsot1170 : Nat := 24
def q4Recp01HeaderBytesNoRingSsot1170 : Nat := 32
def q4Recp01HeaderBytesWithRingSsot1170 : Nat := 40
def promptParkDiskGibMinSsot1170 : Nat := 0
def promptParkDiskGibMaxSsot1170 : Nat := 1024
def promptParkDiskGibDefaultSsot1170 : Nat := 32
def promptParkMaxSpareKvBytesSsot1170 : Nat := 2147483648

def qwenTokEndoftextSsot1170 : Nat := 248044
def qwenTokImEndSsot1170 : Nat := 248046

/-! ## Pure Specifications & Formal Theorems -/

def qwen4ShouldStopChatToken1170Spec (tok : Nat) (inThinking : Bool) : Bool :=
  (tok == qwenTokImEndSsot1170) || ((tok == qwenTokEndoftextSsot1170) && !inThinking)

def qwen4ClampedRespelledMaxNew1170Spec (effLen maxNew maxCtx : Nat) : Nat :=
  Nat.min maxNew (maxCtx - effLen)

def stickyRespellCanScan1170Spec (heldLen promptLen : Nat) : Bool :=
  decide (0 < heldLen) && decide (1 < promptLen)

def stickySlotStrictReuseValid1170Spec (reuseLen promptLen : Nat) : Bool :=
  decide (0 < reuseLen) && decide (reuseLen < promptLen)

def stickySlotBudgetCanFit1170Spec (usedBytes addBytes budgetBytes : Nat) : Bool :=
  decide (satAdd64 usedBytes addBytes ≤ budgetBytes)

/-- **Theorem 1 (`qwen4_stop_token_thinking_isolation_1170`, Issue #1170)**:
    `<|im_end|>` (`248_046`) ALWAYS stops chat generation, while `<|endoftext|>` (`248_044`)
    NEVER stops generation while `inThinking = true` (`#714`). -/
theorem qwen4_stop_token_thinking_isolation_1170 (inThinking : Bool) :
    qwen4ShouldStopChatToken1170Spec qwenTokImEndSsot1170 inThinking = true ∧
    qwen4ShouldStopChatToken1170Spec qwenTokEndoftextSsot1170 true = false ∧
    qwen4ShouldStopChatToken1170Spec qwenTokEndoftextSsot1170 false = true := by
  cases inThinking <;> decide

/-- **Theorem 2 (`qwen4_clamped_respelled_max_new_within_ctx_1170`, Issue #1170)**:
    Whenever `effLen < maxCtx`, `effLen + qwen4ClampedRespelledMaxNew1170Spec effLen maxNew maxCtx ≤ maxCtx`. -/
theorem qwen4_clamped_respelled_max_new_within_ctx_1170
    (effLen maxNew maxCtx : Nat) (hLt : effLen < maxCtx) :
    effLen + qwen4ClampedRespelledMaxNew1170Spec effLen maxNew maxCtx ≤ maxCtx := by
  unfold qwen4ClampedRespelledMaxNew1170Spec
  have hMin : Nat.min maxNew (maxCtx - effLen) ≤ maxCtx - effLen := Nat.min_le_right _ _
  omega

/-- **Theorem 3 (`sticky_slot_ssot_header_and_disk_bounds_1170`, Issue #1170)**:
    Binary snapshot headers satisfy `24 < 32 < 40`, and default disk budget lies within `[0, 1024]`. -/
theorem sticky_slot_ssot_header_and_disk_bounds_1170 :
    q4Kvpk01HeaderBytesSsot1170 < q4Recp01HeaderBytesNoRingSsot1170 ∧
    q4Recp01HeaderBytesNoRingSsot1170 < q4Recp01HeaderBytesWithRingSsot1170 ∧
    promptParkDiskGibMinSsot1170 ≤ promptParkDiskGibDefaultSsot1170 ∧
    promptParkDiskGibDefaultSsot1170 ≤ promptParkDiskGibMaxSsot1170 := by
  decide

/-- **Theorem 4 (`sticky_respell_empty_rejected_1170`, Issue #1170)**:
    Empty held history or singleton prompt (`promptLen ≤ 1`) can never start respell scanning. -/
theorem sticky_respell_empty_rejected_1170 (heldLen promptLen : Nat)
    (h : heldLen = 0 ∨ promptLen ≤ 1) :
    stickyRespellCanScan1170Spec heldLen promptLen = false := by
  unfold stickyRespellCanScan1170Spec
  rcases h with rfl | h1
  · simp
  · simp; omega

/-! ## Layer 2 `LowRustIR` Predicates & Bit-Exact Proofs -/

def irQwen4ShouldStopChatToken1170Fn : FnDecl :=
  { name := "qwen4_should_stop_chat_token_1170_ir"
    doc := "Lean-verified ChatML stop-token predicate (`#714`, `#1170`)."
    params := [("tok", .u64), ("in_thinking", .bool)]
    body := .retBool (
      .or (.eq (.var "tok") (.lit qwenTokImEndSsot1170))
        (.and (.eq (.var "tok") (.lit qwenTokEndoftextSsot1170)) (.not (.var "in_thinking")))) }

def irQwen4CanClampRespelledMaxNew1170Fn : FnDecl :=
  { name := "qwen4_can_clamp_respelled_max_new_1170_ir"
    doc := "Lean-verified respelled prompt context headroom check (`eff_len < max_ctx`; `#714`, `#1170`)."
    params := [("eff_len", .u64), ("max_ctx", .u64)]
    body := .retBool (.lt (.var "eff_len") (.var "max_ctx")) }

def irQwen4ClampedRespelledMaxNew1170Fn : FnDecl :=
  { name := "qwen4_clamped_respelled_max_new_1170_ir"
    doc := "Lean-verified clamped `max_new = min(max_new, max_ctx - eff_len)` (`#714`, `#1170`)."
    params := [("eff_len", .u64), ("max_new", .u64), ("max_ctx", .u64)]
    body := .retU64 (.min (.var "max_new") (.satSub (.var "max_ctx") (.var "eff_len"))) }

def irStickyRespellCanScan1170Fn : FnDecl :=
  { name := "sticky_respell_can_scan_1170_ir"
    doc := "Lean-verified guard requiring non-empty held history and `prompt_len > 1` (`#682`, `#1170`)."
    params := [("held_len", .u64), ("prompt_len", .u64)]
    body := .retBool (.and (.lt (.lit 0) (.var "held_len")) (.lt (.lit 1) (.var "prompt_len"))) }

def irStickyRespellPairInBounds1170Fn : FnDecl :=
  { name := "sticky_respell_pair_in_bounds_1170_ir"
    doc := "Lean-verified dual-cursor loop invariant `i < held_len && j < prompt_len` (`#682`, `#1170`)."
    params := [("i", .u64), ("held_len", .u64), ("j", .u64), ("prompt_len", .u64)]
    body := .retBool (.and (.lt (.var "i") (.var "held_len")) (.lt (.var "j") (.var "prompt_len"))) }

def irStickyRespellAlignedBoundary1170Fn : FnDecl :=
  { name := "sticky_respell_aligned_boundary_1170_ir"
    doc := "Lean-verified token-boundary byte alignment check `hi_off == 0 && pj_off == 0` (`#682`, `#1170`)."
    params := [("hi_off", .u64), ("pj_off", .u64)]
    body := .retBool (.and (.eq (.var "hi_off") (.lit 0)) (.eq (.var "pj_off") (.lit 0))) }

def irStickyRespellNlScanContinue1170Fn : FnDecl :=
  { name := "sticky_respell_nl_scan_continue_1170_ir"
    doc := "Lean-verified bounded newline-bridge scan guard (`k < seq_len && k - start < 4 && !is_special`; `#802`, `#1170`)."
    params := [("k", .u64), ("seq_len", .u64), ("start", .u64), ("is_special", .bool)]
    body := .retBool (
      .and (.lt (.var "k") (.var "seq_len"))
        (.and (.lt (.satSub (.var "k") (.var "start")) (.lit 4))
          (.not (.var "is_special")))) }

def irStickyRespellStrictPrefixValid1170Fn : FnDecl :=
  { name := "sticky_respell_strict_prefix_valid_1170_ir"
    doc := "Lean-verified strict prefix bound `j <= max_strict` (`#682`, `#1170`)."
    params := [("j", .u64), ("max_strict", .u64)]
    body := .retBool (.le (.var "j") (.var "max_strict")) }

def irStickySlotStrictReuseValid1170Fn : FnDecl :=
  { name := "sticky_slot_strict_reuse_valid_1170_ir"
    doc := "Lean-verified strict prefix reuse bound `0 < reuse_len < prompt_len` (`#334`, `#1170`)."
    params := [("reuse_len", .u64), ("prompt_len", .u64)]
    body := .retBool (.and (.lt (.lit 0) (.var "reuse_len")) (.lt (.var "reuse_len") (.var "prompt_len"))) }

def irStickySlotBudgetCanFit1170Fn : FnDecl :=
  { name := "sticky_slot_budget_can_fit_1170_ir"
    doc := "Lean-verified saturating byte-budget admission check (`used + add <= budget`; `#398`, `#1170`)."
    params := [("used_bytes", .u64), ("add_bytes", .u64), ("budget_bytes", .u64)]
    body := .retBool (.le (.satAdd (.var "used_bytes") (.var "add_bytes")) (.var "budget_bytes")) }

def irServeQ4EmittedReachedLimit1170Fn : FnDecl :=
  { name := "serve_q4_emitted_reached_limit_1170_ir"
    doc := "Lean-verified decode step completion check `emitted >= max_new` (`#1170`)."
    params := [("emitted", .u64), ("max_new", .u64)]
    body := .retBool (.le (.var "max_new") (.var "emitted")) }

def irServeQ4CursorHasPending1170Fn : FnDecl :=
  { name := "serve_q4_cursor_has_pending_1170_ir"
    doc := "Lean-verified UTF-8 stream cursor pending check `cursor < buf_len` (`#1170`)."
    params := [("cursor", .u64), ("buf_len", .u64)]
    body := .retBool (.lt (.var "cursor") (.var "buf_len")) }

def irServeQ4SlotCountExceedsSolo1170Fn : FnDecl :=
  { name := "serve_q4_slot_count_exceeds_solo_1170_ir"
    doc := "Lean-verified multi-slot shared-wave threshold `active_len >= 2` (`#669`, `#1170`)."
    params := [("active_len", .u64)]
    body := .retBool (.le (.lit 2) (.var "active_len")) }

def irServeQ4LenNonZero1170Fn : FnDecl :=
  { name := "serve_q4_len_non_zero_1170_ir"
    doc := "Lean-verified non-empty length/count guard (`len > 0`; `#1170`)."
    params := [("len", .u64)]
    body := .retBool (.lt (.lit 0) (.var "len")) }

def irServeQ4U64Ge1170Fn : FnDecl :=
  { name := "serve_q4_u64_ge_1170_ir"
    doc := "Lean-verified inclusive lower-bound comparison `lhs >= rhs` (`#1170`)."
    params := [("lhs", .u64), ("rhs", .u64)]
    body := .retBool (.le (.var "rhs") (.var "lhs")) }

def irServeQ4U64Eq1170Fn : FnDecl :=
  { name := "serve_q4_u64_eq_1170_ir"
    doc := "Lean-verified exact token/slot/position equality guard `lhs == rhs` (`#1170`)."
    params := [("lhs", .u64), ("rhs", .u64)]
    body := .retBool (.eq (.var "lhs") (.var "rhs")) }

/-- **Theorem 5 (`ir_sticky_slot_and_serve_1170_exact`, Issue #1170)**:
    Core `LowRustIR` StickySlot & ServeQwen4 predicates match their Lean specifications bit-for-bit. -/
theorem ir_sticky_slot_and_serve_1170_exact
    (tok effLen maxNew maxCtx heldLen promptLen reuseLen usedBytes addBytes budgetBytes : Nat)
    (inThinking : Bool) :
    let env : Env :=
      { u64Val := fun name =>
          if name == "tok" then tok
          else if name == "eff_len" then effLen
          else if name == "max_new" then maxNew
          else if name == "max_ctx" then maxCtx
          else if name == "held_len" then heldLen
          else if name == "prompt_len" then promptLen
          else if name == "reuse_len" then reuseLen
          else if name == "used_bytes" then usedBytes
          else if name == "add_bytes" then addBytes
          else if name == "budget_bytes" then budgetBytes
          else 0
        boolVal := fun name => if name == "in_thinking" then inThinking else false }
    (match irQwen4ShouldStopChatToken1170Fn.body with
      | .retBool e => evalBool env e = qwen4ShouldStopChatToken1170Spec tok inThinking
      | _ => False) ∧
    (match irQwen4ClampedRespelledMaxNew1170Fn.body with
      | .retU64 e => evalU64 env e = qwen4ClampedRespelledMaxNew1170Spec effLen maxNew maxCtx
      | _ => False) ∧
    (match irStickyRespellCanScan1170Fn.body with
      | .retBool e => evalBool env e = stickyRespellCanScan1170Spec heldLen promptLen
      | _ => False) ∧
    (match irStickySlotStrictReuseValid1170Fn.body with
      | .retBool e => evalBool env e = stickySlotStrictReuseValid1170Spec reuseLen promptLen
      | _ => False) ∧
    (match irStickySlotBudgetCanFit1170Fn.body with
      | .retBool e => evalBool env e = stickySlotBudgetCanFit1170Spec usedBytes addBytes budgetBytes
      | _ => False) := by
  dsimp only [irQwen4ShouldStopChatToken1170Fn, irQwen4ClampedRespelledMaxNew1170Fn,
    irStickyRespellCanScan1170Fn, irStickySlotStrictReuseValid1170Fn,
    irStickySlotBudgetCanFit1170Fn, qwen4ShouldStopChatToken1170Spec,
    qwen4ClampedRespelledMaxNew1170Spec, stickyRespellCanScan1170Spec,
    stickySlotStrictReuseValid1170Spec, stickySlotBudgetCanFit1170Spec]
  simp [evalU64, evalBool, qwenTokImEndSsot1170, qwenTokEndoftextSsot1170, u64MaxNat]
  cases inThinking <;> by_cases h1 : tok = 248046 <;> by_cases h2 : tok = 248044 <;> simp_all

def stickySlotAndServeSsot1170Fns : List FnDecl :=
  [ irQwen4ShouldStopChatToken1170Fn
  , irQwen4CanClampRespelledMaxNew1170Fn
  , irQwen4ClampedRespelledMaxNew1170Fn
  , irStickyRespellCanScan1170Fn
  , irStickyRespellPairInBounds1170Fn
  , irStickyRespellAlignedBoundary1170Fn
  , irStickyRespellNlScanContinue1170Fn
  , irStickyRespellStrictPrefixValid1170Fn
  , irStickySlotStrictReuseValid1170Fn
  , irStickySlotBudgetCanFit1170Fn
  , irServeQ4EmittedReachedLimit1170Fn
  , irServeQ4CursorHasPending1170Fn
  , irServeQ4SlotCountExceedsSolo1170Fn
  , irServeQ4LenNonZero1170Fn
  , irServeQ4U64Ge1170Fn
  , irServeQ4U64Eq1170Fn
  ]

end LeanSonic.Proofs.StickySlotAndServeSsot1170
