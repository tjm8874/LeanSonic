/-
  LeanSonic — Live Split-Aligned Prefix Reuse & Tail-Split Mismatch Guard (#1193)
  ================================================================================
  Aligns live `IdleCached` pure-prefill prefix reuse with `#1179`'s dynamic chunk splitter
  (`q4PfFirstChunkLen1179Spec` when `max_b > 2048` and `max_b % 2048 = 0`):

  1. `canReuseQwen4LiveSplit1193`: Authorizes reusing a pure-prefill live `IdleCached` slot at
     `K = reuseLen` when `K >= 2048`, `K % 2048 = 0`, `M > 2048`, `M % 2048 = 0`, and
     `3 <= promptLen - K < 32` (so cold prefill splits `promptLen` at `K`, leaving the exact
     `[t]` suffix chunk — `P(K + t) = P(K) ++ [t]`, measured `100% 0-ULP` & `-92.5%..-94.4%` TTFT).
  2. `isQwen4LiveTailSplitMismatch1193`: Rejects the `#1032` soundness gap when `M > 2048`,
     `M % 2048 = 0`, `1 <= promptLen % 2048 < 32`, and `K % 2048 != 0` (e.g. `K = 6080, t = 80,
     T = 6160`: cold runs `[6144, 16]`, cached runs `[6080, 80]`, which diverges on real Blackwell
     hardware across `M = 2048, 4096, 8192, 18432` and both `Q6 = 0/1`).
-/

import LeanSonic.Core.HardwareAxioms
import LeanSonic.Core.LowRustIR
import LeanSonic.Proofs.VramAdmission.PrefillChunkPlan1179

namespace LeanSonic.Proofs.LiveSplitPrefixReuse1193

open LeanSonic.Core.LowRustIR
open LeanSonic.Core.HardwareAxioms
open LeanSonic.Proofs.VramAdmission.PrefillChunkPlan1179

def q4LiveSplitBase1193 : Nat := q4PfBaseChunk1179 -- 2048
def q4LiveSplitMinSuffix1193 : Nat := 3
def q4LiveSplitMaxSuffixExcl1193 : Nat := q4PfTail32Guard1179 -- 32
def q4LiveTailOnlyMaxSuffix1207 : Nat := 2

/-- Authorizes live `IdleCached` pure-prefill reuse when `#1179` splits `promptLen` at `reuseLen`
    and leaves a `3..31`-token suffix (`t = 1, 2` enter `forward_token` and remain rejected). -/
def canReuseQwen4LiveSplit1193 (promptLen reuseLen maxB : Nat)
    (isExactFp32 hasDecodeTokens : Bool) : Bool :=
  isExactFp32 && !hasDecodeTokens &&
    decide (q4LiveSplitBase1193 < maxB) &&
    decide (maxB % q4LiveSplitBase1193 = 0) &&
    decide (q4LiveSplitBase1193 ≤ reuseLen) &&
    decide (reuseLen % q4LiveSplitBase1193 = 0) &&
    decide (reuseLen < promptLen) &&
    decide (q4LiveSplitMinSuffix1193 ≤ promptLen - reuseLen) &&
    decide (promptLen - reuseLen < q4LiveSplitMaxSuffixExcl1193)

/-- Detects the `#1032` tail-split mismatch under `#1179` (`M > 2048`): when `promptLen % 2048`
    is in `1..31`, cold prefill splits at a multiple of `2048`, so any non-`2048`-aligned `reuseLen`
    crosses the `b = 32` HC BF16 boundary (e.g. `K = 6080, t = 80, T = 6160`). -/
def isQwen4LiveTailSplitMismatch1193 (promptLen reuseLen maxB : Nat) : Bool :=
  decide (q4LiveSplitBase1193 < maxB) &&
    decide (maxB % q4LiveSplitBase1193 = 0) &&
    decide (1 ≤ promptLen % q4LiveSplitBase1193) &&
    decide (promptLen % q4LiveSplitBase1193 < q4LiveSplitMaxSuffixExcl1193) &&
    decide (reuseLen % q4LiveSplitBase1193 ≠ 0)

/-- Authorizes opt-in live `IdleCached` pure-prefill tail-only reuse (`#1207`) when
    `#1179` splits `promptLen` at `reuseLen` and leaves a `1..=2`-token suffix that MUST
    be dispatched via `prefill_slot_chunk_tail_only` (bypassing `forward_token`). -/
def canReuseQwen4LiveTailOnly1207 (promptLen reuseLen maxB : Nat)
    (isExactFp32 hasDecodeTokens : Bool) : Bool :=
  isExactFp32 && !hasDecodeTokens &&
    decide (q4LiveSplitBase1193 < maxB) &&
    decide (maxB % q4LiveSplitBase1193 = 0) &&
    decide (q4LiveSplitBase1193 ≤ reuseLen) &&
    decide (reuseLen % q4LiveSplitBase1193 = 0) &&
    decide (reuseLen < promptLen) &&
    decide (1 ≤ promptLen - reuseLen) &&
    decide (promptLen - reuseLen ≤ q4LiveTailOnlyMaxSuffix1207)

/-! ## Gate 1 Formal Theorems -/

/-- **Theorem 1 (`q4_pf_1179_step_matches_1193`, Issue #1193)**:
    Every `#1179` chunk step on `rem + t` (`rem >= 2048, rem % 2048 = 0, 1 <= t < 32`) takes the
    exact same chunk length as on `rem` (`maxB` while `maxB < rem`, else `rem`, leaving `[t]`). -/
theorem q4_pf_1179_step_matches_1193 (rem maxB t : Nat)
    (hMb : 2048 < maxB) (hRem : 2048 ≤ rem) (hRemMod : rem % 2048 = 0)
    (hTlo : 1 ≤ t) (hThi : t < 32) :
    q4PfFirstChunkLen1179Spec (rem + t) maxB true =
      q4PfFirstChunkLen1179Spec rem maxB true ∧
    q4PfFirstChunkLen1179Spec rem maxB true = Nat.min rem maxB := by
  unfold q4PfFirstChunkLen1179Spec q4PfBaseChunk1179 q4PfTail32Guard1179
  have hModT : (rem + t) % 2048 = t := by omega
  have hGtRem : 2048 < rem + t := by omega
  have hSub : rem + t - t = rem := by omega
  have hR0 : ¬ (1 ≤ rem % 2048) := by omega
  by_cases hRemGt : 2048 < rem
  · simp [hMb, hRemGt, hGtRem, hModT, hTlo, hThi, hSub, hR0]
  · have hEq : rem = 2048 := by omega
    subst hEq
    simp [hMb, hGtRem, hModT, hTlo, hThi, hSub]

/-- **Theorem 2 (`can_reuse_qwen4_live_split_sound_1193`, Issue #1193)**:
    Every authorized live split reuse guarantees `ExactFp32`, zero decode tokens, `2048`-aligned
    `maxB > 2048` and `reuseLen >= 2048`, strict prefix, and suffix in `[3, 31]`. -/
theorem can_reuse_qwen4_live_split_sound_1193
    (promptLen reuseLen maxB : Nat) (isExactFp32 hasDecodeTokens : Bool)
    (h : canReuseQwen4LiveSplit1193 promptLen reuseLen maxB isExactFp32 hasDecodeTokens = true) :
    isExactFp32 = true ∧ hasDecodeTokens = false ∧
      2048 < maxB ∧ maxB % 2048 = 0 ∧
      2048 ≤ reuseLen ∧ reuseLen % 2048 = 0 ∧
      reuseLen < promptLen ∧ reuseLen + 3 ≤ promptLen ∧ promptLen < reuseLen + 32 := by
  unfold canReuseQwen4LiveSplit1193 q4LiveSplitBase1193 q4LiveSplitMinSuffix1193
    q4LiveSplitMaxSuffixExcl1193 q4PfBaseChunk1179 q4PfTail32Guard1179 at h
  cases isExactFp32 <;> cases hasDecodeTokens <;> simp_all <;> omega

/-- **Theorem 3 (`live_split_1193_matches_gpu_matrix`, Issue #1193)**:
    Verifies concrete primary cases (`K = 6144, t = 16`), short-tail rejections (`t = 1, 2`),
    and the `#1032` `K = 6080, t = 80, T = 6160` boundary-cross mismatch across `M = 4096/8192/18432`. -/
theorem live_split_1193_matches_gpu_matrix :
    canReuseQwen4LiveSplit1193 6160 6144 4096 true false = true ∧
    canReuseQwen4LiveSplit1193 6160 6144 8192 true false = true ∧
    canReuseQwen4LiveSplit1193 6160 6144 18432 true false = true ∧
    canReuseQwen4LiveSplit1193 6160 6144 2048 true false = false ∧
    canReuseQwen4LiveSplit1193 6145 6144 8192 true false = false ∧
    canReuseQwen4LiveSplit1193 6146 6144 8192 true false = false ∧
    canReuseQwen4LiveSplit1193 6160 6080 8192 true false = false ∧
    isQwen4LiveTailSplitMismatch1193 6160 6080 4096 = true ∧
    isQwen4LiveTailSplitMismatch1193 6160 6080 8192 = true ∧
    isQwen4LiveTailSplitMismatch1193 6160 6080 18432 = true ∧
    isQwen4LiveTailSplitMismatch1193 6160 6144 8192 = false ∧
    isQwen4LiveTailSplitMismatch1193 6160 6080 2048 = false := by
  decide

/-- **Theorem 4 (`can_reuse_qwen4_live_tail_only_sound_1207`, Issue #1207)**:
    Every opt-in tail-only reuse guarantees `ExactFp32`, zero decode tokens, `2048`-aligned
    `maxB > 2048` and `reuseLen >= 2048`, strict prefix, and suffix in `[1, 2]`. -/
theorem can_reuse_qwen4_live_tail_only_sound_1207
    (promptLen reuseLen maxB : Nat) (isExactFp32 hasDecodeTokens : Bool)
    (h : canReuseQwen4LiveTailOnly1207 promptLen reuseLen maxB isExactFp32 hasDecodeTokens = true) :
    isExactFp32 = true ∧ hasDecodeTokens = false ∧
      2048 < maxB ∧ maxB % 2048 = 0 ∧
      2048 ≤ reuseLen ∧ reuseLen % 2048 = 0 ∧
      reuseLen < promptLen ∧ reuseLen + 1 ≤ promptLen ∧ promptLen ≤ reuseLen + 2 := by
  unfold canReuseQwen4LiveTailOnly1207 q4LiveSplitBase1193
    q4LiveTailOnlyMaxSuffix1207 q4PfBaseChunk1179 at h
  cases isExactFp32 <;> cases hasDecodeTokens <;> simp_all <;> omega

/-- **Theorem 5 (`live_tail_only_1207_matches_gpu_matrix`, Issue #1207)**:
    Verifies concrete `t = 1, 2` authorizations across `K = 6144/8192`, `M = 4096/8192/18432`,
    and disjointness from `t = 3`, `M = 2048`, non-`2048`-aligned `K`, and decode-dirty slots. -/
theorem live_tail_only_1207_matches_gpu_matrix :
    canReuseQwen4LiveTailOnly1207 6145 6144 8192 true false = true ∧
    canReuseQwen4LiveTailOnly1207 6146 6144 8192 true false = true ∧
    canReuseQwen4LiveTailOnly1207 8193 8192 8192 true false = true ∧
    canReuseQwen4LiveTailOnly1207 8194 8192 8192 true false = true ∧
    canReuseQwen4LiveTailOnly1207 6145 6144 4096 true false = true ∧
    canReuseQwen4LiveTailOnly1207 8194 8192 18432 true false = true ∧
    canReuseQwen4LiveTailOnly1207 6147 6144 8192 true false = false ∧
    canReuseQwen4LiveTailOnly1207 6145 6144 2048 true false = false ∧
    canReuseQwen4LiveTailOnly1207 6145 6080 8192 true false = false ∧
    canReuseQwen4LiveTailOnly1207 6145 6144 8192 true true = false ∧
    canReuseQwen4LiveSplit1193 6145 6144 8192 true false = false := by
  decide

/-! ## Layer 2 LowRustIR Declarations (`#1193`) -/

def irCanReuseQwen4LiveSplit1193Expr : BoolExpr :=
  .and (.var "is_exact_fp32")
    (.and (.not (.var "has_decode_tokens"))
      (.and (.lt (.lit 2048) (.var "max_b"))
        (.and (.eq (.mod (.var "max_b") (.lit 2048)) (.lit 0))
          (.and (.le (.lit 2048) (.var "reuse_len"))
            (.and (.eq (.mod (.var "reuse_len") (.lit 2048)) (.lit 0))
              (.and (.lt (.var "reuse_len") (.var "prompt_len"))
                (.letU64 "suffix" (.satSub (.var "prompt_len") (.var "reuse_len"))
                  (.and (.le (.lit 3) (.var "suffix"))
                    (.lt (.var "suffix") (.lit 32))))))))))

def irCanReuseQwen4LiveSplit1193Fn : FnDecl :=
  { name := "can_reuse_qwen4_live_split_1193_ir"
    doc := "Authorizes pure-prefill live IdleCached reuse aligned with #1179 tail-32 splits (K % 2048 == 0, 3 <= t < 32, M > 2048) (#1193)."
    params :=
      [ ("prompt_len", .u64), ("reuse_len", .u64), ("max_b", .u64)
      , ("is_exact_fp32", .bool), ("has_decode_tokens", .bool) ]
    body := .retBool irCanReuseQwen4LiveSplit1193Expr }

def irIsQwen4LiveTailSplitMismatch1193Expr : BoolExpr :=
  .and (.lt (.lit 2048) (.var "max_b"))
    (.and (.eq (.mod (.var "max_b") (.lit 2048)) (.lit 0))
      (.letU64 "tr" (.mod (.var "prompt_len") (.lit 2048))
        (.and (.le (.lit 1) (.var "tr"))
          (.and (.lt (.var "tr") (.lit 32))
            (.not (.eq (.mod (.var "reuse_len") (.lit 2048)) (.lit 0)))))))

def irIsQwen4LiveTailSplitMismatch1193Fn : FnDecl :=
  { name := "is_qwen4_live_tail_split_mismatch_1193_ir"
    doc := "Rejects live reuse crossing #1179 tail-32 boundary (M > 2048, 1 <= T % 2048 < 32, K % 2048 != 0, e.g. K=6080, T=6160) (#1193)."
    params := [("prompt_len", .u64), ("reuse_len", .u64), ("max_b", .u64)]
    body := .retBool irIsQwen4LiveTailSplitMismatch1193Expr }

def irCanReuseQwen4LiveTailOnly1207Expr : BoolExpr :=
  .and (.var "is_exact_fp32")
    (.and (.not (.var "has_decode_tokens"))
      (.and (.lt (.lit 2048) (.var "max_b"))
        (.and (.eq (.mod (.var "max_b") (.lit 2048)) (.lit 0))
          (.and (.le (.lit 2048) (.var "reuse_len"))
            (.and (.eq (.mod (.var "reuse_len") (.lit 2048)) (.lit 0))
              (.and (.lt (.var "reuse_len") (.var "prompt_len"))
                (.letU64 "suffix" (.satSub (.var "prompt_len") (.var "reuse_len"))
                  (.and (.le (.lit 1) (.var "suffix"))
                    (.le (.var "suffix") (.lit 2))))))))))

def irCanReuseQwen4LiveTailOnly1207Fn : FnDecl :=
  { name := "can_reuse_qwen4_live_tail_only_1207_ir"
    doc := "Authorizes opt-in live IdleCached tail-only prefill reuse (K % 2048 == 0, 1 <= t <= 2, M > 2048) bypassing forward_token (#1207)."
    params :=
      [ ("prompt_len", .u64), ("reuse_len", .u64), ("max_b", .u64)
      , ("is_exact_fp32", .bool), ("has_decode_tokens", .bool) ]
    body := .retBool irCanReuseQwen4LiveTailOnly1207Expr }

def liveSplitPrefixReuse1193Fns : List FnDecl :=
  [ irCanReuseQwen4LiveSplit1193Fn
  , irIsQwen4LiveTailSplitMismatch1193Fn
  , irCanReuseQwen4LiveTailOnly1207Fn ]

/-- Universal LowRustIR equivalence for `#1193` live split reuse & mismatch guards. -/
theorem ir_live_split_prefix_reuse_1193_exact
    (promptLen reuseLen maxB : Nat) (isExactFp32 hasDecodeTokens : Bool) :
    let env : Env :=
      { u64Val := fun s =>
          match s with
          | "prompt_len" => promptLen | "reuse_len" => reuseLen
          | "max_b" => maxB | _ => 0
        boolVal := fun s =>
          match s with
          | "is_exact_fp32" => isExactFp32
          | "has_decode_tokens" => hasDecodeTokens | _ => false }
    evalBool env irCanReuseQwen4LiveSplit1193Expr =
      canReuseQwen4LiveSplit1193 promptLen reuseLen maxB isExactFp32 hasDecodeTokens ∧
    evalBool env irIsQwen4LiveTailSplitMismatch1193Expr =
      isQwen4LiveTailSplitMismatch1193 promptLen reuseLen maxB := by
  refine ⟨?_, ?_⟩
  · unfold irCanReuseQwen4LiveSplit1193Expr canReuseQwen4LiveSplit1193
      q4LiveSplitBase1193 q4LiveSplitMinSuffix1193 q4LiveSplitMaxSuffixExcl1193
      q4PfBaseChunk1179 q4PfTail32Guard1179
    simp only [evalBool, evalU64, Env.bindU64,
      show Nat.min u64MaxNat 2048 = 2048 by decide,
      show Nat.min u64MaxNat 0 = 0 by decide,
      show Nat.min u64MaxNat 3 = 3 by decide,
      show Nat.min u64MaxNat 32 = 32 by decide,
      Bool.and_assoc]
    simp
  · unfold irIsQwen4LiveTailSplitMismatch1193Expr isQwen4LiveTailSplitMismatch1193
      q4LiveSplitBase1193 q4LiveSplitMaxSuffixExcl1193
      q4PfBaseChunk1179 q4PfTail32Guard1179
    simp only [evalBool, evalU64, Env.bindU64,
      show Nat.min u64MaxNat 2048 = 2048 by decide,
      show Nat.min u64MaxNat 0 = 0 by decide,
      show Nat.min u64MaxNat 1 = 1 by decide,
      show Nat.min u64MaxNat 32 = 32 by decide,
      Bool.and_assoc]
    simp

/-- Universal LowRustIR equivalence for `#1207` opt-in tail-only prefill guard. -/
theorem ir_live_tail_only_1207_exact
    (promptLen reuseLen maxB : Nat) (isExactFp32 hasDecodeTokens : Bool) :
    let env : Env :=
      { u64Val := fun s =>
          match s with
          | "prompt_len" => promptLen | "reuse_len" => reuseLen
          | "max_b" => maxB | _ => 0
        boolVal := fun s =>
          match s with
          | "is_exact_fp32" => isExactFp32
          | "has_decode_tokens" => hasDecodeTokens | _ => false }
    evalBool env irCanReuseQwen4LiveTailOnly1207Expr =
      canReuseQwen4LiveTailOnly1207 promptLen reuseLen maxB isExactFp32 hasDecodeTokens := by
  unfold irCanReuseQwen4LiveTailOnly1207Expr canReuseQwen4LiveTailOnly1207
    q4LiveSplitBase1193 q4LiveTailOnlyMaxSuffix1207 q4PfBaseChunk1179
  simp only [evalBool, evalU64, Env.bindU64,
    show Nat.min u64MaxNat 2048 = 2048 by decide,
    show Nat.min u64MaxNat 0 = 0 by decide,
    show Nat.min u64MaxNat 1 = 1 by decide,
    show Nat.min u64MaxNat 2 = 2 by decide,
    Bool.and_assoc]
  simp

end LeanSonic.Proofs.LiveSplitPrefixReuse1193
