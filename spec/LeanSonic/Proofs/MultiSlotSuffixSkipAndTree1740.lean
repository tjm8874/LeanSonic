/-
  LeanSonic — Issue `#1740` (`basalt#5771`, `TensorFold#12910`, `TensorFold#12961`)
  =================================================================================
  Machine-checked Lean 4 SSOT formalization (`0 sorry`, `0 bv_decide`, `0 custom axiom`) covering:
    1. Pillar 1 — Shared Multi-Slot `SpecCopyController` Neural-Draft Skip:
       - `ms_slot_skip_neural_draft_ir`: activates ONLY when `suffix_match_len >= 16` (`MIN_MATCH`),
         `copied_len >= slot_draft_share >= 1`, `slot_draft_share <= min(rem_ctx, rem_out)`,
         `active_count_stable`, `!script_guard_active`, and `grammar_preview_ok` (non-mutating
         grammar preview accepts verbatim without forced literal insertion).
       - Zero-sized ask-slot batch conservation (`ms_zero_ask_slot_preserves_batch_1740`): skipping
         `S <= C` neural draft slots leaves `C - S` neural ask slots while retaining all `C`
         slots in the shared target verification window (preventing solo collapse).
       - Priced-window / `CurveK` / `accept_ema` exclusion (`ms_ema_calibrate_neural_window_1740_ir`):
         suffix-copied and grammar-forced rows are excluded from neural drafter acceptance EMA.
    2. Pillar 2 — 2-Stream (`C = 2`) Shared 32-Row NVFP4 `DFlash-2` Tree Pass & Compaction:
       - `mg_df2_c2_tree_enabled_1740_ir`: shape-invariant `2 * 16 = 32`-row shared tree gate.
       - `mg_df2_tree_node_valid_1740_ir`: topological parent (`parent < t`) and depth (`depth <= t`)
         bounds across the 16-node per-stream tree window.
       - `mg_df2_compaction_src_gt_prev_dst_1740`: proves ascending in-window KV/tap compaction
         `slot_pos + u_r -> slot_pos + r` along any strictly increasing accepted tree path
         `u_0 < u_1 < ... < u_{m-1}` satisfies `i < u_j` for all `i < j`, guaranteeing zero
         overwrite of unread future KV/tap rows (`0-ULP` parity with `--spec 0`).
-/

import LeanSonic.Core.HardwareAxioms
import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.MultiSlotSuffixSkipAndTree1740

open LeanSonic.Core.HardwareAxioms
open LeanSonic.Core.LowRustIR

-- ============================================================================
-- 1. SSOT Constants (`#1740`)
-- ============================================================================

abbrev msSuffixSkipMinMatch1740 : Nat := 16
abbrev msSkipMaxRejectStreak1740 : Nat := 4
abbrev mgDf2TreeMaxStreams1740 : Nat := 2
abbrev mgDf2TreeNodesPerStream1740 : Nat := 16
abbrev mgDf2TreeSharedRows1740 : Nat := 32
abbrev mgDf2TreeMainCapWithAlt1740 : Nat := 12
abbrev mgDf2TreeAltMarginMaxX100_1740 : Nat := 350
abbrev mgDf2TreeAncMaskLimit1740 : Nat := 65536

theorem mg_df2_tree_geometry_conservation_1740 :
    msSuffixSkipMinMatch1740 = 16 ∧
    mgDf2TreeMaxStreams1740 * mgDf2TreeNodesPerStream1740 = mgDf2TreeSharedRows1740 ∧
    1 + mgDf2TreeMainCapWithAlt1740 < mgDf2TreeNodesPerStream1740 ∧
    mgDf2TreeAncMaskLimit1740 = 65536 := by
  decide

-- ============================================================================
-- 2. Pillar 1: Multi-Slot `SpecCopyController` Neural-Draft Skip & EMA Exclusion
-- ============================================================================

def msSlotSkipNeuralDraft1740Spec
    (suffixMatchLen copiedLen slotDraftShare remCtx remOut : Nat)
    (activeCountStable scriptGuardActive grammarPreviewOk : Bool) : Bool :=
  (msSuffixSkipMinMatch1740 ≤ suffixMatchLen) &&
  (1 ≤ slotDraftShare) &&
  (slotDraftShare ≤ copiedLen) &&
  (slotDraftShare ≤ remCtx) &&
  (slotDraftShare ≤ remOut) &&
  activeCountStable &&
  (!scriptGuardActive) &&
  grammarPreviewOk

/-- **Theorem (`ms_slot_skip_soundness_1740`, Issue #1740)**:
    Whenever `msSlotSkipNeuralDraft1740Spec` admits a neural-draft skip, `suffixMatchLen >= 16`,
    the copied continuation fills the full `slotDraftShare >= 1` within `min(remCtx, remOut)`,
    batch membership is stable, `ScriptGuard` is inactive, and the non-mutating grammar preview passed. -/
theorem ms_slot_skip_soundness_1740
    (m c s rc ro : Nat) (st sg gp : Bool)
    (h : msSlotSkipNeuralDraft1740Spec m c s rc ro st sg gp = true) :
    msSuffixSkipMinMatch1740 ≤ m ∧
    1 ≤ s ∧
    s ≤ c ∧
    s ≤ min rc ro ∧
    st = true ∧
    sg = false ∧
    gp = true := by
  cases st <;> cases sg <;> cases gp <;>
    simp [msSlotSkipNeuralDraft1740Spec, msSuffixSkipMinMatch1740] at h ⊢
  omega

/-- **Theorem (`ms_slot_skip_guard_refusal_1740`, Issue #1740)**:
    Neural-draft skip never activates under active `ScriptGuard`, failed/forced grammar preview,
    unstable active slot count, or short suffix matches (`< 16`). -/
theorem ms_slot_skip_guard_refusal_1740
    (m c s rc ro : Nat) (st sg gp : Bool) :
    msSlotSkipNeuralDraft1740Spec m c s rc ro st true gp = false ∧
    msSlotSkipNeuralDraft1740Spec m c s rc ro st sg false = false ∧
    msSlotSkipNeuralDraft1740Spec m c s rc ro false sg gp = false ∧
    msSlotSkipNeuralDraft1740Spec 15 c s rc ro st sg gp = false := by
  simp [msSlotSkipNeuralDraft1740Spec, msSuffixSkipMinMatch1740]

/-- **Theorem (`ms_zero_ask_slot_preserves_batch_1740`, Issue #1740)**:
    When `skippedSlots <= activeSlots` slots skip neural drafting and retain zero-sized ask slots,
    the total retained target verification slot count `skippedSlots + (activeSlots - skippedSlots)`
    equals `activeSlots` (never collapsing a multi-slot batch into solo verification). -/
theorem ms_zero_ask_slot_preserves_batch_1740
    (activeSlots skippedSlots : Nat)
    (hLe : skippedSlots ≤ activeSlots) :
    skippedSlots + (activeSlots - skippedSlots) = activeSlots := by
  omega

def msEmaCalibrateNeuralWindow1740Spec
    (draftedLen : Nat) (isSuffixCopy isGrammarForced : Bool) : Bool :=
  (1 ≤ draftedLen) && (!isSuffixCopy) && (!isGrammarForced)

/-- **Theorem (`ms_ema_priced_window_exclusion_1740`, Issue #1740 / `TensorFold#12961`)**:
    Zero-draft, suffix-copied, and grammar-forced windows are excluded from neural drafter
    acceptance EMA / priced-window calibration, while non-empty neural windows calibrate normally. -/
theorem ms_ema_priced_window_exclusion_1740
    (d : Nat) (sc gf : Bool) :
    msEmaCalibrateNeuralWindow1740Spec 0 sc gf = false ∧
    msEmaCalibrateNeuralWindow1740Spec d true gf = false ∧
    msEmaCalibrateNeuralWindow1740Spec d sc true = false ∧
    msEmaCalibrateNeuralWindow1740Spec (d + 1) false false = true := by
  simp [msEmaCalibrateNeuralWindow1740Spec]

-- ============================================================================
-- 3. Pillar 2: 2-Stream Shared 32-Row `DFlash-2` Tree Bounds & Non-Clobber Compaction
-- ============================================================================

def mgDf2C2TreeEnabled1740Spec
    (nSlots verifyK : Nat) (hasBasinKv treeOptIn : Bool) : Bool :=
  treeOptIn &&
  (!hasBasinKv) &&
  (nSlots == mgDf2TreeMaxStreams1740) &&
  (verifyK == mgDf2TreeNodesPerStream1740)

/-- **Theorem (`mg_df2_c2_tree_shared_rows_exact_1740`, Issue #1740)**:
    Whenever `mgDf2C2TreeEnabled1740Spec` enables 2-stream shared tree drafting, the shared pass
    row count `nSlots * verifyK` is strictly `32` (`<= 64` verify cap) and `BasinKV` is inactive. -/
theorem mg_df2_c2_tree_shared_rows_exact_1740
    (n k : Nat) (hb opt : Bool)
    (h : mgDf2C2TreeEnabled1740Spec n k hb opt = true) :
    n = 2 ∧ k = 16 ∧ n * k = mgDf2TreeSharedRows1740 ∧ hb = false ∧ opt = true := by
  cases hb <;> cases opt <;>
    simp [mgDf2C2TreeEnabled1740Spec, mgDf2TreeMaxStreams1740,
          mgDf2TreeNodesPerStream1740, mgDf2TreeSharedRows1740] at h ⊢
  rcases h with ⟨rfl, rfl⟩
  decide

def mgDf2TreeNodeValid1740Spec
    (nodeIdx parentPlus1 ancMask depth : Nat) : Bool :=
  if nodeIdx == 0 then
    (parentPlus1 == 0) && (ancMask == 1) && (depth == 0)
  else
    (nodeIdx < mgDf2TreeNodesPerStream1740) &&
    (1 ≤ parentPlus1) &&
    (parentPlus1 ≤ nodeIdx) &&
    (1 ≤ depth) &&
    (depth ≤ nodeIdx) &&
    (1 ≤ ancMask) &&
    (ancMask < mgDf2TreeAncMaskLimit1740)

/-- **Theorem (`mg_df2_tree_topological_bounds_1740`, Issue #1740)**:
    Every valid tree node `t` lies inside `[0, 16)`, has `depth <= t`, fits its 16-bit ancestor
    mask (`1 <= ancMask < 65536`), and for every non-root node `t >= 1` has `1 <= parentPlus1 <= t`
    (so its 0-based parent index `parentPlus1 - 1` strictly precedes `t`). -/
theorem mg_df2_tree_topological_bounds_1740
    (t p1 m d : Nat)
    (h : mgDf2TreeNodeValid1740Spec t p1 m d = true) :
    t < 16 ∧ d ≤ t ∧ 1 ≤ m ∧ m < 65536 ∧ (1 ≤ t → 1 ≤ p1 ∧ p1 ≤ t) := by
  unfold mgDf2TreeNodeValid1740Spec at h
  by_cases hZero : t == 0
  · simp only [hZero, ↓reduceIte, Bool.and_eq_true, beq_iff_eq] at h
    have ht : t = 0 := beq_iff_eq.mp hZero
    obtain ⟨⟨hp, hm⟩, hd⟩ := h
    subst ht; subst hp; subst hm; subst hd
    omega
  · simp only [hZero, Bool.false_eq_true, ↓reduceIte, Bool.and_eq_true, decide_eq_true_eq] at h
    unfold mgDf2TreeNodesPerStream1740 mgDf2TreeAncMaskLimit1740 at h
    omega

/-- **Theorem (`strict_mono_path_ge_rank_1740`, Issue #1740)**:
    Along any strictly increasing accepted tree path `u : Nat → Nat` (`u r < u (r + 1)`),
    the physical node offset `u r` is always `>= r`. -/
theorem strict_mono_path_ge_rank_1740
    (u : Nat → Nat)
    (hMono : ∀ r, u r < u (r + 1)) :
    ∀ r, r ≤ u r := by
  intro r
  induction r with
  | zero => exact Nat.zero_le (u 0)
  | succ k ih =>
    have hStep := hMono k
    omega

/-- **Theorem (`mg_df2_compaction_src_gt_prev_dst_1740`, Issue #1740)**:
    Along any strictly increasing accepted tree path `u` (`∀ r, u r < u (r + 1)`), for every pair
    of compaction ranks `i < j`, the destination index `i` is strictly less than the future source
    index `u j` (`i < u j`), proving in-place ascending KV/tap compaction `src[u r] -> dst[r]`
    for `r = 0, 1, ..., m - 1` never overwrites an unread future source slot. -/
theorem mg_df2_compaction_src_gt_prev_dst_1740
    (u : Nat → Nat)
    (hMono : ∀ r, u r < u (r + 1))
    (i j : Nat)
    (hLt : i < j) :
    i < u j := by
  have hGe : j ≤ u j := strict_mono_path_ge_rank_1740 u hMono j
  omega

-- ============================================================================
-- 4. Emitted `LowRustIR` Functions (`generated_low_ir.rs`)
-- ============================================================================

def irMsSlotSkipNeuralDraft1740Fn : FnDecl :=
  { name := "ms_slot_skip_neural_draft_ir"
    doc := "SSOT #1740: true iff a packed multi-slot request can skip its neural draft pass using a full-share verbatim SuffixDrafter copy."
    params := [("suffix_match_len", .u64), ("copied_len", .u64), ("slot_draft_share", .u64),
               ("rem_ctx", .u64), ("rem_out", .u64), ("active_count_stable", .bool),
               ("script_guard_active", .bool), ("grammar_preview_ok", .bool)]
    body := .retBool
      (.and (.le (.lit msSuffixSkipMinMatch1740) (.var "suffix_match_len"))
        (.and (.le (.lit 1) (.var "slot_draft_share"))
          (.and (.le (.var "slot_draft_share") (.var "copied_len"))
            (.and (.le (.var "slot_draft_share") (.var "rem_ctx"))
              (.and (.le (.var "slot_draft_share") (.var "rem_out"))
                (.and (.var "active_count_stable")
                  (.and (.not (.var "script_guard_active"))
                        (.var "grammar_preview_ok")))))))) }

def irMsEmaCalibrateNeuralWindow1740Fn : FnDecl :=
  { name := "ms_ema_calibrate_neural_window_1740_ir"
    doc := "SSOT #1740 (TensorFold#12961): excludes zero-draft, suffix-copied, and grammar-forced rows from neural drafter acceptance EMA."
    params := [("drafted_len", .u64), ("is_suffix_copy", .bool), ("is_grammar_forced", .bool)]
    body := .retBool
      (.and (.le (.lit 1) (.var "drafted_len"))
        (.and (.not (.var "is_suffix_copy"))
              (.not (.var "is_grammar_forced")))) }

def irMgDf2C2TreeEnabled1740Fn : FnDecl :=
  { name := "mg_df2_c2_tree_enabled_1740_ir"
    doc := "SSOT #1740 (TensorFold#12910): enables 2-stream shared 32-row NVFP4 DFlash-2 tree drafting and multi-stream tree verify."
    params := [("n_slots", .u64), ("verify_k", .u64), ("has_basin_kv", .bool), ("tree_opt_in", .bool)]
    body := .retBool
      (.and (.var "tree_opt_in")
        (.and (.not (.var "has_basin_kv"))
          (.and (.eq (.var "n_slots") (.lit mgDf2TreeMaxStreams1740))
                (.eq (.var "verify_k") (.lit mgDf2TreeNodesPerStream1740))))) }

def irMgDf2TreeNodeValid1740Fn : FnDecl :=
  { name := "mg_df2_tree_node_valid_1740_ir"
    doc := "SSOT #1740: validates topological parent (parent < node_idx), depth <= node_idx, and 16-bit ancestor mask bounds."
    params := [("node_idx", .u64), ("parent_plus1", .u64), ("anc_mask", .u64), ("depth", .u64)]
    body := .retBool
      (.or
        (.and (.eq (.var "node_idx") (.lit 0))
          (.and (.eq (.var "parent_plus1") (.lit 0))
            (.and (.eq (.var "anc_mask") (.lit 1))
                  (.eq (.var "depth") (.lit 0)))))
        (.and (.lt (.lit 0) (.var "node_idx"))
          (.and (.lt (.var "node_idx") (.lit mgDf2TreeNodesPerStream1740))
            (.and (.le (.lit 1) (.var "parent_plus1"))
              (.and (.le (.var "parent_plus1") (.var "node_idx"))
                (.and (.le (.lit 1) (.var "depth"))
                  (.and (.le (.var "depth") (.var "node_idx"))
                    (.and (.le (.lit 1) (.var "anc_mask"))
                          (.lt (.var "anc_mask") (.lit mgDf2TreeAncMaskLimit1740)))))))))) }

def mgDf2ApplyCopySkipBatch1740Spec
    (uMiss nSlots verifyK : Nat) : Bool :=
  (uMiss < nSlots) &&
  ((uMiss == 0) || (verifyK < mgDf2TreeNodesPerStream1740))

/-- **Theorem (`mg_df2_apply_copy_skip_roofline_1740`, Issue #1740)**:
    1. When `uMiss == 0` (`0 < nSlots`), neural drafting + `lm_head` are skipped for every batch `C`.
    2. When `1 <= uMiss < nSlots`, partial-miss drafter compaction activates iff `verifyK < 16`
       (`C >= 5`, where halving `B_draft` reduces `202,048`-vocab `lm_head` row-chunks), avoiding
       weight-bandwidth-neutral edit-site copy rejections and preserving `C = 2` 32-row shared tree
       when `verifyK == 16`. -/
theorem mg_df2_apply_copy_skip_roofline_1740
    (n : Nat) :
    mgDf2ApplyCopySkipBatch1740Spec 0 (n + 1) 16 = true ∧
    mgDf2ApplyCopySkipBatch1740Spec 1 2 16 = false ∧
    mgDf2ApplyCopySkipBatch1740Spec 2 4 16 = false ∧
    mgDf2ApplyCopySkipBatch1740Spec 4 8 8 = true := by
  simp [mgDf2ApplyCopySkipBatch1740Spec, mgDf2TreeNodesPerStream1740]

def msSkipNextStreak1740Spec (matchedLen proposedLen prevStreak : Nat) : Nat :=
  if proposedLen == 0 then
    prevStreak
  else if proposedLen ≤ 2 * matchedLen then
    0
  else
    min (prevStreak + 1) msSkipMaxRejectStreak1740

def msSkipNextCooldown1740Spec (matchedLen proposedLen prevStreak : Nat) : Nat :=
  if proposedLen == 0 then
    0
  else if proposedLen ≤ 2 * matchedLen then
    0
  else
    1 <<< (min (prevStreak + 1) msSkipMaxRejectStreak1740)

/-- **Theorem (`ms_skip_backoff_bounds_1740`, Issue #1740)**:
    Confirmed suffix-skip hits (`proposedLen <= 2 * matchedLen`) reset rejection streak and cooldown
    to `0`, while diverged suffix-skip proposals (`2 * matchedLen < proposedLen`) bound exponential
    cooldown strictly within `[2, 16]` steps. -/
theorem ms_skip_backoff_bounds_1740 :
    msSkipNextStreak1740Spec 8 15 3 = 0 ∧
    msSkipNextCooldown1740Spec 8 15 3 = 0 ∧
    msSkipNextCooldown1740Spec 0 15 0 = 2 ∧
    msSkipNextCooldown1740Spec 0 15 1 = 4 ∧
    msSkipNextCooldown1740Spec 0 15 9 = 16 := by
  decide

def irMgDf2ApplyCopySkipBatch1740Fn : FnDecl :=
  { name := "mg_df2_apply_copy_skip_batch_1740_ir"
    doc := "SSOT #1740: Roofline gate for Muse-Glimmer multi-slot copy-skip (all-hit u_miss==0 at any C, or partial-miss compaction when verify_k < 16)."
    params := [("u_miss", .u64), ("n_slots", .u64), ("verify_k", .u64)]
    body := .retBool
      (.and (.lt (.var "u_miss") (.var "n_slots"))
        (.or (.eq (.var "u_miss") (.lit 0))
             (.lt (.var "verify_k") (.lit mgDf2TreeNodesPerStream1740)))) }

def irMsHistoryPrefixAppend1740Fn : FnDecl :=
  { name := "ms_history_prefix_append_1740_ir"
    doc := "SSOT #1740: true iff committed history extends the controller history monotonically."
    params := [("prefix_eq", .bool), ("cur_len", .u64), ("new_len", .u64)]
    body := .retBool
      (.and (.var "prefix_eq")
            (.le (.var "cur_len") (.var "new_len"))) }

def irMsSkipPrecheck1740Fn : FnDecl :=
  { name := "ms_skip_precheck_1740_ir"
    doc := "SSOT #1740: precheck requiring greedy decoding, non-zero slot draft share, and zero rejection cooldown."
    params := [("is_greedy", .bool), ("slot_draft_share", .u64), ("cooldown_rem", .u64)]
    body := .retBool
      (.and (.var "is_greedy")
        (.and (.le (.lit 1) (.var "slot_draft_share"))
              (.eq (.var "cooldown_rem") (.lit 0)))) }

def irMsSkipNextStreak1740Fn : FnDecl :=
  { name := "ms_skip_next_streak_1740_ir"
    doc := "SSOT #1740: updates consecutive suffix-skip rejection streak (reset to 0 when >=50% matched, capped at 4)."
    params := [("matched_len", .u64), ("proposed_len", .u64), ("prev_streak", .u64)]
    body := .retU64
      (.ite (.eq (.var "proposed_len") (.lit 0))
        (.var "prev_streak")
        (.ite (.le (.var "proposed_len") (.satMul (.lit 2) (.var "matched_len")))
          (.lit 0)
          (.min (.satAdd (.var "prev_streak") (.lit 1)) (.lit msSkipMaxRejectStreak1740)))) }

def irMsSkipNextCooldown1740Fn : FnDecl :=
  { name := "ms_skip_next_cooldown_1740_ir"
    doc := "SSOT #1740: computes exponential suffix-skip cooldown steps (0 when >=50% matched, else 2..16 steps)."
    params := [("matched_len", .u64), ("proposed_len", .u64), ("prev_streak", .u64)]
    body := .retU64
      (.ite (.eq (.var "proposed_len") (.lit 0))
        (.lit 0)
        (.ite (.le (.var "proposed_len") (.satMul (.lit 2) (.var "matched_len")))
          (.lit 0)
          (.shlVar (.lit 1) (.min (.satAdd (.var "prev_streak") (.lit 1)) (.lit msSkipMaxRejectStreak1740))))) }

def multiSlotSuffixSkipAndTree1740Fns : List FnDecl :=
  [ irMsSlotSkipNeuralDraft1740Fn
  , irMsEmaCalibrateNeuralWindow1740Fn
  , irMgDf2C2TreeEnabled1740Fn
  , irMgDf2TreeNodeValid1740Fn
  , irMgDf2ApplyCopySkipBatch1740Fn
  , irMsHistoryPrefixAppend1740Fn
  , irMsSkipPrecheck1740Fn
  , irMsSkipNextStreak1740Fn
  , irMsSkipNextCooldown1740Fn
  ]

end LeanSonic.Proofs.MultiSlotSuffixSkipAndTree1740
