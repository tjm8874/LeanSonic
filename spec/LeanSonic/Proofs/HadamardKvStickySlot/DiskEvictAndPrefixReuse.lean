import LeanSonic.Proofs.HadamardKvStickySlot.KvAndPromptPark

namespace LeanSonic.Proofs

open LeanSonic

-- ============================================================================
-- Issue #846: StreamingDiskEvictor Serving Wiring & --prompt-park-mode Routing
-- ============================================================================

/-- Strict separation of `PromptParkPool` total-budget impossibility vs current free capacity (`#846`). -/
inductive PromptParkFit where
  | fitsNow
  | fitsAfterEviction
  | exceedsTotalBudget
deriving DecidableEq, Repr

/-- CLI / config `--prompt-park-mode` policy (`#846`). -/
inductive PromptParkMode where
  | auto
  | stream
  | image
deriving DecidableEq, Repr

/-- Resolved eviction routing target (`#846`). -/
inductive PromptParkRoute where
  | ramImage
  | streamDisk
  | drop
deriving DecidableEq, Repr

/-- Classifies whether `entryBytes` fits in `PromptParkPool` now, after LRU eviction,
    or exceeds `budgetBytes` altogether (`#846`). -/
def classifyPromptParkFit (entryBytes usedBytes budgetBytes : Nat) : PromptParkFit :=
  if budgetBytes = 0 || budgetBytes < entryBytes then
    .exceedsTotalBudget
  else if entryBytes ≤ budgetBytes - usedBytes then
    .fitsNow
  else
    .fitsAfterEviction

/-- Deterministic routing between Host-RAM image parking, `StreamingDiskEvictor`, and drop (`#846`). -/
def decidePromptParkRoute (mode : PromptParkMode) (fit : PromptParkFit) (hasDisk : Bool) :
    PromptParkRoute :=
  match mode with
  | .image =>
    match fit with
    | .exceedsTotalBudget => .drop
    | _ => .ramImage
  | .stream =>
    if hasDisk then .streamDisk
    else match fit with
      | .exceedsTotalBudget => .drop
      | _ => .ramImage
  | .auto =>
    match fit with
    | .exceedsTotalBudget => if hasDisk then .streamDisk else .drop
    | _ => .ramImage

/-- Bounded streaming staging buffer cap (`4 KiB ≤ cap ≤ 32 MiB`, matching `MAX_EVICT_STAGING_BYTES`). -/
def streamingStagingCap (reqBytes : Nat) : Nat :=
  min (max reqBytes 4096) (32 * 1024 * 1024)

/-- **Streaming Disk Park Routing, Staging Cap & Disk Budget Theorem (`#846`)**:
    1. **Typed Fit Separation**: `classifyPromptParkFit` returns `.exceedsTotalBudget` iff
       `budget = 0 ∨ budget < entry`, separating total-budget impossibility from transient eviction.
    2. **Mode Routing Conservation**:
       - `.image` mode NEVER routes to `.streamDisk`.
       - `.auto` mode rescues `.exceedsTotalBudget` snapshots via `.streamDisk` whenever `hasDisk = true`.
       - `.stream` mode always routes to `.streamDisk` whenever `hasDisk = true`.
       - Routing to `.ramImage` implies `fit ≠ .exceedsTotalBudget`; routing to `.streamDisk` implies `hasDisk = true`.
    3. **Bounded Staging Cap**: `4 KiB ≤ streamingStagingCap reqBytes ≤ 32 MiB` for all `reqBytes`.
    4. **Disk Budget Consistency (`#830`)**: Enqueuing `entryBytes` under
       `totalDisk + queuedWrite + openRead + entryBytes ≤ diskBudget` preserves the `#830` budget invariant. -/
theorem streaming_disk_park_routing_and_staging_cap_846
    (entryBytes usedBytes budgetBytes reqBytes totalDisk queuedWrite openRead diskBudget : Nat)
    (mode : PromptParkMode) (fit : PromptParkFit) (hasDisk : Bool)
    (hDisk : totalDisk + queuedWrite + openRead + entryBytes ≤ diskBudget) :
    (classifyPromptParkFit entryBytes usedBytes budgetBytes = .exceedsTotalBudget ↔
      budgetBytes = 0 ∨ budgetBytes < entryBytes) ∧
    (decidePromptParkRoute .image fit hasDisk ≠ .streamDisk) ∧
    (decidePromptParkRoute .auto .exceedsTotalBudget true = .streamDisk) ∧
    (decidePromptParkRoute .stream fit true = .streamDisk) ∧
    (decidePromptParkRoute mode fit hasDisk = .ramImage → fit ≠ .exceedsTotalBudget) ∧
    (decidePromptParkRoute mode fit hasDisk = .streamDisk → hasDisk = true) ∧
    (4096 ≤ streamingStagingCap reqBytes ∧ streamingStagingCap reqBytes ≤ 32 * 1024 * 1024) ∧
    (totalDisk + (queuedWrite + entryBytes) + openRead ≤ diskBudget) := by
  refine ⟨?_, ?_, rfl, rfl, ?_, ?_, ?_, ?_⟩
  · unfold classifyPromptParkFit
    by_cases h0 : budgetBytes = 0 ∨ budgetBytes < entryBytes
    · have hb : (budgetBytes = 0 || budgetBytes < entryBytes) = true := by
        cases h0 with
        | inl h => simp [h]
        | inr h => simp [h]
      simp [hb, h0]
    · have hb : (budgetBytes = 0 || budgetBytes < entryBytes) = false := by
        simp [Bool.or_eq_false_iff]; omega
      simp only [hb, Bool.false_eq_true, ↓reduceIte]
      split <;> simp [h0]
  · cases fit <;> cases hasDisk <;> decide
  · intro hRam
    cases mode <;> cases fit <;> cases hasDisk <;> simp_all [decidePromptParkRoute]
  · intro hStream
    cases mode <;> cases fit <;> cases hasDisk <;> simp_all [decidePromptParkRoute]
  · unfold streamingStagingCap
    omega
  · omega

-- ============================================================================
-- Issue #878: Parallel Independent SHA-256 Chunk Partition Cover & Order Proof
-- ============================================================================

/-- Start index of worker `i` when partitioning `numChunks` contiguous chunks across `workers` (`#878`). -/
def sha256ChunkRangeStart (numChunks workers i : Nat) : Nat :=
  i * (numChunks / workers) + min i (numChunks % workers)

/-- End index (exclusive) of worker `i` in the contiguous `numChunks` partition (`#878`). -/
def sha256ChunkRangeEnd (numChunks workers i : Nat) : Nat :=
  sha256ChunkRangeStart numChunks workers (i + 1)

/-- Total worker count clamped to `[1, min(numChunks, 4)]` (`1` caller + at most `3` extra workers; `#878`). -/
def sha256EffectiveWorkers (numChunks reqWorkers : Nat) : Nat :=
  min (min (max reqWorkers 1) 4) numChunks

/-- **Parallel SHA-256 Chunk Partition Exact Cover, Disjointness & Byte-Slot Invariant (`#878`)**:
    For any `numChunks ≥ 1` and `workers` with `1 ≤ workers ≤ numChunks`:
    1. Worker `0` starts at chunk `0`, and worker `workers - 1` ends at `numChunks`.
    2. Adjacent workers meet with zero gap and zero overlap: `end(i) = start(i + 1)`.
    3. Every worker `i < workers` owns a strictly non-empty subrange (`start(i) < end(i) ≤ numChunks`),
       and disjoint byte output slices `[64 * start(i), 64 * end(i))` reconstruct the exact ordered
       `64 * numChunks`-byte ASCII hex footer input regardless of worker completion order.
    4. Process-wide extra workers (`effectiveWorkers - 1`) never exceed `3` (`MAX_EXTRA_SHA256_VERIFY_WORKERS`). -/
theorem sha256_parallel_chunk_partition_exact_cover_878
    (numChunks workers reqWorkers i : Nat)
    (hWPos : 1 ≤ workers)
    (hWLe : workers ≤ numChunks)
    (hi : i < workers) :
    sha256ChunkRangeStart numChunks workers 0 = 0 ∧
    sha256ChunkRangeStart numChunks workers workers = numChunks ∧
    sha256ChunkRangeEnd numChunks workers i = sha256ChunkRangeStart numChunks workers (i + 1) ∧
    sha256ChunkRangeStart numChunks workers i < sha256ChunkRangeEnd numChunks workers i ∧
    sha256ChunkRangeEnd numChunks workers i ≤ numChunks ∧
    64 * sha256ChunkRangeEnd numChunks workers i ≤ 64 * numChunks ∧
    sha256EffectiveWorkers numChunks reqWorkers ≤ 4 := by
  have hBasePos : 1 ≤ numChunks / workers := Nat.div_pos hWLe hWPos
  have hRemLt : numChunks % workers < workers := Nat.mod_lt numChunks hWPos
  have hDivMod : workers * (numChunks / workers) + numChunks % workers = numChunks :=
    Nat.div_add_mod numChunks workers
  refine ⟨?_, ?_, rfl, ?_, ?_, ?_, ?_⟩
  · simp [sha256ChunkRangeStart]
  · unfold sha256ChunkRangeStart
    have hMin : min workers (numChunks % workers) = numChunks % workers := by omega
    rw [hMin]
    exact hDivMod
  · unfold sha256ChunkRangeEnd sha256ChunkRangeStart
    have hMul : (i + 1) * (numChunks / workers) = i * (numChunks / workers) + numChunks / workers := by
      rw [Nat.add_mul, Nat.one_mul]
    omega
  · unfold sha256ChunkRangeEnd sha256ChunkRangeStart
    have hMulLe : (i + 1) * (numChunks / workers) ≤ workers * (numChunks / workers) :=
      Nat.mul_le_mul_right _ (Nat.succ_le_of_lt hi)
    have hMinLe : min (i + 1) (numChunks % workers) ≤ numChunks % workers := Nat.min_le_right _ _
    omega
  · unfold sha256ChunkRangeEnd sha256ChunkRangeStart
    have hMulLe : (i + 1) * (numChunks / workers) ≤ workers * (numChunks / workers) :=
      Nat.mul_le_mul_right _ (Nat.succ_le_of_lt hi)
    have hMinLe : min (i + 1) (numChunks % workers) ≤ numChunks % workers := Nat.min_le_right _ _
    omega
  · unfold sha256EffectiveWorkers
    omega

-- ============================================================================
-- Issue #910: Pipelined 32 MiB Read + 3-Worker SHA-256 Exact Coverage & Order
-- ============================================================================

/-- Byte start offset of pipelined chunk `cidx` (`#910`). -/
def pipeChunkStart910 (stride cidx : Nat) : Nat :=
  cidx * stride

/-- Exclusive byte end offset of pipelined chunk `cidx` clamped to `totalBytes` (`#910`). -/
def pipeChunkEnd910 (totalBytes stride cidx : Nat) : Nat :=
  min ((cidx + 1) * stride) totalBytes

/-- **Theorem (`pipelined_disk_restore_unique_coverage_and_order_910`, Issue #910)**:
    For any `stride > 0`, `totalBytes > 0`, and `totalChunks = (totalBytes + stride - 1) / stride`:
    1. Every byte position `b < totalBytes` belongs to a UNIQUE chunk `cidx = b / stride < totalChunks`
       with `pipeChunkStart910 stride cidx ≤ b < pipeChunkEnd910 totalBytes stride cidx`.
    2. Distinct chunk indices `i ≠ j` map to strictly disjoint 64-byte footer slots
       `[64 * i, 64 * (i + 1))` and `[64 * j, 64 * (j + 1))` within `[0, 64 * totalChunks)`,
       guaranteeing out-of-order worker completion reproduces the exact sequential footer order. -/
theorem pipelined_disk_restore_unique_coverage_and_order_910
    (totalBytes stride b i j : Nat)
    (hStride : 0 < stride)
    (hb : b < totalBytes)
    (hi : i < (totalBytes + stride - 1) / stride)
    (hj : j < (totalBytes + stride - 1) / stride)
    (hNe : i ≠ j) :
    let totalChunks := (totalBytes + stride - 1) / stride
    let c := b / stride
    c < totalChunks ∧
    pipeChunkStart910 stride c ≤ b ∧
    b < pipeChunkEnd910 totalBytes stride c ∧
    64 * (i + 1) ≤ 64 * totalChunks ∧
    64 * (j + 1) ≤ 64 * totalChunks ∧
    (64 * (i + 1) ≤ 64 * j ∨ 64 * (j + 1) ≤ 64 * i) := by
  dsimp only
  unfold pipeChunkStart910 pipeChunkEnd910
  have hDivMod : (b / stride) * stride + b % stride = b := by
    rw [Nat.mul_comm]
    exact Nat.div_add_mod b stride
  have hModLt : b % stride < stride := Nat.mod_lt b hStride
  have hC : b / stride < (totalBytes + stride - 1) / stride := by
    have hSub : (b / stride + 1) * stride ≤ totalBytes + stride - 1 := by
      rw [Nat.add_mul, Nat.one_mul]
      omega
    have hLe : b / stride + 1 ≤ (totalBytes + stride - 1) / stride :=
      (Nat.le_div_iff_mul_le hStride).2 hSub
    omega
  refine ⟨hC, ?_, ?_, ?_, ?_, ?_⟩
  · omega
  · have hSucc : (b / stride + 1) * stride = (b / stride) * stride + stride := by
      rw [Nat.add_mul, Nat.one_mul]
    omega
  · omega
  · omega
  · omega

-- ============================================================================
-- Issue #919: Concurrent Evict Write + SHA-256 Exclusive Staging & Footer Order
-- ============================================================================

/-- Lifecycle state of the single `32 MiB` eviction staging buffer across one chunk (`#919`). -/
structure EvictStagingChunkState where
  writerDone : Bool
  hasherDone : Bool
  strongRefCount : Nat
  deriving Repr, DecidableEq

/-- `read_chunk` may mutate/reuse the single `32 MiB` staging buffer ONLY when BOTH writer
    and SHA-256 worker have finished and released shared references (`strongRefCount = 1`). -/
def evictStagingMutSafe (s : EvictStagingChunkState) : Prop :=
  s.writerDone = true ∧ s.hasherDone = true ∧ s.strongRefCount = 1

/-- **Theorem (`evict_overlap_exclusive_staging_and_order_919`, Issue #919)**:
    1. While the SHA worker still holds a shared `Arc` clone (`strongRefCount = 2`, `hasherDone = false`),
       staging mutation is strictly rejected (`¬ evictStagingMutSafe`).
    2. After the worker drops its `Arc` (`strongRefCount = 1`, `hasherDone = true`) and `write_all`
       completes (`writerDone = true`), `evictStagingMutSafe` holds with zero buffer copies.
    3. Appending each chunk `c < totalChunks` 64-byte ASCII hex digest in loop order `0..totalChunks`
       writes the exact disjoint footer slot `[64 * c, 64 * (c + 1))` within `[0, 64 * totalChunks)`. -/
theorem evict_overlap_exclusive_staging_and_order_919
    (totalChunks c : Nat) (hc : c < totalChunks) :
    ¬ evictStagingMutSafe { writerDone := true, hasherDone := false, strongRefCount := 2 } ∧
    evictStagingMutSafe { writerDone := true, hasherDone := true, strongRefCount := 1 } ∧
    64 * (c + 1) ≤ 64 * totalChunks := by
  unfold evictStagingMutSafe
  refine ⟨by decide, by decide, by omega⟩

-- ============================================================================
-- Issue #966: Tail-Rewritten Superseded Parked Snapshot Reclamation (SSOT + LowRustIR)
-- ============================================================================

/-- Pure decidable predicate certifying when an existing parked snapshot `e` (`eLen` tokens)
    is strictly superseded by an outgoing/newly-parked conversation `c` (`cLen` tokens) sharing
    longest common prefix `lcpLen`:
    1. Model/quant/loop identity matches (`sameIdentity = true`), `0 < lcpLen ≤ min eLen cLen`.
    2. Either `e` is a strict prefix of `c` (`eLen < cLen ∧ lcpLen = eLen`), OR
    3. Tail-rewritten continuation: the diverged suffix of `e` is at most `25%` (`eLen - lcpLen ≤ eLen / 4`),
       `e` has a usable shared checkpoint `0 < eDeepestSharedCkpt ≤ lcpLen`, and `c` already covers it. -/
def isSupersededTailSnapshot966
    (sameIdentity : Bool) (eLen cLen lcpLen eDeepestSharedCkpt : Nat)
    (cCoversSharedCkpt : Bool) : Bool :=
  if !sameIdentity || eLen == 0 || lcpLen == 0 || lcpLen > eLen || lcpLen > cLen then
    false
  else if eLen < cLen && lcpLen == eLen then
    true
  else
    let tailDiff := eLen - lcpLen
    decide (0 < tailDiff) &&
    decide (tailDiff ≤ eLen / 4) &&
    decide (0 < eDeepestSharedCkpt) &&
    decide (eDeepestSharedCkpt ≤ lcpLen) &&
    cCoversSharedCkpt

/-- **Theorem (`identical_equal_len_never_tail_superseded_1426`, Issue #1426 / `Strata#11200`)**:
    An identical equal-length snapshot (`eLen = cLen ∧ lcpLen = eLen`) MUST NEVER be classified
    as a tail-rewritten superseded snapshot; otherwise parking an unchanged NVMe-restored session
    back into RAM would unlink its persistent `.evict.bin` file and erase its `#1131` `reuse_count`. -/
theorem identical_equal_len_never_tail_superseded_1426
    (sameIdentity : Bool) (eLen cLen lcpLen eDeepestSharedCkpt : Nat)
    (cCoversSharedCkpt : Bool)
    (hEqLen : eLen = cLen) (hFullLcp : lcpLen = eLen) :
    isSupersededTailSnapshot966 sameIdentity eLen cLen lcpLen eDeepestSharedCkpt cCoversSharedCkpt =
      false := by
  unfold isSupersededTailSnapshot966
  rw [hFullLcp, ← hEqLen]
  simp

/-- **Theorem (`superseded_tail_non_clobber_shared_root_966`, Issue #966)**:
    When two sessions diverge by more than `25%` of `e` (`eLen / 4 < eLen - lcpLen`, e.g.,
    unrelated sessions sharing only a 2K system prompt on a 16K conversation),
    `isSupersededTailSnapshot966` MUST return `false`. -/
theorem superseded_tail_non_clobber_shared_root_966
    (sameIdentity : Bool) (eLen cLen lcpLen eDeepestSharedCkpt : Nat)
    (cCoversSharedCkpt : Bool)
    (hWideDiff : eLen / 4 + lcpLen < eLen) :
    isSupersededTailSnapshot966 sameIdentity eLen cLen lcpLen eDeepestSharedCkpt cCoversSharedCkpt =
      false := by
  unfold isSupersededTailSnapshot966
  by_cases h1 : (!sameIdentity || eLen == 0 || lcpLen == 0 || lcpLen > eLen || lcpLen > cLen) = true
  · simp [h1]
  · simp only [h1, Bool.false_eq_true, ↓reduceIte]
    have hNeEq : (lcpLen == eLen) = false := by
      have : lcpLen ≠ eLen := by omega
      exact beq_false_of_ne this
    simp [hNeEq]
    intro _ hLe _ _
    omega

/-- **Theorem (`superseded_tail_drop_preserves_budget_966`, Issue #966)**:
    Dropping any reclaimed superseded entry of size `dropBytes ≤ usedBytes` before parking
    preserves `usedBytes - dropBytes ≤ budgetBytes`, and strictly frees capacity whenever
    `0 < dropBytes`. -/
theorem superseded_tail_drop_preserves_budget_966
    (usedBytes budgetBytes dropBytes : Nat)
    (hFit : usedBytes ≤ budgetBytes)
    (hSub : dropBytes ≤ usedBytes)
    (hPos : 0 < dropBytes) :
    usedBytes - dropBytes ≤ budgetBytes ∧ usedBytes - dropBytes < usedBytes := by
  omega

/-- Layer 2 `LowRustIR` expression for `is_superseded_tail_snapshot_966_ir` (`generated_low_ir.rs`). -/
def irIsSupersededTailSnapshot966Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  let same := LeanSonic.Core.LowRustIR.BoolExpr.var "same_identity"
  let eLen := LeanSonic.Core.LowRustIR.U64Expr.var "e_len"
  let cLen := LeanSonic.Core.LowRustIR.U64Expr.var "c_len"
  let lcp := LeanSonic.Core.LowRustIR.U64Expr.var "lcp_len"
  let ckpt := LeanSonic.Core.LowRustIR.U64Expr.var "e_deepest_shared_ckpt"
  let cov := LeanSonic.Core.LowRustIR.BoolExpr.var "c_covers_shared_ckpt"
  let invalid :=
    LeanSonic.Core.LowRustIR.BoolExpr.or
      (LeanSonic.Core.LowRustIR.BoolExpr.or
        (LeanSonic.Core.LowRustIR.BoolExpr.or
          (LeanSonic.Core.LowRustIR.BoolExpr.or
            (LeanSonic.Core.LowRustIR.BoolExpr.not same)
            (.eq eLen (.lit 0)))
          (.eq lcp (.lit 0)))
        (.lt eLen lcp))
      (.lt cLen lcp)
  let strictExt :=
    LeanSonic.Core.LowRustIR.BoolExpr.and (.lt eLen cLen) (.eq lcp eLen)
  let tailOk :=
    LeanSonic.Core.LowRustIR.BoolExpr.letU64 "tail_diff" (.satSub eLen lcp) <|
      LeanSonic.Core.LowRustIR.BoolExpr.and
        (LeanSonic.Core.LowRustIR.BoolExpr.and
          (LeanSonic.Core.LowRustIR.BoolExpr.and
            (LeanSonic.Core.LowRustIR.BoolExpr.and
              (.lt (.lit 0) (.var "tail_diff"))
              (.le (.var "tail_diff") (.shr eLen 2)))
            (.lt (.lit 0) ckpt))
          (.le ckpt lcp))
        cov
  .ite invalid (.lit false) (.ite strictExt (.lit true) tailOk)

def irIsSupersededTailSnapshot966Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "is_superseded_tail_snapshot_966_ir"
    doc := "Lean #966 LowRustIR: pure predicate deciding whether a parked snapshot is superseded by a strict extension or <=25% checkpoint-covered tail rewrite."
    params :=
      [ ("same_identity", .bool)
      , ("e_len", .u64)
      , ("c_len", .u64)
      , ("lcp_len", .u64)
      , ("e_deepest_shared_ckpt", .u64)
      , ("c_covers_shared_ckpt", .bool) ]
    body := .retBool irIsSupersededTailSnapshot966Expr }

/-- **Universal Equivalence (`ir_is_superseded_tail_snapshot_966_exact`, Issue #966)**:
    The Lean-emitted Rust `pub const fn is_superseded_tail_snapshot_966_ir` evaluates identically
    to `isSupersededTailSnapshot966` for every `u64` / `bool` input. -/
theorem ir_is_superseded_tail_snapshot_966_exact
    (sameIdentity : Bool) (eLen cLen lcpLen eDeepestSharedCkpt : Nat)
    (cCoversSharedCkpt : Bool) :
    let env : LeanSonic.Core.LowRustIR.Env :=
      { u64Val := fun s =>
          if s == "e_len" then eLen
          else if s == "c_len" then cLen
          else if s == "lcp_len" then lcpLen
          else if s == "e_deepest_shared_ckpt" then eDeepestSharedCkpt
          else 0
        boolVal := fun s =>
          if s == "same_identity" then sameIdentity
          else if s == "c_covers_shared_ckpt" then cCoversSharedCkpt
          else false }
    LeanSonic.Core.LowRustIR.evalBool env irIsSupersededTailSnapshot966Expr =
      isSupersededTailSnapshot966 sameIdentity eLen cLen lcpLen eDeepestSharedCkpt
        cCoversSharedCkpt := by
  simp only [irIsSupersededTailSnapshot966Expr, isSupersededTailSnapshot966,
    LeanSonic.Core.LowRustIR.evalBool, LeanSonic.Core.LowRustIR.evalU64,
    LeanSonic.Core.LowRustIR.Env.bindU64, LeanSonic.Core.HardwareAxioms.u64MaxNat, gt_iff_lt]
  have hPow2 : (2 : Nat) ^ 2 = 4 := by decide
  have hMin0 : Nat.min (2 ^ 64 - 1) 0 = 0 := by decide
  simp only [hPow2, hMin0, beq_self_eq_true, ↓reduceIte, Bool.or_assoc, Bool.and_assoc]
  rfl

-- ============================================================================
-- Issue #1023: Pre-Tool-Call Turn Anchor Preservation in GdnPromptEndStore
-- ============================================================================

/-- Overwrite eligibility predicate for `GdnPromptEndStore::save_for_slot_with_anchor` (`#1023`).
    Allows overwriting an existing entry on the same slot iff:
    - exact `(prefix_hash, prompt_end_pos)` match (`exactMatch = true`), OR
    - same 512-token bucket AND either the existing entry is NOT a turn anchor (`!existingIsAnchor`)
      or the incoming entry is itself a new turn anchor (`incomingIsAnchor`). -/
def canOverwriteGdnCkpt1023
    (sameSlot sameBucket exactMatch existingIsAnchor incomingIsAnchor : Bool) : Bool :=
  sameSlot && (exactMatch || (sameBucket && (!existingIsAnchor || incomingIsAnchor)))

/-- Theorem 1 (`#1023`): A non-anchor tool-turn save in the same 512-token bucket NEVER
    overwrites an active `is_anchor` checkpoint at a distinct position. -/
theorem non_anchor_never_overwrites_anchor_same_bucket_1023 (sameSlot : Bool) :
    canOverwriteGdnCkpt1023 sameSlot true false true false = false := by
  cases sameSlot <;> decide

/-- Theorem 2 (`#1023`): Exact-position updates and non-anchor same-bucket overwrites remain
    permitted on the same slot (preserving bounded checkpoint count per session). -/
theorem exact_match_and_non_anchor_overwrite_allowed_1023
    (sameBucket existingIsAnchor incomingIsAnchor : Bool) :
    canOverwriteGdnCkpt1023 true sameBucket true existingIsAnchor incomingIsAnchor = true ∧
    canOverwriteGdnCkpt1023 true true false false incomingIsAnchor = true := by
  cases sameBucket <;> cases existingIsAnchor <;> cases incomingIsAnchor <;> decide

/-- Pairwise eviction victim comparator (`#1023`): returns `true` iff candidate
    `(candIsAnchor, candTick)` is a strictly preferred eviction victim over `(bestIsAnchor, bestTick)`:
    non-anchors are ALWAYS evicted before anchors, with oldest `last_used` tie-breaking inside
    each tier. -/
def gdnCkptVictimBetter1023
    (candIsAnchor bestIsAnchor : Bool) (candTick bestTick : Nat) : Bool :=
  (!candIsAnchor && bestIsAnchor) ||
  ((candIsAnchor == bestIsAnchor) && decide (candTick < bestTick))

/-- Entry metadata abstraction for anchor-aware LRU victim selection (`#1023`). -/
structure GdnCkptMeta1023 where
  isAnchor : Bool
  lastUsed : Nat
  deriving DecidableEq, Repr

/-- Fold helper selecting the winning `(idx, meta)` victim across a non-empty list. -/
def selectGdnCkptVictimAux1023 :
    Nat → Nat → GdnCkptMeta1023 → List GdnCkptMeta1023 → Nat × GdnCkptMeta1023
  | _, bestIdx, bestMeta, [] => (bestIdx, bestMeta)
  | curIdx, bestIdx, bestMeta, x :: xs =>
      if gdnCkptVictimBetter1023 x.isAnchor bestMeta.isAnchor x.lastUsed bestMeta.lastUsed then
        selectGdnCkptVictimAux1023 (curIdx + 1) curIdx x xs
      else
        selectGdnCkptVictimAux1023 (curIdx + 1) bestIdx bestMeta xs

/-- Anchor-aware LRU victim selector over `entries` (`#1023`). -/
def selectGdnCkptVictim1023 : List GdnCkptMeta1023 → Option (Nat × GdnCkptMeta1023)
  | [] => none
  | x :: xs => some (selectGdnCkptVictimAux1023 1 0 x xs)

private theorem selectGdnCkptVictimAux_preserves_non_anchor_1023
    (curIdx bestIdx : Nat) (bestMeta : GdnCkptMeta1023) (xs : List GdnCkptMeta1023)
    (hNon : bestMeta.isAnchor = false ∨ ∃ y ∈ xs, y.isAnchor = false) :
    (selectGdnCkptVictimAux1023 curIdx bestIdx bestMeta xs).2.isAnchor = false := by
  induction xs generalizing curIdx bestIdx bestMeta with
  | nil =>
      rcases hNon with hB | ⟨_, hMem, _⟩
      · exact hB
      · cases hMem
  | cons x rest ih =>
      unfold selectGdnCkptVictimAux1023
      by_cases hCmp :
          gdnCkptVictimBetter1023 x.isAnchor bestMeta.isAnchor x.lastUsed bestMeta.lastUsed = true
      · simp only [hCmp, ↓reduceIte]
        apply ih
        rcases hNon with hB | ⟨y, hMem, hY⟩
        · have hXFalse : x.isAnchor = false := by
            unfold gdnCkptVictimBetter1023 at hCmp
            cases hx : x.isAnchor <;> simp [hx, hB] at hCmp
            rfl
          exact Or.inl hXFalse
        · rcases List.mem_cons.mp hMem with rfl | hInRest
          · exact Or.inl hY
          · exact Or.inr ⟨y, hInRest, hY⟩
      · simp only [hCmp, Bool.false_eq_true, ↓reduceIte]
        apply ih
        rcases hNon with hB | ⟨y, hMem, hY⟩
        · exact Or.inl hB
        · rcases List.mem_cons.mp hMem with rfl | hInRest
          · have hBFalse : bestMeta.isAnchor = false := by
              unfold gdnCkptVictimBetter1023 at hCmp
              cases hb : bestMeta.isAnchor <;> simp [hb, hY] at hCmp
              rfl
            exact Or.inl hBFalse
          · exact Or.inr ⟨y, hInRest, hY⟩

/-- Theorem 3 (`#1023`): Whenever at least one non-anchor entry exists in `GdnPromptEndStore`,
    anchor-aware LRU eviction ALWAYS selects a non-anchor victim and preserves every
    `is_anchor = true` turn anchor checkpoint. -/
theorem anchor_preserved_on_eviction_when_non_anchor_exists_1023
    (entries : List GdnCkptMeta1023) (y : GdnCkptMeta1023)
    (hMem : y ∈ entries) (hNon : y.isAnchor = false) :
    ∃ idx victim,
      selectGdnCkptVictim1023 entries = some (idx, victim) ∧
      victim.isAnchor = false := by
  cases entries with
  | nil => cases hMem
  | cons x xs =>
      refine ⟨(selectGdnCkptVictimAux1023 1 0 x xs).1, (selectGdnCkptVictimAux1023 1 0 x xs).2, rfl, ?_⟩
      apply selectGdnCkptVictimAux_preserves_non_anchor_1023
      rcases List.mem_cons.mp hMem with rfl | hInRest
      · exact Or.inl hNon
      · exact Or.inr ⟨y, hInRest, hNon⟩

/-- Turn-anchor assignment rule (`#1023`): any non-strict-live-continuation request (cold prefill,
    checkpoint restore, active clone, respelled prefix, or park restore) starts a new exact
    continuation chain (`is_anchor = true`); strict live `IdleCached` continuations (tool-call
    chains) keep the existing anchor undisturbed (`is_anchor = false`). -/
def shouldMarkPromptEndAnchor1023 (isStrictLiveContinuation : Bool) : Bool :=
  !isStrictLiveContinuation

-- Layer 2 LowRustIR Declarations (`#1023`)
def irGdnCkptCanOverwrite1023Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .and (.var "same_slot")
    (.or (.var "exact_match")
      (.and (.var "same_bucket")
        (.or (.not (.var "existing_is_anchor")) (.var "incoming_is_anchor"))))

def irGdnCkptCanOverwrite1023Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "gdn_ckpt_can_overwrite_1023_ir"
    doc := "Exact #1023 GdnPromptEndStore overwrite-eligibility guard protecting same-bucket turn anchors."
    params :=
      [ ("same_slot", .bool), ("same_bucket", .bool), ("exact_match", .bool)
      , ("existing_is_anchor", .bool), ("incoming_is_anchor", .bool) ]
    body := .retBool irGdnCkptCanOverwrite1023Expr }

def irGdnCkptVictimBetter1023Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .or (.and (.not (.var "cand_is_anchor")) (.var "best_is_anchor"))
    (.and (.or (.and (.var "cand_is_anchor") (.var "best_is_anchor"))
               (.and (.not (.var "cand_is_anchor")) (.not (.var "best_is_anchor"))))
      (.lt (.var "cand_tick") (.var "best_tick")))

def irGdnCkptVictimBetter1023Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "gdn_ckpt_victim_better_1023_ir"
    doc := "Exact #1023 anchor-aware LRU victim comparator (evicts non-anchors before anchors, oldest first)."
    params :=
      [ ("cand_is_anchor", .bool), ("best_is_anchor", .bool)
      , ("cand_tick", .u64), ("best_tick", .u64) ]
    body := .retBool irGdnCkptVictimBetter1023Expr }

def irGdnCkptShouldMarkAnchor1023Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .not (.var "is_strict_live_continuation")

def irGdnCkptShouldMarkAnchor1023Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "gdn_ckpt_should_mark_anchor_1023_ir"
    doc := "Exact #1023 turn-anchor assignment predicate: true iff request is not a strict live IdleCached continuation."
    params := [("is_strict_live_continuation", .bool)]
    body := .retBool irGdnCkptShouldMarkAnchor1023Expr }

def gdnCkptAnchor1023Fns : List LeanSonic.Core.LowRustIR.FnDecl :=
  [ irGdnCkptCanOverwrite1023Fn
  , irGdnCkptVictimBetter1023Fn
  , irGdnCkptShouldMarkAnchor1023Fn ]

/-- Universal LowRustIR equivalence for `#1023` turn-anchor guards & comparator. -/
theorem ir_gdn_ckpt_anchor_1023_exact
    (sameSlot sameBucket exactMatch existingIsAnchor incomingIsAnchor
     candIsAnchor bestIsAnchor isStrictLive : Bool)
    (candTick bestTick : Nat) :
    let env : LeanSonic.Core.LowRustIR.Env :=
      { u64Val := fun s =>
          match s with
          | "cand_tick" => candTick | "best_tick" => bestTick | _ => 0
        boolVal := fun s =>
          match s with
          | "same_slot" => sameSlot | "same_bucket" => sameBucket
          | "exact_match" => exactMatch | "existing_is_anchor" => existingIsAnchor
          | "incoming_is_anchor" => incomingIsAnchor | "cand_is_anchor" => candIsAnchor
          | "best_is_anchor" => bestIsAnchor
          | "is_strict_live_continuation" => isStrictLive | _ => false }
    LeanSonic.Core.LowRustIR.evalBool env irGdnCkptCanOverwrite1023Expr =
      canOverwriteGdnCkpt1023 sameSlot sameBucket exactMatch existingIsAnchor incomingIsAnchor ∧
    LeanSonic.Core.LowRustIR.evalBool env irGdnCkptVictimBetter1023Expr =
      gdnCkptVictimBetter1023 candIsAnchor bestIsAnchor candTick bestTick ∧
    LeanSonic.Core.LowRustIR.evalBool env irGdnCkptShouldMarkAnchor1023Expr =
      shouldMarkPromptEndAnchor1023 isStrictLive := by
  refine ⟨?_, ?_, ?_⟩
  · simp [irGdnCkptCanOverwrite1023Expr, canOverwriteGdnCkpt1023,
      LeanSonic.Core.LowRustIR.evalBool]
  · cases candIsAnchor <;> cases bestIsAnchor <;>
      simp [irGdnCkptVictimBetter1023Expr, gdnCkptVictimBetter1023,
        LeanSonic.Core.LowRustIR.evalBool, LeanSonic.Core.LowRustIR.evalU64]
  · simp [irGdnCkptShouldMarkAnchor1023Expr, shouldMarkPromptEndAnchor1023,
      LeanSonic.Core.LowRustIR.evalBool]

-- ============================================================================
-- Issue #1032: Qwen4 0-ULP Prefix Reuse Eligibility & 64-Aligned In-Prefill Snapshot
-- ============================================================================

/-- Minimum prompt length (`512` tokens, Marconi cost-aware floor `#672`) before capturing a
    64-aligned `ExactFp32` GDN/Conv/PLE snapshot during prefill (`#1032`). -/
def qwen4AlignedSnapMinTokens1032 : Nat := 512

/-- Chunkwise-64 WY GDN alignment stride (`64` tokens, `#530`/`#1032`). -/
def qwen4WyChunkStride1032 : Nat := 64

/-- Batched prefill WY-64 / W8A8 activation threshold (`32` tokens, `#1032`). -/
def qwen4WyPrefillMinBatch1032 : Nat := 32

/-- Exact 64-aligned in-prefill snapshot boundary `K_64(N)` (`#1032`):
    returns `0` when `N < 512`, otherwise `((N - 32) / 64) * 64`.
    Guarantees `K_64 % 64 = 0`, `64 ≤ K_64`, and tail `N - K_64 ∈ [32, 95]`. -/
def qwen4AlignedSnapPos1032 (promptLen : Nat) : Nat :=
  if promptLen < qwen4AlignedSnapMinTokens1032 then
    0
  else
    ((promptLen - qwen4WyPrefillMinBatch1032) / qwen4WyChunkStride1032) * qwen4WyChunkStride1032

/-- Exact length of the final `forward_prefill_impl` chunk for `len` tokens under outer chunk
    limit `maxB` (`len % maxB`, or `maxB` when `maxB ∣ len` and `len > 0`). -/
def qwen4LastChunkLen1032 (len maxB : Nat) : Nat :=
  if maxB = 0 then
    len
  else
    let r := len % maxB
    if r = 0 then maxB else r

/-- Exact `0-ULP` Qwen4 prefix-reuse eligibility predicate (`#1032`):
    authorizes skipping `prompt[0..reuseLen)` iff the restored/live state is mathematically
    guaranteed to execute the exact same WY-64 chunk boundaries and `b ≥ 32` vs `3 ≤ b < 32`
    prefill regime as cold monolithic `forward_prefill(prompt[0..promptLen))`, with zero
    `RestingInt8ValueAxis` drift and zero post-decode `forward_token` GEMV contamination.
    Any path returning `false` MUST fail-closed to cold recompute (`reuse_len = 0`). -/
def canReuseQwen4PrefixZeroUlp1032
    (promptLen reuseLen maxB : Nat) (isExactFp32 hasDecodeTokens : Bool) : Bool :=
  if !isExactFp32 || hasDecodeTokens || reuseLen = 0 || promptLen ≤ reuseLen then
    false
  else
    let suffix := promptLen - reuseLen
    if promptLen < qwen4WyPrefillMinBatch1032 then
      decide (3 ≤ reuseLen) && decide (3 ≤ suffix)
    else
      decide (qwen4WyChunkStride1032 ≤ reuseLen) &&
      decide (reuseLen % qwen4WyChunkStride1032 = 0) &&
      decide (qwen4WyChunkStride1032 ≤ maxB) &&
      decide (maxB % qwen4WyChunkStride1032 = 0) &&
      ((decide (3 ≤ suffix) && decide (reuseLen % maxB = 0)) ||
        (decide (qwen4WyPrefillMinBatch1032 ≤ qwen4LastChunkLen1032 promptLen maxB) &&
         decide (qwen4WyPrefillMinBatch1032 ≤ qwen4LastChunkLen1032 suffix maxB)))

/-- Theorem 1 (`#1032`): For every `promptLen ≥ 512`, `K = qwen4AlignedSnapPos1032 promptLen`
    is a non-zero multiple of `64` (and hence `4`, aligning QSA 4-token index blocks too),
    forms a strict prefix `K < promptLen`, and leaves a tail `promptLen - K ∈ [32, 95]`. -/
theorem qwen4_aligned_snap_pos_bounds_1032 (promptLen : Nat) (hge : 512 ≤ promptLen) :
    let k := qwen4AlignedSnapPos1032 promptLen
    k % 64 = 0 ∧ k % 4 = 0 ∧ 64 ≤ k ∧ k + 32 ≤ promptLen ∧ promptLen ≤ k + 95 := by
  dsimp only [qwen4AlignedSnapPos1032, qwen4AlignedSnapMinTokens1032,
    qwen4WyPrefillMinBatch1032, qwen4WyChunkStride1032]
  have hnot : ¬ promptLen < 512 := by omega
  simp only [hnot, ↓reduceIte]
  omega

/-- Theorem 2 (`#1032`): Every authorized `0-ULP` prefix reuse strictly preserves the Lean
    strict-prefix bound `0 < reuseLen ∧ reuseLen < promptLen`, requires `ExactFp32`, and
    rejects post-decode `forward_token` contamination (`hasDecodeTokens = false`). -/
theorem can_reuse_qwen4_zero_ulp_sound_1032
    (promptLen reuseLen maxB : Nat) (isExactFp32 hasDecodeTokens : Bool)
    (h : canReuseQwen4PrefixZeroUlp1032 promptLen reuseLen maxB isExactFp32 hasDecodeTokens = true) :
    0 < reuseLen ∧ reuseLen < promptLen ∧ isExactFp32 = true ∧ hasDecodeTokens = false := by
  unfold canReuseQwen4PrefixZeroUlp1032 at h
  cases isExactFp32 <;> cases hasDecodeTokens <;> simp at h
  split at h
  · exact ⟨by omega, by omega, rfl, rfl⟩
  · exact ⟨by omega, by omega, rfl, rfl⟩

/-- Theorem 3 (`#1032`): For any `promptLen ≥ 32`, non-64-aligned splits (`reuseLen % 64 ≠ 0`)
    and `RestingInt8ValueAxis` / post-decode paths are unconditionally rejected (fail-closed). -/
theorem can_reuse_qwen4_zero_ulp_rejects_unaligned_1032
    (promptLen reuseLen maxB : Nat) (isExactFp32 hasDecodeTokens : Bool)
    (hge : 32 ≤ promptLen) (hun : reuseLen % 64 ≠ 0) :
    canReuseQwen4PrefixZeroUlp1032 promptLen reuseLen maxB isExactFp32 hasDecodeTokens = false := by
  unfold canReuseQwen4PrefixZeroUlp1032 qwen4WyPrefillMinBatch1032 qwen4WyChunkStride1032
  by_cases hguard : (!isExactFp32 || hasDecodeTokens || decide (reuseLen = 0) || decide (promptLen ≤ reuseLen)) = true
  · simp [hguard]
  · have hnotlt : ¬ promptLen < 32 := by omega
    simp [hguard, hnotlt, hun]

/-- Theorem 4 (`#1032`): For any `promptLen ≥ 512` and 64-aligned `maxB ≥ 64` whose final
    monolithic chunk has `≥ 32` tokens, restoring an `ExactFp32` in-prefill snapshot at
    `K = qwen4AlignedSnapPos1032 promptLen` (whether resend or follow-up `extLen ≥ promptLen`
    with `qwen4LastChunkLen1032 (extLen - K) maxB ≥ 32`) is authorized as `0-ULP`. -/
theorem can_reuse_qwen4_zero_ulp_accepts_aligned_snap_1032
    (promptLen extLen suffixLen maxB : Nat)
    (hge : 512 ≤ promptLen) (hext : promptLen ≤ extLen)
    (hSufEq : qwen4AlignedSnapPos1032 promptLen + suffixLen = extLen)
    (hmaxB : 64 ≤ maxB) (hmaxB64 : maxB % 64 = 0)
    (hFullTail : 32 ≤ qwen4LastChunkLen1032 extLen maxB)
    (hSufTail : 32 ≤ qwen4LastChunkLen1032 suffixLen maxB) :
    canReuseQwen4PrefixZeroUlp1032
      extLen (qwen4AlignedSnapPos1032 promptLen) maxB true false = true := by
  have hb := qwen4_aligned_snap_pos_bounds_1032 promptLen hge
  rcases hb with ⟨hk64, _, hkge64, hk32, _⟩
  unfold canReuseQwen4PrefixZeroUlp1032 qwen4WyPrefillMinBatch1032 qwen4WyChunkStride1032
  have hne0 : qwen4AlignedSnapPos1032 promptLen ≠ 0 := by omega
  have hnotle : ¬ extLen ≤ qwen4AlignedSnapPos1032 promptLen := by omega
  have hnotlt32 : ¬ extLen < 32 := by omega
  have hsub : extLen - qwen4AlignedSnapPos1032 promptLen = suffixLen := by omega
  have hSufGe3 : 3 ≤ suffixLen := by
    by_cases h0 : suffixLen = 0
    · omega
    · dsimp only [qwen4LastChunkLen1032] at hSufTail
      have hneM : maxB ≠ 0 := by omega
      simp only [hneM, ite_false] at hSufTail
      have hle : suffixLen % maxB ≤ suffixLen := Nat.mod_le _ _
      by_cases hr : suffixLen % maxB = 0
      · have hPosSuf : 0 < suffixLen := by omega
        have := Nat.le_of_dvd hPosSuf (Nat.dvd_of_mod_eq_zero hr)
        omega
      · simp only [hr, ite_false] at hSufTail; omega
  simp [hne0, hnotle, hnotlt32, hkge64, hk64, hmaxB, hmaxB64, hFullTail, hsub, hSufGe3, hSufTail]

-- Layer 2 LowRustIR Declarations (`#1032`)
def irQwen4AlignedSnapPos1032Expr : LeanSonic.Core.LowRustIR.U64Expr :=
  .ite (.lt (.var "prompt_len") (.lit 512))
    (.lit 0)
    (.satMul (.div (.satSub (.var "prompt_len") (.lit 32)) (.lit 64)) (.lit 64))

def irQwen4AlignedSnapPos1032Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "qwen4_aligned_snap_pos_1032_ir"
    doc := "Exact #1032 64-aligned in-prefill snapshot boundary K_64(N) = ((N - 32) / 64) * 64 for N >= 512 (0 otherwise)."
    params := [("prompt_len", .u64)]
    body := .retU64 irQwen4AlignedSnapPos1032Expr }

def irQwen4LastChunkLen1032Expr (lenExpr maxBExpr : LeanSonic.Core.LowRustIR.U64Expr) :
    LeanSonic.Core.LowRustIR.U64Expr :=
  .ite (.eq maxBExpr (.lit 0))
    lenExpr
    (.letU64 "rem" (.mod lenExpr maxBExpr)
      (.ite (.eq (.var "rem") (.lit 0)) maxBExpr (.var "rem")))

def irCanReuseQwen4PrefixZeroUlp1032Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .ite
    (.or (.not (.var "is_exact_fp32"))
      (.or (.var "has_decode_tokens")
        (.or (.eq (.var "reuse_len") (.lit 0))
          (.le (.var "prompt_len") (.var "reuse_len")))))
    (.lit false)
    (.letU64 "suffix" (.satSub (.var "prompt_len") (.var "reuse_len"))
      (.ite (.lt (.var "prompt_len") (.lit 32))
        (.and (.le (.lit 3) (.var "reuse_len")) (.le (.lit 3) (.var "suffix")))
        (.and (.le (.lit 64) (.var "reuse_len"))
          (.and (.eq (.mod (.var "reuse_len") (.lit 64)) (.lit 0))
            (.and (.le (.lit 64) (.var "max_b"))
              (.and (.eq (.mod (.var "max_b") (.lit 64)) (.lit 0))
                (.or (.and (.le (.lit 3) (.var "suffix")) (.eq (.mod (.var "reuse_len") (.var "max_b")) (.lit 0)))
                  (.and
                    (.le (.lit 32) (irQwen4LastChunkLen1032Expr (.var "prompt_len") (.var "max_b")))
                    (.le (.lit 32) (irQwen4LastChunkLen1032Expr (.var "suffix") (.var "max_b")))))))))))

def irCanReuseQwen4PrefixZeroUlp1032Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "can_reuse_qwen4_prefix_zero_ulp_1032_ir"
    doc := "Exact #1032 fail-closed 0-ULP Qwen4 prefix reuse eligibility guard (WY-64 + ExactFp32 + no decode GEMV)."
    params :=
      [ ("prompt_len", .u64), ("reuse_len", .u64), ("max_b", .u64)
      , ("is_exact_fp32", .bool), ("has_decode_tokens", .bool) ]
    body := .retBool irCanReuseQwen4PrefixZeroUlp1032Expr }

def qwen4PrefixZeroUlp1032Fns : List LeanSonic.Core.LowRustIR.FnDecl :=
  [ irQwen4AlignedSnapPos1032Fn
  , irCanReuseQwen4PrefixZeroUlp1032Fn ]

/-- Universal LowRustIR equivalence for `#1032` 64-aligned snapshot & 0-ULP prefix reuse guards. -/
theorem ir_qwen4_prefix_zero_ulp_1032_exact
    (promptLen reuseLen maxB : Nat) (isExactFp32 hasDecodeTokens : Bool)
    (hPl : promptLen ≤ LeanSonic.Core.HardwareAxioms.u64MaxNat) :
    let env : LeanSonic.Core.LowRustIR.Env :=
      { u64Val := fun s =>
          match s with
          | "prompt_len" => promptLen | "reuse_len" => reuseLen
          | "max_b" => maxB | _ => 0
        boolVal := fun s =>
          match s with
          | "is_exact_fp32" => isExactFp32
          | "has_decode_tokens" => hasDecodeTokens | _ => false }
    LeanSonic.Core.LowRustIR.evalU64 env irQwen4AlignedSnapPos1032Expr =
      qwen4AlignedSnapPos1032 promptLen ∧
    LeanSonic.Core.LowRustIR.evalBool env irCanReuseQwen4PrefixZeroUlp1032Expr =
      canReuseQwen4PrefixZeroUlp1032 promptLen reuseLen maxB isExactFp32 hasDecodeTokens := by
  refine ⟨?_, ?_⟩
  · unfold irQwen4AlignedSnapPos1032Expr qwen4AlignedSnapPos1032
      qwen4AlignedSnapMinTokens1032 qwen4WyPrefillMinBatch1032 qwen4WyChunkStride1032
    simp only [LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.evalBool,
      LeanSonic.Core.HardwareAxioms.satMul64]
    have hMin512 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 512 = 512 := by decide
    have hMin32 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 32 = 32 := by decide
    have hMin64 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 64 = 64 := by decide
    have hMin0 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 0 = 0 := by decide
    rw [hMin512, hMin32, hMin64, hMin0]
    by_cases hlt : promptLen < 512
    · simp [hlt]
    · simp only [hlt, decide_false, Bool.false_eq_true, ↓reduceIte, beq_iff_eq,
        show (64 : Nat) ≠ 0 by decide]
      exact Nat.min_eq_right (by omega)
  · unfold irCanReuseQwen4PrefixZeroUlp1032Expr irQwen4LastChunkLen1032Expr
      canReuseQwen4PrefixZeroUlp1032 qwen4LastChunkLen1032
      qwen4WyPrefillMinBatch1032 qwen4WyChunkStride1032
    simp only [LeanSonic.Core.LowRustIR.evalBool, LeanSonic.Core.LowRustIR.evalU64,
      LeanSonic.Core.LowRustIR.Env.bindU64]
    have hMin0 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 0 = 0 := by decide
    have hMin3 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 3 = 3 := by decide
    have hMin32 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 32 = 32 := by decide
    have hMin64 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 64 = 64 := by decide
    rw [hMin0, hMin3, hMin32, hMin64]
    cases isExactFp32 <;> cases hasDecodeTokens
    · simp
    · simp
    · by_cases hre0 : reuseLen = 0
      · simp [hre0]
      · by_cases hle : promptLen ≤ reuseLen
        · simp [hre0, hle]
        · by_cases hlt32 : promptLen < 32
          · simp [hre0, hle, hlt32]
          · by_cases hmb0 : maxB = 0
            · simp [hre0, hle, hlt32, hmb0]
            · simp [hre0, hle, hlt32, hmb0, Bool.and_assoc]
    · simp

-- ============================================================================
-- Issue #1057: Preserve Restored Pre-Branch Anchor Across Same-Bucket Retries
-- ============================================================================

/-- Effective turn-anchor flag when saving a new checkpoint at `(newBucket, newPos)` on a slot
    whose base `#1023` anchor flag is `baseIsAnchor` and which optionally restored a checkpoint
    `(restoredFromCkpt, restoredIsAnchor, restoredBucket, restoredPos)` from `GdnPromptEndStore`
    (`#1057`, clean-room audit triggered by Strata `#10029`, MIT License).

    When a same-bucket retry (`newBucket == restoredBucket ∧ newPos != restoredPos`) restored an
    active pre-branch turn anchor (`restoredFromCkpt && restoredIsAnchor`), save the retry as a
    non-anchor (`false`) so `GdnPromptEndStore::save_for_slot_with_anchor` preserves the restored
    pre-branch anchor intact across repeated retries. Advancing to a distinct bucket or cold starts
    still promote cleanly to `true`. -/
def shouldMarkPromptEndAnchorWithRestore1057
    (baseIsAnchor restoredFromCkpt restoredIsAnchor : Bool)
    (restoredBucket restoredPos newBucket newPos : Nat) : Bool :=
  baseIsAnchor &&
    !(restoredFromCkpt && restoredIsAnchor &&
      (newBucket == restoredBucket) && !(newPos == restoredPos))

/-- Theorem 1 (`#1057`): Any same-bucket retry at a distinct position (`newPos ≠ restoredPos`)
    that restored an active pre-branch anchor (`is_anchor = true`) is saved as a non-anchor and
    NEVER overwrites the restored pre-branch anchor in `GdnPromptEndStore`. -/
theorem restored_anchor_preserved_same_bucket_retry_1057
    (baseIsAnchor : Bool) (restoredBucket restoredPos newPos : Nat)
    (hNe : newPos ≠ restoredPos) :
    let eff :=
      shouldMarkPromptEndAnchorWithRestore1057
        baseIsAnchor true true restoredBucket restoredPos restoredBucket newPos
    eff = false ∧
    canOverwriteGdnCkpt1023 true true false true eff = false := by
  have hBeqFalse : (newPos == restoredPos) = false := beq_false_of_ne hNe
  cases baseIsAnchor <;>
    simp [shouldMarkPromptEndAnchorWithRestore1057, canOverwriteGdnCkpt1023, hBeqFalse]

/-- Theorem 2 (`#1057`): Advancing past the restored `512`-token bucket (`newBucket ≠ restoredBucket`)
    promotes the new turn cleanly to `is_anchor = true` when `baseIsAnchor = true`. -/
theorem new_bucket_advancement_promotes_anchor_1057
    (restoredIsAnchor : Bool) (restoredBucket restoredPos newBucket newPos : Nat)
    (hNe : newBucket ≠ restoredBucket) :
    shouldMarkPromptEndAnchorWithRestore1057
      true true restoredIsAnchor restoredBucket restoredPos newBucket newPos = true := by
  have hBeqFalse : (newBucket == restoredBucket) = false := beq_false_of_ne hNe
  cases restoredIsAnchor <;> simp [shouldMarkPromptEndAnchorWithRestore1057, hBeqFalse]

/-- Theorem 3 (`#1057`): Cold starts (`restoredFromCkpt = false`) and exact-position re-saves
    (`newPos = restoredPos`) preserve the base `#1023` anchor decision verbatim. -/
theorem exact_pos_or_cold_preserves_base_anchor_1057
    (baseIsAnchor restoredIsAnchor : Bool) (restoredBucket restoredPos newBucket newPos : Nat) :
    shouldMarkPromptEndAnchorWithRestore1057
      baseIsAnchor false restoredIsAnchor restoredBucket restoredPos newBucket newPos =
        baseIsAnchor ∧
    shouldMarkPromptEndAnchorWithRestore1057
      baseIsAnchor true restoredIsAnchor restoredBucket restoredPos newBucket restoredPos =
        baseIsAnchor := by
  cases baseIsAnchor <;> cases restoredIsAnchor <;>
    simp [shouldMarkPromptEndAnchorWithRestore1057]

-- Layer 2 LowRustIR Declaration (`#1057`)
def irGdnCkptShouldMarkAnchorWithRestore1057Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .and (.var "base_is_anchor")
    (.not
      (.and (.var "restored_from_ckpt")
        (.and (.var "restored_is_anchor")
          (.and (.eq (.var "new_bucket") (.var "restored_bucket"))
            (.not (.eq (.var "new_pos") (.var "restored_pos")))))))

def irGdnCkptShouldMarkAnchorWithRestore1057Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "gdn_ckpt_should_mark_anchor_with_restore_1057_ir"
    doc := "Exact #1057 anchor-preservation guard: demotes same-bucket distinct-pos retries after anchor restore so the pre-branch anchor is never clobbered."
    params :=
      [ ("base_is_anchor", .bool), ("restored_from_ckpt", .bool), ("restored_is_anchor", .bool)
      , ("restored_bucket", .u64), ("restored_pos", .u64)
      , ("new_bucket", .u64), ("new_pos", .u64) ]
    body := .retBool irGdnCkptShouldMarkAnchorWithRestore1057Expr }

-- ============================================================================
-- Issue #1064: Preserve Same-Bucket Anchor Across Intermediate Non-Anchor Restores
-- ============================================================================

/-- Issue `#1064`: Effective turn-anchor flag including whether `(slot, newBucket)` still holds
    a live pre-branch anchor (`hasExistingBucketAnchor`, `existingBucketAnchorPos`).
    Even when a turn restores a non-anchor intermediate checkpoint (`restoredFromCkpt = true`,
    `restoredIsAnchor = false`), if `(slot, newBucket)` still has an active anchor at a distinct
    position (`existingBucketAnchorPos ≠ newPos`), saving at `newPos` is demoted to non-anchor
    (`false`) so the original pre-branch anchor survives across intermediate checkpoints.
    Advancing to a new bucket without an anchor (`hasExistingBucketAnchor = false` and
    `newBucket ≠ restoredBucket`) or cold starts (`restoredFromCkpt = false`) promote cleanly. -/
def shouldMarkPromptEndAnchorWithBucket1064
    (baseIsAnchor restoredFromCkpt restoredIsAnchor hasExistingBucketAnchor : Bool)
    (restoredBucket restoredPos existingBucketAnchorPos newBucket newPos : Nat) : Bool :=
  shouldMarkPromptEndAnchorWithRestore1057
    baseIsAnchor restoredFromCkpt restoredIsAnchor restoredBucket restoredPos newBucket newPos &&
  !(restoredFromCkpt && hasExistingBucketAnchor && !(newPos == existingBucketAnchorPos))

/-- Theorem 1 (`#1064`): Resuming from a non-anchor intermediate checkpoint (`restoredIsAnchor = false`)
    while `(slot, newBucket)` still holds an active pre-branch anchor (`hasExistingBucketAnchor = true`)
    at a distinct position (`newPos ≠ existingBucketAnchorPos`) saves as non-anchor (`false`) and
    NEVER overwrites the existing anchor in `GdnPromptEndStore`. -/
theorem existing_bucket_anchor_preserved_via_non_anchor_restore_1064
    (baseIsAnchor : Bool)
    (restoredBucket restoredPos existingBucketAnchorPos newBucket newPos : Nat)
    (hNe : newPos ≠ existingBucketAnchorPos) :
    let eff :=
      shouldMarkPromptEndAnchorWithBucket1064
        baseIsAnchor true false true
        restoredBucket restoredPos existingBucketAnchorPos newBucket newPos
    eff = false ∧
    canOverwriteGdnCkpt1023 true true false true eff = false := by
  have hBeqFalse : (newPos == existingBucketAnchorPos) = false := beq_false_of_ne hNe
  cases baseIsAnchor <;>
    simp [shouldMarkPromptEndAnchorWithBucket1064, shouldMarkPromptEndAnchorWithRestore1057,
      canOverwriteGdnCkpt1023, hBeqFalse]

/-- Theorem 2 (`#1064`): Advancing past the restored bucket into a new bucket without an existing
    anchor (`hasExistingBucketAnchor = false`, `newBucket ≠ restoredBucket`) cleanly promotes to
    `is_anchor = true` when `baseIsAnchor = true`. -/
theorem new_bucket_without_anchor_promotes_1064
    (restoredIsAnchor : Bool)
    (restoredBucket restoredPos existingBucketAnchorPos newBucket newPos : Nat)
    (hNe : newBucket ≠ restoredBucket) :
    shouldMarkPromptEndAnchorWithBucket1064
      true true restoredIsAnchor false
      restoredBucket restoredPos existingBucketAnchorPos newBucket newPos = true := by
  have hBeqFalse : (newBucket == restoredBucket) = false := beq_false_of_ne hNe
  cases restoredIsAnchor <;>
    simp [shouldMarkPromptEndAnchorWithBucket1064, shouldMarkPromptEndAnchorWithRestore1057, hBeqFalse]

/-- Theorem 3 (`#1064`): Cold starts (`restoredFromCkpt = false`) and exact-position re-saves
    matching both `restoredPos` and `existingBucketAnchorPos` preserve `baseIsAnchor` verbatim. -/
theorem cold_or_exact_anchor_pos_preserves_base_1064
    (baseIsAnchor restoredIsAnchor hasExistingBucketAnchor : Bool)
    (restoredBucket restoredPos existingBucketAnchorPos newBucket newPos : Nat) :
    shouldMarkPromptEndAnchorWithBucket1064
      baseIsAnchor false restoredIsAnchor hasExistingBucketAnchor
      restoredBucket restoredPos existingBucketAnchorPos newBucket newPos = baseIsAnchor ∧
    shouldMarkPromptEndAnchorWithBucket1064
      baseIsAnchor true restoredIsAnchor hasExistingBucketAnchor
      restoredBucket newPos newPos newBucket newPos = baseIsAnchor := by
  cases baseIsAnchor <;> cases restoredIsAnchor <;> cases hasExistingBucketAnchor <;>
    simp [shouldMarkPromptEndAnchorWithBucket1064, shouldMarkPromptEndAnchorWithRestore1057]

-- Layer 2 LowRustIR Declaration (`#1064`)
def irGdnCkptShouldMarkAnchorWithBucket1064Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .and irGdnCkptShouldMarkAnchorWithRestore1057Expr
    (.not
      (.and (.var "restored_from_ckpt")
        (.and (.var "has_existing_bucket_anchor")
          (.not (.eq (.var "new_pos") (.var "existing_bucket_anchor_pos"))))))

def irGdnCkptShouldMarkAnchorWithBucket1064Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "gdn_ckpt_should_mark_anchor_with_bucket_1064_ir"
    doc := "Exact #1064 anchor-preservation guard: demotes same-bucket distinct-pos saves whenever the target (slot, bucket) still holds an active pre-branch anchor, even after restoring a non-anchor intermediate checkpoint."
    params :=
      [ ("base_is_anchor", .bool), ("restored_from_ckpt", .bool)
      , ("restored_is_anchor", .bool), ("has_existing_bucket_anchor", .bool)
      , ("restored_bucket", .u64), ("restored_pos", .u64)
      , ("existing_bucket_anchor_pos", .u64), ("new_bucket", .u64), ("new_pos", .u64) ]
    body := .retBool irGdnCkptShouldMarkAnchorWithBucket1064Expr }

/-- Universal LowRustIR equivalence for `#1064` bucket-anchor preservation guard. -/
theorem ir_gdn_ckpt_anchor_1064_exact
    (baseIsAnchor restoredFromCkpt restoredIsAnchor hasExistingBucketAnchor : Bool)
    (restoredBucket restoredPos existingBucketAnchorPos newBucket newPos : Nat) :
    let env : LeanSonic.Core.LowRustIR.Env :=
      { u64Val := fun s =>
          match s with
          | "restored_bucket" => restoredBucket
          | "restored_pos" => restoredPos
          | "existing_bucket_anchor_pos" => existingBucketAnchorPos
          | "new_bucket" => newBucket
          | "new_pos" => newPos
          | _ => 0
        boolVal := fun s =>
          match s with
          | "base_is_anchor" => baseIsAnchor
          | "restored_from_ckpt" => restoredFromCkpt
          | "restored_is_anchor" => restoredIsAnchor
          | "has_existing_bucket_anchor" => hasExistingBucketAnchor
          | _ => false }
    LeanSonic.Core.LowRustIR.evalBool env irGdnCkptShouldMarkAnchorWithBucket1064Expr =
      shouldMarkPromptEndAnchorWithBucket1064
        baseIsAnchor restoredFromCkpt restoredIsAnchor hasExistingBucketAnchor
        restoredBucket restoredPos existingBucketAnchorPos newBucket newPos := by
  simp only [irGdnCkptShouldMarkAnchorWithBucket1064Expr,
    irGdnCkptShouldMarkAnchorWithRestore1057Expr,
    shouldMarkPromptEndAnchorWithBucket1064, shouldMarkPromptEndAnchorWithRestore1057,
    LeanSonic.Core.LowRustIR.evalBool, LeanSonic.Core.LowRustIR.evalU64]
  have h1 : decide (newBucket = restoredBucket) = (newBucket == restoredBucket) := by
    by_cases h : newBucket = restoredBucket <;> simp [h]
  have h2 : decide (newPos = restoredPos) = (newPos == restoredPos) := by
    by_cases h : newPos = restoredPos <;> simp [h]
  have h3 : decide (newPos = existingBucketAnchorPos) = (newPos == existingBucketAnchorPos) := by
    by_cases h : newPos = existingBucketAnchorPos <;> simp [h]
  rw [h1, h2, h3]
  simp [Bool.and_assoc]

def gdnCkptAnchor1057Fns : List LeanSonic.Core.LowRustIR.FnDecl :=
  [ irGdnCkptShouldMarkAnchorWithRestore1057Fn
  , irGdnCkptShouldMarkAnchorWithBucket1064Fn ]

/-- Universal LowRustIR equivalence for `#1057` restored-anchor preservation guard. -/
theorem ir_gdn_ckpt_anchor_1057_exact
    (baseIsAnchor restoredFromCkpt restoredIsAnchor : Bool)
    (restoredBucket restoredPos newBucket newPos : Nat) :
    let env : LeanSonic.Core.LowRustIR.Env :=
      { u64Val := fun s =>
          match s with
          | "restored_bucket" => restoredBucket | "restored_pos" => restoredPos
          | "new_bucket" => newBucket | "new_pos" => newPos | _ => 0
        boolVal := fun s =>
          match s with
          | "base_is_anchor" => baseIsAnchor
          | "restored_from_ckpt" => restoredFromCkpt
          | "restored_is_anchor" => restoredIsAnchor | _ => false }
    LeanSonic.Core.LowRustIR.evalBool env irGdnCkptShouldMarkAnchorWithRestore1057Expr =
      shouldMarkPromptEndAnchorWithRestore1057
        baseIsAnchor restoredFromCkpt restoredIsAnchor
        restoredBucket restoredPos newBucket newPos := by
  by_cases hb : newBucket = restoredBucket
  · by_cases hp : newPos = restoredPos
    · simp [irGdnCkptShouldMarkAnchorWithRestore1057Expr,
        shouldMarkPromptEndAnchorWithRestore1057,
        LeanSonic.Core.LowRustIR.evalBool, LeanSonic.Core.LowRustIR.evalU64, hb, hp]
    · simp [irGdnCkptShouldMarkAnchorWithRestore1057Expr,
        shouldMarkPromptEndAnchorWithRestore1057,
        LeanSonic.Core.LowRustIR.evalBool, LeanSonic.Core.LowRustIR.evalU64,
        hb, hp, beq_false_of_ne hp]
  · simp [irGdnCkptShouldMarkAnchorWithRestore1057Expr,
      shouldMarkPromptEndAnchorWithRestore1057,
      LeanSonic.Core.LowRustIR.evalBool, LeanSonic.Core.LowRustIR.evalU64,
      hb, beq_false_of_ne hb]

-- ============================================================================
-- Issue #1059: Pre-Read 0-ULP Eligibility Filter for NVMe Disk Restore
-- ============================================================================

/-- Pre-read vs post-read restore outcome abstraction (`#1059`): evaluating the
    `#1032` `0-ULP` reuse predicate (`allow`) immediately after selecting `best`
    and resolving `eff_len` (post-BPE-respelling) yields the EXACT same restore
    result as reading the NVMe payload first and discarding it afterwards. -/
def diskRestoreWithPreFilter1059 {α : Type} (allow : Bool) (readOutcome : Option α) : Option α :=
  if allow then readOutcome else none

def diskRestoreWithPostFilter1059 {α : Type} (allow : Bool) (readOutcome : Option α) : Option α :=
  match readOutcome with
  | some x => if allow then some x else none
  | none => none

/-- State/IO accounting record for a single `StreamingDiskParkStore` restore attempt (`#1059`). -/
structure DiskRestoreIoEffect1059 where
  payloadReadBytes : Nat
  openReadRetainedDelta : Nat
  lruPromoted : Bool
  entryDeleted : Bool
  deriving DecidableEq, Repr

/-- Pre-read gated I/O effect: when `allow = false`, performs `0` bytes of NVMe read,
    `0` `open_read_retained_bytes` delta, `false` LRU promotion, and `false` deletion. -/
def gatedDiskRestoreIo1059 (allow : Bool) (entryTotalBytes : Nat) (corrupt : Bool) :
    DiskRestoreIoEffect1059 :=
  if allow then
    { payloadReadBytes := entryTotalBytes
      openReadRetainedDelta := entryTotalBytes
      lruPromoted := !corrupt
      entryDeleted := corrupt }
  else
    { payloadReadBytes := 0
      openReadRetainedDelta := 0
      lruPromoted := false
      entryDeleted := false }

/-- Theorem 1 (`#1059`): Pre-read filtering with `canReuseQwen4PrefixZeroUlp1032` is
    observationally identical in restore outcome to post-read filtering for EVERY
    input and read outcome (hit, miss, or integrity failure). -/
theorem nvme_pre_read_filter_outcome_equiv_1059 {α : Type}
    (effLen reuseLen maxB : Nat) (isExactFp32 : Bool) (readOutcome : Option α) :
    let allow := canReuseQwen4PrefixZeroUlp1032 effLen reuseLen maxB isExactFp32 false
    diskRestoreWithPreFilter1059 allow readOutcome =
      diskRestoreWithPostFilter1059 allow readOutcome := by
  cases readOutcome <;>
    cases canReuseQwen4PrefixZeroUlp1032 effLen reuseLen maxB isExactFp32 false <;>
    simp [diskRestoreWithPreFilter1059, diskRestoreWithPostFilter1059]

/-- Theorem 2 (`#1059`): Whenever `canReuseQwen4PrefixZeroUlp1032` rejects a selected
    candidate (`= false`), pre-read filtering performs `0` bytes of NVMe payload I/O,
    reserves `0` bytes of `open_read_retained_bytes`, does NOT promote LRU, and does
    NOT delete the parked entry. -/
theorem nvme_pre_read_reject_zero_io_and_state_preserved_1059
    (effLen reuseLen maxB entryTotalBytes : Nat) (isExactFp32 corrupt : Bool)
    (hRej : canReuseQwen4PrefixZeroUlp1032 effLen reuseLen maxB isExactFp32 false = false) :
    let io := gatedDiskRestoreIo1059
      (canReuseQwen4PrefixZeroUlp1032 effLen reuseLen maxB isExactFp32 false)
      entryTotalBytes corrupt
    io.payloadReadBytes = 0 ∧
    io.openReadRetainedDelta = 0 ∧
    io.lruPromoted = false ∧
    io.entryDeleted = false := by
  simp [gatedDiskRestoreIo1059, hRej]

/-- Theorem 3 (`#1059`): Post-respelling `effLen` MUST be passed to the pre-read filter
    rather than raw `prompt.len()`: for `K = 65,600`, `maxB = 4,096`, `ExactFp32`,
    `effLen = 65,631` (tail `31 < 32`) is rejected while `rawLen = 65,632` (tail `32`)
    would falsely pass. -/
theorem nvme_pre_read_respell_eff_len_boundary_1059 :
    canReuseQwen4PrefixZeroUlp1032 65631 65600 4096 true false = false ∧
    canReuseQwen4PrefixZeroUlp1032 65632 65600 4096 true false = true := by
  decide

-- ============================================================================
-- Issue #1131: Cost-Aware, Reuse-Weighted NVMe Value Eviction (Lean 4 SSOT + LowRustIR)
-- ============================================================================

/-- Default anti-starvation max idle ticks before an NVMe entry drops to stale tier (`#1131`). -/
def diskEvictDefaultMaxIdleAge1131 : Nat := 16

/-- Bounded integer scaling caps guaranteeing exact overflow-free `u64` cross-multiplication:
    `1025 * 1,048,576 * 65,537 * 65,536 = 4,615,274,779,984,896,000 < u64::MAX`. -/
def diskEvictMaxReuseCap1131 : Nat := 1024
def diskEvictMaxTokenCap1131 : Nat := 1048576
def diskEvictMaxIdleCap1131 : Nat := 65536
def diskEvictMaxMibCap1131 : Nat := 65536

structure DiskValueMeta1131 where
  reuseCount : Nat
  tokenLen : Nat
  totalMib : Nat
  lastUsedTick : Nat
  sessionId : Nat
  deriving DecidableEq, Repr

/-- Exact integer numerator `(1 + min(reuse, 1024)) * min(max(tokenLen, 1), 1048576)`. -/
def diskValueNum1131 (reuseCount tokenLen : Nat) : Nat :=
  (1 + Nat.min reuseCount diskEvictMaxReuseCap1131) *
    Nat.min (Nat.max tokenLen 1) diskEvictMaxTokenCap1131

/-- Exact integer denominator `(1 + min(idle, 65536)) * min(max(totalMib, 1), 65536)`. -/
def diskValueDen1131 (idleTicks totalMib : Nat) : Nat :=
  (1 + Nat.min idleTicks diskEvictMaxIdleCap1131) *
    Nat.min (Nat.max totalMib 1) diskEvictMaxMibCap1131

private theorem diskValueNum1131_pos_and_le (r t : Nat) :
    1 ≤ diskValueNum1131 r t ∧ diskValueNum1131 r t ≤ 1025 * 1048576 := by
  unfold diskValueNum1131 diskEvictMaxReuseCap1131 diskEvictMaxTokenCap1131
  have hr : Nat.min r 1024 ≤ 1024 := Nat.min_le_right r 1024
  have ht1 : 1 ≤ Nat.max t 1 := Nat.le_max_right t 1
  have h1 : 1 ≤ 1 + Nat.min r 1024 := by omega
  have h2 : 1 + Nat.min r 1024 ≤ 1025 := by omega
  have h3 : 1 ≤ Nat.min (Nat.max t 1) 1048576 := Nat.le_min.mpr ⟨ht1, by decide⟩
  have h4 : Nat.min (Nat.max t 1) 1048576 ≤ 1048576 := Nat.min_le_right _ _
  exact ⟨Nat.mul_le_mul h1 h3, Nat.mul_le_mul h2 h4⟩

private theorem diskValueDen1131_pos_and_le (i m : Nat) :
    1 ≤ diskValueDen1131 i m ∧ diskValueDen1131 i m ≤ 65537 * 65536 := by
  unfold diskValueDen1131 diskEvictMaxIdleCap1131 diskEvictMaxMibCap1131
  have hi : Nat.min i 65536 ≤ 65536 := Nat.min_le_right i 65536
  have hm1 : 1 ≤ Nat.max m 1 := Nat.le_max_right m 1
  have h1 : 1 ≤ 1 + Nat.min i 65536 := by omega
  have h2 : 1 + Nat.min i 65536 ≤ 65537 := by omega
  have h3 : 1 ≤ Nat.min (Nat.max m 1) 65536 := Nat.le_min.mpr ⟨hm1, by decide⟩
  have h4 : Nat.min (Nat.max m 1) 65536 ≤ 65536 := Nat.min_le_right _ _
  exact ⟨Nat.mul_le_mul h1 h3, Nat.mul_le_mul h2 h4⟩

private theorem diskValueCross_le_u64 (r t i m : Nat) :
    diskValueNum1131 r t * diskValueDen1131 i m ≤ LeanSonic.Core.HardwareAxioms.u64MaxNat := by
  have hn := (diskValueNum1131_pos_and_le r t).2
  have hd := (diskValueDen1131_pos_and_le i m).2
  have hmul : diskValueNum1131 r t * diskValueDen1131 i m ≤ (1025 * 1048576) * (65537 * 65536) :=
    Nat.mul_le_mul hn hd
  have hbound : (1025 * 1048576) * (65537 * 65536) ≤ LeanSonic.Core.HardwareAxioms.u64MaxNat := by
    decide
  exact Nat.le_trans hmul hbound

/-- Exact integer Value-Eviction victim comparator (`true` iff `a` should be evicted BEFORE `b`):
    1. Anti-starvation tier: stale (`idle > maxIdleAge`) is ALWAYS evicted before fresh (`idle ≤ maxIdleAge`).
    2. Within same tier: strictly smaller value `num(a)/den(a) < num(b)/den(b)` via exact cross-multiplication
       `num(a) * den(b) < num(b) * den(a)`.
    3. Deterministic tie-break: older `lastUsedTick`, then shorter `tokenLen`, then smaller `sessionId`. -/
def diskVictimBetter1131 (nowTick maxIdleAge : Nat) (a b : DiskValueMeta1131) : Bool :=
  let idleA := nowTick - a.lastUsedTick
  let idleB := nowTick - b.lastUsedTick
  let staleA := decide (maxIdleAge < idleA)
  let staleB := decide (maxIdleAge < idleB)
  if staleA && !staleB then true
  else if !staleA && staleB then false
  else
    let lhs := diskValueNum1131 a.reuseCount a.tokenLen * diskValueDen1131 idleB b.totalMib
    let rhs := diskValueNum1131 b.reuseCount b.tokenLen * diskValueDen1131 idleA a.totalMib
    if lhs < rhs then true
    else if rhs < lhs then false
    else if a.lastUsedTick < b.lastUsedTick then true
    else if b.lastUsedTick < a.lastUsedTick then false
    else if a.tokenLen < b.tokenLen then true
    else if b.tokenLen < a.tokenLen then false
    else decide (a.sessionId < b.sessionId)

/-- **Theorem 1 (`disk_victim_better_irrefl_1131`, Issue #1131 — Strict Irreflexivity)**:
    No entry is ever preferred over itself as an eviction victim. -/
theorem disk_victim_better_irrefl_1131 (nowTick maxIdleAge : Nat) (a : DiskValueMeta1131) :
    diskVictimBetter1131 nowTick maxIdleAge a a = false := by
  unfold diskVictimBetter1131
  cases h : decide (maxIdleAge < nowTick - a.lastUsedTick) <;> simp

private theorem cross_mul_lt_trans {na nb nc da db dc : Nat}
    (hda : 0 < da) (_hdb : 0 < db) (hdc : 0 < dc)
    (h1 : na * db ≤ nb * da) (h2 : nb * dc ≤ nc * db)
    (hStrict : na * db < nb * da ∨ nb * dc < nc * db) :
    na * dc < nc * da := by
  have h1' : na * db * dc ≤ nb * da * dc := Nat.mul_le_mul_right dc h1
  have h2' : nb * dc * da ≤ nc * db * da := Nat.mul_le_mul_right da h2
  have hMid : nb * da * dc = nb * dc * da := by
    rw [Nat.mul_assoc, Nat.mul_comm da dc, ← Nat.mul_assoc]
  have hL : na * dc * db = na * db * dc := by
    rw [Nat.mul_assoc, Nat.mul_comm dc db, ← Nat.mul_assoc]
  have hR : nc * da * db = nc * db * da := by
    rw [Nat.mul_assoc, Nat.mul_comm da db, ← Nat.mul_assoc]
  have hProdLt : na * dc * db < nc * da * db := by
    rcases hStrict with hs1 | hs2
    · have h1s : na * db * dc < nb * da * dc := Nat.mul_lt_mul_of_pos_right hs1 hdc
      rw [hL, hR]; exact Nat.lt_of_lt_of_le (hMid ▸ h1s) h2'
    · have h2s : nb * dc * da < nc * db * da := Nat.mul_lt_mul_of_pos_right hs2 hda
      rw [hL, hR]; exact Nat.lt_of_le_of_lt (hMid ▸ h1') h2s
  exact Nat.lt_of_mul_lt_mul_right hProdLt

private theorem cross_mul_eq_trans {na nb nc da db dc : Nat}
    (hdb : 0 < db)
    (h1 : na * db = nb * da) (h2 : nb * dc = nc * db) :
    na * dc = nc * da := by
  have hProd : na * dc * db = nc * da * db := by
    calc na * dc * db = na * db * dc := by rw [Nat.mul_assoc, Nat.mul_comm dc db, ← Nat.mul_assoc]
      _ = nb * da * dc := by rw [h1]
      _ = nb * dc * da := by rw [Nat.mul_assoc, Nat.mul_comm da dc, ← Nat.mul_assoc]
      _ = nc * db * da := by rw [h2]
      _ = nc * da * db := by rw [Nat.mul_assoc, Nat.mul_comm db da, ← Nat.mul_assoc]
  exact Nat.eq_of_mul_eq_mul_right hdb hProd

/-- **Theorem 2 (`disk_victim_better_trans_1131`, Issue #1131 — Strict Transitivity)**:
    `diskVictimBetter1131` is strictly transitive across all entries, guaranteeing a deterministic
    order-independent eviction victim regardless of vector insertion order. -/
theorem disk_victim_better_trans_1131 (nowTick maxIdleAge : Nat)
    (a b c : DiskValueMeta1131)
    (hab : diskVictimBetter1131 nowTick maxIdleAge a b = true)
    (hbc : diskVictimBetter1131 nowTick maxIdleAge b c = true) :
    diskVictimBetter1131 nowTick maxIdleAge a c = true := by
  unfold diskVictimBetter1131 at hab hbc ⊢
  have hda : 0 < diskValueDen1131 (nowTick - a.lastUsedTick) a.totalMib :=
    (diskValueDen1131_pos_and_le _ _).1
  have hdb : 0 < diskValueDen1131 (nowTick - b.lastUsedTick) b.totalMib :=
    (diskValueDen1131_pos_and_le _ _).1
  have hdc : 0 < diskValueDen1131 (nowTick - c.lastUsedTick) c.totalMib :=
    (diskValueDen1131_pos_and_le _ _).1
  cases hsa : decide (maxIdleAge < nowTick - a.lastUsedTick) <;>
  cases hsb : decide (maxIdleAge < nowTick - b.lastUsedTick) <;>
  cases hsc : decide (maxIdleAge < nowTick - c.lastUsedTick) <;>
    simp only [hsa, hsb, hsc, Bool.not_true, Bool.not_false, Bool.and_true, Bool.and_false,
      ↓reduceIte, Bool.false_eq_true] at hab hbc ⊢
  all_goals
    split at hab
    · split at hbc
      · have hlt := cross_mul_lt_trans hda hdb hdc (Nat.le_of_lt ‹_›) (Nat.le_of_lt ‹_›) (Or.inl ‹_›)
        simp [hlt]
      · split at hbc
        · cases hbc
        · have heq : diskValueNum1131 b.reuseCount b.tokenLen * diskValueDen1131 (nowTick - c.lastUsedTick) c.totalMib =
              diskValueNum1131 c.reuseCount c.tokenLen * diskValueDen1131 (nowTick - b.lastUsedTick) b.totalMib := by omega
          have hlt := cross_mul_lt_trans hda hdb hdc (Nat.le_of_lt ‹_›) (Nat.le_of_eq heq) (Or.inl ‹_›)
          simp [hlt]
    · split at hab
      · cases hab
      · have heq1 : diskValueNum1131 a.reuseCount a.tokenLen * diskValueDen1131 (nowTick - b.lastUsedTick) b.totalMib =
            diskValueNum1131 b.reuseCount b.tokenLen * diskValueDen1131 (nowTick - a.lastUsedTick) a.totalMib := by omega
        split at hbc
        · have hlt := cross_mul_lt_trans hda hdb hdc (Nat.le_of_eq heq1) (Nat.le_of_lt ‹_›) (Or.inr ‹_›)
          simp [hlt]
        · split at hbc
          · cases hbc
          · have heq2 : diskValueNum1131 b.reuseCount b.tokenLen * diskValueDen1131 (nowTick - c.lastUsedTick) c.totalMib =
                diskValueNum1131 c.reuseCount c.tokenLen * diskValueDen1131 (nowTick - b.lastUsedTick) b.totalMib := by omega
            have heq3 := cross_mul_eq_trans hdb heq1 heq2
            have hnot1 : ¬(diskValueNum1131 a.reuseCount a.tokenLen * diskValueDen1131 (nowTick - c.lastUsedTick) c.totalMib <
                diskValueNum1131 c.reuseCount c.tokenLen * diskValueDen1131 (nowTick - a.lastUsedTick) a.totalMib) := by omega
            have hnot2 : ¬(diskValueNum1131 c.reuseCount c.tokenLen * diskValueDen1131 (nowTick - a.lastUsedTick) a.totalMib <
                diskValueNum1131 a.reuseCount a.tokenLen * diskValueDen1131 (nowTick - c.lastUsedTick) c.totalMib) := by omega
            simp only [hnot1, hnot2, ↓reduceIte]
            split at hab <;> split at hbc <;> simp_all <;> try omega
            all_goals
              split at hab <;> split at hbc <;> simp_all <;> try omega
              all_goals
                split at hab <;> split at hbc <;> simp_all <;> omega

/-- **Theorem 3 (`disk_victim_starvation_free_1131`, Issue #1131 — Starvation-Free Anti-Hogging)**:
    Any stale entry (`nowTick - a.lastUsedTick > maxIdleAge`) is ALWAYS evicted before any fresh
    entry (`nowTick - b.lastUsedTick ≤ maxIdleAge`), regardless of `reuseCount` or `tokenLen`. -/
theorem disk_victim_starvation_free_1131 (nowTick maxIdleAge : Nat)
    (a b : DiskValueMeta1131)
    (hStaleA : a.lastUsedTick + maxIdleAge < nowTick)
    (hFreshB : nowTick ≤ b.lastUsedTick + maxIdleAge) :
    diskVictimBetter1131 nowTick maxIdleAge a b = true := by
  unfold diskVictimBetter1131
  have ha : decide (maxIdleAge < nowTick - a.lastUsedTick) = true := decide_eq_true (by omega)
  have hb : decide (maxIdleAge < nowTick - b.lastUsedTick) = false := decide_eq_false (by omega)
  simp [ha, hb]

/-- **Theorem 4 (`disk_victim_value_monotone_1131`, Issue #1131 — Reuse & Context-Length Protection)**:
    Under identical recency (`lastUsedTick`) and disk footprint (`totalMib`), an entry with
    strictly lower `reuseCount` (within `≤ 1024`) or strictly shorter `tokenLen` (within `1..1048576`)
    is strictly preferred as the eviction victim, protecting reused long-context sessions. -/
theorem disk_victim_value_monotone_1131 (nowTick maxIdleAge : Nat)
    (a b : DiskValueMeta1131)
    (hTick : a.lastUsedTick = b.lastUsedTick)
    (hMib : a.totalMib = b.totalMib)
    (hVal : diskValueNum1131 a.reuseCount a.tokenLen < diskValueNum1131 b.reuseCount b.tokenLen) :
    diskVictimBetter1131 nowTick maxIdleAge a b = true := by
  unfold diskVictimBetter1131
  have hdenPos : 0 < diskValueDen1131 (nowTick - b.lastUsedTick) b.totalMib :=
    (diskValueDen1131_pos_and_le _ _).1
  have hlt : diskValueNum1131 a.reuseCount a.tokenLen * diskValueDen1131 (nowTick - b.lastUsedTick) b.totalMib <
      diskValueNum1131 b.reuseCount b.tokenLen * diskValueDen1131 (nowTick - b.lastUsedTick) b.totalMib :=
    Nat.mul_lt_mul_of_pos_right hVal hdenPos
  rw [hTick, hMib]
  cases h : decide (maxIdleAge < nowTick - b.lastUsedTick) <;> simp [hlt]

-- Layer 2 LowRustIR Declaration (`#1131`)
def irDiskVictimBetter1131Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .letU64 "idle_a" (.satSub (.var "now_tick") (.var "a_last_tick")) <|
  .letU64 "idle_b" (.satSub (.var "now_tick") (.var "b_last_tick")) <|
  .letU64 "num_a" (.satMul (.satAdd (.lit 1) (.min (.var "a_reuse") (.lit 1024)))
                           (.min (.max (.var "a_tokens") (.lit 1)) (.lit 1048576))) <|
  .letU64 "den_a" (.satMul (.satAdd (.lit 1) (.min (.var "idle_a") (.lit 65536)))
                           (.min (.max (.var "a_mib") (.lit 1)) (.lit 65536))) <|
  .letU64 "num_b" (.satMul (.satAdd (.lit 1) (.min (.var "b_reuse") (.lit 1024)))
                           (.min (.max (.var "b_tokens") (.lit 1)) (.lit 1048576))) <|
  .letU64 "den_b" (.satMul (.satAdd (.lit 1) (.min (.var "idle_b") (.lit 65536)))
                           (.min (.max (.var "b_mib") (.lit 1)) (.lit 65536))) <|
  .letU64 "lhs" (.satMul (.var "num_a") (.var "den_b")) <|
  .letU64 "rhs" (.satMul (.var "num_b") (.var "den_a")) <|
  .ite (.and (.lt (.var "max_idle_age") (.var "idle_a")) (.le (.var "idle_b") (.var "max_idle_age")))
    (.lit true)
    (.ite (.and (.le (.var "idle_a") (.var "max_idle_age")) (.lt (.var "max_idle_age") (.var "idle_b")))
      (.lit false)
      (.ite (.lt (.var "lhs") (.var "rhs"))
        (.lit true)
        (.ite (.lt (.var "rhs") (.var "lhs"))
          (.lit false)
          (.ite (.lt (.var "a_last_tick") (.var "b_last_tick"))
            (.lit true)
            (.ite (.lt (.var "b_last_tick") (.var "a_last_tick"))
              (.lit false)
              (.ite (.lt (.var "a_tokens") (.var "b_tokens"))
                (.lit true)
                (.ite (.lt (.var "b_tokens") (.var "a_tokens"))
                  (.lit false)
                  (.lt (.var "a_session_id") (.var "b_session_id")))))))))

def irDiskVictimBetter1131Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "disk_victim_better_1131_ir"
    doc := "Exact #1131 overflow-free integer Value-Eviction victim comparator (anti-starvation tier + cross-multiplied reuse*tokens/(idle*mib) + deterministic tie-break)."
    params :=
      [ ("now_tick", .u64), ("max_idle_age", .u64)
      , ("a_reuse", .u64), ("a_tokens", .u64), ("a_mib", .u64), ("a_last_tick", .u64), ("a_session_id", .u64)
      , ("b_reuse", .u64), ("b_tokens", .u64), ("b_mib", .u64), ("b_last_tick", .u64), ("b_session_id", .u64) ]
    body := .retBool irDiskVictimBetter1131Expr }

def diskValueEvict1131Fns_base : List LeanSonic.Core.LowRustIR.FnDecl :=
  [ irDiskVictimBetter1131Fn ]

/-- **Theorem 5 (`ir_disk_victim_better_1131_exact`, Issue #1131 — Exact LowRustIR Parity)**:
    `disk_victim_better_1131_ir` is 100% bit-for-bit equivalent to `diskVictimBetter1131`
    with ZERO `u64` saturation across ALL inputs (`Nat` values). -/
theorem ir_disk_victim_better_1131_exact (nowTick maxIdleAge : Nat) (a b : DiskValueMeta1131) :
    let env : LeanSonic.Core.LowRustIR.Env :=
      { u64Val := fun s =>
          match s with
          | "now_tick" => nowTick | "max_idle_age" => maxIdleAge
          | "a_reuse" => a.reuseCount | "a_tokens" => a.tokenLen
          | "a_mib" => a.totalMib | "a_last_tick" => a.lastUsedTick | "a_session_id" => a.sessionId
          | "b_reuse" => b.reuseCount | "b_tokens" => b.tokenLen
          | "b_mib" => b.totalMib | "b_last_tick" => b.lastUsedTick | "b_session_id" => b.sessionId
          | _ => 0
        boolVal := fun _ => false }
    LeanSonic.Core.LowRustIR.evalBool env irDiskVictimBetter1131Expr =
      diskVictimBetter1131 nowTick maxIdleAge a b := by
  have h1 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 1 = 1 := by decide
  have h1024 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 1024 = 1024 := by decide
  have h65536 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 65536 = 65536 := by decide
  have h1M : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 1048576 = 1048576 := by decide
  have hAddR : ∀ x, LeanSonic.Core.HardwareAxioms.satAdd64 1 (Nat.min x 1024) = 1 + Nat.min x 1024 := by
    intro x
    unfold LeanSonic.Core.HardwareAxioms.satAdd64
    have hx : Nat.min x 1024 ≤ 1024 := Nat.min_le_right x 1024
    have hle : 1 + Nat.min x 1024 ≤ LeanSonic.Core.HardwareAxioms.u64MaxNat :=
      Nat.le_trans (by omega : 1 + Nat.min x 1024 ≤ 1025) (by decide)
    exact Nat.min_eq_right hle
  have hAddI : ∀ x, LeanSonic.Core.HardwareAxioms.satAdd64 1 (Nat.min x 65536) = 1 + Nat.min x 65536 := by
    intro x
    unfold LeanSonic.Core.HardwareAxioms.satAdd64
    have hx : Nat.min x 65536 ≤ 65536 := Nat.min_le_right x 65536
    have hle : 1 + Nat.min x 65536 ≤ LeanSonic.Core.HardwareAxioms.u64MaxNat :=
      Nat.le_trans (by omega : 1 + Nat.min x 65536 ≤ 65537) (by decide)
    exact Nat.min_eq_right hle
  have hMulNum : ∀ r t, LeanSonic.Core.HardwareAxioms.satMul64 (1 + Nat.min r 1024) (Nat.min (Nat.max t 1) 1048576) =
      diskValueNum1131 r t := by
    intro r t
    unfold LeanSonic.Core.HardwareAxioms.satMul64
    have hle : diskValueNum1131 r t ≤ LeanSonic.Core.HardwareAxioms.u64MaxNat :=
      Nat.le_trans (diskValueNum1131_pos_and_le r t).2 (by decide)
    exact Nat.min_eq_right hle
  have hMulDen : ∀ i m, LeanSonic.Core.HardwareAxioms.satMul64 (1 + Nat.min i 65536) (Nat.min (Nat.max m 1) 65536) =
      diskValueDen1131 i m := by
    intro i m
    unfold LeanSonic.Core.HardwareAxioms.satMul64
    have hle : diskValueDen1131 i m ≤ LeanSonic.Core.HardwareAxioms.u64MaxNat :=
      Nat.le_trans (diskValueDen1131_pos_and_le i m).2 (by decide)
    exact Nat.min_eq_right hle
  have hCrossAB : LeanSonic.Core.HardwareAxioms.satMul64
      (diskValueNum1131 a.reuseCount a.tokenLen)
      (diskValueDen1131 (nowTick - b.lastUsedTick) b.totalMib) =
      diskValueNum1131 a.reuseCount a.tokenLen * diskValueDen1131 (nowTick - b.lastUsedTick) b.totalMib :=
    Nat.min_eq_right (diskValueCross_le_u64 _ _ _ _)
  have hCrossBA : LeanSonic.Core.HardwareAxioms.satMul64
      (diskValueNum1131 b.reuseCount b.tokenLen)
      (diskValueDen1131 (nowTick - a.lastUsedTick) a.totalMib) =
      diskValueNum1131 b.reuseCount b.tokenLen * diskValueDen1131 (nowTick - a.lastUsedTick) a.totalMib :=
    Nat.min_eq_right (diskValueCross_le_u64 _ _ _ _)
  simp [irDiskVictimBetter1131Expr, diskVictimBetter1131,
    LeanSonic.Core.LowRustIR.evalBool, LeanSonic.Core.LowRustIR.evalU64,
    LeanSonic.Core.LowRustIR.Env.bindU64,
    h1, h1024, h65536, h1M, hAddR, hAddI, hMulNum, hMulDen, hCrossAB, hCrossBA,
    Nat.not_lt]

-- ============================================================================
-- Issues #1695 & #1670: Multi-Agent Shared-Preamble Non-Clobber (`Strata#12649`),
-- Pending NVMe Restore Pinning (`TensorFold#12672`), and Non-Blocking Multi-Slot
-- Disk-Park Restore Beside Active Decode Windows (`basalt#5410`)
-- ============================================================================

/-- Multi-agent turn-floor-guarded superseded-snapshot predicate (`#1695` / `Strata#12649`).
    Extends `isSupersededTailSnapshot966` with `eFirstUserTurnEnd` (`0` when no post-system user
    turn delimiter exists): `<= 25%` checkpoint-covered tail rewrites are permitted ONLY when
    `eFirstUserTurnEnd == 0` or `eFirstUserTurnEnd ≤ lcpLen` (the two conversations share at
    least the first user turn rather than diverging right after a shared `[system + tools]`
    preamble). Strict-prefix extensions (`eLen < cLen ∧ lcpLen == eLen`) remain superseded. -/
def isSupersededTailSnapshot1695
    (sameIdentity : Bool) (eLen cLen lcpLen eDeepestSharedCkpt : Nat)
    (cCoversSharedCkpt : Bool) (eFirstUserTurnEnd : Nat) : Bool :=
  isSupersededTailSnapshot966 sameIdentity eLen cLen lcpLen eDeepestSharedCkpt cCoversSharedCkpt &&
  ((decide (eLen < cLen) && decide (lcpLen = eLen)) ||
   decide (eFirstUserTurnEnd = 0) ||
   decide (eFirstUserTurnEnd ≤ lcpLen))

/-- **Theorem (`shared_system_preamble_diverging_agents_never_superseded_1695`, Issue #1695)**:
    Distinct agents sharing a long `[system + tools]` preamble (`>= 75%` of `eLen`) that diverge
    before `eFirstUserTurnEnd` (`lcpLen < eFirstUserTurnEnd` and `lcpLen < eLen`) MUST NEVER
    clobber each other's parked snapshots (`result = false`). -/
theorem shared_system_preamble_diverging_agents_never_superseded_1695
    (sameIdentity : Bool) (eLen cLen lcpLen eDeepestSharedCkpt : Nat)
    (cCoversSharedCkpt : Bool) (eFirstUserTurnEnd : Nat)
    (hUserPos : 0 < eFirstUserTurnEnd)
    (hDivBeforeUserEnd : lcpLen < eFirstUserTurnEnd)
    (hNotStrictPrefix : lcpLen < eLen) :
    isSupersededTailSnapshot1695 sameIdentity eLen cLen lcpLen eDeepestSharedCkpt
      cCoversSharedCkpt eFirstUserTurnEnd = false := by
  unfold isSupersededTailSnapshot1695
  have hNeLen : decide (lcpLen = eLen) = false := decide_eq_false (by omega)
  have hNeZero : decide (eFirstUserTurnEnd = 0) = false := decide_eq_false (by omega)
  have hNotLe : decide (eFirstUserTurnEnd ≤ lcpLen) = false := decide_eq_false (by omega)
  simp [hNeLen, hNeZero, hNotLe]

/-- **Theorem (`superseded_1695_zero_floor_and_same_session_preserved`, Issue #1695)**:
    `eFirstUserTurnEnd = 0` matches `isSupersededTailSnapshot966` identically, and conversations
    sharing the first user turn (`eFirstUserTurnEnd ≤ lcpLen`) preserve `#966` tail-rewrite reclaim. -/
theorem superseded_1695_zero_floor_and_same_session_preserved
    (sameIdentity : Bool) (eLen cLen lcpLen eDeepestSharedCkpt : Nat)
    (cCoversSharedCkpt : Bool) (eFirstUserTurnEnd : Nat)
    (hAfterFirstTurn : eFirstUserTurnEnd ≤ lcpLen) :
    isSupersededTailSnapshot1695 sameIdentity eLen cLen lcpLen eDeepestSharedCkpt
      cCoversSharedCkpt 0 =
      isSupersededTailSnapshot966 sameIdentity eLen cLen lcpLen eDeepestSharedCkpt
        cCoversSharedCkpt ∧
    isSupersededTailSnapshot1695 sameIdentity eLen cLen lcpLen eDeepestSharedCkpt
      cCoversSharedCkpt eFirstUserTurnEnd =
      isSupersededTailSnapshot966 sameIdentity eLen cLen lcpLen eDeepestSharedCkpt
        cCoversSharedCkpt := by
  constructor
  · simp [isSupersededTailSnapshot1695]
  · unfold isSupersededTailSnapshot1695
    have hLe : decide (eFirstUserTurnEnd ≤ lcpLen) = true := decide_eq_true hAfterFirstTurn
    simp [hLe]

/-- NVMe entry eviction/drop eligibility guard (`#1695` / `#1670`):
    an entry is evictable iff it is neither an active `#1617` delta base nor pinned for an
    admission-time (`#1695`) or background-worker (`#1670`) restore. -/
def nvmeEntryEvictable1695 (isDeltaBase isPinnedForRestore : Bool) : Bool :=
  !isDeltaBase && !isPinnedForRestore

/-- **Theorem (`pinned_restore_target_never_evicted_1695`, Issue #1695 / #1670)**:
    Any entry pinned as a pending/async restore target or delta base cannot be evicted or unlinked. -/
theorem pinned_restore_target_never_evicted_1695 (b : Bool) :
    nvmeEntryEvictable1695 b true = false ∧
    nvmeEntryEvictable1695 true b = false ∧
    nvmeEntryEvictable1695 false false = true := by
  cases b <;> decide

/-- Scheduler policy deciding whether to offload an NVMe disk-park restore to the background
    reader thread (`#1670` / `basalt#5410`):
    - `activeSlots == 0` (`C = 1` solo): returns `false` (`0%` solo latency overhead).
    - `activeSlots ≥ 1` with `diskEnabled ∧ preferDisk`: returns `true` so active decode windows
      keep stepping unimpeded while `.evict.bin` reads + SHA-256 run off-thread. -/
def shouldOffloadDiskRestoreAsync1670
    (activeSlots : Nat) (diskEnabled preferDisk : Bool) : Bool :=
  diskEnabled && preferDisk && decide (0 < activeSlots)

/-- **Theorem (`solo_vs_multislot_async_disk_restore_1670`, Issue #1670)**:
    Solo (`activeSlots = 0`) never offloads, whereas `activeSlots ≥ 1` offloads iff `diskEnabled`
    and `preferDisk` hold. -/
theorem solo_vs_multislot_async_disk_restore_1670
    (activeSlots : Nat) (diskEnabled preferDisk : Bool) (hActive : 0 < activeSlots) :
    shouldOffloadDiskRestoreAsync1670 0 diskEnabled preferDisk = false ∧
    shouldOffloadDiskRestoreAsync1670 activeSlots diskEnabled preferDisk =
      (diskEnabled && preferDisk) := by
  constructor
  · simp [shouldOffloadDiskRestoreAsync1670]
  · unfold shouldOffloadDiskRestoreAsync1670
    have hPos : decide (0 < activeSlots) = true := decide_eq_true hActive
    simp [hPos]

/-- Host-RAM admission budget predicate accounting for in-flight background NVMe restore payload
    holdback (`#1670`). Prevents a finishing GPU slot from parking into the host RAM headroom
    reserved for an in-flight background disk restore. -/
def parkBudgetFitsWithAsyncHoldback1670
    (usedBytes asyncHoldbackBytes candidateBytes budgetBytes : Nat) : Bool :=
  decide (usedBytes + asyncHoldbackBytes + candidateBytes ≤ budgetBytes)

/-- **Theorem (`async_holdback_budget_conservation_1670`, Issue #1670)**:
    Admitting a park of `candidateBytes` under `asyncHoldbackBytes` guarantees combined RAM
    residency stays `≤ budgetBytes`, and releasing `asyncHoldbackBytes` on completion/cancel/error
    restores exact headroom with zero leaks. -/
theorem async_holdback_budget_conservation_1670
    (usedBytes asyncHoldbackBytes candidateBytes budgetBytes : Nat)
    (hFit : parkBudgetFitsWithAsyncHoldback1670
      usedBytes asyncHoldbackBytes candidateBytes budgetBytes = true) :
    usedBytes + asyncHoldbackBytes + candidateBytes ≤ budgetBytes ∧
    (usedBytes + asyncHoldbackBytes) - asyncHoldbackBytes = usedBytes := by
  unfold parkBudgetFitsWithAsyncHoldback1670 at hFit
  have hLe : usedBytes + asyncHoldbackBytes + candidateBytes ≤ budgetBytes :=
    of_decide_eq_true hFit
  omega

def irIsSupersededTailSnapshot1695Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  let eLen := LeanSonic.Core.LowRustIR.U64Expr.var "e_len"
  let cLen := LeanSonic.Core.LowRustIR.U64Expr.var "c_len"
  let lcp := LeanSonic.Core.LowRustIR.U64Expr.var "lcp_len"
  let firstUserEnd := LeanSonic.Core.LowRustIR.U64Expr.var "e_first_user_turn_end"
  .and irIsSupersededTailSnapshot966Expr
    (.or (.and (.lt eLen cLen) (.eq lcp eLen))
      (.or (.eq firstUserEnd (.lit 0)) (.le firstUserEnd lcp)))

def irIsSupersededTailSnapshot1695Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "is_superseded_tail_snapshot_1695_ir"
    doc := "Lean #1695 LowRustIR: multi-agent shared-preamble-safe superseded-snapshot predicate."
    params :=
      [ ("same_identity", .bool)
      , ("e_len", .u64)
      , ("c_len", .u64)
      , ("lcp_len", .u64)
      , ("e_deepest_shared_ckpt", .u64)
      , ("c_covers_shared_ckpt", .bool)
      , ("e_first_user_turn_end", .u64)
      ]
    body := .retBool irIsSupersededTailSnapshot1695Expr }

def irNvmeEntryEvictable1695Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .and (.not (.var "is_delta_base")) (.not (.var "is_pinned_for_restore"))

def irNvmeEntryEvictable1695Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "nvme_entry_evictable_1695_ir"
    doc := "Lean #1695/#1670 LowRustIR: NVMe entry eviction guard protecting delta bases and pinned pending/async restore targets."
    params := [ ("is_delta_base", .bool), ("is_pinned_for_restore", .bool) ]
    body := .retBool irNvmeEntryEvictable1695Expr }

def irShouldOffloadDiskRestoreAsync1670Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .and (.and (.var "disk_enabled") (.var "prefer_disk"))
       (.lt (.lit 0) (.var "active_slots"))

def irShouldOffloadDiskRestoreAsync1670Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "should_offload_disk_restore_async_1670_ir"
    doc := "Lean #1670 LowRustIR: offloads NVMe disk-park reads off-thread iff >= 1 active decode slot is running."
    params := [ ("active_slots", .u64), ("disk_enabled", .bool), ("prefer_disk", .bool) ]
    body := .retBool irShouldOffloadDiskRestoreAsync1670Expr }

def irParkBudgetFitsWithAsyncHoldback1670Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .and (.le (.var "used_bytes") (.var "budget_bytes"))
    (.and (.le (.var "async_holdback_bytes")
               (.satSub (.var "budget_bytes") (.var "used_bytes")))
          (.le (.var "candidate_bytes")
               (.satSub (.satSub (.var "budget_bytes") (.var "used_bytes"))
                        (.var "async_holdback_bytes"))))

def irParkBudgetFitsWithAsyncHoldback1670Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "park_budget_fits_with_async_holdback_1670_ir"
    doc := "Lean #1670 LowRustIR: overflow-free host-RAM park budget check reserving in-flight async NVMe restore bytes."
    params :=
      [ ("used_bytes", .u64)
      , ("async_holdback_bytes", .u64)
      , ("candidate_bytes", .u64)
      , ("budget_bytes", .u64)
      ]
    body := .retBool irParkBudgetFitsWithAsyncHoldback1670Expr }

/-- **Universal Equivalence (`ir_superseded_and_evictable_1695_exact`, Issue #1695)**:
    `is_superseded_tail_snapshot_1695_ir` and `nvme_entry_evictable_1695_ir` evaluate identically
    to their Lean 4 specifications across ALL inputs. -/
theorem ir_superseded_and_evictable_1695_exact
    (sameIdentity cCovers isDelta isPinned : Bool)
    (eLen cLen lcpLen ckpt firstUserEnd : Nat) :
    let env1 : LeanSonic.Core.LowRustIR.Env :=
      { u64Val := fun s =>
          if s == "e_len" then eLen
          else if s == "c_len" then cLen
          else if s == "lcp_len" then lcpLen
          else if s == "e_deepest_shared_ckpt" then ckpt
          else if s == "e_first_user_turn_end" then firstUserEnd
          else 0
        boolVal := fun s =>
          if s == "same_identity" then sameIdentity
          else if s == "c_covers_shared_ckpt" then cCovers
          else false }
    let env2 : LeanSonic.Core.LowRustIR.Env :=
      { u64Val := fun _ => 0
        boolVal := fun s =>
          if s == "is_delta_base" then isDelta
          else if s == "is_pinned_for_restore" then isPinned
          else false }
    LeanSonic.Core.LowRustIR.evalBool env1 irIsSupersededTailSnapshot1695Expr =
      isSupersededTailSnapshot1695 sameIdentity eLen cLen lcpLen ckpt cCovers firstUserEnd ∧
    LeanSonic.Core.LowRustIR.evalBool env2 irNvmeEntryEvictable1695Expr =
      nvmeEntryEvictable1695 isDelta isPinned := by
  intro env1 env2
  have hMin0 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 0 = 0 := by decide
  have h966 :
      LeanSonic.Core.LowRustIR.evalBool env1 irIsSupersededTailSnapshot966Expr =
        isSupersededTailSnapshot966 sameIdentity eLen cLen lcpLen ckpt cCovers := by
    simp only [env1, irIsSupersededTailSnapshot966Expr, isSupersededTailSnapshot966,
      LeanSonic.Core.LowRustIR.evalBool, LeanSonic.Core.LowRustIR.evalU64,
      LeanSonic.Core.LowRustIR.Env.bindU64, LeanSonic.Core.HardwareAxioms.u64MaxNat, gt_iff_lt]
    have hPow2 : (2 : Nat) ^ 2 = 4 := by decide
    have hMin0' : Nat.min (2 ^ 64 - 1) 0 = 0 := by decide
    simp only [hPow2, hMin0', beq_self_eq_true, ↓reduceIte, Bool.or_assoc, Bool.and_assoc]
    rfl
  refine ⟨?_, ?_⟩
  · dsimp only [irIsSupersededTailSnapshot1695Expr, isSupersededTailSnapshot1695,
      LeanSonic.Core.LowRustIR.evalBool]
    rw [h966]
    congr 1
    by_cases hLt : eLen < cLen <;> by_cases hEq : lcpLen = eLen <;>
      by_cases hZ : firstUserEnd = 0 <;> by_cases hLe : firstUserEnd ≤ lcpLen <;>
      simp [env1, LeanSonic.Core.LowRustIR.evalU64, hMin0, hLt, hEq, hZ, hLe]
  · cases isDelta <;> cases isPinned <;> rfl

/-- **Universal Equivalence (`ir_async_disk_restore_1670_exact`, Issue #1670)**:
    `should_offload_disk_restore_async_1670_ir` and `park_budget_fits_with_async_holdback_1670_ir`
    evaluate identically to their Lean 4 specifications across ALL inputs. -/
theorem ir_async_disk_restore_1670_exact
    (diskEnabled preferDisk : Bool) (activeSlots used hold cand budget : Nat) :
    let env : LeanSonic.Core.LowRustIR.Env :=
      { u64Val := fun s =>
          if s == "active_slots" then activeSlots
          else if s == "used_bytes" then used
          else if s == "async_holdback_bytes" then hold
          else if s == "candidate_bytes" then cand
          else if s == "budget_bytes" then budget
          else 0
        boolVal := fun s =>
          if s == "disk_enabled" then diskEnabled
          else if s == "prefer_disk" then preferDisk
          else false }
    LeanSonic.Core.LowRustIR.evalBool env irShouldOffloadDiskRestoreAsync1670Expr =
      shouldOffloadDiskRestoreAsync1670 activeSlots diskEnabled preferDisk ∧
    LeanSonic.Core.LowRustIR.evalBool env irParkBudgetFitsWithAsyncHoldback1670Expr =
      parkBudgetFitsWithAsyncHoldback1670 used hold cand budget := by
  intro env
  have hMin0 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 0 = 0 := by decide
  refine ⟨?_, ?_⟩
  · cases diskEnabled <;> cases preferDisk <;>
      simp [env, irShouldOffloadDiskRestoreAsync1670Expr, shouldOffloadDiskRestoreAsync1670,
        LeanSonic.Core.LowRustIR.evalBool, LeanSonic.Core.LowRustIR.evalU64, hMin0]
  · simp only [env, irParkBudgetFitsWithAsyncHoldback1670Expr, parkBudgetFitsWithAsyncHoldback1670,
      LeanSonic.Core.LowRustIR.evalBool, LeanSonic.Core.LowRustIR.evalU64]
    by_cases hFit : used + hold + cand ≤ budget
    · have h1 : decide (used ≤ budget) = true := decide_eq_true (by omega)
      have h2 : decide (hold ≤ budget - used) = true := decide_eq_true (by omega)
      have h3 : decide (cand ≤ budget - used - hold) = true := decide_eq_true (by omega)
      simp [h1, h2, h3, decide_eq_true hFit]
    · rw [decide_eq_false hFit]
      by_cases h1 : used ≤ budget <;> by_cases h2 : hold ≤ budget - used
      · have h3 : decide (cand ≤ budget - used - hold) = false := decide_eq_false (by omega)
        simp [decide_eq_true h1, decide_eq_true h2, h3]
      · simp [decide_eq_true h1, decide_eq_false h2]
      · simp [decide_eq_false h1]
      · simp [decide_eq_false h1]

def diskValueEvict1131Fns : List LeanSonic.Core.LowRustIR.FnDecl :=
  diskValueEvict1131Fns_base ++
  [ irIsSupersededTailSnapshot1695Fn
  , irNvmeEntryEvictable1695Fn
  , irShouldOffloadDiskRestoreAsync1670Fn
  , irParkBudgetFitsWithAsyncHoldback1670Fn
  ]

end LeanSonic.Proofs
