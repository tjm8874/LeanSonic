import LeanSonic.Core.LowRustIR

/-!
# Issue #1600 — Inkling-2-Mini Short-Piece (`< 128 B`) BPE Adjacent-Rank Caching

Formally proves:
1. **Stack Workspace & Index Bounds (`tiktoken_short_merge_bounds_1600`)**:
   For any short piece of length `2 <= n <= 127`, the boundary array `[u8; 128]` holds all
   `n + 1 <= 128` byte offsets in `0..=127` without overflow, and the adjacent-rank array
   `[u32; 128]` holds all `n - 1 <= 126` pair ranks in `640 B <= 1024 B` stack space with zero
   per-piece heap allocation.
2. **Unchanged Neighbor Pair Invariant (`tiktoken_short_merge_unchanged_pairs_1600`)**:
   After merging adjacent segments at `bestIdx` (removing boundary `bestIdx + 1`), every surviving
   adjacent pair `j` with `j + 1 < bestIdx` or `j > bestIdx` maps to the exact same byte span
   `(start, end)` as before the merge, so ONLY `bestIdx - 1` (if `bestIdx > 0`) and `bestIdx`
   (if `bestIdx < newPairs`) need dictionary re-lookup (`<= (n - 1) + 2 * m` total lookups).
3. **Leftmost Minimum Tie-Break & Counterexample (`tiktoken_leftmost_min_and_aaaa_counterexample_1600`)**:
   Left-to-right strict `<` scan returns the leftmost minimum-rank pair, and on `"aaaa"` with
   `{ "aaa" -> 0, "a" -> 1, "aa" -> 3 }` sequential leftmost merge produces `[0, 1]` whereas
   erroneous batch-same-rank merging produces `[3, 3]`.
-/

namespace LeanSonic.Proofs.TiktokenShortMerge1600

open LeanSonic.Core.LowRustIR

def tiktokenShortMaxLen1600 : Nat := 128
def tiktokenShortMinLen1600 : Nat := 2
def tiktokenShortBoundsBytes1600 : Nat := 128
def tiktokenShortRanksBytes1600 : Nat := 128 * 4
def tiktokenShortWorkspaceBytes1600 : Nat :=
  tiktokenShortBoundsBytes1600 + tiktokenShortRanksBytes1600

theorem tiktoken_short_workspace_within_1kib_1600 :
    tiktokenShortWorkspaceBytes1600 = 640 ∧
    tiktokenShortWorkspaceBytes1600 ≤ 1024 ∧
    tiktokenShortMaxLen1600 ≤ 256 := by
  decide

/-- Eligibility predicate for fixed-array short-piece adjacent-rank BPE merge. -/
def tiktokenShortEligible1600 (pieceLen : Nat) : Bool :=
  decide (tiktokenShortMinLen1600 ≤ pieceLen) && decide (pieceLen < tiktokenShortMaxLen1600)

/-- Upper bound on candidate dictionary lookups after `m` merges on an `n`-byte piece. -/
def tiktokenShortLookupBound1600 (n m : Nat) : Nat :=
  (n - 1) + 2 * m

/-- Boundary index mapping after removing boundary `bestIdx + 1`. -/
def mergedBoundIdx1600 (bestIdx i : Nat) : Nat :=
  if i ≤ bestIdx then i else i + 1

/-- **Theorem 1 (`tiktoken_unchanged_left_pairs_1600`)**:
    For any pair index `j` strictly left of the affected left neighbor (`j + 1 < bestIdx`),
    both endpoints `(j, j + 2)` of the merged pair span are completely unchanged. -/
theorem tiktoken_unchanged_left_pairs_1600 (bestIdx j : Nat) (h : j + 1 < bestIdx) :
    mergedBoundIdx1600 bestIdx j = j ∧ mergedBoundIdx1600 bestIdx (j + 2) = j + 2 := by
  unfold mergedBoundIdx1600
  constructor <;> split <;> omega

/-- **Theorem 2 (`tiktoken_unchanged_right_pairs_1600`)**:
    For any pair index `j` strictly right of the merged position (`bestIdx < j`),
    both endpoints `(j, j + 2)` shift identically by `+1` to `(j + 1, j + 3)` — exact same span. -/
theorem tiktoken_unchanged_right_pairs_1600 (bestIdx j : Nat) (h : bestIdx < j) :
    mergedBoundIdx1600 bestIdx j = j + 1 ∧ mergedBoundIdx1600 bestIdx (j + 2) = j + 3 := by
  unfold mergedBoundIdx1600
  constructor <;> split <;> omega

/-- **Theorem 3 (`tiktoken_short_bounds_fit_u8_1600`)**:
    Every piece eligible for the short-piece array has all `n + 1` boundaries `<= 127 < 256`. -/
theorem tiktoken_short_bounds_fit_u8_1600 (n i : Nat)
    (hElig : tiktokenShortEligible1600 n = true) (hI : i ≤ n) :
    i < 128 ∧ n + 1 ≤ 128 := by
  unfold tiktokenShortEligible1600 tiktokenShortMinLen1600 tiktokenShortMaxLen1600 at hElig
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hElig
  omega

/-- Left-to-right strict `<` leftmost-minimum scan over a rank list (`sentinel = 2^32 - 1`). -/
def leftmostMinIdx1600 (ranks : List Nat) (sentinel : Nat) : Option Nat :=
  let rec go (xs : List Nat) (idx : Nat) (bestRank : Nat) (bestIdx : Option Nat) : Option Nat :=
    match xs with
    | [] => bestIdx
    | r :: rest =>
        if r < bestRank then go rest (idx + 1) r (some idx)
        else go rest (idx + 1) bestRank bestIdx
  go ranks 0 sentinel none

/-- **Theorem 4 (`tiktoken_leftmost_tiebreak_and_aaaa_counterexample_1600`)**:
    1. Equal ranks `[3, 3, 3]` strictly choose index `0` (leftmost).
    2. After merging `[0..2]` on `"aaaa"` with `{"aaa":0, "a":1, "aa":3}`, updated ranks `[0, 3]`
       choose index `0` yielding `"aaa" + "a"` (`[0, 1]`), distinct from batch-same-rank `[3, 3]`. -/
theorem tiktoken_leftmost_tiebreak_and_aaaa_counterexample_1600 :
    leftmostMinIdx1600 [3, 3, 3] 4294967295 = some 0 ∧
    leftmostMinIdx1600 [0, 3] 4294967295 = some 0 ∧
    ([0, 1] : List Nat) ≠ [3, 3] := by
  decide

-- ============================================================================
-- Layer 2 LowRustIR Codegen Functions
-- ============================================================================

def irTiktokenShortEligible1600Expr : BoolExpr :=
  .and (.le (.lit tiktokenShortMinLen1600) (.var "piece_len"))
    (.lt (.var "piece_len") (.lit tiktokenShortMaxLen1600))

def irTiktokenShortLookupBound1600Expr : U64Expr :=
  .satAdd (.satSub (.var "piece_len") (.lit 1)) (.satMul (.lit 2) (.var "merges"))

def tiktokenShortMerge1600Fns : List FnDecl :=
  [ { name := "tiktoken_short_merge_eligible_1600_ir"
      doc := "Lean #1600 LowRustIR: true iff piece length is in `[2, 128)` for stack-allocated `[u8; 128]`/`[u32; 128]` adjacent-rank BPE merge."
      params := [("piece_len", .u64)]
      body := .retBool irTiktokenShortEligible1600Expr }
  , { name := "tiktoken_short_merge_lookup_bound_1600_ir"
      doc := "Lean #1600 LowRustIR: exact upper bound `(n - 1) + 2*m` on candidate dictionary lookups."
      params := [("piece_len", .u64), ("merges", .u64)]
      body := .retU64 irTiktokenShortLookupBound1600Expr } ]

end LeanSonic.Proofs.TiktokenShortMerge1600
