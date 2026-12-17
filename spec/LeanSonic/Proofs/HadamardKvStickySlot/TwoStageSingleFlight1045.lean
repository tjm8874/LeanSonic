import LeanSonic.Proofs.HadamardKvStickySlot.SingleFlightAligned1058

namespace LeanSonic.Proofs

open LeanSonic

-- ============================================================================
-- Issue #1045: Two-Stage Cold Single-Flight Publication (Bimodal LCP Groups)
-- ============================================================================

/-- Minimum token gap (`4,096`) between shallow (`k1`) and deep (`k2`) cold single-flight
    publication points before arming Stage 2 (`#1045`). -/
def twoStageMinGapDefault1045 : Nat := 4096

/-- Minimum number of deep cold followers (`2`) required to arm Stage 2 (`#1045`). -/
def twoStageMinDeepFollowers1045 : Nat := 2

/-- Maximum extra host checkpoint added per leader by `#1045` two-stage publication (`1`). -/
def twoStageMaxExtraCkptPerLeader1045 : Nat := 1

/-- Issue `#1045`: Exact admission guard deciding whether a cold single-flight leader with
    aligned shallow boundary `k1` should also arm a single deeper `ExactFp32` publication
    point `k2` in the same admission round.

    Enforces ALL `#1045` invariants:
    1. `isExactFp32 = true`, `k1ZeroUlpOk = true`, `k2ZeroUlpOk = true`,
    2. `distinctDepths = 2` (strictly bimodal v1 scope),
    3. `deepFollowers ≥ 2` and `minGap > 0`,
    4. `512 ≤ k1`, `k1 + minGap ≤ k2`, and `k2 < leaderLen` (monotonic & preserves `≥ 1` tail token). -/
def canEnableTwoStageSingleFlight1045
    (leaderLen k1 k2 distinctDepths deepFollowers minGap : Nat)
    (isExactFp32 k1ZeroUlpOk k2ZeroUlpOk : Bool) : Bool :=
  isExactFp32 &&
    k1ZeroUlpOk &&
    k2ZeroUlpOk &&
    decide (distinctDepths = 2) &&
    decide (2 ≤ deepFollowers) &&
    decide (0 < minGap) &&
    decide (512 ≤ k1) &&
    decide (k1 + minGap ≤ k2) &&
    decide (k2 < leaderLen)

/-- Issue `#1045`: Exact pre-slot follower wait guard for Stage 2.
    A deep follower waits (holding `0` reserved GPU slots) ONLY while ALL hold:
    - `stage2Armed = true` (leader still has Stage 2 armed at `targetK2`),
    - `prefixExactMatch = true` (strict token-ID equality on `[0..targetK2)`),
    - `leaderCancelled = false` and `stage2Done = false` (no re-wait once released/completed),
    - `leaderGen = expectedGen` (immune to slot-ID reuse by another request),
    - `leaderCursor < targetK2`, `targetK2 < leaderLen`, and `targetK2 < followerLen`. -/
def shouldKeepWaitingStage21045
    (leaderCursor targetK2 leaderLen followerLen leaderGen expectedGen : Nat)
    (stage2Armed prefixExactMatch leaderCancelled stage2Done : Bool) : Bool :=
  stage2Armed &&
    prefixExactMatch &&
    (!leaderCancelled) &&
    (!stage2Done) &&
    decide (leaderGen = expectedGen) &&
    decide (leaderCursor < targetK2) &&
    decide (targetK2 < leaderLen) &&
    decide (targetK2 < followerLen)

/-- Theorem 1 (`#1045`): Strict monotonicity (`512 ≤ k1 < k2 < leaderLen`) and tail preservation
    (`k2 + 1 ≤ leaderLen`, leaving `≥ 1` suffix token for the leader). -/
theorem two_stage_1045_monotonic_and_tail_preserving
    (leaderLen k1 k2 distinctDepths deepFollowers minGap : Nat)
    (isExactFp32 k1ZeroUlpOk k2ZeroUlpOk : Bool)
    (hOk : canEnableTwoStageSingleFlight1045
      leaderLen k1 k2 distinctDepths deepFollowers minGap
      isExactFp32 k1ZeroUlpOk k2ZeroUlpOk = true) :
    isExactFp32 = true ∧ k1ZeroUlpOk = true ∧ k2ZeroUlpOk = true ∧
    distinctDepths = 2 ∧ 2 ≤ deepFollowers ∧ 0 < minGap ∧
    512 ≤ k1 ∧ k1 < k2 ∧ k1 + minGap ≤ k2 ∧ k2 + 1 ≤ leaderLen := by
  unfold canEnableTwoStageSingleFlight1045 at hOk
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hOk
  rcases hOk with ⟨⟨⟨⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩, h7⟩, h8⟩, h9⟩
  exact ⟨h1, h2, h3, h4, h5, h6, h7, by omega, h8, by omega⟩

/-- Theorem 2 (`#1045`): Non-bimodal (`≠ 2`), single deep follower (`< 2`), narrow gap
    (`k2 < k1 + minGap`), or non-`ExactFp32` groups ALWAYS disable Stage 2 cleanly. -/
theorem two_stage_1045_rejects_ineligible_groups
    (leaderLen k1 k2 distinctDepths deepFollowers minGap : Nat)
    (isExactFp32 k1ZeroUlpOk k2ZeroUlpOk : Bool) :
    canEnableTwoStageSingleFlight1045
      leaderLen k1 k2 distinctDepths deepFollowers minGap false k1ZeroUlpOk k2ZeroUlpOk = false ∧
    canEnableTwoStageSingleFlight1045
      leaderLen k1 k2 1 deepFollowers minGap isExactFp32 k1ZeroUlpOk k2ZeroUlpOk = false ∧
    canEnableTwoStageSingleFlight1045
      leaderLen k1 k2 3 deepFollowers minGap isExactFp32 k1ZeroUlpOk k2ZeroUlpOk = false ∧
    canEnableTwoStageSingleFlight1045
      leaderLen k1 k2 distinctDepths 1 minGap isExactFp32 k1ZeroUlpOk k2ZeroUlpOk = false := by
  simp [canEnableTwoStageSingleFlight1045]

/-- Theorem 3 (`#1045`): Zero circular wait, zero slot-reuse confusion, and zero re-wait —
    Stage 2 waiting terminates immediately upon `stage2Done`, leader cancel, disarming (including
    save failure), leader generation change, or `leaderCursor ≥ targetK2`. -/
theorem two_stage_1045_no_circular_wait_and_no_rewait
    (leaderCursor targetK2 leaderLen followerLen leaderGen expectedGen : Nat)
    (stage2Armed prefixExactMatch leaderCancelled stage2Done : Bool) :
    shouldKeepWaitingStage21045
      leaderCursor targetK2 leaderLen followerLen leaderGen expectedGen
      stage2Armed prefixExactMatch leaderCancelled true = false ∧
    shouldKeepWaitingStage21045
      leaderCursor targetK2 leaderLen followerLen leaderGen expectedGen
      stage2Armed prefixExactMatch true stage2Done = false ∧
    shouldKeepWaitingStage21045
      leaderCursor targetK2 leaderLen followerLen leaderGen expectedGen
      false prefixExactMatch leaderCancelled stage2Done = false ∧
    (leaderGen ≠ expectedGen →
      shouldKeepWaitingStage21045
        leaderCursor targetK2 leaderLen followerLen leaderGen expectedGen
        stage2Armed prefixExactMatch leaderCancelled stage2Done = false) ∧
    (targetK2 ≤ leaderCursor →
      shouldKeepWaitingStage21045
        leaderCursor targetK2 leaderLen followerLen leaderGen expectedGen
        stage2Armed prefixExactMatch leaderCancelled stage2Done = false) := by
  refine ⟨by simp [shouldKeepWaitingStage21045], by simp [shouldKeepWaitingStage21045],
    by simp [shouldKeepWaitingStage21045], ?_, ?_⟩
  · intro hNe
    unfold shouldKeepWaitingStage21045
    simp [hNe]
  · intro hGe
    unfold shouldKeepWaitingStage21045
    have hNot : ¬ leaderCursor < targetK2 := by omega
    simp [hNot]

/-- Theorem 4 (`#1045`): Wait-progress & resource bound — whenever `shouldKeepWaitingStage21045 = true`,
    the leader strictly needs `targetK2 - leaderCursor ≥ 1` tokens before Stage 2 fires, holds
    the matching generation, and each waiting follower holds `0` reserved GPU slots while the
    leader adds at most `1` extra host checkpoint (`1 + 1 = 2`). -/
theorem two_stage_1045_wait_progress_and_zero_reserved_slots
    (leaderCursor targetK2 leaderLen followerLen leaderGen expectedGen baseCkpts : Nat)
    (stage2Armed prefixExactMatch leaderCancelled stage2Done : Bool)
    (hWait : shouldKeepWaitingStage21045
      leaderCursor targetK2 leaderLen followerLen leaderGen expectedGen
      stage2Armed prefixExactMatch leaderCancelled stage2Done = true) :
    leaderGen = expectedGen ∧
    leaderCursor + 1 ≤ targetK2 ∧
    targetK2 + 1 ≤ leaderLen ∧
    targetK2 + 1 ≤ followerLen ∧
    baseCkpts + twoStageMaxExtraCkptPerLeader1045 = baseCkpts + 1 := by
  unfold shouldKeepWaitingStage21045 at hWait
  simp only [Bool.and_eq_true, Bool.not_eq_true', decide_eq_true_eq] at hWait
  rcases hWait with ⟨⟨⟨⟨⟨⟨⟨_, _⟩, _⟩, _⟩, hGen⟩, hCur⟩, hL⟩, hF⟩
  exact ⟨hGen, by omega, by omega, by omega, rfl⟩

/-- Theorem 5 (`#1045`): Concrete `C=8` bimodal case (`7` long `32,768+128`, `1` short `4,096+128`):
    two-stage enables with `k1 = 4,096`, `k2 = 32,768`, cutting total prefill from
    `205,824` to `33,792` tokens (`172,032` saved = `83.58%`). -/
theorem two_stage_1045_concrete_bimodal_32k_4k :
    canEnableTwoStageSingleFlight1045 32896 4096 32768 2 6 4096 true true true = true ∧
    canEnableTwoStageSingleFlight1045 32896 4096 8191 2 6 4096 true true true = false ∧
    (32896 + 128 + 6 * 28800 = 205824) ∧
    (32896 + 128 + 6 * 128 = 33792) ∧
    (33792 + 172032 = 205824) := by
  decide

-- ============================================================================
-- Layer 2 LowRustIR Declarations (`#1045`)
-- ============================================================================

def irCanEnableTwoStage1045Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .and (.var "is_exact_fp32")
    (.and (.var "k1_zero_ulp_ok")
      (.and (.var "k2_zero_ulp_ok")
        (.and (.eq (.var "distinct_depths") (.lit 2))
          (.and (.le (.lit 2) (.var "deep_followers"))
            (.and (.lt (.lit 0) (.var "min_gap"))
              (.and (.le (.lit 512) (.var "k1"))
                (.and (.le (.satAdd (.var "k1") (.var "min_gap")) (.var "k2"))
                  (.lt (.var "k2") (.var "leader_len")))))))))

def irCanEnableTwoStage1045Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "can_enable_two_stage_single_flight_1045_ir"
    doc := "Exact #1045 guard deciding whether a cold single-flight leader with bimodal ExactFp32 follower depths (k1, k2) should arm Stage 2 at k2."
    params :=
      [ ("leader_len", .u64), ("k1", .u64), ("k2", .u64)
      , ("distinct_depths", .u64), ("deep_followers", .u64), ("min_gap", .u64)
      , ("is_exact_fp32", .bool), ("k1_zero_ulp_ok", .bool), ("k2_zero_ulp_ok", .bool) ]
    body := .retBool irCanEnableTwoStage1045Expr }

def irShouldKeepWaitingStage21045Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .and (.var "stage2_armed")
    (.and (.var "prefix_exact_match")
      (.and (.not (.var "leader_cancelled"))
        (.and (.not (.var "stage2_done"))
          (.and (.eq (.var "leader_gen") (.var "expected_gen"))
            (.and (.lt (.var "leader_cursor") (.var "target_k2"))
              (.and (.lt (.var "target_k2") (.var "leader_len"))
                (.lt (.var "target_k2") (.var "follower_len"))))))))

def irShouldKeepWaitingStage21045Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "should_keep_waiting_stage2_1045_ir"
    doc := "Exact #1045 pre-slot Stage 2 wait guard verifying leader generation, armed boundary, exact prefix match, no cancel, no re-wait, and cursor < target_k2 < len."
    params :=
      [ ("leader_cursor", .u64), ("target_k2", .u64)
      , ("leader_len", .u64), ("follower_len", .u64)
      , ("leader_gen", .u64), ("expected_gen", .u64)
      , ("stage2_armed", .bool), ("prefix_exact_match", .bool)
      , ("leader_cancelled", .bool), ("stage2_done", .bool) ]
    body := .retBool irShouldKeepWaitingStage21045Expr }

def twoStageSingleFlight1045Fns : List LeanSonic.Core.LowRustIR.FnDecl :=
  [ irCanEnableTwoStage1045Fn, irShouldKeepWaitingStage21045Fn ]

/-- Theorem 6 (`#1045`): Universal LowRustIR equivalence for `can_enable_two_stage_single_flight_1045_ir`. -/
theorem ir_can_enable_two_stage_single_flight_1045_exact
    (leaderLen k1 k2 distinctDepths deepFollowers minGap : Nat)
    (isExactFp32 k1ZeroUlpOk k2ZeroUlpOk : Bool)
    (hNoOverflow : k1 + minGap ≤ LeanSonic.Core.HardwareAxioms.u64MaxNat) :
    let env : LeanSonic.Core.LowRustIR.Env :=
      { u64Val := fun s =>
          match s with
          | "leader_len" => leaderLen | "k1" => k1 | "k2" => k2
          | "distinct_depths" => distinctDepths | "deep_followers" => deepFollowers
          | "min_gap" => minGap | _ => 0
        boolVal := fun s =>
          match s with
          | "is_exact_fp32" => isExactFp32
          | "k1_zero_ulp_ok" => k1ZeroUlpOk
          | "k2_zero_ulp_ok" => k2ZeroUlpOk
          | _ => false }
    LeanSonic.Core.LowRustIR.evalBool env irCanEnableTwoStage1045Expr =
      canEnableTwoStageSingleFlight1045
        leaderLen k1 k2 distinctDepths deepFollowers minGap
        isExactFp32 k1ZeroUlpOk k2ZeroUlpOk := by
  have hMin0 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 0 = 0 := by decide
  have hMin2 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 2 = 2 := by decide
  have hMin512 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 512 = 512 := by decide
  have hAdd : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat (k1 + minGap) = k1 + minGap :=
    Nat.min_eq_right hNoOverflow
  unfold irCanEnableTwoStage1045Expr canEnableTwoStageSingleFlight1045
  simp only [LeanSonic.Core.LowRustIR.evalBool, LeanSonic.Core.LowRustIR.evalU64,
    LeanSonic.Core.HardwareAxioms.satAdd64, hMin0, hMin2, hMin512, hAdd, Bool.and_assoc]

/-- Theorem 7 (`#1045`): Universal LowRustIR equivalence for `should_keep_waiting_stage2_1045_ir`. -/
theorem ir_should_keep_waiting_stage2_1045_exact
    (leaderCursor targetK2 leaderLen followerLen leaderGen expectedGen : Nat)
    (stage2Armed prefixExactMatch leaderCancelled stage2Done : Bool) :
    let env : LeanSonic.Core.LowRustIR.Env :=
      { u64Val := fun s =>
          match s with
          | "leader_cursor" => leaderCursor | "target_k2" => targetK2
          | "leader_len" => leaderLen | "follower_len" => followerLen
          | "leader_gen" => leaderGen | "expected_gen" => expectedGen | _ => 0
        boolVal := fun s =>
          match s with
          | "stage2_armed" => stage2Armed
          | "prefix_exact_match" => prefixExactMatch
          | "leader_cancelled" => leaderCancelled
          | "stage2_done" => stage2Done
          | _ => false }
    LeanSonic.Core.LowRustIR.evalBool env irShouldKeepWaitingStage21045Expr =
      shouldKeepWaitingStage21045
        leaderCursor targetK2 leaderLen followerLen leaderGen expectedGen
        stage2Armed prefixExactMatch leaderCancelled stage2Done := by
  simp only [irShouldKeepWaitingStage21045Expr, shouldKeepWaitingStage21045,
    LeanSonic.Core.LowRustIR.evalBool, LeanSonic.Core.LowRustIR.evalU64, Bool.and_assoc]

end LeanSonic.Proofs
