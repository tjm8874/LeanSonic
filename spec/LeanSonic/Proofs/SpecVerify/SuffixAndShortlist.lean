/-
  LeanSonic — `SpecVerify/SuffixAndShortlist.lean` (split from `Proofs/SpecVerify.lean`, Issue #1010)
  Suffix #841, DMTP #845, Shortlist #900/#908, SplitMix64 #907, Consensus #979.
-/

import LeanSonic.Proofs.SpecVerify.CoreAndTree

namespace LeanSonic.Proofs

-- ============================================================================
-- Issue #841: Adaptive Copy-Paste (Suffix) Drafter (TensorFold / SuffixDecoding)
-- Match-Length Adaptive Burst Width, Concurrency Gate & Structural 0-ULP Proof
-- ============================================================================

/-- Pure raw burst width before capping (`Issue #841`). -/
def adaptiveSuffixRaw841 (matchLen : Nat) : Nat :=
  if matchLen ≥ 16 then 15
  else if matchLen ≥ 12 then 12
  else if matchLen ≥ 8 then 8
  else 7

/-- Pure match-length-adaptive suffix draft width with concurrency gate (`Issue #841`):
    - Returns `0` when `matchLen < minMatch` (zero mis-trigger overhead on novel prose/chat)
      or when `cSlots > maxC` (high-concurrency MoE verify column gate).
    - Scales monotonically with `matchLen` (`6..7 → 7`, `8..11 → 8`, `12..15 → 12`, `≥ 16 → 15`)
      clamped by `min(maxBurstK, 15)` so `1 + burstK ≤ Q4_VERIFY_MAX_B (= 16)`. -/
def adaptiveSuffixBurstK841 (matchLen minMatch maxBurstK cSlots maxC : Nat) : Nat :=
  if matchLen < minMatch || cSlots > maxC then
    0
  else
    Nat.min (adaptiveSuffixRaw841 matchLen) (Nat.min maxBurstK 15)

/-- **Theorem (`suffix_copy_burst_bounds_monotonic_and_0ulp_841`, Issue #841)**:
    1. Fail-closed zero overhead: `matchLen < minMatch ∨ cSlots > maxC → burstK = 0`.
    2. Verify window bound: `burstK ≤ maxBurstK` and `1 + burstK ≤ 16` (`Q4_VERIFY_MAX_B`).
    3. Monotonicity in match length: `m1 ≤ m2 → burstK m1 ≤ burstK m2`.
    4. Structural `0-ULP` losslessness: exact verification of any suffix/hybrid draft list `d`
       emits the exact prefix of `soloGreedy`. -/
theorem suffix_copy_burst_bounds_monotonic_and_0ulp_841
    (f : List Nat → Nat) (h d : List Nat)
    (m1 m2 minMatch maxBurstK cSlots maxC : Nat)
    (hm : m1 ≤ m2) :
    (m1 < minMatch ∨ cSlots > maxC →
      adaptiveSuffixBurstK841 m1 minMatch maxBurstK cSlots maxC = 0) ∧
    adaptiveSuffixBurstK841 m1 minMatch maxBurstK cSlots maxC ≤ maxBurstK ∧
    1 + adaptiveSuffixBurstK841 m1 minMatch maxBurstK cSlots maxC ≤ 16 ∧
    adaptiveSuffixBurstK841 m1 minMatch maxBurstK cSlots maxC ≤
      adaptiveSuffixBurstK841 m2 minMatch maxBurstK cSlots maxC ∧
    verifyEmit f h d = soloGreedy f h (verifyEmit f h d).length := by
  refine ⟨?_, ?_, ?_, ?_, verifyEmit_eq_soloGreedy f h d⟩
  · intro hGate
    unfold adaptiveSuffixBurstK841
    rcases hGate with hLt | hGt
    · have : (m1 < minMatch || cSlots > maxC) = true := by simp [hLt]
      simp [this]
    · have : (m1 < minMatch || cSlots > maxC) = true := by simp [hGt]
      simp [this]
  · unfold adaptiveSuffixBurstK841
    split
    · omega
    · exact Nat.le_trans (Nat.min_le_right _ _) (Nat.min_le_left _ _)
  · unfold adaptiveSuffixBurstK841
    split
    · omega
    · have h15 : Nat.min (adaptiveSuffixRaw841 m1) (Nat.min maxBurstK 15) ≤ 15 :=
        Nat.le_trans (Nat.min_le_right _ _) (Nat.min_le_right _ _)
      omega
  · unfold adaptiveSuffixBurstK841
    by_cases hC : cSlots > maxC
    · simp [hC]
    · by_cases h1 : m1 < minMatch
      · simp [h1, hC]
      · have h2 : ¬ (m2 < minMatch) := by omega
        have hb1 : (m1 < minMatch || cSlots > maxC) = false := by simp [h1, hC]
        have hb2 : (m2 < minMatch || cSlots > maxC) = false := by simp [h2, hC]
        rw [hb1, hb2]
        simp only [Bool.false_eq_true, ↓reduceIte]
        have hraw : adaptiveSuffixRaw841 m1 ≤ adaptiveSuffixRaw841 m2 := by
          unfold adaptiveSuffixRaw841
          by_cases a16 : m1 ≥ 16 <;> by_cases a12 : m1 ≥ 12 <;> by_cases a8 : m1 ≥ 8 <;>
          by_cases b16 : m2 ≥ 16 <;> by_cases b12 : m2 ≥ 12 <;> by_cases b8 : m2 ≥ 8 <;>
          simp only [a16, a12, a8, b16, b12, b8, ↓reduceIte] <;> omega
        generalize Nat.min maxBurstK 15 = cap
        generalize adaptiveSuffixRaw841 m1 = r1 at hraw ⊢
        generalize adaptiveSuffixRaw841 m2 = r2 at hraw ⊢
        simp only [Nat.min_def]
        split <;> split <;> omega

/-! ### Qwen3.8-Flash-Next DMTP Block-Diffusion Drafter Invariants (#845)

Clean-room formalization of the `W = 8` DMTP block-diffusion drafter (`arXiv:2611.37561`,
`Piggy12/Qwen3.8-next-120b-dmtp`, Apache-2.0; `jesdga95/basalt#2583`, MIT):
1. Sliding-window ring bounds (`window = 2048`, `ring = 2112`, `block = 8`): active window
   `[max(lo, ctxEnd - 2048), ctxEnd)` plus `8` block slots never exceeds `2056 ≤ 2112` ring
   slots, so block KV writes never alias unread context KV rows.
2. Verify width & rollback bounds: `1` anchor + `1` MTP token `T1` + `kDf ≤ 7` DMTP tokens
   satisfies `B = 2 + kDf ≤ 9 ≤ 16 = Q38_MAX_VERIFY_BATCH`, and greedy verification of any
   combined `[T1, T2, ..., T_{1+kDf}]` proposal is `0-ULP` bit-identical to `soloGreedy`.
3. Blackwell SM120 resource specs for the hot DMTP CUDA kernels (`q38_dmtp_gemm_sk`,
   `q38_dmtp_attn_gqa4x8_split`, `q38_dmtp_lm_head_q4`, `q38_dmtp_select`) satisfy
   `checkSm120Kernel` (`STACK: 0`, `≤ 27 KiB` SMEM). -/

def q38DmtpEffLo (lo ctxEnd : Nat) : Nat :=
  Nat.max lo (ctxEnd - 2048)

/-- **DMTP Sliding-Window Ring Non-Aliasing Theorem (#845)**:
    For any `lo ≤ ctxEnd`, `q38DmtpEffLo lo ctxEnd ≤ ctxEnd`, the active context slice
    `[effLo, ctxEnd)` satisfies `ctxEnd ≤ effLo + 2048`, and appending a `W = 8` non-causal
    draft block occupies strictly fewer than `2112` ring slots (`ctxEnd + 8 < effLo + 2112`),
    proving zero ring overwrite aliasing during block attention. -/
theorem q38_dmtp_ring_no_alias_845 (lo ctxEnd : Nat) (hLo : lo ≤ ctxEnd) :
    q38DmtpEffLo lo ctxEnd ≤ ctxEnd ∧
    ctxEnd ≤ q38DmtpEffLo lo ctxEnd + 2048 ∧
    ctxEnd + 8 < q38DmtpEffLo lo ctxEnd + 2112 := by
  simp only [q38DmtpEffLo, Nat.max_def]
  split <;> omega

/-- **DMTP Verify Batch Bound, Rollback & Greedy 0-ULP Theorem (#845)**:
    For any DMTP draft count `kDf ≤ 7`, target verify batch size `2 + kDf ≤ 9 ≤ 16`,
    accepted count `a ≤ 1 + kDf`, committed position `pos0 + a + 1 ≤ pos0 + 2 + kDf`,
    and greedy verification of `[t1] ++ dmtpDrafts` equals `soloGreedy` at `0-ULP`. -/
theorem q38_dmtp_verify_rollback_and_0ulp_845
    (f : List Nat → Nat) (h : List Nat) (t1 : Nat) (dmtpDrafts : List Nat)
    (pos0 a : Nat)
    (hLen : dmtpDrafts.length ≤ 7)
    (hAcc : a ≤ 1 + dmtpDrafts.length) :
    2 + dmtpDrafts.length ≤ 16 ∧
    pos0 + a + 1 ≤ pos0 + 2 + dmtpDrafts.length ∧
    verifyEmit f h (t1 :: dmtpDrafts) =
      soloGreedy f h (verifyEmit f h (t1 :: dmtpDrafts)).length := by
  exact ⟨by omega, by omega, verifyEmit_eq_soloGreedy f h (t1 :: dmtpDrafts)⟩

/-- `q38_dmtp_gemm_sk`: `Block: 128`, `REG: 67`, `STACK: 0`, `SHARED: 14080 B`. -/
def kQ38DmtpGemmSk : KernelResourceSpec :=
  { name := "q38_dmtp_gemm_sk", threadsPerCta := 128, rawRegsPerThread := 67,
    userSmemPerCtaBytes := 14080, smemAlignPadBytes := 0, ctasPerSm := 4,
    clusterCtas := 1, minRequiredL1KiB := 64, hasStackSpill := false, hasHotLoopLibmCall := false }

/-- `q38_dmtp_attn_gqa4x8_split`: `Block: 512`, `REG: 56`, `STACK: 0`, `SHARED: 9216 B`. -/
def kQ38DmtpAttnGqa4x8Split : KernelResourceSpec :=
  { name := "q38_dmtp_attn_gqa4x8_split", threadsPerCta := 512, rawRegsPerThread := 56,
    userSmemPerCtaBytes := 9216, smemAlignPadBytes := 0, ctasPerSm := 2,
    clusterCtas := 1, minRequiredL1KiB := 64, hasStackSpill := false, hasHotLoopLibmCall := false }

/-- `q38_dmtp_lm_head_q4`: `Block: 256`, `REG: 80`, `STACK: 0`, `SHARED: 26624 B`. -/
def kQ38DmtpLmHeadQ4 : KernelResourceSpec :=
  { name := "q38_dmtp_lm_head_q4", threadsPerCta := 256, rawRegsPerThread := 80,
    userSmemPerCtaBytes := 26624, smemAlignPadBytes := 0, ctasPerSm := 2,
    clusterCtas := 1, minRequiredL1KiB := 64, hasStackSpill := false, hasHotLoopLibmCall := false }

/-- `q38_dmtp_select`: `Block: 512`, `REG: 40`, `STACK: 0`, `SHARED: 8324 B`. -/
def kQ38DmtpSelect : KernelResourceSpec :=
  { name := "q38_dmtp_select", threadsPerCta := 512, rawRegsPerThread := 40,
    userSmemPerCtaBytes := 8324, smemAlignPadBytes := 0, ctasPerSm := 2,
    clusterCtas := 1, minRequiredL1KiB := 64, hasStackSpill := false, hasHotLoopLibmCall := false }

def q38DmtpKernelSuite845 : List KernelResourceSpec :=
  [kQ38DmtpGemmSk, kQ38DmtpAttnGqa4x8Split, kQ38DmtpLmHeadQ4, kQ38DmtpSelect]

theorem q38_dmtp_kernels_valid_845 :
    (q38DmtpKernelSuite845.all checkSm120Kernel) = true := by
  decide

/-! ### Common-Reference Shortlist Normalization SSOT & Tie-Invariance (#900)

In `shortlist_single_pass_scan` / `shortlist_leviathan_verify`, scaling outside logits with
`f32` `1/T` before subtracting the common maximum while scaling inside logits with `f64` `1/T`
introduced a shift-dependent rounding gap (`[100, 100]` at `T = 1e-5` accepted `56.28%` instead
of `50.00%`). Normalizing BOTH inside and outside logits against a common raw-logit reference
`m_ref = max(m_out, max_{j < k_sup} support_logits[j])` BEFORE temperature division eliminates
all shift-induced asymmetry. -/

/-- Maximum shortlist support capacity (`SHORTLIST_K_SUP = 16`, SSOT for #900). -/
def shortlistNormKSup900 : Nat := 16

/-- Common raw-logit maximum across the outside maximum `mOut` and inside shortlist logits. -/
def shortlistCommonRef (mOut : Int) (supLogits : List Int) : Int :=
  supLogits.foldl max mOut

/-- Exact integer delta from the common reference before temperature division. -/
def shortlistCommonRefDelta (z mRef : Int) : Int :=
  z - mRef

/-- Helper: `foldl max` shifts linearly under constant addition `(+ c)`. -/
theorem foldl_max_add_const_900 (c : Int) :
    ∀ (xs : List Int) (acc : Int),
      (xs.map (· + c)).foldl max (acc + c) = xs.foldl max acc + c
  | [], acc => rfl
  | x :: xs, acc => by
    simp only [List.map, List.foldl]
    have hmax : max (acc + c) (x + c) = max acc x + c := by omega
    rw [hmax]
    exact foldl_max_add_const_900 c xs (max acc x)

/-- **Common-Reference Shift Invariance Theorem (#900)**:
    Adding any constant `c` to every inside and outside logit shifts `shortlistCommonRef` by `+ c`,
    so `shortlistCommonRefDelta (z + c) (mRef + c) = shortlistCommonRefDelta z mRef` identically
    for both inside and outside candidates. -/
theorem shortlist_common_ref_shift_invariant_900
    (z mOut c : Int) (supLogits : List Int) :
    shortlistCommonRef (mOut + c) (supLogits.map (· + c)) =
      shortlistCommonRef mOut supLogits + c ∧
    shortlistCommonRefDelta (z + c) (shortlistCommonRef (mOut + c) (supLogits.map (· + c))) =
      shortlistCommonRefDelta z (shortlistCommonRef mOut supLogits) := by
  have href := foldl_max_add_const_900 c supLogits mOut
  refine ⟨href, ?_⟩
  simp only [shortlistCommonRefDelta, shortlistCommonRef] at href ⊢
  omega

/-- **Tied Inside/Outside Equal-Weight & 50% Acceptance Theorem (#900)**:
    When an inside candidate `zIn` and outside candidate `zOut` share the same logit (`zIn = zOut`)
    with any shift `c`, both have identical zero delta from the common reference `mRef = zIn + c`,
    and the 2-candidate tied weight ratio is exact `50%` (`expectedAccept = total / 2`). -/
theorem shortlist_tied_inside_outside_equal_weight_900
    (zIn zOut c : Int) (total : Nat) (hTie : zIn = zOut) (hEven : total % 2 = 0) :
    let mRef := shortlistCommonRef (zOut + c) [zIn + c]
    shortlistCommonRefDelta (zIn + c) mRef = 0 ∧
    shortlistCommonRefDelta (zIn + c) mRef = shortlistCommonRefDelta (zOut + c) mRef ∧
    2 * (total / 2) = total := by
  simp only [shortlistCommonRef, shortlistCommonRefDelta, List.foldl]
  exact ⟨by omega, by omega, by omega⟩

/-- **Shortlist Scan Loop Bound Guard (#900)**:
    Clamping `kSup = min supportLen shortlistNormKSup900` ensures every support-slot index
    `j < kSup` stays strictly within `[0, 16)` and `j < supportLen`. -/
theorem shortlist_scan_step_bounds_900 (supportLen j : Nat)
    (hj : j < Nat.min supportLen shortlistNormKSup900) :
    j < supportLen ∧ j < shortlistNormKSup900 := by
  simp only [Nat.min_def] at hj
  split at hj <;> omega

/-- Differential test fixture `(logit0, logit1, supportId, expectedAcceptOutOf10000)` emitted to
    Rust `generated_spec.rs` for Issue `#900` Gate 3 parity. -/
structure ShortlistTieFixture900 where
  logit0 : Int
  logit1 : Int
  supportId : Nat
  expectedAccept : Nat

def shortlistTieDiffFixtures900 : List ShortlistTieFixture900 :=
  [ { logit0 := 0,    logit1 := 0,    supportId := 0, expectedAccept := 5000 }
  , { logit0 := 100,  logit1 := 100,  supportId := 0, expectedAccept := 5000 }
  , { logit0 := -100, logit1 := -100, supportId := 0, expectedAccept := 5000 }
  , { logit0 := 0,    logit1 := 0,    supportId := 1, expectedAccept := 5000 }
  , { logit0 := 100,  logit1 := 100,  supportId := 1, expectedAccept := 5000 }
  , { logit0 := -100, logit1 := -100, supportId := 1, expectedAccept := 5000 }
  ]

theorem shortlist_tie_diff_fixtures_valid_900 :
    (shortlistTieDiffFixtures900.all fun f =>
      f.logit0 == f.logit1 && f.supportId < 2 && f.expectedAccept == 5000) = true := by
  decide

/-! ### Domain-Separated SplitMix64 Counter RNG Keys SSOT (#907)

`counter_uniform_f64(seed, step, subkey)` and `splitmix64_counter(seed, step, row, vocab_id)`
previously mixed `subkey` and `(row << 32) | vocab_id` with the identical multiplier and zero
domain separation, causing `subkey = 1` (`u_accept`) to collide bit-for-bit with
`(row = 0, vocab_id = 1)` (`Gumbel` key for outside token `1`), skewing 3-way tied `[0,0,0]`
sampling to `33% / 22% / 45%`.

Assigning bit 63 as an explicit purpose tag (`0` for scalar subkeys `< 2^63`, `1` for
`(row < 2^31, vocab_id < 2^32)` candidate keys) guarantees strict cross-purpose disjointness,
within-purpose injectivity, and distinct pre-mix SplitMix64 states modulo `2^64`. -/

/-- SplitMix64 additive step constant (`0x9E37_79B9_7F4A_7C15`, golden ratio). -/
def rngStepMul907 : Nat := 11400714819323198485

/-- SplitMix64 lane-key multiplier (`0xBF58_476D_1CE4_E5B9`, odd => invertible mod `2^64`). -/
def rngLaneMul907 : Nat := 13787848793156543929

/-- Exact modular inverse of `rngLaneMul907` modulo `2^64` (`0x96DE_1B17_3F11_9089`). -/
def rngLaneMulInv907 : Nat := 10871156337175269513

/-- SplitMix64 second avalanche multiplier (`0x94D0_49BB_1331_11EB`). -/
def rngMix2Mul907 : Nat := 10723151780598845931

/-- Bit-63 domain tag distinguishing scalar draws (`0`) from candidate Gumbel draws (`2^63`). -/
def rngDomainGumbelBit907 : Nat := 9223372036854775808

/-- `2^31` upper bound on row indices packed into bits `[32..62]`. -/
def rngMaxRows907 : Nat := 2147483648

/-- `2^32` upper bound on 32-bit vocabulary IDs packed into bits `[0..31]`. -/
def rngMaxVocab907 : Nat := 4294967296

/-- `2^64` word modulus for 64-bit counter arithmetic. -/
def rngWordMod907 : Nat := 18446744073709551616

/-- Domain-tagged 64-bit lane key for scalar draws (`counter_uniform_f64`, tag bit 63 = `0`). -/
def rngLaneKeyScalar907 (subkey : Nat) : Nat :=
  subkey % rngDomainGumbelBit907

/-- Domain-tagged 64-bit lane key for candidate Gumbel draws (`splitmix64_counter`, tag bit 63 = `1`). -/
def rngLaneKeyGumbel907 (row vocabId : Nat) : Nat :=
  rngDomainGumbelBit907 + (row % rngMaxRows907) * rngMaxVocab907 + (vocabId % rngMaxVocab907)

/-- Pre-avalanche SplitMix64 64-bit state word `(seed + step * C1 + laneKey * C2) mod 2^64`. -/
def rngPremixState907 (seed step laneKey : Nat) : Nat :=
  (seed + step * rngStepMul907 + laneKey * rngLaneMul907) % rngWordMod907

/-- Exact modular inverse check: `(rngLaneMul907 * rngLaneMulInv907) % 2^64 = 1`. -/
theorem rng_lane_mul_inv_mod_2p64_907 :
    0 < rngWordMod907 ∧
    (rngLaneMul907 * rngLaneMulInv907) % rngWordMod907 = 1 := by -- allow-unguarded: rngWordMod907 = 2^64 > 0
  unfold rngLaneMul907 rngLaneMulInv907 rngWordMod907
  refine ⟨by omega, ?_⟩
  have hWitness : 13787848793156543929 * 10871156337175269513 =
      18446744073709551616 * 8125545580553827436 + 1 := by omega
  rw [hWitness, Nat.mul_add_mod]

/-- **Cross-Purpose RNG Domain Disjointness & Injectivity Theorem (#907)**:
    For every valid scalar subkey (`subkey < 2^63`) and every valid candidate key
    (`row < 2^31`, `vocabId < 2^32`):
    1. Scalar keys lie strictly in `[0, 2^63)` and Gumbel candidate keys lie strictly in `[2^63, 2^64)`.
    2. Scalar and Gumbel lane keys NEVER collide (`rngLaneKeyScalar907 subkey ≠ rngLaneKeyGumbel907 row vocabId`).
    3. Both encodings are strictly injective on their valid input domains. -/
theorem rng_domain_keys_disjoint_and_injective_907
    (s1 s2 r1 r2 v1 v2 : Nat)
    (hs1 : s1 < rngDomainGumbelBit907)
    (hs2 : s2 < rngDomainGumbelBit907)
    (hr1 : r1 < rngMaxRows907)
    (hr2 : r2 < rngMaxRows907)
    (hv1 : v1 < rngMaxVocab907)
    (hv2 : v2 < rngMaxVocab907) :
    rngLaneKeyScalar907 s1 < rngDomainGumbelBit907 ∧
    rngDomainGumbelBit907 ≤ rngLaneKeyGumbel907 r1 v1 ∧
    rngLaneKeyGumbel907 r1 v1 < rngWordMod907 ∧
    rngLaneKeyScalar907 s1 ≠ rngLaneKeyGumbel907 r1 v1 ∧
    (rngLaneKeyScalar907 s1 = rngLaneKeyScalar907 s2 → s1 = s2) ∧
    (rngLaneKeyGumbel907 r1 v1 = rngLaneKeyGumbel907 r2 v2 → r1 = r2 ∧ v1 = v2) := by
  unfold rngLaneKeyScalar907 rngLaneKeyGumbel907
  rw [Nat.mod_eq_of_lt hs1, Nat.mod_eq_of_lt hs2,
      Nat.mod_eq_of_lt hr1, Nat.mod_eq_of_lt hr2,
      Nat.mod_eq_of_lt hv1, Nat.mod_eq_of_lt hv2]
  unfold rngDomainGumbelBit907 rngMaxRows907 rngMaxVocab907 rngWordMod907 at *
  refine ⟨hs1, by omega, by omega, by omega, by omega, ?_⟩
  intro hEq
  omega

/-- **Pre-Mix State Collision-Freedom Theorem (#907)**:
    Because `rngLaneMul907` is invertible modulo `2^64`, distinct 64-bit lane keys `k1 ≠ k2`
    (in particular ANY scalar key vs ANY candidate Gumbel key) ALWAYS yield strictly distinct
    pre-avalanche SplitMix64 states at the same `(seed, step)`. -/
theorem rng_premix_state_injective_in_lane_key_907
    (seed step k1 k2 : Nat)
    (hk1 : k1 < rngWordMod907)
    (hk2 : k2 < rngWordMod907)
    (hEq : rngPremixState907 seed step k1 = rngPremixState907 seed step k2) :
    k1 = k2 := by
  unfold rngPremixState907 at hEq
  have hMpos : 0 < rngWordMod907 := rng_lane_mul_inv_mod_2p64_907.1
  have hInv : (rngLaneMul907 * rngLaneMulInv907) % rngWordMod907 = 1 :=
    rng_lane_mul_inv_mod_2p64_907.2
  have hReduce : ∀ (b x : Nat),
      ((b + x) % rngWordMod907 + (rngWordMod907 - b % rngWordMod907)) % rngWordMod907 =
        x % rngWordMod907 := by
    intro b x
    have hBmod : b % rngWordMod907 < rngWordMod907 := Nat.mod_lt b hMpos
    have hBaseEq : b = rngWordMod907 * (b / rngWordMod907) + b % rngWordMod907 :=
      (Nat.div_add_mod b rngWordMod907).symm
    have hSumEq : b + x + (rngWordMod907 - b % rngWordMod907) =
        rngWordMod907 * (b / rngWordMod907 + 1) + x := by
      rw [Nat.mul_add, Nat.mul_one]
      omega
    rw [Nat.mod_add_mod, hSumEq, Nat.mul_add_mod]
  have hCancel : ∀ x : Nat, x < rngWordMod907 →
      ((x * rngLaneMul907) % rngWordMod907 * rngLaneMulInv907) % rngWordMod907 = x := by
    intro x hx
    rw [Nat.mod_mul_mod, Nat.mul_assoc, Nat.mul_mod, hInv, Nat.mul_one,
        Nat.mod_mod, Nat.mod_eq_of_lt hx]
  have hSub :
      ((seed + step * rngStepMul907 + k1 * rngLaneMul907) % rngWordMod907 +
        (rngWordMod907 - (seed + step * rngStepMul907) % rngWordMod907)) % rngWordMod907 =
      ((seed + step * rngStepMul907 + k2 * rngLaneMul907) % rngWordMod907 +
        (rngWordMod907 - (seed + step * rngStepMul907) % rngWordMod907)) % rngWordMod907 := by
    rw [hEq]
  rw [hReduce (seed + step * rngStepMul907) (k1 * rngLaneMul907),
      hReduce (seed + step * rngStepMul907) (k2 * rngLaneMul907)] at hSub
  have hMul :
      ((k1 * rngLaneMul907) % rngWordMod907 * rngLaneMulInv907) % rngWordMod907 =
      ((k2 * rngLaneMul907) % rngWordMod907 * rngLaneMulInv907) % rngWordMod907 := by
    rw [hSub]
  rw [hCancel k1 hk1, hCancel k2 hk2] at hMul
  exact hMul

/-- Concrete cross-purpose RNG lane-key reference vectors emitted to Rust (`#907` Gate 3). -/
structure RngDomainKeyVector907 where
  isGumbel : Bool
  arg0 : Nat
  arg1 : Nat
  expectedKey : Nat

def rngDomainKeyVectors907 : List RngDomainKeyVector907 :=
  [ { isGumbel := false, arg0 := 0, arg1 := 0, expectedKey := rngLaneKeyScalar907 0 }
  , { isGumbel := false, arg0 := 1, arg1 := 0, expectedKey := rngLaneKeyScalar907 1 }
  , { isGumbel := false, arg0 := 2, arg1 := 0, expectedKey := rngLaneKeyScalar907 2 }
  , { isGumbel := true,  arg0 := 0, arg1 := 0, expectedKey := rngLaneKeyGumbel907 0 0 }
  , { isGumbel := true,  arg0 := 0, arg1 := 1, expectedKey := rngLaneKeyGumbel907 0 1 }
  , { isGumbel := true,  arg0 := 0, arg1 := 2, expectedKey := rngLaneKeyGumbel907 0 2 }
  , { isGumbel := true,  arg0 := 1, arg1 := 1, expectedKey := rngLaneKeyGumbel907 1 1 }
  ]

theorem rng_domain_key_vectors_disjoint_907 :
    rngLaneKeyScalar907 1 ≠ rngLaneKeyGumbel907 0 1 ∧
    rngLaneKeyScalar907 2 ≠ rngLaneKeyGumbel907 0 2 ∧
    rngLaneKeyGumbel907 0 1 ≠ rngLaneKeyGumbel907 1 1 := by
  unfold rngLaneKeyScalar907 rngLaneKeyGumbel907 rngDomainGumbelBit907 rngMaxRows907 rngMaxVocab907
  omega

/-! ### Shift-Invariant Outside-Shortlist Candidate Comparison SSOT (#908)

Comparing outside candidates via `z / T + g` adds a small `O(1)` Gumbel variate to an arbitrarily
large `z / T` (`±1e17` at `z = ±100, T = 1e-15`), absorbing `g` in floating-point rounding and
collapsing ties to the lowest token ID (`9,998 / 10,000`). Comparing candidate `(zCand, gCand)`
against current winner `(zBest, gBest)` via common-reference difference
`(zCand - zBest) / T + (gCand - gBest)` cancels any additive constant shift `(+ c)` identically
BEFORE temperature division. -/

/-- Exact integer-scaled difference score `(zCand - zBest) * invT + (gCand - gBest)` (`#908`). -/
def shortlistCandDiffScore908 (zCand zBest invT gCand gBest : Int) : Int :=
  shortlistCommonRefDelta zCand zBest * invT + (gCand - gBest)

/-- Strict shift-invariant outside-candidate winner predicate with ascending-ID tie-break (`#908`). -/
def shortlistCandBeats908
    (zCand gCand : Int) (idCand : Nat)
    (zBest gBest : Int) (idBest : Nat)
    (invT : Int) : Bool :=
  let d := shortlistCandDiffScore908 zCand zBest invT gCand gBest
  decide (d > 0 ∨ (d = 0 ∧ idCand < idBest))

/-- **Outside-Shortlist Candidate Comparison Shift Invariance & Tie Fairness Theorem (#908)**:
    1. Adding any constant shift `c` to both logits leaves `shortlistCandDiffScore908` and
       `shortlistCandBeats908` identically unchanged for every `invT`.
    2. When two outside candidates share the same logit (`zCand = zBest`), ANY shift `c` and ANY
       `invT` reduce the comparison strictly to the Gumbel difference `gCand - gBest` (breaking exact
       Gumbel ties by smaller `id`), eliminating low-temperature absorption bias. -/
theorem shortlist_cand_compare_shift_invariant_908
    (zCand zBest c invT gCand gBest : Int) (idCand idBest : Nat) :
    shortlistCandDiffScore908 (zCand + c) (zBest + c) invT gCand gBest =
      shortlistCandDiffScore908 zCand zBest invT gCand gBest ∧
    shortlistCandBeats908 (zCand + c) gCand idCand (zBest + c) gBest idBest invT =
      shortlistCandBeats908 zCand gCand idCand zBest gBest idBest invT ∧
    (zCand = zBest →
      shortlistCandDiffScore908 (zCand + c) (zBest + c) invT gCand gBest = gCand - gBest) := by
  have hDelta : shortlistCommonRefDelta (zCand + c) (zBest + c) =
      shortlistCommonRefDelta zCand zBest := by
    unfold shortlistCommonRefDelta; omega
  have hScore : shortlistCandDiffScore908 (zCand + c) (zBest + c) invT gCand gBest =
      shortlistCandDiffScore908 zCand zBest invT gCand gBest := by
    unfold shortlistCandDiffScore908
    rw [hDelta]
  refine ⟨hScore, ?_, ?_⟩
  · unfold shortlistCandBeats908
    rw [hScore]
  · intro hTie
    unfold shortlistCandDiffScore908 shortlistCommonRefDelta
    subst hTie
    simp

-- ============================================================================
-- Stateful SuffixCursor Bounds & 0-ULP Equivalence (#912, Basalt #2682)
-- ============================================================================

/-- Stateful source cursor for O(1) verbatim copy continuation across duplicate n-grams
    and `> 32K` long-context spans (`#912`). -/
structure SuffixCursorState where
  srcPos : Nat
  histLen : Nat
  deriving Repr, DecidableEq

/-- A `SuffixCursorState` is in-bounds iff `srcPos ≤ histLen`. -/
def cursorInBounds (c : SuffixCursorState) : Prop :=
  c.srcPos ≤ c.histLen

/-- Advances a cursor by `delta` verified matching tokens while `histLen` grows by `delta`. -/
def cursorAdvance (c : SuffixCursorState) (delta : Nat) : SuffixCursorState :=
  { srcPos := c.srcPos + delta, histLen := c.histLen + delta }

/-- Available O(1) continuation draft length from a valid cursor, capped by `cap` and
    `maxVerifyDrafts` (`SPEC_VERIFY_WINDOW - 1 = 15`). -/
def cursorDraftLen (c : SuffixCursorState) (cap maxVerifyDrafts : Nat) : Nat :=
  min (min cap maxVerifyDrafts) (c.histLen - c.srcPos)

/-- **Theorem (`suffix_cursor_bounds_and_draft_cap_912`, Issue #912)**:
    1. Advancing an in-bounds `SuffixCursorState` by `delta` committed tokens strictly preserves
       `cursorInBounds` (and preserves source-to-tail lag `histLen - srcPos`).
    2. The O(1) continuation draft length is bounded by both `histLen - srcPos` (zero OOB slice
       reads) and `maxVerifyDrafts` (zero verify-batch overflow). -/
theorem suffix_cursor_bounds_and_draft_cap_912
    (c : SuffixCursorState) (delta cap maxVerifyDrafts : Nat) (hB : cursorInBounds c) :
    cursorInBounds (cursorAdvance c delta) ∧
    cursorDraftLen c cap maxVerifyDrafts ≤ c.histLen - c.srcPos ∧
    cursorDraftLen c cap maxVerifyDrafts ≤ maxVerifyDrafts := by
  cases c with
  | mk srcPos histLen =>
    unfold cursorInBounds cursorAdvance cursorDraftLen at *
    dsimp at *
    omega

/-- **Theorem (`suffix_cursor_stateful_drafter_eq_solo_greedy_912`, Issue #912)**:
    Because greedy target verification emits the target's exact argmax at the first mismatch,
    any stateful `SuffixCursor` drafter sequence `gs` (switching between O(1) cursor continuation
    and n-gram fallback with dynamic cap `capSeq`) produces the exact `0-ULP` token stream of
    plain solo greedy decode `soloGreedy`. -/
theorem suffix_cursor_stateful_drafter_eq_solo_greedy_912
    (f : List Nat → Nat)
    (gs : Nat → List Nat → List Nat)
    (capSeq : Nat → Nat)
    (h : List Nat) (n : Nat) :
    specDecodeSeq f (fun i hist => (gs i hist).take (capSeq i)) h n n =
      soloGreedy f h n :=
  spec_stateful_drafter_eq_solo_greedy f _ h n

-- ============================================================================
-- Single-Location Lean 4 SSOT Constants & Bounds for `spec_curvek.rs` (#928)
-- ============================================================================

def curveKMaxK928 : Nat := 16
def curveKDefaultBuckets928 : List Nat := [0, 1, 2, 4, 8]
def curveKDflash2Buckets928 : List Nat := [0, 1, 2, 4, 7]
def tapsGraphBucketsC1928 : List Nat := [1, 2, 4, 6, 8, 12, 16]
def tapsGraphBucketsMs928 : List Nat := [1, 4, 8, 16, 32, 64, 128, 256]
def foresparkDefaultBuckets928 : List Nat := [1, 2, 4, 8, 16, 32, 64, 128, 256]
def q4SuffixBankSlots928 : Nat := 32
def q4SuffixMatchLenCap928 : Nat := 64
def q4SuffixMaxDelta928 : Nat := 32

/-- All `#928` CurveK / TAPS / FORESPARK bucket tables are strictly ascending and within bounds. -/
theorem spec_curvek_bucket_tables_valid_928 :
    curveKMaxK928 = 16 ∧
    curveKDefaultBuckets928.all (· ≤ curveKMaxK928) = true ∧
    curveKDflash2Buckets928.all (· ≤ curveKMaxK928) = true ∧
    tapsGraphBucketsC1928.all (· ≤ curveKMaxK928) = true ∧
    tapsGraphBucketsMs928.all (· ≤ 256) = true ∧
    foresparkDefaultBuckets928.all (· ≤ 256) = true ∧
    q4SuffixBankSlots928 = 32 ∧
    q4SuffixMatchLenCap928 = 64 ∧
    q4SuffixMaxDelta928 = 32 := by
  decide

-- ============================================================================
-- Issue #979: `SuffixDrafter::copy_consensus` Candidate Scan, Selection &
-- Cyclic Continuation Guards (`LowRustIR` SSOT + Safety Proofs)
-- ============================================================================

def copyConsensusMaxHits979 : Nat := 6
def copyConsensusMaxMatch979 : Nat := 32
def copyConsensusScanWindow979 : Nat := 8192

def copyConsensusValidInput979 (n minMatch consensusCap : Nat) : Bool :=
  decide (0 < minMatch) && decide (0 < consensusCap) && decide (minMatch < n)

def copyConsensusMinEnd979 (n minMatch : Nat) : Nat :=
  if 10 ≤ minMatch then minMatch
  else Nat.max minMatch ((n - 1) - copyConsensusScanWindow979)

def copyConsensusScanContinue979 (hasMore : Bool) (endPos minEnd n nHits : Nat) : Bool :=
  hasMore && decide (nHits < copyConsensusMaxHits979) && decide (minEnd ≤ endPos) && decide (endPos < n)

def copyConsensusCanPushHit979 (nHits : Nat) : Bool :=
  decide (nHits < copyConsensusMaxHits979)

def copyConsensusExtendContinue979 (m endPos n : Nat) : Bool :=
  decide (m < copyConsensusMaxMatch979) && decide (m < endPos) && decide (m < n)

def copyConsensusBestContinue979 (i nHits : Nat) : Bool :=
  decide (i < nHits) && decide (nHits ≤ copyConsensusMaxHits979)

def copyConsensusBetterHit979 (candM bestM : Nat) : Bool :=
  decide (bestM < candM)

def copyConsensusAgreeContinue979 (i nHits : Nat) : Bool :=
  decide (i < nHits) && decide (nHits ≤ copyConsensusMaxHits979)

def copyConsensusTakeLen979
    (nHits bestM maxAgree secondM singleCap consensusCap : Nat) : Nat :=
  if nHits = 0 then 0
  else if nHits = 1 then
    if 10 ≤ bestM then singleCap
    else if 7 ≤ bestM then Nat.min singleCap 5
    else 0
  else
    if 10 ≤ maxAgree then Nat.min maxAgree consensusCap
    else if 3 ≤ maxAgree then Nat.min maxAgree (Nat.max singleCap 7)
    else if LeanSonic.Core.HardwareAxioms.satAdd64 secondM 2 ≤ bestM ∧ 8 ≤ bestM then
      Nat.min singleCap 5
    else 0

def copyConsensusEmitContinue979 (i takeLen bestEnd n : Nat) : Bool :=
  decide (i < takeLen) && decide (bestEnd < n)

def copyConsensusIsDirectRead979 (i bestEnd n : Nat) : Bool :=
  decide (i < n - bestEnd)

def copyConsensusCyclicReuseIdx979 (i bestEnd n : Nat) : Nat :=
  i - (n - bestEnd)

def copyConsensusContIdx979 (endPos off n : Nat) : Nat :=
  if endPos < n then endPos + off % (n - endPos) else 0

/-- Pure candidate append model with hard cap `6` (`#979`). -/
def copyConsensusPushHit979 (hits : List (Nat × Nat)) (endPos m : Nat) : List (Nat × Nat) :=
  if hits.length < copyConsensusMaxHits979 then hits ++ [(endPos, m)] else hits

/-- Pure longest-match selection fold (`#979`): strictly longer match (`best.2 < h.2`) wins,
    preserving earlier (most recent) candidate on ties. -/
def copyConsensusSelectBest979 : List (Nat × Nat) → Nat × Nat → Nat × Nat
  | [], best => best
  | h :: rest, best =>
      let nextBest := if best.2 < h.2 then h else best
      copyConsensusSelectBest979 rest nextBest

/-- Pure recursive cyclic output emission model (`#979`): reads `atTok (bestEnd + i)` while
    `i < n - bestEnd`, otherwise reuses already-emitted `out[i - (n - bestEnd)]`. -/
def copyConsensusEmitToken979 (atTok : Nat → Nat) (bestEnd n : Nat) : Nat → Nat
  | i =>
      if hEnd : bestEnd < n then
        if hDir : i < n - bestEnd then
          atTok (bestEnd + i)
        else
          have hDec : i - (n - bestEnd) < i := by omega
          copyConsensusEmitToken979 atTok bestEnd n (i - (n - bestEnd))
      else
        0
termination_by i => i

/-- **Theorem (`copy_consensus_scan_guard_bounds_979`, Issue #979)**:
    Whenever the backward scan continuation guard holds, `nHits < 6` (safe write to 6-slot
    `hits[n_hits]`) and `minEnd ≤ endPos < n` (valid cyclic span `n - endPos > 0`). -/
theorem copy_consensus_scan_guard_bounds_979
    (hasMore : Bool) (endPos minEnd n nHits : Nat)
    (h : copyConsensusScanContinue979 hasMore endPos minEnd n nHits = true) :
    nHits < copyConsensusMaxHits979 ∧ minEnd ≤ endPos ∧ endPos < n := by
  simp only [copyConsensusScanContinue979, Bool.and_eq_true, decide_eq_true_eq] at h
  exact ⟨h.1.1.2, h.1.2, h.2⟩

/-- **Theorem (`copy_consensus_extend_guard_bounds_979`, Issue #979)**:
    Whenever the backward match-extension guard holds, `m < 32` and `m + 1 ≤ endPos` and
    `m + 1 ≤ n` (so backward offsets `endPos - m - 1 < endPos` and `n - m - 1 < n` never underflow). -/
theorem copy_consensus_extend_guard_bounds_979
    (m endPos n : Nat)
    (h : copyConsensusExtendContinue979 m endPos n = true) :
    m < copyConsensusMaxMatch979 ∧ m + 1 ≤ endPos ∧ m + 1 ≤ n := by
  simp only [copyConsensusExtendContinue979, Bool.and_eq_true, decide_eq_true_eq] at h
  omega

/-- **Theorem (`copy_consensus_push_hit_cap_979`, Issue #979)**:
    Appending a candidate hit preserves the hard 6-element capacity bound and increments
    length by exactly 1 whenever `hits.length < 6`. -/
theorem copy_consensus_push_hit_cap_979
    (hits : List (Nat × Nat)) (endPos m : Nat)
    (hLen : hits.length ≤ copyConsensusMaxHits979) :
    (copyConsensusPushHit979 hits endPos m).length ≤ copyConsensusMaxHits979 ∧
    (hits.length < copyConsensusMaxHits979 →
      (copyConsensusPushHit979 hits endPos m).length = hits.length + 1) := by
  unfold copyConsensusPushHit979
  by_cases hLt : hits.length < copyConsensusMaxHits979
  · simp [hLt]
    omega
  · simp [hLt]
    omega

/-- **Theorem (`copy_consensus_best_and_agree_bounds_979`, Issue #979)**:
    Both longest-match selection and pairwise consensus loop guards imply `i < nHits` and
    `i < 6` (zero out-of-bounds reads on the 6-element `hits` array). -/
theorem copy_consensus_best_and_agree_bounds_979
    (i nHits : Nat)
    (h : copyConsensusBestContinue979 i nHits = true) :
    i < nHits ∧ i < copyConsensusMaxHits979 ∧ copyConsensusAgreeContinue979 i nHits = true := by
  simp only [copyConsensusBestContinue979, copyConsensusAgreeContinue979,
    Bool.and_eq_true, decide_eq_true_eq] at *
  exact ⟨h.1, Nat.lt_of_lt_of_le h.1 h.2, h⟩

private theorem copy_consensus_select_best_ge_init_979
    (rest : List (Nat × Nat)) (init : Nat × Nat) :
    init.2 ≤ (copyConsensusSelectBest979 rest init).2 ∧
    (∀ p ∈ rest, p.2 ≤ (copyConsensusSelectBest979 rest init).2) := by
  induction rest generalizing init with
  | nil =>
      exact ⟨Nat.le_refl _, fun _ hp => nomatch hp⟩
  | cons h tl ih =>
      unfold copyConsensusSelectBest979
      let nextBest := if init.2 < h.2 then h else init
      have hSpec := ih nextBest
      have hInitLe : init.2 ≤ nextBest.2 := by
        dsimp [nextBest]
        by_cases hCmp : init.2 < h.2
        · simp [hCmp]; omega
        · simp [hCmp]
      have hHeadLe : h.2 ≤ nextBest.2 := by
        dsimp [nextBest]
        by_cases hCmp : init.2 < h.2
        · simp [hCmp]
        · simp [hCmp]; omega
      refine ⟨Nat.le_trans hInitLe hSpec.1, ?_⟩
      intro p hp
      cases hp with
      | head => exact Nat.le_trans hHeadLe hSpec.1
      | tail _ hMem => exact hSpec.2 p hMem

/-- **Theorem (`copy_consensus_select_best_ge_all_979`, Issue #979)**:
    The selected longest-match candidate has match length at least as large as every
    candidate in `h :: rest`. -/
theorem copy_consensus_select_best_ge_all_979
    (h : Nat × Nat) (rest : List (Nat × Nat)) :
    ∀ p ∈ h :: rest, p.2 ≤ (copyConsensusSelectBest979 rest h).2 := by
  have hAux := copy_consensus_select_best_ge_init_979 rest h
  intro p hp
  cases hp with
  | head => exact hAux.1
  | tail _ hMem => exact hAux.2 p hMem

/-- **Theorem (`copy_consensus_cont_idx_in_bounds_979`, Issue #979)**:
    Whenever `endPos < n`, the cyclic continuation index `endPos + (off % (n - endPos))`
    satisfies `endPos ≤ idx < n` (positive modulus, zero OOB). -/
theorem copy_consensus_cont_idx_in_bounds_979
    (endPos off n : Nat) (hEnd : endPos < n) :
    endPos ≤ copyConsensusContIdx979 endPos off n ∧
    copyConsensusContIdx979 endPos off n < n := by
  unfold copyConsensusContIdx979
  simp only [hEnd, ↓reduceIte]
  have hSpan : 0 < n - endPos := Nat.sub_pos_of_lt hEnd
  have hMod : off % (n - endPos) < n - endPos := Nat.mod_lt off hSpan
  omega

/-- **Theorem (`copy_consensus_cyclic_reuse_strictly_lt_979`, Issue #979)**:
    Whenever `bestEnd < n` and emission wraps past history (`isDirectRead = false`),
    the output-reuse index satisfies `i - (n - bestEnd) < i` (strictly reads an already
    emitted element of `out`). -/
theorem copy_consensus_cyclic_reuse_strictly_lt_979
    (i bestEnd n : Nat)
    (hEnd : bestEnd < n)
    (hWrap : copyConsensusIsDirectRead979 i bestEnd n = false) :
    copyConsensusCyclicReuseIdx979 i bestEnd n < i := by
  simp only [copyConsensusIsDirectRead979, decide_eq_false_iff_not] at hWrap
  unfold copyConsensusCyclicReuseIdx979
  omega

/-- **Theorem (`copy_consensus_cyclic_reuse_equiv_mod_979`, Issue #979)**:
    For every `bestEnd < n` and output offset `i`, recursive cyclic output reuse emits the
    exact same token as direct periodic indexing `atTok (bestEnd + i % (n - bestEnd))`. -/
theorem copy_consensus_cyclic_reuse_equiv_mod_979
    (atTok : Nat → Nat) (bestEnd n : Nat) (hEnd : bestEnd < n) :
    ∀ i, copyConsensusEmitToken979 atTok bestEnd n i =
      atTok (copyConsensusContIdx979 bestEnd i n) := by
  intro i
  induction i using Nat.strongRecOn with
  | ind i ih =>
      unfold copyConsensusEmitToken979 copyConsensusContIdx979
      simp only [hEnd, ↓reduceDIte, ↓reduceIte]
      by_cases hDir : i < n - bestEnd
      · simp only [hDir, ↓reduceDIte, Nat.mod_eq_of_lt hDir]
      · simp only [hDir, ↓reduceDIte]
        have hSubLt : i - (n - bestEnd) < i := by omega
        have hRec := ih (i - (n - bestEnd)) hSubLt
        unfold copyConsensusContIdx979 at hRec
        simp only [hEnd, ↓reduceIte] at hRec
        rw [hRec]
        have hModEq : (i - (n - bestEnd)) % (n - bestEnd) = i % (n - bestEnd) := by
          rw [← Nat.add_mod_right (i - (n - bestEnd)) (n - bestEnd),
              Nat.sub_add_cancel (Nat.le_of_not_lt hDir)]
        rw [hModEq]

-- LowRustIR descriptors for `copy_consensus` (#979)

def irCopyConsensusValidInput979Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .and (.and (.lt (.lit 0) (.var "min_match")) (.lt (.lit 0) (.var "consensus_cap")))
       (.lt (.var "min_match") (.var "n"))

def irCopyConsensusValidInput979Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "copy_consensus_valid_input_979_ir"
    doc := "Lean #979 LowRustIR: returns true iff min_match > 0, consensus_cap > 0, and min_match < n."
    params := [("n", .u64), ("min_match", .u64), ("consensus_cap", .u64)]
    body := .retBool irCopyConsensusValidInput979Expr }

def irCopyConsensusMinEnd979Expr : LeanSonic.Core.LowRustIR.U64Expr :=
  .ite (.le (.lit 10) (.var "min_match"))
       (.var "min_match")
       (.max (.var "min_match") (.satSub (.satSub (.var "n") (.lit 1)) (.lit 8192)))

def irCopyConsensusMinEnd979Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "copy_consensus_min_end_979_ir"
    doc := "Lean #979 LowRustIR: lower bound of backward candidate scan (full history when min_match >= 10, else 8192-token window)."
    params := [("n", .u64), ("min_match", .u64)]
    body := .retU64 irCopyConsensusMinEnd979Expr }

def irCopyConsensusScanContinue979Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .and (.and (.and (.var "has_more") (.lt (.var "n_hits") (.lit 6)))
             (.le (.var "min_end") (.var "end_pos")))
       (.lt (.var "end_pos") (.var "n"))

def irCopyConsensusScanContinue979Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "copy_consensus_scan_continue_979_ir"
    doc := "Lean #979 LowRustIR: loop guard for backward candidate scan (proves n_hits < 6 and min_end <= end_pos < n)."
    params := [("has_more", .bool), ("end_pos", .u64), ("min_end", .u64), ("n", .u64), ("n_hits", .u64)]
    body := .retBool irCopyConsensusScanContinue979Expr }

def irCopyConsensusCanPushHit979Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .lt (.var "n_hits") (.lit 6)

def irCopyConsensusCanPushHit979Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "copy_consensus_can_push_hit_979_ir"
    doc := "Lean #979 LowRustIR: capacity guard before writing hits[n_hits] (n_hits < 6)."
    params := [("n_hits", .u64)]
    body := .retBool irCopyConsensusCanPushHit979Expr }

def irCopyConsensusExtendContinue979Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .and (.and (.lt (.var "m") (.lit 32)) (.lt (.var "m") (.var "end_pos")))
       (.lt (.var "m") (.var "n"))

def irCopyConsensusExtendContinue979Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "copy_consensus_extend_continue_979_ir"
    doc := "Lean #979 LowRustIR: loop guard for backward match extension (m < 32, m < end_pos, m < n)."
    params := [("m", .u64), ("end_pos", .u64), ("n", .u64)]
    body := .retBool irCopyConsensusExtendContinue979Expr }

def irCopyConsensusBestContinue979Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .and (.lt (.var "i") (.var "n_hits")) (.le (.var "n_hits") (.lit 6))

def irCopyConsensusBestContinue979Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "copy_consensus_best_continue_979_ir"
    doc := "Lean #979 LowRustIR: loop guard for longest-match selection (i < n_hits <= 6)."
    params := [("i", .u64), ("n_hits", .u64)]
    body := .retBool irCopyConsensusBestContinue979Expr }

def irCopyConsensusBetterHit979Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .lt (.var "best_m") (.var "cand_m")

def irCopyConsensusBetterHit979Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "copy_consensus_better_hit_979_ir"
    doc := "Lean #979 LowRustIR: strict improvement check (best_m < cand_m) preserving first longest on ties."
    params := [("cand_m", .u64), ("best_m", .u64)]
    body := .retBool irCopyConsensusBetterHit979Expr }

def irCopyConsensusAgreeContinue979Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .and (.lt (.var "i") (.var "n_hits")) (.le (.var "n_hits") (.lit 6))

def irCopyConsensusAgreeContinue979Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "copy_consensus_agree_continue_979_ir"
    doc := "Lean #979 LowRustIR: loop guard for pairwise consensus agreement (i < n_hits <= 6)."
    params := [("i", .u64), ("n_hits", .u64)]
    body := .retBool irCopyConsensusAgreeContinue979Expr }

def irCopyConsensusTakeLen979Expr : LeanSonic.Core.LowRustIR.U64Expr :=
  .ite (.eq (.var "n_hits") (.lit 0))
    (.lit 0)
    (.ite (.eq (.var "n_hits") (.lit 1))
      (.ite (.le (.lit 10) (.var "best_m"))
        (.var "single_cap")
        (.ite (.le (.lit 7) (.var "best_m")) (.min (.var "single_cap") (.lit 5)) (.lit 0)))
      (.ite (.le (.lit 10) (.var "max_agree"))
        (.min (.var "max_agree") (.var "consensus_cap"))
        (.ite (.le (.lit 3) (.var "max_agree"))
          (.min (.var "max_agree") (.max (.var "single_cap") (.lit 7)))
          (.ite (.and (.le (.satAdd (.var "second_m") (.lit 2)) (.var "best_m"))
                      (.le (.lit 8) (.var "best_m")))
            (.min (.var "single_cap") (.lit 5))
            (.lit 0)))))

def irCopyConsensusTakeLen979Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "copy_consensus_take_len_979_ir"
    doc := "Lean #979 LowRustIR: consensus draft length selector from hit count, longest match, and pairwise agreement."
    params :=
      [ ("n_hits", .u64), ("best_m", .u64), ("max_agree", .u64)
      , ("second_m", .u64), ("single_cap", .u64), ("consensus_cap", .u64) ]
    body := .retU64 irCopyConsensusTakeLen979Expr }

def irCopyConsensusEmitContinue979Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .and (.lt (.var "i") (.var "take_len")) (.lt (.var "best_end") (.var "n"))

def irCopyConsensusEmitContinue979Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "copy_consensus_emit_continue_979_ir"
    doc := "Lean #979 LowRustIR: loop guard for cyclic output emission (i < take_len and best_end < n)."
    params := [("i", .u64), ("take_len", .u64), ("best_end", .u64), ("n", .u64)]
    body := .retBool irCopyConsensusEmitContinue979Expr }

def irCopyConsensusIsDirectRead979Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .lt (.var "i") (.satSub (.var "n") (.var "best_end"))

def irCopyConsensusIsDirectRead979Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "copy_consensus_is_direct_read_979_ir"
    doc := "Lean #979 LowRustIR: true iff output offset i reads directly from history (i < n - best_end) without overflow."
    params := [("i", .u64), ("best_end", .u64), ("n", .u64)]
    body := .retBool irCopyConsensusIsDirectRead979Expr }

def irCopyConsensusCyclicReuseIdx979Expr : LeanSonic.Core.LowRustIR.U64Expr :=
  .satSub (.var "i") (.satSub (.var "n") (.var "best_end"))

def irCopyConsensusCyclicReuseIdx979Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "copy_consensus_cyclic_reuse_idx_979_ir"
    doc := "Lean #979 LowRustIR: cyclic output reuse index i - (n - best_end) (proved strictly < i when wrapping)."
    params := [("i", .u64), ("best_end", .u64), ("n", .u64)]
    body := .retU64 irCopyConsensusCyclicReuseIdx979Expr }

def irCopyConsensusContIdx979Expr : LeanSonic.Core.LowRustIR.U64Expr :=
  .ite (.lt (.var "end_pos") (.var "n"))
    (.satAdd (.var "end_pos") (.mod (.var "off") (.satSub (.var "n") (.var "end_pos"))))
    (.lit 0)

def irCopyConsensusContIdx979Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "copy_consensus_cont_idx_979_ir"
    doc := "Lean #979 LowRustIR: cyclic continuation index end_pos + off % (n - end_pos) when end_pos < n, else 0."
    params := [("end_pos", .u64), ("off", .u64), ("n", .u64)]
    body := .retU64 irCopyConsensusContIdx979Expr }

def copyConsensusLowRustIr979Fns : List LeanSonic.Core.LowRustIR.FnDecl :=
  [ irCopyConsensusValidInput979Fn
  , irCopyConsensusMinEnd979Fn
  , irCopyConsensusScanContinue979Fn
  , irCopyConsensusCanPushHit979Fn
  , irCopyConsensusExtendContinue979Fn
  , irCopyConsensusBestContinue979Fn
  , irCopyConsensusBetterHit979Fn
  , irCopyConsensusAgreeContinue979Fn
  , irCopyConsensusTakeLen979Fn
  , irCopyConsensusEmitContinue979Fn
  , irCopyConsensusIsDirectRead979Fn
  , irCopyConsensusCyclicReuseIdx979Fn
  , irCopyConsensusContIdx979Fn ]

/-- **Universal `LowRustIR` Equivalence (`ir_copy_consensus_guards_exact_979`, Issue #979)**:
    The 12 non-wrapping `#979` `copy_consensus` guard/length/index functions emitted by
    `LowRustIR` match their Lean 4 specifications identically across all inputs. -/
private theorem ir_copy_consensus_take_len_exact_979
    (env : LeanSonic.Core.LowRustIR.Env)
    (nHits bestM maxAgree secondM singleCap consensusCap : Nat)
    (h1 : env.u64Val "n_hits" = nHits) (h2 : env.u64Val "best_m" = bestM)
    (h3 : env.u64Val "max_agree" = maxAgree) (h4 : env.u64Val "second_m" = secondM)
    (h5 : env.u64Val "single_cap" = singleCap) (h6 : env.u64Val "consensus_cap" = consensusCap) :
    LeanSonic.Core.LowRustIR.evalU64 env irCopyConsensusTakeLen979Expr =
      copyConsensusTakeLen979 nHits bestM maxAgree secondM singleCap consensusCap := by
  simp only [irCopyConsensusTakeLen979Expr, copyConsensusTakeLen979,
    LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.evalBool,
    LeanSonic.Core.HardwareAxioms.u64MaxNat, h1, h2, h3, h4, h5, h6]
  have hm : Nat.min (2 ^ 64 - 1) 0 = 0 ∧ Nat.min (2 ^ 64 - 1) 1 = 1 ∧
    Nat.min (2 ^ 64 - 1) 2 = 2 ∧ Nat.min (2 ^ 64 - 1) 3 = 3 ∧ Nat.min (2 ^ 64 - 1) 5 = 5 ∧
    Nat.min (2 ^ 64 - 1) 7 = 7 ∧ Nat.min (2 ^ 64 - 1) 8 = 8 ∧ Nat.min (2 ^ 64 - 1) 10 = 10 := by
    decide
  simp only [hm]
  by_cases h0 : nHits = 0
  · simp [h0]
  by_cases h1e : nHits = 1
  · simp only [h1e, ↓reduceIte, decide_true]
    by_cases hb10 : 10 ≤ bestM
    · simp [hb10]
    · by_cases hb7 : 7 ≤ bestM <;> simp [hb10, hb7]
  simp only [h0, h1e, ↓reduceIte, decide_false]
  by_cases ha10 : 10 ≤ maxAgree
  · simp [ha10]
  by_cases ha3 : 3 ≤ maxAgree
  · simp [ha10, ha3]
  by_cases hs : LeanSonic.Core.HardwareAxioms.satAdd64 secondM 2 ≤ bestM
  · by_cases hb8 : 8 ≤ bestM <;> simp [ha10, ha3, hs, hb8]
  · simp [ha10, ha3, hs]

theorem ir_copy_consensus_guards_exact_979
    (hasMore : Bool) (n minMatch consensusCap endPos minEnd nHits m i takeLen bestEnd : Nat)
    (candM bestM maxAgree secondM singleCap : Nat) :
    let env : LeanSonic.Core.LowRustIR.Env :=
      { u64Val := fun s =>
          match s with
          | "n" => n | "min_match" => minMatch | "consensus_cap" => consensusCap
          | "end_pos" => endPos | "min_end" => minEnd | "n_hits" => nHits
          | "m" => m | "i" => i | "take_len" => takeLen | "best_end" => bestEnd
          | "cand_m" => candM | "best_m" => bestM | "max_agree" => maxAgree
          | "second_m" => secondM | "single_cap" => singleCap | _ => 0
        boolVal := fun s => match s with | "has_more" => hasMore | _ => false }
    LeanSonic.Core.LowRustIR.evalBool env irCopyConsensusValidInput979Expr =
      copyConsensusValidInput979 n minMatch consensusCap ∧
    LeanSonic.Core.LowRustIR.evalU64 env irCopyConsensusMinEnd979Expr =
      copyConsensusMinEnd979 n minMatch ∧
    LeanSonic.Core.LowRustIR.evalBool env irCopyConsensusScanContinue979Expr =
      copyConsensusScanContinue979 hasMore endPos minEnd n nHits ∧
    LeanSonic.Core.LowRustIR.evalBool env irCopyConsensusCanPushHit979Expr =
      copyConsensusCanPushHit979 nHits ∧
    LeanSonic.Core.LowRustIR.evalBool env irCopyConsensusExtendContinue979Expr =
      copyConsensusExtendContinue979 m endPos n ∧
    LeanSonic.Core.LowRustIR.evalBool env irCopyConsensusBestContinue979Expr =
      copyConsensusBestContinue979 i nHits ∧
    LeanSonic.Core.LowRustIR.evalBool env irCopyConsensusBetterHit979Expr =
      copyConsensusBetterHit979 candM bestM ∧
    LeanSonic.Core.LowRustIR.evalBool env irCopyConsensusAgreeContinue979Expr =
      copyConsensusAgreeContinue979 i nHits ∧
    LeanSonic.Core.LowRustIR.evalU64 env irCopyConsensusTakeLen979Expr =
      copyConsensusTakeLen979 nHits bestM maxAgree secondM singleCap consensusCap ∧
    LeanSonic.Core.LowRustIR.evalBool env irCopyConsensusEmitContinue979Expr =
      copyConsensusEmitContinue979 i takeLen bestEnd n ∧
    LeanSonic.Core.LowRustIR.evalBool env irCopyConsensusIsDirectRead979Expr =
      copyConsensusIsDirectRead979 i bestEnd n ∧
    LeanSonic.Core.LowRustIR.evalU64 env irCopyConsensusCyclicReuseIdx979Expr =
      copyConsensusCyclicReuseIdx979 i bestEnd n := by
  have hm : Nat.min (2 ^ 64 - 1) 0 = 0 ∧ Nat.min (2 ^ 64 - 1) 1 = 1 ∧
    Nat.min (2 ^ 64 - 1) 6 = 6 ∧ Nat.min (2 ^ 64 - 1) 10 = 10 ∧
    Nat.min (2 ^ 64 - 1) 32 = 32 ∧ Nat.min (2 ^ 64 - 1) 8192 = 8192 := by decide
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_,
    ir_copy_consensus_take_len_exact_979 _ nHits bestM maxAgree secondM singleCap consensusCap
      rfl rfl rfl rfl rfl rfl, ?_, ?_, ?_⟩
  · simp [irCopyConsensusValidInput979Expr, copyConsensusValidInput979,
      LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.evalBool,
      LeanSonic.Core.HardwareAxioms.u64MaxNat, hm]
  · unfold copyConsensusMinEnd979 copyConsensusScanWindow979
    simp only [irCopyConsensusMinEnd979Expr, LeanSonic.Core.LowRustIR.evalU64,
      LeanSonic.Core.LowRustIR.evalBool, LeanSonic.Core.HardwareAxioms.u64MaxNat, hm]
    by_cases h10 : 10 ≤ minMatch <;> simp [h10]
  · simp only [irCopyConsensusScanContinue979Expr, copyConsensusScanContinue979,
      copyConsensusMaxHits979, LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.evalBool,
      LeanSonic.Core.HardwareAxioms.u64MaxNat, hm]; rfl
  · simp only [irCopyConsensusCanPushHit979Expr, copyConsensusCanPushHit979,
      copyConsensusMaxHits979, LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.evalBool,
      LeanSonic.Core.HardwareAxioms.u64MaxNat, hm]; rfl
  · simp only [irCopyConsensusExtendContinue979Expr, copyConsensusExtendContinue979,
      copyConsensusMaxMatch979, LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.evalBool,
      LeanSonic.Core.HardwareAxioms.u64MaxNat, hm]; rfl
  · simp only [irCopyConsensusBestContinue979Expr, copyConsensusBestContinue979,
      copyConsensusMaxHits979, LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.evalBool,
      LeanSonic.Core.HardwareAxioms.u64MaxNat, hm]; rfl
  · simp [irCopyConsensusBetterHit979Expr, copyConsensusBetterHit979,
      LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.evalBool]
  · simp only [irCopyConsensusAgreeContinue979Expr, copyConsensusAgreeContinue979,
      copyConsensusMaxHits979, LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.evalBool,
      LeanSonic.Core.HardwareAxioms.u64MaxNat, hm]; rfl
  · simp [irCopyConsensusEmitContinue979Expr, copyConsensusEmitContinue979,
      LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.evalBool]
  · simp [irCopyConsensusIsDirectRead979Expr, copyConsensusIsDirectRead979,
      LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.evalBool]
  · simp [irCopyConsensusCyclicReuseIdx979Expr, copyConsensusCyclicReuseIdx979,
      LeanSonic.Core.LowRustIR.evalU64]

/-- **Universal `LowRustIR` Equivalence (`ir_copy_consensus_cont_idx_exact_979`, Issue #979)**:
    For every valid `u64` history length `n ≤ u64MaxNat`, the emitted
    `copy_consensus_cont_idx_979_ir` matches `copyConsensusContIdx979` with zero saturation. -/
theorem ir_copy_consensus_cont_idx_exact_979
    (endPos off n : Nat) (hN : n ≤ LeanSonic.Core.HardwareAxioms.u64MaxNat) :
    let env : LeanSonic.Core.LowRustIR.Env :=
      { u64Val := fun s =>
          match s with
          | "end_pos" => endPos
          | "off" => off
          | "n" => n
          | _ => 0
        boolVal := fun _ => false }
    LeanSonic.Core.LowRustIR.evalU64 env irCopyConsensusContIdx979Expr =
      copyConsensusContIdx979 endPos off n := by
  have hMin0 : Nat.min (2 ^ 64 - 1) 0 = 0 := by decide
  simp only [irCopyConsensusContIdx979Expr, copyConsensusContIdx979,
    LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.evalBool,
    LeanSonic.Core.HardwareAxioms.u64MaxNat, hMin0]
  by_cases hE : endPos < n
  · have hNe : (n - endPos == 0) = false := by
      simp [beq_eq_false_iff_ne]
      omega
    have hModLt : off % (n - endPos) < n - endPos := Nat.mod_lt off (by omega)
    have hSumLe : endPos + off % (n - endPos) ≤ 2 ^ 64 - 1 := by
      unfold LeanSonic.Core.HardwareAxioms.u64MaxNat at hN
      omega
    simp only [hE, decide_true, ↓reduceIte, hNe, Bool.false_eq_true,
      LeanSonic.Core.HardwareAxioms.satAdd64, LeanSonic.Core.HardwareAxioms.u64MaxNat]
    exact Nat.min_eq_right hSumLe
  · simp [hE]

/-- Prefer the neural drafter only on a short, nearby match before a copy streak starts.
    Rust supplies the acceptance decision and uses u64::MAX for an unknown anchor. -/
def irDflash2DeclineSuffixExpr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .and (.var "high_acceptance")
    (.and (.lt (.var "match_len") (.lit 32))
      (.and (.le (.lit 4) (.var "burst_len"))
        (.and (.eq (.var "copy_streak") (.lit 0)) (.le (.var "distance") (.lit 256)))))

def irDflash2DeclineSuffixFn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "dflash2_decline_suffix_ir"
    doc := "Keep distant, unlocated, long or consecutive copies when selecting DFlash2 drafts."
    params := [("high_acceptance", .bool), ("match_len", .u64), ("burst_len", .u64),
               ("copy_streak", .u64), ("distance", .u64)]
    body := .retBool irDflash2DeclineSuffixExpr }

/-- Exact selection criterion for all lengths, streaks and anchor distances. -/
theorem ir_dflash2_decline_suffix_exact
    (highAcceptance : Bool) (matchLen burstLen copyStreak distance : Nat) :
    let env : LeanSonic.Core.LowRustIR.Env :=
      { u64Val := fun s =>
          if s == "match_len" then matchLen
          else if s == "burst_len" then burstLen
          else if s == "copy_streak" then copyStreak
          else if s == "distance" then distance
          else 0
        boolVal := fun s => if s == "high_acceptance" then highAcceptance else false }
    LeanSonic.Core.LowRustIR.evalBool env irDflash2DeclineSuffixExpr = true ↔
      highAcceptance = true ∧ matchLen < 32 ∧ 4 ≤ burstLen ∧ copyStreak = 0 ∧ distance ≤ 256 := by
  have h32 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 32 = 32 := by decide
  have h4 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 4 = 4 := by decide
  have h256 : Nat.min LeanSonic.Core.HardwareAxioms.u64MaxNat 256 = 256 := by decide
  simp [irDflash2DeclineSuffixExpr, LeanSonic.Core.LowRustIR.evalBool,
    LeanSonic.Core.LowRustIR.evalU64, h32, h4, h256]

end LeanSonic.Proofs
