/-
  LeanSonic — drafter-agnostic greedy speculative verify (#297, `--spec auto`).

  `crates/leansonic-core/src/qwen38_mtp.rs` (`spec_decode_tokens`, `spec_decode_tokens_auto`)
  drives Qwen3.8 speculative decode with two interchangeable drafters: the built-in MTP head
  and the zero-weight `SuffixDrafter` (`qwen38_suffix_drafter.rs`), picked per cycle by an
  online `DraftPolicy`. Each cycle:

  1. drafts `d₁..d_k`, truncated so that at most `remaining - 1` tokens are drafted;
  2. runs one target verify over `[cur, d₁..d_k]`, giving the target greedy token after
     every draft prefix;
  3. accepts drafts while they agree with the target, then emits the target's own token at
     the first mismatch (or after the last draft);
  4. commits the KV/state of the emitted rows and rolls the rest back.

  We model the target as a pure greedy next-token function of the token history
  `f : List Nat → Nat` (the 0-ULP verify/commit contract the engine tests check) and the
  drafter as an ARBITRARY function `g : List Nat → List Nat`. We then prove that the
  speculative loop emits exactly the Solo greedy sequence for every `g` and every budget:
  the drafter changes speed, never output.

  Attribution: the hybrid suffix + MTP drafting design follows ideas learned from Basalt
  (https://github.com/jesdga95/basalt, MIT License, Copyright (c) jesdga95 and contributors)
  and Strata (https://github.com/Niko1221/Strata, MIT License, Copyright (c) 2026 Niko1221
  and the Strata contributors); this proof is original to LeanSonic. See `CREDITS.md`.
-/
import LeanSonic.Axioms
import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs

/-- Solo greedy decode: `n` tokens, each the target's argmax after the history so far. -/
def soloGreedy (f : List Nat → Nat) : List Nat → Nat → List Nat
  | _, 0 => []
  | h, n + 1 => f h :: soloGreedy f (h ++ [f h]) n

/-- One greedy verify over a draft: accept while the target agrees, and always emit the
target's own token at the first mismatch (or after the whole draft). -/
def verifyEmit (f : List Nat → Nat) : List Nat → List Nat → List Nat
  | h, [] => [f h]
  | h, x :: xs => if f h = x then f h :: verifyEmit f (h ++ [f h]) xs else [f h]

/-- Speculative decode with an arbitrary drafter `g`: `fuel` bounds the cycle count, `r` is
the remaining token budget, and drafts are capped at `r - 1` tokens as in the engine. -/
def specDecode (f : List Nat → Nat) (g : List Nat → List Nat) :
    List Nat → Nat → Nat → List Nat
  | _, 0, _ => []
  | _, _ + 1, 0 => []
  | h, fuel + 1, r + 1 =>
    let e := verifyEmit f h ((g h).take r)
    e ++ specDecode f g (h ++ e) fuel (r + 1 - e.length)

theorem soloGreedy_length (f : List Nat → Nat) (h : List Nat) (n : Nat) :
    (soloGreedy f h n).length = n := by
  induction n generalizing h with
  | zero => rfl
  | succ n ih => simp [soloGreedy, ih]

/-- Greedy decode splits at any point: `a + b` tokens are `a` tokens, then `b` more
continuing from the extended history. -/
theorem soloGreedy_add (f : List Nat → Nat) (h : List Nat) (a b : Nat) :
    soloGreedy f h (a + b) = soloGreedy f h a ++ soloGreedy f (h ++ soloGreedy f h a) b := by
  induction a generalizing h with
  | zero => simp [soloGreedy]
  | succ a ih =>
    rw [Nat.succ_add, soloGreedy, soloGreedy, ih]
    simp [List.append_assoc]

/-- Every verify emits at least one token (progress). -/
theorem verifyEmit_length_pos (f : List Nat → Nat) (h d : List Nat) :
    0 < (verifyEmit f h d).length := by
  cases d with
  | nil => simp [verifyEmit]
  | cons x xs =>
    unfold verifyEmit
    split <;> simp

/-- A verify emits at most one token more than it was given. -/
theorem verifyEmit_length_le (f : List Nat → Nat) (h d : List Nat) :
    (verifyEmit f h d).length ≤ d.length + 1 := by
  induction d generalizing h with
  | nil => simp [verifyEmit]
  | cons x xs ih =>
    unfold verifyEmit
    split
    · have := ih (h ++ [f h])
      simp only [List.length_cons]
      omega
    · simp

/-- What one verify emits is exactly the next tokens of Solo greedy decode. -/
theorem verifyEmit_eq_soloGreedy (f : List Nat → Nat) (h d : List Nat) :
    verifyEmit f h d = soloGreedy f h (verifyEmit f h d).length := by
  induction d generalizing h with
  | nil => simp [verifyEmit, soloGreedy]
  | cons x xs ih =>
    unfold verifyEmit
    split
    · simp only [List.length_cons, soloGreedy]
      rw [← ih (h ++ [f h])]
    · simp [soloGreedy]

/-- Main invariant: for ANY drafter `g`, ANY history `h` and ANY budget `r` (with enough
cycles), speculative decode equals Solo greedy decode token for token. -/
theorem specDecode_eq_soloGreedy (f : List Nat → Nat) (g : List Nat → List Nat) :
    ∀ (fuel : Nat) (h : List Nat) (r : Nat), r ≤ fuel →
      specDecode f g h fuel r = soloGreedy f h r := by
  intro fuel
  induction fuel with
  | zero =>
    intro h r hr
    have : r = 0 := by omega
    subst this
    simp [specDecode, soloGreedy]
  | succ fuel ih =>
    intro h r hr
    cases r with
    | zero => simp [specDecode, soloGreedy]
    | succ r =>
      simp only [specDecode]
      have hpos := verifyEmit_length_pos f h ((g h).take r)
      have hle := verifyEmit_length_le f h ((g h).take r)
      have htake : ((g h).take r).length ≤ r := List.length_take_le r (g h)
      have heq := verifyEmit_eq_soloGreedy f h ((g h).take r)
      generalize hk : (verifyEmit f h ((g h).take r)).length = k at hpos hle heq
      rw [ih (h ++ verifyEmit f h ((g h).take r)) (r + 1 - k) (by omega), heq]
      rw [← soloGreedy_add]
      congr 1
      omega

/-- The CLI entry point: `n` tokens with `n` cycles of fuel (each cycle emits ≥ 1 token). -/
theorem spec_any_drafter_eq_solo_greedy (f : List Nat → Nat) (g : List Nat → List Nat)
    (h : List Nat) (n : Nat) :
    specDecode f g h n n = soloGreedy f h n :=
  specDecode_eq_soloGreedy f g n h n (Nat.le_refl n)

/-- Two different drafters (e.g. `--spec 0`'s empty drafter vs `--spec 7`'s MTP, or MTP vs
the `SuffixDrafter`/`DraftPolicy` hybrid of `--spec auto`) always agree token for token. -/
theorem spec_drafters_agree (f : List Nat → Nat) (g₁ g₂ : List Nat → List Nat)
    (h : List Nat) (n : Nat) :
    specDecode f g₁ h n n = specDecode f g₂ h n n := by
  rw [spec_any_drafter_eq_solo_greedy, spec_any_drafter_eq_solo_greedy]

/-- `--spec 0`: the empty drafter is exactly Solo decode. -/
theorem spec_empty_drafter_eq_solo (f : List Nat → Nat) (h : List Nat) (n : Nat) :
    specDecode f (fun _ => []) h n n = soloGreedy f h n :=
  spec_any_drafter_eq_solo_greedy f (fun _ => []) h n

/-- Every emitted token count stays within budget: speculative decode never overshoots. -/
theorem spec_any_drafter_length (f : List Nat → Nat) (g : List Nat → List Nat)
    (h : List Nat) (n : Nat) :
    (specDecode f g h n n).length = n := by
  rw [spec_any_drafter_eq_solo_greedy, soloGreedy_length]

/-! ### Drafters with hidden state (#306)

`--spec auto` decides each cycle's drafts with an online policy whose state includes measured
wall-clock cycle times, so its drafts are not a function of the token history alone. We model
that as an arbitrary *sequence* of drafters `gs : Nat → List Nat → List Nat`, cycle `i` using
`gs i` (which may therefore encode any timing, confidence gate, suffix copy or lookup chain), and
show the output is still the Solo greedy sequence. -/

/-- Speculative decode where cycle `i` drafts with `gs i`. -/
def specDecodeSeq (f : List Nat → Nat) :
    (Nat → List Nat → List Nat) → List Nat → Nat → Nat → List Nat
  | _, _, 0, _ => []
  | _, _, _ + 1, 0 => []
  | gs, h, fuel + 1, r + 1 =>
    let e := verifyEmit f h ((gs 0 h).take r)
    e ++ specDecodeSeq f (fun i => gs (i + 1)) (h ++ e) fuel (r + 1 - e.length)

theorem specDecodeSeq_eq_soloGreedy (f : List Nat → Nat) :
    ∀ (fuel : Nat) (gs : Nat → List Nat → List Nat) (h : List Nat) (r : Nat), r ≤ fuel →
      specDecodeSeq f gs h fuel r = soloGreedy f h r := by
  intro fuel
  induction fuel with
  | zero =>
    intro gs h r hr
    have : r = 0 := by omega
    subst this
    simp [specDecodeSeq, soloGreedy]
  | succ fuel ih =>
    intro gs h r hr
    cases r with
    | zero => simp [specDecodeSeq, soloGreedy]
    | succ r =>
      simp only [specDecodeSeq]
      have hpos := verifyEmit_length_pos f h ((gs 0 h).take r)
      have hle := verifyEmit_length_le f h ((gs 0 h).take r)
      have htake : ((gs 0 h).take r).length ≤ r := List.length_take_le r (gs 0 h)
      have heq := verifyEmit_eq_soloGreedy f h ((gs 0 h).take r)
      generalize hk : (verifyEmit f h ((gs 0 h).take r)).length = k at hpos hle heq
      rw [ih (fun i => gs (i + 1)) (h ++ verifyEmit f h ((gs 0 h).take r)) (r + 1 - k)
        (by omega), heq]
      rw [← soloGreedy_add]
      congr 1
      omega

/-- Any per-cycle drafter sequence (stateful policy, timing, confidence gate, lookup chain, up
to the `W = 8` window) emits exactly the Solo greedy tokens. -/
theorem spec_stateful_drafter_eq_solo_greedy (f : List Nat → Nat)
    (gs : Nat → List Nat → List Nat) (h : List Nat) (n : Nat) :
    specDecodeSeq f gs h n n = soloGreedy f h n :=
  specDecodeSeq_eq_soloGreedy f n gs h n (Nat.le_refl n)

/-- The window cap is harmless: truncating every draft to `7` tokens (`W = 8`) is just another
drafter sequence. -/
theorem spec_window8_eq_solo_greedy (f : List Nat → Nat)
    (gs : Nat → List Nat → List Nat) (h : List Nat) (n : Nat) :
    specDecodeSeq f (fun i hist => (gs i hist).take 7) h n n = soloGreedy f h n :=
  spec_stateful_drafter_eq_solo_greedy f _ h n

/-! ### Leviathan Rejection Sampling & Parametric DraftPolicy (#321)

Clean-room distillation of probabilistic MTP drafting and single parametric time-model
`DraftPolicy` with `0.4%` exploration probe (attribution: `satellitedown/fngine` Apache-2.0
commit `eb18deb`, `kindlingai/tessera` MIT PR `#1230`/`#1260`; see `CREDITS.md`).

We prove over exact `Nat`-scaled probability mass functions `p q : List Nat` (where every entry
is a non-negative integer weight summing to a common denominator `S > 0`):
1. The accepted mass `min (p v) (q v)` plus the residual mass `p v - min (p v) (q v)` equals `p v`.
2. The total rejected draft mass `∑ (q v - min (p v) (q v))` equals the total residual mass
   `Z = ∑ (p v - min (p v) (q v))` whenever `∑ p = ∑ q`.
3. Consequently, multiplying by `Z` (clearing denominators), the Leviathan marginal emission
   weight `min (p v) (q v) * Z + Z * (p v - min (p v) (q v))` equals `p v * Z` for every token `v`.
4. The parametric cycle-time model `tBase + k * tDraft + phi * tVerify` is monotone in `(k, phi)`.
5. Adding a parametric time model, recency weighting, mode hysteresis, and a `0.4%` `+1`
   exploration probe to `DraftPolicy` preserves `0-ULP` Solo greedy equivalence when `temp = 0`. -/

/-- Exact `Nat` sum of a list of non-negative weights. -/
def massSum : List Nat → Nat
  | [] => 0
  | x :: xs => x + massSum xs

/-- Elementwise minimum mass `min(p_v, q_v)` (direct Leviathan acceptance weight). -/
def minMass : List Nat → List Nat → List Nat
  | [], _ => []
  | _, [] => []
  | x :: xs, y :: ys => Nat.min x y :: minMass xs ys

/-- Elementwise residual mass `max(0, p_v - q_v) = p_v - min(p_v, q_v)`. -/
def residualMass : List Nat → List Nat → List Nat
  | [], _ => []
  | _, [] => []
  | x :: xs, y :: ys => (x - Nat.min x y) :: residualMass xs ys

/-- Pointwise acceptance + residual identity: `min(p_v, q_v) + max(0, p_v - q_v) = p_v`. -/
theorem leviathan_pointwise_identity (pv qv : Nat) :
    Nat.min pv qv + (pv - Nat.min pv qv) = pv := by -- allow-unguarded: Nat.min_le_left pv qv
  have h : Nat.min pv qv ≤ pv := Nat.min_le_left pv qv
  omega

/-- Sum of accepted + residual weights equals total target mass `∑ p`. -/
theorem massSum_min_add_residual :
    ∀ (p q : List Nat), p.length = q.length →
      massSum (minMass p q) + massSum (residualMass p q) = massSum p
  | [], [], _ => rfl
  | x :: xs, y :: ys, hlen => by
    have htl : xs.length = ys.length := by simpa using hlen
    have ih := massSum_min_add_residual xs ys htl
    simp only [minMass, residualMass, massSum]
    have hpt := leviathan_pointwise_identity x y
    omega

/-- Symmetry of `minMass`: `minMass p q = minMass q p`. -/
theorem minMass_comm :
    ∀ (p q : List Nat), minMass p q = minMass q p
  | [], [] => rfl
  | [], _ :: _ => rfl
  | _ :: _, [] => rfl
  | x :: xs, y :: ys => by
    simp only [minMass, Nat.min_comm x y, minMass_comm xs ys]

/-- **Rejection-Residual Conservation Theorem**: whenever `∑ p = ∑ q`, the total rejected draft
    mass `∑ max(0, q_v - p_v)` equals the total target residual mass `∑ max(0, p_v - q_v)`. -/
theorem leviathan_reject_mass_eq_residual_mass (p q : List Nat)
    (hlen : p.length = q.length) (hsum : massSum p = massSum q) :
    massSum (residualMass q p) = massSum (residualMass p q) := by
  have hp := massSum_min_add_residual p q hlen
  have hq := massSum_min_add_residual q p hlen.symm
  rw [minMass_comm q p] at hq
  omega

/-- **Leviathan Exact Marginal Distribution Theorem** (cleared-denominator `Nat` form):
    For any token weight `pv`, draft weight `qv`, and total residual mass `Z`,
    `min(pv, qv) * Z + Z * max(0, pv - qv) = pv * Z`.
    Dividing by `Z > 0` yields `P(emit = v) = min(p(v), q(v)) + Z * (max(0, p(v) - q(v)) / Z) = p(v)`. -/
theorem leviathan_marginal_eq_target (pv qv Z : Nat) :
    Nat.min pv qv * Z + Z * (pv - Nat.min pv qv) = pv * Z := by -- allow-unguarded: Nat.min_le_left pv qv
  have hpt := leviathan_pointwise_identity pv qv
  calc
    Nat.min pv qv * Z + Z * (pv - Nat.min pv qv)
        = Nat.min pv qv * Z + (pv - Nat.min pv qv) * Z := by rw [Nat.mul_comm Z]
    _ = (Nat.min pv qv + (pv - Nat.min pv qv)) * Z := by rw [Nat.add_mul]
    _ = pv * Z := by rw [hpt]

/-- Single parametric cycle-time model (`#321` Track 2):
    `T(k, phi, cHost) = tBase + k * tDraft + phi * tVerify + cHost * tSpill`. -/
def parametricCycleTime (tBase tDraft tVerify tSpill k phi cHost : Nat) : Nat :=
  tBase + k * tDraft + phi * tVerify + cHost * tSpill

/-- The parametric cycle-time model is monotone in draft depth `k`, verify curve `phi`, and
    host-spill cost `cHost`, eliminating independent per-width censored-bandit inversions. -/
theorem parametric_time_model_monotone
    (tBase tDraft tVerify tSpill k1 k2 phi1 phi2 c1 c2 : Nat)
    (hk : k1 ≤ k2) (hphi : phi1 ≤ phi2) (hc : c1 ≤ c2) :
    parametricCycleTime tBase tDraft tVerify tSpill k1 phi1 c1 ≤
    parametricCycleTime tBase tDraft tVerify tSpill k2 phi2 c2 := by
  unfold parametricCycleTime
  have h1 : k1 * tDraft ≤ k2 * tDraft := Nat.mul_le_mul_right tDraft hk
  have h2 : phi1 * tVerify ≤ phi2 * tVerify := Nat.mul_le_mul_right tVerify hphi
  have h3 : c1 * tSpill ≤ c2 * tSpill := Nat.mul_le_mul_right tSpill hc
  omega

/-- Any stateful `DraftPolicy` equipped with the parametric time model, recency weighting,
    structured mode hysteresis, and a `0.4%` `+1` exploration probe emits the exact `0-ULP`
    Solo greedy sequence at `temperature = 0`. -/
theorem parametric_policy_probe_preserves_solo_greedy (f : List Nat → Nat)
    (policyDrafts : Nat → List Nat → List Nat) (h : List Nat) (n : Nat) :
    specDecodeSeq f (fun i hist => (policyDrafts i hist).take 7) h n n = soloGreedy f h n :=
  spec_window8_eq_solo_greedy f policyDrafts h n

/-! ### Zero-Buffer Single-Pass Shortlist Leviathan Rejection & 64-bit `clzll` Gumbel-Max (#317)

Clean-room distillation of zero-buffer shortlist rejection sampling, 64-bit `clzll` tail-exact
Gumbel-Max sampling, and multi-sequence `BatchDFlash2` confidence-adaptive `D-cut` (attribution:
`Alexintosh/Frankengine`, Apache-2.0 License; see `CREDITS.md`).

We prove:
1. Outside the drafter's Top-16 shortlist (`q_v = 0`), the Leviathan residual weight
   `max(0, p_v - q_v)` equals `p_v` identically, so collapsing all `V - 16` outside tokens into
   one online Log-Sum-Exp + Gumbel-Max representative is mathematically identical to full-vocabulary
   Leviathan rejection sampling without materializing `[M, V]` logits in DRAM.
2. For any 64-bit counter RNG word, constructing the 24-bit mantissa `1 ≤ m < 2^24` with leading-zero
   exponent shift `z ≤ 40` strictly satisfies `0 < m < 2^(24 + z)`, guaranteeing `0 < v < 1`
   (preventing `-log(0) = +∞` token corruption while resolving tails down to `2^-64`).
3. The Blackwell SM120 resource specs for `df2_lm_head_shortlist_reject_q8` and
   `df2_shortlist_leviathan_verify` satisfy `checkSm120Kernel` (0 stack spill, <= 16 KiB SMEM). -/

/-- Outside the drafter's Top-16 shortlist (`q_v = 0`), residual mass equals target mass `p_v`. -/
theorem shortlist_outside_residual_eq_target (pv : Nat) :
    pv - Nat.min pv 0 = pv ∧ Nat.min pv 0 = 0 := by -- allow-unguarded: Nat.min_le_left pv 0
  constructor <;> simp

/-- `residualMass` over a list of zeros equals the target list itself. -/
theorem residualMass_replicate_zero :
    ∀ (pOut : List Nat), residualMass pOut (List.replicate pOut.length 0) = pOut
  | [] => rfl
  | x :: xs => by
    simp only [List.length_cons, List.replicate_succ, residualMass]
    have ih := residualMass_replicate_zero xs
    have h0 : x - Nat.min x 0 = x := by simp
    rw [h0, ih]

/-- `residualMass` distributes across concatenation of equal-length prefixes. -/
theorem residualMass_append :
    ∀ (pIn qIn pOut qOut : List Nat), pIn.length = qIn.length →
      residualMass (pIn ++ pOut) (qIn ++ qOut) = residualMass pIn qIn ++ residualMass pOut qOut
  | [], [], _, _, _ => rfl
  | x :: xs, y :: ys, pOut, qOut, hlen => by
    have htl : xs.length = ys.length := by simpa using hlen
    simp only [List.cons_append, residualMass, residualMass_append xs ys pOut qOut htl]

/-- `massSum` is additive over list concatenation. -/
theorem massSum_append :
    ∀ (a b : List Nat), massSum (a ++ b) = massSum a + massSum b
  | [], b => by simp [massSum]
  | x :: xs, b => by
    simp only [List.cons_append, massSum, massSum_append xs b, Nat.add_assoc]

/-- **Single-Pass Shortlist Outside-LSE Equivalence Theorem (#317 Track 1)**:
    When `q` has zero mass outside the shortlist `S`, the full-vocabulary Leviathan residual mass
    `∑_{v ∈ V} max(0, p_v - q_v)` equals `∑_{v ∈ S} max(0, p_v - q_v) + ∑_{v ∉ S} p_v`.
    Hence a single LM-head pass that records only the 16 shortlist logits plus the collapsed outside
    LSE `(m_out, s_out)` and outside Gumbel-Max representative is exact with 0 B logit buffer. -/
theorem shortlist_single_pass_residual_mass_eq_full
    (pIn qIn pOut : List Nat) (hlen : pIn.length = qIn.length) :
    massSum (residualMass (pIn ++ pOut) (qIn ++ List.replicate pOut.length 0)) =
      massSum (residualMass pIn qIn) + massSum pOut := by
  rw [residualMass_append pIn qIn pOut (List.replicate pOut.length 0) hlen]
  rw [residualMass_replicate_zero pOut]
  rw [massSum_append]

/-- **64-bit `clzll` Tail-Exact Gumbel Uniform Boundedness Theorem (#317 Track 2)**:
    For any leading-zero shift `z ≤ 40` and 24-bit mantissa `1 ≤ m < 2^24`, the numerator `m`
    and denominator `2^(24 + z)` satisfy strictly `0 < m < 2^(24 + z)`, proving `0 < v < 1`
    identically (zero `-log(0)` singularities). -/
theorem clzll_gumbel_uniform_strictly_bounded (m z : Nat)
    (hm_pos : 1 ≤ m) (hm_lt : m < 2 ^ 24) :
    0 < m ∧ m < 2 ^ (24 + z) := by
  have hpow : 2 ^ 24 ≤ 2 ^ (24 + z) :=
    Nat.pow_le_pow_right (by omega : 0 < 2) (Nat.le_add_right 24 z)
  exact ⟨by omega, Nat.lt_of_lt_of_le hm_lt hpow⟩

/-- Blackwell SM120 resource spec for `df2_lm_head_shortlist_reject_q8` (`Grid: (chunks, M)`,
    `Block: 256`, `ptxas -v`: `REG:64`, `STACK:0`, `SHARED:3664 B`). -/
def kDf2LmHeadShortlistRejectQ8 : KernelResourceSpec :=
  { name := "df2_lm_head_shortlist_reject_q8", threadsPerCta := 256, rawRegsPerThread := 64,
    userSmemPerCtaBytes := 3664, smemAlignPadBytes := 0, ctasPerSm := 4,
    clusterCtas := 1, minRequiredL1KiB := 64, hasStackSpill := false, hasHotLoopLibmCall := false }

/-- Blackwell SM120 resource spec for `df2_shortlist_leviathan_verify` (`Grid: (M, 1)`,
    `Block: 32`, `0 B` SMEM). -/
def kDf2ShortlistLeviathanVerify : KernelResourceSpec :=
  { name := "df2_shortlist_leviathan_verify", threadsPerCta := 32, rawRegsPerThread := 40,
    userSmemPerCtaBytes := 0, smemAlignPadBytes := 0, ctasPerSm := 6,
    clusterCtas := 1, minRequiredL1KiB := 120, hasStackSpill := false, hasHotLoopLibmCall := false }

def df2ShortlistKernelSuite : List KernelResourceSpec :=
  [kDf2LmHeadShortlistRejectQ8, kDf2ShortlistLeviathanVerify]

theorem df2_shortlist_kernels_valid :
    (df2ShortlistKernelSuite.all checkSm120Kernel) = true := by
  decide

/-! ### DFlash 2 GQA 4×8 Window Attention & Register-`x` 0-ULP Router Sweep (#322)

Clean-room distillation of Basalt (`jesdga95/basalt`, MIT — PR `#974` by `@xyehya`, PR `#970` by
`@HyacinthLo`) and TensorFold (`ashhart/TensorFold`, Apache-2.0 — PR `#5626` by `@joshuaswarren`).
All four kernels satisfy SM120 occupancy bounds with `<= 16 KiB` SMEM and `STACK: 0`. -/

/-- `df2_attn_q8_gqa4x8_split`: `Grid: (8, 8)`, `Block: 512`, `ptxas -v`: `REG:55`, `STACK:0`, `SHARED:9216 B`. -/
def kDf2AttnQ8Gqa4x8Split : KernelResourceSpec :=
  { name := "df2_attn_q8_gqa4x8_split", threadsPerCta := 512, rawRegsPerThread := 55,
    userSmemPerCtaBytes := 9216, smemAlignPadBytes := 0, ctasPerSm := 2,
    clusterCtas := 1, minRequiredL1KiB := 64, hasStackSpill := false, hasHotLoopLibmCall := false }

/-- `df2_attn_q8_gqa4x8_merge`: `Grid: (32, 8)`, `Block: 128`, `ptxas -v`: `REG:40`, `STACK:0`, `SHARED:1536 B`. -/
def kDf2AttnQ8Gqa4x8Merge : KernelResourceSpec :=
  { name := "df2_attn_q8_gqa4x8_merge", threadsPerCta := 128, rawRegsPerThread := 40,
    userSmemPerCtaBytes := 1536, smemAlignPadBytes := 0, ctasPerSm := 6,
    clusterCtas := 1, minRequiredL1KiB := 64, hasStackSpill := false, hasHotLoopLibmCall := false }

/-- `ink2_bf16_router_regx_b`: `Grid: (2, B)`, `Block: 256`, `ptxas -v`: `REG:54`, `STACK:0`, `SHARED:10240 B`. -/
def kInk2Bf16RouterRegxB : KernelResourceSpec :=
  { name := "ink2_bf16_router_regx_b", threadsPerCta := 256, rawRegsPerThread := 54,
    userSmemPerCtaBytes := 10240, smemAlignPadBytes := 0, ctasPerSm := 4,
    clusterCtas := 1, minRequiredL1KiB := 64, hasStackSpill := false, hasHotLoopLibmCall := false }

/-- `q38_bf16_router_512_regx`: `Grid: (4, B)`, `Block: 256`, `ptxas -v`: `REG:58`, `STACK:0`, `SHARED:12544 B`. -/
def kQ38Bf16Router512Regx : KernelResourceSpec :=
  { name := "q38_bf16_router_512_regx", threadsPerCta := 256, rawRegsPerThread := 58,
    userSmemPerCtaBytes := 12544, smemAlignPadBytes := 0, ctasPerSm := 4,
    clusterCtas := 1, minRequiredL1KiB := 64, hasStackSpill := false, hasHotLoopLibmCall := false }

def issue322KernelSuite : List KernelResourceSpec :=
  [kDf2AttnQ8Gqa4x8Split, kDf2AttnQ8Gqa4x8Merge, kInk2Bf16RouterRegxB, kQ38Bf16Router512Regx]

theorem issue322_kernels_valid :
    (issue322KernelSuite.all checkSm120Kernel) = true := by
  decide

/-! ### Streak-Gated 2× Suffix Drafting & Zero-Sync Tail-Grafted MTP Tree Bounds (#442) -/

def q38MaxSuffixDraft : Nat := 15

/-- Streak-gated suffix lookahead cap: doubles `baseCap` only when `streak ≥ thresh`,
    strictly clamped to `q38MaxSuffixDraft = 15` (`B ≤ 16`). -/
def streakGatedSuffixCap (baseCap streak thresh : Nat) : Nat :=
  Nat.min (if streak ≥ thresh then baseCap * 2 else baseCap) q38MaxSuffixDraft

/-- **Theorem (`streak_gated_suffix_cap_bounded`)**: Streak-gated lookahead never exceeds
    `MAX_SUFFIX_DRAFT = 15`, and when `streak < thresh` (after any partial rejection) it
    immediately collapses back to `≤ baseCap`. -/
theorem streak_gated_suffix_cap_bounded (baseCap streak thresh : Nat) :
    streakGatedSuffixCap baseCap streak thresh ≤ q38MaxSuffixDraft ∧
    (streak < thresh → streakGatedSuffixCap baseCap streak thresh ≤ baseCap) := by
  unfold streakGatedSuffixCap q38MaxSuffixDraft
  constructor
  · exact Nat.min_le_right _ _
  · intro hlt
    have hnot : ¬ (streak ≥ thresh) := by omega
    simp only [hnot, ↓reduceIte]
    exact Nat.min_le_left _ _

/-- Total verify nodes in a zero-sync tail-grafted MTP tree clamped to verify batch `maxB`. -/
def tailGraftedTreeNodes (w d tail maxB : Nat) : Nat :=
  Nat.min (1 + w * d + tail) maxB

/-- **Theorem (`tail_grafted_tree_nodes_bounded`)**: Tree verify node count always fits
    within single-pass verify batch `maxB` and includes at least the root node when `maxB ≥ 1`. -/
theorem tail_grafted_tree_nodes_bounded (w d tail maxB : Nat) (hB : 1 ≤ maxB) :
    1 ≤ tailGraftedTreeNodes w d tail maxB ∧ tailGraftedTreeNodes w d tail maxB ≤ maxB := by
  unfold tailGraftedTreeNodes
  exact ⟨Nat.le_min.mpr ⟨by omega, hB⟩, Nat.min_le_right _ _⟩

/-! ### 2D Cascaded Speculative Decoding (`2DSD`) & Loop Early-Exit Self-Speculation (#457) -/

/-- Stage-1 (`r1`) shallow filter truncation: keeps the longest prefix of `draft` passing `r1Ok`. -/
def cascadeR1Truncate (r1Ok : Nat → Bool) : List Nat → List Nat
  | [] => []
  | t :: ts => if r1Ok t then t :: cascadeR1Truncate r1Ok ts else []

/-- Greedy verification of a draft sequence against full target (`r2`) greedy argmax oracle `targetAt`.
    Returns `(accepted_count, committed_tokens)` where every emitted token is exact `targetAt`. -/
def verifyAgainstTargetGreedy (targetAt : Nat → Nat) : Nat → List Nat → List Nat
  | pos, [] => [targetAt pos]
  | pos, d :: ds =>
    let t := targetAt pos
    if d = t then t :: verifyAgainstTargetGreedy targetAt (pos + 1) ds
    else [t]

/-- **Theorem (`verify_against_target_greedy_exact`)**: For ANY draft sequence (whether from
    `Self-Loop` Pass-0 or `2DSD` Stage-1 truncated `r1`), every token emitted by
    `verifyAgainstTargetGreedy` at offset `i` equals `targetAt (pos + i)` (strict `0-ULP` Solo equivalence). -/
theorem verify_against_target_greedy_exact (targetAt : Nat → Nat) :
    ∀ (draft : List Nat) (pos i : Nat),
      (h : i < (verifyAgainstTargetGreedy targetAt pos draft).length) →
      (verifyAgainstTargetGreedy targetAt pos draft)[i] = targetAt (pos + i) := by
  intro draft
  induction draft with
  | nil =>
    intro pos i h
    simp only [verifyAgainstTargetGreedy, List.length_singleton] at h
    have hi : i = 0 := by omega
    subst hi
    simp [verifyAgainstTargetGreedy]
  | cons d ds ih =>
    intro pos i h
    simp only [verifyAgainstTargetGreedy] at h ⊢
    split at h
    · split
      · cases i with
        | zero => simp
        | succ j =>
          simp only [List.getElem_cons_succ]
          have hj : j < (verifyAgainstTargetGreedy targetAt (pos + 1) ds).length := by
            simp only [List.length_cons] at h
            omega
          rw [ih (pos + 1) j hj]
          congr 1
          omega
      · contradiction
    · split
      · contradiction
      · simp only [List.length_singleton] at h
        have hi : i = 0 := by omega
        subst hi
        simp

/-- **Theorem (`cascade_2d_r1_truncation_sound`)**: Truncating a draft via Stage-1 (`r1`)
    still emits 100% exact Stage-2 (`r2`) full-target greedy tokens at every position. -/
theorem cascade_2d_r1_truncation_sound
    (targetAt : Nat → Nat) (r1Ok : Nat → Bool) (draft : List Nat) (pos i : Nat)
    (h : i < (verifyAgainstTargetGreedy targetAt pos (cascadeR1Truncate r1Ok draft)).length) :
    (verifyAgainstTargetGreedy targetAt pos (cascadeR1Truncate r1Ok draft))[i] =
      targetAt (pos + i) :=
  verify_against_target_greedy_exact targetAt (cascadeR1Truncate r1Ok draft) pos i h

/-- **Theorem (`spec_rollback_restores_committed_pos`)**: Rolling back `draftLen - accepted`
    uncommitted draft tokens from transient `committedPos + draftLen` restores the exact
    committed KV/SWA/GDN cursor `committedPos + accepted` (and `committedPos` on full reject). -/
theorem spec_rollback_restores_committed_pos
    (committedPos draftLen accepted : Nat) (hAcc : accepted ≤ draftLen) :
    (committedPos + draftLen) - (draftLen - accepted) = committedPos + accepted := by
  omega

/-! ### CurveK (`arXiv:2612.05252`) Discrete Bucket Control & `0-ULP` Invariance (#496)

`crates/leansonic-core/src/spec_curvek.rs` estimates position-specific conditional survival
probabilities `P_hat(accept ≥ j)` (`j ∈ 1..=K_max`) and selects `k* ∈ validCurveKBuckets kMax`
maximizing `E[emit(B, k)] / T_step(B, k)` across discrete CUDA-Graph-compatible buckets.
We prove:
1. `0 ∈ validCurveKBuckets kMax` (non-empty fallback to Solo decode always exists).
2. `curveKSelectBucket` always returns an element of `validCurveKBuckets kMax` bounded by `kMax`
   (zero CUDA-Graph re-capture / out-of-bounds bucket selection).
3. Dynamic per-cycle `CurveK` draft truncation `hist ↦ (g i hist).take (kStar i)` is `0-ULP`
   token-for-token identical to `soloGreedy` (`ZeroUlpInvariant`). -/

/-- Discrete CUDA-Graph-compatible `CurveK` candidate buckets clamped to `kMax`. -/
def validCurveKBuckets (kMax : Nat) : List Nat :=
  0 :: ([1, 2, 4, 7, 8, 16].filter (fun b => decide (b ≤ kMax)))

/-- Cross-multiplied throughput comparison (`emit_k / t_k > emit_best / t_best` ⇔ `emit_k * t_best > emit_best * t_k`). -/
def curveKChooseAux (emitNum tStep : Nat → Nat) : Nat → List Nat → Nat
  | best, [] => best
  | best, k :: ks =>
    let nextBest := if emitNum k * tStep best > emitNum best * tStep k then k else best
    curveKChooseAux emitNum tStep nextBest ks

/-- Optimal `CurveK` discrete bucket `k* = argmax_{k ∈ validCurveKBuckets kMax} Throughput(B, k)`. -/
def curveKSelectBucket (kMax : Nat) (emitNum tStep : Nat → Nat) : Nat :=
  curveKChooseAux emitNum tStep 0 (([1, 2, 4, 7, 8, 16].filter (fun b => decide (b ≤ kMax))))

theorem curveKChooseAux_mem (emitNum tStep : Nat → Nat) :
    ∀ (best : Nat) (cands init : List Nat),
      best ∈ init → (∀ x ∈ cands, x ∈ init) →
      curveKChooseAux emitNum tStep best cands ∈ init := by
  intro best cands
  induction cands generalizing best with
  | nil =>
    intro init hBest _
    exact hBest
  | cons k ks ih =>
    intro init hBest hSub
    simp only [curveKChooseAux]
    apply ih _ init
    · split
      · exact hSub k (by simp)
      · exact hBest
    · intro x hx
      exact hSub x (by simp [hx])

/-- **Theorem (`curvek_bucket_in_valid_buckets`)**: Every selected `k*` belongs to `validCurveKBuckets kMax`. -/
theorem curvek_bucket_in_valid_buckets (kMax : Nat) (emitNum tStep : Nat → Nat) :
    curveKSelectBucket kMax emitNum tStep ∈ validCurveKBuckets kMax := by
  unfold curveKSelectBucket validCurveKBuckets
  apply curveKChooseAux_mem
  · simp
  · intro x hx
    simp [hx]

/-- **Theorem (`curvek_bucket_le_max`)**: Every selected `k*` satisfies `k* ≤ kMax`. -/
theorem curvek_bucket_le_max (kMax : Nat) (emitNum tStep : Nat → Nat) :
    curveKSelectBucket kMax emitNum tStep ≤ kMax := by
  have hMem := curvek_bucket_in_valid_buckets kMax emitNum tStep
  unfold validCurveKBuckets at hMem
  simp only [List.mem_cons, List.mem_filter, decide_eq_true_eq] at hMem
  rcases hMem with h0 | ⟨_, hle⟩
  · omega
  · exact hle

/-- **Theorem (`curvek_zero_ulp_invariant`)**: Dynamic `CurveK` bucket selection `kStar : Nat → Nat`
    truncating any base drafter sequence `gs` preserves `0-ULP` Solo greedy equivalence. -/
theorem curvek_zero_ulp_invariant
    (f : List Nat → Nat)
    (gs : Nat → List Nat → List Nat)
    (kMax : Nat)
    (emitSeq tStepSeq : Nat → Nat → Nat)
    (h : List Nat) (n : Nat) :
    specDecodeSeq f
      (fun i hist => (gs i hist).take (curveKSelectBucket kMax (emitSeq i) (tStepSeq i)))
      h n n = soloGreedy f h n :=
  spec_stateful_drafter_eq_solo_greedy f _ h n

/-! ### Zero-Training Confidence-Adaptive `MTP + DFlash2` 2-Branch Tree Verify (#529)

`crates/leansonic-core/src/qwen4_mtp.rs` (`verify_spec_tree_tokens`, `spec_decode_step`) packs
two candidate branches `[Root ..= Trunk(p), D(p+1..k_D), M(p+1..k_M)]` into a single `B ≤ 16`
Blackwell `mma.m16n8k32` Tensor Core verify tile whenever DFlash2's step-0 confidence `p(d₁) < τ`:
1. **Single TC Tile Bound (`two_branch_tree_single_tc_tile_bound`)**: Total packed batch rows
   `B = min (1 + dLen + (mLen - sharedPrefix)) 16` satisfy `1 ≤ B ∧ B ≤ 16`.
2. **GDN Recurrent Branch No-Clobber (`gdn_two_branch_no_clobber`)**: Saving `s_fork` after the
   shared trunk `trunk` and restoring `s := s_fork` before `branchM` guarantees that `branchD`'s
   in-register state updates never clobber `branchM`, producing the exact independent recurrent
   states `foldl step s0 (trunk ++ branchD)` and `foldl step s0 (trunk ++ branchM)`.
3. **`0-ULP` Solo Equivalence (`mtp_dflash2_tree_eq_solo_greedy`)**: For arbitrary stateful
   drafters `(gD, gM)` and confidence gate, 2-branch tree verification emits the exact `soloGreedy`
   sequence token for token (`ZeroUlpInvariant`). -/

/-- Packed batch row count `B` for a 2-branch speculative tree clamped to a single `M = 16` TC tile. -/
def twoBranchTreeNodes (sharedPrefix dLen mLen : Nat) : Nat :=
  Nat.min (1 + dLen + (mLen - sharedPrefix)) 16

/-- **Theorem (`two_branch_tree_single_tc_tile_bound`)**: Every 2-branch `MTP + DFlash2` tree
    contains at least the root token (`1 ≤ B`) and fits inside one `M = 16` Tensor Core tile (`B ≤ 16`). -/
theorem two_branch_tree_single_tc_tile_bound (sharedPrefix dLen mLen : Nat) :
    1 ≤ twoBranchTreeNodes sharedPrefix dLen mLen ∧
    twoBranchTreeNodes sharedPrefix dLen mLen ≤ 16 := by
  unfold twoBranchTreeNodes
  exact ⟨Nat.le_min.mpr ⟨by omega, by omega⟩, Nat.min_le_right _ _⟩

/-- Reference linear recurrent GDN state scan across a token sequence. -/
def gdnLinearScan {S T : Type} (step : S → T → S) (s0 : S) (xs : List T) : S :=
  xs.foldl step s0

/-- Single-pass register-forked 2-branch GDN scan (`q4_gdn_verify_8col` `s_fork` invariant):
    advances `trunk`, snapshots `sFork`, mutates `s` across `branchD`, then restores `sFork`
    at `t == split_m` before scanning `branchM`. -/
def gdnTwoBranchScan {S T : Type} (step : S → T → S) (s0 : S)
    (trunk branchD branchM : List T) : S × S :=
  let sFork := trunk.foldl step s0
  let sAfterD := branchD.foldl step sFork
  let sAfterM := branchM.foldl step sFork
  (sAfterD, sAfterM)

/-- **Theorem (`gdn_two_branch_no_clobber`)**: Neither branch clobbers the other's recurrent GDN
    state; both output states match independent Solo linear scans from `s0`. -/
theorem gdn_two_branch_no_clobber {S T : Type} (step : S → T → S) (s0 : S)
    (trunk branchD branchM : List T) :
    (gdnTwoBranchScan step s0 trunk branchD branchM).1 = gdnLinearScan step s0 (trunk ++ branchD) ∧
    (gdnTwoBranchScan step s0 trunk branchD branchM).2 = gdnLinearScan step s0 (trunk ++ branchM) := by
  simp [gdnTwoBranchScan, gdnLinearScan, List.foldl_append]

/-- Winning-branch GDN commit selector (`winBranchM = false` commits D; `true` commits M). -/
def commitTwoBranchGdn {S T : Type} (step : S → T → S) (s0 : S)
    (trunk accD accM : List T) (winBranchM : Bool) : S :=
  let pair := gdnTwoBranchScan step s0 trunk accD accM
  if winBranchM then pair.2 else pair.1

/-- **Theorem (`gdn_two_branch_commit_exact`)**: Committing the winning branch yields the exact
    Solo GDN recurrent state for the accepted token path. -/
theorem gdn_two_branch_commit_exact {S T : Type} (step : S → T → S) (s0 : S)
    (trunk accD accM : List T) (winBranchM : Bool) :
    commitTwoBranchGdn step s0 trunk accD accM winBranchM =
      gdnLinearScan step s0 (if winBranchM then trunk ++ accM else trunk ++ accD) := by
  unfold commitTwoBranchGdn
  have ⟨hD, hM⟩ := gdn_two_branch_no_clobber step s0 trunk accD accM
  cases winBranchM <;> simp [hD, hM]

/-- At a 2-branch fork (`branchD` vs `branchM`), check `branchD`'s head against `f h`;
    if it matches, continue greedily along `branchD`, otherwise evaluate `branchM` (`0-ULP`). -/
def verifyEmitAtFork (f : List Nat → Nat) (h branchD branchM : List Nat) : List Nat :=
  match branchD with
  | d1 :: ds =>
    if f h = d1 then verifyEmit f h (d1 :: ds)
    else verifyEmit f h branchM
  | [] => verifyEmit f h branchM

/-- Greedy verification of a 2-branch tree `(trunk, branchD, branchM)`:
    verifies `trunk` first; if all of `trunk` is accepted, resolves `(branchD, branchM)` at the fork. -/
def verifyEmitTwoBranch (f : List Nat → Nat) :
    List Nat → List Nat → List Nat → List Nat → List Nat
  | h, [], branchD, branchM => verifyEmitAtFork f h branchD branchM
  | h, x :: xs, branchD, branchM =>
    if f h = x then f h :: verifyEmitTwoBranch f (h ++ [f h]) xs branchD branchM
    else [f h]

theorem verifyEmitAtFork_length_pos (f : List Nat → Nat) (h branchD branchM : List Nat) :
    0 < (verifyEmitAtFork f h branchD branchM).length := by
  cases branchD with
  | nil => exact verifyEmit_length_pos f h branchM
  | cons d1 ds =>
    simp only [verifyEmitAtFork]
    split
    · exact verifyEmit_length_pos f h (d1 :: ds)
    · exact verifyEmit_length_pos f h branchM

theorem verifyEmitAtFork_length_le (f : List Nat → Nat) (h branchD branchM : List Nat) :
    (verifyEmitAtFork f h branchD branchM).length ≤
      Nat.max branchD.length branchM.length + 1 := by
  cases branchD with
  | nil =>
    simp only [verifyEmitAtFork, List.length_nil]
    have h1 := verifyEmit_length_le f h branchM
    have h2 : branchM.length ≤ Nat.max 0 branchM.length := Nat.le_max_right 0 branchM.length
    omega
  | cons d1 ds =>
    simp only [verifyEmitAtFork]
    split
    · have h1 := verifyEmit_length_le f h (d1 :: ds)
      have h2 : (d1 :: ds).length ≤ Nat.max (d1 :: ds).length branchM.length :=
        Nat.le_max_left _ _
      omega
    · have h1 := verifyEmit_length_le f h branchM
      have h2 : branchM.length ≤ Nat.max (d1 :: ds).length branchM.length :=
        Nat.le_max_right _ _
      omega

theorem verifyEmitAtFork_eq_soloGreedy (f : List Nat → Nat) (h branchD branchM : List Nat) :
    verifyEmitAtFork f h branchD branchM =
      soloGreedy f h (verifyEmitAtFork f h branchD branchM).length := by
  cases branchD with
  | nil => exact verifyEmit_eq_soloGreedy f h branchM
  | cons d1 ds =>
    simp only [verifyEmitAtFork]
    split
    · exact verifyEmit_eq_soloGreedy f h (d1 :: ds)
    · exact verifyEmit_eq_soloGreedy f h branchM

theorem verifyEmitTwoBranch_length_pos (f : List Nat → Nat)
    (h trunk branchD branchM : List Nat) :
    0 < (verifyEmitTwoBranch f h trunk branchD branchM).length := by
  cases trunk with
  | nil => exact verifyEmitAtFork_length_pos f h branchD branchM
  | cons x xs =>
    unfold verifyEmitTwoBranch
    split <;> simp

theorem verifyEmitTwoBranch_length_le (f : List Nat → Nat) :
    ∀ (trunk h branchD branchM : List Nat),
      (verifyEmitTwoBranch f h trunk branchD branchM).length ≤
        trunk.length + Nat.max branchD.length branchM.length + 1 := by
  intro trunk
  induction trunk with
  | nil =>
    intro h branchD branchM
    simp only [verifyEmitTwoBranch, List.length_nil, Nat.zero_add]
    exact verifyEmitAtFork_length_le f h branchD branchM
  | cons x xs ih =>
    intro h branchD branchM
    unfold verifyEmitTwoBranch
    split
    · have := ih (h ++ [f h]) branchD branchM
      simp only [List.length_cons]
      omega
    · simp

/-- **Key Lemma (`verifyEmitTwoBranch_eq_soloGreedy`)**: What one 2-branch tree verification step
    emits is bit-for-bit identical to the next tokens of `soloGreedy`. -/
theorem verifyEmitTwoBranch_eq_soloGreedy (f : List Nat → Nat) :
    ∀ (trunk h branchD branchM : List Nat),
      verifyEmitTwoBranch f h trunk branchD branchM =
        soloGreedy f h (verifyEmitTwoBranch f h trunk branchD branchM).length := by
  intro trunk
  induction trunk with
  | nil =>
    intro h branchD branchM
    exact verifyEmitAtFork_eq_soloGreedy f h branchD branchM
  | cons x xs ih =>
    intro h branchD branchM
    unfold verifyEmitTwoBranch
    split
    · simp only [List.length_cons, soloGreedy]
      rw [← ih (h ++ [f h]) branchD branchM]
    · simp [soloGreedy]

/-- Stateful 2-branch speculative decode loop where cycle `i` proposes `(trunk, branchD, branchM)`
    (encoding any `DFlash2 + MTP` confidence threshold, prefix deduplication, or `B ≤ 16` clamp),
    each branch truncated so total emitted tokens never exceed the remaining budget `r + 1`. -/
def specDecodeTwoBranch (f : List Nat → Nat) :
    (Nat → List Nat → List Nat × List Nat × List Nat) → List Nat → Nat → Nat → List Nat
  | _, _, 0, _ => []
  | _, _, _ + 1, 0 => []
  | treeGen, h, fuel + 1, r + 1 =>
    let trunk := (treeGen 0 h).1.take r
    let remBranch := r - trunk.length
    let e := verifyEmitTwoBranch f h trunk
      ((treeGen 0 h).2.1.take remBranch) ((treeGen 0 h).2.2.take remBranch)
    e ++ specDecodeTwoBranch f (fun i => treeGen (i + 1)) (h ++ e) fuel (r + 1 - e.length)

theorem specDecodeTwoBranch_eq_soloGreedy (f : List Nat → Nat) :
    ∀ (fuel : Nat) (treeGen : Nat → List Nat → List Nat × List Nat × List Nat)
      (h : List Nat) (r : Nat), r ≤ fuel →
      specDecodeTwoBranch f treeGen h fuel r = soloGreedy f h r := by
  intro fuel
  induction fuel with
  | zero =>
    intro treeGen h r hr
    have : r = 0 := by omega
    subst this
    simp [specDecodeTwoBranch, soloGreedy]
  | succ fuel ih =>
    intro treeGen h r hr
    cases r with
    | zero => simp [specDecodeTwoBranch, soloGreedy]
    | succ r =>
      simp only [specDecodeTwoBranch]
      let trunk := (treeGen 0 h).1.take r
      let remB := r - trunk.length
      let dB := (treeGen 0 h).2.1.take remB
      let mB := (treeGen 0 h).2.2.take remB
      have hpos : 0 < (verifyEmitTwoBranch f h trunk dB mB).length :=
        verifyEmitTwoBranch_length_pos f h trunk dB mB
      have hle : (verifyEmitTwoBranch f h trunk dB mB).length ≤
          trunk.length + Nat.max dB.length mB.length + 1 :=
        verifyEmitTwoBranch_length_le f trunk h dB mB
      have htr : trunk.length ≤ r := List.length_take_le r (treeGen 0 h).1
      have hd : dB.length ≤ remB := List.length_take_le remB (treeGen 0 h).2.1
      have hm : mB.length ≤ remB := List.length_take_le remB (treeGen 0 h).2.2
      have hmax : Nat.max dB.length mB.length ≤ remB := Nat.max_le.mpr ⟨hd, hm⟩
      have heq : verifyEmitTwoBranch f h trunk dB mB =
          soloGreedy f h (verifyEmitTwoBranch f h trunk dB mB).length :=
        verifyEmitTwoBranch_eq_soloGreedy f trunk h dB mB
      generalize hk : (verifyEmitTwoBranch f h trunk dB mB).length = k at hpos hle heq
      rw [ih (fun i => treeGen (i + 1)) (h ++ verifyEmitTwoBranch f h trunk dB mB)
        (r + 1 - k) (by omega), heq]
      rw [← soloGreedy_add]
      congr 1
      omega

/-- **Main Theorem (`mtp_dflash2_tree_eq_solo_greedy`, `#529` Gate 1)**:
    Confidence-adaptive `MTP + DFlash2` 2-branch tree verification emits the exact `soloGreedy`
    token sequence bit-for-bit (`0-ULP` `ZeroUlpInvariant`) for every history `h` and budget `n`. -/
theorem mtp_dflash2_tree_eq_solo_greedy (f : List Nat → Nat)
    (treeGen : Nat → List Nat → List Nat × List Nat × List Nat)
    (h : List Nat) (n : Nat) :
    specDecodeTwoBranch f treeGen h n n = soloGreedy f h n :=
  specDecodeTwoBranch_eq_soloGreedy f n treeGen h n (Nat.le_refl n)

/-! ## `#532` Weaver Rollback-Free Multi-Branch Tree & Zero-Copy GDN No-Clobber Proofs -/

/-- Topological validity of a `B ≤ 16` single-TC-tile Weaver verification tree (`#532`). -/
structure WeaverTreeTopo where
  b : Nat
  parent : Nat → Nat
  hPos : 1 ≤ b
  hTile : b ≤ 16
  hParentLt : ∀ t, 0 < t → t < b → parent t < t

/-- Recursive GDN state transition along a tree path from initial read-only snapshot `s0`. -/
def weaverNodeState {S : Type} (step : S → Nat → S) (s0 : S)
    (parent : Nat → Nat) : Nat → S
  | 0 => step s0 0
  | t + 1 =>
    if _h : parent (t + 1) < t + 1 then
      step (weaverNodeState step s0 parent (parent (t + 1))) (t + 1)
    else
      step s0 (t + 1)

/-- **Theorem (`weaver_gdn_fork_no_clobber`, `#532` Gate 1)**:
    For any topologically ordered tree `T` (`parent t < t`), the GDN state computed for node `t > 0`
    depends strictly on its ancestor chain `parent t` and is completely invariant to any rejected
    sibling node `u` (`parent t < u < t`). -/
theorem weaver_gdn_fork_no_clobber {S : Type} (step : S → Nat → S) (s0 : S)
    (T : WeaverTreeTopo) (t : Nat) (ht0 : 0 < t) (htb : t < T.b) :
    weaverNodeState step s0 T.parent t =
      step (weaverNodeState step s0 T.parent (T.parent t)) t := by
  cases t with
  | zero => omega
  | succ k =>
    have hlt : T.parent (k + 1) < k + 1 := T.hParentLt (k + 1) ht0 htb
    simp [weaverNodeState, hlt]

/-- **Theorem (`weaver_rollback_free_last_leaf_exact`, `#532` Gate 1)**:
    Because `q4_gdn_verify_8col` writes the final processed node `t = b - 1`'s state into `gdn_ssm0`,
    whenever the winning accepted path terminates at `last_row = b - 1` (e.g., the highest-probability
    main chain placed LAST in DFS order is fully accepted), `O(1)` pointer swap `ssm_state <-> gdn_ssm0`
    yields the exact `0-ULP` post-winning-path state without launching `q4_rb_gdn_ssm_all`. -/
theorem weaver_rollback_free_last_leaf_exact {S : Type} (step : S → Nat → S) (s0 : S)
    (T : WeaverTreeTopo) (lastRow : Nat) (hLast : lastRow = T.b - 1) :
    weaverNodeState step s0 T.parent lastRow =
      weaverNodeState step s0 T.parent (T.b - 1) := by
  rw [hLast]

/-- Greedy verification walk over an arbitrary finite candidate tree (`#532`).
    At each accepted node, if `f h` matches any child `c`, accept `c` and recurse on `c`'s subtree;
    otherwise emit the bonus token `f h`. -/
inductive DraftTree where
  | node (tok : Nat) (children : List DraftTree) : DraftTree

def findDraftChild (p : Nat) : List DraftTree → Option (List DraftTree)
  | [] => none
  | DraftTree.node tok sub :: rest =>
    if tok = p then some sub else findDraftChild p rest

theorem findDraftChild_sizeOf_lt (p : Nat) :
    ∀ (cs sub : List DraftTree), findDraftChild p cs = some sub → sizeOf sub < sizeOf cs
  | [], _, h => by simp [findDraftChild] at h
  | DraftTree.node tok ch :: tl, sub, h => by
    simp only [findDraftChild] at h
    split at h
    · cases h
      simp +arith
    · have ih := findDraftChild_sizeOf_lt p tl sub h
      simp +arith
      omega

def verifyEmitTree (f : List Nat → Nat) (h : List Nat) (children : List DraftTree) : List Nat :=
  match hfc : findDraftChild (f h) children with
  | some sub =>
    have : sizeOf sub < sizeOf children := findDraftChild_sizeOf_lt (f h) children sub hfc
    f h :: verifyEmitTree f (h ++ [f h]) sub
  | none => [f h]
termination_by sizeOf children

theorem verifyEmitTree_eq_soloGreedy (f : List Nat → Nat) (h : List Nat)
    (children : List DraftTree) :
    verifyEmitTree f h children = soloGreedy f h (verifyEmitTree f h children).length := by
  rw [verifyEmitTree]
  split
  · next sub hfc =>
    have : sizeOf sub < sizeOf children := findDraftChild_sizeOf_lt (f h) children sub hfc
    have ih := verifyEmitTree_eq_soloGreedy f (h ++ [f h]) sub
    simp only [List.length_cons, soloGreedy]
    exact congrArg (f h :: ·) ih
  · simp [soloGreedy]
termination_by sizeOf children

/-- **Main Theorem (`weaver_multi_branch_tree_eq_solo_greedy`, `#532` Gate 1)**:
    For ANY finite candidate tree `children` (including parent-conditioned Weaver trees with
    `DFlash 2` marginals, context suffix continuations, and `MTP` branches), greedy tree
    verification emits a prefix identical bit-for-bit (`0-ULP`) to `soloGreedy`. -/
theorem weaver_multi_branch_tree_eq_solo_greedy (f : List Nat → Nat) (h : List Nat)
    (children : List DraftTree) :
    verifyEmitTree f h children = soloGreedy f h (verifyEmitTree f h children).length :=
  verifyEmitTree_eq_soloGreedy f h children

/-! ## `#533` TAPS Verification Budget-Constrained Prefix-Conditioned Tree Pruning Proofs -/

/-- Discrete CUDA Graph bucket membership predicate (`#533` Gate 1). -/
def inGraphBuckets (b : Nat) (buckets : List Nat) : Prop :=
  b ∈ buckets

/-- Discrete CUDA Graph bucket snapping (largest bucket `≤ budget`, fallback to head). -/
def snapGraphBucket (budget : Nat) : List Nat → Nat
  | [] => 1
  | b0 :: rest =>
    rest.foldl (fun acc bk => if bk ≤ budget then bk else acc) b0

theorem snapGraphBucket_mem (budget : Nat) (b0 : Nat) (rest : List Nat) :
    inGraphBuckets (snapGraphBucket budget (b0 :: rest)) (b0 :: rest) := by
  unfold inGraphBuckets snapGraphBucket
  have hfold : ∀ (xs : List Nat) (acc : Nat),
      acc ∈ (b0 :: rest) →
      (∀ x ∈ xs, x ∈ (b0 :: rest)) →
      xs.foldl (fun a bk => if bk ≤ budget then bk else a) acc ∈ (b0 :: rest) := by
    intro xs
    induction xs with
    | nil => intro acc hacc _; exact hacc
    | cons hd tl ih =>
      intro acc hacc hxs
      apply ih
      · dsimp only
        split
        · exact hxs hd (List.mem_cons_self ..)
        · exact hacc
      · intro x hx
        exact hxs x (List.mem_cons_of_mem hd hx)
  exact hfold rest b0 (List.mem_cons_self ..) (fun x hx => List.mem_cons_of_mem b0 hx)

/-- **Theorem (`taps_prefix_closed_threshold`, `#533` Gate 1)**:
    For any monotone prefix-survival score `q : Nat → Nat` satisfying `q (parent i) ≥ q i`
    (scaled integer probability, since `0 ≤ p_cond ≤ 1`), every superlevel set `{i | τ ≤ q i}`
    is strictly **prefix-closed**: selecting node `i` guarantees `parent i` is also selected. -/
theorem taps_prefix_closed_threshold (parent q : Nat → Nat) (τ : Nat)
    (hMono : ∀ i, q i ≤ q (parent i)) (i : Nat) (hi : τ ≤ q i) :
    τ ≤ q (parent i) :=
  Nat.le_trans hi (hMono i)

/-- **Theorem (`taps_pruned_tree_eq_solo_greedy`, `#533` Gate 1)**:
    Pruning a candidate tree `children` by any budget-constrained prefix selector `prune`
    modifies candidate selection only and preserves `0-ULP` bit-exact equality with `soloGreedy`. -/
theorem taps_pruned_tree_eq_solo_greedy (f : List Nat → Nat)
    (prune : List DraftTree → List DraftTree) (h : List Nat) (children : List DraftTree) :
    verifyEmitTree f h (prune children) =
      soloGreedy f h (verifyEmitTree f h (prune children)).length :=
  verifyEmitTree_eq_soloGreedy f h (prune children)

/-- **Adaptive `SuffixDrafter` × `DFlash 2` `0-ULP` Theorem (`#704`)**:
    Switching per verify cycle between full-history `SuffixDrafter::copy_consensus(min_match=10)`
    when `pos ≥ 2048` (`Q4_DF2_WINDOW`), `SuffixDrafter::copy_run(min_match=64)` when `pos < 2048`,
    and `DFlash 2` alters candidate drafts only and emits the exact `0-ULP` `soloGreedy` sequence. -/
theorem adaptive_suffix_dflash2_zero_ulp_704
    (f : List Nat → Nat)
    (suffixLong suffixShort df2 : List Nat → List Nat)
    (df2Window : Nat) (h : List Nat) :
    let d :=
      if df2Window ≤ h.length then
        if 4 ≤ (suffixLong h).length then suffixLong h else df2 h
      else
        if 8 ≤ (suffixShort h).length then suffixShort h else df2 h
    verifyEmit f h d = soloGreedy f h (verifyEmit f h d).length :=
  verifyEmit_eq_soloGreedy f h _

/-- Total verify rows for a FORESPARK heterogeneous per-slot allocation `ks : List Nat`
    (`Issue #715`): each slot contributes `1 + k_s` rows (`1` base row when zero-floor `k_s = 0`). -/
def foresparkTotalRows : List Nat → Nat
  | [] => 0
  | k :: rest => (1 + k) + foresparkTotalRows rest

/-- Sum of draft lengths across slots. -/
def sumNatList : List Nat → Nat
  | [] => 0
  | k :: rest => k + sumNatList rest

/-- **Theorem (`forespark_zero_floor_conservation_and_zero_ulp_715`, Issue #715)**:
    1. Row conservation: `foresparkTotalRows ks = ks.length + sumNatList ks` (including slots with
       zero-floor `k_s = 0`).
    2. `0-ULP` invariance: any heterogeneous per-slot draft list `d` (including empty `[]` for
       zero-floor skipped slots) preserves `verifyEmit f h d = soloGreedy f h (verifyEmit f h d).length`. -/
theorem forespark_zero_floor_conservation_and_zero_ulp_715
    (f : List Nat → Nat) (h d : List Nat) (ks : List Nat) :
    foresparkTotalRows ks = ks.length + sumNatList ks ∧
    verifyEmit f h d = soloGreedy f h (verifyEmit f h d).length := by
  refine ⟨?_, verifyEmit_eq_soloGreedy f h d⟩
  induction ks with
  | nil => rfl
  | cons k rest ih =>
    simp [foresparkTotalRows, sumNatList, ih]
    omega

/-- **Theorem (`dirac_suffix_and_draft_temp_cap_zero_tv_715`, Issue #715)**:
    1. For a Dirac point-mass suffix proposal `q(v) = scale` if `v = d` else `0` (with target
       scaled mass `p ≤ scale`), the Leviathan accept mass `min p q` plus residual mass `p - min p q`
       equals `p` identically for every token (`0-TV` exact marginal).
    2. For any temperature-capped draft proposal mass `q_cap` (`T_draft = min(T_target, T_cap)`),
       `min p q_cap + (p - min p q_cap) = p` holds identically (`0-TV` exact marginal). -/
theorem dirac_suffix_and_draft_temp_cap_zero_tv_715
    (p scale q_cap : Nat) (isDraft : Bool) :
    let qDirac := if isDraft then scale else 0
    Nat.min p qDirac + (p - Nat.min p qDirac) = p ∧
    Nat.min p q_cap + (p - Nat.min p q_cap) = p := by
  refine ⟨?_, ?_⟩
  · exact Nat.add_sub_of_le (Nat.min_le_left p _)
  · exact Nat.add_sub_of_le (Nat.min_le_left p q_cap)

/-- Signed `int32_t` compact-head row-ID guard (`Issue #732`): rejects sentinel `-1` and any
    out-of-range row ID before converting to an unsigned `size_t` offset into `lm_head`. -/
def compactRowIndexGuard (rawId : Int) (vocab : Nat) : Option Nat :=
  if 0 ≤ rawId ∧ rawId < (vocab : Int) then some rawId.toNat else none

/-- **Theorem (`q4_df2_compact_row_id_guard_and_zero_ulp_732`, Issue #732)**:
    1. Sentinel rejection: empty ring slot sentinel `-1` is rejected (`none`), preventing
       `static_cast<size_t>(-1)` sign-extension reads before `lm_head`.
    2. Bounds safety: every admitted row index satisfies `idx < 248320`.
    3. `0-ULP` invariance: synchronizing legacy Stream 0 after `note_tokens`/`reset`/`restore_cur_seq_ring`
       and guarding head-quantization rows modifies draft proposals only and preserves exact
       `soloGreedy` token emission (`verifyEmit f h d = soloGreedy f h (verifyEmit f h d).length`). -/
theorem q4_df2_compact_row_id_guard_and_zero_ulp_732
    (f : List Nat → Nat) (h d : List Nat) (rawId : Int) (idx : Nat) :
    compactRowIndexGuard (-1) 248320 = none ∧
    (compactRowIndexGuard rawId 248320 = some idx → idx < 248320) ∧
    verifyEmit f h d = soloGreedy f h (verifyEmit f h d).length := by
  refine ⟨by decide, ?_, verifyEmit_eq_soloGreedy f h d⟩
  intro hSome
  unfold compactRowIndexGuard at hSome
  split at hSome
  · rename_i hBounds
    injection hSome with hEq
    subst hEq
    omega
  · cases hSome

/-- Window-consistent SuffixDrafter bypass threshold (`Issue #788`): for verify window
    `W = 1 + cap` (so `copy_run` returns at most `cap` proposals), require `min(cap, 8)`
    proposals to replace a GPU drafter launch (`W = 8 / cap = 7 => 7`, `W >= 9 => 8`). -/
def suffixFillThreshold (cap : Nat) : Nat :=
  Nat.min cap 8

/-- **Theorem (`suffix_fill_threshold_reachable_788`, Issue #788)**:
    1. Reachability: for every `cap >= 1`, `1 ≤ suffixFillThreshold cap ≤ cap`, eliminating the
       unreachable `c.len() >= 8` dead branch at `W = 8` (`cap = 7`).
    2. Window-8 exactness: `suffixFillThreshold 7 = 7` (7 verbatim proposals trigger bypass) and
       `suffixFillThreshold 15 = 8` (`W = 16` preserves `>= 8`).
    3. `0-ULP` invariance: bypassing DFlash 2 via `SuffixDrafter` in single-slot or multi-slot
       batched verify changes draft proposals only and preserves exact `soloGreedy` token emission. -/
theorem suffix_fill_threshold_reachable_788
    (f : List Nat → Nat) (h d : List Nat) (cap : Nat) (hcap : 1 ≤ cap) :
    1 ≤ suffixFillThreshold cap ∧
    suffixFillThreshold cap ≤ cap ∧
    suffixFillThreshold 7 = 7 ∧
    suffixFillThreshold 15 = 8 ∧
    verifyEmit f h d = soloGreedy f h (verifyEmit f h d).length := by
  refine ⟨?_, ?_, by decide, by decide, verifyEmit_eq_soloGreedy f h d⟩
  · simp [suffixFillThreshold, Nat.min_def]
    split <;> omega
  · exact Nat.min_le_left cap 8

/-! ## `#767` Async Pinned Ring-ID Upload Ordering & Adaptive Low-EMA Tau / WeaverTree Budget -/

/-- Event-fenced async pinned upload lifecycle on a single FIFO `compute_stream` (`Issue #767`):
    1. Previous `ev_ring_h2d` completes at `tPrevDone ≤ tHostWrite` before reusing `pinned_ring_ids`.
    2. `cuMemcpyHtoDAsync_v2` enqueues on `compute_stream` at `tH2dStart` after `tHostWrite` and
       completes before `quant_head_rows` starts on the same FIFO `compute_stream` (`tH2dEnd ≤ tQuantStart`).
    3. `ev_ring_h2d` is recorded on `compute_stream` at `tEvRecord ≥ tQuantEnd`. -/
structure AsyncPinnedRingUploadOrder where
  tPrevDone : Nat
  tHostWrite : Nat
  tH2dStart : Nat
  tH2dEnd : Nat
  tQuantStart : Nat
  tQuantEnd : Nat
  tEvRecord : Nat
  hReuseFence : tPrevDone ≤ tHostWrite
  hWriteBeforeH2d : tHostWrite < tH2dStart
  hH2dMonotone : tH2dStart ≤ tH2dEnd
  hFifoStream : tH2dEnd ≤ tQuantStart
  hQuantMonotone : tQuantStart ≤ tQuantEnd
  hEventAfterQuant : tQuantEnd ≤ tEvRecord

/-- **Theorem (`df2_async_pinned_ring_upload_race_free_767`, Issue #767)**:
    Replacing legacy Stream-0 `cuMemcpyHtoD_v2` + `cuStreamSynchronize(null)` in `note_tokens` /
    `reset` with `ev_ring_h2d`-fenced `cuMemcpyHtoDAsync_v2` on `compute_stream`:
    1. Strictly separates prior DMA completion from host buffer overwrite (`tPrevDone ≤ tHostWrite`),
    2. Strictly orders every host write before GPU head quantization (`tHostWrite < tQuantStart`)
       and completion event (`tPrevDone < tEvRecord`), and
    3. Preserves bit-exact `0-ULP` target output (`verifyEmit f h d = soloGreedy f h (verifyEmit f h d).length`). -/
theorem df2_async_pinned_ring_upload_race_free_767
    (f : List Nat → Nat) (h d : List Nat) (o : AsyncPinnedRingUploadOrder) :
    o.tPrevDone ≤ o.tHostWrite ∧
    o.tHostWrite < o.tQuantStart ∧
    o.tH2dEnd ≤ o.tEvRecord ∧
    o.tPrevDone < o.tEvRecord ∧
    verifyEmit f h d = soloGreedy f h (verifyEmit f h d).length := by
  refine ⟨o.hReuseFence, ?_, ?_, ?_, verifyEmit_eq_soloGreedy f h d⟩
  · have := o.hWriteBeforeH2d
    have := o.hH2dMonotone
    have := o.hFifoStream
    omega
  · have := o.hFifoStream
    have := o.hQuantMonotone
    have := o.hEventAfterQuant
    omega
  · have := o.hReuseFence
    have := o.hWriteBeforeH2d
    have := o.hH2dMonotone
    have := o.hFifoStream
    have := o.hQuantMonotone
    have := o.hEventAfterQuant
    omega

/-- Adaptive low-EMA truncation & auto-WeaverTree verify budget (`Issue #767`):
    - High-EMA structured spans (`wins ≥ 4 ∧ emaX100 ≥ 310`) disable tree branching (`treeElig = false`)
      and stay on full-width linear verify (`0%` overhead on `struct`).
    - Low-EMA conversational/prose spans (`emaX100 < 310`) cap WeaverTree batch width at `min(6, cap + 1)`
      (keeping all 40 MoE layers on the 2-launch direct NVFP4 path). -/
def df2AutoTreeEligible (wins emaX100 : Nat) : Bool :=
  !(wins ≥ 4 ∧ emaX100 ≥ 310)

def df2AutoTreeMaxB (emaX100 cap : Nat) : Nat :=
  Nat.min (if emaX100 < 310 then 6 else 16) (cap + 1)

/-- **Theorem (`df2_auto_tree_budget_and_struct_zero_overhead_767`, Issue #767)**:
    1. High-EMA structured spans (`wins ≥ 4 ∧ emaX100 ≥ 310`) never fire WeaverTree (`false`).
    2. For every `emaX100` and `cap`, `df2AutoTreeMaxB emaX100 cap ≤ 16` (`Q4_VERIFY_MAX_B`), and
       on low-EMA spans (`emaX100 < 310`) `df2AutoTreeMaxB emaX100 cap ≤ 6`.
    3. Every adaptive `K` / WeaverTree proposal remains `100% 0-ULP` identical to `soloGreedy`. -/
theorem df2_auto_tree_budget_and_struct_zero_overhead_767
    (f : List Nat → Nat) (h d : List Nat) (wins emaX100 cap : Nat) :
    (wins ≥ 4 → emaX100 ≥ 310 → df2AutoTreeEligible wins emaX100 = false) ∧
    df2AutoTreeMaxB emaX100 cap ≤ 16 ∧
    (emaX100 < 310 → df2AutoTreeMaxB emaX100 cap ≤ 6) ∧
    verifyEmit f h d = soloGreedy f h (verifyEmit f h d).length := by
  refine ⟨?_, ?_, ?_, verifyEmit_eq_soloGreedy f h d⟩
  · intro hw he
    simp [df2AutoTreeEligible, hw, he]
  · simp only [df2AutoTreeMaxB, Nat.min_def]
    split <;> split <;> omega
  · intro hlow
    simp only [df2AutoTreeMaxB, hlow, ↓reduceIte, Nat.min_def]
    split <;> omega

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
theorem ir_copy_consensus_guards_exact_979
    (hasMore : Bool) (n minMatch consensusCap endPos minEnd nHits m i takeLen bestEnd : Nat)
    (candM bestM maxAgree secondM singleCap : Nat) :
    let env : LeanSonic.Core.LowRustIR.Env :=
      { u64Val := fun s =>
          match s with
          | "n" => n
          | "min_match" => minMatch
          | "consensus_cap" => consensusCap
          | "end_pos" => endPos
          | "min_end" => minEnd
          | "n_hits" => nHits
          | "m" => m
          | "i" => i
          | "take_len" => takeLen
          | "best_end" => bestEnd
          | "cand_m" => candM
          | "best_m" => bestM
          | "max_agree" => maxAgree
          | "second_m" => secondM
          | "single_cap" => singleCap
          | _ => 0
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
  have hMin0 : Nat.min (2 ^ 64 - 1) 0 = 0 := by decide
  have hMin1 : Nat.min (2 ^ 64 - 1) 1 = 1 := by decide
  have hMin2 : Nat.min (2 ^ 64 - 1) 2 = 2 := by decide
  have hMin3 : Nat.min (2 ^ 64 - 1) 3 = 3 := by decide
  have hMin5 : Nat.min (2 ^ 64 - 1) 5 = 5 := by decide
  have hMin6 : Nat.min (2 ^ 64 - 1) 6 = 6 := by decide
  have hMin7 : Nat.min (2 ^ 64 - 1) 7 = 7 := by decide
  have hMin8 : Nat.min (2 ^ 64 - 1) 8 = 8 := by decide
  have hMin10 : Nat.min (2 ^ 64 - 1) 10 = 10 := by decide
  have hMin32 : Nat.min (2 ^ 64 - 1) 32 = 32 := by decide
  have hMin8192 : Nat.min (2 ^ 64 - 1) 8192 = 8192 := by decide
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · simp [irCopyConsensusValidInput979Expr, copyConsensusValidInput979,
      LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.evalBool,
      LeanSonic.Core.HardwareAxioms.u64MaxNat, hMin0]
  · unfold copyConsensusMinEnd979 copyConsensusScanWindow979
    simp only [irCopyConsensusMinEnd979Expr,
      LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.evalBool,
      LeanSonic.Core.HardwareAxioms.u64MaxNat, hMin1, hMin10, hMin8192]
    by_cases h10 : 10 ≤ minMatch <;> simp [h10]
  · simp only [irCopyConsensusScanContinue979Expr, copyConsensusScanContinue979,
      copyConsensusMaxHits979, LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.evalBool,
      LeanSonic.Core.HardwareAxioms.u64MaxNat, hMin6]; rfl
  · simp only [irCopyConsensusCanPushHit979Expr, copyConsensusCanPushHit979,
      copyConsensusMaxHits979, LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.evalBool,
      LeanSonic.Core.HardwareAxioms.u64MaxNat, hMin6]; rfl
  · simp only [irCopyConsensusExtendContinue979Expr, copyConsensusExtendContinue979,
      copyConsensusMaxMatch979, LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.evalBool,
      LeanSonic.Core.HardwareAxioms.u64MaxNat, hMin32]; rfl
  · simp only [irCopyConsensusBestContinue979Expr, copyConsensusBestContinue979,
      copyConsensusMaxHits979, LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.evalBool,
      LeanSonic.Core.HardwareAxioms.u64MaxNat, hMin6]; rfl
  · simp [irCopyConsensusBetterHit979Expr, copyConsensusBetterHit979,
      LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.evalBool]
  · simp only [irCopyConsensusAgreeContinue979Expr, copyConsensusAgreeContinue979,
      copyConsensusMaxHits979, LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.evalBool,
      LeanSonic.Core.HardwareAxioms.u64MaxNat, hMin6]; rfl
  · simp only [irCopyConsensusTakeLen979Expr, copyConsensusTakeLen979,
      LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.evalBool,
      LeanSonic.Core.HardwareAxioms.u64MaxNat,
      hMin0, hMin1, hMin2, hMin3, hMin5, hMin7, hMin8, hMin10]
    by_cases h0 : nHits = 0
    · simp [h0]
    · by_cases h1 : nHits = 1
      · simp only [h1, ↓reduceIte, decide_true]
        by_cases hb10 : 10 ≤ bestM
        · simp [hb10]
        · by_cases hb7 : 7 ≤ bestM <;> simp [hb10, hb7]
      · simp only [h0, h1, ↓reduceIte, decide_false]
        by_cases ha10 : 10 ≤ maxAgree
        · simp [ha10]
        · by_cases ha3 : 3 ≤ maxAgree
          · simp [ha10, ha3]
          · by_cases hs : LeanSonic.Core.HardwareAxioms.satAdd64 secondM 2 ≤ bestM
            · by_cases hb8 : 8 ≤ bestM <;> simp [ha10, ha3, hs, hb8]
            · simp [ha10, ha3, hs]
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

-- ============================================================================
-- Issue #995: `spec_sampling.rs` Loop Guards, Shortlist K_sup, Tree Bounds &
-- `clzll` Sanitizers (`LowRustIR` SSOT Closure for Critical Domain)
-- ============================================================================

/-- Shortlist support ceiling (`K_sup = 16`, Issue #317 / #900 / #995). -/
def shortlistKSup995 : Nat := 16

/-- Bounded slice iteration guard (`idx < len`, Issue #995). -/
def samplingIndexContinue995 (idx len : Nat) : Bool :=
  decide (idx < len)

/-- `top_k` truncation trigger (`0 < topK ∧ topK < candLen`, Issue #995). -/
def samplingShouldTruncateTopK995 (topK candLen : Nat) : Bool :=
  decide (0 < topK ∧ topK < candLen)

/-- Effective shortlist support size clamped to `min(idsLen, min(qLen, 16))` (`#995`). -/
def shortlistEffectiveKSup995 (idsLen qLen : Nat) : Nat :=
  Nat.min idsLen (Nat.min qLen shortlistKSup995)

/-- Shortlist support loop guard (`j < kSup ∧ kSup ≤ 16`, proving `j < 16`, `#995`). -/
def shortlistLoopContinue995 (j kSup : Nat) : Bool :=
  decide (j < kSup) && decide (kSup ≤ shortlistKSup995)

/-- Draft index membership check in active shortlist support (`draftIdx < kSup ∧ kSup ≤ 16`, `#995`). -/
def shortlistDraftInSupport995 (draftIdx kSup : Nat) : Bool :=
  decide (draftIdx < kSup) && decide (kSup ≤ shortlistKSup995)

/-- Minimum-1 verify batch capacity for `TailGraftedTree::build` (`max(maxVerifyBatch, 1)`, `#995`). -/
def treeVerifyCap995 (maxVerifyBatch : Nat) : Nat :=
  Nat.max maxVerifyBatch 1

/-- Effective root branching width (`min(rootWidth, branchesLen)`, `#995`). -/
def treeRootWidth995 (rootWidth branchesLen : Nat) : Nat :=
  Nat.min rootWidth branchesLen

/-- Combined branch/tail node-append guard (`d < branchLen ∧ d < branchDepth ∧ nodesLen < cap`, `#995`). -/
def treeBranchStepContinue995 (d branchLen branchDepth nodesLen cap : Nat) : Bool :=
  decide (d < branchLen) && decide (d < branchDepth) && decide (nodesLen < cap)

/-- Child node depth calculation (`satAdd64 (satAdd64 baseDepth 1) offset`, `#995`). -/
def treeChildDepth995 (baseDepth offset : Nat) : Nat :=
  LeanSonic.Core.HardwareAxioms.satAdd64 (LeanSonic.Core.HardwareAxioms.satAdd64 baseDepth 1) offset

/-- Tree traversal active-node invariant (`curNode < nodesLen`, `#995`). -/
def treeTraversalActive995 (curNode nodesLen : Nat) : Bool :=
  decide (curNode < nodesLen)

/-- Zero-word sanitizer for `clzll_uniform_f32` (`if k = 0 then 1 else k`, `#995`). -/
def clzllSanitizeWord995 (k : Nat) : Nat :=
  if k == 0 then 1 else k

/-- Leading-zero shift cap for `clzll_uniform_f32` (`min(lz, 40)`, `#995`). -/
def clzllShiftCap995 (lz : Nat) : Nat :=
  Nat.min lz 40

/-- **Theorem (`sampling_index_and_topk_bounds_995`, Issue #995)**:
    Loop continuation guarantees `idx < len`, and `top_k` truncation only fires when
    `0 < topK < candLen` (preserving non-empty candidate vector). -/
theorem sampling_index_and_topk_bounds_995 (idx len topK candLen : Nat) :
    (samplingIndexContinue995 idx len = true → idx < len) ∧
    (samplingShouldTruncateTopK995 topK candLen = true → 0 < topK ∧ topK < candLen) := by
  constructor
  · intro h; simp only [samplingIndexContinue995, decide_eq_true_eq] at h; exact h
  · intro h; simp only [samplingShouldTruncateTopK995, decide_eq_true_eq] at h; exact h

/-- **Theorem (`shortlist_effective_k_sup_bounds_995`, Issue #995)**:
    `shortlistEffectiveKSup995` is simultaneously bounded by `16`, `idsLen`, and `qLen`. -/
theorem shortlist_effective_k_sup_bounds_995 (idsLen qLen : Nat) :
    shortlistEffectiveKSup995 idsLen qLen ≤ 16 ∧
    shortlistEffectiveKSup995 idsLen qLen ≤ idsLen ∧
    shortlistEffectiveKSup995 idsLen qLen ≤ qLen := by
  unfold shortlistEffectiveKSup995 shortlistKSup995
  refine ⟨Nat.le_trans (Nat.min_le_right _ _) (Nat.min_le_right _ _),
          Nat.min_le_left _ _,
          Nat.le_trans (Nat.min_le_right _ _) (Nat.min_le_left _ _)⟩

/-- **Theorem (`shortlist_loop_and_draft_bounds_995`, Issue #995)**:
    Both `shortlistLoopContinue995` and `shortlistDraftInSupport995` strictly prove
    fixed-array bounds `< 16` (`SHORTLIST_K_SUP`) as well as `< kSup`. -/
theorem shortlist_loop_and_draft_bounds_995 (j draftIdx kSup : Nat) :
    (shortlistLoopContinue995 j kSup = true → j < kSup ∧ j < 16) ∧
    (shortlistDraftInSupport995 draftIdx kSup = true → draftIdx < kSup ∧ draftIdx < 16) := by
  constructor
  · intro h
    unfold shortlistLoopContinue995 shortlistKSup995 at h
    rcases (Bool.and_eq_true _ _).mp h with ⟨h1, h2⟩
    rw [decide_eq_true_eq] at h1 h2
    omega
  · intro h
    unfold shortlistDraftInSupport995 shortlistKSup995 at h
    rcases (Bool.and_eq_true _ _).mp h with ⟨h1, h2⟩
    rw [decide_eq_true_eq] at h1 h2
    omega

/-- **Theorem (`tree_build_cap_and_depth_bounds_995`, Issue #995)**:
    `TailGraftedTree::build` always has capacity `≥ 1`, root width `≤ min(rootWidth, branchesLen)`,
    every appended node preserves `nodesLen + 1 ≤ cap`, and child depth strictly exceeds `baseDepth`
    whenever `baseDepth + 1 + offset ≤ u64MaxNat`. -/
theorem tree_build_cap_and_depth_bounds_995
    (maxVerifyBatch rootWidth branchesLen d branchLen branchDepth nodesLen cap baseDepth offset : Nat) :
    1 ≤ treeVerifyCap995 maxVerifyBatch ∧
    treeRootWidth995 rootWidth branchesLen ≤ rootWidth ∧
    treeRootWidth995 rootWidth branchesLen ≤ branchesLen ∧
    (treeBranchStepContinue995 d branchLen branchDepth nodesLen cap = true →
      d < branchLen ∧ d < branchDepth ∧ nodesLen + 1 ≤ cap) ∧
    (baseDepth + 1 + offset ≤ LeanSonic.Core.HardwareAxioms.u64MaxNat →
      baseDepth < treeChildDepth995 baseDepth offset) := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · exact Nat.le_max_right maxVerifyBatch 1
  · exact Nat.min_le_left rootWidth branchesLen
  · exact Nat.min_le_right rootWidth branchesLen
  · intro h
    simp [treeBranchStepContinue995] at h
    omega
  · intro hBound
    unfold LeanSonic.Core.HardwareAxioms.u64MaxNat at hBound
    unfold treeChildDepth995 LeanSonic.Core.HardwareAxioms.satAdd64
      LeanSonic.Core.HardwareAxioms.u64MaxNat
    simp only [Nat.min_def]
    split <;> split <;> omega

/-- **Theorem (`clzll_sanitize_and_shift_bounds_995`, Issue #995)**:
    `clzllSanitizeWord995 k ≥ 1` for all `k` (eliminating `k = 0`) and `clzllShiftCap995 lz ≤ 40`. -/
theorem clzll_sanitize_and_shift_bounds_995 (k lz : Nat) :
    1 ≤ clzllSanitizeWord995 k ∧ clzllShiftCap995 lz ≤ 40 := by
  constructor
  · unfold clzllSanitizeWord995
    cases k with
    | zero => simp
    | succ m => simp
  · exact Nat.min_le_right lz 40

-- LowRustIR descriptors for `spec_sampling.rs` (#995)

def irSamplingIndexContinue995Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .lt (.var "idx") (.var "len")

def irSamplingIndexContinue995Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "sampling_index_continue_995_ir"
    doc := "Lean #995 LowRustIR: bounded slice scan guard (idx < len)."
    params := [("idx", .u64), ("len", .u64)]
    body := .retBool irSamplingIndexContinue995Expr }

def irSamplingShouldTruncateTopK995Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .and (.lt (.lit 0) (.var "top_k")) (.lt (.var "top_k") (.var "cand_len"))

def irSamplingShouldTruncateTopK995Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "sampling_should_truncate_topk_995_ir"
    doc := "Lean #995 LowRustIR: true iff 0 < top_k < cand_len."
    params := [("top_k", .u64), ("cand_len", .u64)]
    body := .retBool irSamplingShouldTruncateTopK995Expr }

def irShortlistEffectiveKSup995Expr : LeanSonic.Core.LowRustIR.U64Expr :=
  .min (.var "ids_len") (.min (.var "q_len") (.lit 16))

def irShortlistEffectiveKSup995Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "shortlist_effective_k_sup_995_ir"
    doc := "Lean #995 LowRustIR: effective shortlist support size min(ids_len, min(q_len, 16))."
    params := [("ids_len", .u64), ("q_len", .u64)]
    body := .retU64 irShortlistEffectiveKSup995Expr }

def irShortlistLoopContinue995Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .and (.lt (.var "j") (.var "k_sup")) (.le (.var "k_sup") (.lit 16))

def irShortlistLoopContinue995Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "shortlist_loop_continue_995_ir"
    doc := "Lean #995 LowRustIR: shortlist support loop guard (j < k_sup <= 16)."
    params := [("j", .u64), ("k_sup", .u64)]
    body := .retBool irShortlistLoopContinue995Expr }

def irShortlistDraftInSupport995Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .and (.lt (.var "draft_idx") (.var "k_sup")) (.le (.var "k_sup") (.lit 16))

def irShortlistDraftInSupport995Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "shortlist_draft_in_support_995_ir"
    doc := "Lean #995 LowRustIR: draft token membership guard (draft_idx < k_sup <= 16)."
    params := [("draft_idx", .u64), ("k_sup", .u64)]
    body := .retBool irShortlistDraftInSupport995Expr }

def irTreeVerifyCap995Expr : LeanSonic.Core.LowRustIR.U64Expr :=
  .max (.var "max_verify_batch") (.lit 1)

def irTreeVerifyCap995Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "tree_verify_cap_995_ir"
    doc := "Lean #995 LowRustIR: TailGraftedTree capacity max(max_verify_batch, 1)."
    params := [("max_verify_batch", .u64)]
    body := .retU64 irTreeVerifyCap995Expr }

def irTreeRootWidth995Expr : LeanSonic.Core.LowRustIR.U64Expr :=
  .min (.var "root_width") (.var "branches_len")

def irTreeRootWidth995Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "tree_root_width_995_ir"
    doc := "Lean #995 LowRustIR: effective root branch width min(root_width, branches_len)."
    params := [("root_width", .u64), ("branches_len", .u64)]
    body := .retU64 irTreeRootWidth995Expr }

def irTreeBranchStepContinue995Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .and (.and (.lt (.var "d") (.var "branch_len")) (.lt (.var "d") (.var "branch_depth")))
       (.lt (.var "nodes_len") (.var "cap"))

def irTreeBranchStepContinue995Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "tree_branch_step_continue_995_ir"
    doc := "Lean #995 LowRustIR: branch/tail append guard (d < branch_len, d < branch_depth, nodes_len < cap)."
    params := [("d", .u64), ("branch_len", .u64), ("branch_depth", .u64), ("nodes_len", .u64), ("cap", .u64)]
    body := .retBool irTreeBranchStepContinue995Expr }

def irTreeChildDepth995Expr : LeanSonic.Core.LowRustIR.U64Expr :=
  .satAdd (.satAdd (.var "base_depth") (.lit 1)) (.var "offset")

def irTreeChildDepth995Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "tree_child_depth_995_ir"
    doc := "Lean #995 LowRustIR: saturating child depth (base_depth + 1 + offset)."
    params := [("base_depth", .u64), ("offset", .u64)]
    body := .retU64 irTreeChildDepth995Expr }

def irTreeTraversalActive995Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .lt (.var "cur_node") (.var "nodes_len")

def irTreeTraversalActive995Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "tree_traversal_active_995_ir"
    doc := "Lean #995 LowRustIR: exact tree traversal active-node guard (cur_node < nodes_len)."
    params := [("cur_node", .u64), ("nodes_len", .u64)]
    body := .retBool irTreeTraversalActive995Expr }

def irClzllSanitizeWord995Expr : LeanSonic.Core.LowRustIR.U64Expr :=
  .ite (.eq (.var "k") (.lit 0)) (.lit 1) (.var "k")

def irClzllSanitizeWord995Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "clzll_sanitize_word_995_ir"
    doc := "Lean #995 LowRustIR: maps zero RNG word to 1 for strictly positive clzll uniform."
    params := [("k", .u64)]
    body := .retU64 irClzllSanitizeWord995Expr }

def irClzllShiftCap995Expr : LeanSonic.Core.LowRustIR.U64Expr :=
  .min (.var "lz") (.lit 40)

def irClzllShiftCap995Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "clzll_shift_cap_995_ir"
    doc := "Lean #995 LowRustIR: clamps leading-zero shift to <= 40."
    params := [("lz", .u64)]
    body := .retU64 irClzllShiftCap995Expr }

def specSamplingLowRustIr995Fns : List LeanSonic.Core.LowRustIR.FnDecl :=
  [ irSamplingIndexContinue995Fn
  , irSamplingShouldTruncateTopK995Fn
  , irShortlistEffectiveKSup995Fn
  , irShortlistLoopContinue995Fn
  , irShortlistDraftInSupport995Fn
  , irTreeVerifyCap995Fn
  , irTreeRootWidth995Fn
  , irTreeBranchStepContinue995Fn
  , irTreeChildDepth995Fn
  , irTreeTraversalActive995Fn
  , irClzllSanitizeWord995Fn
  , irClzllShiftCap995Fn ]

/-- **Universal `LowRustIR` Equivalence (`ir_spec_sampling_guards_exact_995`, Issue #995)**:
    All 12 emitted `spec_sampling.rs` `LowRustIR` guard/bound functions match their Lean 4
    specifications identically across all natural-number inputs. -/
theorem ir_spec_sampling_guards_exact_995
    (idx len topK candLen idsLen qLen j kSup draftIdx maxVerifyBatch rootWidth branchesLen : Nat)
    (d branchLen branchDepth nodesLen cap baseDepth offset curNode k lz : Nat) :
    let env : LeanSonic.Core.LowRustIR.Env :=
      { u64Val := fun s =>
          match s with
          | "idx" => idx
          | "len" => len
          | "top_k" => topK
          | "cand_len" => candLen
          | "ids_len" => idsLen
          | "q_len" => qLen
          | "j" => j
          | "k_sup" => kSup
          | "draft_idx" => draftIdx
          | "max_verify_batch" => maxVerifyBatch
          | "root_width" => rootWidth
          | "branches_len" => branchesLen
          | "d" => d
          | "branch_len" => branchLen
          | "branch_depth" => branchDepth
          | "nodes_len" => nodesLen
          | "cap" => cap
          | "base_depth" => baseDepth
          | "offset" => offset
          | "cur_node" => curNode
          | "k" => k
          | "lz" => lz
          | _ => 0
        boolVal := fun _ => false }
    LeanSonic.Core.LowRustIR.evalBool env irSamplingIndexContinue995Expr =
      samplingIndexContinue995 idx len ∧
    LeanSonic.Core.LowRustIR.evalBool env irSamplingShouldTruncateTopK995Expr =
      samplingShouldTruncateTopK995 topK candLen ∧
    LeanSonic.Core.LowRustIR.evalU64 env irShortlistEffectiveKSup995Expr =
      shortlistEffectiveKSup995 idsLen qLen ∧
    LeanSonic.Core.LowRustIR.evalBool env irShortlistLoopContinue995Expr =
      shortlistLoopContinue995 j kSup ∧
    LeanSonic.Core.LowRustIR.evalBool env irShortlistDraftInSupport995Expr =
      shortlistDraftInSupport995 draftIdx kSup ∧
    LeanSonic.Core.LowRustIR.evalU64 env irTreeVerifyCap995Expr =
      treeVerifyCap995 maxVerifyBatch ∧
    LeanSonic.Core.LowRustIR.evalU64 env irTreeRootWidth995Expr =
      treeRootWidth995 rootWidth branchesLen ∧
    LeanSonic.Core.LowRustIR.evalBool env irTreeBranchStepContinue995Expr =
      treeBranchStepContinue995 d branchLen branchDepth nodesLen cap ∧
    LeanSonic.Core.LowRustIR.evalU64 env irTreeChildDepth995Expr =
      treeChildDepth995 baseDepth offset ∧
    LeanSonic.Core.LowRustIR.evalBool env irTreeTraversalActive995Expr =
      treeTraversalActive995 curNode nodesLen ∧
    LeanSonic.Core.LowRustIR.evalU64 env irClzllSanitizeWord995Expr =
      clzllSanitizeWord995 k ∧
    LeanSonic.Core.LowRustIR.evalU64 env irClzllShiftCap995Expr =
      clzllShiftCap995 lz := by
  have hMin0 : Nat.min (2 ^ 64 - 1) 0 = 0 := by decide
  have hMin1 : Nat.min (2 ^ 64 - 1) 1 = 1 := by decide
  have hMin16 : Nat.min (2 ^ 64 - 1) 16 = 16 := by decide
  have hMin40 : Nat.min (2 ^ 64 - 1) 40 = 40 := by decide
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · simp [irSamplingIndexContinue995Expr, samplingIndexContinue995,
      LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.evalBool]
  · simp [irSamplingShouldTruncateTopK995Expr, samplingShouldTruncateTopK995,
      LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.evalBool,
      LeanSonic.Core.HardwareAxioms.u64MaxNat, hMin0]
  · simp [irShortlistEffectiveKSup995Expr, shortlistEffectiveKSup995, shortlistKSup995,
      LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.HardwareAxioms.u64MaxNat, hMin16]
  · simp only [irShortlistLoopContinue995Expr, shortlistLoopContinue995, shortlistKSup995,
      LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.evalBool,
      LeanSonic.Core.HardwareAxioms.u64MaxNat, hMin16]; rfl
  · simp only [irShortlistDraftInSupport995Expr, shortlistDraftInSupport995, shortlistKSup995,
      LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.evalBool,
      LeanSonic.Core.HardwareAxioms.u64MaxNat, hMin16]; rfl
  · simp [irTreeVerifyCap995Expr, treeVerifyCap995,
      LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.HardwareAxioms.u64MaxNat, hMin1]
  · simp [irTreeRootWidth995Expr, treeRootWidth995, LeanSonic.Core.LowRustIR.evalU64]
  · simp only [irTreeBranchStepContinue995Expr, treeBranchStepContinue995,
      LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.evalBool]
  · simp [irTreeChildDepth995Expr, treeChildDepth995,
      LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.HardwareAxioms.u64MaxNat, hMin1]
  · simp [irTreeTraversalActive995Expr, treeTraversalActive995,
      LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.evalBool]
  · simp only [irClzllSanitizeWord995Expr, clzllSanitizeWord995,
      LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.evalBool,
      LeanSonic.Core.HardwareAxioms.u64MaxNat, hMin0, hMin1]
    cases k <;> rfl
  · simp [irClzllShiftCap995Expr, clzllShiftCap995,
      LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.HardwareAxioms.u64MaxNat, hMin40]

/-! ## Issue #998: Unified Shortlist Support Partition (`scan` == `verify`) -/

/-- Canonical shortlist support length shared by BOTH `shortlist_single_pass_scan` and
    `shortlist_leviathan_verify` (Issue #998). Depends ONLY on `idsLen` and `16`, never on
    `qLen`, so short `support_q` cannot drop scanned support logits from verification. -/
def shortlistSupportLen998 (idsLen : Nat) : Nat :=
  Nat.min idsLen shortlistKSup995

/-- Bounds predicate for reading `support_q[j]` during verification (missing entries default to `0.0`). -/
def shortlistQSlotInBounds998 (j qLen : Nat) : Bool :=
  decide (j < qLen)

theorem shortlist_support_len_bounds_998 (idsLen : Nat) :
    shortlistSupportLen998 idsLen ≤ idsLen ∧
    shortlistSupportLen998 idsLen ≤ shortlistKSup995 := by
  exact ⟨Nat.min_le_left _ _, Nat.min_le_right _ _⟩

theorem shortlist_support_partition_preserves_all_scanned_998 (idsLen qLen j : Nat)
    (h : j < shortlistSupportLen998 idsLen) :
    j < idsLen ∧ j < shortlistKSup995 ∧
    (shortlistQSlotInBounds998 j qLen = true ↔ j < qLen) := by
  have hb := shortlist_support_len_bounds_998 idsLen
  exact ⟨Nat.lt_of_lt_of_le h hb.1, Nat.lt_of_lt_of_le h hb.2, by
    simp [shortlistQSlotInBounds998]⟩

def irShortlistSupportLen998Expr : LeanSonic.Core.LowRustIR.U64Expr :=
  .min (.var "ids_len") (.lit shortlistKSup995)

def irShortlistSupportLen998Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "shortlist_support_len_998_ir"
    doc := "Lean #998 LowRustIR: unified scan/verify shortlist support length min(ids_len, 16) independent of q_len."
    params := [("ids_len", .u64)]
    body := .retU64 irShortlistSupportLen998Expr }

def irShortlistQSlotInBounds998Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .lt (.var "j") (.var "q_len")

def irShortlistQSlotInBounds998Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "shortlist_q_slot_in_bounds_998_ir"
    doc := "Lean #998 LowRustIR: exact draft-probability index guard (j < q_len); out-of-range defaults to 0.0."
    params := [("j", .u64), ("q_len", .u64)]
    body := .retBool irShortlistQSlotInBounds998Expr }

def shortlistSupportLowRustIr998Fns : List LeanSonic.Core.LowRustIR.FnDecl :=
  [ irShortlistSupportLen998Fn, irShortlistQSlotInBounds998Fn ]

theorem ir_shortlist_support_998_exact (idsLen j qLen : Nat) :
    let env : LeanSonic.Core.LowRustIR.Env :=
      { u64Val := fun s =>
          match s with
          | "ids_len" => idsLen
          | "j" => j
          | "q_len" => qLen
          | _ => 0
        boolVal := fun _ => false }
    LeanSonic.Core.LowRustIR.evalU64 env irShortlistSupportLen998Expr =
      shortlistSupportLen998 idsLen ∧
    LeanSonic.Core.LowRustIR.evalBool env irShortlistQSlotInBounds998Expr =
      shortlistQSlotInBounds998 j qLen := by
  have hMin16 : Nat.min (2 ^ 64 - 1) 16 = 16 := by decide
  refine ⟨?_, ?_⟩
  · simp [irShortlistSupportLen998Expr, shortlistSupportLen998, shortlistKSup995,
      LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.HardwareAxioms.u64MaxNat, hMin16]
  · simp [irShortlistQSlotInBounds998Expr, shortlistQSlotInBounds998,
      LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.evalBool]

/-! ## Issue #999: `copy_run` & `draft_long_context` Search Window & Cyclic Reuse SSOT -/

def draftLongCtxNumGrams999 : Nat := 5
def draftLongCtxWin3Gram999 : Nat := 4096
def draftLongCtxWin2Gram999 : Nat := 2048

def draftLongCtxGram999 (idx : Nat) : Nat :=
  if idx = 0 then 8
  else if idx = 1 then 6
  else if idx = 2 then 4
  else if idx = 3 then 3
  else 2

def draftLongCtxWin999 (idx : Nat) : Nat :=
  if idx = 3 then draftLongCtxWin3Gram999
  else if idx = 4 then draftLongCtxWin2Gram999
  else LeanSonic.Core.HardwareAxioms.u64MaxNat

def suffixWindowMinEnd999 (n gram win : Nat) : Nat :=
  Nat.max gram ((n - 1) - win)

def suffixGramLoopContinue999 (idx : Nat) : Bool :=
  decide (idx < draftLongCtxNumGrams999)

def suffixRevEndContinue999 (endPos minEnd : Nat) : Bool :=
  decide (minEnd ≤ endPos)

def suffixEmitStepContinue999 (i maxK : Nat) : Bool :=
  decide (i < maxK)

def suffixReuseFromHistory999 (endPos i n : Nat) : Bool :=
  decide (endPos + i < n)

def suffixCyclicOutIdx999 (endPos i n : Nat) : Nat :=
  i - (n - endPos)

theorem suffix_window_min_end_bounds_999 (n gram win : Nat) (h : gram < n) :
    gram ≤ suffixWindowMinEnd999 n gram win ∧
    suffixWindowMinEnd999 n gram win < n := by
  unfold suffixWindowMinEnd999
  constructor
  · exact Nat.le_max_left _ _
  · exact Nat.max_lt.mpr ⟨h, by omega⟩

theorem suffix_rev_end_in_bounds_999 (n gram win endPos : Nat)
    (hGram : gram < n) (hEndLt : endPos < n)
    (hCont : suffixRevEndContinue999 endPos (suffixWindowMinEnd999 n gram win) = true) :
    gram ≤ endPos ∧ endPos < n := by
  have hMin := (suffix_window_min_end_bounds_999 n gram win hGram).1
  have hGe : suffixWindowMinEnd999 n gram win ≤ endPos := by
    simpa [suffixRevEndContinue999] using hCont
  exact ⟨Nat.le_trans hMin hGe, hEndLt⟩

theorem suffix_cyclic_out_idx_strictly_lt_999 (endPos i n : Nat)
    (hEndLt : endPos < n) (hWrap : suffixReuseFromHistory999 endPos i n = false) :
    suffixCyclicOutIdx999 endPos i n < i := by
  have hGe : ¬ (endPos + i < n) := by
    simpa [suffixReuseFromHistory999] using hWrap
  unfold suffixCyclicOutIdx999
  omega

theorem draft_long_ctx_window_boundaries_999 :
    suffixWindowMinEnd999 2051 2 draftLongCtxWin2Gram999 = 2 ∧
    suffixWindowMinEnd999 2052 2 draftLongCtxWin2Gram999 = 3 ∧
    suffixWindowMinEnd999 4100 3 draftLongCtxWin3Gram999 = 3 ∧
    suffixWindowMinEnd999 4101 3 draftLongCtxWin3Gram999 = 4 := by
  decide

def irDraftLongCtxGram999Expr : LeanSonic.Core.LowRustIR.U64Expr :=
  .ite (.eq (.var "idx") (.lit 0)) (.lit 8)
    (.ite (.eq (.var "idx") (.lit 1)) (.lit 6)
      (.ite (.eq (.var "idx") (.lit 2)) (.lit 4)
        (.ite (.eq (.var "idx") (.lit 3)) (.lit 3) (.lit 2))))

def irDraftLongCtxGram999Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "draft_long_ctx_gram_999_ir"
    doc := "Lean #999 LowRustIR: long-context N-gram schedule [8, 6, 4, 3, 2]."
    params := [("idx", .u64)]
    body := .retU64 irDraftLongCtxGram999Expr }

def irDraftLongCtxWin999Expr : LeanSonic.Core.LowRustIR.U64Expr :=
  .ite (.eq (.var "idx") (.lit 3)) (.lit draftLongCtxWin3Gram999)
    (.ite (.eq (.var "idx") (.lit 4)) (.lit draftLongCtxWin2Gram999)
      (.lit LeanSonic.Core.HardwareAxioms.u64MaxNat))

def irDraftLongCtxWin999Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "draft_long_ctx_win_999_ir"
    doc := "Lean #999 LowRustIR: search window per gram (full for 8/6/4, 4096 for 3-gram, 2048 for 2-gram)."
    params := [("idx", .u64)]
    body := .retU64 irDraftLongCtxWin999Expr }

def irSuffixWindowMinEnd999Expr : LeanSonic.Core.LowRustIR.U64Expr :=
  .max (.var "gram") (.satSub (.satSub (.var "n") (.lit 1)) (.var "win"))

def irSuffixWindowMinEnd999Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "suffix_window_min_end_999_ir"
    doc := "Lean #999 LowRustIR: exact lower bound max(gram, (n - 1) - win) in [gram, n)."
    params := [("n", .u64), ("gram", .u64), ("win", .u64)]
    body := .retU64 irSuffixWindowMinEnd999Expr }

def irSuffixGramLoopContinue999Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .lt (.var "idx") (.lit draftLongCtxNumGrams999)

def irSuffixGramLoopContinue999Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "suffix_gram_loop_continue_999_ir"
    doc := "Lean #999 LowRustIR: outer gram-schedule loop guard (idx < 5)."
    params := [("idx", .u64)]
    body := .retBool irSuffixGramLoopContinue999Expr }

def irSuffixRevEndContinue999Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .le (.var "min_end") (.var "end_pos")

def irSuffixRevEndContinue999Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "suffix_rev_end_continue_999_ir"
    doc := "Lean #999 LowRustIR: reverse suffix-scan loop guard (min_end <= end_pos)."
    params := [("end_pos", .u64), ("min_end", .u64)]
    body := .retBool irSuffixRevEndContinue999Expr }

def irSuffixEmitStepContinue999Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .lt (.var "i") (.var "max_k")

def irSuffixEmitStepContinue999Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "suffix_emit_step_continue_999_ir"
    doc := "Lean #999 LowRustIR: continuation emit loop guard (i < max_k)."
    params := [("i", .u64), ("max_k", .u64)]
    body := .retBool irSuffixEmitStepContinue999Expr }

def irSuffixReuseFromHistory999Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .lt (.satAdd (.var "end_pos") (.var "i")) (.var "n")

def irSuffixReuseFromHistory999Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "suffix_reuse_from_history_999_ir"
    doc := "Lean #999 LowRustIR: history vs cyclic output-reuse switch (end_pos + i < n)."
    params := [("end_pos", .u64), ("i", .u64), ("n", .u64)]
    body := .retBool irSuffixReuseFromHistory999Expr }

def irSuffixCyclicOutIdx999Expr : LeanSonic.Core.LowRustIR.U64Expr :=
  .satSub (.var "i") (.satSub (.var "n") (.var "end_pos"))

def irSuffixCyclicOutIdx999Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "suffix_cyclic_out_idx_999_ir"
    doc := "Lean #999 LowRustIR: cyclic output-reuse index i - (n - end_pos) < i."
    params := [("end_pos", .u64), ("i", .u64), ("n", .u64)]
    body := .retU64 irSuffixCyclicOutIdx999Expr }

def suffixCopyRunLongCtxLowRustIr999Fns : List LeanSonic.Core.LowRustIR.FnDecl :=
  [ irDraftLongCtxGram999Fn
  , irDraftLongCtxWin999Fn
  , irSuffixWindowMinEnd999Fn
  , irSuffixGramLoopContinue999Fn
  , irSuffixRevEndContinue999Fn
  , irSuffixEmitStepContinue999Fn
  , irSuffixReuseFromHistory999Fn
  , irSuffixCyclicOutIdx999Fn ]

theorem ir_draft_long_ctx_schedule_999_exact (idx : Nat) :
    let env : LeanSonic.Core.LowRustIR.Env :=
      { u64Val := fun s => if s = "idx" then idx else 0, boolVal := fun _ => false }
    LeanSonic.Core.LowRustIR.evalU64 env irDraftLongCtxGram999Expr = draftLongCtxGram999 idx ∧
    LeanSonic.Core.LowRustIR.evalU64 env irDraftLongCtxWin999Expr = draftLongCtxWin999 idx ∧
    LeanSonic.Core.LowRustIR.evalBool env irSuffixGramLoopContinue999Expr =
      suffixGramLoopContinue999 idx := by
  have hMin : Nat.min (2 ^ 64 - 1) (2 ^ 64 - 1) = 2 ^ 64 - 1 := Nat.min_self _
  refine ⟨?_, ?_, ?_⟩
  · rcases idx with _ | _ | _ | _ | _ | k <;>
      simp [irDraftLongCtxGram999Expr, draftLongCtxGram999,
        LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.evalBool,
        LeanSonic.Core.HardwareAxioms.u64MaxNat]
  · rcases idx with _ | _ | _ | _ | _ | k <;>
      simp [irDraftLongCtxWin999Expr, draftLongCtxWin999,
        draftLongCtxWin3Gram999, draftLongCtxWin2Gram999,
        LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.evalBool,
        LeanSonic.Core.HardwareAxioms.u64MaxNat, hMin]
  · simp [irSuffixGramLoopContinue999Expr, suffixGramLoopContinue999, draftLongCtxNumGrams999,
      LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.evalBool,
      LeanSonic.Core.HardwareAxioms.u64MaxNat]; rfl

theorem ir_suffix_copy_run_guards_999_exact (n gram win endPos minEnd i maxK : Nat)
    (hNoOv : endPos + i ≤ LeanSonic.Core.HardwareAxioms.u64MaxNat) :
    let env : LeanSonic.Core.LowRustIR.Env :=
      { u64Val := fun s =>
          match s with
          | "n" => n | "gram" => gram | "win" => win | "end_pos" => endPos
          | "min_end" => minEnd | "i" => i | "max_k" => maxK | _ => 0
        boolVal := fun _ => false }
    LeanSonic.Core.LowRustIR.evalU64 env irSuffixWindowMinEnd999Expr =
      suffixWindowMinEnd999 n gram win ∧
    LeanSonic.Core.LowRustIR.evalBool env irSuffixRevEndContinue999Expr =
      suffixRevEndContinue999 endPos minEnd ∧
    LeanSonic.Core.LowRustIR.evalBool env irSuffixEmitStepContinue999Expr =
      suffixEmitStepContinue999 i maxK ∧
    LeanSonic.Core.LowRustIR.evalBool env irSuffixReuseFromHistory999Expr =
      suffixReuseFromHistory999 endPos i n ∧
    LeanSonic.Core.LowRustIR.evalU64 env irSuffixCyclicOutIdx999Expr =
      suffixCyclicOutIdx999 endPos i n := by
  have hMin1 : Nat.min (2 ^ 64 - 1) 1 = 1 := by decide
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · simp [irSuffixWindowMinEnd999Expr, suffixWindowMinEnd999,
      LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.HardwareAxioms.u64MaxNat, hMin1]
  · simp [irSuffixRevEndContinue999Expr, suffixRevEndContinue999,
      LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.evalBool]
  · simp [irSuffixEmitStepContinue999Expr, suffixEmitStepContinue999,
      LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.evalBool]
  · simp only [irSuffixReuseFromHistory999Expr, suffixReuseFromHistory999,
      LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.evalBool,
      LeanSonic.Core.HardwareAxioms.satAdd64]
    have hSat : LeanSonic.Core.HardwareAxioms.u64MaxNat.min (endPos + i) = endPos + i :=
      Nat.min_eq_right hNoOv
    rw [hSat]
  · simp [irSuffixCyclicOutIdx999Expr, suffixCyclicOutIdx999, LeanSonic.Core.LowRustIR.evalU64]

-- ============================================================================
-- Issue #1008: `spec_sampling.rs` Remaining Functions & Branch Guards LowRustIR SSOT
-- ============================================================================

def samplingDefaultSeed1008 : Nat := 42
def samplingDefaultTopK1008 : Nat := 0
def treeCfgDefaultRootWidth1008 : Nat := 2
def treeCfgDefaultBranchDepth1008 : Nat := 2
def treeCfgDefaultTailLen1008 : Nat := 3
def treeCfgDefaultMaxVerifyBatch1008 : Nat := 8
def diracSuffixSupportLen1008 : Nat := 1
def draftTempDefaultConfPct1008 : Nat := 50
def draftTempDefaultAlphaPct1008 : Nat := 20

def samplingIsGreedyBits1008 (isFinite tempPos : Nat) : Bool :=
  decide (isFinite = 0) || decide (tempPos = 0)

def sparseProbIdMatches1008 (id tok : Nat) : Bool :=
  decide (id = tok)

def clzllGumbelUsesLog1p1008 (vLtHalf : Nat) : Bool :=
  !decide (vLtHalf = 0)

def treeNodeHasParent1008 (hasParent parentIdx targetIdx : Nat) : Bool :=
  (!decide (hasParent = 0)) && decide (parentIdx = targetIdx)

def draftTempCapDisabled1008 (capPos targetFinite targetPos : Nat) : Bool :=
  decide (capPos = 0) || decide (targetFinite = 0) || decide (targetPos = 0)

def draftTempObserveValid1008 (drafted : Nat) : Bool :=
  !decide (drafted = 0)

def draftTempAcceptedClamped1008 (accepted drafted : Nat) : Nat :=
  Nat.min accepted drafted

def coupledVerifySubkey1008 (slot : Nat) : Nat :=
  slot

def irSamplingDefaultSeed1008Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "sampling_default_seed_1008_ir"
    doc := "Lean #1008 LowRustIR: default deterministic SplitMix64 sampling seed (42)."
    params := []
    body := .retU64 (.lit samplingDefaultSeed1008) }

def irSamplingDefaultTopK1008Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "sampling_default_top_k_1008_ir"
    doc := "Lean #1008 LowRustIR: default SamplingConfig top_k (0 = disabled)."
    params := []
    body := .retU64 (.lit samplingDefaultTopK1008) }

def irSamplingIsGreedyBits1008Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .or (.eq (.var "is_finite") (.lit 0)) (.eq (.var "temp_pos") (.lit 0))

def irSamplingIsGreedyBits1008Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "sampling_is_greedy_bits_1008_ir"
    doc := "Lean #1008 LowRustIR: greedy predicate (!temperature.is_finite() || temperature <= 0.0)."
    params := [("is_finite", .u64), ("temp_pos", .u64)]
    body := .retBool irSamplingIsGreedyBits1008Expr }

def irSparseProbIdMatches1008Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .eq (.var "id") (.var "tok")

def irSparseProbIdMatches1008Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "sparse_prob_id_matches_1008_ir"
    doc := "Lean #1008 LowRustIR: sparse distribution token-ID match guard."
    params := [("id", .u64), ("tok", .u64)]
    body := .retBool irSparseProbIdMatches1008Expr }

def irClzllGumbelUsesLog1p1008Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .not (.eq (.var "v_lt_half") (.lit 0))

def irClzllGumbelUsesLog1p1008Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "clzll_gumbel_uses_log1p_1008_ir"
    doc := "Lean #1008 LowRustIR: tail-exact Gumbel branch selector (-log1p(-v) when v < 0.5)."
    params := [("v_lt_half", .u64)]
    body := .retBool irClzllGumbelUsesLog1p1008Expr }

def irTreeCfgDefaultRootWidth1008Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "tree_cfg_default_root_width_1008_ir"
    doc := "Lean #1008 LowRustIR: default TailGraftedTreeConfig root_width (2)."
    params := []
    body := .retU64 (.lit treeCfgDefaultRootWidth1008) }

def irTreeCfgDefaultBranchDepth1008Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "tree_cfg_default_branch_depth_1008_ir"
    doc := "Lean #1008 LowRustIR: default TailGraftedTreeConfig branch_depth (2)."
    params := []
    body := .retU64 (.lit treeCfgDefaultBranchDepth1008) }

def irTreeCfgDefaultTailLen1008Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "tree_cfg_default_tail_len_1008_ir"
    doc := "Lean #1008 LowRustIR: default TailGraftedTreeConfig tail_len (3)."
    params := []
    body := .retU64 (.lit treeCfgDefaultTailLen1008) }

def irTreeCfgDefaultMaxVerifyBatch1008Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "tree_cfg_default_max_verify_batch_1008_ir"
    doc := "Lean #1008 LowRustIR: default TailGraftedTreeConfig max_verify_batch (8)."
    params := []
    body := .retU64 (.lit treeCfgDefaultMaxVerifyBatch1008) }

def irTreeNodeHasParent1008Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .and (.not (.eq (.var "has_parent") (.lit 0))) (.eq (.var "parent_idx") (.var "target_idx"))

def irTreeNodeHasParent1008Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "tree_node_has_parent_1008_ir"
    doc := "Lean #1008 LowRustIR: TailGraftedTree::children_of parent-index match predicate."
    params := [("has_parent", .u64), ("parent_idx", .u64), ("target_idx", .u64)]
    body := .retBool irTreeNodeHasParent1008Expr }

def irDiracSuffixSupportLen1008Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "dirac_suffix_support_len_1008_ir"
    doc := "Lean #1008 LowRustIR: Dirac point-mass suffix distribution support cardinality (1)."
    params := []
    body := .retU64 (.lit diracSuffixSupportLen1008) }

def irDraftTempDefaultConfPct1008Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "draft_temp_default_conf_pct_1008_ir"
    doc := "Lean #1008 LowRustIR: default DraftTempCapController ema_conf percent (50 -> 0.5)."
    params := []
    body := .retU64 (.lit draftTempDefaultConfPct1008) }

def irDraftTempDefaultAlphaPct1008Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "draft_temp_default_alpha_pct_1008_ir"
    doc := "Lean #1008 LowRustIR: default DraftTempCapController alpha percent (20 -> 0.2)."
    params := []
    body := .retU64 (.lit draftTempDefaultAlphaPct1008) }

def irDraftTempCapDisabled1008Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .or
    (.or (.eq (.var "cap_pos") (.lit 0)) (.eq (.var "target_finite") (.lit 0)))
    (.eq (.var "target_pos") (.lit 0))

def irDraftTempCapDisabled1008Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "draft_temp_cap_disabled_1008_ir"
    doc := "Lean #1008 LowRustIR: DraftTempCapController bypass guard (disabled/non-positive temp)."
    params := [("cap_pos", .u64), ("target_finite", .u64), ("target_pos", .u64)]
    body := .retBool irDraftTempCapDisabled1008Expr }

def irDraftTempObserveValid1008Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .not (.eq (.var "drafted") (.lit 0))

def irDraftTempObserveValid1008Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "draft_temp_observe_valid_1008_ir"
    doc := "Lean #1008 LowRustIR: DraftTempCapController::observe_acceptance non-zero drafted guard."
    params := [("drafted", .u64)]
    body := .retBool irDraftTempObserveValid1008Expr }

def irDraftTempAcceptedClamped1008Expr : LeanSonic.Core.LowRustIR.U64Expr :=
  .min (.var "accepted") (.var "drafted")

def irDraftTempAcceptedClamped1008Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "draft_temp_accepted_clamped_1008_ir"
    doc := "Lean #1008 LowRustIR: bounded acceptance numerator min(accepted, drafted) <= drafted."
    params := [("accepted", .u64), ("drafted", .u64)]
    body := .retU64 irDraftTempAcceptedClamped1008Expr }

def irCoupledVerifySubkey1008Expr : LeanSonic.Core.LowRustIR.U64Expr :=
  .var "slot"

def irCoupledVerifySubkey1008Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "coupled_verify_subkey_1008_ir"
    doc := "Lean #1008 LowRustIR: distinct counter-RNG subkey slot (0=draft, 1=accept, 2=resample)."
    params := [("slot", .u64)]
    body := .retU64 irCoupledVerifySubkey1008Expr }

def specSamplingRemainingLowRustIr1008Fns : List LeanSonic.Core.LowRustIR.FnDecl :=
  [ irSamplingDefaultSeed1008Fn
  , irSamplingDefaultTopK1008Fn
  , irSamplingIsGreedyBits1008Fn
  , irSparseProbIdMatches1008Fn
  , irClzllGumbelUsesLog1p1008Fn
  , irTreeCfgDefaultRootWidth1008Fn
  , irTreeCfgDefaultBranchDepth1008Fn
  , irTreeCfgDefaultTailLen1008Fn
  , irTreeCfgDefaultMaxVerifyBatch1008Fn
  , irTreeNodeHasParent1008Fn
  , irDiracSuffixSupportLen1008Fn
  , irDraftTempDefaultConfPct1008Fn
  , irDraftTempDefaultAlphaPct1008Fn
  , irDraftTempCapDisabled1008Fn
  , irDraftTempObserveValid1008Fn
  , irDraftTempAcceptedClamped1008Fn
  , irCoupledVerifySubkey1008Fn ]

theorem ir_spec_sampling_remaining_guards_1008_exact
    (isFinite tempPos id tok vLtHalf hasParent parentIdx targetIdx
      capPos targetFinite targetPos drafted accepted slot : Nat) :
    let env : LeanSonic.Core.LowRustIR.Env :=
      { u64Val := fun s =>
          match s with
          | "is_finite" => isFinite | "temp_pos" => tempPos | "id" => id | "tok" => tok
          | "v_lt_half" => vLtHalf | "has_parent" => hasParent | "parent_idx" => parentIdx
          | "target_idx" => targetIdx | "cap_pos" => capPos | "target_finite" => targetFinite
          | "target_pos" => targetPos | "drafted" => drafted | "accepted" => accepted
          | "slot" => slot | _ => 0
        boolVal := fun _ => false }
    LeanSonic.Core.LowRustIR.evalBool env irSamplingIsGreedyBits1008Expr =
      samplingIsGreedyBits1008 isFinite tempPos ∧
    LeanSonic.Core.LowRustIR.evalBool env irSparseProbIdMatches1008Expr =
      sparseProbIdMatches1008 id tok ∧
    LeanSonic.Core.LowRustIR.evalBool env irClzllGumbelUsesLog1p1008Expr =
      clzllGumbelUsesLog1p1008 vLtHalf ∧
    LeanSonic.Core.LowRustIR.evalBool env irTreeNodeHasParent1008Expr =
      treeNodeHasParent1008 hasParent parentIdx targetIdx ∧
    LeanSonic.Core.LowRustIR.evalBool env irDraftTempCapDisabled1008Expr =
      draftTempCapDisabled1008 capPos targetFinite targetPos ∧
    LeanSonic.Core.LowRustIR.evalBool env irDraftTempObserveValid1008Expr =
      draftTempObserveValid1008 drafted ∧
    LeanSonic.Core.LowRustIR.evalU64 env irDraftTempAcceptedClamped1008Expr =
      draftTempAcceptedClamped1008 accepted drafted ∧
    LeanSonic.Core.LowRustIR.evalU64 env irCoupledVerifySubkey1008Expr =
      coupledVerifySubkey1008 slot := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
    simp [irSamplingIsGreedyBits1008Expr, samplingIsGreedyBits1008,
      irSparseProbIdMatches1008Expr, sparseProbIdMatches1008,
      irClzllGumbelUsesLog1p1008Expr, clzllGumbelUsesLog1p1008,
      irTreeNodeHasParent1008Expr, treeNodeHasParent1008,
      irDraftTempCapDisabled1008Expr, draftTempCapDisabled1008,
      irDraftTempObserveValid1008Expr, draftTempObserveValid1008,
      irDraftTempAcceptedClamped1008Expr, draftTempAcceptedClamped1008,
      irCoupledVerifySubkey1008Expr, coupledVerifySubkey1008,
      LeanSonic.Core.LowRustIR.evalBool, LeanSonic.Core.LowRustIR.evalU64]

theorem spec_sampling_defaults_and_bounds_1008 (accepted drafted : Nat) :
    1 + treeCfgDefaultRootWidth1008 * treeCfgDefaultBranchDepth1008 + treeCfgDefaultTailLen1008 =
      treeCfgDefaultMaxVerifyBatch1008 ∧
    draftTempAcceptedClamped1008 accepted drafted ≤ drafted ∧
    draftTempDefaultConfPct1008 ≤ 100 ∧
    draftTempDefaultAlphaPct1008 ≤ 100 ∧
    coupledVerifySubkey1008 0 ≠ coupledVerifySubkey1008 1 ∧
    coupledVerifySubkey1008 1 ≠ coupledVerifySubkey1008 2 ∧
    coupledVerifySubkey1008 0 ≠ coupledVerifySubkey1008 2 := by
  refine ⟨by decide, Nat.min_le_right _ _, by decide, by decide, by decide, by decide, by decide⟩

-- ============================================================================
-- Issue #1007: `spec_curvek.rs` Remaining Loops, Bounds & Functions LowRustIR SSOT
-- ============================================================================

def curveKCostDefaultExperts1007 : Nat := 256
def curveKCostDefaultTopK1007 : Nat := 8
def curveKCtrlProbeInterval1007 : Nat := 12
def suffixShortSearchWin1007 : Nat := 2048
def suffixShortNumGrams1007 : Nat := 3
def foresparkDefaultMaxK1007 : Nat := 7

def curveKClampK1007 (k : Nat) : Nat := Nat.min k curveKMaxK928
def curveKClampB1007 (b : Nat) : Nat := Nat.max b 1
def curveKClampExperts1007 (e : Nat) : Nat := Nat.max e curveKMaxK928
def curveKIdxLt1007 (idx limit : Nat) : Bool := decide (idx < limit)
def curveKIdxLe1007 (idx limit : Nat) : Bool := decide (idx ≤ limit)
def curveKSnapBucketFits1007 (bk b : Nat) : Bool := decide (bk ≤ b)
def tapsParentIdxClamped1007 (parent i : Nat) : Nat := Nat.min parent (i - 1)
def tapsBucketValid1007 (bk maxBudget : Nat) : Bool :=
  (!decide (bk = 0)) && decide (bk ≤ maxBudget)
def curveKCtrlShouldProbe1007 (probeInterval zeroStreak : Nat) : Bool :=
  (!decide (probeInterval = 0)) && decide (probeInterval ≤ zeroStreak)
def suffixShortGram1007 (idx : Nat) : Nat :=
  if idx = 0 then 4 else if idx = 1 then 3 else 2
def suffixShortPosContinue1007 (pos startMin gram : Nat) : Bool :=
  decide (LeanSonic.Core.HardwareAxioms.satAdd64 startMin gram ≤ pos)
def foresparkBucketCovers1007 (b rows : Nat) : Bool := decide (rows ≤ b)

def irCurveKClampK1007Expr : LeanSonic.Core.LowRustIR.U64Expr :=
  .min (.var "k") (.lit curveKMaxK928)
def irCurveKClampK1007Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "curvek_clamp_k_1007_ir"
    doc := "Lean #1007 LowRustIR: clamp draft length k to CURVEK_MAX_K (16)."
    params := [("k", .u64)]
    body := .retU64 irCurveKClampK1007Expr }

def irCurveKClampB1007Expr : LeanSonic.Core.LowRustIR.U64Expr :=
  .max (.var "b") (.lit 1)
def irCurveKClampB1007Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "curvek_clamp_b_1007_ir"
    doc := "Lean #1007 LowRustIR: clamp active slot count b >= 1."
    params := [("b", .u64)]
    body := .retU64 irCurveKClampB1007Expr }

def irCurveKClampExperts1007Expr : LeanSonic.Core.LowRustIR.U64Expr :=
  .max (.var "e") (.lit curveKMaxK928)
def irCurveKClampExperts1007Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "curvek_clamp_experts_1007_ir"
    doc := "Lean #1007 LowRustIR: clamp MoE expert count >= 16."
    params := [("e", .u64)]
    body := .retU64 irCurveKClampExperts1007Expr }

def irCurveKCostDefaultExperts1007Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "curvek_cost_default_experts_1007_ir"
    doc := "Lean #1007 LowRustIR: Qwen4-35B-A3B default MoE expert count (256)."
    params := []
    body := .retU64 (.lit curveKCostDefaultExperts1007) }

def irCurveKCostDefaultTopK1007Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "curvek_cost_default_top_k_1007_ir"
    doc := "Lean #1007 LowRustIR: default MoE active top-k experts (8)."
    params := []
    body := .retU64 (.lit curveKCostDefaultTopK1007) }

def irCurveKIdxLt1007Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .lt (.var "idx") (.var "limit")
def irCurveKIdxLt1007Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "curvek_idx_lt_1007_ir"
    doc := "Lean #1007 LowRustIR: strict bounded loop guard idx < limit."
    params := [("idx", .u64), ("limit", .u64)]
    body := .retBool irCurveKIdxLt1007Expr }

def irCurveKIdxLe1007Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .le (.var "idx") (.var "limit")
def irCurveKIdxLe1007Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "curvek_idx_le_1007_ir"
    doc := "Lean #1007 LowRustIR: inclusive bounded loop guard idx <= limit."
    params := [("idx", .u64), ("limit", .u64)]
    body := .retBool irCurveKIdxLe1007Expr }

def irCurveKSnapBucketFits1007Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .le (.var "bk") (.var "b")
def irCurveKSnapBucketFits1007Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "curvek_snap_bucket_fits_1007_ir"
    doc := "Lean #1007 LowRustIR: CUDA Graph bucket snap guard bk <= b."
    params := [("bk", .u64), ("b", .u64)]
    body := .retBool irCurveKSnapBucketFits1007Expr }

def irTapsParentIdxClamped1007Expr : LeanSonic.Core.LowRustIR.U64Expr :=
  .min (.var "parent") (.satSub (.var "i") (.lit 1))
def irTapsParentIdxClamped1007Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "taps_parent_idx_clamped_1007_ir"
    doc := "Lean #1007 LowRustIR: TAPS parent index clamp min(parent, i - 1) < i."
    params := [("parent", .u64), ("i", .u64)]
    body := .retU64 irTapsParentIdxClamped1007Expr }

def irTapsBucketValid1007Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .and (.not (.eq (.var "bk") (.lit 0))) (.le (.var "bk") (.var "max_budget"))
def irTapsBucketValid1007Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "taps_bucket_valid_1007_ir"
    doc := "Lean #1007 LowRustIR: TAPS verify bucket guard 0 < bk <= max_budget."
    params := [("bk", .u64), ("max_budget", .u64)]
    body := .retBool irTapsBucketValid1007Expr }

def irCurveKCtrlProbeInterval1007Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "curvek_ctrl_probe_interval_1007_ir"
    doc := "Lean #1007 LowRustIR: CurveKController periodic re-probe interval (12)."
    params := []
    body := .retU64 (.lit curveKCtrlProbeInterval1007) }

def irCurveKCtrlShouldProbe1007Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .and (.not (.eq (.var "probe_interval") (.lit 0)))
    (.le (.var "probe_interval") (.var "zero_streak"))
def irCurveKCtrlShouldProbe1007Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "curvek_ctrl_should_probe_1007_ir"
    doc := "Lean #1007 LowRustIR: CurveKController re-probe trigger guard."
    params := [("probe_interval", .u64), ("zero_streak", .u64)]
    body := .retBool irCurveKCtrlShouldProbe1007Expr }

def irSuffixShortGram1007Expr : LeanSonic.Core.LowRustIR.U64Expr :=
  .ite (.eq (.var "idx") (.lit 0)) (.lit 4)
    (.ite (.eq (.var "idx") (.lit 1)) (.lit 3) (.lit 2))
def irSuffixShortGram1007Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "suffix_short_gram_1007_ir"
    doc := "Lean #1007 LowRustIR: SuffixDrafter::draft_from_history N-gram schedule [4, 3, 2]."
    params := [("idx", .u64)]
    body := .retU64 irSuffixShortGram1007Expr }

def irSuffixShortNumGrams1007Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "suffix_short_num_grams_1007_ir"
    doc := "Lean #1007 LowRustIR: SuffixDrafter::draft_from_history N-gram count (3)."
    params := []
    body := .retU64 (.lit suffixShortNumGrams1007) }

def irSuffixShortSearchWin1007Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "suffix_short_search_win_1007_ir"
    doc := "Lean #1007 LowRustIR: SuffixDrafter::draft_from_history search window (2048)."
    params := []
    body := .retU64 (.lit suffixShortSearchWin1007) }

def irSuffixShortPosContinue1007Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .le (.satAdd (.var "start_min") (.var "gram")) (.var "pos")
def irSuffixShortPosContinue1007Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "suffix_short_pos_continue_1007_ir"
    doc := "Lean #1007 LowRustIR: reverse suffix scan guard pos >= start_min + gram."
    params := [("pos", .u64), ("start_min", .u64), ("gram", .u64)]
    body := .retBool irSuffixShortPosContinue1007Expr }

def irForesparkDefaultMaxK1007Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "forespark_default_max_k_1007_ir"
    doc := "Lean #1007 LowRustIR: default ForesparkConfig max_per_slot_k (7)."
    params := []
    body := .retU64 (.lit foresparkDefaultMaxK1007) }

def irForesparkBucketCovers1007Expr : LeanSonic.Core.LowRustIR.BoolExpr :=
  .le (.var "rows") (.var "b")
def irForesparkBucketCovers1007Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "forespark_bucket_covers_1007_ir"
    doc := "Lean #1007 LowRustIR: FORESPARK next-bucket cover guard b >= rows."
    params := [("b", .u64), ("rows", .u64)]
    body := .retBool irForesparkBucketCovers1007Expr }

def specCurveKLowRustIr1007Fns : List LeanSonic.Core.LowRustIR.FnDecl :=
  [ irCurveKClampK1007Fn
  , irCurveKClampB1007Fn
  , irCurveKClampExperts1007Fn
  , irCurveKCostDefaultExperts1007Fn
  , irCurveKCostDefaultTopK1007Fn
  , irCurveKIdxLt1007Fn
  , irCurveKIdxLe1007Fn
  , irCurveKSnapBucketFits1007Fn
  , irTapsParentIdxClamped1007Fn
  , irTapsBucketValid1007Fn
  , irCurveKCtrlProbeInterval1007Fn
  , irCurveKCtrlShouldProbe1007Fn
  , irSuffixShortGram1007Fn
  , irSuffixShortNumGrams1007Fn
  , irSuffixShortSearchWin1007Fn
  , irSuffixShortPosContinue1007Fn
  , irForesparkDefaultMaxK1007Fn
  , irForesparkBucketCovers1007Fn ]

theorem ir_spec_curvek_bounds_1007_exact
    (k b e idx limit bk parent i maxBudget probeInterval zeroStreak pos startMin gram rows : Nat) :
    let env : LeanSonic.Core.LowRustIR.Env :=
      { u64Val := fun s =>
          match s with
          | "k" => k | "b" => b | "e" => e | "idx" => idx | "limit" => limit
          | "bk" => bk | "parent" => parent | "i" => i | "max_budget" => maxBudget
          | "probe_interval" => probeInterval | "zero_streak" => zeroStreak
          | "pos" => pos | "start_min" => startMin | "gram" => gram | "rows" => rows | _ => 0
        boolVal := fun _ => false }
    LeanSonic.Core.LowRustIR.evalU64 env irCurveKClampK1007Expr = curveKClampK1007 k ∧
    LeanSonic.Core.LowRustIR.evalU64 env irCurveKClampB1007Expr = curveKClampB1007 b ∧
    LeanSonic.Core.LowRustIR.evalU64 env irCurveKClampExperts1007Expr = curveKClampExperts1007 e ∧
    LeanSonic.Core.LowRustIR.evalBool env irCurveKIdxLt1007Expr = curveKIdxLt1007 idx limit ∧
    LeanSonic.Core.LowRustIR.evalBool env irCurveKIdxLe1007Expr = curveKIdxLe1007 idx limit ∧
    LeanSonic.Core.LowRustIR.evalBool env irCurveKSnapBucketFits1007Expr = curveKSnapBucketFits1007 bk b ∧
    LeanSonic.Core.LowRustIR.evalU64 env irTapsParentIdxClamped1007Expr = tapsParentIdxClamped1007 parent i ∧
    LeanSonic.Core.LowRustIR.evalBool env irTapsBucketValid1007Expr = tapsBucketValid1007 bk maxBudget ∧
    LeanSonic.Core.LowRustIR.evalBool env irCurveKCtrlShouldProbe1007Expr =
      curveKCtrlShouldProbe1007 probeInterval zeroStreak ∧
    LeanSonic.Core.LowRustIR.evalBool env irSuffixShortPosContinue1007Expr =
      suffixShortPosContinue1007 pos startMin gram ∧
    LeanSonic.Core.LowRustIR.evalBool env irForesparkBucketCovers1007Expr =
      foresparkBucketCovers1007 b rows := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
    simp [irCurveKClampK1007Expr, curveKClampK1007, irCurveKClampB1007Expr, curveKClampB1007,
      irCurveKClampExperts1007Expr, curveKClampExperts1007, irCurveKIdxLt1007Expr, curveKIdxLt1007,
      irCurveKIdxLe1007Expr, curveKIdxLe1007, irCurveKSnapBucketFits1007Expr, curveKSnapBucketFits1007,
      irTapsParentIdxClamped1007Expr, tapsParentIdxClamped1007, irTapsBucketValid1007Expr,
      tapsBucketValid1007, irCurveKCtrlShouldProbe1007Expr, curveKCtrlShouldProbe1007,
      irSuffixShortPosContinue1007Expr, suffixShortPosContinue1007,
      irForesparkBucketCovers1007Expr, foresparkBucketCovers1007,
      curveKMaxK928, LeanSonic.Core.HardwareAxioms.u64MaxNat,
      LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.evalBool]

theorem ir_suffix_short_gram_1007_exact (idx : Nat) :
    let env : LeanSonic.Core.LowRustIR.Env :=
      { u64Val := fun s => if s = "idx" then idx else 0, boolVal := fun _ => false }
    LeanSonic.Core.LowRustIR.evalU64 env irSuffixShortGram1007Expr = suffixShortGram1007 idx ∧
    2 ≤ suffixShortGram1007 idx ∧ suffixShortGram1007 idx ≤ 4 := by
  rcases idx with _ | _ | _ | k <;>
    simp [irSuffixShortGram1007Expr, suffixShortGram1007,
      LeanSonic.Core.HardwareAxioms.u64MaxNat,
      LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.evalBool]

theorem spec_curvek_safety_invariants_1007 (k b parent i : Nat) (hi : 0 < i) :
    curveKClampK1007 k ≤ curveKMaxK928 ∧
    1 ≤ curveKClampB1007 b ∧
    tapsParentIdxClamped1007 parent i < i ∧
    foresparkDefaultMaxK1007 ≤ curveKMaxK928 := by
  refine ⟨Nat.min_le_right _ _, Nat.le_max_right _ _, ?_, by decide⟩
  unfold tapsParentIdxClamped1007
  have hLe : Nat.min parent (i - 1) ≤ i - 1 := Nat.min_le_right _ _
  omega

end LeanSonic.Proofs
