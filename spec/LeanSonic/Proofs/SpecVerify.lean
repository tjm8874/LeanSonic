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

end LeanSonic.Proofs
