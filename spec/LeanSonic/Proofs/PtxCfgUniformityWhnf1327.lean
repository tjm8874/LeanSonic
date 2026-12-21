/-
  LeanSonic — Expanded-PTX CFG CTA Uniformity Certificates (`Split -> Assign -> Meet`)
  and Verified Lean 4 WHNF `O(N/16)` (`chunk16` / `Assoc16` / `NatSet16`) Foundation
  (Issue #1327)
  ==============================================================================
  Clean-room formal verification model inspired conceptually by `NVIDIA/cuda-rust`
  (`cuda-oxide`, Apache-2.0 License) `Split -> Assign -> Meet` CTA uniformity
  proofs and WHNF `O(N/16)` kernel-reduction guardrails; authored completely from
  scratch for LeanSonic.

  Machine-checked Lean 4 proofs (`0 sorry`, `0 native_decide`, `0 custom axiom`):
  1. Verified `chunk16` / `lookupChunk16` with full structural equivalence to
     `getNth` (`lookupChunk16 (chunk16 xs) idx = getNth xs idx`) for O(N/16 + 16)
     Lean 4 kernel WHNF indexing.
  2. Verified 16-bucket `Assoc16` & `NatSet16` with O(1) bucket dispatch via
     explicit 16-field structure (`Buckets16`), plus exact insert/lookup/ofList
     equivalence theorems.
  3. Expanded-PTX CFG (`PtxCfg`) + post-dominator reconvergence certificate
     (`SplitCert` / `UniformityCert`) and O(N/16)-depth `verifyPtxCfgUniformity`.
  4. Soundness theorems:
     - Every CTA barrier in a verified CFG resides in a CTA-uniform block.
     - No block inside a divergent `SplitCert` arm (`visT`/`visF`) may contain a
       CTA barrier or be marked uniform.
     - Divergent early `ret` inside an arm prevents claiming a post-dominator
       `meetBlock = some m` (mathematically kills divergent early-return-before-barrier).
  5. 256-block `PtxCfg` WHNF scalability proof verified directly in Lean 4 kernel
     reduction (`by decide`) with default `maxRecDepth`, plus negative mutation proofs.
-/

namespace LeanSonic.Proofs.PtxCfgUniformityWhnf1327

-- ============================================================================
-- 1. Verified Lean 4 WHNF O(N/16) Data Structures (`chunk16`, `Buckets16`)
-- ============================================================================

/-- Reference linear list lookup by `Nat` index. -/
def getNth : List α → Nat → Option α
  | [], _ => none
  | x :: _, 0 => some x
  | _ :: xs, n + 1 => getNth xs n

/-- Partition a list into contiguous chunks of size 16 for O(N/16 + 16) WHNF indexing. -/
def chunk16 : List α → List (List α)
  | [] => []
  | a0 :: a1 :: a2 :: a3 :: a4 :: a5 :: a6 :: a7 ::
    a8 :: a9 :: a10 :: a11 :: a12 :: a13 :: a14 :: a15 :: rest =>
      [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15] :: chunk16 rest
  | rem => [rem]

/-- Two-level `O(N/16 + 16)` lookup on a `chunk16`-partitioned list. -/
def lookupChunk16 (chunks : List (List α)) (idx : Nat) : Option α :=
  match getNth chunks (idx / 16) with
  | none => none
  | some ch => getNth ch (idx % 16)

private theorem getNth_short_chunk {xs : List α} (hLen : xs.length < 16) (idx : Nat) :
    lookupChunk16 [xs] idx = getNth xs idx := by
  by_cases h : idx < 16
  · have hDiv : idx / 16 = 0 := Nat.div_eq_of_lt h
    have hMod : idx % 16 = idx := Nat.mod_eq_of_lt h
    simp [lookupChunk16, getNth, hDiv, hMod]
  · have hGe : 16 ≤ idx := Nat.le_of_not_lt h
    have hDivPos : 0 < idx / 16 := Nat.div_pos hGe (by decide)
    have hDivEq : ∃ k, idx / 16 = k + 1 := Nat.exists_eq_succ_of_ne_zero (Nat.ne_of_gt hDivPos)
    rcases hDivEq with ⟨k, hk⟩
    have hNone : getNth xs idx = none := by
      have hGt : xs.length ≤ idx := Nat.le_trans (Nat.le_of_lt hLen) hGe
      clear h hGe hDivPos hk hLen
      induction xs generalizing idx with
      | nil => simp [getNth]
      | cons _ tl ih =>
          cases idx with
          | zero => simp at hGt
          | succ n =>
              simp [getNth]
              exact ih n (by simp at hGt; omega)
    simp [lookupChunk16, hk, getNth, hNone]

/-- Exact soundness theorem: `lookupChunk16 (chunk16 xs) idx = getNth xs idx` for ALL lists & indices. -/
theorem lookupChunk16_chunk16_eq_getNth (xs : List α) (idx : Nat) :
    lookupChunk16 (chunk16 xs) idx = getNth xs idx := by
  induction xs using chunk16.induct generalizing idx with
  | case1 =>
      simp [chunk16, lookupChunk16, getNth]
  | case2 a0 a1 a2 a3 a4 a5 a6 a7 a8 a9 a10 a11 a12 a13 a14 a15 rest ih =>
      by_cases h : idx < 16
      · have hDiv : idx / 16 = 0 := Nat.div_eq_of_lt h
        have hMod : idx % 16 = idx := Nat.mod_eq_of_lt h
        simp only [chunk16, lookupChunk16, hDiv, hMod, getNth]
        match idx, h with
        | 0, _ | 1, _ | 2, _ | 3, _ | 4, _ | 5, _ | 6, _ | 7, _
        | 8, _ | 9, _ | 10, _ | 11, _ | 12, _ | 13, _ | 14, _ | 15, _ => rfl
        | _ + 16, h => omega
      · have hGe : 16 ≤ idx := Nat.le_of_not_lt h
        obtain ⟨m, rfl⟩ : ∃ m, idx = m + 16 := ⟨idx - 16, by omega⟩
        have hDiv : (m + 16) / 16 = m / 16 + 1 := by omega
        have hMod : (m + 16) % 16 = m % 16 := by omega
        simp only [chunk16, lookupChunk16, hDiv, hMod, getNth]
        exact ih m
  | case3 rem h1 h2 =>
      have hLen : rem.length < 16 := by
        cases rem with
        | nil => exact absurd rfl h1
        | cons x0 r0 =>
          cases r0 with | nil => simp | cons x1 r1 =>
          cases r1 with | nil => simp | cons x2 r2 =>
          cases r2 with | nil => simp | cons x3 r3 =>
          cases r3 with | nil => simp | cons x4 r4 =>
          cases r4 with | nil => simp | cons x5 r5 =>
          cases r5 with | nil => simp | cons x6 r6 =>
          cases r6 with | nil => simp | cons x7 r7 =>
          cases r7 with | nil => simp | cons x8 r8 =>
          cases r8 with | nil => simp | cons x9 r9 =>
          cases r9 with | nil => simp | cons x10 r10 =>
          cases r10 with | nil => simp | cons x11 r11 =>
          cases r11 with | nil => simp | cons x12 r12 =>
          cases r12 with | nil => simp | cons x13 r13 =>
          cases r13 with | nil => simp | cons x14 r14 =>
          cases r14 with | nil => simp | cons x15 r15 =>
          exact absurd rfl (h2 x0 x1 x2 x3 x4 x5 x6 x7 x8 x9 x10 x11 x12 x13 x14 x15 r15)
      have hChunk : chunk16 rem = [rem] := by
        cases rem with
        | nil => exact absurd rfl h1
        | cons x0 r0 =>
          cases r0 with | nil => rfl | cons x1 r1 =>
          cases r1 with | nil => rfl | cons x2 r2 =>
          cases r2 with | nil => rfl | cons x3 r3 =>
          cases r3 with | nil => rfl | cons x4 r4 =>
          cases r4 with | nil => rfl | cons x5 r5 =>
          cases r5 with | nil => rfl | cons x6 r6 =>
          cases r6 with | nil => rfl | cons x7 r7 =>
          cases r7 with | nil => rfl | cons x8 r8 =>
          cases r8 with | nil => rfl | cons x9 r9 =>
          cases r9 with | nil => rfl | cons x10 r10 =>
          cases r10 with | nil => rfl | cons x11 r11 =>
          cases r11 with | nil => rfl | cons x12 r12 =>
          cases r12 with | nil => rfl | cons x13 r13 =>
          cases r13 with | nil => rfl | cons x14 r14 =>
          cases r14 with | nil => rfl | cons x15 r15 =>
          exact absurd rfl (h2 x0 x1 x2 x3 x4 x5 x6 x7 x8 x9 x10 x11 x12 x13 x14 x15 r15)
      rw [hChunk]
      exact getNth_short_chunk hLen idx

/-- 16-bucket container with O(1) bucket dispatch in Lean 4 kernel WHNF. -/
structure Buckets16 (α : Type u) where
  b0 : List α := []
  b1 : List α := []
  b2 : List α := []
  b3 : List α := []
  b4 : List α := []
  b5 : List α := []
  b6 : List α := []
  b7 : List α := []
  b8 : List α := []
  b9 : List α := []
  b10 : List α := []
  b11 : List α := []
  b12 : List α := []
  b13 : List α := []
  b14 : List α := []
  b15 : List α := []
  deriving Repr, DecidableEq

def Buckets16.empty : Buckets16 α := {}

def Buckets16.getBucket (b : Buckets16 α) (k : Nat) : List α :=
  match k % 16 with
  | 0 => b.b0 | 1 => b.b1 | 2 => b.b2 | 3 => b.b3
  | 4 => b.b4 | 5 => b.b5 | 6 => b.b6 | 7 => b.b7
  | 8 => b.b8 | 9 => b.b9 | 10 => b.b10 | 11 => b.b11
  | 12 => b.b12 | 13 => b.b13 | 14 => b.b14 | _ => b.b15

def Buckets16.pushBucket (b : Buckets16 α) (k : Nat) (v : α) : Buckets16 α :=
  match k % 16 with
  | 0 => { b with b0 := v :: b.b0 }
  | 1 => { b with b1 := v :: b.b1 }
  | 2 => { b with b2 := v :: b.b2 }
  | 3 => { b with b3 := v :: b.b3 }
  | 4 => { b with b4 := v :: b.b4 }
  | 5 => { b with b5 := v :: b.b5 }
  | 6 => { b with b6 := v :: b.b6 }
  | 7 => { b with b7 := v :: b.b7 }
  | 8 => { b with b8 := v :: b.b8 }
  | 9 => { b with b9 := v :: b.b9 }
  | 10 => { b with b10 := v :: b.b10 }
  | 11 => { b with b11 := v :: b.b11 }
  | 12 => { b with b12 := v :: b.b12 }
  | 13 => { b with b13 := v :: b.b13 }
  | 14 => { b with b14 := v :: b.b14 }
  | _ => { b with b15 := v :: b.b15 }

def Buckets16.allBuckets (b : Buckets16 α) (p : α → Bool) : Bool :=
  b.b0.all p && b.b1.all p && b.b2.all p && b.b3.all p &&
  b.b4.all p && b.b5.all p && b.b6.all p && b.b7.all p &&
  b.b8.all p && b.b9.all p && b.b10.all p && b.b11.all p &&
  b.b12.all p && b.b13.all p && b.b14.all p && b.b15.all p

theorem buckets16_get_push_same_mod (b : Buckets16 α) (k1 k2 : Nat) (v : α)
    (hMod : k1 % 16 = k2 % 16) :
    (b.pushBucket k1 v).getBucket k2 = v :: b.getBucket k2 := by
  have hlt : k1 % 16 < 16 := Nat.mod_lt k1 (by decide)
  unfold Buckets16.pushBucket Buckets16.getBucket
  rw [← hMod]
  match h : k1 % 16, hlt with
  | 0, _ | 1, _ | 2, _ | 3, _ | 4, _ | 5, _ | 6, _ | 7, _
  | 8, _ | 9, _ | 10, _ | 11, _ | 12, _ | 13, _ | 14, _ | 15, _ => rfl
  | _ + 16, hlt => omega

theorem buckets16_get_push_same (b : Buckets16 α) (k : Nat) (v : α) :
    (b.pushBucket k v).getBucket k = v :: b.getBucket k :=
  buckets16_get_push_same_mod b k k v rfl

theorem buckets16_get_push_ne_mod (b : Buckets16 α) (k1 k2 : Nat) (v : α)
    (hNe : k1 % 16 ≠ k2 % 16) :
    (b.pushBucket k1 v).getBucket k2 = b.getBucket k2 := by
  have hlt1 : k1 % 16 < 16 := Nat.mod_lt k1 (by decide)
  have hlt2 : k2 % 16 < 16 := Nat.mod_lt k2 (by decide)
  unfold Buckets16.pushBucket Buckets16.getBucket
  generalize k1 % 16 = r1 at hlt1 hNe
  generalize k2 % 16 = r2 at hlt2 hNe
  match r1, hlt1 with
  | 0, _ | 1, _ | 2, _ | 3, _ | 4, _ | 5, _ | 6, _ | 7, _
  | 8, _ | 9, _ | 10, _ | 11, _ | 12, _ | 13, _ | 14, _ | 15, _ =>
      match r2, hlt2 with
      | 0, _ | 1, _ | 2, _ | 3, _ | 4, _ | 5, _ | 6, _ | 7, _
      | 8, _ | 9, _ | 10, _ | 11, _ | 12, _ | 13, _ | 14, _ | 15, _ =>
          first | rfl | exact absurd rfl hNe
      | _ + 16, h => omega
  | _ + 16, h => omega

theorem buckets16_get_empty (k : Nat) :
    (Buckets16.empty (α := α)).getBucket k = [] := by
  have hlt : k % 16 < 16 := Nat.mod_lt k (by decide)
  unfold Buckets16.empty Buckets16.getBucket
  match h : k % 16, hlt with
  | 0, _ | 1, _ | 2, _ | 3, _ | 4, _ | 5, _ | 6, _ | 7, _
  | 8, _ | 9, _ | 10, _ | 11, _ | 12, _ | 13, _ | 14, _ | 15, _ => rfl
  | _ + 16, h => omega

/-- 16-bucket `Nat -> α` associative map (`O(N/16)` lookup in WHNF). -/
abbrev Assoc16 (α : Type u) := Buckets16 (Nat × α)

def assocListLookup (k : Nat) : List (Nat × α) → Option α
  | [] => none
  | (k', v) :: rest => if k == k' then some v else assocListLookup k rest

def Assoc16.insert (m : Assoc16 α) (k : Nat) (v : α) : Assoc16 α :=
  m.pushBucket k (k, v)

def Assoc16.lookup (m : Assoc16 α) (k : Nat) : Option α :=
  assocListLookup k (m.getBucket k)

def Assoc16.ofList : List (Nat × α) → Assoc16 α
  | [] => Buckets16.empty
  | (k, v) :: rest => (Assoc16.ofList rest).insert k v

theorem assoc16_lookup_insert_same (m : Assoc16 α) (k : Nat) (v : α) :
    (m.insert k v).lookup k = some v := by
  simp [Assoc16.insert, Assoc16.lookup, buckets16_get_push_same, assocListLookup]

theorem assoc16_lookup_insert_ne (m : Assoc16 α) (k1 k2 : Nat) (v : α) (hNe : k1 ≠ k2) :
    (m.insert k1 v).lookup k2 = m.lookup k2 := by
  by_cases hMod : k1 % 16 = k2 % 16
  · have hBeq : (k2 == k1) = false := beq_false_of_ne (Ne.symm hNe)
    simp [Assoc16.insert, Assoc16.lookup, buckets16_get_push_same_mod m k1 k2 (k1, v) hMod,
      assocListLookup, hBeq]
  · simp [Assoc16.insert, Assoc16.lookup, buckets16_get_push_ne_mod m k1 k2 (k1, v) hMod]

/-- Exact equivalence between `Assoc16.ofList` lookup and standard linear `assocListLookup`. -/
theorem assoc16_lookup_ofList_eq_assocListLookup (xs : List (Nat × α)) (k : Nat) :
    (Assoc16.ofList xs).lookup k = assocListLookup k xs := by
  induction xs with
  | nil =>
      simp [Assoc16.ofList, Assoc16.lookup, buckets16_get_empty, assocListLookup]
  | cons kv rest ih =>
      rcases kv with ⟨k', v⟩
      by_cases hEq : k = k'
      · subst hEq
        simp [Assoc16.ofList, assoc16_lookup_insert_same, assocListLookup]
      · have hBeq : (k == k') = false := beq_false_of_ne hEq
        simp [Assoc16.ofList, assoc16_lookup_insert_ne _ k' k v (Ne.symm hEq),
          assocListLookup, hBeq, ih]

/-- 16-bucket `Nat` membership set (`O(N/16)` containment check in WHNF). -/
abbrev NatSet16 := Buckets16 Nat

def NatSet16.insert (s : NatSet16) (k : Nat) : NatSet16 :=
  s.pushBucket k k

def NatSet16.contains (s : NatSet16) (k : Nat) : Bool :=
  (s.getBucket k).contains k

def NatSet16.ofList : List Nat → NatSet16
  | [] => Buckets16.empty
  | k :: rest => (NatSet16.ofList rest).insert k

theorem natSet16_contains_insert_same (s : NatSet16) (k : Nat) :
    (s.insert k).contains k = true := by
  simp [NatSet16.insert, NatSet16.contains, buckets16_get_push_same]

theorem natSet16_contains_ofList_eq_listContains (xs : List Nat) (k : Nat) :
    (NatSet16.ofList xs).contains k = xs.contains k := by
  induction xs with
  | nil =>
      simp [NatSet16.ofList, NatSet16.contains, buckets16_get_empty]
  | cons x rest ih =>
      by_cases hEq : x = k
      · subst hEq
        simp [NatSet16.ofList, natSet16_contains_insert_same]
      · have hNeSym : k ≠ x := Ne.symm hEq
        by_cases hMod : x % 16 = k % 16
        · rw [NatSet16.ofList, NatSet16.insert, NatSet16.contains,
            buckets16_get_push_same_mod _ x k x hMod]
          have hBeq : (k == x) = false := beq_false_of_ne hNeSym
          simp only [List.contains_cons, hBeq, Bool.false_or]
          exact ih
        · rw [NatSet16.ofList, NatSet16.insert, NatSet16.contains,
            buckets16_get_push_ne_mod _ x k x hMod]
          have hBeq : (k == x) = false := beq_false_of_ne hNeSym
          simp only [List.contains_cons, hBeq, Bool.false_or]
          exact ih

theorem natSet16_all_true_implies_mem (s : NatSet16) (p : Nat → Bool) (k : Nat)
    (hAll : s.allBuckets p = true) (hIn : s.contains k = true) :
    p k = true := by
  have hlt : k % 16 < 16 := Nat.mod_lt k (by decide)
  unfold Buckets16.allBuckets at hAll
  simp only [Bool.and_eq_true] at hAll
  unfold NatSet16.contains Buckets16.getBucket at hIn
  have hBucketAll : ∀ (l : List Nat), l.all p = true → l.contains k = true → p k = true := by
    intro l hla hlc
    induction l with
    | nil => simp at hlc
    | cons a tl ihl =>
        simp only [List.all_cons, Bool.and_eq_true] at hla
        by_cases hka : k = a
        · subst hka; exact hla.1
        · have hlc' : tl.contains k = true := by
            simpa [hka] using hlc
          exact ihl hla.2 hlc'
  match h : k % 16, hlt with
  | 0, _ => exact hBucketAll s.b0 hAll.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1 (by simpa [h] using hIn)
  | 1, _ => exact hBucketAll s.b1 hAll.1.1.1.1.1.1.1.1.1.1.1.1.1.1.2 (by simpa [h] using hIn)
  | 2, _ => exact hBucketAll s.b2 hAll.1.1.1.1.1.1.1.1.1.1.1.1.1.2 (by simpa [h] using hIn)
  | 3, _ => exact hBucketAll s.b3 hAll.1.1.1.1.1.1.1.1.1.1.1.1.2 (by simpa [h] using hIn)
  | 4, _ => exact hBucketAll s.b4 hAll.1.1.1.1.1.1.1.1.1.1.1.2 (by simpa [h] using hIn)
  | 5, _ => exact hBucketAll s.b5 hAll.1.1.1.1.1.1.1.1.1.1.2 (by simpa [h] using hIn)
  | 6, _ => exact hBucketAll s.b6 hAll.1.1.1.1.1.1.1.1.1.2 (by simpa [h] using hIn)
  | 7, _ => exact hBucketAll s.b7 hAll.1.1.1.1.1.1.1.1.2 (by simpa [h] using hIn)
  | 8, _ => exact hBucketAll s.b8 hAll.1.1.1.1.1.1.1.2 (by simpa [h] using hIn)
  | 9, _ => exact hBucketAll s.b9 hAll.1.1.1.1.1.1.2 (by simpa [h] using hIn)
  | 10, _ => exact hBucketAll s.b10 hAll.1.1.1.1.1.2 (by simpa [h] using hIn)
  | 11, _ => exact hBucketAll s.b11 hAll.1.1.1.1.2 (by simpa [h] using hIn)
  | 12, _ => exact hBucketAll s.b12 hAll.1.1.1.2 (by simpa [h] using hIn)
  | 13, _ => exact hBucketAll s.b13 hAll.1.1.2 (by simpa [h] using hIn)
  | 14, _ => exact hBucketAll s.b14 hAll.1.2 (by simpa [h] using hIn)
  | 15, _ => exact hBucketAll s.b15 hAll.2 (by simpa [h] using hIn)
  | _ + 16, hlt => omega

-- ============================================================================
-- 2. Expanded-PTX CFG & `Split -> Assign -> Meet` CTA Uniformity Certificate
-- ============================================================================

/-- Terminator of an expanded-PTX basic block. -/
inductive PtxTerm where
  | ret
  | jump (target : Nat)
  | branchUniform (tTarget fTarget : Nat)   -- CTA-uniform predicate branch
  | branchDivergent (tTarget fTarget : Nat) -- Thread-dependent predicate branch (`%tid`/`%laneid`)
  deriving Repr, DecidableEq

/-- A single expanded-PTX basic block. -/
structure PtxBasicBlock where
  id : Nat
  hasCtaBarrier : Bool
  term : PtxTerm
  deriving Repr, DecidableEq

/-- Expanded-PTX CFG backed by `chunk16` for fast O(N/16 + 16) WHNF block lookup & traversal. -/
structure PtxCfg where
  numBlocks : Nat
  entry : Nat
  blocksChunked : List (List PtxBasicBlock)
  deriving Repr, DecidableEq

def PtxCfg.ofBlocks (entry : Nat) (blocks : List PtxBasicBlock) : PtxCfg :=
  { numBlocks := blocks.length, entry := entry, blocksChunked := chunk16 blocks }

def PtxCfg.getBlock (cfg : PtxCfg) (id : Nat) : Option PtxBasicBlock :=
  lookupChunk16 cfg.blocksChunked id

/-- `Split -> Assign -> Meet` reconvergence certificate for one divergent branch block:
    - `meetBlock`: post-dominator reconvergence block (`none` if the divergent arms do not reconverge).
    - `visT` / `visF`: blocks strictly inside the true / false divergent arms (before `meetBlock`). -/
structure SplitCert where
  meetBlock : Option Nat
  visT : NatSet16
  visF : NatSet16
  deriving Repr, DecidableEq

/-- Whole-kernel CTA uniformity certificate. -/
structure UniformityCert where
  uniformBlocks : NatSet16
  splits : Assoc16 SplitCert
  deriving Repr, DecidableEq

/-- Check that a target block belongs either to the given divergent arm or to `meetBlock`. -/
def targetInArmOrMeet (arm : NatSet16) (meetBlock : Option Nat) (t : Nat) : Bool :=
  arm.contains t || (meetBlock == some t)

/-- Check one block `x` inside a divergent arm (`visT` or `visF`):
    1. `x` exists in `cfg` with `blk.id == x`.
    2. `blk.hasCtaBarrier == false` (NO CTA barrier inside a divergent arm!).
    3. `!uniformBlocks.contains x` (strictly non-uniform until reconvergence!).
    4. If `blk.term == .ret`, then `meetBlock == none` (no divergent early return when
       claiming post-dominator reconvergence at `meetBlock = some m`!).
    5. All outgoing edges stay inside `arm` or land on `meetBlock`. -/
def checkDivergentArmBlock
    (cfg : PtxCfg) (uniformBlocks : NatSet16) (arm : NatSet16) (meetBlock : Option Nat)
    (x : Nat) : Bool :=
  match cfg.getBlock x with
  | none => false
  | some blk =>
      (blk.id == x) &&
      (!blk.hasCtaBarrier) &&
      (!uniformBlocks.contains x) &&
      match blk.term with
      | .ret => meetBlock == none
      | .jump t => targetInArmOrMeet arm meetBlock t
      | .branchUniform t f => targetInArmOrMeet arm meetBlock t && targetInArmOrMeet arm meetBlock f
      | .branchDivergent t f => targetInArmOrMeet arm meetBlock t && targetInArmOrMeet arm meetBlock f

/-- Verify a `SplitCert` attached to a divergent branch `branchDivergent t f`. -/
def verifySplitCert
    (cfg : PtxCfg) (uniformBlocks : NatSet16) (t f : Nat) (sc : SplitCert) : Bool :=
  let meetOk := match sc.meetBlock with
    | none => true
    | some m => decide (m < cfg.numBlocks) && uniformBlocks.contains m
  meetOk &&
  targetInArmOrMeet sc.visT sc.meetBlock t &&
  targetInArmOrMeet sc.visF sc.meetBlock f &&
  sc.visT.allBuckets (checkDivergentArmBlock cfg uniformBlocks sc.visT sc.meetBlock) &&
  sc.visF.allBuckets (checkDivergentArmBlock cfg uniformBlocks sc.visF sc.meetBlock)

/-- Verify a single CFG block `blk` against `cert` at expected index `expectedId`:
    1. `blk.id == expectedId`.
    2. If `blk.hasCtaBarrier`, `expectedId` MUST be in `cert.uniformBlocks`.
    3. If `expectedId` is in `cert.uniformBlocks`, all uniform successors must be in
       `cert.uniformBlocks`, and any `branchDivergent` must carry a valid `SplitCert`. -/
def verifyBlockUniformity
    (cfg : PtxCfg) (cert : UniformityCert) (expectedId : Nat) (blk : PtxBasicBlock) : Bool :=
  (blk.id == expectedId) &&
  (!blk.hasCtaBarrier || cert.uniformBlocks.contains expectedId) &&
  if cert.uniformBlocks.contains expectedId then
    match blk.term with
    | .ret => true
    | .jump t => decide (t < cfg.numBlocks) && cert.uniformBlocks.contains t
    | .branchUniform t f =>
        decide (t < cfg.numBlocks) && cert.uniformBlocks.contains t &&
        decide (f < cfg.numBlocks) && cert.uniformBlocks.contains f
    | .branchDivergent t f =>
        match cert.splits.lookup expectedId with
        | none => false
        | some sc => verifySplitCert cfg cert.uniformBlocks t f sc
  else
    true

/-- Verify one chunk of up to 16 blocks starting at `baseId` (max recursion depth = 16). -/
def verifyChunk (cfg : PtxCfg) (cert : UniformityCert) (baseId : Nat) : List PtxBasicBlock → Bool
  | [] => true
  | blk :: rest => verifyBlockUniformity cfg cert baseId blk && verifyChunk cfg cert (baseId + 1) rest

/-- Verify all chunks in `blocksChunked` (max recursion depth = `ceil(N / 16) + 16`). -/
def verifyChunks (cfg : PtxCfg) (cert : UniformityCert) (chunkIdx : Nat) :
    List (List PtxBasicBlock) → Bool
  | [] => true
  | ch :: rest => verifyChunk cfg cert (chunkIdx * 16) ch && verifyChunks cfg cert (chunkIdx + 1) rest

/-- Whole-CFG CTA uniformity verifier (`#1327`) with `O(N/16 + 16)` WHNF recursion depth. -/
def verifyPtxCfgUniformity (cfg : PtxCfg) (cert : UniformityCert) : Bool :=
  decide (cfg.entry < cfg.numBlocks) &&
  cert.uniformBlocks.contains cfg.entry &&
  verifyChunks cfg cert 0 cfg.blocksChunked

-- ============================================================================
-- 3. Soundness Theorems
-- ============================================================================

private theorem verifyChunk_getNth
    (cfg : PtxCfg) (cert : UniformityCert) (baseId off : Nat)
    (ch : List PtxBasicBlock) (blk : PtxBasicBlock)
    (hCh : verifyChunk cfg cert baseId ch = true)
    (hGet : getNth ch off = some blk) :
    verifyBlockUniformity cfg cert (baseId + off) blk = true := by
  induction ch generalizing baseId off with
  | nil => simp [getNth] at hGet
  | cons hd tl ih =>
      simp only [verifyChunk, Bool.and_eq_true] at hCh
      cases off with
      | zero =>
          simp [getNth] at hGet
          subst hGet
          simpa using hCh.1
      | succ k =>
          simp [getNth] at hGet
          have hStep := ih (baseId + 1) k hCh.2 hGet
          have hArith : baseId + 1 + k = baseId + (k + 1) := by omega
          simpa [hArith] using hStep

private theorem verifyChunks_lookupChunk16
    (cfg : PtxCfg) (cert : UniformityCert) (chunkIdx idx : Nat)
    (chunks : List (List PtxBasicBlock)) (blk : PtxBasicBlock)
    (hAll : verifyChunks cfg cert chunkIdx chunks = true)
    (hGet : lookupChunk16 chunks idx = some blk) :
    verifyBlockUniformity cfg cert (chunkIdx * 16 + idx) blk = true := by
  unfold lookupChunk16 at hGet
  cases hOuter : getNth chunks (idx / 16) with
  | none => simp [hOuter] at hGet
  | some ch =>
      simp [hOuter] at hGet
      have hChunkOk : verifyChunk cfg cert ((chunkIdx + idx / 16) * 16) ch = true := by
        generalize hq : idx / 16 = q at hOuter
        clear hGet hq
        induction chunks generalizing chunkIdx q with
        | nil => simp [getNth] at hOuter
        | cons hd tl ih =>
            simp only [verifyChunks, Bool.and_eq_true] at hAll
            cases q with
            | zero =>
                simp [getNth] at hOuter
                subst hOuter
                simpa using hAll.1
            | succ q' =>
                simp [getNth] at hOuter
                have hStep := ih (chunkIdx + 1) hAll.2 q' hOuter
                have hArith : chunkIdx + 1 + q' = chunkIdx + (q' + 1) := by omega
                simpa [hArith] using hStep
      have hBlkOk := verifyChunk_getNth cfg cert ((chunkIdx + idx / 16) * 16) (idx % 16) ch blk hChunkOk hGet
      have hArith : (chunkIdx + idx / 16) * 16 + idx % 16 = chunkIdx * 16 + idx := by omega
      simpa [hArith] using hBlkOk

/-- Soundness Theorem 1: In any certified CFG, every block containing a CTA barrier
    is proven to belong to `cert.uniformBlocks`. -/
theorem cfg_uniformity_barrier_requires_uniform_block_1327
    (cfg : PtxCfg) (cert : UniformityCert) (id : Nat) (blk : PtxBasicBlock)
    (hVer : verifyPtxCfgUniformity cfg cert = true)
    (hBlk : cfg.getBlock id = some blk)
    (hBar : blk.hasCtaBarrier = true) :
    cert.uniformBlocks.contains id = true := by
  simp only [verifyPtxCfgUniformity, Bool.and_eq_true] at hVer
  have hB := verifyChunks_lookupChunk16 cfg cert 0 id cfg.blocksChunked blk hVer.2 hBlk
  simp only [Nat.zero_mul, Nat.zero_add, verifyBlockUniformity, hBar, Bool.not_true,
    Bool.false_or, Bool.and_eq_true] at hB
  exact hB.1.2

/-- Soundness Theorem 2: Every block inside a verified `SplitCert` true arm (`visT`)
    has `hasCtaBarrier = false` and is strictly non-uniform. -/
theorem cfg_uniformity_divergent_arm_barrier_free_1327
    (cfg : PtxCfg) (uniformBlocks : NatSet16) (t f x : Nat)
    (sc : SplitCert) (blk : PtxBasicBlock)
    (hSplit : verifySplitCert cfg uniformBlocks t f sc = true)
    (hIn : sc.visT.contains x = true)
    (hBlk : cfg.getBlock x = some blk) :
    blk.hasCtaBarrier = false ∧ uniformBlocks.contains x = false := by
  simp only [verifySplitCert, Bool.and_eq_true] at hSplit
  have hCheck := natSet16_all_true_implies_mem sc.visT
    (checkDivergentArmBlock cfg uniformBlocks sc.visT sc.meetBlock) x hSplit.1.2 hIn
  simp only [checkDivergentArmBlock, hBlk, Bool.and_eq_true, Bool.not_eq_true'] at hCheck
  exact ⟨hCheck.1.1.2, hCheck.1.2⟩

/-- Soundness Theorem 3: A divergent arm containing an early `ret` CANNOT certify a
    post-dominator reconvergence `meetBlock = some m` (kills divergent early return
    before a subsequent CTA barrier). -/
theorem cfg_uniformity_divergent_early_return_prevents_meet_1327
    (cfg : PtxCfg) (uniformBlocks : NatSet16) (t f x m : Nat)
    (sc : SplitCert) (blk : PtxBasicBlock)
    (hMeet : sc.meetBlock = some m)
    (hIn : sc.visT.contains x = true)
    (hBlk : cfg.getBlock x = some blk)
    (hRet : blk.term = .ret) :
    verifySplitCert cfg uniformBlocks t f sc = false := by
  cases hVer : verifySplitCert cfg uniformBlocks t f sc with
  | false => rfl
  | true =>
      simp only [verifySplitCert, Bool.and_eq_true] at hVer
      have hCheck := natSet16_all_true_implies_mem sc.visT
        (checkDivergentArmBlock cfg uniformBlocks sc.visT sc.meetBlock) x hVer.1.2 hIn
      simp [checkDivergentArmBlock, hBlk, hRet, hMeet] at hCheck

-- ============================================================================
-- 4. Mutation-Killing Counterexamples & 256-Block WHNF Scalability Proof
-- ============================================================================

/-- Clean diamond CFG: uniform entry (0) -> divergent branch to (1, 2) without barriers ->
    post-dominator reconvergence at (3) with `bar.sync` -> ret. -/
def cleanDiamondCfg1327 : PtxCfg :=
  PtxCfg.ofBlocks 0
    [ ⟨0, false, .branchDivergent 1 2⟩,
      ⟨1, false, .jump 3⟩,
      ⟨2, false, .jump 3⟩,
      ⟨3, true, .ret⟩ ]

def cleanDiamondCert1327 : UniformityCert :=
  { uniformBlocks := NatSet16.ofList [0, 3]
    splits := Assoc16.ofList
      [ (0, { meetBlock := some 3
              visT := NatSet16.ofList [1]
              visF := NatSet16.ofList [2] }) ] }

theorem clean_diamond_cfg_certified_1327 :
    verifyPtxCfgUniformity cleanDiamondCfg1327 cleanDiamondCert1327 = true := by
  decide

/-- Mutant 1: `bar.sync` placed inside divergent true-arm block 1 is rejected regardless
    of whether block 1 is placed in `uniformBlocks` or `visT`. -/
def mutantDivergentBarrierCfg1327 : PtxCfg :=
  PtxCfg.ofBlocks 0
    [ ⟨0, false, .branchDivergent 1 2⟩,
      ⟨1, true, .jump 3⟩,
      ⟨2, false, .jump 3⟩,
      ⟨3, false, .ret⟩ ]

theorem mutation_divergent_branch_barrier_rejected_1327 :
    verifyPtxCfgUniformity mutantDivergentBarrierCfg1327 cleanDiamondCert1327 = false ∧
    verifyPtxCfgUniformity mutantDivergentBarrierCfg1327
      { cleanDiamondCert1327 with uniformBlocks := NatSet16.ofList [0, 1, 3] } = false := by
  decide

/-- Mutant 2: divergent early `ret` in block 1 followed by `bar.sync` in block 3 is
    rejected under both `meetBlock = some 3` and `meetBlock = none`. -/
def mutantEarlyReturnBarrierCfg1327 : PtxCfg :=
  PtxCfg.ofBlocks 0
    [ ⟨0, false, .branchDivergent 1 2⟩,
      ⟨1, false, .ret⟩,
      ⟨2, false, .jump 3⟩,
      ⟨3, true, .ret⟩ ]

theorem mutation_divergent_early_return_before_barrier_rejected_1327 :
    verifyPtxCfgUniformity mutantEarlyReturnBarrierCfg1327 cleanDiamondCert1327 = false ∧
    verifyPtxCfgUniformity mutantEarlyReturnBarrierCfg1327
      { uniformBlocks := NatSet16.ofList [0, 3]
        splits := Assoc16.ofList
          [ (0, { meetBlock := none
                  visT := NatSet16.ofList [1]
                  visF := NatSet16.ofList [2, 3] }) ] } = false := by
  decide

/-- Helper building one 16-block uniform chain chunk `[base .. base+15]` (depth 16). -/
def mkUniformChunk16 (base : Nat) : List PtxBasicBlock :=
  [ ⟨base + 0, true, .jump (base + 1)⟩,
    ⟨base + 1, false, .jump (base + 2)⟩,
    ⟨base + 2, false, .jump (base + 3)⟩,
    ⟨base + 3, false, .jump (base + 4)⟩,
    ⟨base + 4, false, .jump (base + 5)⟩,
    ⟨base + 5, false, .jump (base + 6)⟩,
    ⟨base + 6, false, .jump (base + 7)⟩,
    ⟨base + 7, false, .jump (base + 8)⟩,
    ⟨base + 8, false, .jump (base + 9)⟩,
    ⟨base + 9, false, .jump (base + 10)⟩,
    ⟨base + 10, false, .jump (base + 11)⟩,
    ⟨base + 11, false, .jump (base + 12)⟩,
    ⟨base + 12, false, .jump (base + 13)⟩,
    ⟨base + 13, false, .jump (base + 14)⟩,
    ⟨base + 14, false, .jump (base + 15)⟩,
    ⟨base + 15, false, .jump (base + 16)⟩ ]

/-- Final 16-block chunk `[240..255]` ending in divergent diamond `252 -> (253, 254) -> 255 [bar.sync]`. -/
def mkFinalChunk240 : List PtxBasicBlock :=
  [ ⟨240, true, .jump 241⟩, ⟨241, false, .jump 242⟩, ⟨242, false, .jump 243⟩, ⟨243, false, .jump 244⟩,
    ⟨244, false, .jump 245⟩, ⟨245, false, .jump 246⟩, ⟨246, false, .jump 247⟩, ⟨247, false, .jump 248⟩,
    ⟨248, false, .jump 249⟩, ⟨249, false, .jump 250⟩, ⟨250, false, .jump 251⟩, ⟨251, false, .jump 252⟩,
    ⟨252, false, .branchDivergent 253 254⟩,
    ⟨253, false, .jump 255⟩,
    ⟨254, false, .jump 255⟩,
    ⟨255, true, .ret⟩ ]

/-- 256-block `PtxCfg` pre-chunked into 16 chunks of 16 blocks (O(N/16 + 16) WHNF). -/
def mkSyntheticCfg256 : PtxCfg :=
  { numBlocks := 256
    entry := 0
    blocksChunked :=
      [ mkUniformChunk16 0, mkUniformChunk16 16, mkUniformChunk16 32, mkUniformChunk16 48,
        mkUniformChunk16 64, mkUniformChunk16 80, mkUniformChunk16 96, mkUniformChunk16 112,
        mkUniformChunk16 128, mkUniformChunk16 144, mkUniformChunk16 160, mkUniformChunk16 176,
        mkUniformChunk16 192, mkUniformChunk16 208, mkUniformChunk16 224, mkFinalChunk240 ] }

/-- 16-bucket membership helper for residue `r` across `0..255` (excluding `253, 254`). -/
def mkBucketIds256 (r : Nat) (includeLast : Bool) : List Nat :=
  let base :=
    [ r, 16 + r, 32 + r, 48 + r, 64 + r, 80 + r, 96 + r, 112 + r,
      128 + r, 144 + r, 160 + r, 176 + r, 192 + r, 208 + r, 224 + r ]
  if includeLast then base ++ [240 + r] else base

def mkSyntheticCert256 : UniformityCert :=
  { uniformBlocks :=
      { b0 := mkBucketIds256 0 true
        b1 := mkBucketIds256 1 true
        b2 := mkBucketIds256 2 true
        b3 := mkBucketIds256 3 true
        b4 := mkBucketIds256 4 true
        b5 := mkBucketIds256 5 true
        b6 := mkBucketIds256 6 true
        b7 := mkBucketIds256 7 true
        b8 := mkBucketIds256 8 true
        b9 := mkBucketIds256 9 true
        b10 := mkBucketIds256 10 true
        b11 := mkBucketIds256 11 true
        b12 := mkBucketIds256 12 true
        b13 := mkBucketIds256 13 false  -- excludes divergent block 253
        b14 := mkBucketIds256 14 false  -- excludes divergent block 254
        b15 := mkBucketIds256 15 true }
    splits := Assoc16.ofList
      [ (252, { meetBlock := some 255
                visT := NatSet16.ofList [253]
                visF := NatSet16.ofList [254] }) ] }

/-- Kernel-reduced WHNF verification of a 256-block PTX CFG (`O(N/16)` via `chunk16`/`Buckets16`)
    using default `maxRecDepth` (zero `native_decide`, zero `sorry`). -/
theorem cfg_whnf_256_blocks_rfl_1327 :
    verifyPtxCfgUniformity mkSyntheticCfg256 mkSyntheticCert256 = true := by
  decide

end LeanSonic.Proofs.PtxCfgUniformityWhnf1327
