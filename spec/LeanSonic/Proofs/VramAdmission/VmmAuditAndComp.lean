import LeanSonic.Proofs.VramAdmission.ResidencyAndArena

namespace LeanSonic.Proofs.VramAdmission

open LeanSonic

/-! ## Issue #808: Copy-on-Write CUDA VMM Physical KV Prefix Sharing -/

/-- Number of completely immutable leading VMM granules (`N_ro = floor(prefixBytes / granule)`)
    that may be multi-mapped read-only (`CU_MEM_ACCESS_FLAGS_PROT_READ`) across slots (`#808`). -/
def vmmShareRoGranules808 (prefixBytes granule : Nat) : Nat :=
  prefixBytes / granule

/-- Trailing partial-granule bytes (`prefixBytes % granule`) copied into a private RW boundary
    granule when `prefixBytes` is not an exact multiple of `granule` (`#808`). -/
def vmmShareBoundaryBytes808 (prefixBytes granule : Nat) : Nat :=
  prefixBytes % granule

/-- Extra physical granules allocated during `privatize_from(offset)` on one read-only granule:
    `0` when `strongCount = 1` (zero-copy `PROT_READ → PROT_READWRITE` promotion), `1` otherwise. -/
def vmmPrivatizeExtraGranules808 (strongCount : Nat) : Nat :=
  if strongCount ≤ 1 then 0 else 1

/-- Bytes copied to preserve `[0, offset % granule)` during `privatize_from(offset)` on the
    boundary granule: `0` when `strongCount = 1`, `offset % granule` when shared (`strongCount > 1`). -/
def vmmPrivatizeCopyBytes808 (strongCount offset granule : Nat) : Nat :=
  if strongCount ≤ 1 then 0 else offset % granule

/-- **Theorem 24 (`vmm_cow_share_prefix_granule_bound_808`, Issue #808)**:
    For any `granule > 0` and immutable prefix byte length `prefixBytes`:
    1. `N_ro * granule + rem = prefixBytes` (exact byte decomposition, zero gap/overlap).
    2. `N_ro * granule ≤ prefixBytes` (every shared RO byte lies strictly inside immutable `[0, prefixBytes)`).
    3. `rem < granule`, and when `rem > 0`, `prefixBytes < (N_ro + 1) * granule` (boundary granule
       contains the mutable suffix tail and MUST stay private RW). -/
theorem vmm_cow_share_prefix_granule_bound_808 (prefixBytes granule : Nat) (hG : 0 < granule) :
    vmmShareRoGranules808 prefixBytes granule * granule +
      vmmShareBoundaryBytes808 prefixBytes granule = prefixBytes ∧
    vmmShareRoGranules808 prefixBytes granule * granule ≤ prefixBytes ∧
    vmmShareBoundaryBytes808 prefixBytes granule < granule ∧
    (0 < vmmShareBoundaryBytes808 prefixBytes granule →
      prefixBytes < (vmmShareRoGranules808 prefixBytes granule + 1) * granule) := by
  unfold vmmShareRoGranules808 vmmShareBoundaryBytes808
  have hDivMod : granule * (prefixBytes / granule) + prefixBytes % granule = prefixBytes :=
    Nat.div_add_mod prefixBytes granule
  have hModLt : prefixBytes % granule < granule := Nat.mod_lt prefixBytes hG
  have hMulComm : (prefixBytes / granule) * granule = granule * (prefixBytes / granule) :=
    Nat.mul_comm _ _
  have hSucc : (prefixBytes / granule + 1) * granule =
      (prefixBytes / granule) * granule + granule := Nat.succ_mul _ _
  omega

/-- **Theorem 25 (`vmm_cow_privatize_preserves_prefix_and_strong1_zero_copy_808`, Issue #808)**:
    1. When `strongCount = 1` (sole remaining owner), `privatize_from(offset)` allocates `0` new
       physical granules and copies `0` bytes (zero-copy `PROT_READ → PROT_READWRITE` promotion).
    2. When `strongCount > 1` (shared with peer slots), `privatize_from(offset)` allocates `1`
       private physical granule and copies `offset % granule < granule` bytes so `[0, offset)` is
       preserved bit-identically without mutating any peer slot's shared granule. -/
theorem vmm_cow_privatize_preserves_prefix_and_strong1_zero_copy_808
    (strongCount offset granule : Nat) (hG : 0 < granule) :
    vmmPrivatizeExtraGranules808 1 = 0 ∧
    vmmPrivatizeCopyBytes808 1 offset granule = 0 ∧
    (1 < strongCount →
      vmmPrivatizeExtraGranules808 strongCount = 1 ∧
      vmmPrivatizeCopyBytes808 strongCount offset granule = offset % granule ∧
      vmmPrivatizeCopyBytes808 strongCount offset granule < granule) := by
  have hModLt : offset % granule < granule := Nat.mod_lt offset hG
  refine ⟨by decide, by simp [vmmPrivatizeCopyBytes808], ?_⟩
  intro hGt
  have hNotLe : ¬ (strongCount ≤ 1) := by omega
  simp [vmmPrivatizeExtraGranules808, vmmPrivatizeCopyBytes808, hNotLe, hModLt]

/-- **Theorem 26 (`vmm_cow_dedup_physical_vram_conservation_808`, Issue #808)**:
    Across `c ≥ 1` slots sharing `nRo` physical granules of size `G` plus total private tail
    bytes `tailBytes`, deduplicated physical VRAM (`nRo * G + tailBytes`) never exceeds naive
    duplicated VRAM (`c * (nRo * G) + tailBytes`), saves exactly `(c - 1) * (nRo * G)` bytes,
    and respects `budgetBytes` whenever `nRo * G + tailBytes ≤ budgetBytes`.
    Concrete Blackwell Qwen4 savings (`G = 2 MiB`):
    - `16K INT8` (`nRo = 80` K/V granules = `160 MiB`), `C = 4`: saves `480 MiB` (`-75%` prefix K/V).
    - `32K NVFP4` (`nRo = 90` K/V+idx granules = `180 MiB`), `C = 8`: saves `1,260 MiB`; `C = 16`: saves `2,700 MiB`. -/
theorem vmm_cow_dedup_physical_vram_conservation_808
    (c nRo granule tailBytes budgetBytes : Nat)
    (hc : 1 ≤ c)
    (hFit : nRo * granule + tailBytes ≤ budgetBytes) :
    let sharedBytes := nRo * granule
    let dedupBytes := sharedBytes + tailBytes
    let naiveBytes := c * sharedBytes + tailBytes
    dedupBytes ≤ naiveBytes ∧
    naiveBytes - dedupBytes = (c - 1) * sharedBytes ∧
    dedupBytes ≤ budgetBytes ∧
    (4 - 1) * (80 * 2) = 480 ∧
    (8 - 1) * (90 * 2) = 1260 ∧
    (16 - 1) * (90 * 2) = 2700 := by
  dsimp only
  have h1 : 1 * (nRo * granule) ≤ c * (nRo * granule) := Nat.mul_le_mul_right _ hc
  have hSub : c * (nRo * granule) - nRo * granule = (c - 1) * (nRo * granule) := by
    rw [Nat.sub_mul, Nat.one_mul]
  omega

/-! ## Issue #877: Order-Invariant VMM Handle Consistency & Budget Audit SSOT -/

/-- 64-bit `usize::MAX` (`2^64 - 1`) for exact VMM logical saturation & checked physical sums (`#877`). -/
def vmmAuditU64Max : Nat := 18446744073709551615

/-- Failure variants for `auditVmmPhysicalHandlesSpec` (1-to-1 SSOT for Rust `VmmAuditError`, `#877`). -/
inductive VmmAuditError where
  | unalignedGranule (handle sizeBytes : Nat)
  | conflictingHandleSize (handle prevSize newSize : Nat)
  | uniqueSumOverflow
  | totalOverflow (committedBytes uniqueBytes : Nat)
  | budgetExceeded (totalBytes budgetBytes : Nat)
  deriving DecidableEq, Repr

/-- Result of auditing VMM physical `(handle, size_bytes)` mappings against a ledger budget (`#877`). -/
inductive VmmAuditResult where
  | ok (uniquePhysicalBytes logicalMappedBytes : Nat)
  | err (reason : VmmAuditError)
  deriving DecidableEq, Repr

/-- Lookup the recorded size for `handle` in a deduplicated `(handle, size)` association list (`#877`). -/
def vmmLookupHandle (seen : List (Nat × Nat)) (handle : Nat) : Option Nat :=
  match seen with
  | [] => none
  | (h, sz) :: rest => if h == handle then some sz else vmmLookupHandle rest handle

/-- Pass 1 of VMM audit (`#877`): validates granule alignment, rejects duplicate handles carrying
    conflicting sizes, deduplicates `(handle, size)` entries, and accumulates saturated `logicalBytes`. -/
def vmmBuildUniqueMapAux (maxU64 : Nat) :
    List (Nat × Nat) → List (Nat × Nat) → Nat → Except VmmAuditError (List (Nat × Nat) × Nat)
  | [], seen, logical => .ok (seen, logical)
  | (h, sz) :: rest, seen, logical =>
      if sz == 0 || sz % vmmCowGranuleBytes != 0 then
        .error (.unalignedGranule h sz)
      else
        let logical' := Nat.min (logical + sz) maxU64
        match vmmLookupHandle seen h with
        | some prev =>
            if prev == sz then
              vmmBuildUniqueMapAux maxU64 rest seen logical'
            else
              .error (.conflictingHandleSize h prev sz)
        | none =>
            vmmBuildUniqueMapAux maxU64 rest ((h, sz) :: seen) logical'

/-- Pass 2 of VMM audit (`#877`): checked sum of unique physical granule sizes bounded by `maxU64`. -/
def vmmCheckedSumUniqueAux (maxU64 : Nat) : List (Nat × Nat) → Nat → Option Nat
  | [], acc => some acc
  | (_, sz) :: rest, acc =>
      if acc + sz ≤ maxU64 then
        vmmCheckedSumUniqueAux maxU64 rest (acc + sz)
      else
        none

/-- Canonical two-pass Lean SSOT specification for `VramBudgetLedger::audit_vmm_physical_handles` (`#877`). -/
def auditVmmPhysicalHandlesSpec
    (committedBytes budgetBytes maxU64 : Nat)
    (entries : List (Nat × Nat)) : VmmAuditResult :=
  match vmmBuildUniqueMapAux maxU64 entries [] 0 with
  | .error e => .err e
  | .ok (seen, logicalBytes) =>
      match vmmCheckedSumUniqueAux maxU64 seen 0 with
      | none => .err .uniqueSumOverflow
      | some uniqueBytes =>
          if committedBytes + uniqueBytes > maxU64 then
            .err (.totalOverflow committedBytes uniqueBytes)
          else if committedBytes + uniqueBytes > budgetBytes then
            .err (.budgetExceeded (committedBytes + uniqueBytes) budgetBytes)
          else
            .ok uniqueBytes logicalBytes

/-- Predicate: every entry has a non-zero granule-aligned size (`#877`). -/
def vmmAllAligned (entries : List (Nat × Nat)) : Prop :=
  ∀ p ∈ entries, 0 < p.2 ∧ p.2 % vmmCowGranuleBytes = 0

/-- Predicate: every pair of entries sharing a handle agrees on size (`#877`). -/
def vmmHandleSizesConsistent (entries : List (Nat × Nat)) : Prop :=
  ∀ p1 ∈ entries, ∀ p2 ∈ entries, p1.1 = p2.1 → p1.2 = p2.2

private theorem vmmLookupHandle_some_iff (seen : List (Nat × Nat))
    (hNodup : (seen.map Prod.fst).Nodup) (h sz : Nat) :
    vmmLookupHandle seen h = some sz ↔ (h, sz) ∈ seen := by
  induction seen with
  | nil => simp [vmmLookupHandle]
  | cons hd tl ih =>
      rcases hd with ⟨k, v⟩
      simp only [List.map_cons, List.nodup_cons] at hNodup
      rcases hNodup with ⟨hNotIn, hTlNodup⟩
      unfold vmmLookupHandle
      by_cases hk : k = h
      · subst hk
        simp only [beq_self_eq_true, ↓reduceIte, Option.some.injEq, List.mem_cons, Prod.mk.injEq,
          true_and]
        constructor
        · intro hv; exact Or.inl hv.symm
        · rintro (hv | hMem)
          · exact hv.symm
          · exfalso
            exact hNotIn (List.mem_map.mpr ⟨(k, sz), hMem, rfl⟩)
      · have hbeq : (k == h) = false := beq_false_of_ne hk
        simp only [hbeq, Bool.false_eq_true, ↓reduceIte, List.mem_cons, Prod.mk.injEq]
        rw [ih hTlNodup]
        constructor
        · intro hMem; exact Or.inr hMem
        · rintro (⟨hEq, _⟩ | hMem)
          · exact absurd hEq.symm hk
          · exact hMem

private theorem vmmLookupHandle_none_iff (seen : List (Nat × Nat)) (h : Nat) :
    vmmLookupHandle seen h = none ↔ h ∉ seen.map Prod.fst := by
  induction seen with
  | nil => simp [vmmLookupHandle]
  | cons hd tl ih =>
      rcases hd with ⟨k, v⟩
      unfold vmmLookupHandle
      by_cases hk : k = h
      · subst hk
        simp
      · have hbeq : (k == h) = false := beq_false_of_ne hk
        simp only [hbeq, Bool.false_eq_true, ↓reduceIte, List.map_cons, List.mem_cons, not_or]
        rw [ih]
        exact ⟨fun hNot => ⟨fun hEq => hk hEq.symm, hNot⟩, fun hAnd => hAnd.2⟩

private theorem vmmCheckedSumUniqueAux_eq (maxU64 : Nat) (seen : List (Nat × Nat)) (acc : Nat)
    (hAcc : acc ≤ maxU64) :
    vmmCheckedSumUniqueAux maxU64 seen acc =
      if acc + (seen.map Prod.snd).sum ≤ maxU64 then
        some (acc + (seen.map Prod.snd).sum)
      else
        none := by
  induction seen generalizing acc with
  | nil =>
      simp [vmmCheckedSumUniqueAux, hAcc]
  | cons hd tl ih =>
      rcases hd with ⟨h, sz⟩
      simp only [vmmCheckedSumUniqueAux, List.map_cons, List.sum_cons]
      by_cases hStep : acc + sz ≤ maxU64
      · simp only [hStep, ↓reduceIte]
        rw [ih (acc + sz) hStep]
        have hAssoc : acc + sz + (tl.map Prod.snd).sum = acc + (sz + (tl.map Prod.snd).sum) := by omega
        rw [hAssoc]
      · simp only [hStep, ↓reduceIte]
        have hGt : ¬ (acc + (sz + (tl.map Prod.snd).sum) ≤ maxU64) := by omega
        simp [hGt]

private theorem nat_min_add_min (a b M : Nat) :
    Nat.min (Nat.min a M + b) M = Nat.min (a + b) M := by
  by_cases h1 : a ≤ M <;> by_cases h2 : a + b ≤ M <;> by_cases h3 : M + b ≤ M <;>
    simp only [Nat.min_def, h1, h2, h3, ↓reduceIte] <;> omega

private theorem nodup_of_map {α β : Type} (f : α → β) :
    ∀ (l : List α), (l.map f).Nodup → l.Nodup
  | [], _ => List.nodup_nil
  | a :: l, h => by
      simp only [List.map_cons, List.nodup_cons] at h ⊢
      exact ⟨fun ha => h.1 (List.mem_map.mpr ⟨a, ha, rfl⟩), nodup_of_map f l h.2⟩

private theorem perm_sum_eq {l1 l2 : List Nat} (h : List.Perm l1 l2) :
    l1.sum = l2.sum := by
  induction h with
  | nil => rfl
  | cons x _ ih => simp [ih]
  | swap x y l => simp; omega
  | trans _ _ ih1 ih2 => exact ih1.trans ih2

private def vmmEntryAligned (sz : Nat) : Prop :=
  0 < sz ∧ sz % vmmCowGranuleBytes = 0

private theorem vmm_seen_cons_invariants (seen : List (Nat × Nat)) (h sz : Nat)
    (hNodup : (seen.map Prod.fst).Nodup)
    (hSeenAligned : vmmAllAligned seen)
    (hSeenCons : vmmHandleSizesConsistent seen)
    (hAlHd : vmmEntryAligned sz)
    (hNotIn : h ∉ seen.map Prod.fst) :
    (((h, sz) :: seen).map Prod.fst).Nodup ∧
    vmmAllAligned ((h, sz) :: seen) ∧
    vmmHandleSizesConsistent ((h, sz) :: seen) := by
  refine ⟨by simp only [List.map_cons, List.nodup_cons]; exact ⟨hNotIn, hNodup⟩, ?_, ?_⟩
  · intro p hp
    simp only [List.mem_cons] at hp
    rcases hp with rfl | hpS
    · exact hAlHd
    · exact hSeenAligned p hpS
  · intro p1 hp1 p2 hp2 hEqH
    simp only [List.mem_cons] at hp1 hp2
    rcases hp1 with rfl | h1 <;> rcases hp2 with rfl | h2
    · rfl
    · exfalso; exact hNotIn (List.mem_map.mpr ⟨p2, h2, hEqH.symm⟩)
    · exfalso; exact hNotIn (List.mem_map.mpr ⟨p1, h1, hEqH⟩)
    · exact hSeenCons p1 h1 p2 h2 hEqH

private theorem vmmBuildUniqueMapAux_cons_some_lift {maxU64 logical h prev : Nat}
    {tl seen seen' : List (Nat × Nat)} {log' : Nat}
    (hAlHd : vmmEntryAligned prev)
    (hPrevMem : (h, prev) ∈ seen)
    (hRec : vmmAllAligned (tl ++ seen) ∧ vmmHandleSizesConsistent (tl ++ seen) ∧
      (seen'.map Prod.fst).Nodup ∧ (∀ p, p ∈ seen' ↔ p ∈ tl ∨ p ∈ seen) ∧
      log' = Nat.min (Nat.min (logical + prev) maxU64 + (tl.map Prod.snd).sum) maxU64) :
    vmmAllAligned ((h, prev) :: tl ++ seen) ∧
    vmmHandleSizesConsistent ((h, prev) :: tl ++ seen) ∧
    (seen'.map Prod.fst).Nodup ∧
    (∀ p, p ∈ seen' ↔ p ∈ (h, prev) :: tl ∨ p ∈ seen) ∧
    log' = Nat.min (logical + (((h, prev) :: tl).map Prod.snd).sum) maxU64 := by
  rcases hRec with ⟨hAlTl, hConsTl, hNd', hMem', hLogEq⟩
  refine ⟨?_, ?_, hNd', ?_, ?_⟩
  · intro p hp
    simp only [List.cons_append, List.mem_cons] at hp
    rcases hp with rfl | hpRest
    · exact hAlHd
    · exact hAlTl p hpRest
  · intro p1 hp1 p2 hp2 hEqH
    simp only [List.cons_append, List.mem_cons] at hp1 hp2
    have hp1' : p1 ∈ tl ++ seen := by
      rcases hp1 with rfl | h1
      · exact List.mem_append_right tl hPrevMem
      · exact h1
    have hp2' : p2 ∈ tl ++ seen := by
      rcases hp2 with rfl | h2
      · exact List.mem_append_right tl hPrevMem
      · exact h2
    exact hConsTl p1 hp1' p2 hp2' hEqH
  · intro p
    rw [hMem']
    simp only [List.mem_cons]
    constructor
    · rintro (hT | hS)
      · exact Or.inl (Or.inr hT)
      · exact Or.inr hS
    · rintro ((rfl | hT) | hS)
      · exact Or.inr hPrevMem
      · exact Or.inl hT
      · exact Or.inr hS
  · simp only [List.map_cons, List.sum_cons]
    rw [hLogEq, nat_min_add_min]
    have hAssoc : logical + prev + (tl.map Prod.snd).sum = logical + (prev + (tl.map Prod.snd).sum) := by omega
    rw [hAssoc]

private theorem vmmBuildUniqueMapAux_cons_none_lift {maxU64 logical h sz : Nat}
    {tl seen seen' : List (Nat × Nat)} {log' : Nat}
    (hRec : vmmAllAligned (tl ++ (h, sz) :: seen) ∧ vmmHandleSizesConsistent (tl ++ (h, sz) :: seen) ∧
      (seen'.map Prod.fst).Nodup ∧ (∀ p, p ∈ seen' ↔ p ∈ tl ∨ p ∈ (h, sz) :: seen) ∧
      log' = Nat.min (Nat.min (logical + sz) maxU64 + (tl.map Prod.snd).sum) maxU64) :
    vmmAllAligned ((h, sz) :: tl ++ seen) ∧
    vmmHandleSizesConsistent ((h, sz) :: tl ++ seen) ∧
    (seen'.map Prod.fst).Nodup ∧
    (∀ p, p ∈ seen' ↔ p ∈ (h, sz) :: tl ∨ p ∈ seen) ∧
    log' = Nat.min (logical + (((h, sz) :: tl).map Prod.snd).sum) maxU64 := by
  rcases hRec with ⟨hAlTl, hConsTl, hNd', hMem', hLogEq⟩
  have lift : ∀ p, p ∈ (h, sz) :: tl ++ seen → p ∈ tl ++ (h, sz) :: seen := by
    intro p hp
    simp only [List.cons_append, List.mem_cons, List.mem_append] at hp ⊢
    rcases hp with rfl | hT | hS
    · exact Or.inr (Or.inl rfl)
    · exact Or.inl hT
    · exact Or.inr (Or.inr hS)
  refine ⟨fun p hp => hAlTl p (lift p hp), fun p1 hp1 p2 hp2 hEqH => hConsTl p1 (lift p1 hp1) p2 (lift p2 hp2) hEqH,
    hNd', ?_, ?_⟩
  · intro p
    rw [hMem']
    simp only [List.mem_cons]
    constructor
    · rintro (hT | rfl | hS)
      · exact Or.inl (Or.inr hT)
      · exact Or.inl (Or.inl rfl)
      · exact Or.inr hS
    · rintro ((rfl | hT) | hS)
      · exact Or.inr (Or.inl rfl)
      · exact Or.inl hT
      · exact Or.inr (Or.inr hS)
  · simp only [List.map_cons, List.sum_cons]
    rw [hLogEq, nat_min_add_min]
    have hAssoc : logical + sz + (tl.map Prod.snd).sum = logical + (sz + (tl.map Prod.snd).sum) := by omega
    rw [hAssoc]

private theorem vmmBuildUniqueMapAux_sound (maxU64 : Nat)
    (entries seen : List (Nat × Nat)) (logical : Nat)
    (hLogLe : logical ≤ maxU64)
    (hNodup : (seen.map Prod.fst).Nodup)
    (hSeenAligned : vmmAllAligned seen)
    (hSeenCons : vmmHandleSizesConsistent seen) :
    ∀ seen' log',
      vmmBuildUniqueMapAux maxU64 entries seen logical = .ok (seen', log') →
      vmmAllAligned (entries ++ seen) ∧
      vmmHandleSizesConsistent (entries ++ seen) ∧
      (seen'.map Prod.fst).Nodup ∧
      (∀ p, p ∈ seen' ↔ p ∈ entries ∨ p ∈ seen) ∧
      log' = Nat.min (logical + (entries.map Prod.snd).sum) maxU64 := by
  induction entries generalizing seen logical with
  | nil =>
      intro seen' log' hOk
      simp only [vmmBuildUniqueMapAux, Except.ok.injEq, Prod.mk.injEq] at hOk
      rcases hOk with ⟨rfl, rfl⟩
      refine ⟨hSeenAligned, hSeenCons, hNodup, by simp, ?_⟩
      simp only [List.map_nil, List.sum_nil, Nat.add_zero, Nat.min_def, hLogLe, ↓reduceIte]
  | cons hd tl ih =>
      rcases hd with ⟨h, sz⟩
      intro seen' log' hOk
      unfold vmmBuildUniqueMapAux at hOk
      by_cases hBad : (sz == 0 || sz % vmmCowGranuleBytes != 0) = true
      · simp [hBad] at hOk
      simp only [hBad, Bool.false_eq_true, ↓reduceIte] at hOk
      have hAlHd : 0 < sz ∧ sz % vmmCowGranuleBytes = 0 := by
        have hNotOr : ¬ (sz == 0 || sz % vmmCowGranuleBytes != 0) = true := hBad
        simp only [Bool.or_eq_true, beq_iff_eq, bne_iff_ne, ne_eq, not_or] at hNotOr
        omega
      have hLog'Le : Nat.min (logical + sz) maxU64 ≤ maxU64 := Nat.min_le_right _ _
      cases hLook : vmmLookupHandle seen h with
      | some prev =>
          simp only [hLook] at hOk
          by_cases hNe : prev ≠ sz
          · have hbeq : (prev == sz) = false := beq_false_of_ne hNe
            simp [hbeq] at hOk
          have hEq : prev = sz := by omega
          subst hEq
          simp only [beq_self_eq_true, ↓reduceIte] at hOk
          have hPrevMem : (h, prev) ∈ seen := (vmmLookupHandle_some_iff seen hNodup h prev).mp hLook
          have hRec := ih seen (Nat.min (logical + prev) maxU64) hLog'Le hNodup hSeenAligned hSeenCons seen' log' hOk
          exact vmmBuildUniqueMapAux_cons_some_lift hAlHd hPrevMem hRec
      | none =>
          simp only [hLook] at hOk
          have hNotIn : h ∉ seen.map Prod.fst := (vmmLookupHandle_none_iff seen h).mp hLook
          rcases vmm_seen_cons_invariants seen h sz hNodup hSeenAligned hSeenCons hAlHd hNotIn with ⟨hNdNew, hAlNew, hConsNew⟩
          have hRec := ih ((h, sz) :: seen) (Nat.min (logical + sz) maxU64) hLog'Le hNdNew hAlNew hConsNew seen' log' hOk
          exact vmmBuildUniqueMapAux_cons_none_lift hRec

private theorem vmmBuildUniqueMapAux_complete (maxU64 : Nat)
    (entries seen : List (Nat × Nat)) (logical : Nat)
    (hLogLe : logical ≤ maxU64)
    (hNodup : (seen.map Prod.fst).Nodup)
    (hSeenAligned : vmmAllAligned seen)
    (hSeenCons : vmmHandleSizesConsistent seen) :
    vmmAllAligned (entries ++ seen) →
    vmmHandleSizesConsistent (entries ++ seen) →
    ∃ seen' log', vmmBuildUniqueMapAux maxU64 entries seen logical = .ok (seen', log') := by
  induction entries generalizing seen logical with
  | nil =>
      intro _ _
      exact ⟨seen, logical, rfl⟩
  | cons hd tl ih =>
      rcases hd with ⟨h, sz⟩
      intro hAlAll hConsAll
      have hAlHd : 0 < sz ∧ sz % vmmCowGranuleBytes = 0 := hAlAll (h, sz) (List.mem_cons_self ..)
      have hNotBad : (sz == 0 || sz % vmmCowGranuleBytes != 0) = false := by
        have h1 : (sz == 0) = false := beq_false_of_ne (by omega)
        have h2 : (sz % vmmCowGranuleBytes != 0) = false := by simp [hAlHd.2]
        simp [h1, h2]
      unfold vmmBuildUniqueMapAux
      simp only [hNotBad, Bool.false_eq_true, ↓reduceIte]
      have hLog'Le : Nat.min (logical + sz) maxU64 ≤ maxU64 := Nat.min_le_right _ _
      cases hLook : vmmLookupHandle seen h with
      | some prev =>
          have hPrevMem : (h, prev) ∈ seen := (vmmLookupHandle_some_iff seen hNodup h prev).mp hLook
          have hPrevEq : prev = sz :=
            hConsAll (h, prev) (List.mem_cons_of_mem _ (List.mem_append_right tl hPrevMem))
              (h, sz) (List.mem_cons_self ..) rfl
          subst hPrevEq
          simp only [beq_self_eq_true, ↓reduceIte]
          apply ih seen (Nat.min (logical + prev) maxU64) hLog'Le hNodup hSeenAligned hSeenCons
          · intro p hp; exact hAlAll p (List.mem_cons_of_mem _ hp)
          · intro p1 hp1 p2 hp2 hEqH
            exact hConsAll p1 (List.mem_cons_of_mem _ hp1) p2 (List.mem_cons_of_mem _ hp2) hEqH
      | none =>
          have hNotIn : h ∉ seen.map Prod.fst := (vmmLookupHandle_none_iff seen h).mp hLook
          rcases vmm_seen_cons_invariants seen h sz hNodup hSeenAligned hSeenCons hAlHd hNotIn with ⟨hNdNew, hAlNew, hConsNew⟩
          have lift : ∀ p, p ∈ tl ++ (h, sz) :: seen → p ∈ (h, sz) :: tl ++ seen := by
            intro p hp
            simp only [List.cons_append, List.mem_cons, List.mem_append] at hp ⊢
            rcases hp with hT | rfl | hS
            · exact Or.inr (Or.inl hT)
            · exact Or.inl rfl
            · exact Or.inr (Or.inr hS)
          exact ih ((h, sz) :: seen) (Nat.min (logical + sz) maxU64) hLog'Le hNdNew hAlNew hConsNew
            (fun p hp => hAlAll p (lift p hp))
            (fun p1 hp1 p2 hp2 hEqH => hConsAll p1 (lift p1 hp1) p2 (lift p2 hp2) hEqH)

private theorem vmmBuildUniqueMapAux_spec (maxU64 : Nat)
    (entries seen : List (Nat × Nat)) (logical : Nat)
    (hLogLe : logical ≤ maxU64)
    (hNodup : (seen.map Prod.fst).Nodup)
    (hSeenAligned : vmmAllAligned seen)
    (hSeenCons : vmmHandleSizesConsistent seen) :
    (∀ seen' log',
      vmmBuildUniqueMapAux maxU64 entries seen logical = .ok (seen', log') →
      vmmAllAligned (entries ++ seen) ∧
      vmmHandleSizesConsistent (entries ++ seen) ∧
      (seen'.map Prod.fst).Nodup ∧
      (∀ p, p ∈ seen' ↔ p ∈ entries ∨ p ∈ seen) ∧
      log' = Nat.min (logical + (entries.map Prod.snd).sum) maxU64) ∧
    (vmmAllAligned (entries ++ seen) →
      vmmHandleSizesConsistent (entries ++ seen) →
      ∃ seen' log', vmmBuildUniqueMapAux maxU64 entries seen logical = .ok (seen', log')) :=
  ⟨vmmBuildUniqueMapAux_sound maxU64 entries seen logical hLogLe hNodup hSeenAligned hSeenCons,
   vmmBuildUniqueMapAux_complete maxU64 entries seen logical hLogLe hNodup hSeenAligned hSeenCons⟩

/-- **Theorem 27 (`vmm_audit_rejects_conflicting_handle_sizes_877`, Issue #877)**:
    If ANY two mappings share a VMM handle `h` with distinct sizes `sz1 ≠ sz2`,
    `auditVmmPhysicalHandlesSpec` ALWAYS rejects (never returns `.ok`), regardless of entry order. -/
theorem vmm_audit_rejects_conflicting_handle_sizes_877
    (committed budget maxU64 h sz1 sz2 : Nat) (entries : List (Nat × Nat))
    (h1 : (h, sz1) ∈ entries) (h2 : (h, sz2) ∈ entries) (hNe : sz1 ≠ sz2) :
    ∀ u l, auditVmmPhysicalHandlesSpec committed budget maxU64 entries ≠ .ok u l := by
  intro u l hOk
  unfold auditVmmPhysicalHandlesSpec at hOk
  cases hBuild : vmmBuildUniqueMapAux maxU64 entries [] 0 with
  | error e => simp [hBuild] at hOk
  | ok res =>
      rcases res with ⟨seen, log⟩
      have hSpec := (vmmBuildUniqueMapAux_spec maxU64 entries [] 0 (Nat.zero_le _)
        List.nodup_nil (fun _ hp => by cases hp) (fun _ hp => by cases hp)).1 seen log hBuild
      have hCons := hSpec.2.1
      rw [List.append_nil] at hCons
      exact hNe (hCons (h, sz1) h1 (h, sz2) h2 rfl)

/-- **Theorem 28 (`vmm_audit_order_invariant_877`, Issue #877)**:
    For ANY two permutations `entries1 ~ entries2`, `auditVmmPhysicalHandlesSpec` has identical
    admission outcome, identical deduplicated physical byte total `uniqueBytes`, and identical
    saturated logical byte total `logicalBytes`. -/
theorem vmm_audit_order_invariant_877
    (committed budget maxU64 u l : Nat)
    (entries1 entries2 : List (Nat × Nat))
    (hPerm : List.Perm entries1 entries2) :
    auditVmmPhysicalHandlesSpec committed budget maxU64 entries1 = .ok u l ↔
    auditVmmPhysicalHandlesSpec committed budget maxU64 entries2 = .ok u l := by
  have forward : ∀ (xs ys : List (Nat × Nat)), List.Perm xs ys →
      auditVmmPhysicalHandlesSpec committed budget maxU64 xs = .ok u l →
      auditVmmPhysicalHandlesSpec committed budget maxU64 ys = .ok u l := by
    intro xs ys hP hOk
    unfold auditVmmPhysicalHandlesSpec at hOk ⊢
    cases hB1 : vmmBuildUniqueMapAux maxU64 xs [] 0 with
    | error e => simp [hB1] at hOk
    | ok res1 =>
        rcases res1 with ⟨seen1, log1⟩
        simp only [hB1] at hOk
        have hS1 := (vmmBuildUniqueMapAux_spec maxU64 xs [] 0 (Nat.zero_le _)
          List.nodup_nil (fun _ hp => by cases hp) (fun _ hp => by cases hp)).1 seen1 log1 hB1
        rcases hS1 with ⟨hAl1, hCons1, hNd1, hMem1, hLog1⟩
        rw [List.append_nil] at hAl1 hCons1
        have hAl2 : vmmAllAligned (ys ++ []) := by
          rw [List.append_nil]
          intro p hp; exact hAl1 p (hP.mem_iff.mpr hp)
        have hCons2 : vmmHandleSizesConsistent (ys ++ []) := by
          rw [List.append_nil]
          intro p1 hp1 p2 hp2 hEq
          exact hCons1 p1 (hP.mem_iff.mpr hp1) p2 (hP.mem_iff.mpr hp2) hEq
        have hEx2 := (vmmBuildUniqueMapAux_spec maxU64 ys [] 0 (Nat.zero_le _)
          List.nodup_nil (fun _ hp => by cases hp) (fun _ hp => by cases hp)).2 hAl2 hCons2
        rcases hEx2 with ⟨seen2, log2, hB2⟩
        have hS2 := (vmmBuildUniqueMapAux_spec maxU64 ys [] 0 (Nat.zero_le _)
          List.nodup_nil (fun _ hp => by cases hp) (fun _ hp => by cases hp)).1 seen2 log2 hB2
        rcases hS2 with ⟨_, _, hNd2, hMem2, hLog2⟩
        have hSeenPerm : List.Perm seen1 seen2 := by
          have hNd1' : seen1.Nodup := nodup_of_map Prod.fst seen1 hNd1
          have hNd2' : seen2.Nodup := nodup_of_map Prod.fst seen2 hNd2
          rw [List.perm_ext_iff_of_nodup hNd1' hNd2']
          intro p
          rw [hMem1, hMem2]
          simp [hP.mem_iff]
        have hSumSeenEq : (seen1.map Prod.snd).sum = (seen2.map Prod.snd).sum :=
          perm_sum_eq (hSeenPerm.map Prod.snd)
        have hSumEntriesEq : (xs.map Prod.snd).sum = (ys.map Prod.snd).sum :=
          perm_sum_eq (hP.map Prod.snd)
        have hLogEq : log1 = log2 := by
          rw [hLog1, hLog2, hSumEntriesEq]
        have hSumCheck1 := vmmCheckedSumUniqueAux_eq maxU64 seen1 0 (Nat.zero_le _)
        have hSumCheck2 := vmmCheckedSumUniqueAux_eq maxU64 seen2 0 (Nat.zero_le _)
        simp only [hB2]
        rw [hSumCheck2, ← hSumSeenEq, ← hSumCheck1, ← hLogEq]
        exact hOk
  exact ⟨forward entries1 entries2 hPerm, forward entries2 entries1 hPerm.symm⟩

/-- **Theorem 29 (`vmm_audit_table_and_boundaries_877`, Issue #877)**:
    Machine-checked oracle for all Issue `#877` cases (`G = 2 MiB`, `budget = 2 MiB`):
    1. `[(1, 2M), (1, 4M)]` and `[(1, 4M), (1, 2M)]` BOTH reject with `conflictingHandleSize`.
    2. `[(1, 2M), (1, 2M)]` admits `(2M, 4M)`.
    3. `0` and unaligned `2M + 1` reject with `unalignedGranule`.
    4. Exact budget fits, exceeding budget rejects, and logical sum saturates cleanly at `maxU64`. -/
theorem vmm_audit_table_and_boundaries_877 :
    let m2 := 2 * 1048576
    let m4 := 4 * 1048576
    auditVmmPhysicalHandlesSpec 0 m2 vmmAuditU64Max [(1, m2), (1, m4)] =
      .err (.conflictingHandleSize 1 m2 m4) ∧
    auditVmmPhysicalHandlesSpec 0 m2 vmmAuditU64Max [(1, m4), (1, m2)] =
      .err (.conflictingHandleSize 1 m4 m2) ∧
    auditVmmPhysicalHandlesSpec 0 m2 vmmAuditU64Max [(1, m2), (1, m2)] =
      .ok m2 m4 ∧
    auditVmmPhysicalHandlesSpec 0 m2 vmmAuditU64Max [(1, 0)] =
      .err (.unalignedGranule 1 0) ∧
    auditVmmPhysicalHandlesSpec 0 m2 vmmAuditU64Max [(1, m2 + 1)] =
      .err (.unalignedGranule 1 (m2 + 1)) ∧
    auditVmmPhysicalHandlesSpec 0 m2 vmmAuditU64Max [(1, m2), (2, m2)] =
      .err (.budgetExceeded m4 m2) ∧
    auditVmmPhysicalHandlesSpec 0 m4 m4 [(1, m4), (1, m4)] =
      .ok m4 m4 ∧
    auditVmmPhysicalHandlesSpec m4 m4 m4 [(1, m2)] =
      .err (.totalOverflow m4 m2) := by
  decide

/-! ## Issue #899: CUDA VMM Struct ABI Layout SSOT (`x86_64-unknown-linux-gnu`, System V AMD64 LP64, CUDA 13.0 `<cuda.h>`) -/

/-- Explicit C ABI field descriptor `(name, offset, size, align)` (`#899`). -/
structure AbiFieldLayout899 where
  name : String
  offset : Nat
  size : Nat
  align : Nat
  deriving DecidableEq, Repr

/-- Explicit C ABI struct layout descriptor `(name, size, align, fields)` (`#899`). -/
structure AbiStructLayout899 where
  name : String
  size : Nat
  align : Nat
  fields : List AbiFieldLayout899
  deriving DecidableEq, Repr

/-- Non-overlap check for two half-open byte intervals `[a.offset, a.offset + a.size)` and
    `[b.offset, b.offset + b.size)` (`#899`). -/
def abiFieldsDisjoint899 (a b : AbiFieldLayout899) : Bool :=
  decide (a.offset + a.size ≤ b.offset ∨ b.offset + b.size ≤ a.offset)

/-- Pairwise non-overlap across an ordered list of fields (`#899`). -/
def abiAllFieldsDisjoint899 : List AbiFieldLayout899 → Bool
  | [] => true
  | f :: rest => rest.all (abiFieldsDisjoint899 f) && abiAllFieldsDisjoint899 rest

/-- Full C ABI layout soundness predicate: non-zero alignment, aligned struct size, every field
    non-empty, aligned, bounded within `[0, struct.size]`, and pairwise non-overlapping (`#899`). -/
def abiStructLayoutValid899 (s : AbiStructLayout899) : Bool :=
  decide (0 < s.align) &&
  decide (s.size % s.align = 0) &&
  s.fields.all (fun f =>
    decide (0 < f.size) &&
    decide (0 < f.align) &&
    decide (f.align ≤ s.align) &&
    decide (f.offset % f.align = 0) &&
    decide (f.offset + f.size ≤ s.size)) &&
  abiAllFieldsDisjoint899 s.fields

/-- Target ABI: `x86_64-unknown-linux-gnu` (System V AMD64 LP64), CUDA 13.0 `<cuda.h>`
    `CUmemLocation` (`size = 8`, `align = 4`, `type @ 0`, `id @ 4`). -/
def vmmMemLocationLayout899 : AbiStructLayout899 :=
  { name := "CUmemLocation"
    size := 8
    align := 4
    fields :=
      [ { name := "loc_type", offset := 0, size := 4, align := 4 }
      , { name := "id",       offset := 4, size := 4, align := 4 }
      ] }

/-- Target ABI: `x86_64-unknown-linux-gnu` (System V AMD64 LP64), CUDA 13.0 `<cuda.h>`
    `CUmemAllocFlags` (`size = 8`, `align = 2`). -/
def vmmMemAllocFlagsLayout899 : AbiStructLayout899 :=
  { name := "CUmemAllocFlags"
    size := 8
    align := 2
    fields :=
      [ { name := "compression_type",        offset := 0, size := 1, align := 1 }
      , { name := "gpu_direct_rdma_capable", offset := 1, size := 1, align := 1 }
      , { name := "usage",                   offset := 2, size := 2, align := 2 }
      , { name := "reserved",                offset := 4, size := 4, align := 1 }
      ] }

/-- Target ABI: `x86_64-unknown-linux-gnu` (System V AMD64 LP64), CUDA 13.0 `<cuda.h>`
    `CUmemAllocationProp` (`size = 32`, `align = 8`). -/
def vmmMemAllocationPropLayout899 : AbiStructLayout899 :=
  { name := "CUmemAllocationProp"
    size := 32
    align := 8
    fields :=
      [ { name := "alloc_type",             offset := 0,  size := 4, align := 4 }
      , { name := "requested_handle_types", offset := 4,  size := 4, align := 4 }
      , { name := "location",               offset := 8,  size := 8, align := 4 }
      , { name := "win32_handle_meta_data", offset := 16, size := 8, align := 8 }
      , { name := "alloc_flags",            offset := 24, size := 8, align := 2 }
      ] }

/-- Target ABI: `x86_64-unknown-linux-gnu` (System V AMD64 LP64), CUDA 13.0 `<cuda.h>`
    `CUmemAccessDesc` (`size = 12`, `align = 4`). -/
def vmmMemAccessDescLayout899 : AbiStructLayout899 :=
  { name := "CUmemAccessDesc"
    size := 12
    align := 4
    fields :=
      [ { name := "location", offset := 0, size := 8, align := 4 }
      , { name := "flags",    offset := 8, size := 4, align := 4 }
      ] }

/-- Composed absolute byte offset of a nested child field `parentOff + childOff` (`#899`). -/
def abiNestedOffset899 (parentOff childOff : Nat) : Nat :=
  parentOff + childOff

/-- Lookup a named field offset from a struct layout (`#899`). -/
def abiFieldOffsetOrZero899 (s : AbiStructLayout899) (fieldName : String) : Nat :=
  match s.fields.find? (fun f => f.name == fieldName) with
  | some f => f.offset
  | none => 0

/-- **Theorem 30 (`vmm_abi_layouts_valid_and_nested_location_id_899`, Issue #899)**:
    1. `CUmemLocation`, `CUmemAllocFlags`, `CUmemAllocationProp`, and `CUmemAccessDesc` all satisfy
       full C ABI layout soundness (in-bounds, aligned, pairwise non-overlapping).
    2. Nested `location.id` absolute offsets equal `parent.location.offset + CUmemLocation.id.offset`:
       - `CUmemAllocationProp.location.id = 8 + 4 = 12` (`≠ location.loc_type = 8`).
       - `CUmemAccessDesc.location.id = 0 + 4 = 4` (`≠ location.loc_type = 0`).
    3. Swapping two distinct same-width fields `(0, 4) ↔ (4, 0)` preserves total size `8` and
       alignment `4` while strictly violating expected per-field offsets (`0 ≠ 4`). -/
theorem vmm_abi_layouts_valid_and_nested_location_id_899 :
    abiStructLayoutValid899 vmmMemLocationLayout899 = true ∧
    abiStructLayoutValid899 vmmMemAllocFlagsLayout899 = true ∧
    abiStructLayoutValid899 vmmMemAllocationPropLayout899 = true ∧
    abiStructLayoutValid899 vmmMemAccessDescLayout899 = true ∧
    abiNestedOffset899
      (abiFieldOffsetOrZero899 vmmMemAllocationPropLayout899 "location")
      (abiFieldOffsetOrZero899 vmmMemLocationLayout899 "loc_type") = 8 ∧
    abiNestedOffset899
      (abiFieldOffsetOrZero899 vmmMemAllocationPropLayout899 "location")
      (abiFieldOffsetOrZero899 vmmMemLocationLayout899 "id") = 12 ∧
    abiNestedOffset899
      (abiFieldOffsetOrZero899 vmmMemAccessDescLayout899 "location")
      (abiFieldOffsetOrZero899 vmmMemLocationLayout899 "loc_type") = 0 ∧
    abiNestedOffset899
      (abiFieldOffsetOrZero899 vmmMemAccessDescLayout899 "location")
      (abiFieldOffsetOrZero899 vmmMemLocationLayout899 "id") = 4 ∧
    abiFieldOffsetOrZero899 vmmMemLocationLayout899 "loc_type" ≠
      abiFieldOffsetOrZero899 vmmMemLocationLayout899 "id" := by
  decide

-- ============================================================================
-- Issue #967: Single-GPU VMM Generic L2-ROP Lossless Compression
-- (`CU_MEM_ALLOCATION_COMP_GENERIC = 1`, `CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED = 107`)
-- ============================================================================

/-- CUDA 13.0 `<cuda.h>` `CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED` (`107`, verified on
    Blackwell Driver 595.99.02 across RTX PRO 5000 / PRO 4500 / RTX 5070 Ti / RTX 5060 Ti). -/
def vmmGenericCompressionAttr967 : Nat := 107

/-- CUDA Driver API `CU_MEM_ALLOCATION_COMP_GENERIC` (`1`, `#967`). -/
def vmmCompGeneric967 : Nat := 1

/-- Pure SSOT fail-closed selector for `CUmemAllocFlags.compression_type` (`#967`):
    returns `1` (`CU_MEM_ALLOCATION_COMP_GENERIC`) **iff** single-GPU context (`singleGpu = true`),
    no cross-process/P2P export handles (`handleTypes = 0`), hardware supports generic compression
    (`devSupported = true`), and user/policy opt-in is enabled (`envOpt = true`); otherwise `0`. -/
def selectVmmCompressionType967
    (singleGpu : Bool) (handleTypes : Nat) (devSupported envOpt : Bool) : Nat :=
  if singleGpu && (handleTypes == 0) && devSupported && envOpt then vmmCompGeneric967 else 0

/-- Effective VMM granule alignment when generic compression may have a distinct minimum granule:
    takes `max baseGran compGran` (`lcm` for powers of 2, `#967`). -/
def effectiveVmmGranule967 (baseGran compGran : Nat) : Nat :=
  max baseGran compGran

/-- **Theorem 31a (`vmm_compression_fail_closed_967`, Issue #967)**:
    `selectVmmCompressionType967` returns `1` (`COMP_GENERIC`) iff ALL four safety conditions hold
    simultaneously (`singleGpu = true`, `handleTypes = 0`, `devSupported = true`, `envOpt = true`);
    otherwise it returns strictly `0` (`COMP_NONE`). -/
theorem vmm_compression_fail_closed_967
    (singleGpu : Bool) (handleTypes : Nat) (devSupported envOpt : Bool) :
    (selectVmmCompressionType967 singleGpu handleTypes devSupported envOpt = 1 ↔
      singleGpu = true ∧ handleTypes = 0 ∧ devSupported = true ∧ envOpt = true) ∧
    (selectVmmCompressionType967 singleGpu handleTypes devSupported envOpt = 0 ∨
      selectVmmCompressionType967 singleGpu handleTypes devSupported envOpt = 1) := by
  unfold selectVmmCompressionType967 vmmCompGeneric967
  cases singleGpu <;> cases devSupported <;> cases envOpt <;> by_cases hH : handleTypes = 0 <;>
    simp [hH]

/-- **Theorem 31b (`vmm_compression_granularity_conservation_967`, Issue #967)**:
    For positive granularities where one divides the other (in particular, any two powers of 2),
    `effectiveVmmGranule967 baseGran compGran = max baseGran compGran` dominates and is divisible
    by both `baseGran` and `compGran`. -/
theorem vmm_compression_granularity_conservation_967
    (baseGran compGran : Nat)
    (hBasePos : 0 < baseGran) (hCompPos : 0 < compGran)
    (hDiv : baseGran ∣ compGran ∨ compGran ∣ baseGran) :
    baseGran ≤ effectiveVmmGranule967 baseGran compGran ∧
    compGran ≤ effectiveVmmGranule967 baseGran compGran ∧
    baseGran ∣ effectiveVmmGranule967 baseGran compGran ∧
    compGran ∣ effectiveVmmGranule967 baseGran compGran := by
  unfold effectiveVmmGranule967
  refine ⟨Nat.le_max_left _ _, Nat.le_max_right _ _, ?_, ?_⟩
  · by_cases hLe : baseGran ≤ compGran
    · rw [Nat.max_eq_right hLe]
      rcases hDiv with h1 | h2
      · exact h1
      · have hGe : compGran ≤ baseGran := Nat.le_of_dvd hBasePos h2
        have hEq : baseGran = compGran := Nat.le_antisymm hLe hGe
        rw [hEq]; exact Nat.dvd_refl _
    · rw [Nat.max_eq_left (Nat.le_of_not_le hLe)]
      exact Nat.dvd_refl _
  · by_cases hLe : compGran ≤ baseGran
    · rw [Nat.max_eq_left hLe]
      rcases hDiv with h1 | h2
      · have hGe : baseGran ≤ compGran := Nat.le_of_dvd hCompPos h1
        have hEq : compGran = baseGran := Nat.le_antisymm hLe hGe
        rw [hEq]; exact Nat.dvd_refl _
      · exact h2
    · rw [Nat.max_eq_right (Nat.le_of_not_le hLe)]
      exact Nat.dvd_refl _

/-- **Theorem 31c (`vmm_compression_abi_offset_967`, Issue #967)**:
    In `x86_64-unknown-linux-gnu` CUDA 13.0 `<cuda.h>`, `CUmemAllocationProp.alloc_flags.compression_type`
    sits at exact nested byte offset `24` (`24 + 0`) with width `1 B`, and `vmmCompGeneric967 = 1`. -/
theorem vmm_compression_abi_offset_967 :
    abiNestedOffset899
      (abiFieldOffsetOrZero899 vmmMemAllocationPropLayout899 "alloc_flags")
      (abiFieldOffsetOrZero899 vmmMemAllocFlagsLayout899 "compression_type") = 24 ∧
    vmmGenericCompressionAttr967 = 107 ∧
    vmmCompGeneric967 = 1 := by
  decide

/-- Lean `LowRustIR` expression emitting `select_vmm_compression_type_967_ir` (`#967`). -/
def irSelectVmmCompressionType967Expr : LeanSonic.Core.LowRustIR.U64Expr :=
  let cond :=
    LeanSonic.Core.LowRustIR.BoolExpr.and
      (LeanSonic.Core.LowRustIR.BoolExpr.and
        (LeanSonic.Core.LowRustIR.BoolExpr.and
          (.var "single_gpu")
          (.eq (.var "handle_types") (.lit 0)))
        (.var "dev_supported"))
      (.var "env_opt")
  .ite cond (.lit 1) (.lit 0)

def irSelectVmmCompressionType967Fn : LeanSonic.Core.LowRustIR.FnDecl :=
  { name := "select_vmm_compression_type_967_ir"
    doc := "Lean #967 LowRustIR: fail-closed selector returning CU_MEM_ALLOCATION_COMP_GENERIC (1) iff single-GPU, zero export handle_types, device supported (attr 107), and opt-in enabled; otherwise 0."
    params :=
      [ ("single_gpu", .bool)
      , ("handle_types", .u64)
      , ("dev_supported", .bool)
      , ("env_opt", .bool) ]
    body := .retU64 irSelectVmmCompressionType967Expr }

/-- **Universal Equivalence (`ir_select_vmm_compression_type_967_exact`, Issue #967)**:
    The Lean-emitted Rust `pub const fn select_vmm_compression_type_967_ir` matches
    `selectVmmCompressionType967` across all inputs. -/
theorem ir_select_vmm_compression_type_967_exact
    (singleGpu : Bool) (handleTypes : Nat) (devSupported envOpt : Bool) :
    let env : LeanSonic.Core.LowRustIR.Env :=
      { u64Val := fun s => if s == "handle_types" then handleTypes else 0
        boolVal := fun s =>
          if s == "single_gpu" then singleGpu
          else if s == "dev_supported" then devSupported
          else if s == "env_opt" then envOpt
          else false }
    LeanSonic.Core.LowRustIR.evalU64 env irSelectVmmCompressionType967Expr =
      selectVmmCompressionType967 singleGpu handleTypes devSupported envOpt := by
  have hMin0 : Nat.min (2 ^ 64 - 1) 0 = 0 := by decide
  have hMin1 : Nat.min (2 ^ 64 - 1) 1 = 1 := by decide
  simp only [irSelectVmmCompressionType967Expr, selectVmmCompressionType967, vmmCompGeneric967,
    LeanSonic.Core.LowRustIR.evalU64, LeanSonic.Core.LowRustIR.evalBool,
    LeanSonic.Core.HardwareAxioms.u64MaxNat, hMin0, hMin1]
  cases singleGpu <;> cases devSupported <;> cases envOpt <;> by_cases hH : handleTypes = 0 <;>
    simp [hH]

end LeanSonic.Proofs.VramAdmission
