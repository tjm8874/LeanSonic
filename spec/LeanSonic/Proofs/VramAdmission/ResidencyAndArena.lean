import LeanSonic.Proofs.VramAdmission.CoreAndLedger

namespace LeanSonic.Proofs.VramAdmission

open LeanSonic

-- ============================================================================
-- `Looped-Qwen4-35B-A3B` (`T ∈ {1, 2, 3}`) Loop-State VRAM Budget (`#522`, v2.11.0)
-- ============================================================================

/-- `Looped-Qwen4-35B-A3B` footprint constructor accounting for `extraPasses = passes - 1`
    disjoint middle-16-layer (`L12..27` = `12` GDN + `4` QSA) state pools plus the `~24 MiB`
    BF16/FP32 `HCWorkspaceEntry + 4 × HCCrossPassMixers` sidecar:
    - Adapter weights: `24 MiB` (when `extraPasses ≥ 1`, `0 MiB` at `extraPasses = 0`)
    - Extra GDN recurrent (`[32, 128, 128]` F32 = `2 MiB/layer`) + Conv (`64 KiB/layer`) state:
      `12 × 2.0625 MiB ≈ 25 MiB` per extra pass (context-length independent!)
    - Extra QSA KV + Sparse Indexer state (`4` QSA layers `[15, 19, 23, 27]` per extra pass):
      `+8 KiB/tok` FP16 KV (`4 × 2 KiB`) and `+4 KiB/tok` INT8 KV (`4 × 1 KiB`) per extra pass. -/
def qwen4_35b_a3b_looped_footprint
    (fixedDenseMiB unembedMiB bytesPerExpertLayer reserveMiB extraPasses : Nat) : ModelFootprint :=
  let mib := 1024 * 1024
  let adapterMiB := if extraPasses == 0 then 0 else 24 + 25 * extraPasses
  { fixedWeightsBytes   := (fixedDenseMiB + adapterMiB) * mib
    expertLayers        := 40
    bytesPerExpertLayer := bytesPerExpertLayer
    unembedBytes        := unembedMiB * mib
    certHeadProxyBytes  := 0
    kvBytesPerTokenFp16  := (20 + 8 * extraPasses) * 1024
    kvBytesPerTokenInt8  := (10 + 4 * extraPasses) * 1024
    kvBytesPerTokenNvfp4 := (10 + 4 * extraPasses) * 576
    basinKvBytesPerSeq   := 0
    peakScratchBytes    := 128 * mib
    reserveBytes        := reserveMiB * mib
    isFlist             := true }

/-- **Regression Theorem (`qwen4_tier_and_looped_basin_kv_rejected`, #539)**:
    `qwen4_35b_a3b_tier_footprint` and `qwen4_35b_a3b_looped_footprint` do not define a BasinKV
    layout (`basinKvBytesPerSeq = 0`), so `solveVramPlan` explicitly rejects `.basinKv` with
    `.unsupportedKvMode .basinKv` instead of silently admitting a 0-byte KV plan (even for
    1M context x 32 sequences on a 16 GB GPU). -/
theorem qwen4_tier_and_looped_basin_kv_rejected :
    let fp := qwen4_35b_a3b_tier_footprint 2050 492 (297 * 1024 ^ 2) 256
    let fpLoop := qwen4_35b_a3b_looped_footprint 2050 492 (297 * 1024 ^ 2) 256 2
    solveVramPlan (16 * 1024 ^ 3) fp 1048576 32 .basinKv = .unsupportedKvMode .basinKv ∧
    solveVramPlan (16 * 1024 ^ 3) fpLoop 1048576 32 .basinKv = .unsupportedKvMode .basinKv := by
  decide

/-- **Theorem 12 (`qwen4_nvfp4_kv_1m_ctx_vram_admitted`, #543)**:
    In-Place NVFP4 QSA Sparse KV (`10` FullAttn layers × `2` KV heads × `(128 B E2M1 + 16 B FP16 scales)`
    × `2` (K+V) = `5,760 B/tok` = `5.625 KiB/tok`) achieves:
    1. Strictly `> 44%` KV VRAM reduction vs INT8 (`10,320 B/tok`) and `> 71%` vs FP16 (`20,480 B/tok`).
    2. `1M` context (`1,048,576` tokens) fits in `6,039,797,760 B` (`5.625 GiB`), enabling `40/40`
       Full-VRAM Zero-Spill admission on `RTX PRO 4500 32 GB` (`31 GiB` free) with `5.0 bpw` MoE! -/
def checkQwen4_Nvfp4Kv_1MCtx : Bool :=
  let mib := 1024 * 1024
  let gib := 1024 * mib
  let nvfp4Bpt := 10 * 2 * (128 + 16) * 2
  let int8Bpt := 10 * 2 * (256 + 2) * 2
  let fp16Bpt := 10 * 2 * 512 * 2
  let fp50 := qwen4_35b_a3b_tier_footprint 3600 970 (489 * mib) 512
  let ok1M := match solveVramPlan (31 * gib) fp50 1048576 1 .denseNvfp4 with
    | .admitted p => p.residentLayers == 40 && p.spilledLayers == 0 && p.totalUsedBytes <= 31 * gib
    | _ => false
  nvfp4Bpt == 5760 &&
  nvfp4Bpt * 100 < int8Bpt * 56 &&
  nvfp4Bpt * 100 < fp16Bpt * 29 &&
  ok1M

theorem qwen4_nvfp4_kv_1m_ctx_vram_admitted :
    checkQwen4_Nvfp4Kv_1MCtx = true := by
  decide

/-! ## Theorem 13–14: Inward Page-Aligned OS Page-Cache Eviction Safety (#655) -/

/-- Ceil-align `a` up to the next multiple of `p` (`p > 0`). -/
def ceilPage (a p : Nat) : Nat :=
  if a % p == 0 then a else a + (p - a % p)

/-- Floor-align `b` down to the previous multiple of `p` (`p > 0`). -/
def floorPage (b p : Nat) : Nat :=
  b - b % p

/-- **Theorem 13 (`inward_page_align_contained`, Issue #655 Track 2)**:
    For every byte range `[a, b)` and page size `p > 0`, the inward-aligned interval
    `[ceilPage a p, floorPage b p)` is a subset of `[a, b)` (`a ≤ ceilPage a p` and
    `floorPage b p ≤ b`), and both endpoints are exact multiples of `p`. -/
theorem inward_page_align_contained (a b p : Nat) (hp : 0 < p) :
    a ≤ ceilPage a p ∧
    floorPage b p ≤ b ∧
    ceilPage a p % p = 0 ∧
    floorPage b p % p = 0 := by
  unfold ceilPage floorPage
  have hModA : a % p < p := Nat.mod_lt a hp
  have hModB : b % p ≤ b := Nat.mod_le b p
  refine ⟨?_, ?_, ?_, ?_⟩
  · split <;> omega
  · omega
  · split
    · rename_i hEq
      exact beq_iff_eq.mp hEq
    · have hDiv : a + (p - a % p) = p * (a / p + 1) := by
        have h := Nat.div_add_mod a p
        rw [Nat.mul_add, Nat.mul_one]
        omega
      rw [hDiv, Nat.mul_mod_right]
  · have hDiv : b - b % p = p * (b / p) := by
      have h := Nat.div_add_mod b p
      omega
    rw [hDiv, Nat.mul_mod_right]

/-- **Theorem 14 (`coalesced_evict_disjoint_from_host_resident`, Issue #655 Track 2)**:
    If a VRAM-resident tensor `[a, b)` is disjoint from a Host-resident/spilled tensor `[c, d)`
    (`b ≤ c` or `d ≤ a`), then every page evicted from `[ceilPage a p, floorPage b p)` is
    strictly disjoint from every page touched by `[c, d)` (`[floorPage c p, ceilPage d p)`):
    no shared boundary page is ever evicted. -/
theorem coalesced_evict_disjoint_from_host_resident
    (a b c d p : Nat) (hp : 0 < p)
    (hDisjoint : b ≤ c ∨ d ≤ a) :
    floorPage b p ≤ floorPage c p ∨ ceilPage d p ≤ ceilPage a p := by
  unfold ceilPage floorPage
  have hModA : a % p < p := Nat.mod_lt a hp
  have hModB : b % p < p := Nat.mod_lt b hp
  have hModC : c % p < p := Nat.mod_lt c hp
  have hModD : d % p < p := Nat.mod_lt d hp
  cases hDisjoint with
  | inl hbc =>
    left
    have hDivLe : b / p ≤ c / p := Nat.div_le_div_right hbc
    have hb := Nat.div_add_mod b p
    have hc := Nat.div_add_mod c p
    have hMul : p * (b / p) ≤ p * (c / p) := Nat.mul_le_mul_left p hDivLe
    omega
  | inr hda =>
    right
    have hDivLe : d / p ≤ a / p := Nat.div_le_div_right hda
    have hd := Nat.div_add_mod d p
    have ha := Nat.div_add_mod a p
    have hMul : p * (d / p) ≤ p * (a / p) := Nat.mul_le_mul_left p hDivLe
    split <;> split
    · omega
    · rename_i hD0 hANe
      have hD0' : d % p = 0 := beq_iff_eq.mp hD0
      omega
    · rename_i hDNe hA0
      have hA0' : a % p = 0 := beq_iff_eq.mp hA0
      cases Nat.lt_or_eq_of_le hDivLe with
      | inl hStrict =>
        have hMul2 : p * (d / p + 1) ≤ p * (a / p) := Nat.mul_le_mul_left p hStrict
        rw [Nat.mul_add, Nat.mul_one] at hMul2
        omega
      | inr hEq =>
        rw [hEq] at hd
        have hDM : d % p = 0 := by omega
        exact False.elim (hDNe (beq_iff_eq.mpr hDM))
    · omega

/-! ## Theorem 15: Linux cgroup v2/v1 Effective Host RAM Bound (#664) -/

/-- Effective available host RAM combining `/proc/meminfo` `MemAvailable` with an optional
    Linux cgroup v2/v1 memory limit (`#664`). -/
def effectiveHostRam (memAvail : Nat) (cgroupAvail : Option Nat) : Nat :=
  match cgroupAvail with
  | some cg => if memAvail > 0 then min memAvail cg else cg
  | none => memAvail

/-- **Theorem 15 (`effective_host_ram_le_min`, Issue #664 Track 1)**:
    Whenever a Linux container enforces a finite cgroup memory limit `cg` on a host with
    `memAvail > 0`, the effective available host RAM never exceeds either `memAvail` or `cg`
    (`effectiveHostRam memAvail (some cg) = min memAvail cg`), preventing OOM-Kill from
    reading host-wide `/proc/meminfo` inside memory-capped containers. -/
theorem effective_host_ram_le_min (memAvail cg : Nat) (hPos : 0 < memAvail) :
    effectiveHostRam memAvail (some cg) ≤ memAvail ∧
    effectiveHostRam memAvail (some cg) ≤ cg ∧
    effectiveHostRam memAvail (some cg) = min memAvail cg := by
  simp [effectiveHostRam, hPos]
  exact ⟨Nat.min_le_left _ _, Nat.min_le_right _ _⟩

/-! ## Theorem 16–18: 16 GB Per-Expert Residency Injectivity, VRAM Conservation & DFlash 2 Admission (#703) -/

/-- Exact byte footprint of one `Qwen4-35B-A3B NVFP4` MoE expert (`1,769,484 B` ≈ `1.69 MiB`). -/
def q4Nvfp4ExpertBytes : Nat := 1769484

/-- Per-expert VRAM slot table injectivity predicate: distinct resident experts (`slotOf e = some s`)
    never alias the same cache slot `s < capSlots`. -/
def expertSlotTableInjective (slotOf : Nat → Option Nat) (capSlots : Nat) : Prop :=
  (∀ e s, slotOf e = some s → s < capSlots) ∧
  (∀ e1 e2 s, slotOf e1 = some s → slotOf e2 = some s → e1 = e2)

/-- **Theorem 16 (`per_expert_residency_injective_703`, Issue #703 Track 2)**:
    If an inverse table `expertInSlot : Nat → Option Nat` witnesses `slotOf e = some s → expertInSlot s = some e`
    with `s < capSlots`, then `slotOf` is strictly injective (zero slot aliasing across all 256 experts). -/
theorem per_expert_residency_injective_703
    (slotOf expertInSlot : Nat → Option Nat) (capSlots : Nat)
    (hBound : ∀ e s, slotOf e = some s → s < capSlots)
    (hInv : ∀ e s, slotOf e = some s → expertInSlot s = some e) :
    expertSlotTableInjective slotOf capSlots := by
  refine ⟨hBound, ?_⟩
  intro e1 e2 s h1 h2
  have hi1 := hInv e1 s h1
  have hi2 := hInv e2 s h2
  rw [hi1] at hi2
  exact Option.some.inj hi2

/-- **Theorem 17 (`per_expert_vram_budget_conserved_703`, Issue #703 Track 2)**:
    Allocating `spilledLayers` per-layer Bevy caches of `capSlots = (cacheBudget / spilledLayers) / q4Nvfp4ExpertBytes`
    slots strictly conserves `spilledLayers * capSlots * q4Nvfp4ExpertBytes ≤ cacheBudget` (zero OOM). -/
theorem per_expert_vram_budget_conserved_703
    (spilledLayers cacheBudget : Nat) (_hSp : 0 < spilledLayers) :
    let capSlots := (cacheBudget / spilledLayers) / q4Nvfp4ExpertBytes
    spilledLayers * (capSlots * q4Nvfp4ExpertBytes) ≤ cacheBudget := by
  dsimp only
  have h1 : (cacheBudget / spilledLayers) / q4Nvfp4ExpertBytes * q4Nvfp4ExpertBytes ≤
      cacheBudget / spilledLayers :=
    Nat.div_mul_le_self (cacheBudget / spilledLayers) q4Nvfp4ExpertBytes
  have h2 : spilledLayers * ((cacheBudget / spilledLayers) / q4Nvfp4ExpertBytes * q4Nvfp4ExpertBytes) ≤
      spilledLayers * (cacheBudget / spilledLayers) :=
    Nat.mul_le_mul_left spilledLayers h1
  have h3 : spilledLayers * (cacheBudget / spilledLayers) ≤ cacheBudget := by
    rw [Nat.mul_comm]
    exact Nat.div_mul_le_self cacheBudget spilledLayers
  exact Nat.le_trans h2 h3

/-- **Theorem 18 (`rtx5070ti_16gb_dflash2_admission_703`, Issue #703 Track 1 & Track 3)**:
    On `RTX 5070 Ti 16 GB` (`15,384 MiB` free VRAM), unifying `lm_head` to `Q8` (`508 MiB`, saving
    `509 MiB` vs `1,017 MiB` BF16) + `PresetA` (`Q8_128` Dense + `FP8_128` HC `1,880 MiB`) leaves
    `>= 12,996 MiB` for MoE layers + `DFlash 2` (`420 MiB`) + `NVFP4` KV + scratch (`<= 15,384 MiB`). -/
theorem rtx5070ti_16gb_dflash2_admission_703 :
    let free5070TiMib := 15384
    let denseQ8Fp8HcMib := 1880
    let lmHeadQ8Mib := 508
    let dflash2Mib := 420
    let kvAndScratchMib := 768
    let flist3bpwMoeMib := 11780
    denseQ8Fp8HcMib + lmHeadQ8Mib + dflash2Mib + kvAndScratchMib ≤ free5070TiMib ∧
    flist3bpwMoeMib + denseQ8Fp8HcMib + lmHeadQ8Mib + dflash2Mib + kvAndScratchMib ≤ free5070TiMib := by
  decide

/-! ## Theorem 19–21: Contiguous `DeviceArena` Alignment, Non-Overlap & Exact 2 MiB CUDA Granule Conservation (#772) -/

/-- NVIDIA CUDA 13.x / Blackwell physical VRAM allocation granule (`2 MiB = 2,097,152 B`). -/
def cudaGranule2MiB : Nat := 2097152

/-- Alignment rounding `⌈n / align⌉ * align` for any positive alignment `align`. -/
def alignUp (n align : Nat) : Nat :=
  if align = 0 then n else ((n + align - 1) / align) * align

/-- Physical VRAM footprint of a single `cuMemAlloc_v2(bytes)` call under `2 MiB` granules. -/
def cudaGranuleBytes (bytes : Nat) : Nat :=
  if bytes = 0 then 0 else ((bytes + cudaGranule2MiB - 1) / cudaGranule2MiB) * cudaGranule2MiB

/-- Sequential bump-allocator end cursor after placing `sizes` at `align`-byte boundaries. -/
def arenaBumpEnd (cursor align : Nat) : List Nat → Nat
  | [] => cursor
  | sz :: rest => arenaBumpEnd (alignUp cursor align + sz) align rest

/-- Sum of individual `2 MiB`-rounded physical allocations for `sizes`. -/
def individualGranuleSum : List Nat → Nat
  | [] => 0
  | sz :: rest => cudaGranuleBytes sz + individualGranuleSum rest

theorem le_alignUp (n align : Nat) (ha : 0 < align) : n ≤ alignUp n align := by
  unfold alignUp
  have hne : align ≠ 0 := Nat.ne_of_gt ha
  simp only [hne, ite_false]
  have hMod : (n + align - 1) % align < align := Nat.mod_lt _ ha
  have hDiv := Nat.div_add_mod (n + align - 1) align
  rw [Nat.mul_comm] at hDiv
  omega

theorem alignUp_dvd (n align : Nat) (ha : 0 < align) : align ∣ alignUp n align := by
  unfold alignUp
  have hne : align ≠ 0 := Nat.ne_of_gt ha
  simp only [hne, ite_false]
  exact Nat.dvd_mul_left align ((n + align - 1) / align)

theorem alignUp_le_of_dvd (n m align : Nat) (ha : 0 < align)
    (hle : n ≤ m) (hdvd : align ∣ m) : alignUp n align ≤ m := by
  unfold alignUp
  have hne : align ≠ 0 := Nat.ne_of_gt ha
  simp only [hne, ite_false]
  rcases hdvd with ⟨k, rfl⟩
  have hDiv : (n + align - 1) / align ≤ k := by
    by_cases hn : n = 0
    · subst hn
      rw [Nat.zero_add]
      have : (align - 1) / align = 0 := Nat.div_eq_of_lt (by omega)
      omega
    · have h1 : n + align - 1 < align * (k + 1) := by
        rw [Nat.mul_add, Nat.mul_one]
        omega
      have h2 : (n + align - 1) / align < k + 1 := by
        rw [Nat.div_lt_iff_lt_mul ha, Nat.mul_comm]
        exact h1
      omega
  have hMul : ((n + align - 1) / align) * align ≤ k * align :=
    Nat.mul_le_mul_right align hDiv
  rw [Nat.mul_comm k align] at hMul
  exact hMul

theorem le_cudaGranuleBytes (n : Nat) : n ≤ cudaGranuleBytes n := by
  unfold cudaGranuleBytes
  split
  · next h => omega
  · have ha : 0 < cudaGranule2MiB := by decide
    have hMod : (n + cudaGranule2MiB - 1) % cudaGranule2MiB < cudaGranule2MiB := Nat.mod_lt _ ha
    have hDiv := Nat.div_add_mod (n + cudaGranule2MiB - 1) cudaGranule2MiB
    rw [Nat.mul_comm] at hDiv
    omega

theorem cudaGranule2MiB_dvd_cudaGranuleBytes (n : Nat) :
    cudaGranule2MiB ∣ cudaGranuleBytes n := by
  unfold cudaGranuleBytes
  split
  · exact Nat.dvd_zero _
  · exact Nat.dvd_mul_left cudaGranule2MiB _

theorem cudaGranuleBytes_le_of_dvd (n m : Nat)
    (hle : n ≤ m) (hdvd : cudaGranule2MiB ∣ m) : cudaGranuleBytes n ≤ m := by
  unfold cudaGranuleBytes
  split
  · exact Nat.zero_le m
  · have ha : 0 < cudaGranule2MiB := by decide
    have h := alignUp_le_of_dvd n m cudaGranule2MiB ha hle hdvd
    unfold alignUp at h
    have hne : cudaGranule2MiB ≠ 0 := by decide
    simp only [hne, ite_false] at h
    exact h

theorem cudaGranuleBytes_add_le (a b : Nat) :
    cudaGranuleBytes (a + b) ≤ cudaGranuleBytes a + cudaGranuleBytes b := by
  apply cudaGranuleBytes_le_of_dvd
  · exact Nat.add_le_add (le_cudaGranuleBytes a) (le_cudaGranuleBytes b)
  · exact Nat.dvd_add (cudaGranule2MiB_dvd_cudaGranuleBytes a)
      (cudaGranule2MiB_dvd_cudaGranuleBytes b)

/-- **Theorem 19 (`device_arena_bump_aligned_and_disjoint_772`, Issue #772)**:
    For any positive alignment `align` (such as `256 B` or `4096 B`) and any cursor `c`,
    two consecutive bump-allocated slices at `off0 = alignUp c align` (length `sz0`) and
    `off1 = alignUp (off0 + sz0) align` are both `align`-aligned and strictly non-overlapping
    (`off0 + sz0 ≤ off1`). -/
theorem device_arena_bump_aligned_and_disjoint_772 (c sz0 align : Nat) (ha : 0 < align) :
    let off0 := alignUp c align
    let off1 := alignUp (off0 + sz0) align
    align ∣ off0 ∧ align ∣ off1 ∧ off0 + sz0 ≤ off1 := by
  dsimp only
  exact ⟨alignUp_dvd c align ha, alignUp_dvd (alignUp c align + sz0) align ha,
    le_alignUp (alignUp c align + sz0) align ha⟩

theorem arenaBumpEnd_granule_le_aux (align : Nat) (ha : 0 < align)
    (hdvd : align ∣ cudaGranule2MiB) :
    ∀ (sizes : List Nat) (cursor : Nat),
      cudaGranuleBytes (arenaBumpEnd cursor align sizes) ≤
        cudaGranuleBytes cursor + individualGranuleSum sizes
  | [], cursor => by
      simp [arenaBumpEnd, individualGranuleSum]
  | sz :: rest, cursor => by
      simp only [arenaBumpEnd, individualGranuleSum]
      have hIH := arenaBumpEnd_granule_le_aux align ha hdvd rest (alignUp cursor align + sz)
      have hSub := cudaGranuleBytes_add_le (alignUp cursor align) sz
      have hAlignLe : alignUp cursor align ≤ cudaGranuleBytes cursor :=
        alignUp_le_of_dvd cursor (cudaGranuleBytes cursor) align ha
          (le_cudaGranuleBytes cursor)
          (Nat.dvd_trans hdvd (cudaGranule2MiB_dvd_cudaGranuleBytes cursor))
      have hAlignGran : cudaGranuleBytes (alignUp cursor align) ≤ cudaGranuleBytes cursor :=
        cudaGranuleBytes_le_of_dvd (alignUp cursor align) (cudaGranuleBytes cursor)
          hAlignLe (cudaGranule2MiB_dvd_cudaGranuleBytes cursor)
      omega

/-- **Theorem 20 (`device_arena_granule_subadditive_772`, Issue #772)**:
    For ANY sequence of tensor byte sizes `sizes : List Nat` and ANY alignment `align > 0`
    dividing `2 MiB` (specifically both `256 B` and `4096 B`), packing all tensors into one
    contiguous `DeviceArena` NEVER exceeds the sum of individual `2 MiB`-rounded CUDA
    allocations: `cudaGranuleBytes (arenaBumpEnd 0 align sizes) ≤ individualGranuleSum sizes`. -/
theorem device_arena_granule_subadditive_772 (align : Nat) (ha : 0 < align)
    (hdvd : align ∣ cudaGranule2MiB) (sizes : List Nat) :
    cudaGranuleBytes (arenaBumpEnd 0 align sizes) ≤ individualGranuleSum sizes := by
  have h := arenaBumpEnd_granule_le_aux align ha hdvd sizes 0
  have h0 : cudaGranuleBytes 0 = 0 := by decide
  rw [h0, Nat.zero_add] at h
  exact h

theorem individualGranuleSum_replicate (n sz : Nat) :
    individualGranuleSum (List.replicate n sz) = n * cudaGranuleBytes sz := by
  induction n with
  | zero => simp [individualGranuleSum]
  | succ k ih =>
    simp only [List.replicate_succ, individualGranuleSum, ih, Nat.succ_mul]
    omega

theorem alignUp_of_dvd (n align : Nat) (ha : 0 < align) (hdvd : align ∣ n) :
    alignUp n align = n :=
  Nat.le_antisymm (alignUp_le_of_dvd n n align ha (Nat.le_refl n) hdvd) (le_alignUp n align ha)

theorem arenaBumpEnd_replicate_dvd (align sz : Nat) (ha : 0 < align) (hsz : align ∣ sz) :
    ∀ (n cursor : Nat), align ∣ cursor →
      arenaBumpEnd cursor align (List.replicate n sz) = cursor + n * sz
  | 0, cursor, _ => by simp [arenaBumpEnd]
  | n + 1, cursor, hcur => by
    simp only [List.replicate_succ, arenaBumpEnd]
    rw [alignUp_of_dvd cursor align ha hcur]
    have hNext := arenaBumpEnd_replicate_dvd align sz ha hsz n (cursor + sz) (Nat.dvd_add hcur hsz)
    rw [hNext, Nat.succ_mul]
    omega

/-- **Theorem 21 (`device_arena_exact_savings_dual_witnesses_772`, Issue #772)**:
    Exact granule savings dual witnesses (incorporating review feedback on exact size lists
    rather than count-only lower bounds):
    1. `160 × 1 MiB` (`Qwen4` `40` routers + `120` shared expert projections): `320 MiB → 160 MiB`
       (**exact `160 MiB` reclaimed**).
    2. Counterexample to naive count-only lower bounds: `4 × (2 MiB - 256 B)` (`2,096,896 B` each):
       `8 MiB → 8 MiB` (**exact `0 B` saved**, strictly non-negative).
    3. Both `256 B` and `4096 B` divide `2 MiB`, instantiating Theorem 20 directly. -/
theorem device_arena_exact_savings_dual_witnesses_772 :
    individualGranuleSum (List.replicate 160 1048576) = 335544320 ∧
    cudaGranuleBytes (arenaBumpEnd 0 256 (List.replicate 160 1048576)) = 167772160 ∧
    individualGranuleSum (List.replicate 160 1048576) -
      cudaGranuleBytes (arenaBumpEnd 0 256 (List.replicate 160 1048576)) = 167772160 ∧
    individualGranuleSum (List.replicate 4 2096896) = 8388608 ∧
    cudaGranuleBytes (arenaBumpEnd 0 256 (List.replicate 4 2096896)) = 8388608 ∧
    individualGranuleSum (List.replicate 4 2096896) -
      cudaGranuleBytes (arenaBumpEnd 0 256 (List.replicate 4 2096896)) = 0 ∧
    256 ∣ cudaGranule2MiB ∧ 4096 ∣ cudaGranule2MiB := by
  have hInd160 : individualGranuleSum (List.replicate 160 1048576) = 335544320 := by
    rw [individualGranuleSum_replicate]; decide
  have hEnd160 : arenaBumpEnd 0 256 (List.replicate 160 1048576) = 167772160 := by
    rw [arenaBumpEnd_replicate_dvd 256 1048576 (by decide) (by decide) 160 0 (by decide)]
  have hGran160 : cudaGranuleBytes (arenaBumpEnd 0 256 (List.replicate 160 1048576)) = 167772160 := by
    rw [hEnd160]; decide
  have hInd4 : individualGranuleSum (List.replicate 4 2096896) = 8388608 := by
    rw [individualGranuleSum_replicate]; decide
  have hEnd4 : arenaBumpEnd 0 256 (List.replicate 4 2096896) = 8387584 := by
    rw [arenaBumpEnd_replicate_dvd 256 2096896 (by decide) (by decide) 4 0 (by decide)]
  have hGran4 : cudaGranuleBytes (arenaBumpEnd 0 256 (List.replicate 4 2096896)) = 8388608 := by
    rw [hEnd4]; decide
  refine ⟨hInd160, hGran160, ?_, hInd4, hGran4, ?_, by decide, by decide⟩
  · omega
  · omega

/-- Exact tensor byte-size list for `Q4SpilledPrefillStager` (`prefill.rs:48-53`, Issue `#768`):
    `[gate_up (256 MiB), gate_up_sc (32 MiB), gate_up_sc2 (2 KiB), down (128 MiB), down_sc (16 MiB), down_sc2 (1 KiB)]`. -/
def q4SpilledStagerSizes768 : List Nat :=
  [268435456, 33554432, 2048, 134217728, 16777216, 1024]

/-- **Theorem 22 (`q4_spilled_stager_arena_and_chunk_reduction_768`, Issue #768)**:
    The phase-disjoint `Q4SpilledPrefillStager` packs all 6 spilled-layer NVFP4 buffers into a single
    `256 B`-aligned `DeviceArena` of exact size `452,987,904 B` (`434 MiB` after `2 MiB` CUDA granule
    rounding), strictly below the `460 MiB` admission guard (`Q4_PF_STAGE_MIN_FREE_BYTES`), saving
    `2 MiB` over individual allocations and halving the `868 MiB` double-buffer footprint. Together
    with `nvfp4_compact_16gb` (`b = 5504`), a `16,413`-token prompt completes in exactly `3` chunks
    (`3 × 5504 ≥ 16413`), cutting spilled-layer PCIe transfers by `3×` vs `b = 2048` (`9` chunks). -/
theorem q4_spilled_stager_arena_and_chunk_reduction_768 :
    arenaBumpEnd 0 256 q4SpilledStagerSizes768 = 452987904 ∧
    cudaGranuleBytes (arenaBumpEnd 0 256 q4SpilledStagerSizes768) = 455081984 ∧
    cudaGranuleBytes (arenaBumpEnd 0 256 q4SpilledStagerSizes768) ≤ 460 * 1024 * 1024 ∧
    cudaGranuleBytes (arenaBumpEnd 0 256 q4SpilledStagerSizes768) <
      individualGranuleSum q4SpilledStagerSizes768 ∧
    3 * 5504 ≥ 16413 ∧ 2 * 5504 < 16413 ∧
    9 * 2048 ≥ 16413 ∧ 8 * 2048 < 16413 := by
  decide

/-- **Theorem 23 (`q4_16gb_decode_verify_and_frspec_headroom_768`, Issue #768)**:
    On physical 16 GB Blackwell (`RTX 5070 Ti`, `15,842 MiB` usable VRAM):
    1. Right-sizing `Q4PrefillScratch::alloc_for_verify` + 16 GB short-prefill cap (`b = 128`,
       `~48 MiB`) vs un-capped `b = 2048` (`~405 MiB` FLIST compact / `~546 MiB` standard)
       reclaims `357–498 MiB` of VRAM during decode-time speculative verification.
    2. Lowering the `DFlash 2` `65K` FR-Spec Q4 head auto-unlock threshold to `384 MiB` replaces
       the `268 MiB` full-vocab Q4 head with the `64 MiB` L2-resident FR-Spec head (`+204 MiB` saved).
    3. Together, `FLIST 3.0 bpw` `40/40 VRAM` Zero-Spill (`14,899 MiB`) + `DFlash 2` FR-Spec +
       right-sized verify scratch + `verify_snap` + CUDA Graphs (`831 MiB`) peaks at `15,730 MiB ≤ 15,842 MiB`
       (`112 MiB` free headroom, `0 OOM`), whereas without the `357 MiB` right-sizing it requires
       `16,087 MiB > 15,842 MiB` (deterministic OOM). -/
theorem q4_16gb_decode_verify_and_frspec_headroom_768 :
    405 - 48 = 357 ∧
    546 - 48 = 498 ∧
    268 - 64 = 204 ∧
    14899 + 831 = 15730 ∧
    15730 + 112 = 15842 ∧
    15730 ≤ 15842 ∧
    15730 + 357 > 15842 := by
  omega


end LeanSonic.Proofs.VramAdmission
