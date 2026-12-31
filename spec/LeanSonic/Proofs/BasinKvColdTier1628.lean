/-
  Issue `#1628`: BasinKV Opt-In NVMe Cold Tier + Layer-Ahead `L=1..2` Prefetcher
  ==============================================================================
  Clean-room Lean 4 formalization (`0 sorry`, `0` custom axioms):

  Models an opt-in NVMe cold storage tier (`--basin-kv-tier nvme`, default OFF = `HostRam`)
  for `BasinKV` with `L`-layer-ahead sparse block prefetching (`L ∈ {0, 1, 2}`) and
  synchronous fallback:
  1. `basin_cold_default_tier_inert_1628`: Default `tier = 0` (`HostRam`) disables NVMe
     offload, keeps `0-ULP` Host RAM path untouched.
  2. `basin_cold_ring_disjoint_1628`: For `L ≤ 2` and any two distinct layers `l1 < l2 ≤ l1 + L`
     in the active lookahead window, staging ring slots `l1 % (L + 1) ≠ l2 % (L + 1)`
     (zero active-slot aliasing).
  3. `basin_cold_prefetch_or_fallback_sound_1628`: Materializing any required block list with
     a sound prefetch map plus synchronous NVMe fallback returns the exact same payloads as
     pure synchronous reads (`prefetched ⊇ required ∨ sync_fallback → exact_sync_parity`),
     and incurs `0` synchronous fallbacks whenever `prefetched ⊇ required`.
  4. `basin_cold_block_alignment_and_disjoint_1628`: 4 KiB-aligned (`O_DIRECT`) block stride
     covers `payloadBytes`, is divisible by `4096`, and assigns strictly non-overlapping byte
     intervals `[b * stride, (b + 1) * stride)` to distinct blocks (block capacity conservation).
  5. `basin_cold_host_ram_bounded_1628`: Resident Host RAM block budget under `NvmeCold`
     is strictly bounded by `ramCacheCap + (L + 1) * sparseBlocks`, O(1) independent of
     total context length `totalBlocks`.
-/

import LeanSonic.Core.HardwareAxioms
import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.BasinKvColdTier1628

open LeanSonic.Core.HardwareAxioms
open LeanSonic.Core.LowRustIR

/-- Canonical 4 KiB NVMe `O_DIRECT` alignment constant (`#1628`). -/
def basinColdAlign4k1628 : Nat := 4096

/-- Maximum supported layer-ahead prefetch depth `L ∈ {0, 1, 2}` (`#1628`). -/
def basinColdMaxLookahead1628 : Nat := 2

/-- Closed tier discriminator (`0 = HostRam` default, `1 = NvmeCold` opt-in). -/
def basinColdTierIsNvme1628 (tier : Nat) : Bool :=
  decide (tier = 1)

/-- Clamp requested layer-ahead depth `L` to `[0, 2]`. -/
def basinColdClampLookahead1628 (lookahead : Nat) : Nat :=
  Nat.min lookahead basinColdMaxLookahead1628

/-- Staging ring slot count `L + 1` for clamped lookahead `L ∈ {0, 1, 2}`. -/
def basinColdRingSlots1628 (lookahead : Nat) : Nat :=
  satAdd64 (basinColdClampLookahead1628 lookahead) 1

/-- Disjoint staging ring slot index `layerIdx % max(ringSlots, 1)`. -/
def basinColdRingSlot1628 (layerIdx ringSlots : Nat) : Nat :=
  layerIdx % Nat.max ringSlots 1

/-- 4 KiB-aligned NVMe block record stride (`((bytes + 4095) / 4096) * 4096`). -/
def basinColdAlignUp4k1628 (bytes : Nat) : Nat :=
  satMul64 ((satAdd64 bytes 4095) / 4096) 4096

/-- Exact NVMe file byte offset for block `blockIdx` (`blockIdx * recordStride`). -/
def basinColdBlockOffset1628 (blockIdx recordStride : Nat) : Nat :=
  satMul64 blockIdx recordStride

/-- Layer-ahead target layer index (`cur + L` if `< totalLayers`, else sentinel `totalLayers`). -/
def basinColdPrefetchTarget1628 (curLayer lookahead totalLayers : Nat) : Nat :=
  let clamped := basinColdClampLookahead1628 lookahead
  let target := satAdd64 curLayer clamped
  if target < totalLayers then target else totalLayers

/-- Bounded Host RAM block cache capacity `budgetBytes / max(blockBytes, 1)`. -/
def basinColdRamCacheCap1628 (budgetBytes blockBytes : Nat) : Nat :=
  budgetBytes / Nat.max blockBytes 1

/-- Fetch a single block from a prefetch cache, falling back synchronously to `store b` on miss. -/
def fetchBlockWithFallback1628 (store : Nat → Nat) (prefetched : Nat → Option Nat) (b : Nat) : Nat :=
  match prefetched b with
  | some v => v
  | none => store b

/-- Count synchronous NVMe fallback reads required for `req`. -/
def syncFallbackCount1628 (prefetched : Nat → Option Nat) : List Nat → Nat
  | [] => 0
  | b :: bs =>
    (match prefetched b with | some _ => 0 | none => 1) + syncFallbackCount1628 prefetched bs

/-- Soundness predicate for prefetched block payloads: every cached entry matches `store`. -/
def prefetchMapSound1628 (store : Nat → Nat) (prefetched : Nat → Option Nat) : Prop :=
  ∀ b v, prefetched b = some v → v = store b

/-- **Theorem 1 (`basin_cold_default_tier_inert_1628`)**:
    Default tier `0` (`HostRam`) never enables the NVMe cold tier, and `lookahead = 0`
    selects `1` synchronous slot with target equal to `curLayer` (when in bounds). -/
theorem basin_cold_default_tier_inert_1628 (curLayer totalLayers : Nat) (hLt : curLayer < totalLayers)
    (hU64 : curLayer ≤ u64MaxNat) :
    basinColdTierIsNvme1628 0 = false ∧
    basinColdTierIsNvme1628 1 = true ∧
    basinColdRingSlots1628 0 = 1 ∧
    basinColdPrefetchTarget1628 curLayer 0 totalLayers = curLayer := by
  unfold basinColdTierIsNvme1628 basinColdRingSlots1628 basinColdPrefetchTarget1628
    basinColdClampLookahead1628 basinColdMaxLookahead1628 satAdd64 u64MaxNat at *
  refine ⟨by decide, by decide, by decide, ?_⟩
  dsimp only
  have hMin0 : Nat.min 0 2 = 0 := by decide
  have hMinCur : Nat.min 18446744073709551615 curLayer = curLayer := Nat.min_eq_right hU64
  rw [hMin0, Nat.add_zero, hMinCur]
  simp [hLt]

/-- **Theorem 2 (`basin_cold_ring_disjoint_1628`)**:
    For any lookahead `L` and any two distinct layers `l1 < l2 ≤ l1 + clamped(L)` in the
    in-flight prefetch window, their staging ring slots are strictly distinct (`0` aliasing). -/
theorem basin_cold_ring_disjoint_1628 (lookahead l1 l2 : Nat)
    (hLt : l1 < l2) (hWin : l2 ≤ l1 + basinColdClampLookahead1628 lookahead) :
    basinColdRingSlot1628 l1 (basinColdRingSlots1628 lookahead) ≠
    basinColdRingSlot1628 l2 (basinColdRingSlots1628 lookahead) := by
  unfold basinColdRingSlot1628 basinColdRingSlots1628 basinColdClampLookahead1628
    basinColdMaxLookahead1628 satAdd64 u64MaxNat at *
  have hL : Nat.min lookahead 2 ≤ 2 := Nat.min_le_right _ _
  have hMin : Nat.min 18446744073709551615 (Nat.min lookahead 2 + 1) = Nat.min lookahead 2 + 1 :=
    Nat.min_eq_right (by omega)
  have hMax : Nat.max (Nat.min lookahead 2 + 1) 1 = Nat.min lookahead 2 + 1 :=
    Nat.max_eq_left (by omega)
  rw [hMin, hMax]
  generalize hLeq : Nat.min lookahead 2 = L at hWin hL ⊢
  intro hEq
  have hDiffLt : l2 - l1 < L + 1 := by omega
  have hMod : l2 = l1 + (l2 - l1) := by omega
  rw [hMod, Nat.add_mod] at hEq
  have hDMod : (l2 - l1) % (L + 1) = l2 - l1 := Nat.mod_eq_of_lt hDiffLt
  rw [hDMod] at hEq
  have h1Lt : l1 % (L + 1) < L + 1 := Nat.mod_lt _ (by omega)
  by_cases hSum : l1 % (L + 1) + (l2 - l1) < L + 1
  · rw [Nat.mod_eq_of_lt hSum] at hEq
    omega
  · have hSub : l1 % (L + 1) + (l2 - l1) - (L + 1) < L + 1 := by omega
    have hModWrap : (l1 % (L + 1) + (l2 - l1)) % (L + 1) =
        l1 % (L + 1) + (l2 - l1) - (L + 1) := by
      rw [Nat.mod_eq_sub_mod (by omega)]
      exact Nat.mod_eq_of_lt hSub
    rw [hModWrap] at hEq
    omega

/-- **Theorem 3 (`basin_cold_prefetch_or_fallback_sound_1628`)**:
    For ANY required block list `req` and ANY sound prefetch map `prefetched`,
    materializing via prefetch-with-sync-fallback equals pure synchronous reads (`0-ULP` parity),
    and whenever `prefetched` covers every block in `req` (`prefetched ⊇ req`), the number of
    synchronous NVMe fallbacks is `0`. -/
theorem basin_cold_prefetch_or_fallback_sound_1628
    (store : Nat → Nat) (prefetched : Nat → Option Nat) (req : List Nat)
    (hSound : prefetchMapSound1628 store prefetched) :
    req.map (fetchBlockWithFallback1628 store prefetched) = req.map store ∧
    ((∀ b ∈ req, prefetched b = some (store b)) → syncFallbackCount1628 prefetched req = 0) := by
  induction req with
  | nil =>
    exact ⟨rfl, fun _ => rfl⟩
  | cons b bs ih =>
    rcases ih with ⟨hMap, hZero⟩
    have hHead : fetchBlockWithFallback1628 store prefetched b = store b := by
      unfold fetchBlockWithFallback1628
      cases hP : prefetched b with
      | none => rfl
      | some v => exact hSound b v hP
    refine ⟨by simp [hHead, hMap], ?_⟩
    intro hCover
    have hB : prefetched b = some (store b) := hCover b (by simp)
    have hBs : ∀ x ∈ bs, prefetched x = some (store x) := fun x hx => hCover x (by simp [hx])
    simp [syncFallbackCount1628, hB, hZero hBs]

/-- **Theorem 4 (`basin_cold_block_alignment_and_disjoint_1628`)**:
    For any block payload size `payloadBytes` within realistic bounds (`payloadBytes + 4095 ≤ u64MaxNat`)
    and `0 < payloadBytes`, the 4 KiB-aligned record stride covers `payloadBytes`, is divisible by
    `4096`, and assigns strictly non-overlapping NVMe file intervals to distinct blocks `b1 < b2`. -/
theorem basin_cold_block_alignment_and_disjoint_1628
    (payloadBytes b1 b2 : Nat)
    (_hPos : 0 < payloadBytes)
    (hBound : (b2 + 1) * (((payloadBytes + 4095) / 4096) * 4096) ≤ u64MaxNat)
    (hLt : b1 < b2) :
    let stride := basinColdAlignUp4k1628 payloadBytes
    payloadBytes ≤ stride ∧
    stride % 4096 = 0 ∧
    basinColdBlockOffset1628 b1 stride + stride ≤ basinColdBlockOffset1628 b2 stride := by
  unfold basinColdAlignUp4k1628 basinColdBlockOffset1628 satAdd64 satMul64 u64MaxNat at *
  dsimp only
  have hAddFits : payloadBytes + 4095 ≤ 18446744073709551615 := by
    have h1 : payloadBytes ≤ ((payloadBytes + 4095) / 4096) * 4096 := by omega
    have h2 : 1 * (((payloadBytes + 4095) / 4096) * 4096) ≤
        (b2 + 1) * (((payloadBytes + 4095) / 4096) * 4096) := Nat.mul_le_mul_right _ (by omega)
    omega
  have hMinAdd : Nat.min 18446744073709551615 (payloadBytes + 4095) = payloadBytes + 4095 :=
    Nat.min_eq_right hAddFits
  rw [hMinAdd]
  have hStrideFits : ((payloadBytes + 4095) / 4096) * 4096 ≤ 18446744073709551615 := by
    have h2 : 1 * (((payloadBytes + 4095) / 4096) * 4096) ≤
        (b2 + 1) * (((payloadBytes + 4095) / 4096) * 4096) := Nat.mul_le_mul_right _ (by omega)
    omega
  have hMinStride : Nat.min 18446744073709551615 (((payloadBytes + 4095) / 4096) * 4096) =
      ((payloadBytes + 4095) / 4096) * 4096 := Nat.min_eq_right hStrideFits
  rw [hMinStride]
  have hB1Fits : Nat.min 18446744073709551615 (b1 * (((payloadBytes + 4095) / 4096) * 4096)) =
      b1 * (((payloadBytes + 4095) / 4096) * 4096) :=
    Nat.min_eq_right (Nat.le_trans (Nat.mul_le_mul_right _ (by omega)) hBound)
  have hB2Fits : Nat.min 18446744073709551615 (b2 * (((payloadBytes + 4095) / 4096) * 4096)) =
      b2 * (((payloadBytes + 4095) / 4096) * 4096) :=
    Nat.min_eq_right (Nat.le_trans (Nat.mul_le_mul_right _ (by omega)) hBound)
  rw [hB1Fits, hB2Fits]
  refine ⟨by omega, Nat.mul_mod_left _ 4096, ?_⟩
  have hStep : b1 * (((payloadBytes + 4095) / 4096) * 4096) +
      ((payloadBytes + 4095) / 4096) * 4096 =
      (b1 + 1) * (((payloadBytes + 4095) / 4096) * 4096) := by
    rw [Nat.succ_mul]
  rw [hStep]
  exact Nat.mul_le_mul_right _ (by omega)

/-- **Theorem 5 (`basin_cold_host_ram_bounded_1628`)**:
    Resident Host RAM block bytes in `NvmeCold` mode (hot RAM cache + `(L + 1)` staging ring slots)
    are strictly `O(1)` bounded by `ramBudgetBytes + (L + 1) * sparseBlocks * blockBytes`,
    completely independent of logical context length `totalBlocks`. -/
theorem basin_cold_host_ram_bounded_1628
    (ramBudgetBytes blockBytes lookahead sparseBlocks _totalBlocks : Nat)
    (hBlkPos : 0 < blockBytes) :
    basinColdRamCacheCap1628 ramBudgetBytes blockBytes * blockBytes +
      basinColdRingSlots1628 lookahead * sparseBlocks * blockBytes ≤
    ramBudgetBytes + (basinColdMaxLookahead1628 + 1) * sparseBlocks * blockBytes := by
  unfold basinColdRamCacheCap1628 basinColdRingSlots1628 basinColdClampLookahead1628
    basinColdMaxLookahead1628 satAdd64 u64MaxNat
  have hMaxBlk : Nat.max blockBytes 1 = blockBytes := Nat.max_eq_left hBlkPos
  rw [hMaxBlk]
  have hCacheLe : ramBudgetBytes / blockBytes * blockBytes ≤ ramBudgetBytes :=
    Nat.div_mul_le_self _ _
  have hL : Nat.min lookahead 2 ≤ 2 := Nat.min_le_right _ _
  have hSlots : Nat.min 18446744073709551615 (Nat.min lookahead 2 + 1) ≤ 2 + 1 :=
    Nat.le_trans (Nat.min_le_right _ _) (Nat.add_le_add_right hL 1)
  have hRingLe :
      Nat.min 18446744073709551615 (Nat.min lookahead 2 + 1) * sparseBlocks * blockBytes ≤
      (2 + 1) * sparseBlocks * blockBytes :=
    Nat.mul_le_mul_right blockBytes (Nat.mul_le_mul_right sparseBlocks hSlots)
  exact Nat.add_le_add hCacheLe hRingLe

/-- Parametric block payload size (`bs * nKv * (2 * headCodeBytes + 8)`) for `#1628`/`#1639`. -/
def basinColdBlockPayloadBytes1639 (blockSize nKv headCodeBytes : Nat) : Nat :=
  blockSize * nKv * (2 * headCodeBytes + 8)

/-- Exact post-append Host RAM usage in `NvmeCold` mode (`SphereIndex + hotCache + partialTail`, `#1638`). -/
def basinColdPostAppendHostBytes1638
    (postIdxBytes postCacheBytes postTailBytes : Nat) : Nat :=
  satAdd64 (satAdd64 postIdxBytes postCacheBytes) postTailBytes

/-- Fail-closed post-append Host RAM budget check for `NvmeCold` mode (`#1638`). -/
def basinColdPostAppendFits1638
    (postIdxBytes postCacheBytes postTailBytes hostBudgetBytes : Nat) : Bool :=
  decide (basinColdPostAppendHostBytes1638 postIdxBytes postCacheBytes postTailBytes ≤ hostBudgetBytes)

/-- **Theorem 6 (`basin_cold_post_append_budget_sound_1638`)**:
    In `NvmeCold` mode, whenever `basinColdPostAppendFits1638` returns `true` and the sum fits in
    `u64`, the total post-append Host RAM (`SphereIndex + hotCache + partialTail`) is strictly
    `≤ hostBudgetBytes`. -/
theorem basin_cold_post_append_budget_sound_1638
    (postIdxBytes postCacheBytes postTailBytes hostBudgetBytes : Nat)
    (hNoOv : postIdxBytes + postCacheBytes + postTailBytes ≤ u64MaxNat)
    (hFits : basinColdPostAppendFits1638 postIdxBytes postCacheBytes postTailBytes hostBudgetBytes = true) :
    postIdxBytes + postCacheBytes + postTailBytes ≤ hostBudgetBytes := by
  unfold basinColdPostAppendFits1638 basinColdPostAppendHostBytes1638 satAdd64 u64MaxNat at *
  have h1 : Nat.min 18446744073709551615 (postIdxBytes + postCacheBytes) =
      postIdxBytes + postCacheBytes := Nat.min_eq_right (by omega)
  have h2 : Nat.min 18446744073709551615 (postIdxBytes + postCacheBytes + postTailBytes) =
      postIdxBytes + postCacheBytes + postTailBytes := Nat.min_eq_right hNoOv
  rw [h1, h2] at hFits
  exact of_decide_eq_true hFits

/-- Concrete Qwen3.8 QSA (`D=256, n_kv=2, bs=32`, matching `q38QsaNKv1117` in `Qwen38Ssot1117.lean`)
    sanity theorem for `128K` / `256K` NVMe Cold Tier (`#1628`/`#1639`). -/
theorem basin_cold_q38_concrete_1628 :
    basinColdBlockPayloadBytes1639 32 2 256 = 33280 ∧
    basinColdAlignUp4k1628 33280 = 36864 ∧
    basinColdRamCacheCap1628 (8 * 1024 * 1024) 33280 = 252 ∧
    basinColdBlockPayloadBytes1639 32 2 128 = 16896 ∧
    basinColdAlignUp4k1628 16896 = 20480 ∧
    basinColdRamCacheCap1628 (8 * 1024 * 1024) 16896 = 496 ∧
    basinColdRingSlots1628 2 = 3 ∧
    basinColdRingSlot1628 0 3 = 0 ∧
    basinColdRingSlot1628 1 3 = 1 ∧
    basinColdRingSlot1628 2 3 = 2 ∧
    basinColdPrefetchTarget1628 0 2 12 = 2 ∧
    basinColdPrefetchTarget1628 10 2 12 = 12 := by
  decide

-- ============================================================================
-- LowRustIR Verified Codegen Export
-- ============================================================================

def irBasinColdTierIsNvme1628Expr : BoolExpr :=
  .eq (.var "tier") (.lit 1)

def irBasinColdClampLookahead1628Expr : U64Expr :=
  .min (.var "lookahead") (.lit 2)

def irBasinColdRingSlots1628Expr : U64Expr :=
  .satAdd (.min (.var "lookahead") (.lit 2)) (.lit 1)

def irBasinColdRingSlot1628Expr : U64Expr :=
  .mod (.var "layer_idx") (.max (.var "ring_slots") (.lit 1))

def irBasinColdAlignUp4k1628Expr : U64Expr :=
  .satMul (.div (.satAdd (.var "bytes") (.lit 4095)) (.lit 4096)) (.lit 4096)

def irBasinColdBlockOffset1628Expr : U64Expr :=
  .satMul (.var "block_idx") (.var "record_stride")

def irBasinColdPrefetchTarget1628Expr : U64Expr :=
  .letU64 "target" (.satAdd (.var "cur_layer") (.min (.var "lookahead") (.lit 2)))
    (.ite (.lt (.var "target") (.var "total_layers")) (.var "target") (.var "total_layers"))

def irBasinColdRamCacheCap1628Expr : U64Expr :=
  .div (.var "budget_bytes") (.max (.var "block_bytes") (.lit 1))

def irBasinColdPostAppendFits1638Expr : BoolExpr :=
  .le (.satAdd (.satAdd (.var "post_idx_bytes") (.var "post_cache_bytes")) (.var "post_tail_bytes"))
    (.var "host_budget_bytes")

-- ============================================================================
-- Issues #1683 & #1684: HostRam SphereIndex Budget Delta & NvmeCold Backing Coherence
-- ============================================================================

/-- Exact HostRam byte delta for appending `nToks` tokens starting from `pendingCount` partial tail (`#1683`),
    counting both quantized K/V codes+scales AND newly completed `SphereBlock` index entries. -/
def basinHostRamAddBytes1683
    (pendingCount nToks blockSize nKv perTokBytes sphereEntryBytes : Nat) : Nat :=
  let effBs := Nat.max blockSize 1
  let newBlocks := (satAdd64 pendingCount nToks) / effBs
  let codeScaleBytes := satMul64 nToks perTokBytes
  let idxBytes := satMul64 (satMul64 newBlocks nKv) sphereEntryBytes
  satAdd64 codeScaleBytes idxBytes

/-- Fail-closed HostRam pre-append budget check including newly completed `SphereBlock` index bytes (`#1683`). -/
def basinHostRamPostAppendFits1683
    (usedBytes pendingCount nToks blockSize nKv perTokBytes sphereEntryBytes hostBudgetBytes : Nat) : Bool :=
  let addBytes :=
    basinHostRamAddBytes1683 pendingCount nToks blockSize nKv perTokBytes sphereEntryBytes
  decide (satAdd64 usedBytes addBytes ≤ hostBudgetBytes)

/-- **Theorem 7 (`basin_host_ram_post_append_budget_sound_1683`)**:
    Whenever `0 < blockSize`, `basinHostRamPostAppendFits1683` returns `true`, and intermediate sums fit in `u64`,
    post-append HostRam footprint (`used + nToks * perTok + ((pending + nToks) / blockSize) * nKv * sphereEntry`)
    is `≤ hostBudgetBytes`. -/
theorem basin_host_ram_post_append_budget_sound_1683
    (usedBytes pendingCount nToks blockSize nKv perTokBytes sphereEntryBytes hostBudgetBytes : Nat)
    (hBsPos : 0 < blockSize)
    (hNoOv :
      pendingCount + nToks ≤ u64MaxNat ∧
      ((pendingCount + nToks) / blockSize) * nKv ≤ u64MaxNat ∧
      usedBytes + nToks * perTokBytes +
        ((pendingCount + nToks) / blockSize) * nKv * sphereEntryBytes ≤ u64MaxNat)
    (hFits :
      basinHostRamPostAppendFits1683
        usedBytes pendingCount nToks blockSize nKv perTokBytes sphereEntryBytes hostBudgetBytes = true) :
    usedBytes + nToks * perTokBytes +
      ((pendingCount + nToks) / blockSize) * nKv * sphereEntryBytes ≤ hostBudgetBytes := by
  rcases hNoOv with ⟨hPend, hKv, hTot⟩
  unfold basinHostRamPostAppendFits1683 basinHostRamAddBytes1683 satAdd64 satMul64 u64MaxNat at *
  dsimp only at hFits
  have hBs : Nat.max blockSize 1 = blockSize := Nat.max_eq_left hBsPos
  rw [hBs] at hFits
  have hM1 : Nat.min 18446744073709551615 (pendingCount + nToks) = pendingCount + nToks :=
    Nat.min_eq_right hPend
  rw [hM1] at hFits
  have hM2 : Nat.min 18446744073709551615 (nToks * perTokBytes) = nToks * perTokBytes :=
    Nat.min_eq_right (by omega)
  have hM3 :
      Nat.min 18446744073709551615 (((pendingCount + nToks) / blockSize) * nKv) =
      ((pendingCount + nToks) / blockSize) * nKv :=
    Nat.min_eq_right hKv
  rw [hM2, hM3] at hFits
  have hM4 :
      Nat.min 18446744073709551615
        (((pendingCount + nToks) / blockSize) * nKv * sphereEntryBytes) =
      ((pendingCount + nToks) / blockSize) * nKv * sphereEntryBytes :=
    Nat.min_eq_right (by omega)
  rw [hM4] at hFits
  have hM5 :
      Nat.min 18446744073709551615
        (nToks * perTokBytes +
          ((pendingCount + nToks) / blockSize) * nKv * sphereEntryBytes) =
      nToks * perTokBytes +
        ((pendingCount + nToks) / blockSize) * nKv * sphereEntryBytes :=
    Nat.min_eq_right (by omega)
  rw [hM5] at hFits
  have hM6 :
      Nat.min 18446744073709551615
        (usedBytes +
          (nToks * perTokBytes +
            ((pendingCount + nToks) / blockSize) * nKv * sphereEntryBytes)) =
      usedBytes + nToks * perTokBytes +
        ((pendingCount + nToks) / blockSize) * nKv * sphereEntryBytes := by
    rw [← Nat.add_assoc]
    exact Nat.min_eq_right hTot
  rw [hM6] at hFits
  exact of_decide_eq_true hFits

/-- **Theorem 8 (`basin_host_ram_q38_boundary_1683`)**:
    On Qwen3.8 QSA (`bs=32, nKv=2, perTok=1040, sphereEntry=140, budget=1 MiB`), `999` tokens
    uses `1,047,640 B <= 1,048,576 B` (`true`), whereas `1,000` (`1,048,680 B`, `+104 B`) and
    `1,008` (`1,057,000 B`, `+8,424 B`) are strictly rejected (`false`). -/
theorem basin_host_ram_q38_boundary_1683 :
    basinHostRamAddBytes1683 0 999 32 2 1040 140 = 1047640 ∧
    basinHostRamPostAppendFits1683 0 0 999 32 2 1040 140 1048576 = true ∧
    basinHostRamAddBytes1683 0 1000 32 2 1040 140 = 1048680 ∧
    basinHostRamPostAppendFits1683 0 0 1000 32 2 1040 140 1048576 = false ∧
    basinHostRamAddBytes1683 0 1008 32 2 1040 140 = 1057000 ∧
    basinHostRamPostAppendFits1683 0 0 1008 32 2 1040 140 1048576 = false := by
  decide

/-- Fail-closed tier/backing coherence predicate (`#1684`):
    An active `NvmeCold` slot MUST possess an initialized cold backing store (`hasColdBacking = true`). -/
def basinColdTierBackingCoherent1684 (tierIsNvme activeDims hasColdBacking : Bool) : Bool :=
  !tierIsNvme || !activeDims || hasColdBacking

/-- **Theorem 9 (`basin_cold_missing_backing_rejected_1684`)**:
    When `tierIsNvme = true` and `activeDims = true`, missing `cold_backing` (`false`) is rejected,
    preventing silent HostRam block accumulation under an `NvmeCold` configuration. -/
theorem basin_cold_missing_backing_rejected_1684 (activeDims hasColdBacking : Bool) :
    basinColdTierBackingCoherent1684 true true false = false ∧
    basinColdTierBackingCoherent1684 true true true = true ∧
    basinColdTierBackingCoherent1684 false activeDims hasColdBacking = true := by
  cases activeDims <;> cases hasColdBacking <;> decide

def irBasinHostRamAddBytes1683Expr : U64Expr :=
  .letU64 "new_blocks"
    (.div (.satAdd (.var "pending_count") (.var "n_toks")) (.max (.var "block_size") (.lit 1)))
    (.satAdd
      (.satMul (.var "n_toks") (.var "per_tok_bytes"))
      (.satMul (.satMul (.var "new_blocks") (.var "n_kv")) (.var "sphere_entry_bytes")))

def irBasinHostRamPostAppendFits1683Expr : BoolExpr :=
  .letU64 "add_bytes" irBasinHostRamAddBytes1683Expr
    (.le (.satAdd (.var "used_bytes") (.var "add_bytes")) (.var "host_budget_bytes"))

def irBasinColdTierBackingCoherent1684Expr : BoolExpr :=
  .or (.or (.not (.var "tier_is_nvme")) (.not (.var "active_dims"))) (.var "has_cold_backing")

theorem ir_basin_drift_1683_1684_equiv
    (usedBytes pendingCount nToks blockSize nKv perTokBytes sphereEntryBytes hostBudgetBytes : Nat)
    (tierIsNvme activeDims hasColdBacking : Bool) :
    let env : Env :=
      { u64Val := fun k =>
          match k with
          | "used_bytes" => usedBytes | "pending_count" => pendingCount
          | "n_toks" => nToks | "block_size" => blockSize | "n_kv" => nKv
          | "per_tok_bytes" => perTokBytes | "sphere_entry_bytes" => sphereEntryBytes
          | "host_budget_bytes" => hostBudgetBytes | _ => 0
        boolVal := fun k =>
          match k with
          | "tier_is_nvme" => tierIsNvme | "active_dims" => activeDims
          | "has_cold_backing" => hasColdBacking | _ => false }
    evalU64 env irBasinHostRamAddBytes1683Expr =
      basinHostRamAddBytes1683 pendingCount nToks blockSize nKv perTokBytes sphereEntryBytes ∧
    evalBool env irBasinHostRamPostAppendFits1683Expr =
      basinHostRamPostAppendFits1683
        usedBytes pendingCount nToks blockSize nKv perTokBytes sphereEntryBytes hostBudgetBytes ∧
    evalBool env irBasinColdTierBackingCoherent1684Expr =
      basinColdTierBackingCoherent1684 tierIsNvme activeDims hasColdBacking := by
  refine ⟨?_, ?_, ?_⟩
  · simp [irBasinHostRamAddBytes1683Expr, basinHostRamAddBytes1683, Env.bindU64, evalU64, u64MaxNat]
  · simp [irBasinHostRamPostAppendFits1683Expr, irBasinHostRamAddBytes1683Expr,
      basinHostRamPostAppendFits1683, basinHostRamAddBytes1683,
      Env.bindU64, evalBool, evalU64, u64MaxNat]
    rfl
  · cases tierIsNvme <;> cases activeDims <;> cases hasColdBacking <;>
      simp [irBasinColdTierBackingCoherent1684Expr, basinColdTierBackingCoherent1684, evalBool]

theorem ir_basin_cold_post_append_fits_1638_equiv
    (postIdxBytes postCacheBytes postTailBytes hostBudgetBytes : Nat) :
    evalBool
      { u64Val := fun k =>
          match k with
          | "post_idx_bytes" => postIdxBytes
          | "post_cache_bytes" => postCacheBytes
          | "post_tail_bytes" => postTailBytes
          | "host_budget_bytes" => hostBudgetBytes
          | _ => 0
        boolVal := fun _ => false }
      irBasinColdPostAppendFits1638Expr =
    basinColdPostAppendFits1638 postIdxBytes postCacheBytes postTailBytes hostBudgetBytes := by
  simp [irBasinColdPostAppendFits1638Expr, basinColdPostAppendFits1638,
    basinColdPostAppendHostBytes1638, evalBool, evalU64]
  rfl

theorem ir_basin_cold_tier_1628_equiv
    (tier lookahead layerIdx ringSlots bytes blockIdx recordStride curLayer totalLayers
     budgetBytes blockBytes : Nat) :
    let env : Env :=
      { u64Val := fun k =>
          match k with
          | "tier" => tier | "lookahead" => lookahead | "layer_idx" => layerIdx
          | "ring_slots" => ringSlots | "bytes" => bytes | "block_idx" => blockIdx
          | "record_stride" => recordStride | "cur_layer" => curLayer
          | "total_layers" => totalLayers | "budget_bytes" => budgetBytes
          | "block_bytes" => blockBytes | _ => 0
        boolVal := fun _ => false }
    evalBool env irBasinColdTierIsNvme1628Expr = basinColdTierIsNvme1628 tier ∧
    evalU64 env irBasinColdClampLookahead1628Expr = basinColdClampLookahead1628 lookahead ∧
    evalU64 env irBasinColdRingSlots1628Expr = basinColdRingSlots1628 lookahead ∧
    evalU64 env irBasinColdRingSlot1628Expr = basinColdRingSlot1628 layerIdx ringSlots ∧
    evalU64 env irBasinColdAlignUp4k1628Expr = basinColdAlignUp4k1628 bytes ∧
    evalU64 env irBasinColdBlockOffset1628Expr = basinColdBlockOffset1628 blockIdx recordStride ∧
    evalU64 env irBasinColdPrefetchTarget1628Expr =
      basinColdPrefetchTarget1628 curLayer lookahead totalLayers ∧
    evalU64 env irBasinColdRamCacheCap1628Expr = basinColdRamCacheCap1628 budgetBytes blockBytes := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
    (simp [irBasinColdTierIsNvme1628Expr, basinColdTierIsNvme1628,
      irBasinColdClampLookahead1628Expr, basinColdClampLookahead1628, basinColdMaxLookahead1628,
      irBasinColdRingSlots1628Expr, basinColdRingSlots1628,
      irBasinColdRingSlot1628Expr, basinColdRingSlot1628,
      irBasinColdAlignUp4k1628Expr, basinColdAlignUp4k1628,
      irBasinColdBlockOffset1628Expr, basinColdBlockOffset1628,
      irBasinColdPrefetchTarget1628Expr, basinColdPrefetchTarget1628,
      irBasinColdRamCacheCap1628Expr, basinColdRamCacheCap1628,
      u64MaxNat, Env.bindU64, evalU64, evalBool]; try rfl)

def basinKvColdTier1628Fns : List FnDecl :=
  [ { name := "basin_cold_tier_is_nvme_1628_ir"
      doc := "SSOT #1628: opt-in BasinKV NVMe cold tier discriminator (0=HostRam default, 1=NvmeCold)."
      params := [("tier", .u64)]
      body := .retBool irBasinColdTierIsNvme1628Expr }
  , { name := "basin_cold_clamp_lookahead_1628_ir"
      doc := "SSOT #1628: clamp BasinKV layer-ahead prefetch depth L into [0, 2]."
      params := [("lookahead", .u64)]
      body := .retU64 irBasinColdClampLookahead1628Expr }
  , { name := "basin_cold_ring_slots_1628_ir"
      doc := "SSOT #1628: disjoint staging ring slot count L + 1 for layer-ahead prefetch."
      params := [("lookahead", .u64)]
      body := .retU64 irBasinColdRingSlots1628Expr }
  , { name := "basin_cold_ring_slot_1628_ir"
      doc := "SSOT #1628: staging ring slot index layer_idx % max(ring_slots, 1)."
      params := [("layer_idx", .u64), ("ring_slots", .u64)]
      body := .retU64 irBasinColdRingSlot1628Expr }
  , { name := "basin_cold_align_up_4k_1628_ir"
      doc := "SSOT #1628: 4 KiB-aligned O_DIRECT NVMe block record stride."
      params := [("bytes", .u64)]
      body := .retU64 irBasinColdAlignUp4k1628Expr }
  , { name := "basin_cold_block_offset_1628_ir"
      doc := "SSOT #1628: exact NVMe file byte offset block_idx * record_stride."
      params := [("block_idx", .u64), ("record_stride", .u64)]
      body := .retU64 irBasinColdBlockOffset1628Expr }
  , { name := "basin_cold_prefetch_target_1628_ir"
      doc := "SSOT #1628: layer-ahead prefetch target cur_layer + clamped(L), or total_layers sentinel."
      params := [("cur_layer", .u64), ("lookahead", .u64), ("total_layers", .u64)]
      body := .retU64 irBasinColdPrefetchTarget1628Expr }
  , { name := "basin_cold_ram_cache_cap_1628_ir"
      doc := "SSOT #1628: bounded O(1) Host RAM hot-block cache capacity in blocks."
      params := [("budget_bytes", .u64), ("block_bytes", .u64)]
      body := .retU64 irBasinColdRamCacheCap1628Expr }
  , { name := "basin_cold_post_append_fits_1638_ir"
      doc := "SSOT #1638: fail-closed post-append Host RAM budget check (SphereIndex + hotCache + partialTail <= budget)."
      params := [("post_idx_bytes", .u64), ("post_cache_bytes", .u64), ("post_tail_bytes", .u64), ("host_budget_bytes", .u64)]
      body := .retBool irBasinColdPostAppendFits1638Expr }
  , { name := "basin_host_ram_add_bytes_1683_ir"
      doc := "SSOT #1683: exact HostRam append byte delta including newly completed SphereBlock index entries."
      params := [("pending_count", .u64), ("n_toks", .u64), ("block_size", .u64), ("n_kv", .u64), ("per_tok_bytes", .u64), ("sphere_entry_bytes", .u64)]
      body := .retU64 irBasinHostRamAddBytes1683Expr }
  , { name := "basin_host_ram_post_append_fits_1683_ir"
      doc := "SSOT #1683: fail-closed HostRam pre-append budget check including newly completed SphereBlock index bytes."
      params := [("used_bytes", .u64), ("pending_count", .u64), ("n_toks", .u64), ("block_size", .u64), ("n_kv", .u64), ("per_tok_bytes", .u64), ("sphere_entry_bytes", .u64), ("host_budget_bytes", .u64)]
      body := .retBool irBasinHostRamPostAppendFits1683Expr }
  , { name := "basin_cold_tier_backing_coherent_1684_ir"
      doc := "SSOT #1684: fail-closed guard rejecting NvmeCold slots whose cold backing failed to initialize."
      params := [("tier_is_nvme", .bool), ("active_dims", .bool), ("has_cold_backing", .bool)]
      body := .retBool irBasinColdTierBackingCoherent1684Expr }
  ]

end LeanSonic.Proofs.BasinKvColdTier1628
