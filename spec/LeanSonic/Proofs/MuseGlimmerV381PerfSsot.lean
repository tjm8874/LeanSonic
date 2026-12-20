/-
  LeanSonic — Muse-Glimmer v3.8.1 GPU Performance & Cross-Model Transfer SSOT
  (`#1273`, `#1278`, `#1286`)
  ============================================================================
  1. `#1273`: Fused row-scale split-argmax tile count (`ceil(202048/1024) = 198`)
     and zero-VRAM reuse of `splitkv_m` scratch (`64 * 198 * 8 = 101,376 B <= 131,072 B`).
  2. `#1278`: Single-slot (`C=1`) multi-turn KV prefix reuse safety guard proving
     both target SWA ring (`2048 + B`) and DFlash-2 ring (`2112`) preservation.
  3. `#1286`: Cross-model transfer from Mistral-5-Nano — Unified `128x4`-swizzled
     NVFP4 scale storage (`0 B` duplicate VRAM, freeing `~1.62 GiB` on 52-layer
     Muse-Glimmer-1.5-30B) with exact 16-bit / 32-bit index equivalence.
-/

import LeanSonic.Core.HardwareAxioms
import LeanSonic.Core.LowRustIR
import LeanSonic.Proofs.MuseGlimmer

namespace LeanSonic.Proofs.MuseGlimmerV381PerfSsot

open LeanSonic.Core.HardwareAxioms
open LeanSonic.Core.LowRustIR
open LeanSonic.Proofs.MuseGlimmer

-- ============================================================================
-- 1. `#1273` Fused Row-Scale Split-Argmax Constants & Proofs
-- ============================================================================

def mgArgmaxTileElems1273 : Nat := 1024
def mgArgmaxTiles1273 : Nat := (mgVocabSize + mgArgmaxTileElems1273 - 1) / mgArgmaxTileElems1273
def mgArgmaxMaxBatch1273 : Nat := 64
def mgArgmaxScratchBytes1273 : Nat := mgArgmaxMaxBatch1273 * mgArgmaxTiles1273 * 8
def mgSplitKvScratchBytes1273 : Nat := 32768 * 4

theorem mg_argmax_1273_tiles_and_zero_vram_fit :
    mgArgmaxTiles1273 = 198 ∧
    mgArgmaxScratchBytes1273 = 101376 ∧
    mgArgmaxScratchBytes1273 ≤ mgSplitKvScratchBytes1273 ∧
    (mgArgmaxTiles1273 - 1) * mgArgmaxTileElems1273 < mgVocabSize ∧
    mgVocabSize ≤ mgArgmaxTiles1273 * mgArgmaxTileElems1273 := by
  decide

-- ============================================================================
-- 2. `#1278` Single-Slot Multi-Turn KV Prefix Reuse LowRustIR & Ring Safety
-- ============================================================================

/-- Pure LowRustIR prefix-reuse planner (`#1278`):
    Returns `P = floor(old_prompt_len / chunk_cap) * chunk_cap` iff ALL ring-safety
    invariants hold:
      1. `chunk_cap > 0`, `old_prompt_len > 0`, `old_prompt_len < new_prompt_len`,
      2. exact token prefix match `lcp_len == old_prompt_len`,
      3. `P > 0`,
      4. target SWA ring preservation: `target_hw <= P + chunk_cap`,
      5. DFlash-2 ring preservation (when `df2_enabled`): `old_prompt_len <= df2_commit <= new_prompt_len`.
    Otherwise returns `0` (safe cold prefill fallback). -/
def irMgPrefixReusePlan1278Expr : U64Expr :=
  .letU64 "p" (.satMul (.div (.var "old_prompt_len") (.var "chunk_cap")) (.var "chunk_cap"))
    (.ite
      (.and (.lt (.lit 0) (.var "chunk_cap"))
        (.and (.lt (.lit 0) (.var "old_prompt_len"))
          (.and (.lt (.var "old_prompt_len") (.var "new_prompt_len"))
            (.and (.eq (.var "lcp_len") (.var "old_prompt_len"))
              (.and (.lt (.lit 0) (.var "p"))
                (.and (.le (.var "target_hw") (.satAdd (.var "p") (.var "chunk_cap")))
                  (.or (.not (.var "df2_enabled"))
                    (.and (.le (.var "old_prompt_len") (.var "df2_commit"))
                      (.le (.var "df2_commit") (.var "new_prompt_len"))))))))))
      (.var "p")
      (.lit 0))

def irMgPrefixReusePlan1278Fn : FnDecl :=
  { name := "mg_prefix_reuse_plan_1278_ir"
    doc := "SSOT #1278: returns reusable chunk-aligned prefix P for C=1 Muse-Glimmer multi-turn KV reuse, or 0 on miss."
    params :=
      [ ("old_prompt_len", .u64)
      , ("new_prompt_len", .u64)
      , ("lcp_len", .u64)
      , ("chunk_cap", .u64)
      , ("target_hw", .u64)
      , ("df2_commit", .u64)
      , ("df2_enabled", .bool) ]
    body := .retU64 irMgPrefixReusePlan1278Expr }

/-- Target SWA ring (`cap = 2048 + B`) preservation theorem (`#1278`):
    Whenever `H ≤ P + B` and `P ≥ 2047`, no write at any position `w ∈ [P, H)` or
    in the first resumed chunk `[P, P + B)` can alias any required past key `k ∈ [P - 2047, P)`
    modulo `2048 + B` (because `0 < w - k < 2048 + B`). -/
theorem mg_prefix_reuse_target_swa_ring_disjoint_1278
    (P B k w : Nat)
    (hP : 2047 ≤ P)
    (hKLo : P - 2047 ≤ k) (hKHi : k < P)
    (hWLo : P ≤ w) (hWHi : w < P + B) :
    k % (2048 + B) ≠ w % (2048 + B) := by
  have hDiffPos : 0 < w - k := by omega
  have hDiffLt : w - k < 2048 + B := by omega
  intro hEq
  have hMod : (k + (w - k)) % (2048 + B) = (k % (2048 + B) + (w - k)) % (2048 + B) := by
    rw [Nat.add_mod, Nat.mod_eq_of_lt hDiffLt]
  have hSum : k + (w - k) = w := by omega
  rw [hSum] at hMod
  rw [hEq] at hMod
  have hLt : w % (2048 + B) < 2048 + B := Nat.mod_lt w (by omega)
  by_cases hWrap : w % (2048 + B) + (w - k) < 2048 + B
  · rw [Nat.mod_eq_of_lt hWrap] at hMod; omega
  · have hSub : (w % (2048 + B) + (w - k)) % (2048 + B) =
        w % (2048 + B) + (w - k) - (2048 + B) := by
      have hSplit : w % (2048 + B) + (w - k) =
          (w % (2048 + B) + (w - k) - (2048 + B)) + (2048 + B) := by omega
      calc (w % (2048 + B) + (w - k)) % (2048 + B)
          = ((w % (2048 + B) + (w - k) - (2048 + B)) + (2048 + B)) % (2048 + B) := by rw [← hSplit]
        _ = (w % (2048 + B) + (w - k) - (2048 + B)) % (2048 + B) := Nat.add_mod_right _ _
        _ = w % (2048 + B) + (w - k) - (2048 + B) := Nat.mod_eq_of_lt (by omega)
    rw [hSub] at hMod; omega

/-- DFlash-2 SWA ring (`cap = 2112`) preservation theorem (`#1278`):
    Whenever `D ≤ N`, no past DF2 commit `w ∈ [P, D)` can overwrite any required old
    position `k ∈ [N - 2047, P)` modulo `2112` (since `0 < w - k < 2048 < 2112`). -/
theorem mg_prefix_reuse_df2_ring_disjoint_1278
    (P N D k w : Nat)
    (hN : 2047 ≤ N)
    (hDN : D ≤ N)
    (hKLo : N - 2047 ≤ k) (hKHi : k < P)
    (hWLo : P ≤ w) (hWHi : w < D) :
    k % 2112 ≠ w % 2112 := by
  have hDiffPos : 0 < w - k := by omega
  have hDiffLt : w - k < 2112 := by omega
  intro hEq
  have hMod : (k + (w - k)) % 2112 = (k % 2112 + (w - k)) % 2112 := by
    rw [Nat.add_mod, Nat.mod_eq_of_lt hDiffLt]
  have hSum : k + (w - k) = w := by omega
  rw [hSum] at hMod
  rw [hEq] at hMod
  have hLt : w % 2112 < 2112 := Nat.mod_lt w (by omega)
  by_cases hWrap : w % 2112 + (w - k) < 2112
  · rw [Nat.mod_eq_of_lt hWrap] at hMod; omega
  · have hSub : (w % 2112 + (w - k)) % 2112 = w % 2112 + (w - k) - 2112 := by
      have hSplit : w % 2112 + (w - k) = (w % 2112 + (w - k) - 2112) + 2112 := by omega
      calc (w % 2112 + (w - k)) % 2112
          = ((w % 2112 + (w - k) - 2112) + 2112) % 2112 := by rw [← hSplit]
        _ = (w % 2112 + (w - k) - 2112) % 2112 := Nat.add_mod_right _ _
        _ = w % 2112 + (w - k) - 2112 := Nat.mod_eq_of_lt (by omega)
    rw [hSub] at hMod; omega

/-- Counterexample rejections from `#1278`:
    1. Target SWA overrun (`H = 67586 > P + B = 67584`) -> returns `0`.
    2. DF2 ring overrun (`D = 66370 > N = 66304`) -> returns `0`.
    3. Valid hit (`B=2048, L=65792, N=66304, H=66000, D=65920`) -> returns `65536`. -/
theorem mg_prefix_reuse_counterexamples_and_hit_1278 :
    evalU64
      { u64Val := fun s => match s with
          | "old_prompt_len" => 65792 | "new_prompt_len" => 67840 | "lcp_len" => 65792
          | "chunk_cap" => 2048 | "target_hw" => 67586 | "df2_commit" => 67570 | _ => 0
        boolVal := fun s => s == "df2_enabled" }
      irMgPrefixReusePlan1278Expr = 0 ∧
    evalU64
      { u64Val := fun s => match s with
          | "old_prompt_len" => 65792 | "new_prompt_len" => 66304 | "lcp_len" => 65792
          | "chunk_cap" => 2048 | "target_hw" => 66371 | "df2_commit" => 66370 | _ => 0
        boolVal := fun s => s == "df2_enabled" }
      irMgPrefixReusePlan1278Expr = 0 ∧
    evalU64
      { u64Val := fun s => match s with
          | "old_prompt_len" => 65792 | "new_prompt_len" => 66304 | "lcp_len" => 65792
          | "chunk_cap" => 2048 | "target_hw" => 66000 | "df2_commit" => 65920 | _ => 0
        boolVal := fun s => s == "df2_enabled" }
      irMgPrefixReusePlan1278Expr = 65536 := by
  decide

-- ============================================================================
-- 3. `#1286` Unified `128x4`-Swizzled NVFP4 Scale Indexing Equivalence
-- ============================================================================

/-- Canonical NVIDIA cuBLASLt `128x4` swizzle byte offset for `(row, sb)`. -/
def mgSwizByteOff1286 (row sb numK4 : Nat) : Nat :=
  ((row / 128) * numK4 + (sb / 4)) * 512 + (row % 32) * 16 + ((row / 32) % 4) * 4 + (sb % 4)

/-- 32-bit (`uint32_t`) index for 4 contiguous block-16 scales (`sb = 4*k64 + 0..3`). -/
def mgSwizU32Off1286 (row k64 numK4 : Nat) : Nat :=
  ((row / 128) * numK4 + k64) * 128 + (row % 32) * 4 + ((row / 32) % 4)

/-- 16-bit (`uint16_t`) index for 2 contiguous block-16 scales (`sb = 2*blk + 0..1`). -/
def mgSwizU16Off1286 (row blk numK4 : Nat) : Nat :=
  ((row / 128) * numK4 + (blk / 2)) * 256 + (row % 32) * 8 + ((row / 32) % 4) * 2 + (blk % 2)

/-- **Theorem (`mg_swiz_u32_and_u16_exact_byte_equiv_1286`)**:
    In cuBLASLt's `128x4` swizzle layout, the 4 scale bytes for `(row, 4*k64 + j)` (`j < 4`)
    occupy 4 contiguous bytes at `4 * mgSwizU32Off1286 row k64 numK4 + j`, and the 2 scale
    bytes for `(row, 2*blk + h)` (`h < 2`) occupy 2 contiguous bytes at
    `2 * mgSwizU16Off1286 row blk numK4 + h`. This proves `0-ULP` bitwise identity when
    eliminating duplicate linear `scale` buffers (`~1.62 GiB` VRAM saved on 52-layer
    Muse-Glimmer-1.5-30B-NVFP4). -/
theorem mg_swiz_u32_and_u16_exact_byte_equiv_1286
    (row k64 blk numK4 j h : Nat) (hj : j < 4) (hh : h < 2) :
    mgSwizByteOff1286 row (4 * k64 + j) numK4 = 4 * mgSwizU32Off1286 row k64 numK4 + j ∧
    mgSwizByteOff1286 row (2 * blk + h) numK4 = 2 * mgSwizU16Off1286 row blk numK4 + h := by
  unfold mgSwizByteOff1286 mgSwizU32Off1286 mgSwizU16Off1286
  constructor <;> omega

def museGlimmerV381PerfSsotFns : List FnDecl :=
  [ irMgPrefixReusePlan1278Fn ]

end LeanSonic.Proofs.MuseGlimmerV381PerfSsot
