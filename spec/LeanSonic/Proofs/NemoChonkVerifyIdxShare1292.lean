/-
  LeanSonic — NemoChonk Long-Context MTP Verify INT8 DSA Indexer Sharing (`#1292`)
  ================================================================================
  Formalizes sharing the INT8 Lightning Indexer Pass 1 key stream across up to
  `B ∈ [2, 4]` linear MTP verification rows (`P >= 2048`) by borrowing rows `0..B`
  of the existing idle `NcMacroPrefillScratch` buffers (`0 B` added GPU VRAM):
    1. Exact eligibility guard (`nc_dsa_verify_idx_share_eligible_1292_ir`):
       verify mode, INT8 KV, host position (`!use_dev_pos`), idle macro scratch,
       `P >= 2048`, `2 <= B <= 4`, `P + B <= max_ctx`, `P + B <= macro_max_ctx`,
       `macro_max_ctx % 4 == 0` (`float4` alignment in Pass 2), `B <= macro_sub_b`.
    2. Exact Pass 1 CTA grid (`nc_dsa_verify_idx_share_grid_x_1292_ir`):
       `ceil((P + B) / 256)` covers every valid causal key `t < P + i + 1` for all `i < B`.
    3. Formal non-aliasing & alignment proofs:
       - Distinct verify rows `i1 < i2 < B` write strictly disjoint score & histogram slices.
       - Every row `i < B` satisfies `P + i + 1 > 2048` (no dense/sparse boundary split).
       - Every row's score slice start `(i * score_stride * 4)` is 16-byte (`float4`) aligned.
       - Exact 64K (`P = 65536`), `B = 4`, 8-DSA-layer logical key+scale read reduction:
         `264.01 -> 66.00 MiB/step` (`-198.01 MiB/step`, `4.00x`).
-/

import LeanSonic.Core.LowRustIR
import LeanSonic.Proofs.NemoChonk

namespace LeanSonic.Proofs.NemoChonkVerifyIdxShare1292

open LeanSonic.Core.LowRustIR
open LeanSonic.Proofs.NemoChonk

-- ============================================================================
-- 1. SSOT Constants
-- ============================================================================

def ncVerifyIdxShareMinPos1292 : Nat := 2048
def ncVerifyIdxShareMaxB1292 : Nat := 4
def ncVerifyIdxShareAlign1292 : Nat := 4
def ncVerifyIdxShareCtaKeys1292 : Nat := 256
def ncVerifyIdxHistBins1292 : Nat := 2048

-- ============================================================================
-- 2. LowRustIR Admission & Grid Planners
-- ============================================================================

def irNcDsaVerifyIdxShareEligible1292Expr : BoolExpr :=
  .and (.var "enable")
    (.and (.var "is_verify")
      (.and (.var "is_int8")
        (.and (.not (.var "use_dev_pos"))
          (.and (.var "has_macro_scratch")
            (.and (.le (.lit ncVerifyIdxShareMinPos1292) (.var "pos0"))
              (.and (.le (.lit 2) (.var "b"))
                (.and (.le (.var "b") (.lit ncVerifyIdxShareMaxB1292))
                  (.and (.le (.satAdd (.var "pos0") (.var "b")) (.var "max_ctx"))
                    (.and (.le (.satAdd (.var "pos0") (.var "b")) (.var "macro_max_ctx"))
                      (.and (.eq (.mod (.var "macro_max_ctx") (.lit ncVerifyIdxShareAlign1292)) (.lit 0))
                        (.le (.var "b") (.var "macro_sub_b"))))))))))))

def irNcDsaVerifyIdxShareEligible1292Fn : FnDecl :=
  { name := "nc_dsa_verify_idx_share_eligible_1292_ir"
    doc := "SSOT #1292: guards shared 4-row INT8 DSA Pass 1 indexer in NemoChonk MTP verify (0 B extra VRAM)."
    params :=
      [ ("enable", .bool)
      , ("is_verify", .bool)
      , ("is_int8", .bool)
      , ("use_dev_pos", .bool)
      , ("has_macro_scratch", .bool)
      , ("pos0", .u64)
      , ("b", .u64)
      , ("max_ctx", .u64)
      , ("macro_max_ctx", .u64)
      , ("macro_sub_b", .u64) ]
    body := .retBool irNcDsaVerifyIdxShareEligible1292Expr }

def irNcDsaVerifyIdxShareGridX1292Expr : U64Expr :=
  .div (.satAdd (.satAdd (.var "pos0") (.var "b")) (.lit 255)) (.lit ncVerifyIdxShareCtaKeys1292)

def irNcDsaVerifyIdxShareGridX1292Fn : FnDecl :=
  { name := "nc_dsa_verify_idx_share_grid_x_1292_ir"
    doc := "SSOT #1292: computes Pass 1 CTA grid.x = ceil((pos0 + b) / 256) covering all B verify rows."
    params := [ ("pos0", .u64), ("b", .u64) ]
    body := .retU64 irNcDsaVerifyIdxShareGridX1292Expr }

-- ============================================================================
-- 3. Soundness Theorems (Disjointness, Coverage, Float4 Alignment & Savings)
-- ============================================================================

/-- Every verify row `i < b` has `seq_len = pos0 + i + 1 > 2048` when `pos0 >= 2048` (`#1292`),
    guaranteeing no window straddles the dense/sparse Top-2048 boundary. -/
theorem nc_verify_idx_share_all_rows_exceed_topk_1292
    (pos0 b i : Nat) (hPos : ncVerifyIdxShareMinPos1292 ≤ pos0) (hI : i < b) :
    2048 < pos0 + i + 1 ∧ pos0 + i + 1 ≤ pos0 + b := by
  unfold ncVerifyIdxShareMinPos1292 at hPos
  omega

/-- Distinct verify rows `i1 < i2 < b` write to strictly disjoint score slices (`[i*stride, (i+1)*stride)`)
    and strictly disjoint 2048-bin histogram slices (`[i*2048, (i+1)*2048)`), with every valid key in bounds. -/
theorem nc_verify_idx_share_row_bounds_and_disjoint_1292
    (pos0 b score_stride i1 i2 k1 k2 : Nat)
    (hFit : pos0 + b ≤ score_stride)
    (h12 : i1 < i2) (h2 : i2 < b)
    (hk1 : k1 < pos0 + i1 + 1) (hk2 : k2 < pos0 + i2 + 1) :
    i1 * score_stride + k1 < i2 * score_stride + k2 ∧
    i1 * ncVerifyIdxHistBins1292 + ncVerifyIdxHistBins1292 ≤ i2 * ncVerifyIdxHistBins1292 ∧
    i2 * score_stride + k2 < b * score_stride := by
  have hk1_lt : k1 < score_stride := by omega
  have hk2_lt : k2 < score_stride := by omega
  have hStep : i1 + 1 ≤ i2 := by omega
  have hScoreDisj : i1 * score_stride + score_stride ≤ i2 * score_stride := by
    calc
      i1 * score_stride + score_stride = (i1 + 1) * score_stride := by
        rw [Nat.succ_mul]
      _ ≤ i2 * score_stride := Nat.mul_le_mul_right score_stride hStep
  have hHistDisj :
      i1 * ncVerifyIdxHistBins1292 + ncVerifyIdxHistBins1292 ≤ i2 * ncVerifyIdxHistBins1292 := by
    calc
      i1 * ncVerifyIdxHistBins1292 + ncVerifyIdxHistBins1292
          = (i1 + 1) * ncVerifyIdxHistBins1292 := by rw [Nat.succ_mul]
      _ ≤ i2 * ncVerifyIdxHistBins1292 := Nat.mul_le_mul_right ncVerifyIdxHistBins1292 hStep
  have hRow2Bound : (i2 + 1) * score_stride ≤ b * score_stride :=
    Nat.mul_le_mul_right score_stride (by omega)
  have hEnd : i2 * score_stride + k2 < (i2 + 1) * score_stride := by
    rw [Nat.succ_mul]
    omega
  exact ⟨by omega, hHistDisj, by omega⟩

/-- Pass 1 CTA grid `ceil((pos0 + b) / 256)` covers every valid key `k < pos0 + i + 1` for all `i < b`. -/
theorem nc_verify_idx_share_grid_covers_all_valid_keys_1292
    (pos0 b i k : Nat) (hI : i < b) (hK : k < pos0 + i + 1) :
    let gridX := (pos0 + b + 255) / ncVerifyIdxShareCtaKeys1292
    k < gridX * ncVerifyIdxShareCtaKeys1292 ∧ k / ncVerifyIdxShareCtaKeys1292 < gridX := by
  dsimp only
  unfold ncVerifyIdxShareCtaKeys1292
  omega

/-- Row score slice byte offset `i * score_stride * 4` is 16-byte (`float4`) aligned whenever `score_stride % 4 = 0`. -/
theorem nc_verify_idx_share_float4_aligned_1292
    (i score_stride : Nat) (hAlign : score_stride % 4 = 0) :
    (i * score_stride * 4) % 16 = 0 ∧ ncVerifyIdxShareAlign1292 = 4 := by
  obtain ⟨q, hq⟩ : ∃ q, score_stride = 4 * q := ⟨score_stride / 4, by omega⟩
  rw [hq]
  have hEq : i * (4 * q) * 4 = 16 * (i * q) := by
    rw [Nat.mul_comm 4 q, ← Nat.mul_assoc i q 4, Nat.mul_assoc (i * q) 4 4, Nat.mul_comm]
  rw [hEq]
  exact ⟨Nat.mul_mod_right 16 (i * q), rfl⟩

/-- Exact logical INT8 key + FP32 scale read reduction at `64K` (`P = 65536`), `B = 4`, `8` DSA layers
    (`132 B/key`): `276,834,624 -> 69,210,240 B` (`-207,624,384 B` ≈ `-198.01 MiB/step`, `4.00x`). -/
theorem nc_verify_idx_share_logical_bytes_saved_1292 :
    let keyScaleBytes := 128 + 4
    let dsaLayers := 8
    let baseBytes := dsaLayers * keyScaleBytes * (65537 + 65538 + 65539 + 65540)
    let sharedBytes := dsaLayers * keyScaleBytes * 65540
    baseBytes = 276834624 ∧
    sharedBytes = 69210240 ∧
    baseBytes - sharedBytes = 207624384 := by
  decide

def nemoChonkVerifyIdxShare1292Fns : List FnDecl :=
  [ irNcDsaVerifyIdxShareEligible1292Fn
  , irNcDsaVerifyIdxShareGridX1292Fn ]

end LeanSonic.Proofs.NemoChonkVerifyIdxShare1292
