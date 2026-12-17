/-
  LeanSonic — Inter-CTA Output-Tile Disjointness & Panic-Free DeviceBuf DMA Contracts (`#1092`)
  ============================================================================================
  Clean-room formal verification inspired by:
    - LePallas (`arXiv:2612.14168`, CC BY 4.0): inter-CTA output-tile disjointness (no
      output-block revisit across blocks or tile iterations),
    - Aegis (`arXiv:2610.38174`, CC BY 4.0) & Kani (`model-checking/kani`, Apache-2.0,
      `arXiv:2607.01504`): fixed-width overflow-free & panic-free Rust FFI DMA contracts.
  Zero external code copied.

  Machine-checked Lean 4 proofs (`0 sorry`, `0 native_decide`, `0` custom axioms) for:
    1. `validateOutputTilePartition`: monotone non-overlapping CTA output tile slices
       `∀ i < j < gridTiles, i * strideElems + tileElems ≤ j * strideElems`, strict or
       guarded-tail bounds, and `u64::MAX` wrap-freedom using division-based checks.
    2. `validateDeviceCopyRange`: overflow-free and panic-free Host⇄Device DMA bounds
       (`offsetBytes + copyBytes ≤ bufByteLen ∧ basePtr + offsetBytes + copyBytes ≤ u64MaxNat`).
    3. Universal `LowRustIR` equivalence theorems for both emitted Rust SSOT predicates.
-/

import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.PtxOutputTileDma1092

open LeanSonic.Core.LowRustIR
open LeanSonic.Core.HardwareAxioms

-- ============================================================================
-- 1. Pure Mathematical Specifications (`Nat`, Overflow-Free on `u64`)
-- ============================================================================

/-- Issue `#1092`: Overflow-free CTA output-tile partition contract.
    Guarantees every tile `t ∈ [0, gridTiles)` writes `[t * strideElems, t * strideElems + tileElems)`
    with:
      - `0 < gridTiles`, `0 < tileElems`, `tileElems ≤ strideElems`, `0 < totalElems`,
      - `allowGuardedTail = false`: `(gridTiles - 1) * strideElems + tileElems ≤ totalElems`
        (strictly in-bounds without per-thread tail clamp),
      - `allowGuardedTail = true`: `(gridTiles - 1) * strideElems < totalElems` and
        `(gridTiles - 1) * strideElems + tileElems ≤ u64MaxNat` (non-empty guarded tail,
        zero `u64` offset wrap). -/
def validateOutputTilePartition
    (gridTiles tileElems totalElems strideElems : Nat) (allowGuardedTail : Bool) : Bool :=
  let lastTile := gridTiles - 1
  decide (0 < gridTiles) &&
  decide (0 < tileElems) &&
  decide (tileElems ≤ strideElems) &&
  decide (0 < totalElems) &&
  decide (tileElems ≤ u64MaxNat) &&
  decide (lastTile ≤ (u64MaxNat - tileElems) / strideElems) &&
  if allowGuardedTail then
    decide (lastTile ≤ (totalElems - 1) / strideElems)
  else
    decide (tileElems ≤ totalElems) &&
    decide (lastTile ≤ (totalElems - tileElems) / strideElems)

/-- Issue `#1092`: Overflow-free, panic-free Host⇄Device DMA range contract.
    Guarantees `offsetBytes + copyBytes ≤ bufByteLen` and
    `basePtr + offsetBytes + copyBytes ≤ u64MaxNat` with zero addition wraparound. -/
def validateDeviceCopyRange
    (basePtr bufByteLen offsetBytes copyBytes : Nat) : Bool :=
  decide (offsetBytes ≤ bufByteLen) &&
  decide (copyBytes ≤ bufByteLen - offsetBytes) &&
  decide (basePtr ≤ u64MaxNat) &&
  decide (offsetBytes ≤ u64MaxNat - basePtr) &&
  decide (copyBytes ≤ (u64MaxNat - basePtr) - offsetBytes)

-- ============================================================================
-- 2. Constructive Mathematical Theorems
-- ============================================================================

private theorem mul_le_of_le_div (a b c : Nat) (hb : 0 < b) (h : a ≤ c / b) :
    a * b ≤ c :=
  (Nat.le_div_iff_mul_le hb).mp h

/-- Issue `#1092`: Output-Block Revisit Freedom (Inter-CTA Disjointness) & Bounds Safety —
    whenever `validateOutputTilePartition` accepts, every pair of distinct tiles `i < j < gridTiles`
    writes strictly disjoint ranges (`end(i) ≤ start(j)`), no tile overflows `u64MaxNat`, and
    strict mode keeps every tile endpoint `≤ totalElems` (guarded-tail mode keeps every tile
    start `< totalElems`). -/
theorem output_tile_partition_disjoint_and_in_bounds_1092
    (gridTiles tileElems totalElems strideElems : Nat) (allowGuardedTail : Bool)
    (hOk : validateOutputTilePartition gridTiles tileElems totalElems strideElems allowGuardedTail = true) :
    (0 < gridTiles ∧ 0 < tileElems ∧ tileElems ≤ strideElems) ∧
    (∀ i j, i < j → j < gridTiles → i * strideElems + tileElems ≤ j * strideElems) ∧
    (∀ t, t < gridTiles → t * strideElems + tileElems ≤ u64MaxNat) ∧
    (allowGuardedTail = false → ∀ t, t < gridTiles → t * strideElems + tileElems ≤ totalElems) ∧
    (allowGuardedTail = true → ∀ t, t < gridTiles → t * strideElems < totalElems) := by
  unfold validateOutputTilePartition at hOk
  dsimp only at hOk
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hOk
  rcases hOk with ⟨⟨⟨⟨⟨⟨hGrid, hTile⟩, hStride⟩, hTot⟩, hTileU64⟩, hDivU64⟩, hMode⟩
  have hStridePos : 0 < strideElems := by omega
  have hLastU64 : (gridTiles - 1) * strideElems ≤ u64MaxNat - tileElems :=
    mul_le_of_le_div _ strideElems _ hStridePos hDivU64
  refine ⟨⟨hGrid, hTile, hStride⟩, ?_, ?_, ?_, ?_⟩
  · intro i j hij _
    have hSucc : i + 1 ≤ j := hij
    have hMul : (i + 1) * strideElems ≤ j * strideElems := Nat.mul_le_mul_right strideElems hSucc
    have hDist : i * strideElems + strideElems = (i + 1) * strideElems := by
      rw [Nat.add_mul, Nat.one_mul]
    omega
  · intro t ht
    have hLeLast : t ≤ gridTiles - 1 := by omega
    have hMul : t * strideElems ≤ (gridTiles - 1) * strideElems :=
      Nat.mul_le_mul_right strideElems hLeLast
    omega
  · intro hFalse t ht
    simp only [hFalse, Bool.false_eq_true, ↓reduceIte, Bool.and_eq_true, decide_eq_true_eq] at hMode
    rcases hMode with ⟨hTileLeTot, hDivTot⟩
    have hLastTot : (gridTiles - 1) * strideElems ≤ totalElems - tileElems :=
      mul_le_of_le_div _ strideElems _ hStridePos hDivTot
    have hLeLast : t ≤ gridTiles - 1 := by omega
    have hMul : t * strideElems ≤ (gridTiles - 1) * strideElems :=
      Nat.mul_le_mul_right strideElems hLeLast
    omega
  · intro hTrue t ht
    simp only [hTrue, ↓reduceIte, decide_eq_true_eq] at hMode
    have hLastStart : (gridTiles - 1) * strideElems ≤ totalElems - 1 :=
      mul_le_of_le_div _ strideElems _ hStridePos hMode
    have hLeLast : t ≤ gridTiles - 1 := by omega
    have hMul : t * strideElems ≤ (gridTiles - 1) * strideElems :=
      Nat.mul_le_mul_right strideElems hLeLast
    omega

/-- Issue `#1092`: Mutation-killing rejections for output-tile partition contract —
    rejects adjacent 1-element overlap (`stride = tile - 1`), strict tail OOB (`total = 255`),
    `u64` wrap multiplication (`grid = 2^32 + 1, stride = 2^32`), and zero tile/grid, while
    accepting valid tight and guarded-tail partitions. -/
theorem output_tile_partition_rejects_overlap_and_wrap_1092 :
    validateOutputTilePartition 4 64 512 63 false = false ∧
    validateOutputTilePartition 4 64 255 64 false = false ∧
    validateOutputTilePartition 4 64 255 64 true = true ∧
    validateOutputTilePartition 4 64 256 64 false = true ∧
    validateOutputTilePartition 4294967297 64 u64MaxNat 4294967296 true = false ∧
    validateOutputTilePartition 0 64 256 64 false = false ∧
    validateOutputTilePartition 4 0 256 64 false = false := by
  decide

/-- Issue `#1092`: Exact universal overflow-free equivalence for `validateDeviceCopyRange`
    plus boundary rejection witnesses (1-byte DMA overflow, `u64::MAX` offset wrap, and
    `u64::MAX` base pointer wrap). -/
theorem device_copy_range_overflow_free_1092
    (basePtr bufByteLen offsetBytes copyBytes : Nat) :
    (validateDeviceCopyRange basePtr bufByteLen offsetBytes copyBytes = true ↔
      (offsetBytes + copyBytes ≤ bufByteLen ∧
        basePtr + offsetBytes + copyBytes ≤ u64MaxNat)) ∧
    validateDeviceCopyRange 4096 1024 0 1025 = false ∧
    validateDeviceCopyRange 4096 1024 u64MaxNat 1 = false ∧
    validateDeviceCopyRange (u64MaxNat - 8) 1024 16 1 = false ∧
    validateDeviceCopyRange 4096 1024 512 512 = true := by
  refine ⟨?_, by decide, by decide, by decide, by decide⟩
  unfold validateDeviceCopyRange
  simp only [Bool.and_eq_true, decide_eq_true_eq]
  constructor <;> intro h <;> omega

-- ============================================================================
-- 3. LowRustIR Expressions & Function Declarations
-- ============================================================================

def irValidateOutputTilePartition1092Expr : BoolExpr :=
  .letU64 "last_tile" (.satSub (.var "grid_tiles") (.lit 1))
    (.and (.lt (.lit 0) (.var "grid_tiles"))
      (.and (.lt (.lit 0) (.var "tile_elems"))
        (.and (.le (.var "tile_elems") (.var "stride_elems"))
          (.and (.lt (.lit 0) (.var "total_elems"))
            (.and
              (.le (.var "last_tile")
                (.div (.satSub (.lit u64MaxNat) (.var "tile_elems")) (.var "stride_elems")))
              (.or
                (.and (.var "allow_guarded_tail")
                  (.le (.var "last_tile")
                    (.div (.satSub (.var "total_elems") (.lit 1)) (.var "stride_elems"))))
                (.and (.not (.var "allow_guarded_tail"))
                  (.and (.le (.var "tile_elems") (.var "total_elems"))
                    (.le (.var "last_tile")
                      (.div (.satSub (.var "total_elems") (.var "tile_elems"))
                        (.var "stride_elems")))))))))))

def irValidateDeviceCopyRange1092Expr : BoolExpr :=
  .and (.le (.var "offset_bytes") (.var "buf_byte_len"))
    (.and (.le (.var "copy_bytes") (.satSub (.var "buf_byte_len") (.var "offset_bytes")))
      (.and (.le (.var "offset_bytes") (.satSub (.lit u64MaxNat) (.var "base_ptr")))
        (.le (.var "copy_bytes")
          (.satSub (.satSub (.lit u64MaxNat) (.var "base_ptr")) (.var "offset_bytes")))))

def ptxOutputTileDma1092Fns : List FnDecl :=
  [ { name := "validate_output_tile_partition"
      doc := "SSOT #1092 overflow-free CTA output-tile non-overlap (no output-block revisit) & bounds contract."
      params :=
        [ ("grid_tiles", .u64), ("tile_elems", .u64), ("total_elems", .u64)
        , ("stride_elems", .u64), ("allow_guarded_tail", .bool) ]
      body := .retBool irValidateOutputTilePartition1092Expr }
  , { name := "validate_device_copy_range"
      doc := "SSOT #1092 overflow-free & panic-free Host<->Device DMA range contract (offset+copy<=buf && base+offset+copy<=u64::MAX)."
      params :=
        [ ("base_ptr", .u64), ("buf_byte_len", .u64)
        , ("offset_bytes", .u64), ("copy_bytes", .u64) ]
      body := .retBool irValidateDeviceCopyRange1092Expr } ]

-- ============================================================================
-- 4. Universal LowRustIR Equivalence Theorems
-- ============================================================================

/-- Universal LowRustIR equivalence for `validate_output_tile_partition` (`#1092`). -/
theorem ir_validate_output_tile_partition_1092_exact
    (gridTiles tileElems totalElems strideElems : Nat) (allowGuardedTail : Bool)
    (hTileU64 : tileElems ≤ u64MaxNat) :
    let env : Env :=
      { u64Val := fun s =>
          match s with
          | "grid_tiles" => gridTiles
          | "tile_elems" => tileElems
          | "total_elems" => totalElems
          | "stride_elems" => strideElems
          | _ => 0
        boolVal := fun s =>
          match s with
          | "allow_guarded_tail" => allowGuardedTail
          | _ => false }
    evalBool env irValidateOutputTilePartition1092Expr =
      validateOutputTilePartition gridTiles tileElems totalElems strideElems allowGuardedTail := by
  have hL0 : Nat.min u64MaxNat 0 = 0 := by decide
  have hL1 : Nat.min u64MaxNat 1 = 1 := by decide
  have hLU : Nat.min u64MaxNat u64MaxNat = u64MaxNat := Nat.min_self _
  unfold irValidateOutputTilePartition1092Expr validateOutputTilePartition
  simp only [evalBool, evalU64, Env.bindU64, hL0, hL1, hLU, hTileU64, decide_true, Bool.and_true]
  by_cases hStride0 : strideElems = 0
  · subst hStride0
    by_cases hTile0 : tileElems = 0
    · subst hTile0; simp
    · have hNotLe : ¬ tileElems ≤ 0 := by omega
      simp [hNotLe]
  · have hBeqF : (strideElems == 0) = false := beq_false_of_ne hStride0
    cases allowGuardedTail <;> simp [hBeqF, Bool.and_assoc]

/-- Universal LowRustIR equivalence for `validate_device_copy_range` (`#1092`). -/
theorem ir_validate_device_copy_range_1092_exact
    (basePtr bufByteLen offsetBytes copyBytes : Nat)
    (hBaseU64 : basePtr ≤ u64MaxNat) :
    let env : Env :=
      { u64Val := fun s =>
          match s with
          | "base_ptr" => basePtr
          | "buf_byte_len" => bufByteLen
          | "offset_bytes" => offsetBytes
          | "copy_bytes" => copyBytes
          | _ => 0
        boolVal := fun _ => false }
    evalBool env irValidateDeviceCopyRange1092Expr =
      validateDeviceCopyRange basePtr bufByteLen offsetBytes copyBytes := by
  have hLU : Nat.min u64MaxNat u64MaxNat = u64MaxNat := Nat.min_self _
  unfold irValidateDeviceCopyRange1092Expr validateDeviceCopyRange
  simp [evalBool, evalU64, hLU, hBaseU64, Bool.and_assoc]

end LeanSonic.Proofs.PtxOutputTileDma1092
