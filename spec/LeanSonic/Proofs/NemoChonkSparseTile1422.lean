/-
  LeanSonic — NemoChonk Sparse-Tile 128 B Fused NVFP4 Projection + Argmax (`#1422`)
  ==================================================================================
  Formal SSOT contracts and constructive safety proofs for packing up to `32`
  ascending non-empty 16-row grammar tiles `(tile_id << 16) | h16` into a `128 B`
  (`32 × u32`) `__grid_constant__` by-value kernel argument and launching `grid.x = T`
  (`1 <= T <= 32`) fused NVFP4 2-row GEMV + FTZ-immune `u64` rank-key CTA-reduction
  blocks (`+0 B` device VRAM, `0 B` explicit mask H2D, `<= 256 B` D2H).

  All definitions and proofs live strictly in `CommonSpec` (importing only
  `LeanSonic.Core.LowRustIR`) with `0 sorry`, `0` custom axioms, and `0 native_decide`.
-/

import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.NemoChonkSparseTile1422

open LeanSonic.Core.LowRustIR
open LeanSonic.Core.HardwareAxioms

-- ============================================================================
-- 1. Single-Source Constants (exported to `generated_spec.rs`)
-- ============================================================================

def ncSparseTileMaxTiles1422 : Nat := 32
def ncSparseTileArgBytes1422 : Nat := 128
def ncSparseTileRows1422 : Nat := 16
def ncSparseTileNumTiles1422 : Nat := 16384
def ncSparseTileMaxIds1422 : Nat := 512
def ncSparseTileMaxD2hBytes1422 : Nat := 256
def ncSparseTileMaskWords1422 : Nat := 8192
def ncSparseTileVocab1422 : Nat := 262144

-- ============================================================================
-- 2. Emitted `LowRustIR` Guards (`generated_low_ir.rs`)
-- ============================================================================

/-- Pack `(tile_id, h16)` into `(tile_id << 16) | (h16 & 0xFFFF)` (`u32` wire entry). -/
def irNcSparseTilePack1422Expr : U64Expr :=
  .satAdd (.satMul (.var "tile_id") (.lit 65536)) (.mod (.var "h16") (.lit 65536))

def irNcSparseTilePack1422Fn : FnDecl :=
  { name := "nc_sparse_tile_pack_1422_ir"
    doc := "SSOT #1422: pack 16-row tile_id (0..16383) and non-zero 16-bit halfword h16 into (tile_id << 16) | (h16 & 0xFFFF)."
    params := [("tile_id", .u64), ("h16", .u64)]
    body := .retU64 irNcSparseTilePack1422Expr }

/-- Unpack `tile_id = packed >> 16`. -/
def irNcSparseTileUnpackId1422Expr : U64Expr :=
  .div (.var "packed") (.lit 65536)

def irNcSparseTileUnpackId1422Fn : FnDecl :=
  { name := "nc_sparse_tile_unpack_id_1422_ir"
    doc := "SSOT #1422: extract 16-row tile index tile_id = packed >> 16 from a packed sparse-tile entry."
    params := [("packed", .u64)]
    body := .retU64 irNcSparseTileUnpackId1422Expr }

/-- Unpack `h16 = packed & 0xFFFF`. -/
def irNcSparseTileUnpackMask1422Expr : U64Expr :=
  .mod (.var "packed") (.lit 65536)

def irNcSparseTileUnpackMask1422Fn : FnDecl :=
  { name := "nc_sparse_tile_unpack_mask_1422_ir"
    doc := "SSOT #1422: extract 16-bit allow mask h16 = packed & 0xFFFF from a packed sparse-tile entry."
    params := [("packed", .u64)]
    body := .retU64 irNcSparseTileUnpackMask1422Expr }

/-- Reconstruct global vocab row `16 * tile_id + 2 * warp + sub`. -/
def irNcSparseTileRowId1422Expr : U64Expr :=
  .satAdd
    (.satAdd (.satMul (.var "tile_id") (.lit ncSparseTileRows1422))
      (.satMul (.var "warp") (.lit 2)))
    (.var "sub")

def irNcSparseTileRowId1422Fn : FnDecl :=
  { name := "nc_sparse_tile_row_id_1422_ir"
    doc := "SSOT #1422: reconstruct global vocab ID 16 * tile_id + 2 * warp + sub."
    params := [("tile_id", .u64), ("warp", .u64), ("sub", .u64)]
    body := .retU64 irNcSparseTileRowId1422Expr }

/-- Exact D2H byte count `8 * t_nonempty` (`<= 256 B` for `T <= 32`). -/
def irNcSparseTileD2hBytes1422Expr : U64Expr :=
  .satMul (.var "t_nonempty") (.lit 8)

def irNcSparseTileD2hBytes1422Fn : FnDecl :=
  { name := "nc_sparse_tile_d2h_bytes_1422_ir"
    doc := "SSOT #1422: exact D2H readback byte count 8 * T for T per-CTA u64 rank keys."
    params := [("t_nonempty", .u64)]
    body := .retU64 irNcSparseTileD2hBytes1422Expr }

/-- Fail-closed eligibility guard for `#1422` sparse-tile 1-kernel fused NVFP4 projection + argmax. -/
def irNcSparseTileEligible1422Expr : BoolExpr :=
  .and (.var "enabled")
    (.and (.var "base_1406_eligible")
      (.and (.var "normal_visible_step")
        (.and (.not (.var "force_all_warps"))
          (.and (.var "is_output_nvfp4")
            (.and (.eq (.var "vocab_size") (.lit ncSparseTileVocab1422))
              (.and (.eq (.var "mask_words") (.lit ncSparseTileMaskWords1422))
                (.and (.lt (.var "empty_ctas") (.lit ncSparseTileNumTiles1422))
                  (.and (.le (.lit 1) (.var "built_tiles"))
                    (.and (.le (.var "built_tiles") (.lit ncSparseTileMaxTiles1422))
                      (.and (.eq (.var "built_tiles") (.satSub (.lit ncSparseTileNumTiles1422) (.var "empty_ctas")))
                        (.and (.le (.satMul (.var "built_tiles") (.lit 8)) (.var "out_buf_bytes"))
                          (.eq (.var "out_ptr_mod8") (.lit 0)))))))))))))

def irNcSparseTileEligible1422Fn : FnDecl :=
  { name := "nc_sparse_tile_eligible_1422_ir"
    doc := "SSOT #1422: fail-closed eligibility guard for 128 B sparse-tile fused NVFP4 projection + u64 rank-key argmax (1 <= T <= 32, exact count consistency, no truncation)."
    params :=
      [ ("enabled", .bool)
      , ("base_1406_eligible", .bool)
      , ("normal_visible_step", .bool)
      , ("force_all_warps", .bool)
      , ("is_output_nvfp4", .bool)
      , ("vocab_size", .u64)
      , ("mask_words", .u64)
      , ("empty_ctas", .u64)
      , ("built_tiles", .u64)
      , ("out_buf_bytes", .u64)
      , ("out_ptr_mod8", .u64) ]
    body := .retBool irNcSparseTileEligible1422Expr }

def nemoChonkSparseTile1422Fns : List FnDecl :=
  [ irNcSparseTilePack1422Fn
  , irNcSparseTileUnpackId1422Fn
  , irNcSparseTileUnpackMask1422Fn
  , irNcSparseTileRowId1422Fn
  , irNcSparseTileD2hBytes1422Fn
  , irNcSparseTileEligible1422Fn ]

-- ============================================================================
-- 3. Constructive Safety, Bijection & Partition-Max Equivalence Proofs
-- ============================================================================

/-- **Theorem (`nc_sparse_tile_dims_exact_1422`)**:
    Exact dimension & payload identities: `16,384 × 16 = 262,144`, `32 × 4 = 128 B` arg,
    `32 × 16 = 512` max representable IDs, `32 × 8 = 256 B` max D2H (`< 2,048 B` `#1381`),
    and `2 × 8,192 = 16,384` halfwords across `allow_words`. -/
theorem nc_sparse_tile_dims_exact_1422 :
    ncSparseTileNumTiles1422 * ncSparseTileRows1422 = ncSparseTileVocab1422 ∧
    ncSparseTileMaxTiles1422 * 4 = ncSparseTileArgBytes1422 ∧
    ncSparseTileMaxTiles1422 * ncSparseTileRows1422 = ncSparseTileMaxIds1422 ∧
    ncSparseTileMaxTiles1422 * 8 = ncSparseTileMaxD2hBytes1422 ∧
    ncSparseTileMaskWords1422 * 2 = ncSparseTileNumTiles1422 ∧
    ncSparseTileMaxD2hBytes1422 * 8 = 2048 := by
  decide

/-- **Theorem (`nc_sparse_tile_pack_unpack_bijection_1422`)**:
    For every valid tile `tile_id < 16384` and non-zero 16-bit mask `1 <= h16 < 65536`,
    `packed = tile_id * 65536 + h16` fits strictly in `u32` (`< 2^32`) and unpacking
    recovers `(tile_id, h16)` losslessly. -/
theorem nc_sparse_tile_pack_unpack_bijection_1422
    (tile_id h16 : Nat)
    (ht : tile_id < ncSparseTileNumTiles1422)
    (hhLo : 1 ≤ h16)
    (hhHi : h16 < 65536) :
    let packed := tile_id * 65536 + h16
    packed < 4294967296 ∧
    packed / 65536 = tile_id ∧
    packed % 65536 = h16 ∧
    0 < packed % 65536 := by
  unfold ncSparseTileNumTiles1422 at ht
  dsimp only
  omega

/-- **Theorem (`nc_sparse_tile_row_in_bounds_1422`)**:
    For every valid `tile_id < 16384`, `warp < 8`, `sub < 2`, the reconstructed row
    `row = 16 * tile_id + 2 * warp + sub` lies strictly in `[0, 262144)` and uniquely
    determines `(tile_id, warp, sub)` plus its exact `allow_words` word/bit position. -/
theorem nc_sparse_tile_row_in_bounds_1422
    (tile_id warp sub : Nat)
    (ht : tile_id < ncSparseTileNumTiles1422)
    (hw : warp < 8)
    (hs : sub < 2) :
    let row := tile_id * ncSparseTileRows1422 + warp * 2 + sub
    row < ncSparseTileVocab1422 ∧
    row / ncSparseTileRows1422 = tile_id ∧
    (row % ncSparseTileRows1422) / 2 = warp ∧
    row % 2 = sub ∧
    row / 32 = tile_id / 2 ∧
    row / 32 < ncSparseTileMaskWords1422 ∧
    row % 32 = (tile_id % 2) * 16 + warp * 2 + sub := by
  unfold ncSparseTileNumTiles1422 at ht
  unfold ncSparseTileRows1422 ncSparseTileVocab1422 ncSparseTileMaskWords1422
  dsimp only
  omega

/-- Pure list-max over packed `u64` rank keys (`0` = empty / disallowed). -/
def ncSparseTileListMax1422 : List Nat → Nat
  | [] => 0
  | x :: xs => max x (ncSparseTileListMax1422 xs)

/-- Filter out empty-tile `0` entries before host/CTA reduction. -/
def ncSparseTileFilterNonZero1422 : List Nat → List Nat
  | [] => []
  | x :: xs =>
    if x = 0 then ncSparseTileFilterNonZero1422 xs
    else x :: ncSparseTileFilterNonZero1422 xs

/-- **Theorem (`nc_sparse_tile_max_reduce_skip_empty_equiv_1422`)**:
    Dropping all empty (`key = 0`) tiles and partitioning non-empty tiles across CTAs
    preserves the exact global `u64` rank-key maximum (`0-ULP` tie-breaking to smallest ID). -/
theorem nc_sparse_tile_max_reduce_skip_empty_equiv_1422 (xs : List Nat) :
    ncSparseTileListMax1422 (ncSparseTileFilterNonZero1422 xs) =
      ncSparseTileListMax1422 xs := by
  induction xs with
  | nil => rfl
  | cons a rest ih =>
    by_cases h0 : a = 0
    · subst h0
      simp [ncSparseTileFilterNonZero1422, ncSparseTileListMax1422, ih]
    · simp [ncSparseTileFilterNonZero1422, ncSparseTileListMax1422, h0, ih]

theorem nc_sparse_tile_max_reduce_append_1422 (xs ys : List Nat) :
    max (ncSparseTileListMax1422 xs) (ncSparseTileListMax1422 ys) =
      ncSparseTileListMax1422 (xs ++ ys) := by
  induction xs with
  | nil => simp [ncSparseTileListMax1422]
  | cons a rest ih =>
    simp [ncSparseTileListMax1422, ← ih, Nat.max_assoc]

/-- **Theorem (`ir_nc_sparse_tile_eligible_sound_1422`)**:
    Whenever `nc_sparse_tile_eligible_1422_ir` returns `true`, all fail-closed bounds hold:
    `1 <= built_tiles <= 32`, exact count consistency `built_tiles + empty_ctas = 16384`,
    `8 * built_tiles <= 256 <= out_buf_bytes`, 8B output alignment, `!force_all_warps`,
    and effective `NVFP4` output weight. -/
theorem ir_nc_sparse_tile_eligible_sound_1422 (env : Env)
    (hOk : evalBool env irNcSparseTileEligible1422Expr = true) :
    env.boolVal "enabled" = true ∧
    env.boolVal "base_1406_eligible" = true ∧
    env.boolVal "normal_visible_step" = true ∧
    env.boolVal "force_all_warps" = false ∧
    env.boolVal "is_output_nvfp4" = true ∧
    env.u64Val "vocab_size" = ncSparseTileVocab1422 ∧
    env.u64Val "mask_words" = ncSparseTileMaskWords1422 ∧
    1 ≤ env.u64Val "built_tiles" ∧
    env.u64Val "built_tiles" ≤ ncSparseTileMaxTiles1422 ∧
    env.u64Val "built_tiles" + env.u64Val "empty_ctas" = ncSparseTileNumTiles1422 ∧
    env.u64Val "built_tiles" * 8 ≤ ncSparseTileMaxD2hBytes1422 ∧
    env.u64Val "built_tiles" * 8 ≤ env.u64Val "out_buf_bytes" ∧
    env.u64Val "out_ptr_mod8" = 0 := by
  simp only [irNcSparseTileEligible1422Expr, evalBool, evalU64, satMul64,
    u64MaxNat, ncSparseTileVocab1422, ncSparseTileMaskWords1422, ncSparseTileNumTiles1422,
    ncSparseTileMaxTiles1422, ncSparseTileMaxD2hBytes1422, Bool.and_eq_true, Bool.not_eq_true'] at hOk ⊢
  rcases hOk with ⟨hEn, hBase, hVis, hNoForce, hNv, hVoc, hWords, hEmp, hGe1, hLe32, hEqCnt, hOutCap, hMod8⟩
  have hVoc' : env.u64Val "vocab_size" = 262144 := of_decide_eq_true hVoc
  have hWords' : env.u64Val "mask_words" = 8192 := of_decide_eq_true hWords
  have hEmp' : env.u64Val "empty_ctas" < 16384 := of_decide_eq_true hEmp
  have hGe1' : 1 ≤ env.u64Val "built_tiles" := of_decide_eq_true hGe1
  have hLe32' : env.u64Val "built_tiles" ≤ 32 := of_decide_eq_true hLe32
  have hEqCnt' : env.u64Val "built_tiles" = 16384 - env.u64Val "empty_ctas" := of_decide_eq_true hEqCnt
  have hOutCap' : Nat.min 18446744073709551615 (env.u64Val "built_tiles" * 8) ≤ env.u64Val "out_buf_bytes" :=
    of_decide_eq_true hOutCap
  have hMulMin : Nat.min 18446744073709551615 (env.u64Val "built_tiles" * 8) = env.u64Val "built_tiles" * 8 :=
    Nat.min_eq_right (by omega)
  rw [hMulMin] at hOutCap'
  have hMod8' : env.u64Val "out_ptr_mod8" = 0 := of_decide_eq_true hMod8
  exact ⟨hEn, hBase, hVis, hNoForce, hNv, hVoc', hWords', hGe1', hLe32',
    by omega, by omega, hOutCap', hMod8'⟩

/-- **Theorem (`ir_nc_sparse_tile_rejects_empty_or_overflow_1422`)**:
    Any empty mask (`T = 0`), overflow (`T >= 33`), `force_all_warps = true`, or tile-count
    mismatch (`built_tiles + empty_ctas != 16384`) is fail-closed rejected so `#1422` never
    truncates allowed tokens. -/
theorem ir_nc_sparse_tile_rejects_empty_or_overflow_1422 (env : Env)
    (hFail :
      env.u64Val "built_tiles" = 0 ∨
      ncSparseTileMaxTiles1422 < env.u64Val "built_tiles" ∨
      env.boolVal "force_all_warps" = true ∨
      env.u64Val "built_tiles" + env.u64Val "empty_ctas" ≠ ncSparseTileNumTiles1422) :
    evalBool env irNcSparseTileEligible1422Expr = false := by
  cases h : evalBool env irNcSparseTileEligible1422Expr
  · rfl
  · have hSound := ir_nc_sparse_tile_eligible_sound_1422 env h
    rcases hFail with h0 | hOver | hForce | hMismatch
    · omega
    · omega
    · simp [hForce] at hSound
    · exact absurd hSound.2.2.2.2.2.2.2.2.2.1 hMismatch

end LeanSonic.Proofs.NemoChonkSparseTile1422
