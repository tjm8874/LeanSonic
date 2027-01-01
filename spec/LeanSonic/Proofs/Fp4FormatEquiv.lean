/-
  LeanSonic — BitVec 4 E2M1 / E0M3 FP4 Value Mapping & Tile Selection Monotonicity
  =================================================================================
  Issue `#832` (supporting `#805` FlipQuant):
  Clean-room formal verification inspired by:
  - Velvet (`verse-lab/velvet`, Apache-2.0, CAV 2026) & Loom (`verse-lab/loom`, Apache-2.0)
  - ProofWright (`arXiv:2511.12294`)

  Models both standard NVIDIA Blackwell NVFP4 (`E2M1`: `{0, 0.5, 1, 1.5, 2, 3, 4, 6}`)
  and FlipQuant uniform 4-bit FP4 (`E0M3`: `{0, 6/7, 12/7, 18/7, 24/7, 30/7, 36/7, 6}`)
  on the exact shared integer grid scaled by `14` (`[-84, +84]` corresponding to `[-6, +6]`),
  proving sign-bit symmetry, signed-zero uniqueness, nibble pack/unpack losslessness,
  uniform E0M3 step linearity, and strict tile-level format-selection error monotonicity
  (`tileErr (selectFormat xs) xs ≤ tileErr .e2m1 xs`).

  All theorems are 100% kernel-checked (`0 sorry`, `0 native_decide`, `0 _native.bv_decide`,
  `0` custom axioms) and accepted by `leanchecker` and `con-ron --verified`.
-/

namespace LeanSonic.Proofs.Fp4FormatEquiv

/-- Supported 4-bit FP4 tile quantization formats (`E2M1` = standard NVFP4, `E0M3` = uniform grid). -/
inductive Fp4Format where
  | e2m1
  | e0m3
deriving DecidableEq, Repr

/-- Exact `14×` scaled non-negative magnitude table for `E2M1`:
    `14 × {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0} = {0, 7, 14, 21, 28, 42, 56, 84}`. -/
def decodeE2m1MagX14 (mag : BitVec 3) : Nat :=
  match mag.toNat with
  | 0 => 0
  | 1 => 7
  | 2 => 14
  | 3 => 21
  | 4 => 28
  | 5 => 42
  | 6 => 56
  | _ => 84

/-- Exact `14×` scaled non-negative magnitude table for uniform `E0M3`:
    `14 × {0, 6/7, 12/7, 18/7, 24/7, 30/7, 36/7, 6} = {0, 12, 24, 36, 48, 60, 72, 84}`. -/
def decodeE0m3MagX14 (mag : BitVec 3) : Nat :=
  mag.toNat * 12

/-- Signed `14×` scaled integer decode map for any `BitVec 4` code in `E2M1` or `E0M3`.
    Bit 3 is the sign bit (`1` = negative), bits `0..2` are the 3-bit magnitude index. -/
def decodeFp4X14 (fmt : Fp4Format) (b : BitVec 4) : Int :=
  let mag : BitVec 3 := b.setWidth 3
  let mNat : Nat := match fmt with
    | .e2m1 => decodeE2m1MagX14 mag
    | .e0m3 => decodeE0m3MagX14 mag
  if b.getLsbD 3 then -Int.ofNat mNat else Int.ofNat mNat

/-- Exhaustive list of all 16 `BitVec 4` codes (`0#4 .. 15#4`). -/
def allBitVec4 : List (BitVec 4) :=
  [ 0#4, 1#4, 2#4, 3#4, 4#4, 5#4, 6#4, 7#4
  , 8#4, 9#4, 10#4, 11#4, 12#4, 13#4, 14#4, 15#4 ]

/-- Exhaustive 16-case helper over `BitVec 4` (pure kernel reduction, 0 `native_decide`). -/
private theorem forall_bitvec4 (P : BitVec 4 → Prop)
    (h0 : P 0#4) (h1 : P 1#4) (h2 : P 2#4) (h3 : P 3#4)
    (h4 : P 4#4) (h5 : P 5#4) (h6 : P 6#4) (h7 : P 7#4)
    (h8 : P 8#4) (h9 : P 9#4) (h10 : P 10#4) (h11 : P 11#4)
    (h12 : P 12#4) (h13 : P 13#4) (h14 : P 14#4) (h15 : P 15#4) :
    ∀ b : BitVec 4, P b := by
  intro b
  have hlt : b.toNat < 16 := b.isLt
  have hEq : b = BitVec.ofNat 4 b.toNat := by
    apply BitVec.eq_of_toNat_eq
    simp
  rw [hEq]
  match b.toNat, hlt with
  | 0, _ => exact h0
  | 1, _ => exact h1
  | 2, _ => exact h2
  | 3, _ => exact h3
  | 4, _ => exact h4
  | 5, _ => exact h5
  | 6, _ => exact h6
  | 7, _ => exact h7
  | 8, _ => exact h8
  | 9, _ => exact h9
  | 10, _ => exact h10
  | 11, _ => exact h11
  | 12, _ => exact h12
  | 13, _ => exact h13
  | 14, _ => exact h14
  | 15, _ => exact h15
  | n + 16, h => omega

/-- **Theorem 1 (`fp4_sign_flip_symmetry`)**: Flipping the sign bit (`b ^^^ 8#4`) negates
    the decoded value for EVERY `BitVec 4` code in BOTH `E2M1` and `E0M3`. -/
theorem fp4_sign_flip_symmetry (fmt : Fp4Format) (b : BitVec 4) :
    decodeFp4X14 fmt (b ^^^ 8#4) = -decodeFp4X14 fmt b := by
  cases fmt <;> revert b <;>
    exact forall_bitvec4 _ rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl

/-- **Theorem 2 (`fp4_signed_zero_unique`)**: For both `E2M1` and `E0M3`, `0#4` (`+0`) and
    `8#4` (`-0`) are the exact and unique encodings of `0`. -/
theorem fp4_signed_zero_unique (fmt : Fp4Format) (b : BitVec 4) :
    decodeFp4X14 fmt b = 0 ↔ (b = 0#4 ∨ b = 8#4) := by
  cases fmt <;> revert b <;>
    exact forall_bitvec4 _ (by decide) (by decide) (by decide) (by decide)
      (by decide) (by decide) (by decide) (by decide)
      (by decide) (by decide) (by decide) (by decide)
      (by decide) (by decide) (by decide) (by decide)

/-- **Theorem 3 (`fp4_shared_dynamic_range_x14`)**: Every `E2M1` and `E0M3` code decodes
    strictly within the shared dynamic range `[-84, +84]` (`[-6.0, +6.0]` scaled by `14`),
    with identical extremal endpoints `7#4 ↦ +84` and `15#4 ↦ -84`. -/
theorem fp4_shared_dynamic_range_x14 (fmt : Fp4Format) (b : BitVec 4) :
    (-84 ≤ decodeFp4X14 fmt b ∧ decodeFp4X14 fmt b ≤ 84) ∧
    decodeFp4X14 fmt 7#4 = 84 ∧ decodeFp4X14 fmt 15#4 = -84 := by
  cases fmt <;> revert b <;>
    exact forall_bitvec4 _ (by decide) (by decide) (by decide) (by decide)
      (by decide) (by decide) (by decide) (by decide)
      (by decide) (by decide) (by decide) (by decide)
      (by decide) (by decide) (by decide) (by decide)

/-- **Theorem 4 (`fp4_e0m3_uniform_step_12`)**: Consecutive non-negative `E0M3` magnitudes
    advance by exact uniform step `12` (`6/7` in original scale). -/
theorem fp4_e0m3_uniform_step_12 (m : Nat) (hm : m < 7) :
    decodeE0m3MagX14 (BitVec.ofNat 3 (m + 1)) = decodeE0m3MagX14 (BitVec.ofNat 3 m) + 12 := by
  unfold decodeE0m3MagX14
  simp only [BitVec.toNat_ofNat]
  rw [Nat.mod_eq_of_lt (by omega), Nat.mod_eq_of_lt (by omega)]
  omega

/-- **Theorem 5 (`fp4_e2m1_and_e0m3_positive_monotone`)**: Non-negative magnitude tables for
    both `E2M1` and `E0M3` are strictly increasing on `0..7`. -/
theorem fp4_e2m1_and_e0m3_positive_monotone (m : Nat) (hm : m < 7) :
    decodeE2m1MagX14 (BitVec.ofNat 3 m) < decodeE2m1MagX14 (BitVec.ofNat 3 (m + 1)) ∧
    decodeE0m3MagX14 (BitVec.ofNat 3 m) < decodeE0m3MagX14 (BitVec.ofNat 3 (m + 1)) := by
  match m, hm with
  | 0, _ => decide
  | 1, _ => decide
  | 2, _ => decide
  | 3, _ => decide
  | 4, _ => decide
  | 5, _ => decide
  | 6, _ => decide

/-- Pack two 4-bit FP4 codes (`lo` in bits `0..3`, `hi` in bits `4..7`) into one byte. -/
def packFp4Byte (lo hi : BitVec 4) : BitVec 8 :=
  (hi.setWidth 8 <<< 4) ||| lo.setWidth 8

def unpackFp4Lo (byte : BitVec 8) : BitVec 4 := byte.setWidth 4
def unpackFp4Hi (byte : BitVec 8) : BitVec 4 := (byte >>> 4).setWidth 4

/-- **Theorem 6 (`fp4_pack_unpack_preserves_decoded_values`)**: Packing and unpacking two
    4-bit FP4 codes is bit-exact and value-preserving for BOTH `E2M1` and `E0M3`. -/
theorem fp4_pack_unpack_preserves_decoded_values (fmt : Fp4Format) (lo hi : BitVec 4) :
    unpackFp4Lo (packFp4Byte lo hi) = lo ∧
    unpackFp4Hi (packFp4Byte lo hi) = hi ∧
    decodeFp4X14 fmt (unpackFp4Lo (packFp4Byte lo hi)) = decodeFp4X14 fmt lo ∧
    decodeFp4X14 fmt (unpackFp4Hi (packFp4Byte lo hi)) = decodeFp4X14 fmt hi := by
  have hLo : unpackFp4Lo (packFp4Byte lo hi) = lo := by
    ext i hiLt
    simp [packFp4Byte, unpackFp4Lo]
  have hHi : unpackFp4Hi (packFp4Byte lo hi) = hi := by
    ext i hiLt
    have h1 : 4 + i < 8 := by omega
    have h2 : ¬(4 + i < 4) := by omega
    simp [packFp4Byte, unpackFp4Hi, h1, h2, hiLt]
  refine ⟨hLo, hHi, ?_, ?_⟩
  · rw [hLo]
  · rw [hHi]

/-! ## Tile-Level Quantization Error & FlipQuant Format Selection Monotonicity -/

/-- Exact non-negative squared quantization error `(x - q)^2` on the `14×` integer grid. -/
def sqErr (x q : Int) : Nat :=
  let d := x - q
  (d * d).toNat

/-- Minimum squared quantization error over all 16 codes in `fmt` for a single scalar `x`. -/
def bestCodeErr (fmt : Fp4Format) (x : Int) : Nat :=
  allBitVec4.foldl (fun best b => Nat.min best (sqErr x (decodeFp4X14 fmt b))) (sqErr x 0)

/-- Total squared quantization error across an MMA tile `xs` under format `fmt`. -/
def tileErr (fmt : Fp4Format) (xs : List Int) : Nat :=
  xs.foldl (fun acc x => acc + bestCodeErr fmt x) 0

/-- Tile-level FlipQuant format selector: chooses `E0M3` iff it strictly lowers tile error
    relative to standard `E2M1` (tie-breaking conservatively to standard `E2M1`). -/
def selectFormat (xs : List Int) : Fp4Format :=
  if tileErr .e0m3 xs < tileErr .e2m1 xs then .e0m3 else .e2m1

/-- **Theorem 7 (`fp4_selectFormat_error_monotone_le_e2m1`)**: For ANY tile `xs : List Int`,
    tile-level format selection NEVER worsens quantization error relative to standard `E2M1`. -/
theorem fp4_selectFormat_error_monotone_le_e2m1 (xs : List Int) :
    tileErr (selectFormat xs) xs ≤ tileErr .e2m1 xs := by
  unfold selectFormat
  split
  · rename_i hlt
    exact Nat.le_of_lt hlt
  · exact Nat.le_refl _

/-- **Theorem 8 (`fp4_selectFormat_globally_optimal`)**: For ANY tile `xs : List Int` and
    ANY format `fmt ∈ {E2M1, E0M3}`, `selectFormat xs` achieves the global minimum tile error. -/
theorem fp4_selectFormat_globally_optimal (xs : List Int) (fmt : Fp4Format) :
    tileErr (selectFormat xs) xs ≤ tileErr fmt xs := by
  unfold selectFormat
  cases fmt
  · split
    · rename_i hlt; exact Nat.le_of_lt hlt
    · exact Nat.le_refl _
  · split
    · exact Nat.le_refl _
    · rename_i hge; omega

/-- Helper: `sqErr (-x) (-q) = sqErr x q`. -/
private theorem sqErr_neg (x q : Int) : sqErr (-x) (-q) = sqErr x q := by
  dsimp only [sqErr]
  have h : (-x - -q) * (-x - -q) = (x - q) * (x - q) := by
    have h1 : -x - -q = -(x - q) := by omega
    rw [h1, Int.neg_mul_neg]
  rw [h]

private theorem foldl_min_shift (f : BitVec 4 → Nat) (l : List (BitVec 4)) (init : Nat) :
    l.foldl (fun best b => Nat.min best (f b)) init ≤ init := by
  induction l generalizing init with
  | nil => exact Nat.le_refl _
  | cons hd tl ih =>
    simp only [List.foldl_cons]
    exact Nat.le_trans (ih _) (Nat.min_le_left _ _)

/-- **Theorem 9 (`fp4_bestCodeErr_zero_on_grid`)**: Every exact grid point `decodeFp4X14 fmt b`
    has strictly `0` quantization error under `fmt`. -/
theorem fp4_bestCodeErr_zero_on_grid (fmt : Fp4Format) (b : BitVec 4) :
    bestCodeErr fmt (decodeFp4X14 fmt b) = 0 := by
  cases fmt <;> revert b <;>
    exact forall_bitvec4 _ (by decide) (by decide) (by decide) (by decide)
      (by decide) (by decide) (by decide) (by decide)
      (by decide) (by decide) (by decide) (by decide)
      (by decide) (by decide) (by decide) (by decide)

/-- **Theorem 10 (`fp4_strict_separation_witnesses`)**:
    1. On a uniform-grid tile (`±{36, 48, 60, 72}`), `E0M3` achieves `0` error vs `E2M1` error `> 0`,
       and `selectFormat` strictly selects `.e0m3`.
    2. On an outlier-heavy tile (`±{7, 14, 21, 84}`), `E2M1` achieves `0` error vs `E0M3` error `> 0`,
       and `selectFormat` strictly selects `.e2m1`. -/
theorem fp4_strict_separation_witnesses :
    let uniformTile : List Int := [36, 48, 60, 72, -36, -48, -60, -72]
    let outlierTile : List Int := [7, 14, 21, 84, -7, -14, -21, -84]
    tileErr .e0m3 uniformTile = 0 ∧
    0 < tileErr .e2m1 uniformTile ∧
    selectFormat uniformTile = .e0m3 ∧
    tileErr .e2m1 outlierTile = 0 ∧
    0 < tileErr .e0m3 outlierTile ∧
    selectFormat outlierTile = .e2m1 := by
  decide

/-- **Theorem 11 (`fp4_sqErr_sign_invariant`)**: Negating both input and grid point preserves
    squared quantization error identically (supporting symmetric tile negation). -/
theorem fp4_sqErr_sign_invariant (fmt : Fp4Format) (x : Int) (b : BitVec 4) :
    sqErr (-x) (decodeFp4X14 fmt (b ^^^ 8#4)) = sqErr x (decodeFp4X14 fmt b) := by
  rw [fp4_sign_flip_symmetry]
  exact sqErr_neg x (decodeFp4X14 fmt b)

/-! ## Issue `#1749`: Register-Level Integer Shift-and-Add (`FPMA`) for `E2M1 × E4M3`
    Clean-room adaptation of TensorBridge (`arXiv:2612.39491`, CC BY 4.0 / Apache-2.0):
    models exact register-level decomposition of microscaled `E2M1 (BitVec 4) × E4M3 (BitVec 8)`
    into pure integer shift-and-add significand + unbiased exponent addition (zero multiplier /
    zero SMEM LUT) and proves exact equivalence to full product decoding over ALL `16 × 256` pairs. -/

/-- Exact `2×` integer magnitude of `E2M1` (`{0, 0.5, 1, 1.5, 2, 3, 4, 6} × 2 = {0, 1, 2, 3, 4, 6, 8, 12}`). -/
def decodeE2m1MagX2 (mag : BitVec 3) : Nat :=
  match mag.toNat with
  | 0 => 0
  | 1 => 1
  | 2 => 2
  | 3 => 3
  | 4 => 4
  | 5 => 6
  | 6 => 8
  | _ => 12

/-- Exact `8×` significand of finite `E4M3` (`BitVec 8`):
    - Subnormal (`exp == 0`): significand `= mant` (`0..7`), effective biased exponent `= 1`.
    - Normal (`exp > 0`): significand `= 8 + mant` (`8..15`), effective biased exponent `= exp`. -/
def decodeE4m3SigX8 (s : BitVec 8) : Nat :=
  let exp := (s.toNat / 8) % 16
  let mant := s.toNat % 8
  if exp == 0 then mant else 8 + mant

/-- Effective biased exponent of `E4M3` (`1` for subnormal `exp == 0`, else `exp`). -/
def decodeE4m3EffExp (s : BitVec 8) : Nat :=
  let exp := (s.toNat / 8) % 16
  if exp == 0 then 1 else exp

/-- Reference exact signed significand product `(sign, |sig|, effExp)` for `E2M1 × E4M3`
    on the `16×` integer significand grid (`2×` from `E2M1` × `8×` from `E4M3`). -/
def refMulE2m1E4m3 (w : BitVec 4) (s : BitVec 8) : Bool × Nat × Nat :=
  let sign := xor (w.getLsbD 3) (s.getLsbD 7)
  let wMag := decodeE2m1MagX2 (w.setWidth 3)
  let sSig := decodeE4m3SigX8 s
  (sign, wMag * sSig, decodeE4m3EffExp s)

/-- Register-level integer shift-and-add (`FPMA`) significand multiply for `E2M1 × E4M3`:
    replaces arbitrary integer multiplication with at most ONE shift + ONE add (`<< 1`, `<< 2`,
    `<< 3`, plus at most one shifted add for `{3, 6, 12}`), matching `TensorBridge` register lowering. -/
def fpmaShiftAddMag (wMagCode : BitVec 3) (sSig : Nat) : Nat :=
  match wMagCode.toNat with
  | 0 => 0
  | 1 => sSig
  | 2 => sSig <<< 1
  | 3 => (sSig <<< 1) + sSig
  | 4 => sSig <<< 2
  | 5 => (sSig <<< 2) + (sSig <<< 1)
  | 6 => sSig <<< 3
  | _ => (sSig <<< 3) + (sSig <<< 2)

/-- Full register-level `FPMA` transform `(sign, sig, effExp)` for `E2M1 × E4M3`. -/
def fpmaShiftAddE2m1E4m3 (w : BitVec 4) (s : BitVec 8) : Bool × Nat × Nat :=
  let sign := xor (w.getLsbD 3) (s.getLsbD 7)
  let sSig := decodeE4m3SigX8 s
  (sign, fpmaShiftAddMag (w.setWidth 3) sSig, decodeE4m3EffExp s)

private theorem fpmaShiftAddMag_eq_mul (m : BitVec 3) (sig : Nat) :
    fpmaShiftAddMag m sig = decodeE2m1MagX2 m * sig := by
  have hm : m.toNat < 8 := m.isLt
  unfold fpmaShiftAddMag decodeE2m1MagX2
  match h : m.toNat, hm with
  | 0, _ => simp
  | 1, _ => simp
  | 2, _ => simp [Nat.shiftLeft_eq]; omega
  | 3, _ => simp [Nat.shiftLeft_eq]; omega
  | 4, _ => simp [Nat.shiftLeft_eq]; omega
  | 5, _ => simp [Nat.shiftLeft_eq]; omega
  | 6, _ => simp [Nat.shiftLeft_eq]; omega
  | 7, _ => simp [Nat.shiftLeft_eq]; omega
  | n + 8, hlt => omega

/-- **Theorem 12 (`fpma_shift_add_e2m1_e4m3_exact_1749`)**:
    For ALL `16` `BitVec 4` (`E2M1`) weight codes and ALL `256` `BitVec 8` (`E4M3`) scale codes
    (`4,096` combinations), register-level shift-and-add `fpmaShiftAddE2m1E4m3` matches the
    reference product `refMulE2m1E4m3` with strictly `0` error (`0-ULP` bit-exact). -/
theorem fpma_shift_add_e2m1_e4m3_exact_1749 (w : BitVec 4) (s : BitVec 8) :
    fpmaShiftAddE2m1E4m3 w s = refMulE2m1E4m3 w s := by
  unfold fpmaShiftAddE2m1E4m3 refMulE2m1E4m3
  dsimp only
  rw [fpmaShiftAddMag_eq_mul]

/-- **Theorem 13 (`fpma_shift_add_sig_bounded_1749`)**:
    Every `E2M1 × E4M3` shift-and-add significand fits strictly within `0..=180` (`<= 255`, 8-bit). -/
theorem fpma_shift_add_sig_bounded_1749 (w : BitVec 4) (s : BitVec 8) :
    (fpmaShiftAddE2m1E4m3 w s).2.1 ≤ 180 := by
  rw [fpma_shift_add_e2m1_e4m3_exact_1749]
  unfold refMulE2m1E4m3 decodeE4m3SigX8
  have hw : decodeE2m1MagX2 (w.setWidth 3) ≤ 12 := by
    unfold decodeE2m1MagX2
    split <;> omega
  have hs : (if ((s.toNat / 8) % 16 == 0) then s.toNat % 8 else 8 + s.toNat % 8) ≤ 15 := by
    split <;> omega
  exact Nat.le_trans (Nat.mul_le_mul hw hs) (by decide)

end LeanSonic.Proofs.Fp4FormatEquiv
