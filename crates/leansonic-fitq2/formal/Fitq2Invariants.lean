/-!
# FITQ 2.0 Standalone Formal Invariants (`crates/leansonic-fitq2/formal/Fitq2Invariants.lean`)

Zero-dependency standalone Lean 4 specification and pure-kernel `BitVec` / arithmetic proofs
for the FITQ 2.0 (`0.50–6.00 bpw` + `plain8`) `16 × 16` tile SWAR decoder, signed-`i8` lowering,
Factored-`centre` dot-product epilogue, and `Muse-Glimmer-1.5-30B` `16 GB` full-residency geometry.

Verifiable standalone with `lean formal/Fitq2Invariants.lean` (`0 sorry`, `0` custom/native axioms).
-/

namespace Fitq2Formal

/-! ## 1. 15-Code Unified `fq` Ladder Bounds & Signed-`i8` Lowering -/

/-- Maximum unsigned code value `q_max` for each of the 15 FITQ 2.0 trellis codes (`0..14`). -/
def codeQMax (codeId : Nat) : Nat :=
  match codeId with
  | 0  => 3    -- fq0p5  (V16_LIN)
  | 1  => 2    -- fq0p75 (V16_TERN)
  | 2  => 15   -- fq1    (U4_V8)
  | 3  => 30   -- fq1p25 (Q2)
  | 4  => 30   -- fq1p5  (Q2)
  | 5  => 30   -- fq1p75 (Q2)
  | 6  => 45   -- fq2    (Q3)
  | 7  => 45   -- fq2p5  (Q3)
  | 8  => 38   -- fq3    (Q2 + 1f: 1*30 + 8*1)
  | 9  => 42   -- fq3p5  (Q2 + 2f: 1*30 + 4*3)
  | 10 => 57   -- fq4    (Q3 + 2f: 1*45 + 4*3)
  | 11 => 57   -- fq4p5  (Q3 + 2f: 1*45 + 4*3)
  | 12 => 229  -- fq5    (Q3 + 3f: 4*45 + 7*7)
  | 13 => 195  -- fq5p5  (Q3 + 4f: 3*45 + 4*15)
  | _  => 240  -- fq6    (Q4 + 4f: 3*60 + 4*15)

/-- Direct signed-`i8` compatibility: codes `0..11` (`fq0p5..fq4p5`) satisfy `q <= 57 <= 127`,
    requiring zero `^ 0x80` bias shift for `dp4a` and `mma.sync.aligned.m16n8k32.s8`. -/
theorem fitq2_direct_i8_codes_le_57 (codeId : Nat) (h : codeId < 12) :
    codeQMax codeId ≤ 57 ∧ codeQMax codeId ≤ 127 := by
  match codeId with
  | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 => decide
  | _ + 12 => omega

/-- All 15 FITQ 2.0 codes fit strictly within unsigned 8-bit `[0, 240] ⊆ [0, 255]`. -/
theorem fitq2_all_codes_le_240 (codeId : Nat) :
    codeQMax codeId ≤ 240 ∧ codeQMax codeId ≤ 255 := by
  unfold codeQMax
  split <;> omega

def pack7_1 (lo : BitVec 7) (hi : BitVec 1) : BitVec 8 :=
  (hi.setWidth 8 <<< 7) ||| lo.setWidth 8

private theorem unpack_pack7_1 (q : BitVec 8) :
    pack7_1 (q.setWidth 7) ((q >>> 7).setWidth 1) = q := by
  ext i hiLt
  simp only [pack7_1, BitVec.getElem_or, BitVec.getElem_shiftLeft, BitVec.getElem_setWidth]
  by_cases h7 : i < 7
  · simp [h7, hiLt]
  · have h0 : i - 7 < 1 := by omega
    have h1 : 7 + (i - 7) = i := by omega
    simp [h7, h0, h1, hiLt]

private theorem pack7_1_toNat (lo : BitVec 7) (hi : BitVec 1) :
    (pack7_1 lo hi).toNat = lo.toNat + 128 * hi.toNat := by
  have hlo := lo.isLt; have hhi := hi.isLt
  have hBound : lo.toNat + 128 * hi.toNat < 256 := by omega
  let ref := BitVec.ofNat 8 (lo.toNat + 128 * hi.toNat)
  have h1 : ref.setWidth 7 = lo := by
    apply BitVec.eq_of_toNat_eq
    simp only [ref, BitVec.toNat_setWidth, BitVec.toNat_ofNat]
    rw [Nat.mod_eq_of_lt hBound]; omega
  have h2 : (ref >>> 7).setWidth 1 = hi := by
    apply BitVec.eq_of_toNat_eq
    simp only [ref, BitVec.toNat_setWidth, BitVec.toNat_ushiftRight, BitVec.toNat_ofNat]
    rw [Nat.mod_eq_of_lt hBound]; omega
  have hEq : pack7_1 lo hi = ref := by
    calc pack7_1 lo hi = pack7_1 (ref.setWidth 7) ((ref >>> 7).setWidth 1) := by rw [h1, h2]
    _ = ref := unpack_pack7_1 ref
  rw [hEq]
  simp only [ref, BitVec.toNat_ofNat]
  exact Nat.mod_eq_of_lt hBound

private theorem xor80_eq_pack (q : BitVec 8) :
    q ^^^ 0x80#8 = pack7_1 (q.setWidth 7) (((q >>> 7).setWidth 1) ^^^ 1#1) := by
  have h80 : (0x80#8) = ((1#1).setWidth 8 <<< 7) := by decide
  rw [h80]
  ext i hiLt
  simp only [pack7_1, BitVec.getElem_xor, BitVec.getElem_or, BitVec.getElem_shiftLeft, BitVec.getElem_setWidth]
  by_cases h7 : i < 7
  · simp [h7, hiLt]
  · have h0 : i - 7 < 1 := by omega
    have h1 : 7 + (i - 7) = i := by omega
    simp [h7, h0, h1, hiLt]

/-- Signed `^ 0x80` bias identity (`fq5`, `fq5p5`, `fq6`, `plain8`):
    flipping bit 7 of any 8-bit unsigned byte `q` produces exact signed two's-complement
    `(q.toNat : Int) - 128` across all `2^8` inputs purely in the Lean 4 kernel (`0` `bv_decide`). -/
theorem fitq2_xor80_bias_identity (q : BitVec 8) :
    let x := q ^^^ 0x80#8
    (if x.toNat < 128 then (x.toNat : Int) else (x.toNat : Int) - 256) = (q.toNat : Int) - 128 := by
  have hq : q.toNat < 256 := q.isLt
  have hLo : (q.setWidth 7).toNat = q.toNat % 128 := by simp [BitVec.toNat_setWidth]
  have hFlip : ((((q >>> 7).setWidth 1) ^^^ 1#1)).toNat = 1 - (q.toNat / 128) := by
    have hHi : ((q >>> 7).setWidth 1).toNat = q.toNat / 128 := by
      simp [BitVec.toNat_setWidth, BitVec.toNat_ushiftRight]; omega
    by_cases h0 : ((q >>> 7).setWidth 1).toNat = 0
    · have hEq : (q >>> 7).setWidth 1 = 0#1 := BitVec.eq_of_toNat_eq h0
      have hc : (0#1 ^^^ 1#1).toNat = 1 := by decide
      rw [hEq, hc]; omega
    · have h1 : ((q >>> 7).setWidth 1).toNat = 1 := by omega
      have hEq : (q >>> 7).setWidth 1 = 1#1 := BitVec.eq_of_toNat_eq h1
      have hc : (1#1 ^^^ 1#1).toNat = 0 := by decide
      rw [hEq, hc]; omega
  have hXorNat : (q ^^^ 0x80#8).toNat = (q.toNat % 128) + 128 * (1 - q.toNat / 128) := by
    rw [xor80_eq_pack, pack7_1_toNat, hLo, hFlip]
  dsimp only
  omega

/-! ## 2. 32-Bit SWAR Nibble-Sum & Ternary Decoding (`0` Cross-Lane Borrow/Carry) -/

private theorem base256_digit_extract {d rest : Nat} (hd : d < 256) :
    (d + 256 * rest) % 256 = d ∧ (d + 256 * rest) / 256 = rest := by
  constructor
  · rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hd]
  · rw [Nat.add_mul_div_left _ _ (by decide), Nat.div_eq_of_lt hd, Nat.zero_add]

/-- Four-lane 32-bit SWAR `Q2` subtraction `xNat - 15 * hNat` computes exact per-byte
    `(b % 16) + (b / 16)` (`0..30`) independently across all `2^32` 4-byte tuples with zero borrow. -/
theorem fitq2_swar_q2_nibble_sum_no_carry
    (b0 b1 b2 b3 : Nat)
    (hb0 : b0 < 256) (hb1 : b1 < 256) (hb2 : b2 < 256) (hb3 : b3 < 256) :
    let h0 := b0 / 16; let s0 := (b0 % 16) + h0
    let h1 := b1 / 16; let s1 := (b1 % 16) + h1
    let h2 := b2 / 16; let s2 := (b2 % 16) + h2
    let h3 := b3 / 16; let s3 := (b3 % 16) + h3
    let xNat := b0 + 256 * (b1 + 256 * (b2 + 256 * b3))
    let hNat := h0 + 256 * (h1 + 256 * (h2 + 256 * h3))
    let q2Nat := xNat - 15 * hNat
    q2Nat % 256 = s0 ∧
    (q2Nat / 256) % 256 = s1 ∧
    ((q2Nat / 256) / 256) % 256 = s2 ∧
    (((q2Nat / 256) / 256) / 256) % 256 = s3 ∧
    s0 ≤ 30 ∧ s1 ≤ 30 ∧ s2 ≤ 30 ∧ s3 ≤ 30 := by
  intro h0 s0 h1 s1 h2 s2 h3 s3 xNat hNat q2Nat
  have e0 : b0 = 15 * h0 + s0 ∧ s0 ≤ 30 ∧ s0 < 256 := by dsimp [h0, s0]; omega
  have e1 : b1 = 15 * h1 + s1 ∧ s1 ≤ 30 ∧ s1 < 256 := by dsimp [h1, s1]; omega
  have e2 : b2 = 15 * h2 + s2 ∧ s2 ≤ 30 ∧ s2 < 256 := by dsimp [h2, s2]; omega
  have e3 : b3 = 15 * h3 + s3 ∧ s3 ≤ 30 ∧ s3 < 256 := by dsimp [h3, s3]; omega
  have hEq : xNat = 15 * hNat + (s0 + 256 * (s1 + 256 * (s2 + 256 * s3))) := by
    dsimp [xNat, hNat]
    rw [e0.1, e1.1, e2.1, e3.1]
    simp only [Nat.mul_add]
    omega
  have hSub : q2Nat = s0 + 256 * (s1 + 256 * (s2 + 256 * s3)) := by
    dsimp [q2Nat]
    rw [hEq, Nat.add_sub_cancel_left]
  have d0 := base256_digit_extract e0.2.2 (rest := s1 + 256 * (s2 + 256 * s3))
  have d1 := base256_digit_extract e1.2.2 (rest := s2 + 256 * s3)
  have d2 := base256_digit_extract e2.2.2 (rest := s3)
  have d3 : s3 % 256 = s3 := Nat.mod_eq_of_lt e3.2.2
  rw [hSub]
  refine ⟨d0.1, ?_, ?_, ?_, e0.2.1, e1.2.1, e2.2.1, e3.2.1⟩
  · rw [d0.2, d1.1]
  · rw [d0.2, d1.2, d2.1]
  · rw [d0.2, d1.2, d2.2, d3]

/-- `Q3` (`<= 45 < 256`) and `Q4` (`<= 60 < 256`) 4-lane SWAR additions have zero cross-byte carry. -/
theorem fitq2_swar_q3_q4_bounds (q2a0 q2a1 q2a2 q2a3 q2b0 q2b1 q2b2 q2b3 : Nat)
    (ha0 : q2a0 ≤ 30) (ha1 : q2a1 ≤ 30) (ha2 : q2a2 ≤ 30) (ha3 : q2a3 ≤ 30)
    (hb0 : q2b0 ≤ 30) (hb1 : q2b1 ≤ 30) (hb2 : q2b2 ≤ 30) (hb3 : q2b3 ≤ 30) :
    let wA := q2a0 + 256 * (q2a1 + 256 * (q2a2 + 256 * q2a3))
    let wB := q2b0 + 256 * (q2b1 + 256 * (q2b2 + 256 * q2b3))
    (wA + wB) % 256 = q2a0 + q2b0 ∧
    ((wA + wB) / 256) % 256 = q2a1 + q2b1 ∧
    (((wA + wB) / 256) / 256) % 256 = q2a2 + q2b2 ∧
    ((((wA + wB) / 256) / 256) / 256) % 256 = q2a3 + q2b3 ∧
    q2a0 + q2b0 ≤ 60 := by
  intro wA wB
  have hSum : wA + wB =
      (q2a0 + q2b0) + 256 * ((q2a1 + q2b1) + 256 * ((q2a2 + q2b2) + 256 * (q2a3 + q2b3))) := by
    dsimp [wA, wB]; simp only [Nat.mul_add]; omega
  have d0 := base256_digit_extract (show q2a0 + q2b0 < 256 by omega)
    (rest := (q2a1 + q2b1) + 256 * ((q2a2 + q2b2) + 256 * (q2a3 + q2b3)))
  have d1 := base256_digit_extract (show q2a1 + q2b1 < 256 by omega)
    (rest := (q2a2 + q2b2) + 256 * (q2a3 + q2b3))
  have d2 := base256_digit_extract (show q2a2 + q2b2 < 256 by omega)
    (rest := q2a3 + q2b3)
  have d3 : (q2a3 + q2b3) % 256 = q2a3 + q2b3 := Nat.mod_eq_of_lt (by omega)
  rw [hSum]
  refine ⟨d0.1, ?_, ?_, ?_, by omega⟩
  · rw [d0.2, d1.1]
  · rw [d0.2, d1.2, d2.1]
  · rw [d0.2, d1.2, d2.2, d3]

/-- `V16_TERN` 2-bit pair decoding `pair - (pair >> 1)` maps `{0, 1, 2, 3}` to `{0, 1, 1, 2} <= 2`. -/
theorem fitq2_v16_tern_pair_bound (pair : Nat) (h : pair < 4) :
    pair - pair / 2 ≤ 2 := by
  omega

/-! ## 3. Factored-`centre` Dot-Product Equivalence & `int32_t` Non-Overflow -/

/-- Exact integer/ring factored-`centre` identity for 2-step / inductive block reduction:
    `(q0 - c)*a0 + (q1 - c)*a1 = (q0*a0 + q1*a1) - c*(a0 + a1)`. -/
theorem fitq2_factored_centre_pair (q0 q1 a0 a1 c : Int) :
    (q0 - c) * a0 + (q1 - c) * a1 = (q0 * a0 + q1 * a1) - c * (a0 + a1) := by
  rw [Int.sub_mul, Int.sub_mul, Int.mul_add]
  omega

/-- Signed `^ 0x80` (`q_s8 = q - 128`) shift leaves `(q_s8 - (c - 128))` strictly invariant. -/
theorem fitq2_factored_centre_xor80_shift (q a c : Int) :
    ((q - 128) * a) - (c - 128) * a = (q * a) - c * a := by
  rw [Int.sub_mul, Int.sub_mul]
  omega

/-- Worst-case `128`-element Block-128 `int8 × int8` accumulator magnitude is `128 * 128 * 127 = 2,080,768`,
    more than `1,000×` below the signed `int32_t` overflow boundary (`2^31 - 1 = 2,147,483,647`). -/
theorem fitq2_block128_i32_no_overflow (q_abs a_abs : Nat)
    (hq : q_abs ≤ 128) (ha : a_abs ≤ 127) :
    128 * (q_abs * a_abs) ≤ 2080768 ∧ 2080768 < 2147483647 := by
  have h1 : q_abs * a_abs ≤ 128 * 127 := Nat.mul_le_mul hq ha
  omega

/-! ## 4. `Muse-Glimmer-1.5-30B` Zero-Padding Tile Divisibility & `16 GB` Residency Budget -/

/-- Every 52-layer linear matrix dimension in `Muse-Glimmer-1.5-30B` (`6656`, `4096`, `256`, `8704`,
    `19968`, `39936`) divides evenly by `128` (`A8` / `RHT-128`) and `16` (`16 × 16` tile), and
    `vocab_size = 202048` (`N_rows` of `lm_head`) divides evenly by `64` and `16`. -/
theorem mg_fitq2_dimensions_zero_pad :
    6656 % 128 = 0 ∧ 4096 % 128 = 0 ∧ 256 % 128 = 0 ∧ 8704 % 128 = 0 ∧
    19968 % 128 = 0 ∧ 39936 % 128 = 0 ∧ 202048 % 64 = 0 ∧ 202048 % 16 = 0 ∧
    6656 % 16 = 0 ∧ 4096 % 16 = 0 ∧ 256 % 16 = 0 ∧ 19968 % 16 = 0 := by
  decide

/-- Total linear weights across all 52 layers of `Muse-Glimmer-1.5-30B` (`QKVG = 8704 × 6656`,
    `O = 6656 × 4096`, `GateUp = 39936 × 6656`, `Down = 6656 × 19968`) equal `25,163,726,848`,
    occupying `9,436,397,568 B` (`8,999.25 MiB`) of tile streams at `3.000 bpw` + `12,492,800 B`
    of FP32 `s_row` scales (`~9,012 MiB`), so `52/52` layers + `NVFP4 lm_head` (`722 MiB`) +
    `5L DFlash-2` (`1,597 MiB`) + `8K KV` (`852 MiB`) fit inside `15,384 MiB` (`<= 12,183 MiB`). -/
theorem mg_fitq2_16gb_full_52_layer_residency_budget :
    52 * (8704 * 6656 + 6656 * 4096 + 39936 * 6656 + 6656 * 19968) = 25163726848 ∧
    (25163726848 * 3) / 8 = 9436397568 ∧
    9012 + 722 + 1597 + 852 ≤ 12183 ∧
    12183 < 15384 := by
  decide

/-- Issue `#1748`: Group compatibility predicate for sharing one input `RHT + A8` quantization pass.
    Requires identical `k_cols`, identical `rot_in`, and (whenever `rot_in > 1`) matching input sign vectors. -/
def fitq2GroupCompat (k0 r0 k1 r1 : Nat) (signsMatch : Bool) : Bool :=
  (k1 == k0) && (r1 == r0) && (decide (r0 ≤ 1) || signsMatch)

theorem fitq2_group_compat_rejects_sign_mismatch (k0 r0 k1 r1 : Nat) (hRot : 1 < r0) :
    fitq2GroupCompat k0 r0 k1 r1 false = false := by
  unfold fitq2GroupCompat
  have hNotLe : ¬(r0 ≤ 1) := by omega
  simp [hNotLe]

theorem fitq2_group_compat_admits_matching (k0 r0 : Nat) (signsMatch : Bool)
    (hOk : r0 ≤ 1 ∨ signsMatch = true) :
    fitq2GroupCompat k0 r0 k0 r0 signsMatch = true := by
  unfold fitq2GroupCompat
  cases hOk with
  | inl hle => simp [hle]
  | inr hs => simp [hs]

end Fitq2Formal
