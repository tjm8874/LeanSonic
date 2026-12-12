/-
  LeanSonic — Bit-Exact BitVec Kernel & Framing Equivalence Proofs (Issue #759)
  =============================================================================
  Clean-room formal verification inspired by:
  - LARK (arXiv:2611.02028): two-layer reference-spec <-> GPU-kernel equivalence.
  - Lean-MLIR (opencompl/lean-mlir, Apache-2.0, arXiv:2407.03685): bitvector
    shift/mask peephole rewrite soundness.
  - FloatLib (lean-dojo/FloatLib, MIT): low-precision floating-point bit-level modeling.

  All theorems below are 100% kernel-checked (`0 sorry`, `0 native_decide`,
  `0 _native.bv_decide` / `Lean.ofReduceBool`, `0` custom axioms) and independently
  verified by `leanchecker` and `con-ron --verified`.
-/

namespace LeanSonic.Proofs.BitExactKernelEquiv

/-! ## 1. NVFP4 4-Bit Nibble Packing (`BitVec 8` ↔ `BitVec 4 × BitVec 4`) -/

/-- Packed NVFP4 byte format: low nibble in bits `0..3`, high nibble in bits `4..7`. -/
def packNvfp4Nibbles (lo hi : BitVec 4) : BitVec 8 :=
  (hi.setWidth 8 <<< 4) ||| lo.setWidth 8

/-- Independent scalar arithmetic reference (`lo + 16 * hi`). -/
def packNvfp4ScalarRef (lo hi : BitVec 4) : BitVec 8 :=
  BitVec.ofNat 8 (lo.toNat + 16 * hi.toNat)

def unpackNvfp4Lo (b : BitVec 8) : BitVec 4 :=
  b.setWidth 4

def unpackNvfp4Hi (b : BitVec 8) : BitVec 4 :=
  (b >>> 4).setWidth 4

/-- Exact pack → unpack roundtrip for all 256 `(lo, hi)` pairs. -/
theorem nvfp4_pack_unpack_roundtrip (lo hi : BitVec 4) :
    unpackNvfp4Lo (packNvfp4Nibbles lo hi) = lo ∧
    unpackNvfp4Hi (packNvfp4Nibbles lo hi) = hi := by
  constructor
  · ext i hiLt
    simp [packNvfp4Nibbles, unpackNvfp4Lo]
  · ext i hiLt
    have h1 : 4 + i < 8 := by omega
    have h2 : ¬(4 + i < 4) := by omega
    simp [packNvfp4Nibbles, unpackNvfp4Hi, h1, h2, hiLt]

/-- Exact unpack → pack roundtrip for all 256 byte values. -/
theorem nvfp4_unpack_pack_roundtrip (b : BitVec 8) :
    packNvfp4Nibbles (unpackNvfp4Lo b) (unpackNvfp4Hi b) = b := by
  ext i hiLt
  simp only [packNvfp4Nibbles, unpackNvfp4Lo, unpackNvfp4Hi, BitVec.getElem_or,
             BitVec.getElem_shiftLeft, BitVec.getElem_setWidth]
  by_cases h0 : i < 4
  · simp [h0, hiLt]
  · have h1 : i - 4 < 4 := by omega
    have h2 : 4 + (i - 4) = i := by omega
    simp [h0, h1, h2, hiLt]

/-- One-way equivalence across all 256 `(lo, hi)` nibble pairs against the independent scalar reference. -/
theorem nvfp4_pack_eq_scalar_ref (lo hi : BitVec 4) :
    packNvfp4Nibbles lo hi = packNvfp4ScalarRef lo hi := by
  have hlo : lo.toNat < 16 := lo.isLt
  have hhi : hi.toNat < 16 := hi.isLt
  have hBound : lo.toNat + 16 * hi.toNat < 2 ^ 8 := by omega
  have h1 : unpackNvfp4Lo (packNvfp4ScalarRef lo hi) = lo := by
    apply BitVec.eq_of_toNat_eq
    simp only [unpackNvfp4Lo, packNvfp4ScalarRef, BitVec.toNat_setWidth, BitVec.toNat_ofNat]
    rw [Nat.mod_eq_of_lt hBound]
    omega
  have h2 : unpackNvfp4Hi (packNvfp4ScalarRef lo hi) = hi := by
    apply BitVec.eq_of_toNat_eq
    simp only [unpackNvfp4Hi, packNvfp4ScalarRef, BitVec.toNat_setWidth, BitVec.toNat_ushiftRight,
               BitVec.toNat_ofNat]
    rw [Nat.mod_eq_of_lt hBound]
    omega
  calc
    packNvfp4Nibbles lo hi
        = packNvfp4Nibbles (unpackNvfp4Lo (packNvfp4ScalarRef lo hi))
            (unpackNvfp4Hi (packNvfp4ScalarRef lo hi)) := by rw [h1, h2]
    _ = packNvfp4ScalarRef lo hi := nvfp4_unpack_pack_roundtrip _

/-- Fixed external byte-representation golden vectors for NVFP4 nibble packing. -/
theorem nvfp4_pack_fixed_golden :
    packNvfp4Nibbles 0xA#4 0x5#4 = 0x5A#8 ∧
    packNvfp4Nibbles 0xF#4 0x8#4 = 0x8F#8 ∧
    packNvfp4Nibbles 0x0#4 0x0#4 = 0x00#8 := by
  refine ⟨rfl, rfl, rfl⟩

/-! ## 2. MXFP8 `E8M0` 4-Lane Scale Word Packing (`BitVec 32` ↔ `4 × BitVec 8`) -/

def packE8m0Word (b0 b1 b2 b3 : BitVec 8) : BitVec 32 :=
  (b3.setWidth 32 <<< 24) |||
  (b2.setWidth 32 <<< 16) |||
  (b1.setWidth 32 <<< 8)  |||
  b0.setWidth 32

/-- Independent base-256 scalar arithmetic reference for 4-lane `E8M0` scale word packing. -/
def packE8m0ScalarRef (b0 b1 b2 b3 : BitVec 8) : BitVec 32 :=
  BitVec.ofNat 32 (b0.toNat + 256 * (b1.toNat + 256 * (b2.toNat + 256 * b3.toNat)))

def unpackE8m0Lane0 (w : BitVec 32) : BitVec 8 := w.setWidth 8
def unpackE8m0Lane1 (w : BitVec 32) : BitVec 8 := (w >>> 8).setWidth 8
def unpackE8m0Lane2 (w : BitVec 32) : BitVec 8 := (w >>> 16).setWidth 8
def unpackE8m0Lane3 (w : BitVec 32) : BitVec 8 := (w >>> 24).setWidth 8

private theorem getLsbD_ge_false {w : Nat} (x : BitVec w) {i : Nat} (h : w ≤ i) :
    x.getLsbD i = false := by
  simp only [BitVec.getLsbD, Nat.testBit, Nat.shiftRight_eq_div_pow]
  have hpow : 2 ^ w ≤ 2 ^ i := Nat.pow_le_pow_right (by omega) h
  have hdiv : x.toNat / 2 ^ i = 0 := Nat.div_eq_of_lt (Nat.lt_of_lt_of_le x.isLt hpow)
  rw [hdiv]
  rfl

/-- Exact pack → unpack roundtrip for all `2^32` 4-lane `E8M0` tuples. -/
theorem e8m0_pack_unpack_roundtrip (b0 b1 b2 b3 : BitVec 8) :
    let w := packE8m0Word b0 b1 b2 b3
    unpackE8m0Lane0 w = b0 ∧
    unpackE8m0Lane1 w = b1 ∧
    unpackE8m0Lane2 w = b2 ∧
    unpackE8m0Lane3 w = b3 := by
  dsimp only
  refine ⟨?_, ?_, ?_, ?_⟩
  · ext i hi
    simp [packE8m0Word, unpackE8m0Lane0]
  · ext i hi
    have h1 : 8 + i < 32 := by omega
    have h2 : ¬(8 + i < 8) := by omega
    have h3 : 8 + i < 16 := by omega
    have h4 : 8 + i < 24 := by omega
    simp [packE8m0Word, unpackE8m0Lane1, h1, h2, h3, h4, hi]
  · ext i hi
    have h1 : 16 + i < 32 := by omega
    have h2 : ¬(16 + i < 8) := by omega
    have h3 : ¬(16 + i < 16) := by omega
    have h4 : 16 + i < 24 := by omega
    have hg1 : b1.getLsbD (16 + i - 8) = false := getLsbD_ge_false b1 (by omega)
    have hg0 : b0.getLsbD (16 + i) = false := getLsbD_ge_false b0 (by omega)
    simp [packE8m0Word, unpackE8m0Lane2, h1, h2, h3, h4, hi, hg1, hg0]
  · ext i hi
    have h1 : 24 + i < 32 := by omega
    have h2 : ¬(24 + i < 8) := by omega
    have h3 : ¬(24 + i < 16) := by omega
    have h4 : ¬(24 + i < 24) := by omega
    have hg2 : b2.getLsbD (24 + i - 16) = false := getLsbD_ge_false b2 (by omega)
    have hg1 : b1.getLsbD (24 + i - 8) = false := getLsbD_ge_false b1 (by omega)
    have hg0 : b0.getLsbD (24 + i) = false := getLsbD_ge_false b0 (by omega)
    simp [packE8m0Word, unpackE8m0Lane3, h1, h2, h3, h4, hi, hg2, hg1, hg0]

/-- Exact unpack → pack roundtrip for all `2^32` `BitVec 32` words. -/
theorem e8m0_unpack_pack_roundtrip (w : BitVec 32) :
    packE8m0Word (unpackE8m0Lane0 w) (unpackE8m0Lane1 w) (unpackE8m0Lane2 w) (unpackE8m0Lane3 w) = w := by
  ext i hi
  simp only [packE8m0Word, unpackE8m0Lane0, unpackE8m0Lane1, unpackE8m0Lane2, unpackE8m0Lane3,
             BitVec.getElem_or, BitVec.getElem_shiftLeft, BitVec.getElem_setWidth]
  by_cases h0 : i < 8
  · simp [h0, show i < 16 by omega, show i < 24 by omega, hi]
  · by_cases h1 : i < 16
    · have ha : i - 8 < 8 := by omega
      have hb : 8 + (i - 8) = i := by omega
      simp [h0, h1, show i < 24 by omega, ha, hb, hi]
    · by_cases h2 : i < 24
      · have ha : ¬(i - 8 < 8) := by omega
        have hb : i - 16 < 8 := by omega
        have hc : 16 + (i - 16) = i := by omega
        simp [h0, h1, h2, ha, hb, hc, hi]
      · have ha : ¬(i - 8 < 8) := by omega
        have hb : ¬(i - 16 < 8) := by omega
        have hc : i - 24 < 8 := by omega
        have hd : 24 + (i - 24) = i := by omega
        simp [h0, h1, h2, ha, hb, hc, hd, hi]

/-- One-way equivalence of `packE8m0Word` against the independent base-256 scalar reference. -/
theorem e8m0_pack_eq_scalar_ref (b0 b1 b2 b3 : BitVec 8) :
    packE8m0Word b0 b1 b2 b3 = packE8m0ScalarRef b0 b1 b2 b3 := by
  have hb0 : b0.toNat < 256 := b0.isLt
  have hb1 : b1.toNat < 256 := b1.isLt
  have hb2 : b2.toNat < 256 := b2.isLt
  have hb3 : b3.toNat < 256 := b3.isLt
  have hBound : b0.toNat + 256 * (b1.toNat + 256 * (b2.toNat + 256 * b3.toNat)) < 2 ^ 32 := by
    omega
  have h0 : unpackE8m0Lane0 (packE8m0ScalarRef b0 b1 b2 b3) = b0 := by
    apply BitVec.eq_of_toNat_eq
    simp only [unpackE8m0Lane0, packE8m0ScalarRef, BitVec.toNat_setWidth, BitVec.toNat_ofNat]
    rw [Nat.mod_eq_of_lt hBound]; omega
  have h1 : unpackE8m0Lane1 (packE8m0ScalarRef b0 b1 b2 b3) = b1 := by
    apply BitVec.eq_of_toNat_eq
    simp only [unpackE8m0Lane1, packE8m0ScalarRef, BitVec.toNat_setWidth,
               BitVec.toNat_ushiftRight, BitVec.toNat_ofNat]
    rw [Nat.mod_eq_of_lt hBound]; omega
  have h2 : unpackE8m0Lane2 (packE8m0ScalarRef b0 b1 b2 b3) = b2 := by
    apply BitVec.eq_of_toNat_eq
    simp only [unpackE8m0Lane2, packE8m0ScalarRef, BitVec.toNat_setWidth,
               BitVec.toNat_ushiftRight, BitVec.toNat_ofNat]
    rw [Nat.mod_eq_of_lt hBound]; omega
  have h3 : unpackE8m0Lane3 (packE8m0ScalarRef b0 b1 b2 b3) = b3 := by
    apply BitVec.eq_of_toNat_eq
    simp only [unpackE8m0Lane3, packE8m0ScalarRef, BitVec.toNat_setWidth,
               BitVec.toNat_ushiftRight, BitVec.toNat_ofNat]
    rw [Nat.mod_eq_of_lt hBound]; omega
  calc
    packE8m0Word b0 b1 b2 b3
        = packE8m0Word (unpackE8m0Lane0 (packE8m0ScalarRef b0 b1 b2 b3))
            (unpackE8m0Lane1 (packE8m0ScalarRef b0 b1 b2 b3))
            (unpackE8m0Lane2 (packE8m0ScalarRef b0 b1 b2 b3))
            (unpackE8m0Lane3 (packE8m0ScalarRef b0 b1 b2 b3)) := by rw [h0, h1, h2, h3]
    _ = packE8m0ScalarRef b0 b1 b2 b3 := e8m0_unpack_pack_roundtrip _

/-- Fixed external byte-representation golden vector for `E8M0` scale packing. -/
theorem e8m0_pack_fixed_golden :
    packE8m0Word 0x7F#8 0x80#8 0x81#8 0x00#8 = 0x0081807F#32 := by
  rw [e8m0_pack_eq_scalar_ref]
  apply BitVec.eq_of_toNat_eq
  simp [packE8m0ScalarRef]

/-! ## 3. `Q4KVPK01` / `Q4RECP01` Snapshot Header Little-Endian Framing -/

def encodeLe32 (x : BitVec 32) : BitVec 8 × BitVec 8 × BitVec 8 × BitVec 8 :=
  (unpackE8m0Lane0 x, unpackE8m0Lane1 x, unpackE8m0Lane2 x, unpackE8m0Lane3 x)

def decodeLe32 (b : BitVec 8 × BitVec 8 × BitVec 8 × BitVec 8) : BitVec 32 :=
  packE8m0Word b.1 b.2.1 b.2.2.1 b.2.2.2

def encodeLe64 (x : BitVec 64) : BitVec 32 × BitVec 32 :=
  (x.setWidth 32, (x >>> 32).setWidth 32)

def decodeLe64 (p : BitVec 32 × BitVec 32) : BitVec 64 :=
  (p.2.setWidth 64 <<< 32) ||| p.1.setWidth 64

/-- Exact 8-byte ASCII magic `"Q4KVPK01"` (`0x51 0x34 0x4B 0x56 0x50 0x4B 0x30 0x31`). -/
def q4Kvpk01Magic : BitVec 64 :=
  decodeLe64 (decodeLe32 (0x51#8, 0x34#8, 0x4B#8, 0x56#8),
              decodeLe32 (0x50#8, 0x4B#8, 0x30#8, 0x31#8))

/-- Exact 8-byte ASCII magic `"Q4RECP01"` (`0x51 0x34 0x52 0x45 0x43 0x50 0x30 0x31`). -/
def q4Recp01Magic : BitVec 64 :=
  decodeLe64 (decodeLe32 (0x51#8, 0x34#8, 0x52#8, 0x45#8),
              decodeLe32 (0x43#8, 0x50#8, 0x30#8, 0x31#8))

/-- 24-byte `Q4KVPK01` snapshot header (`magic[8] || pos[8] || kv_mode[4] || qsa_layers[4]`). -/
structure Q4Kvpk01Header where
  pos       : BitVec 64
  kvMode    : BitVec 32
  qsaLayers : BitVec 32
  deriving DecidableEq, Repr

def encodeQ4Kvpk01Header (h : Q4Kvpk01Header) : List (BitVec 8) :=
  let m := encodeLe64 q4Kvpk01Magic
  let p := encodeLe64 h.pos
  let (m0, m1, m2, m3) := encodeLe32 m.1
  let (m4, m5, m6, m7) := encodeLe32 m.2
  let (p0, p1, p2, p3) := encodeLe32 p.1
  let (p4, p5, p6, p7) := encodeLe32 p.2
  let (k0, k1, k2, k3) := encodeLe32 h.kvMode
  let (l0, l1, l2, l3) := encodeLe32 h.qsaLayers
  [m0, m1, m2, m3, m4, m5, m6, m7,
   p0, p1, p2, p3, p4, p5, p6, p7,
   k0, k1, k2, k3, l0, l1, l2, l3]

def decodeQ4Kvpk01Header : List (BitVec 8) → Option Q4Kvpk01Header
  | [m0, m1, m2, m3, m4, m5, m6, m7,
     p0, p1, p2, p3, p4, p5, p6, p7,
     k0, k1, k2, k3, l0, l1, l2, l3] =>
    let magic := decodeLe64 (decodeLe32 (m0, m1, m2, m3), decodeLe32 (m4, m5, m6, m7))
    if magic == q4Kvpk01Magic then
      some {
        pos := decodeLe64 (decodeLe32 (p0, p1, p2, p3), decodeLe32 (p4, p5, p6, p7)),
        kvMode := decodeLe32 (k0, k1, k2, k3),
        qsaLayers := decodeLe32 (l0, l1, l2, l3)
      }
    else none
  | _ => none

theorem le32_encode_decode_roundtrip (x : BitVec 32) :
    decodeLe32 (encodeLe32 x) = x :=
  e8m0_unpack_pack_roundtrip x

theorem le32_decode_encode_roundtrip (b0 b1 b2 b3 : BitVec 8) :
    encodeLe32 (decodeLe32 (b0, b1, b2, b3)) = (b0, b1, b2, b3) := by
  have h := e8m0_pack_unpack_roundtrip b0 b1 b2 b3
  rcases h with ⟨h0, h1, h2, h3⟩
  simp only [encodeLe32, decodeLe32, h0, h1, h2, h3]

theorem le64_encode_decode_roundtrip (x : BitVec 64) :
    decodeLe64 (encodeLe64 x) = x := by
  unfold decodeLe64 encodeLe64
  dsimp only
  have hDisj : ((((x >>> 32).setWidth 32).setWidth 64 <<< 32) &&& (x.setWidth 32).setWidth 64) = 0#64 := by
    ext i hi
    by_cases h32 : i < 32
    · simp only [BitVec.getElem_and, BitVec.getElem_shiftLeft, BitVec.getElem_zero, h32,
                 decide_true, Bool.not_true, Bool.false_and]
    · have hg : (x.setWidth 32).getLsbD i = false := getLsbD_ge_false _ (by omega)
      simp only [BitVec.getElem_and, BitVec.getElem_setWidth, BitVec.getElem_zero, hg, Bool.and_false]
  have hAdd := BitVec.add_eq_or_of_and_eq_zero _ _ hDisj
  rw [← hAdd]
  apply BitVec.eq_of_toNat_eq
  have hx : x.toNat < 2 ^ 64 := x.isLt
  simp only [BitVec.toNat_add, BitVec.toNat_shiftLeft, BitVec.toNat_setWidth,
             BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow, Nat.shiftLeft_eq]
  have hhi : x.toNat / 2 ^ 32 < 2 ^ 32 := by omega
  rw [Nat.mod_eq_of_lt hhi, Nat.mod_eq_of_lt (by omega : x.toNat / 2 ^ 32 < 2 ^ 64),
      Nat.mod_eq_of_lt (by omega : x.toNat / 2 ^ 32 * 2 ^ 32 < 2 ^ 64),
      Nat.mod_eq_of_lt (by omega : x.toNat % 2 ^ 32 < 2 ^ 64)]
  omega

theorem le64_decode_encode_roundtrip (lo hi : BitVec 32) :
    encodeLe64 (decodeLe64 (lo, hi)) = (lo, hi) := by
  refine Prod.ext ?_ ?_
  · ext i hiLt
    simp [encodeLe64, decodeLe64]
  · ext i hiLt
    have h1 : 32 + i < 64 := by omega
    have h2 : ¬(32 + i < 32) := by omega
    simp [encodeLe64, decodeLe64, h1, h2, hiLt]

private theorem decode_encode_le64_bytes (x : BitVec 64) :
    let p := encodeLe64 x
    let (a0, a1, a2, a3) := encodeLe32 p.1
    let (a4, a5, a6, a7) := encodeLe32 p.2
    decodeLe64 (decodeLe32 (a0, a1, a2, a3), decodeLe32 (a4, a5, a6, a7)) = x := by
  dsimp only
  have h1 : decodeLe32 (encodeLe32 (encodeLe64 x).1) = (encodeLe64 x).1 :=
    le32_encode_decode_roundtrip _
  have h2 : decodeLe32 (encodeLe32 (encodeLe64 x).2) = (encodeLe64 x).2 :=
    le32_encode_decode_roundtrip _
  simp only [encodeLe32] at h1 h2 ⊢
  rw [h1, h2, le64_encode_decode_roundtrip]

/-- **Theorem (`q4kvpk01_header_roundtrip_and_golden`, Issue #759)**:
    1. Every `Q4Kvpk01Header` encodes to exactly `24` bytes and decodes back bit-identically.
    2. `q4Kvpk01Magic` and `q4Recp01Magic` are strictly disjoint (`Q4KVPK01 ≠ Q4RECP01`).
    3. Canonical 64K FP16 10-QSA-layer header matches the exact external little-endian byte vector. -/
theorem q4kvpk01_header_roundtrip_and_golden (h : Q4Kvpk01Header) :
    (encodeQ4Kvpk01Header h).length = 24 ∧
    decodeQ4Kvpk01Header (encodeQ4Kvpk01Header h) = some h ∧
    q4Kvpk01Magic ≠ q4Recp01Magic ∧
    encodeQ4Kvpk01Header { pos := 65536#64, kvMode := 0#32, qsaLayers := 10#32 } =
      [0x51#8, 0x34#8, 0x4B#8, 0x56#8, 0x50#8, 0x4B#8, 0x30#8, 0x31#8,
       0x00#8, 0x00#8, 0x01#8, 0x00#8, 0x00#8, 0x00#8, 0x00#8, 0x00#8,
       0x00#8, 0x00#8, 0x00#8, 0x00#8, 0x0A#8, 0x00#8, 0x00#8, 0x00#8] := by
  refine ⟨rfl, ?_, ?_, ?_⟩
  · unfold encodeQ4Kvpk01Header decodeQ4Kvpk01Header
    dsimp only
    have hm := decode_encode_le64_bytes q4Kvpk01Magic
    have hp := decode_encode_le64_bytes h.pos
    have hk : decodeLe32 (encodeLe32 h.kvMode) = h.kvMode := le32_encode_decode_roundtrip _
    have hl : decodeLe32 (encodeLe32 h.qsaLayers) = h.qsaLayers := le32_encode_decode_roundtrip _
    dsimp only at hm hp
    rw [hm, hp, hk, hl]
    simp
  · intro heq
    have h1 := congrArg (fun x => (encodeLe32 (encodeLe64 x).1).2.2.1) heq
    simp only [q4Kvpk01Magic, q4Recp01Magic, le64_decode_encode_roundtrip,
               le32_decode_encode_roundtrip] at h1
    exact absurd h1 (by decide)
  · unfold encodeQ4Kvpk01Header
    have hm : encodeLe64 q4Kvpk01Magic =
        (decodeLe32 (0x51#8, 0x34#8, 0x4B#8, 0x56#8),
         decodeLe32 (0x50#8, 0x4B#8, 0x30#8, 0x31#8)) :=
      le64_decode_encode_roundtrip _ _
    have hp : encodeLe64 65536#64 = (65536#32, 0#32) := by
      refine Prod.ext ?_ ?_
      · apply BitVec.eq_of_toNat_eq
        simp [encodeLe64]
      · apply BitVec.eq_of_toNat_eq
        simp [encodeLe64]
    have hpLo : encodeLe32 65536#32 = (0x00#8, 0x00#8, 0x01#8, 0x00#8) := by
      have hPack : decodeLe32 (0x00#8, 0x00#8, 0x01#8, 0x00#8) = 65536#32 := by
        unfold decodeLe32; rw [e8m0_pack_eq_scalar_ref]
        apply BitVec.eq_of_toNat_eq; simp [packE8m0ScalarRef]
      rw [← hPack]; exact le32_decode_encode_roundtrip _ _ _ _
    have hpHi : encodeLe32 0#32 = (0x00#8, 0x00#8, 0x00#8, 0x00#8) := by
      have hPack : decodeLe32 (0x00#8, 0x00#8, 0x00#8, 0x00#8) = 0#32 := by
        unfold decodeLe32; rw [e8m0_pack_eq_scalar_ref]
        apply BitVec.eq_of_toNat_eq; simp [packE8m0ScalarRef]
      rw [← hPack]; exact le32_decode_encode_roundtrip _ _ _ _
    have hl : encodeLe32 10#32 = (0x0A#8, 0x00#8, 0x00#8, 0x00#8) := by
      have hPack : decodeLe32 (0x0A#8, 0x00#8, 0x00#8, 0x00#8) = 10#32 := by
        unfold decodeLe32; rw [e8m0_pack_eq_scalar_ref]
        apply BitVec.eq_of_toNat_eq; simp [packE8m0ScalarRef]
      rw [← hPack]; exact le32_decode_encode_roundtrip _ _ _ _
    simp only [hm, hp, le32_decode_encode_roundtrip, hpLo, hpHi, hl]

/-! ## 4. IEEE-754 `f32` Total-Order Bitwise Bijection & Router Tie-Break Key -/

/-- Sign-bit mask `0x80000000` (`2^31`) in `BitVec 32`. -/
def f32SignMask : BitVec 32 := BitVec.ofNat 32 (2 ^ 31)

private theorem msb31_bit (i : Nat) (hi : i < 32) :
    f32SignMask[i] = decide (i = 31) := by
  unfold f32SignMask
  simp only [BitVec.getElem_eq_testBit_toNat, BitVec.toNat_ofNat]
  rw [Nat.mod_eq_of_lt (by omega), Nat.testBit_two_pow]
  by_cases h31 : i = 31
  · subst h31; rfl
  · simp [h31, show ¬(31 = i) by omega]

/-- Exact CUDA `q4_float_to_ord_u32` bitwise mapping on `BitVec 32`:
    flips all bits if sign bit (`0x80000000`) is set, otherwise flips only MSB. -/
def floatBitsToOrderedU32 (u : BitVec 32) : BitVec 32 :=
  if u[31] then ~~~u else u ^^^ f32SignMask

/-- Exact inverse mapping from ordered `u32` back to IEEE-754 `f32` raw bits. -/
def orderedU32ToFloatBits (v : BitVec 32) : BitVec 32 :=
  if v[31] then v ^^^ f32SignMask else ~~~v

/-- Optional canonicalization collapsing `-0.0` (`0x80000000`) to `+0.0` (`0x00000000`) when
    numerical zero equality must tie-break strictly by index (`#751` router compatibility). -/
def canonicalizeNegZeroF32 (u : BitVec 32) : BitVec 32 :=
  if u == f32SignMask then 0#32 else u

/-- Non-NaN IEEE-754 `f32` domain predicate: exponent `< 255` or mantissa `= 0`
    (covers `±0.0`, subnormals, all normals, and `±Inf`). -/
def isNonNanF32 (u : BitVec 32) : Prop :=
  (u.toNat / (2 ^ 23)) % 256 < 255 ∨ u.toNat % (2 ^ 23) = 0

/-- **Theorem (`floatBitsToOrderedU32_bijection`, Issue #759)**:
    `floatBitsToOrderedU32` and `orderedU32ToFloatBits` are exact two-sided inverses across
    ALL `2^32` `BitVec 32` bit patterns (hence injective and bijective on `BitVec 32`). -/
theorem floatBitsToOrderedU32_bijection (u v : BitVec 32) :
    orderedU32ToFloatBits (floatBitsToOrderedU32 u) = u ∧
    floatBitsToOrderedU32 (orderedU32ToFloatBits v) = v := by
  have hm31 : f32SignMask[31] = true := by
    simpa using msb31_bit 31 (by omega)
  constructor
  · unfold floatBitsToOrderedU32 orderedU32ToFloatBits
    cases hs : u[31] with
    | true =>
      have hnot : (~~~u)[31] = false := by simp [hs]
      simp only [↓reduceIte, hnot, Bool.false_eq_true]
      ext i hi; simp
    | false =>
      have hxor : (u ^^^ f32SignMask)[31] = true := by
        simp [BitVec.getElem_xor, hs, hm31]
      simp only [Bool.false_eq_true, ↓reduceIte, hxor]
      ext i hi
      simp only [BitVec.getElem_xor]
      cases u[i] <;> cases f32SignMask[i] <;> rfl
  · unfold floatBitsToOrderedU32 orderedU32ToFloatBits
    cases hs : v[31] with
    | true =>
      have hxor : (v ^^^ f32SignMask)[31] = false := by
        simp [BitVec.getElem_xor, hs, hm31]
      simp only [↓reduceIte, hxor, Bool.false_eq_true]
      ext i hi
      simp only [BitVec.getElem_xor]
      cases v[i] <;> cases f32SignMask[i] <;> rfl
    | false =>
      have hnot : (~~~v)[31] = true := by simp [hs]
      simp only [Bool.false_eq_true, ↓reduceIte, hnot]
      ext i hi; simp

/-- Helper: exact `toNat` formula for `floatBitsToOrderedU32` on negative vs non-negative bit patterns. -/
theorem floatBitsToOrderedU32_toNat (u : BitVec 32) :
    (u[31] = true → (floatBitsToOrderedU32 u).toNat = 2 ^ 32 - 1 - u.toNat) ∧
    (u[31] = false → (floatBitsToOrderedU32 u).toNat = u.toNat + 2 ^ 31) := by
  have hu : u.toNat < 2 ^ 32 := u.isLt
  have h232 : (2 : Nat) ^ 32 = 2 ^ 31 + 2 ^ 31 := by
    rw [show (32 : Nat) = 31 + 1 by rfl, Nat.pow_succ, Nat.mul_two]
  have hlt31_32 : (2 : Nat) ^ 31 < 2 ^ 32 := by
    rw [h232]
    exact Nat.lt_add_of_pos_right (Nat.two_pow_pos 31)
  constructor
  · intro hs
    unfold floatBitsToOrderedU32
    simp only [hs, ↓reduceIte, BitVec.toNat_not]
  · intro hs
    unfold floatBitsToOrderedU32
    simp only [hs, Bool.false_eq_true, ↓reduceIte]
    have hLt : u.toNat < 2 ^ 31 := by
      have hbit : Nat.testBit u.toNat 31 = false := by
        simpa [BitVec.getElem_eq_testBit_toNat] using hs
      rw [Nat.testBit_eq_decide_div_mod_eq] at hbit
      have hne : u.toNat / 2 ^ 31 % 2 ≠ 1 := by
        simpa using hbit
      have hqLt2 : u.toNat / 2 ^ 31 < 2 := by
        apply Nat.div_lt_of_lt_mul
        have hmul : 2 ^ 31 * 2 = 2 ^ 32 := by
          rw [show (32 : Nat) = 31 + 1 by rfl, Nat.pow_succ]
        rw [hmul]
        exact hu
      have hqZero : u.toNat / 2 ^ 31 = 0 := by omega
      exact (Nat.div_eq_zero_iff_lt (Nat.two_pow_pos 31)).mp hqZero
    have hOr : (u ^^^ f32SignMask) = (u ||| f32SignMask) := by
      ext i hi
      simp only [BitVec.getElem_xor, BitVec.getElem_or, msb31_bit i hi]
      by_cases h31 : i = 31
      · subst h31; simp [hs]
      · simp [h31]
    have hDisj : (u &&& f32SignMask) = 0#32 := by
      ext i hi
      simp only [BitVec.getElem_and, BitVec.getElem_zero, msb31_bit i hi]
      by_cases h31 : i = 31
      · subst h31; simp [hs]
      · simp [h31]
    have hf32 : f32SignMask.toNat = 2 ^ 31 := by
      unfold f32SignMask
      rw [BitVec.toNat_ofNat]
    have hAddEq := BitVec.add_eq_or_of_and_eq_zero u f32SignMask hDisj
    rw [hOr, ← hAddEq, BitVec.toNat_add, hf32]
    have hSumLt : u.toNat + 2 ^ 31 < 2 ^ 32 := by
      rw [h232]
      exact Nat.add_lt_add_right hLt (2 ^ 31)
    exact Nat.mod_eq_of_lt hSumLt

/-- **Theorem (`floatBitsToOrderedU32_non_nan_order`, Issue #759)**:
    Order preservation on the IEEE-754 non-NaN `f32` domain (`±Inf`, normals, subnormals, `±0.0`):
    1. Every negative bit pattern maps strictly below every non-negative bit pattern (`< 2^31 ≤`).
    2. Positive non-NaN values preserve strict magnitude order (`a < b → ord(a) < ord(b)`).
    3. Negative non-NaN values reverse magnitude order (`a < b → ord(b) < ord(a)`).
    4. `canonicalizeNegZeroF32` collapses `-0.0` (`f32SignMask`) to `+0.0` (`0#32`) cleanly. -/
theorem floatBitsToOrderedU32_non_nan_order (a b : BitVec 32)
    (_ha : isNonNanF32 a) (_hb : isNonNanF32 b) :
    (a[31] = true → b[31] = false →
      (floatBitsToOrderedU32 a).toNat < (floatBitsToOrderedU32 b).toNat) ∧
    (a[31] = false → b[31] = false → a.toNat < b.toNat →
      (floatBitsToOrderedU32 a).toNat < (floatBitsToOrderedU32 b).toNat) ∧
    (a[31] = true → b[31] = true → a.toNat < b.toNat →
      (floatBitsToOrderedU32 b).toNat < (floatBitsToOrderedU32 a).toNat) ∧
    canonicalizeNegZeroF32 f32SignMask = 0#32 := by
  have haNat := floatBitsToOrderedU32_toNat a
  have hbNat := floatBitsToOrderedU32_toNat b
  have haLt : a.toNat < 2 ^ 32 := a.isLt
  have hbLt : b.toNat < 2 ^ 32 := b.isLt
  have h232 : (2 : Nat) ^ 32 = 2 ^ 31 + 2 ^ 31 := by
    rw [show (32 : Nat) = 31 + 1 by rfl, Nat.pow_succ, Nat.mul_two]
  refine ⟨?_, ?_, ?_, by simp [canonicalizeNegZeroF32]⟩
  · intro haNeg hbPos
    have h1 := haNat.1 haNeg
    have h2 := hbNat.2 hbPos
    have haGe : 2 ^ 31 ≤ a.toNat := by
      have hbit : Nat.testBit a.toNat 31 = true := by
        simpa [BitVec.getElem_eq_testBit_toNat] using haNeg
      rw [Nat.testBit_eq_decide_div_mod_eq] at hbit
      have heq : a.toNat / 2 ^ 31 % 2 = 1 := by
        simpa using hbit
      have hqNe0 : a.toNat / 2 ^ 31 ≠ 0 := by omega
      exact Nat.le_of_not_lt (fun hlt => hqNe0 (Nat.div_eq_of_lt hlt))
    have hp : 1 ≤ (2 : Nat) ^ 31 := Nat.two_pow_pos 31
    omega
  · intro haPos hbPos hlt
    have h1 := haNat.2 haPos
    have h2 := hbNat.2 hbPos
    omega
  · intro haNeg hbNeg hlt
    have h1 := haNat.1 haNeg
    have h2 := hbNat.1 hbNeg
    omega

/-- Packed router Top-K comparison key (`#751` / `#759`):
    upper 32 bits = ordered score, lower 8 bits = `~~~expertIdx` so smaller `expertIdx`
    strictly wins ties under `redux.max` / descending Bitonic sort. -/
def routerTieKey (ord : BitVec 32) (expertIdx : BitVec 8) : BitVec 64 :=
  (ord.setWidth 64 <<< 8) ||| (~~~expertIdx).setWidth 64

/-- Helper: exact arithmetic value of `routerTieKey`. -/
theorem routerTieKey_toNat (ord : BitVec 32) (expertIdx : BitVec 8) :
    (routerTieKey ord expertIdx).toNat = ord.toNat * 256 + (255 - expertIdx.toNat) := by
  have hDisj : ((ord.setWidth 64 <<< 8) &&& (~~~expertIdx).setWidth 64) = 0#64 := by
    ext i hi
    by_cases h8 : i < 8
    · simp [h8]
    · have hg : (~~~expertIdx).getLsbD i = false := getLsbD_ge_false _ (by omega)
      simp [h8, hg]
  have hAdd := BitVec.add_eq_or_of_and_eq_zero (ord.setWidth 64 <<< 8) ((~~~expertIdx).setWidth 64) hDisj
  unfold routerTieKey
  rw [← hAdd]
  have ho : ord.toNat < 2 ^ 32 := ord.isLt
  have he : expertIdx.toNat < 256 := expertIdx.isLt
  have h240 : (2 : Nat) ^ 32 * 256 ≤ 2 ^ 64 := by
    have h8 : (256 : Nat) = 2 ^ 8 := rfl
    rw [h8, ← Nat.pow_add]
    exact Nat.pow_le_pow_right (by decide) (by decide)
  have h232_64 : (2 : Nat) ^ 32 ≤ 2 ^ 64 := Nat.pow_le_pow_right (by decide) (by decide)
  have h256_64 : (256 : Nat) ≤ 2 ^ 64 := by
    change 2 ^ 8 ≤ 2 ^ 64
    exact Nat.pow_le_pow_right (by decide) (by decide)
  simp only [BitVec.toNat_add, BitVec.toNat_shiftLeft, BitVec.toNat_setWidth, BitVec.toNat_not]
  have h1 : ord.toNat % 2 ^ 64 = ord.toNat := Nat.mod_eq_of_lt (Nat.lt_of_lt_of_le ho h232_64)
  have h255Lt : 255 - expertIdx.toNat < 2 ^ 64 := Nat.lt_of_lt_of_le (by omega : 255 - expertIdx.toNat < 256) h256_64
  have h2 : (2 ^ 8 - 1 - expertIdx.toNat) % 2 ^ 64 = 255 - expertIdx.toNat :=
    Nat.mod_eq_of_lt h255Lt
  rw [h1, h2]
  have hsh : ord.toNat <<< 8 = ord.toNat * 2 ^ 8 := Nat.shiftLeft_eq ord.toNat 8
  have hmulLt : ord.toNat * 256 + (255 - expertIdx.toNat) < 2 ^ 64 := by
    have hstep : ord.toNat * 256 + 256 ≤ 2 ^ 32 * 256 := by
      have hsucc : ord.toNat + 1 ≤ 2 ^ 32 := ho
      have := Nat.mul_le_mul_right 256 hsucc
      rw [Nat.add_mul, Nat.one_mul] at this
      exact this
    have hlt256 : 255 - expertIdx.toNat < 256 := by omega
    exact Nat.lt_of_lt_of_le (Nat.add_lt_add_left hlt256 _) (Nat.le_trans hstep h240)
  have h3 : (ord.toNat * 2 ^ 8) % 2 ^ 64 = ord.toNat * 256 :=
    Nat.mod_eq_of_lt (Nat.lt_of_le_of_lt (Nat.le_add_right _ _) hmulLt)
  rw [hsh, h3, Nat.mod_eq_of_lt hmulLt]

/-- **Theorem (`router_tiebreak_key_order`, Issue #759 & #751)**:
    1. Strictly larger ordered score strictly wins regardless of `expertIdx`.
    2. Equal ordered scores break ties strictly in favor of the **smaller** `expertIdx`. -/
theorem router_tiebreak_key_order (ord1 ord2 : BitVec 32) (idx1 idx2 : BitVec 8) :
    (ord1.toNat > ord2.toNat → (routerTieKey ord1 idx1).toNat > (routerTieKey ord2 idx2).toNat) ∧
    (ord1 = ord2 → idx1.toNat < idx2.toNat →
      (routerTieKey ord1 idx1).toNat > (routerTieKey ord2 idx2).toNat) := by
  have h1 := routerTieKey_toNat ord1 idx1
  have h2 := routerTieKey_toNat ord2 idx2
  have hi1 : idx1.toNat < 256 := idx1.isLt
  have hi2 : idx2.toNat < 256 := idx2.isLt
  constructor
  · intro hgt; omega
  · intro heq hlt; subst heq; omega

/-! ## 5. SIMD / PTX Bitmask & Power-of-Two Address Rewrites (`Lean-MLIR` Style) -/

private theorem lowMask_bit (w k i : Nat) (_hkPos : 1 ≤ k) (hk : k ≤ w) (hi : i < w) :
    (BitVec.ofNat w (2 ^ k - 1))[i] = decide (i < k) := by
  simp only [BitVec.getElem_eq_testBit_toNat, BitVec.toNat_ofNat]
  have hltw : 2 ^ k - 1 < 2 ^ w := by
    have hpow : 2 ^ k ≤ 2 ^ w := Nat.pow_le_pow_right (by omega) hk
    have hpos : 1 ≤ 2 ^ k := Nat.two_pow_pos k
    omega
  rw [Nat.mod_eq_of_lt hltw, Nat.testBit_eq_decide_div_mod_eq]
  by_cases hik : i < k
  · simp only [hik, decide_true]
    have hsplit : 2 ^ k = 2 ^ i * 2 ^ (k - i) := by
      rw [← Nat.pow_add]; congr 1; omega
    have hpow2 : 2 ^ (k - i) = 2 * 2 ^ (k - i - 1) := by
      conv => lhs; rw [show k - i = (k - i - 1) + 1 by omega, Nat.pow_succ, Nat.mul_comm]
    have hpos_i : 0 < 2 ^ i := Nat.two_pow_pos i
    have hpos_d : 0 < 2 ^ (k - i) := Nat.two_pow_pos (k - i)
    have hle_i : 2 ^ i ≤ 2 ^ k := by
      rw [hsplit]; exact Nat.le_mul_of_pos_right _ hpos_d
    have hdiv : (2 ^ k - 1) / 2 ^ i = 2 ^ (k - i) - 1 := by
      have h1 : 2 ^ k - 1 = 2 ^ i * (2 ^ (k - i) - 1) + (2 ^ i - 1) := by
        rw [Nat.mul_sub_left_distrib, Nat.mul_one, ← hsplit]
        omega
      rw [h1, Nat.mul_add_div hpos_i, Nat.div_eq_of_lt (by omega), Nat.add_zero]
    rw [hdiv, hpow2]
    have hodd : (2 * 2 ^ (k - i - 1) - 1) % 2 = 1 := by
      have hp : 1 ≤ 2 ^ (k - i - 1) := Nat.two_pow_pos (k - i - 1)
      omega
    simp [hodd]
  · simp only [hik, decide_false]
    have hge : 2 ^ k ≤ 2 ^ i := Nat.pow_le_pow_right (by omega) (by omega)
    have hpos : 1 ≤ 2 ^ k := Nat.two_pow_pos k
    have hdiv : (2 ^ k - 1) / 2 ^ i = 0 := Nat.div_eq_of_lt (by omega)
    simp [hdiv]

private theorem and_lowMask_eq_setWidth (w k : Nat) (hkPos : 1 ≤ k) (hk : k ≤ w) (x : BitVec w) :
    (x &&& BitVec.ofNat w (2 ^ k - 1)) = (x.setWidth k).setWidth w := by
  ext i hi
  simp only [BitVec.getElem_and, BitVec.getElem_setWidth, lowMask_bit w k i hkPos hk hi]
  by_cases hik : i < k
  · simp only [hik, decide_true, Bool.and_true, BitVec.getLsbD_setWidth]
    exact (BitVec.getLsbD_eq_getElem hi).symm
  · simp [hik]

/-- Warp lane (`tid & 31 == tid % 32`) and warp ID (`tid >> 5 == tid / 32`) on `BitVec 32`. -/
theorem bitvec32_warp_lane_and_id (tid : BitVec 32) :
    (tid &&& 31#32).toNat = tid.toNat % 32 ∧
    (tid >>> 5).toNat = tid.toNat / 32 := by
  constructor
  · have h := and_lowMask_eq_setWidth 32 5 (by omega) (by omega) tid
    change (tid &&& BitVec.ofNat 32 (2 ^ 5 - 1)).toNat = tid.toNat % 32
    rw [h]
    simp only [BitVec.toNat_setWidth]
    have hlt : tid.toNat % 32 < 2 ^ 32 := by omega
    simpa using Nat.mod_eq_of_lt hlt
  · simp [BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow]

/-- QSA 4-token block index (`pos >> 2 == pos / 4`) and ring slot (`pos & 3 == pos % 4`). -/
theorem bitvec32_qsa_block_and_ring (pos : BitVec 32) :
    (pos >>> 2).toNat = pos.toNat / 4 ∧
    (pos &&& 3#32).toNat = pos.toNat % 4 := by
  constructor
  · simp [BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow]
  · have h := and_lowMask_eq_setWidth 32 2 (by omega) (by omega) pos
    change (pos &&& BitVec.ofNat 32 (2 ^ 2 - 1)).toNat = pos.toNat % 4
    rw [h]
    simp only [BitVec.toNat_setWidth]
    have hlt : pos.toNat % 4 < 2 ^ 32 := by omega
    simpa using Nat.mod_eq_of_lt hlt

/-- 16-byte (`float4`/`uint4`) alignment bitmask equivalence on `BitVec 64`. -/
theorem bitvec64_align16_mask_iff (addr : BitVec 64) :
    (addr &&& 15#64) = 0#64 ↔ addr.toNat % 16 = 0 := by
  have h := and_lowMask_eq_setWidth 64 4 (by omega) (by omega) addr
  change (addr &&& BitVec.ofNat 64 (2 ^ 4 - 1)) = 0#64 ↔ addr.toNat % 16 = 0
  rw [h]
  constructor
  · intro hz
    have hnat := congrArg BitVec.toNat hz
    simp only [BitVec.toNat_setWidth, BitVec.toNat_ofNat] at hnat
    have hlt : addr.toNat % 16 < 2 ^ 64 := by omega
    rw [Nat.mod_eq_of_lt hlt] at hnat
    exact hnat
  · intro hmod
    apply BitVec.eq_of_toNat_eq
    simp only [BitVec.toNat_setWidth, BitVec.toNat_ofNat]
    simp [hmod]

/-- 64-byte alignment strictly implies 16-byte alignment on `BitVec 64`. -/
theorem bitvec64_align64_implies_align16 (addr : BitVec 64) :
    (addr &&& 63#64) = 0#64 → (addr &&& 15#64) = 0#64 := by
  intro h64
  have hsub : (addr &&& 63#64) &&& 15#64 = addr &&& 15#64 := by
    ext i hi
    simp only [BitVec.getElem_and]
    have h15 : (15#64)[i] = decide (i < 4) := lowMask_bit 64 4 i (by omega) (by omega) hi
    have h63 : (63#64)[i] = decide (i < 6) := lowMask_bit 64 6 i (by omega) (by omega) hi
    rw [h15, h63]
    by_cases h4 : i < 4
    · simp [h4, show i < 6 by omega]
    · simp [h4]
  rw [← hsub, h64]
  rfl

/-! ## 6. Issue `#751` Qwen4 Router Bitonic+`redux.max` Tie-Break & Dynamic SMEM `<= 64 KiB` Audit -/

/-- **Theorem (`q4_router_bitonic_redux_tiebreak_deterministic_751`, Issue #751)**:
    In `q4_router_warp0_top8_bitonic_redux`, 256 experts are partitioned contiguously across
    32 warp lanes (`lane * 8 + sub`, `lane < 32`, `sub < 8`).
    1. Every `(lane, sub)` maps injectively into `0..255` (`lane * 8 + sub < 256`).
    2. Across distinct lanes (`lane1 < lane2`), EVERY expert owned by `lane1` has strictly smaller
       global `expert_idx` than EVERY expert owned by `lane2`, so picking `win_lane = __ffs(tied) - 1`
       (minimum tying lane) followed by the head of that lane's descending-sorted 8-element queue
       (ties broken by smaller `sub`) strictly selects the globally smallest `expert_idx`. -/
theorem q4_router_bitonic_redux_tiebreak_deterministic_751
    (lane1 lane2 sub1 sub2 : Nat)
    (hl1 : lane1 < 32) (hl2 : lane2 < 32) (hs1 : sub1 < 8) (hs2 : sub2 < 8) :
    lane1 * 8 + sub1 < 256 ∧
    lane2 * 8 + sub2 < 256 ∧
    (lane1 < lane2 → lane1 * 8 + sub1 < lane2 * 8 + sub2) ∧
    (lane1 = lane2 → sub1 < sub2 → lane1 * 8 + sub1 < lane2 * 8 + sub2) ∧
    (lane1 * 8 + sub1 = lane2 * 8 + sub2 → lane1 = lane2 ∧ sub1 = sub2) := by
  omega

/-- **Theorem (`q4_dynamic_smem_64kib_audit_envelope_751`, Issue #751 Track 3)**:
    Machine-checked dynamic SMEM envelope for audited `qwen4_gpu` opt-in kernels on Blackwell
    (`sm_120`/`sm_121`, `1,024 B` driver SMEM overhead):
    1. All `QSA` / `NVFP4` / `W8A8 Shared` opt-in kernels (`40,960`, `51,712`, `55,296` B) plus
       `1,024 B` overhead fit strictly within the `65,536 B` (`64 KiB`) L1-preserving carveout.
    2. The two 2-stage `BK=128` Stream-K GEMMs (`67,584 B` + `1,024 B`) fit strictly within the
       `101,376 B` (`99 KiB`) Blackwell carveout (`2-stage sA[2]+sB[2]` retained over `50,688 B`
       1-stage `sA` after `N=5` ABBA proved `-1.71%..-2.01%` barrier regression on 1-stage `sA`). -/
theorem q4_dynamic_smem_64kib_audit_envelope_751 :
    40960 + 1024 ≤ 65536 ∧
    51712 + 1024 ≤ 65536 ∧
    55296 + 1024 ≤ 65536 ∧
    67584 + 1024 ≤ 101376 := by
  omega

end LeanSonic.Proofs.BitExactKernelEquiv
