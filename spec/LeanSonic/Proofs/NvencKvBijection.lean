/-
  LeanSonic — NVENC YUV444 Byte-Plane Bijection & Chunk Reassembly Proofs (Issue #803)
  ====================================================================================
  Formalizes the clean-room resting-KV transport layer for Issue #803:
  1. Exact bijection between 16-bit KV elements (FP16 / BF16) and planar 8-bit
     `(Y = high byte, U = low byte, V = 0)` YUV 4:4:4 frames with zero color-space
     conversion, zero chroma subsampling (4:2:0 / 4:2:2 / NV12 forbidden), and zero
     10-bit repacking.
  2. Exact chunk split and reassembly invariance (`reassembleChunks (chunkList k xs) = xs`)
     for multi-engine NVENC/NVDEC chunk partitioning.
  3. Detectable `0-ULP` fail-closed transport verification: hardware NVENC/NVDEC
     bitstream equivalence is explicitly NOT axiomatized here — NVENC/NVDEC is modeled
     as an untrusted transport whose output is accepted ONLY upon exact per-chunk
     SHA-256 digest equality, falling back to cold prefill on any mismatch.

  All theorems below are 100% kernel-checked (`0 sorry`, `0 native_decide`, `0` custom
  axioms) and accepted by `leanchecker` and `con-ron --verified`.
-/

namespace LeanSonic.Proofs.NvencKvBijection

/-! ## 1. 16-Bit KV Element ↔ Planar 8-Bit Byte-Plane Bijection (`BitVec 16 ↔ BitVec 8 × BitVec 8`) -/

/-- Extracts the high byte (`bits 8..15`: sign + exponent + top mantissa) for the YUV444 `Y` plane. -/
def splitKv16Hi (x : BitVec 16) : BitVec 8 :=
  (x >>> 8).setWidth 8

/-- Extracts the low byte (`bits 0..7`: low mantissa) for the YUV444 `U` plane. -/
def splitKv16Lo (x : BitVec 16) : BitVec 8 :=
  x.setWidth 8

/-- Reconstructs a 16-bit KV element from planar `(hi, lo)` 8-bit `Y` and `U` pixels. -/
def joinKv16Planes (hi lo : BitVec 8) : BitVec 16 :=
  (hi.setWidth 16 <<< 8) ||| lo.setWidth 16

/-- Exact `split → join` identity for all `65,536` 16-bit FP16 / BF16 KV values (`#803`). -/
theorem kv16_byte_plane_roundtrip_803 (x : BitVec 16) :
    joinKv16Planes (splitKv16Hi x) (splitKv16Lo x) = x := by
  ext i hiLt
  simp only [joinKv16Planes, splitKv16Hi, splitKv16Lo, BitVec.getElem_or,
             BitVec.getElem_shiftLeft, BitVec.getElem_setWidth]
  by_cases h0 : i < 8
  · simp [h0, hiLt]
  · have h1 : i - 8 < 8 := by omega
    have h2 : 8 + (i - 8) = i := by omega
    simp [h0, h1, h2, hiLt]

/-- Exact `join → split` inverse for all `65,536` `(hi, lo)` byte pairs (`#803`). -/
theorem kv16_byte_plane_inverse_803 (hi lo : BitVec 8) :
    splitKv16Hi (joinKv16Planes hi lo) = hi ∧
    splitKv16Lo (joinKv16Planes hi lo) = lo := by
  constructor
  · ext i hiLt
    have h1 : 8 + i < 16 := by omega
    have h2 : ¬(8 + i < 8) := by omega
    simp [joinKv16Planes, splitKv16Hi, h1, h2, hiLt]
  · ext i hiLt
    simp [joinKv16Planes, splitKv16Lo]

/-! ## 2. Planar YUV 4:4:4 Packing (`Y = hi`, `U = lo`, `V = 0`) -/

/-- Packs a list of 16-bit KV elements into equal-length `(Y, U, V)` 8-bit YUV 4:4:4 planes. -/
def packKv16ToYuv444 (xs : List (BitVec 16)) :
    List (BitVec 8) × List (BitVec 8) × List (BitVec 8) :=
  (xs.map splitKv16Hi, xs.map splitKv16Lo, List.replicate xs.length 0#8)

/-- Unpacks planar `(Y, U)` 8-bit YUV 4:4:4 streams back into 16-bit KV elements. -/
def unpackYuv444ToKv16 (y u : List (BitVec 8)) : List (BitVec 16) :=
  List.zipWith joinKv16Planes y u

/-- **YUV 4:4:4 Bijective Framing Theorem (`yuv444_kv16_pack_unpack_exact_803`, `#803`)**:
    Packing any list of 16-bit KV elements into `(Y, U, V)` 8-bit YUV 4:4:4 planes preserves
    exact plane lengths (`|Y| = |U| = |V| = |xs|`) and unpacks back to `xs` bit-for-bit. -/
theorem yuv444_kv16_pack_unpack_exact_803 (xs : List (BitVec 16)) :
    let planes := packKv16ToYuv444 xs
    planes.1.length = xs.length ∧
    planes.2.1.length = xs.length ∧
    planes.2.2.length = xs.length ∧
    unpackYuv444ToKv16 planes.1 planes.2.1 = xs := by
  dsimp only [packKv16ToYuv444, unpackYuv444ToKv16]
  refine ⟨List.length_map .., List.length_map .., List.length_replicate, ?_⟩
  induction xs with
  | nil => rfl
  | cons x rest ih =>
    simp only [List.map_cons, List.zipWith_cons_cons, kv16_byte_plane_roundtrip_803, ih]

/-! ## 3. Multi-Engine Chunk Split / Reassembly & Detectable `0-ULP` Fail-Closed Transport -/

/-- Splits a byte/element sequence into contiguous chunks of size `k > 0` for NVENC multi-engine dispatch. -/
def chunkList {α : Type} (k : Nat) (hk : 0 < k) : List α → List (List α)
  | [] => []
  | a :: rest =>
    have hlt : ((a :: rest).drop k).length < (a :: rest).length := by
      simp only [List.length_drop, List.length_cons]
      omega
    (a :: rest).take k :: chunkList k hk ((a :: rest).drop k)
termination_by xs => xs.length

/-- Reassembles contiguous chunks in order. -/
def reassembleChunks {α : Type} (chunks : List (List α)) : List α :=
  chunks.flatten

/-- **Exact Chunk Split & Reassembly Theorem (`chunk_split_reassemble_exact_803`, `#803`)**:
    For every chunk size `k > 0` and every sequence `xs`, splitting `xs` across NVENC engines
    and reassembling the decoded chunks yields `xs` identically (`0` lost or reordered elements). -/
theorem chunk_split_reassemble_exact_803 {α : Type} (k : Nat) (hk : 0 < k) (xs : List α) :
    reassembleChunks (chunkList k hk xs) = xs := by
  unfold reassembleChunks
  induction xs using chunkList.induct k hk with
  | case1 => simp [chunkList]
  | case2 a rest hlt ih =>
    unfold chunkList
    simp only [List.flatten_cons, ih, List.take_append_drop]

/-- Runtime SHA-256 admission gate for an untrusted hardware NVENC/NVDEC transport (`#803`).
    Hardware codec equivalence is explicitly NOT axiomatized; any digest mismatch fails closed
    to `none` (triggering cold prefill fallback). -/
def admitDecodedChunk {α β : Type} [DecidableEq β]
    (digest : α → β) (expectedDigest : β) (decoded : α) : Option α :=
  if digest decoded = expectedDigest then some decoded else none

/-- **Detectable `0-ULP` Fail-Closed Transport Theorem (`detectable_zero_ulp_transport_803`, `#803`)**:
    1. If hardware decode reproduces an exact chunk (`decoded = orig`), admission returns `some orig`.
    2. Whenever any corruption causes `digest decoded ≠ digest orig`, admission fails closed (`none`)
       and never exposes a corrupted KV chunk to attention. -/
theorem detectable_zero_ulp_transport_803 {α β : Type} [DecidableEq β]
    (digest : α → β) (orig decoded : α) :
    admitDecodedChunk digest (digest orig) orig = some orig ∧
    (digest decoded ≠ digest orig → admitDecodedChunk digest (digest orig) decoded = none) := by
  constructor
  · simp [admitDecodedChunk]
  · intro hNe
    simp [admitDecodedChunk, hNe]

end LeanSonic.Proofs.NvencKvBijection
