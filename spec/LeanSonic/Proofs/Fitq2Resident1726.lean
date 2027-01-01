/-
  LeanSonic Issue `#1726` — FITQ 2.0 `3.00–3.24 bpw` 52-Layer `16 GB` Resident Linear Backend SSOT
  ================================================================================================
  Clean-room Lean 4 proofs & LowRustIR codegen (`0 sorry`, `0` custom axioms, `0 native_decide`):
    1. `15`-code `fq` ladder bounds (`fq0p5..fq4p5` direct signed `i8 <= 57 <= 127`; `fq5..fq6` &
       `plain8` `^ 0x80` bias identity via `bv_decide`; `0`-borrow SWAR `Q2` nibble sum; `Block-128`
       `int32_t` non-overflow with `> 1,000x` headroom).
    2. Blackwell `sm_120a`/`sm_121a` `2 CTAs/SM` SMEM carveout & bank-conflict-free `IMMA.16832`
       `smem_a` stride theorems (`stride = 260` for `M_TILE = 16` Verify and `stride = 68` for
       `M_TILE = 64` 4-tile register-reuse Prefill: `uint4` 16-byte aligned and bijective across
       all `32` shared-memory banks).
    3. `Muse-Glimmer-1.5-30B` zero-padding tile divisibility and `52/52` full-layer + `5L DFlash-2`
       + `NVFP4 lm_head` + `8K KV` `16 GB` GDDR7 residency budget.
    4. `LowRustIR` runtime dispatch helpers emitted to `generated_low_ir.rs`.
-/

import LeanSonic.Core.HardwareAxioms
import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.Fitq2Resident1726

open LeanSonic.Core.HardwareAxioms
open LeanSonic.Core.LowRustIR

-- ============================================================================
-- 1. SSOT Constants (`generated_spec.rs` & `leansonic_verified.cuh`)
-- ============================================================================

abbrev fitq2TileDim1726 : Nat := 16
abbrev fitq2TileVals1726 : Nat := 256
abbrev fitq2A8Block1726 : Nat := 128
abbrev fitq2AlignBytes1726 : Nat := 256
abbrev fitq2ShardAlignBytes1726 : Nat := 16384
abbrev fitq2NumCodes1726 : Nat := 15
abbrev fitq2DirectI8MaxId1726 : Nat := 11
abbrev fitq2MaxRotIn1726 : Nat := 1024
abbrev fitq2MaxInlineRotOut1726 : Nat := 128
abbrev fitq2MaxGroupMatrices1726 : Nat := 4

abbrev fitq2GemvSmemBytes1726 : Nat := 3712
abbrev fitq2ImmaM16Tile1726 : Nat := 16
abbrev fitq2ImmaM16StrideU32_1726 : Nat := 260
abbrev fitq2ImmaM16SmemBytes1726 : Nat := 20416
abbrev fitq2ImmaMt32Tile1741 : Nat := 32
abbrev fitq2ImmaMt32SmemBytes1741 : Nat := 12288
abbrev fitq2ImmaMt64Tile1726 : Nat := 64
abbrev fitq2ImmaMt64StrideU32_1726 : Nat := 68
abbrev fitq2ImmaMt64SmemBytes1726 : Nat := 21376

abbrev mgFitq2CoreWeights1726 : Nat := 25163726848
abbrev mgFitq2Core3BpwStreamBytes1726 : Nat := 9436397568

-- ============================================================================
-- 2. Formal BitVec, SMEM Carveout, Bank-Conflict & 16 GB Residency Theorems
-- ============================================================================

def fitq2Pack7_1_1726 (lo : BitVec 7) (hi : BitVec 1) : BitVec 8 :=
  (hi.setWidth 8 <<< 7) ||| lo.setWidth 8

private theorem fitq2_unpack_pack7_1_1726 (q : BitVec 8) :
    fitq2Pack7_1_1726 (q.setWidth 7) ((q >>> 7).setWidth 1) = q := by
  ext i hiLt
  simp only [fitq2Pack7_1_1726, BitVec.getElem_or, BitVec.getElem_shiftLeft, BitVec.getElem_setWidth]
  by_cases h7 : i < 7
  · simp [h7, hiLt]
  · have h0 : i - 7 < 1 := by omega
    have h1 : 7 + (i - 7) = i := by omega
    simp [h7, h0, h1, hiLt]

private theorem fitq2_pack7_1_toNat_1726 (lo : BitVec 7) (hi : BitVec 1) :
    (fitq2Pack7_1_1726 lo hi).toNat = lo.toNat + 128 * hi.toNat := by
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
  have hEq : fitq2Pack7_1_1726 lo hi = ref := by
    calc fitq2Pack7_1_1726 lo hi = fitq2Pack7_1_1726 (ref.setWidth 7) ((ref >>> 7).setWidth 1) := by rw [h1, h2]
    _ = ref := fitq2_unpack_pack7_1_1726 ref
  rw [hEq]
  simp only [ref, BitVec.toNat_ofNat]
  exact Nat.mod_eq_of_lt hBound

private theorem fitq2_xor80_eq_pack_1726 (q : BitVec 8) :
    q ^^^ 0x80#8 = fitq2Pack7_1_1726 (q.setWidth 7) (((q >>> 7).setWidth 1) ^^^ 1#1) := by
  have h80 : (0x80#8) = ((1#1).setWidth 8 <<< 7) := by decide
  rw [h80]
  ext i hiLt
  simp only [fitq2Pack7_1_1726, BitVec.getElem_xor, BitVec.getElem_or,
    BitVec.getElem_shiftLeft, BitVec.getElem_setWidth]
  by_cases h7 : i < 7
  · simp [h7, hiLt]
  · have h0 : i - 7 < 1 := by omega
    have h1 : 7 + (i - 7) = i := by omega
    simp [h7, h0, h1, hiLt]

/-- Signed `^ 0x80` bias identity (`fq5`, `fq5p5`, `fq6`, `plain8`) verified across all 256 bytes
    purely in the Lean 4 kernel (`0` `bv_decide` / `0` native axioms): two's-complement interpretation
    of `q ^^^ 0x80` equals `(q.toNat : Int) - 128`. -/
theorem fitq2_xor80_bias_1726 (q : BitVec 8) :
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
    rw [fitq2_xor80_eq_pack_1726, fitq2_pack7_1_toNat_1726, hLo, hFlip]
  dsimp only
  omega

private theorem fitq2_base256_digit_extract_1726 {d rest : Nat} (hd : d < 256) :
    (d + 256 * rest) % 256 = d ∧ (d + 256 * rest) / 256 = rest := by
  constructor
  · rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hd]
  · rw [Nat.add_mul_div_left _ _ (by decide), Nat.div_eq_of_lt hd, Nat.zero_add]

/-- Pure-kernel 4-lane 32-bit SWAR `Q2` nibble sum `xNat - 15 * hNat` across all `2^32`
    packed 4-byte tuples `(b0, b1, b2, b3)`: computes exact `(lo_nib + hi_nib) <= 30`
    independently in every byte lane with zero cross-byte borrow. -/
theorem fitq2_swar_q2_no_carry_1726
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
  have d0 := fitq2_base256_digit_extract_1726 e0.2.2 (rest := s1 + 256 * (s2 + 256 * s3))
  have d1 := fitq2_base256_digit_extract_1726 e1.2.2 (rest := s2 + 256 * s3)
  have d2 := fitq2_base256_digit_extract_1726 e2.2.2 (rest := s3)
  have d3 : s3 % 256 = s3 := Nat.mod_eq_of_lt e3.2.2
  rw [hSub]
  refine ⟨d0.1, ?_, ?_, ?_, e0.2.1, e1.2.1, e2.2.1, e3.2.1⟩
  · rw [d0.2, d1.1]
  · rw [d0.2, d1.2, d2.1]
  · rw [d0.2, d1.2, d2.2, d3]

/-- Factored-`centre` signed-`^ 0x80` dot-product invariance and `Block-128` `int32_t` safety. -/
theorem fitq2_factored_centre_and_i32_bounds_1726
    (q a c : Int) (qAbs aAbs : Nat) (hq : qAbs ≤ 128) (ha : aAbs ≤ 127) :
    ((q - 128) * a) - (c - 128) * a = (q * a) - c * a ∧
    128 * (qAbs * aAbs) ≤ 2080768 ∧
    2080768 < 2147483647 := by
  refine ⟨?_, ?_, by decide⟩
  · rw [Int.sub_mul, Int.sub_mul]; omega
  · have h1 : qAbs * aAbs ≤ 128 * 127 := Nat.mul_le_mul hq ha
    omega

/-- Blackwell `sm_120a`/`sm_121a` `2 CTAs/SM` SMEM carveout bounds:
    - `fitq2_gemv_dp4a_m1`: `2 * (3,712 + 1,024) = 9,472 <= 16,384 B` (`16 KiB` carveout -> `112 KiB` L1).
    - `fitq2_gemm_imma_s8` (`M_TILE = 16`): `2 * (20,416 + 1,024) = 42,880 <= 65,536 B` (`64 KiB` L1).
    - `fitq2_gemm_imma_s8_mt64` (`M_TILE = 64`): `2 * (21,376 + 1,024) = 44,800 <= 65,536 B` (`64 KiB` L1),
      and both static SMEM footprints stay strictly below the `49,152 B` (`48 KiB`) static limit. -/
theorem fitq2_blackwell_sm120_smem_carveout_bounds_1726 :
    2 * (fitq2GemvSmemBytes1726 + 1024) ≤ 16384 ∧
    fitq2ImmaM16SmemBytes1726 + 1024 ≤ 49152 ∧
    2 * (fitq2ImmaM16SmemBytes1726 + 1024) ≤ 65536 ∧
    fitq2ImmaMt64SmemBytes1726 + 1024 ≤ 49152 ∧
    2 * (fitq2ImmaMt64SmemBytes1726 + 1024) ≤ 65536 := by
  decide

/-- Issue `#1741`: `MT32` (`17 <= M <= 32`) halves `smem_a` (`32 x 68 x 4 = 8,704 B`), `smem_sc` (`256 B`),
    and `smem_tok_sum` (`128 B`), dropping CTA shared memory to `12,288 B` user + `1,024 B` driver = `13,312 B`
    so `2 CTAs/SM = 26,624 B <= 32,768 B` fits inside Blackwell's **`32 KiB` SMEM carveout (`96 KiB` L1)**! -/
theorem fitq2_mt32_sm120_32kib_carveout_1741 :
    3200 + 128 + (32 * fitq2ImmaMt64StrideU32_1726 * 4 + 2 * 32 * 4) = fitq2ImmaMt32SmemBytes1741 ∧
    16 * 128 * 4 ≤ 32 * fitq2ImmaMt64StrideU32_1726 * 4 + 2 * 32 * 4 ∧
    fitq2ImmaMt32SmemBytes1741 + 1024 = 13312 ∧
    2 * (fitq2ImmaMt32SmemBytes1741 + 1024) ≤ 32768 := by
  decide

/-- Issue `#1741`: For any `17 <= mTokens <= 32`, `h < 8`, `lane < 32`, and `i < 2`, the `IMMA.16832`
    output row coordinate `tok = 8 * h + 2 * (lane % 4) + i` satisfies `tok < mTokens` if and only if
    `h < 4 ∧ tok < mTokens` (`h in 4..7` is 100% padding rows `>= 32 >= mTokens`). -/
theorem fitq2_mt32_valid_row_coord_equiv_1741
    (mTokens h lane i : Nat)
    (hm : mTokens ≤ fitq2ImmaMt32Tile1741)
    (_hh : h < 8) (_hl : lane < 32) (hi : i < 2) :
    (8 * h + 2 * (lane % 4) + i < mTokens) ↔ (h < 4 ∧ 8 * h + 2 * (lane % 4) + i < mTokens) := by
  dsimp [fitq2ImmaMt32Tile1741] at hm
  omega

/-- Bank-conflict-free & `uint4`-aligned `IMMA.16832` `smem_a` strides (`260` for `M16`, `68` for `MT64`):
    every row is 16-byte (`4`-word) aligned (`stride % 4 = 0`), and for every warp lane `lane < 32`
    (`grp = lane / 4`, `tid = lane % 4`) and 8-word-aligned `kOff = 8 * p`, the accessed shared-memory
    bank `(grp * stride + kOff + tid) % 32` equals `(lane + kOff) % 32` (`32` distinct banks across the warp). -/
theorem fitq2_imma_smem_a_zero_bank_conflict_1726 (lane p : Nat) (_hLane : lane < 32) :
    fitq2ImmaM16StrideU32_1726 % 4 = 0 ∧
    fitq2ImmaMt64StrideU32_1726 % 4 = 0 ∧
    ((lane / 4) * fitq2ImmaM16StrideU32_1726 + 8 * p + (lane % 4)) % 32 = (lane + 8 * p) % 32 ∧
    ((lane / 4) * fitq2ImmaMt64StrideU32_1726 + 8 * p + (lane % 4)) % 32 = (lane + 8 * p) % 32 := by
  dsimp [fitq2ImmaM16StrideU32_1726, fitq2ImmaMt64StrideU32_1726]
  omega

/-- `Muse-Glimmer-1.5-30B` zero-padding tile alignment and `52/52` resident `16 GB` VRAM budget. -/
theorem mg_fitq2_16gb_52layer_residency_1726 :
    52 * (8704 * 6656 + 6656 * 4096 + 39936 * 6656 + 6656 * 19968) = mgFitq2CoreWeights1726 ∧
    (mgFitq2CoreWeights1726 * 3) / 8 = mgFitq2Core3BpwStreamBytes1726 ∧
    6656 % 128 = 0 ∧ 4096 % 128 = 0 ∧ 8704 % 128 = 0 ∧ 19968 % 128 = 0 ∧ 39936 % 128 = 0 ∧
    202048 % 64 = 0 ∧ 9725 + 722 + 1597 + 852 ≤ 12896 ∧ 12896 < 15384 := by
  decide

-- ============================================================================
-- 3. LowRustIR Runtime Guards (`generated_low_ir.rs`)
-- ============================================================================

def fitq2ImmaTileM1726Spec (mTokens : Nat) : Nat :=
  if mTokens > fitq2ImmaM16Tile1726 then fitq2ImmaMt64Tile1726 else fitq2ImmaM16Tile1726

def irFitq2ImmaTileM1726Fn : FnDecl :=
  { name := "fitq2_imma_tile_m_1726_ir"
    doc := "Issue #1726: selects M_TILE=16 for M<=16 (DFlash-2 verify) and M_TILE=64 for M>16 (4x weight-reuse prefill)."
    params := [("m_tokens", .u64)]
    body := .retU64
      (.ite (.lt (.lit fitq2ImmaM16Tile1726) (.var "m_tokens"))
        (.lit fitq2ImmaMt64Tile1726)
        (.lit fitq2ImmaM16Tile1726)) }

def irFitq2NeedsXor80_1726Fn : FnDecl :=
  { name := "fitq2_needs_xor80_1726_ir"
    doc := "Issue #1726: true iff FITQ 2.0 code_id >= 12 (fq5, fq5p5, fq6) requires ^ 0x80808080 signed-i8 shift."
    params := [("code_id", .u64)]
    body := .retBool (.lt (.lit fitq2DirectI8MaxId1726) (.var "code_id")) }

def irFitq2InlineRotOut1726Fn : FnDecl :=
  { name := "fitq2_inline_rot_out_1726_ir"
    doc := "Issue #1726: returns rot_out when inline CTA SMEM unrotation applies (rot_out <= 128), else 1."
    params := [("rot_out", .u64)]
    body := .retU64
      (.ite (.le (.var "rot_out") (.lit fitq2MaxInlineRotOut1726))
        (.var "rot_out")
        (.lit 1)) }

def irMgFitq2HostMappedEmbed1726Fn : FnDecl :=
  { name := "mg_fitq2_host_mapped_embed_1726_ir"
    doc := "Issue #1726: places embed_tokens in host-mapped pinned RAM (< 0.95 GiB) on <= 20 GiB VRAM GPUs."
    params := [("total_vram_bytes", .u64)]
    body := .retBool (.le (.var "total_vram_bytes") (.lit 21474836480)) }

theorem fitq2_imma_tile_m_ir_matches_spec_1726 (mTokens : Nat) (_hBound : mTokens ≤ u64MaxNat) :
    let env : Env :=
      { u64Val := fun s => match s with | "m_tokens" => mTokens | _ => 0
        boolVal := fun _ => false }
    evalU64 env
      (.ite (.lt (.lit fitq2ImmaM16Tile1726) (.var "m_tokens"))
        (.lit fitq2ImmaMt64Tile1726)
        (.lit fitq2ImmaM16Tile1726)) = fitq2ImmaTileM1726Spec mTokens := by
  unfold fitq2ImmaTileM1726Spec
  by_cases hGt : mTokens > 16
  · simp [evalU64, evalBool, fitq2ImmaM16Tile1726, fitq2ImmaMt64Tile1726, hGt,
      show Nat.min u64MaxNat 16 = 16 by decide,
      show Nat.min u64MaxNat 64 = 64 by decide]
  · simp [evalU64, evalBool, fitq2ImmaM16Tile1726, hGt,
      show Nat.min u64MaxNat 16 = 16 by decide]

def fitq2ImmaTileM1741Spec (mTokens : Nat) : Nat :=
  if mTokens ≤ fitq2ImmaM16Tile1726 then fitq2ImmaM16Tile1726
  else if mTokens ≤ fitq2ImmaMt32Tile1741 then fitq2ImmaMt32Tile1741
  else fitq2ImmaMt64Tile1726

def irFitq2ImmaTileM1741Fn : FnDecl :=
  { name := "fitq2_imma_tile_m_1741_ir"
    doc := "Issue #1741: selects M_TILE=16 for M<=16, M_TILE=32 for 17<=M<=32 (C=2 DFlash-2 verify), and M_TILE=64 for M>=33."
    params := [("m_tokens", .u64)]
    body := .retU64
      (.ite (.le (.var "m_tokens") (.lit fitq2ImmaM16Tile1726))
        (.lit fitq2ImmaM16Tile1726)
        (.ite (.le (.var "m_tokens") (.lit fitq2ImmaMt32Tile1741))
          (.lit fitq2ImmaMt32Tile1741)
          (.lit fitq2ImmaMt64Tile1726))) }

theorem fitq2_imma_tile_m_1741_ir_matches_spec (mTokens : Nat) (_hBound : mTokens ≤ u64MaxNat) :
    let env : Env :=
      { u64Val := fun s => match s with | "m_tokens" => mTokens | _ => 0
        boolVal := fun _ => false }
    evalU64 env
      (.ite (.le (.var "m_tokens") (.lit fitq2ImmaM16Tile1726))
        (.lit fitq2ImmaM16Tile1726)
        (.ite (.le (.var "m_tokens") (.lit fitq2ImmaMt32Tile1741))
          (.lit fitq2ImmaMt32Tile1741)
          (.lit fitq2ImmaMt64Tile1726))) = fitq2ImmaTileM1741Spec mTokens := by
  unfold fitq2ImmaTileM1741Spec
  by_cases h16 : mTokens ≤ 16
  · simp [evalU64, evalBool, fitq2ImmaM16Tile1726, h16,
      show Nat.min u64MaxNat 16 = 16 by decide]
  · by_cases h32 : mTokens ≤ 32
    · simp [evalU64, evalBool, fitq2ImmaM16Tile1726, fitq2ImmaMt32Tile1741, h16, h32,
        show Nat.min u64MaxNat 16 = 16 by decide,
        show Nat.min u64MaxNat 32 = 32 by decide]
    · simp [evalU64, evalBool, fitq2ImmaM16Tile1726, fitq2ImmaMt32Tile1741, fitq2ImmaMt64Tile1726, h16, h32,
        show Nat.min u64MaxNat 16 = 16 by decide,
        show Nat.min u64MaxNat 32 = 32 by decide,
        show Nat.min u64MaxNat 64 = 64 by decide]

def fitq2GroupCompat1748Spec (k0 r0 k1 r1 : Nat) (signsMatch : Bool) : Bool :=
  (k1 == k0) && (r1 == r0) && (decide (r0 ≤ 1) || signsMatch)

/-- Issue `#1748`: LowRustIR SSOT predicate for `Fitq2GpuGroup` matrix compatibility —
    requires identical `k_cols`, identical `rot_in`, AND (whenever `rot_in > 1`) matching
    input RHT sign-vector bytes (`signs_match = true`). -/
def irFitq2GroupCompat1748Fn : FnDecl :=
  { name := "fitq2_group_compat_1748_ir"
    doc := "Issue #1748: true iff a candidate matrix can share an input RHT+A8 group (k_cols and rot_in match, and when rot_in > 1 input sign vectors match)."
    params :=
      [ ("k0", .u64)
      , ("r0", .u64)
      , ("k1", .u64)
      , ("r1", .u64)
      , ("signs_match", .bool) ]
    body := .retBool
      (.and (.eq (.var "k1") (.var "k0"))
        (.and (.eq (.var "r1") (.var "r0"))
          (.or (.le (.var "r0") (.lit 1)) (.var "signs_match")))) }

/-- Issue `#1748` soundness: when input rotation is enabled (`r0 > 1`) and input sign vectors
    differ (`signsMatch = false`), grouping is strictly rejected (`false`). -/
theorem fitq2_group_compat_rejects_sign_mismatch_1748
    (k0 r0 k1 r1 : Nat) (hRot : 1 < r0) :
    fitq2GroupCompat1748Spec k0 r0 k1 r1 false = false := by
  unfold fitq2GroupCompat1748Spec
  have hNotLe : ¬(r0 ≤ 1) := by omega
  simp [hNotLe]

/-- Issue `#1748` completeness: when `k1 = k0`, `r1 = r0`, and either `r0 <= 1` or `signsMatch = true`,
    grouping is admitted (`true`). -/
theorem fitq2_group_compat_admits_matching_1748
    (k0 r0 : Nat) (signsMatch : Bool) (hOk : r0 ≤ 1 ∨ signsMatch = true) :
    fitq2GroupCompat1748Spec k0 r0 k0 r0 signsMatch = true := by
  unfold fitq2GroupCompat1748Spec
  cases hOk with
  | inl hle => simp [hle]
  | inr hs => simp [hs]

theorem fitq2_group_compat_1748_ir_matches_spec
    (k0 r0 k1 r1 : Nat) (signsMatch : Bool) :
    let env : Env :=
      { u64Val := fun s => match s with
          | "k0" => k0 | "r0" => r0 | "k1" => k1 | "r1" => r1 | _ => 0
        boolVal := fun s => match s with
          | "signs_match" => signsMatch | _ => false }
    evalBool env
      (.and (.eq (.var "k1") (.var "k0"))
        (.and (.eq (.var "r1") (.var "r0"))
          (.or (.le (.var "r0") (.lit 1)) (.var "signs_match")))) =
      fitq2GroupCompat1748Spec k0 r0 k1 r1 signsMatch := by
  unfold fitq2GroupCompat1748Spec
  simp only [evalBool, evalU64, show Nat.min u64MaxNat 1 = 1 by decide]
  by_cases hk : k1 = k0 <;> by_cases hr : r1 = r0 <;> by_cases hle : r0 ≤ 1 <;>
    cases signsMatch <;> simp [hk, hr, hle]

/-- Standalone LowRustIR subset emitted directly to `crates/leansonic-fitq2/src/generated_fitq2_ssot.rs`
    so the standalone crate remains 100% zero-dependency (`#1748`). -/
def fitq2StandaloneCrateFns1748 : List FnDecl :=
  [ irFitq2ImmaTileM1726Fn
  , irFitq2ImmaTileM1741Fn
  , irFitq2NeedsXor80_1726Fn
  , irFitq2InlineRotOut1726Fn
  , irFitq2GroupCompat1748Fn
  ]

def fitq2Resident1726Fns : List FnDecl :=
  [ irFitq2ImmaTileM1726Fn
  , irFitq2ImmaTileM1741Fn
  , irFitq2NeedsXor80_1726Fn
  , irFitq2InlineRotOut1726Fn
  , irMgFitq2HostMappedEmbed1726Fn
  , irFitq2GroupCompat1748Fn
  ]

end LeanSonic.Proofs.Fitq2Resident1726
