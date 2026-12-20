/-
  LeanSonic — NemoChonk-Nano-95B-A7B (Mistral 5 Nano) Blackwell SSOT &
  Algebraic MXFP4 -> NVFP4 Exact Packing Proofs (`#1270`)
  ====================================================================
  Single-location Lean 4 formal specification covering:
    1. Exact `NemoChonk-Nano-95B-A7B-Preview` architecture geometry (`dim=3072`,
       `72` sublayers -> `40` mixer blocks [`32` GDP `r=3` + `8` DSA MQA] +
       `32` FFN sublayers [`4` Dense `12288` + `28` Latent MoE `512x10` `768->4096`],
       `3` Wide Residual streams, `vocab=262144`, `1` MTP layer).
    2. Constructive algebraic `MXFP4 (UE8M0)` -> `NVFP4 (UE4M3 + scale2)` packing proof:
       - `nc_mxfp4_to_nvfp4_finite_nonneg_1270`: output byte always `<= 0x78` (finite, non-negative, never NaN).
       - `nc_mxfp4_to_nvfp4_exact_identity_1270`: exact `0-ULP` algebraic identity across all 18 powers of 2
         (`e <= eMax <= e + 17`: `UE4M3(byte) * 2^(eMax - 8 - 127) = 2^(e - 127)`).
       - `nc_mxfp4_to_nvfp4_underflow_bound_1270`: dead blocks (`e + 17 < eMax`, `< 2^-18` of peak) flush cleanly to `0`.
    3. Exact `24 MiB` GDP recurrent state, `8 KiB/tok` MQA KV footprint, and half-rate
       algebraic `UE4M3` scale storage (`PRMT` 1-cycle register expansion to `scale_vec::4X`).
    4. `LowRustIR` runtime functions emitted into `crates/leansonic-core/src/generated_low_ir.rs`.
-/

import LeanSonic.Core.HardwareAxioms
import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.NemoChonk

open LeanSonic.Core.HardwareAxioms
open LeanSonic.Core.LowRustIR

-- ============================================================================
-- 1. NemoChonk-Nano-95B-A7B Architecture Constants (SSOT)
-- ============================================================================

def ncDim : Nat := 3072
def ncNumSublayers : Nat := 72
def ncNumBlocks : Nat := 40           -- 32 GDP ('M') + 8 DSA MQA ('*')
def ncGdpLayers : Nat := 32
def ncDsaLayers : Nat := 8
def ncDenseFfnLayers : Nat := 4       -- '-'
def ncMoeLayers : Nat := 28           -- 'E'
def ncNumResiduals : Nat := 3         -- Wide Residual streams
def ncVocabSize : Nat := 262144

-- Dense FFN & Latent MoE
def ncDenseHiddenDim : Nat := 12288
def ncNumExperts : Nat := 512
def ncExpertsPerTok : Nat := 10
def ncExpertLatentDim : Nat := 768
def ncExpertHiddenDim : Nat := 4096

-- DSA Sparse Multi-Query Attention (`n_kv_heads = 1`, NoPE)
def ncAttnHeads : Nat := 16
def ncAttnKvHeads : Nat := 1
def ncAttnHeadDim : Nat := 256
def ncDsaIdxHeads : Nat := 4
def ncDsaIdxHeadDim : Nat := 128
def ncDsaTopK : Nat := 2048

-- Gated Delta Product (GDP, `num_householder = 3`)
def ncGdpQkHeads : Nat := 24
def ncGdpVHeads : Nat := 24
def ncGdpQkHeadDim : Nat := 128
def ncGdpVHeadDim : Nat := 64
def ncGdpConvKernel : Nat := 4
def ncGdpHouseholder : Nat := 3
def ncGdpQDim : Nat := ncGdpQkHeads * ncGdpQkHeadDim                                  -- 3072
def ncGdpKDim : Nat := ncGdpQkHeads * ncGdpQkHeadDim * ncGdpHouseholder               -- 9216
def ncGdpVDim : Nat := ncGdpVHeads * ncGdpVHeadDim * ncGdpHouseholder                 -- 4608
def ncGdpOutDim : Nat := ncGdpVHeads * ncGdpVHeadDim                                  -- 1536
def ncGdpConvChannels : Nat := ncGdpQDim + ncGdpKDim + ncGdpVDim                      -- 16896

-- Quantization & Packing Constants
def ncMxfp4BlockSize : Nat := 32
def ncNvfp4BlockSize : Nat := 16
def ncMmaKTile : Nat := 64
def ncE4m3MaxPow2Byte : Nat := 120    -- 0x78 = 2^8 in UE4M3 (bias=7, exp=15, man=0)
def ncE4m3ExactSpan : Nat := 17       -- 18 exact powers of 2: 2^-9 .. 2^+8

-- ============================================================================
-- 2. Algebraic MXFP4 (UE8M0) -> NVFP4 (UE4M3 + scale2) Packing Definition
-- ============================================================================

/-- Maps an MXFP4 `UE8M0` exponent `e` relative to matrix maximum exponent `eMax`
    into an exact `UE4M3` byte (with tensor-level `scale2 = 2^(eMax - 8 - 127)`). -/
def ncMxfp4ExpToE4m3Byte (e eMax : Nat) : Nat :=
  if e ≤ eMax then
    let delta := eMax - e
    if delta ≤ 14 then
      (15 - delta) * 8
    else if delta = 15 then
      4
    else if delta = 16 then
      2
    else if delta = 17 then
      1
    else
      0
  else
    ncE4m3MaxPow2Byte

/-- Exact dyadic integer value `UE4M3(byte) * 2^9` for any non-negative finite `UE4M3` byte (`byte <= 0x78`). -/
def ue4m3ScaledNum (byte : Nat) : Nat :=
  let be := byte / 8
  let m := byte % 8
  if be = 0 then m else (8 + m) * (2 ^ (be - 1))

-- ============================================================================
-- 3. Constructive Algebraic Packing & Geometry Proofs (`0 sorry`, `0` axioms)
-- ============================================================================

/-- Every packed `UE4M3` byte is strictly `<= 0x78` (non-negative, finite, never NaN `0x7f`). -/
theorem nc_mxfp4_to_nvfp4_finite_nonneg_1270 (e eMax : Nat) :
    ncMxfp4ExpToE4m3Byte e eMax ≤ ncE4m3MaxPow2Byte ∧
    ncMxfp4ExpToE4m3Byte e eMax < 127 := by
  unfold ncMxfp4ExpToE4m3Byte ncE4m3MaxPow2Byte
  by_cases hle : e ≤ eMax
  · simp only [hle, ↓reduceIte]
    by_cases h14 : eMax - e ≤ 14
    · simp only [h14, ↓reduceIte]; omega
    · by_cases h15 : eMax - e = 15
      · simp [h15]
      · by_cases h16 : eMax - e = 16
        · simp [h16]
        · by_cases h17 : eMax - e = 17 <;> simp [h14, h15, h16, h17]
  · simp [hle]

private theorem ue4m3ScaledNum_normal_pow2_1270 (k : Nat) (hk : 1 ≤ k) :
    ue4m3ScaledNum (k * 8) = 2 ^ (k + 2) := by
  unfold ue4m3ScaledNum
  have hdiv : k * 8 / 8 = k := Nat.mul_div_cancel k (by omega)
  have hmod : k * 8 % 8 = 0 := Nat.mul_mod_left k 8
  rw [hdiv, hmod]
  have hk0 : k ≠ 0 := by omega
  simp only [hk0, ↓reduceIte, Nat.add_zero]
  have h8 : (8 : Nat) = 2 ^ 3 := by decide
  rw [h8, ← Nat.pow_add]
  congr 1
  omega

/-- Main Algebraic MXFP4 -> NVFP4 Packing Identity (`#1270`):
    For EVERY `(e, eMax)` with `e <= eMax <= e + 17` (18 consecutive powers of 2),
    `ue4m3ScaledNum(byte) * 2^eMax = 2^(e + 17)`, which dividing by `2^(9 + 8 + 127)` yields
    exact `0-ULP` equality `UE4M3(byte) * 2^(eMax - 135) = 2^(e - 127)`. -/
theorem nc_mxfp4_to_nvfp4_exact_identity_1270 (e eMax : Nat)
    (hLo : e ≤ eMax) (hHi : eMax ≤ e + ncE4m3ExactSpan) :
    ue4m3ScaledNum (ncMxfp4ExpToE4m3Byte e eMax) * (2 ^ eMax) = 2 ^ (e + 17) := by
  unfold ncE4m3ExactSpan at hHi
  unfold ncMxfp4ExpToE4m3Byte
  simp only [hLo, ↓reduceIte]
  by_cases h14 : eMax - e ≤ 14
  · simp only [h14, ↓reduceIte]
    rw [ue4m3ScaledNum_normal_pow2_1270 (15 - (eMax - e)) (by omega)]
    rw [← Nat.pow_add]
    congr 1
    omega
  · simp only [h14, ↓reduceIte]
    by_cases h15 : eMax - e = 15
    · simp only [h15, ↓reduceIte]
      have hv : ue4m3ScaledNum 4 = 2 ^ 2 := by decide
      rw [hv, ← Nat.pow_add]; congr 1; omega
    · simp only [h15, ↓reduceIte]
      by_cases h16 : eMax - e = 16
      · simp only [h16, ↓reduceIte]
        have hv : ue4m3ScaledNum 2 = 2 ^ 1 := by decide
        rw [hv, ← Nat.pow_add]; congr 1; omega
      · have h17 : eMax - e = 17 := by omega
        simp [h17]
        have hv : ue4m3ScaledNum 1 = 1 := by decide
        rw [hv, Nat.one_mul]; congr 1; omega

/-- Dead-block underflow bound (`#1270`):
    Any MXFP4 block with `e + 17 < eMax` has scale `< 2^-18` of the matrix peak and flushes to `0`. -/
theorem nc_mxfp4_to_nvfp4_underflow_bound_1270 (e eMax : Nat)
    (hUnder : e + ncE4m3ExactSpan < eMax) :
    ncMxfp4ExpToE4m3Byte e eMax = 0 ∧ 2 ^ (e + 18) ≤ 2 ^ eMax := by
  unfold ncE4m3ExactSpan at hUnder
  refine ⟨?_, Nat.pow_le_pow_right (by omega) (by omega)⟩
  unfold ncMxfp4ExpToE4m3Byte
  have hLe : e ≤ eMax := by omega
  have h14 : ¬(eMax - e ≤ 14) := by omega
  have h15 : ¬(eMax - e = 15) := by omega
  have h16 : ¬(eMax - e = 16) := by omega
  have h17 : ¬(eMax - e = 17) := by omega
  simp [hLe, h14, h15, h16, h17]

/-- Hybrid 72-sublayer decomposition matches `40` mixer blocks + `32` FFN sublayers (`#1270`). -/
theorem nc_hybrid_block_counts_1270 :
    ncGdpLayers + ncDsaLayers = ncNumBlocks ∧
    ncDenseFfnLayers + ncMoeLayers = 32 ∧
    ncNumBlocks + (ncDenseFfnLayers + ncMoeLayers) = ncNumSublayers := by
  unfold ncGdpLayers ncDsaLayers ncNumBlocks ncDenseFfnLayers ncMoeLayers ncNumSublayers
  decide

/-- Exact `24 MiB` FP32 Gated Delta Product recurrent state across all 32 GDP layers (`#1270`). -/
theorem nc_gdp_state_exact_24mib_1270 :
    ncGdpLayers * ncGdpVHeads * ncGdpQkHeadDim * ncGdpVHeadDim * 4 = 24 * 1024 * 1024 := by
  unfold ncGdpLayers ncGdpVHeads ncGdpQkHeadDim ncGdpVHeadDim
  decide

/-- Exact `8 KiB/token` BF16 KV cache across all 8 DSA MQA layers (`1M` ctx = `8 GiB`, `#1270`). -/
theorem nc_kv_8kib_per_tok_1270 :
    ncDsaLayers * ncAttnKvHeads * ncAttnHeadDim * 2 * 2 = 8192 := by
  unfold ncDsaLayers ncAttnKvHeads ncAttnHeadDim
  decide

/-- Latent MoE expert dimensions (`768`, `4096`) are exact multiples of Blackwell `m16n8k64` and `MXFP4` 32-group (`#1270`). -/
theorem nc_mxfp4_expert_dims_aligned_1270 :
    ncExpertLatentDim = 12 * ncMmaKTile ∧
    ncExpertHiddenDim = 64 * ncMmaKTile ∧
    ncExpertLatentDim = 24 * ncMxfp4BlockSize ∧
    ncExpertHiddenDim = 128 * ncMxfp4BlockSize ∧
    ncDim = 48 * ncMmaKTile := by
  unfold ncExpertLatentDim ncExpertHiddenDim ncMmaKTile ncMxfp4BlockSize ncDim
  decide

-- ============================================================================
-- 4. LowRustIR Executable Runtime Primitives (`generated_low_ir.rs`)
-- ============================================================================

/-- Executable `LowRustIR` algebraic `UE8M0 -> UE4M3` converter matching `ncMxfp4ExpToE4m3Byte` (`#1270`). -/
def irNcMxfp4ExpToE4m3_1270Fn : FnDecl :=
  { name := "nc_mxfp4_exp_to_e4m3_1270_ir"
    doc := "SSOT #1270: exact algebraic MXFP4 UE8M0 -> NVFP4 UE4M3 scale converter (`scale2 = 2^(e_max - 135)`)."
    params := [("e", .u64), ("e_max", .u64)]
    body := .retU64
      (.ite (.le (.var "e") (.var "e_max"))
        (.letU64 "delta" (.satSub (.var "e_max") (.var "e"))
          (.ite (.le (.var "delta") (.lit 14))
            (.shl (.satSub (.lit 15) (.var "delta")) 3)
            (.ite (.eq (.var "delta") (.lit 15))
              (.lit 4)
              (.ite (.eq (.var "delta") (.lit 16))
                (.lit 2)
                (.ite (.eq (.var "delta") (.lit 17))
                  (.lit 1)
                  (.lit 0))))))
        (.lit ncE4m3MaxPow2Byte)) }

def nemoChonk1270Fns : List FnDecl :=
  [ irNcMxfp4ExpToE4m3_1270Fn ]

theorem ir_nc_mxfp4_exp_to_e4m3_matches_spec_1270 (env : Env) :
    evalU64 env (match irNcMxfp4ExpToE4m3_1270Fn.body with
      | .retU64 e => e | .retBool _ => .lit 0) =
    ncMxfp4ExpToE4m3Byte (env.u64Val "e") (env.u64Val "e_max") := by
  simp only [irNcMxfp4ExpToE4m3_1270Fn, ncMxfp4ExpToE4m3Byte, ncE4m3MaxPow2Byte,
    evalU64, evalBool, Env.bindU64, u64MaxNat]
  by_cases hle : env.u64Val "e" ≤ env.u64Val "e_max"
  · simp [hle]
    by_cases h14 : env.u64Val "e_max" - env.u64Val "e" ≤ 14
    · have h14' : env.u64Val "e_max" ≤ 14 + env.u64Val "e" := by omega
      simp [h14']
      omega
    · have h14' : ¬(env.u64Val "e_max" ≤ 14 + env.u64Val "e") := by omega
      by_cases h15 : env.u64Val "e_max" - env.u64Val "e" = 15
      · simp [h14', h15]
      · by_cases h16 : env.u64Val "e_max" - env.u64Val "e" = 16
        · simp [h14', h16]
        · by_cases h17 : env.u64Val "e_max" - env.u64Val "e" = 17
          · simp [h14', h17]
          · simp [h14', h15, h16, h17]
  · simp [hle]

end LeanSonic.Proofs.NemoChonk
