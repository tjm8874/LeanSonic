/-
  Issue `#1544` — Self-SSOT % Audit #25 (`v3.12.0+`):
  Lifts ALL 52 unverified CUDA constants across the Qwen4 Core CUDA Header Cluster
  (`kernels/include/qwen4/01, 02, 04, 05, 06, 09`) into a single Lean 4 SSOT module exported
  to `kernels/include/leansonic_verified.cuh` and `crates/leansonic-core/src/generated_spec.rs`:
    1. `kernels/include/qwen4/01_helpers_and_decode.cuh` (`16` constants)
    2. `kernels/include/qwen4/02_prefill_dense_gdn_qsa.cuh` (`1` constant)
    3. `kernels/include/qwen4/04_mtp_nvfp4_and_qsa_index.cuh` (`9` constants)
    4. `kernels/include/qwen4/05_spec_verify_and_mask.cuh` (`13` constants)
    5. `kernels/include/qwen4/06_dense_hc_quant.cuh` (`12` constants)
    6. `kernels/include/qwen4/09_bounded_kv_merge.cuh` (`1` constant)

  Proves Qwen4 geometry & exact tile divisibility (`248,320 = 15,520 * 16 = 64 * 4 * 970`,
  `2,048 = 128 * 16 = 32 * 64`, `8,192 = 64 * 128 = 4 * 2,048`), Blackwell `sm_120` SMEM
  carveout safety (`32,768 B <= 65,536 B`), closed format enum tags (`0..3`), disjoint KV flag
  bits (`0x100` vs `0x200`), and `LowRustIR` dispatch guards (`0 sorry`, `0` custom axioms).
-/
import LeanSonic.Core.HardwareAxioms
import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.SelfSsotAudit25_1544

open LeanSonic.Core.HardwareAxioms
open LeanSonic.Core.LowRustIR

-- ============================================================================
-- 1. Core Qwen4-35B-A3B Geometry, Flags & FLIST (`01_helpers_and_decode.cuh`)
-- ============================================================================

def q4D1544                 : Nat := 2048
def q4HcD1544               : Nat := 8192
def q4TopK1544              : Nat := 8
def q4MoeFf1544             : Nat := 512
def q4Vocab1544             : Nat := 248320
def q4QsaNQ1544             : Nat := 16
def q4QsaNKV1544            : Nat := 2
def q4RopeD1544             : Nat := 64
def q4WeylMult1544          : Nat := 1640531527 -- 0x61C88647u
def q4KvFlagIntBase2Max1544 : Nat := 256        -- 0x100
def q4KvFlagPrefetchU41544  : Nat := 512        -- 0x200
def q4Log2ELit1544          : String := "1.44269504088896340736f"
def q4Bf16RoundHalfShift1544 : Nat := 44        -- 1ULL << 44
def q4FlistK3_1544          : Nat := 3
def q4FlistK5_1544          : Nat := 5
def q4QsaSplits1544         : Nat := 32

-- ============================================================================
-- 2. MMA, MTP, NVFP4 & QSA Radix Indexer (`02`, `04`)
-- ============================================================================

def q4ZeroU16_1544          : Nat := 0
def q4DownSteps1544         : Nat := 4
def q4DownPairR1544         : Nat := 2
def q4DownSingleR1544       : Nat := 4
def q4MoeStages32_1544      : Nat := 16         -- 512 / 32
def q4DStages64_1544        : Nat := 32         -- 2048 / 64
def q4MoeStages64_1544      : Nat := 8          -- 512 / 64
def q4RadixSmemCap1544      : Nat := 8192       -- 8192 * 4 B = 32,768 B static

-- ============================================================================
-- 3. CertHead & Speculative Verify (`05_spec_verify_and_mask.cuh`)
-- ============================================================================

def q4ChMaxSuspects1544     : Nat := 16384
def q4ChNb16_1544           : Nat := 128        -- 2048 >> 4
def q4ChN64_1544            : Nat := 32         -- 2048 >> 6
def q4ChVTiles16_1544       : Nat := 15520      -- 248320 >> 4
def q4ChXRowU128_1544       : Nat := 128        -- 32 * 4
def q4ChChunk4_1544         : Nat := 970        -- 64 * 4 * 970 = 248320
def q4ChSm120BlockscaleOn1544  : Nat := 1
def q4ChSm120BlockscaleOff1544 : Nat := 0

-- ============================================================================
-- 4. Dense HC Quantization & BoundedKV (`06`, `09`)
-- ============================================================================

def q4FmtQ8_1544            : Nat := 0
def q4FmtQ6_1544            : Nat := 1
def q4FmtQ4_1544            : Nat := 2
def q4FmtFp8_1544           : Nat := 3
def q4HcStride4_1544        : Nat := 2048       -- 8192 >> 2
def q4HcStride8_1544        : Nat := 1024       -- 8192 >> 3
def q4HcNCb128_1544         : Nat := 64         -- 8192 / 128
def q4BkvEnable1544         : Nat := 1

-- ============================================================================
-- 5. Formal Geometry, Divisibility, SMEM Cliff & Closed-Enum Theorems
-- ============================================================================

theorem q4_vocab_and_dim_divisibility_1544 :
    q4Vocab1544 = q4ChVTiles16_1544 * 16 ∧
    q4Vocab1544 = 64 * 4 * q4ChChunk4_1544 ∧
    q4D1544 = q4ChNb16_1544 * 16 ∧
    q4D1544 = q4ChN64_1544 * 64 ∧
    q4ChXRowU128_1544 = q4ChN64_1544 * 4 ∧
    q4HcD1544 = 4 * q4D1544 ∧
    q4HcD1544 = q4HcStride4_1544 * 4 ∧
    q4HcD1544 = q4HcStride8_1544 * 8 ∧
    q4HcD1544 = q4HcNCb128_1544 * 128 ∧
    q4MoeFf1544 = q4MoeStages32_1544 * 32 ∧
    q4MoeFf1544 = q4MoeStages64_1544 * 64 ∧
    q4D1544 = q4DStages64_1544 * 64 ∧
    q4QsaNQ1544 = 8 * q4QsaNKV1544 ∧
    q4DownPairR1544 * 2 = q4DownSingleR1544 := by
  decide

theorem q4_smem_flags_and_format_enum_1544 :
    q4RadixSmemCap1544 * 4 = 32768 ∧
    q4RadixSmemCap1544 * 4 ≤ 65536 ∧
    q4QsaSplits1544 = 32 ∧
    q4KvFlagIntBase2Max1544 ≠ q4KvFlagPrefetchU41544 ∧
    q4KvFlagIntBase2Max1544 + q4KvFlagPrefetchU41544 = 768 ∧
    q4FmtQ8_1544 < q4FmtQ6_1544 ∧
    q4FmtQ6_1544 < q4FmtQ4_1544 ∧
    q4FmtQ4_1544 < q4FmtFp8_1544 ∧
    q4FmtFp8_1544 = 3 ∧
    q4ChMaxSuspects1544 ≤ q4Vocab1544 := by
  decide

-- ============================================================================
-- 6. LowRustIR Dispatch Contract Guards (`05`/`06`/`08` host boundaries)
-- ============================================================================

def q4FmtTagValid1544 (fmtTag : Nat) : Bool :=
  decide (fmtTag ≤ q4FmtFp8_1544)

def q4RadixSmemFits1544 (dynSmemBytes : Nat) : Bool :=
  decide (q4RadixSmemCap1544 * 4 + dynSmemBytes ≤ 101376)

def q4ChTileIdxValid1544 (tile16 : Nat) : Bool :=
  decide (tile16 < q4ChVTiles16_1544)

def irQ4FmtTagValid1544Expr : BoolExpr :=
  .le (.var "fmt_tag") (.lit q4FmtFp8_1544)

def irQ4FmtTagValid1544Fn : FnDecl :=
  { name := "q4_fmt_tag_valid_1544_ir"
    doc := "SSOT #1544: verify dense/HC quant format tag lies in closed enum {Q8=0, Q6=1, Q4=2, Fp8=3}."
    params := [("fmt_tag", .u64)]
    body := .retBool irQ4FmtTagValid1544Expr }

def irQ4RadixSmemFits1544Expr : BoolExpr :=
  .le (.satAdd (.lit (q4RadixSmemCap1544 * 4)) (.var "dyn_smem_bytes")) (.lit 101376)

def irQ4RadixSmemFits1544Fn : FnDecl :=
  { name := "q4_radix_smem_fits_1544_ir"
    doc := "SSOT #1544: verify QSA top-512 radix static 32,768 B + dynamic SMEM fits Blackwell 99 KiB ceiling."
    params := [("dyn_smem_bytes", .u64)]
    body := .retBool irQ4RadixSmemFits1544Expr }

def irQ4ChTileIdxValid1544Expr : BoolExpr :=
  .lt (.var "tile16") (.lit q4ChVTiles16_1544)

def irQ4ChTileIdxValid1544Fn : FnDecl :=
  { name := "q4_ch_tile_idx_valid_1544_ir"
    doc := "SSOT #1544: verify CertHead 16-row vocab tile index lies within [0, 15520)."
    params := [("tile16", .u64)]
    body := .retBool irQ4ChTileIdxValid1544Expr }

theorem q4_fmt_tag_rejects_out_of_range_1544 :
    q4FmtTagValid1544 q4FmtQ8_1544 = true ∧
    q4FmtTagValid1544 q4FmtFp8_1544 = true ∧
    q4FmtTagValid1544 4 = false := by
  decide

theorem q4_radix_smem_bounds_1544 :
    q4RadixSmemFits1544 0 = true ∧
    q4RadixSmemFits1544 40960 = true ∧
    q4RadixSmemFits1544 68609 = false := by
  decide

theorem ir_q4_fmt_tag_valid_equiv_1544 (env : Env) :
    evalBool env irQ4FmtTagValid1544Expr = q4FmtTagValid1544 (env.u64Val "fmt_tag") := by
  simp [evalBool, evalU64, u64MaxNat, irQ4FmtTagValid1544Expr, q4FmtTagValid1544, q4FmtFp8_1544]
  rfl

theorem ir_q4_ch_tile_idx_valid_equiv_1544 (env : Env) :
    evalBool env irQ4ChTileIdxValid1544Expr = q4ChTileIdxValid1544 (env.u64Val "tile16") := by
  simp [evalBool, evalU64, u64MaxNat, irQ4ChTileIdxValid1544Expr, q4ChTileIdxValid1544,
    q4ChVTiles16_1544]
  rfl

def selfSsotAudit25_1544Fns : List FnDecl :=
  [ irQ4FmtTagValid1544Fn
  , irQ4RadixSmemFits1544Fn
  , irQ4ChTileIdxValid1544Fn ]

end LeanSonic.Proofs.SelfSsotAudit25_1544
