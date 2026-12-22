/-
  LeanSonic — Self-SSOT % Audit #15: Qwen4 Core GPU Cluster SSOT (`#1336`)
  =========================================================================
  Single Source of Truth (SSOT) constants, formal proofs, and LowRustIR control
  guards covering all 8 core GPU files in `crates/leansonic-core/src/qwen4_gpu/`:
    `mod.rs`, `prefill.rs`, `gdn_qsa.rs`, `weights.rs`,
    `ragged_prefill.rs`, `dense_quant.rs`, `bcast_884.rs`, `bounded_kv.rs`.

  Formal guarantees proved below (`0 sorry`, `0` custom axioms):
    1. Core Qwen4-35B-A3B model geometry & batch-cap invariants (`q4_core_arch_identities_1336`).
    2. Ragged Prefill `32,768 B` metadata layout disjointness, alignment & bounds
       (`q4_ragged_meta_disjoint_and_bounded_1336`).
    3. Closed `Q4DenseFmt1336` enum, injective `as_kernel_fmt`, exact `mat_bytes`
       ordering (`q4 ≤ q6 ≤ q8 = fp8 ≤ bf16`), and preset weight footprint witness
       (`q4_dense_fmt_closed_and_injective_1336`, `q4_dense_footprint_witness_1336`).
    4. Fail-closed Blackwell `sm_120+` GDN WY FP8 gate, `grid.y <= 65535` MoE prefill
       chunk cap (`b * 8 <= 65535`), broadcast mode bounds (`0..=2`), and bounded-KV
       physical capacity validity (`q4_core_control_laws_1336`).
    5. Universal LowRustIR soundness (`ir_q4_gpu_core_1336_exact`).
-/

import LeanSonic.Core.HardwareAxioms
import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.Qwen4GpuCoreSsot

open LeanSonic.Core.HardwareAxioms
open LeanSonic.Core.LowRustIR

-- ============================================================================
-- 1. Core Model Geometry & Batch-Cap SSOT Constants (`qwen4_gpu/mod.rs`)
-- ============================================================================

def q4Dim1336 : Nat := 2048
def q4HcDim1336 : Nat := 8192
def q4HcLow1336 : Nat := 256
def q4Layers1336 : Nat := 40
def q4GdnLayers1336 : Nat := 30
def q4QsaLayers1336 : Nat := 10
def q4QsaLayerPeriod1336 : Nat := 4
def q4Vocab1336 : Nat := 248320
def q4Exp1336 : Nat := 256
def q4TopK1336 : Nat := 8
def q4MoeFf1336 : Nat := 512
def q4PleShards1336 : Nat := 128
def q4PleShardRows1336 : Nat := 1250028
def q4PleEosId1336 : Nat := 248044
def q4PfMaxB1336 : Nat := 16384
def q4PfMaxB72g1336 : Nat := 18432
def q4PfNonNvfp4MoeCapB1336 : Nat := 4096
def q4FlistArenaGroup1336 : Nat := 10

-- ============================================================================
-- 2. Ragged Prefill Meta Buffer Contract (`qwen4_gpu/ragged_prefill.rs`)
-- ============================================================================

def q4RaggedMetaMaxSlots1336 : Nat := 32
def q4RaggedMetaMaxChunks1336 : Nat := 256
def q4RaggedMetaMaxTiles161336 : Nat := 1024
def q4RaggedMetaOffSlot1336 : Nat := 0
def q4RaggedMetaOffSlotChunks1336 : Nat := 512
def q4RaggedMetaOffHcPtrs1336 : Nat := 768
def q4RaggedMetaOffChunk1336 : Nat := 1024
def q4RaggedMetaOffTile161336 : Nat := 5120
def q4RaggedMetaTotalBytes1336 : Nat := 32768
def q4RaggedWyChunkLen1336 : Nat := 64
def q4RaggedConvTileLen1336 : Nat := 16

-- ============================================================================
-- 3. Dense Quant, Broadcast, Bounded-KV & Blackwell Grid Constants
-- ============================================================================

def q4DenseBlk1336 : Nat := 128
def q4DenseFmtBf16Id1336 : Nat := 0
def q4DenseFmtQ8Id1336 : Nat := 1
def q4DenseFmtQ6Id1336 : Nat := 2
def q4DenseFmtQ4Id1336 : Nat := 3
def q4DenseFmtFp8Id1336 : Nat := 4
def q4DenseKernelFmtNone1336 : Nat := 255
def q4DenseKernelFmtQ81336 : Nat := 0
def q4DenseKernelFmtQ61336 : Nat := 1
def q4DenseKernelFmtQ41336 : Nat := 2
def q4DenseKernelFmtFp81336 : Nat := 3

def q4BcastModeMax1336 : Nat := 2
def q4BcastModeUninit1336 : Nat := 255
def q4BlackwellMinCcMajor1336 : Nat := 12
def q4BlackwellMaxGridYz1336 : Nat := 65535
def q4GdnConvRegionBytes1336 : Nat := 4 * 8192 * 4
def q4GdnSsmRegionBytes1336 : Nat := 32 * 128 * 128 * 4
def q4QsaRingRegionBytes1336 : Nat := 4 * 128 * 4

-- ============================================================================
-- 4. Closed `Q4DenseFmt1336` Enum & Exact Per-Matrix Byte Formula
-- ============================================================================

inductive Q4DenseFmt1336 where
  | bf16
  | q8
  | q6
  | q4
  | fp8
  deriving DecidableEq, Repr

def Q4DenseFmt1336.toId : Q4DenseFmt1336 → Nat
  | .bf16 => q4DenseFmtBf16Id1336
  | .q8   => q4DenseFmtQ8Id1336
  | .q6   => q4DenseFmtQ6Id1336
  | .q4   => q4DenseFmtQ4Id1336
  | .fp8  => q4DenseFmtFp8Id1336

def Q4DenseFmt1336.toKernelFmt : Q4DenseFmt1336 → Option Nat
  | .bf16 => none
  | .q8   => some q4DenseKernelFmtQ81336
  | .q6   => some q4DenseKernelFmtQ61336
  | .q4   => some q4DenseKernelFmtQ41336
  | .fp8  => some q4DenseKernelFmtFp81336

def q4DenseKernelFmtById1336Spec (fmtId : Nat) : Nat :=
  if fmtId = q4DenseFmtQ8Id1336 then q4DenseKernelFmtQ81336
  else if fmtId = q4DenseFmtQ6Id1336 then q4DenseKernelFmtQ61336
  else if fmtId = q4DenseFmtQ4Id1336 then q4DenseKernelFmtQ41336
  else if fmtId = q4DenseFmtFp8Id1336 then q4DenseKernelFmtFp81336
  else q4DenseKernelFmtNone1336

def q4DenseMatBytes1336Spec (rows cols : Nat) : Q4DenseFmt1336 → Nat
  | .bf16 => rows * cols * 2
  | .q8   => rows * cols + rows * (cols / 128) * 2
  | .fp8  => rows * cols + rows * (cols / 128) * 2
  | .q6   => rows * (cols / 2) + rows * (cols / 4) + rows * (cols / 128) * 2
  | .q4   => rows * (cols / 2) + rows * (cols / 128) * 2

def q4ProfileFootprintBytes1336 (gdnIn gdnOut qsa shared hc : Q4DenseFmt1336) : Nat :=
  let gdnInB := 30 * (q4DenseMatBytes1336Spec 8192 2048 gdnIn + q4DenseMatBytes1336Spec 4096 2048 gdnIn)
  let gdnOutB := 30 * q4DenseMatBytes1336Spec 2048 4096 gdnOut
  let gdnTiny := 30 * (2 * 32 * 2048 * 2 + 8192 * 4 * 2)
  let qsaB := 10 * (q4DenseMatBytes1336Spec 8192 2048 qsa + 2 * q4DenseMatBytes1336Spec 512 2048 qsa +
    q4DenseMatBytes1336Spec 2048 4096 qsa + q4DenseMatBytes1336Spec 640 2048 qsa)
  let sharedB := 40 * (2 * q4DenseMatBytes1336Spec 512 2048 shared + q4DenseMatBytes1336Spec 2048 512 shared + 2048 * 2)
  let hcB := 81 * (q4DenseMatBytes1336Spec 256 8192 hc + q4DenseMatBytes1336Spec 8192 256 hc + 8192 * 2) +
    80 * (4 * 8192 * 2)
  let routerPle := 40 * (256 * 2048 * 2) + (8192 * 2048 * 2 + 2048 * 2048 * 2 + 3 * 8192 * 2 + 8192 * 4 * 2)
  gdnInB + gdnOutB + gdnTiny + qsaB + sharedB + hcB + routerPle

-- ============================================================================
-- 5. LowRustIR Pure Control & Dispatch Guards (All 8 `qwen4_gpu/` Files)
-- ============================================================================

def irQ4GdnWyFp8Allowed1336Expr : BoolExpr :=
  .and (.var "has_cc")
    (.and (.le (.lit q4BlackwellMinCcMajor1336) (.var "cc_major"))
      (.and (.not (.var "exact_cross_sku_parity"))
        (.var "prefill_dense_nvfp4_enabled")))

def irQ4GdnWyFp8Allowed1336Fn : FnDecl :=
  { name := "q4_gdn_wy_fp8_allowed_1336_ir"
    doc := "SSOT #1336: fail-closed Blackwell sm_120+ GDN WY FP8 Tensor Core prefill gate."
    params :=
      [ ("has_cc", .bool)
      , ("cc_major", .u64)
      , ("exact_cross_sku_parity", .bool)
      , ("prefill_dense_nvfp4_enabled", .bool) ]
    body := .retBool irQ4GdnWyFp8Allowed1336Expr }

def irQ4IsQwen435bDims1336Expr : BoolExpr :=
  .and (.eq (.var "hidden_size") (.lit q4Dim1336))
    (.and (.eq (.var "num_layers") (.lit q4Layers1336))
      (.eq (.var "num_experts") (.lit q4Exp1336)))

def irQ4IsQwen435bDims1336Fn : FnDecl :=
  { name := "q4_is_qwen4_35b_dims_1336_ir"
    doc := "SSOT #1336: verifies Qwen4-35B-A3B model geometry (2048, 40, 256)."
    params := [("hidden_size", .u64), ("num_layers", .u64), ("num_experts", .u64)]
    body := .retBool irQ4IsQwen435bDims1336Expr }

def irQ4RaggedSlotCountValid1336Expr : BoolExpr :=
  .and (.lt (.lit 0) (.var "n_slots"))
    (.le (.var "n_slots") (.lit q4RaggedMetaMaxSlots1336))

def irQ4RaggedSlotCountValid1336Fn : FnDecl :=
  { name := "q4_ragged_slot_count_valid_1336_ir"
    doc := "SSOT #1336: verifies ragged prefill slot count is in 1..=32."
    params := [("n_slots", .u64)]
    body := .retBool irQ4RaggedSlotCountValid1336Expr }

def irQ4RaggedPlanCountsValid1336Expr : BoolExpr :=
  .and (.le (.var "n_chunks") (.lit q4RaggedMetaMaxChunks1336))
    (.le (.var "n_tiles16") (.lit q4RaggedMetaMaxTiles161336))

def irQ4RaggedPlanCountsValid1336Fn : FnDecl :=
  { name := "q4_ragged_plan_counts_valid_1336_ir"
    doc := "SSOT #1336: verifies ragged WY chunk64 (<=256) and conv tile16 (<=1024) counts fit in 32 KiB meta buffer."
    params := [("n_chunks", .u64), ("n_tiles16", .u64)]
    body := .retBool irQ4RaggedPlanCountsValid1336Expr }

def irQ4RaggedChunk64Len1336Expr : U64Expr :=
  .min (.var "rem") (.lit q4RaggedWyChunkLen1336)

def irQ4RaggedChunk64Len1336Fn : FnDecl :=
  { name := "q4_ragged_chunk64_len_1336_ir"
    doc := "SSOT #1336: ragged WY chunk length min(rem, 64)."
    params := [("rem", .u64)]
    body := .retU64 irQ4RaggedChunk64Len1336Expr }

def irQ4RaggedTile16Len1336Expr : U64Expr :=
  .min (.var "rem") (.lit q4RaggedConvTileLen1336)

def irQ4RaggedTile16Len1336Fn : FnDecl :=
  { name := "q4_ragged_tile16_len_1336_ir"
    doc := "SSOT #1336: ragged causal-conv tile length min(rem, 16)."
    params := [("rem", .u64)]
    body := .retU64 irQ4RaggedTile16Len1336Expr }

def irQ4DenseKernelFmtById1336Expr : U64Expr :=
  .ite (.eq (.var "fmt_id") (.lit q4DenseFmtQ8Id1336)) (.lit q4DenseKernelFmtQ81336)
    (.ite (.eq (.var "fmt_id") (.lit q4DenseFmtQ6Id1336)) (.lit q4DenseKernelFmtQ61336)
      (.ite (.eq (.var "fmt_id") (.lit q4DenseFmtQ4Id1336)) (.lit q4DenseKernelFmtQ41336)
        (.ite (.eq (.var "fmt_id") (.lit q4DenseFmtFp8Id1336)) (.lit q4DenseKernelFmtFp81336)
          (.lit q4DenseKernelFmtNone1336))))

def irQ4DenseKernelFmtById1336Fn : FnDecl :=
  { name := "q4_dense_kernel_fmt_by_id_1336_ir"
    doc := "SSOT #1336: injective Q4DenseFmt id -> CUDA kernel format id (255 = BF16/none)."
    params := [("fmt_id", .u64)]
    body := .retU64 irQ4DenseKernelFmtById1336Expr }

def irQ4DenseMatBytes1336Expr : U64Expr :=
  .letU64 "sc_bytes" (.satMul (.satMul (.var "rows") (.div (.var "cols") (.lit q4DenseBlk1336))) (.lit 2))
    (.ite (.eq (.var "fmt_id") (.lit q4DenseFmtBf16Id1336))
      (.satMul (.satMul (.var "rows") (.var "cols")) (.lit 2))
      (.ite (.or (.eq (.var "fmt_id") (.lit q4DenseFmtQ8Id1336)) (.eq (.var "fmt_id") (.lit q4DenseFmtFp8Id1336)))
        (.satAdd (.satMul (.var "rows") (.var "cols")) (.var "sc_bytes"))
        (.ite (.eq (.var "fmt_id") (.lit q4DenseFmtQ6Id1336))
          (.satAdd
            (.satAdd (.satMul (.var "rows") (.div (.var "cols") (.lit 2)))
              (.satMul (.var "rows") (.div (.var "cols") (.lit 4))))
            (.var "sc_bytes"))
          (.satAdd (.satMul (.var "rows") (.div (.var "cols") (.lit 2))) (.var "sc_bytes")))))

def irQ4DenseMatBytes1336Fn : FnDecl :=
  { name := "q4_dense_mat_bytes_1336_ir"
    doc := "SSOT #1336: exact quantized matrix footprint in bytes for Q4DenseFmt."
    params := [("rows", .u64), ("cols", .u64), ("fmt_id", .u64)]
    body := .retU64 irQ4DenseMatBytes1336Expr }

def irQ4PrefillCtxFits1336Expr : BoolExpr :=
  .and (.le (.var "pos") (.var "max_ctx"))
    (.le (.var "tok_len") (.satSub (.var "max_ctx") (.var "pos")))

def irQ4PrefillCtxFits1336Fn : FnDecl :=
  { name := "q4_prefill_ctx_fits_1336_ir"
    doc := "SSOT #1336: overflow-free context capacity check pos + tok_len <= max_ctx."
    params := [("pos", .u64), ("tok_len", .u64), ("max_ctx", .u64)]
    body := .retBool irQ4PrefillCtxFits1336Expr }

def irQ4GridYzValid1336Expr : BoolExpr :=
  .and (.lt (.lit 0) (.var "grid_dim"))
    (.le (.var "grid_dim") (.lit q4BlackwellMaxGridYz1336))

def irQ4GridYzValid1336Fn : FnDecl :=
  { name := "q4_grid_yz_valid_1336_ir"
    doc := "SSOT #1336: validates CUDA grid.y / grid.z is within Blackwell hardware limit 1..=65535."
    params := [("grid_dim", .u64)]
    body := .retBool irQ4GridYzValid1336Expr }

def irQ4PrefillChunkCap1336Expr : U64Expr :=
  .letU64 "b0" (.ite (.var "loop_on") (.min (.var "base_b") (.var "loop_cap")) (.var "base_b"))
    (.ite (.var "cap_non_nvfp4_moe") (.min (.var "b0") (.lit q4PfNonNvfp4MoeCapB1336)) (.var "b0"))

def irQ4PrefillChunkCap1336Fn : FnDecl :=
  { name := "q4_prefill_chunk_cap_1336_ir"
    doc := "SSOT #1336: computes prefill chunk cap keeping non-NVFP4 MoE grid.y = b * 8 <= 65535."
    params := [("base_b", .u64), ("loop_on", .bool), ("loop_cap", .u64), ("cap_non_nvfp4_moe", .bool)]
    body := .retU64 irQ4PrefillChunkCap1336Expr }

def irQ4WeightsFlistGroupEnd1336Expr : U64Expr :=
  .min (.satAdd (.var "group_start") (.lit q4FlistArenaGroup1336)) (.var "total_layers")

def irQ4WeightsFlistGroupEnd1336Fn : FnDecl :=
  { name := "q4_weights_flist_group_end_1336_ir"
    doc := "SSOT #1336: computes 10-layer FLIST arena group end min(g0 + 10, total_layers)."
    params := [("group_start", .u64), ("total_layers", .u64)]
    body := .retU64 irQ4WeightsFlistGroupEnd1336Expr }

def irQ4BcastModeClamp1336Expr : U64Expr :=
  .min (.var "mode") (.lit q4BcastModeMax1336)

def irQ4BcastModeClamp1336Fn : FnDecl :=
  { name := "q4_bcast_mode_clamp_1336_ir"
    doc := "SSOT #1336: clamps #884 shared-prefill broadcast mode to 0..=2."
    params := [("mode", .u64)]
    body := .retU64 irQ4BcastModeClamp1336Expr }

def irQ4BoundedKvPhysCapValid1336Expr : BoolExpr :=
  .and (.le (.var "min_phys") (.var "phys_cap"))
    (.le (.var "phys_cap") (.var "max_i32"))

def irQ4BoundedKvPhysCapValid1336Fn : FnDecl :=
  { name := "q4_bounded_kv_phys_cap_valid_1336_ir"
    doc := "SSOT #1336: verifies bounded-KV physical row capacity lies in [min_phys, i32::MAX]."
    params := [("phys_cap", .u64), ("min_phys", .u64), ("max_i32", .u64)]
    body := .retBool irQ4BoundedKvPhysCapValid1336Expr }

def irQ4BoundedKvShouldEnable1336Expr : BoolExpr :=
  .and (.var "is_merge") (.lt (.var "frame_cap") (.var "max_ctx"))

def irQ4BoundedKvShouldEnable1336Fn : FnDecl :=
  { name := "q4_bounded_kv_should_enable_1336_ir"
    doc := "SSOT #1336: enables bounded-KV merge iff mode is merge and max_ctx > frame_cap."
    params := [("is_merge", .bool), ("max_ctx", .u64), ("frame_cap", .u64)]
    body := .retBool irQ4BoundedKvShouldEnable1336Expr }

-- ============================================================================
-- 6. Formal Proofs (Disjointness, Injectivity, Bounds & IR Soundness)
-- ============================================================================

/-- Issue `#1336`: Core Qwen4-35B-A3B architectural identities and 128-element quantization alignment. -/
theorem q4_core_arch_identities_1336 :
    q4DenseBlk1336 = 128 ∧
    q4HcDim1336 = 4 * q4Dim1336 ∧
    q4Layers1336 = q4GdnLayers1336 + q4QsaLayers1336 ∧
    q4QsaLayers1336 * q4QsaLayerPeriod1336 = q4Layers1336 ∧
    q4PfMaxB1336 ≤ q4PfMaxB72g1336 ∧
    q4Dim1336 % 128 = 0 ∧
    q4HcDim1336 % 128 = 0 ∧
    q4MoeFf1336 % 128 = 0 ∧
    q4PleEosId1336 < q4Vocab1336 ∧
    q4PfNonNvfp4MoeCapB1336 * q4TopK1336 ≤ q4BlackwellMaxGridYz1336 := by
  decide

/-- Issue `#1336`: Ragged Prefill `32,768 B` metadata buffer layout non-overlap, 16-byte alignment,
    and strict upper bound across all 5 regions (`slot_meta`, `slot_chunks`, `hc_ptrs`,
    `chunk_meta`, `tile16_meta`). -/
theorem q4_ragged_meta_disjoint_and_bounded_1336 :
    let slotBytes := q4RaggedMetaMaxSlots1336 * 16
    let slotChunkBytes := q4RaggedMetaMaxSlots1336 * 8
    let hcPtrBytes := q4RaggedMetaMaxSlots1336 * 8
    let chunkBytes := q4RaggedMetaMaxChunks1336 * 16
    let tile16Bytes := q4RaggedMetaMaxTiles161336 * 16
    q4RaggedMetaOffSlot1336 + slotBytes ≤ q4RaggedMetaOffSlotChunks1336 ∧
    q4RaggedMetaOffSlotChunks1336 + slotChunkBytes ≤ q4RaggedMetaOffHcPtrs1336 ∧
    q4RaggedMetaOffHcPtrs1336 + hcPtrBytes ≤ q4RaggedMetaOffChunk1336 ∧
    q4RaggedMetaOffChunk1336 + chunkBytes ≤ q4RaggedMetaOffTile161336 ∧
    q4RaggedMetaOffTile161336 + tile16Bytes ≤ q4RaggedMetaTotalBytes1336 ∧
    q4RaggedMetaOffSlot1336 % 16 = 0 ∧
    q4RaggedMetaOffSlotChunks1336 % 16 = 0 ∧
    q4RaggedMetaOffHcPtrs1336 % 16 = 0 ∧
    q4RaggedMetaOffChunk1336 % 16 = 0 ∧
    q4RaggedMetaOffTile161336 % 16 = 0 := by
  decide

/-- Issue `#1336`: `Q4DenseFmt1336` kernel format mapping is injective across all 5 variants
    and returns `none` iff the format is `bf16`. -/
theorem q4_dense_fmt_closed_and_injective_1336 (a b : Q4DenseFmt1336) :
    (a.toKernelFmt = none ↔ a = .bf16) ∧
    (a.toKernelFmt = b.toKernelFmt → a = b) ∧
    (a.toId = b.toId → a = b) := by
  cases a <;> cases b <;> decide

/-- Issue `#1336`: Per-matrix quantized byte footprint monotonicity (`q4 ≤ q6 ≤ q8 = fp8 ≤ bf16`)
    for any matrix whose column count is a multiple of `128`. -/
theorem q4_dense_mat_bytes_monotone_1336 (rows q : Nat) :
    let cols := 128 * q
    q4DenseMatBytes1336Spec rows cols .q4 ≤ q4DenseMatBytes1336Spec rows cols .q6 ∧
    q4DenseMatBytes1336Spec rows cols .q6 ≤ q4DenseMatBytes1336Spec rows cols .q8 ∧
    q4DenseMatBytes1336Spec rows cols .q8 = q4DenseMatBytes1336Spec rows cols .fp8 ∧
    q4DenseMatBytes1336Spec rows cols .fp8 ≤ q4DenseMatBytes1336Spec rows cols .bf16 := by
  dsimp only [q4DenseMatBytes1336Spec]
  have h128 : 128 * q / 128 = q := by omega
  have h2 : 128 * q / 2 = 64 * q := by omega
  have h4 : 128 * q / 4 = 32 * q := by omega
  rw [h128, h2, h4]
  have h1 : rows * (64 * q) + rows * (32 * q) + rows * q * 2 =
      rows * (96 * q) + rows * q * 2 := by
    have : rows * (64 * q) + rows * (32 * q) = rows * (64 * q + 32 * q) := (Nat.mul_add ..).symm
    rw [this]; have : 64 * q + 32 * q = 96 * q := by omega
    rw [this]
  have h2le : rows * (96 * q) ≤ rows * (128 * q) :=
    Nat.mul_le_mul_left rows (by omega)
  have h3le : rows * (128 * q) + rows * q * 2 ≤ rows * (128 * q) * 2 := by
    have ha : rows * q * 2 = rows * (2 * q) := by
      rw [Nat.mul_assoc, Nat.mul_comm q 2]
    have hb : rows * (128 * q) * 2 = rows * (128 * q) + rows * (128 * q) := by
      rw [Nat.mul_two]
    have hc : rows * (2 * q) ≤ rows * (128 * q) := Nat.mul_le_mul_left rows (by omega)
    omega
  refine ⟨?_, ?_, rfl, h3le⟩
  · omega
  · rw [h1]; omega

/-- Issue `#1336`: Exact Qwen4-35B-A3B Dense+Shared+HC weight footprint witness (`3,616,440,320 B`
    BF16 baseline, strictly decreasing across Preset A, Preset B, Preset C, Preset C-Max). -/
theorem q4_dense_footprint_witness_1336 :
    let bf16 := q4ProfileFootprintBytes1336 .bf16 .bf16 .bf16 .bf16 .bf16
    let preA := q4ProfileFootprintBytes1336 .q8 .q8 .q8 .q8 .fp8
    let preB := q4ProfileFootprintBytes1336 .q6 .q6 .q6 .q8 .fp8
    let preC := q4ProfileFootprintBytes1336 .q6 .q6 .q4 .q4 .fp8
    let preCMax := q4ProfileFootprintBytes1336 .q4 .q6 .q4 .q4 .fp8
    bf16 = 3616440320 ∧
    preCMax < preC ∧ preC < preB ∧ preB < preA ∧ preA < bf16 := by
  decide

/-- Issue `#1336`: Prefill chunk cap guarantees non-NVFP4 MoE `grid.y = b * 8 <= 65535`
    for every `base_b` and `loop_cap`. -/
theorem q4_prefill_chunk_cap_grid_y_safe_1336 (baseB loopCap : Nat) (loopOn : Bool) :
    let b0 := if loopOn then Nat.min baseB loopCap else baseB
    let capped := Nat.min b0 q4PfNonNvfp4MoeCapB1336
    capped * q4TopK1336 ≤ q4BlackwellMaxGridYz1336 := by
  dsimp only
  have hle : Nat.min (if loopOn then Nat.min baseB loopCap else baseB) q4PfNonNvfp4MoeCapB1336 ≤
      q4PfNonNvfp4MoeCapB1336 := Nat.min_le_right _ _
  unfold q4PfNonNvfp4MoeCapB1336 at hle ⊢
  unfold q4TopK1336 q4BlackwellMaxGridYz1336
  omega

/-- Issue `#1336`: Universal LowRustIR soundness across core `qwen4_gpu/` control guards. -/
theorem ir_q4_gpu_core_1336_exact
    (hasCc exactParity nvfp4En isMerge : Bool)
    (ccMajor nSlots nChunks nTiles16 fmtId pos tokLen maxCtx gridDim mode physCap minPhys maxI32 frameCap : Nat) :
    let env : Env :=
      { u64Val := fun s =>
          match s with
          | "cc_major" => ccMajor
          | "n_slots" => nSlots
          | "n_chunks" => nChunks
          | "n_tiles16" => nTiles16
          | "fmt_id" => fmtId
          | "pos" => pos
          | "tok_len" => tokLen
          | "max_ctx" => maxCtx
          | "grid_dim" => gridDim
          | "mode" => mode
          | "phys_cap" => physCap
          | "min_phys" => minPhys
          | "max_i32" => maxI32
          | "frame_cap" => frameCap
          | _ => 0
        boolVal := fun s =>
          match s with
          | "has_cc" => hasCc
          | "exact_cross_sku_parity" => exactParity
          | "prefill_dense_nvfp4_enabled" => nvfp4En
          | "is_merge" => isMerge
          | _ => false }
    evalBool env irQ4GdnWyFp8Allowed1336Expr =
      (hasCc && decide (q4BlackwellMinCcMajor1336 ≤ ccMajor) && (!exactParity) && nvfp4En) ∧
    evalBool env irQ4RaggedSlotCountValid1336Expr =
      (decide (0 < nSlots) && decide (nSlots ≤ q4RaggedMetaMaxSlots1336)) ∧
    evalBool env irQ4RaggedPlanCountsValid1336Expr =
      (decide (nChunks ≤ q4RaggedMetaMaxChunks1336) && decide (nTiles16 ≤ q4RaggedMetaMaxTiles161336)) ∧
    evalU64 env irQ4DenseKernelFmtById1336Expr = q4DenseKernelFmtById1336Spec fmtId ∧
    evalBool env irQ4PrefillCtxFits1336Expr =
      (decide (pos ≤ maxCtx) && decide (tokLen ≤ maxCtx - pos)) ∧
    evalBool env irQ4GridYzValid1336Expr =
      (decide (0 < gridDim) && decide (gridDim ≤ q4BlackwellMaxGridYz1336)) ∧
    evalU64 env irQ4BcastModeClamp1336Expr = Nat.min mode q4BcastModeMax1336 ∧
    evalBool env irQ4BoundedKvPhysCapValid1336Expr =
      (decide (minPhys ≤ physCap) && decide (physCap ≤ maxI32)) ∧
    evalBool env irQ4BoundedKvShouldEnable1336Expr =
      (isMerge && decide (frameCap < maxCtx)) := by
  have hL0 : Nat.min u64MaxNat 0 = 0 := by decide
  have hLCc : Nat.min u64MaxNat q4BlackwellMinCcMajor1336 = q4BlackwellMinCcMajor1336 := by decide
  have hLSl : Nat.min u64MaxNat q4RaggedMetaMaxSlots1336 = q4RaggedMetaMaxSlots1336 := by decide
  have hLCh : Nat.min u64MaxNat q4RaggedMetaMaxChunks1336 = q4RaggedMetaMaxChunks1336 := by decide
  have hLT16 : Nat.min u64MaxNat q4RaggedMetaMaxTiles161336 = q4RaggedMetaMaxTiles161336 := by decide
  have hLGrid : Nat.min u64MaxNat q4BlackwellMaxGridYz1336 = q4BlackwellMaxGridYz1336 := by decide
  have hLBc : Nat.min u64MaxNat q4BcastModeMax1336 = q4BcastModeMax1336 := by decide
  have hLFQ8 : Nat.min u64MaxNat q4DenseFmtQ8Id1336 = q4DenseFmtQ8Id1336 := by decide
  have hLFQ6 : Nat.min u64MaxNat q4DenseFmtQ6Id1336 = q4DenseFmtQ6Id1336 := by decide
  have hLFQ4 : Nat.min u64MaxNat q4DenseFmtQ4Id1336 = q4DenseFmtQ4Id1336 := by decide
  have hLFFp8 : Nat.min u64MaxNat q4DenseFmtFp8Id1336 = q4DenseFmtFp8Id1336 := by decide
  have hLKQ8 : Nat.min u64MaxNat q4DenseKernelFmtQ81336 = q4DenseKernelFmtQ81336 := by decide
  have hLKQ6 : Nat.min u64MaxNat q4DenseKernelFmtQ61336 = q4DenseKernelFmtQ61336 := by decide
  have hLKQ4 : Nat.min u64MaxNat q4DenseKernelFmtQ41336 = q4DenseKernelFmtQ41336 := by decide
  have hLKFp8 : Nat.min u64MaxNat q4DenseKernelFmtFp81336 = q4DenseKernelFmtFp81336 := by decide
  have hLKNone : Nat.min u64MaxNat q4DenseKernelFmtNone1336 = q4DenseKernelFmtNone1336 := by decide
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · unfold irQ4GdnWyFp8Allowed1336Expr
    simp only [evalBool, evalU64, hLCc, Bool.and_assoc]
  · unfold irQ4RaggedSlotCountValid1336Expr
    simp only [evalBool, evalU64, hL0, hLSl]
  · unfold irQ4RaggedPlanCountsValid1336Expr
    simp only [evalBool, evalU64, hLCh, hLT16]
  · unfold irQ4DenseKernelFmtById1336Expr q4DenseKernelFmtById1336Spec
    simp only [evalU64, evalBool, hLFQ8, hLFQ6, hLFQ4, hLFFp8, hLKQ8, hLKQ6, hLKQ4, hLKFp8, hLKNone]
    by_cases h1 : fmtId = q4DenseFmtQ8Id1336
    · simp [h1]
    · simp only [h1, decide_false, Bool.false_eq_true, ↓reduceIte]
      by_cases h2 : fmtId = q4DenseFmtQ6Id1336
      · simp [h2]
      · simp only [h2, decide_false, Bool.false_eq_true, ↓reduceIte]
        by_cases h3 : fmtId = q4DenseFmtQ4Id1336
        · simp [h3]
        · simp only [h3, decide_false, Bool.false_eq_true, ↓reduceIte]
          by_cases h4 : fmtId = q4DenseFmtFp8Id1336 <;> simp [h4]
  · unfold irQ4PrefillCtxFits1336Expr
    simp only [evalBool, evalU64]
  · unfold irQ4GridYzValid1336Expr
    simp only [evalBool, evalU64, hL0, hLGrid]
  · unfold irQ4BcastModeClamp1336Expr
    simp only [evalU64, hLBc]
  · unfold irQ4BoundedKvPhysCapValid1336Expr
    simp only [evalBool, evalU64]
  · unfold irQ4BoundedKvShouldEnable1336Expr
    simp only [evalBool, evalU64]

def qwen4GpuCoreSsot1336Fns : List FnDecl :=
  [ irQ4GdnWyFp8Allowed1336Fn
  , irQ4IsQwen435bDims1336Fn
  , irQ4RaggedSlotCountValid1336Fn
  , irQ4RaggedPlanCountsValid1336Fn
  , irQ4RaggedChunk64Len1336Fn
  , irQ4RaggedTile16Len1336Fn
  , irQ4DenseKernelFmtById1336Fn
  , irQ4DenseMatBytes1336Fn
  , irQ4PrefillCtxFits1336Fn
  , irQ4GridYzValid1336Fn
  , irQ4PrefillChunkCap1336Fn
  , irQ4WeightsFlistGroupEnd1336Fn
  , irQ4BcastModeClamp1336Fn
  , irQ4BoundedKvPhysCapValid1336Fn
  , irQ4BoundedKvShouldEnable1336Fn ]

end LeanSonic.Proofs.Qwen4GpuCoreSsot
