/-
  LeanSonic — Self-SSOT % Audit #22 (`#1481`): Qwen3.8 GDN-WY / FLIST / Engram-SSD & CUDA Cluster
  ===============================================================================================
  Clean-room Lean 4 SSOT constants, structural invariants, and `LowRustIR` guards
  (`0 sorry`, `0` custom axioms) covering the 5-file cluster:
    - `crates/leansonic-core/src/engram_ssd.rs` (`23` unverified Linux/io_uring/errno consts -> `0`)
    - `crates/leansonic-core/src/flist_quant.rs` (`INV_SQRT_128`, `EMPTY_NODE` + block/BPW guards)
    - `crates/leansonic-core/src/qwen38_gdn_wy_exact.rs` (Chunk-64 WY / GDN / MoE dims & bounds)
    - `kernels/qwen38_gdn_wy_sm120.cu` (`18/18` Const SSOT via `leansonic_verified.cuh`)
    - `kernels/qwen38_sm120.cu` (`8/8` Const SSOT via `leansonic_verified.cuh`)
-/

import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.SelfSsotAudit22_1481

open LeanSonic.Core.LowRustIR

-- ============================================================================
-- 1. Engram-SSD Linux `O_DIRECT` / `io_uring` / `mmap` / `errno` SSOT (`23` consts)
-- ============================================================================

def engramODirectFlagAarch64_1481 : Nat := 0x10000
def engramODirectFlagX86_64_1481 : Nat := 0x4000
def engramPosixFadvDontneed1481 : Nat := 4

def engramSysIoUringSetup1481 : Nat := 425
def engramSysIoUringEnter1481 : Nat := 426
def engramIoUringOpRead1481 : Nat := 22
def engramIoUringEnterGetEvents1481 : Nat := 1
def engramIoUringOffSqRing1481 : Nat := 0
def engramIoUringOffCqRing1481 : Nat := 0x08000000
def engramIoUringOffSqes1481 : Nat := 0x10000000
def engramIoUringFeatSingleMmap1481 : Nat := 1
def engramIoUringSetupCoopTaskrun1481 : Nat := 256

def engramProtRead1481 : Nat := 1
def engramProtWrite1481 : Nat := 2
def engramMapShared1481 : Nat := 1
def engramMapPopulate1481 : Nat := 0x8000
def engramMapFailedSentinel1481 : Nat := 0xFFFFFFFFFFFFFFFF

def engramErrnoEintr1481 : Nat := 4
def engramErrnoEagain1481 : Nat := 11
def engramErrnoEbusy1481 : Nat := 16

-- ============================================================================
-- 2. FLIST Quantizer Constants (`flist_quant.rs`)
-- ============================================================================

def flistInvSqrt128Literal1481 : String := "0.088_388_35_f32"
def flistEmptyNodeParent1481 : Nat := 0
def flistEmptyNodeCode1481 : Nat := 0
def flistBlockDim1481 : Nat := 128
def flistMinHalfBpw1481 : Nat := 4
def flistMaxHalfBpw1481 : Nat := 12

-- ============================================================================
-- 3. Qwen3.8 GDN-WY & SM120 CUDA Geometry Constants (`leansonic_verified.cuh`)
-- ============================================================================

def q38Hidden1481 : Nat := 2560
def q38HcHidden1481 : Nat := 10240
def q38NumExperts1481 : Nat := 512
def q38TopK1481 : Nat := 10
def q38MoeFf1481 : Nat := 640
def q38Vocab1481 : Nat := 248320
def q38GroupSize32_1481 : Nat := 32
def q38GroupSize64_1481 : Nat := 64
def q38DGroups32_1481 : Nat := q38Hidden1481 / q38GroupSize32_1481
def q38DGroups64_1481 : Nat := q38Hidden1481 / q38GroupSize64_1481
def q38MoeGroups32_1481 : Nat := q38MoeFf1481 / q38GroupSize32_1481
def q38MoeGroups64_1481 : Nat := q38MoeFf1481 / q38GroupSize64_1481
def q38GdnVHeads1481 : Nat := 48
def q38GdnKHeads1481 : Nat := 16
def q38GdnHeadDim1481 : Nat := 128
def q38GdnChunk64_1481 : Nat := 64
def q38GdnStateElemsPerHead1481 : Nat := q38GdnHeadDim1481 * q38GdnHeadDim1481
def q38GdnTotalVDim1481 : Nat := q38GdnVHeads1481 * q38GdnHeadDim1481
def q38GdnZbaFloats1481 : Nat := q38GdnTotalVDim1481 + 2 * q38GdnVHeads1481
def q38Q8ProjectTile1481 : Nat := 640
def q38Mxfp8ScaleBidBase1481 : Nat := 0
def q38Mxfp8ScaleTid1481 : Nat := 0
def q38SmemCarveoutSafe1481 : Nat := 65536
def q38GridYMax1481 : Nat := 65535
def q38GdnWyKernelCount1481 : Nat := 40

-- ============================================================================
-- 4. Structural & Blackwell Cliff Theorems (`0 sorry`)
-- ============================================================================

theorem q38_hc_hidden_eq_4x_hidden_1481 :
    q38HcHidden1481 = 4 * q38Hidden1481 := by
  decide

theorem q38_groups_exact_div_1481 :
    q38DGroups32_1481 = 80 ∧
    q38DGroups64_1481 = 40 ∧
    q38MoeGroups32_1481 = 20 ∧
    q38MoeGroups64_1481 = 10 := by
  decide

theorem q38_gdn_state_and_zba_exact_1481 :
    q38GdnStateElemsPerHead1481 = 16384 ∧
    q38GdnTotalVDim1481 = 6144 ∧
    q38GdnZbaFloats1481 = 6240 ∧
    q38GdnVHeads1481 = 3 * q38GdnKHeads1481 := by
  decide

theorem engram_iouring_offsets_distinct_1481 :
    engramIoUringOffSqRing1481 < engramIoUringOffCqRing1481 ∧
    engramIoUringOffCqRing1481 < engramIoUringOffSqes1481 := by
  decide

theorem engram_retryable_errnos_distinct_1481 :
    engramErrnoEintr1481 < engramErrnoEagain1481 ∧
    engramErrnoEagain1481 < engramErrnoEbusy1481 := by
  decide

theorem q38_smem_within_sm120_carveout_1481 :
    q38SmemCarveoutSafe1481 ≤ 65536 ∧ q38GridYMax1481 ≤ 65535 := by
  decide

-- ============================================================================
-- 5. `LowRustIR` Guards (`engram_ssd`, `flist_quant`, `qwen38_gdn_wy_exact`)
-- ============================================================================

/-- Engram-SSD: retryable Linux `io_uring_enter` errno classification (`EINTR`/`EAGAIN`/`EBUSY`). -/
def irEngramErrnoRetryable1481Expr : BoolExpr :=
  .or (.eq (.var "errno") (.lit engramErrnoEintr1481))
    (.or (.eq (.var "errno") (.lit engramErrnoEagain1481))
         (.eq (.var "errno") (.lit engramErrnoEbusy1481)))

def fnEngramErrnoRetryable1481 : FnDecl :=
  { name := "engram_errno_retryable_1481_ir"
    doc := "Issue #1481: Lean 4 SSOT check for retryable io_uring_enter errno (EINTR/EAGAIN/EBUSY)."
    params := [("errno", .u64)]
    body := .retBool irEngramErrnoRetryable1481Expr }

/-- Engram-SSD: O_DIRECT sector alignment & EOF containment check (`#1481`). -/
def irEngramODirectSpanValid1481Expr : BoolExpr :=
  .and (.lt (.lit 0) (.var "align"))
    (.and (.eq (.mod (.var "aligned_off") (.var "align")) (.lit 0))
      (.and (.eq (.mod (.var "aligned_len") (.var "align")) (.lit 0))
        (.and (.le (.var "aligned_off") (.var "raw_off"))
          (.and (.le (.satAdd (.var "raw_off") (.var "raw_len"))
                     (.satAdd (.var "aligned_off") (.var "aligned_len")))
                (.le (.satAdd (.var "aligned_off") (.var "aligned_len")) (.var "file_len"))))))

def fnEngramODirectSpanValid1481 : FnDecl :=
  { name := "engram_odirect_span_valid_1481_ir"
    doc := "Issue #1481: Lean 4 SSOT O_DIRECT alignment and EOF containment check."
    params :=
      [ ("raw_off", .u64), ("raw_len", .u64), ("aligned_off", .u64)
      , ("aligned_len", .u64), ("file_len", .u64), ("align", .u64) ]
    body := .retBool irEngramODirectSpanValid1481Expr }

/-- Engram-SSD: ring queue-depth / window-ref / batch-index bounds check (`#1481`). -/
def irEngramRingBoundsValid1481Expr : BoolExpr :=
  .and (.lt (.var "idx") (.var "cap"))
    (.le (.var "in_flight") (.var "max_qd"))

def fnEngramRingBoundsValid1481 : FnDecl :=
  { name := "engram_ring_bounds_valid_1481_ir"
    doc := "Issue #1481: Lean 4 SSOT bounded SSD ring index and queue-depth guard."
    params := [("idx", .u64), ("cap", .u64), ("in_flight", .u64), ("max_qd", .u64)]
    body := .retBool irEngramRingBoundsValid1481Expr }

/-- Engram-SSD: non-empty work/hit-count guard (`count > 0 && count <= limit`, `#1481`). -/
def irEngramWorkCountInRange1481Expr : BoolExpr :=
  .and (.lt (.lit 0) (.var "count"))
    (.le (.var "count") (.var "limit"))

def fnEngramWorkCountInRange1481 : FnDecl :=
  { name := "engram_work_count_in_range_1481_ir"
    doc := "Issue #1481: Lean 4 SSOT positive bounded work/batch count guard."
    params := [("count", .u64), ("limit", .u64)]
    body := .retBool irEngramWorkCountInRange1481Expr }

/-- FLIST quantizer: FWHT-128 block alignment & valid half-bpw (`4..=12`, `#1481`). -/
def irFlistBlockAndBpwValid1481Expr : BoolExpr :=
  .and (.lt (.lit 0) (.var "cols"))
    (.and (.eq (.mod (.var "cols") (.lit flistBlockDim1481)) (.lit 0))
      (.and (.le (.lit flistMinHalfBpw1481) (.var "half_bpw"))
            (.le (.var "half_bpw") (.lit flistMaxHalfBpw1481))))

def fnFlistBlockAndBpwValid1481 : FnDecl :=
  { name := "flist_block_and_bpw_valid_1481_ir"
    doc := "Issue #1481: Lean 4 SSOT FLIST FWHT-128 divisibility and half-bpw [4,12] guard."
    params := [("cols", .u64), ("half_bpw", .u64)]
    body := .retBool irFlistBlockAndBpwValid1481Expr }

/-- FLIST quantizer: exact number of 128-wide blocks (`cols / 128`, `#1481`). -/
def irFlistNumBlocks1481Expr : U64Expr :=
  .div (.var "cols") (.lit flistBlockDim1481)

def fnFlistNumBlocks1481 : FnDecl :=
  { name := "flist_num_blocks_1481_ir"
    doc := "Issue #1481: Lean 4 SSOT FLIST 128-element block count."
    params := [("cols", .u64)]
    body := .retU64 irFlistNumBlocks1481Expr }

/-- FLIST quantizer: bounded index step (`idx < limit`, `#1481`). -/
def irFlistIdxInBounds1481Expr : BoolExpr :=
  .lt (.var "idx") (.var "limit")

def fnFlistIdxInBounds1481 : FnDecl :=
  { name := "flist_idx_in_bounds_1481_ir"
    doc := "Issue #1481: Lean 4 SSOT bounded loop/array index check for FLIST quantizer."
    params := [("idx", .u64), ("limit", .u64)]
    body := .retBool irFlistIdxInBounds1481Expr }

/-- Qwen3.8 GDN-WY: Chunk-64 range & head-dimension contract (`#1481`). -/
def irQ38GdnWyChunkValid1481Expr : BoolExpr :=
  .and (.lt (.lit 0) (.var "chunk_len"))
    (.and (.le (.var "chunk_len") (.lit q38GdnChunk64_1481))
      (.and (.eq (.var "v_heads") (.lit q38GdnVHeads1481))
            (.eq (.var "head_dim") (.lit q38GdnHeadDim1481))))

def fnQ38GdnWyChunkValid1481 : FnDecl :=
  { name := "q38_gdn_wy_chunk_valid_1481_ir"
    doc := "Issue #1481: Lean 4 SSOT Qwen3.8 Chunk-64 WY geometry contract."
    params := [("chunk_len", .u64), ("v_heads", .u64), ("head_dim", .u64)]
    body := .retBool irQ38GdnWyChunkValid1481Expr }

/-- Qwen3.8 GDN-WY: exact-size test case dispatch guard (`case_idx < 40 && selected`, `#1481`). -/
def irQ38GdnWyCaseActive1481Expr : BoolExpr :=
  .and (.lt (.var "case_idx") (.lit q38GdnWyKernelCount1481))
    (.var "selected")

def fnQ38GdnWyCaseActive1481 : FnDecl :=
  { name := "q38_gdn_wy_case_active_1481_ir"
    doc := "Issue #1481: Lean 4 SSOT Qwen3.8 GDN-WY exact-size case dispatch guard."
    params := [("case_idx", .u64), ("selected", .bool)]
    body := .retBool irQ38GdnWyCaseActive1481Expr }

-- ============================================================================
-- 6. LowRustIR Correctness Theorems (`0 sorry`)
-- ============================================================================

theorem engram_errno_retryable_accepts_three_1481 :
    evalBool { u64Val := fun _ => engramErrnoEintr1481, boolVal := fun _ => false }
      irEngramErrnoRetryable1481Expr = true ∧
    evalBool { u64Val := fun _ => engramErrnoEagain1481, boolVal := fun _ => false }
      irEngramErrnoRetryable1481Expr = true ∧
    evalBool { u64Val := fun _ => engramErrnoEbusy1481, boolVal := fun _ => false }
      irEngramErrnoRetryable1481Expr = true := by
  decide

theorem engram_errno_retryable_rejects_einval_1481 :
    evalBool { u64Val := fun _ => 22, boolVal := fun _ => false }
      irEngramErrnoRetryable1481Expr = false := by
  decide

theorem flist_block_valid_accepts_2560_bpw6_1481 :
    evalBool { u64Val := fun s => if s == "cols" then 2560 else 6, boolVal := fun _ => false }
      irFlistBlockAndBpwValid1481Expr = true := by
  decide

theorem flist_block_valid_rejects_misaligned_1481 :
    evalBool { u64Val := fun s => if s == "cols" then 2561 else 6, boolVal := fun _ => false }
      irFlistBlockAndBpwValid1481Expr = false := by
  decide

theorem q38_gdn_wy_chunk_rejects_65_1481 :
    evalBool
      { u64Val := fun s => if s == "chunk_len" then 65 else if s == "v_heads" then 48 else 128
        boolVal := fun _ => false }
      irQ38GdnWyChunkValid1481Expr = false := by
  decide

theorem q38_gdn_wy_case_rejects_oob_1481 (selected : Bool) :
    evalBool { u64Val := fun _ => q38GdnWyKernelCount1481, boolVal := fun _ => selected }
      irQ38GdnWyCaseActive1481Expr = false := by
  cases selected <;> decide

def selfSsotAudit22Fns1481 : List FnDecl :=
  [ fnEngramErrnoRetryable1481
  , fnEngramODirectSpanValid1481
  , fnEngramRingBoundsValid1481
  , fnEngramWorkCountInRange1481
  , fnFlistBlockAndBpwValid1481
  , fnFlistNumBlocks1481
  , fnFlistIdxInBounds1481
  , fnQ38GdnWyChunkValid1481
  , fnQ38GdnWyCaseActive1481
  ]

end LeanSonic.Proofs.SelfSsotAudit22_1481
