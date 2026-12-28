import LeanSonic.Core.HardwareAxioms
import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.SelfSsotAudit29_1615

open LeanSonic.Core.HardwareAxioms
open LeanSonic.Core.LowRustIR

/-!
# Issue `#1615`: Self-SSOT % Audit #29 (`v3.13.0+`)

Lifts:
- **Batch A (Numeric / POSIX / NVTX / Sampling / Trellis / Quant-Planes / CUDA `.cuh` Constants)**
  with formal SMEM-cliff (`< 64 KiB` / `< 100 KiB`), flag-disjointness, and bounds theorems.
- **Batch B & C (Shared `blocks/` & Core Pure `LowRustIR` Helpers)**:
  `blocks/mixer/{gdn,qsa}.rs`, `blocks/spec/dflash2.rs`, `cuda_graph_pool.rs`,
  `cascade_spec.rs`, `bitexact.rs`, `cpu_governor.rs`, and `blocks/gdn_qsa_moe/mtp.rs`.
-/

-- ============================================================================
-- Batch A: Formal SSOT Constants & Safety Proofs
-- ============================================================================

-- 1. NVTX v3 Dynamic Injection C ABI (`nvtx.rs`)
def nvtxEtidCallbacks1615 : Nat := 1
def nvtxEtidVersionInfo1615 : Nat := 3
def nvtxCbModuleCore1615 : Nat := 1
def nvtxCbidCoreRangePushA1615 : Nat := 9
def nvtxCbidCoreRangePop1615 : Nat := 11
def nvtxTableSlots1615 : Nat := 20
def nvtxRtldLazyLocal1615 : Nat := 1

theorem nvtx_cbids_in_table_bounds_1615 :
    nvtxCbidCoreRangePushA1615 < nvtxTableSlots1615 ∧
    nvtxCbidCoreRangePop1615 < nvtxTableSlots1615 ∧
    nvtxCbidCoreRangePushA1615 ≠ nvtxCbidCoreRangePop1615 := by
  decide

-- 2. Shared POSIX / CUDA Host-Registration ABI (`qwen38_engram.rs`, `ple_quant.rs`)
def posixProtReadWrite1615 : Nat := 3
def posixMapPrivateAnon1615 : Nat := 34
def posixMadvHugepage1615 : Nat := 14
def cuMemHostRegisterPortable1615 : Nat := 1
def cuMemHostRegisterDeviceMap1615 : Nat := 2

theorem host_register_flags_disjoint_1615 :
    (cuMemHostRegisterPortable1615 &&& cuMemHostRegisterDeviceMap1615) = 0 ∧
    (posixProtReadWrite1615 &&& 1) = 1 ∧
    (posixProtReadWrite1615 &&& 2) = 2 ∧
    (posixMapPrivateAnon1615 &&& 0x02) = 0x02 ∧
    (posixMapPrivateAnon1615 &&& 0x20) = 0x20 := by
  decide

-- 3. CertifiedHead Top-K Sampling Bounds (`certified_head.rs`)
def samplingTopKMin1615 : Nat := 1
def samplingTopKMax1615 : Nat := 64
def samplingTopKDefault1615 : Nat := 64

theorem sampling_topk_bounds_1615 :
    0 < samplingTopKMin1615 ∧
    samplingTopKMin1615 ≤ samplingTopKDefault1615 ∧
    samplingTopKDefault1615 ≤ samplingTopKMax1615 := by
  decide

-- 4. Canary Validation Parameters (`canary.rs`)
def qwenCanaryK1615 : Nat := 1
def inklingCanaryK1615 : Nat := 7
def canaryShortMaxNew1615 : Nat := 64
def canaryNeedleMaxNew1615 : Nat := 1024

theorem canary_params_ordered_1615 :
    0 < qwenCanaryK1615 ∧ qwenCanaryK1615 < inklingCanaryK1615 ∧
    0 < canaryShortMaxNew1615 ∧ canaryShortMaxNew1615 < canaryNeedleMaxNew1615 := by
  decide

-- 5. FLIST Wide Trellis Blackwell SMEM Cliff Bounds (`flist_quant_gpu.rs`)
def wideTrellisSmem64Bytes1615 : Nat := 42752
def wideTrellisSmem128Bytes1615 : Nat := 82688

theorem wide_trellis_smem_below_blackwell_cliffs_1615 :
    wideTrellisSmem64Bytes1615 < 65536 ∧
    wideTrellisSmem128Bytes1615 < 101376 ∧
    wideTrellisSmem64Bytes1615 % 128 = 0 ∧
    wideTrellisSmem128Bytes1615 % 128 = 0 := by
  decide

-- 6. Quant Planes Format Constants (`quant_planes/*`)
def qpEmbedQ8Tile1615 : Nat := 131072
def qpEmbedQ8LookupBits1615 : Nat := 12
def qpEmbedQ8LookupSize1615 : Nat := 4096
def qpPackU4Header1615 : Nat := 20
def qpPackU4Pad1615 : Nat := 2
def qpQ8ScalesEsc1615 : Nat := 255
def qpScalesByteOnes1615 : Nat := 0x0101010101010101
def qpScalesTile1615 : Nat := 1048576
def qpBf16RowWidth1615 : Nat := 256

theorem quant_planes_geometry_valid_1615 :
    qpEmbedQ8LookupSize1615 = 2 ^ qpEmbedQ8LookupBits1615 ∧
    qpEmbedQ8Tile1615 = 128 * 1024 ∧
    qpScalesTile1615 = 2 ^ 20 ∧
    qpBf16RowWidth1615 = 256 ∧
    qpQ8ScalesEsc1615 = 255 := by
  decide

-- 7. Shared CUDA `.cuh` Constants (`cert_head_bf16tc_sm80.cuh`, `warp_pdl.cuh`)
def certHeadBf16TcMaxSmemXVec4_1615 : Nat := 1024

theorem cert_head_bf16tc_smem_x_vec4_fits_64k_1615 :
    certHeadBf16TcMaxSmemXVec4_1615 * 16 = 16384 ∧
    certHeadBf16TcMaxSmemXVec4_1615 * 16 < 65536 := by
  decide

-- ============================================================================
-- Batch B & C: Pure Functional Specifications & Safety Theorems
-- ============================================================================

def gdnSsmStateBytes1615 (numHeads keyDim valueDim : Nat) : Nat :=
  numHeads * keyDim * valueDim * 4

def gdnConvStateBytes1615 (convKernel convChannels : Nat) : Nat :=
  (convKernel - 1) * convChannels * 4

def gdnReplayStepBytes1615 (numHeads keyDim valueDim : Nat) : Nat :=
  numHeads * (keyDim + valueDim + 2) * 4

def qsaNumBlocksForPos1615 (pos blockSize : Nat) : Nat :=
  if blockSize = 0 then 0 else (pos + blockSize - 1) / blockSize

def qsaSelectedBlocks1615 (numBlocks topKBlocks : Nat) : Nat :=
  Nat.min numBlocks topKBlocks

def qsaKvBytesPerTokHead1615 (modeCode headDim : Nat) : Nat :=
  if modeCode = 0 then headDim * 2
  else if modeCode = 1 then headDim
  else headDim / 2

def df2PerSlotKvBytes1615 (numLayers ringCap numKvHeads headDim elemBytes : Nat) : Nat :=
  numLayers * 2 * ringCap * numKvHeads * headDim * elemBytes

def df2DraftTokensPerBlock1615 (blockSize : Nat) : Nat :=
  blockSize - 1

def cascadeRollbackCursor1615 (committedPos draftLen accepted : Nat) : Nat :=
  (committedPos + draftLen) - (draftLen - accepted)

def cascadeR1Limit1615 (draftLen confLen maxR2Draft : Nat) : Nat :=
  Nat.min (Nat.min draftLen confLen) maxR2Draft

def cpuGovMedian3_1615 (a b c : Nat) : Nat :=
  let lo := Nat.min a b
  let hi := Nat.max a b
  Nat.min (Nat.max c lo) hi

def cpuGovStepWorkers1615 (current floor maxWorkers extBusyX100 : Nat) : Nat :=
  let maxW := Nat.max maxWorkers 1
  let fl := Nat.min (Nat.max floor 1) maxW
  let cur := Nat.min (Nat.max current fl) maxW
  let extCores := (extBusyX100 + 50) / 100
  let desired := Nat.min (Nat.max (maxW - extCores) fl) maxW
  if desired < cur then
    Nat.max (cur - 1) fl
  else if cur < desired then
    let extMargin := (extBusyX100 + 100) / 100
    let calmDesired := Nat.min (Nat.max (maxW - extMargin) fl) maxW
    if cur < calmDesired then Nat.min (cur + 1) maxW else cur
  else
    cur

theorem cascade_rollback_cursor_exact_1615 (committedPos draftLen accepted : Nat)
    (hAcc : accepted ≤ draftLen) :
    cascadeRollbackCursor1615 committedPos draftLen accepted = committedPos + accepted := by
  unfold cascadeRollbackCursor1615
  omega

theorem cpu_gov_median3_bounded_1615 (a b c : Nat) :
    let m := cpuGovMedian3_1615 a b c
    Nat.min a (Nat.min b c) ≤ m ∧ m ≤ Nat.max a (Nat.max b c) := by
  unfold cpuGovMedian3_1615
  dsimp only
  simp only [Nat.min_def, Nat.max_def]
  repeat' split
  all_goals omega

theorem cpu_gov_step_workers_bounded_and_1step_1615
    (current floor maxWorkers extBusyX100 : Nat) :
    let maxW := Nat.max maxWorkers 1
    let fl := Nat.min (Nat.max floor 1) maxW
    let cur := Nat.min (Nat.max current fl) maxW
    let next := cpuGovStepWorkers1615 current floor maxWorkers extBusyX100
    fl ≤ next ∧ next ≤ maxW ∧ next ≤ cur + 1 ∧ cur ≤ next + 1 := by
  unfold cpuGovStepWorkers1615
  dsimp only
  have hFlLeMax : Nat.min (Nat.max floor 1) (Nat.max maxWorkers 1) ≤ Nat.max maxWorkers 1 :=
    Nat.min_le_right _ _
  have hCurGeFl : Nat.min (Nat.max floor 1) (Nat.max maxWorkers 1) ≤
      Nat.min (Nat.max current (Nat.min (Nat.max floor 1) (Nat.max maxWorkers 1))) (Nat.max maxWorkers 1) :=
    Nat.le_min.mpr ⟨Nat.le_max_right _ _, hFlLeMax⟩
  have hCurLeMax :
      Nat.min (Nat.max current (Nat.min (Nat.max floor 1) (Nat.max maxWorkers 1))) (Nat.max maxWorkers 1) ≤
      Nat.max maxWorkers 1 :=
    Nat.min_le_right _ _
  generalize Nat.max maxWorkers 1 = mw at *
  generalize Nat.min (Nat.max floor 1) mw = fl at *
  generalize Nat.min (Nat.max current fl) mw = cur at *
  split
  · have h1 : fl ≤ Nat.max (cur - 1) fl := Nat.le_max_right _ _
    have h2 : cur - 1 ≤ Nat.max (cur - 1) fl := Nat.le_max_left _ _
    have h3 : Nat.max (cur - 1) fl ≤ mw := Nat.max_le.mpr ⟨by omega, hFlLeMax⟩
    have h4 : Nat.max (cur - 1) fl ≤ cur := Nat.max_le.mpr ⟨by omega, hCurGeFl⟩
    omega
  · split
    · split
      · have h1 : Nat.min (cur + 1) mw ≤ mw := Nat.min_le_right _ _
        have h2 : Nat.min (cur + 1) mw ≤ cur + 1 := Nat.min_le_left _ _
        have h3 : fl ≤ Nat.min (cur + 1) mw := Nat.le_min.mpr ⟨by omega, hFlLeMax⟩
        have h4 : cur ≤ Nat.min (cur + 1) mw := Nat.le_min.mpr ⟨by omega, hCurLeMax⟩
        omega
      · omega
    · omega

theorem qsa_selected_blocks_bounded_1615 (numBlocks topKBlocks : Nat) :
    qsaSelectedBlocks1615 numBlocks topKBlocks ≤ numBlocks ∧
    qsaSelectedBlocks1615 numBlocks topKBlocks ≤ topKBlocks := by
  unfold qsaSelectedBlocks1615
  exact ⟨Nat.min_le_left _ _, Nat.min_le_right _ _⟩

-- ============================================================================
-- LowRustIR Verified Codegen Declarations
-- ============================================================================

def irGdnSsmBytes1615 : U64Expr :=
  .satMul (.satMul (.satMul (.var "num_heads") (.var "key_dim")) (.var "value_dim")) (.lit 4)

def irGdnConvBytes1615 : U64Expr :=
  .satMul (.satMul (.satSub (.var "conv_kernel") (.lit 1)) (.var "conv_channels")) (.lit 4)

def irGdnReplayBytes1615 : U64Expr :=
  .satMul (.satMul (.var "num_heads") (.satAdd (.satAdd (.var "key_dim") (.var "value_dim")) (.lit 2))) (.lit 4)

def irQsaNumBlocks1615 : U64Expr :=
  .ite (.eq (.var "block_size") (.lit 0)) (.lit 0) (.ceilDiv (.var "pos") (.var "block_size"))

def irQsaSelectedBlocks1615 : U64Expr :=
  .min (.var "num_blocks") (.var "top_k_blocks")

def irQsaKvBytesPerTokHead1615 : U64Expr :=
  .ite (.eq (.var "mode_code") (.lit 0))
    (.satMul (.var "head_dim") (.lit 2))
    (.ite (.eq (.var "mode_code") (.lit 1)) (.var "head_dim") (.div (.var "head_dim") (.lit 2)))

def irDf2PerSlotKvBytes1615 : U64Expr :=
  .satMul
    (.satMul
      (.satMul
        (.satMul (.satMul (.var "num_layers") (.lit 2)) (.var "ring_cap"))
        (.var "num_kv_heads"))
      (.var "head_dim"))
    (.var "elem_bytes")

def irDf2DraftTokensPerBlock1615 : U64Expr :=
  .satSub (.var "block_size") (.lit 1)

def irGraphBucketInBounds1615 : BoolExpr :=
  .lt (.var "bucket_idx") (.var "capacity")

def irGraphPoolNeedsEvict1615 : BoolExpr :=
  .and (.lt (.lit 0) (.var "max_entries")) (.le (.var "max_entries") (.var "len"))

def irGraphShouldCapture1615 : BoolExpr :=
  .and (.and (.var "in_bounds") (.not (.var "is_warm"))) (.var "allow_capture")

def irCascadeRollback1615 : U64Expr :=
  .satSub (.satAdd (.var "committed_pos") (.var "draft_len")) (.satSub (.var "draft_len") (.var "accepted"))

def irCascadeR1Limit1615 : U64Expr :=
  .min (.min (.var "draft_len") (.var "conf_len")) (.var "max_r2_draft")

def irBitexactAlignPow2_1615 : BoolExpr :=
  .eq (.bitAnd (.var "addr") (.var "mask")) (.lit 0)

def irBitexactHeaderLenOk1615 : BoolExpr :=
  .le (.var "min_len") (.var "len")

def irCpuGovMedian3_1615 : U64Expr :=
  .letU64 "lo" (.min (.var "a") (.var "b"))
    (.letU64 "hi" (.max (.var "a") (.var "b"))
      (.min (.max (.var "c") (.var "lo")) (.var "hi")))

def irCpuGovStepWorkers1615 : U64Expr :=
  .letU64 "max_w" (.max (.var "max_workers") (.lit 1))
    (.letU64 "fl" (.min (.max (.var "floor") (.lit 1)) (.var "max_w"))
      (.letU64 "cur" (.min (.max (.var "current") (.var "fl")) (.var "max_w"))
        (.letU64 "ext_cores" (.div (.satAdd (.var "ext_busy_x100") (.lit 50)) (.lit 100))
          (.letU64 "desired" (.min (.max (.satSub (.var "max_w") (.var "ext_cores")) (.var "fl")) (.var "max_w"))
            (.ite (.lt (.var "desired") (.var "cur"))
              (.max (.satSub (.var "cur") (.lit 1)) (.var "fl"))
              (.ite (.lt (.var "cur") (.var "desired"))
                (.letU64 "ext_m" (.div (.satAdd (.var "ext_busy_x100") (.lit 100)) (.lit 100))
                  (.letU64 "calm" (.min (.max (.satSub (.var "max_w") (.var "ext_m")) (.var "fl")) (.var "max_w"))
                    (.ite (.lt (.var "cur") (.var "calm"))
                      (.min (.satAdd (.var "cur") (.lit 1)) (.var "max_w"))
                      (.var "cur"))))
                (.var "cur")))))))

def irAuditU64Lt1615 : BoolExpr := .lt (.var "a") (.var "b")
def irAuditU64Le1615 : BoolExpr := .le (.var "a") (.var "b")
def irAuditU64Eq1615 : BoolExpr := .eq (.var "a") (.var "b")

theorem ir_qsa_selected_blocks_1615_equiv (n k : Nat) :
    evalU64 { u64Val := fun s => match s with | "num_blocks" => n | "top_k_blocks" => k | _ => 0
              boolVal := fun _ => false } irQsaSelectedBlocks1615 =
    qsaSelectedBlocks1615 n k := by
  simp [irQsaSelectedBlocks1615, qsaSelectedBlocks1615, evalU64]

theorem ir_cascade_r1_limit_1615_equiv (d c m : Nat) :
    evalU64 { u64Val := fun s => match s with | "draft_len" => d | "conf_len" => c | "max_r2_draft" => m | _ => 0
              boolVal := fun _ => false } irCascadeR1Limit1615 =
    cascadeR1Limit1615 d c m := by
  simp [irCascadeR1Limit1615, cascadeR1Limit1615, evalU64]

theorem ir_cpu_gov_median3_1615_equiv (a b c : Nat) :
    evalU64 { u64Val := fun s => match s with | "a" => a | "b" => b | "c" => c | _ => 0
              boolVal := fun _ => false } irCpuGovMedian3_1615 =
    cpuGovMedian3_1615 a b c := by
  simp [irCpuGovMedian3_1615, cpuGovMedian3_1615, evalU64, Env.bindU64]

theorem ir_graph_bucket_in_bounds_1615_equiv (i cap : Nat) :
    evalBool { u64Val := fun s => match s with | "bucket_idx" => i | "capacity" => cap | _ => 0
               boolVal := fun _ => false } irGraphBucketInBounds1615 = decide (i < cap) := by
  simp [irGraphBucketInBounds1615, evalBool, evalU64]

def selfSsotAudit29_1615Fns : List FnDecl :=
  [ { name := "gdn_ssm_state_bytes_1615_ir"
      doc := "SSOT #1615: GDN SSM recurrent state matrix bytes per slot (FP32)."
      params := [("num_heads", .u64), ("key_dim", .u64), ("value_dim", .u64)]
      body := .retU64 irGdnSsmBytes1615 }
  , { name := "gdn_conv_state_bytes_1615_ir"
      doc := "SSOT #1615: GDN Conv1D rolling history bytes per slot (FP32)."
      params := [("conv_kernel", .u64), ("conv_channels", .u64)]
      body := .retU64 irGdnConvBytes1615 }
  , { name := "gdn_replay_step_bytes_1615_ir"
      doc := "SSOT #1615: GDN speculative replay scratch bytes per step."
      params := [("num_heads", .u64), ("key_dim", .u64), ("value_dim", .u64)]
      body := .retU64 irGdnReplayBytes1615 }
  , { name := "qsa_num_blocks_for_pos_1615_ir"
      doc := "SSOT #1615: ceil(pos / block_size) QSA pooled blocks."
      params := [("pos", .u64), ("block_size", .u64)]
      body := .retU64 irQsaNumBlocks1615 }
  , { name := "qsa_selected_blocks_for_pos_1615_ir"
      doc := "SSOT #1615: min(num_blocks, top_k_blocks) selected QSA blocks."
      params := [("num_blocks", .u64), ("top_k_blocks", .u64)]
      body := .retU64 irQsaSelectedBlocks1615 }
  , { name := "qsa_kv_bytes_per_tok_head_1615_ir"
      doc := "SSOT #1615: QSA KV bytes per token per head by mode (0=Fp16, 1=Int8, 2=Nvfp4)."
      params := [("mode_code", .u64), ("head_dim", .u64)]
      body := .retU64 irQsaKvBytesPerTokHead1615 }
  , { name := "df2_per_slot_kv_bytes_1615_ir"
      doc := "SSOT #1615: DFlash-2 / DMTP per-slot SWA ring KV byte footprint."
      params := [("num_layers", .u64), ("ring_cap", .u64), ("num_kv_heads", .u64), ("head_dim", .u64), ("elem_bytes", .u64)]
      body := .retU64 irDf2PerSlotKvBytes1615 }
  , { name := "df2_draft_tokens_per_block_1615_ir"
      doc := "SSOT #1615: DFlash-2 draft tokens per block (block_size - 1)."
      params := [("block_size", .u64)]
      body := .retU64 irDf2DraftTokensPerBlock1615 }
  , { name := "graph_bucket_in_bounds_1615_ir"
      doc := "SSOT #1615: GraphBucketCache index bounds predicate."
      params := [("bucket_idx", .u64), ("capacity", .u64)]
      body := .retBool irGraphBucketInBounds1615 }
  , { name := "graph_pool_needs_evict_1615_ir"
      doc := "SSOT #1615: GraphCachePool LRU eviction trigger predicate."
      params := [("len", .u64), ("max_entries", .u64)]
      body := .retBool irGraphPoolNeedsEvict1615 }
  , { name := "graph_pool_should_capture_1615_ir"
      doc := "SSOT #1615: GraphBucketCache capture eligibility predicate."
      params := [("in_bounds", .bool), ("is_warm", .bool), ("allow_capture", .bool)]
      body := .retBool irGraphShouldCapture1615 }
  , { name := "cascade_rollback_cursor_1615_ir"
      doc := "SSOT #1615: Exact speculative rollback KV/SWA/GDN cursor."
      params := [("committed_pos", .u64), ("draft_len", .u64), ("accepted", .u64)]
      body := .retU64 irCascadeRollback1615 }
  , { name := "cascade_r1_limit_1615_ir"
      doc := "SSOT #1615: 2DSD Stage-1 truncation prefix limit."
      params := [("draft_len", .u64), ("conf_len", .u64), ("max_r2_draft", .u64)]
      body := .retU64 irCascadeR1Limit1615 }
  , { name := "bitexact_align_pow2_1615_ir"
      doc := "SSOT #1615: Power-of-two address alignment check (addr & mask == 0)."
      params := [("addr", .u64), ("mask", .u64)]
      body := .retBool irBitexactAlignPow2_1615 }
  , { name := "bitexact_header_len_ok_1615_ir"
      doc := "SSOT #1615: Fail-closed minimum wire header length guard."
      params := [("len", .u64), ("min_len", .u64)]
      body := .retBool irBitexactHeaderLenOk1615 }
  , { name := "cpu_gov_median3_1615_ir"
      doc := "SSOT #1615: Exact 3-sample median for dynamic CPU governor."
      params := [("a", .u64), ("b", .u64), ("c", .u64)]
      body := .retU64 irCpuGovMedian3_1615 }
  , { name := "cpu_gov_step_workers_1615_ir"
      doc := "SSOT #1615: Bounded 1-step hysteresis worker adjustment."
      params := [("current", .u64), ("floor", .u64), ("max_workers", .u64), ("ext_busy_x100", .u64)]
      body := .retU64 irCpuGovStepWorkers1615 }
  , { name := "audit29_u64_lt_1615_ir"
      doc := "SSOT #1615: Lean-guarded unsigned `<` predicate for shared blocks & runtime."
      params := [("a", .u64), ("b", .u64)]
      body := .retBool irAuditU64Lt1615 }
  , { name := "audit29_u64_le_1615_ir"
      doc := "SSOT #1615: Lean-guarded unsigned `<=` predicate for shared blocks & runtime."
      params := [("a", .u64), ("b", .u64)]
      body := .retBool irAuditU64Le1615 }
  , { name := "audit29_u64_eq_1615_ir"
      doc := "SSOT #1615: Lean-guarded unsigned `==` predicate for shared blocks & runtime."
      params := [("a", .u64), ("b", .u64)]
      body := .retBool irAuditU64Eq1615 }
  ]

end LeanSonic.Proofs.SelfSsotAudit29_1615
