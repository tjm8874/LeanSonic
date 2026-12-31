/-
  Issue `#1686`: Complete CUDA Driver FFI Boundary Safety Contracts (`KaPilot`, `arXiv:2607.21957`)
  & NaN-Sentinel OOB / Non-Contiguous Strided GPU Verification (`robust-kbench`, `arXiv:2509.14279`)
  ==================================================================================================
  Clean-room Lean 4 SSOT formalization (`0 sorry`, `0` custom axioms):
    1. Algebraic `FfiCallKind` covering all remaining `unsafe extern "C"` CUDA Driver boundaries in
       `crates/leansonic-core/src/cuda_ffi.rs`: `memsetD8`, `memsetD32`, `dtoD`, `batchMemcpy`,
       `hostRegister`, `vmmMap`, and `launchKernel`.
    2. Pure `LowRustIR` pre-FFI safety predicates (`generated_low_ir.rs`) proving non-null pointers,
       `u64` non-wrapping byte spans, 4-byte `D32` alignment, VMM power-of-two granule alignment,
       D2D / batch source-destination non-overlap, and Blackwell `sm_120` grid/block/SMEM bounds.
    3. Strided sentinel-guarded buffer geometry proving head, inter-row gap, and tail guard margins
       are strictly disjoint from all active `(r, c)` payload elements, with IEEE-754 quiet-NaN
       bit-pattern certification for `0x7FC01686`.
-/

import LeanSonic.Core.HardwareAxioms
import LeanSonic.Core.LowRustIR

namespace LeanSonic.Proofs.CudaFfiUnsafeContracts

open LeanSonic.Core.HardwareAxioms
open LeanSonic.Core.LowRustIR

-- ============================================================================
-- 1. SSOT Constants (`#1686`)
-- ============================================================================

abbrev cudaFfiD32ElemBytes1686 : Nat := 4
abbrev cudaFfiD32AlignMask1686 : Nat := 3
abbrev cudaFfiMinVmmGranule1686 : Nat := 4096
abbrev cudaFfiMaxGridYZ1686 : Nat := 65535
abbrev cudaFfiMaxBlockThreads1686 : Nat := 1024
abbrev cudaFfiMaxSmemOptIn1686 : Nat := 101376
abbrev cudaFfiNanSentinelF32Bits1686 : Nat := 0x7FC01686
abbrev cudaFfiIntSentinelU32Bits1686 : Nat := 0xDEADBEEF
abbrev cudaFfiDefaultGuardElems1686 : Nat := 64
abbrev cudaFfiMaxStridedDim1686 : Nat := 1048576

/-- Enumeration of audited CUDA Driver FFI boundary categories (`#1686`). -/
inductive FfiCallKind where
  | memsetD8
  | memsetD32
  | dtoD
  | batchMemcpy
  | hostRegister
  | vmmMap
  | launchKernel
  deriving Repr, DecidableEq

def FfiCallKind.toCode : FfiCallKind → Nat
  | .memsetD8     => 0
  | .memsetD32    => 1
  | .dtoD         => 2
  | .batchMemcpy  => 3
  | .hostRegister => 4
  | .vmmMap       => 5
  | .launchKernel => 6

def FfiCallKind.ofCode (c : Nat) : FfiCallKind :=
  if c = 0 then .memsetD8
  else if c = 1 then .memsetD32
  else if c = 2 then .dtoD
  else if c = 3 then .batchMemcpy
  else if c = 4 then .hostRegister
  else if c = 5 then .vmmMap
  else .launchKernel

theorem ffiCallKind_roundtrip_1686 (k : FfiCallKind) :
    FfiCallKind.ofCode k.toCode = k := by
  cases k <;> rfl

/-- Certifies `0x7FC01686` is an IEEE-754 binary32 quiet NaN (exponent = `0xFF`, bit 22 = `1`,
    non-zero payload) and `0xDEADBEEF` is a non-zero 32-bit integer canary. -/
theorem cuda_ffi_nan_and_int_sentinels_certified_1686 :
    ((cudaFfiNanSentinelF32Bits1686 >>> 23) &&& 0xFF) = 0xFF ∧
    ((cudaFfiNanSentinelF32Bits1686 >>> 22) &&& 1) = 1 ∧
    (cudaFfiNanSentinelF32Bits1686 &&& 0x7FFFFF) ≠ 0 ∧
    cudaFfiIntSentinelU32Bits1686 ≠ 0 := by
  decide

-- ============================================================================
-- 2. LowRustIR FFI Boundary Safety Predicates (`generated_low_ir.rs`)
-- ============================================================================

/-- `cuMemsetD8_v2` / `cuMemsetD8Async`: empty write is vacuous; non-empty requires non-null
    `dst_ptr` and non-wrapping `dst_ptr + byte_len <= u64MaxNat`. -/
def irCudaFfiMemsetD8Valid1686Expr : BoolExpr :=
  .or (.eq (.var "byte_len") (.lit 0))
      (.and (.not (.eq (.var "dst_ptr") (.lit 0)))
            (.le (.var "byte_len") (.satSub (.lit u64MaxNat) (.var "dst_ptr"))))

def irCudaFfiMemsetD8Valid1686Fn : FnDecl :=
  { name := "cuda_ffi_memset_d8_valid_1686_ir"
    doc := "SSOT #1686: validates cuMemsetD8_v2 / cuMemsetD8Async non-null device pointer and u64 non-wrapping byte span."
    params := [("dst_ptr", .u64), ("byte_len", .u64)]
    body := .retBool irCudaFfiMemsetD8Valid1686Expr }

/-- `cuMemsetD32Async`: empty write is vacuous; non-empty requires non-null 4-byte-aligned
    `dst_ptr` and non-wrapping `dst_ptr + 4 * elem_count <= u64MaxNat`. -/
def irCudaFfiMemsetD32Valid1686Expr : BoolExpr :=
  .or (.eq (.var "elem_count") (.lit 0))
      (.and (.not (.eq (.var "dst_ptr") (.lit 0)))
        (.and (.eq (.mod (.var "dst_ptr") (.lit cudaFfiD32ElemBytes1686)) (.lit 0))
              (.le (.var "elem_count") (.shr (.satSub (.lit u64MaxNat) (.var "dst_ptr")) 2))))

def irCudaFfiMemsetD32Valid1686Fn : FnDecl :=
  { name := "cuda_ffi_memset_d32_valid_1686_ir"
    doc := "SSOT #1686: validates cuMemsetD32Async non-null, 4-byte aligned device pointer and overflow-free 4*N byte span."
    params := [("dst_ptr", .u64), ("elem_count", .u64)]
    body := .retBool irCudaFfiMemsetD32Valid1686Expr }

/-- `cuMemcpyDtoDAsync_v2`: empty copy is vacuous; non-empty requires non-null, non-wrapping,
    strictly disjoint `[dst_ptr, dst_ptr + byte_len)` and `[src_ptr, src_ptr + byte_len)`. -/
def irCudaFfiDtoDValid1686Expr : BoolExpr :=
  .or (.eq (.var "byte_len") (.lit 0))
      (.and (.not (.eq (.var "dst_ptr") (.lit 0)))
        (.and (.not (.eq (.var "src_ptr") (.lit 0)))
          (.and (.le (.var "byte_len") (.satSub (.lit u64MaxNat) (.var "dst_ptr")))
            (.and (.le (.var "byte_len") (.satSub (.lit u64MaxNat) (.var "src_ptr")))
                  (.or (.le (.satAdd (.var "dst_ptr") (.var "byte_len")) (.var "src_ptr"))
                       (.le (.satAdd (.var "src_ptr") (.var "byte_len")) (.var "dst_ptr")))))))

def irCudaFfiDtoDValid1686Fn : FnDecl :=
  { name := "cuda_ffi_dtod_valid_1686_ir"
    doc := "SSOT #1686: validates cuMemcpyDtoDAsync_v2 non-null, non-wrapping, non-overlapping device spans."
    params := [("dst_ptr", .u64), ("src_ptr", .u64), ("byte_len", .u64)]
    body := .retBool irCudaFfiDtoDValid1686Expr }

/-- `cuMemcpyBatchAsync(_v2)` slice-header contract: non-empty equal lengths and `num_attrs > 0`. -/
def irCudaFfiBatchHeaderValid1686Expr : BoolExpr :=
  .and (.lt (.lit 0) (.var "dsts_len"))
    (.and (.eq (.var "dsts_len") (.var "srcs_len"))
      (.and (.eq (.var "dsts_len") (.var "sizes_len"))
            (.lt (.lit 0) (.var "num_attrs"))))

def irCudaFfiBatchHeaderValid1686Fn : FnDecl :=
  { name := "cuda_ffi_batch_header_valid_1686_ir"
    doc := "SSOT #1686: validates cuMemcpyBatchAsync(_v2) non-empty equal-length pointer/size arrays and num_attrs > 0."
    params := [("dsts_len", .u64), ("srcs_len", .u64), ("sizes_len", .u64), ("num_attrs", .u64)]
    body := .retBool irCudaFfiBatchHeaderValid1686Expr }

/-- `cuMemcpyBatchAsync(_v2)` per-entry contract: positive size, non-null, non-wrapping, disjoint. -/
def irCudaFfiBatchEntryValid1686Expr : BoolExpr :=
  .and (.lt (.lit 0) (.var "byte_len"))
    (.and (.not (.eq (.var "dst_ptr") (.lit 0)))
      (.and (.not (.eq (.var "src_ptr") (.lit 0)))
        (.and (.le (.var "byte_len") (.satSub (.lit u64MaxNat) (.var "dst_ptr")))
          (.and (.le (.var "byte_len") (.satSub (.lit u64MaxNat) (.var "src_ptr")))
                (.or (.le (.satAdd (.var "dst_ptr") (.var "byte_len")) (.var "src_ptr"))
                     (.le (.satAdd (.var "src_ptr") (.var "byte_len")) (.var "dst_ptr")))))))

def irCudaFfiBatchEntryValid1686Fn : FnDecl :=
  { name := "cuda_ffi_batch_entry_valid_1686_ir"
    doc := "SSOT #1686: validates each cuMemcpyBatchAsync(_v2) entry has non-zero size and non-overlapping valid pointers."
    params := [("dst_ptr", .u64), ("src_ptr", .u64), ("byte_len", .u64)]
    body := .retBool irCudaFfiBatchEntryValid1686Expr }

/-- `cuMemHostRegister_v2`: requires non-null `host_ptr`, `byte_len > 0`, and non-wrapping span. -/
def irCudaFfiHostRegisterValid1686Expr : BoolExpr :=
  .and (.lt (.lit 0) (.var "byte_len"))
    (.and (.not (.eq (.var "host_ptr") (.lit 0)))
          (.le (.var "byte_len") (.satSub (.lit u64MaxNat) (.var "host_ptr"))))

def irCudaFfiHostRegisterValid1686Fn : FnDecl :=
  { name := "cuda_ffi_host_register_valid_1686_ir"
    doc := "SSOT #1686: validates cuMemHostRegister_v2 non-null host pointer, positive length, and non-wrapping u64 span."
    params := [("host_ptr", .u64), ("byte_len", .u64)]
    body := .retBool irCudaFfiHostRegisterValid1686Expr }

/-- `cuMemAddressReserve`: requires `size_bytes > 0`, `align_bytes >= 4096` power-of-two, and
    `size_bytes % align_bytes == 0`. -/
def irCudaFfiVmmReserveValid1686Expr : BoolExpr :=
  .and (.lt (.lit 0) (.var "size_bytes"))
    (.and (.le (.lit cudaFfiMinVmmGranule1686) (.var "align_bytes"))
      (.and (.eq (.bitAnd (.var "align_bytes") (.satSub (.var "align_bytes") (.lit 1))) (.lit 0))
            (.eq (.mod (.var "size_bytes") (.var "align_bytes")) (.lit 0))))

def irCudaFfiVmmReserveValid1686Fn : FnDecl :=
  { name := "cuda_ffi_vmm_reserve_valid_1686_ir"
    doc := "SSOT #1686: validates cuMemAddressReserve positive granule-aligned size and power-of-two alignment >= 4096."
    params := [("size_bytes", .u64), ("align_bytes", .u64)]
    body := .retBool irCudaFfiVmmReserveValid1686Expr }

/-- `cuMemMap`: requires non-null `va_ptr`, non-zero `handle`, power-of-two `gran_bytes >= 4096`,
    `va_ptr` and `size_bytes` aligned to `gran_bytes`, and non-wrapping `[va_ptr, va_ptr + size_bytes)`. -/
def irCudaFfiVmmMapValid1686Expr : BoolExpr :=
  .and (.not (.eq (.var "va_ptr") (.lit 0)))
    (.and (.not (.eq (.var "handle") (.lit 0)))
      (.and (.lt (.lit 0) (.var "size_bytes"))
        (.and (.le (.lit cudaFfiMinVmmGranule1686) (.var "gran_bytes"))
          (.and (.eq (.bitAnd (.var "gran_bytes") (.satSub (.var "gran_bytes") (.lit 1))) (.lit 0))
            (.and (.eq (.mod (.var "va_ptr") (.var "gran_bytes")) (.lit 0))
              (.and (.eq (.mod (.var "size_bytes") (.var "gran_bytes")) (.lit 0))
                    (.le (.var "size_bytes") (.satSub (.lit u64MaxNat) (.var "va_ptr")))))))))

def irCudaFfiVmmMapValid1686Fn : FnDecl :=
  { name := "cuda_ffi_vmm_map_valid_1686_ir"
    doc := "SSOT #1686: validates cuMemMap non-null granule-aligned VA, non-zero physical handle, and non-wrapping span."
    params := [("va_ptr", .u64), ("size_bytes", .u64), ("gran_bytes", .u64), ("handle", .u64)]
    body := .retBool irCudaFfiVmmMapValid1686Expr }

/-- `cuLaunchKernel` / `cuLaunchKernelEx` FFI boundary guard: non-null `func_ptr`, positive grid/block
    dimensions, `grid_y, grid_z <= 65,535`, `block_x * block_y * block_z <= 1,024`, and
    `smem_bytes <= 101,376` (`sm_120` opt-in hardware ceiling). -/
def irCudaFfiLaunchValid1686Expr : BoolExpr :=
  .and (.not (.eq (.var "func_ptr") (.lit 0)))
    (.and (.lt (.lit 0) (.var "grid_x"))
      (.and (.lt (.lit 0) (.var "grid_y"))
        (.and (.le (.var "grid_y") (.lit cudaFfiMaxGridYZ1686))
          (.and (.lt (.lit 0) (.var "grid_z"))
            (.and (.le (.var "grid_z") (.lit cudaFfiMaxGridYZ1686))
              (.and (.lt (.lit 0) (.var "block_x"))
                (.and (.lt (.lit 0) (.var "block_y"))
                  (.and (.lt (.lit 0) (.var "block_z"))
                    (.and (.le (.satMul (.satMul (.var "block_x") (.var "block_y")) (.var "block_z"))
                               (.lit cudaFfiMaxBlockThreads1686))
                          (.le (.var "smem_bytes") (.lit cudaFfiMaxSmemOptIn1686)))))))))))

def irCudaFfiLaunchValid1686Fn : FnDecl :=
  { name := "cuda_ffi_launch_valid_1686_ir"
    doc := "SSOT #1686: validates cuLaunchKernel / cuLaunchKernelEx non-null CUfunction, grid YZ <= 65535, threads <= 1024, and smem <= 101376."
    params :=
      [ ("func_ptr", .u64), ("grid_x", .u64), ("grid_y", .u64), ("grid_z", .u64)
      , ("block_x", .u64), ("block_y", .u64), ("block_z", .u64), ("smem_bytes", .u64) ]
    body := .retBool irCudaFfiLaunchValid1686Expr }

/-- Non-contiguous strided + head/tail sentinel-guarded buffer validity (`robust-kbench` `#1686`). -/
def irCudaFfiStridedSpanValid1686Expr : BoolExpr :=
  .and (.lt (.lit 0) (.var "elem_bytes"))
    (.and (.le (.var "elem_bytes") (.lit 16))
      (.and (.le (.var "cols") (.var "row_stride"))
        (.and (.le (.var "rows") (.lit cudaFfiMaxStridedDim1686))
          (.and (.le (.var "row_stride") (.lit cudaFfiMaxStridedDim1686))
                (.le (.var "guard_elems") (.lit cudaFfiMaxStridedDim1686))))))

def irCudaFfiStridedSpanValid1686Fn : FnDecl :=
  { name := "cuda_ffi_strided_span_valid_1686_ir"
    doc := "SSOT #1686: validates non-contiguous strided buffer dimensions (cols <= row_stride, bounded overflow-free total bytes)."
    params :=
      [ ("rows", .u64), ("cols", .u64), ("row_stride", .u64)
      , ("guard_elems", .u64), ("elem_bytes", .u64) ]
    body := .retBool irCudaFfiStridedSpanValid1686Expr }

/-- Total element count of a sentinel-padded strided buffer:
    `2 * guard_elems + (rows == 0 ? 0 : (rows - 1) * row_stride + cols)`. -/
def irCudaFfiStridedTotalElems1686Expr : U64Expr :=
  .letU64 "guards" (.satMul (.lit 2) (.var "guard_elems"))
    (.ite (.eq (.var "rows") (.lit 0))
      (.var "guards")
      (.satAdd (.var "guards")
        (.satAdd (.satMul (.satSub (.var "rows") (.lit 1)) (.var "row_stride"))
                 (.var "cols"))))

def irCudaFfiStridedTotalElems1686Fn : FnDecl :=
  { name := "cuda_ffi_strided_total_elems_1686_ir"
    doc := "SSOT #1686: computes exact element count for a strided buffer wrapped with head and tail sentinel guard margins."
    params := [("rows", .u64), ("cols", .u64), ("row_stride", .u64), ("guard_elems", .u64)]
    body := .retU64 irCudaFfiStridedTotalElems1686Expr }

def cudaFfiUnsafeContracts1686Fns : List FnDecl :=
  [ irCudaFfiMemsetD8Valid1686Fn
  , irCudaFfiMemsetD32Valid1686Fn
  , irCudaFfiDtoDValid1686Fn
  , irCudaFfiBatchHeaderValid1686Fn
  , irCudaFfiBatchEntryValid1686Fn
  , irCudaFfiHostRegisterValid1686Fn
  , irCudaFfiVmmReserveValid1686Fn
  , irCudaFfiVmmMapValid1686Fn
  , irCudaFfiLaunchValid1686Fn
  , irCudaFfiStridedSpanValid1686Fn
  , irCudaFfiStridedTotalElems1686Fn ]

-- ============================================================================
-- 3. Formal Soundness & Disjointness Theorems (`0 sorry`, `0` custom axioms)
-- ============================================================================

theorem cuda_ffi_memset_d8_sound_1686 (env : Env)
    (hOk : evalBool env irCudaFfiMemsetD8Valid1686Expr = true)
    (hPos : 0 < env.u64Val "byte_len") :
    env.u64Val "dst_ptr" ≠ 0 ∧
    env.u64Val "dst_ptr" + env.u64Val "byte_len" ≤ u64MaxNat := by
  have h0 : Nat.min u64MaxNat 0 = 0 := by decide
  have hMax : Nat.min u64MaxNat u64MaxNat = u64MaxNat := Nat.min_self u64MaxNat
  have hNe : env.u64Val "byte_len" ≠ 0 := Nat.ne_of_gt hPos
  simp [irCudaFfiMemsetD8Valid1686Expr, evalBool, evalU64, h0, hMax, hNe] at hOk
  exact ⟨hOk.1, by omega⟩

theorem cuda_ffi_memset_d32_sound_1686 (env : Env)
    (hOk : evalBool env irCudaFfiMemsetD32Valid1686Expr = true)
    (hPos : 0 < env.u64Val "elem_count") :
    env.u64Val "dst_ptr" ≠ 0 ∧
    env.u64Val "dst_ptr" % 4 = 0 ∧
    env.u64Val "dst_ptr" + 4 * env.u64Val "elem_count" ≤ u64MaxNat := by
  have h0 : Nat.min u64MaxNat 0 = 0 := by decide
  have h4 : Nat.min u64MaxNat cudaFfiD32ElemBytes1686 = 4 := by decide
  have hMax : Nat.min u64MaxNat u64MaxNat = u64MaxNat := Nat.min_self u64MaxNat
  have hNe : env.u64Val "elem_count" ≠ 0 := Nat.ne_of_gt hPos
  simp [irCudaFfiMemsetD32Valid1686Expr, evalBool, evalU64, h0, h4, hMax, hNe] at hOk
  rcases hOk with ⟨hPtr, hAlign, hFit⟩
  exact ⟨hPtr, hAlign, by omega⟩

theorem cuda_ffi_dtod_sound_1686 (env : Env)
    (hOk : evalBool env irCudaFfiDtoDValid1686Expr = true)
    (hPos : 0 < env.u64Val "byte_len") :
    env.u64Val "dst_ptr" ≠ 0 ∧
    env.u64Val "src_ptr" ≠ 0 ∧
    env.u64Val "dst_ptr" + env.u64Val "byte_len" ≤ u64MaxNat ∧
    env.u64Val "src_ptr" + env.u64Val "byte_len" ≤ u64MaxNat ∧
    (env.u64Val "dst_ptr" + env.u64Val "byte_len" ≤ env.u64Val "src_ptr" ∨
     env.u64Val "src_ptr" + env.u64Val "byte_len" ≤ env.u64Val "dst_ptr") := by
  have h0 : Nat.min u64MaxNat 0 = 0 := by decide
  have hMax : Nat.min u64MaxNat u64MaxNat = u64MaxNat := Nat.min_self u64MaxNat
  have hNe : env.u64Val "byte_len" ≠ 0 := Nat.ne_of_gt hPos
  simp only [irCudaFfiDtoDValid1686Expr, evalBool, evalU64, satAdd64, h0, hMax, hNe,
    decide_false, Bool.false_or, Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true',
    decide_eq_false_iff_not, decide_eq_true_eq] at hOk
  rcases hOk with ⟨hD, hS, hFD, hFS, hDisj⟩
  refine ⟨hD, hS, by omega, by omega, ?_⟩
  rcases hDisj with hL | hR
  · have hL' := of_decide_eq_true hL
    simp only [Nat.min_def] at hL'
    split at hL'
    · unfold u64MaxNat at *; omega
    · exact Or.inl hL'
  · have hR' := of_decide_eq_true hR
    simp only [Nat.min_def] at hR'
    split at hR'
    · unfold u64MaxNat at *; omega
    · exact Or.inr hR'

theorem cuda_ffi_host_register_and_vmm_map_sound_1686 (env : Env) :
    (evalBool env irCudaFfiHostRegisterValid1686Expr = true →
      0 < env.u64Val "byte_len" ∧
      env.u64Val "host_ptr" ≠ 0 ∧
      env.u64Val "host_ptr" + env.u64Val "byte_len" ≤ u64MaxNat) ∧
    (evalBool env irCudaFfiVmmMapValid1686Expr = true →
      env.u64Val "va_ptr" ≠ 0 ∧
      env.u64Val "handle" ≠ 0 ∧
      4096 ≤ env.u64Val "gran_bytes" ∧
      env.u64Val "va_ptr" % env.u64Val "gran_bytes" = 0 ∧
      env.u64Val "size_bytes" % env.u64Val "gran_bytes" = 0 ∧
      env.u64Val "va_ptr" + env.u64Val "size_bytes" ≤ u64MaxNat) := by
  have h0 : Nat.min u64MaxNat 0 = 0 := by decide
  have h4k : Nat.min u64MaxNat cudaFfiMinVmmGranule1686 = 4096 := by decide
  have hMax : Nat.min u64MaxNat u64MaxNat = u64MaxNat := Nat.min_self u64MaxNat
  constructor
  · intro hH
    simp [irCudaFfiHostRegisterValid1686Expr, evalBool, evalU64, h0, hMax] at hH
    rcases hH with ⟨hL, hP, hF⟩
    exact ⟨hL, hP, by omega⟩
  · intro hV
    simp [irCudaFfiVmmMapValid1686Expr, evalBool, evalU64, h0, h4k, hMax] at hV
    rcases hV with ⟨hVa, hHa, _hSz, hGr, _hPow, hModVa, hModSz, hFit⟩
    rcases hModVa with hZ1 | hVaMod
    · omega
    · rcases hModSz with hZ2 | hSzMod
      · omega
      · exact ⟨hVa, hHa, hGr, hVaMod, hSzMod, by omega⟩

theorem cuda_ffi_launch_sound_1686 (env : Env)
    (hOk : evalBool env irCudaFfiLaunchValid1686Expr = true) :
    env.u64Val "func_ptr" ≠ 0 ∧
    1 ≤ env.u64Val "grid_x" ∧
    1 ≤ env.u64Val "grid_y" ∧ env.u64Val "grid_y" ≤ cudaFfiMaxGridYZ1686 ∧
    1 ≤ env.u64Val "grid_z" ∧ env.u64Val "grid_z" ≤ cudaFfiMaxGridYZ1686 ∧
    env.u64Val "block_x" * env.u64Val "block_y" * env.u64Val "block_z" ≤ cudaFfiMaxBlockThreads1686 ∧
    env.u64Val "smem_bytes" ≤ cudaFfiMaxSmemOptIn1686 := by
  have h0 : Nat.min u64MaxNat 0 = 0 := by decide
  have hGY : Nat.min u64MaxNat cudaFfiMaxGridYZ1686 = 65535 := by decide
  have hBT : Nat.min u64MaxNat cudaFfiMaxBlockThreads1686 = 1024 := by decide
  have hSM : Nat.min u64MaxNat cudaFfiMaxSmemOptIn1686 = 101376 := by decide
  simp only [irCudaFfiLaunchValid1686Expr, evalBool, evalU64, satMul64, h0, hGY, hBT, hSM,
    Bool.and_eq_true, Bool.not_eq_true', decide_eq_false_iff_not, decide_eq_true_eq] at hOk
  rcases hOk with ⟨hFn, hGx, hGy0, hGy1, hGz0, hGz1, hBx, hBy, hBz, hBlk, hSm⟩
  have hProd : env.u64Val "block_x" * env.u64Val "block_y" * env.u64Val "block_z" ≤ 1024 := by
    have hGeZ : u64MaxNat ≤ u64MaxNat * env.u64Val "block_z" :=
      Nat.le_mul_of_pos_right u64MaxNat hBz
    simp only [Nat.min_def] at hBlk
    split at hBlk
    · unfold u64MaxNat at *; omega
    · split at hBlk
      · unfold u64MaxNat at *; omega
      · exact hBlk
  exact ⟨hFn, hGx, hGy0, hGy1, hGz0, hGz1, hProd, hSm⟩

/-- Every active strided element `guard + r * stride + c` (`r < rows`, `c < cols`, `cols <= stride`)
    is strictly disjoint from head guard `[0, guard)`, inter-row padding `[guard + r'*stride + cols,
    guard + (r'+1)*stride)`, and tail guard `[guard + (rows-1)*stride + cols, total)`. -/
theorem cuda_ffi_strided_guard_margins_disjoint_1686
    (rows cols stride guard r c rPad padIdx : Nat)
    (hR : r < rows) (hC : c < cols) (_hStride : cols ≤ stride)
    (hRPad : rPad + 1 < rows)
    (hPadLo : guard + rPad * stride + cols ≤ padIdx)
    (hPadHi : padIdx < guard + (rPad + 1) * stride) :
    let idx := guard + r * stride + c
    guard ≤ idx ∧
    idx < guard + (rows - 1) * stride + cols ∧
    idx ≠ padIdx := by
  have hRowMono : r * stride ≤ (rows - 1) * stride := Nat.mul_le_mul_right stride (by omega)
  refine ⟨by omega, by omega, ?_⟩
  intro hEq
  by_cases hLe : r ≤ rPad
  · have hMul : r * stride ≤ rPad * stride := Nat.mul_le_mul_right stride hLe
    omega
  · have hGe : (rPad + 1) * stride ≤ r * stride := Nat.mul_le_mul_right stride (by omega)
    omega

end LeanSonic.Proofs.CudaFfiUnsafeContracts
