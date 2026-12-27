/-
  LeanSonic — Self-SSOT % Audit #26 (`#1565`): Shared Common CUDA Headers
  (`kernels/include/common/*`, `qsa_kernels_sm120.cuh`, `qwen38_mtp_sm120.cu`,
  `flist_quant_sm120.cu`) & Runtime FFI / NVMe OS-ABI Constants.

  Machine-checked Lean 4 proofs (`0 sorry`, `0 native_decide`, `0 custom axioms`):
  1. `qwen38_dmtp` (`dflash2_common.cuh`) exact divisibility, group/dyn tiling, and SMEM
     cliff invariants (`kD = kGroups * 16`, `kDyn = 4 * kGroups`, `kVocab % 64 = 0`,
     split-KV tile SMEM <= 64 KiB).
  2. `cert_head_common.cuh`, `qsa_kernels_sm120.cuh`, `qwen38_mtp_sm120.cu`, and Weyl
     PRNG multiplier constants.
  3. CUDA Driver API (`cuda_ffi.rs`) and POSIX / inotify / kqueue / madvise / FS-magic
     (`nvme_prefix_cache.rs`) ABI constant SSOT & disjointness/non-overlap theorems.
-/

namespace LeanSonic.Proofs.CommonCudaSsot1565

-- ============================================================================
-- 1. `kernels/include/common/dflash2_common.cuh` (`leansonic::qwen38_dmtp`)
-- ============================================================================

def q38DmtpD1565 : Nat := 2560
def q38DmtpBlock1565 : Nat := 8
def q38DmtpQ1565 : Nat := 4096
def q38DmtpKv1565 : Nat := 1024
def q38DmtpFf1565 : Nat := 7680
def q38DmtpGroups1565 : Nat := q38DmtpD1565 / 16
def q38DmtpDyn1565 : Nat := 4 * q38DmtpGroups1565
def q38DmtpRank1565 : Nat := 256
def q38DmtpTop1565 : Nat := 16
def q38DmtpTaps1565 : Nat := 5
def q38DmtpVocab1565 : Nat := 248320
def q38DmtpSplits1565 : Nat := 8
def q38DmtpTile1565 : Nat := 8

-- ============================================================================
-- 2. `cert_head_common.cuh`, `qsa_kernels_sm120.cuh`, `qwen38_mtp_sm120.cu`, FLIST
-- ============================================================================

def certHeadMmaScaleId1565 : Nat := 0
def q38QsaAttnSplits1565 : Nat := 66
def q38QsaRadixSmemCap1565 : Nat := 8192
def q38MtpD1565 : Nat := 2560
def q38MtpHcD1565 : Nat := 10240
def q38MtpVocab4_1565 : Nat := 248320 / 4
def q38MtpGroups32_1565 : Nat := q38MtpD1565 / 32
def flistWeylMult1565 : Nat := 0x61C88647

-- ============================================================================
-- 3. `crates/leansonic-core/src/cuda_ffi.rs` CUDA Driver & POSIX dlopen ABI
-- ============================================================================

def cuLaunchAttrClusterDim1565 : Nat := 4
def cuDevAttrClusterLaunch1565 : Nat := 120
def cuStreamCaptureStatusNone1565 : Nat := 0
def cuMemLocTypeNone1565 : Nat := 0
def cuMemLocTypeHost1565 : Nat := 2
def cuMemcpySrcOrderStream1565 : Nat := 1
def cuMemcpyFlagDefault1565 : Nat := 0
def posixRtldNow1565 : Nat := 2
def posixRtldGlobalLinux1565 : Nat := 0x100
def posixRtldGlobalMacos1565 : Nat := 0x8

-- ============================================================================
-- 4. `crates/leansonic-core/src/nvme_prefix_cache.rs` OS-ABI & Headroom SSOT
-- ============================================================================

def nvmeMadvHugepage1565 : Nat := 14
def nvmeInNonblock1565 : Nat := 2048      -- 0o4000
def nvmeInCloexec1565 : Nat := 524288     -- 0o2000000
def nvmeInMask1565 : Nat := 0x00000C0E    -- IN_MODIFY|IN_ATTRIB|IN_CLOSE_WRITE|IN_DELETE_SELF|IN_MOVE_SELF
def nvmeEvfiltVnodeNegAbs1565 : Nat := 4  -- EVFILT_VNODE = -4
def nvmeEvAdd1565 : Nat := 0x0001
def nvmeEvClear1565 : Nat := 0x0020
def nvmeNoteDelete1565 : Nat := 0x0001
def nvmeNoteWrite1565 : Nat := 0x0002
def nvmeNoteExtend1565 : Nat := 0x0004
def nvmeNoteAttrib1565 : Nat := 0x0008
def nvmeNoteRename1565 : Nat := 0x0020
def nvmeNoteRevoke1565 : Nat := 0x0040
def nvmeHostHeadroom1097_1565 : Nat := 64 * 1024 * 1024
def nvmeExt4Magic1565 : Nat := 0xEF53
def nvmeXfsMagic1565 : Nat := 0x58465342
def nvmeBtrfsMagic1565 : Nat := 0x9123683E

-- ============================================================================
-- 5. Formal Invariant Theorems (`0 sorry`, standard axioms only)
-- ============================================================================

theorem q38_dmtp_dims_exact_divisible_1565 :
    q38DmtpD1565 = q38DmtpGroups1565 * 16 ∧
    q38DmtpDyn1565 = 4 * q38DmtpGroups1565 ∧
    q38DmtpVocab1565 % 64 = 0 ∧
    q38DmtpQ1565 % 128 = 0 ∧
    q38DmtpKv1565 % 128 = 0 ∧
    q38DmtpFf1565 = 3 * q38DmtpD1565 := by
  decide

theorem q38_dmtp_and_qsa_smem_budgets_respect_sm120_cliffs_1565 :
    -- `q38_dmtp_attn_gqa4x8_split`: `s_k[8][32]` + `s_v[8][32]` float4 = 8,192 B <= 31,744 B
    2 * q38DmtpTile1565 * 32 * 16 ≤ 31744 ∧
    -- `select_top512_radix_cta`: `smem_u[8192]` u32 + `hist[256]` u32 = 33,792 B <= 65,536 B
    (q38QsaRadixSmemCap1565 + 256) * 4 ≤ 65536 ∧
    -- `q38_mtp_rmsnorm`: `kHcD = 4 * kD`, `kVocab4 * 4 = 248320`, `kGroups * 32 = kD`
    q38MtpHcD1565 = 4 * q38MtpD1565 ∧
    q38MtpVocab4_1565 * 4 = q38DmtpVocab1565 ∧
    q38MtpGroups32_1565 * 32 = q38MtpD1565 ∧
    -- `smem_x9[80 * 9]` float4 = 11,520 B <= 31,744 B
    q38MtpGroups32_1565 * 9 * 16 ≤ 31744 := by
  decide

theorem cuda_driver_abi_and_nvme_flags_disjoint_1565 :
    cuMemLocTypeNone1565 ≠ cuMemLocTypeHost1565 ∧
    cuLaunchAttrClusterDim1565 = 4 ∧
    cuDevAttrClusterLaunch1565 = 120 ∧
    nvmeInNonblock1565 &&& nvmeInCloexec1565 = 0 ∧
    nvmeEvAdd1565 &&& nvmeEvClear1565 = 0 ∧
    nvmeNoteDelete1565 + nvmeNoteWrite1565 + nvmeNoteExtend1565 +
      nvmeNoteAttrib1565 + nvmeNoteRename1565 + nvmeNoteRevoke1565 = 0x6F ∧
    nvmeHostHeadroom1097_1565 % (2 * 1024 * 1024) = 0 ∧
    nvmeExt4Magic1565 ≠ nvmeXfsMagic1565 ∧
    nvmeExt4Magic1565 ≠ nvmeBtrfsMagic1565 ∧
    nvmeXfsMagic1565 ≠ nvmeBtrfsMagic1565 := by
  decide

theorem flist_weyl_mult_is_odd_full_period_1565 :
    flistWeylMult1565 % 2 = 1 ∧ flistWeylMult1565 < 2 ^ 32 := by
  decide

end LeanSonic.Proofs.CommonCudaSsot1565
