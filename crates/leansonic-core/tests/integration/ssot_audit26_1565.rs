//! Issue `#1565` (Self-SSOT % Audit #26): Gate 2/3/5 Verification for `kernels/include/common/*`,
//! `flist` CUDA Weyl constant, `cuda_ffi.rs` CUDA Driver/POSIX ABI constants, and
//! `nvme_prefix_cache.rs` POSIX/inotify/kqueue/madvise/headroom/FS-magic constants.

use leansonic_core::common_cuda::inline_common_cuda;
use leansonic_core::generated_spec::{
    CU_DEV_ATTR_CLUSTER_LAUNCH_1565_SSOT, CU_LAUNCH_ATTR_CLUSTER_DIM_1565_SSOT,
    CU_MEMCPY_FLAG_DEFAULT_1565_SSOT, CU_MEMCPY_SRC_ORDER_STREAM_1565_SSOT,
    CU_MEM_LOC_TYPE_HOST_1565_SSOT, CU_MEM_LOC_TYPE_NONE_1565_SSOT,
    CU_STREAM_CAPTURE_STATUS_NONE_1565_SSOT, FLIST_WEYL_MULT_SSOT, NVME_BTRFS_MAGIC_1565_SSOT,
    NVME_EVFILT_VNODE_1565_SSOT, NVME_EV_ADD_1565_SSOT, NVME_EV_CLEAR_1565_SSOT,
    NVME_EXT4_MAGIC_1565_SSOT, NVME_HOST_HEADROOM_1097_1565_SSOT, NVME_IN_CLOEXEC_1565_SSOT,
    NVME_IN_MASK_1565_SSOT, NVME_IN_NONBLOCK_1565_SSOT, NVME_MADV_HUGEPAGE_1565_SSOT,
    NVME_NOTE_ATTRIB_1565_SSOT, NVME_NOTE_DELETE_1565_SSOT, NVME_NOTE_EXTEND_1565_SSOT,
    NVME_NOTE_RENAME_1565_SSOT, NVME_NOTE_REVOKE_1565_SSOT, NVME_NOTE_WRITE_1565_SSOT,
    NVME_XFS_MAGIC_1565_SSOT, POSIX_RTLD_GLOBAL_LINUX_1565_SSOT, POSIX_RTLD_GLOBAL_MACOS_1565_SSOT,
    POSIX_RTLD_NOW_1565_SSOT,
};

#[test]
fn ssot_1565_abi_and_os_constants_exact() {
    assert_eq!(FLIST_WEYL_MULT_SSOT, 0x61C8_8647);

    // CUDA Driver / POSIX dlopen ABI
    assert_eq!(CU_LAUNCH_ATTR_CLUSTER_DIM_1565_SSOT, 4);
    assert_eq!(CU_DEV_ATTR_CLUSTER_LAUNCH_1565_SSOT, 120);
    assert_eq!(CU_STREAM_CAPTURE_STATUS_NONE_1565_SSOT, 0);
    assert_eq!(CU_MEM_LOC_TYPE_NONE_1565_SSOT, 0);
    assert_eq!(CU_MEM_LOC_TYPE_HOST_1565_SSOT, 2);
    assert_eq!(CU_MEMCPY_SRC_ORDER_STREAM_1565_SSOT, 1);
    assert_eq!(CU_MEMCPY_FLAG_DEFAULT_1565_SSOT, 0);
    assert_eq!(POSIX_RTLD_NOW_1565_SSOT, 0x2);
    assert_eq!(POSIX_RTLD_GLOBAL_LINUX_1565_SSOT, 0x100);
    assert_eq!(POSIX_RTLD_GLOBAL_MACOS_1565_SSOT, 0x8);

    // NVMe OS boundary constants
    assert_eq!(NVME_MADV_HUGEPAGE_1565_SSOT, 14);
    assert_eq!(NVME_IN_NONBLOCK_1565_SSOT, 0x0000_0800);
    assert_eq!(NVME_IN_CLOEXEC_1565_SSOT, 0x0008_0000);
    assert_eq!(NVME_IN_MASK_1565_SSOT, 0x0C0E);
    assert_eq!(NVME_EVFILT_VNODE_1565_SSOT, -4);
    assert_eq!(NVME_EV_ADD_1565_SSOT, 0x0001);
    assert_eq!(NVME_EV_CLEAR_1565_SSOT, 0x0020);
    let note_all = NVME_NOTE_DELETE_1565_SSOT
        | NVME_NOTE_WRITE_1565_SSOT
        | NVME_NOTE_EXTEND_1565_SSOT
        | NVME_NOTE_ATTRIB_1565_SSOT
        | NVME_NOTE_RENAME_1565_SSOT
        | NVME_NOTE_REVOKE_1565_SSOT;
    assert_eq!(note_all, 0x6F);
    assert_eq!(NVME_HOST_HEADROOM_1097_1565_SSOT, 64 * 1024 * 1024);
    assert_eq!(NVME_EXT4_MAGIC_1565_SSOT, 0xEF53);
    assert_eq!(NVME_XFS_MAGIC_1565_SSOT, 0x5846_5342);
    assert_eq!(NVME_BTRFS_MAGIC_1565_SSOT, 0x9123_683E);
}

#[test]
fn ssot_1565_nvrtc_inline_common_cuda_resolves_verified_cuh_in_flist_and_common_headers() {
    let flist_quant = inline_common_cuda(include_str!("../../../../kernels/flist_quant_sm120.cu"));
    assert!(
        flist_quant.contains("kFlistWeylMult1565"),
        "flist_quant_sm120.cu must reference Lean SSOT kFlistWeylMult1565"
    );
    assert!(
        flist_quant.contains("namespace leansonic::verified"),
        "inline_common_cuda must inline leansonic_verified.cuh into flist_quant_sm120.cu"
    );
    assert!(
        !flist_quant.contains("#include \"include/leansonic_verified.cuh\""),
        "no unresolved leansonic_verified.cuh include may remain after inline_common_cuda"
    );

    let inkling2_flist =
        inline_common_cuda(include_str!("../../../../kernels/inkling2_flist_sm120.cu"));
    assert!(inkling2_flist.contains("kFlistWeylMult1565"));
    assert!(inkling2_flist.contains("namespace leansonic::verified"));
    assert!(!inkling2_flist.contains("#include \"include/leansonic_verified.cuh\""));

    let dflash2 = inline_common_cuda(include_str!(
        "../../../../kernels/include/common/dflash2_common.cuh"
    ));
    assert!(dflash2.contains("kQ38DmtpD1565"));
    assert!(dflash2.contains("kQ38DmtpVocab1565"));
    assert!(
        !dflash2.contains("static constexpr int kD = 2560;"),
        "hardcoded qwen38_dmtp kD = 2560 must not exist"
    );

    let cert_head = inline_common_cuda(include_str!(
        "../../../../kernels/include/common/cert_head_common.cuh"
    ));
    assert!(cert_head.contains("kCertHeadMmaScaleId1565"));
    assert!(
        !cert_head.contains("static constexpr int kMaxSuspects = 16384;"),
        "hardcoded RTC fallback kMaxSuspects = 16384 must be replaced by Lean SSOT"
    );
}
