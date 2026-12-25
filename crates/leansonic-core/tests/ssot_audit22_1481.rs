//! Gate 3/5 Differential & Planted-Fault Red->Green Tests for Issue `#1481`
//! (Self-SSOT % Audit #22: Qwen3.8 GDN-WY / FLIST / Engram-SSD & CUDA Cluster).

use leansonic_core::generated_low_ir::{
    engram_errno_retryable_1481_ir, engram_odirect_span_valid_1481_ir,
    engram_ring_bounds_valid_1481_ir, engram_work_count_in_range_1481_ir,
    flist_block_and_bpw_valid_1481_ir, flist_idx_in_bounds_1481_ir, flist_num_blocks_1481_ir,
    q38_gdn_wy_case_active_1481_ir, q38_gdn_wy_chunk_valid_1481_ir,
};
use leansonic_core::generated_spec::{
    ENGRAM_ERRNO_EAGAIN_1481_SSOT, ENGRAM_ERRNO_EBUSY_1481_SSOT, ENGRAM_ERRNO_EINTR_1481_SSOT,
    ENGRAM_IORING_ENTER_GETEVENTS_1481_SSOT, ENGRAM_IORING_FEAT_SINGLE_MMAP_1481_SSOT,
    ENGRAM_IORING_OFF_CQ_RING_1481_SSOT, ENGRAM_IORING_OFF_SQES_1481_SSOT,
    ENGRAM_IORING_OFF_SQ_RING_1481_SSOT, ENGRAM_IORING_OP_READ_1481_SSOT,
    ENGRAM_IORING_SETUP_COOP_TASKRUN_1481_SSOT, ENGRAM_MAP_FAILED_SENTINEL_1481_SSOT,
    ENGRAM_MAP_POPULATE_1481_SSOT, ENGRAM_MAP_SHARED_1481_SSOT, ENGRAM_O_DIRECT_ALIGN_SSOT,
    ENGRAM_O_DIRECT_FLAG_AARCH64_1481_SSOT, ENGRAM_O_DIRECT_FLAG_X86_64_1481_SSOT,
    ENGRAM_POSIX_FADV_DONTNEED_1481_SSOT, ENGRAM_PROT_READ_1481_SSOT, ENGRAM_PROT_WRITE_1481_SSOT,
    ENGRAM_SYS_IO_URING_ENTER_1481_SSOT, ENGRAM_SYS_IO_URING_SETUP_1481_SSOT,
    FLIST_EMPTY_NODE_CODE_1481_SSOT, FLIST_EMPTY_NODE_PARENT_1481_SSOT,
    FLIST_INV_SQRT_128_1481_SSOT, Q38_GDN_CHUNK_64_1481_SSOT, Q38_GDN_HEAD_DIM_1481_SSOT,
    Q38_GDN_K_HEADS_1481_SSOT, Q38_GDN_STATE_ELEMS_1481_SSOT, Q38_GDN_TOTAL_V_DIM_1481_SSOT,
    Q38_GDN_V_HEADS_1481_SSOT, Q38_GDN_WY_KERNEL_COUNT_1481_SSOT, Q38_GDN_ZBA_FLOATS_1481_SSOT,
};

#[test]
fn ssot_1481_engram_linux_abi_and_guards_exact() {
    assert_eq!(ENGRAM_O_DIRECT_FLAG_AARCH64_1481_SSOT, 0x10000);
    assert_eq!(ENGRAM_O_DIRECT_FLAG_X86_64_1481_SSOT, 0x4000);
    assert_eq!(ENGRAM_POSIX_FADV_DONTNEED_1481_SSOT, 4);
    assert_eq!(ENGRAM_SYS_IO_URING_SETUP_1481_SSOT, 425);
    assert_eq!(ENGRAM_SYS_IO_URING_ENTER_1481_SSOT, 426);
    assert_eq!(ENGRAM_IORING_OP_READ_1481_SSOT, 22);
    assert_eq!(ENGRAM_IORING_ENTER_GETEVENTS_1481_SSOT, 1);
    assert_eq!(ENGRAM_IORING_OFF_SQ_RING_1481_SSOT, 0);
    assert_eq!(ENGRAM_IORING_OFF_CQ_RING_1481_SSOT, 0x0800_0000);
    assert_eq!(ENGRAM_IORING_OFF_SQES_1481_SSOT, 0x1000_0000);
    assert_eq!(ENGRAM_IORING_FEAT_SINGLE_MMAP_1481_SSOT, 1);
    assert_eq!(ENGRAM_IORING_SETUP_COOP_TASKRUN_1481_SSOT, 256);
    assert_eq!(ENGRAM_PROT_READ_1481_SSOT, 1);
    assert_eq!(ENGRAM_PROT_WRITE_1481_SSOT, 2);
    assert_eq!(ENGRAM_MAP_SHARED_1481_SSOT, 1);
    assert_eq!(ENGRAM_MAP_POPULATE_1481_SSOT, 0x8000);
    assert_eq!(ENGRAM_MAP_FAILED_SENTINEL_1481_SSOT, u64::MAX);

    // Retryable errno exactness + planted-fault rejection of EINVAL(22)/EIO(5)
    assert!(engram_errno_retryable_1481_ir(
        ENGRAM_ERRNO_EINTR_1481_SSOT as u64
    ));
    assert!(engram_errno_retryable_1481_ir(
        ENGRAM_ERRNO_EAGAIN_1481_SSOT as u64
    ));
    assert!(engram_errno_retryable_1481_ir(
        ENGRAM_ERRNO_EBUSY_1481_SSOT as u64
    ));
    assert!(!engram_errno_retryable_1481_ir(22));
    assert!(!engram_errno_retryable_1481_ir(5));

    // O_DIRECT sector alignment & EOF containment planted-fault rejections
    let a = ENGRAM_O_DIRECT_ALIGN_SSOT as u64;
    assert!(engram_odirect_span_valid_1481_ir(
        4100, 128, 4096, 4096, 16384, a
    ));
    assert!(!engram_odirect_span_valid_1481_ir(
        4100, 128, 4097, 4096, 16384, a
    )); // misaligned off
    assert!(!engram_odirect_span_valid_1481_ir(
        4100, 128, 4096, 4096, 8000, a
    )); // EOF overrun
    assert!(!engram_odirect_span_valid_1481_ir(
        4100, 128, 4096, 4096, 16384, 0
    )); // zero align

    // Ring & work-count bounds
    assert!(engram_ring_bounds_valid_1481_ir(7, 64, 16, 64));
    assert!(!engram_ring_bounds_valid_1481_ir(64, 64, 16, 64));
    assert!(!engram_ring_bounds_valid_1481_ir(7, 64, 65, 64));
    assert!(engram_work_count_in_range_1481_ir(1, 64));
    assert!(!engram_work_count_in_range_1481_ir(0, 64));
    assert!(!engram_work_count_in_range_1481_ir(65, 64));
}

#[test]
fn ssot_1481_flist_and_qwen38_gdn_wy_planted_fault_guards() {
    assert!((FLIST_INV_SQRT_128_1481_SSOT - (1.0f32 / 128.0f32.sqrt())).abs() < 1e-7);
    assert_eq!(FLIST_EMPTY_NODE_PARENT_1481_SSOT, 0);
    assert_eq!(FLIST_EMPTY_NODE_CODE_1481_SSOT, 0);

    // FLIST FWHT-128 divisibility & half-bpw [4, 12]
    assert!(flist_block_and_bpw_valid_1481_ir(2560, 6));
    assert_eq!(flist_num_blocks_1481_ir(2560), 20);
    assert!(!flist_block_and_bpw_valid_1481_ir(2561, 6)); // misaligned
    assert!(!flist_block_and_bpw_valid_1481_ir(0, 6)); // zero cols
    assert!(!flist_block_and_bpw_valid_1481_ir(2560, 3)); // below min half-bpw
    assert!(!flist_block_and_bpw_valid_1481_ir(2560, 13)); // above max half-bpw
    assert!(flist_idx_in_bounds_1481_ir(0, 1));
    assert!(!flist_idx_in_bounds_1481_ir(1, 1));

    // Qwen3.8 GDN-WY geometry & chunk-64 bounds
    assert_eq!(Q38_GDN_V_HEADS_1481_SSOT, 48);
    assert_eq!(Q38_GDN_K_HEADS_1481_SSOT, 16);
    assert_eq!(Q38_GDN_HEAD_DIM_1481_SSOT, 128);
    assert_eq!(Q38_GDN_CHUNK_64_1481_SSOT, 64);
    assert_eq!(Q38_GDN_STATE_ELEMS_1481_SSOT, 16_384);
    assert_eq!(Q38_GDN_TOTAL_V_DIM_1481_SSOT, 6_144);
    assert_eq!(Q38_GDN_ZBA_FLOATS_1481_SSOT, 6_240);
    assert_eq!(Q38_GDN_WY_KERNEL_COUNT_1481_SSOT, 40);

    assert!(q38_gdn_wy_chunk_valid_1481_ir(64, 48, 128));
    assert!(!q38_gdn_wy_chunk_valid_1481_ir(0, 48, 128));
    assert!(!q38_gdn_wy_chunk_valid_1481_ir(65, 48, 128)); // tile overflow
    assert!(!q38_gdn_wy_chunk_valid_1481_ir(64, 32, 128)); // wrong v_heads
    assert!(q38_gdn_wy_case_active_1481_ir(39, true));
    assert!(!q38_gdn_wy_case_active_1481_ir(40, true));
    assert!(!q38_gdn_wy_case_active_1481_ir(0, false));
}
