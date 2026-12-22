//! Real Red→Green & Exhaustive Differential Tests for Rust ⇄ CUDA/C FFI Pointer Provenance
//! and Tree Borrows Non-Aliasing Contract (`#1318`, `FfiBorrowContract.lean`).

use leansonic_core::ffi_borrow::{
    checked_host_ro_ffi_ptr, checked_host_rw_ffi_ptr, BorrowPerm, FfiProvenanceTracker,
};
use leansonic_core::generated_low_ir::{
    ffi_reborrow_allowed_1318_ir, ffi_span_valid_1318_ir, ffi_spans_non_aliasing_1318_ir,
    ffi_tree_borrow_step_1318_ir,
};
use leansonic_core::generated_spec::{
    FFI_BORROW_PERM_ACTIVE_1318_SSOT, FFI_BORROW_PERM_DISABLED_1318_SSOT,
    FFI_BORROW_PERM_FROZEN_1318_SSOT, FFI_BORROW_PERM_RESERVED_1318_SSOT,
};

#[test]
fn red_green_1318_checked_host_slice_guards_accept_valid_and_reject_overflow() {
    let ro = [1u8, 2, 3, 4];
    let (ro_ptr, ro_len) = checked_host_ro_ffi_ptr(&ro, "test_ro").expect("valid RO slice");
    assert!(!ro_ptr.is_null());
    assert_eq!(ro_len, 4);

    let mut rw = [0.0f32; 8];
    let (rw_ptr, rw_len) = checked_host_rw_ffi_ptr(&mut rw, "test_rw").expect("valid RW slice");
    assert!(!rw_ptr.is_null());
    assert_eq!(rw_len, 32);

    // Empty slices are valid even with dangling non-null sentinel pointers.
    let empty: &[u8] = &[];
    let (_, empty_len) = checked_host_ro_ffi_ptr(empty, "test_empty").expect("empty RO slice");
    assert_eq!(empty_len, 0);

    // Null non-empty span and u64-wrapping span must be rejected by Lean SSOT IR.
    assert!(!ffi_span_valid_1318_ir(0, 16));
    assert!(!ffi_span_valid_1318_ir(u64::MAX - 8, 16));
    assert!(ffi_span_valid_1318_ir(0x1000, 64));
}

#[test]
fn red_green_1318_dual_bus_clean_dma_and_reborrow_after_sync_passes() {
    let mut tracker = FfiProvenanceTracker::new();
    let tag_h2d_a = tracker.register_tag(BorrowPerm::Frozen);
    let tag_h2d_b = tracker.register_tag(BorrowPerm::Frozen);
    let tag_d2h_out = tracker.register_tag(BorrowPerm::Reserved);

    // Dual-Bus: two overlapping read-only H2D / AVX2 reads of the same weight buffer are legal,
    // alongside a disjoint mutable D2H target buffer on stream 2.
    tracker
        .begin_async_dma(tag_h2d_a, 0x10_0000, 4096, false, 1)
        .expect("RO H2D stream 1");
    tracker
        .begin_async_dma(tag_h2d_b, 0x10_0800, 4096, false, 2)
        .expect("overlapping RO AVX2 read is legal");
    tracker
        .begin_async_dma(tag_d2h_out, 0x20_0000, 4096, true, 2)
        .expect("disjoint RW D2H stream 2");
    assert_eq!(tracker.tag_perm(tag_d2h_out), Some(BorrowPerm::Active));
    assert_eq!(tracker.active_span_count(), 3);

    // Shared immutable reborrow of an in-flight read-only H2D source is legal.
    tracker
        .reborrow_host(tag_h2d_a, false)
        .expect("shared reborrow of in-flight RO source");

    // Synchronizing stream 2 retires tag_h2d_b and tag_d2h_out; post-sync mutable reborrow passes.
    assert_eq!(tracker.sync_stream(2), 2);
    tracker
        .reborrow_host(tag_d2h_out, true)
        .expect("mutable reborrow after stream sync");
    assert_eq!(tracker.sync_stream(1), 1);
    assert_eq!(tracker.active_span_count(), 0);
}

#[test]
fn red_green_1318_overlapping_mutable_alias_mutants_killed() {
    // Mutant 1: Mutable D2H overlapping an in-flight RO H2D source.
    let mut t1 = FfiProvenanceTracker::new();
    let ro = t1.register_tag(BorrowPerm::Frozen);
    let rw = t1.register_tag(BorrowPerm::Reserved);
    t1.begin_async_dma(ro, 0x40_0000, 8192, false, 1).unwrap();
    let err1 = t1
        .begin_async_dma(rw, 0x40_1000, 4096, true, 1)
        .expect_err("overlapping RW over in-flight RO must fail");
    assert!(err1.contains("aliasing violation"));
    assert_eq!(t1.tag_perm(rw), Some(BorrowPerm::Disabled));

    // Mutant 2: Two overlapping mutable D2H targets.
    let mut t2 = FfiProvenanceTracker::new();
    let rw_a = t2.register_tag(BorrowPerm::Reserved);
    let rw_b = t2.register_tag(BorrowPerm::Reserved);
    t2.begin_async_dma(rw_a, 0x50_0000, 1024, true, 1).unwrap();
    let err2 = t2
        .begin_async_dma(rw_b, 0x50_03FF, 1024, true, 2)
        .expect_err("1-byte overlapping RW/RW must fail");
    assert!(err2.contains("aliasing violation"));
    assert_eq!(t2.tag_perm(rw_b), Some(BorrowPerm::Disabled));

    // Exact touching boundary [0x50_0000, 0x50_0400) and [0x50_0400, 0x50_0800) is disjoint & legal.
    let rw_c = t2.register_tag(BorrowPerm::Reserved);
    t2.begin_async_dma(rw_c, 0x50_0400, 1024, true, 2)
        .expect("adjacent non-overlapping RW span must pass");
}

#[test]
fn red_green_1318_premature_reborrow_and_tree_borrows_ub_mutants_killed() {
    // Mutant 3: Immutable or mutable Rust reborrow before stream sync on an in-flight D2H target.
    for reborrow_mut in [false, true] {
        let mut tracker = FfiProvenanceTracker::new();
        let d2h = tracker.register_tag(BorrowPerm::Reserved);
        tracker
            .begin_async_dma(d2h, 0x80_0000, 4096, true, 3)
            .unwrap();
        let err = tracker
            .reborrow_host(d2h, reborrow_mut)
            .expect_err("reborrow of in-flight mutable D2H before sync must fail");
        assert!(err.contains("reborrow violation"));
        assert_eq!(tracker.tag_perm(d2h), Some(BorrowPerm::Disabled));
    }

    // Mutant 4: Mutable Rust reborrow before stream sync on an in-flight RO H2D source.
    let mut t_ro = FfiProvenanceTracker::new();
    let h2d = t_ro.register_tag(BorrowPerm::Reserved);
    t_ro.begin_async_dma(h2d, 0x90_0000, 4096, false, 4)
        .unwrap();
    t_ro.reborrow_host(h2d, true)
        .expect_err("mutable reborrow of in-flight RO H2D source must fail");
    assert_eq!(t_ro.tag_perm(h2d), Some(BorrowPerm::Disabled));

    // Mutant 5: Foreign read on protected active in-flight tag -> Disabled UB; unprotected -> Frozen.
    let mut t_prot = FfiProvenanceTracker::new();
    let active_tag = t_prot.register_tag(BorrowPerm::Reserved);
    t_prot
        .begin_async_dma(active_tag, 0xA0_0000, 256, true, 5)
        .unwrap();
    t_prot
        .foreign_access(active_tag, false)
        .expect_err("foreign read on protected active FFI tag must trigger Disabled UB");
    assert_eq!(t_prot.tag_perm(active_tag), Some(BorrowPerm::Disabled));

    let mut t_unprot = FfiProvenanceTracker::new();
    let tag2 = t_unprot.register_tag(BorrowPerm::Active);
    assert_eq!(
        t_unprot.foreign_access(tag2, false).unwrap(),
        BorrowPerm::Frozen
    );
    // Writing through Frozen tag must fail and transition to Disabled.
    t_unprot
        .reborrow_host(tag2, true)
        .expect_err("mutable reborrow of Frozen tag must fail");
}

#[test]
fn differential_1318_exhaustive_lean_ir_spec_parity() {
    let perms = [
        FFI_BORROW_PERM_RESERVED_1318_SSOT,
        FFI_BORROW_PERM_ACTIVE_1318_SSOT,
        FFI_BORROW_PERM_FROZEN_1318_SSOT,
        FFI_BORROW_PERM_DISABLED_1318_SSOT,
        99,
    ];
    for p in perms {
        for is_write in [false, true] {
            for is_foreign in [false, true] {
                for is_protected in [false, true] {
                    let got = ffi_tree_borrow_step_1318_ir(p, is_write, is_foreign, is_protected);
                    let expected = BorrowPerm::from_code(p)
                        .step(is_write, is_foreign, is_protected)
                        .to_code();
                    assert_eq!(got, expected);
                    if p >= FFI_BORROW_PERM_DISABLED_1318_SSOT {
                        assert_eq!(got, FFI_BORROW_PERM_DISABLED_1318_SSOT);
                    }
                    if is_foreign && is_write {
                        assert_eq!(got, FFI_BORROW_PERM_DISABLED_1318_SSOT);
                    }
                }
            }
        }
        for in_flight in [false, true] {
            for span_is_mut in [false, true] {
                for reborrow_is_mut in [false, true] {
                    let ok =
                        ffi_reborrow_allowed_1318_ir(p, in_flight, span_is_mut, reborrow_is_mut);
                    let expected_ok = p < FFI_BORROW_PERM_DISABLED_1318_SSOT
                        && !(in_flight && (span_is_mut || reborrow_is_mut))
                        && !(reborrow_is_mut && p == FFI_BORROW_PERM_FROZEN_1318_SSOT);
                    assert_eq!(ok, expected_ok);
                }
            }
        }
    }

    // Symmetry & boundary spot checks on `ffi_spans_non_aliasing_1318_ir`.
    let cases = [
        (0x1000u64, 16u64, true, 0x1010u64, 16u64, true, true),
        (0x1000, 16, true, 0x100F, 16, false, false),
        (0x1000, 16, false, 0x100F, 16, false, true),
        (0x1000, 0, true, 0x1000, 16, true, true),
        (0, 16, true, 0x2000, 16, false, false),
    ];
    for (ba, la, ma, bb, lb, mb, expect) in cases {
        assert_eq!(
            ffi_spans_non_aliasing_1318_ir(ba, la, ma, bb, lb, mb),
            expect
        );
        assert_eq!(
            ffi_spans_non_aliasing_1318_ir(bb, lb, mb, ba, la, ma),
            expect
        );
    }
}

#[test]
fn red_green_1369_same_tag_two_transfers_reborrow_order_independent() {
    // Issue #1369: registering two disjoint transfers under the same tag must aggregate
    // `in_flight` and `any_mut` across ALL active spans for that tag, independent of
    // registration order (RO->RW, RW->RO, RO->RO) across unsynced, sync-1, sync-2, and both-synced.
    let pairs = [
        ("ro_then_rw", false, true),
        ("rw_then_ro", true, false),
        ("ro_then_ro", false, false),
    ];
    let sync_schedules: &[(&str, &[u64])] = &[
        ("unsynced", &[]),
        ("sync_stream_1", &[1]),
        ("sync_stream_2", &[2]),
        ("sync_both", &[1, 2]),
    ];

    for (label, m1, m2) in pairs {
        for (sched_name, streams_to_sync) in sync_schedules {
            let mut tracker = FfiProvenanceTracker::new();
            let tag = tracker.register_tag(BorrowPerm::Reserved);
            tracker
                .begin_async_dma(tag, 4096, 64, m1, 1)
                .expect("first disjoint span");
            tracker
                .begin_async_dma(tag, 4160, 64, m2, 2)
                .expect("second disjoint span");

            for &sid in *streams_to_sync {
                tracker.sync_stream(sid);
            }

            let s1_active = !streams_to_sync.contains(&1);
            let s2_active = !streams_to_sync.contains(&2);
            let cur_perm = tracker.tag_perm(tag).unwrap().to_code();
            let expect_shared_ok = (!s1_active
                || ffi_reborrow_allowed_1318_ir(cur_perm, true, m1, false))
                && (!s2_active || ffi_reborrow_allowed_1318_ir(cur_perm, true, m2, false));

            let res = tracker.reborrow_host(tag, false);
            assert_eq!(
                res.is_ok(),
                expect_shared_ok,
                "case ({label}, {sched_name}): got {res:?}, expected ok={expect_shared_ok}"
            );
            if !expect_shared_ok {
                assert_eq!(
                    tracker.tag_perm(tag),
                    Some(BorrowPerm::Disabled),
                    "rejected in-flight reborrow must disable tag ({label}, {sched_name})"
                );
            }
        }
    }
}
