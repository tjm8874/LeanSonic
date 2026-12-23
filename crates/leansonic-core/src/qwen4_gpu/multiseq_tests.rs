use super::{append_uninit_exact_with, Qwen4GpuEngine};

#[test]
fn append_uninit_exact_edge_cases_and_fail_closed_746() {
    // 1. Zero-length append is a no-op and never invokes `write_fn`.
    let mut buf = Vec::with_capacity(8);
    buf.extend_from_slice(b"HEAD");
    let cap0 = buf.capacity();
    let mut called = false;
    append_uninit_exact_with(&mut buf, 0, |_, _| {
        called = true;
        Ok(())
    })
    .expect("zero-length append must succeed");
    assert!(!called);
    assert_eq!(buf.as_slice(), b"HEAD");
    assert_eq!(buf.capacity(), cap0);

    // 2. Checked addition overflow fails closed without mutating `buf`.
    let err_ovf = append_uninit_exact_with(&mut buf, usize::MAX, |_, _| Ok(()))
        .expect_err("overflow must fail");
    assert!(err_ovf.contains("overflow"), "unexpected err: {err_ovf}");
    assert_eq!(buf.as_slice(), b"HEAD");
    assert_eq!(buf.capacity(), cap0);

    // 3. Insufficient spare capacity fails closed without reallocating or invoking `write_fn`.
    let mut called_cap = false;
    let err_cap = append_uninit_exact_with(&mut buf, 5, |_, _| {
        called_cap = true;
        Ok(())
    })
    .expect_err("insufficient spare capacity must fail");
    assert!(!called_cap);
    assert!(
        err_cap.contains("insufficient reserved capacity"),
        "unexpected err: {err_cap}"
    );
    assert_eq!(buf.as_slice(), b"HEAD");
    assert_eq!(buf.capacity(), cap0);

    // 4. Simulated partial write + D2H error preserves old len & existing bytes (never exposes partial tail).
    let err_d2h = append_uninit_exact_with(&mut buf, 4, |ptr, n| {
        assert_eq!(n, 4);
        // Simulate partial write of first 2 bytes before CUDA returns an error.
        unsafe {
            ptr.write(0xAA);
            ptr.add(1).write(0xBB);
        }
        Err("simulated cuMemcpyDtoH error".to_string())
    })
    .expect_err("simulated D2H error must propagate");
    assert!(err_d2h.contains("simulated cuMemcpyDtoH error"));
    assert_eq!(buf.len(), 4);
    assert_eq!(buf.as_slice(), b"HEAD");
    assert_eq!(buf.capacity(), cap0);

    // 5. Full write succeeds, exposes exact bytes, and performs zero reallocations.
    append_uninit_exact_with(&mut buf, 4, |ptr, n| {
        assert_eq!(n, 4);
        unsafe {
            std::ptr::copy_nonoverlapping(b"TAIL".as_ptr(), ptr, n);
        }
        Ok(())
    })
    .expect("exact-fit append must succeed");
    assert_eq!(buf.as_slice(), b"HEADTAIL");
    assert_eq!(buf.capacity(), cap0);
}

#[test]
fn prepare_reusable_kv_buf_exact_grow_shrink_and_mismatch_812() {
    // 1. Exact fit reuses same allocation (0 realloc, cleared len == 0).
    let mut b0 = Vec::with_capacity(64 * 1024);
    b0.extend_from_slice(&[0x55; 1024]);
    let ptr0 = b0.as_ptr();
    let (out0, reused0) =
        Qwen4GpuEngine::prepare_reusable_kv_buf(Some(b0), 64 * 1024).expect("exact reuse");
    assert!(reused0);
    assert_eq!(out0.len(), 0);
    assert_eq!(out0.as_ptr(), ptr0);

    // 2. Slight growth within cap/4 (or 16 MiB) reuses & reserves exact target capacity.
    let b1 = Vec::with_capacity(64 * 1024);
    let (out1, reused1) = Qwen4GpuEngine::prepare_reusable_kv_buf(Some(b1), 64 * 1024 + 4096)
        .expect("slight grow reuse");
    assert!(reused1);
    assert_eq!(out1.len(), 0);
    assert!(out1.capacity() >= 64 * 1024 + 4096);

    // 3. Large mismatch (e.g. 64 MiB spare for 1 KiB snapshot) rejects reuse & allocates fresh.
    let b2 = Vec::with_capacity(64 * 1024 * 1024);
    let (out2, reused2) =
        Qwen4GpuEngine::prepare_reusable_kv_buf(Some(b2), 1024).expect("mismatch fresh");
    assert!(!reused2);
    assert_eq!(out2.len(), 0);
    assert_eq!(out2.capacity(), 1024);

    // 4. First capture (`None`) allocates fresh exact capacity.
    let (out3, reused3) = Qwen4GpuEngine::prepare_reusable_kv_buf(None, 2048).expect("none fresh");
    assert!(!reused3);
    assert_eq!(out3.capacity(), 2048);
}

/// Issue `#1403` Gate 5 Red->Green fail-closed boundary tests for multi-slot
/// continuous batching (`slot` bounds, `max_ctx` bounds, duplicate slot shift-safety,
/// checkpoint truncation, and CurveK bucket bounds).
#[test]
fn red_green_1403_multiseq_slot_and_max_ctx_guards() {
    use crate::generated_low_ir as low_ir;

    // 1. Invalid slot index & duplicate slot detection fail closed (zero OOB / shift UB)
    assert!(!low_ir::ms_slot_in_bounds_1115_ir(4, 4));
    assert!(low_ir::ms_slot_in_bounds_1115_ir(3, 4));
    assert!(!low_ir::ms_shared_prefix_slot_dup_1403_ir(u64::MAX, 64));
    assert!(low_ir::ms_shared_prefix_slot_dup_1403_ir(1u64 << 5, 5));
    assert!(!low_ir::ms_shared_prefix_slot_dup_1403_ir(1u64 << 5, 4));

    // 2. max_ctx boundary guards fail closed on pos == max_ctx, pos + m > max_ctx, or u64 wrap
    assert!(low_ir::ms_slot_pos_in_ctx_1403_ir(8191, 8192));
    assert!(!low_ir::ms_slot_pos_in_ctx_1403_ir(8192, 8192));
    assert!(low_ir::ms_verify_slot_window_fits_1403_ir(8184, 8, 8192));
    assert!(!low_ir::ms_verify_slot_window_fits_1403_ir(8185, 8, 8192));
    assert!(!low_ir::ms_verify_slot_window_fits_1403_ir(
        u64::MAX,
        1,
        8192
    ));
    assert!(!low_ir::ms_ckpt_restore_header_valid_1403_ir(
        1, 1, 8193, 8192
    ));
    assert!(!low_ir::ms_ckpt_restore_header_valid_1403_ir(
        2, 1, 100, 8192
    ));
    assert!(low_ir::ms_ckpt_restore_header_valid_1403_ir(
        1, 1, 8192, 8192
    ));

    // 3. Checkpoint read bounds reject overflow & truncation fail-closed
    assert!(!low_ir::ms_ckpt_read_fits_1403_ir(
        u64::MAX - 2,
        8,
        u64::MAX
    ));
    assert!(!low_ir::ms_ckpt_read_fits_1403_ir(16, 8, 23));
    assert!(low_ir::ms_ckpt_read_fits_1403_ir(16, 8, 24));

    // 4. CurveK bucket quantization always <= cap_k
    for raw_k in 0..=10u64 {
        for cap_k in 0..=10u64 {
            let b = low_ir::ms_cli_curvek_bucket_1403_ir(raw_k, cap_k);
            assert!(b <= cap_k, "bucket {b} exceeded cap_k {cap_k}");
        }
    }
}
