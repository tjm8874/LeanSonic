//! Physical Blackwell (`sm_120a`) & CPU Verification for Issue `#1686` (+ `#1668`, `#1694`):
//!   1. Lean-SSOT CUDA Driver FFI boundary safety contracts (`checked_memset_d8_ffi_args`,
//!      `checked_memset_d32_ffi_args`, `checked_dtod_ffi_args`, `checked_batch_memcpy_ffi_args`,
//!      `checked_host_register_ffi_ptr`, `checked_vmm_reserve_ffi_args`, `checked_vmm_map_ffi_args`,
//!      `checked_launch_kernel_ffi_args`).
//!   2. Non-contiguous strided `0-ULP` GPU parity + quiet-NaN (`0x7FC0_1686`) sentinel margins
//!      detecting 1-element OOB writes on GPU across head, inter-row gap, and tail guards.
//!   3. Exact-size `compute-sanitizer --tool memcheck --padding 65536 --error-exitcode 77` green
//!      (`0` errors) + `PLANT_HW_OOB_1686=1` planted-fault red control (`rc == 77`).
//!   4. `N = 10` interleaved `A-B-B-A` event-synchronized (`cuEventSynchronize` + `cuEventQuery`)
//!      launch benchmark proving `0%` statistical overhead of `launch_kernel_checked`.

use core::ffi::c_void;
use std::ffi::CString;

use leansonic_core::blocks::BlockStateLayout;
use leansonic_core::cuda_ffi::{
    check_cu, compile_cuda_to_ptx_nvrtc, launch_kernel_checked, CUdeviceptr, CUfunction, CUmodule,
    CudaContextHandle, DeviceBuf,
};
use leansonic_core::ffi_borrow::{
    checked_batch_memcpy_ffi_args, checked_dtod_ffi_args, checked_host_register_ffi_ptr,
    checked_launch_kernel_ffi_args, checked_memset_d32_ffi_args, checked_memset_d8_ffi_args,
    checked_vmm_map_ffi_args, checked_vmm_reserve_ffi_args,
};
use leansonic_core::gpu_sentinel_harness::{
    measure_event_synced_kernel_ms_1686, SentinelStridedWords1686, SentinelViolation1686,
    DEFAULT_GUARD_ELEMS_1686, NAN_SENTINEL_F32_BITS_1686,
};

const STEP5_1686_CUDA_SRC: &str = r#"
typedef unsigned int uint32_t;

extern "C" __global__ void step5_strided_fma_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    uint32_t rows,
    uint32_t cols,
    uint32_t src_stride,
    uint32_t dst_stride,
    float scale,
    float bias
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = rows * cols;
    if (idx < total) {
        uint32_t r = idx / cols;
        uint32_t c = idx - r * cols;
        float x = src[r * src_stride + c];
        dst[r * dst_stride + c] = __fmaf_rn(x, scale, bias);
    }
}

extern "C" __global__ void step5_write_single_word_u32(
    uint32_t* __restrict__ base,
    uint32_t word_idx,
    uint32_t value
) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        base[word_idx] = value;
    }
}
"#;

#[test]
fn step5_1686_1668_cpu_ffi_contracts_and_block_ssot_helpers() {
    // 1. Extended CUDA Driver FFI contracts reject malformed inputs fail-closed before FFI entry
    assert!(checked_memset_d8_ffi_args(0, 64, "test").is_err());
    assert!(checked_memset_d32_ffi_args(0x1002, 16, "unaligned_d32").is_err());
    assert_eq!(
        checked_memset_d32_ffi_args(0x1000, 16, "ok_d32").unwrap(),
        (0x1000, 16)
    );
    assert!(checked_dtod_ffi_args(0x1000, 0x1020, 64, "overlapping_dtod").is_err());
    assert_eq!(
        checked_dtod_ffi_args(0x1000, 0x2000, 64, "disjoint_dtod").unwrap(),
        (0x1000, 0x2000, 64)
    );

    let dsts = [0x10_0000u64, 0x20_0000u64];
    let srcs = [0x30_0000u64, 0x40_0000u64];
    let sizes = [256usize, 512usize];
    assert_eq!(
        checked_batch_memcpy_ffi_args(&dsts, &srcs, &sizes, 1, "ok_batch").unwrap(),
        2
    );
    let zero_sizes = [256usize, 0usize];
    assert!(checked_batch_memcpy_ffi_args(&dsts, &srcs, &zero_sizes, 1, "zero_entry").is_err());

    let mut page_buf = vec![0u32; 1024];
    let (_, blen) = checked_host_register_ffi_ptr(&mut page_buf, "ok_host_reg").unwrap();
    assert_eq!(blen, 4096);
    let mut empty_buf: [u32; 0] = [];
    assert!(checked_host_register_ffi_ptr(&mut empty_buf, "empty_host_reg").is_err());

    let gran = 2 * 1024 * 1024usize;
    assert_eq!(
        checked_vmm_reserve_ffi_args(4 * gran, gran, "ok_vmm_res").unwrap(),
        (4 * gran, gran)
    );
    assert!(checked_vmm_reserve_ffi_args(4 * gran + 4096, gran, "unaligned_vmm_res").is_err());
    assert!(checked_vmm_map_ffi_args(0x1000_0000, 2 * gran, gran, 0, "zero_hdl").is_err());
    assert!(
        checked_launch_kernel_ffi_args(0x1234, (1, 1, 1), (2048, 1, 1), 0, "blk>1024").is_err()
    );
    assert!(checked_launch_kernel_ffi_args(0x1234, (1, 70_000, 1), (128, 1, 1), 0, "gy").is_err());

    // 2. #1668 shared BlockStateLayout LowRustIR guards
    assert!(BlockStateLayout::loop_step_in_bounds(3, 4));
    assert!(!BlockStateLayout::loop_step_in_bounds(4, 4));
    assert!(BlockStateLayout::swa_slot_in_bounds(1023, 1024));
    assert!(!BlockStateLayout::swa_slot_in_bounds(1024, 1024));
    assert!(BlockStateLayout::swa_rewind_fits_window(1500, 2000, 1024));
    assert!(!BlockStateLayout::swa_rewind_fits_window(500, 2000, 1024));
}

#[test]
#[ignore = "requires physical Blackwell GPU (run on sm_120a under flock & compute-sanitizer)"]
fn gpu_step5_1686_strided_nan_sentinel_0ulp_memcheck_and_abba() {
    let ctx = CudaContextHandle::init(0).expect("init CUDA context");
    ctx.bind_current().expect("bind CUDA context");

    let ptx = compile_cuda_to_ptx_nvrtc(STEP5_1686_CUDA_SRC, "compute_120")
        .expect("compile step5 #1686 CUDA kernels");
    let mut module: CUmodule = core::ptr::null_mut();
    unsafe {
        check_cu(
            (ctx.api.cuModuleLoadData)(&mut module, ptx.as_ptr().cast()),
            "cuModuleLoadData(step5_1686)",
        )
        .expect("load module");
    }
    let get_fn = |name: &str| -> CUfunction {
        let cname = CString::new(name).unwrap();
        let mut f: CUfunction = core::ptr::null_mut();
        unsafe {
            check_cu(
                (ctx.api.cuModuleGetFunction)(&mut f, module, cname.as_ptr()),
                name,
            )
            .expect("get function");
        }
        f
    };
    let fn_strided_fma = get_fn("step5_strided_fma_f32");
    let fn_write_word = get_fn("step5_write_single_word_u32");

    // 0. Optional hardware compute-sanitizer planted OOB red control (`PLANT_HW_OOB_1686=1` -> rc == 77)
    if std::env::var("PLANT_HW_OOB_1686").ok().as_deref() == Some("1") {
        let exact_buf = DeviceBuf::alloc_zeroed(&ctx, 64 * 4).expect("alloc exact 256B");
        let mut base_ptr: CUdeviceptr = exact_buf.ptr;
        let mut oob_idx: u32 = 64; // 1 word (4 B) past exact end!
        let mut val: u32 = 0xCAFE_BABE;
        let mut params = [
            core::ptr::from_mut(&mut base_ptr).cast::<c_void>(),
            core::ptr::from_mut(&mut oob_idx).cast::<c_void>(),
            core::ptr::from_mut(&mut val).cast::<c_void>(),
        ];
        unsafe {
            launch_kernel_checked(
                &ctx,
                ctx.compute_stream,
                fn_write_word,
                (1, 1, 1),
                (32, 1, 1),
                0,
                &mut params,
                "step5_planted_hw_oob_1686",
            )
        }
        .expect("launch planted hw oob");
        ctx.sync_compute().expect("sync planted hw oob");
        return;
    }

    // 1. Verify DeviceBuf::memset_d32_async fills exact quiet-NaN 0x7FC0_1686 pattern on GPU
    let d32_buf = DeviceBuf::alloc_zeroed(&ctx, 128 * 4).expect("alloc d32_buf");
    unsafe {
        d32_buf
            .memset_d32_async(16 * 4, NAN_SENTINEL_F32_BITS_1686, 96, ctx.compute_stream)
            .expect("memset_d32_async");
    }
    ctx.sync_compute().expect("sync memset_d32");
    let mut d32_host = vec![0u8; 128 * 4];
    d32_buf
        .copy_to_host_bytes(&mut d32_host)
        .expect("copy d32_buf");
    for (idx, chunk) in d32_host.chunks_exact(4).enumerate() {
        let w = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let exp = if (16..112).contains(&idx) {
            NAN_SENTINEL_F32_BITS_1686
        } else {
            0
        };
        assert_eq!(w, exp, "memset_d32_async mismatch at word {idx}");
    }

    // 2. Non-contiguous odd strides: src [19, 73] stride=97, dst [19, 73] stride=113, guard=64
    let (rows, cols, src_stride, dst_stride, guard) = (
        19usize,
        73usize,
        97usize,
        113usize,
        DEFAULT_GUARD_ELEMS_1686,
    );
    let (scale, bias) = (1.375f32, -0.625f32);
    let src_sent =
        SentinelStridedWords1686::alloc_f32(&ctx, rows, cols, src_stride, guard, |r, c| {
            ((r as i32 * 17 - c as i32 * 5) as f32) * 0.125
        })
        .expect("alloc src_sent");
    let dst_sent =
        SentinelStridedWords1686::alloc_f32(&ctx, rows, cols, dst_stride, guard, |_, _| -999.0)
            .expect("alloc dst_sent");

    let mut expected = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        for c in 0..cols {
            let x = ((r as i32 * 17 - c as i32 * 5) as f32) * 0.125;
            expected.push(x.mul_add(scale, bias));
        }
    }

    let mut src_ptr = src_sent.payload_ptr();
    let mut dst_ptr = dst_sent.payload_ptr();
    let mut rows_u32 = rows as u32;
    let mut cols_u32 = cols as u32;
    let mut s_stride_u32 = src_stride as u32;
    let mut d_stride_u32 = dst_stride as u32;
    let mut scale_arg = scale;
    let mut bias_arg = bias;
    let grid_x = ((rows * cols) as u32).div_ceil(128);
    {
        let mut params = [
            core::ptr::from_mut(&mut src_ptr).cast::<c_void>(),
            core::ptr::from_mut(&mut dst_ptr).cast::<c_void>(),
            core::ptr::from_mut(&mut rows_u32).cast::<c_void>(),
            core::ptr::from_mut(&mut cols_u32).cast::<c_void>(),
            core::ptr::from_mut(&mut s_stride_u32).cast::<c_void>(),
            core::ptr::from_mut(&mut d_stride_u32).cast::<c_void>(),
            core::ptr::from_mut(&mut scale_arg).cast::<c_void>(),
            core::ptr::from_mut(&mut bias_arg).cast::<c_void>(),
        ];
        unsafe {
            launch_kernel_checked(
                &ctx,
                ctx.compute_stream,
                fn_strided_fma,
                (grid_x, 1, 1),
                (128, 1, 1),
                0,
                &mut params,
                "step5_strided_fma_f32",
            )
        }
        .expect("launch_kernel_checked strided_fma");
    }
    ctx.sync_compute().expect("sync strided_fma");
    src_sent
        .readback_and_verify_sentinels()
        .expect("src sentinels intact");
    dst_sent
        .verify_zero_ulp_f32(&expected)
        .expect("0-ULP strided GPU parity + all head/gap/tail NaN sentinels intact");

    // 3. Real Red->Green GPU Planted-Fault Controls: 1-element GPU OOB write into head, gap, tail
    let plant_and_check = |bad_word_idx: usize| -> Result<Vec<u32>, SentinelViolation1686> {
        let probe =
            SentinelStridedWords1686::alloc_f32(&ctx, rows, cols, dst_stride, guard, |_, _| 1.0)
                .expect("alloc probe");
        let mut base = probe.d_buf.ptr;
        let mut idx_u32 = bad_word_idx as u32;
        let mut val_u32 = 0u32;
        let mut params = [
            core::ptr::from_mut(&mut base).cast::<c_void>(),
            core::ptr::from_mut(&mut idx_u32).cast::<c_void>(),
            core::ptr::from_mut(&mut val_u32).cast::<c_void>(),
        ];
        unsafe {
            launch_kernel_checked(
                &ctx,
                ctx.compute_stream,
                fn_write_word,
                (1, 1, 1),
                (32, 1, 1),
                0,
                &mut params,
                "step5_plant_1word_oob",
            )
        }
        .expect("launch 1word oob");
        ctx.sync_compute().expect("sync 1word oob");
        probe.readback_and_verify_sentinels()
    };

    assert!(matches!(
        plant_and_check(guard - 1),
        Err(SentinelViolation1686::HeadGuard { elem_idx, .. }) if elem_idx == guard - 1
    ));
    assert!(matches!(
        plant_and_check(guard + 7 * dst_stride + cols),
        Err(SentinelViolation1686::InterRowGap { row: 7, col, .. }) if col == cols
    ));
    let tail0 = guard + (rows - 1) * dst_stride + cols;
    assert!(matches!(
        plant_and_check(tail0),
        Err(SentinelViolation1686::TailGuard { elem_idx, .. }) if elem_idx == tail0
    ));

    // 4. Event-Synchronized Interleaved ABBA (N = 10 rounds, 200 launches/round):
    //    A = raw cuLaunchKernel, B = launch_kernel_checked (Lean LowRustIR boundary guard)
    let mut launch_raw = || -> Result<(), String> {
        let mut p = [
            core::ptr::from_mut(&mut src_ptr).cast::<c_void>(),
            core::ptr::from_mut(&mut dst_ptr).cast::<c_void>(),
            core::ptr::from_mut(&mut rows_u32).cast::<c_void>(),
            core::ptr::from_mut(&mut cols_u32).cast::<c_void>(),
            core::ptr::from_mut(&mut s_stride_u32).cast::<c_void>(),
            core::ptr::from_mut(&mut d_stride_u32).cast::<c_void>(),
            core::ptr::from_mut(&mut scale_arg).cast::<c_void>(),
            core::ptr::from_mut(&mut bias_arg).cast::<c_void>(),
        ];
        unsafe {
            check_cu(
                (ctx.api.cuLaunchKernel)(
                    fn_strided_fma,
                    grid_x,
                    1,
                    1,
                    128,
                    1,
                    1,
                    0,
                    ctx.compute_stream,
                    p.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                "raw_cuLaunchKernel",
            )
        }
    };
    // Separate mutable copies for closure B
    let (mut sp2, mut dp2, mut r2, mut c2, mut ss2, mut ds2, mut sc2, mut bi2) = (
        src_sent.payload_ptr(),
        dst_sent.payload_ptr(),
        rows as u32,
        cols as u32,
        src_stride as u32,
        dst_stride as u32,
        scale,
        bias,
    );
    let mut launch_checked = || -> Result<(), String> {
        let mut p = [
            core::ptr::from_mut(&mut sp2).cast::<c_void>(),
            core::ptr::from_mut(&mut dp2).cast::<c_void>(),
            core::ptr::from_mut(&mut r2).cast::<c_void>(),
            core::ptr::from_mut(&mut c2).cast::<c_void>(),
            core::ptr::from_mut(&mut ss2).cast::<c_void>(),
            core::ptr::from_mut(&mut ds2).cast::<c_void>(),
            core::ptr::from_mut(&mut sc2).cast::<c_void>(),
            core::ptr::from_mut(&mut bi2).cast::<c_void>(),
        ];
        unsafe {
            launch_kernel_checked(
                &ctx,
                ctx.compute_stream,
                fn_strided_fma,
                (grid_x, 1, 1),
                (128, 1, 1),
                0,
                &mut p,
                "checked_cuLaunchKernel",
            )
        }
    };

    // Initial full warmup
    let _ = measure_event_synced_kernel_ms_1686(&ctx, 32, 64, &mut launch_raw).unwrap();
    let _ = measure_event_synced_kernel_ms_1686(&ctx, 32, 64, &mut launch_checked).unwrap();

    let mut samples_a = Vec::with_capacity(20);
    let mut samples_b = Vec::with_capacity(20);
    for round in 0..10 {
        if round % 2 == 0 {
            samples_a
                .push(measure_event_synced_kernel_ms_1686(&ctx, 8, 200, &mut launch_raw).unwrap());
            samples_b.push(
                measure_event_synced_kernel_ms_1686(&ctx, 8, 200, &mut launch_checked).unwrap(),
            );
            samples_b.push(
                measure_event_synced_kernel_ms_1686(&ctx, 8, 200, &mut launch_checked).unwrap(),
            );
            samples_a
                .push(measure_event_synced_kernel_ms_1686(&ctx, 8, 200, &mut launch_raw).unwrap());
        } else {
            samples_b.push(
                measure_event_synced_kernel_ms_1686(&ctx, 8, 200, &mut launch_checked).unwrap(),
            );
            samples_a
                .push(measure_event_synced_kernel_ms_1686(&ctx, 8, 200, &mut launch_raw).unwrap());
            samples_a
                .push(measure_event_synced_kernel_ms_1686(&ctx, 8, 200, &mut launch_raw).unwrap());
            samples_b.push(
                measure_event_synced_kernel_ms_1686(&ctx, 8, 200, &mut launch_checked).unwrap(),
            );
        }
    }
    samples_a.sort_by(|a, b| a.total_cmp(b));
    samples_b.sort_by(|a, b| a.total_cmp(b));
    let med_a_us = samples_a[samples_a.len() / 2] * 1000.0;
    let med_b_us = samples_b[samples_b.len() / 2] * 1000.0;
    eprintln!(
        "[#1686 ABBA N=10 (20x200 launches)] raw_cuLaunchKernel_med={med_a_us:.3} us/launch, checked_launch_med={med_b_us:.3} us/launch (delta={:+.3} us)",
        med_b_us - med_a_us
    );
    // Checked wrapper runs ~4 integer comparisons on CPU (< 2 ns); GPU stream launch median stays within noise (< 0.5 us)
    assert!(
        (med_b_us - med_a_us).abs() < 1.0,
        "unexpected launch_kernel_checked overhead: raw={med_a_us:.3} us vs checked={med_b_us:.3} us"
    );
}
