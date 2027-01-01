//! `leansonic-fitq2` — Standalone Zero-Dependency FITQ 2.0 (`0.50–6.00 bpw` + `8-bit`) Runtime.
//!
//! Implements the open FITQ 2.0 container & trellis weight specification (`CC BY 4.0`,
//! `https://github.com/Morrowmake/fitq/blob/main/FORMAT.md`) with:
//! - Zero external crate dependencies (`std` only) and zero reverse dependency on `leansonic-core`.
//! - Standalone Lean 4 `BitVec` / arithmetic proofs in `formal/Fitq2Invariants.lean`.
//! - Streaming shard-by-shard `safetensors` + `fitq_manifest.json` loader (`256 B` / `16 KiB`
//!   alignment checks, trailing pad-bit refusal, layout-invariant `weights_sha256` verification).
//! - CPU exact reference decoder (`15` `fq0p5..fq6` trellis codes + `plain8` + `int8row` +
//!   `exact` / `block_float`, Sylvester Hadamard `RHT`, normative Block-128 `A8` ties-to-even).
//! - Embeddable CUDA C++ kernels (`kernels/fitq2_sm120.cu`) for `M = 1` (`__dp4a`) and
//!   `M = 2..64` (`mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` / `__dp4a`) with `0` LUTs,
//!   `0` byte global loads (`0 LDG.E.U8/S8`), `STACK: 0`, and `0-ULP` integer & FP32 parity.

pub mod device_abi;
pub mod format;
pub mod json;
pub mod runtime;

/// Raw NVRTC / `nvcc`-compatible CUDA C++ source for FITQ 2.0 `RHT + A8` & `dp4a / IMMA` kernels.
/// Lean theorem: fitq2_code_words_even_vec4_1738
pub const FITQ2_CUDA_KERNEL_SOURCE: &str = include_str!("../kernels/fitq2_sm120.cu");

pub use device_abi::{Fitq2CudaBackend, Fitq2DeviceBuffer, Fitq2DevicePtr, Fitq2Stream};
pub use format::{
    check_ring_pad_bits, decode_ring_q, decode_tile_q, fitq2_code_by_id, fitq2_code_by_name,
    fwht_inplace_f64, quantize_a8_block128_ties_even, transpose_tiles_input_to_row_major,
    unrotate_matrix_f32, Fitq2Checkpoint, Fitq2Code, Fitq2CodeFamily, Fitq2TensorKind,
    Fitq2TensorRecord, FITQ2_A8_BLOCK_SIZE, FITQ2_ALIGN_BYTES, FITQ2_CODES, FITQ2_K0, FITQ2_K1,
    FITQ2_SHARD_ALIGN_BYTES, FITQ2_TILE_DIM,
};
pub use runtime::{
    fitq2_mt32_mode_1741, select_imma_tile_and_kernel_1741, set_fitq2_mt32_mode_1741,
    Fitq2GpuGroup, Fitq2GpuMatrix, Fitq2Scratch,
};
