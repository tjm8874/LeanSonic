//! Minimal device-agnostic raw CUDA pointer and kernel launch ABI for `leansonic-fitq2`.
//!
//! Keeps `leansonic-fitq2` 100% independent of `leansonic-core` and external crates so the crate
//! can be extracted via `git subtree split` and used with any CUDA Driver / Runtime wrapper.

use core::ffi::c_void;

/// Raw 64-bit CUDA device virtual address (`CUdeviceptr`).
pub type Fitq2DevicePtr = u64;

/// Opaque CUDA stream pointer (`CUstream`).
pub type Fitq2Stream = *mut c_void;

/// Opaque owned device buffer handle supplied by the host engine.
pub trait Fitq2DeviceBuffer: Send + Sync {
    /// Base device virtual address (`CUdeviceptr`).
    fn device_ptr(&self) -> Fitq2DevicePtr;
    /// Allocated byte capacity.
    fn byte_len(&self) -> usize;
}

/// Minimal CUDA execution backend implemented by the embedding inference engine.
pub trait Fitq2CudaBackend {
    type Buffer: Fitq2DeviceBuffer;

    /// Allocates and uploads `bytes` into device VRAM.
    fn upload_bytes(&self, bytes: &[u8]) -> Result<Self::Buffer, String>;

    /// Allocates `byte_len` zero-initialized bytes in device VRAM.
    fn alloc_zeroed(&self, byte_len: usize) -> Result<Self::Buffer, String>;

    /// Copies `dst.len()` bytes from `src` (`CUdeviceptr`) back to host memory synchronously.
    fn download_bytes(&self, src: Fitq2DevicePtr, dst: &mut [u8]) -> Result<(), String>;

    /// Launches one compiled kernel from [`crate::FITQ2_CUDA_KERNEL_SOURCE`] by symbol `name`.
    #[allow(clippy::too_many_arguments)]
    fn launch_fitq2_kernel(
        &self,
        stream: Fitq2Stream,
        name: &str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared_mem_bytes: u32,
        args: &mut [*mut c_void],
    ) -> Result<(), String>;
}
