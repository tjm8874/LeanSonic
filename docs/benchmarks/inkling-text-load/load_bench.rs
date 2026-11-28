use leansonic_core::inkling2_gpu::Inkling2GpuEngine;
use std::time::Instant;

fn main() -> Result<(), String> {
    let dir = std::env::args().nth(1).ok_or("expected model directory")?;
    let start = Instant::now();
    let _engine = Inkling2GpuEngine::load_from_dir_with_spec(dir, 2048, true, 0)?;
    println!("load_ns {}", start.elapsed().as_nanos());
    Ok(())
}
