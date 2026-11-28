//! Fixed-history phase timings for the wide prefill work inspired by Basalt
//! (jesdga95/basalt, MIT) and Strata (Niko1221/Strata, MIT).
use leansonic_core::qwen38_gpu::Qwen38GpuEngine;
use std::{env, time::Instant};
fn main() -> Result<(), String> {
    let model = env::args().nth(1).ok_or("supply MODEL")?;
    let mut engine = Qwen38GpuEngine::load_from_dir_for_spec(model, 4164, true, false)?;
    for n in [512, 1024, 2048] {
        let ids: Vec<u32> = (0..n).map(|i| ((i * 7 + 100) % 50000) as u32).collect();
        for rep in 0..3 {
            engine.reset()?;
            let before = Instant::now();
            let (first, device_ms) = engine.prefill_tokens(&ids)?;
            let wall_ms = before.elapsed().as_secs_f64() * 1000.;
            let decode = Instant::now();
            let mut next = first;
            for id in [198, 248046, 198, 248045].into_iter().cycle().take(32) {
                next = engine.forward_greedy_token(id)?;
            }
            println!(
                "{n} {rep} {wall_ms:.6} {device_ms:.6} {:.6} {first} {next}",
                decode.elapsed().as_secs_f64() * 1000.
            );
        }
    }
    Ok(())
}
