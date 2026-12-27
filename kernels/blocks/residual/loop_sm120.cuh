#pragma once
// LeanSonic Verified Model-Block CUDA Header — Recurrent Loop Residual (`loop`, `#1529` Milestone B)
// Shared Blackwell (`sm_120a`/`sm_121a`) physical-layer / loop-iteration mapping for
// `Dory2.0-4B` (`14` Prologue + `24` Loop Body x `K=4` + `14` Epilogue) and looped MoEs.

#include "include/leansonic_verified.cuh"
#include "include/common/warp_pdl.cuh"

namespace leansonic::blocks::residual::loop {

/// Maps an effective depth index `eff_layer` to its physical weight layer index.
__device__ __forceinline__ int loop_phys_layer(
    int eff_layer, int prologue_layers, int body_layers, int num_loops) {
    const int loop_total = body_layers * num_loops;
    if (eff_layer < prologue_layers) {
        return eff_layer;
    }
    if (eff_layer < prologue_layers + loop_total) {
        return prologue_layers + ((eff_layer - prologue_layers) % body_layers);
    }
    return prologue_layers + body_layers + (eff_layer - (prologue_layers + loop_total));
}

} // namespace leansonic::blocks::residual::loop
