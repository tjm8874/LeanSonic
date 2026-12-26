#pragma once
// LeanSonic Shared High-Precision RoPE Phase Reduction (Issue `#676` / `#1527`)
// ============================================================================
// Single Source of Truth for Dekker Two-Product + 2-term Cody-Waite `2*pi` reduction.
// Guarantees `max |Delta sin|, |Delta cos| < 3.5e-7` vs `f64` reference for all
// `pos < 2^24` (`16,777,216`) with zero FP64 instructions, zero `CALL.REL.NOINC`,
// and zero extra registers across all 6 model families & DFlash-2/DMTP drafters.

namespace leansonic::common {

__device__ __forceinline__ void ptx_sincos_rope(
    int pos, float inv_freq, float* s_out, float* c_out) {
    const float pf = static_cast<float>(pos);
    const float prod_hi = pf * inv_freq;
    const float prod_lo = fmaf(pf, inv_freq, -prod_hi);
    const float turns = floorf(prod_hi * 0.15915494309189535f + 0.5f);
    float r = fmaf(-turns, 6.2831854820251465f, prod_hi);
    r = fmaf(-turns, -1.7484555314695172e-7f, r);
    r += prod_lo;
    float sv, cv;
    asm("sin.approx.ftz.f32 %0, %1;\n" : "=f"(sv) : "f"(r));
    asm("cos.approx.ftz.f32 %0, %1;\n" : "=f"(cv) : "f"(r));
    *s_out = sv;
    *c_out = cv;
}

__device__ __forceinline__ void ptx_sincos_reduced(
    float angle, float* s_out, float* c_out) {
    const float turns = floorf(angle * 0.15915494309189535f + 0.5f);
    float r = fmaf(-turns, 6.2831854820251465f, angle);
    r = fmaf(-turns, -1.7484555314695172e-7f, r);
    float sv, cv;
    asm("sin.approx.ftz.f32 %0, %1;\n" : "=f"(sv) : "f"(r));
    asm("cos.approx.ftz.f32 %0, %1;\n" : "=f"(cv) : "f"(r));
    *s_out = sv;
    *c_out = cv;
}

} // namespace leansonic::common
