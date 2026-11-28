// Compare both readers on identical stage-major words with exact-size allocations.
#include <cuda.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static void check(cudaError_t error) {
    if (error != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(error));
        std::exit(1);
    }
}

static void check(CUresult error) {
    if (error != CUDA_SUCCESS) {
        const char* message;
        cuGetErrorString(error, &message);
        std::fprintf(stderr, "%s\n", message);
        std::exit(1);
    }
}

template<class T>
static T* upload(const std::vector<T>& values) {
    T* result;
    const size_t bytes = values.size() * sizeof(T);
    check(cudaMalloc(&result, bytes));
    check(cudaMemcpy(result, values.data(), bytes, cudaMemcpyHostToDevice));
    return result;
}

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    check(cudaSetDevice(0));
    check(cudaFree(nullptr));
    constexpr int rows = 2 * 2304;  // Two experts, each with 1,152 gate/up pairs.
    std::mt19937 rng(721);
    std::vector<unsigned> weights(rows * 288), scales(rows * 36 * 3 / 4 + 1), activations(576);
    for (auto* v : { &weights, &scales, &activations })
        std::generate(v->begin(), v->end(), [&]() { return rng(); });
    // Keep every 6-bit scale in the finite, nonsaturating part of the format.
    for (auto& word : scales) word &= 0x030c30c3u;
    auto w = upload(weights);
    auto s = upload(scales);
    auto a = upload(std::vector<float>{0.25f, 0.75f});
    auto x = upload(activations);
    auto xs = upload(std::vector<float>(144, 0.02f));
    auto ids = upload(std::vector<int>{0, 1, 0, 1, 1, 0, 1, 0});
    std::vector<unsigned> codes(8 * 288), ref_codes;
    std::vector<float> output_scales(8 * 72), ref_scales;
    auto oq = upload(codes);
    auto os = upload(output_scales);
    void* args[] = {&w, &s, &a, &x, &xs, &ids, &oq, &os};
    for (int i = 1; i <= 2; ++i) {
        CUmodule module;
        CUfunction kernel;
        check(cuModuleLoad(&module, argv[i]));
        check(cuModuleGetFunction(&kernel, module, "ink2_moe_nvfp4_dp4a_up_stage_q8_packed_scales"));
        // Different sentinels also catch skipped output stores.
        check(cudaMemset(oq, i, codes.size() * sizeof(unsigned)));
        check(cudaMemset(os, i, output_scales.size() * sizeof(float)));
        check(cuLaunchKernel(kernel, 72, 8, 1, 512, 1, 1, 0, nullptr, args, nullptr));
        check(cudaMemcpy(codes.data(), oq, codes.size() * sizeof(unsigned), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(output_scales.data(), os, output_scales.size() * sizeof(float), cudaMemcpyDeviceToHost));
        check(cuModuleUnload(module));
        if (i == 1) {
            ref_codes = codes;
            ref_scales = output_scales;
        }
    }
    const bool valid = ref_codes == codes &&
        std::memcmp(ref_scales.data(), output_scales.data(), ref_scales.size() * sizeof(float)) == 0 &&
        std::all_of(output_scales.begin(), output_scales.end(), [](float v) { return std::isfinite(v); }) &&
        std::any_of(output_scales.begin(), output_scales.end(), [](float v) { return v > 0; });
    for (void* p : std::vector<void*>{w,s,a,x,xs,ids,oq,os}) check(cudaFree(p));
    std::printf("%zu packed outputs and %zu group scales: %s\n", codes.size(), output_scales.size(), valid ? "match" : "mismatch");
    return valid ? 0 : 1;
}
