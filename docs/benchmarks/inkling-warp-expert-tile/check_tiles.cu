// Compile with the nvfp4_tile_128 definition extracted from the measured kernel.
#include <cuda_runtime.h>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include "tile_helper.cuh"

static void check(cudaError_t result) {
    if (result != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(result));
        std::exit(1);
    }
}

__global__ void observe(const int32_t* counts, int4* output) {
    output[blockIdx.y * blockDim.x + threadIdx.x] = nvfp4_tile_128(counts);
}

int main() {
    using Counts = std::array<int, 128>;
    std::vector<Counts> cases(1);
    for (int expert : {0, 1, 3, 4, 31, 32, 63, 64, 95, 96, 124, 127}) {
        for (int count : {1, 127, 128, 129, 255, 256, 257, 8192}) {
            Counts c{};
            c[expert] = count;
            cases.push_back(c);
        }
    }
    std::mt19937 random(20261128);
    for (int i = 0; i < 32; ++i) {
        Counts c{};
        for (int& n : c) n = random() % 4 == 0 ? 0 : random() % 257;
        cases.push_back(c);
    }
    int* device_counts = nullptr;
    check(cudaMalloc(&device_counts, sizeof(Counts)));
    size_t tuples = 0;
    for (const Counts& c : cases) {
        std::vector<int4> expected;
        int prefix = 0;
        for (int e = 0; e < 128; ++e) {
            for (int j = 0; j < c[e]; j += 128)
                expected.push_back(make_int4(e, j, c[e], prefix + j));
            prefix += c[e];
        }
        expected.resize(expected.size() + 3, make_int4(-1, 0, 0, 0));
        std::vector<int4> got(expected.size() * 512);
        int4* device_output = nullptr;
        check(cudaMalloc(&device_output, got.size() * sizeof(int4)));
        check(cudaMemcpy(device_counts, c.data(), sizeof(c), cudaMemcpyHostToDevice));
        observe<<<dim3(1, expected.size()), 512>>>(device_counts, device_output);
        check(cudaGetLastError());
        check(cudaMemcpy(got.data(), device_output, got.size() * sizeof(int4), cudaMemcpyDeviceToHost));
        check(cudaFree(device_output));
        for (size_t i = 0; i < got.size(); ++i) {
            int4 a = got[i], b = expected[i / 512];
            if (a.x != b.x || a.y != b.y || a.z != b.z || a.w != b.w) {
                std::fprintf(stderr, "tile %zu thread %zu differs\n", i / 512, i % 512);
                return 1;
            }
        }
        tuples += got.size();
    }
    check(cudaFree(device_counts));
    std::printf("%zu distributions, %zu thread-level tile tuples matched\n", cases.size(), tuples);
}
