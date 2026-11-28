#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

void check(cudaError_t error) {
    if (error != cudaSuccess) { std::fprintf(stderr, "%s\n", cudaGetErrorString(error)); std::exit(1); }
}
void check(CUresult error) {
    if (error != CUDA_SUCCESS) {
        const char* msg = nullptr;
        cuGetErrorString(error, &msg);
        std::fprintf(stderr, "%s\n", msg);
        std::exit(1);
    }
}

constexpr int words = 128 * 2304 * 2304 / 8;
__global__ void initialize(unsigned* source) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    source[i] = i;
}

// Enumerate source addresses and recover the loader lane and stage independently.
__global__ void verify(const unsigned* source, const unsigned* packed, unsigned* errors) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int row = i / 288, k = i % 288;
    int r = row % 256;
    int sr = r / 16 * 16 + (r % 2) * 8 + (r % 16) / 2;
    int target = ((row / 256 * 36 + k / 8) * 256 + sr) * 8 + k % 8;
    if (source[i] != unsigned(i) || packed[target] != unsigned(i)) atomicAdd(errors, 1u);
}

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    check(cudaSetDevice(0));
    check(cudaFree(nullptr));
    CUmodule module;
    CUfunction pack;
    check(cuModuleLoad(&module, argv[1]));
    check(cuModuleGetFunction(&pack, module, "ink2_pack_nvfp4_gate_stages"));

    unsigned *src, *dst, *errors;
    check(cudaMalloc(&src, words * sizeof(unsigned)));
    check(cudaMalloc(&dst, words * sizeof(unsigned)));
    check(cudaMalloc(&errors, sizeof(unsigned)));
    check(cudaMemset(dst, 0xff, words * sizeof(unsigned)));
    check(cudaMemset(errors, 0, sizeof(unsigned)));
    initialize<<<words / 256, 256>>>(src);
    void* args[] = {&src, &dst};
    check(cuLaunchKernel(pack, 9 * 36, 128, 1, 512, 1, 1, 0, nullptr, args, nullptr));
    verify<<<words / 256, 256>>>(src, dst, errors);
    unsigned count;
    check(cudaMemcpy(&count, errors, sizeof(count), cudaMemcpyDeviceToHost));
    check(cudaFree(errors)); check(cudaFree(dst)); check(cudaFree(src));
    check(cuModuleUnload(module));
    std::printf("%d source words and %d packed words checked, %u mismatches\n", words, words, count);
    return count == 0 ? 0 : 3;
}
