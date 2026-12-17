// Exact-size probes for the shared Q6 entry points and the partial expert plan.
// Build from repo root with nvcc -O3 -std=c++17 -arch=sm_120a -I kernels -I kernels/include.
// Under compute-sanitizer memcheck with --padding 65536, each kernel named
// on the command line deliberately shifts just its output by 16 bytes.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "qwen4_sm120.cu"

static void check(cudaError_t err) {
    if (err != cudaSuccess) {
        fprintf(stderr, "%s\n", cudaGetErrorString(err));
        exit(2);
    }
}
struct Buffers {
    std::vector<void *> ptrs;
    template <class T> T *zero(size_t n) {
        T *p = nullptr;
        check(cudaMalloc(&p, n * sizeof(T)));
        ptrs.push_back(p);
        check(cudaMemset(p, 0, n * sizeof(T)));
        return p;
    }
    ~Buffers() {
        for (void *p : ptrs)
            check(cudaFree(p));
    }
};
int main(int argc, char **argv) {
    int devices = 0;
    check(cudaGetDeviceCount(&devices));
    if (devices != 1 || argc > 2)
        return 2;
    const char *fault = argc == 2 ? argv[1] : "";
    bool matched = false;
    auto offset = [&](const char *name) -> int {
        if (strcmp(name, fault))
            return 0;
        matched = true;
        return 4;
    };
    for (int b : {1, 2, 3, 4, 5, 6, 7, 8, 9, 31, 32, 33}) {
        Buffers buf;
        constexpr int rows = 640, k = 2048;
        auto wi = buf.zero<unsigned char>(rows * k / 128 * 98);
        auto wo = buf.zero<unsigned char>(2048 * 4096 / 128 * 98);
        auto x = buf.zero<float>(k);
        auto q = buf.zero<int>(k / 4 * b);
        auto s = buf.zero<float>(k / 128 * b);
        auto qo = buf.zero<int>(4096 / 4 * b);
        auto so = buf.zero<float>(4096 / 128 * b);
        auto y = buf.zero<float>(rows * b);
        auto z = buf.zero<float>(2048 * b);
        if (b == 1) {
            q4_share_b1<<<rows / 32, 128>>>(wi, nullptr, nullptr, y + offset("q4_share_b1"), rows, nullptr,
                                            nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr, nullptr,
                                            0, nullptr, nullptr, nullptr, nullptr, 0, x, nullptr, nullptr, k,
                                            1, 1);
            auto dst = buf.zero<unsigned char>(rows * k);
            auto sc = buf.zero<unsigned short>(rows * k / 128);
            q4_share_unpack<<<rows * k / 8192, 256>>>(
                wi, nullptr, reinterpret_cast<unsigned short *>(wi + rows * k / 128 * 96),
                dst + offset("q4_share_unpack") * 4, sc, rows, k, k / 128, 1);
        }
        if (b <= 8) {
            q4_share_input<<<rows / 32, 128>>>(wi, nullptr, nullptr, y + offset("q4_share_input"), rows,
                                               nullptr, nullptr, nullptr, nullptr, 0, nullptr, nullptr,
                                               nullptr, nullptr, 0, nullptr, nullptr, nullptr, nullptr, 0,
                                               nullptr, q, s, k, b, 1);
            q4_share_output<<<256, 256>>>(wo, nullptr, nullptr, nullptr, qo, so,
                                          z + offset("q4_share_output"), 2048, 4096, b, 1, 0);
            int *ids = buf.zero<int>(b * 8);
            int *plan = buf.zero<int>(b * 8);
            q4_reuse_plan<<<1, 64>>>(ids, plan + offset("q4_reuse_plan"), b * 8);
            if (argc == 1) {
                std::vector<int> got(b * 8);
                check(cudaMemcpy(got.data(), plan, got.size() * sizeof(int), cudaMemcpyDeviceToHost));
                for (int i = 0; i < b * 8; ++i)
                    if (got[i] != ((i << 8) | ((i ^ 1) << 16)))
                        return 3;
            }
        } else {
            q4_share_many<<<dim3(256, (b + 7) / 8), 256>>>(wo, nullptr, nullptr, nullptr, qo, so,
                                                           z + offset("q4_share_many"), 2048, 4096, b, 1, 0);
        }
        q4_share_one<<<dim3(rows / 32, (b + 7) / 8), 128>>>(wi, nullptr, nullptr, nullptr, q, s,
                                                            y + offset("q4_share_one"), rows, k, b, 1, 0);
        check(cudaGetLastError());
        check(cudaDeviceSynchronize());
        if (matched)
            break;
    }
    return argc == 2 && !matched ? 4 : 0;
}
