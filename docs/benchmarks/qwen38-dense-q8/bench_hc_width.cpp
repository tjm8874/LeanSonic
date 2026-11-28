// Sweep warp rows per CTA with either one resident matrix or 64 rotating matrices.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cuda.h>
#include <random>
#include <vector>

static void check(CUresult status) {
    if (status == CUDA_SUCCESS)
        return;
    const char *text = nullptr;
    cuGetErrorString(status, &text);
    std::fprintf(stderr, "CUDA error %d: %s\n", status, text);
    std::exit(1);
}

template <class T> static CUdeviceptr upload(const std::vector<T> &values) {
    CUdeviceptr ptr;
    check(cuMemAlloc(&ptr, values.size() * sizeof(T)));
    check(cuMemcpyHtoD(ptr, values.data(), values.size() * sizeof(T)));
    return ptr;
}

static void measure(CUfunction scalar, CUfunction sweep, int rows, int batch) {
    constexpr int cols = 10240, slots = 64;
    const size_t elements = size_t(rows) * cols;
    std::mt19937 rng(131);
    std::vector<uint32_t> codes(elements / 4);
    std::vector<uint16_t> scales(elements / 32);
    std::vector<float> input(size_t(batch) * cols);
    for (auto &value : codes)
        value = rng();
    for (auto &value : scales)
        value = 0x3800 + rng() % 1024;
    for (auto &value : input)
        value = float(int(rng() % 2049) - 1024) / 1024;
    CUdeviceptr w, s, x = upload(input), y, j;
    const size_t scale_bytes = scales.size() * sizeof(uint16_t);
    check(cuMemAlloc(&w, slots * elements));
    check(cuMemAlloc(&s, slots * scale_bytes));
    check(cuMemAlloc(&y, batch * 320 * sizeof(float)));
    check(cuMemAlloc(&j, batch * 4 * sizeof(float)));
    for (int slot = 0; slot < slots; ++slot) {
        check(cuMemcpyHtoD(w + slot * elements, codes.data(), elements));
        check(cuMemcpyHtoD(s + slot * scale_bytes, scales.data(), scale_bytes));
    }
    // Zero denotes the unchanged baseline cubin at eight warps per CTA.
    auto launch = [&](int arm, int slot) {
        unsigned warps = arm ? unsigned(arm) : 8;
        CUdeviceptr weights = w + slot * elements, scale = s + slot * scale_bytes;
        void *args[] = {&weights, &scale, &x, &y, &j, &rows};
        check(cuLaunchKernel(arm ? sweep : scalar, (rows + warps - 1) / warps, batch, 1, 32 * warps,
                             1, 1, 0, nullptr, args, nullptr));
    };
    std::array<int, 5> arms{0, 1, 2, 4, 8};
    std::vector<uint32_t> expected, actual(batch * 324);
    for (int arm : arms) {
        check(cuMemsetD32(y, 0x7fc00000, batch * 320));
        check(cuMemsetD32(j, 0x7fc00000, batch * 4));
        launch(arm, 0);
        check(cuMemcpyDtoH(actual.data(), y, batch * 320 * 4));
        check(cuMemcpyDtoH(actual.data() + batch * 320, j, batch * 4 * 4));
        if (!arm)
            expected = actual;
        if (actual != expected) {
            std::fprintf(stderr, "Mismatch rows=%d batch=%d warps=%d\n", rows, batch, arm);
            std::exit(2);
        }
    }
    CUevent start, stop;
    check(cuEventCreate(&start, 0));
    check(cuEventCreate(&stop, 0));
    for (int matrices : {1, slots}) {
        for (int round = 0; round < 10; ++round) {
            // Each arm occupies each position twice, including reversed order.
            for (int pos = 0; pos < 5; ++pos) {
                int arm = arms[(round % 5 + (round < 5 ? pos : 4 - pos)) % 5];
                for (int i = 0; i < slots; ++i)
                    launch(arm, i % matrices);
                check(cuEventRecord(start, nullptr));
                for (int i = 0; i < slots; ++i)
                    launch(arm, i % matrices);
                check(cuEventRecord(stop, nullptr));
                check(cuEventSynchronize(stop));
                float ms;
                check(cuEventElapsedTime(&ms, start, stop));
                std::printf("%d\t%d\t%d\t%d\t%d\t%.6f\n", rows, batch, matrices, round, arm,
                            ms * 1000 / slots);
            }
        }
    }
    std::fflush(stdout);
    check(cuEventDestroy(start));
    check(cuEventDestroy(stop));
    for (auto ptr : {w, s, x, y, j})
        check(cuMemFree(ptr));
}

int main(int argc, char **argv) {
    if (argc != 3)
        return 2;
    check(cuInit(0));
    CUdevice device;
    CUcontext context;
    check(cuDeviceGet(&device, 0));
    check(cuDevicePrimaryCtxRetain(&context, device));
    check(cuCtxSetCurrent(context));
    CUmodule base, candidate;
    check(cuModuleLoad(&base, argv[1]));
    check(cuModuleLoad(&candidate, argv[2]));
    CUfunction scalar, sweep;
    check(cuModuleGetFunction(&scalar, base, "q38_hc_q8_down_inject"));
    check(cuModuleGetFunction(&sweep, candidate, "q38_hc_q8_down_inject"));
    std::puts("rows\tbatch\tmatrices\tround\twarps\tmicroseconds");
    for (int rows : {320, 324})
        for (int batch : {1, 2, 3, 4, 8, 32})
            measure(scalar, sweep, rows, batch);
}
