// Compare scalar dense projections on one matrix and on a working set larger than L2.
#include <algorithm>
#include <utility>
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

static void measure(CUfunction scalar, CUfunction sweep, int rows, int cols, int batch) {
    const size_t elements = size_t(rows) * cols;
    const int slots = std::max(2, int(((256u << 20) + elements - 1) / elements));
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
    CUdeviceptr w, s, x = upload(input), y;
    const size_t scale_bytes = scales.size() * sizeof(uint16_t);
    check(cuMemAlloc(&w, slots * elements));
    check(cuMemAlloc(&s, slots * scale_bytes));
    const size_t out_size = size_t(batch) * rows;
    check(cuMemAlloc(&y, out_size * sizeof(float)));
    for (int slot = 0; slot < slots; ++slot) {
        check(cuMemcpyHtoD(w + slot * elements, codes.data(), elements));
        check(cuMemcpyHtoD(s + slot * scale_bytes, scales.data(), scale_bytes));
    }
    auto launch = [&](int arm, int slot) {
        CUdeviceptr weights = w + slot * elements, scale = s + slot * scale_bytes;
        void *args[] = {&weights, &scale, &x, &y, &rows, &cols};
        check(cuLaunchKernel(arm ? sweep : scalar, (rows + 7) / 8, batch, 1, 256, 1, 1, 0,
                             nullptr, args, nullptr));
    };
    std::vector<uint32_t> expected(out_size), actual(out_size);
    for (int arm : {0, 1}) {
        check(cuMemsetD32(y, arm ? 0x7fc00001 : 0x7fc00000, out_size));
        launch(arm, slots - 1);
        check(cuMemcpyDtoH(actual.data(), y, out_size * sizeof(float)));
        if (!arm)
            expected = actual;
        if (actual != expected) {
            std::fprintf(stderr, "Different FP32 outputs for %d x %d, batch %d\n", rows, cols, batch);
            std::exit(2);
        }
    }
    CUevent start, stop;
    check(cuEventCreate(&start, 0));
    check(cuEventCreate(&stop, 0));
    for (int matrices : {1, slots}) {
        for (int round = 0; round < 10; ++round) {
            // Alternate baseline-first and candidate-first rounds.
            for (int pos = 0; pos < 2; ++pos) {
                int arm = (round + pos) % 2;
                for (int i = 0; i < slots * 4; ++i)
                    launch(arm, i % matrices);
                check(cuEventRecord(start, nullptr));
                for (int i = 0; i < slots * 4; ++i)
                    launch(arm, i % matrices);
                check(cuEventRecord(stop, nullptr));
                check(cuEventSynchronize(stop));
                float ms;
                check(cuEventElapsedTime(&ms, start, stop));
                std::printf("%d\t%d\t%d\t%d\t%d\t%d\t%.6f\n", rows, cols, batch, matrices, round, arm,
                            ms * 1000 / (slots * 4));
            }
        }
    }
    std::fflush(stdout);
    check(cuEventDestroy(start));
    check(cuEventDestroy(stop));
    for (auto ptr : {w, s, x, y})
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
    check(cuModuleGetFunction(&scalar, base, "q38_dense_q8_gemv"));
    check(cuModuleGetFunction(&sweep, candidate, "q38_dense_q8_gemv"));
    std::puts("rows\tcols\tbatch\tmatrices\tround\tarm\tmicroseconds");
    for (const auto [rows, cols] : {std::pair{16480, 2560}, std::pair{2560, 6144},
                                    std::pair{248320, 2560}, std::pair{2560, 10240}})
        for (int batch : {1, 2})
            measure(scalar, sweep, rows, cols, batch);
}
