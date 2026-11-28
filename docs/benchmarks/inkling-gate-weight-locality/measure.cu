#include <cuda.h>
#include <cuda_runtime.h>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

void ok(cudaError_t status) {
    if (status != cudaSuccess) { std::fprintf(stderr, "%s\n", cudaGetErrorString(status)); std::exit(1); }
}
void driver(CUresult status) {
    if (status != CUDA_SUCCESS) {
        const char* msg;
        cuGetErrorString(status, &msg);
        std::fprintf(stderr, "%s\n", msg);
        std::exit(1);
    }
}
template<class T> T* allocate(size_t count) {
    T* ptr;
    ok(cudaMalloc(&ptr, count * sizeof(T)));
    return ptr;
}
constexpr int experts = 128, width = 2304, channels = 1152, rows = 8192;
constexpr int expert_words = 2 * channels * width / 8;
constexpr int out_words = rows * channels;
__device__ unsigned mix(unsigned x) {
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    return x ^ (x >> 16);
}
// Write identical logical values in the two different global memory orders.
__global__ void prepare(unsigned* ordinary, unsigned* stage_major, bool distinct) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= experts * expert_words) return;
    int expert = i / expert_words, word = i % expert_words;
    int row = word / (width / 8), k_word = word % (width / 8);
    int physical = row % 256;
    int sr = (physical / 16) * 16 + ((physical & 1) * 8) + (physical % 16) / 2;
    int packed = (((row / 256 * 36 + k_word / 8) * 256 + sr) * 8 + k_word % 8);
    unsigned value = mix(word + (distinct ? expert * 0x83207u : 0u));
    ordinary[i] = stage_major[expert * expert_words + packed] = value;
}
__global__ void fill(unsigned* ptr, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) ptr[i] = mix(i + 17u);
}
__global__ void compare(const unsigned* ref, const unsigned* trial, unsigned* stats) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    bool valid = i < out_words;
    bool bad = valid && (ref[i] != trial[i] || (ref[i] & 0x7f800000u) == 0x7f800000u);
    if (__any_sync(0xffffffffu, bad) && (threadIdx.x & 31) == 0) atomicAdd(stats, 1u);
    bool nonzero = valid && (ref[i] & 0x7fffffffu);
    unsigned ballot = __ballot_sync(0xffffffffu, nonzero);
    if ((threadIdx.x & 31) == 0 && ballot) atomicAdd(stats + 1, __popc(ballot));
}

int main(int argc, char** argv) {
    if (argc != 4) return 2;
    enum Arm { Stock, Alias, Stage };
    ok(cudaSetDevice(0));
    ok(cudaFree(nullptr));
    CUmodule probe, release;
    driver(cuModuleLoad(&probe, argv[1]));
    driver(cuModuleLoad(&release, argv[2]));
    std::array<CUfunction, 3> kernels;
    std::string symbol = "ink2_moe_nvfp4_tc_up_situ_packed_scales";
    for (int arm = 0; arm < 3; ++arm) {
        auto name = symbol + std::array<const char*,3>{"", "_alias", "_stage"}[arm];
        driver(cuModuleGetFunction(&kernels[arm], arm == Stock ? release : probe, name.c_str()));
        driver(cuFuncSetAttribute(kernels[arm], CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 62976));
    }
    std::ifstream captures(argv[3]);
    std::vector<int> host_counts;
    for (int value; captures >> value;) host_counts.push_back(value);
    if (host_counts.size() != 176 * experts) return 3;
    for (int i = 0; i < 176; ++i) {
        int sum = 0, slots = 0;
        for (int j = 0; j < experts; ++j) {
            int n = host_counts[i * experts + j];
            if (n < 0 || n > 1024) return 3;
            sum += n; slots += (n + 127) / 128;
        }
        if (sum != rows || slots > 192) return 3;
    }
    int* counts = allocate<int>(host_counts.size());
    ok(cudaMemcpy(counts, host_counts.data(), host_counts.size() * sizeof(int), cudaMemcpyHostToDevice));
    auto weights = allocate<unsigned>(experts * expert_words);
    auto packed = allocate<unsigned>(experts * expert_words);
    constexpr int scale_words = experts * (2 * channels) * (width / 16) * 6 / 32;
    auto scales = allocate<unsigned>(scale_words + 1);
    fill<<<(scale_words + 256) / 256, 256>>>(scales, scale_words + 1);
    auto codes = allocate<unsigned>(rows * width / 4);
    fill<<<rows * width / (4 * 256), 256>>>(codes, rows * width / 4);
    auto activation_scales = allocate<unsigned>(rows * width / 32);
    ok(cudaMemset(activation_scales, 0x38, rows * width / 8));
    std::vector<float> ones(rows, 1.0f);
    float* gains = allocate<float>(rows);
    ok(cudaMemcpy(gains, ones.data(), rows * sizeof(float), cudaMemcpyHostToDevice));
    auto ref = allocate<unsigned>(out_words);
    auto trial = allocate<unsigned>(out_words);
    auto stats = allocate<unsigned>(2);
    int begin = 0, end = experts;
    auto launch = [&](int arm, int visit, unsigned* output) {
        auto w = arm == Stage ? packed : weights;
        auto routing = counts + visit * experts;
        void* args[] = {&w,&scales,&gains,&codes,&activation_scales,&gains,&routing,&counts,&counts,&begin,&end,&output};
        driver(cuLaunchKernel(kernels[arm], 9, 192, 1, 512, 1, 1, 62976, nullptr, args, nullptr));
    };
    cudaEvent_t start, stop;
    ok(cudaEventCreate(&start)); ok(cudaEventCreate(&stop));
    for (int distinct : {0,1}) {
        prepare<<<experts * expert_words / 256, 256>>>(weights, packed, distinct);
        ok(cudaDeviceSynchronize());
        for (int visit = 0; visit < 176; ++visit) {
            ok(cudaMemset(ref, 0xff, out_words * 4));
            launch(Stock, visit, ref);
            for (int arm = distinct ? Stage : Alias; arm <= Stage; ++arm) {
                ok(cudaMemset(trial, 0xff, out_words * 4));
                launch(arm, visit, trial);
                ok(cudaMemset(stats, 0, 8));
                compare<<<out_words / 256, 256>>>(ref, trial, stats);
                unsigned result[2];
                ok(cudaMemcpy(result, stats, 8, cudaMemcpyDeviceToHost));
                if (result[0] || result[1] < out_words / 4) {
                    std::fprintf(stderr, "parity failure %d %d %d %u %u\n", distinct, visit, arm, result[0], result[1]); return 4;
                }
            }
        }
        std::printf("parity %d 176 %d\n", distinct, out_words);
        // Rotate the first arm and reverse alternate rounds. One untimed pass per arm and fixture.
        std::vector<int> arms = distinct ? std::vector<int>{Stock,Stage} : std::vector<int>{Stock,Alias,Stage};
        for (int fixture = 0; fixture < 4; ++fixture) {
            for (int round = -1; round < 6; ++round) {
                for (int slot = 0; slot < int(arms.size()); ++slot) {
                    int offset = round < 0 ? slot : (round / 2 + (round % 2 ? int(arms.size()) - 1 - slot : slot));
                    int arm = arms[offset % arms.size()];
                    ok(cudaEventRecord(start));
                    for (int layer = 0; layer < 44; ++layer) launch(arm, fixture * 44 + layer, trial);
                    ok(cudaEventRecord(stop)); ok(cudaEventSynchronize(stop));
                    float ms;
                    ok(cudaEventElapsedTime(&ms, start, stop));
                    if (round >= 0) std::printf("timing %d %d %d %d %.6f\n", distinct, fixture, round, arm, ms);
                }
            }
        }
    }
}
