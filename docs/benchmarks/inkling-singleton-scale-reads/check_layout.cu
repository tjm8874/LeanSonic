// Compare both loader conversions to a bytewise CPU transpose across tile boundaries.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

static void check(cudaError_t r) {
    if (r != cudaSuccess) { std::fprintf(stderr,"%s\n", cudaGetErrorString(r)); std::exit(1); }
}
static void check(CUresult r) {
    if (r != CUDA_SUCCESS) {
        const char* msg; cuGetErrorString(r, &msg); std::fprintf(stderr,"%s\n", msg); std::exit(1);
    }
}

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    check(cudaSetDevice(0));
    check(cudaFree(nullptr));
    constexpr unsigned rows = 512, stages = 36, n = rows * stages;
    std::mt19937 rng(719);
    std::vector<unsigned char> source(3*n+4);
    for (auto& v : source) v = static_cast<unsigned char>(rng());
    unsigned char* input;
    check(cudaMalloc(&input, source.size()));
    check(cudaMemcpy(input, source.data(), source.size(), cudaMemcpyHostToDevice));
    for (int expanded = 0; expanded <= 1; ++expanded) {
        const size_t size = expanded ? 4*n : 3*n;
        std::vector<unsigned char> expected(size), actual(size);
        for (unsigned row = 0; row < rows; ++row) {
            const unsigned local = row % 256;
            const unsigned physical = (local / 16)*16 + (local % 2)*8 + (local % 16)/2;
            for (unsigned stage = 0; stage < stages; ++stage) {
                const unsigned dest = ((row/256)*stages + stage)*256 + physical;
                const auto* record = source.data() + (row*stages + stage)*3;
                if (expanded) {
                    const unsigned bits = record[0] | (record[1]<<8) | (record[2]<<16);
                    for (int i = 0; i < 4; ++i)
                        expected[4*dest+i] = 64 + ((bits >> (6*i)) & 63);
                } else {
                    for (int i = 0; i < 3; ++i) expected[3*dest+i] = record[i];
                }
            }
        }
        unsigned char* output;
        check(cudaMalloc(&output,size));
        check(cudaMemset(output, 0xab, size));
        CUmodule module;
        CUfunction kernel;
        check(cuModuleLoad(&module,argv[1+expanded]));
        check(cuModuleGetFunction(&kernel,module, expanded ?
            "ink2_pack_gate_decode_scale_words" : "ink2_pack_gate_decode_scales"));
        void* args[] = {&input,&output};
        check(cuLaunchKernel(kernel,n/(4*256),1,1,256,1,1,0,nullptr,args,nullptr));
        check(cudaMemcpy(actual.data(),output,size,cudaMemcpyDeviceToHost));
        if (actual != expected) return 1;
        std::printf("%s: %zu bytes match across %u records\n", expanded?"aligned":"packed",size,n);
        check(cuModuleUnload(module));
        check(cudaFree(output));
    }
    check(cudaFree(input));
    return 0;
}
