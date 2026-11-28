#include <cuda.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <vector>

static void check(CUresult result) {
    if (result == CUDA_SUCCESS) return;
    const char* message = nullptr;
    cuGetErrorString(result, &message);
    std::fprintf(stderr, "%s\n", message);
    std::exit(1);
}

struct Buffer {
    CUdeviceptr ptr;
    explicit Buffer(const std::vector<int>& src) {
        check(cuMemAlloc(&ptr, src.size() * sizeof(int)));
        check(cuMemcpyHtoD(ptr, src.data(), src.size() * sizeof(int)));
    }
    ~Buffer() { check(cuMemFree(ptr)); }
    Buffer(const Buffer&) = delete;
};

static bool equals(const Buffer& buffer, const std::vector<int>& expected) {
    std::vector<int> actual(expected.size());
    check(cuMemcpyDtoH(actual.data(), buffer.ptr, actual.size() * sizeof(int)));
    return actual == expected;
}

int main(int argc, char** argv) {
    if (argc != 2 || cudaSetDevice(0) != cudaSuccess || cudaFree(nullptr) != cudaSuccess) return 2;
    CUmodule module;
    CUfunction gather;
    check(cuModuleLoad(&module, argv[1]));
    check(cuModuleGetFunction(&gather, module, "ink2_gather_nvfp4_sorted_tiles_b"));
    const int sentinel = -123456;
    int descriptors = 0;
    int checked_rows = 0;
    for (int n : {0,1,63,64,127,128,129,255,256,257,1024}) {
        std::vector<int> counts(128);
        for (int expert : {1, 3, 32, 65, 96, 127}) counts[expert] = n;
        const int rows = std::accumulate(counts.begin(), counts.end(), 0);
        const int blocks = (rows + 127) / 128 + 128;
        const int stride_code = 576, stride_scales = 72;
        const int inputs = std::max(1, n);
        std::vector<int> codes(inputs * stride_code), scales(inputs * stride_scales), gains(inputs);
        std::iota(codes.begin(), codes.end(), 41);
        std::iota(scales.begin(), scales.end(), 17);
        for (int i=0; i<inputs; ++i) gains[i] = 0x3f000000 + i;
        std::vector<int> ids(std::max(1,(n + 63) / 64 * 128 * 64), 0);
        std::vector<int> tiles = counts;
        tiles.resize(128 + 4 * blocks + 4, sentinel);
        std::vector<int> codes_out(rows * stride_code + 4, sentinel);
        std::vector<int> scales_out(rows * stride_scales + 4, sentinel);
        std::vector<int> gains_out(rows + 4, sentinel);
        Buffer dc(codes), ds(scales), dg(gains), dt(tiles), oc(codes_out), os(scales_out), og(gains_out);
        int prefix = 0, tile = 0;
        for (int e = 0; e < 128; ++e) {
            for (int j = 0; j < counts[e]; ++j) {
                const int token = (j * 31 + e) % inputs;
                ids[(j / 64 * 128 + e) * 64 + j % 64] = token;
                std::copy_n(codes.begin() + token*stride_code, stride_code, codes_out.begin() + (prefix+j)*stride_code);
                std::copy_n(scales.begin() + token*stride_scales, stride_scales, scales_out.begin() + (prefix+j)*stride_scales);
                gains_out[prefix+j] = gains[token];
                if (j % 128 == 0) {
                    const std::array<int,4> descriptor = {e, j, counts[e], prefix+j};
                    std::copy(descriptor.begin(), descriptor.end(), tiles.begin()+128 + 4*tile++);
                }
            }
            prefix += counts[e];
        }
        for (; tile < blocks; ++tile) {
            const std::array<int,4> idle = {-1,0,0,0};
            std::copy(idle.begin(), idle.end(), tiles.begin()+128 + 4*tile);
        }
        Buffer map(ids);
        void* args[] = {&dc.ptr,&ds.ptr,&dg.ptr,&dt.ptr,&map.ptr,&oc.ptr,&os.ptr,&og.ptr};
        check(cuLaunchKernel(gather,1,blocks,1,256,1,1,0,nullptr,args,nullptr));
        if (!equals(dt,tiles) || !equals(oc,codes_out) || !equals(os,scales_out) || !equals(og,gains_out)) return 3;
        descriptors += blocks;
        checked_rows += rows;
    }
    check(cuModuleUnload(module));
    std::printf("11 distributions, %d descriptors, %d gathered rows, all guards matched\n",descriptors,checked_rows);
}
