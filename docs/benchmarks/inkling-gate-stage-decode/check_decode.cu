#include <cuda.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

void check(cudaError_t e) {
    if (e != cudaSuccess) { std::fprintf(stderr,"%s\n",cudaGetErrorString(e)); std::exit(1); }
}
void check(CUresult e) {
    if (e != CUDA_SUCCESS) { const char* msg; cuGetErrorString(e,&msg); std::fprintf(stderr,"%s\n",msg); std::exit(1); }
}
template<class T> T* allocate(int n) {
    T* ptr; check(cudaMalloc(&ptr, size_t(n) * sizeof(T))); return ptr;
}
__global__ void fill(unsigned* dst, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        unsigned x = i + 17;
        x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu;
        dst[i] = x ^ (x >> 16);
    }
}
int main(int argc, char** argv) {
    if (argc != 2) return 2;
    check(cudaSetDevice(0)); check(cudaFree(nullptr));
    CUmodule mod;
    check(cuModuleLoad(&mod,argv[1]));
    CUfunction pack, kernel[2];
    check(cuModuleGetFunction(&pack,mod,"ink2_pack_nvfp4_gate_stages"));
    check(cuModuleGetFunction(&kernel[0],mod,"ink2_moe_nvfp4_dp4a_up_half_q8_packed_scales"));
    check(cuModuleGetFunction(&kernel[1],mod,"ink2_moe_nvfp4_dp4a_up_stage_q8_packed_scales"));
    constexpr int words = 128 * 2304 * 2304 / 8;
    constexpr int scale_words = 128 * 2304 * 144 * 6 / 32 + 1;
    constexpr int codes = 8 * 288, scales = 8 * 72, sets = 64;
    auto orig = allocate<unsigned>(words), stage = allocate<unsigned>(words);
    auto ws = allocate<unsigned>(scale_words), x = allocate<unsigned>(576);
    auto floats = allocate<float>(144);
    std::array<float,144> host_gain; host_gain.fill(1.f);
    check(cudaMemcpy(floats,host_gain.data(),144*4,cudaMemcpyHostToDevice));
    fill<<<words/256,256>>>(orig, words);
    fill<<<(scale_words+255)/256,256>>>(ws,scale_words);
    fill<<<3,256>>>(x,576);
    void* pack_args[] = {&orig,&stage};
    check(cuLaunchKernel(pack,324,128,1,512,1,1,0,nullptr,pack_args,nullptr));
    std::mt19937 rng(4102);
    std::array<int,128> perm; std::iota(perm.begin(),perm.end(),0);
    std::vector<int> host_sel(sets*8);
    for (int i=0;i<sets;++i) {
        std::shuffle(perm.begin(),perm.end(),rng);
        std::copy_n(perm.begin(),8,host_sel.begin()+8*i);
    }
    auto ids = allocate<int>(sets*8);
    check(cudaMemcpy(ids,host_sel.data(),sets*8*sizeof(int),cudaMemcpyHostToDevice));
    auto out = allocate<unsigned>(codes+scales);
    auto out_sc = out+codes;
    auto launch = [&](int arm,int set) {
        auto w = arm ? stage : orig;
        auto selected = ids + set * 8;
        void* args[] = {&w,&ws,&floats,&x,&floats,&selected,&out,&out_sc};
        check(cuLaunchKernel(kernel[arm],72,8,1,512,1,1,0,nullptr,args,nullptr));
    };
    for (int set=0; set<sets; ++set) {
        std::array<std::array<unsigned,codes+scales>,2> values;
        for (int arm=0;arm<2;++arm) {
            // Distinct sentinels catch unwritten output even if both kernels omit a slot.
            check(cudaMemset(out,arm?0xff:0,(codes+scales)*4));
            launch(arm,set);
            check(cudaMemcpy(values[arm].data(),out,(codes+scales)*4,cudaMemcpyDeviceToHost));
        }
        if (values[0] != values[1]) return 3;
        std::array<float,scales> actual;
        check(cudaMemcpy(actual.data(),out_sc,scales*4,cudaMemcpyDeviceToHost));
        for (float val : actual) if (!std::isfinite(val) || val<=0) return 4;
    }
    std::printf("matched %d packed output words and %d finite scales\n",sets*codes,sets*scales);
    cudaEvent_t begin,end; check(cudaEventCreate(&begin)); check(cudaEventCreate(&end));
    for (int round=-1;round<6;++round) {
        for (int slot=0;slot<4;++slot) {
            int arm = (slot==1 || slot==2) ^ (round>0 && round%2);
            check(cudaEventRecord(begin));
            for (int set=0;set<sets;++set) launch(arm,set);
            check(cudaEventRecord(end)); check(cudaEventSynchronize(end));
            float ms;check(cudaEventElapsedTime(&ms,begin,end));
            if (round>=0) std::printf("round %d %d %d %.6f\n",round,slot,arm,ms);
        }
    }
}
