// Standalone CUDA Driver API client. All GPU code comes from LeanSonic cubins.
#include <cuda.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>

#define CU(expr) do { CUresult r = (expr); if (r != CUDA_SUCCESS) { \
    const char *msg = nullptr; cuGetErrorString(r, &msg); \
    fprintf(stderr, "%s: %s\n", #expr, msg); exit(1); } } while (0)

static bool once;
static int sms;
static CUdeviceptr nil;
static int zero;
constexpr unsigned one = 0x3f800000, bf16ones = 0x3f803f80;
constexpr int rounds = 8, repeat = 10, warmup = 12;

struct Buffer {
    CUdeviceptr ptr;
    size_t bytes;
    explicit Buffer(size_t n, unsigned value = 0xffffffff) : bytes(n) {
        CU(cuMemAlloc(&ptr, n));
        CU(cuMemsetD32(ptr, value, n / 4));
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() { CU(cuMemFree(ptr)); }

    template<class T, class Expected>
    void check(Expected expected, double tolerance = 0) const {
        std::vector<T> data(bytes / sizeof(T));
        CU(cuMemcpyDtoH(data.data(), ptr, bytes));
        for (size_t i = 0; i < data.size(); ++i) {
            double ref = expected(i);
            if (!(std::abs(double(data[i]) - ref) <= tolerance)) {
                fprintf(stderr, "output[%zu] = %g, expected %g\n", i, double(data[i]), ref);
                exit(2);
            }
        }
    }
    void floats(float v, double tol = 0) const {
        check<float>([v](size_t) { return v; }, tol);
    }
};

struct Timer {
    CUevent start, stop;
    Timer() { CU(cuEventCreate(&start, 0)); CU(cuEventCreate(&stop, 0)); }
    ~Timer() { CU(cuEventDestroy(start)); CU(cuEventDestroy(stop)); }
    template<class F> double sample(F run, int count) {
        CU(cuEventRecord(start, nullptr));
        for (int i = 0; i < count; ++i) run();
        CU(cuEventRecord(stop, nullptr));
        CU(cuEventSynchronize(stop));
        float elapsed;
        CU(cuEventElapsedTime(&elapsed, start, stop));
        return elapsed * 1000.0 / count;
    }
};

struct Kernel {
    const char *name, *shape;
    int gx, gy, threads, dynamic;
    CUfunction f;
    void **args;
    std::function<void()> verify;
    std::vector<double> times;
    Kernel(CUmodule mod, const char *symbol, const char *dims, int x, int y, int t,
           int smem, void **params, std::function<void()> test)
        : name(symbol), shape(dims), gx(x), gy(y), threads(t), dynamic(smem),
          args(params), verify(test) {
        CU(cuModuleGetFunction(&f, mod, name));
        if (dynamic) CU(cuFuncSetAttribute(f, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, dynamic));
    }
    void run() { CU(cuLaunchKernel(f, gx, gy, 1, threads, 1, 1, dynamic, nullptr, args, nullptr)); }
    void report(const char *order, bool pressure) {
        int blocks, regs, shared, local;
        CU(cuOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, f, threads, dynamic));
        CU(cuFuncGetAttribute(&regs, CU_FUNC_ATTRIBUTE_NUM_REGS, f));
        CU(cuFuncGetAttribute(&shared, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, f));
        CU(cuFuncGetAttribute(&local, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, f));
        printf("{\"pressureBytes\":%d,\"launchesPerSample\":%d,", pressure ? 128 << 20 : 0, pressure ? 1 : repeat);
        printf("\"kernel\":\"%s\",\"shape\":%s,\"grid\":[%d,%d,1],\"threads\":%d,"
               "\"dynamicSmemBytes\":%d,\"staticSmemBytes\":%d,\"registersPerThread\":%d,"
               "\"localBytesPerThread\":%d,\"occupancyApiMaxBlocksPerSM\":%d,"
               "\"order\":\"%s\",\"samplesUs\":[", name, shape, gx, gy, threads, dynamic,
               shared, regs, local, blocks, order);
        for (size_t i = 0; i < times.size(); ++i) printf("%s%.7f", i ? "," : "", times[i]);
        puts("]}");
    }
};

// Verify each implementation independently, including tails of the output buffer.
static void measure(Kernel &a, Kernel *b = nullptr, Buffer *pollute = nullptr) {
    Timer timer;
    for (auto *k : {&a, b}) if (k) {
        fprintf(stderr, "checking %s\n", k->name);
        k->run();
        k->verify();
        if (!once) for (int i = 0; i < warmup; ++i) k->run();
    }
    if (once) return;
    for (int i = 0; i < rounds; ++i) {
        for (auto *k : {&a, b, b, &a}) if (k) {
            // The cache pressure operation precedes the start event on the same stream.
            if (pollute) CU(cuMemsetD32Async(pollute->ptr, i, pollute->bytes/4, nullptr));
            k->times.push_back(timer.sample([k] { k->run(); }, pollute ? 1 : repeat));
        }
    }
    a.report(b ? "ABBA:A" : "single", pollute != nullptr);
    if (b) b->report("ABBA:B", pollute != nullptr);
}

static void qwen38() {
    CUmodule mod;
    CU(cuModuleLoad(&mod, "qwen38.cubin"));
    {
        int rows = 16480;
        Buffer w(rows * 1280, 0x11111111), sc(rows * 160, bf16ones), bias(rows * 160, 0x3f003f00);
        Buffer x(4 * 2560 * 4, 0x3e000000), y(rows * 4), z(rows * 4);
        void *args[] = {&w.ptr, &sc.ptr, &bias.ptr, &x.ptr, &y.ptr, &rows, &zero};
        void *args2[] = {&w.ptr, &sc.ptr, &bias.ptr, &x.ptr, &z.ptr, &rows, &zero};
        Kernel a(mod, "q38_q4_gemv_2560", "[1,16480,2560]", rows/8, 1, 256, 0, args, [&]{ y.floats(480); });
        Kernel b(mod, "q38_q4_gemv_2560_r2", a.shape, rows/16, 1, 256, 0, args2, [&]{ z.floats(480); });
        measure(a, &b);
        for (int batch : {2, 4}) {
            Buffer out(rows * batch * 4);
            void *params[] = {&w.ptr, &sc.ptr, &bias.ptr, &x.ptr, &out.ptr, &rows, &batch, &zero};
            Kernel k(mod, batch == 2 ? "q38_q4_gemv_2560_b2" : "q38_q4_gemv_2560_b4",
                     batch == 2 ? "[2,16480,2560]" : "[4,16480,2560]", rows/32, 1, 512, 0,
                     params, [&]{ out.floats(480); });
            measure(k);
        }
    }
    {
        Buffer pressure(128 << 20);
        for (int rows : {4096, 8192, 16480, 32768}) {
            Buffer w(rows*1280, 0x11111111), sc(rows*160, bf16ones), bias(rows*160, 0x3f003f00);
            Buffer x(2560*4, 0x3e000000), y(rows*4), z(rows*4);
            void *args[] = {&w.ptr,&sc.ptr,&bias.ptr,&x.ptr,&y.ptr,&rows,&zero};
            void *args2[] = {&w.ptr,&sc.ptr,&bias.ptr,&x.ptr,&z.ptr,&rows,&zero};
            char dims[64];
            snprintf(dims, sizeof dims, "[1,%d,2560]", rows);
            Kernel a(mod, "q38_q4_gemv_2560", dims, rows/8,1,256,0,args,[&]{ y.floats(480); });
            Kernel b(mod, "q38_q4_gemv_2560_r2", dims, rows/16,1,256,0,args2,[&]{ z.floats(480); });
            measure(a, &b, &pressure);
        }
    }
    {
        int m = 4096, n = 4096, k = 2560, groups = k/64;
        Buffer x(m*k, 0x01010101), xs(m*groups*4, one), w(n*k, 0x01010101), ws(n*groups*4, one);
        // Scales are [K/64, M] and [K/64, N]. Using K/64 as the pitch
        // would alias adjacent groups and pass a uniform-input check.
        std::vector<float> sx(m*groups), sw(n*groups);
        for (int g = 0; g < groups; ++g) {
            for (int t = 0; t < m; ++t) sx[g*m+t] = (1 + g%2) * (1 + t%2);
            for (int r = 0; r < n; ++r) sw[g*n+r] = (1 + (g/2)%2) * (1 + 3*(r%2));
        }
        CU(cuMemcpyHtoD(xs.ptr, sx.data(), xs.bytes));
        CU(cuMemcpyHtoD(ws.ptr, sw.data(), ws.bytes));
        auto reference = [n, groups](size_t i) {
            // Per four groups, scale products sum to 1+2+2+4.
            return 64 * (groups/4) * 9 * (1 + (i/n)%2) * (1 + 3*(i%2));
        };
        Buffer y(m*n*4), z(m*n*4);
        void *args[] = {&x.ptr,&xs.ptr,&w.ptr,&ws.ptr,&y.ptr,&nil,&m,&n,&k,&n,&zero,&m,&n};
        void *args2[] = {&x.ptr,&xs.ptr,&w.ptr,&ws.ptr,&z.ptr,&nil,&m,&n,&k,&n,&zero,&m,&n};
        Kernel a(mod, "q38_prefill_i8_gemm_128", "[4096,4096,2560]", 32,32,512,52224,args,[&]{ y.check<float>(reference); });
        Kernel b(mod, "q38_prefill_i8_gemm_64x128", a.shape, 32,64,256,0,args2,[&]{ z.check<float>(reference); });
        measure(a, &b);
    }
    CU(cuModuleUnload(mod));
}

static void qwen4() {
    CUmodule mod;
    CU(cuModuleLoad(&mod, "qwen4.cubin"));
    {
        int m = 4096, n = 4096, k = 4096;
        Buffer w(n*k*2, bf16ones), x(m*k*2, bf16ones), y(m*n*4);
        void *args[] = {&w.ptr,&x.ptr,&y.ptr,&nil,&m,&n,&k,&zero};
        Kernel bf(mod, "q4_pf_bf16_gemm_tc_128x128", "[4096,4096,4096]",32,32,256,0,args,[&]{ y.floats(k); });
        measure(bf);
        Buffer wc(n*k/2, 0x22222222), ws(n*k/16, 0x38383838), wg(n*4, one), z(m*n*4);
        Buffer xc(m*k/2, 0x22222222), xs(m*k/16, 0x38383838), xg(m*4, one);
        void *params[] = {&wc.ptr,&ws.ptr,&wg.ptr,&xc.ptr,&xs.ptr,&xg.ptr,&z.ptr,&nil,&m,&k,&n,&n,&zero,&zero,&zero};
        Kernel fp(mod, "q4_pf_nvfp4_streamk_gemm", bf.shape,sms,1,256,55296,params,[&]{ z.floats(k); });
        measure(fp);
    }
    {
        int dim = 2048, size = 256 * dim * 4;
        Buffer h(4*size, one), x(size, one), gamma(dim*2, bf16ones), y(size), z(4*size), e(size);
        void *norm[] = {&x.ptr,&gamma.ptr,&y.ptr,&dim,&zero};
        void *fuse[] = {&h.ptr,&x.ptr,&z.ptr};
        void *embed[] = {&gamma.ptr,&zero,&nil,&e.ptr};
        Kernel a(mod, "q4_mtp_rmsnorm", "[256,2048]",1,256,256,0,norm,[&]{ y.floats(1, 1e-5); });
        Kernel b(mod, "q4_mtp_fuse_hc", "[256,4,2048]",8,1024,256,0,fuse,[&]{ z.floats(2); });
        Kernel c(mod, "q4_mtp_embed_f32", a.shape,8,256,256,0,embed,[&]{ e.floats(1); });
        measure(a);
        measure(b);
        measure(c);
    }
    CU(cuModuleUnload(mod));
}

static void inkling() {
    CUmodule mod;
    CU(cuModuleLoad(&mod, "inkling2.cubin"));
    int rows = 1024, cols = 2304, n = rows * cols;
    Buffer x(4*n, one), y(n), scales(n/32);
    void *args[] = {&x.ptr,&y.ptr,&scales.ptr,&cols};
    Kernel a(mod, "ink2_quant_mxfp8_b", "[1024,2304]", rows,cols/128,32,0,args,[&] {
        y.check<unsigned char>([](size_t){ return 0x78; });
        scales.check<unsigned char>([](size_t){ return 119; });
    });
    measure(a);
    Buffer v(4*n, 0x42fe0000), q(2*n), s(2*n/16*4);
    void *params[] = {&v.ptr,&q.ptr,&s.ptr,&cols};
    Kernel b(mod, "ink2_quant_q8_16_2t_b", a.shape, cols/64,rows,32,0,params,[&] {
        q.check<unsigned char>([cols](size_t i){ return (i/cols)%2 ? 0 : 127; });
        s.check<float>([cols](size_t i){ return (i/(cols/16))%2 ? 0 : 1; });
    });
    measure(b);
    CU(cuModuleUnload(mod));
}

static void copies() {
    constexpr int size = 256 << 20, pinned = 64 << 20;
    Buffer a(size, one), b(size);
    void *host;
    CU(cuMemAllocHost(&host, pinned));
    memset(host, 0x55, pinned);
    Timer timer;
    auto test = [&](const char *name, int bytes, auto run) {
        timer.sample(run, 3);
        printf("{\"copy\":\"%s\",\"bytes\":%d,\"samplesUs\":[", name, bytes);
        for (int i = 0; i < 16; ++i) printf("%s%.7f", i ? "," : "", timer.sample(run, 1));
        puts("]}");
    };
    test("D2D", size, [&]{ CU(cuMemcpyDtoDAsync(b.ptr, a.ptr, size, nullptr)); });
    b.floats(1);
    test("H2D", pinned, [&]{ CU(cuMemcpyHtoDAsync(b.ptr, host, pinned, nullptr)); });
    memset(host, 0, pinned);
    test("D2H", pinned, [&]{ CU(cuMemcpyDtoHAsync(host, b.ptr, pinned, nullptr)); });
    auto data = static_cast<unsigned char*>(host);
    if (!std::all_of(data, data + pinned, [](unsigned char v){ return v == 0x55; })) exit(2);
    CU(cuMemFreeHost(host));
}

int main(int argc, char **argv) {
    once = argc == 2 && !strcmp(argv[1], "--once");
    CU(cuInit(0));
    CUdevice dev;
    int count, api;
    CU(cuDeviceGetCount(&count));
    if (count != 1) return 3;
    CU(cuDeviceGet(&dev, 0));
    CU(cuDriverGetVersion(&api));
    auto attr = [&](CUdevice_attribute a){ int v; CU(cuDeviceGetAttribute(&v, a, dev)); return v; };
    sms = attr(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT);
    if (attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR) != 12 ||
        attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR) != 0) return 4;
    printf("{\"driverApiVersion\":%d,\"attributes\":{\"MULTIPROCESSOR_COUNT\":%d", api, sms);
#define ATTR(a) printf(",\"" #a "\":%d", attr(CU_DEVICE_ATTRIBUTE_##a))
    ATTR(COMPUTE_CAPABILITY_MAJOR);
    ATTR(COMPUTE_CAPABILITY_MINOR);
    ATTR(MEMORY_CLOCK_RATE);
    ATTR(MAX_GRID_DIM_X);
    ATTR(MAX_GRID_DIM_Y);
    ATTR(MAX_GRID_DIM_Z);
    ATTR(INTEGRATED);
    ATTR(CLUSTER_LAUNCH);
    ATTR(WARP_SIZE);
    ATTR(MAX_THREADS_PER_BLOCK);
    ATTR(MAX_THREADS_PER_MULTIPROCESSOR);
    ATTR(MAX_BLOCKS_PER_MULTIPROCESSOR);
    ATTR(MAX_REGISTERS_PER_BLOCK);
    ATTR(MAX_REGISTERS_PER_MULTIPROCESSOR);
    ATTR(MAX_SHARED_MEMORY_PER_MULTIPROCESSOR);
    ATTR(MAX_SHARED_MEMORY_PER_BLOCK);
    ATTR(MAX_SHARED_MEMORY_PER_BLOCK_OPTIN);
    ATTR(RESERVED_SHARED_MEMORY_PER_BLOCK);
    ATTR(L2_CACHE_SIZE);
    ATTR(GLOBAL_MEMORY_BUS_WIDTH);
    puts("}}");
    CUcontext ctx;
    CU(cuDevicePrimaryCtxRetain(&ctx, dev));
    CU(cuCtxSetCurrent(ctx));
    qwen38();
    qwen4();
    inkling();
    if (!once) copies();
    CU(cuDevicePrimaryCtxRelease(dev));
}
