// 0190: GGML_CUDA_LAUNCH_COUNT kernel counts per graph compute.
// Alex_C.T Pascal fork, D5 category "diag". Fragment of ggml/src/ggml-cuda/ggml-cuda.cu: included there at its old position (it uses the definitions above that point), not a standalone header. Moved verbatim; docs/backend/pascal/diag.md.
// local patch 0190: GGML_CUDA_LAUNCH_COUNT=1 counts the kernels each graph compute enqueues, without a profiler. The
// kernel nodes of every captured CUDA graph chunk are counted once at capture (cudaGraphGetNodes), each later launch
// of the chunk adds that count. Computes that run without CUDA graphs (warmup, property changes) are counted as
// "direct" and contribute no kernels. Logged every GGML_CUDA_LAUNCH_COUNT_EVERY computes per device (default 1000);
// the meta backend (-sm tensor) also logs the kernels per meta graph compute (= per token at decode).
// Off by default: no work at all unless set.
// GGML_CUDA_KERNEL_REPORT=FILE (ggml/src/pascal/diag/kernel-report.h) names the kernels instead: the linker sends every launch and every
// registration of a kernel through the two functions below (--wrap, see CMakeLists.txt). A CUDA graph launches its kernels itself after the
// capture, so with graphs on each kernel is listed but the counts are those of the captures; GGML_CUDA_DISABLE_GRAPHS=1 counts all.
#if defined(GGML_CUDA_WRAP_LAUNCH)
static std::unordered_map<const void *, const char *> & Alex_C_T_kernel_names() {
    static auto * names = new std::unordered_map<const void *, const char *>;   // filled before main
    return *names;
}

extern "C" {
void __real___cudaRegisterFunction(void ** fat, const char * host, char * dev, const char * name, int limit, void * tid, void * bid, void * bdim, void * gdim, int * wsize);
void __wrap___cudaRegisterFunction(void ** fat, const char * host, char * dev, const char * name, int limit, void * tid, void * bid, void * bdim, void * gdim, int * wsize);
cudaError_t __real_cudaLaunchKernel(const void * func, dim3 grid, dim3 block, void ** args, size_t shmem, cudaStream_t stream);
cudaError_t __wrap_cudaLaunchKernel(const void * func, dim3 grid, dim3 block, void ** args, size_t shmem, cudaStream_t stream);

void __wrap___cudaRegisterFunction(void ** fat, const char * host, char * dev, const char * name, int limit, void * tid, void * bid, void * bdim, void * gdim, int * wsize) {
    if (ggml_kernel_report_on()) {
        Alex_C_T_kernel_names()[host] = name;
    }
    __real___cudaRegisterFunction(fat, host, dev, name, limit, tid, bid, bdim, gdim, wsize);
}

cudaError_t __wrap_cudaLaunchKernel(const void * func, dim3 grid, dim3 block, void ** args, size_t shmem, cudaStream_t stream) {
    if (ggml_kernel_report_on()) {
        const auto it = Alex_C_T_kernel_names().find(func);
        ggml_kernel_report_add(it == Alex_C_T_kernel_names().end() ? "unknown" : it->second);
    }
    return __real_cudaLaunchKernel(func, grid, block, args, shmem, stream);
}
}
#endif // GGML_CUDA_WRAP_LAUNCH

static bool lp0190_lc_on() {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_LAUNCH_COUNT"); return e != nullptr && atoi(e) != 0; }();
    return on;
}
static int64_t lp0190_lc_every() {
    static const int64_t n = [] { const char * e = getenv("GGML_CUDA_LAUNCH_COUNT_EVERY"); const long long v = e ? atoll(e) : 0; return (int64_t) (v > 0 ? v : 1000); }();
    return n;
}
enum { LP0190_LC_KERNELS = 0, LP0190_LC_OTHER, LP0190_LC_GRAPH_LAUNCHES, LP0190_LC_COMPUTES, LP0190_LC_DIRECT, LP0190_LC_N };
static std::atomic<uint64_t> lp0190_lc[GGML_CUDA_MAX_DEVICES][LP0190_LC_N];

static void lp0190_lc_add(int device, int what, uint64_t n) {
    lp0190_lc[device][what].fetch_add(n, std::memory_order_relaxed);
}

// exported through the registry proc address "ggml_backend_cuda_lp_launch_count": the running total of `what` on `device`
static uint64_t ggml_backend_cuda_lp_launch_count(int device, int what) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES || what < 0 || what >= LP0190_LC_N) {
        return 0;
    }
    return lp0190_lc[device][what].load(std::memory_order_relaxed);
}

static void lp0190_lc_compute_done(int device, bool direct) {
    lp0190_lc_add(device, LP0190_LC_COMPUTES, 1);
    if (direct) {
        lp0190_lc_add(device, LP0190_LC_DIRECT, 1);
    }
    static thread_local uint64_t last[GGML_CUDA_MAX_DEVICES][LP0190_LC_N] = {};
    const uint64_t c = lp0190_lc[device][LP0190_LC_COMPUTES].load(std::memory_order_relaxed);
    if (c - last[device][LP0190_LC_COMPUTES] < (uint64_t) lp0190_lc_every()) {
        return;
    }
    uint64_t d[LP0190_LC_N];
    for (int w = 0; w < LP0190_LC_N; ++w) {
        const uint64_t v = lp0190_lc[device][w].load(std::memory_order_relaxed);
        d[w] = v - last[device][w];
        last[device][w] = v;
    }
    GGML_LOG_INFO("lp0190 launch count: CUDA%d last %llu computes: %llu kernels in CUDA graphs (%.2f per compute), "
            "%llu other graph nodes, %llu graph launches, %llu direct computes (not counted)\n", device,
            (unsigned long long) d[LP0190_LC_COMPUTES], (unsigned long long) d[LP0190_LC_KERNELS],
            d[LP0190_LC_COMPUTES] ? (double) d[LP0190_LC_KERNELS] / (double) d[LP0190_LC_COMPUTES] : 0.0,
            (unsigned long long) d[LP0190_LC_OTHER], (unsigned long long) d[LP0190_LC_GRAPH_LAUNCHES],
            (unsigned long long) d[LP0190_LC_DIRECT]);
}

