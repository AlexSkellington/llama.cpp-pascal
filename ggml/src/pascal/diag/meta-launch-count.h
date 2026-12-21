// 0190: GGML_CUDA_LAUNCH_COUNT kernel counts per meta graph compute.
// Alex_C.T Pascal fork, D5 category "diag". Fragment of ggml/src/ggml-backend-meta.cpp: included there at its old position (it uses the definitions above that point), not a standalone header. Moved verbatim; docs/backend/pascal/diag.md.
// local patch 0190: GGML_CUDA_LAUNCH_COUNT=1 logs the kernels each meta graph compute enqueued on each device (the kernel
// nodes of the CUDA graph chunks launched, see ggml-cuda.cu lp0190), averaged over GGML_CUDA_LAUNCH_COUNT_EVERY computes
// of the same node count (default 1000), so the decode graph (one compute per token) shows separately from the others.
// The simple backends are assumed to be CUDA devices 0..n-1 in order. AllReduce kernels are not included.
static enum ggml_status ggml_backend_meta_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    static const bool lc_on = [] { const char * e = getenv("GGML_CUDA_LAUNCH_COUNT"); return e != nullptr && atoi(e) != 0; }();
    if (!lc_on) {
        return ggml_backend_meta_graph_compute_impl(backend, cgraph);
    }
    typedef uint64_t (*lc_fn_t)(int, int);
    // ggml-base cannot link against the higher-level global backend registry.
    // Resolve the optional hook from this graph's own backend (also works with plugins).
    ggml_backend_reg_t reg = nullptr;
    if (ggml_backend_meta_n_backends(backend) > 0) {
        ggml_backend_t first = ggml_backend_meta_simple_backend(backend, 0);
        reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(first));
    }
    const lc_fn_t lc_fn = reg ? (lc_fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_lp_launch_count") : nullptr;
    static const int64_t every = [] { const char * e = getenv("GGML_CUDA_LAUNCH_COUNT_EVERY"); const long long v = e ? atoll(e) : 0; return (int64_t) (v > 0 ? v : 1000); }();
    const int n = (int) std::min<size_t>(ggml_backend_meta_n_backends(backend), 16);
    uint64_t k0[16] = {}, l0[16] = {}, d0[16] = {};
    if (lc_fn) {
        for (int j = 0; j < n; j++) {
            k0[j] = lc_fn(j, 0); // kernels
            l0[j] = lc_fn(j, 2); // CUDA graph launches
            d0[j] = lc_fn(j, 4); // computes without CUDA graphs (not counted)
        }
    }
    const ggml_status st = ggml_backend_meta_graph_compute_impl(backend, cgraph);
    if (!lc_fn) {
        return st;
    }
    struct acc { uint64_t computes = 0; uint64_t k[16] = {}; uint64_t l[16] = {}; uint64_t d[16] = {}; };
    static std::mutex mtx;
    static std::map<int, acc> by_nodes;
    std::lock_guard<std::mutex> lock(mtx);
    acc & a = by_nodes[cgraph->n_nodes];
    a.computes++;
    for (int j = 0; j < n; j++) {
        a.k[j] += lc_fn(j, 0) - k0[j];
        a.l[j] += lc_fn(j, 2) - l0[j];
        a.d[j] += lc_fn(j, 4) - d0[j];
    }
    if ((int64_t) a.computes >= every) {
        std::string line;
        char buf[160];
        for (int j = 0; j < n; j++) {
            snprintf(buf, sizeof(buf), " | dev%d: %.2f kernels, %.2f graph launches, %.3f direct subgraphs", j,
                    (double) a.k[j] / a.computes, (double) a.l[j] / a.computes, (double) a.d[j] / a.computes);
            line += buf;
        }
        GGML_LOG_INFO("lp0190 launch count: meta graph n_nodes=%d, per compute over %llu computes%s\n",
                cgraph->n_nodes, (unsigned long long) a.computes, line.c_str());
        a = acc();
    }
    return st;
}

