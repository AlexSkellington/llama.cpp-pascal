// Alex_C.T 0219: one CUDA graph per device and token under tensor split (meta side).
// Alex_C.T Pascal fork, D5 category "meta". Fragment of ggml/src/ggml-backend-meta.cpp, included after meta-launch.h.
// GGML_META_ALEX_C_T_TOKEN_GRAPH=1 (off by default) runs decode-sized graphs of two GPUs on the per-device launch threads of
// 0170b (as GGML_META_LP170=3 does), and when every subgraph of both devices would replay its CUDA graph unchanged, each
// device thread captures its whole sequence (subgraphs and AllReduce halves) once and then launches it as one CUDA graph per
// token. The CUDA part is ggml/src/ggml-cuda/pascal/meta/alex-c-t-token-graph.cuh. docs/backend/pascal/meta.md.
namespace Alex_C_T_tg {
static bool on() {
    static const bool v = [] { const char * e = getenv("GGML_META_ALEX_C_T_TOKEN_GRAPH"); return PASCAL_ON("0219", e != nullptr && atoi(e) != 0); }();
    return v;
}

typedef int  (*prepare_fn_t)(ggml_backend_t, ggml_cgraph **, int);
typedef void (*launch_fn_t)(ggml_backend_t);
typedef void (*begin_fn_t)(ggml_backend_t);
typedef bool (*end_fn_t)(ggml_backend_t);

struct fns {
    prepare_fn_t prepare = nullptr;
    launch_fn_t  launch  = nullptr;
    begin_fn_t   begin   = nullptr;
    end_fn_t     end     = nullptr;
    bool ok() const { return prepare && launch && begin && end; }
};

static fns get(ggml_backend_t backend) {
    static const fns f = [backend] {
        fns r;
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
        r.prepare = (prepare_fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_alex_c_t_tg_prepare");
        r.launch  = (launch_fn_t)  ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_alex_c_t_tg_launch");
        r.begin   = (begin_fn_t)   ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_alex_c_t_tg_capture_begin");
        r.end     = (end_fn_t)     ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_alex_c_t_tg_capture_end");
        return r;
    }();
    return f;
}
// GGML_META_ALEX_C_T_TOKEN_GRAPH_EVERY (default 1000): decode-sized meta graph computes between two lines of
// counts, grouped by the number of subgraphs (the main model and the draft model have different counts).
// st0, st1: the prepare results of the two devices (0 launch, 1 capture, 2..5 a fallback reason), -1: not tried.
static void count(int n_sub, int st0, int st1, bool capture_failed) {
    struct row { uint64_t calls = 0, launched = 0, captured = 0, failed = 0, not_tried = 0, fb[4] = {0, 0, 0, 0}; };
    static std::mutex m;
    std::lock_guard<std::mutex> lock(m);
    static std::map<int, row> rows;
    static uint64_t n = 0;
    static const uint64_t every = [] { const char * e = getenv("GGML_META_ALEX_C_T_TOKEN_GRAPH_EVERY"); const long long v = e ? atoll(e) : 0; return (uint64_t) (v > 0 ? v : 1000); }();
    row & r = rows[n_sub];
    r.calls++;
    const int worst = std::max(st0, st1);
    if (st0 < 0 || st1 < 0) {
        r.not_tried++;
    } else if (capture_failed) {
        r.failed++;
    } else if (worst == 0) {
        r.launched++;
    } else if (worst == 1) {
        r.captured++;
    } else {
        r.fb[std::min(worst, 5) - 2]++;   // the worse of the two devices' reasons
    }
    if (++n % every != 0) {
        return;
    }
    for (const auto & [k, v] : rows) {
        GGML_LOG_WARN("Alex_C_T token graph: %llu decode computes of %d subgraphs: %llu launched as token graphs, %llu captured, "
                "%llu fell back (%llu: a subgraph ran without a CUDA graph, %llu: a subgraph was captured again, %llu: no capture yet, "
                "%llu: capture failed before), %llu capture failures, %llu not tried (lanes)\n",
                (unsigned long long) v.calls, k, (unsigned long long) v.launched, (unsigned long long) v.captured,
                (unsigned long long) (v.fb[0] + v.fb[1] + v.fb[2] + v.fb[3]), (unsigned long long) v.fb[0], (unsigned long long) v.fb[1],
                (unsigned long long) v.fb[2], (unsigned long long) v.fb[3], (unsigned long long) v.failed, (unsigned long long) v.not_tried);
    }
    rows.clear();
}
} // namespace Alex_C_T_tg
