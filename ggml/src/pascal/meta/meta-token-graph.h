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
} // namespace Alex_C_T_tg
