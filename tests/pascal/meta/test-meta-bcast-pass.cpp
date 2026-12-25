// Meta broadcast pass (Alex_C.T Pascal fork, D5 category "meta", LLAMA_META_BCAST_PASS=1). A weight pinned to one device
// (split state NONE) makes D = P x on that device; D then meets the split Y = W x in O = Y + D, which the split state
// rules reject. The pass, run by the scheduler before allocation, flags D GGML_TENSOR_FLAG_BCAST, so D is computed on
// its device and copied to the others. This test runs O over two CPU devices of a meta device through a scheduler and
// checks it against the same graph on one CPU backend; it also checks that a graph with nothing to fix gets no flag.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <random>
#include <vector>

static const int64_t N_IN = 32, N_OUT = 64, N_TOK = 3;

// W [N_IN, N_OUT] splits along ne[1]; P is whole on device 1; everything else is mirrored
static ggml_backend_meta_split_state get_ss(const ggml_tensor * t, void *) {
    ggml_backend_meta_split_state ss;
    memset(&ss, 0, sizeof(ss));
    ss.nr[0] = 1;
    ss.n_segments = 1;
    if (strcmp(t->name, "P") == 0) {
        ss.axis  = GGML_BACKEND_SPLIT_AXIS_NONE;
        ss.ne[1] = 1;
        return ss;
    }
    if (strcmp(t->name, "W") == 0) {
        ss.axis  = GGML_BACKEND_SPLIT_AXIS_1;
        ss.ne[0] = 24;
        ss.ne[1] = N_OUT - 24;
        return ss;
    }
    ss.axis = GGML_BACKEND_SPLIT_AXIS_MIRRORED;
    return ss;
}

// pinned = true: O = W x + P x (needs the pass); pinned = false: O = W x * 2 (nothing to fix)
static std::vector<float> run(ggml_backend_t backend, ggml_backend_t cpu, bool pinned, const std::vector<float> & w,
                              const std::vector<float> & p, const std::vector<float> & x, bool * flagged) {
    ggml_init_params ip = { 64*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx_w = ggml_init(ip);
    ggml_tensor * W = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, N_IN, N_OUT); ggml_set_name(W, "W");
    ggml_tensor * P = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, N_IN, N_OUT); ggml_set_name(P, "P");
    ggml_tensor * X = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, N_IN, N_TOK); ggml_set_name(X, "X");
    ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, backend);
    if (buf_w == nullptr) {
        fprintf(stderr, "alloc failed\n");
        return {};
    }
    ggml_backend_tensor_set(W, w.data(), 0, ggml_nbytes(W));
    ggml_backend_tensor_set(P, p.data(), 0, ggml_nbytes(P));
    ggml_backend_tensor_set(X, x.data(), 0, ggml_nbytes(X));

    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * Y = ggml_mul_mat(ctx, W, X);                        // split on axis 0
    ggml_tensor * D = pinned ? ggml_mul_mat(ctx, P, X) : nullptr;     // whole on device 1
    ggml_tensor * O = pinned ? ggml_add(ctx, Y, D) : ggml_scale(ctx, Y, 2.0f);
    ggml_tensor * R = ggml_scale(ctx, O, 1.0f);
    ggml_set_output(R);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, R);

    ggml_backend_t backends[2] = { backend, cpu };
    const int n_backends = backend == cpu ? 1 : 2;
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, n_backends, GGML_DEFAULT_GRAPH_SIZE, false, false);
    std::vector<float> out;
    if (ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS) {
        out.resize(ggml_nelements(R));
        ggml_backend_tensor_get(R, out.data(), 0, ggml_nbytes(R));
    }
    bool any = false;
    for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
        any = any || (ggml_graph_node(gf, i)->flags & GGML_TENSOR_FLAG_BCAST);
    }
    if (flagged) {
        *flagged = any;
    }
    ggml_backend_sched_free(sched);
    ggml_free(ctx);
    ggml_backend_buffer_free(buf_w);
    ggml_free(ctx_w);
    return out;
}

int main() {
    // read once, on the first graph; LLAMA_META_BCAST_PASS=0 shows the abort
    if (getenv("LLAMA_META_BCAST_PASS") == nullptr) {
#ifdef _WIN32
        _putenv_s("LLAMA_META_BCAST_PASS", "1");
#else
        setenv("LLAMA_META_BCAST_PASS", "1", 1);
#endif
    }
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (cpu == nullptr) {
        printf("no CPU device, skipped\n");
        return 0;
    }
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    std::vector<float> w(N_IN*N_OUT), p(N_IN*N_OUT), x(N_IN*N_TOK);
    for (auto * v : {&w, &p, &x}) {
        for (float & f : *v) {
            f = u(rng);
        }
    }
    ggml_backend_dev_t devs[2] = {cpu, cpu};
    ggml_backend_dev_t meta = ggml_backend_meta_device(devs, 2, get_ss, nullptr);
    ggml_backend_t b_meta = ggml_backend_dev_init(meta, nullptr);
    ggml_backend_t b_cpu  = ggml_backend_dev_init(cpu, nullptr);
    int bad = 0;
    for (int pinned = 1; pinned >= 0; pinned--) {
        bool flagged = false;
        const std::vector<float> ref = run(b_cpu,  b_cpu, pinned, w, p, x, nullptr);
        const std::vector<float> got = run(b_meta, b_cpu, pinned, w, p, x, &flagged);
        double err = got.size() == ref.size() && !ref.empty() ? 0.0 : INFINITY;
        for (size_t i = 0; std::isfinite(err) && i < ref.size(); i++) {
            err = std::max(err, (double) std::fabs(got[i] - ref[i]));
        }
        const bool ok = err < 1e-5 && flagged == (pinned != 0);
        bad += !ok;
        printf("%-34s max abs err %.3g, %s  %s\n", pinned ? "pinned P x meets split W x" : "nothing to fix", err,
            flagged ? "broadcast flag set" : "no flag", ok ? "OK" : "FAIL");
    }
    ggml_backend_free(b_meta);
    ggml_backend_free(b_cpu);
    printf("%s\n", bad ? "FAILED" : "all passed");
    return bad ? 1 : 0;
}
