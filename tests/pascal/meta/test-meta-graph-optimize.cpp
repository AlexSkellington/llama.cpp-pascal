// The devices' graph_optimize under a tensor split (Alex_C.T Pascal fork, D5 category "meta", GGML_PASCAL_META_SCHEDULING=graph-optimize).
// Two CPU devices of a meta device get a graph_optimize that asks for longer lifetimes, also of a weight, and for a scratch
// tensor that a node keeps in ggml_tensor::extra, as the CUDA backend does. The test runs a graph many times, each time with
// new tensors, and checks: every device sees its own scratch, writing to it does not change the results, and nothing piles up
// in the buffer of the weights (upstream #35486).
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "../../../ggml/src/ggml-backend-impl.h"
#include "../../../ggml/src/ggml-impl.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <random>
#include <set>
#include <vector>

static const int64_t N_IN = 32, N_OUT = 64, N_TOK = 3;
static const size_t  N_SCRATCH = 1024;

static int n_optimize = 0;
static int n_scratch  = 0;  // nodes that a device computed with a scratch
static int n_unlinked = 0;  // scratch without the way back to its node, or without memory
static std::set<const void *> scratch_data;

static enum ggml_status (*cpu_graph_compute)(ggml_backend_t, ggml_cgraph *) = nullptr;

static void fake_graph_optimize(ggml_backend_t, ggml_cgraph * gf, ggml_backend_graph_optimize_params * params) {
    n_optimize++;
    ggml_tensor * last = gf->nodes[gf->n_nodes - 1];
    for (int i = 0; i < gf->n_nodes; i++) {
        ggml_tensor * node = gf->nodes[i];
        if (node->op == GGML_OP_MUL_MAT) {
            params->add_alloc_dep(params->user_data, node->src[0], last);   // a weight
            params->add_alloc_dep(params->user_data, node->src[1], last);
            ggml_tensor * scratch = params->add_scratch(params->user_data, N_SCRATCH, node, last);
            node->extra    = scratch;
            scratch->extra = node;
        }
    }
}

// computes the graph in parts and fills each scratch right before its node: only from there on the memory belongs to it
static enum ggml_status fake_graph_compute(ggml_backend_t backend, ggml_cgraph * gf) {
    int start = 0;
    for (int i = 0; i <= gf->n_nodes; i++) {
        ggml_tensor * node = i < gf->n_nodes ? gf->nodes[i] : nullptr;
        if (node != nullptr && (node->op != GGML_OP_MUL_MAT || node->extra == nullptr)) {
            continue;
        }
        if (i > start) {
            ggml_cgraph part = *gf;
            part.nodes   = gf->nodes + start;
            part.n_nodes = i - start;
            const enum ggml_status status = cpu_graph_compute(backend, &part);
            if (status != GGML_STATUS_SUCCESS) {
                return status;
            }
            start = i;
        }
        if (node != nullptr) {
            ggml_tensor * scratch = (ggml_tensor *) node->extra;
            n_scratch++;
            if (scratch->extra != node || scratch->data == nullptr || ggml_nbytes(scratch) != N_SCRATCH) {
                n_unlinked++;
                continue;
            }
            scratch_data.insert(scratch->data);
            memset(scratch->data, 0x7f, N_SCRATCH);
        }
    }
    return GGML_STATUS_SUCCESS;
}

static ggml_backend_meta_split_state get_ss(const ggml_tensor * t, void *) {
    ggml_backend_meta_split_state ss;
    memset(&ss, 0, sizeof(ss));
    ss.nr[0] = 1;
    ss.n_segments = 1;
    if (strcmp(t->name, "W") == 0) {
        ss.axis  = GGML_BACKEND_SPLIT_AXIS_1;
        ss.ne[0] = 24;
        ss.ne[1] = N_OUT - 24;
        return ss;
    }
    ss.axis = GGML_BACKEND_SPLIT_AXIS_MIRRORED;
    return ss;
}

// R = 2*(W x) + 1*(W x), n_runs times on new tensors, returns false when a run differs from ref
static bool run(ggml_backend_t backend, ggml_backend_t cpu, int n_runs, const std::vector<float> & w, const std::vector<float> & x, std::vector<float> & ref) {
    ggml_init_params ip = { 64*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx_w = ggml_init(ip);
    ggml_tensor * W = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, N_IN, N_OUT); ggml_set_name(W, "W");
    ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, backend);
    ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_tensor_set(W, w.data(), 0, ggml_nbytes(W));

    ggml_backend_t backends[2] = { backend, cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, backend == cpu ? 1 : 2, GGML_DEFAULT_GRAPH_SIZE, false, false);
    bool ok = true;
    for (int r = 0; ok && r < n_runs; r++) {
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * X = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N_IN, N_TOK); ggml_set_name(X, "X");
        ggml_set_input(X);
        ggml_tensor * Y = ggml_mul_mat(ctx, W, X);
        ggml_tensor * A = ggml_scale(ctx, Y, 2.0f);
        ggml_tensor * R = ggml_scale(ctx, ggml_add(ctx, A, Y), 1.0f);
        ggml_set_output(R);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, R);

        ggml_backend_sched_reset(sched);
        ok = ggml_backend_sched_alloc_graph(sched, gf);
        if (ok) {
            ggml_backend_tensor_set(X, x.data(), 0, ggml_nbytes(X));
            ok = ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS;
        }
        if (ok) {
            std::vector<float> out(ggml_nelements(R));
            ggml_backend_tensor_get(R, out.data(), 0, ggml_nbytes(R));
            if (ref.empty()) {
                ref = out;
            }
            for (size_t i = 0; ok && i < out.size(); i++) {
                ok = std::fabs(out[i] - ref[i]) < 1e-5f;
            }
        }
        if (!ok) {
            printf("run %d failed\n", r);
        }
        ggml_free(ctx);
    }
    ggml_backend_sched_free(sched);
    ggml_backend_buffer_free(buf_w);
    ggml_free(ctx_w);
    return ok;
}

int main() {
    // read once, on the first graph; GGML_PASCAL_META_SCHEDULING=auto checks that the devices are left out
    if (getenv("GGML_PASCAL_META_SCHEDULING") == nullptr) {
#ifdef _WIN32
        _putenv_s("GGML_PASCAL_META_SCHEDULING", "graph-optimize");
#else
        setenv("GGML_PASCAL_META_SCHEDULING", "graph-optimize", 1);
#endif
    }
    const bool on = strcmp(getenv("GGML_PASCAL_META_SCHEDULING"), "graph-optimize") == 0;
    ggml_backend_load_all();
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (cpu == nullptr) {
        printf("no CPU device, skipped\n");
        return 0;
    }
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    std::vector<float> w(N_IN*N_OUT), x(N_IN*N_TOK);
    for (auto * v : {&w, &x}) {
        for (float & f : *v) {
            f = u(rng);
        }
    }
    ggml_backend_dev_t devs[2] = {cpu, cpu};
    ggml_backend_dev_t meta = ggml_backend_meta_device(devs, 2, get_ss, nullptr);
    ggml_backend_t b_meta = ggml_backend_dev_init(meta, nullptr);
    ggml_backend_t b_cpu  = ggml_backend_dev_init(cpu, nullptr);

    std::vector<float> ref;
    bool ok = run(b_cpu, b_cpu, 1, w, x, ref);

    for (size_t j = 0; j < 2; j++) {
        ggml_backend_t simple = ggml_backend_meta_simple_backend(b_meta, j);
        // tiny parts, threads would only wait for each other
        auto set_n_threads = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(cpu), "ggml_backend_set_n_threads");
        if (set_n_threads != nullptr) {
            set_n_threads(simple, 1);
        }
        cpu_graph_compute = simple->iface.graph_compute;
        simple->iface.graph_optimize = fake_graph_optimize;
        simple->iface.graph_compute  = fake_graph_compute;
    }
    const int n_runs = 5000;
    ok = run(b_meta, b_cpu, n_runs, w, x, ref) && ok;

    printf("graph_optimize %d times, %d nodes with a scratch (%d not linked), %zu places\n", n_optimize, n_scratch, n_unlinked, scratch_data.size());
    if (on) {
        // one MUL_MAT on each device, each with a scratch of its own
        ok = ok && n_optimize >= n_runs && n_scratch >= 2*n_runs && n_unlinked == 0 && scratch_data.size() >= 2;
    } else {
        ok = ok && n_optimize == 0 && n_scratch == 0;
    }
    ggml_backend_free(b_meta);
    ggml_backend_free(b_cpu);
    printf("%s\n", ok ? "all passed" : "FAILED");
    return ok ? 0 : 1;
}
