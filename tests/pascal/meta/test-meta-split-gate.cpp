// Split ladder fix (Alex_C.T Pascal fork, D5 category "meta"): an element-wise op of a split tensor and a MIRRORED
// operand of the same extent on the split axis (gated attention: split attention output x mirrored gate) used to abort in
// the meta backend's split-state rules. Each device now reads its own slice of the mirrored operand. This test builds
// y = W x (W split by output rows over two CPU devices of a meta device) and z = y * g, z = g * y, z = y + g with g
// mirrored, and checks them against the same graph on one CPU backend. It also checks the split ladder probe (a tensor on
// one device that meets split data is named, one copied to every device first is not) and the out-of-memory path.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <random>
#include <string>
#include <vector>

static const int64_t N_IN = 32, N_OUT = 64, N_TOK = 3;

// W [N_IN, N_OUT] splits along ne[1] (output rows); everything else is mirrored
static ggml_backend_meta_split_state get_ss(const ggml_tensor * t, void *) {
    ggml_backend_meta_split_state ss;
    memset(&ss, 0, sizeof(ss));
    ss.nr[0] = 1;
    ss.n_segments = 1;
    if (strcmp(t->name, "C") == 0) {   // the probe's one-device tensor: whole on device 1
        ss.axis  = GGML_BACKEND_SPLIT_AXIS_NONE;
        ss.ne[1] = 1;
        return ss;
    }
    if (strcmp(t->name, "W") == 0) {
        ss.axis  = GGML_BACKEND_SPLIT_AXIS_1;
        ss.ne[0] = 24;           // uneven on purpose: the slice offsets must follow the split
        ss.ne[1] = N_OUT - 24;
        return ss;
    }
    ss.axis = GGML_BACKEND_SPLIT_AXIS_MIRRORED;
    return ss;
}

static std::vector<float> run(ggml_backend_t backend, int variant, const std::vector<float> & w,
                              const std::vector<float> & x, const std::vector<float> & g) {
    ggml_init_params ip = { 64*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx_w = ggml_init(ip);
    ggml_tensor * W  = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, N_IN, N_OUT);  ggml_set_name(W, "W");
    ggml_tensor * X  = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, N_IN, N_TOK);  ggml_set_name(X, "X");
    ggml_tensor * G  = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, N_OUT, N_TOK); ggml_set_name(G, "G");
    ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, backend);
    if (buf_w == nullptr) {
        fprintf(stderr, "alloc failed\n");
        return {};
    }
    ggml_backend_tensor_set(W, w.data(), 0, ggml_nbytes(W));
    ggml_backend_tensor_set(X, x.data(), 0, ggml_nbytes(X));
    ggml_backend_tensor_set(G, g.data(), 0, ggml_nbytes(G));

    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * Y = ggml_mul_mat(ctx, W, X);                 // [N_OUT, N_TOK], split on axis 0 under the meta device
    ggml_tensor * Z = variant == 0 ? ggml_mul(ctx, Y, G) : variant == 1 ? ggml_mul(ctx, G, Y) : ggml_add(ctx, Y, G);
    ggml_tensor * O = ggml_scale(ctx, Z, 1.0f);
    ggml_set_name(O, "out");
    ggml_set_output(O);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, O);
    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    std::vector<float> out;
    if (ggml_gallocr_alloc_graph(ga, gf) && ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS) {
        out.resize(ggml_nelements(O));
        ggml_backend_tensor_get(O, out.data(), 0, ggml_nbytes(O));
    }
    ggml_gallocr_free(ga);
    ggml_free(ctx);
    ggml_backend_buffer_free(buf_w);
    ggml_free(ctx_w);
    return out;
}

// split ladder probe: allocate (not compute) a graph in which the one-device tensor C either meets the split Y directly
// (bcast = false: the probe must name C) or is copied to every device first (GGML_TENSOR_FLAG_BCAST: nothing to name)
static std::vector<std::string> probe(ggml_backend_t backend, bool bcast) {
    ggml_init_params ip = { 64*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx_w = ggml_init(ip);
    ggml_tensor * W = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, N_IN, N_OUT);  ggml_set_name(W, "W");
    ggml_tensor * X = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, N_IN, N_TOK);  ggml_set_name(X, "X");
    ggml_tensor * C = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, N_OUT, N_TOK); ggml_set_name(C, "C");
    ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, backend);
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * Y = ggml_mul_mat(ctx, W, X);                 // split
    ggml_tensor * D = ggml_scale(ctx, C, 2.0f);                // on C's device
    if (bcast) {
        D->flags |= GGML_TENSOR_FLAG_BCAST;                    // copied to every device -> mirrored
    }
    ggml_tensor * O = ggml_add(ctx, Y, D);
    ggml_set_output(O);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, O);
    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    ggml_backend_meta_probe_begin();
    ggml_gallocr_alloc_graph(ga, gf);
    const size_t n = ggml_backend_meta_probe_end();
    std::vector<std::string> names;
    for (size_t i = 0; i < n; i++) {
        names.emplace_back(ggml_backend_meta_probe_name(i));
    }
    ggml_gallocr_free(ga);
    ggml_free(ctx);
    ggml_backend_buffer_free(buf_w);
    ggml_free(ctx_w);
    return names;
}

int main() {
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (cpu == nullptr) {
        printf("no CPU device, skipped\n");
        return 0;
    }
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    std::vector<float> w(N_IN*N_OUT), x(N_IN*N_TOK), g(N_OUT*N_TOK);
    for (auto * v : {&w, &x, &g}) {
        for (float & f : *v) {
            f = u(rng);
        }
    }
    ggml_backend_dev_t devs[2] = {cpu, cpu};
    ggml_backend_dev_t meta = ggml_backend_meta_device(devs, 2, get_ss, nullptr);
    ggml_backend_t b_meta = ggml_backend_dev_init(meta, nullptr);
    ggml_backend_t b_cpu  = ggml_backend_dev_init(cpu, nullptr);   // not ggml_backend_cpu_init: ggml-cpu may be a loadable backend
    int bad = 0;
    const char * names[3] = {"split x mirrored (mul)", "mirrored x split (mul)", "split + mirrored (add)"};
    for (int variant = 0; variant < 3; variant++) {
        const std::vector<float> ref = run(b_cpu,  variant, w, x, g);
        const std::vector<float> got = run(b_meta, variant, w, x, g);
        double err = got.size() == ref.size() && !ref.empty() ? 0.0 : INFINITY;
        for (size_t i = 0; std::isfinite(err) && i < ref.size(); i++) {
            err = std::max(err, (double) std::fabs(got[i] - ref[i]));
        }
        const bool ok = err < 1e-5;
        bad += !ok;
        printf("%-26s max abs err %.3g  %s\n", names[variant], err, ok ? "OK" : "FAIL");
    }
    {
        const std::vector<std::string> hit  = probe(b_meta, false);
        const std::vector<std::string> none = probe(b_meta, true);
        const bool ok1 = hit.size() == 1 && hit[0] == "C";
        const bool ok2 = none.empty();
        bad += !ok1 + !ok2;
        printf("%-26s %s\n", "probe: C meets split", ok1 ? "OK (names C, no abort)" : "FAIL");
        printf("%-26s %s\n", "probe: C broadcast first", ok2 ? "OK (nothing named)" : "FAIL");
        // after the probe the same graphs compute as before
        const std::vector<float> ref = run(b_cpu,  0, w, x, g);
        const std::vector<float> got = run(b_meta, 0, w, x, g);
        const bool ok3 = !ref.empty() && got == ref;
        bad += !ok3;
        printf("%-26s %s\n", "after the probe", ok3 ? "OK (split x mirrored exact again)" : "FAIL");
    }
    // a mirrored tensor that cannot fit: the allocation returns no buffer (the caller reports it) instead of aborting
    {
        ggml_init_params ip = { 4*ggml_tensor_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * big = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, int64_t(1) << 24, int64_t(1) << 26); // 256 TiB
        ggml_set_name(big, "too_big");
        ggml_backend_buffer_t b = ggml_backend_alloc_ctx_tensors(ctx, b_meta);
        const bool ok = b == nullptr && big->buffer == nullptr;
        bad += !ok;
        printf("%-26s %s\n", "mirrored copy too big", ok ? "OK (no buffer, no abort)" : "FAIL");
        if (b != nullptr) {
            ggml_backend_buffer_free(b);
        }
        ggml_free(ctx);
    }
    ggml_backend_free(b_meta);
    ggml_backend_free(b_cpu);
    printf("%s\n", bad ? "FAILED" : "all passed");
    return bad ? 1 : 0;
}
