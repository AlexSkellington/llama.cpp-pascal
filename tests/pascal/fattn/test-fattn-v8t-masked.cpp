// test-fattn-v8t-masked: local patch 0201 (issue 62, D8).
//
// A prefill FLASH_ATTN_EXT whose mask hides some keys from every query row (a reused slot's old cells, the padding tail)
// must give the same output, bit for bit, whatever those hidden keys hold in V: here once with large random values and
// once with zeros. On a Pascal sm_61 GPU this runs the DP4A pre-pass routes (0027 with q8_0 / q4_0 V, 0111 with iq4_nl
// V), whose V8T scale is the max over a 32-key tile; before 0201 a hidden key in a tile set the scale of the live keys.
// On another GPU the stock kernels run (they should pass too). Prints one line per device and case, then PASS or FAIL;
// exit code 0 only on PASS. Without a CUDA backend it prints SKIP and exits 0.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static constexpr int64_t D = 256, KV = 2048, NQ = 256, NHK = 2, NHQ = 16;

// the keys the mask hides from every row: a hole inside a tile, and the tail of the view
static bool dead_key(int64_t k) {
    return (k >= 1000 && k < 1010) || k >= 1536;
}

static std::vector<uint8_t> quantize_rows(ggml_type type, const std::vector<float> & src, int64_t nrows) {
    std::vector<uint8_t> dst(ggml_row_size(type, D) * nrows);
    ggml_quantize_chunk(type, src.data(), dst.data(), 0, nrows, D, nullptr);
    return dst;
}

static std::vector<float> run(ggml_backend_t backend, ggml_type kt, ggml_type vt, const std::vector<float> & q,
                              const std::vector<uint8_t> & k, const std::vector<uint8_t> & v, const std::vector<ggml_fp16_t> & m) {
    ggml_init_params ip = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * tq = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, NQ, NHQ, 1);
    ggml_tensor * tk = ggml_new_tensor_4d(ctx, kt, D, KV, NHK, 1);
    ggml_tensor * tv = ggml_new_tensor_4d(ctx, vt, D, KV, NHK, 1);
    ggml_tensor * tm = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, KV, NQ, 1, 1);
    ggml_tensor * out = ggml_flash_attn_ext(ctx, tq, tk, tv, tm, 1.0f/16.0f, 0.0f, 0.0f);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ggml_backend_tensor_set(tq, q.data(), 0, ggml_nbytes(tq));
    ggml_backend_tensor_set(tk, k.data(), 0, ggml_nbytes(tk));
    ggml_backend_tensor_set(tv, v.data(), 0, ggml_nbytes(tv));
    ggml_backend_tensor_set(tm, m.data(), 0, ggml_nbytes(tm));
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    std::vector<float> res;
    if (ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS) {
        res.resize(ggml_nelements(out));
        ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return res;
}

int main() {
    ggml_backend_load_all();
    ggml_backend_reg_t reg = ggml_backend_reg_by_name("CUDA");
    if (!reg || ggml_backend_reg_dev_count(reg) == 0) {
        printf("SKIP: no CUDA device\n");
        return 0;
    }

    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> q(D*NQ*NHQ), kf(D*KV*NHK), vf(D*KV*NHK);
    for (auto & x : q)  { x = nd(rng); }
    for (auto & x : kf) { x = nd(rng); }
    for (auto & x : vf) { x = nd(rng); }

    // mask: causal over the live keys (query row r sees live keys up to 1024 + 2r), dead keys hidden from every row
    std::vector<ggml_fp16_t> m(KV*NQ);
    for (int64_t r = 0; r < NQ; ++r) {
        for (int64_t k = 0; k < KV; ++k) {
            const bool vis = !dead_key(k) && k <= 1024 + 2*r;
            m[r*KV + k] = ggml_fp32_to_fp16(vis ? 0.0f : -INFINITY);
        }
    }

    // V with the dead keys' rows zeroed, and with them filled with large values (an old request's cells)
    std::vector<float> v_zero = vf, v_dirty = vf;
    for (int64_t h = 0; h < NHK; ++h) {
        for (int64_t k = 0; k < KV; ++k) {
            if (!dead_key(k)) {
                continue;
            }
            for (int64_t d = 0; d < D; ++d) {
                v_zero [(h*KV + k)*D + d] = 0.0f;
                v_dirty[(h*KV + k)*D + d] = 40.0f*nd(rng);
            }
        }
    }

    const struct { ggml_type k, v; const char * route; } cases[] = {
        { GGML_TYPE_Q8_0,   GGML_TYPE_Q8_0,   "0027 q8_0 V" },
        { GGML_TYPE_Q8_0,   GGML_TYPE_Q4_0,   "0027/0071 q4_0 V" },
        { GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_NL, "0111 iq4_nl V" },
    };

    bool ok = true;
    for (size_t di = 0; di < ggml_backend_reg_dev_count(reg); ++di) {
        ggml_backend_dev_t dev = ggml_backend_reg_dev_get(reg, di);
        ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
        for (const auto & c : cases) {
            const auto kq = quantize_rows(c.k, kf, KV*NHK);
            const auto r0 = run(backend, c.k, c.v, q, kq, quantize_rows(c.v, v_zero,  KV*NHK), m);
            const auto r1 = run(backend, c.k, c.v, q, kq, quantize_rows(c.v, v_dirty, KV*NHK), m);
            bool same = !r0.empty() && r0.size() == r1.size() && memcmp(r0.data(), r1.data(), r0.size()*sizeof(float)) == 0;
            double maxdiff = 0.0;
            for (size_t i = 0; i < r0.size() && i < r1.size(); ++i) {
                maxdiff = std::max(maxdiff, (double) std::fabs(r0[i] - r1[i]));
            }
            printf("%s: %-20s hidden keys zero vs dirty: %s (max diff %g)\n", ggml_backend_dev_description(dev), c.route,
                   same ? "bit-identical" : "DIFFERENT", maxdiff);
            ok &= same;
        }
        ggml_backend_free(backend);
    }
    printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
