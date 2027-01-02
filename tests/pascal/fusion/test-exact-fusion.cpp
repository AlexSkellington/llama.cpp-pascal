// test-exact-fusion (Alex_C.T Pascal fork, docs/backend/pascal/fusion.md): every fusion against its single kernels, bit for bit.
//
// Each case runs up to three times per GPU:
//   free     no tensor overlaps another one, so the group is fused
//   blocked  the result lies over an input that is no longer needed, so the layout can forbid the fusion
//   single   one graph per node, so nothing is fused
//
// All three have to be equal on sm_61. Other GPUs keep fused kernels that round in another way, so a FAIL there is expected.
// One line per case with a hash of each run, then PASS or FAIL; exit code 0 only on PASS. Without a GPU: SKIP.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

struct graph_case {
    std::vector<ggml_tensor *> inputs; // F32 and Q8_0: random, I32: positions, I64: row numbers
    std::vector<ggml_tensor *> outputs;
    std::vector<ggml_tensor *> matrices; // in a buffer for weights, as the matmul fusions ask for
    ggml_tensor * early = nullptr;     // read only at the start of the group
    ggml_tensor * late  = nullptr;     // the result, placed 64 bytes into early for the run "blocked"
};

using build_fn = std::function<graph_case(ggml_context *)>;

enum run_kind { RUN_FREE, RUN_BLOCKED, RUN_SINGLE };

static ggml_tensor * input(graph_case & c, ggml_tensor * t) {
    c.inputs.push_back(t);
    return t;
}

static std::vector<uint8_t> run(ggml_backend_t backend, const build_fn & build, run_kind kind) {
    ggml_context_ptr ctx_ptr(ggml_init({ ggml_tensor_overhead()*256 + ggml_graph_overhead() + 64*ggml_graph_overhead_custom(8, false), nullptr, true }));
    ggml_context * ctx = ctx_ptr.get();

    graph_case c = build(ctx);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    for (ggml_tensor * t : c.outputs) {
        ggml_build_forward_expand(gf, t);
    }

    // every tensor gets its own place, except late in the run "blocked"
    size_t size = 0;
    std::vector<std::pair<ggml_tensor *, size_t>> place;
    size_t early_offs = 0;
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
        if (t->view_src != nullptr || (kind == RUN_BLOCKED && t == c.late) ||
                std::find(c.matrices.begin(), c.matrices.end(), t) != c.matrices.end()) {
            continue;
        }
        place.push_back({ t, size });
        size_t bytes = ggml_nbytes(t);
        if (t == c.early) {
            early_offs = size;
            bytes      = std::max(bytes, ggml_nbytes(c.late) + 64);
        }
        size += GGML_PAD(bytes, 128) + 128;
    }
    if (kind == RUN_BLOCKED) {
        place.push_back({ c.late, early_offs + 64 });
    }

    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_buffer(backend, size + 128));
    GGML_ASSERT(buffer);
    char * base = (char *) GGML_PAD((uintptr_t) ggml_backend_buffer_get_base(buffer.get()), 128);
    for (const auto & p : place) {
        GGML_ASSERT(ggml_backend_tensor_alloc(buffer.get(), p.first, base + p.second) == GGML_STATUS_SUCCESS);
    }
    std::vector<ggml_backend_buffer_ptr> weights;
    for (ggml_tensor * t : c.matrices) {
        ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
        weights.emplace_back(ggml_backend_buft_alloc_buffer(buft, ggml_backend_buft_get_alloc_size(buft, t)));
        GGML_ASSERT(weights.back());
        ggml_backend_buffer_set_usage(weights.back().get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        GGML_ASSERT(ggml_backend_tensor_alloc(weights.back().get(), t, ggml_backend_buffer_get_base(weights.back().get())) == GGML_STATUS_SUCCESS);
    }
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
        if (t->view_src != nullptr) {
            GGML_ASSERT(ggml_backend_view_init(t) == GGML_STATUS_SUCCESS);
        }
    }

    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (ggml_tensor * t : c.inputs) {
        const int64_t n = ggml_nelements(t);
        if (t->type == GGML_TYPE_I64) {
            std::vector<int64_t> v(n);
            for (int64_t i = 0; i < n; ++i) {
                v[i] = n - 1 - i;
            }
            ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
        } else if (t->type == GGML_TYPE_I32) {
            std::vector<int32_t> v(n);
            for (int64_t i = 0; i < n; ++i) {
                v[i] = 1000 + 37*(int) i;
            }
            ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
        } else {
            std::vector<float> v(n);
            for (float & x : v) {
                x = dist(rng);
            }
            std::vector<uint8_t> q(ggml_nbytes(t));
            ggml_quantize_chunk(t->type, v.data(), q.data(), 0, n/t->ne[0], t->ne[0], nullptr);
            ggml_backend_tensor_set(t, q.data(), 0, q.size());
        }
    }

    if (kind == RUN_SINGLE) {
        for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
            ggml_cgraph * one = ggml_new_graph_custom(ctx, 8, false);
            ggml_graph_add_node(one, ggml_graph_node(gf, i));
            GGML_ASSERT(ggml_backend_graph_compute(backend, one) == GGML_STATUS_SUCCESS);
        }
    } else {
        GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
    }

    std::vector<uint8_t> out;
    for (ggml_tensor * t : c.outputs) {
        std::vector<uint8_t> raw(ggml_nbytes(t));
        ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
        const size_t row = ggml_row_size(t->type, t->ne[0]);
        for (int64_t i3 = 0; i3 < t->ne[3]; ++i3) {
            for (int64_t i2 = 0; i2 < t->ne[2]; ++i2) {
                for (int64_t i1 = 0; i1 < t->ne[1]; ++i1) {
                    const uint8_t * p = raw.data() + i1*t->nb[1] + i2*t->nb[2] + i3*t->nb[3];
                    out.insert(out.end(), p, p + row);
                }
            }
        }
    }
    return out;
}

// expert outputs x [scale] x router weight, added per token
static graph_case moe_sum(ggml_context * ctx, int64_t n_embd, int64_t n_used, int64_t n_tokens, bool scaled) {
    graph_case c;
    ggml_tensor * e = input(c, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, n_used, n_tokens));
    ggml_tensor * w = input(c, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, n_used, n_tokens));
    ggml_tensor * x = ggml_reshape_3d(ctx, e, n_embd, n_used, n_tokens);
    if (scaled) {
        x = ggml_mul(ctx, x, input(c, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, n_used, n_tokens)));
    }
    x = ggml_mul(ctx, x, ggml_reshape_3d(ctx, w, 1, n_used, n_tokens));
    ggml_tensor * sum = nullptr;
    for (int64_t i = 0; i < n_used; ++i) {
        ggml_tensor * v = ggml_view_2d(ctx, x, n_embd, n_tokens, x->nb[2], i*x->nb[1]);
        sum = sum ? ggml_add(ctx, sum, v) : v;
    }
    c.outputs = { sum };
    c.early   = e;
    c.late    = sum;
    return c;
}

// softmax, the used experts and their weights with sum 1
static graph_case topk(ggml_context * ctx, int64_t n_expert, int64_t n_used, int64_t n_tokens) {
    graph_case c;
    ggml_tensor * x      = input(c, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_expert, n_tokens));
    ggml_tensor * probs  = ggml_soft_max(ctx, ggml_reshape_2d(ctx, x, n_expert, n_tokens));
    ggml_tensor * ids    = ggml_argsort_top_k(ctx, probs, (int) n_used);
    ggml_tensor * w      = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, n_expert, n_tokens), ids);
    w = ggml_reshape_2d(ctx, w, n_used, n_tokens);
    ggml_tensor * div    = ggml_div(ctx, w, ggml_clamp(ctx, ggml_sum_rows(ctx, w), 1e-12f, INFINITY));
    ggml_tensor * weights = ggml_reshape_3d(ctx, div, 1, n_used, n_tokens);
    // as in a model, the weights come first and more nodes follow
    c.outputs = { weights, ggml_sqr(ctx, weights), ids };
    c.early   = x;
    c.late    = div;
    return c;
}

// the other router forms of llm_graph_context::build_moe_ffn
enum router_form { ROUTER_SIGMOID, ROUTER_SIGMOID_BIAS, ROUTER_SOFTPLUS_BIAS, ROUTER_SOFTMAX_BIAS, ROUTER_SOFTMAX_AFTER, ROUTER_GROUPS, ROUTER_N };

static const char * router_name[] = { "sigmoid", "sigmoid, bias", "sqrt(softplus), bias", "softmax, bias", "softmax after it", "sigmoid, bias, groups" };

static graph_case topk_other(ggml_context * ctx, int64_t n_expert, int64_t n_used, int64_t n_tokens, router_form form) {
    graph_case c;
    ggml_tensor * x      = input(c, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_expert, n_tokens));
    ggml_tensor * logits = ggml_reshape_2d(ctx, x, n_expert, n_tokens);
    ggml_tensor * score  = form == ROUTER_SOFTMAX_AFTER ? logits : form == ROUTER_SOFTMAX_BIAS ? ggml_soft_max(ctx, logits) :
                           form == ROUTER_SOFTPLUS_BIAS ? ggml_sqrt(ctx, ggml_softplus(ctx, logits)) : ggml_sigmoid(ctx, logits);
    ggml_tensor * probs  = ggml_reshape_3d(ctx, score, 1, n_expert, n_tokens);
    ggml_tensor * choice = form == ROUTER_SIGMOID || form == ROUTER_SOFTMAX_AFTER ? score :
                           ggml_add(ctx, score, input(c, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_expert)));
    if (form == ROUTER_GROUPS) {
        const int64_t n_groups = 4;
        const int64_t n_per    = n_expert/n_groups;
        ggml_tensor * g   = ggml_reshape_3d(ctx, choice, n_per, n_groups, n_tokens);
        ggml_tensor * top = ggml_argsort_top_k(ctx, g, 2);
        top = ggml_get_rows(ctx, ggml_reshape_4d(ctx, g, 1, n_per, n_groups, n_tokens), top);
        top = ggml_sum_rows(ctx, ggml_reshape_3d(ctx, top, top->ne[1], top->ne[2], top->ne[3]));
        ggml_tensor * keep = ggml_argsort_top_k(ctx, ggml_reshape_2d(ctx, top, n_groups, n_tokens), 2);
        choice = ggml_set_rows(ctx, ggml_fill(ctx, g, -INFINITY), ggml_get_rows(ctx, g, keep), keep);
        choice = ggml_reshape_2d(ctx, choice, n_expert, n_tokens);
    }
    ggml_tensor * ids = ggml_argsort_top_k(ctx, choice, (int) n_used);
    ggml_tensor * w   = ggml_reshape_2d(ctx, ggml_get_rows(ctx, probs, ids), n_used, n_tokens);
    w = form == ROUTER_SOFTMAX_AFTER ? ggml_soft_max(ctx, w) : ggml_div(ctx, w, ggml_clamp(ctx, ggml_sum_rows(ctx, w), 1e-12f, INFINITY));
    ggml_tensor * weights = ggml_reshape_3d(ctx, w, 1, n_used, n_tokens);
    c.outputs = { weights, ggml_sqr(ctx, weights), ids };
    return c;
}

// query or key norm and rotation
enum rope_to { ROPE_ONLY, ROPE_CPY_F16, ROPE_SET_ROWS_F16 };

static graph_case norm_rope(ggml_context * ctx, int64_t n_head_embd, int64_t n_head, int64_t n_tokens, int mode, bool norm, rope_to to,
        int n_dims = 0, bool factors = false) {
    graph_case c;
    n_dims = n_dims ? n_dims : (int) n_head_embd;
    ggml_tensor * ff  = factors ? input(c, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_dims/2)) : nullptr;
    ggml_tensor * x   = input(c, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_head_embd, n_head, n_tokens));
    ggml_tensor * w   = input(c, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_head_embd));
    ggml_tensor * pos = input(c, ggml_new_tensor_1d(ctx, GGML_TYPE_I32, mode & GGML_ROPE_TYPE_MROPE ? 4*n_tokens : n_tokens));
    ggml_tensor * cur = ggml_reshape_3d(ctx, x, n_head_embd, n_head, n_tokens);
    if (norm) {
        cur = ggml_mul(ctx, ggml_rms_norm(ctx, cur, 1e-6f), w);
    }
    int sections[4] = { (int) n_head_embd/2 - 2*(int) (n_head_embd/6), (int) n_head_embd/6, (int) n_head_embd/6, 0 };
    ggml_tensor * out = mode & GGML_ROPE_TYPE_MROPE ?
        ggml_rope_multi(ctx, cur, pos, nullptr, (int) n_head_embd, sections, mode, 0, 1e6f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f) :
        ggml_rope_ext  (ctx, cur, pos, ff, n_dims, mode, 0, 1e6f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    if (to == ROPE_CPY_F16) {
        out = ggml_cast(ctx, out, GGML_TYPE_F16);
    } else if (to == ROPE_SET_ROWS_F16) {
        ggml_tensor * cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_head_embd*n_head, n_tokens);
        ggml_tensor * rows  = input(c, ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens));
        out = ggml_set_rows(ctx, cache, ggml_view_2d(ctx, out, n_head_embd*n_head, n_tokens, out->nb[2], 0), rows);
    } else if (norm) {
        c.early = x;
        c.late  = out;
    }
    c.outputs = { out };
    return c;
}

// scale*sigmoid(x*s + base) + bias
static graph_case mix_weights(ggml_context * ctx, int64_t n, int64_t n_tokens) {
    graph_case c;
    ggml_tensor * x = input(c, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, n_tokens));
    ggml_tensor * s = input(c, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1));
    ggml_tensor * b = input(c, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n));
    ggml_tensor * v = ggml_reshape_2d(ctx, x, n, n_tokens);
    v = ggml_sigmoid(ctx, ggml_add(ctx, ggml_mul(ctx, v, s), b));
    ggml_tensor * out = ggml_scale_bias(ctx, v, 2.0f, 0.25f);
    c.outputs = { out };
    c.early   = x;
    c.late    = out;
    return c;
}

// a chain written as a function of its inputs
using chain_fn = std::function<ggml_tensor *(ggml_context *, graph_case &)>;

static build_fn chain(const chain_fn & fn) {
    return [=](ggml_context * ctx) {
        graph_case c;
        c.outputs.push_back(fn(ctx, c));
        return c;
    };
}

static ggml_tensor * f32(ggml_context * ctx, graph_case & c, int64_t ne0, int64_t ne1 = 1, int64_t ne2 = 1) {
    return input(c, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ne0, ne1, ne2));
}

static ggml_tensor * mat_mul(ggml_context * ctx, graph_case & c, ggml_tensor * x, int64_t n_out, ggml_type type = GGML_TYPE_Q8_0) {
    c.matrices.push_back(input(c, ggml_new_tensor_2d(ctx, type, x->ne[0], n_out)));
    return ggml_mul_mat(ctx, c.matrices.back(), x);
}

static void add_chains(std::vector<std::pair<std::string, build_fn>> & cases) {
    const auto add = [&](const std::string & name, const chain_fn & fn) { cases.push_back({ name, chain(fn) }); };

    for (bool rms : { true, false }) {
        for (bool bias : { false, true }) {
            // 512 values take a smaller block than 1152
            add(std::string(rms ? "RMS_NORM" : "NORM") + " MUL" + (bias ? " ADD" : "") + ", 512 values", [=](ggml_context * ctx, graph_case & c) {
                ggml_tensor * x = f32(ctx, c, 512, 3);
                ggml_tensor * v = ggml_mul(ctx, rms ? ggml_rms_norm(ctx, x, 1e-6f) : ggml_norm(ctx, x, 1e-6f), f32(ctx, c, 512));
                return bias ? ggml_add(ctx, v, f32(ctx, c, 512)) : v;
            });
            add(std::string(rms ? "RMS_NORM" : "NORM") + " MUL" + (bias ? " ADD" : ""), [=](ggml_context * ctx, graph_case & c) {
                ggml_tensor * x = f32(ctx, c, 1152, 3);
                ggml_tensor * v = ggml_mul(ctx, rms ? ggml_rms_norm(ctx, x, 1e-6f) : ggml_norm(ctx, x, 1e-6f), f32(ctx, c, 1152));
                return bias ? ggml_add(ctx, v, f32(ctx, c, 1152)) : v;
            });
        }
    }
    add("RMS_NORM MUL ADD, one weight and bias", [](ggml_context * ctx, graph_case & c) {
        return ggml_add(ctx, ggml_mul(ctx, ggml_rms_norm(ctx, f32(ctx, c, 512, 3), 1e-6f), f32(ctx, c, 1)), f32(ctx, c, 1));
    });
    add("RMS_NORM SCALE", [](ggml_context * ctx, graph_case & c) {
        return ggml_scale(ctx, ggml_rms_norm(ctx, f32(ctx, c, 2048, 3), 1e-6f), 0.7f);
    });
    add("SIN SQR chain (snake)", [](ggml_context * ctx, graph_case & c) {
        ggml_tensor * x = f32(ctx, c, 512, 4);
        ggml_tensor * v = ggml_sqr(ctx, ggml_sin(ctx, ggml_mul(ctx, x, f32(ctx, c, 1, 4))));
        return ggml_add(ctx, x, ggml_mul(ctx, v, f32(ctx, c, 1, 4)));
    });
    add("SCALE TANH SCALE", [](ggml_context * ctx, graph_case & c) {
        return ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, f32(ctx, c, 512, 4), 1.0f/30.0f)), 30.0f);
    });
    add("RELU SQR", [](ggml_context * ctx, graph_case & c) { return ggml_sqr(ctx, ggml_relu(ctx, f32(ctx, c, 512, 4))); });
    add("four ADD", [](ggml_context * ctx, graph_case & c) {
        ggml_tensor * v = f32(ctx, c, 512, 4);
        for (int i = 0; i < 4; ++i) {
            v = ggml_add(ctx, v, f32(ctx, c, 512, 4));
        }
        return v;
    });
    add("four MUL", [](ggml_context * ctx, graph_case & c) {
        ggml_tensor * v = f32(ctx, c, 512, 4);
        for (int i = 0; i < 4; ++i) {
            v = ggml_mul(ctx, v, f32(ctx, c, 512, 4));
        }
        return v;
    });
    add("CONT ADD ADD SCALE of slices", [](ggml_context * ctx, graph_case & c) {
        ggml_tensor * x = f32(ctx, c, 512, 3, 5);
        ggml_tensor * v = ggml_cont(ctx, ggml_view_2d(ctx, x, 512, 5, x->nb[2], 0));
        v = ggml_add(ctx, v, ggml_view_2d(ctx, x, 512, 5, x->nb[2], x->nb[1]));
        v = ggml_add(ctx, v, ggml_view_2d(ctx, x, 512, 5, x->nb[2], 2*x->nb[1]));
        return ggml_scale(ctx, v, 1.0f/3.0f);
    });
    for (ggml_unary_op op : { GGML_UNARY_OP_SILU, GGML_UNARY_OP_SIGMOID, GGML_UNARY_OP_SOFTPLUS }) {
        add(std::string(ggml_unary_op_name(op)) + " MUL", [=](ggml_context * ctx, graph_case & c) {
            return ggml_mul(ctx, ggml_unary(ctx, f32(ctx, c, 512, 4), op), f32(ctx, c, 512, 4));
        });
        add(std::string("CONT ") + ggml_unary_op_name(op) + " MUL of a slice", [=](ggml_context * ctx, graph_case & c) {
            ggml_tensor * x = f32(ctx, c, 256, 2, 3);
            ggml_tensor * g = ggml_cont_2d(ctx, ggml_view_3d(ctx, x, 128, 2, 3, x->nb[1], x->nb[2], 128*x->nb[0]), 256, 3);
            return ggml_mul(ctx, f32(ctx, c, 256, 3), ggml_unary(ctx, g, op));
        });
    }
    for (bool bias : { false, true }) {
        add(std::string("SSM_CONV") + (bias ? " ADD" : "") + " SILU", [=](ggml_context * ctx, graph_case & c) {
            ggml_tensor * v = ggml_ssm_conv(ctx, f32(ctx, c, 3 + 8, 256, 1), f32(ctx, c, 4, 256));
            return ggml_silu(ctx, bias ? ggml_add(ctx, v, f32(ctx, c, 256)) : v);
        });
    }
    for (int n_scale : { 1, 2 }) {
        add(n_scale == 1 ? "SIGMOID SCALE HC_POST" : "SCALE SIGMOID SCALE HC_POST", [=](ggml_context * ctx, graph_case & c) {
            ggml_tensor * post = f32(ctx, c, 4, 3);
            if (n_scale == 2) {
                post = ggml_scale(ctx, post, 0.37f);
            }
            post = ggml_scale(ctx, ggml_sigmoid(ctx, post), 1.7f);
            return ggml_dsv4_hc_post(ctx, f32(ctx, c, 512, 3), f32(ctx, c, 512, 4, 3), post, nullptr);
        });
    }
    add("MUL ADD SIGMOID SCALE HC_PRE", [](ggml_context * ctx, graph_case & c) {
        ggml_tensor * w = ggml_mul(ctx, f32(ctx, c, 4, 3), f32(ctx, c, 1));
        w = ggml_scale_bias(ctx, ggml_sigmoid(ctx, ggml_add(ctx, w, f32(ctx, c, 4))), 2.0f, 0.25f);
        return ggml_dsv4_hc_pre(ctx, f32(ctx, c, 512, 4, 3), w);
    });

    // the fused kernel also writes the Q8_1 rows of the matmul: 1 token takes the mat-vec path, 256 the batch path
    for (int64_t n : { 1, 5, 8, 256 }) {
        const std::string tokens = ", " + std::to_string(n) + " tokens";
        add("RMS_NORM MUL MUL_MAT" + tokens, [=](ggml_context * ctx, graph_case & c) {
            return mat_mul(ctx, c, ggml_mul(ctx, ggml_rms_norm(ctx, f32(ctx, c, 2048, n), 1e-6f), f32(ctx, c, 2048)), 512);
        });
        add("ADD RMS_NORM MUL MUL_MAT" + tokens, [=](ggml_context * ctx, graph_case & c) {
            ggml_tensor * sum = ggml_add(ctx, f32(ctx, c, 2048, n), f32(ctx, c, 2048, n));
            ggml_tensor * v   = mat_mul(ctx, c, ggml_mul(ctx, ggml_rms_norm(ctx, sum, 1e-6f), f32(ctx, c, 2048)), 2048);
            return ggml_add(ctx, v, sum);
        });
        add("SWIGLU MUL_MAT" + tokens, [=](ggml_context * ctx, graph_case & c) {
            return mat_mul(ctx, c, ggml_swiglu_split(ctx, f32(ctx, c, 2048, n), f32(ctx, c, 2048, n)), 512);
        });
        add("GEGLU MUL_MAT" + tokens, [=](ggml_context * ctx, graph_case & c) {
            return mat_mul(ctx, c, ggml_geglu_split(ctx, f32(ctx, c, 2048, n), f32(ctx, c, 2048, n)), 512);
        });
        add("SCALE SILU MUL_MAT" + tokens, [=](ggml_context * ctx, graph_case & c) {
            return mat_mul(ctx, c, ggml_silu(ctx, ggml_scale_bias(ctx, f32(ctx, c, 1024, n), 0.83f, 0.01f)), 512);
        });
        // At 2..8 tokens with M=1, unfused takes mul_mat_small_m (different K-reduction order than mul_mat_vec_f / kd_shexp_tail).
        if (n == 1 || n > 8) {
            add("MUL_MAT SIGMOID MUL ADD" + tokens, [=](ggml_context * ctx, graph_case & c) {
                ggml_tensor * gate = ggml_sigmoid(ctx, mat_mul(ctx, c, f32(ctx, c, 2048, n), 1, GGML_TYPE_F32));
                return ggml_add(ctx, f32(ctx, c, 2048, n), ggml_mul(ctx, f32(ctx, c, 2048, n), gate));
            });
        }
        add("MUL_MAT ADD" + tokens, [=](ggml_context * ctx, graph_case & c) {
            return ggml_add(ctx, mat_mul(ctx, c, f32(ctx, c, 1024, n), 512), f32(ctx, c, 512, n));
        });
        add("RMS_NORM MUL SIGMOID MUL MUL_MAT" + tokens, [=](ggml_context * ctx, graph_case & c) {
            ggml_tensor * v = ggml_mul(ctx, ggml_rms_norm(ctx, f32(ctx, c, 128, 16, n), 1e-6f), f32(ctx, c, 128));
            v = ggml_mul(ctx, v, ggml_sigmoid(ctx, f32(ctx, c, 128, 16, n)));
            return mat_mul(ctx, c, ggml_reshape_2d(ctx, v, 2048, n), 512);
        });
    }
}

static uint32_t hash(const std::vector<uint8_t> & v) {
    uint32_t h = 2166136261u;
    for (uint8_t b : v) {
        h = (h ^ b)*16777619u;
    }
    return h;
}

static size_t n_diff(const std::vector<uint8_t> & a, const std::vector<uint8_t> & b) {
    size_t n = 0;
    for (size_t i = 0; i + 4 <= a.size(); i += 4) {
        n += memcmp(a.data() + i, b.data() + i, 4) != 0;
    }
    return n;
}

int main() {
    std::vector<std::pair<std::string, build_fn>> cases;
    char name[128];
    for (int64_t n_tokens : { 1, 3 }) {
        for (int64_t n_used : { 4, 8, 10, 12 }) {
            for (bool scaled : { false, true }) {
                snprintf(name, sizeof(name), "expert sum, %d used%s, %d tokens", (int) n_used, scaled ? ", scaled" : "", (int) n_tokens);
                cases.push_back({ name, [=](ggml_context * ctx) { return moe_sum(ctx, 2048, n_used, n_tokens, scaled); } });
            }
        }
    }
    for (int64_t n_expert : { 8, 16, 32, 64, 128, 256, 288, 384, 512, 576 }) {
        for (int64_t n_used : { n_expert == 8 ? 2 : 8, n_expert == 8 ? 8 : 10 }) {
            for (int64_t n_tokens : { 1, 64 }) {
                snprintf(name, sizeof(name), "expert choice, %d of %d, %d tokens", (int) n_used, (int) n_expert, (int) n_tokens);
                cases.push_back({ name, [=](ggml_context * ctx) { return topk(ctx, n_expert, n_used, n_tokens); } });
            }
        }
    }
    for (int form = 0; form < ROUTER_N; ++form) {
        for (int64_t n_used : { 4, 10 }) {
            for (int64_t n_expert : { 32, 256 }) {
                if (n_used == 10 && n_expert == 32) {
                    continue;
                }
                snprintf(name, sizeof(name), "expert choice, %d of %d, %s", (int) n_used, (int) n_expert, router_name[form]);
                cases.push_back({ name, [=](ggml_context * ctx) { return topk_other(ctx, n_expert, n_used, 64, (router_form) form); } });
            }
        }
    }
    for (int mode : { GGML_ROPE_TYPE_NORMAL, GGML_ROPE_TYPE_NEOX, GGML_ROPE_TYPE_IMROPE }) {
        for (int64_t n_head_embd : { 64, 128, 256 }) {
            for (int64_t n_tokens : { 1, 5, 64 }) {
                snprintf(name, sizeof(name), "RMS_NORM MUL ROPE, mode %d, head %d, %d tokens", mode, (int) n_head_embd, (int) n_tokens);
                cases.push_back({ name, [=](ggml_context * ctx) { return norm_rope(ctx, n_head_embd, 8, n_tokens, mode, true, ROPE_ONLY); } });
            }
        }
        for (rope_to to : { ROPE_CPY_F16, ROPE_SET_ROWS_F16 }) {
            for (bool norm : { true, false }) {
                snprintf(name, sizeof(name), "%sROPE %s, mode %d", norm ? "RMS_NORM MUL " : "", to == ROPE_CPY_F16 ? "CPY" : "SET_ROWS", mode);
                cases.push_back({ name, [=](ggml_context * ctx) { return norm_rope(ctx, 128, 8, 5, mode, norm, to); } });
            }
        }
    }
    cases.push_back({ "RMS_NORM MUL ROPE, half of the head, factors", [](ggml_context * ctx) {
        return norm_rope(ctx, 128, 8, 5, GGML_ROPE_TYPE_NEOX, true, ROPE_ONLY, 64, true);
    } });
    for (int64_t n_tokens : { 1, 64 }) {
        snprintf(name, sizeof(name), "MUL ADD SIGMOID SCALE, %d tokens", (int) n_tokens);
        cases.push_back({ name, [=](ggml_context * ctx) { return mix_weights(ctx, 4, n_tokens); } });
    }
    add_chains(cases);

    ggml_backend_load_all();
    int n_gpu    = 0;
    int n_differ = 0;
    for (size_t d = 0; d < ggml_backend_dev_count(); ++d) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(d);
        if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
            continue;
        }
        n_gpu++;
        ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
        printf("%s, %s\n", ggml_backend_dev_name(dev), ggml_backend_dev_description(dev));
        printf("%-52s %8s %8s %8s  values that differ from single\n", "case", "free", "blocked", "single");
        for (const auto & it : cases) {
            const std::vector<uint8_t> f = run(backend.get(), it.second, RUN_FREE);
            const std::vector<uint8_t> s = run(backend.get(), it.second, RUN_SINGLE);

            ggml_context_ptr probe(ggml_init({ ggml_tensor_overhead()*256, nullptr, true }));
            const bool blocks = it.second(probe.get()).late != nullptr;
            const std::vector<uint8_t> b = blocks ? run(backend.get(), it.second, RUN_BLOCKED) : f;

            // a result of zeros only means that nothing was calculated
            const bool zero = std::all_of(s.begin(), s.end(), [](uint8_t v) { return v == 0; });
            const bool same = f == s && b == s && !zero;
            n_differ += !same;
            printf("%-52s %08x %08x %08x  %zu free, %zu blocked of %zu: %s\n", it.first.c_str(), hash(f), hash(b), hash(s),
                n_diff(f, s), n_diff(b, s), f.size()/4, same ? "same" : "DIFFERENT");
        }
    }
    if (n_gpu == 0) {
        printf("SKIP: no GPU\n");
        return 0;
    }
    printf("%s: %d case(s) differ\n", n_differ ? "FAIL" : "PASS", n_differ);
    return n_differ ? 1 : 0;
}
