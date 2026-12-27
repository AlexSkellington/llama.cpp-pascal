// GLU feeding a batched matmul / MUL_MAT_ID test cases.
// Alex_C.T Pascal fork, D5 category "fusion". Fragment of tests/test-backend-ops/fusion.cpp: included there at its old position (it uses the definitions above that point), not a standalone header. Moved verbatim; docs/backend/pascal/fusion.md.
// GLU feeding a batched matmul, including packed, strided and interleaved inputs.
struct test_glu_mul_mat : public test_case {
    enum layout_t {
        LAYOUT_PACKED,
        LAYOUT_PACKED_SWAPPED,
        LAYOUT_SPLIT,
        LAYOUT_SPLIT_STRIDED_UP,
        LAYOUT_NONADJACENT,
    };

    const ggml_glu_op glu_op;
    const ggml_type   type;
    const int64_t     k;
    const int64_t     m;
    const int64_t     n;
    const layout_t    layout;
    const bool        reuse_glu;

    test_glu_mul_mat(ggml_glu_op glu_op, ggml_type type, int64_t k, int64_t m, int64_t n, layout_t layout, bool reuse_glu = false)
        : glu_op(glu_op), type(type), k(k), m(m), n(n), layout(layout), reuse_glu(reuse_glu) {}

    std::string vars() override {
        return VARS_TO_STR7(glu_op, type, k, m, n, layout, reuse_glu);
    }

    std::string op_desc(ggml_tensor *) override {
        return "GLU_MUL_MAT";
    }

    bool run_whole_graph() override { return true; }

    double max_nmse_err() override {
        return 5e-4;
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * gate = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, layout <= LAYOUT_PACKED_SWAPPED ? 2*k : k, n, 2, 2);
        ggml_tensor * glu;
        if (layout <= LAYOUT_PACKED_SWAPPED) {
            glu = ggml_glu(ctx, gate, glu_op, layout == LAYOUT_PACKED_SWAPPED);
        } else {
            ggml_tensor * up = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, layout == LAYOUT_SPLIT_STRIDED_UP ? 2*k : k, n, 2, 2);
            if (layout == LAYOUT_SPLIT_STRIDED_UP) {
                up = ggml_view_4d(ctx, up, k, n, 2, 2, up->nb[1], up->nb[2], up->nb[3], 0);
            }
            glu = ggml_glu_split(ctx, gate, up, glu_op);
        }
        if (layout == LAYOUT_NONADJACENT) {
            ggml_tensor * dummy_w = ggml_new_tensor_2d(ctx, type, k, m);
            ggml_tensor * dummy_x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, k, n, 2, 2);
            ggml_tensor * dummy   = ggml_mul_mat(ctx, dummy_w, dummy_x);
            if (mode == MODE_TEST) {
                ggml_build_forward_expand(gf, glu);
                ggml_build_forward_expand(gf, dummy);
            }
            ggml_tensor * weight0 = ggml_new_tensor_2d(ctx, type, k, m);
            ggml_tensor * out0    = ggml_mul_mat(ctx, weight0, glu);
            return ggml_add(ctx, out0, dummy);
        }
        ggml_tensor * weight = ggml_new_tensor_2d(ctx, type, k, m);
        ggml_tensor * out = ggml_mul_mat(ctx, weight, glu);
        if (reuse_glu) {
            out = ggml_add(ctx, out, ggml_sum_rows(ctx, glu));
        }
        return out;
    }
};

// the same with a MUL_MAT_ID down projection (the routed MoE path)
struct test_swiglu_mul_mat_id : public test_case {
    enum input_order {
        READY, LATE_IDS, LATE_IDS_VIEW, LATE_WEIGHT, LATE_WEIGHT_VIEW, READY_IDS_VIEW, READY_WEIGHT_VIEW,
        OVERWRITE_IDS, OVERWRITE_IDS_VIEW, OVERWRITE_WEIGHT, OVERWRITE_WEIGHT_VIEW, WRITE_OTHER_IDS,
    };
    const ggml_type type;
    const int64_t   k;
    const int64_t   m;
    const int64_t   n_expert;
    const int64_t   n_used;
    const int64_t   n_tokens;
    const int64_t   broadcast;
    const input_order order;

    test_swiglu_mul_mat_id(ggml_type type, int64_t k, int64_t m, int64_t n_expert, int64_t n_used, int64_t n_tokens,
                          int64_t broadcast = 1, input_order order = READY)
        : type(type), k(k), m(m), n_expert(n_expert), n_used(n_used), n_tokens(n_tokens), broadcast(broadcast), order(order) {}

    std::string vars() override {
        return VARS_TO_STR8(type, k, m, n_expert, n_used, n_tokens, broadcast, order);
    }

    std::string op_desc(ggml_tensor *) override {
        return "SWIGLU_MUL_MAT_ID";
    }

    bool run_whole_graph() override { return true; }

    double max_nmse_err() override {
        return 5e-4;
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * gate = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, n_used / broadcast, n_tokens);
        ggml_tensor * up   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, n_used / broadcast, n_tokens);
        ggml_tensor * glu  = ggml_swiglu_split(ctx, gate, up);
        ggml_tensor * weight = ggml_new_tensor_3d(ctx, type, k, m, n_expert);
        ggml_tensor * ids    = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tokens);
        ggml_tensor * other_ids = nullptr;
        if (order == WRITE_OTHER_IDS) {
            ggml_tensor * storage = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, 2*n_tokens);
            ids = ggml_view_2d(ctx, storage, n_used, n_tokens, storage->nb[1], 0);
            other_ids = ggml_view_2d(ctx, storage, n_used, n_tokens, storage->nb[1], n_tokens*storage->nb[1]);
        }
        if (order != READY && mode == MODE_TEST) {
            ggml_build_forward_expand(gf, glu);
        }
        if (order == OVERWRITE_IDS || order == OVERWRITE_IDS_VIEW || order == WRITE_OTHER_IDS) {
            ggml_tensor * replacement = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tokens);
            ggml_set_name(replacement, "ids_replacement");
            ggml_tensor * target = other_ids ? other_ids : ids;
            if (order == OVERWRITE_IDS_VIEW) {
                target = ggml_view_2d(ctx, target, n_used, n_tokens, target->nb[1], 0);
            }
            ggml_tensor * copy = ggml_cpy(ctx, replacement, target);
            if (mode == MODE_TEST) {
                ggml_build_forward_expand(gf, copy);
            }
        }
        if (order == OVERWRITE_WEIGHT || order == OVERWRITE_WEIGHT_VIEW) {
            ggml_tensor * replacement = ggml_dup_tensor(ctx, weight);
            ggml_tensor * target = weight;
            if (order == OVERWRITE_WEIGHT_VIEW) {
                target = ggml_view_3d(ctx, target, k, m, n_expert, target->nb[1], target->nb[2], 0);
            }
            ggml_tensor * copy = ggml_cpy(ctx, replacement, target);
            if (mode == MODE_TEST) {
                ggml_build_forward_expand(gf, copy);
            }
        }
        if (order == LATE_IDS || order == LATE_IDS_VIEW || order == READY_IDS_VIEW) {
            if (order != READY_IDS_VIEW) {
                ids = ggml_cont(ctx, ids);
            }
            if (order == LATE_IDS_VIEW || order == READY_IDS_VIEW) {
                ids = ggml_reshape_2d(ctx, ggml_view_2d(ctx, ids, n_used, n_tokens, ids->nb[1], 0), n_used, n_tokens);
            }
        }
        if (order == LATE_WEIGHT || order == LATE_WEIGHT_VIEW || order == READY_WEIGHT_VIEW) {
            if (order != READY_WEIGHT_VIEW) {
                weight = ggml_cont(ctx, weight);
            }
            if (order == LATE_WEIGHT_VIEW || order == READY_WEIGHT_VIEW) {
                weight = ggml_reshape_3d(ctx, ggml_view_3d(ctx, weight, k, m, n_expert, weight->nb[1], weight->nb[2], 0), k, m, n_expert);
            }
        }
        ggml_tensor * out    = ggml_mul_mat_id(ctx, weight, glu, ids);
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        std::random_device rd;
        std::default_random_engine rng(rd());
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
            if (t->view_src) {
                continue;
            }
            if (t->type == GGML_TYPE_I32) {
                const int offset = strcmp(t->name, "ids_replacement") == 0 ? n_used : 0;
                for (int64_t r = 0; r < ggml_nrows(t); r++) {
                    std::vector<int32_t> data(t->ne[0]);
                    for (int i = 0; i < t->ne[0]; i++) {
                        data[i] = (i + offset) % (int) n_expert;
                    }
                    std::shuffle(data.begin(), data.end(), rng);
                    ggml_backend_tensor_set(t, data.data(), r * t->nb[1], t->ne[0] * sizeof(int32_t));
                }
            } else {
                init_tensor_uniform(t, -1.0f, 1.0f);
            }
        }
    }
};

struct test_swiglu_mul_mat_id_reuse : public test_swiglu_mul_mat_id {
    ggml_tensor * shared_gate = nullptr;
    ggml_tensor * shared_up   = nullptr;
    ggml_tensor * routed_down = nullptr;

    test_swiglu_mul_mat_id_reuse(int64_t n_tokens)
        : test_swiglu_mul_mat_id(GGML_TYPE_Q4_0, 512, 128, 8, 4, n_tokens) {}

    std::string op_desc(ggml_tensor *) override { return "SWIGLU_MUL_MAT_ID_REUSE"; }
    bool use_graph_allocator() override { return true; }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        routed_down = test_swiglu_mul_mat_id::build_graph(ctx);
        if (mode == MODE_TEST) {
            ggml_build_forward_expand(gf, routed_down->src[1]);
        }

        // Mixed gate/up types keep both writes outside the CUDA producer fusion.
        ggml_tensor * x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, n_tokens);
        ggml_tensor * wg = ggml_new_tensor_2d(ctx, type, 256, m*n_used);
        ggml_tensor * wu = ggml_new_tensor_2d(ctx, GGML_TYPE_Q5_0, 256, m*n_used);
        ggml_tensor * wd = ggml_new_tensor_2d(ctx, type, m*n_used, m);
        shared_gate = ggml_mul_mat(ctx, wg, x);
        shared_up   = ggml_mul_mat(ctx, wu, x);
        ggml_tensor * shared_glu  = ggml_swiglu_split(ctx, shared_gate, shared_up);
        ggml_tensor * shared_down = ggml_mul_mat(ctx, wd, shared_glu);
        if (mode == MODE_TEST) {
            ggml_build_forward_expand(gf, shared_glu);
            ggml_build_forward_expand(gf, routed_down);
            ggml_build_forward_expand(gf, shared_down);
        }

        ggml_tensor * combined = ggml_view_2d(ctx, routed_down, m, n_tokens, routed_down->nb[2], 0);
        for (int64_t e = 1; e < n_used; ++e) {
            combined = ggml_add(ctx, combined, ggml_view_2d(ctx, routed_down, m, n_tokens, routed_down->nb[2], e*routed_down->nb[1]));
        }
        return ggml_add(ctx, combined, shared_down);
    }

    void initialize_tensors(ggml_context * ctx) override {
        if (mode == MODE_TEST) {
            // Fail if allocation changes stop exercising the output-overlap guard.
            GGML_ASSERT(routed_down->data == shared_gate->data || routed_down->data == shared_up->data);
        }
        test_swiglu_mul_mat_id::initialize_tensors(ctx);
    }
};

