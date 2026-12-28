// strided gate and view sum test cases.
// Alex_C.T Pascal fork, D5 category "fusion". Fragment of tests/test-backend-ops/fusion.cpp: included there at its old position (it uses the definitions above that point), not a standalone header. Moved verbatim; docs/backend/pascal/fusion.md.
// CONT(strided view) -> UNARY -> MUL: a gate interleaved per head with another projection (GGML_CUDA_FUSE_STRIDED_GATE)
struct test_cont_unary_mul : public test_case {
    const ggml_unary_op op;
    const int64_t hd, nh, nt;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return std::string("CONT_") + ggml_unary_op_name(op) + "_MUL";
    }
    bool run_whole_graph() override { return true; }
    std::string vars() override { return std::string("op=") + ggml_unary_op_name(op) + "," + VARS_TO_STR3(hd, nh, nt); }

    test_cont_unary_mul(ggml_unary_op op = GGML_UNARY_OP_SIGMOID, int64_t hd = 128, int64_t nh = 2, int64_t nt = 1)
        : op(op), hd(hd), nh(nh), nt(nt) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * qg = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2*hd, nh, nt);
        ggml_set_name(qg, "qg");
        ggml_tensor * gv = ggml_view_3d(ctx, qg, hd, nh, nt, qg->nb[1], qg->nb[2], hd*qg->nb[0]);
        ggml_tensor * g  = ggml_cont_2d(ctx, gv, hd*nh, nt);
        g = ggml_unary(ctx, g, op);
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hd*nh, nt);
        ggml_set_name(x, "x");
        ggml_tensor * out = ggml_mul(ctx, x, g);
        ggml_set_name(out, "out");
        return out;
    }
};

// CONT(slice 0) + slice 1 + ... [* scale]: a sum or mean over strided slices of one tensor (GGML_CUDA_FUSE_VIEW_SUM)
struct test_view_sum : public test_case {
    const int64_t d, n, nt;
    const bool with_scale;

    std::string op_desc(ggml_tensor * t) override {
        GGML_UNUSED(t);
        return "VIEW_SUM";
    }
    bool run_whole_graph() override { return true; }
    std::string vars() override { return VARS_TO_STR4(d, n, nt, with_scale); }

    test_view_sum(int64_t d = 256, int64_t n = 4, int64_t nt = 1, bool with_scale = true)
        : d(d), n(n), nt(nt), with_scale(with_scale) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * a = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d, n, nt);
        ggml_set_name(a, "a");
        ggml_tensor * cur = ggml_cont(ctx, ggml_view_2d(ctx, a, d, nt, a->nb[2], 0));
        for (int64_t t = 1; t < n; ++t) {
            cur = ggml_add(ctx, cur, ggml_view_2d(ctx, a, d, nt, a->nb[2], t*a->nb[1]));
        }
        if (with_scale) {
            cur = ggml_scale(ctx, cur, 1.0f/n);
        }
        ggml_set_name(cur, "out");
        return cur;
    }
};

