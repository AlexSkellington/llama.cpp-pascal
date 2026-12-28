// ggml_get_rows_raw test case.
// Alex_C.T Pascal fork, D5 category "fit". Fragment of tests/test-backend-ops/other.cpp: included there at its old position (it uses the definitions above that point), not a standalone header. Moved verbatim; docs/backend/pascal/fit.md.
// ggml_get_rows_raw (LLAMA_KV_PAGED): gather whole rows of a quantized / F16 cache, the result keeps the cache type.
// The source is a view of the first m rows of a wider cache, as the KV view of the pool is; rows are picked from a
// [r, t] index list, one list per token, as the paged attention gathers them.
struct test_get_rows_raw : public test_case {
    const ggml_type type;
    const int n; // row width
    const int m; // rows in the view
    const int r; // rows per token
    const int t; // tokens

    std::string vars() override {
        return VARS_TO_STR5(type, n, m, r, t);
    }

    test_get_rows_raw(ggml_type type = GGML_TYPE_IQ4_NL, int n = 512, int m = 300, int r = 256, int t = 2)
        : type(type), n(n), m(m), r(r), t(t) {}

    ggml_tensor * build_graph(ggml_context * ctx) override {
        ggml_tensor * cache = ggml_new_tensor_2d(ctx, type, n, m + 37);
        ggml_set_name(cache, "cache");
        ggml_tensor * view = ggml_view_2d(ctx, cache, n, m, cache->nb[1], 0);
        ggml_set_name(view, "view");

        ggml_tensor * rows = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, r, t);
        ggml_set_name(rows, "rows");

        ggml_tensor * out = ggml_get_rows_raw(ctx, view, ggml_reshape_1d(ctx, rows, r*t));
        out = ggml_reshape_4d(ctx, out, n/2, 2, r, t);
        ggml_set_name(out, "out");
        return out;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * tt = ggml_get_first_tensor(ctx); tt != NULL; tt = ggml_get_next_tensor(ctx, tt)) {
            if (ggml_is_view_op(tt->op)) {
                continue;
            }
            if (tt->type == GGML_TYPE_I32) {
                std::vector<int> data(ggml_nelements(tt));
                for (size_t i = 0; i < data.size(); i++) {
                    data[i] = rand() % m;
                }
                ggml_backend_tensor_set(tt, data.data(), 0, data.size() * sizeof(int));
            } else {
                init_tensor_uniform(tt);
            }
        }
    }
};

