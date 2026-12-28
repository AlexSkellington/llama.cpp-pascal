// GLU + matmul test list entries.
// Alex_C.T Pascal fork, D5 category "fusion". Fragment of tests/test-backend-ops/fusion.cpp: included there at its old position (it uses the definitions above that point), not a standalone header. Moved verbatim; docs/backend/pascal/fusion.md.
    // GLU feeding a batched matmul (the MMQ activation quantization fusion)
    for (ggml_glu_op glu_op : { GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU }) {
        for (ggml_type type : { GGML_TYPE_Q4_0, GGML_TYPE_Q2_K, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ1_S, GGML_TYPE_IQ2_S, GGML_TYPE_IQ4_NL }) {
            for (auto layout : {
                test_glu_mul_mat::LAYOUT_PACKED,
                test_glu_mul_mat::LAYOUT_PACKED_SWAPPED,
                test_glu_mul_mat::LAYOUT_SPLIT,
                test_glu_mul_mat::LAYOUT_SPLIT_STRIDED_UP,
                test_glu_mul_mat::LAYOUT_NONADJACENT}) {
                for (int64_t n : { 1, 4, 65 }) {
                    test_cases.emplace_back(new test_glu_mul_mat(glu_op, type, 768, 128, n, layout));
                }
            }
            test_cases.emplace_back(new test_glu_mul_mat(glu_op, type, 768, 128, 4,  test_glu_mul_mat::LAYOUT_SPLIT, true));
            test_cases.emplace_back(new test_glu_mul_mat(glu_op, type, 768, 128, 65, test_glu_mul_mat::LAYOUT_SPLIT, true));
        }
    }

    // GLU feeding a MUL_MAT_ID down projection (the routed MoE path)
    for (ggml_type type : { GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q8_0, GGML_TYPE_IQ4_NL }) {
        for (int64_t n_tokens : { 1, 4, 65, 2048 }) {
            test_cases.emplace_back(new test_swiglu_mul_mat_id(type, 640, 128, 8, 4, n_tokens));
        }
    }
    for (ggml_type type : { GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ2_S }) {
        for (int64_t n_tokens : { 4, 65 }) {
            test_cases.emplace_back(new test_swiglu_mul_mat_id(type, 2560, 64, 8, 4, n_tokens));
        }
    }

    for (int64_t n_tokens : { 65, 128, 512 }) {
        test_cases.emplace_back(new test_swiglu_mul_mat_id_reuse(n_tokens));
    }

    // Broadcast activations and inputs produced after the GLU.
    test_cases.emplace_back(new test_glu_mul_mat(GGML_GLU_OP_SWIGLU, GGML_TYPE_Q4_0, 640, 0, 65, test_glu_mul_mat::LAYOUT_SPLIT));
    test_cases.emplace_back(new test_swiglu_mul_mat_id(GGML_TYPE_Q4_0, 640, 0, 8, 4, 65));
    for (ggml_type type : { GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_IQ4_NL }) {
        for (int64_t broadcast : { 2, 4 }) {
            test_cases.emplace_back(new test_swiglu_mul_mat_id(type, 640, 128, 8, 4, 65, broadcast));
        }
        for (auto order : { test_swiglu_mul_mat_id::LATE_IDS, test_swiglu_mul_mat_id::LATE_IDS_VIEW,
                            test_swiglu_mul_mat_id::LATE_WEIGHT, test_swiglu_mul_mat_id::LATE_WEIGHT_VIEW,
                            test_swiglu_mul_mat_id::READY_IDS_VIEW, test_swiglu_mul_mat_id::READY_WEIGHT_VIEW,
                            test_swiglu_mul_mat_id::OVERWRITE_IDS, test_swiglu_mul_mat_id::OVERWRITE_IDS_VIEW,
                            test_swiglu_mul_mat_id::OVERWRITE_WEIGHT, test_swiglu_mul_mat_id::OVERWRITE_WEIGHT_VIEW,
                            test_swiglu_mul_mat_id::WRITE_OTHER_IDS }) {
            test_cases.emplace_back(new test_swiglu_mul_mat_id(type, 640, 128, 8, 4, 65, 1, order));
        }
    }

