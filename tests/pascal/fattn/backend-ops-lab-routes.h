// 0071: K q8_0 + V q4_0 on every lab attention route.
// Alex_C.T Pascal fork, D5 category "fattn". Fragment of tests/test-backend-ops/attention.cpp: included there at its old position (it uses the definitions above that point), not a standalone header. Moved verbatim; docs/backend/pascal/fattn.md.
    // local patch 0071: K q8_0 + V q4_0 on every lab route: GQA-6 (Qwen3.8: vec, lp0024 fold, 0067), GQA-8 (Qwen3.6: 0031),
    // prefill (0027 V8T), generic fused tile (short KV)
    for (int nr2 : { 6, 8, }) {
        for (int nb : { 1, 2, 3, 5, 16, 64, 128, 512, }) {
            for (int kv : { 512, 2048, 4096, 8192 + 77, }) {
                test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {nr2, 1}, kv, nb, true, false, 0, 0, GGML_PREC_F32,
                                                                GGML_TYPE_Q8_0, GGML_TYPE_Q4_0));
            }
        }
    }
    for (int nb : { 3, 8, }) {
        test_cases.emplace_back(new test_flash_attn_ext(128, 128, 4, {4, 1}, 1024, nb, true, false, 0, 0, GGML_PREC_F32,
                                                        GGML_TYPE_Q8_0, GGML_TYPE_Q4_0));
    }
    // The Pascal allocator must cover the mid-query F16 fallback and the native Q8 prefill route.
    for (int gqa : {6, 8}) {
        for (int queries : {16, 64, 128}) {
            test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {gqa, 1}, 2048, queries,
                true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
        }
    }
    // local patch 0111: every low-bit K/V pair on the Pascal DP4A routes -- decode / verify / short tiles (GQA 8), GQA-6 fold
    // (kv % 256 == 0), unaligned KV (ncols2 = 1 with bounds checks) and prefill (pre-pass tiles)
    for (ggml_type tk : { GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_IQ4_NL, }) {
        for (ggml_type tv : { GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_IQ4_NL, }) {
            if (tk == GGML_TYPE_Q8_0 && (tv == GGML_TYPE_Q8_0 || tv == GGML_TYPE_Q4_0)) {
                continue;
            }
            for (int nr2 : { 6, 8, }) {
                for (int nb : { 1, 2, 3, 5, 16, 128, }) {
                    for (int kv : { 4096, 8192 + 77, 16384, }) {
                        if (nb == 128 && kv == 16384) {
                            continue;
                        }
                        test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {nr2, 1}, kv, nb, true, false, 0, 0,
                                                                        GGML_PREC_F32, tk, tv));
                    }
                }
            }
        }
    }
    // 0256: head 128, the shapes that only GGML_CUDA_FATTN_DP2A_PV=1 keeps on the quantized cache (F16 copies without it)
    for (ggml_type tk : { GGML_TYPE_Q8_0, GGML_TYPE_IQ4_NL, }) {
        for (ggml_type tv : { GGML_TYPE_Q8_0, GGML_TYPE_IQ4_NL, }) {
            for (int nb : { 1, 2, 3, 5, 16, }) {
                for (int kv : { 1024, 8192, }) {
                    test_cases.emplace_back(new test_flash_attn_ext(128, 128, 2, {8, 1}, kv, nb, true, false, 0, 0, GGML_PREC_F32, tk, tv));
                }
            }
        }
    }
    // Pascal staged-V prefill (PRs #32/#35/#37): head 256, GQA 6 / 8, one KV head, n_kv >= 32768. nq 1024 takes the staged
    // kernel by default; nq 256 / 1000 take it only with GGML_CUDA_PASCAL_STAGED_PREFILL_WIDE=1. Slow on the CPU side.
    for (auto kv_types : std::vector<std::array<ggml_type, 2>>{ {GGML_TYPE_Q8_0, GGML_TYPE_Q8_0}, {GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_NL},
                                                                {GGML_TYPE_Q8_0, GGML_TYPE_IQ4_NL} }) {
        for (int nr2 : { 6, 8, }) {
            for (int nb : { 256, 1000, 1024, }) {
                if (nb != 1024 && (nr2 != 8 || kv_types[0] != kv_types[1])) {
                    continue;   // the wide shapes once per symmetric pair: each case is ~0.1-0.3 TFLOP on the CPU
                }
                test_cases.emplace_back(new test_flash_attn_ext(256, 256, 1, {nr2, 1}, 32768, nb, true, false, 0, 0, GGML_PREC_F32,
                                                                kv_types[0], kv_types[1]));
            }
        }
    }
    // local patch 0067: Qwen3.8 shape -- head 256, GQA 6, q8_0 K/V, decode / MTP verify, long KV (DP4A fold route)
    for (int nb : { 1, 2, 3, }) {
        for (int kv : { 4096, 8192, 8192 + 77, }) {
            test_cases.emplace_back(new test_flash_attn_ext(256, 256, 2, {6, 1}, kv, nb, true, false, 0, 0, GGML_PREC_F32,
                                                            GGML_TYPE_Q8_0, GGML_TYPE_Q8_0));
        }
    }
