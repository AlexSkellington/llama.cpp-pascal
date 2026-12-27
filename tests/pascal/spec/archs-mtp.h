// MTP fixture and draft catch-up checks.
// Alex_C.T Pascal fork, D5 category "spec". Fragment of tests/test-llama-archs.cpp: included there at its old position (it uses the definitions above that point), not a standalone header. Moved verbatim; docs/backend/pascal/spec.md.
// archs whose MTP graph only stores K/V when no output is requested (the draft catch-up)
static bool mtp_kv_store_only(const llm_arch arch) {
    return arch == LLM_ARCH_QWEN35 || arch == LLM_ARCH_QWEN35MOE || arch == LLM_ARCH_QWEN3NEXT || arch == LLM_ARCH_QWEN4EXP;
}

// the model fixture with one nextn (MTP) block after the trunk layers
static gguf_context_ptr get_gguf_ctx_mtp(const llm_arch arch, const bool moe) {
    gguf_context_ptr ret = get_gguf_ctx(arch, moe);
    const std::string key_block_count = llama_arch_kv_name(arch, LLM_KV_BLOCK_COUNT);
    const int64_t kid = gguf_find_key(ret.get(), key_block_count.c_str());
    GGML_ASSERT(kid >= 0);
    const uint32_t n_layer_all = gguf_get_val_u32(ret.get(), kid) + 1;
    gguf_set_val_u32(ret.get(), key_block_count.c_str(), n_layer_all);
    gguf_set_val_u32(ret.get(), llama_arch_kv_name(arch, LLM_KV_NEXTN_PREDICT_LAYERS).c_str(), 1);
    if (arch == LLM_ARCH_QWEN4EXP) {
        // Cover the sparse index and the KV writes of the extra MTP block.
        const std::vector<uint32_t> ratios(n_layer_all, 4);
        gguf_set_arr_data(ret.get(), llama_arch_kv_name(arch, LLM_KV_ATTENTION_COMPRESS_RATIOS).c_str(),
                GGUF_TYPE_UINT32, ratios.data(), ratios.size());
    }
    return ret;
}

// one MTP catch-up batch on a new MTP context, returns the KV state of seq 0 and the number of computed graph nodes
static std::vector<uint8_t> get_mtp_catchup_state(
        llama_model * model, const std::vector<llama_token> & tokens, const std::vector<float> & h, const ggml_type type_kv,
        const bool output, size_t & n_nodes) {
    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    ctx_params.n_ctx = 0;
    ctx_params.n_ubatch = 64;
    ctx_params.n_threads = 4;
    ctx_params.n_threads_batch = 4;
    ctx_params.type_k = type_kv;
    ctx_params.type_v = type_kv;
    ctx_params.cb_eval = [](struct ggml_tensor * /*t*/, bool ask, void * user_data) {
        if (ask) {
            (*(size_t *) user_data)++;
        }
        return false;
    };
    ctx_params.cb_eval_user_data = &n_nodes;
    n_nodes = 0;

    llama_context_ptr lctx(llama_init_from_model(model, ctx_params));
    if (!lctx) {
        throw std::runtime_error("failed to create MTP context");
    }
    llama_set_embeddings_nextn(lctx.get(), true, /*masked*/ true);

    const size_t n_embd = llama_model_n_embd_nextn(model);
    common_batch batch(lctx.get());
    for (uint32_t pos = 0; pos < tokens.size(); pos++) {
        const int32_t idx = batch.add(tokens[pos], pos, 0, output);
        batch.set_embd_state(idx, { h.data() + pos*n_embd, 1, n_embd });
    }
    if (llama_process(lctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        throw std::runtime_error("failed to decode MTP batch");
    }

    std::vector<uint8_t> state(llama_state_seq_get_size(lctx.get(), 0));
    if (llama_state_seq_get_data(lctx.get(), state.data(), state.size(), 0) != state.size()) {
        throw std::runtime_error("incomplete MTP sequence state");
    }
    return state;
}

// A preallocated KV cache cannot fall back to CPU for an unsupported in-place write.
static bool supports_iq4_nl_cache(ggml_backend_dev_t dev) {
    ggml_context_ptr ctx(ggml_init({ 4*ggml_tensor_overhead(), nullptr, true }));
    auto * cache = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_IQ4_NL, 256, 64);
    auto * rows  = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32,    256,  4);
    ggml_set_name(rows, "probe"); // test-hexagon-stub.py does not count this question as a rejected op of a graph
    auto * ids   = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I64,           4);
    return ggml_backend_dev_supports_op(dev, ggml_set_rows(ctx.get(), cache, rows, ids));
}

// a catch-up batch without outputs must store the same K/V as the full graph, with fewer nodes
static bool check_mtp_catchup(
        llama_model * model, const std::vector<llama_token> & tokens, const size_t seed, const float stdev,
        const std::vector<ggml_backend_dev_t> & devs) {
    std::vector<float> h(llama_model_n_embd_nextn(model)*tokens.size());
    std::mt19937 gen(seed);
    std::normal_distribution<float> dis(0.0f, stdev);
    for (float & v : h) {
        v = dis(gen);
    }

    bool ok = true;
    for (const ggml_type type_kv : { GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_IQ4_NL }) {
        if (type_kv == GGML_TYPE_IQ4_NL && !std::all_of(devs.begin(), devs.end(), supports_iq4_nl_cache)) {
            LOG_DBG("%s: backend does not support IQ4_NL SET_ROWS, skipping this cache format\n", __func__);
            continue;
        }
        size_t n_nodes_full = 0;
        size_t n_nodes_kv   = 0;
        const std::vector<uint8_t> state_full = get_mtp_catchup_state(model, tokens, h, type_kv, true,  n_nodes_full);
        const std::vector<uint8_t> state_kv   = get_mtp_catchup_state(model, tokens, h, type_kv, false, n_nodes_kv);
        if (state_full.empty() || state_kv != state_full) {
            LOG_ERR("%s: %s: the KV state differs from the full graph\n", __func__, ggml_type_name(type_kv));
            ok = false;
        }
        if (n_nodes_kv >= n_nodes_full) {
            LOG_ERR("%s: %s: %zu nodes without outputs, %zu with outputs\n", __func__, ggml_type_name(type_kv), n_nodes_kv, n_nodes_full);
            ok = false;
        }
    }
    return ok;
}

