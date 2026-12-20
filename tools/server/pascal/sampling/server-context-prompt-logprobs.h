// 0055: prompt-logprob rows per batch for one slot.
// Alex_C.T Pascal fork, D5 category "sampling". Fragment of tools/server/server-context.cpp: included there at its old position (it uses the definitions above that point), not a standalone header. Moved verbatim; docs/backend/pascal/sampling.md.
    // local patch 0055: prompt-logprob rows per batch for one slot = its share of the context's output rows
    // (server_output_limits sizes them for decoding: n_parallel * (1 + n_draft), e.g. 3 on the task models), max 512
    size_t vllm_plp_budget() const {
        const int32_t np = std::max(1, params_base.n_parallel);
        return (size_t) std::max(1, std::min(512, params_base.n_outputs_max / np));
    }

    // local patch 0055: vLLM prompt logprob entry of prompt position pi + 1, from the logits of batch row idx
    void vllm_prompt_logprob(server_slot & slot, int32_t idx, int32_t pi) {
        const int32_t n_prompt = slot.task->n_tokens();
        if (slot.vllm_plp.size() != (size_t) n_prompt) { slot.vllm_plp.assign(n_prompt, json()); }
        if (pi + 1 >= n_prompt) { return; }
        const llama_token tgt = slot.task->tokens[pi + 1];
        if (tgt == LLAMA_TOKEN_NULL) { return; }
        const float * lg = llama_get_logits_ith(slot.ctx_tgt, idx);
        if (lg == nullptr) { return; }
        const int n_vocab = llama_vocab_n_tokens(vocab);
        float mx = lg[0];
        for (int i = 1; i < n_vocab; ++i) { mx = std::max(mx, lg[i]); }
        double se = 0.0;
        for (int i = 0; i < n_vocab; ++i) { se += std::exp((double) lg[i] - mx); }
        const double lse = mx + std::log(se);
        auto entry = [&](llama_token id, int rank) {
            std::string piece = common_token_to_piece(slot.ctx_tgt, id, true);
            if (!vllm_utf8_ok(piece)) { piece = "\xEF\xBF\xBD"; }
            return json{{"logprob", (double) lg[id] - lse}, {"rank", rank}, {"decoded_token", piece}};
        };
        const float lt = lg[tgt];
        int rank = 1;
        for (int i = 0; i < n_vocab; ++i) { rank += lg[i] > lt; }
        json e = json::object();
        e[std::to_string(tgt)] = entry(tgt, rank);
        int k = slot.task->params.vllm.prompt_logprobs;
        k = k < 0 ? n_vocab : std::min(k, n_vocab);
        if (k > 0) {
            std::vector<llama_token> ids(n_vocab);
            for (int i = 0; i < n_vocab; ++i) { ids[i] = i; }
            std::partial_sort(ids.begin(), ids.begin() + k, ids.end(), [&](llama_token a, llama_token b) {
                return lg[a] > lg[b] || (lg[a] == lg[b] && a < b);
            });
            for (int r = 0; r < k; ++r) {
                const std::string key = std::to_string(ids[r]);
                if (!e.contains(key)) { e[key] = entry(ids[r], r + 1); }
            }
        }
        slot.vllm_plp[pi + 1] = std::move(e);
    }

