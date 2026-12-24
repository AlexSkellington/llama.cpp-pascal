// 0053 / 0054 / 0055: vLLM request controls.
// Alex_C.T Pascal fork, D5 category "sampling". Fragment of tools/server/server-schema.cpp: included there at its old position (it uses the definitions above that point), not a standalone header. Moved verbatim; docs/backend/pascal/sampling.md.
    if (PASCAL_ON("0053", true)) {
    // ---- local patch 0053 (engine parity): vLLM request controls, vLLM semantics ----
    add((new field_json("min_tokens"))
        ->set_desc("vLLM: minimum output tokens before EOS, stop_token_ids or stop strings can end the generation")
        ->set_handler([&](field_eval_context & ctx, const json & data) {
            PASCAL_FIRED("0053");
            const int n = data.at("min_tokens").get<int>();
            if (n < 0) { throw std::runtime_error("min_tokens must be >= 0"); }
            ctx.params.vllm.min_tokens = n;
        }));
    add((new field_json("stop_token_ids"))
        ->set_desc("vLLM: token ids that end the generation")
        ->set_handler([&](field_eval_context & ctx, const json & data) {
            PASCAL_FIRED("0053");
            const auto & v = data.at("stop_token_ids");
            if (v.is_null()) { return; }
            const int n_vocab = llama_vocab_n_tokens(ctx.vocab);
            for (const auto & t : v) {
                const int id = t.get<int>();
                if (id < 0 || id >= n_vocab) { throw std::runtime_error("stop_token_ids: token id out of range"); }
                ctx.params.vllm.stop_token_ids.push_back(id);
            }
        }));
    add((new field_bool("include_stop_str_in_output", params.vllm.include_stop_str_in_output))
        ->set_desc("vLLM: keep the matched stop string in the output"));
    add((new field_bool("skip_special_tokens", params.vllm.skip_special_tokens))
        ->set_desc("vLLM: false renders special tokens in the output"));
    add((new field_bool("spaces_between_special_tokens", params.vllm.spaces_between_special_tokens))
        ->set_desc("vLLM: join rendered special tokens and the text around them with spaces"));
    add((new field_bool("include_reasoning", params.vllm.include_reasoning))
        ->set_desc("vLLM: false drops the reasoning from chat output"));
    add((new field_bool("return_token_ids", params.vllm.return_token_ids))
        ->set_desc("vLLM: return the generated token ids in choices[].token_ids"));
    add((new field_json("bad_words"))
        ->set_desc("vLLM: words that may not be generated (the word and its leading-space form; last token banned after a prefix match)")
        ->set_handler([&](field_eval_context & ctx, const json & data) {
            PASCAL_FIRED("0053");
            const auto & v = data.at("bad_words");
            if (v.is_null()) { return; }
            for (const auto & w : v) {
                const std::string s = w.get<std::string>();
                for (const std::string & variant : {s, std::string(" ") + s}) {
                    llama_tokens toks = common_tokenize(ctx.vocab, variant, false, false);
                    if (!toks.empty()) { ctx.params.vllm.bad_words.push_back(std::move(toks)); }
                }
            }
        }));
    add((new field_json("allowed_token_ids"))
        ->set_desc("vLLM: only these token ids may be generated")
        ->set_handler([&](field_eval_context & ctx, const json & data) {
            PASCAL_FIRED("0053");
            const auto & v = data.at("allowed_token_ids");
            if (v.is_null()) { return; }
            const int n_vocab = llama_vocab_n_tokens(ctx.vocab);
            std::vector<char> ok(n_vocab, 0);
            for (const auto & t : v) {
                const int id = t.get<int>();
                if (id < 0 || id >= n_vocab) { throw std::runtime_error("allowed_token_ids: token id out of range"); }
                ok[id] = 1;
            }
            for (int id = 0; id < n_vocab; ++id) {
                if (!ok[id]) { ctx.params.sampling.logit_bias.push_back({id, -INFINITY}); }
            }
        }));
    add((new field_json("repetition_penalty"))
        ->set_desc("vLLM: repetition penalty over the whole sequence (prompt + output)")
        ->set_handler([&](field_eval_context & ctx, const json & data) {
            PASCAL_FIRED("0053");
            if (data.at("repetition_penalty").is_null()) { return; }
            const float v = data.at("repetition_penalty").get<float>();
            if (data.contains("repeat_penalty") && data.at("repeat_penalty").get<float>() != v) {
                throw std::runtime_error("Conflicting controls: repetition_penalty and repeat_penalty");
            }
            ctx.params.sampling.penalty_repeat = v;
            if (v != 1.0f) { ctx.params.sampling.penalty_last_n = std::max(params_base.n_ctx, 1); }
        }));
    add((new field_json("cache_salt"))
        ->set_desc("vLLM: isolates the prefix cache; here the request reuses no cached prefix")
        ->set_handler([&](field_eval_context & ctx, const json & data) {
            PASCAL_FIRED("0053");
            if (!data.at("cache_salt").is_null()) { ctx.params.cache_prompt = false; }
        }));
    add((new field_json("truncate_prompt_tokens"))
        ->set_desc("vLLM: keep only the last K prompt tokens (-1 = context size)")
        ->set_handler([&](field_eval_context & ctx, const json & data) {
            PASCAL_FIRED("0053");
            if (data.at("truncate_prompt_tokens").is_null()) { return; }
            const int k = data.at("truncate_prompt_tokens").get<int>();
            if (k < -1 || k == 0) { throw std::runtime_error("truncate_prompt_tokens must be -1 or >= 1"); }
            ctx.params.vllm.truncate_prompt_tokens = k;
            ctx.params.vllm.truncate_right = json_value(data, "truncation_side", std::string("left")) == "right";
        }));
    add((new field_json("structured_outputs"))
        ->set_desc("vLLM: json / regex / choice / grammar / json_object / structural_tag constraints")
        ->set_handler([&](field_eval_context & ctx, const json & data) {
            PASCAL_FIRED("0053");
            if (data.at("structured_outputs").is_null()) { return; }
            vllm_structured(ctx.params, data.at("structured_outputs"));
        }));
    }
    if (PASCAL_ON("0054", true)) {
    // local patch 0054
    add((new field_json("repetition_detection"))
        ->set_desc("vLLM: end generation when an N-gram repeats min_count times at the end of the output")
        ->set_handler([&](field_eval_context & ctx, const json & data) {
            PASCAL_FIRED("0054");
            const auto & r = data.at("repetition_detection");
            if (r.is_null()) { return; }
            const int mx = json_value(r, "max_pattern_size", 0), mn = json_value(r, "min_pattern_size", 0), c = json_value(r, "min_count", 0);
            if (mx < 0 || mn < 0 || mn > mx) { throw std::runtime_error("max_pattern_size, min_pattern_size must be >=0, with min_pattern_size <= max_pattern_size"); }
            if (mx > 0 && c < 2) { throw std::runtime_error("min_count must be >= 2 to detect repetitive patterns"); }
            ctx.params.vllm.rep_max = mx; ctx.params.vllm.rep_min = mn; ctx.params.vllm.rep_count = c;
        }));
    add((new field_num("stream_interval", params.vllm.stream_interval))
        ->set_hard_limits(1, INT32_MAX)
        ->set_desc("vLLM: stream one chunk per N generated tokens"));
    add((new field_bool("return_prompt_text", params.vllm.return_prompt_text))
        ->set_desc("vLLM: include the templated prompt as prompt_text"));
    add((new field_bool("return_tokens_as_token_ids", params.vllm.return_tokens_as_token_ids))
        ->set_desc("vLLM: render logprob tokens as token_id:N"));
    add((new field_json("logprob_token_ids"))
        ->set_desc("vLLM: return logprobs for exactly these token ids at each generated position (requires logprobs)")
        ->set_handler([&](field_eval_context & ctx, const json & data) {
            PASCAL_FIRED("0054");
            const auto & v = data.at("logprob_token_ids");
            if (v.is_null() || v.empty()) { return; }
            if (!json_value(data, "logprobs", false) && json_value(data, "n_probs", 0) <= 0) {
                throw std::runtime_error("when using `logprob_token_ids`, `logprobs` must be set to true.");
            }
            const int n_vocab = llama_vocab_n_tokens(ctx.vocab);
            for (const auto & t : v) {
                const int id = t.get<int>();
                if (id < 0 || id >= n_vocab) { throw std::runtime_error("logprob_token_ids: token id out of range"); }
                ctx.params.vllm.logprob_token_ids.push_back(id);
            }
            if (ctx.params.sampling.n_probs <= 0) { ctx.params.sampling.n_probs = (int) ctx.params.vllm.logprob_token_ids.size(); }
        }));
    }
    if (PASCAL_ON("0055", true)) {
    // local patch 0055
    add((new field_json("prompt_logprobs"))
        ->set_desc("vLLM: logprobs of every prompt token plus the top-k (-1 = whole vocabulary)")
        ->set_handler([&](field_eval_context & ctx, const json & data) {
            PASCAL_FIRED("0055");
            const auto & v = data.at("prompt_logprobs");
            if (v.is_null()) { return; }
            const int k = v.get<int>();
            if (k < -1) { throw std::runtime_error("`prompt_logprobs` must be a positive value or -1."); }
            if (json_value(data, "stream", false)) { throw std::runtime_error("`prompt_logprobs` are not available when `stream=True`."); }
            const int eff = k == -1 ? llama_vocab_n_tokens(ctx.vocab) : k; // vLLM max_logprobs (20 on our engine)
            if (eff > 20) { throw std::runtime_error("Requested prompt logprobs of " + std::to_string(eff) + ", which is greater than max allowed: 20"); }
            ctx.params.vllm.prompt_logprobs = k;
        }));
    for (const char * g : {"guided_json", "guided_regex", "guided_choice", "guided_grammar"}) {
        add((new field_json(g))
            ->set_desc("vLLM (legacy name of structured_outputs)")
            ->set_handler([&, g](field_eval_context & ctx, const json & data) {
                if (data.at(g).is_null()) { return; }
                json so = json::object();
                so[std::string(g).substr(7)] = data.at(g);
                for (const char * opt : {"guided_whitespace_pattern"}) {
                    if (data.contains(opt)) { so["whitespace_pattern"] = data.at(opt); }
                }
                vllm_structured(ctx.params, so);
            }));
    }
    }
