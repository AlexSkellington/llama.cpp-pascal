#pragma once

#include "ggml-pascal-host-modes.h"
#include <algorithm>
#include <cstdlib>
#include <vector>

// local patch 0230: post-speculative warmup in llama-server
// common_init_from_params() runs target warmup before common_speculative_init(), which then
// enables nextn / layer_inp embeddings on ctx_tgt (setting sched_need_reserve = true) and
// leaves ctx_dft un-warmed. Deferring target warmup until after common_speculative_init()
// avoids running warmup twice while warming both ctx_tgt (prefill, 1-token decode, and
// speculative verify widths) and MTP/simple ctx_dft before request 1 arrives.

static inline bool lp0230_on() {
    static const bool on = [] {
        const char * e = std::getenv("LLAMA_SERVER_POST_SPEC_WARMUP");
        return PASCAL_ON("0230", !(e && std::atoi(e) == 0));
    }();
    return ggml_pascal_server_requests_on() && on;
}

static inline void lp0230_run_warmup(
        llama_model * model_tgt,
        llama_context * ctx_tgt,
        llama_context * ctx_dft,
        const llama_vocab * vocab,
        const common_params & params_base,
        common_init_result * llama_init,
        common_speculative * spec) {
    if (!model_tgt || !ctx_tgt || !vocab) {
        return;
    }

    PASCAL_FIRED("0230");
    PASCAL_FIRED_MODE("server-requests", "auto");

    const int64_t t0 = ggml_time_us();

    std::vector<llama_token> tmp;
    const llama_token bos = llama_vocab_bos(vocab);
    const llama_token eos = llama_vocab_eos(vocab);
    if (bos != LLAMA_TOKEN_NULL) {
        tmp.push_back(bos);
    }
    if (eos != LLAMA_TOKEN_NULL) {
        tmp.push_back(eos);
    }
    if (tmp.empty()) {
        tmp.push_back(0);
    }

    const auto set_zero_state = [](common_batch & batch, const llama_model * model, std::vector<float> & zeros) {
        zeros.assign(llama_model_n_embd_nextn(model), 0.0f);
        for (int32_t i = 0; i < batch.size(); ++i) {
            batch.set_embd_state(i, { zeros.data(), 1, zeros.size() });
        }
    };

    const auto run_seq_batch = [&](llama_context * ctx, const llama_model * state_model,
                                   int32_t pos0, int32_t n_toks, llama_token tok, bool all_logits) {
        common_batch batch(ctx);
        for (int32_t i = 0; i < n_toks; ++i) {
            batch.add(tok, pos0 + i, 0, all_logits || (i == n_toks - 1));
        }
        std::vector<float> zeros;
        if (state_model) {
            set_zero_state(batch, state_model, zeros);
        }
        llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
    };

    if (llama_model_has_encoder(model_tgt)) {
        common_batch batch = common_batch_get_one(ctx_tgt, tmp);
        llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_ENCODE, batch.get());
        llama_token dec_start = llama_model_decoder_start_token(model_tgt);
        if (dec_start == LLAMA_TOKEN_NULL) {
            dec_start = bos != LLAMA_TOKEN_NULL ? bos : 0;
        }
        tmp.clear();
        tmp.push_back(dec_start);
    }

    if (llama_model_has_decoder(model_tgt)) {
        const int32_t n_batch = std::max<int32_t>(1, (int32_t) params_base.n_batch);
        const int32_t n_ub    = std::max<int32_t>(1, (int32_t) llama_n_ubatch(ctx_tgt));
        const int32_t n_ctx   = std::max<int32_t>(1, (int32_t) llama_n_ctx_seq(ctx_tgt));
        const int32_t max_tok = std::min({ n_batch, n_ub, n_ctx });
        const llama_token tok = tmp[0];

        // 1) Multi-token prefill pass (up to 32 tokens): builds ub_table, reserves final post-spec
        //    scheduler, and loads prefill CUDA kernels before request 1.
        const int32_t n_pf = std::min<int32_t>(32, max_tok);
        run_seq_batch(ctx_tgt, model_tgt, 0, n_pf, tok, /*all_logits=*/false);

        // 2) Two consecutive 1-token decode passes (allows CUDA graph capture)
        int32_t pos = n_pf;
        if (pos + 2 <= n_ctx) {
            run_seq_batch(ctx_tgt, model_tgt, pos, 1, tok, /*all_logits=*/true);
            pos += 1;
            run_seq_batch(ctx_tgt, model_tgt, pos, 1, tok, /*all_logits=*/true);
            pos += 1;
        }

        // 3) Two consecutive speculative verify-width passes with all-token logits
        if (spec != nullptr) {
            const auto & dcfg = params_base.speculative.draft;
            const int32_t n_draft_start = (dcfg.n_adapt || dcfg.n_adapt_goodput)
                ? std::clamp<int32_t>(dcfg.n_adapt_min, 1, std::max<int32_t>(1, dcfg.n_max))
                : std::max<int32_t>(1, std::min<int32_t>(dcfg.n_max, 4));
            const int32_t n_ver = std::min<int32_t>(max_tok, 1 + n_draft_start);
            if (n_ver > 1 && pos + 2 * n_ver <= n_ctx) {
                run_seq_batch(ctx_tgt, model_tgt, pos, n_ver, tok, /*all_logits=*/true);
                pos += n_ver;
                run_seq_batch(ctx_tgt, model_tgt, pos, n_ver, tok, /*all_logits=*/true);
                pos += n_ver;
            }
        }
        llama_memory_clear(llama_get_memory(ctx_tgt), true);
    }

    // 4) Warm up MTP or standalone draft context (catch-up + 2x 1-token draft passes)
    if (spec != nullptr && ctx_dft != nullptr) {
        const auto & types = params_base.speculative.types;
        const bool is_mtp = std::find(types.begin(), types.end(), COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != types.end();
        const bool is_simple = std::find(types.begin(), types.end(), COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE) != types.end();
        if (is_mtp || is_simple) {
            const int32_t n_dft_ctx = std::max<int32_t>(1, (int32_t) llama_n_ctx_seq(ctx_dft));
            const llama_model * st_model = is_mtp ? model_tgt : nullptr;
            const int32_t n_dft_pf = std::min<int32_t>(8, std::min<int32_t>(n_dft_ctx, (int32_t) llama_n_ubatch(ctx_dft)));
            run_seq_batch(ctx_dft, st_model, 0, n_dft_pf, 0, /*all_logits=*/false);
            if (n_dft_pf + 2 <= n_dft_ctx) {
                run_seq_batch(ctx_dft, st_model, n_dft_pf,     1, 0, /*all_logits=*/true);
                run_seq_batch(ctx_dft, st_model, n_dft_pf + 1, 1, 0, /*all_logits=*/true);
            }
            llama_memory_clear(llama_get_memory(ctx_dft), true);
            llama_synchronize(ctx_dft);
            llama_perf_context_reset(ctx_dft);
        }
    }

    llama_memory_clear(llama_get_memory(ctx_tgt), true);
    llama_synchronize(ctx_tgt);
    llama_perf_context_reset(ctx_tgt);
    if (llama_init) {
        llama_init->reset_samplers();
    }

    SRV_INF("post-spec warmup finished in %.1f ms (0230)\n", (ggml_time_us() - t0) / 1000.0);
}
