// 0137 / 0200: chained MTP draft rounds.
// Alex_C.T Pascal fork, D5 category "spec". Fragment of common/speculative.cpp: included there at its old position (it uses the definitions above that point), not a standalone header. Moved verbatim; docs/backend/pascal/spec.md.
    int     lp137_state   = -1; // local patch 0137: device-side draft embeddings (LLAMA_LP137=0 disables), decided on first use
    std::mt19937 lp137_rng{0x0137u};
    bool lp137b_on() {   // stage B: chained draft steps on the devices (default; LLAMA_LP137=1 = table only)
        return common_lp137_level() >= 2 && lp137_on();
    }
    // one chained round for sequence sq; false = not done (the KV of the draft region is removed, the caller drafts as usual)
    // LLAMA_MTP_STEP_TIMING=1: host-side phases of the chained rounds, summed per request (see print_step_timing)
    bool    tm_on = [] { const char * e = getenv("LLAMA_MTP_STEP_TIMING"); return e && atoi(e) != 0; }();
    int64_t tm_rounds  = 0; // chained rounds
    int64_t tm_tokens  = 0; // draft tokens of those rounds
    int64_t tm_feed    = 0; // token row + h upload
    int64_t tm_steps   = 0; // wall time of the step decodes (llama side splits it)
    int64_t tm_results = 0; // sync + rows/ids/probs to the host
    int64_t tm_chain   = 0; // wall time of draft() for chained rounds
    int64_t tm_catchup = 0; // wall time of the catch-up decodes in process()
    int64_t tm_hfetch  = 0; // pending h row of the target to the host in process()
    int64_t tm_catchup_n = 0; // decode-sized catch-up decodes (separate or flushed)

    void tm_sync() {
        if (tm_on) {
            llama_synchronize(this->params.ctx_dft);
        }
    }

    void print_step_timing() override {
        if (!tm_on) {
            return;
        }
        std::array<int64_t, 20> v = {};
        const int32_t n = llama_mtp_step_timing(this->params.ctx_dft, v.data(), (int32_t) v.size(), true);
        if (n == (int32_t) v.size() && tm_tokens > 0) {
            const double d = (double) tm_tokens;
            auto u = [d](int64_t x) { return (double) x / d; };
            const int64_t * s = v.data();      // chained draft steps
            const int64_t * c = v.data() + 7;  // catch-up and other decodes
            int64_t s_sum = 0, c_sum = 0;
            for (int i = 0; i < 7; ++i) {
                s_sum += s[i];
                c_sum += c[i];
            }
            const int64_t host_other = tm_chain - tm_feed - tm_steps - tm_results;
            LOG_WRN("draft-mtp step timing: %lld rounds, %lld draft tokens, %lld step decodes (%lld rebuilds), %lld catch-up decodes "
                    "(%lld tokens, %lld rebuilds; decode-sized catch-ups per round %.2f) | us per draft token: step prep %.1f build %.1f inputs %.1f launch %.1f gpu %.1f "
                    "pick %.1f post %.1f = %.1f (wall %.1f) | feed %.1f results %.1f host %.1f | catch-up prep %.1f build %.1f "
                    "inputs %.1f launch %.1f gpu %.1f post %.1f = %.1f (wall %.1f) | h fetch %.1f | total %.1f\n",
                    (long long) tm_rounds, (long long) tm_tokens, (long long) v[14],
                    (long long) v[18], (long long) v[15], (long long) v[17], (long long) v[19],
                    tm_rounds > 0 ? (double) tm_catchup_n / (double) tm_rounds : 0.0,
                    u(s[0]), u(s[1]), u(s[2]), u(s[3]), u(s[4]), u(s[5]), u(s[6]), u(s_sum), u(tm_steps),
                    u(tm_feed), u(tm_results), u(host_other),
                    u(c[0]), u(c[1]), u(c[2]), u(c[3]), u(c[4]), u(c[6]), u(c_sum), u(tm_catchup),
                    u(tm_hfetch), u(tm_chain + tm_catchup + tm_hfetch));
        }
        tm_rounds = tm_tokens = tm_feed = tm_steps = tm_results = tm_chain = tm_catchup = tm_hfetch = 0;
        tm_catchup_n = 0;
    }

    void flush(llama_seq_id /*seq_id*/) override {
        reader_flush(); // 0239
    }

    bool lp137_chain(llama_seq_id sq, common_speculative_draft_params & dp, int n_steps) {
        auto * ctx_dft = this->params.ctx_dft;
        int64_t t0 = tm_on ? ggml_time_us() : 0;
        const llama_token row0 = llama_mtp_chain_token(ctx_dft, dp.id_last);

        if (!llama_mtp_chain_feed(ctx_dft, row0, pend(sq), (int32_t) n_embd)) {
            return false;
        }
        if (tm_on) {
            tm_sync();
            const int64_t t = ggml_time_us();
            tm_feed += t - t0;
            t0 = t;
        }
        std::uniform_real_distribution<float> uni(0.0f, 1.0f);
        bool ok = true;
        for (int s = 0; s < n_steps && ok; ++s) {
            llama_mtp_chain_step(ctx_dft, s + 1, dp.result_q ? uni(lp137_rng) : 0.0f); // greedy drafting: top candidate
            batch.clear();
            const int32_t idx = batch.add(row0, dp.pos0 + s, sq, true);
            batch.set_embd_state(idx, { pend(sq), 1, (size_t) n_embd });
            ok = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
        }
        if (tm_on) {
            const int64_t t = ggml_time_us();
            tm_steps += t - t0;
            t0 = t;
        }
        llama_mtp_chain_step(ctx_dft, 0, 0.0f);
        std::vector<int32_t> rows(n_steps), ids((size_t) n_steps*10);
        std::vector<float>   p((size_t) n_steps*10);
        ok = ok && llama_mtp_chain_results(ctx_dft, n_steps, rows.data(), ids.data(), p.data(), 10);
        if (tm_on) {
            tm_results += ggml_time_us() - t0;
            if (ok) {
                tm_rounds++;
                tm_tokens += n_steps;
            }
        }
        if (!ok) {
            llama_memory_seq_rm(llama_get_memory(ctx_dft), sq, dp.pos0, -1);
            return false;
        }
        auto & result = *dp.result;
        for (int s = 0; s < n_steps; ++s) {
            result.push_back(llama_mtp_chain_row_token(ctx_dft, rows[s]));
            if (dp.result_q) {
                std::vector<llama_token_data> q(10);
                for (int k = 0; k < 10; ++k) {
                    q[k] = { llama_mtp_chain_row_token(ctx_dft, ids[(size_t) s*10 + k]), 0.0f, p[(size_t) s*10 + k] };
                }
                dp.result_q->push_back(std::move(q));
            }
        }
        if ((int) result.size() < this->params.n_min) {
            result.clear();
        }
        return true;
    }
    bool lp137_on() {
        if (lp137_state < 0) {
            lp137_state = common_lp137_level() != 0 && !chain_heads && !is_mem_shared && llama_mtp_chain_init(this->params.ctx_dft) ? 1 : 0;
            if (lp137_state == 1) {
                PASCAL_FIRED("0137");
                PASCAL_FIRED_MODE("spec-execution", "auto");
            }
        }
        return lp137_state == 1;
    }
