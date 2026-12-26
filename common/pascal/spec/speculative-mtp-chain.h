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
            LOG_WRN("draft-mtp step timing: %lld rounds (%lld folded, %lld flushed), %lld draft tokens, %lld step decodes (%lld rebuilds), %lld catch-up decodes "
                    "(%lld tokens, %lld rebuilds; decode-sized catch-ups per round %.2f) | us per draft token: step prep %.1f build %.1f inputs %.1f launch %.1f gpu %.1f "
                    "pick %.1f post %.1f = %.1f (wall %.1f) | feed %.1f results %.1f host %.1f | catch-up prep %.1f build %.1f "
                    "inputs %.1f launch %.1f gpu %.1f post %.1f = %.1f (wall %.1f) | h fetch %.1f | total %.1f\n",
                    (long long) tm_rounds, (long long) tm_folded, (long long) tm_flushed, (long long) tm_tokens, (long long) v[14],
                    (long long) v[18], (long long) v[15], (long long) v[17], (long long) v[19],
                    tm_rounds > 0 ? (double) tm_catchup_n / (double) tm_rounds : 0.0,
                    u(s[0]), u(s[1]), u(s[2]), u(s[3]), u(s[4]), u(s[5]), u(s[6]), u(s_sum), u(tm_steps),
                    u(tm_feed), u(tm_results), u(host_other),
                    u(c[0]), u(c[1]), u(c[2]), u(c[3]), u(c[4]), u(c[6]), u(c_sum), u(tm_catchup),
                    u(tm_hfetch), u(tm_chain + tm_catchup + tm_hfetch));
        }
        tm_rounds = tm_tokens = tm_feed = tm_steps = tm_results = tm_chain = tm_catchup = tm_hfetch = 0;
        tm_folded = tm_flushed = tm_catchup_n = 0;
    }

    // LLAMA_MTP_OPT_FOLD_CATCHUP=1: process() does not decode a decode-sized target batch of one sequence in the draft
    // context. It keeps the tokens, positions and h rows on the host; the first chained step of the next draft() decodes
    // the accepted rows (positions < pos0) together with the new token as one ubatch with one output, so a round of N
    // draft tokens runs N MTP graphs instead of N + 1. Rejected rows are never written (today they are written and then
    // removed by the server's seq_rm from pos0). Anything that cannot fold decodes the kept rows on its own first (flush).
    // LLAMA_MTP_FOLD_MAX = largest target batch that is deferred (default 3 = drafts of up to 2 tokens). A separate
    // catch-up runs on the devices while the host samples and accepts the target rows, so it is partly hidden; folded,
    // its rows are on the critical path of the chain, and each extra row adds MoE expert reads. Long drafts (edits: 4
    // drafted, nearly all accepted) keep the separate catch-up; short ones save the whole graph
    bool    fold_on  = [] { const char * e = getenv("LLAMA_MTP_OPT_FOLD_CATCHUP"); return e && atoi(e) != 0; }();
    int32_t fold_max = [] { const char * e = getenv("LLAMA_MTP_FOLD_MAX"); return e ? std::max(1, atoi(e)) : 3; }();
    struct fold_rec {
        bool                     valid  = false;
        std::vector<llama_token> tok;
        std::vector<llama_pos>   pos;
        std::vector<float>       h;      // [n][n_embd] h paired with each token
        std::vector<float>       tgt;    // [n][n_embd] target rows of the batch (row k = h after token k)
        int32_t                  n_keep = -1; // rows confirmed by accept(), -1 = not known
    };
    std::vector<fold_rec> fold;
    common_batch          batch_fold; // flushes only, so that they never touch the draft batch being built
    int64_t tm_folded  = 0; // rounds whose catch-up went into the first step
    int64_t tm_flushed = 0; // deferred catch-ups decoded on their own

    // decodes the kept rows of seq below position lim on their own; false = the decode failed
    bool fold_flush(llama_seq_id s, llama_pos lim) {
        auto & r = fold[s];
        if (!r.valid) {
            return true;
        }
        r.valid = false;
        int n = 0;
        while (n < (int) r.pos.size() && r.pos[n] < lim && (r.n_keep < 0 || n < r.n_keep)) {
            n++;
        }
        if (n == 0) {
            return true;
        }
        auto * ctx_dft = this->params.ctx_dft;
        if (!fold_continues(s, r.pos[0])) {
            // the draft memory moved on (restore, new prompt): the rows no longer continue it
            SPC_WRN("draft-mtp fold: %d deferred rows of seq %d at pos %d dropped (draft memory ends at %d)\n", n, (int) s,
                    (int) r.pos[0], (int) llama_memory_seq_pos_max(llama_get_memory(ctx_dft), s));
            return true;
        }
        if (tm_on) {
            tm_sync();
        }
        const int64_t t0 = tm_on ? ggml_time_us() : 0;
        llama_mtp_chain_step(ctx_dft, 0, 0.0f);
        batch_fold.clear();
        for (int i = 0; i < n; ++i) {
            const int32_t idx = batch_fold.add(r.tok[i], r.pos[i], s, false);
            batch_fold.set_embd_state(idx, { r.h.data() + (size_t) i * n_embd, 1, (size_t) n_embd });
        }
        const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_fold.get());
        if (rc != 0) {
            SPC_ERR("draft-mtp fold: flush of %d rows at pos %d failed rc=%d\n", n, (int) r.pos[0], (int) rc);
            return false;
        }
        // local patch 0200: a flush only happens on a step without a draft (about once per answer). Wait for it, so that the
        // sampling of the target rows and the next target decode never run beside its all-reduces
        static const bool lp200 = [] { const char * e = getenv("LLAMA_SPEC_SYNC_DFT"); return PASCAL_ON("0200", !(e && atoi(e) == 0)); }();
        if (lp200) {
            PASCAL_FIRED("0200");
            llama_synchronize(ctx_dft);
        }
        if (kv_win > 0) {
            kv_win_trim();
        }
        if (tm_on) {
            tm_sync();
            tm_catchup += ggml_time_us() - t0;
            tm_catchup_n++;
            tm_flushed++;
        }
        return true;
    }

    // the kept rows can go in after the draft memory of seq: right after its last position, or (M-RoPE, where an image
    // advances the positions past the cells it adds) anywhere after it, the same rule llama_decode checks
    bool fold_gap_ok = false;
    bool fold_continues(llama_seq_id s, llama_pos p0) const {
        const llama_pos pmax = llama_memory_seq_pos_max(llama_get_memory(this->params.ctx_dft), s);
        return pmax == p0 - 1 || (fold_gap_ok && pmax < p0);
    }

    void flush(llama_seq_id seq_id) override {
        reader_flush(); // 0241
        if (fold_on && seq_id >= 0 && seq_id < (llama_seq_id) n_seq && fold[seq_id].valid) {
            // rows the target memory no longer holds (rejected, truncated) are not written
            const llama_pos lim = llama_memory_seq_pos_max(llama_get_memory(this->params.ctx_tgt), seq_id) + 1;
            fold_flush(seq_id, lim);
        }
    }

    bool lp137_chain(llama_seq_id sq, common_speculative_draft_params & dp, int n_steps) {
        auto * ctx_dft = this->params.ctx_dft;
        int64_t t0 = tm_on ? ggml_time_us() : 0;
        const llama_token row0 = llama_mtp_chain_token(ctx_dft, dp.id_last);

        // LLAMA_MTP_OPT_FOLD_CATCHUP: the kept rows end right before pos0 and continue the draft memory -> step 1 decodes them
        int n_fold = 0;
        if (fold_on && fold[sq].valid) {
            auto & r = fold[sq];
            while (n_fold < (int) r.pos.size() && r.pos[n_fold] < dp.pos0 && (r.n_keep < 0 || n_fold < r.n_keep)) {
                n_fold++;
            }
            const bool ok_fold = n_fold > 0 && r.pos[n_fold - 1] == dp.pos0 - 1 && fold_continues(sq, r.pos[0]);
            if (!ok_fold) {
                n_fold = 0;
                if (!fold_flush(sq, dp.pos0)) {
                    return false;
                }
            }
        }
        // a folded step 1 does not read the fed row, but the feed also refuses a backend the chain cannot sample on
        if (!llama_mtp_chain_feed(ctx_dft, row0, n_fold > 0 ? nullptr : pending_h[sq].data(), (int32_t) n_embd)) {
            if (n_fold > 0) {
                fold_flush(sq, dp.pos0);
            }
            return false;
        }
        if (tm_on) {
            tm_sync();
            const int64_t t = ggml_time_us();
            tm_feed += t - t0;
            t0 = t;
        }
        if (n_fold > 0) {
            fold[sq].valid = false;
            // trim before the decode: the draft memory ends at pos0 - n_fold here (today: after the catch-up)
            if (kv_win > 0) {
                kv_win_trim();
            }
        }
        std::uniform_real_distribution<float> uni(0.0f, 1.0f);
        bool ok = true;
        for (int s = 0; s < n_steps && ok; ++s) {
            llama_mtp_chain_step(ctx_dft, s + 1, dp.result_q ? uni(lp137_rng) : 0.0f); // greedy drafting: top candidate
            batch.clear();
            if (s == 0 && n_fold > 0) {
                // the accepted rows of the last target batch (no output), then the new token with real ids: a multi-row
                // ubatch embeds from tok_embd and reads its h rows from the host, the device pick takes its one output
                const auto & r = fold[sq];
                for (int i = 0; i < n_fold; ++i) {
                    const int32_t ii = batch.add(r.tok[i], r.pos[i], sq, false);
                    batch.set_embd_state(ii, { r.h.data() + (size_t) i * n_embd, 1, (size_t) n_embd });
                }
                const int32_t idx = batch.add(dp.id_last, dp.pos0, sq, true);
                batch.set_embd_state(idx, { pending_h[sq].data(), 1, (size_t) n_embd });
                ok = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
                if (!ok) {
                    // the failed ubatch was removed from the draft memory: put the accepted rows in on their own
                    fold[sq].valid = true;
                    if (!fold_flush(sq, dp.pos0)) {
                        llama_mtp_chain_step(ctx_dft, 0, 0.0f);
                        return false;
                    }
                } else if (tm_on) {
                    tm_folded++;
                }
                continue;
            }
            const int32_t idx = batch.add(row0, dp.pos0 + s, sq, true);
            batch.set_embd_state(idx, { pending_h[sq].data(), 1, (size_t) n_embd });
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
        // LLAMA_MTP_OPT_RESULTS_ASYNC=1: a greedy round reads the drafted rows only
        static const bool opt_res = [] { const char * e = getenv("LLAMA_MTP_OPT_RESULTS_ASYNC"); return e && atoi(e) != 0; }();
        const bool rows_only = opt_res && !dp.result_q;
        ok = ok && llama_mtp_chain_results(ctx_dft, n_steps, rows.data(), rows_only ? nullptr : ids.data(), rows_only ? nullptr : p.data(), 10);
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
            }
        }
        return lp137_state == 1;
    }
