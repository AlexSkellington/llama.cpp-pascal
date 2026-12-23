// 0131: top-k shortcuts under a ban-only logit bias.
// Alex_C.T Pascal fork, D5 category "sampling". Fragment of common/sampling.cpp: included there at its old position (it uses the definitions above that point), not a standalone header. Moved verbatim; docs/backend/pascal/sampling.md.

    std::vector<float>   topk_heap{}; // local patch 0005 scratch
    std::vector<int32_t> topk_cand{}; // local patch 0005 v2 scratch

    // local patch 0131: chain = [logit-bias with only -INFINITY biases, top-k, ...] -> banned ids (sorted), state -1 = not derived
    int                      lp131_state = -1;
    std::vector<llama_token> lp131_ban{};
    std::vector<float>       lp131_vals{};

    llama_devs_row lp140_row{}; // local patch 0140 scratch

    bool lp131_ok(const llama_vocab * vocab) {
        if (lp131_state < 0) {
            lp131_state = 0;
            lp131_ban.clear();
            static const bool off = [] { const char * e = getenv("LLAMA_LP131"); return !PASCAL_ON("0131", !(e && atoi(e) == 0)); }();
            if (!off && llama_sampler_chain_n(chain) >= 2 &&
                    strcmp(llama_sampler_name(llama_sampler_chain_get(chain, 0)), "logit-bias") == 0 &&
                    strncmp(llama_sampler_name(llama_sampler_chain_get(chain, 1)), "top-k", 5) == 0) {
                // the same list common_sampler_init gave the logit-bias sampler: user biases + model suppress tokens
                bool all_inf = true;
                for (const auto & b : params.logit_bias) {
                    if (b.bias != -INFINITY) {
                        all_inf = false;
                        break;
                    }
                    lp131_ban.push_back(b.token);
                }
                int32_t n_sup = 0;
                const llama_token * sup = llama_vocab_get_suppress_tokens(vocab, &n_sup);
                for (int32_t i = 0; i < n_sup; i++) {
                    lp131_ban.push_back(sup[i]);
                }
                std::sort(lp131_ban.begin(), lp131_ban.end());
                lp131_ban.erase(std::unique(lp131_ban.begin(), lp131_ban.end()), lp131_ban.end());
                if (all_inf && !lp131_ban.empty() && lp131_ban.size() <= 32) {
                    lp131_state = 1;
                }
            }
        }
        return lp131_state == 1;
    }

    // cur holds every id >= the (k + n_banned)-th largest logit, in id order: drop the banned ids, keep the allowed ids >= the
    // k-th largest allowed logit (at least k allowed ids are always present)
    void lp131_filter(int32_t k) {
        size_t w = 0;
        for (size_t i = 0; i < cur.size(); i++) {
            if (!std::binary_search(lp131_ban.begin(), lp131_ban.end(), cur[i].id)) {
                cur[w++] = cur[i];
            }
        }
        cur.resize(w);
        if ((int32_t) w <= k) {
            return;
        }
        lp131_vals.resize(w);
        for (size_t i = 0; i < w; i++) {
            lp131_vals[i] = cur[i].logit;
        }
        std::nth_element(lp131_vals.begin(), lp131_vals.begin() + (k - 1), lp131_vals.end(), std::greater<float>());
        const float thr = lp131_vals[k - 1];
        size_t w2 = 0;
        for (size_t i = 0; i < w; i++) {
            if (cur[i].logit >= thr) {
                cur[w2++] = cur[i];
            }
        }
        cur.resize(w2);
    }

    // proof mode: the list the full-vocab path keeps (banned ids at -inf, allowed ids >= the k-th largest) must match cur
    void lp131_check(struct llama_context * ctx, int idx, int32_t k, int n_vocab) {
        static const bool on = [] { const char * e = getenv("LLAMA_LP131_CHECK"); return e && atoi(e) != 0; }();
        if (!on) {
            return;
        }
        const float * row = llama_get_logits_ith(ctx, idx);
        std::vector<float> v;
        v.reserve(n_vocab);
        for (int32_t id = 0; id < n_vocab; id++) {
            if (!std::binary_search(lp131_ban.begin(), lp131_ban.end(), id)) {
                v.push_back(row[id]);
            }
        }
        std::nth_element(v.begin(), v.begin() + (k - 1), v.end(), std::greater<float>());
        const float thr = v[k - 1];
        std::vector<int32_t> want;
        for (int32_t id = 0; id < n_vocab; id++) {
            if (row[id] >= thr && !std::binary_search(lp131_ban.begin(), lp131_ban.end(), id)) {
                want.push_back(id);
            }
        }
        bool same = want.size() == cur.size();
        for (size_t q = 0; same && q < want.size(); q++) {
            same = want[q] == cur[q].id && row[want[q]] == cur[q].logit;
        }
        static uint64_t n_ok = 0, n_bad = 0;
        same ? n_ok++ : n_bad++;
        if (!same || ((n_ok + n_bad) & 255) == 0) {
            LOG_WRN("LP131 CHECK %s: %llu ok, %llu mismatches (k %d, %zu banned, cur %zu, full %zu)\n",
                    same ? "ok" : "MISMATCH", (unsigned long long) n_ok, (unsigned long long) n_bad, k, lp131_ban.size(), cur.size(), want.size());
        }
    }
