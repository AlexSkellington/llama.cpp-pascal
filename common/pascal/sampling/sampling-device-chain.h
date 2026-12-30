// 0140: the sampler chain on the devices.
// Alex_C.T Pascal fork, D5 category "sampling". Fragment of common/sampling.cpp: included there at its old position (it uses the definitions above that point), not a standalone header. Moved verbatim; docs/backend/pascal/sampling.md.

// ---- local patch 0140: the chain runs on the devices (tensor split); the host keeps only the grammar parser -----------

static bool lp140_on() {
    static const bool on = [] { const char * e = getenv("LLAMA_LP140"); return PASCAL_ON("0140", !(e && atoi(e) == 0)); }();
    return on && ggml_pascal_mode_on(ggml_pascal_sampling_device_mode());
}

static bool lp140_check_on() {
    static const bool on = [] { const char * e = getenv("LLAMA_LP140_CHECK"); return e && atoi(e) != 0; }();
    return on;
}

// rows sampled on the devices / on the host by reason; a summary every 4096 rows
static void lp140_count(int32_t reason, bool grammar_resample = false) {
    static std::atomic<uint64_t> by[64];
    static std::atomic<uint64_t> total{0}, gram{0};
    by[reason >= 0 && reason < 64 ? reason : 63]++;
    gram += grammar_resample ? 1 : 0;
    static const uint64_t every = [] { const char * e = getenv("LLAMA_LP140_STATS"); return (uint64_t) (e ? std::max(1, atoi(e)) : 4096); }();
    if ((++total % every) == 0) {
        std::string s;
        for (int r = 1; r < 64; ++r) {
            const uint64_t n = by[r].load();
            if (n) { s += string_format(" %s=%llu", llama_devs_reason_str(r), (unsigned long long) n); }
        }
        const uint64_t bk = by[LLAMA_DEVS_BACKEND_SAMPLED].load();   // local patch 0164b: GPU, not host
        LOG_INF("lp140: %llu rows sampled on the devices (%llu grammar resamples), %llu by the upstream backend sampler, "
                "%llu on the host%s\n",
                (unsigned long long) by[0].load(), (unsigned long long) gram.load(), (unsigned long long) bk,
                (unsigned long long) (total.load() - by[0].load() - bk), s.c_str());
    }
}

static void lp140_adopt(common_sampler * g, const llama_devs_row & row) {
    g->cur.assign(row.data, row.data + row.n);
    g->cur_p = { g->cur.data(), g->cur.size(), row.selected, row.sorted != 0 };
}

// proof mode: the host chain on the full vocabulary (same chain state, same draw) must give the same result
static void lp140_check(common_sampler * g, llama_context * ctx, int idx, llama_sampler * ref_chain, const llama_devs_row & row, bool masked) {
    static std::atomic<uint64_t> n_all{0}, n_exact{0}, n_ties{0}, n_tol{0}, n_sel{0}, n_set{0}, n_bnd{0};
    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx));
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const float * logits = llama_get_logits_ith(ctx, idx);
    std::vector<llama_token_data> ref(n_vocab);
    for (int t = 0; t < n_vocab; ++t) { ref[t] = { t, logits[t], 0.0f }; }
    llama_token_data_array a = { ref.data(), ref.size(), -1, false };
    if (masked) {
        llama_sampler_apply(g->rbudget, &a);
        llama_sampler_apply(g->grmr, &a);
    }
    llama_sampler_apply(ref_chain, &a);

    // entries that carry probability (zero-probability tails may differ: e.g. temperature 0 keeps arbitrary -inf entries)
    auto live = [](const llama_token_data * d, size_t n) {
        std::vector<llama_token_data> v;
        for (size_t i = 0; i < n; ++i) { if (d[i].logit != -INFINITY) { v.push_back(d[i]); } }
        return v;
    };
    const auto lr = live(a.data, a.size);
    const auto ld = live(row.data, (size_t) row.n);
    const llama_token sel_ref = a.selected >= 0 ? a.data[a.selected].id : -1;
    const llama_token sel_dev = row.selected >= 0 ? row.data[row.selected].id : -1;
    bool same_order = lr.size() == ld.size(), same_set = lr.size() == ld.size(), close = true;
    for (size_t i = 0; same_order && i < lr.size(); ++i) { same_order = lr[i].id == ld[i].id; }
    if (same_set && !same_order) {
        std::vector<llama_token> x, y;
        for (const auto & e : lr) { x.push_back(e.id); }
        for (const auto & e : ld) { y.push_back(e.id); }
        std::sort(x.begin(), x.end()); std::sort(y.begin(), y.end());
        same_set = x == y;
    }
    if (same_set) {
        std::unordered_map<llama_token, std::pair<float, float>> m;
        for (const auto & e : lr) { m[e.id] = { e.logit, e.p }; }
        for (const auto & e : ld) {
            const auto & r = m[e.id];
            close = close && fabsf(r.first - e.logit) <= 1e-5f*std::max(1.0f, fabsf(r.first)) && fabsf(r.second - e.p) <= 2e-6f;
        }
    }
    n_all++;
    const char * verdict = nullptr;
    // open top-p: the host sums the whole vocabulary in single precision and loses the tail mass, the devices do not; the
    // same tokens and logits in the same order with only the cut differing is that rounding, not a defect
    bool prefix = !same_set;
    for (size_t i = 0; prefix && i < std::min(lr.size(), ld.size()); ++i) { prefix = lr[i].id == ld[i].id && lr[i].logit == ld[i].logit; }
    // ... and the shared tokens' probabilities differ by exactly the renormalization over the different cut:
    // host p / device p = (1 - host mass beyond the shared tokens) / (1 - device mass beyond them)
    if (prefix && !lr.empty() && !ld.empty() && ld[0].p > 0.0f) {
        const size_t m = std::min(lr.size(), ld.size());
        double eh = 0.0, ed = 0.0;
        for (size_t i = m; i < lr.size(); ++i) { eh += lr[i].p; }
        for (size_t i = m; i < ld.size(); ++i) { ed += ld[i].p; }
        const double f = ed < 1.0 ? (1.0 - eh)/(1.0 - ed) : 0.0;
        for (size_t i = 0; prefix && i < m; ++i) {
            prefix = ld[i].p > 0.0f && fabs((double) lr[i].p / ld[i].p - f) <= 1e-4*f;
        }
    }
    if (!same_set && prefix)    { n_bnd++; }
    else if (!same_set)         { n_set++; verdict = "SET"; }
    else if (sel_ref != sel_dev){ n_sel++; verdict = "SELECTED"; }
    else if (!close)            { n_tol++; verdict = "TOLERANCE"; }
    else if (!same_order)       { n_ties++; }
    else                        { n_exact++; }
    if (verdict && (n_set + n_sel + n_tol) <= 64) {
        std::string s;
        for (size_t i = 0; i < std::min<size_t>(8, std::max(lr.size(), ld.size())); ++i) {
            s += string_format(" [%zu host %d %.6g %.6g | dev %d %.6g %.6g]", i,
                    i < lr.size() ? lr[i].id : -1, i < lr.size() ? lr[i].logit : 0.0f, i < lr.size() ? lr[i].p : 0.0f,
                    i < ld.size() ? ld[i].id : -1, i < ld.size() ? ld[i].logit : 0.0f, i < ld.size() ? ld[i].p : 0.0f);
        }
        LOG_WRN("lp140 CHECK %s idx %d: host n %zu sel %d, dev n %zu sel %d%s%s\n", verdict, idx, lr.size(), sel_ref,
                ld.size(), sel_dev, masked ? " (grammar)" : "", s.c_str());
    }
    if ((n_all & 255) == 0) {
        LOG_WRN("lp140 CHECK %llu rows: exact %llu, tie-order %llu, tolerance %llu, selected-differs %llu, set-differs %llu, open-boundary %llu\n",
                (unsigned long long) n_all.load(), (unsigned long long) n_exact.load(), (unsigned long long) n_ties.load(),
                (unsigned long long) n_tol.load(), (unsigned long long) n_sel.load(), (unsigned long long) n_set.load(),
                (unsigned long long) n_bnd.load());
    }
}

// rows of one verify in one launch (row r sees the draft prefix draft[0..r))
static void lp140_prepare(common_sampler * g, llama_context * ctx, const std::vector<int> & idxs, const llama_tokens & draft) {
    if (!lp140_on() || idxs.size() < 2) {
        return;
    }
    llama_devs_prepare(ctx, g->chain, idxs.data(), (int32_t) idxs.size(), draft.data());
}

// true = the devices sampled row idx (cur_p holds the chain's result, the chain's draw is consumed)
// The caller does not wait for the devices first: the launch goes in right behind the graph, so they do not stand idle while the
// host prepares it. Every path that reads results waits by itself.
static bool lp140_try(common_sampler * g, llama_context * ctx, int idx, bool grammar_first, llama_token & id) {
    if (!lp140_on()) {
        return false;
    }
    const bool gapply = grammar_should_apply(g);
    if (grammar_first && gapply) {
        lp140_count(LLAMA_DEVS_GRAMMAR_FIRST);
        return false;
    }
    if (g->rbudget && common_reasoning_budget_get_state(g->rbudget) == REASONING_BUDGET_FORCING) {
        lp140_count(LLAMA_DEVS_RBUDGET_FORCING);
        return false;
    }
    // local patch 0164b: the upstream backend sampler picked the token or filtered the candidates on the GPU already
    if (llama_devs_backend_samplers(ctx) && (llama_get_sampled_token_ith(ctx, idx) != LLAMA_TOKEN_NULL || llama_get_sampled_candidates_count_ith(ctx, idx) > 0)) {
        lp140_count(LLAMA_DEVS_BACKEND_SAMPLED);
        return false;
    }
    llama_sampler * ref = lp140_check_on() ? llama_sampler_clone(g->chain) : nullptr;
    llama_devs_row & row = g->lp140_row;
    const int32_t st = llama_devs_sample_ith(ctx, g->chain, idx, nullptr, 0, &row);
    if (st != LLAMA_DEVS_OK) {
        lp140_count(st);
        llama_sampler_free(ref);
        return false;
    }
    if (ref) {
        lp140_check(g, ctx, idx, ref, row, false);
        llama_sampler_free(ref);
    }
    lp140_adopt(g, row);
    id = g->cur_p.data[g->cur_p.selected].id;
    if (grammar_first || !gapply) {
        lp140_count(LLAMA_DEVS_OK);
        return true;
    }

    // grammar-based rejection sampling, as on the host
    {
        llama_token_data       single_token_data       = { id, 1.0f, 0.0f };
        llama_token_data_array single_token_data_array = { &single_token_data, 1, -1, false };
        llama_sampler_apply(g->grmr, &single_token_data_array);
        if (single_token_data_array.data[0].logit != -INFINITY) {
            lp140_count(LLAMA_DEVS_OK);
            return true;
        }
    }

    // resample: the grammar judges the device candidates, the devices run the chain on what it allows (exactness is proven
    // on the device: enough allowed tokens above the frontier)
    const llama_token * cids = nullptr; const float * cvals = nullptr;
    const int32_t nc = llama_devs_candidates_ith(ctx, idx, &cids, &cvals);
    if (nc > 0) {
        std::vector<llama_token_data> arr(nc);
        for (int32_t i = 0; i < nc; ++i) { arr[i] = { cids[i], cvals[i], 0.0f }; }
        llama_token_data_array a = { arr.data(), arr.size(), -1, false };
        llama_sampler_apply(g->rbudget, &a);
        llama_sampler_apply(g->grmr, &a);
        std::vector<llama_token> dis;
        for (int32_t i = 0; i < nc; ++i) {
            if (arr[i].logit == -INFINITY && cvals[i] != -INFINITY) { dis.push_back(arr[i].id); }
        }
        if (!dis.empty()) {
            llama_sampler * ref2 = lp140_check_on() ? llama_sampler_clone(g->chain) : nullptr;
            const int32_t st2 = llama_devs_sample_ith(ctx, g->chain, idx, dis.data(), (int32_t) dis.size(), &row);
            if (st2 == LLAMA_DEVS_OK) {
                if (ref2) {
                    lp140_check(g, ctx, idx, ref2, row, true);
                    llama_sampler_free(ref2);
                }
                lp140_adopt(g, row);
                id = g->cur_p.data[g->cur_p.selected].id;
                lp140_count(LLAMA_DEVS_OK, true);
                return true;
            }
            llama_sampler_free(ref2);
        }
    }

    // the host resample (the same code as common_sampler_sample's)
    lp140_count(LLAMA_DEVS_GRAMMAR_FALLBACK);
    g->set_logits(ctx, idx, false);
    llama_sampler_apply(g->rbudget, &g->cur_p);
    if (grammar_should_apply(g)) {
        llama_sampler_apply(g->grmr, &g->cur_p);
    }
    llama_sampler_apply(g->chain, &g->cur_p);
    GGML_ASSERT(g->cur_p.selected != -1 && "no selected token during sampling - check your sampling configuration");
    id = g->cur_p.data[g->cur_p.selected].id;
    return true;
}

// local patch 0143 proof mode: the host's accept test / residual draw on the same candidates and draws as the device decision
static void lp143_check(common_sampler * g, const llama_token_data_array * cur_p, const std::vector<llama_token_data> & q,
                        llama_token dr, int32_t dec, llama_token rid, int32_t db, int32_t da) {
    static std::atomic<uint64_t> n_all{0}, n_bad{0};
    std::mt19937 r = g->rng;
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);
    auto q_of = [&](llama_token id) { for (const auto & e : q) { if (e.id == id) { return e.p; } } return 0.0f; };
    const float q_x = q_of(dr);
    float p_x = 0.0f;
    for (size_t k = 0; k < cur_p->size; ++k) { if (cur_p->data[k].id == dr) { p_x = cur_p->data[k].p; break; } }
    int32_t used = 0, hd = 0;
    llama_token hid = -1;
    if (q_x > 0.0f && (p_x >= q_x || (++used, uni(r) < p_x / q_x))) {
        hd = 1;
    } else {
        float sum = 0.0f; llama_token last = -1;
        for (size_t k = 0; k < cur_p->size; ++k) {
            const float rr = cur_p->data[k].p - q_of(cur_p->data[k].id);
            if (rr > 0.0f) { sum += rr; last = cur_p->data[k].id; }
        }
        hid = cur_p->data[cur_p->selected].id;
        if (sum > 0.0f) {
            float u = uni(r) * sum; ++used;
            hid = last;
            for (size_t k = 0; k < cur_p->size; ++k) {
                const float rr = cur_p->data[k].p - q_of(cur_p->data[k].id);
                if (rr > 0.0f) { u -= rr; if (u <= 0.0f) { hid = cur_p->data[k].id; break; } }
            }
        }
    }
    const bool ok = hd == dec && (hd == 1 || hid == rid) && used == da - db;
    n_all++;
    if (!ok) {
        n_bad++;
        if (n_bad <= 32) {
            LOG_WRN("lp143 CHECK MISMATCH: host %d tok %d draws %d | dev %d tok %d draws %d (p_x %g q_x %g)\n", hd, hid, used, dec, rid, da - db, p_x, q_x);
        }
    }
    if ((n_all & 127) == 0) {
        LOG_WRN("lp143 CHECK %llu decisions, %llu mismatches\n", (unsigned long long) n_all.load(), (unsigned long long) n_bad.load());
    }
}

