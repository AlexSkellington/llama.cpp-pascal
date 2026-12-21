// 0112 / 0113 / 0167 / 0187f: measured KV capacity planning.
// Alex_C.T Pascal fork, D5 category "fit". Fragment of common/common.cpp: included there at its old position (it uses the definitions above that point), not a standalone header. Moved verbatim; docs/backend/pascal/fit.md.
// local patch 0167: a separate draft model loaded by the kv-plan, taken over by common_speculative_init_result
static struct {
    llama_model *    model = nullptr;
    std::string      path;
    llama_split_mode split_mode = LLAMA_SPLIT_MODE_NONE;
} g_lp167;

llama_model * common_lp167_take_draft(const std::string & path, llama_split_mode split_mode) {
    if (g_lp167.model == nullptr || g_lp167.path != path || g_lp167.split_mode != split_mode) {
        return nullptr;
    }
    llama_model * m = g_lp167.model;
    g_lp167.model = nullptr;
    return m;
}

// local patch 0112: measured KV capacity planning. Returns true if it chose cparams.n_ctx.
static bool common_kv_plan_active(const common_params & params, const llama_model_params & mparams, const llama_context_params & cparams) {
    return cparams.n_ctx == 0 && params.fit_params && (mparams.split_mode == LLAMA_SPLIT_MODE_TENSOR || params.fit_params_util > 0.0f);
}

static void common_kv_plan(common_params & params, llama_model * model, llama_context_params & cparams, uint64_t * capacity = nullptr) {
    constexpr int64_t MiB = 1024*1024;
    // the GPUs that hold the model: --device if given, else every GPU
    std::vector<ggml_backend_dev_t> devs;
    std::vector<size_t>             dev_idx;   // index in the ggml device list (the --fit-target index)
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(d) != GGML_BACKEND_DEVICE_TYPE_GPU) {
            continue;
        }
        bool use = params.devices.empty();
        for (ggml_backend_dev_t pd : params.devices) {
            use = use || pd == d;
        }
        if (use) {
            devs.push_back(d);
            dev_idx.push_back(i);
        }
    }
    if (devs.empty()) {
        LOG_WRN("kv-plan: no GPU devices, keeping the default context size%s", "\n");
        return;
    }
    const size_t nd = devs.size();
    const uint32_t n_streams = cparams.kv_unified ? 1 : std::max<uint32_t>(1, cparams.n_seq_max);
    const uint32_t align     = 256 * n_streams;
    const uint32_t n_train   = llama_model_n_ctx_train(model);
    // --kv-pool-sched: the one unified pool may hold more than one trained context, every slot still stops at n_train
    const uint64_t n_cap     = uint64_t(n_train) *
        ((cparams.kv_unified && params.kv_pool_sched) ? std::max<uint32_t>(1, cparams.n_seq_max) : n_streams);

    // the MTP context follows the target context and runs on the same weights (common_fit_apply builds it the same way)
    const bool spec_mtp = std::find(params.speculative.types.begin(), params.speculative.types.end(),
        COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end();
    common_params        params_dft  = common_base_params_to_speculative(params);
    llama_context_params cparams_dft = common_context_params_to_llama(params_dft);
    cparams_dft.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    cparams_dft.n_rs_seq = 0;
    // local patch 0167: a separate draft model is loaded here, the way the server loads it (split like the target under
    // 0160), before the free memory is read, and its context is part of every probe; the server then takes it over
    static const bool lp167 = [] { const char * e = getenv("LLAMA_LP167"); return !e || atoi(e) != 0; }();
    llama_model *        model_sep = nullptr;
    llama_context_params cparams_sep = common_context_params_to_llama(params_dft);
    if (spec_mtp) {
        cparams_sep.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    }
    cparams_sep.n_rs_seq = 0;
    if (params.speculative.has_dft()) {
        const std::string & path_dft = params.speculative.draft.mparams.path;
        if (!lp167) {
            LOG_WRN("kv-plan: a separate draft model is not part of the probes; keep its memory in --fit-target%s", "\n");
        } else if (g_lp167.model != nullptr && g_lp167.path == path_dft && g_lp167.split_mode == params_dft.split_mode) {
            model_sep = g_lp167.model; // a second plan (0113 slots) reuses the loaded draft
        } else {
            if (g_lp167.model != nullptr) {
                llama_model_free(g_lp167.model);
                g_lp167.model = nullptr;
            }
            llama_model_params mparams_sep = common_model_params_to_llama(params_dft);
            model_sep = common_model_load(params.speculative.draft.mparams.get_paths(), mparams_sep);
            if (model_sep != nullptr) {
                g_lp167.model      = model_sep;
                g_lp167.path       = path_dft;
                g_lp167.split_mode = params_dft.split_mode;
                LOG_INF("kv-plan: separate draft model '%s' loaded for the probes (%s), its weights and context are counted%s",
                    path_dft.c_str(), params_dft.split_mode == LLAMA_SPLIT_MODE_TENSOR ? "split like the target" : "one device", "\n");
            } else {
                LOG_WRN("kv-plan: the separate draft model did not load for the probes; keep its memory in --fit-target%s", "\n");
            }
        }
    }

    std::vector<int64_t> lazy_last;   // --fit-lazy: per GPU, the on-demand compute buffers counted at the last probe
    int32_t              lazy_shapes = 0;
    auto read_free = [&](std::vector<int64_t> & fr, std::vector<int64_t> * tot) {
        fr.assign(nd, 0);
        if (tot) {
            tot->assign(nd, 0);
        }
        for (size_t j = 0; j < nd; ++j) {
            size_t f = 0, t = 0;
            ggml_backend_dev_memory(devs[j], &f, &t);
            fr[j] = int64_t(f);
            if (tot) {
                (*tot)[j] = int64_t(t);
            }
        }
    };
    // create the contexts at n_ctx, read every GPU's free memory, free them; false if creation failed
    auto probe = [&](uint32_t n_ctx, std::vector<int64_t> & fr) -> bool {
        llama_context_params cp = cparams;
        cp.n_ctx      = n_ctx;
        cp.samplers   = nullptr;
        cp.n_samplers = 0;
        cp.decode_slots_fixed = true;   // local patch 0187f: every probe reserves the decode slots the chosen size will
        llama_context * ctx = llama_init_from_model(model, cp);
        if (ctx == nullptr) {
            return false;
        }
        llama_context * ctx_dft = nullptr;
        if (model_sep != nullptr) { // 0167: the separate draft's context, built as common_speculative_init_result builds it
            llama_context_params cps = cparams_sep;
            cps.n_ctx     = n_ctx;
            cps.ctx_other = ctx;
            cps.samplers   = nullptr;
            cps.n_samplers = 0;
            ctx_dft = llama_init_from_model(model_sep, cps);
        } else if (spec_mtp) {
            llama_context_params cpd = cparams_dft;
            cpd.n_ctx = n_ctx;
            if (cparams.kv_unified && params.kv_pool_sched && !params.speculative.has_dft() &&
                    llama_model_n_layer_nextn(model) <= 1) {
                cpd.ctx_other = ctx;
                const int32_t w = common_mtp_window(params.speculative.draft.kv_window, getenv("LLAMA_MTP_DRAFT_KV_WINDOW"));
                cpd.n_ctx = common_mtp_fit_cells(n_ctx, w, llama_n_seq_max(ctx), llama_n_batch(ctx),
                        getenv("LLAMA_MTP_DRAFT_CTX_FIT"));
            }
            ctx_dft = llama_init_from_model(model, cpd);
            if (ctx_dft && cpd.n_ctx < n_ctx && llama_get_ctx_other(ctx_dft) == ctx) {
                llama_free(ctx_dft);
                cpd.n_ctx = n_ctx;
                ctx_dft = llama_init_from_model(model, cpd);
            }
        }
        read_free(fr, nullptr);
        // local patch 0187f: the decode slots the probe could not reserve are built on demand while decoding; count
        // them always (not only with --fit-lazy), so a larger pool shrinks the KV and never the decode reservation
        std::vector<int64_t> main_short(nd, 0);
        for (size_t j = 0; j < nd; ++j) {
            main_short[j] = int64_t(llama_lazy_slots_size(ctx, devs[j], nullptr));
            if (!params.fit_params_lazy) {
                fr[j] -= main_short[j];
            }
        }
        if (params.fit_params_lazy) {
            // --fit-lazy: compute buffers created on the first decode of a shape are not allocated yet, count them here
            lazy_last.assign(nd, 0);
            int32_t n_lazy = 0;
            for (size_t j = 0; j < nd; ++j) {
                int32_t n_j = 0;
                lazy_last[j] += int64_t(llama_lazy_slots_size(ctx, devs[j], &n_j));
                n_lazy = std::max(n_lazy, n_j);
                if (ctx_dft) {
                    lazy_last[j] += int64_t(llama_lazy_slots_size(ctx_dft, devs[j], &n_j));
                    n_lazy = std::max(n_lazy, n_j);
                }
                fr[j] -= lazy_last[j];
            }
            lazy_shapes = n_lazy;
        }
        if (ctx_dft) {
            llama_free(ctx_dft);
        }
        llama_free(ctx);
        return (!spec_mtp && model_sep == nullptr) || ctx_dft != nullptr;
    };

    std::vector<int64_t> free0, total, freeA, freeB;
    read_free(free0, &total);
    const uint32_t nA = 4096 * n_streams, nB = 16384 * n_streams;
    if (!probe(nA, freeA) || !probe(nB, freeB)) {
        LOG_WRN("kv-plan: probe context creation failed, keeping the default context size%s", "\n");
        return;
    }
    std::vector<int64_t> avail(nd), fixedA(nd);
    std::vector<double>  slope(nd);
    uint64_t n_best = UINT64_MAX;
    size_t   j_lim  = 0;
    for (size_t j = 0; j < nd; ++j) {
        const int64_t margin = int64_t(params.fit_params_target[dev_idx[j]]);
        avail[j] = free0[j] - margin;
        if (params.fit_params_util > 0.0f) {
            avail[j] = std::min<int64_t>(avail[j], int64_t(double(total[j])*params.fit_params_util) - (total[j] - free0[j]));
        }
        fixedA[j] = free0[j] - freeA[j];
        slope[j]  = std::max(1.0, double(freeA[j] - freeB[j]) / double(nB - nA));
        const double n_j = double(nA) + double(avail[j] - fixedA[j]) / slope[j];
        const uint64_t n = n_j <= 0.0 ? 0 : uint64_t(n_j);
        if (n < n_best) {
            n_best = n;
            j_lim  = j;
        }
    }
    if (capacity) {
        *capacity = n_best; // local patch 0113
    }
    uint64_t n_ctx = std::min<uint64_t>(n_best, n_cap);
    n_ctx -= n_ctx % align;
    if (n_ctx < align) {
        LOG_WRN("kv-plan: not even %u cells fit the budget, keeping the default context size%s", align, "\n");
        return;
    }
    // verify on the devices and shrink until every GPU keeps its margin
    std::vector<int64_t> freeV;
    bool verified = false;
    for (int it = 0; it < 4 && n_ctx >= align; ++it) {
        if (!probe(uint32_t(n_ctx), freeV)) {
            n_ctx = (n_ctx/2) - (n_ctx/2) % align;
            continue;
        }
        int64_t deficit = 0;
        for (size_t j = 0; j < nd; ++j) {
            const int64_t left = freeV[j] - (free0[j] - avail[j]);   // free memory above the margin / util cap
            if (left < 0) {
                deficit = std::max<int64_t>(deficit, int64_t(double(-left) / slope[j]) + 1);
            }
        }
        if (deficit == 0) {
            verified = true;
            break;
        }
        n_ctx = n_ctx > uint64_t(deficit) + align ? n_ctx - deficit - align : 0;
        n_ctx -= n_ctx % align;
    }
    if (!verified) {
        LOG_WRN("kv-plan: could not verify a context size, keeping the default context size%s", "\n");
        return;
    }
    if (cparams.kv_unified && params.kv_pool_sched) {
        const char * refine = getenv("LLAMA_KV_POOL_REFINE");
        if (refine && atoi(refine) == 1) {
            std::vector<int64_t> margin(nd);
            for (size_t j = 0; j < nd; ++j) {
                margin[j] = free0[j] - avail[j];
            }
            auto kept_lazy = lazy_last;
            auto kept_shapes = lazy_shapes;
            const auto before = n_ctx;
            n_ctx = common_kv_refine_pool(uint32_t(n_ctx), n_cap, align, margin, slope, freeV,
                [&](uint32_t n, std::vector<int64_t> & trial) {
                    if (!probe(n, trial)) {
                        return false;
                    }
                    for (size_t j = 0; j < nd; ++j) {
                        if (trial[j] < margin[j]) {
                            return false;
                        }
                    }
                    kept_lazy = lazy_last;
                    kept_shapes = lazy_shapes;
                    return true;
                });
            lazy_last = kept_lazy;
            lazy_shapes = kept_shapes;
            LOG_INF("kv-plan: verified shared pool %" PRIu64 " -> %" PRIu64 " cells with unchanged margins\n", before, n_ctx);
        }
    }
    cparams.n_ctx = uint32_t(n_ctx);
    params.n_ctx  = int32_t(n_ctx);
    cparams.decode_slots_fixed = true;   // local patch 0187f: the KV was sized with the decode slots reserved

    LOG_INF("kv-plan: context size from measured probe contexts (n_ctx %u and %u%s, K %s / V %s); projections, not live-workload measurements%s",
        nA, nB, model_sep ? " + separate draft model and context" : spec_mtp ? " + MTP context" : "", ggml_type_name(cparams.type_k), ggml_type_name(cparams.type_v), "\n");
    for (size_t j = 0; j < nd; ++j) {
        LOG_INF("kv-plan:   %-8s %s: total %6" PRId64 " MiB, free before context %6" PRId64 " MiB, budget %6" PRId64
            " MiB (margin %" PRId64 " MiB%s), context %5" PRId64 " MiB @ %u + %.1f KiB/cell -> %" PRIu64 " cells, verified free %" PRId64 " MiB%s%s",
            ggml_backend_dev_name(devs[j]), ggml_backend_dev_description(devs[j]), total[j]/MiB, free0[j]/MiB, avail[j]/MiB,
            int64_t(params.fit_params_target[dev_idx[j]])/MiB, params.fit_params_util > 0.0f ? ", util cap" : "",
            fixedA[j]/MiB, nA, slope[j]/1024.0,
            uint64_t(std::max(0.0, double(nA) + double(avail[j] - fixedA[j]) / slope[j])), freeV[j]/MiB,
            j == j_lim ? "  <- limits" : "", "\n");
    }
    if (params.fit_params_lazy) {
        for (size_t j = 0; j < nd && j < lazy_last.size(); ++j) {
            LOG_INF("kv-plan:   %-8s on-demand decode compute buffers (--fit-lazy, %d shapes) counted: %" PRId64 " MiB at the chosen context%s",
                ggml_backend_dev_name(devs[j]), (int) lazy_shapes, lazy_last[j]/MiB, "\n");
        }
    }
    if (cparams.kv_unified && params.kv_pool_sched) {
        LOG_INF("kv-plan: --kv-pool-sched: one shared pool of %" PRIu64 " cells for %u slot(s), any slot up to %u cells%s",
            n_ctx, std::max<uint32_t>(1, cparams.n_seq_max), (uint32_t) std::min<uint64_t>(n_ctx, n_train), "\n");
    }
    LOG_INF("kv-plan: projected KV capacity %" PRIu64 " cells; model trained context %u x %u slot(s) = %" PRIu64 "; chosen n_ctx %" PRIu64
        " -> %" PRIu64 " cells per sequence (%u stream(s))%s",
        n_best, n_train, cparams.kv_unified && params.kv_pool_sched ? std::max<uint32_t>(1, cparams.n_seq_max) : n_streams,
        n_cap, n_ctx, n_ctx / n_streams, n_streams, "\n");
}

// local patch 0113: add slots while every slot keeps >= 90 % of the trained context
static void common_kv_plan_slots(common_params & params, llama_model * model, llama_context_params & cparams, const uint64_t capacity) {
    if (params.fit_params_slots == 0 || cparams.kv_unified || cparams.embeddings || cparams.n_ctx == 0 || capacity == 0) {
        return;
    }
    const uint32_t n_train  = llama_model_n_ctx_train(model);
    const double   min_frac = 0.9;
    const uint32_t s0       = std::max<uint32_t>(1, cparams.n_seq_max);
    const uint32_t s_cap    = params.fit_params_slots > 0 ? uint32_t(params.fit_params_slots) : 8u;
    uint32_t s_try = (uint32_t) std::min<uint64_t>(s_cap, uint64_t(double(capacity) / (min_frac * n_train)));
    if (s_try <= s0) {
        LOG_INF("kv-plan: slots: %u (capacity %" PRIu64 " cells = %.2f x the trained context %u; another slot needs >= %.0f %% of it)%s",
            s0, capacity, double(capacity) / n_train, n_train, 100.0*min_frac, "\n");
        return;
    }
    for (; s_try > s0; --s_try) {
        common_params        p = params;
        llama_context_params c = cparams;
        p.n_parallel = int32_t(s_try);
        c.n_seq_max  = s_try;
        c.n_ctx      = 0;
        p.n_ctx      = 0;
        if (params.n_outputs_max > 0) { // the server sizes output rows per slot (server_output_limits)
            p.n_outputs_max = params.n_outputs_max / int32_t(s0) * int32_t(s_try);
            c.n_outputs_max = uint32_t(p.n_outputs_max);
        }
        LOG_INF("kv-plan: slots: trying %u slots (capacity %" PRIu64 " cells at %u)%s", s_try, capacity, s0, "\n");
        common_kv_plan(p, model, c, nullptr);
        if (c.n_ctx != 0 && double(c.n_ctx) / s_try >= min_frac * n_train) {
            params.n_parallel    = p.n_parallel;
            params.n_ctx         = p.n_ctx;
            params.n_outputs_max = p.n_outputs_max;
            cparams.n_seq_max    = c.n_seq_max;
            cparams.n_ctx        = c.n_ctx;
            cparams.n_outputs_max = c.n_outputs_max;
            LOG_INF("kv-plan: slots: %u -> %u, %u cells per slot (trained context %u)%s", s0, s_try, c.n_ctx / s_try, n_train, "\n");
            return;
        }
        LOG_INF("kv-plan: slots: %u slots would get %u cells each (< %.0f %% of %u), not taken%s", s_try,
            c.n_ctx ? c.n_ctx / s_try : 0u, 100.0*min_frac, n_train, "\n");
    }
}

