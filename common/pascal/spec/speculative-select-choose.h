// --spec-select: the choice for sequences with an n-gram draft.
// Alex_C.T Pascal fork, D5 category "spec". Fragment of common/speculative.cpp: included there at its old position (it uses the definitions above that point), not a standalone header. Moved verbatim; docs/backend/pascal/spec.md.
// --spec-select: the choice for the sequences with an n-gram draft (st.cand) before the model drafter ii_model (-1:
// none) drafts the others. Each sequence takes its n-gram draft (truncated) or the model draft (none without a model
// drafter); the choices maximize the sum over the step's sequences of log(tokens / step time), so a long draft of one
// sequence pays for the time it adds to the step of the others.
static void common_speculative_select_choose(common_speculative * spec, int ii_model) {
    auto * sel = spec->select.get();
    auto & dparams = spec->dparams;
    const int n_seq = (int) dparams.size();

    // the drafting sequences, and those with a candidate
    std::vector<int> d_seqs;
    std::vector<int> c_seqs;
    for (int s = 0; s < n_seq; ++s) {
        if (dparams[s].drafting) {
            d_seqs.push_back(s);
            if (sel->seqs[s].cand_impl >= 0) {
                c_seqs.push_back(s);
            }
        }
    }
    if (c_seqs.empty()) {
        return;
    }

    auto k_model_of = [&](int s) {
        if (ii_model < 0) {
            return 0;
        }
        const int k = spec->impls[ii_model]->n_max;
        return dparams[s].n_max > 0 ? std::min(k, dparams[s].n_max) : k;
    };
    auto e_model_of = [&](int s) {
        return ii_model < 0 ? 0.0f : sel->expected(sel->seqs[s], ii_model, k_model_of(s));
    };

    // the base: every drafting sequence on the model drafter (or without a draft)
    int n_base = 0;
    for (int s : d_seqs) {
        n_base += k_model_of(s) + 1;
    }

    // without measurements, all candidates are taken (the first draft, as without --spec-select)
    const bool known = sel->verify_time(1) > 0.0f && (ii_model < 0 || sel->t_model > 0.0f);

    // the best length of each candidate, with the others on the model drafter
    const size_t n_c = std::min<size_t>(c_seqs.size(), 10);
    std::vector<int>   k_c(c_seqs.size(), 0);
    std::vector<float> e_c(c_seqs.size(), 0.0f);
    for (size_t i = 0; i < c_seqs.size(); ++i) {
        const int s = c_seqs[i];
        const auto & st = sel->seqs[s];
        std::vector<int> lens;
        for (int o : d_seqs) {
            lens.push_back(o == s ? 0 : k_model_of(o) + 1);
        }
        const size_t i_s = std::find(d_seqs.begin(), d_seqs.end(), s) - d_seqs.begin();
        float r_best = -1.0f;
        for (int k = 1; k <= (int) st.cand.size(); ++k) {
            const float e = sel->expected(st, st.cand_impl, k);
            lens[i_s] = k + 1;
            const float t = sel->step_time(lens);
            const float r = t > 0.0f ? (1.0f + e) / t : e;
            if (r > r_best) {
                r_best = r;
                k_c[i] = k;
                e_c[i] = e;
            }
        }
    }

    // the choices: bit i set = c_seqs[i] takes its n-gram draft. A choice may not make any sequence more than
    // max_loss slower than with every sequence on the model drafter: a long draft of one conversation must not slow
    // the others down (with a recurrent or hybrid model it costs them a pass over the model)
    constexpr float max_loss = 0.1f;
    uint32_t best_mask = (1u << n_c) - 1;
    if (known) {
        std::vector<int> lens0;
        for (int s : d_seqs) {
            lens0.push_back(k_model_of(s) + 1);
        }
        const float t0 = sel->step_time(lens0) + (ii_model >= 0 ? sel->t_model : 0.0f);

        float obj_best = -1e30f;
        best_mask = 0;
        for (uint32_t mask = 0; mask < (1u << n_c); ++mask) {
            // index + 1 of the candidate that s takes, 0 if it is on the model drafter
            auto takes = [&](int s) -> int {
                for (size_t i = 0; i < n_c; ++i) {
                    if (c_seqs[i] == s) {
                        return (mask >> i & 1) ? (int) i + 1 : 0;
                    }
                }
                return 0;
            };
            std::vector<int> lens;
            bool model_used = false;
            for (int s : d_seqs) {
                const int t = takes(s);
                if (t > 0) {
                    lens.push_back(k_c[t - 1] + 1);
                } else {
                    lens.push_back(k_model_of(s) + 1);
                    model_used |= ii_model >= 0;
                }
            }
            const float t_step = sel->step_time(lens) + (model_used ? sel->t_model : 0.0f);
            float obj = 0.0f;
            bool  fair = true;
            for (int s : d_seqs) {
                const int t = takes(s);
                const float tokens = 1.0f + (t > 0 ? e_c[t - 1] : e_model_of(s));
                obj += std::log(tokens / t_step);
                fair &= tokens / t_step >= (1.0f - max_loss) * (1.0f + e_model_of(s)) / t0;
            }
            if ((fair || mask == 0) && obj > obj_best) {
                obj_best  = obj;
                best_mask = mask;
            }
        }
    }

    if (LOG_LEVEL_DEBUG <= common_log_get_verbosity_thold()) {
        std::string desc;
        for (size_t i = 0; i < c_seqs.size(); ++i) {
            desc += string_format(" seq %d: cand %zu k %d e %.2f e_model %.2f%s;", c_seqs[i], sel->seqs[c_seqs[i]].cand.size(), k_c[i], e_c[i],
                    e_model_of(c_seqs[i]), (best_mask >> i & 1) ? " TAKE" : "");
        }
        SPC_DBG("choose: %zu drafting, n_base %d, t(n_base) %.0f us, t_model %.0f us, known %d:%s\n",
                d_seqs.size(), n_base, sel->verify_time(n_base), sel->t_model, (int) known, desc.c_str());
    }

    for (size_t i = 0; i < c_seqs.size(); ++i) {
        const int s = c_seqs[i];
        auto & dp = dparams[s];
        auto & st = sel->seqs[s];
        const bool take = i < n_c && (best_mask >> i & 1);
        if (take) {
            auto & result = *dp.result;
            result = st.cand;
            if (known && k_c[i] < (int) result.size()) {
                result.resize(k_c[i]);
            }
            if (dp.n_max > 0 && (int) result.size() > dp.n_max) {
                result.resize(dp.n_max);
            }
            auto & impl = spec->impls[st.cand_impl];
            spec->impl_last[s] = impl.get();
            impl->n_gen_drafts++;
            impl->n_gen_tokens += result.size();
            st.impl = st.cand_impl;
            st.k    = (int) result.size();
            st.cut  = result.size() < st.cand.size();
            if (st.shadow_impl == st.cand_impl && st.shadow_from == 0) {
                st.shadow.clear(); // an unused draft of this drafter: its draft is used now
            }
            // a draft cut to the length its learned acceptance pays for: the positions after the cut are learned from
            // the text that follows, else the chooser would never see whether a longer draft pays
            if (result.size() < st.cand.size()) {
                llama_tokens full = st.cand;
                if (dp.n_max > 0 && (int) full.size() > dp.n_max) {
                    full.resize(dp.n_max);
                }
                sel->keep_shadow(st, st.cand_impl, full, dp, result.size());
            }
            dp.drafting = false;
        } else {
            sel->keep_shadow(st, st.cand_impl, st.cand, dp);
            SPC_DBG("seq %d: %s draft of %zu not used\n", s,
                    common_speculative_type_to_str(spec->impls[st.cand_impl]->type).c_str(), st.cand.size());
            // the model drafter drafts it as without the n-gram draft; no draft only without one
            dp.drafting = ii_model >= 0;
        }
        st.cand_impl = -1;
        st.cand.clear();
    }
}

