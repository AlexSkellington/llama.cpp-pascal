// --spec-select: per-step choice of the draft with the most tokens per time.
// Alex_C.T Pascal fork, D5 category "spec". Fragment of common/speculative.cpp: included there at its old position (it uses the definitions above that point), not a standalone header. Moved verbatim; docs/backend/pascal/spec.md.
// --spec-select: per step, for each sequence the draft (an n-gram drafter's, a model drafter's, or none) such that
// the step makes the most tokens per time over all its sequences (common_params_speculative::select). Idea after
// Strata by @Niko1221 (MIT), which chooses between prompt lookup and its MTP drafts by their measured acceptance and
// cost.
struct common_speculative_selector {
    // draft positions in buckets: 0, 1, 2, 3, 4-7, 8-15, 16-31, 32+
    static constexpr int NB = 8;
    static int bucket(int i) {
        return i < 4 ? i : i < 8 ? 4 : i < 16 ? 5 : i < 32 ? 6 : 7;
    }

    // the tokens a step verifies over all sequences, in buckets: 1, 2, 3, 4, 5-8, 9-16, 17-32, 33-64, 65-128, 129+
    static constexpr int NT = 10;
    static int tbucket(int n) {
        return n <= 4 ? std::max(n, 1) - 1 : n <= 8 ? 4 : n <= 16 ? 5 : n <= 32 ? 6 : n <= 64 ? 7 : n <= 128 ? 8 : 9;
    }

    // the time of a step that verifies n tokens relative to one token, the shape between measured sizes (a decode
    // step of a 27B model on two GPUs: matrix-vector products up to 8 tokens, matrix products beyond)
    static float f_verify(int n) {
        static const float xs[] = { 1.0f, 3.0f, 8.0f, 16.0f, 32.0f, 64.0f, 128.0f };
        static const float ys[] = { 1.00f, 1.10f, 1.51f, 1.72f, 2.15f, 3.12f, 5.30f };
        const float x = (float) std::max(n, 1);
        for (int i = 1; i < 7; ++i) {
            if (x <= xs[i]) {
                return ys[i - 1] + (ys[i] - ys[i - 1]) * (x - xs[i - 1]) / (xs[i] - xs[i - 1]);
            }
        }
        return ys[6] * x / xs[6];
    }

    struct seq_state {
        // [impl] hits and trials of each draft position bucket, decayed: the acceptance of a position given the earlier
        // ones (a long draft adds many hits and one miss to a bucket; a running average of single outcomes would
        // read that as a miss rate per position of the averaging weight)
        std::vector<std::array<float, NB>> hit;
        std::vector<std::array<float, NB>> n_try;
        std::vector<std::array<float, NB>> acc;    // [impl] hit/n_try

        int  impl    = -1;    // the draft of the current step (-1: none)
        int  k       = 0;
        bool stepped = false; // in the current step, not accounted yet

        // the n-gram draft of this step, until the choice
        int          cand_impl = -1;
        llama_tokens cand;

        // the draft of this step was cut by the choice and accepted up to the cut: its drafter is not told the outcome as
        // its own (it would read a draft cut to k and fully accepted as one of its length with k accepted, e.g. ngram-mod
        // as a low acceptance, ngram-map as the key's new draft length), see common_speculative_accept
        bool cut      = false;
        bool cut_full = false;

        // a draft that was not used, or the part of a used draft after its truncation: compared with the text that
        // follows, to learn its acceptance anyway
        llama_tokens shadow;
        int          shadow_impl = -1;
        size_t       shadow_pos  = 0;               // prompt size when it was drafted (its first token follows id_last)
        llama_token  shadow_last = LLAMA_TOKEN_NULL;
        size_t       shadow_done = 0;               // positions already compared
        size_t       shadow_from = 0;               // positions before it were verified (the used part of the draft)
        size_t       shadow_seen = 0;               // positions learned (as the text came)
    };

    std::vector<seq_state> seqs;

    // [tbucket] the time (us) of a step without its drafting, divided by f_verify of its verified tokens; 0: not measured
    std::array<float, NT> t_norm{};
    float t_model = 0.0f; // the time (us) of a draft call of a model drafter

    // the step in flight
    int64_t step_t0      = 0;
    int64_t step_t_draft = 0;
    int     step_n       = 0;     // tokens verified over its sequences
    bool    step_equal   = false; // all its sequences verify the same number of tokens (one pass)
    bool    step_open    = false;

    static constexpr float ema     = 0.25f;
    static constexpr float n_prior = 2.0f;
    static constexpr float decay   = 0.9f; // per draft of the drafter: a few dozen drafts make the estimate

    void init(size_t n_seq, const std::vector<std::unique_ptr<common_speculative_impl>> & impls) {
        seqs.assign(n_seq, {});
        for (auto & st : seqs) {
            st.hit.resize(impls.size());
            st.n_try.resize(impls.size());
            st.acc.resize(impls.size());
            for (size_t i = 0; i < impls.size(); ++i) {
                // priors, worth n_prior trials: a model drafter often agrees with the target; an n-gram draft is a
                // guess until it is seen
                const float a = is_model(impls[i]->type) ? 0.7f : 0.5f;
                st.hit[i].fill(a*n_prior);
                st.n_try[i].fill(n_prior);
                st.acc[i].fill(a);
            }
        }
    }

    static bool is_model(common_speculative_type type) {
        return type == COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE || type == COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3 ||
               type == COMMON_SPECULATIVE_TYPE_DRAFT_MTP || type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH ||
               type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK;
    }

    // a draft of impl ii was seen up to n_seen positions, the first n_hit of them accepted; positions before from were
    // learned already (decay: the first part learned of this draft)
    static void learn(seq_state & st, int ii, int n_seen, int n_hit, int from = 0, bool decay_now = true) {
        if (decay_now) {
            for (int b = 0; b < NB; ++b) {
                st.hit[ii][b]   *= decay;
                st.n_try[ii][b] *= decay;
            }
        }
        for (int i = from; i < n_seen; ++i) {
            st.hit[ii][bucket(i)]   += i < n_hit ? 1.0f : 0.0f;
            st.n_try[ii][bucket(i)] += 1.0f;
        }
        for (int b = 0; b < NB; ++b) {
            st.acc[ii][b] = st.n_try[ii][b] > 0.0f ? st.hit[ii][b] / st.n_try[ii][b] : 0.0f;
        }
    }

    // expected accepted tokens of the first k positions of a draft of impl ii
    float expected(const seq_state & st, int ii, int k) const {
        float e = 0.0f;
        float run = 1.0f;
        for (int i = 0; i < k; ++i) {
            run *= st.acc[ii][bucket(i)];
            e += run;
        }
        return e;
    }

    // the time (us) of a step that verifies n tokens, without the drafting: measured for n's bucket, else the nearest
    // measured bucket scaled by f_verify; 0 if nothing is measured yet
    float verify_time(int n) const {
        const int b0 = tbucket(n);
        for (int d = 0; d < NT; ++d) {
            for (int b : { b0 - d, b0 + d }) {
                if (b >= 0 && b < NT && t_norm[b] > 0.0f) {
                    return t_norm[b] * f_verify(n);
                }
            }
        }
        return 0.0f;
    }

    // the time (us) of a step whose sequences verify the given numbers of tokens, without the drafting. A recurrent or
    // hybrid model splits a batch into ubatches with the same number of tokens per sequence: sequences of different
    // lengths take several passes over the model (and so a long draft of one sequence costs the others a pass); a
    // model without recurrent layers does it in one, so this is an upper bound there
    float step_time(std::vector<int> lens) const {
        std::sort(lens.begin(), lens.end());
        float t = 0.0f;
        int prev = 0;
        for (size_t j = 0; j < lens.size(); ++j) {
            if (lens[j] == prev) {
                continue;
            }
            const int n = (lens[j] - prev) * (int) (lens.size() - j);
            const float tp = verify_time(n);
            if (tp <= 0.0f) {
                return 0.0f;
            }
            t += tp;
            prev = lens[j];
        }
        return t;
    }

    // compare a pending shadow draft with the text that followed it: prompt plus the token sampled last
    void resolve_shadow(seq_state & st, const llama_tokens & prompt, llama_token id_last) {
        if (st.shadow.empty()) {
            return;
        }
        if (prompt.size() < st.shadow_pos || (prompt.size() > st.shadow_pos && prompt[st.shadow_pos] != st.shadow_last)) {
            st.shadow.clear(); // another text (e.g. a new request)
            return;
        }
        // the tokens after id_last of the draft step: prompt[shadow_pos + 1 ..] and then id_last
        auto text_at = [&](size_t j) -> llama_token {
            const size_t i = st.shadow_pos + 1 + j;
            return i < prompt.size() ? prompt[i] : i == prompt.size() ? id_last : LLAMA_TOKEN_NULL;
        };
        bool miss = false;
        bool more = false; // the text has not passed the draft yet: compared on at the next step
        while (st.shadow_done < st.shadow.size()) {
            const llama_token t = text_at(st.shadow_done);
            if (t == LLAMA_TOKEN_NULL) {
                more = true;
                break;
            }
            if (t != st.shadow[st.shadow_done]) {
                miss = true;
                break;
            }
            st.shadow_done++;
        }
        // the draft as if it had been used: shadow_done positions accepted, the next one (if any) rejected. Learned as
        // the text comes: a long draft of copied text would teach nothing for many steps otherwise. A miss in the
        // verified part of a used draft was learned by its step
        const int n_hit  = (int) st.shadow_done;
        const int n_seen = miss ? n_hit + 1 : n_hit;
        const int from   = (int) std::max(st.shadow_from, st.shadow_seen);
        if (n_seen > from) {
            learn(st, st.shadow_impl, n_seen, n_hit, from, st.shadow_from == 0 && st.shadow_seen == 0);
            st.shadow_seen = n_seen;
        }
        if (!more) {
            st.shadow.clear();
        }
    }

    // from > 0: the draft was used up to position from, the rest is learned from the text
    void keep_shadow(seq_state & st, int ii, const llama_tokens & draft, const common_speculative_draft_params & dp,
            size_t from = 0) {
        if (!st.shadow.empty() || draft.size() <= from) {
            return;
        }
        st.shadow      = draft;
        st.shadow_impl = ii;
        st.shadow_pos  = dp.prompt ? dp.prompt->size() : 0;
        st.shadow_last = dp.id_last;
        st.shadow_done = 0;
        st.shadow_from = from;
        st.shadow_seen = 0;
    }
};

