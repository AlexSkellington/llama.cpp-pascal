#include "sampling.h"

#include "common.h"
#include "fit.h"
#include "log.h"
#include "reasoning-budget.h"

#include "ggml.h"

#include <algorithm>
#include <atomic> // local patch 0140
#include <cctype>
#include <climits>
#include <cmath>
#include <functional>
#include <cstring>
#include <random>
#include <unordered_map>
#include <vector>

// local patch 0015: AVX2 helper for the 0005 top-k prefilter (runtime-dispatched)
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
#define LP0015_X86 1
#include <immintrin.h>
static bool lp0015_has_avx2() {
    static const bool v = __builtin_cpu_supports("avx2");
    return v;
}
// first i (stepping by 8 from i) whose 8-block holds a value >= thr (ordered compare, like the scalar >=); n if none
__attribute__((target("avx2")))
static int32_t lp0015_skip_below(const float * x, int32_t i, int32_t n, float thr) {
    const __m256 t = _mm256_set1_ps(thr);
    while (i + 8 <= n) {
        if (_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(x + i), t, _CMP_GE_OQ)) != 0) {
            return i;
        }
        i += 8;
    }
    return i;
}
#endif


// the ring buffer works similarly to std::deque, but with a fixed capacity
// TODO: deduplicate with llama-impl.h
template<typename T>
struct ring_buffer {
    ring_buffer(size_t cap) : capacity(cap), data(cap) {}

    T & front() {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        return data[first];
    }

    const T & front() const {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        return data[first];
    }

    T & back() {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        return data[pos];
    }

    const T & back() const {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        return data[pos];
    }

    void push_back(const T & value) {
        if (sz == capacity) {
            // advance the start when buffer is full
            first = (first + 1) % capacity;
        } else {
            sz++;
        }
        data[pos] = value;
        pos = (pos + 1) % capacity;
    }

    T pop_front() {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        T value = data[first];
        first = (first + 1) % capacity;
        sz--;
        return value;
    }

    const T & rat(size_t i) const {
        if (i >= sz) {
            throw std::runtime_error("ring buffer: index out of bounds");
        }
        return data[(first + sz - i - 1) % capacity];
    }

    std::vector<T> to_vector() const {
        std::vector<T> result;
        result.reserve(sz);
        for (size_t i = 0; i < sz; i++) {
            result.push_back(data[(first + i) % capacity]);
        }
        return result;
    }

    void clear() {
        // here only reset the status of the buffer
        sz = 0;
        first = 0;
        pos = 0;
    }

    bool empty() const {
        return sz == 0;
    }

    size_t size() const {
        return sz;
    }

    size_t capacity = 0;
    size_t sz = 0;
    size_t first = 0;
    size_t pos = 0;
    std::vector<T> data;
};

struct common_sampler {
    common_params_sampling params;

    struct llama_sampler * grmr;
    struct llama_sampler * rbudget;
    struct llama_sampler * chain;

    ring_buffer<llama_token> prev;

    std::vector<llama_token_data> cur;

    llama_token_data_array cur_p;

    // for rejection sampling; independent of the draft, or the target distribution is not preserved
    std::mt19937 rng;

    void reset() {
        prev.clear();

        llama_sampler_reset(chain);
    }

    void set_logits(struct llama_context * ctx, int idx, bool prefilter_ok = false) { // local patch 0056: caller decides
        const float *       sampled_probs  = llama_get_sampled_probs_ith     (ctx, idx);
        const float *       sampled_logits = llama_get_sampled_logits_ith    (ctx, idx);
        const llama_token * sampled_ids    = llama_get_sampled_candidates_ith(ctx, idx);

        const llama_model * model = llama_get_model(ctx);
        const llama_vocab * vocab = llama_model_get_vocab(model);

        const int n_vocab = llama_vocab_n_tokens(vocab);

        if (sampled_probs) {
            const uint32_t sampled_probs_count = llama_get_sampled_probs_count_ith(ctx, idx);
            cur.resize(sampled_probs_count);
            for (uint32_t i = 0; i < sampled_probs_count; ++i) {
                cur[i] = llama_token_data{sampled_ids[i], sampled_logits[i], sampled_probs[i]};
            }
        } else if (sampled_logits) {
            const uint32_t sampled_logits_count = llama_get_sampled_logits_count_ith(ctx, idx);
            cur.resize(sampled_logits_count);
            for (uint32_t i = 0; i < sampled_logits_count; i++) {
                cur[i] = llama_token_data{sampled_ids[i], sampled_logits[i], 0.0f};
            }
        } else {
            // local patch 0066: under 0005's exact prefilter conditions, take the GPU top-k candidates (same set, same
            // id order, same values as the CPU prefilter would build) and skip the full-vocab logits entirely
            {
                const int32_t k66 = params.top_k;
                const char * first66 = llama_sampler_chain_n(chain) > 0 ? llama_sampler_name(llama_sampler_chain_get(chain, 0)) : "";
                // local patch 0131: a leading -inf-only logit-bias keeps the shortcut (k + n_banned, then drop the banned ids)
                const bool ban66 = strncmp(first66, "top-k", 5) != 0 && lp131_ok(vocab);
                const int32_t kx66 = k66 + (ban66 ? (int32_t) lp131_ban.size() : 0);
                if (prefilter_ok && params.mirostat == 0 && params.n_probs == 0 && k66 > 0 && kx66 < n_vocab &&
                        (strncmp(first66, "top-k", 5) == 0 || ban66)) {
                    const int32_t * ids66 = nullptr; const float * lg66 = nullptr;
                    const int32_t n66 = llama_get_logits_topk_ith(ctx, idx, kx66, &ids66, &lg66);
                    if (n66 >= kx66) {
                        cur.resize(n66);
                        for (int32_t i = 0; i < n66; i++) {
                            cur[i] = llama_token_data{ids66[i], lg66[i], 0.0f};
                        }
                        if (ban66) {
                            lp131_filter(k66);
                            lp131_check(ctx, idx, k66, n_vocab);
                        }
                        cur_p = { cur.data(), cur.size(), -1, false };
                        return;
                    }
                }
            }
            const auto * logits = llama_get_logits_ith(ctx, idx);
            GGML_ASSERT(logits != nullptr);
            // local patch 0005 (top-k prefilter): when the chain starts with top-k and nothing runs on the full vocab before it
            // (no grammar, no reasoning budget, no logit bias, no n_probs), only the tokens whose logit is >= the k-th largest can
            // survive. Find that threshold with a k-float min-heap and copy just those (ties included); the chain's own top-k then
            // works on ~k entries instead of partial-sorting a freshly built n_vocab array. Same surviving set, ~1 MB less traffic.
            const int32_t k = params.top_k;
            const char * first = llama_sampler_chain_n(chain) > 0 ? llama_sampler_name(llama_sampler_chain_get(chain, 0)) : "";
            const bool ban = strncmp(first, "top-k", 5) != 0 && lp131_ok(vocab);   // local patch 0131
            const int32_t kx = k + (ban ? (int32_t) lp131_ban.size() : 0);
            const bool prefilter = prefilter_ok && params.mirostat == 0 && params.n_probs == 0 &&
                                   k > 0 && kx < n_vocab && (strncmp(first, "top-k", 5) == 0 || ban);
            if (prefilter) {
                // v2: single pass. Remember every id whose logit reached the running k-th largest when it was scanned
                // (ids 0..k-1 seed the heap). The running threshold only rises, so every id >= the final threshold is in
                // this list, in id order: filtering it gives exactly v1's array without a second n_vocab scan.
                topk_heap.assign(logits, logits + kx);
                std::make_heap(topk_heap.begin(), topk_heap.end(), std::greater<float>());
                topk_cand.clear();
                for (int32_t i = 0; i < kx; i++) {
                    topk_cand.push_back(i);
                }
                for (int32_t i = kx; i < n_vocab; ) {
#if defined(LP0015_X86)
                    if (lp0015_has_avx2()) {   // local patch 0015: jump over 8-blocks with no candidate
                        i = lp0015_skip_below(logits, i, n_vocab, topk_heap.front());
                        if (i >= n_vocab) {
                            break;
                        }
                    }
#endif
                    const int32_t e = std::min(n_vocab, i + 8);
                    for (; i < e; i++) {
                        const float l = logits[i];
                        if (l >= topk_heap.front()) {
                            topk_cand.push_back(i);
                            if (l > topk_heap.front()) {
                                std::pop_heap(topk_heap.begin(), topk_heap.end(), std::greater<float>());
                                topk_heap.back() = l;
                                std::push_heap(topk_heap.begin(), topk_heap.end(), std::greater<float>());
                            }
                        }
                    }
                }
                const float thr = topk_heap.front();
                cur.clear();
                for (const int32_t token_id : topk_cand) {
                    if (logits[token_id] >= thr) {
                        cur.push_back(llama_token_data{token_id, logits[token_id], 0.0f});
                    }
                }
                if (ban) {   // local patch 0131
                    lp131_filter(k);
                    lp131_check(ctx, idx, k, n_vocab);
                }
            } else {
                cur.resize(n_vocab);
                for (llama_token token_id = 0; token_id < n_vocab; token_id++) {
                    cur[token_id] = llama_token_data{token_id, logits[token_id], 0.0f};
                }
            }
        }

        cur_p = { cur.data(), cur.size(), -1, false };
    }

    common_time_meas tm() {
        return common_time_meas(t_total_us, params.no_perf);
    }

    mutable int64_t t_total_us = 0;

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
            static const bool off = [] { const char * e = getenv("LLAMA_LP131"); return e && atoi(e) == 0; }();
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
};

std::string common_params_sampling::print() const {
    char result[1024];

    snprintf(result, sizeof(result),
            "\trepeat_last_n = %d, repeat_penalty = %.3f, frequency_penalty = %.3f, presence_penalty = %.3f\n"
            "\tdry_multiplier = %.3f, dry_base = %.3f, dry_allowed_length = %d, dry_penalty_last_n = %d\n"
            "\ttop_k = %d, top_p = %.3f, min_p = %.3f, xtc_probability = %.3f, xtc_threshold = %.3f, typical_p = %.3f, top_n_sigma = %.3f, temp = %.3f\n"
            "\tmirostat = %d, mirostat_lr = %.3f, mirostat_ent = %.3f, adaptive_target = %.3f, adaptive_decay = %.3f",
            penalty_last_n, penalty_repeat, penalty_freq, penalty_present,
            dry_multiplier, dry_base, dry_allowed_length, dry_penalty_last_n,
            top_k, top_p, min_p, xtc_probability, xtc_threshold, typ_p, top_n_sigma, temp,
            mirostat, mirostat_eta, mirostat_tau, adaptive_target, adaptive_decay);

    return std::string(result);
}

struct common_sampler * common_sampler_init(
        const struct llama_model * model,
        struct common_params_sampling & params) {
    if (!std::isfinite(params.penalty_repeat) ||
        params.penalty_repeat <= 0.0f ||
        !std::isfinite(1.0f/params.penalty_repeat)) {
        throw std::invalid_argument("penalty_repeat must be finite and greater than 0");
    }
    if (!std::isfinite(params.penalty_freq)) {
        throw std::invalid_argument("penalty_freq must be finite");
    }
    if (!std::isfinite(params.penalty_present)) {
        throw std::invalid_argument("penalty_present must be finite");
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    if (!common_grammar_value(params.grammar).empty()) {
        for (const auto & b : params.logit_bias) {
            if (b.bias == -INFINITY && llama_vocab_is_eog(vocab, b.token)) {
                throw std::invalid_argument("EOG tokens cannot be banned when a grammar is set");
            }
        }
    }
    llama_sampler_chain_params lparams = llama_sampler_chain_default_params();

    lparams.no_perf = params.no_perf;

    llama_sampler * grmr = nullptr;
    llama_sampler * rbudget = nullptr;
    llama_sampler * chain = llama_sampler_chain_init(lparams);

    std::vector<llama_sampler *> samplers;

    const std::string & grammar_str = common_grammar_value(params.grammar);
    if (grammar_str.compare(0, 11, "%llguidance") == 0) {
#ifdef LLAMA_USE_LLGUIDANCE
        grmr = llama_sampler_init_llg(vocab, "lark", grammar_str.c_str());
#else
        throw std::runtime_error("failed to parse grammar: llguidance is not enabled");
#endif // LLAMA_USE_LLGUIDANCE
    } else {
        std::vector<std::string> trigger_patterns;
        std::vector<llama_token> trigger_tokens;
        for (const auto & trigger : params.grammar_triggers) {
            switch (trigger.type) {
                case COMMON_GRAMMAR_TRIGGER_TYPE_WORD:
                {
                    const auto & word = trigger.value;
                    trigger_patterns.push_back(regex_escape(word));
                    break;
                }
                case COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN:
                {
                    trigger_patterns.push_back(trigger.value);
                    break;
                }
                case COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN_FULL:
                {
                    const auto & pattern = trigger.value;
                    std::string anchored = "^$";
                    if (!pattern.empty()) {
                        anchored = (pattern.front() != '^' ? "^" : "")
                            + pattern
                            + (pattern.back() != '$' ? "$" : "");
                    }
                    trigger_patterns.push_back(anchored);
                    break;
                }
                case COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN:
                {
                    const auto token = trigger.token;
                    trigger_tokens.push_back(token);
                    break;
                }
                default:
                    throw std::runtime_error(
                        "unknown grammar trigger type: " + std::to_string(trigger.type));
            }
        }

        std::vector<const char *> trigger_patterns_c;
        trigger_patterns_c.reserve(trigger_patterns.size());
        for (const auto & regex : trigger_patterns) {
            trigger_patterns_c.push_back(regex.c_str());
        }

        if (!grammar_str.empty()) {
             if (params.grammar_lazy) {
                 grmr = llama_sampler_init_grammar_lazy_patterns(vocab, grammar_str.c_str(), "root",
                         trigger_patterns_c.data(), trigger_patterns_c.size(),
                         trigger_tokens.data(), trigger_tokens.size());
             } else {
                 grmr = llama_sampler_init_grammar(vocab, grammar_str.c_str(), "root");
             }
        }
    }
    if (!grmr && !grammar_str.empty()) {
        throw std::runtime_error("failed to parse grammar");
    }

    // Compute prefill tokens from the generation prompt
    std::vector<llama_token> prefill_tokens;
    if (!params.generation_prompt.empty()) {
        GGML_ASSERT(vocab != nullptr);
        auto tokens = common_tokenize(vocab, params.generation_prompt, false, true);
        for (size_t i = 0; i < tokens.size(); i++) {
            std::string piece = common_token_to_piece(vocab, tokens[i], true);
            if (i == 0 && std::isspace(piece[0]) && !std::isspace(params.generation_prompt[0])) {
                // Some tokenizers will add a space before the first special token, need to exclude
                continue;
            }
            LOG_DBG("%s: prefill token: %d = %s\n", __func__, tokens[i], piece.c_str());
            prefill_tokens.push_back(tokens[i]);
        }
    }

    // Feed generation prompt tokens to the grammar sampler so it advances past
    // tokens the template already placed in the prompt.
    // Only applies to output-format and tool-call grammars; user-supplied grammars must not be prefilled.
    if (grmr && !params.grammar_lazy && common_grammar_needs_prefill(params.grammar)) {
        try {
            for (const auto & token : prefill_tokens) {
                llama_sampler_accept(grmr, token);
                LOG_DBG("%s: grammar accepted prefill token (%d)\n", __func__, token);
            }
        } catch (std::exception &e) {
            LOG_ERR("%s: error initializing grammar sampler for grammar:\n%s\n\nGeneration prompt:\n'%s'\n", __func__,
                common_grammar_value(params.grammar).c_str(), params.generation_prompt.c_str());
            throw e;
        }
    }

    // reasoning budget sampler (skip when budget is unlimited unless a lazy grammar is active, which needs rbudget for thinking-block suppression)
    if (!params.reasoning_budget_start.empty() && !params.reasoning_budget_end.empty() && (params.grammar_lazy || params.reasoning_budget_tokens >= 0 || params.reasoning_control)) {
        rbudget = common_reasoning_budget_init(
            vocab,
            {params.reasoning_budget_start},
            params.reasoning_budget_end,
            params.reasoning_budget_forced,
            params.reasoning_budget_tokens < 0 ? INT_MAX : params.reasoning_budget_tokens);

        for (const auto & token : prefill_tokens) {
            llama_sampler_accept(rbudget, token);
            LOG_DBG("%s: reasoning-budget accepted prefill token (%d)\n", __func__, token);
        }
    }

    // logit bias: user biases + model suppress tokens (-INFINITY)
    {
        std::vector<llama_logit_bias> merged = params.logit_bias;

        int32_t n_suppress = 0;
        const llama_token * suppress = llama_vocab_get_suppress_tokens(vocab, &n_suppress);
        for (int32_t i = 0; i < n_suppress; ++i) {
            merged.push_back({ suppress[i], -INFINITY });
        }

        if (!merged.empty()) {
            samplers.push_back(llama_sampler_init_logit_bias(llama_vocab_n_tokens(vocab), merged.size(), merged.data()));
        }
    }

    if (params.mirostat == 0) {

        bool use_adaptive_p = false; // see below

        for (const auto & cnstr : params.samplers) {
            switch (cnstr) {
                case COMMON_SAMPLER_TYPE_DRY:
                    {
                        std::vector<const char *> c_breakers;
                        c_breakers.reserve(params.dry_sequence_breakers.size());
                        for (const auto & str : params.dry_sequence_breakers) {
                            c_breakers.push_back(str.c_str());
                        }
                        samplers.push_back(llama_sampler_init_dry(vocab, params.dry_multiplier, params.dry_base, params.dry_allowed_length, params.dry_penalty_last_n, c_breakers.data(), c_breakers.size()));
                    }
                    break;
                case COMMON_SAMPLER_TYPE_TOP_K:
                    samplers.push_back(llama_sampler_init_top_k(params.top_k));
                    break;
                case COMMON_SAMPLER_TYPE_TOP_P:
                    samplers.push_back(llama_sampler_init_top_p(params.top_p, params.min_keep));
                    break;
                case COMMON_SAMPLER_TYPE_TOP_N_SIGMA:
                    samplers.push_back(llama_sampler_init_top_n_sigma(params.top_n_sigma));
                    break;
                case COMMON_SAMPLER_TYPE_MIN_P:
                    samplers.push_back(llama_sampler_init_min_p(params.min_p, params.min_keep));
                    break;
                case COMMON_SAMPLER_TYPE_XTC:
                    samplers.push_back(llama_sampler_init_xtc(params.xtc_probability, params.xtc_threshold, params.min_keep, params.seed));
                    break;
                case COMMON_SAMPLER_TYPE_TYPICAL_P:
                    samplers.push_back(llama_sampler_init_typical(params.typ_p, params.min_keep));
                    break;
                case COMMON_SAMPLER_TYPE_TEMPERATURE:
                    samplers.push_back(llama_sampler_init_temp_ext(params.temp, params.dynatemp_range, params.dynatemp_exponent));
                    break;
                case COMMON_SAMPLER_TYPE_INFILL:
                    samplers.push_back(llama_sampler_init_infill(vocab));
                    break;
                case COMMON_SAMPLER_TYPE_PENALTIES:
                    samplers.push_back(llama_sampler_init_penalties(llama_vocab_n_tokens(vocab), params.penalty_last_n, params.penalty_repeat, params.penalty_freq, params.penalty_present));
                    break;
                case COMMON_SAMPLER_TYPE_ADAPTIVE_P:
                    // the `adaptive-p` sampler is like `dist` and `mirostat` in that it selects
                    // a single token, so we will add `dist` at the end of the chain by default,
                    // unless the user specifically included `adaptive-p`. we set this flag here
                    // so we know to add the sampler at the very end.
                    use_adaptive_p = true;
                    break;
                default:
                    GGML_ASSERT(false && "unknown sampler type");
            }
        }
        if (use_adaptive_p) {
            // only if user explicitly included adaptive-p sampler
            samplers.push_back(llama_sampler_init_adaptive_p(params.adaptive_target, params.adaptive_decay, params.seed));
        } else {
            // Keep distribution sampling when callers request probabilities.
            const bool greedy = params.n_probs == 0 && !params.samplers.empty() &&
                ((params.samplers.back() == COMMON_SAMPLER_TYPE_TEMPERATURE && params.temp == 0.0f && params.dynatemp_range == 0.0f) ||
                 (params.samplers.back() == COMMON_SAMPLER_TYPE_TOP_K && params.top_k == 1));
            samplers.push_back(greedy ? llama_sampler_init_greedy() : llama_sampler_init_dist(params.seed));
        }
    } else if (params.mirostat == 1) {
        samplers.push_back(llama_sampler_init_temp(params.temp));
        samplers.push_back(llama_sampler_init_mirostat(llama_vocab_n_tokens(vocab), params.seed, params.mirostat_tau, params.mirostat_eta, 100));
    } else if (params.mirostat == 2) {
        samplers.push_back(llama_sampler_init_temp(params.temp));
        samplers.push_back(llama_sampler_init_mirostat_v2(params.seed, params.mirostat_tau, params.mirostat_eta));
    } else {
        GGML_ASSERT(false && "unknown mirostat version");
    }

    for (auto * smpl : samplers) {
        llama_sampler_chain_add(chain, smpl);
    }

    if (grmr && params.backend_sampling) {
        LOG_WRN("%s: backend sampling is not compatible with grammar, disabling\n", __func__);

        params.backend_sampling = false;
    }

    if (rbudget && params.backend_sampling) {
        LOG_WRN("%s: backend sampling is not compatible with reasoning budget, disabling\n", __func__);

        params.backend_sampling = false;
    }

    auto * result = new common_sampler {
        /* .params  = */ params,
        /* .grmr    = */ grmr,
        /* .rbudget = */ rbudget,
        /* .chain   = */ chain,
        /* .prev    = */ ring_buffer<llama_token>(std::max(32, params.n_prev)),
        /* .cur     = */ {},
        /* .cur_p   = */ {},
        // mix it, the chain and the draft are seeded from this one too
        /* .rng     = */ std::mt19937(llama_sampler_get_seed(chain) ^ 0x9e3779b9u),
    };

    return result;
}

void common_sampler_free(struct common_sampler * gsmpl) {
    if (!gsmpl) {
        return;
    }

    llama_sampler_free(gsmpl->grmr);
    llama_sampler_free(gsmpl->rbudget);
    llama_sampler_free(gsmpl->chain);

    delete gsmpl;
}

static bool grammar_should_apply(struct common_sampler * gsmpl) {
    if (!gsmpl->grmr) {
        return false;
    }
    if (!gsmpl->rbudget) {
        return true;
    }
    if (gsmpl->params.grammar_lazy) {
        // if grammar is lazy, only apply when reasoning budget is not active
        const auto state = common_reasoning_budget_get_state(gsmpl->rbudget);
        return state == REASONING_BUDGET_IDLE || state == REASONING_BUDGET_DONE;
    }
    return true;
}

void common_sampler_accept(struct common_sampler * gsmpl, llama_token token, bool is_generated) {
    if (!gsmpl) {
        return;
    }

    const auto tm = gsmpl->tm();

    // grammar_should_apply() checks the reasoning budget state, so calculate this before we accept
    const auto accept_grammar = is_generated && grammar_should_apply(gsmpl);

    if (gsmpl->rbudget && is_generated) {
        llama_sampler_accept(gsmpl->rbudget, token);

        // if done, replay end sequence which may contain a grammar trigger
        const bool is_done = common_reasoning_budget_get_state(gsmpl->rbudget) == REASONING_BUDGET_DONE;
        if (gsmpl->grmr && !accept_grammar && is_done) {
            const llama_tokens * end_seq = common_reasoning_budget_get_end_match(gsmpl->rbudget);
            if (end_seq) {
                for (const llama_token end_token : *end_seq) {
                    llama_sampler_accept(gsmpl->grmr, end_token);
                }
            }
        }
    }

    if (gsmpl->grmr && accept_grammar) {
        llama_sampler_accept(gsmpl->grmr, token);
    }

    llama_sampler_accept(gsmpl->chain, token);

    gsmpl->prev.push_back(token);
}

void common_sampler_reset(struct common_sampler * gsmpl) {
    if (!gsmpl) {
        return;
    }

    gsmpl->reset();
}

struct common_sampler * common_sampler_clone(common_sampler * gsmpl) {
    return new common_sampler {
        /* .params  = */ gsmpl->params,
        /* .grmr    = */ llama_sampler_clone(gsmpl->grmr),
        /* .rbudget = */ llama_sampler_clone(gsmpl->rbudget),
        /* .chain   = */ llama_sampler_clone(gsmpl->chain),
        /* .prev    = */ gsmpl->prev,
        /* .cur     = */ gsmpl->cur,
        /* .cur_p   = */ gsmpl->cur_p,
        /* .rng     = */ gsmpl->rng,
    };
}

void common_sampler_copy(const common_sampler * src, common_sampler * dst) {
    if (!src || !dst || src == dst) {
        return;
    }

    GGML_ASSERT((src->grmr == nullptr) == (dst->grmr == nullptr));
    GGML_ASSERT((src->rbudget == nullptr) == (dst->rbudget == nullptr));

    llama_sampler_copy(src->grmr,    dst->grmr);
    llama_sampler_copy(src->rbudget, dst->rbudget);
    llama_sampler_copy(src->chain,   dst->chain);

    dst->params     = src->params;
    dst->prev       = src->prev;
    dst->cur        = src->cur;
    dst->cur_p      = src->cur_p;
    dst->cur_p.data = src->cur_p.data ? dst->cur.data() : nullptr; // re-point to dst's buffer
    dst->rng        = src->rng;
    dst->t_total_us = src->t_total_us;
}

void common_perf_print(const struct llama_context * ctx, const struct common_sampler * gsmpl) {
    // TODO: measure grammar performance

    const double t_sampling_ms = gsmpl ? 1e-3*gsmpl->t_total_us : 0;

    llama_perf_sampler_data data_smpl;
    llama_perf_context_data data_ctx;

    memset(&data_smpl, 0, sizeof(data_smpl));
    memset(&data_ctx,  0, sizeof(data_ctx));

    if (gsmpl) {
        auto & data = data_smpl;

        data = llama_perf_sampler(gsmpl->chain);

        // note: the sampling time includes the samplers time + extra time spent in common/sampling
        LOG_INF("%s:    sampling time = %10.2f ms\n", __func__, t_sampling_ms);
        LOG_INF("%s:    samplers time = %10.2f ms / %5d tokens\n", __func__, data.t_sample_ms, data.n_sample);
    }

    if (ctx) {
        auto & data = data_ctx;

        data = llama_perf_context(ctx);

        const double t_end_ms = 1e-3 * ggml_time_us();

        const double t_total_ms = t_end_ms - data.t_start_ms;
        const double t_unacc_ms = t_total_ms - (t_sampling_ms + data.t_p_eval_ms + data.t_eval_ms);
        const double t_unacc_pc = 100.0 * t_unacc_ms /  t_total_ms;

        LOG_INF("%s:        load time = %10.2f ms\n", __func__, data.t_load_ms);
        LOG_INF("%s: prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
                __func__, data.t_p_eval_ms, data.n_p_eval, data.t_p_eval_ms / data.n_p_eval, 1e3 / data.t_p_eval_ms * data.n_p_eval);
        LOG_INF("%s:        eval time = %10.2f ms / %5d runs   (%8.2f ms per token, %8.2f tokens per second)\n",
                __func__, data.t_eval_ms, data.n_eval, data.t_eval_ms / data.n_eval, 1e3 / data.t_eval_ms * data.n_eval);
        LOG_INF("%s:       total time = %10.2f ms / %5d tokens\n", __func__, (t_end_ms - data.t_start_ms), (data.n_p_eval + data.n_eval));
        LOG_INF("%s: unaccounted time = %10.2f ms / %5.1f %%      (total - sampling - prompt eval - eval) / (total)\n", __func__, t_unacc_ms, t_unacc_pc);
        LOG_INF("%s:    graphs reused = %10d\n", __func__, data.n_reused);
        LOG_INF("%s:   graph reallocs = %10d    / %5d        (same size) / (changed size)\n", __func__, data.n_reallocs_same, data.n_reallocs_diff);

        common_memory_breakdown_print(ctx);
    }
}

struct llama_sampler * common_sampler_get(const struct common_sampler * gsmpl) {
    if (!gsmpl) {
        return nullptr;
    }

    return gsmpl->chain;
}


// ---- local patch 0140: the chain runs on the devices (tensor split); the host keeps only the grammar parser -----------

static bool lp140_on() {
    static const bool on = [] { const char * e = getenv("LLAMA_LP140"); return !(e && atoi(e) == 0); }();
    return on;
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
    if (llama_get_sampled_token_ith(ctx, idx) != LLAMA_TOKEN_NULL || llama_get_sampled_candidates_count_ith(ctx, idx) > 0) {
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

llama_token common_sampler_sample(struct common_sampler * gsmpl, struct llama_context * ctx, int idx, bool grammar_first) {
    llama_synchronize(ctx);

    // start measuring sampling time after the llama_context synchronization in order to not measure any ongoing async operations
    const auto tm = gsmpl->tm();

    llama_token id = LLAMA_TOKEN_NULL;

    if (lp140_try(gsmpl, ctx, idx, grammar_first, id)) { // local patch 0140
        return id;
    }

    auto & grmr  = gsmpl->grmr;
    auto & rbudget = gsmpl->rbudget;
    auto & chain = gsmpl->chain;
    auto & cur_p = gsmpl->cur_p; // initialized by set_logits

    // local patch 0056: the first pass is passthrough for the grammar (unless grammar_first) and for a reasoning budget
    // that is not forcing, so it may prefilter to the top-k; the resample pass below always uses the full vocab
    const bool prefilter_ok = (!grmr || !grammar_first || !grammar_should_apply(gsmpl)) &&
                              (!rbudget || common_reasoning_budget_get_state(rbudget) != REASONING_BUDGET_FORCING);
    gsmpl->set_logits(ctx, idx, prefilter_ok);

    // Check if a backend sampler has already sampled a token in which case we
    // return that token id directly.
    {
        id = llama_get_sampled_token_ith(ctx, idx);

        if (id != LLAMA_TOKEN_NULL) {
            LOG_DBG("%s: Backend sampler selected token: '%d'. Will not run any CPU samplers\n", __func__, id);

            GGML_ASSERT(!gsmpl->grmr    && "using grammar in combination with backend sampling is not supported");
            GGML_ASSERT(!gsmpl->rbudget && "using reasoning budget in combination with backend sampling is not supported");

            for (size_t i = 0; i < cur_p.size; ++i) {
                if (cur_p.data[i].id == id) {
                    cur_p.selected = i;
                    break;
                }
            }

            return id;
        }
    }

    // apply reasoning budget first
    llama_sampler_apply(rbudget, &cur_p);

    if (grammar_first && grammar_should_apply(gsmpl)) {
        llama_sampler_apply(grmr, &cur_p);
    }

    llama_sampler_apply(chain, &cur_p);

    id = cur_p.data[cur_p.selected].id;

    if (grammar_first || !grammar_should_apply(gsmpl)) {
        return id;
    }

    // check if it the sampled token fits the grammar (grammar-based rejection sampling)
    {
        llama_token_data       single_token_data       = { id, 1.0f, 0.0f };
        llama_token_data_array single_token_data_array = { &single_token_data, 1, -1, false };

        llama_sampler_apply(grmr, &single_token_data_array);

        const bool is_valid = single_token_data_array.data[0].logit != -INFINITY;
        if (is_valid) {
            return id;
        }
    }

    // resampling:
    // if the token is not valid, sample again, but first apply the grammar sampler and then the sampling chain
    gsmpl->set_logits(ctx, idx, false); // local patch 0056: full vocab for the grammar

    llama_sampler_apply(rbudget,  &cur_p);

    if (grammar_should_apply(gsmpl)) {
        llama_sampler_apply(grmr,  &cur_p);
    }

    llama_sampler_apply(chain, &cur_p);

    GGML_ASSERT(cur_p.selected != -1 && "no selected token during sampling - check your sampling configuration");

    id = cur_p.data[cur_p.selected].id;

    return id;
}

std::vector<llama_token> common_sampler_sample_and_accept_n(struct common_sampler * gsmpl, struct llama_context * ctx, const std::vector<int> & idxs, const llama_tokens & draft, bool grammar_first) {
    GGML_ASSERT(idxs.size() == draft.size() + 1 && "idxs.size() must be draft.size() + 1");

    std::vector<llama_token> result;
    result.reserve(idxs.size());

    lp140_prepare(gsmpl, ctx, idxs, draft); // local patch 0140

    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx));

    size_t i = 0;
    for (; i < draft.size(); i++) {
        const llama_token id = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);

        common_sampler_accept(gsmpl, id, true);

        result.push_back(id);

        // do not accept draft tokens after an EOG - they are not output but would stay in the context
        // on replay the last token is from the target and can be EOG, so a trailing EOG is still accepted
        if (draft[i] != id || (llama_vocab_is_eog(vocab, id) && i + 1 < draft.size())) {
            break;
        }
    }

    if (i == draft.size()) {
        const llama_token id = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);

        common_sampler_accept(gsmpl, id, true);

        result.push_back(id);
    }

    return result;
}

static float prob_of(const llama_token_data * data, size_t n, llama_token id) {
    for (size_t k = 0; k < n; ++k) {
        if (data[k].id == id) {
            return data[k].p;
        }
    }
    return 0.0f;
}

// Accept a drafted token with probability min(1, p/q), else draw from norm(max(0, p - q)).
// Preserves the target distribution exactly, and accepts more often than matching does when the
// draft samples instead of taking its argmax.
std::vector<llama_token> common_sampler_sample_and_accept_n_rejection(struct common_sampler * gsmpl, struct llama_context * ctx, const std::vector<int> & idxs, const llama_tokens & draft, const std::vector<std::vector<llama_token_data>> & draft_q, bool grammar_first) {
    GGML_ASSERT(idxs.size()    == draft.size() + 1 && "idxs.size() must be draft.size() + 1");
    GGML_ASSERT(draft_q.size() == draft.size() && "draft_q must have one entry per draft token");

    std::vector<llama_token> result;
    result.reserve(idxs.size());

    // local patch 0143: the devices run the rejection sampler too; the accept-test draws come from this sampler's own stream
    // (peeked here, consumed below exactly as the host loop would)
    std::vector<float> u143;
    int32_t d143 = 0;
    if (lp140_on() && idxs.size() >= 2) {
        std::mt19937 r2 = gsmpl->rng;
        std::uniform_real_distribution<float> uni2(0.0f, 1.0f);
        u143.resize(draft.size() + 1);
        for (auto & x : u143) { x = uni2(r2); }
        size_t qk = 1;
        for (const auto & q : draft_q) { qk = std::max(qk, q.size()); }
        std::vector<llama_token> qid(draft.size()*qk, -1);
        std::vector<float> qp(draft.size()*qk, 0.0f);
        for (size_t i = 0; i < draft.size(); ++i) {
            for (size_t k = 0; k < draft_q[i].size(); ++k) { qid[i*qk + k] = draft_q[i][k].id; qp[i*qk + k] = draft_q[i][k].p; }
        }
        llama_devs_prepare_verify(ctx, gsmpl->chain, idxs.data(), (int32_t) idxs.size(), draft.data(), (int32_t) draft.size(),
                                  qid.data(), qp.data(), (int32_t) qk, u143.data());
    }

    // draws come from the sampler's own stream, so they stay independent of what was drafted
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);

    std::vector<llama_token_data> residual;

    std::vector<llama_token_data> cand; // candidate array masked by the grammar, if there is one

    size_t i = 0;
    for (; i < draft.size(); i++) {
        // leaves the target distribution in the candidate array
        const llama_token id_tgt = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);

        const auto * cur_p = common_sampler_get_candidates(gsmpl, true);
        const auto & q     = draft_q[i];

        // local patch 0143: a lazy grammar waiting for its trigger masks nothing
        const bool masked = !grammar_first && grammar_should_apply(gsmpl) && !(gsmpl->grmr && llama_devs_grammar_idle(gsmpl->grmr));
        // local patch 0143: the devices' decision for this row (valid only for a row served from the prepared launch, at the
        // same draw position; a grammar that masks the row or any host decision before hands the rest to the host loop)
        if (!masked && !u143.empty()) {
            int32_t dec = -1, db = -1, da = -1; llama_token rid = LLAMA_TOKEN_NULL;
            if (llama_devs_verify_row(ctx, idxs[i], &dec, &db, &da, &rid) && db == d143 && (dec == 0 || dec == 1) && da >= db) {
                if (lp140_check_on()) { lp143_check(gsmpl, cur_p, draft_q[i], draft[i], dec, rid, db, da); }
                for (int32_t k = db; k < da; ++k) { (void) uni(gsmpl->rng); }
                d143 = da;
                if (dec == 1) {
                    common_sampler_accept(gsmpl, draft[i], true);
                    result.push_back(draft[i]);
                    continue;
                }
                common_sampler_accept(gsmpl, rid, true);
                result.push_back(rid);
                break;
            }
        }
        u143.clear();
        if (masked) {
            cand.assign(cur_p->data, cur_p->data + cur_p->size);
            llama_token_data_array arr = { cand.data(), cand.size(), -1, false };
            llama_sampler_apply(gsmpl->grmr, &arr);
        }

        // a candidate the grammar rejects carries no probability, whatever the target thinks
        auto p_raw = [&](size_t k) {
            return masked && cand[k].logit == -INFINITY ? 0.0f : cur_p->data[k].p;
        };

        // masking drops probability mass, so rescale what is left or the residual is over-weighted
        float p_sum = 0.0f;
        if (masked) {
            for (size_t k = 0; k < cur_p->size; ++k) {
                p_sum += p_raw(k);
            }
        }

        const float p_norm = masked && p_sum > 0.0f ? 1.0f/p_sum : 1.0f;

        auto p_of = [&](size_t k) {
            return p_raw(k)*p_norm;
        };

        // q_x is never 0 for a token the draft produced, but guard the divide
        const float q_x = prob_of(q.data(), q.size(), draft[i]);

        float p_x = 0.0f;
        for (size_t k = 0; k < cur_p->size; ++k) {
            if (cur_p->data[k].id == draft[i]) {
                p_x = p_of(k);
                break;
            }
        }

        if (q_x > 0.0f && (p_x >= q_x || uni(gsmpl->rng) < p_x / q_x)) {
            common_sampler_accept(gsmpl, draft[i], true);
            result.push_back(draft[i]);
            continue;
        }

        // rejected: tokens outside q's support keep all of p
        residual.clear();
        float sum = 0.0f;
        for (size_t k = 0; k < cur_p->size; ++k) {
            const float r = p_of(k) - prob_of(q.data(), q.size(), cur_p->data[k].id);
            if (r > 0.0f) {
                residual.push_back({ cur_p->data[k].id, 0.0f, r });
                sum += r;
            }
        }

        llama_token id = id_tgt;
        if (sum > 0.0f) {
            float u = uni(gsmpl->rng) * sum;
            id = residual.back().id;
            for (const auto & e : residual) {
                u -= e.p;
                if (u <= 0.0f) {
                    id = e.id;
                    break;
                }
            }
        }

        common_sampler_accept(gsmpl, id, true);
        result.push_back(id);

        break;
    }

    if (i == draft.size()) {
        const llama_token id = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);

        common_sampler_accept(gsmpl, id, true);

        result.push_back(id);
    }

    return result;
}

std::vector<llama_token> common_sampler_sample_and_accept_n(struct common_sampler * gsmpl, struct llama_context * ctx, const llama_tokens & draft, bool grammar_first) {
    std::vector<int> idxs(draft.size() + 1);
    for (size_t i = 0; i < idxs.size(); ++i) {
        idxs[i] = i;
    }

    return common_sampler_sample_and_accept_n(gsmpl, ctx, idxs, draft, grammar_first);
}

uint32_t common_sampler_get_seed(const struct common_sampler * gsmpl) {
    return llama_sampler_get_seed(gsmpl->chain);
}

bool common_sampler_reasoning_budget_force(struct common_sampler * gsmpl) {
    if (!gsmpl) {
        return false;
    }

    return common_reasoning_budget_force(gsmpl->rbudget);
}

// helpers

llama_token_data_array * common_sampler_get_candidates(struct common_sampler * gsmpl, bool do_sort) {
    const auto tm = gsmpl->tm();

    auto * res = &gsmpl->cur_p;

    if (do_sort && !res->sorted) {
        // remember the selected token before sorting
        const llama_token id = res->data[res->selected].id;

        std::sort(res->data, res->data + res->size, [](const llama_token_data & a, const llama_token_data & b) {
            return a.p > b.p;
        });

        // restore the selected token after sorting
        for (size_t i = 0; i < res->size; ++i) {
            if (res->data[i].id == id) {
                res->selected = i;
                break;
            }
        }

        res->sorted = true;
    }

    return res;
}

llama_token common_sampler_last(const struct common_sampler * gsmpl) {
    return gsmpl->prev.rat(0);
}

std::string common_sampler_print(const struct common_sampler * gsmpl) {
    std::string result = "logits ";

    for (int i = 0; i < llama_sampler_chain_n(gsmpl->chain); i++) {
        const auto * smpl = llama_sampler_chain_get(gsmpl->chain, i);
        result += std::string("-> ");
        result += std::string(llama_sampler_name(smpl)) + " ";
    }

    return result;
}

std::string common_sampler_prev_str(common_sampler * gsmpl, llama_context * ctx_main, int n) {
    n = std::min(n, (int) gsmpl->prev.size());

    if (n <= 0) {
        return "";
    }

    std::string result;
    result.reserve(8*n); // 8 is the average length of a token [citation needed], TODO: compute this from the vocab

    for (int i = n - 1; i >= 0; i--) {
        const llama_token id = gsmpl->prev.rat(i);

        GGML_ASSERT(id != LLAMA_TOKEN_NULL && "null token in the sampling history - should not happen");

        result += common_token_to_piece(ctx_main, id);
    }

    return result;
}

char common_sampler_type_to_chr(enum common_sampler_type cnstr) {
    switch (cnstr) {
        case COMMON_SAMPLER_TYPE_DRY:         return 'd';
        case COMMON_SAMPLER_TYPE_TOP_K:       return 'k';
        case COMMON_SAMPLER_TYPE_TYPICAL_P:   return 'y';
        case COMMON_SAMPLER_TYPE_TOP_P:       return 'p';
        case COMMON_SAMPLER_TYPE_TOP_N_SIGMA: return 's';
        case COMMON_SAMPLER_TYPE_MIN_P:       return 'm';
        case COMMON_SAMPLER_TYPE_TEMPERATURE: return 't';
        case COMMON_SAMPLER_TYPE_XTC:         return 'x';
        case COMMON_SAMPLER_TYPE_INFILL:      return 'i';
        case COMMON_SAMPLER_TYPE_PENALTIES:   return 'e';
        case COMMON_SAMPLER_TYPE_ADAPTIVE_P:  return 'a';
        default : return '?';
    }
}

std::string common_sampler_type_to_str(enum common_sampler_type cnstr) {
    switch (cnstr) {
        case COMMON_SAMPLER_TYPE_DRY:         return "dry";
        case COMMON_SAMPLER_TYPE_TOP_K:       return "top_k";
        case COMMON_SAMPLER_TYPE_TYPICAL_P:   return "typ_p";
        case COMMON_SAMPLER_TYPE_TOP_P:       return "top_p";
        case COMMON_SAMPLER_TYPE_TOP_N_SIGMA: return "top_n_sigma";
        case COMMON_SAMPLER_TYPE_MIN_P:       return "min_p";
        case COMMON_SAMPLER_TYPE_TEMPERATURE: return "temperature";
        case COMMON_SAMPLER_TYPE_XTC:         return "xtc";
        case COMMON_SAMPLER_TYPE_INFILL:      return "infill";
        case COMMON_SAMPLER_TYPE_PENALTIES:   return "penalties";
        case COMMON_SAMPLER_TYPE_ADAPTIVE_P:  return "adaptive_p";
        default : return "";
    }
}

std::vector<common_sampler_type> common_sampler_types_from_names(const std::vector<std::string> & names) {
    // sampler names can be written multiple ways; generate aliases from canonical names
    static const auto sampler_name_map = []{
        // canonical sampler name mapping
        std::unordered_map<std::string, common_sampler_type> canonical_name_map {
            { "dry",         COMMON_SAMPLER_TYPE_DRY         },
            { "top_k",       COMMON_SAMPLER_TYPE_TOP_K       },
            { "top_p",       COMMON_SAMPLER_TYPE_TOP_P       },
            { "top_n_sigma", COMMON_SAMPLER_TYPE_TOP_N_SIGMA },
            { "typ_p",       COMMON_SAMPLER_TYPE_TYPICAL_P   },
            { "min_p",       COMMON_SAMPLER_TYPE_MIN_P       },
            { "temperature", COMMON_SAMPLER_TYPE_TEMPERATURE },
            { "xtc",         COMMON_SAMPLER_TYPE_XTC         },
            { "infill",      COMMON_SAMPLER_TYPE_INFILL      },
            { "penalties",   COMMON_SAMPLER_TYPE_PENALTIES   },
            { "adaptive_p",  COMMON_SAMPLER_TYPE_ADAPTIVE_P  }
        };
        std::unordered_map<std::string, common_sampler_type> alias_name_map;
        for (const auto & entry : canonical_name_map) {
            const std::string & canonical = entry.first;
            if (canonical.find('_') == std::string::npos) {
                continue;
            }
            // kebab-case: "top-k", "min-p", etc.
            {
                std::string kebab_case = canonical;
                std::replace(kebab_case.begin(), kebab_case.end(), '_', '-');
                alias_name_map.insert({kebab_case, entry.second});
            }
            // no dash: "topk", "minp", etc.
            {
                std::string no_dash = canonical;
                no_dash.erase(std::remove(no_dash.begin(), no_dash.end(), '_'), no_dash.end());
                alias_name_map.insert({no_dash, entry.second});
            }
        }
        // misc. aliases
        alias_name_map.insert({"nucleus", COMMON_SAMPLER_TYPE_TOP_P});
        alias_name_map.insert({"temp",    COMMON_SAMPLER_TYPE_TEMPERATURE});
        alias_name_map.insert({"typ",     COMMON_SAMPLER_TYPE_TYPICAL_P});
        // include aliases + canonical names in the complete mapping
        alias_name_map.merge(canonical_name_map);
        return alias_name_map;
    }();

    std::vector<common_sampler_type> samplers;
    samplers.reserve(names.size());

    for (const auto & name : names) {
        std::string name_lower = name;
        std::transform(name_lower.begin(), name_lower.end(), name_lower.begin(), ::tolower);
        auto sampler = sampler_name_map.find(name_lower);
        if (sampler != sampler_name_map.end()) {
            samplers.push_back(sampler->second);
            continue;
        }
        LOG_WRN("%s: unable to match sampler by name '%s'\n", __func__, name_lower.c_str());
    }

    return samplers;
}

std::vector<common_sampler_type> common_sampler_types_from_chars(const std::string & chars) {
    std::unordered_map<char, common_sampler_type> sampler_name_map = {
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_DRY),         COMMON_SAMPLER_TYPE_DRY },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TOP_K),       COMMON_SAMPLER_TYPE_TOP_K },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TYPICAL_P),   COMMON_SAMPLER_TYPE_TYPICAL_P },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TOP_P),       COMMON_SAMPLER_TYPE_TOP_P },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TOP_N_SIGMA), COMMON_SAMPLER_TYPE_TOP_N_SIGMA },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_MIN_P),       COMMON_SAMPLER_TYPE_MIN_P },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TEMPERATURE), COMMON_SAMPLER_TYPE_TEMPERATURE },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_XTC),         COMMON_SAMPLER_TYPE_XTC },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_INFILL),      COMMON_SAMPLER_TYPE_INFILL },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_PENALTIES),   COMMON_SAMPLER_TYPE_PENALTIES },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_ADAPTIVE_P),  COMMON_SAMPLER_TYPE_ADAPTIVE_P },
    };

    std::vector<common_sampler_type> samplers;
    samplers.reserve(chars.size());

    for (const auto & c : chars) {
        const auto sampler = sampler_name_map.find(c);
        if (sampler != sampler_name_map.end()) {
            samplers.push_back(sampler->second);
        } else {
            LOG_WRN("%s: unable to match sampler by char '%c'\n", __func__, c);
        }
    }

    return samplers;
}

void common_sampling_add_preserved_tokens(common_params_sampling & sampling, const llama_vocab * vocab, const std::vector<std::string> & tokens) {
    GGML_ASSERT(vocab != nullptr);
    for (const auto & t : tokens) {
        auto ids = common_tokenize(vocab, t, false, true);
        if (ids.size() == 1) {
            sampling.preserved_tokens.insert(ids[0]);
        }
    }
}

void common_sampling_add_grammar_triggers(common_params_sampling & sampling, const llama_vocab * vocab, std::vector<common_grammar_trigger> triggers) {
    GGML_ASSERT(vocab != nullptr);
    for (auto & trigger : triggers) {
        if (trigger.type == COMMON_GRAMMAR_TRIGGER_TYPE_WORD) {
            const auto & word = trigger.value;
            auto ids = common_tokenize(vocab, word, false, true);
            if (ids.size() == 1) {
                auto token = ids[0];
                if (std::find(sampling.preserved_tokens.begin(), sampling.preserved_tokens.end(), (llama_token) token) == sampling.preserved_tokens.end()) {
                    throw std::runtime_error("Grammar trigger word should be marked as preserved token: " + word);
                }
                common_grammar_trigger token_trigger;
                token_trigger.type  = COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN;
                token_trigger.value = word;
                token_trigger.token = token;
                sampling.grammar_triggers.push_back(std::move(token_trigger));
            } else {
                sampling.grammar_triggers.push_back({COMMON_GRAMMAR_TRIGGER_TYPE_WORD, word});
            }
        } else {
            sampling.grammar_triggers.push_back(std::move(trigger));
        }
    }
    if (sampling.grammar_lazy && sampling.grammar_triggers.empty()) {
        throw std::runtime_error("Error: no triggers set for lazy grammar!");
    }
}
