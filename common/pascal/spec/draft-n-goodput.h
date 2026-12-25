#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

// --spec-draft-n-adapt-goodput: per sequence, the draft length with the most tokens per time, chosen again after every
// verified draft.
//   tokens of a round of length L: E(L) = 1 + sum_{i<L} prod_{k<=i} a_k, a_k = acceptance of draft position k given
//   that the positions before it were accepted (decayed hit and try counts, so a long draft with one late miss counts
//   one miss and not a miss rate of the averaging weight)
//   time of a round of length L: T(L) + (1 - P(all L accepted)) x R. T = a + b x L is fitted to rounds with every
//   token accepted (decayed, so it follows context growth and load), with a prior cost per draft token (b = cost x a)
//   that decides while only one length is timed. R (a checkpoint replay, a resampled token) is what a round with a
//   rejected token takes on top. A round is timed from its draft start to the next draft start of the same sequence;
//   the times are shared by all sequences.
// Changing the length costs time of its own (graphs of the new verify width and draft chain, ~2-3 rounds a change).
// The first timed round after a change teaches that cost (and not T); a candidate length is scored with it spread over
// `horizon` rounds (twice away from the base length: a change is usually followed by one back; once back to it), so
// short exploratory changes that cannot pay back are not made.
// A position is estimated with the one before it as a prior worth k_prev rounds. A position that is not drafted any
// more keeps its counts while they decay, so its estimate moves toward the one of the position before it: a length
// left after a bad patch is tried again once the earlier positions look good.
//
// local patch 0231 (spec-goodput-self-calibrate):
//   1) Self-measured draft-step cost ratio c_est from measured draft_us + verify-width margin, removing the hardcoded
//      0.40 prior across diverse Pascal GPUs (P2000-P6000) and dense/MoE targets.
//   2) Direct drift-scaled per-length EMA t_len[L] (us) for any length with >= 2 clean samples, capturing non-linear
//      kernel/batch transitions (e.g. MMVQ -> MMQ) without linear-fit amnesia or context-depth staleness.
//   3) Self-scaled switch-cost prior (2 * round_time until the first switch is measured) and warm reset() to the best
//      prior length for the learned GPU timing, curbing early CUDA-graph recapture thrashing.
//   4) Concurrency-aware shared-batch timing buckets (per active drafting count >= 2), allowing multi-chat batches to
//      learn and select their own highest-goodput shared draft length dynamically instead of pinning to n_min.
struct common_draft_n_goodput {
    struct config {
        float decay = 0.85f; // per learned round, on the counts of every position
        float hyst  = 0.03f; // a new length must win by this fraction of tokens per time
        float cost  = 0.40f; // prior time of one draft token / time of a round without draft
        float prior = 0.70f; // prior acceptance of the first draft position
        float ema   = 0.05f; // weight of a new round time
        float horizon = 24.0f; // rounds a length change is expected to last (its cost is spread over them)
        bool  cost_overridden = false; // true when LLAMA_SPEC_N_ADAPT_GP explicitly set cost
    };

    // LLAMA_SPEC_N_ADAPT_GP="decay,hyst,cost,prior,ema,horizon" overrides the config (tuning aid, missing fields keep
    // the default)
    static config config_from_env(const char * e) {
        config c;
        if (e) {
            float v[6] = { c.decay, c.hyst, c.cost, c.prior, c.ema, c.horizon };
            const int n_read = sscanf(e, "%f,%f,%f,%f,%f,%f", &v[0], &v[1], &v[2], &v[3], &v[4], &v[5]);
            c.decay   = std::clamp(v[0], 0.0f, 1.0f);
            c.hyst    = std::max(v[1], 0.0f);
            c.cost    = std::max(v[2], 0.0f);
            c.prior   = std::clamp(v[3], 0.0f, 1.0f);
            c.ema     = std::clamp(v[4], 0.01f, 1.0f);
            c.horizon = std::max(v[5], 1.0f);
            c.cost_overridden = n_read >= 3;
        }
        return c;
    }

    // weight (in rounds) of the estimate of the position before, in the estimate of a position
    static constexpr float k_prev = 3.0f;

    struct seq_state {
        std::vector<float> hit;   // [n_max]
        std::vector<float> n_try; // [n_max]
        int32_t n = 0;            // length of the next draft
    };

    struct shared_bucket {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, st0 = 0.0f, st1 = 0.0f;
        float t_sw  = 0.0f;
        float c_est = 0.0f;
        int32_t c_n = 0;
        int32_t last_len = 0;
        int32_t n = 1;
        std::vector<float> t_len; // direct drift-scaled EMA (us) per length
        std::vector<float> w_len; // sample count per length

        void reset_bucket(int32_t n_min_in, int32_t n_max_in) {
            s0 = s1 = s2 = st0 = st1 = 0.0f;
            t_sw  = 0.0f;
            c_est = 0.0f;
            c_n   = 0;
            last_len = 0;
            n = std::clamp<int32_t>(n_min_in, 1, std::max<int32_t>(1, n_max_in));
            t_len.assign(n_max_in + 1, 0.0f);
            w_len.assign(n_max_in + 1, 0.0f);
        }
    };

    config cfg;
    int32_t n_min = 1;
    int32_t n_max = 1;
    bool self_cal = false;

    std::vector<seq_state> seqs;
    // decayed sums over the timed rounds with every token accepted: weight, len, len^2, time, len x time
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, st0 = 0.0f, st1 = 0.0f;
    float t_rej = 0.0f; // extra time (us) of a round with a rejected token
    float t_sw  = 0.0f; // extra time (us) of the first round after a length change
    int32_t last_len = 0; // length of the last timed round

    // 0231 self-calibration state
    float   c_est = 0.0f;
    int32_t c_n   = 0;
    std::vector<float> t_len;
    std::vector<float> w_len;
    std::vector<shared_bucket> shared_buckets;

    void init(uint32_t n_seq, int32_t lo, int32_t hi, const config & c, bool enable_self_cal = false) {
        cfg      = c;
        n_max    = std::max<int32_t>(1, hi);
        n_min    = std::clamp<int32_t>(lo, 1, n_max);
        self_cal = enable_self_cal;
        s0 = s1 = s2 = st0 = st1 = 0.0f;
        t_rej = 0.0f;
        t_sw  = 0.0f;
        last_len = 0;
        c_est = 0.0f;
        c_n   = 0;
        t_len.assign(n_max + 1, 0.0f);
        w_len.assign(n_max + 1, 0.0f);
        shared_buckets.resize(std::max<uint32_t>(n_seq + 1, 5));
        for (auto & b : shared_buckets) {
            b.reset_bucket(n_min, n_max);
        }
        seqs.assign(n_seq, {});
        for (uint32_t s = 0; s < n_seq; ++s) {
            reset(s);
        }
    }

    float effective_cost() const {
        if (self_cal && !cfg.cost_overridden && c_n > 0) {
            return c_est;
        }
        return cfg.cost;
    }

    // a new request: the acceptance is learned again, the round times are kept
    void reset(uint32_t seq) {
        auto & st = seqs[seq];
        st.hit.assign(n_max, 0.0f);
        st.n_try.assign(n_max, 0.0f);
        st.n = n_min;
        if (self_cal && s0 > 0.0f) {
            int32_t best = n_min;
            float g_best = goodput(st, n_min);
            for (int32_t l = n_min + 1; l <= n_max; ++l) {
                const float g = goodput(st, l);
                if (g > g_best) {
                    best = l;
                    g_best = g;
                }
            }
            st.n = best;
        }
    }

    float expected(const seq_state & st, int32_t len) const {
        float e   = 1.0f;
        float run = 1.0f;
        float a   = cfg.prior;
        for (int32_t k = 0; k < len; ++k) {
            a    = (st.hit[k] + k_prev * a) / (st.n_try[k] + k_prev);
            run *= a;
            e   += run;
        }
        return e;
    }

    static float linear_round_time(float s0_in, float s1_in, float s2_in, float st0_in, float st1_in, float c, int32_t len) {
        if (s0_in <= 0.0f) {
            return 1.0f + c * float(len);
        }
        const float lambda = 2.0f;
        const float m00 = s0_in + lambda * c * c;
        const float m01 = s1_in - lambda * c;
        const float m11 = s2_in + lambda;
        const float det = m00 * m11 - m01 * m01;
        if (det <= 0.0f) {
            return st0_in / s0_in * (1.0f + c * float(len)) / (1.0f + c * s1_in / s0_in);
        }
        const float a = (st0_in * m11 - st1_in * m01) / det;
        const float b = std::max(0.0f, (st1_in * m00 - st0_in * m01) / det);
        return std::max(a + b * float(len), 1.0f);
    }

    static void update_direct_t_len(std::vector<float> & tl, std::vector<float> & wl, int32_t len, float x, float ema) {
        if (wl[len] <= 0.0f) {
            tl[len] = x;
            wl[len] = 1.0f;
        } else {
            const float old_t = tl[len];
            const float a_ema = std::max(ema, 1.0f / (wl[len] + 1.0f));
            const float new_t = old_t + a_ema * (x - old_t);
            tl[len] = new_t;
            wl[len] = std::min(wl[len] + 1.0f, 1.0f / ema);
            // Carry proportional context-depth drift to other measured lengths so none go stale
            if (old_t > 0.0f && wl[len] >= 4.0f) {
                const float scale = std::clamp(new_t / old_t, 0.96f, 1.04f);
                for (size_t k = 1; k < tl.size(); ++k) {
                    if ((int32_t) k != len && wl[k] > 0.0f) {
                        tl[k] *= scale;
                    }
                }
            }
        }
    }

    float round_time(int32_t len) const {
        if (self_cal && s0 > 0.0f && len >= 1 && len <= n_max && w_len[len] >= 2.0f && t_len[len] > 0.0f) {
            return std::max(t_len[len], 1.0f);
        }
        return linear_round_time(s0, s1, s2, st0, st1, effective_cost(), len);
    }

    float p_full(const seq_state & st, int32_t len) const {
        float run = 1.0f;
        float a   = cfg.prior;
        for (int32_t k = 0; k < len; ++k) {
            a    = (st.hit[k] + k_prev * a) / (st.n_try[k] + k_prev);
            run *= a;
        }
        return run;
    }

    float goodput(const seq_state & st, int32_t len) const {
        const float t = round_time(len) + (1.0f - p_full(st, len)) * t_rej;
        return t > 0.0f ? expected(st, len) / t : 0.0f;
    }

    float effective_t_sw(int32_t len) const {
        if (t_sw > 0.0f) {
            return t_sw;
        }
        if (self_cal && s0 > 0.0f && c_n > 0) {
            return 2.0f * round_time(len);
        }
        return 0.0f;
    }

    float goodput_after_change(const seq_state & st, int32_t len) const {
        const float n_changes = len == n_min ? 1.0f : 2.0f;
        const float t = round_time(len) + (1.0f - p_full(st, len)) * t_rej + n_changes * effective_t_sw(len) / cfg.horizon;
        return t > 0.0f ? expected(st, len) / t : 0.0f;
    }

    void learn_time(int32_t len, float us, bool rejected, float draft_us = 0.0f) {
        if (len < 1 || len > n_max || us <= 0.0f) {
            return;
        }
        if (s0 > 0.0f && us < 0.5f * round_time(len)) {
            s0 = s1 = s2 = st0 = st1 = 0.0f;
            t_rej = 0.0f;
            t_sw  = 0.0f;
            last_len = 0;
            c_est = 0.0f;
            c_n   = 0;
            std::fill(t_len.begin(), t_len.end(), 0.0f);
            std::fill(w_len.begin(), w_len.end(), 0.0f);
        }
        const bool changed = last_len > 0 && len != last_len;
        last_len = len;
        if (changed) {
            if (s0 > 0.0f) {
                const float t = round_time(len);
                const float x = std::clamp(us - t, 0.0f, 8.0f * t);
                t_sw = t_sw > 0.0f ? t_sw + 0.2f * (x - t_sw) : x;
            }
            return;
        }
        if (rejected) {
            if (self_cal && c_n == 0 && draft_us > 0.0f && draft_us < 0.95f * us) {
                const float t_ver = std::max(1.0f, us - draft_us);
                // draft_us measures ctx_dft only; add 0.08 verify-width margin as lower-bound slope prior
                c_est = std::clamp((draft_us / float(len)) / t_ver + 0.08f, 0.12f, 1.0f);
                c_n   = 1;
            }
            if (s0 > 0.0f) {
                const float t = round_time(len);
                const float x = std::clamp(us - t, 0.0f, 2.0f * t);
                t_rej = t_rej > 0.0f ? t_rej + cfg.ema * (x - t_rej) : x;
            }
            return;
        }
        float x = us;
        if (s0 > 0.0f) {
            const float t = round_time(len);
            x = std::clamp(us, 0.5f * t, 2.0f * t);
        }
        const float d = 1.0f - cfg.ema;
        const float l = float(len);
        s0  = d * s0  + 1.0f;
        s1  = d * s1  + l;
        s2  = d * s2  + l * l;
        st0 = d * st0 + x;
        st1 = d * st1 + l * x;
        if (self_cal) {
            if (draft_us > 0.0f && draft_us < 0.95f * x) {
                const float t_ver = std::max(1.0f, x - draft_us);
                const float c_obs = std::clamp((draft_us / l) / t_ver + 0.08f, 0.12f, 1.0f);
                c_est = c_n > 0 ? c_est + 0.15f * (c_obs - c_est) : c_obs;
                c_n++;
            }
            update_direct_t_len(t_len, w_len, len, x, cfg.ema);
        }
    }

    int32_t learn(uint32_t seq, int32_t n_draft, int32_t n_accepted) {
        auto & st = seqs[seq];
        n_draft = std::min(n_draft, n_max);
        if (n_draft > 0) {
            for (int32_t i = 0; i < n_max; ++i) {
                st.hit[i]   *= cfg.decay;
                st.n_try[i] *= cfg.decay;
            }
            const int32_t n_seen = std::min(n_draft, n_accepted + 1);
            for (int32_t i = 0; i < n_seen; ++i) {
                st.n_try[i] += 1.0f;
                st.hit[i]   += i < n_accepted ? 1.0f : 0.0f;
            }
        }
        return choose(seq);
    }

    int32_t choose(uint32_t seq) {
        auto & st = seqs[seq];
        int32_t best   = st.n;
        float   g_best = goodput(st, st.n);
        const float g_cur = g_best;
        for (int32_t l = n_min; l <= n_max; ++l) {
            if (self_cal && l != st.n && w_len[l] < 2.0f && std::abs(l - st.n) > 1) {
                continue;
            }
            const float g = l == st.n ? goodput(st, l) : goodput_after_change(st, l);
            if (g > g_best) {
                best   = l;
                g_best = g;
            }
        }
        if (best != st.n && g_best > g_cur * (1.0f + cfg.hyst)) {
            st.n = best;
        }
        return st.n;
    }

    // ---- Concurrency-aware shared-batch regime (patch 0231) ----
    size_t bucket_idx(int32_t n_active) const {
        const int32_t hi = (int32_t) shared_buckets.size() - 1;
        return (size_t) std::clamp<int32_t>(n_active, 2, std::max<int32_t>(2, hi));
    }

    int32_t shared_n(int32_t n_active) const {
        if (!self_cal || shared_buckets.empty()) {
            return n_min;
        }
        return shared_buckets[bucket_idx(n_active)].n;
    }

    float shared_round_time(const shared_bucket & b, int32_t len) const {
        if (b.s0 > 0.0f && len >= 1 && len <= n_max && b.w_len[len] >= 2.0f && b.t_len[len] > 0.0f) {
            return std::max(b.t_len[len], 1.0f);
        }
        // Multi-chat verify batches scale with n_active * (1 + L); use a realistic verify+draft slope prior
        // (>= 0.35) for unmeasured lengths so shared batches never blindly climb into an unmeasured MMQ cliff.
        const float c = (!cfg.cost_overridden && b.c_n > 0) ? std::max(0.35f, b.c_est) : std::max(0.35f, cfg.cost);
        return linear_round_time(b.s0, b.s1, b.s2, b.st0, b.st1, c, len);
    }

    void learn_shared_time(int32_t n_active, int32_t len, float us, bool any_rejected, float draft_us = 0.0f) {
        if (!self_cal || n_active < 2 || len < 1 || len > n_max || us <= 0.0f || shared_buckets.empty()) {
            return;
        }
        (void) any_rejected;
        auto & b = shared_buckets[bucket_idx(n_active)];
        if (b.s0 > 0.0f && us < 0.5f * shared_round_time(b, len)) {
            b.reset_bucket(n_min, n_max);
        }
        const bool changed = b.last_len > 0 && len != b.last_len;
        b.last_len = len;
        if (changed) {
            if (b.s0 > 0.0f) {
                const float t = shared_round_time(b, len);
                const float x = std::clamp(us - t, 0.0f, 8.0f * t);
                b.t_sw = b.t_sw > 0.0f ? b.t_sw + 0.2f * (x - b.t_sw) : x;
            }
            return;
        }
        float x = us;
        if (b.s0 > 0.0f) {
            const float t = shared_round_time(b, len);
            x = std::clamp(us, 0.5f * t, 2.5f * t);
        }
        const float d = 1.0f - cfg.ema;
        const float l = float(len);
        b.s0  = d * b.s0  + 1.0f;
        b.s1  = d * b.s1  + l;
        b.s2  = d * b.s2  + l * l;
        b.st0 = d * b.st0 + x;
        b.st1 = d * b.st1 + l * x;
        if (draft_us > 0.0f && draft_us < 0.95f * x) {
            const float t_ver = std::max(1.0f, x - draft_us);
            const float c_obs = std::clamp((draft_us / l) / t_ver + 0.25f, 0.35f, 1.0f);
            b.c_est = b.c_n > 0 ? b.c_est + 0.15f * (c_obs - b.c_est) : c_obs;
            b.c_n++;
        }
        update_direct_t_len(b.t_len, b.w_len, len, x, cfg.ema);
    }

    int32_t choose_shared(int32_t n_active, const std::vector<uint32_t> & active_seqs) {
        if (!self_cal || n_active < 2 || active_seqs.empty() || shared_buckets.empty()) {
            return n_min;
        }
        auto & b = shared_buckets[bucket_idx(n_active)];
        if (b.s0 <= 0.0f) {
            return b.n;
        }
        const int32_t hi = std::min<int32_t>(n_max, 4);
        const auto avg_exp = [&](int32_t len) {
            float sum = 0.0f;
            for (uint32_t s : active_seqs) {
                sum += expected(seqs[s], len);
            }
            return sum / float(active_seqs.size());
        };
        const auto score = [&](int32_t len, bool is_cur) {
            const float t_base = shared_round_time(b, len);
            const float t_sw_eff = b.t_sw > 0.0f ? b.t_sw : 2.0f * t_base;
            const float n_ch = len == n_min ? 1.0f : 2.0f;
            const float t = is_cur ? t_base : (t_base + n_ch * t_sw_eff / cfg.horizon);
            return t > 0.0f ? avg_exp(len) / t : 0.0f;
        };

        int32_t best = b.n;
        float g_cur  = score(b.n, true);
        float g_best = g_cur;
        for (int32_t l = n_min; l <= hi; ++l) {
            if (l != b.n && b.w_len[l] < 2.0f && std::abs(l - b.n) > 1) {
                continue;
            }
            const float g = score(l, l == b.n);
            if (g > g_best) {
                best   = l;
                g_best = g;
            }
        }
        if (best != b.n && g_best > g_cur * (1.0f + cfg.hyst)) {
            b.n = best;
        }
        return b.n;
    }
};
