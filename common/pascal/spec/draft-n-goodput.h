#pragma once

#include <algorithm>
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
// Changing the length costs time of its own (graphs of the new verify width and draft chain, 2x P5000 Qwen4: ~45 ms
// a change, 12-21). The first timed round after a change teaches that cost (and not T); a candidate length is scored
// with it spread over `horizon` rounds (twice away from the base length: a change is usually followed by one back; once
// back to it), so short exploratory changes that cannot pay back are not made.
// A position is estimated with the one before it as a prior worth k_prev rounds. A position that is not drafted any
// more keeps its counts while they decay, so its estimate moves toward the one of the position before it: a length
// left after a bad patch is tried again once the earlier positions look good.
struct common_draft_n_goodput {
    struct config {
        float decay = 0.85f; // per learned round, on the counts of every position
        float hyst  = 0.03f; // a new length must win by this fraction of tokens per time
        float cost  = 0.40f; // prior time of one draft token / time of a round without draft
        float prior = 0.70f; // prior acceptance of the first draft position
        float ema   = 0.05f; // weight of a new round time
        float horizon = 24.0f; // rounds a length change is expected to last (its cost is spread over them)
    };

    // LLAMA_SPEC_N_ADAPT_GP="decay,hyst,cost,prior,ema,horizon" overrides the config (tuning aid, missing fields keep
    // the default)
    static config config_from_env(const char * e) {
        config c;
        if (e) {
            float v[6] = { c.decay, c.hyst, c.cost, c.prior, c.ema, c.horizon };
            sscanf(e, "%f,%f,%f,%f,%f,%f", &v[0], &v[1], &v[2], &v[3], &v[4], &v[5]);
            c.decay   = std::clamp(v[0], 0.0f, 1.0f);
            c.hyst    = std::max(v[1], 0.0f);
            c.cost    = std::max(v[2], 0.0f);
            c.prior   = std::clamp(v[3], 0.0f, 1.0f);
            c.ema     = std::clamp(v[4], 0.01f, 1.0f);
            c.horizon = std::max(v[5], 1.0f);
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

    config cfg;
    int32_t n_min = 1;
    int32_t n_max = 1;

    std::vector<seq_state> seqs;
    // decayed sums over the timed rounds with every token accepted: weight, len, len^2, time, len x time
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, st0 = 0.0f, st1 = 0.0f;
    float t_rej = 0.0f; // extra time (us) of a round with a rejected token
    float t_sw  = 0.0f; // extra time (us) of the first round after a length change
    int32_t last_len = 0; // length of the last timed round

    void init(uint32_t n_seq, int32_t lo, int32_t hi, const config & c) {
        cfg   = c;
        n_max = std::max<int32_t>(1, hi);
        n_min = std::clamp<int32_t>(lo, 1, n_max);
        seqs.assign(n_seq, {});
        for (uint32_t s = 0; s < n_seq; ++s) {
            reset(s);
        }
        s0 = s1 = s2 = st0 = st1 = 0.0f;
        t_rej = 0.0f;
        t_sw  = 0.0f;
        last_len = 0;
    }

    // a new request: the acceptance is learned again, the round times are kept
    void reset(uint32_t seq) {
        auto & st = seqs[seq];
        st.hit.assign(n_max, 0.0f);
        st.n_try.assign(n_max, 0.0f);
        st.n = n_min;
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

    // the fitted T(len): a + b x len; relative units (1 = a round without draft) until a round is timed
    float round_time(int32_t len) const {
        if (s0 <= 0.0f) {
            return 1.0f + cfg.cost * float(len);
        }
        // least squares on the decayed samples plus lambda x (b - cost x a)^2: with one timed length the prior cost
        // gives the slope, timed lengths far apart outweigh it
        const float lambda = 2.0f;
        const float c   = cfg.cost;
        const float m00 = s0 + lambda * c * c;
        const float m01 = s1 - lambda * c;
        const float m11 = s2 + lambda;
        const float det = m00 * m11 - m01 * m01;
        if (det <= 0.0f) {
            return st0 / s0 * (1.0f + c * float(len)) / (1.0f + c * s1 / s0);
        }
        const float a = (st0 * m11 - st1 * m01) / det;
        const float b = std::max(0.0f, (st1 * m00 - st0 * m01) / det);
        return std::max(a + b * float(len), 1.0f);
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

    // goodput of changing to len: the change cost spread over the horizon, twice for a change away from the base length
    // (there and, usually, back), once for the change back to it (a wrong length must not be kept because leaving it
    // costs too)
    float goodput_after_change(const seq_state & st, int32_t len) const {
        const float n_changes = len == n_min ? 1.0f : 2.0f;
        const float t = round_time(len) + (1.0f - p_full(st, len)) * t_rej + n_changes * t_sw / cfg.horizon;
        return t > 0.0f ? expected(st, len) / t : 0.0f;
    }

    // a round of length len took us (rejected: a draft token was rejected)
    void learn_time(int32_t len, float us, bool rejected) {
        if (len < 1 || len > n_max || us <= 0.0f) {
            return;
        }
        if (s0 > 0.0f && us < 0.5f * round_time(len)) {
            // a round can be slow for many reasons, but never faster than it is: the times so far were those of a server that
            // was still warming up (first round of a fresh one: 236 ms, normal: 18 ms), so they are dropped, not averaged
            s0 = s1 = s2 = st0 = st1 = 0.0f;
            t_rej = 0.0f;
            t_sw  = 0.0f;
            last_len = 0;
        }
        const bool changed = last_len > 0 && len != last_len;
        last_len = len;
        if (changed) {   // the first round of a new length: its extra time is the change cost
            if (s0 > 0.0f) {
                const float t = round_time(len);
                const float x = std::clamp(us - t, 0.0f, 8.0f * t);
                t_sw = t_sw > 0.0f ? t_sw + 0.2f * (x - t_sw) : x;
            }
            return;
        }
        if (rejected) {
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
    }

    // a draft of n_draft tokens of seq was verified with n_accepted accepted; returns the length of its next draft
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
};
