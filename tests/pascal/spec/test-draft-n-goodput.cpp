// --spec-draft-n-adapt-goodput: the draft length rule on simulated rounds. No model or GPU needed.
#include "../../../common/pascal/spec/draft-n-goodput.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

static int failures = 0;

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #cond); ++failures; } } while (0)

// a text kind: acceptance of draft position i given the earlier ones
struct text_kind {
    const char * name;
    std::vector<float> p; // [5]
};

// round time (us) of length len: 11 ms without draft, 4.7 ms per draft token (2x P5000, Qwen4, commit 573c99b6a),
// plus a replay of 3 ms after a rejected token; us_per_token is changed to check that the rule learns another cost
static float us_per_token = 4700.0f;
static float us_per_change = 0.0f;   // extra time of the first round after a length change (12-21: ~45 ms on 2x P5000)

static float round_us(int len, bool rejected) {
    return 11000.0f + us_per_token * float(len) + (rejected ? 3000.0f : 0.0f);
}

static float expected_tokens(const text_kind & k, int len) {
    float e = 1.0f, run = 1.0f;
    for (int i = 0; i < len; ++i) {
        run *= k.p[i];
        e += run;
    }
    return e;
}

static float expected_rate(const text_kind & k, int len) {
    float p_all = 1.0f;
    for (int i = 0; i < len; ++i) {
        p_all *= k.p[i];
    }
    const float t = (1.0f - p_all) * round_us(len, true) + p_all * round_us(len, false);
    return expected_tokens(k, len) / t;
}

static float best_fixed_rate(const text_kind & k, int lo, int hi) {
    float best = 0.0f;
    for (int l = lo; l <= hi; ++l) {
        best = std::max(best, expected_rate(k, l));
    }
    return best;
}

struct sim_result {
    double tokens  = 0.0;
    double us      = 0.0;
    int    changes = 0;
    std::vector<int> hist = std::vector<int>(6, 0);
    double rate() const { return tokens / us; }
};

static sim_result run(common_draft_n_goodput & gp, const text_kind & k, int rounds, std::mt19937 & rng) {
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    std::normal_distribution<float> noise(1.0f, 0.05f);
    sim_result r;
    static int prev_len = 0;
    for (int i = 0; i < rounds; ++i) {
        const int len = gp.seqs[0].n;
        int acc = 0;
        while (acc < len && u(rng) < k.p[acc]) {
            acc++;
        }
        const float t = round_us(len, acc < len) * noise(rng) + (prev_len && len != prev_len ? us_per_change : 0.0f);
        prev_len = len;
        r.tokens += acc + 1;
        r.us     += t;
        r.hist[len]++;
        gp.learn_time(len, t, acc < len);
        const int n = gp.learn(0, len, acc);
        CHECK(n >= gp.n_min && n <= gp.n_max);
        r.changes += n != len;
    }
    return r;
}

static void print(const char * what, const text_kind & k, const sim_result & r, float best) {
    printf("%-26s %-6s %.2f tok/ms (best fixed %.2f, %5.1f %%), changes %3d, lengths 2..5: %d %d %d %d\n", what, k.name,
           r.rate() * 1000.0, best * 1000.0, 100.0 * r.rate() / best, r.changes, r.hist[2], r.hist[3], r.hist[4], r.hist[5]);
}

int main() {
    const text_kind prose = { "prose", { 0.66f, 0.62f, 0.58f, 0.55f, 0.52f } };
    const text_kind code  = { "code",  { 0.82f, 0.80f, 0.78f, 0.76f, 0.74f } };
    const text_kind copy  = { "copy",  { 0.98f, 0.97f, 0.97f, 0.96f, 0.96f } };

    // the best fixed lengths of the model: prose 2, copy 5
    CHECK(expected_rate(prose, 2) > expected_rate(prose, 3));
    CHECK(expected_rate(copy, 5) > expected_rate(copy, 4));

    const auto cfg = common_draft_n_goodput::config_from_env(nullptr);

    // steady text: within 5 % of the best fixed length (first 50 rounds left out)
    for (const auto * k : { &prose, &code, &copy }) {
        std::mt19937 rng(1234);
        common_draft_n_goodput gp;
        gp.init(1, 2, 5, cfg);
        run(gp, *k, 50, rng);
        const sim_result r = run(gp, *k, 4000, rng);
        const float best = best_fixed_rate(*k, 2, 5);
        print("steady", *k, r, best);
        CHECK(r.rate() >= 0.95 * best);
        // no flapping: at most one change per 20 rounds
        CHECK(r.changes <= 4000 / 20);
    }

    // a draft token that costs much less or much more than the prior cost
    for (float c : { 1000.0f, 12000.0f }) {
        us_per_token = c;
        for (const auto * k : { &prose, &code, &copy }) {
            std::mt19937 rng(42);
            common_draft_n_goodput gp;
            gp.init(1, 2, 5, cfg);
            run(gp, *k, 100, rng);
            const sim_result r = run(gp, *k, 3000, rng);
            const float best = best_fixed_rate(*k, 2, 5);
            char what[64];
            snprintf(what, sizeof(what), "steady, %.0f us per token", c);
            print(what, *k, r, best);
            CHECK(r.rate() >= 0.95 * best);
        }
    }
    us_per_token = 4700.0f;

    // prose stays mostly at 2, copy mostly at 4 or 5 (equal there), also after a long prose run
    {
        std::mt19937 rng(7);
        common_draft_n_goodput gp;
        gp.init(1, 2, 5, cfg);
        const sim_result rp = run(gp, prose, 2000, rng);
        CHECK(rp.hist[2] >= 1600);
        const sim_result rc = run(gp, copy, 2000, rng);
        print("after 2000 prose rounds", copy, rc, best_fixed_rate(copy, 2, 5));
        CHECK(rc.hist[4] + rc.hist[5] >= 1800);
        CHECK(rc.rate() >= 0.95 * best_fixed_rate(copy, 2, 5));
    }

    // a switch of text kind: the length follows within a few dozen rounds
    {
        std::mt19937 rng(99);
        common_draft_n_goodput gp;
        gp.init(1, 2, 5, cfg);
        run(gp, prose, 300, rng);
        CHECK(gp.seqs[0].n == 2);
        run(gp, copy, 60, rng);
        printf("prose -> copy, after 60 rounds: length %d\n", gp.seqs[0].n);
        CHECK(gp.seqs[0].n >= 4);
        run(gp, prose, 30, rng);
        printf("copy -> prose, after 30 rounds: length %d\n", gp.seqs[0].n);
        CHECK(gp.seqs[0].n <= 3);
    }

    // the acceptance changes mid-response: rounds until the length is within 3 % of the best fixed length of the new
    // text (median and 90th percentile over 100 runs, after 300 rounds of the old text)
    {
        const text_kind * kinds[3] = { &prose, &code, &copy };
        for (int a = 0; a < 3; ++a) {
            for (int b = 0; b < 3; ++b) {
                if (a == b) {
                    continue;
                }
                std::vector<int> n_rounds;
                for (int seed = 0; seed < 100; ++seed) {
                    std::mt19937 rng(seed);
                    common_draft_n_goodput gp;
                    gp.init(1, 2, 5, cfg);
                    run(gp, *kinds[a], 300, rng);
                    const float best = best_fixed_rate(*kinds[b], 2, 5);
                    int i = 0;
                    while (i < 200 && expected_rate(*kinds[b], gp.seqs[0].n) < 0.97f * best) {
                        run(gp, *kinds[b], 1, rng);
                        ++i;
                    }
                    n_rounds.push_back(i);
                }
                std::sort(n_rounds.begin(), n_rounds.end());
                printf("%-5s -> %-5s: right length after %2d rounds (median), %2d (90th percentile)\n", kinds[a]->name,
                       kinds[b]->name, n_rounds[50], n_rounds[90]);
                CHECK(n_rounds[50] <= 12);
                CHECK(n_rounds[90] <= 20);
            }
        }
    }

    // phases of 200 rounds: no worse than 90 % of the best fixed length of each phase, together
    {
        std::mt19937 rng(5);
        common_draft_n_goodput gp;
        gp.init(1, 2, 5, cfg);
        double tok = 0.0, us_best = 0.0, us = 0.0;
        for (int ph = 0; ph < 12; ++ph) {
            const text_kind & k = ph % 3 == 0 ? prose : ph % 3 == 1 ? copy : code;
            const sim_result r = run(gp, k, 200, rng);
            tok     += r.tokens;
            us      += r.us;
            us_best += r.tokens / best_fixed_rate(k, 2, 5);
        }
        printf("mixed phases: %.1f %% of the best fixed length per phase\n", 100.0 * us_best / us);
        CHECK(us_best / us >= 0.90);
    }

    // bounds: n_min == n_max is a fixed length
    {
        std::mt19937 rng(3);
        common_draft_n_goodput gp;
        gp.init(1, 3, 3, cfg);
        const sim_result r = run(gp, copy, 200, rng);
        CHECK(r.hist[3] == 200);
        gp.init(1, 9, 4, cfg);
        CHECK(gp.n_min == 4 && gp.n_max == 4);
    }

    // a new request starts at the floor and keeps the round times
    {
        std::mt19937 rng(11);
        common_draft_n_goodput gp;
        gp.init(2, 2, 5, cfg);
        run(gp, copy, 200, rng);
        CHECK(gp.seqs[0].n >= 4);
        CHECK(gp.seqs[1].n == 2);
        gp.reset(0);
        CHECK(gp.seqs[0].n == 2);
        CHECK(gp.s0 > 0.0f);
    }

    // round times: the prior shape until a round is timed, the prior slope with one timed length, the fit with more
    {
        common_draft_n_goodput gp;
        gp.init(1, 1, 5, cfg);
        CHECK(std::fabs(gp.round_time(2) - (1.0f + cfg.cost * 2.0f)) < 1e-6f);
        for (int i = 0; i < 100; ++i) {
            gp.learn_time(2, 18000.0f, false);
        }
        CHECK(std::fabs(gp.round_time(2) - 18000.0f) < 1.0f);
        CHECK(std::fabs(gp.round_time(4) / gp.round_time(2) - (1.0f + 4.0f * cfg.cost) / (1.0f + 2.0f * cfg.cost)) < 1e-3f);
        // a true slope of 6000 us per token (prior: 0.4 x 10000)
        for (int i = 0; i < 200; ++i) {   // blocks of 10 rounds per length: the first of a block is a change
            const bool two = (i / 10) % 2;
            gp.learn_time(two ? 2 : 4, two ? 22000.0f : 34000.0f, false);
        }
        printf("fit: T(1..5) = %.0f %.0f %.0f %.0f %.0f\n", gp.round_time(1), gp.round_time(2), gp.round_time(3), gp.round_time(4), gp.round_time(5));
        CHECK(std::fabs(gp.round_time(3) - 28000.0f) < 300.0f);
        CHECK(std::fabs(gp.round_time(5) - 40000.0f) < 1000.0f);   // change rounds are left out of the fit now
        // an outlier moves the estimate by at most ema x the old value
        const float t4 = gp.round_time(4);
        gp.learn_time(4, t4, false);   // the change to 4 (teaches the change cost, here 0)
        gp.learn_time(4, 300000.0f, false);
        CHECK(gp.round_time(4) <= t4 * (1.0f + 4.0f * cfg.ema));   // extrapolated from the other length's block
        // a rejected round teaches the extra time and not T
        const float t3 = gp.round_time(3);
        gp.learn_time(3, t3, false);   // the change to 3
        gp.learn_time(3, t3 + 3000.0f, true);
        // a change round teaches the change cost and neither T nor the rejection time
        const float sw0 = gp.t_sw;
        gp.learn_time(2, gp.round_time(2) + 45000.0f, false);
        CHECK(std::fabs(gp.t_sw - (sw0 > 0.0f ? sw0 + 0.2f * (45000.0f - sw0) : 45000.0f)) < 1.0f);
        CHECK(std::fabs(gp.round_time(3) - t3) < 1e-3f);
        CHECK(std::fabs(gp.round_time(3) - t3) < 1e-3f);
        CHECK(std::fabs(gp.t_rej - 3000.0f) < 1.0f);
    }

    // a length change costs ~3 rounds (45 ms, 2x P5000 Qwen4, 12-21): the rule must not lose to the base length on any
    // text (it did: copy t0 -7.7 % from two exploratory changes), and still find the long drafts of copied text
    {
        us_per_change = 45000.0f;
        for (const auto * k : { &prose, &code, &copy }) {
            for (int seed = 0; seed < 5; ++seed) {
                std::mt19937 rng(100 + seed);
                common_draft_n_goodput gp;
                gp.init(1, 2, 5, cfg);
                const sim_result r = run(gp, *k, 1500, rng);
                const float base = expected_rate(*k, 2) * 1500.0f / (1500.0f);
                char what[64];
                snprintf(what, sizeof(what), "45 ms per change, seed %d", seed);
                print(what, *k, r, best_fixed_rate(*k, 2, 5));
                printf("    %.1f %% of the base length\n", 100.0 * r.rate() / base);
                CHECK(r.rate() >= 0.98 * base);
                if (k == &copy) {
                    CHECK(r.rate() >= 0.95 * best_fixed_rate(*k, 2, 5));
                }
            }
        }
        // short requests (40 rounds, a new request each time): the exploration must not cost more than 2 %
        for (const auto * k : { &prose, &code }) {
            std::mt19937 rng(7);
            common_draft_n_goodput gp;
            gp.init(1, 2, 5, cfg);
            run(gp, *k, 200, rng);   // round times known, as on a running server
            double tok = 0, us = 0;
            for (int req = 0; req < 50; ++req) {
                gp.reset(0);
                const sim_result r = run(gp, *k, 40, rng);
                tok += r.tokens;
                us  += r.us;
            }
            printf("short requests, 45 ms per change %-6s %.1f %% of the base length\n", k->name, 100.0 * (tok / us) / expected_rate(*k, 2));
            CHECK(tok / us >= 0.98 * expected_rate(*k, 2));
        }
        us_per_change = 0.0f;
    }

    // the first rounds of a fresh server, as recorded on 12-23 (236 and 35 ms instead of 18), then easy text, then prose: the rule must
    // not keep the long drafts of the easy text (it did: 120 -> 83 tok/s and 48 -> 37 tok/s on two models)
    {
        us_per_token = 2450.0f;
        int n_bad = 0;
        for (int seed = 0; seed < 100; ++seed) {
            std::mt19937 rng(seed);
            common_draft_n_goodput gp;
            gp.init(1, 2, 5, cfg);
            for (float us : { 235669.0f, 34589.0f }) {
                gp.learn_time(2, us, false);
                gp.learn(0, 2, 2);
            }
            run(gp, copy, 80, rng);
            gp.reset(0);
            const sim_result r = run(gp, prose, 150, rng);
            if (seed < 3) {
                print("prose after a slow start", prose, r, best_fixed_rate(prose, 2, 5));
            }
            n_bad += r.hist[4] + r.hist[5] > 50;
        }
        printf("prose after a slow start: stuck on long drafts in %d of 100 runs\n", n_bad);
        CHECK(n_bad <= 5);
        us_per_token = 4700.0f;
    }

    // the tuning string: missing fields keep the default
    {
        const auto c = common_draft_n_goodput::config_from_env("0.8,0.05");
        CHECK(std::fabs(c.decay - 0.8f) < 1e-6f && std::fabs(c.hyst - 0.05f) < 1e-6f);
        CHECK(std::fabs(c.cost - cfg.cost) < 1e-6f && std::fabs(c.prior - cfg.prior) < 1e-6f);
        CHECK(std::fabs(c.horizon - cfg.horizon) < 1e-6f);
        CHECK(std::fabs(common_draft_n_goodput::config_from_env("0.85,0.03,0.4,0.7,0.05,48").horizon - 48.0f) < 1e-6f);
    }

    // local patch 0231: self-measured draft cost ratio (cheap draft on dense target, n_min = 1)
    {
        common_draft_n_goodput gp;
        gp.init(1, 1, 5, cfg, /*enable_self_cal=*/true);
        // Simulate a 27B dense target where verify is 30 ms and 1 draft step is 2.5 ms (c_true ~ 0.083)
        // With legacy hardcoded cost=0.40, n_min=1 stays trapped at 1; with self_cal, draft_us calibrates c_est immediately.
        for (int i = 0; i < 6; ++i) {
            gp.learn_time(1, 32500.0f, false, 2500.0f);
            gp.learn(0, 1, 1);
        }
        CHECK(gp.effective_cost() < 0.25f);
        CHECK(gp.seqs[0].n >= 2);
        // Warm reset starts a new chat above n_min once GPU timing is learned
        gp.reset(0);
        CHECK(gp.seqs[0].n >= 2);
    }

    // local patch 0231: concurrency-aware shared-batch timing detects non-linear MMVQ->MMQ cliff at L=2
    {
        common_draft_n_goodput gp;
        gp.init(4, 1, 5, cfg, /*enable_self_cal=*/true);
        const std::vector<uint32_t> active = { 0, 1, 2, 3 };
        // 4 chats at L=1 (B=8, MMVQ): 30 ms; at L=2 (B=12, MMQ cliff): 55 ms
        for (int i = 0; i < 5; ++i) {
            gp.learn_shared_time(4, 1, 30000.0f, true, 3000.0f);
            for (uint32_t s : active) { gp.learn(s, 1, 1); }
        }
        // Directly observe L=2 cliff
        gp.learn_shared_time(4, 2, 70000.0f, true, 6000.0f); // change round
        for (int i = 0; i < 5; ++i) {
            gp.learn_shared_time(4, 2, 55000.0f, true, 6000.0f);
        }
        // Direct t_len must preserve L=1 (30 ms) vs L=2 (55 ms) without linear-fit amnesia
        const auto & b4 = gp.shared_buckets[gp.bucket_idx(4)];
        CHECK(gp.shared_round_time(b4, 1) < 35000.0f);
        CHECK(gp.shared_round_time(b4, 2) > 50000.0f);
        CHECK(gp.choose_shared(4, active) == 1);
    }

    if (failures) {
        fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    printf("all checks passed\n");
    return 0;
}
