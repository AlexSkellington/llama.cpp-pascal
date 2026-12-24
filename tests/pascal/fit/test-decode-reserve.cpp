// local patch 0187f: the decode slot reservation and the auto-fit (issue 62 review, D3). No GPU needed.
#include "../../../src/pascal/fit/llama-decode-reserve.h"

#include <cstdint>
#include <cstdio>
#include <vector>

static int failures = 0;

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #cond); ++failures; } } while (0)

constexpr size_t MiB = 1024*1024;

// One tensor-split GPU of the test box 2 shape in the review: the decode graphs take 357 MiB at 550,400 cells and outgrow the
// 384 MiB budget before 606,208 cells. Weights and fixed buffers 6 GiB, the KV 9 KiB per cell, 16 GiB per GPU.
static size_t want_at(uint64_t cells) { return size_t(30*MiB + double(cells) * (327.0*MiB / 550400.0)); }
static size_t kv_at(uint64_t cells)   { return size_t(cells * 9 * 1024); }
constexpr size_t total = 16384*MiB, weights = 6144*MiB, budget = 384*MiB, keep = 768*MiB, margin = 256*MiB;

static size_t gpu_free_at(uint64_t cells) {
    const size_t used = weights + kv_at(cells);
    return used < total ? total - used : 0;
}

// what lp87_reserve reserves on this GPU (one capacity ladder in one arena: all or nothing)
static size_t reserved_at(uint64_t cells, bool fixed) {
    const std::vector<size_t> sz = { want_at(cells) };
    return llama_decode_reserve_fits(sz, { false }, budget, keep, gpu_free_at(cells), fixed) ? sz[0] : 0;
}

// what the auto-fit counts as the decode reservation at a probe: reserved, plus (0187f) the part built on demand
static size_t counted_at(uint64_t cells, bool fixed, bool count_short) {
    const size_t got = reserved_at(cells, fixed);
    return got + (count_short ? llama_decode_reserve_short({ want_at(cells) }, { got })[0] : 0);
}

// the auto-fit's rule: the most cells (256-aligned) whose probe leaves the margin after what it counts
static uint64_t fit_cells(bool fixed, bool count_short) {
    uint64_t best = 0;
    for (uint64_t n = 256; n < 2000000; n += 256) {
        const size_t f = gpu_free_at(n);
        const size_t c = counted_at(n, fixed, count_short);
        if (f >= c + margin) {
            best = n;
        }
    }
    return best;
}

int main() {
    // the budget drops the whole reservation once the graphs outgrow it (the old rule)
    CHECK(reserved_at(550400, false) == want_at(550400));
    CHECK(want_at(550400) / MiB == 357);
    CHECK(reserved_at(606208, false) == 0);
    // fixed by the auto-fit: kept
    CHECK(reserved_at(606208, true) == want_at(606208));

    // more cells never means a smaller counted reserve (0187f), from a short context to past the GPU's capacity
    size_t prev = 0;
    bool   drop_old = false;
    size_t prev_old = 0;
    for (uint64_t n = 4096; n <= 1200000; n += 4096) {
        const size_t c = counted_at(n, true, true);
        CHECK(c >= prev);
        prev = c;
        const size_t o = counted_at(n, false, false);
        drop_old |= o < prev_old;
        prev_old = o;
    }
    CHECK(drop_old);   // the old rule did shrink it: the bug this fixes

    // the chosen size keeps room for the whole reservation at run time, with the margin
    const uint64_t n_new = fit_cells(true, true);
    CHECK(n_new > 0);
    CHECK(gpu_free_at(n_new) >= want_at(n_new) + margin);
    // the old rule chose a larger pool whose decode graphs, built on demand, no longer fit beside the margin
    const uint64_t n_old = fit_cells(false, false);
    CHECK(n_old > n_new);
    CHECK(gpu_free_at(n_old) < want_at(n_old) + margin);

    // fit off (D4): production runs a fixed ctx-size of 819,200 cells with no auto-fit. The reservation is fixed by default
    // there too, so the budget no longer drops it; LLAMA_LP0187_FIXED=0 restores the old rule
    CHECK(llama_decode_reserve_fixed(true, "0"));
    CHECK(llama_decode_reserve_fixed(false, nullptr));
    CHECK(llama_decode_reserve_fixed(false, "1"));
    CHECK(!llama_decode_reserve_fixed(false, "0"));
    {
        const uint64_t n = 819200;
        const size_t want = want_at(n);
        CHECK(want > budget);
        // a GPU with room: the old rule reserved nothing, the fixed one reserves all, nothing is left for mid-session
        const size_t roomy = want + keep + 512*MiB;
        CHECK(!llama_decode_reserve_fits({ want }, { false }, budget, keep, roomy, llama_decode_reserve_fixed(false, "0")));
        CHECK(llama_decode_reserve_fits({ want }, { false }, budget, keep, roomy, llama_decode_reserve_fixed(false, nullptr)));
        CHECK(llama_decode_reserve_short_max(llama_decode_reserve_short({ want }, { want }), { false }) == 0);
        // a GPU without room: nothing reserved, and the shortfall the load warning reports is the whole reservation
        const size_t tight = want + keep - 1;
        CHECK(!llama_decode_reserve_fits({ want }, { false }, budget, keep, tight, true));
        CHECK(llama_decode_reserve_short_max(llama_decode_reserve_short({ want, 7*MiB }, { 0, 0 }), { false, true }) == want);
    }

    // the rule itself: host backends and empty sizes never limit, keep and free memory always apply
    CHECK(llama_decode_reserve_fits({ 900*MiB, 1 }, { false, false }, budget, keep, 2048*MiB, true));
    CHECK(!llama_decode_reserve_fits({ 900*MiB }, { false }, budget, keep, 2048*MiB, false));
    CHECK(llama_decode_reserve_fits({ 900*MiB }, { true }, budget, keep, 100*MiB, false));
    CHECK(!llama_decode_reserve_fits({ 900*MiB }, { false }, budget, keep, 1500*MiB, true));   // 900 + 768 > 1500
    CHECK(llama_decode_reserve_fits({ 900*MiB }, { false }, budget, keep, SIZE_MAX, true));
    CHECK((llama_decode_reserve_short({ 10, 5, 0 }, { 4, 9 }) == std::vector<size_t>{ 6, 0, 0 }));

    if (failures == 0) {
        printf("PASS: test-decode-reserve\n");
    }
    return failures != 0;
}
