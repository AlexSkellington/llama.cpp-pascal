#pragma once

// local patch 0140: target sampling on the devices (tensor split) - the sampler chain as a list of device operations

#include "llama.h"

#include <cstdint>
#include <random>
#include <vector>

enum lp140_op_type : int32_t {
    LP140_OP_BIAS   = 1,
    LP140_OP_TOPK   = 2,
    LP140_OP_PEN    = 3,
    LP140_OP_TOPP   = 4,
    LP140_OP_MINP   = 5,
    LP140_OP_TEMP   = 6,
    LP140_OP_DIST   = 7,
    LP140_OP_GREEDY = 8,
};

struct lp140_op {
    int32_t type;
    int32_t i0;
    int32_t i1;
    float   f0;
    float   f1;
    float   f2;
};

struct lp140_plan {
    std::vector<lp140_op>    ops;
    std::vector<llama_token> bias_ids;   // ascending, unique
    std::vector<float>       bias_vals;
    const llama_sampler *    pen  = nullptr;   // penalties sampler (per-row token counts)
    llama_sampler *          dist = nullptr;   // dist sampler (host draws)
    int32_t                  why  = 0;         // LLAMA_DEVS_* reason when the chain cannot run on the devices
    bool open             = false;   // top-p / min-p without a top-k before: the wide lists + whole-vocabulary normalization
    bool wide             = false;   // a top-k above 64 before any truncation: the wide lists
    bool raise            = false;   // the chain raises a token before its first truncation (positive bias, raising penalty)
    bool pen_before_close = false;   // the penalties run before the first truncation
    bool pen_raise        = false;   // ... and can raise a logit
};

// false (with plan.why set) if the chain has a sampler the devices do not run
bool lp140_make_plan(llama_sampler * chain, lp140_plan & plan);

// per-row (id, count) penalty pairs: the penalties window after accepting prefix[0..n_prefix); ids ascending.
// false if the window is too large for the device path
bool lp140_pen_counts(const llama_sampler * pen, const llama_token * prefix, int32_t n_prefix,
                      std::vector<int32_t> & ids, std::vector<int32_t> & counts);

// the next draws of the dist sampler (draw0 .. draw0 + n - 1 from now) without consuming them
void lp140_dist_peek(llama_sampler * dist, int32_t draw0, int32_t n, double * u);
// consume n draws (what n host applications of the chain would have used); dist may be null
void lp140_dist_commit(llama_sampler * dist, int32_t n);

// validity of a prepared row: the RNG is n_draws past base, the penalties window holds exactly these counts
std::mt19937 lp140_dist_rng(llama_sampler * dist);
bool lp140_dist_at(llama_sampler * dist, const std::mt19937 & base, int32_t n_draws);
bool lp140_pen_matches(const llama_sampler * pen, const std::vector<int32_t> & ids, const std::vector<int32_t> & counts);
