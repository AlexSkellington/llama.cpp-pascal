#pragma once

// Alex_C.T: the smallest cache length (KV rows) that uses the 1/2-query tiles (PR#30) and the 3-query tile (PR#31).
// Host code only, no CUDA: tests/pascal/fattn/test-short-tile-min-kv.cpp checks it alone.

#include <cstdint>

// Not a speed limit: a start below 8192 is allowed but changes the last digits of the attention result, because the
// short tiles split and add up the cache in another order than the 4-query tile they replace.
constexpr int64_t ALEX_C_T_SHORT_TILE_MIN_KV = 8192;

// GGML_CUDA_PASCAL_SHORT_TILE_MIN_KV: 32 to 8192 in steps of 32, digits only (the route itself only gets cache lengths
// that are multiples of FATTN_KQ_STRIDE = 256). Unset or empty gives the default. Anything else gives the default
// too, with *valid = false: a typing error never changes a result.
inline int64_t Alex_C_T_short_tile_min_kv_parse(const char * value, bool * valid) {
    *valid = true;
    if (!value || !*value) {
        return ALEX_C_T_SHORT_TILE_MIN_KV;
    }
    int64_t n = 0;
    for (const char * c = value; *c; ++c) {
        if (*c < '0' || *c > '9' || (n = 10*n + (*c - '0')) > ALEX_C_T_SHORT_TILE_MIN_KV) {
            *valid = false;
            return ALEX_C_T_SHORT_TILE_MIN_KV;
        }
    }
    if (n < 32 || n % 32 != 0) {
        *valid = false;
        return ALEX_C_T_SHORT_TILE_MIN_KV;
    }
    return n;
}

inline bool Alex_C_T_short_tile_rows_ok(int64_t rows, int64_t min_rows) {
    return rows >= min_rows && rows % 32 == 0;
}
