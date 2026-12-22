#pragma once

#include <cstdint>

// GP104 and GP102 use the same SM 6.1 query bands. Keep the allocator and
// launcher on one policy, including the 4096-row floor for short vision decode.
namespace pascal_attention {
inline bool decode_shape(int64_t queries, int64_t rows, int64_t min_rows, int64_t max_queries) {
    // Alex_C.T 12-20: DP4A at every cache length (was 1024 / 2048 / 4096 rows by batch size, below which the
    // IQ4_NL / Q8_0 cache was expanded to F16 for the FP32 tile); GGML_CUDA_LP0031_MIN_KV still sets a floor
    if (min_rows < 0) {
        min_rows = 0;
    }
    return queries <= max_queries && queries < 128 && rows >= 1 && rows >= min_rows;
}

// wide (GGML_CUDA_PASCAL_STAGED_PREFILL_WIDE): any queries >= 128 and no 262144-row cap
inline bool staged_shape(int columns, int64_t queries, int64_t rows, int64_t q_heads, int64_t kv_heads, bool wide = false) {
    const bool grouped = (columns == 2 && q_heads == 6*kv_heads) || (columns == 8 && q_heads == 8*kv_heads);
    if (!grouped || rows < 32768) {
        return false;
    }
    return wide ? queries >= 128 : (queries == 1024 && rows <= 262144);
}
} // namespace pascal_attention
