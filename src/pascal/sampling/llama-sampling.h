#pragma once
// Device sampling on the llama side (local patches 0045, 0058, 0066, 0135, 0140, 0164), Alex_C.T Pascal fork,
// D5 category "sampling". The llama_context::lp66_* / lp140_* members are defined in llama-sampling.cpp; these are
// the helpers that llama-context.cpp and llama-sampling.cpp share.
#include "ggml.h"
#include "ggml-backend.h"

#include <cstdint>
#include <vector>

// meta backend entry points used by llama-context.cpp and llama-sampling.cpp (moved with 0066)
extern "C" {
    bool           ggml_backend_is_meta(ggml_backend_t backend);
    bool           ggml_backend_buffer_is_meta(ggml_backend_buffer_t buf); // local patch 0161
    size_t         ggml_backend_meta_n_backends(ggml_backend_t meta_backend);
    ggml_backend_t ggml_backend_meta_simple_backend(ggml_backend_t meta_backend, size_t index);
    struct ggml_tensor * ggml_backend_meta_tensor_part(const struct ggml_tensor * tensor, size_t index);
    void           ggml_backend_meta_launch_defer(ggml_backend_t meta_backend, bool defer); // 0170
    void           ggml_backend_meta_launch_join (ggml_backend_t meta_backend);             // 0170
    size_t         ggml_backend_meta_buffer_n_parts(ggml_backend_buffer_t buf); // 0092
    struct ggml_backend_meta_split_state ggml_backend_meta_tensor_split_state(const struct ggml_tensor * tensor);
}

bool lp135_enabled();
bool lp164_single_ok(ggml_backend_t be);
void lp45_get_logits(ggml_backend_t be, ggml_tensor * t, float * dst, int64_t n_out, int64_t n_vocab,
        const std::vector<int32_t> & ids);
void lp58_forget_all();
bool lp66_enabled();
bool llama_lp140_debug();
