// Paired PLE regression probe. Run via ple_parity.py, which also checks
// that the mapped run actually dispatched CUDA GET_ROWS on both devices.
#include "llama.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdio>
#include <initializer_list>
#include <memory>

int main(int argc, char ** argv) {
    if (argc != 2) {
        return 1;
    }
    llama_backend_init();
    ggml_backend_load_all();

    auto mp = llama_model_default_params();
    float split[128] = {1, 1};
    llama_model_tensor_buft_override cpu[] = {
        {"^per_layer_token_embd\\.weight$", ggml_backend_cpu_buffer_type()},
        {nullptr, nullptr},
    };
    mp.split_mode = LLAMA_SPLIT_MODE_TENSOR;
    mp.tensor_split = split;
    mp.n_gpu_layers = 999;
    mp.tensor_buft_overrides = cpu;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[1], mp), llama_model_free);
    if (!model) {
        return 2;
    }

    auto cp = llama_context_default_params();
    cp.n_ctx = 4096;
    cp.n_batch = cp.n_ubatch = 512;
    cp.n_threads = cp.n_threads_batch = 8;
    cp.type_k = cp.type_v = GGML_TYPE_IQ4_NL;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
        llama_init_from_model(model.get(), cp), llama_free);
    if (!ctx) {
        return 3;
    }

    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
        llama_batch_ext_init(ctx.get()), llama_batch_ext_free);
    if (!batch || nv < 42032) {
        return 4;
    }
    int pos = 0;
    for (int width : {512, 1, 2, 3, 4, 8, 1, 2, 3, 4, 8}) {
        llama_batch_ext_clear(batch.get());
        for (int i = 0; i < width; ++i, ++pos) {
            const llama_pos coords[4] = {pos, pos, pos, 0};
            const int idx = llama_batch_ext_add_token(batch.get(), 0, 32 + (pos*241 + pos*pos) % 42000);
            if (idx < 0 || !llama_batch_ext_set_pos(batch.get(), idx, coords) ||
                    !llama_batch_ext_set_output_logits(batch.get(), idx, width <= 8 || i == width - 1)) {
                return 5;
            }
        }
        if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            return 6;
        }
        const int rows = width == 512 ? 1 : width;
        for (int row = 0; row < rows; ++row) {
            const float * logits = llama_get_logits_ith(ctx.get(), row - rows);
            if (!logits) {
                return 7;
            }
            for (int j = 0; j < nv; ++j) {
                if (!std::isfinite(logits[j])) {
                    fprintf(stderr, "nonfinite %d %d %d\n", pos, row, j);
                    return 8;
                }
            }
            if (fwrite(logits, sizeof(float), nv, stdout) != size_t(nv)) {
                return 9;
            }
        }
        fprintf(stderr, "probe width=%d rows=%d nv=%d pass\n", width, rows, nv);
    }
    batch.reset();
    ctx.reset();
    model.reset();
    llama_backend_free();
    return fflush(stdout);
}
