// ggml_get_rows_raw on the CPU backend (LLAMA_KV_PAGED): the gathered rows keep the source type and are the source
// rows byte for byte, also from a view of the first rows of a wider tensor (the KV view of a shared pool); dequantized,
// they equal what ggml_get_rows returns for the same indices.

#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static int test_type(ggml_type type, int n, int m, int r, int t) {
    ggml_init_params ip = { /*.mem_size =*/ 256*1024*1024, /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ false };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * cache = ggml_new_tensor_2d(ctx, type, n, m + 37);
    {
        std::vector<float> f(n);
        for (int64_t i = 0; i < cache->ne[1]; ++i) {
            for (int j = 0; j < n; ++j) {
                f[j] = (float) (rand() % 2001 - 1000) / 250.0f;
            }
            if (type == GGML_TYPE_F16 || type == GGML_TYPE_BF16) {
                ggml_get_type_traits_cpu(type)->from_float(f.data(), (char *) cache->data + i*cache->nb[1], n);
            } else {
                ggml_quantize_chunk(type, f.data(), (char *) cache->data + i*cache->nb[1], 0, 1, n, nullptr);
            }
        }
    }
    ggml_tensor * view = ggml_view_2d(ctx, cache, n, m, cache->nb[1], 0);

    ggml_tensor * rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t) r*t);
    for (int i = 0; i < r*t; ++i) {
        ((int32_t *) rows->data)[i] = rand() % m;
    }

    ggml_tensor * raw = ggml_get_rows_raw(ctx, view, rows);
    ggml_tensor * deq = ggml_get_rows(ctx, view, rows);
    // dequantize the gathered rows with the regular get_rows over an identity list
    ggml_tensor * ident = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t) r*t);
    for (int i = 0; i < r*t; ++i) {
        ((int32_t *) ident->data)[i] = i;
    }
    ggml_tensor * deq2 = ggml_get_rows(ctx, raw, ident);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, deq);
    ggml_build_forward_expand(gf, deq2);
    ggml_graph_compute_with_ctx(ctx, gf, 4);

    int bad = 0;
    if (raw->type != type) {
        bad++;
    }
    const size_t rs = ggml_row_size(type, n);
    for (int i = 0; i < r*t && !bad; ++i) {
        const int32_t src = ((int32_t *) rows->data)[i];
        if (memcmp((char *) raw->data + i*raw->nb[1], (char *) cache->data + src*cache->nb[1], rs) != 0) {
            bad++;
        }
    }
    for (int64_t i = 0; i < ggml_nelements(deq) && !bad; ++i) {
        if (((float *) deq->data)[i] != ((float *) deq2->data)[i]) {
            bad++;
        }
    }
    printf("%s: type %-7s n %4d m %6d r %5d t %d: %s\n", __func__, ggml_type_name(type), n, m, r, t, bad ? "FAIL" : "OK");
    ggml_free(ctx);
    return bad;
}

int main(void) {
    // keeps libggml linked: libggml-base refers to its backend registry (ggml-backend-meta)
    printf("%s: %zu backends registered\n", __func__, ggml_backend_reg_count());
    srand(1234);
    int bad = 0;
    for (ggml_type type : {GGML_TYPE_IQ4_NL, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_F16, GGML_TYPE_BF16}) {
        bad += test_type(type, 512, 300, 256, 1);
        bad += test_type(type, 512, 3000, 2304, 4);
        bad += test_type(type, 256, 7000, 512, 7);
    }
    return bad ? 1 : 0;
}
