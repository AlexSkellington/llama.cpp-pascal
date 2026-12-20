#pragma once

#include "ggml-backend.h"

// local patch 0140: target sampling on the devices (lp140.cu)
bool ggml_backend_cuda_lp140_sample(ggml_backend_t backend, int n_rows, int big,
        const float * v0, const int32_t * i0, const float * v1, const int32_t * i1,
        const int32_t * map, const float * rs0, const float * rs1, const float * ev0, const float * ev1,
        const int32_t * I, int32_t * OUT);
bool ggml_backend_cuda_lp140_rowstats(ggml_backend_t backend, const float * x, int nv, int n_rows, float * out);
bool ggml_backend_cuda_lp143_verify(ggml_backend_t backend, const int32_t * I, const int32_t * OUT, int outc, int n_rows, int32_t * res);
bool ggml_backend_cuda_lp140_gather(ggml_backend_t backend, const float * x, int nv, int off, const int32_t * rows,
        const int32_t * ids, int n, float * out);

// local patch 0137: on-device MTP draft sampling (lp137.cu)
bool ggml_backend_cuda_lp137_sample(ggml_backend_t backend, const float * v0, const int32_t * i0, int n0, int off0,
        const float * v1, const int32_t * i1, int n1, int off1, int k, float u, int32_t * out_row, int32_t * out_row2,
        int32_t * out_ids, float * out_p);
// LLAMA_MTP_OPT_PICK_FUSED: top-k (k <= 16) of one row of nv logits in one launch; out = [k values][k local indices as
// int32], value descending, ties by smaller index; NaN never selected
bool ggml_backend_cuda_lp137_topk(ggml_backend_t backend, const float * x, int nv, int k, float * out);

// local patch 0169b/c: scatter staged graph inputs from the GPU's staging copy (lp169.cu); segs = {u64 src, u64 dst, u32 size, u32 pad}[n]
bool ggml_backend_cuda_lp169_scatter(ggml_backend_t backend, const void * segs, int n);
