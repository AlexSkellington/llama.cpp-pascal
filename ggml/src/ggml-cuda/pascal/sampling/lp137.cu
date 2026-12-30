// local patch 0137: on-device sampling of one MTP draft step (probabilistic drafting, top-k + softmax + draw).
// Inputs are the per-device top-k lists of the vocabulary-split draft logits (local indices + their part offsets).
// Each device merges both lists, keeps the k best (value desc, index asc), normalizes them (softmax at temperature 1, like
// the draft sampler chain top-k -> dist), draws with the host-provided uniform u, and writes
//   out_row[0]   = the chosen draft-vocabulary row (feeds the next draft step on the device),
//   out_ids[0:k] = the k candidate rows sorted by probability, out_p[0:k] = their probabilities (the draft distribution q).
#include "../common-all.cuh"
#include "sampling-device.cuh"
#include "ggml-cuda.h"
#include "ggml-backend-impl.h"

#define LP137_MAXC 256

static __global__ void lp137_sample_kernel(
        const float * __restrict__ v0, const int32_t * __restrict__ i0, const int n0, const int off0,
        const float * __restrict__ v1, const int32_t * __restrict__ i1, const int n1, const int off1,
        const int k, const float u, int32_t * __restrict__ out_row, int32_t * __restrict__ out_row2, int32_t * __restrict__ out_ids, float * __restrict__ out_p) {
    __shared__ float sv[LP137_MAXC];
    __shared__ int   si[LP137_MAXC];
    __shared__ float rv[32];
    __shared__ int   rp[32];
    __shared__ float topv[32];
    __shared__ int   topi[32];
    const int n = n0 + n1;
    for (int t = threadIdx.x; t < n; t += blockDim.x) {
        if (t < n0) { sv[t] = v0[t]; si[t] = i0[t] + off0; }
        else        { sv[t] = v1[t - n0]; si[t] = i1[t - n0] + off1; }
    }
    __syncthreads();
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, nwarps = blockDim.x / 32;
    for (int r = 0; r < k; ++r) {
        // block argmax: larger value wins, equal values -> smaller row
        float bv = -INFINITY; int bp = -1;
        for (int t = threadIdx.x; t < n; t += blockDim.x) {
            const float x = sv[t];
            if (bp < 0 || x > bv || (x == bv && si[t] < si[bp])) { bv = x; bp = t; }
        }
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffff, bv, o);
            const int   op = __shfl_xor_sync(0xffffffff, bp, o);
            if (op >= 0 && (bp < 0 || ov > bv || (ov == bv && si[op] < si[bp]))) { bv = ov; bp = op; }
        }
        if (lane == 0) { rv[warp] = bv; rp[warp] = bp; }
        __syncthreads();
        if (threadIdx.x == 0) {
            float b = -INFINITY; int p = -1;
            for (int w = 0; w < nwarps; ++w) {
                if (rp[w] >= 0 && (p < 0 || rv[w] > b || (rv[w] == b && si[rp[w]] < si[p]))) { b = rv[w]; p = rp[w]; }
            }
            topv[r] = b; topi[r] = p >= 0 ? si[p] : -1;
            if (p >= 0) { sv[p] = -INFINITY; si[p] = 0x7fffffff; } // removed from later rounds
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        const float m = topv[0];
        float s = 0.0f;
        // No thread uses the winning logits after this point. Reuse their
        // shared slots for exponentials instead of a dynamic local array.
        for (int r = 0; r < k; ++r) {
            topv[r] = topi[r] >= 0 ? expf(topv[r] - m) : 0.0f;
            s += topv[r];
        }
        const float target = u * s;
        float c = 0.0f; int pick = 0;
        for (int r = 0; r < k; ++r) {
            c += topv[r];
            if (target < c) { pick = r; break; }
            pick = r;
        }
        out_row[0] = topi[pick];
        if (out_row2) { out_row2[0] = topi[pick]; }
        for (int r = 0; r < k; ++r) { out_ids[r] = topi[r]; out_p[r] = topv[r] / s; }
    }
}

// returns false when the arguments are out of range (the caller falls back to the host path)
bool ggml_backend_cuda_lp137_sample(ggml_backend_t backend,
        const float * v0, const int32_t * i0, int n0, int off0,
        const float * v1, const int32_t * i1, int n1, int off1,
        int k, float u, int32_t * out_row, int32_t * out_row2, int32_t * out_ids, float * out_p) {
    if (n0 < 0 || n1 < 0 || n0 + n1 > LP137_MAXC || k < 1 || k > 32 || k > n0 + n1) {
        return false;
    }
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx->device);
    lp137_sample_kernel<<<1, 128, 0, ctx->stream()>>>(v0, i0, n0, off0, v1, i1, n1, off1, k, u, out_row, out_row2, out_ids, out_p);
    CUDA_CHECK(cudaGetLastError());
    return true;
}
