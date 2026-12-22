// local patch 0137: on-device sampling of one MTP draft step (probabilistic drafting, top-k + softmax + draw).
// Inputs are the per-device top-k lists of the vocabulary-split draft logits (local indices + their part offsets).
// Each device merges both lists, keeps the k best (value desc, index asc), normalizes them (softmax at temperature 1, like
// the draft sampler chain top-k -> dist), draws with the host-provided uniform u, and writes
//   out_row[0]   = the chosen draft-vocabulary row (feeds the next draft step on the device),
//   out_ids[0:k] = the k candidate rows sorted by probability, out_p[0:k] = their probabilities (the draft distribution q).
#include "../../common.cuh"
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
        float e[32];
        for (int r = 0; r < k; ++r) { e[r] = topi[r] >= 0 ? expf(topv[r] - m) : 0.0f; s += e[r]; }
        const float target = u * s;
        float c = 0.0f; int pick = 0;
        for (int r = 0; r < k; ++r) {
            c += e[r];
            if (target < c) { pick = r; break; }
            pick = r;
        }
        out_row[0] = topi[pick];
        if (out_row2) { out_row2[0] = topi[pick]; }
        for (int r = 0; r < k; ++r) { out_ids[r] = topi[r]; out_p[r] = e[r] / s; }
    }
}

// LLAMA_MTP_OPT_PICK_FUSED: top-K of one row in a single block. Each thread keeps a sorted local list of its strided
// elements, each warp merges its 32 lists in K rounds, then warp 0 merges the warp results in K rounds.
// Order: value descending, equal values -> smaller index (the same order lp137_sample_kernel merges with).
#define LP137_TOPK_THREADS 1024
#define LP137_TOPK_WARPS   (LP137_TOPK_THREADS / 32)

static __device__ __forceinline__ bool lp137_better(const float va, const int ia, const float vb, const int ib) {
    return va > vb || (va == vb && ia < ib);
}

// K rounds of warp argmax over the heads of the lanes' sorted lists (lv/li hold K entries per lane, p = head)
template <int K>
static __device__ __forceinline__ void lp137_warp_merge(const float * lv, const int * li, float * ov, int * oi) {
    const int lane = threadIdx.x % 32;
    int p = 0;
    for (int r = 0; r < K; ++r) {
        float bv = p < K ? lv[p] : -INFINITY;
        int   bi = p < K ? li[p] : 0x7fffffff;
        int   bl = lane;
        for (int o = 16; o > 0; o >>= 1) {
            const float v2 = __shfl_xor_sync(0xffffffff, bv, o);
            const int   i2 = __shfl_xor_sync(0xffffffff, bi, o);
            const int   l2 = __shfl_xor_sync(0xffffffff, bl, o);
            if (lp137_better(v2, i2, bv, bi) || (v2 == bv && i2 == bi && l2 < bl)) {
                bv = v2; bi = i2; bl = l2;
            }
        }
        if (lane == bl) {
            p++;
        }
        if (lane == 0) {
            ov[r] = bv;
            oi[r] = bi;
        }
    }
}

template <int K>
static __global__ void lp137_topk_kernel(const float * __restrict__ x, const int nv, float * __restrict__ out) {
    __shared__ float wv[LP137_TOPK_WARPS * K];
    __shared__ int   wi[LP137_TOPK_WARPS * K];

    float lv[K];
    int   li[K];
#pragma unroll
    for (int r = 0; r < K; ++r) {
        lv[r] = -INFINITY;
        li[r] = 0x7fffffff;
    }
    // ascending indices per thread: an equal value never displaces an earlier one
    for (int t = threadIdx.x; t < nv; t += blockDim.x) {
        const float v = x[t];
        if (!lp137_better(v, t, lv[K - 1], li[K - 1])) {
            continue; // also drops NaN
        }
        int p = K - 1;
#pragma unroll
        for (int q = K - 1; q > 0; --q) {
            if (q == p && lp137_better(v, t, lv[q - 1], li[q - 1])) {
                lv[q] = lv[q - 1];
                li[q] = li[q - 1];
                p = q - 1;
            }
        }
        lv[p] = v;
        li[p] = t;
    }

    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    float mv[K];
    int   mi[K];
    lp137_warp_merge<K>(lv, li, mv, mi);
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < K; ++r) {
            wv[warp*K + r] = mv[r];
            wi[warp*K + r] = mi[r];
        }
    }
    __syncthreads();

    if (warp == 0) {
        // lane l merges the sorted result of warp l (LP137_TOPK_WARPS == 32)
#pragma unroll
        for (int r = 0; r < K; ++r) {
            lv[r] = wv[lane*K + r];
            li[r] = wi[lane*K + r];
        }
        lp137_warp_merge<K>(lv, li, mv, mi);
        if (lane == 0) {
            int32_t * oi = (int32_t *) (out + K);
#pragma unroll
            for (int r = 0; r < K; ++r) {
                out[r] = mv[r];
                oi[r]  = mi[r];
            }
        }
    }
}

bool ggml_backend_cuda_lp137_topk(ggml_backend_t backend, const float * x, int nv, int k, float * out) {
    static_assert(LP137_TOPK_WARPS == 32, "the final merge takes one warp result per lane");
    if (nv < k || k != 10) {
        return false;
    }
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx->device);
    lp137_topk_kernel<10><<<1, LP137_TOPK_THREADS, 0, ctx->stream()>>>(x, nv, out);
    CUDA_CHECK(cudaGetLastError());
    return true;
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
