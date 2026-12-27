// local patch 0140: sampling on the devices (tensor split), vLLM-parity placement.
//
// One block per output row. Inputs: the per-device top-K lists of the vocabulary-split logits of the last decode (device 0's
// own list and a copy of device 1's list), the per-device row statistics (max, sum exp(x - max)) for full-vocabulary
// normalization, optional "extra" tokens whose raw logits were gathered on the devices (tokens the chain raises: positive
// logit bias, negative penalties; or every adjusted token when top-p / min-p run without a top-k before them), plus a packed
// description of the host sampler chain (local patch 0140 plan, src/llama-sampler.cpp).
//
// The kernel runs the chain like llama-sampler.cpp does on the host (same operations, order and float roundings: every float op
// is a correctly rounded double op rounded once to float because this file is built with -use_fast_math) and proves per row
// that the result equals the full-vocabulary result: F = the largest logit any token outside the candidates can have; a
// truncation is exact only if the tokens it keeps are all strictly above F. Top-p without a top-k uses the full-vocabulary
// normalization from the row statistics (the host sums 248k floats sequentially, so p differs from the host by its rounding).
// Rows that cannot be proven get a non-zero status and the host samples them.
//
// Packed inputs, one int32 blob I (floats and doubles in their own sections of it):
//   I[0] n_rows, I[1] n_ops, I[2] n_bias, I[3] bias ids offset, I[4] k0, I[5] k1, I[6] off0, I[7] off1, I[8] trunc0,
//   I[9] trunc1, I[10] ops offset (3 ints per op: type, i0, i1), I[11] rows offset (8 ints per row: phys, pen_off, pen_n,
//   dis_off, dis_n, ext_base, ext_n, -), I[12] bias values offset (F), I[13] F section offset, I[14] D section offset
//   (8-byte aligned), I[15] extra ids offset, I[16] 1 = row statistics available
//   F: ops floats at 3*op (f0, f1, f2), then the bias values; D: the draw u of every row
// Outputs (one blob): ints per row OI[row*(5+OUTC) ..] = status, n, selected, sorted, draws, ids[OUTC]; then floats per row
// OF[row*2*OUTC ..] = logits[OUTC], p[OUTC]. Reduced draft heads (local patch 0135): map turns list ids into token ids.
#include "../common-all.cuh"
#include "sampling-device.cuh"
#include "ggml-cuda.h"
#include "ggml-backend-impl.h"

#define LP140_SMALL_C 256
#define LP140_SMALL_O 128
#define LP140_BIG_C   1280
#define LP140_BIG_O   1024

enum lp140_k_op { K_BIAS = 1, K_TOPK = 2, K_PEN = 3, K_TOPP = 4, K_MINP = 5, K_TEMP = 6, K_DIST = 7, K_GREEDY = 8 };
enum lp140_k_status {
    S_OK = 0, S_TOPK_FRONTIER = 10, S_OPEN_TOPP = 11, S_OPEN_DIST = 12, S_MINP_FRONTIER = 13, S_TEMP0_FRONTIER = 14,
    S_GREEDY_FRONTIER = 15, S_OPEN_END = 16, S_TOO_MANY = 17, S_NAN = 18, S_BAD_OP = 19,
};

// correctly rounded float arithmetic in a fast-math translation unit
static __device__ __forceinline__ float r_add(float a, float b) { return __double2float_rn(__dadd_rn((double) a, (double) b)); }
static __device__ __forceinline__ float r_sub(float a, float b) { return __double2float_rn(__dadd_rn((double) a, -(double) b)); }
static __device__ __forceinline__ float r_mul(float a, float b) { return __double2float_rn(__dmul_rn((double) a, (double) b)); }
static __device__ __forceinline__ float r_div(float a, float b) { return __double2float_rn(__ddiv_rn((double) a, (double) b)); }
static __device__ __forceinline__ float r_exp(float x) { return __double2float_rn(exp((double) x)); }

// a before b in a descending sort (larger value first, equal values: smaller id first)
static __device__ __forceinline__ bool lp140_before(float va, int ia, float vb, int ib) {
    return va > vb || (va == vb && ia < ib);
}

static __device__ int lp140_find_i(const int32_t * ids, int n, int id) { // ids ascending
    int lo = 0, hi = n - 1;
    while (lo <= hi) {
        const int m = (lo + hi) >> 1;
        const int x = ids[m];
        if (x == id) { return m; }
        if (x < id) { lo = m + 1; } else { hi = m - 1; }
    }
    return -1;
}

// sort the first n entries descending (value desc, id asc), moving p and the raw value along; all threads participate
static __device__ void lp140_sort_desc(int n, int * cid, float * cv, float * cp, float * cr, int * sid, float * sv, float * sp, float * sr) {
    for (int t = threadIdx.x; t < n; t += blockDim.x) {
        const float v = cv[t]; const int id = cid[t];
        int r = 0;
        for (int u = 0; u < n; ++u) {
            r += lp140_before(cv[u], cid[u], v, id) ? 1 : 0;
        }
        sid[r] = id; sv[r] = v; sp[r] = cp[t]; sr[r] = cr[t];
    }
    __syncthreads();
    for (int t = threadIdx.x; t < n; t += blockDim.x) {
        cid[t] = sid[t]; cv[t] = sv[t]; cp[t] = sp[t]; cr[t] = sr[t];
    }
    __syncthreads();
}

template <int MAXC, int OUTC>
static __global__ void lp140_kernel(
        const float * __restrict__ v0, const int32_t * __restrict__ i0,
        const float * __restrict__ v1, const int32_t * __restrict__ i1,
        const int32_t * __restrict__ map, const float * __restrict__ rs0, const float * __restrict__ rs1,
        const float * __restrict__ ev0, const float * __restrict__ ev1,
        const int32_t * __restrict__ I, int32_t * __restrict__ OUT) {
    __shared__ int   cid[MAXC]; __shared__ float cv[MAXC]; __shared__ float cp[MAXC]; __shared__ float cr[MAXC];
    __shared__ int   sid[MAXC]; __shared__ float sv[MAXC]; __shared__ float sp[MAXC]; __shared__ float sr[MAXC];
    __shared__ int   n, S, C, st, sel, draws, stats_ok;
    __shared__ float F;

    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int n_rows = I[0];
    const int n_ops = I[1], n_bias = I[2], bias_off = I[3], k0 = I[4], k1 = I[5], off0 = I[6], off1 = I[7];
    const int trunc0 = I[8], trunc1 = I[9], ops_off = I[10], rows_off = I[11], biasf_off = I[12];
    const int ext_ids_off = I[15], have_stats = I[16];
    const float  * FB = (const float  *) (I + I[13]);
    const double * D  = (const double *) (I + I[14]);
    int32_t * OI = OUT;
    float   * OF = (float *) (OUT + (size_t) n_rows*(5 + OUTC));
    const int * R = I + rows_off + 8*row;
    const int phys = R[0], pen_off = R[1], pen_n = R[2], dis_off = R[3], dis_n = R[4], ext_base = R[5], ext_n = R[6];
    const int nlist = k0 + k1;
    const int ntot  = nlist + ext_n;

    // 1) the two lists (map: reduced draft vocabulary -> token ids) and the gathered extra tokens
    if (ntot > MAXC) {
        if (tid == 0) { st = S_TOO_MANY; n = 0; S = 0; sel = -1; draws = 0; }
        __syncthreads();
        goto done;
    }
    for (int t = tid; t < ntot; t += blockDim.x) {
        int id; float v;
        if (t < k0)         { id = i0[(size_t) phys*k0 + t] + off0;        v = v0[(size_t) phys*k0 + t]; id = map ? map[id] : id; }
        else if (t < nlist) { id = i1[(size_t) phys*k1 + t - k0] + off1;   v = v1[(size_t) phys*k1 + t - k0]; id = map ? map[id] : id; }
        else                { const int e = ext_base + t - nlist; id = I[ext_ids_off + e]; v = id < off1 ? ev0[e] : ev1[e]; }
        sid[t] = id; sv[t] = v;
    }
    __syncthreads();
    if (tid == 0) {
        float f = -INFINITY;
        int bad = 0;
        if (trunc0) { float m = INFINITY; for (int t = 0; t < k0; ++t) { m = fminf(m, sv[t]); } f = fmaxf(f, m); }
        if (trunc1) { float m = INFINITY; for (int t = k0; t < nlist; ++t) { m = fminf(m, sv[t]); } f = fmaxf(f, m); }
        for (int t = 0; t < ntot; ++t) { bad |= isnan(sv[t]) ? 1 : 0; }
        F = f; S = 0; C = 0; st = bad ? S_NAN : S_OK; sel = -1; draws = 0; stats_ok = have_stats;
    }
    __syncthreads();
    if (st != S_OK) { goto done; }
    // id-ascending order (the order of the host candidate array); an extra token that is also listed keeps one entry
    for (int t = tid; t < ntot; t += blockDim.x) {
        const int id = sid[t];
        int r = 0;
        for (int u = 0; u < ntot; ++u) { r += (sid[u] < id || (sid[u] == id && u < t)) ? 1 : 0; }
        cid[r] = id; cv[r] = sv[t]; cr[r] = sv[t]; cp[r] = 0.0f;
    }
    __syncthreads();
    if (tid == 0) {
        int w = 0;
        for (int t = 0; t < ntot; ++t) {
            if (w > 0 && cid[w - 1] == cid[t]) { continue; }
            cid[w] = cid[t]; cv[w] = cv[t]; cr[w] = cr[t]; cp[w] = 0.0f; ++w;
        }
        n = w;
    }
    __syncthreads();
    // grammar / bans: rejected ids carry -inf (what the grammar sampler writes)
    if (dis_n > 0) {
        for (int t = tid; t < n; t += blockDim.x) {
            if (lp140_find_i(I + dis_off, dis_n, cid[t]) >= 0) { cv[t] = -INFINITY; }
        }
        __syncthreads();
    }

    // 2) the chain
    for (int o = 0; o < n_ops; ++o) {
        const int type = I[ops_off + 3*o], oi0 = I[ops_off + 3*o + 1];
        const float f0 = FB[3*o], f1 = FB[3*o + 1], f2 = FB[3*o + 2];
        switch (type) {
            case K_BIAS: {   // logit += bias (ids unique; a raised id is among the candidates, see the plan)
                for (int t = tid; t < n; t += blockDim.x) {
                    const int j = lp140_find_i(I + bias_off, n_bias, cid[t]);
                    if (j >= 0) { cv[t] = r_add(cv[t], FB[biasf_off + j]); }
                }
                __syncthreads();
            } break;
            case K_TOPK: {   // llama_sampler_top_k_impl
                const int k = oi0;
                if (k <= 0) { break; }
                if (!S) { lp140_sort_desc(n, cid, cv, cp, cr, sid, sv, sp, sr); }
                if (tid == 0) {
                    if (!C && !(n >= k && cv[k - 1] > F)) { st = S_TOPK_FRONTIER; }
                    n = min(k, n); S = 1; C = 1;
                }
                __syncthreads();
            } break;
            case K_PEN: {    // llama_sampler_penalties_apply: f0 repeat, f1 freq, f2 present; per row (id, count) pairs
                for (int t = tid; t < n; t += blockDim.x) {
                    const int j = lp140_find_i(I + pen_off, pen_n, cid[t]);
                    if (j < 0) { continue; }
                    const int c = I[pen_off + pen_n + j];
                    float v = cv[t];
                    v = v <= 0 ? r_mul(v, f0) : r_div(v, f0);
                    const float sub = r_add(r_mul((float) c, f1), r_mul((float) (c > 0), f2));
                    cv[t] = r_sub(v, sub);
                }
                __syncthreads();
                if (tid == 0) { S = 0; }
                __syncthreads();
            } break;
            case K_TOPP: {   // llama_sampler_top_p_apply: f0 p, oi0 min_keep
                if (tid == 0 && n > 0) {
                    float max_l = cv[0];
                    if (!S) { for (int i = 1; i < n; ++i) { max_l = fmaxf(max_l, cv[i]); } }
                    if (C) {
                        float cum = 0.0f;
                        for (int i = 0; i < n; ++i) { const float e = r_exp(r_sub(cv[i], max_l)); cp[i] = e; cum = r_add(cum, e); }
                        for (int i = 0; i < n; ++i) { cp[i] = r_div(cp[i], cum); }
                    } else if (!stats_ok || !(max_l > F)) {
                        st = S_OPEN_TOPP;
                    } else {
                        // whole-vocabulary normalization: the row statistics, corrected for the adjusted candidates (every
                        // adjusted token is a candidate when the chain is open, see the plan)
                        const float m0 = rs0[2*phys], s0 = rs0[2*phys + 1], m1 = rs1[2*phys], s1 = rs1[2*phys + 1];
                        double sum = (double) s0*exp((double) m0 - (double) max_l) + (double) s1*exp((double) m1 - (double) max_l);
                        for (int i = 0; i < n; ++i) {
                            if (cv[i] != cr[i]) { sum += exp((double) cv[i] - (double) max_l) - exp((double) cr[i] - (double) max_l); }
                        }
                        const float sumf = __double2float_rn(sum);
                        for (int i = 0; i < n; ++i) { cp[i] = r_div(r_exp(r_sub(cv[i], max_l)), sumf); }
                    }
                }
                __syncthreads();
                if (st != S_OK) { break; }
                if (n > 0 && !S) { lp140_sort_desc(n, cid, cv, cp, cr, sid, sv, sp, sr); }
                if (tid == 0) {
                    float cum = 0.0f; int last = n; bool found = false;
                    for (int i = 0; i < n; ++i) {
                        cum = r_add(cum, cp[i]);
                        if (cum >= f0 && i + 1 >= oi0) { last = i + 1; found = true; break; }
                    }
                    if (!C && !(found && cv[last - 1] > F)) { st = S_OPEN_TOPP; }
                    n = last; S = 1; C = 1;
                }
                __syncthreads();
            } break;
            case K_MINP: {   // llama_sampler_min_p_apply: f0 p, oi0 min_keep, f1 = logf(p) computed on the host
                if (tid == 0) {
                    float mx = -FLT_MAX;
                    for (int i = 0; i < n; ++i) { mx = fmaxf(mx, cv[i]); }
                    const float thr = r_add(mx, f1);
                    int cnt = 0;
                    for (int i = 0; i < n; ++i) { cnt += cv[i] >= thr ? 1 : 0; }
                    if (!C && !(mx > F && thr > F && cnt >= oi0 && cnt > 0)) { st = S_MINP_FRONTIER; }
                    bool applied = false;
                    if (!S) {
                        if (cnt > 0 && cnt >= oi0) {
                            int w = 0;
                            for (int i = 0; i < n; ++i) {
                                if (cv[i] >= thr) { cid[w] = cid[i]; cv[w] = cv[i]; cp[w] = cp[i]; cr[w] = cr[i]; ++w; }
                            }
                            n = w; applied = true;
                        }
                    }
                    sel = applied ? 1 : 0; // scratch flag
                }
                __syncthreads();
                if (sel == 0 && st == S_OK) {
                    if (!S) { lp140_sort_desc(n, cid, cv, cp, cr, sid, sv, sp, sr); }
                    if (tid == 0) {
                        const float thr = r_add(cv[0], f1);
                        int i = 1;
                        for (; i < n; ++i) { if (cv[i] < thr && i >= oi0) { break; } }
                        n = min(i, n); S = 1;
                    }
                }
                __syncthreads();
                if (tid == 0) { sel = -1; C = 1; }
                __syncthreads();
            } break;
            case K_TEMP: {   // llama_sampler_temp_impl: f0 temp
                if (f0 <= 0.0f) {
                    if (tid == 0 && n > 0) {
                        int mi = 0; float ml = cv[0];
                        for (int i = 1; i < n; ++i) {
                            if (cv[i] > ml) { cv[mi] = -INFINITY; mi = i; ml = cv[i]; } else { cv[i] = -INFINITY; }
                        }
                        if (!C) { if (ml > F) { C = 1; } else { st = S_TEMP0_FRONTIER; } }
                    }
                    __syncthreads();
                } else {
                    for (int t = tid; t < n; t += blockDim.x) { cv[t] = r_div(cv[t], f0); }
                    __syncthreads();
                    if (tid == 0 && !C) {
                        if (F != -INFINITY) { F = r_div(F, f0); }
                        stats_ok = 0;   // the row statistics are at temperature 1
                    }
                    __syncthreads();
                }
            } break;
            case K_DIST: {   // llama_sampler_dist_apply with the host draw D[row]
                if (!C) { if (tid == 0) { st = S_OPEN_DIST; } __syncthreads(); break; }
                if (tid == 0) {
                    if (n == 0) {
                        sel = -1;
                    } else if (n == 1) {
                        draws = 1; cp[0] = 1.0f; sel = 0;
                    } else {
                        draws = 1;
                        float max_l = cv[0];
                        if (!S) { for (int i = 1; i < n; ++i) { max_l = fmaxf(max_l, cv[i]); } }
                        double sum = 0.0;
                        for (int i = 0; i < n; ++i) { const float e = r_exp(r_sub(cv[i], max_l)); cp[i] = e; sum = __dadd_rn(sum, (double) e); }
                        const double tgt = __dmul_rn(sum, D[row]);
                        double run = 0.0; int found = 0; sel = n - 1;
                        for (int i = 0; i < n; ++i) {
                            if (!found) { run = __dadd_rn(run, (double) cp[i]); if (run >= tgt) { sel = i; found = 1; } }
                            cp[i] = __double2float_rn(__ddiv_rn((double) cp[i], sum));
                        }
                    }
                }
                __syncthreads();
            } break;
            case K_GREEDY: { // llama_sampler_greedy_apply
                if (tid == 0) {
                    sel = 0;
                    for (int i = 1; i < n; ++i) { if (cv[i] > cv[sel]) { sel = i; } }
                    if (!C) { if (n > 0 && cv[sel] > F) { C = 1; } else { st = S_GREEDY_FRONTIER; } }
                }
                __syncthreads();
            } break;
            default:
                if (tid == 0) { st = S_BAD_OP; }
                __syncthreads();
        }
        if (st != S_OK) { break; }
    }
    if (tid == 0 && st == S_OK) {
        if (!C) { st = S_OPEN_END; }
        else if (n > OUTC) { st = S_TOO_MANY; }
    }
    __syncthreads();

done:
    {
        int32_t * oi = OI + (size_t) row*(5 + OUTC);
        float   * of = OF + (size_t) row*(2*OUTC);
        if (tid == 0) { oi[0] = st; oi[1] = st == S_OK ? n : 0; oi[2] = sel; oi[3] = S; oi[4] = draws; }
        if (st == S_OK) {
            for (int t = tid; t < n; t += blockDim.x) { oi[5 + t] = cid[t]; of[t] = cv[t]; of[OUTC + t] = cp[t]; }
        }
    }
}

// launched on the backend's stream; big = the 512 + 512 lists (OUTC 1024); false = arguments out of range (the host samples)
bool ggml_backend_cuda_lp140_sample(ggml_backend_t backend, int n_rows, int big,
        const float * v0, const int32_t * i0, const float * v1, const int32_t * i1,
        const int32_t * map, const float * rs0, const float * rs1, const float * ev0, const float * ev1,
        const int32_t * I, int32_t * OUT) {
    if (n_rows < 1 || n_rows > 4096) {
        return false;
    }
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx->device);
    if (big) {
        lp140_kernel<LP140_BIG_C, LP140_BIG_O><<<n_rows, 256, 0, ctx->stream()>>>(v0, i0, v1, i1, map, rs0, rs1, ev0, ev1, I, OUT);
    } else {
        lp140_kernel<LP140_SMALL_C, LP140_SMALL_O><<<n_rows, 128, 0, ctx->stream()>>>(v0, i0, v1, i1, map, rs0, rs1, ev0, ev1, I, OUT);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// per row of x [n_rows][nv]: out[2r] = max, out[2r+1] = sum exp(x - max) (double accumulation)
static __global__ void lp140_rowstats_kernel(const float * __restrict__ x, int nv, float * __restrict__ out) {
    const float * r = x + (size_t) blockIdx.x*nv;
    __shared__ float smax[32];
    __shared__ double ssum[32];
    float m = -INFINITY;
    for (int i = threadIdx.x; i < nv; i += blockDim.x) { m = fmaxf(m, r[i]); }
    for (int o = 16; o > 0; o >>= 1) { m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o)); }
    if ((threadIdx.x & 31) == 0) { smax[threadIdx.x >> 5] = m; }
    __syncthreads();
    if (threadIdx.x < 32) {
        float x2 = threadIdx.x < (blockDim.x >> 5) ? smax[threadIdx.x] : -INFINITY;
        for (int o = 16; o > 0; o >>= 1) { x2 = fmaxf(x2, __shfl_xor_sync(0xffffffff, x2, o)); }
        if (threadIdx.x == 0) { smax[0] = x2; }
    }
    __syncthreads();
    const float mx = smax[0];
    double s = 0.0;
    if (mx != -INFINITY) {
        for (int i = threadIdx.x; i < nv; i += blockDim.x) { s += exp((double) r[i] - (double) mx); }
    }
    for (int o = 16; o > 0; o >>= 1) { s += __shfl_xor_sync(0xffffffff, s, o); }
    if ((threadIdx.x & 31) == 0) { ssum[threadIdx.x >> 5] = s; }
    __syncthreads();
    if (threadIdx.x == 0) {
        double t = 0.0;
        for (int w = 0; w < (int) (blockDim.x >> 5); ++w) { t += ssum[w]; }
        out[2*blockIdx.x] = mx; out[2*blockIdx.x + 1] = (float) t;
    }
}

bool ggml_backend_cuda_lp140_rowstats(ggml_backend_t backend, const float * x, int nv, int n_rows, float * out) {
    if (n_rows < 1 || nv < 1) {
        return false;
    }
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx->device);
    lp140_rowstats_kernel<<<n_rows, 256, 0, ctx->stream()>>>(x, nv, out);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// out[e] = x[rows[e]*nv + ids[e] - off] for the ids of this device's part [off, off + nv), NaN otherwise
static __global__ void lp140_gather_kernel(const float * __restrict__ x, int nv, int off, const int32_t * __restrict__ rows,
                                           const int32_t * __restrict__ ids, int n, float * __restrict__ out) {
    const int e = blockIdx.x*blockDim.x + threadIdx.x;
    if (e < n) {
        const int id = ids[e] - off;
        out[e] = id >= 0 && id < nv ? x[(size_t) rows[e]*nv + id] : NAN;
    }
}

bool ggml_backend_cuda_lp140_gather(ggml_backend_t backend, const float * x, int nv, int off, const int32_t * rows,
                                    const int32_t * ids, int n, float * out) {
    if (n < 1) {
        return false;
    }
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx->device);
    lp140_gather_kernel<<<(n + 127)/128, 128, 0, ctx->stream()>>>(x, nv, off, rows, ids, n, out);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// local patch 0143: the rejection sampler of a speculative verify (vLLM's placement), after lp140_kernel in the same stream.
// For draft row i (assuming rows 0..i-1 accepted): p_x = target probability of draft[i] in the row's kept list, q_x = its
// draft probability; accept if q_x > 0 and (p_x >= q_x or u < p_x/q_x), the draw consumed only when it is compared (exactly
// common_sampler_sample_and_accept_n_rejection); on reject the token comes from norm(max(0, p - q)) walked in the host's
// order (candidates sorted by p, descending: common_sampler_get_candidates(do_sort)) with the next draw, or the row's sampled
// token if nothing is left. Per row out: decision, draws before, draws after, residual token. V = I + I[17]: n_draft, qk,
// draft ids [n_draft], q ids [n_draft*qk]; floats (F section): q probs at I[18], uniforms [n_draft + 1] at I[19].
#define LP143_MAXC 1024
static __global__ void lp143_verify_kernel(const int32_t * __restrict__ I, const int32_t * __restrict__ OUT, int outc, int n_rows,
                                           int32_t * __restrict__ res) {
    __shared__ int   sid[LP143_MAXC];
    __shared__ float sp[LP143_MAXC];
    __shared__ int   stop, d;
    const int32_t * V = I + I[17];
    const float * FB = (const float *) (I + I[13]);
    const int n_draft = V[0], qk = V[1];
    const int32_t * draft = V + 2;
    const int32_t * qid = V + 2 + n_draft;
    const float * qp = FB + I[18];
    const float * u = FB + I[19];
    const float * OF = (const float *) (OUT + (size_t) n_rows*(5 + outc));
    if (threadIdx.x == 0) { stop = 0; d = 0; }
    __syncthreads();
    for (int i = 0; i < n_draft && i < n_rows; ++i) {
        const int32_t * oi = OUT + (size_t) i*(5 + outc);
        const float * of = OF + (size_t) i*2*outc;
        int32_t * ro = res + 4*i;
        const int n = oi[0] == 0 ? min(oi[1], LP143_MAXC) : 0;
        // the kept list in the host's order: p descending (equal p: list order)
        for (int t = threadIdx.x; t < n; t += blockDim.x) {
            const float p = of[outc + t];
            int r = 0;
            for (int s = 0; s < n; ++s) {
                const float ps = of[outc + s];
                r += (ps > p || (ps == p && s < t)) ? 1 : 0;
            }
            sid[r] = oi[5 + t]; sp[r] = p;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            ro[1] = d;
            if (oi[0] != 0) {   // the row was not sampled on the devices: the host decides from here on
                ro[0] = -1; ro[2] = d; ro[3] = -1;
                for (int j = i + 1; j < n_rows; ++j) { res[4*j] = -1; res[4*j + 1] = -1; }
                stop = 1;
            } else {
                auto q_of = [&](int id) { for (int k = 0; k < qk; ++k) { if (qid[i*qk + k] == id) { return qp[i*qk + k]; } } return 0.0f; };
                const float q_x = q_of(draft[i]);
                float p_x = 0.0f;
                for (int k = 0; k < n; ++k) { if (sid[k] == draft[i]) { p_x = sp[k]; break; } }
                bool acc = false;
                if (q_x > 0.0f) {
                    if (p_x >= q_x) { acc = true; }
                    else { acc = u[d] < r_div(p_x, q_x); ++d; }
                }
                if (acc) {
                    ro[0] = 1; ro[2] = d; ro[3] = -1;
                } else {
                    // rejected: tokens outside q's support keep all of p
                    float sum = 0.0f; int last = -1;
                    for (int k = 0; k < n; ++k) {
                        const float r = r_sub(sp[k], q_of(sid[k]));
                        if (r > 0.0f) { sum = r_add(sum, r); last = k; }
                    }
                    int id = oi[5 + oi[2]];   // the row's sampled token
                    if (sum > 0.0f) {
                        float uu = r_mul(u[d], sum); ++d;
                        id = sid[last];
                        for (int k = 0; k < n; ++k) {
                            const float r = r_sub(sp[k], q_of(sid[k]));
                            if (r > 0.0f) { uu = r_sub(uu, r); if (uu <= 0.0f) { id = sid[k]; break; } }
                        }
                    }
                    ro[0] = 0; ro[2] = d; ro[3] = id;
                    for (int j = i + 1; j < n_rows; ++j) { res[4*j] = -1; res[4*j + 1] = -1; }
                    stop = 1;
                }
            }
        }
        __syncthreads();
        if (stop) {
            return;
        }
    }
    if (threadIdx.x == 0) {
        for (int j = n_draft; j < n_rows; ++j) { res[4*j] = 2; res[4*j + 1] = d; res[4*j + 2] = d; res[4*j + 3] = -1; }  // bonus row
    }
}

bool ggml_backend_cuda_lp143_verify(ggml_backend_t backend, const int32_t * I, const int32_t * OUT, int outc, int n_rows, int32_t * res) {
    if (n_rows < 1) {
        return false;
    }
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx->device);
    lp143_verify_kernel<<<1, 256, 0, ctx->stream()>>>(I, OUT, outc, n_rows, res);
    CUDA_CHECK(cudaGetLastError());
    return true;
}
