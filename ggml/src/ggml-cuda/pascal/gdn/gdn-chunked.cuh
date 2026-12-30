// 0049 v2: chunked GDN prefill for Pascal.
// Alex_C.T Pascal fork, D5 category "gdn". Fragment of ggml-cuda/gated_delta_net.cu: included there at its old position (it
// uses the definitions above that point), not a standalone header. Moved verbatim; docs/backend/pascal/gdn.md.
// local patch 0049 v2: chunked GDN prefill for Pascal.
#include "gdn-gate.h"   // Alex_C.T: SM-relative floor of the chunked scan
#define LP49_C  16   // chunk length
#define LP49_D  128  // S_k == S_v
#define LP49_NC 64   // state columns per scan block (v6: 512 threads, W/K/Q chunk read by 2 blocks per head)

static __global__ void __launch_bounds__(256)
gdn49_prep(const float * q, const float * k, const float * v, const float * g, const float * beta,
           float * W, float * U, float * QMg, float * cumg, float * suffixg, int64_t H, int64_t n_main, int64_t nch,
           int64_t sq1, int64_t sq2, int64_t sq3, int64_t sv1, int64_t sv2, int64_t sv3,
           int64_t sb1, int64_t sb2, int64_t sb3, const uint3 neqk1_magic, const uint3 rq3_magic) {
    constexpr int C = LP49_C, D = LP49_D, D4 = D/4 + 1;
    __shared__ float4 Ks4[C][D4];
    __shared__ float4 Qs4[C][D4];
    __shared__ float  Vs[C][D + 1];
    __shared__ float  cum[C];
#if defined(GGML_CUDA_SM61)
    __shared__ float  decay[C];
#endif
    __shared__ float  bet[C];
    __shared__ float  A[C][C + 1];
    __shared__ float  T[C][C + 1];
    __shared__ float  bg[C];   // beta_j * gamma_j

    const int tid = threadIdx.x;
    const int64_t ch = blockIdx.x;
    const uint32_t h = blockIdx.y, sequence = blockIdx.z;
    const int64_t t0 = ch*C;
    const int Cn = (int) (n_main - t0 < C ? n_main - t0 : C);
    const uint32_t iq1 = fastmodulo(h, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);
    const float * qb = q + iq3*sq3 + iq1*sq1;
    const float * kb = k + iq3*sq3 + iq1*sq1;
    const float * vb = v + sequence*sv3 + h*sv1;
    const int64_t gbb = sequence*sb3 + h*sb1;
    const int64_t base = ((int64_t) sequence*H + h)*nch + ch;

    for (int e = tid; e < C*(D/4); e += 256) {
        const int t = e / (D/4), w = e % (D/4);
        float4 kz = make_float4(0.0f, 0.0f, 0.0f, 0.0f), qz = kz;
        if (t < Cn) {
            kz = ((const float4 *) (kb + (t0 + t)*sq2))[w];
            qz = ((const float4 *) (qb + (t0 + t)*sq2))[w];
        }
        Ks4[t][w] = kz;
        Qs4[t][w] = qz;
    }
    for (int e = tid; e < C*D; e += 256) {
        const int t = e / D, i = e % D;
        Vs[t][i] = t < Cn ? vb[(t0 + t)*sv2 + i] : 0.0f;
    }
#if defined(GGML_CUDA_SM61)
    if (tid < C) {
        decay[tid] = tid < Cn ? expf(g[gbb + (t0 + tid)*sb2]) : 1.0f;
        bet[tid] = tid < Cn ? beta[gbb + (t0 + tid)*sb2] : 0.0f;
    }
    __syncthreads();
    if (tid < C) {
        float before = 1.0f;
        float after = 1.0f;
        for (int i = 0; i <= tid; ++i) {
            before = __fmul_rn(before, decay[i]);
        }
        for (int i = tid + 1; i < Cn; ++i) {
            after = __fmul_rn(after, decay[i]);
        }
        cum[tid] = before;
        cumg[base*C + tid] = before;
        suffixg[base*C + tid] = after;
    }
    __syncthreads();
#else
    if (tid < 32) {
        float lg = 0.0f, b = 0.0f;
        if (tid < Cn) {
            lg = g[gbb + (t0 + tid)*sb2];
            b  = beta[gbb + (t0 + tid)*sb2];
        }
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const float y = __shfl_up_sync(0xffffffffULL, lg, o);
            if (tid >= o) {
                lg += y;
            }
        }
        if (tid < C) {
            cum[tid] = lg;
            bet[tid] = b;
            cumg[base*C + tid] = lg;
        }
    }
    __syncthreads();
#endif

    // v6: one thread per (t, j): A[t][j] (j < t) and QM[t][j] (j <= t) from one pass over k_j
    {
        const int t = tid / C, j = tid % C;   // 256 == C*C
        float ak = 0.0f, aq = 0.0f;
        if (t < Cn && j <= t) {
#pragma unroll 8
            for (int w = 0; w < D/4; ++w) {
                const float4 y = Ks4[j][w], x = Ks4[t][w], z = Qs4[t][w];
#if defined(GGML_CUDA_SM61)
                ak = __fmaf_rn(x.x, y.x, ak);
                ak = __fmaf_rn(x.y, y.y, ak);
                ak = __fmaf_rn(x.z, y.z, ak);
                ak = __fmaf_rn(x.w, y.w, ak);
                aq = __fmaf_rn(z.x, y.x, aq);
                aq = __fmaf_rn(z.y, y.y, aq);
                aq = __fmaf_rn(z.z, y.z, aq);
                aq = __fmaf_rn(z.w, y.w, aq);
#else
                ak += x.x*y.x + x.y*y.y + x.z*y.z + x.w*y.w;
                aq += z.x*y.x + z.y*y.y + z.z*y.z + z.w*y.w;
#endif
            }
        }
#if defined(GGML_CUDA_SM61)
        // Form the interval directly. Subtracting log prefixes cancels nearby
        // values and loses the interval entirely after an infinite log decay.
        float dec = (t < Cn && j <= t) ? 1.0f : 0.0f;
        for (int i = j + 1; i <= t && t < Cn; ++i) {
            dec = __fmul_rn(dec, decay[i]);
        }
#else
        const float dec = (t < Cn && j <= t) ? expf(cum[t] - cum[j]) : 0.0f;
#endif
        A[t][j] = j < t ? bet[t]*dec*ak : 0.0f;
        QMg[base*C*C + t*C + j] = dec*aq;
        if (tid < C) {
#if defined(GGML_CUDA_SM61)
            bg[tid] = __fmul_rn(bet[tid], cum[tid]);
#else
            bg[tid] = bet[tid]*expf(cum[tid]);
#endif
        }
    }
    __syncthreads();

    // v8: lane l solves column l of T = (I + A)^-1 with the column held in registers
    if (tid < C) {
        const int l = tid;
        float Tc[C];
#pragma unroll
        for (int t = 0; t < C; ++t) {
            float x = t == l ? 1.0f : 0.0f;
#pragma unroll
            for (int j = 0; j < t; ++j) {
                if (j >= l) {
                    x -= A[t][j]*Tc[j];
                }
            }
            Tc[t] = t < l ? 0.0f : x;
        }
#pragma unroll
        for (int t = 0; t < C; ++t) {
            T[t][l] = Tc[t];
        }
    }
    __syncthreads();

    // v8: thread = one column i of W (threads 0..127) or U (128..255), all 16 rows accumulated in registers
    {
        const bool isU = tid >= D;
        const int i = tid % D;
        float acc[C];
#pragma unroll
        for (int t = 0; t < C; ++t) {
            acc[t] = 0.0f;
        }
#pragma unroll
        for (int j = 0; j < C; ++j) {
            const float x = isU ? bet[j]*Vs[j][i] : bg[j]*((const float *) Ks4[j])[i];
#pragma unroll
            for (int t = j; t < C; ++t) {
                acc[t] += T[t][j]*x;
            }
        }
        float * dstm = isU ? U : W;
#pragma unroll
        for (int t = 0; t < C; ++t) {
            dstm[(base*C + t)*D + i] = t < Cn ? acc[t] : 0.0f;
        }
    }
}

template <bool keep_rs_t, int NC_T = LP49_NC>
static __global__ void __launch_bounds__(NC_T*8, NC_T == LP49_NC ? 1 : 2)
gdn49_scan(const float * q, const float * k, const float * v, const float * g, const float * beta,
           const float * W, const float * U, const float * QMg, const float * cumg, const float * suffixg,
           const float * curr_state, float * dst, float * state, int64_t H, int64_t n_tokens, int64_t n_main, int64_t nch,
           int64_t sq1, int64_t sq2, int64_t sq3, int64_t sv1, int64_t sv2, int64_t sv3,
           int64_t sb1, int64_t sb2, int64_t sb3, const uint3 neqk1_magic, const uint3 rq3_magic, float scale,
           int64_t state_slot_stride, int K) {
    constexpr int C = LP49_C, D = LP49_D, NC = NC_T, D4 = D/4 + 1, NT = NC*8;
    static_assert(C*(D/4) % NT == 0 && (C*NC) % NT == 0 && C*C <= NT, "v6 fetch layout");
    __shared__ float4 Ws4[C][D4];
    __shared__ float4 Ks4[C][D4];
    __shared__ float4 Qs4[C][D4];
    __shared__ float  Us[C][NC];
    __shared__ float  QMs[C][C + 1];
    __shared__ float  cum[C];
#if defined(GGML_CUDA_SM61)
    __shared__ float  suffix[C];
#endif
    __shared__ float  Dl[C][NC + 1];
    __shared__ float  Os[C][NC + 1];

    const int tid = threadIdx.x;
    const int cl  = tid >> 3;              // local column (8 consecutive lanes per column)
    const int rg  = tid & 7;               // key rows: float4 blocks rg, rg+8, rg+16, rg+24 (v4)
    const int c   = blockIdx.z*NC + cl;
    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;
    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);
    const float * qb = q + iq3*sq3 + iq1*sq1;
    const float * kb = k + iq3*sq3 + iq1*sq1;
    const int64_t gbb = sequence*sb3 + h_idx*sb1;
    const int64_t hb  = ((int64_t) sequence*H + h_idx)*nch;
    state += (sequence*H + h_idx)*D*D;
    // v4: lane rg owns the float4 row blocks rg, rg+8, rg+16, rg+24 (8 lanes of a column read 128 contiguous bytes)
    const float * cs_in = curr_state + sequence*H*D*D + h_idx*D*D + (int64_t) c*D;
    float * attn = dst + (sequence*n_tokens*H + h_idx)*D;

    float s[16];
    ggml_cuda_pdl_sync();
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float4 x = ((const float4 *) cs_in)[rg + 8*r];
        s[4*r + 0] = x.x; s[4*r + 1] = x.y; s[4*r + 2] = x.z; s[4*r + 3] = x.w;
    }

    // v5: chunk ch+1's global inputs are fetched into registers while chunk ch computes
    constexpr int NKQ = C*(D/4)/NT, NU = C*NC/NT;
    float4 pk[NKQ], pq[NKQ], pw[NKQ];
    float  pu[NU], pqm = 0.0f, pcum = 0.0f;
#if defined(GGML_CUDA_SM61)
    float psuffix = 0.0f;
#endif
    auto fetch = [&](const int64_t ch) {
        const int64_t t0 = ch*C;
        const int Cn = (int) (n_main - t0 < C ? n_main - t0 : C);
        const int64_t base = hb + ch;
#pragma unroll
        for (int x = 0; x < NKQ; ++x) {
            const int e = tid + NT*x;
            const int t = e / (D/4), w = e % (D/4);
            pk[x] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            pq[x] = pk[x];
            if (t < Cn) {
                pk[x] = ((const float4 *) (kb + (t0 + t)*sq2))[w];
                pq[x] = ((const float4 *) (qb + (t0 + t)*sq2))[w];
            }
            pw[x] = ((const float4 *) (W + (base*C + t)*D))[w];
        }
#pragma unroll
        for (int x = 0; x < NU; ++x) {
            const int e = tid + NT*x;
            pu[x] = U[(base*C + e / NC)*D + blockIdx.z*NC + e % NC];
        }
        if (tid < C*C) {
            pqm = QMg[base*C*C + tid];
        }
        if (tid < C) {
            pcum = cumg[base*C + tid];
#if defined(GGML_CUDA_SM61)
            psuffix = suffixg[base*C + tid];
#endif
        }
    };
    if (nch > 0) {
        fetch(0);
    }
    for (int64_t ch = 0; ch < nch; ++ch) {
        const int64_t t0 = ch*C;
        const int Cn = (int) (n_main - t0 < C ? n_main - t0 : C);
        __syncthreads();
#pragma unroll
        for (int x = 0; x < NKQ; ++x) {
            const int e = tid + NT*x;
            const int t = e / (D/4), w = e % (D/4);
            Ks4[t][w] = pk[x];
            Qs4[t][w] = pq[x];
            Ws4[t][w] = pw[x];
        }
#pragma unroll
        for (int x = 0; x < NU; ++x) {
            const int e = tid + NT*x;
            Us[e / NC][e % NC] = pu[x];
        }
        if (tid < C*C) {
            QMs[tid / C][tid % C] = pqm;
        }
        if (tid < C) {
            cum[tid] = pcum;
#if defined(GGML_CUDA_SM61)
            suffix[tid] = psuffix;
#endif
        }
        __syncthreads();
        if (ch + 1 < nch) {
            fetch(ch + 1);
        }

        // v3: all 16 rows' partial dots first (split accumulators), then the 32 reductions, then the stores
        float pw[C], pq[C];
#pragma unroll
        for (int t = 0; t < C; ++t) {
            float aw0 = 0.0f, aw1 = 0.0f, aq0 = 0.0f, aq1 = 0.0f;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float4 a = Ws4[t][rg + 8*r], b = Qs4[t][rg + 8*r];
                aw0 += a.x*s[4*r + 0] + a.y*s[4*r + 1];
                aw1 += a.z*s[4*r + 2] + a.w*s[4*r + 3];
                aq0 += b.x*s[4*r + 0] + b.y*s[4*r + 1];
                aq1 += b.z*s[4*r + 2] + b.w*s[4*r + 3];
            }
            pw[t] = aw0 + aw1;
            pq[t] = aq0 + aq1;
        }
        // v7: reduce-scatter over the 8 lanes of a column (28 shuffles instead of 32 x 3): lane rg ends with the 4 sums
        // of value block 4*rg .. 4*rg+3 of [pw[0..15], pq[0..15]] (bit 2 of rg picks pw/pq, bits 1..0 the t quarter)
        const bool b2 = rg & 4, b1 = rg & 2, b0 = rg & 1;
        float r1[16], r2[8], r3[4];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float keep = b2 ? pq[i] : pw[i];
            const float send = b2 ? pw[i] : pq[i];
            r1[i] = keep + __shfl_xor_sync(0xffffffffULL, send, 4, 8);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float keep = b1 ? r1[8 + i] : r1[i];
            const float send = b1 ? r1[i] : r1[8 + i];
            r2[i] = keep + __shfl_xor_sync(0xffffffffULL, send, 2, 8);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float keep = b0 ? r2[4 + i] : r2[i];
            const float send = b0 ? r2[i] : r2[4 + i];
            r3[i] = keep + __shfl_xor_sync(0xffffffffULL, send, 1, 8);
        }
        {
            const int tq = (b1 ? 8 : 0) + (b0 ? 4 : 0);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int t = tq + i;
                if (!b2) {
                    Dl[t][cl] = t < Cn ? Us[t][cl] - r3[i] : 0.0f;
                } else {
#if defined(GGML_CUDA_SM61)
                    Os[t][cl] = __fmul_rn(cum[t], r3[i]);
#else
                    Os[t][cl] = expf(cum[t])*r3[i];
#endif
                }
            }
        }
        __syncthreads();

        for (int e = tid; e < C*NC; e += NT) {
            const int t = e / NC, cc = e % NC;
            if (t < Cn) {
                float x = Os[t][cc];
                for (int j = 0; j <= t; ++j) {
                    x += QMs[t][j]*Dl[j][cc];
                }
                attn[(t0 + t)*D*H + blockIdx.z*NC + cc] = x*scale;
            }
        }
        {
            const float cend = cum[Cn - 1];
#if defined(GGML_CUDA_SM61)
            const float gl = cend;
#else
            const float gl = expf(cend);
#endif
#pragma unroll
            for (int r = 0; r < 16; ++r) {
                s[r] *= gl;
            }
            float dj[C];
#pragma unroll
            for (int j = 0; j < C; ++j) {
#if defined(GGML_CUDA_SM61)
                dj[j] = j < Cn ? __fmul_rn(suffix[j], Dl[j][cl]) : 0.0f;
#else
                dj[j] = j < Cn ? expf(cend - cum[j])*Dl[j][cl] : 0.0f;
#endif
            }
#pragma unroll
            for (int j = 0; j < C; ++j) {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const float4 a = Ks4[j][rg + 8*r];
                    s[4*r + 0] += a.x*dj[j]; s[4*r + 1] += a.y*dj[j]; s[4*r + 2] += a.z*dj[j]; s[4*r + 3] += a.w*dj[j];
                }
            }
        }
    }

#if defined(GGML_CUDA_SM61)
    if constexpr (keep_rs_t) {
        if (n_main < n_tokens) {
            // The chunk scan loads groups of four contiguous state rows per lane.
            // The unchunked kernel assigns row r*8 + lane instead. Reuse the W
            // scratch to transpose each warp segment before the sequential tail.
            __syncthreads();
            static_assert(NC*33 <= C*D4*4);
            float * slice = reinterpret_cast<float *>(Ws4) + cl*33;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    slice[4*rg + j] = s[4*r + j];
                }
                __syncwarp();
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    s[4*r + j] = slice[8*j + rg];
                }
                __syncwarp();
            }
        }

        for (int64_t tt = n_main; tt < n_tokens; ++tt) {
            const float * kt = kb + tt*sq2;
            const float * qt = qb + tt*sq2;
            const float gv = expf(g[gbb + tt*sb2]);
            const float bv = beta[gbb + tt*sb2];
            const float vv = v[sequence*sv3 + tt*sv2 + h_idx*sv1 + c];
            float kv = 0.0f;
#pragma unroll
            for (int r = 0; r < 16; ++r) {
                kv += s[r] * kt[8*r + rg];
            }
            const float delta = gdn_scalar_delta(vv, gv, warp_reduce_sum<8>(kv), bv);
            float at = 0.0f;
#pragma unroll
            for (int r = 0; r < 16; ++r) {
                s[r] = gdn_scalar_update(s[r], gv, kt[8*r + rg], delta);
                at += s[r] * qt[8*r + rg];
            }
            at = warp_reduce_sum<8, true>(at);
            if (rg == 0) {
                attn[tt*D*H + c] = at*scale;
            }
            const int64_t slot = n_tokens - 1 - tt;
            if (slot >= 0 && slot < K) {
                float * cs = state + slot*state_slot_stride + int64_t(c)*D;
#pragma unroll
                for (int r = 0; r < 16; ++r) {
                    cs[8*r + rg] = s[r];
                }
            }
        }
    }
#else
    // sequential tail (rollback snapshots of the last K tokens)
    for (int64_t tt = n_main; tt < n_tokens; ++tt) {
        const float4 * k4 = (const float4 *) (kb + tt*sq2);
        const float4 * q4 = (const float4 *) (qb + tt*sq2);
        float kr[16], qr[16];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float4 a = k4[rg + 8*r], b = q4[rg + 8*r];
            kr[4*r + 0] = a.x; kr[4*r + 1] = a.y; kr[4*r + 2] = a.z; kr[4*r + 3] = a.w;
            qr[4*r + 0] = b.x; qr[4*r + 1] = b.y; qr[4*r + 2] = b.z; qr[4*r + 3] = b.w;
        }
        const float bv = beta[gbb + tt*sb2];
        const float gv = expf(g[gbb + tt*sb2]);
        const float vv = v[sequence*sv3 + tt*sv2 + h_idx*sv1 + c];
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            kv += s[r]*kr[r];
        }
        kv = warp_reduce_sum<8>(kv);
        const float delta = (vv - gv*kv)*bv;
        float at = 0.0f;
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            s[r] = gv*s[r] + kr[r]*delta;
            at  += s[r]*qr[r];
        }
        at = warp_reduce_sum<8>(at);
        if (rg == 0) {
            attn[tt*D*H + c] = at*scale;
        }
        if constexpr (keep_rs_t) {
            const int64_t slot = n_tokens - 1 - tt;
            if (slot >= 0 && slot < K) {
                float4 * cs = (float4 *) (state + slot*state_slot_stride + (int64_t) c*D);
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    cs[rg + 8*r] = make_float4(s[4*r + 0], s[4*r + 1], s[4*r + 2], s[4*r + 3]);
                }
            }
        }
    }
#endif

    if constexpr (!keep_rs_t) {
        float4 * cs = (float4 *) (state + (int64_t) c*D);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            cs[rg + 8*r] = make_float4(s[4*r + 0], s[4*r + 1], s[4*r + 2], s[4*r + 3]);
        }
    }
}

// returns true when the chunked path handled the op
template <typename lp49_pre_t>
static bool lp49_chunked(ggml_backend_cuda_context & ctx, const float * q_d, const float * k_d, const float * v_d,
        const float * g_d, const float * b_d, const float * s_d, float * dst_d, float * state_d,
        int64_t S_k, int64_t S_v, int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t sq1, int64_t sq2, int64_t sq3, int64_t sv1, int64_t sv2, int64_t sv3,
        int64_t sb1, int64_t sb2, int64_t sb3, int64_t neqk1, int64_t rq3,
        float scale, int64_t state_slot_stride, int K, bool keep_rs, cudaStream_t stream, const lp49_pre_t & pre) {
    static const bool on49 = PASCAL_ON("0049", kd_env_on("GGML_CUDA_LP0049"));
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const bool aligned = ((uintptr_t) q_d % 16 == 0) && ((uintptr_t) k_d % 16 == 0) && ((uintptr_t) s_d % 16 == 0) &&
        ((uintptr_t) state_d % 16 == 0) && sq1 % 4 == 0 && sq2 % 4 == 0 && sq3 % 4 == 0 && state_slot_stride % 4 == 0;
    // v8 gate (gdnbench, P5000): the scan is throughput-bound with one 512-thread block per SM, so it wins only while
    // its grid (2 blocks per head and sequence) fits one resident wave: 16 value heads -10..-18% (256..4096 tokens),
    // 24 heads +19..26% (3 waves), 4 heads under-fills the GPU. Short batches stay sequential too.
    const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    const int64_t nblk = H*n_seqs*(LP49_D/LP49_NC);
    const bool sm61 = ggml_cuda_info().devices[ctx.device].cc == GGML_CUDA_CC_DP4A;
    const char * mode = sm61 ? ggml_pascal_gdn_mode() : "auto";
    if (!ggml_pascal_mode_on(mode) || !on49 || S_v != LP49_D || S_k != LP49_D || n_tokens < 256 || !aligned || warp_size != 32 ||
            !alex_c_t_gdn_scan_grid_ok(nblk, nsm)) {   // floor 16 blocks at 20 SMs, 4/5 of the SMs elsewhere (gdn-gate.h)
        return false;
    }
    PASCAL_FIRED("0049");
    static const bool legacy_nc32 = [] { const char * e = getenv("GGML_CUDA_KTP_GDN_NC"); return e && atoi(e) == 32; }();
    const bool use_nc32 = sm61 && (std::strcmp(mode, "nc32") == 0 || legacy_nc32);
    if (sm61) {
        PASCAL_FIRED_MODE("gdn-kernels", use_nc32 ? "nc32" : "auto");
    }
#ifndef PASCAL_BUILD_OFF_0222
    if (alex_c_t_gdn_scan_min_blocks(nsm) != 16) {
        PASCAL_FIRED("0222");   // the SM-relative floor differs from the fixed 16 of the P5000 here
    }
#endif
    pre(); // e.g. replay the pending rs tokens into state_d first (in-place scan below)
    const int64_t n_tail = keep_rs ? (K < n_tokens ? (int64_t) K : n_tokens) : 0;
    const int64_t n_main = n_tokens - n_tail;
    const int64_t nch    = (n_main + LP49_C - 1) / LP49_C;
    const uint3 neqk1_magic = init_fastdiv_values(neqk1);
    const uint3 rq3_magic   = init_fastdiv_values(rq3);
    const int64_t nbase = n_seqs*H*(nch > 0 ? nch : 1);
    ggml_cuda_pool_alloc<float> W(ctx.pool(), nbase*LP49_C*LP49_D);
    ggml_cuda_pool_alloc<float> U(ctx.pool(), nbase*LP49_C*LP49_D);
    ggml_cuda_pool_alloc<float> QM(ctx.pool(), nbase*LP49_C*LP49_C);
    ggml_cuda_pool_alloc<float> cum(ctx.pool(), nbase*LP49_C);
    ggml_cuda_pool_alloc<float> suffix(ctx.pool());
    if (ggml_cuda_info().devices[ctx.device].cc == GGML_CUDA_CC_DP4A) {
        suffix.alloc(nbase*LP49_C);
    }
    if (nch > 0) {
        gdn49_prep<<<dim3(nch, H, n_seqs), 256, 0, stream>>>(q_d, k_d, v_d, g_d, b_d, W.get(), U.get(), QM.get(), cum.get(), suffix.get(),
            H, n_main, nch, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3, neqk1_magic, rq3_magic);
        CUDA_CHECK(cudaGetLastError());
    }
    // local patch kt-prefill r3 (sm_61, OPT-IN, GGML_CUDA_KTP_GDN_NC=32; measured within 0.5 %): 32 state columns per block (4 blocks
    // per head). Every column's arithmetic is the same (columns are independent), only the block split changes.
    if (use_nc32) {
        const dim3 grid32(H, n_seqs, LP49_D / 32);
        if (keep_rs) {
            gdn49_scan<true, 32><<<grid32, 32*8, 0, stream>>>(q_d, k_d, v_d, g_d, b_d, W.get(), U.get(), QM.get(), cum.get(), suffix.get(), s_d, dst_d,
                state_d, H, n_tokens, n_main, nch, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3, neqk1_magic, rq3_magic, scale,
                state_slot_stride, K);
        } else {
            gdn49_scan<false, 32><<<grid32, 32*8, 0, stream>>>(q_d, k_d, v_d, g_d, b_d, W.get(), U.get(), QM.get(), cum.get(), suffix.get(), s_d, dst_d,
                state_d, H, n_tokens, n_main, nch, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3, neqk1_magic, rq3_magic, scale,
                state_slot_stride, K);
        }
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    const dim3 grid(H, n_seqs, LP49_D / LP49_NC);
    if (keep_rs) {
        gdn49_scan<true><<<grid, LP49_NC*8, 0, stream>>>(q_d, k_d, v_d, g_d, b_d, W.get(), U.get(), QM.get(), cum.get(), suffix.get(), s_d, dst_d,
            state_d, H, n_tokens, n_main, nch, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3, neqk1_magic, rq3_magic, scale,
            state_slot_stride, K);
    } else {
        gdn49_scan<false><<<grid, LP49_NC*8, 0, stream>>>(q_d, k_d, v_d, g_d, b_d, W.get(), U.get(), QM.get(), cum.get(), suffix.get(), s_d, dst_d,
            state_d, H, n_tokens, n_main, nch, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3, neqk1_magic, rq3_magic, scale,
            state_slot_stride, K);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}
