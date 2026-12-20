// Alex_C.T (Pascal fork, 2026-12-20): DP4A flash attention for vision-transformer heads (D = 64, 72, 80).
//
// The ViT encoder of a projector attends thousands of patches to thousands of patches with no KV cache and no softcap.
// Its Q/K/V come out of a Q8_0 matmul as F32; upstream casts K/V to F16 and runs the FP32 tile kernel, which on Pascal
// is ~80 % of an image encode. This route keeps F32 in, nothing in F16:
//   1. alexct_vit_quant_rows: every Q and K row (one head, D values) -> int8 + one scale per row (softmax scale and
//      log2(e) folded into Q's); V the same per key row, stored transposed per 64-key tile [D][64] for DP4A over keys.
//   2. alexct_vit_fattn_dp4a, register-tiled: a block takes 128 queries, a warp 16, a lane 4 queries x 8 keys of each
//      64-key tile (its 4 int8 Q rows stay in registers, every K word feeds 4 DP4A). Online softmax in FP32 (exp2),
//      P folded with the per-key V scale and re-quantized to int8 per query and tile, then P.V with DP4A over 4 keys,
//      a lane holding 4 queries x D/8 dims.
// Fragment included by fattn.cu.
#pragma once

#define ALEXCT_VIT_BQ 128  // queries per block (8 warps x 16)
#define ALEXCT_VIT_BK 64   // keys per tile
#define ALEXCT_VIT_NW 8

static bool alexct_vit_fattn_head_ok(const int64_t D) {
    return D == 64 || D == 72 || D == 80;
}

// Head-dim rotation R = H8 (x) C (orthonormal; H8 Sylvester Hadamard / sqrt(8), C the orthonormal DCT-II of size D/8).
// Q and K both rotated keep Q.K exact while outlier channels spread over the row (int8 per-row scales fit better);
// V rotated gives R.out, undone by alexct_vit_unrot. C is built per block in shared memory (n x n cosines).
template <int D>
static __device__ __forceinline__ void alexct_vit_dct_init(float * C) {
    constexpr int n = D / 8;
    for (int i = threadIdx.x; i < n*n; i += blockDim.x) {
        const int k = i / n, j = i % n;
        C[i] = (k == 0 ? sqrtf(1.0f / n) : sqrtf(2.0f / n)) * cospif((2*j + 1)*k / (2.0f*n));
    }
}
// y = R x (transpose = false) or R^T x, x held as lane + 32*i; every lane gets its own outputs
template <int D, bool transpose>
static __device__ __forceinline__ void alexct_vit_rotate(float * x, const float * C) {
    constexpr int n   = D / 8;
    constexpr int PER = (D + WARP_SIZE - 1) / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    float y[PER] = {0.0f};
#pragma unroll 4
    for (int j = 0; j < D; ++j) {
        const float xj = __shfl_sync(0xffffffff, x[j / WARP_SIZE], j % WARP_SIZE, WARP_SIZE);
#pragma unroll
        for (int i = 0; i < PER; ++i) {
            const int d = lane + i*WARP_SIZE;
            if (d < D) {
                const int r = transpose ? j : d, c = transpose ? d : j;   // R[r][c]
                const float h = (__popc((r / n) & (c / n)) & 1) ? -0.35355339059327373f : 0.35355339059327373f;
                y[i] += h * C[(r % n)*n + c % n] * xj;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < PER; ++i) {
        x[i] = y[i];
    }
}

// one warp per row; rows i1 >= n1 (padding up to n1p) are written as zeros with scale 0
template <int D, bool trans, bool rot>
static __global__ void alexct_vit_quant_rows(const char * __restrict__ src, const int64_t nb1, const int64_t nb2, const int64_t nb3,
        const int n1, const int n1p, const int n2, int8_t * __restrict__ dst, float * __restrict__ scale, const int64_t n_rows,
        const float mul, const float * __restrict__ mean) {
    __shared__ float C[(D/8)*(D/8)];
    if constexpr (rot) {
        alexct_vit_dct_init<D>(C);
        __syncthreads();
    }
    const int64_t r = (int64_t) blockIdx.x * (blockDim.x / WARP_SIZE) + threadIdx.x / WARP_SIZE;
    if (r >= n_rows) {
        return;
    }
    const int     lane = threadIdx.x % WARP_SIZE;
    const int     i1   = r % n1p;
    const int64_t i23  = r / n1p;
    const int     i2   = i23 % n2;
    const int64_t i3   = i23 / n2;
    constexpr int PER = (D + WARP_SIZE - 1) / WARP_SIZE;
    const float * row = (const float *) (src + i1*nb1 + i2*nb2 + i3*nb3);
    float x[PER];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < PER; ++i) {
        const int d = lane + i*WARP_SIZE;
        x[i] = (i1 < n1 && d < D) ? row[d] - (mean ? mean[i23*D + d] : 0.0f) : 0.0f;
    }
    if constexpr (rot) {
        alexct_vit_rotate<D, false>(x, C);
    }
#pragma unroll
    for (int i = 0; i < PER; ++i) {
        amax = fmaxf(amax, fabsf(x[i]));
    }
    amax = warp_reduce_max(amax);
    const float is = amax > 0.0f ? 127.0f / amax : 0.0f;
#pragma unroll
    for (int i = 0; i < PER; ++i) {
        const int d = lane + i*WARP_SIZE;
        if (d < D) {
            const int8_t q = (int8_t) __float2int_rn(x[i] * is);
            if constexpr (trans) {
                dst[((i23*(n1p/ALEXCT_VIT_BK) + i1/ALEXCT_VIT_BK)*D + d)*ALEXCT_VIT_BK + i1 % ALEXCT_VIT_BK] = q;
            } else {
                dst[(i23*n1p + i1)*D + d] = q;
            }
        }
    }
    if (lane == 0) {
        scale[r] = amax / 127.0f * mul;
    }
}

// max / sum over the 8 lanes that share a query group (lane bits 0..2 = key group)
static __device__ __forceinline__ float alexct_vit_max8(float x) {
#pragma unroll
    for (int o = 1; o < 8; o <<= 1) {
        x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, o, WARP_SIZE));
    }
    return x;
}
static __device__ __forceinline__ float alexct_vit_sum8(float x) {
#pragma unroll
    for (int o = 1; o < 8; o <<= 1) {
        x += __shfl_xor_sync(0xffffffff, x, o, WARP_SIZE);
    }
    return x;
}

template <int D, bool plo>
static __global__ void __launch_bounds__(ALEXCT_VIT_NW*WARP_SIZE, 1) alexct_vit_fattn_dp4a(
        const int8_t * __restrict__ Q8, const float * __restrict__ sq,
        const int8_t * __restrict__ K8, const float * __restrict__ sk,
        const int8_t * __restrict__ V8, const float * __restrict__ sv,
        const half * __restrict__ mask, const int64_t mask_s1,
        char * __restrict__ dst, const int64_t dst_nb1, const int64_t dst_nb2, const int64_t dst_nb3,
        const int nq, const int nqp, const int nk, const int nkp, const int H, const int Hk, const float * __restrict__ vmean) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_DP4A
    constexpr int BK = ALEXCT_VIT_BK;
    constexpr int W  = D / 4;        // int32 words per Q/K row
    constexpr int KP = W | 1;        // odd pitch for the K tile
    constexpr int VW = BK / 4;       // words per V column (4 keys each)
    constexpr int VP = VW + 1;
    constexpr int PP = VW + 1;       // P row pitch (words)
    constexpr int DG = D / 8;        // output dims per lane
    static_assert(D % 8 == 0 && D <= 80 && BK == 64, "alexct_vit geometry");

    __shared__ int   Ks[BK][KP];
    __shared__ int   Vs[D][VP];
    __shared__ int   Ps[ALEXCT_VIT_NW][16][PP];
    __shared__ int   Pl[plo ? ALEXCT_VIT_NW : 1][16][PP];   // plo: second int8 digit of P (residual x 254)
    __shared__ float sks[BK];
    __shared__ float svs[BK];

    const int lane = threadIdx.x % WARP_SIZE;
    const int wid  = threadIdx.x / WARP_SIZE;
    const int qg   = lane >> 3;      // query group: 4 queries
    const int kg   = lane & 7;       // key group (8 keys) for the scores, dim group (D/8 dims) for P.V
    const int h    = blockIdx.y;
    const int b    = blockIdx.z;
    const int hk   = h / (H / Hk);
    const int qb   = blockIdx.x*ALEXCT_VIT_BQ + wid*16 + qg*4;   // first of this lane's 4 queries
    const int64_t qslab = (int64_t) b*H  + h;
    const int64_t kslab = (int64_t) b*Hk + hk;

    int   qr[4][W];
    float sqv[4], m[4], l[4], acc[4][DG];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int * Qg = (const int *) (Q8 + (qslab*nqp + qb + i)*D);
#pragma unroll
        for (int w = 0; w < W; ++w) {
            qr[i][w] = Qg[w];
        }
        sqv[i] = sq[qslab*nqp + qb + i];
        m[i]   = -INFINITY;
        l[i]   = 0.0f;
#pragma unroll
        for (int e = 0; e < DG; ++e) {
            acc[i][e] = 0.0f;
        }
    }

    int * const Pw = &Ps[wid][0][0];
    int * const Plw = &Pl[plo ? wid : 0][0][0];
    for (int k0 = 0; k0 < nkp; k0 += BK) {
        const int * Kg = (const int *) (K8 + (kslab*nkp + k0)*D);
        for (int i = threadIdx.x; i < BK*W; i += blockDim.x) {
            Ks[i / W][i % W] = Kg[i];
        }
        const int * Vg = (const int *) (V8 + (kslab*nkp + k0)*D);   // this tile: [D][BK] int8, contiguous
        for (int i = threadIdx.x; i < D*VW; i += blockDim.x) {
            Vs[i / VW][i % VW] = Vg[i];
        }
        if (threadIdx.x < BK) {
            sks[threadIdx.x] = sk[kslab*nkp + k0 + threadIdx.x];
            svs[threadIdx.x] = sv[kslab*nkp + k0 + threadIdx.x];
        }
        __syncthreads();

        // scores: 4 queries x 8 keys (keys kg*8 .. kg*8+7)
        int s[4][8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                s[i][c] = 0;
            }
        }
#pragma unroll
        for (int w = 0; w < W; ++w) {
            int kw[8];
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                kw[c] = Ks[kg*8 + c][w];
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    s[i][c] = __dp4a(qr[i][w], kw[c], s[i][c]);
                }
            }
        }

        float corr[4], spq[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float f[8];
            float mx = -INFINITY;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const int k = kg*8 + c;
                f[c] = k0 + k < nk ? s[i][c]*sqv[i]*sks[k] : -INFINITY;
                if (mask != nullptr && k0 + k < nk && qb + i < nq) {
                    f[c] += __half2float(mask[(int64_t) (qb + i)*mask_s1 + k0 + k]) * 1.4426950408889634f;
                }
                mx = fmaxf(mx, f[c]);
            }
            const float mn = fmaxf(m[i], alexct_vit_max8(mx));
            corr[i] = mn == -INFINITY ? 1.0f : exp2f(m[i] - mn);
            float ps = 0.0f, pm = 0.0f;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                f[c] = f[c] == -INFINITY ? 0.0f : exp2f(f[c] - mn);
                ps  += f[c];
                f[c] *= svs[kg*8 + c];           // P with the per-key V scale folded in
                pm   = fmaxf(pm, f[c]);
            }
            l[i] = l[i]*corr[i] + alexct_vit_sum8(ps);
            m[i] = mn;
            pm = alexct_vit_max8(pm);
            const float ip = pm > 0.0f ? 127.0f / pm : 0.0f;
            spq[i] = pm / 127.0f;
            int pk[2] = {0, 0}, pl[2] = {0, 0};
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const float t  = f[c]*ip;
                const int   qh = __float2int_rn(t);
                pk[c/4] |= (qh & 0xff) << (8*(c % 4));
                if constexpr (plo) {
                    pl[c/4] |= (__float2int_rn((t - qh)*254.0f) & 0xff) << (8*(c % 4));
                }
            }
            Pw[(qg*4 + i)*PP + kg*2 + 0] = pk[0];
            Pw[(qg*4 + i)*PP + kg*2 + 1] = pk[1];
            if constexpr (plo) {
                Plw[(qg*4 + i)*PP + kg*2 + 0] = pl[0];
                Plw[(qg*4 + i)*PP + kg*2 + 1] = pl[1];
            }
        }
        __syncwarp();

        // P.V: 4 queries x DG dims (dims kg*DG ..), DP4A over 4 keys per word
        int ps[4][DG];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int e = 0; e < DG; ++e) {
                ps[i][e] = 0;
            }
        }
#pragma unroll
        for (int w = 0; w < VW; ++w) {
            int pw[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                pw[i] = Pw[(qg*4 + i)*PP + w];
            }
#pragma unroll
            for (int e = 0; e < DG; ++e) {
                const int vw = Vs[kg*DG + e][w];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    ps[i][e] = __dp4a(pw[i], vw, ps[i][e]);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int e = 0; e < DG; ++e) {
                acc[i][e] = acc[i][e]*corr[i] + spq[i]*ps[i][e];
                ps[i][e] = 0;
            }
        }
        if constexpr (plo) {   // the residual digit: same DP4A pass over Pl, weight 1/254
#pragma unroll
            for (int w = 0; w < VW; ++w) {
                int pw[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    pw[i] = Plw[(qg*4 + i)*PP + w];
                }
#pragma unroll
                for (int e = 0; e < DG; ++e) {
                    const int vw = Vs[kg*DG + e][w];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        ps[i][e] = __dp4a(pw[i], vw, ps[i][e]);
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int e = 0; e < DG; ++e) {
                    acc[i][e] += spq[i]*(1.0f/254.0f)*ps[i][e];
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int q = qb + i;
        if (q >= nq) {
            continue;
        }
        const float inv = l[i] > 0.0f ? 1.0f / l[i] : 0.0f;
        float * o = (float *) (dst + b*dst_nb3 + q*dst_nb2 + h*dst_nb1);
#pragma unroll
        for (int e = 0; e < DG; ++e) {
            o[kg*DG + e] = acc[i][e]*inv + (vmean ? vmean[kslab*D + kg*DG + e] : 0.0f);
        }
    }
#else
    GGML_UNUSED_VARS(Q8, sq, K8, sk, V8, sv, mask, mask_s1, dst, dst_nb1, dst_nb2, dst_nb3, nq, nqp, nk, nkp, H, Hk, vmean);
    NO_DEVICE_CODE;
#endif
}

// out = R^T out' for every output row [D] (dst layout [D, H, nq, B]); one warp per row
template <int D>
static __global__ void alexct_vit_unrot(char * __restrict__ dst, const int64_t nb1, const int64_t nb2, const int64_t nb3,
        const int H, const int nq, const int64_t n_rows) {
    __shared__ float C[(D/8)*(D/8)];
    alexct_vit_dct_init<D>(C);
    __syncthreads();
    const int64_t r = (int64_t) blockIdx.x * (blockDim.x / WARP_SIZE) + threadIdx.x / WARP_SIZE;
    if (r >= n_rows) {
        return;
    }
    const int lane = threadIdx.x % WARP_SIZE;
    const int h = r % H;
    const int q = (r / H) % nq;
    const int64_t b = r / ((int64_t) H*nq);
    float * row = (float *) (dst + b*nb3 + q*nb2 + h*nb1);
    constexpr int PER = (D + WARP_SIZE - 1) / WARP_SIZE;
    float x[PER];
#pragma unroll
    for (int i = 0; i < PER; ++i) {
        const int d = lane + i*WARP_SIZE;
        x[i] = d < D ? row[d] : 0.0f;
    }
    alexct_vit_rotate<D, true>(x, C);
#pragma unroll
    for (int i = 0; i < PER; ++i) {
        const int d = lane + i*WARP_SIZE;
        if (d < D) {
            row[d] = x[i];
        }
    }
}

// F32 Q/K/V, no sinks / softcap / ALiBi / indexed bias / kv_rows, mask absent or one F16 plane broadcast over heads
static bool alexct_vit_fattn_applies(const int device, const ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0], * K = dst->src[1], * V = dst->src[2], * mask = dst->src[3];
    const int cc = ggml_cuda_info().devices[device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_DP4A) {
        return false;
    }
    if (Q->type != GGML_TYPE_F32 || K->type != GGML_TYPE_F32 || V->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (!alexct_vit_fattn_head_ok(Q->ne[0]) || K->ne[0] != Q->ne[0] || V->ne[0] != Q->ne[0] || V->ne[1] != K->ne[1] ||
            Q->nb[0] != 4 || K->nb[0] != 4 || V->nb[0] != 4 || Q->ne[2] % K->ne[2] != 0 || K->ne[2] != V->ne[2] ||
            K->ne[3] != Q->ne[3] || dst->src[4] != nullptr || dst->src[5] != nullptr || ggml_flash_attn_ext_has_indexed_bias(dst)) {
        return false;
    }
    float max_bias, softcap;
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&softcap,  (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || softcap != 0.0f) {
        return false;
    }
    return mask == nullptr || (mask->type == GGML_TYPE_F16 && mask->ne[2] == 1 && mask->ne[3] == 1 &&
                               mask->ne[0] >= K->ne[1] && mask->ne[1] >= Q->ne[1]);
}

// per-channel mean of K (or V) over the keys of each head: SageAttention-style smoothing. K - mean(K) leaves every
// softmax row unchanged (each score of a query moves by the same q.mean); V - mean(V) is added back on the output
// (the P of a row sum to 1). The shared channel offsets no longer eat the int8 range.
template <int D>
static __global__ void alexct_vit_colmean(const char * __restrict__ src, const int64_t nb1, const int64_t nb2, const int64_t nb3,
        const int n1, const int n2, float * __restrict__ mean) {
    constexpr int G = 256 / D;   // row groups per block
    __shared__ float part[G][D];
    const int64_t slab = blockIdx.x;
    const int i2 = slab % n2;
    const int64_t i3 = slab / n2;
    const int g = threadIdx.x / D, d = threadIdx.x % D;
    float s = 0.0f;
    if (g < G) {
        for (int r = g; r < n1; r += G) {
            s += ((const float *) (src + r*nb1 + i2*nb2 + i3*nb3))[d];
        }
        part[g][d] = s;
    }
    __syncthreads();
    if (threadIdx.x < D) {
        float t = 0.0f;
#pragma unroll
        for (int k = 0; k < G; ++k) {
            t += part[k][threadIdx.x];
        }
        mean[slab*D + threadIdx.x] = t / n1;
    }
}

template <int D>
static void alexct_vit_fattn_case(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0], * K = dst->src[1], * V = dst->src[2], * mask = dst->src[3];
    float scale;
    memcpy(&scale, (const float *) dst->op_params + 0, sizeof(float));
    const int nq = Q->ne[1], H = Q->ne[2], B = Q->ne[3], nk = K->ne[1], Hk = K->ne[2];
    const int nqp = GGML_PAD(nq, ALEXCT_VIT_BQ), nkp = GGML_PAD(nk, ALEXCT_VIT_BK);
    cudaStream_t st = ctx.stream();

    // research switches (12-20 A/B): _ROT bit 1 rotates Q/K, bit 2 V (not with smoothing); _PLO 2-digit P; _SMOOTH K/V means
    static const int  rot    = [] { const char * e = getenv("GGML_CUDA_ALEXCT_VIT_ROT");    return e ? atoi(e) : 0; }();
    static const bool plo    = [] { const char * e = getenv("GGML_CUDA_ALEXCT_VIT_PLO");    return e && atoi(e) != 0; }();
    static const bool smooth = [] { const char * e = getenv("GGML_CUDA_ALEXCT_VIT_SMOOTH"); return e && atoi(e) != 0; }();
    const bool vrot = (rot & 2) && !smooth;

    ggml_cuda_pool_alloc<int8_t> q8(ctx.pool(), (size_t) B*H *nqp*D);
    ggml_cuda_pool_alloc<int8_t> k8(ctx.pool(), (size_t) B*Hk*nkp*D);
    ggml_cuda_pool_alloc<int8_t> v8(ctx.pool(), (size_t) B*Hk*nkp*D);
    ggml_cuda_pool_alloc<float>  sq(ctx.pool(), (size_t) B*H *nqp);
    ggml_cuda_pool_alloc<float>  sk(ctx.pool(), (size_t) B*Hk*nkp);
    ggml_cuda_pool_alloc<float>  sv(ctx.pool(), (size_t) B*Hk*nkp);
    ggml_cuda_pool_alloc<float>  km(ctx.pool());
    ggml_cuda_pool_alloc<float>  vm(ctx.pool());
    const float * kmean = nullptr, * vmean = nullptr;
    if (smooth) {
        km.alloc((size_t) B*Hk*D);
        vm.alloc((size_t) B*Hk*D);
        alexct_vit_colmean<D><<<(unsigned) (B*Hk), 256, 0, st>>>((const char *) K->data, K->nb[1], K->nb[2], K->nb[3], nk, Hk, km.get());
        alexct_vit_colmean<D><<<(unsigned) (B*Hk), 256, 0, st>>>((const char *) V->data, V->nb[1], V->nb[2], V->nb[3], nk, Hk, vm.get());
        kmean = km.get();
        vmean = vm.get();
    }

    const auto rows = [](int64_t n) { return (unsigned) ((n + 7) / 8); };   // 8 rows (warps) per 256-thread block
    const int64_t nrq = (int64_t) nqp*H*B, nrk = (int64_t) nkp*Hk*B;
    const float qmul = scale*1.4426950408889634f;
    if (rot & 1) {
        alexct_vit_quant_rows<D, false, true ><<<rows(nrq), 256, 0, st>>>((const char *) Q->data, Q->nb[1], Q->nb[2], Q->nb[3],
            nq, nqp, H,  q8.get(), sq.get(), nrq, qmul, nullptr);
        alexct_vit_quant_rows<D, false, true ><<<rows(nrk), 256, 0, st>>>((const char *) K->data, K->nb[1], K->nb[2], K->nb[3],
            nk, nkp, Hk, k8.get(), sk.get(), nrk, 1.0f, kmean);
    } else {
        alexct_vit_quant_rows<D, false, false><<<rows(nrq), 256, 0, st>>>((const char *) Q->data, Q->nb[1], Q->nb[2], Q->nb[3],
            nq, nqp, H,  q8.get(), sq.get(), nrq, qmul, nullptr);
        alexct_vit_quant_rows<D, false, false><<<rows(nrk), 256, 0, st>>>((const char *) K->data, K->nb[1], K->nb[2], K->nb[3],
            nk, nkp, Hk, k8.get(), sk.get(), nrk, 1.0f, kmean);
    }
    if (vrot) {
        alexct_vit_quant_rows<D, true, true ><<<rows(nrk), 256, 0, st>>>((const char *) V->data, V->nb[1], V->nb[2], V->nb[3],
            nk, nkp, Hk, v8.get(), sv.get(), nrk, 1.0f, nullptr);
    } else {
        alexct_vit_quant_rows<D, true, false><<<rows(nrk), 256, 0, st>>>((const char *) V->data, V->nb[1], V->nb[2], V->nb[3],
            nk, nkp, Hk, v8.get(), sv.get(), nrk, 1.0f, vmean);
    }

    const half *  m   = mask ? (const half *) mask->data : nullptr;
    const int64_t ms1 = mask ? (int64_t) (mask->nb[1] / sizeof(half)) : 0;
    const dim3 grid(nqp / ALEXCT_VIT_BQ, H, B);
    if (plo) {
        alexct_vit_fattn_dp4a<D, true ><<<grid, ALEXCT_VIT_NW*WARP_SIZE, 0, st>>>(q8.get(), sq.get(), k8.get(), sk.get(), v8.get(), sv.get(),
            m, ms1, (char *) dst->data, dst->nb[1], dst->nb[2], dst->nb[3], nq, nqp, nk, nkp, H, Hk, vmean);
    } else {
        alexct_vit_fattn_dp4a<D, false><<<grid, ALEXCT_VIT_NW*WARP_SIZE, 0, st>>>(q8.get(), sq.get(), k8.get(), sk.get(), v8.get(), sv.get(),
            m, ms1, (char *) dst->data, dst->nb[1], dst->nb[2], dst->nb[3], nq, nqp, nk, nkp, H, Hk, vmean);
    }
    if (vrot) {   // the output came out as R.out
        const int64_t nro = (int64_t) nq*H*B;
        alexct_vit_unrot<D><<<rows(nro), 256, 0, st>>>((char *) dst->data, dst->nb[1], dst->nb[2], dst->nb[3], H, nq, nro);
    }
    CUDA_CHECK(cudaGetLastError());
}
static void ggml_cuda_flash_attn_ext_alexct_vit(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    switch (dst->src[0]->ne[0]) {
        case 64: alexct_vit_fattn_case<64>(ctx, dst); break;
        case 72: alexct_vit_fattn_case<72>(ctx, dst); break;
        case 80: alexct_vit_fattn_case<80>(ctx, dst); break;
        default: GGML_ABORT("alexct_vit: unsupported head size");
    }
}
