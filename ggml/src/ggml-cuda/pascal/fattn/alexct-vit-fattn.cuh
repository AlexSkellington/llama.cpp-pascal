// Alex_C.T (Pascal fork, 2026-12-20): DP4A flash attention for vision-transformer heads (D = 64, 72, 80, 96, 128).
//
// The ViT encoder of a projector attends thousands of patches to thousands of patches with no KV cache, no GQA tricks
// and no softcap. Its Q/K/V come out of a Q8_0 matmul as F32; upstream casts K/V to F16 and runs the FP32 tile kernel,
// which on Pascal is ~80 % of an image encode. This route keeps F32 in, nothing in F16:
//   1. alexct_vit_quant_rows: every Q and K row (one head, D values) -> int8 + one scale per row (the softmax scale and
//      log2(e) folded into Q's); V the same per key row, stored transposed per 64-key tile [D][64] for DP4A over keys.
//   2. alexct_vit_fattn_dp4a: per 64 queries x 64 keys, Q.K with __dp4a (D/4 words), online softmax in FP32 (exp2),
//      P folded with the per-key V scale and re-quantized to int8 per query and tile, P.V with __dp4a over 4 keys.
// Fragment included by fattn.cu.
#pragma once

#define ALEXCT_VIT_BQ 64   // queries per block
#define ALEXCT_VIT_BK 64   // keys per tile (= 2 per lane)
#define ALEXCT_VIT_NW 8    // warps per block (8 queries each)

static bool alexct_vit_fattn_head_ok(const int64_t D) {
    return D == 64 || D == 72 || D == 80 || D == 96 || D == 128;
}

// one warp per row; rows i1 >= n1 (padding up to n1p) are written as zeros with scale 0
template <int D, bool trans>
static __global__ void alexct_vit_quant_rows(const char * __restrict__ src, const int64_t nb1, const int64_t nb2, const int64_t nb3,
        const int n1, const int n1p, const int n2, int8_t * __restrict__ dst, float * __restrict__ scale, const int64_t n_rows,
        const float mul) {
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
        x[i] = (i1 < n1 && d < D) ? row[d] : 0.0f;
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

template <int D>
static __global__ void __launch_bounds__(ALEXCT_VIT_NW*WARP_SIZE, 2) alexct_vit_fattn_dp4a(
        const int8_t * __restrict__ Q8, const float * __restrict__ sq,
        const int8_t * __restrict__ K8, const float * __restrict__ sk,
        const int8_t * __restrict__ V8, const float * __restrict__ sv,
        const half * __restrict__ mask, const int64_t mask_s1,
        char * __restrict__ dst, const int64_t dst_nb1, const int64_t dst_nb2, const int64_t dst_nb3,
        const int nq, const int nqp, const int nk, const int nkp, const int H, const int Hk) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_DP4A
    constexpr int BQ  = ALEXCT_VIT_BQ;
    constexpr int BK  = ALEXCT_VIT_BK;
    constexpr int NW  = ALEXCT_VIT_NW;
    constexpr int QPW = BQ / NW;                              // queries per warp
    constexpr int W   = D / 4;                                // int32 words per Q/K row
    constexpr int KP  = W | 1;                                // odd pitch: lanes read different keys conflict-free
    constexpr int VW  = BK / 4;                               // int32 words per V column (4 keys each)
    constexpr int VP  = VW + 1;
    constexpr int DI  = (D + WARP_SIZE - 1) / WARP_SIZE;      // output dims per lane
    static_assert(D % 4 == 0 && BK == 2*WARP_SIZE && BQ % NW == 0, "alexct_vit geometry");

    __shared__ int   Qs[BQ][W];
    __shared__ int   Ks[BK][KP];
    __shared__ int   Vs[D][VP];
    __shared__ int   Ps[NW][QPW][VW];
    __shared__ float sks[BK];
    __shared__ float svs[BK];

    const int lane = threadIdx.x % WARP_SIZE;
    const int wid  = threadIdx.x / WARP_SIZE;
    const int h    = blockIdx.y;
    const int b    = blockIdx.z;
    const int hk   = h / (H / Hk);
    const int q0   = blockIdx.x * BQ;
    const int64_t qslab = (int64_t) b*H  + h;
    const int64_t kslab = (int64_t) b*Hk + hk;

    const int * Qg = (const int *) (Q8 + (qslab*nqp + q0)*D);
    for (int i = threadIdx.x; i < BQ*W; i += blockDim.x) {
        Qs[i / W][i % W] = Qg[i];
    }

    float sqv[QPW], m[QPW], l[QPW], acc[QPW][DI];
#pragma unroll
    for (int j = 0; j < QPW; ++j) {
        sqv[j] = sq[qslab*nqp + q0 + wid*QPW + j];
        m[j]   = -INFINITY;
        l[j]   = 0.0f;
#pragma unroll
        for (int i = 0; i < DI; ++i) {
            acc[j][i] = 0.0f;
        }
    }

    int8_t * const Pw = (int8_t *) Ps[wid];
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

        const int   ka = lane, kb = lane + WARP_SIZE;
        const bool  va = k0 + ka < nk, vb = k0 + kb < nk;
        const float ska = sks[ka], skb = sks[kb], sva = svs[ka], svb = svs[kb];
        float corr[QPW], sp[QPW];
#pragma unroll
        for (int j = 0; j < QPW; ++j) {
            const int qi = wid*QPW + j;
            int ia = 0, ib = 0;
#pragma unroll
            for (int w = 0; w < W; ++w) {
                const int qw = Qs[qi][w];
                ia = __dp4a(qw, Ks[ka][w], ia);
                ib = __dp4a(qw, Ks[kb][w], ib);
            }
            float sa = va ? ia*sqv[j]*ska : -INFINITY;
            float sb = vb ? ib*sqv[j]*skb : -INFINITY;
            if (mask != nullptr && q0 + qi < nq) {
                const half * mr = mask + (int64_t) (q0 + qi)*mask_s1 + k0;
                if (va) { sa += __half2float(mr[ka]) * 1.4426950408889634f; }
                if (vb) { sb += __half2float(mr[kb]) * 1.4426950408889634f; }
            }
            const float mn = fmaxf(m[j], warp_reduce_max(fmaxf(sa, sb)));
            corr[j] = mn == -INFINITY ? 1.0f : exp2f(m[j] - mn);
            const float pa = sa == -INFINITY ? 0.0f : exp2f(sa - mn);
            const float pb = sb == -INFINITY ? 0.0f : exp2f(sb - mn);
            l[j] = l[j]*corr[j] + warp_reduce_sum(pa + pb);
            m[j] = mn;
            // P with the per-key V scale folded in, int8 per query and tile
            const float xa = pa*sva, xb = pb*svb;
            const float pm = warp_reduce_max(fmaxf(xa, xb));
            const float ip = pm > 0.0f ? 127.0f / pm : 0.0f;
            sp[j] = pm / 127.0f;
            Pw[j*BK + ka] = (int8_t) __float2int_rn(xa*ip);
            Pw[j*BK + kb] = (int8_t) __float2int_rn(xb*ip);
        }
        __syncwarp();
#pragma unroll
        for (int i = 0; i < DI; ++i) {
            const int d = lane + i*WARP_SIZE;
            if (d < D) {
#pragma unroll
                for (int j = 0; j < QPW; ++j) {
                    int s = 0;
#pragma unroll
                    for (int w = 0; w < VW; ++w) {
                        s = __dp4a(Ps[wid][j][w], Vs[d][w], s);
                    }
                    acc[j][i] = acc[j][i]*corr[j] + sp[j]*s;
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int j = 0; j < QPW; ++j) {
        const int q = q0 + wid*QPW + j;
        if (q >= nq) {
            continue;
        }
        const float inv = l[j] > 0.0f ? 1.0f / l[j] : 0.0f;
        float * o = (float *) (dst + b*dst_nb3 + q*dst_nb2 + h*dst_nb1);
#pragma unroll
        for (int i = 0; i < DI; ++i) {
            const int d = lane + i*WARP_SIZE;
            if (d < D) {
                o[d] = acc[j][i]*inv;
            }
        }
    }
#else
    GGML_UNUSED_VARS(Q8, sq, K8, sk, V8, sv, mask, mask_s1, dst, dst_nb1, dst_nb2, dst_nb3, nq, nqp, nk, nkp, H, Hk);
    NO_DEVICE_CODE;
#endif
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

template <int D>
static void alexct_vit_fattn_case(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0], * K = dst->src[1], * V = dst->src[2], * mask = dst->src[3];
    float scale;
    memcpy(&scale, (const float *) dst->op_params + 0, sizeof(float));
    const int nq = Q->ne[1], H = Q->ne[2], B = Q->ne[3], nk = K->ne[1], Hk = K->ne[2];
    const int nqp = GGML_PAD(nq, ALEXCT_VIT_BQ), nkp = GGML_PAD(nk, ALEXCT_VIT_BK);
    cudaStream_t st = ctx.stream();

    ggml_cuda_pool_alloc<int8_t> q8(ctx.pool(), (size_t) B*H *nqp*D);
    ggml_cuda_pool_alloc<int8_t> k8(ctx.pool(), (size_t) B*Hk*nkp*D);
    ggml_cuda_pool_alloc<int8_t> v8(ctx.pool(), (size_t) B*Hk*nkp*D);
    ggml_cuda_pool_alloc<float>  sq(ctx.pool(), (size_t) B*H *nqp);
    ggml_cuda_pool_alloc<float>  sk(ctx.pool(), (size_t) B*Hk*nkp);
    ggml_cuda_pool_alloc<float>  sv(ctx.pool(), (size_t) B*Hk*nkp);

    const auto rows = [](int64_t n) { return (unsigned) ((n + 7) / 8); };   // 8 rows (warps) per 256-thread block
    const int64_t nrq = (int64_t) nqp*H*B, nrk = (int64_t) nkp*Hk*B;
    alexct_vit_quant_rows<D, false><<<rows(nrq), 256, 0, st>>>((const char *) Q->data, Q->nb[1], Q->nb[2], Q->nb[3],
        nq, nqp, H,  q8.get(), sq.get(), nrq, scale*1.4426950408889634f);
    alexct_vit_quant_rows<D, false><<<rows(nrk), 256, 0, st>>>((const char *) K->data, K->nb[1], K->nb[2], K->nb[3],
        nk, nkp, Hk, k8.get(), sk.get(), nrk, 1.0f);
    alexct_vit_quant_rows<D, true ><<<rows(nrk), 256, 0, st>>>((const char *) V->data, V->nb[1], V->nb[2], V->nb[3],
        nk, nkp, Hk, v8.get(), sv.get(), nrk, 1.0f);

    const half *  m   = mask ? (const half *) mask->data : nullptr;
    const int64_t ms1 = mask ? (int64_t) (mask->nb[1] / sizeof(half)) : 0;
    const dim3 grid(nqp / ALEXCT_VIT_BQ, H, B);
    alexct_vit_fattn_dp4a<D><<<grid, ALEXCT_VIT_NW*WARP_SIZE, 0, st>>>(q8.get(), sq.get(), k8.get(), sk.get(), v8.get(), sv.get(),
        m, ms1, (char *) dst->data, dst->nb[1], dst->nb[2], dst->nb[3], nq, nqp, nk, nkp, H, Hk);
    CUDA_CHECK(cudaGetLastError());
}

static void ggml_cuda_flash_attn_ext_alexct_vit(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    switch (dst->src[0]->ne[0]) {
        case  64: alexct_vit_fattn_case< 64>(ctx, dst); break;
        case  72: alexct_vit_fattn_case< 72>(ctx, dst); break;
        case  80: alexct_vit_fattn_case< 80>(ctx, dst); break;
        case  96: alexct_vit_fattn_case< 96>(ctx, dst); break;
        case 128: alexct_vit_fattn_case<128>(ctx, dst); break;
        default:  GGML_ABORT("alexct_vit: unsupported head size");
    }
}
