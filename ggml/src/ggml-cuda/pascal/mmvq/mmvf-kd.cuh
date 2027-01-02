// kd-mmvf: unrolled K=2048 F32/F16/BF16 mat-vec and the shared-expert tail.
// Alex_C.T Pascal fork, D5 category "mmvq". Fragment of ggml-cuda/mmvf.cu: included there at its old position (it
// uses the definitions above that point), not a standalone header. Moved verbatim; docs/backend/pascal/mmvq.md.

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// local patch kd-mmvf (Pascal sm_61, P5000, Qwen4 decode): F32 / F16(F32 acc) / BF16 weights, K = 2048, 1..4 columns, no ids,
// no fusion. Same per-thread work as mul_mat_vec_f with its block of 256 (thread t sums the float2 pairs t, t+256, t+512,
// t+768 in that order, then the same warp butterfly, the same 8 warp partials padded with zeros and the same second
// butterfly), so results are bit-identical. What changes: the K loop is fully unrolled (all loads of a thread in flight
// at once) and one block may own R rows, loading each activation pair once for all of them (the 3-column cases were
// limited by activation re-reads from L2, not by the weights). GGML_CUDA_KD_MMVF=0 disables.
template <typename T, int ncols_dst, int R>
__launch_bounds__(256, 1)
static __global__ void kd_mmvf_k2048(const T * __restrict__ x, const float * __restrict__ y, float * __restrict__ dst,
        const int64_t stride_row, const int stride_col_y2, const int stride_col_dst) {
    constexpr int block_size = 256;
    constexpr int warp_size  = 32;
    constexpr int niter      = 2048 / (2*block_size);
    const int tid  = threadIdx.x;
    const int row0 = blockIdx.x*R;

    __shared__ float buf[R*ncols_dst][block_size/warp_size];

    float sumf[R][ncols_dst];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            sumf[r][j] = 0.0f;
        }
    }

    const float2 * y2 = (const float2 *) y;
#pragma unroll
    for (int i = 0; i < niter; ++i) {
        const int col2 = tid + i*block_size;
        float2 tmpy[ncols_dst];
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            tmpy[j] = y2[j*stride_col_y2 + col2];
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const T * xr = x + int64_t(row0 + r)*stride_row;
            if constexpr (std::is_same_v<T, float>) {
                const float2 tmpx = ((const float2 *) xr)[col2];
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    mmvf_mad_f32(sumf[r][j], tmpx.x, tmpy[j].x);
                    mmvf_mad_f32(sumf[r][j], tmpx.y, tmpy[j].y);
                }
            } else if constexpr (std::is_same_v<T, half>) {
                const float2 tmpx = __half22float2(((const half2 *) xr)[col2]);
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    ggml_cuda_mad(sumf[r][j], tmpx.x, tmpy[j].x);
                    ggml_cuda_mad(sumf[r][j], tmpx.y, tmpy[j].y);
                }
            } else {
                static_assert(std::is_same_v<T, nv_bfloat16>, "unsupported type");
                const nv_bfloat162 tmpx = ((const nv_bfloat162 *) xr)[col2];
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    ggml_cuda_mad(sumf[r][j], tmpx.x, tmpy[j].x);
                    ggml_cuda_mad(sumf[r][j], tmpx.y, tmpy[j].y);
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const float s = warp_reduce_sum<warp_size>(sumf[r][j]);
            if (tid % warp_size == 0) {
                buf[r*ncols_dst + j][tid/warp_size] = s;
            }
        }
    }
    __syncthreads();
    if (tid < warp_size) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                // the unmodified kernel keeps warp_size partials with the slots of the absent warps set to zero
                float v = tid < block_size/warp_size ? buf[r*ncols_dst + j][tid] : 0.0f;
                v = warp_reduce_sum<warp_size>(v);
                if (tid == j) {
                    dst[j*stride_col_dst + row0 + r] = v;
                }
            }
        }
    }
}

// local patch 0233 (ffma-pascal): generalized multi-row MMVF for K % 512 == 0 (K >= 512) and 1..8 columns.
// Keeps exact float2 + 8-warp butterfly reduction order of mul_mat_vec_f (bit-identical results) while sharing
// activation loads across R rows per block. Handles N=5..8 at K=2048 (4-chat / spec-verify routers) and general K!=2048.
template <typename T, int ncols_dst, int R>
__launch_bounds__(256, 1)
static __global__ void kd_mmvf_gen(const T * __restrict__ x, const float * __restrict__ y, float * __restrict__ dst,
        const int niter, const int64_t stride_row, const int stride_col_y2, const int stride_col_dst) {
    constexpr int block_size = 256;
    constexpr int warp_size  = 32;
    const int tid  = threadIdx.x;
    const int row0 = blockIdx.x*R;

    __shared__ float buf[R*ncols_dst][block_size/warp_size];

    float sumf[R][ncols_dst];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            sumf[r][j] = 0.0f;
        }
    }

    const float2 * y2 = (const float2 *) y;
#pragma unroll 4
    for (int i = 0; i < niter; ++i) {
        const int col2 = tid + i*block_size;
        float2 tmpy[ncols_dst];
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            tmpy[j] = y2[j*stride_col_y2 + col2];
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const T * xr = x + int64_t(row0 + r)*stride_row;
            if constexpr (std::is_same_v<T, float>) {
                const float2 tmpx = ((const float2 *) xr)[col2];
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    mmvf_mad_f32(sumf[r][j], tmpx.x, tmpy[j].x);
                    mmvf_mad_f32(sumf[r][j], tmpx.y, tmpy[j].y);
                }
            } else if constexpr (std::is_same_v<T, half>) {
                const float2 tmpx = __half22float2(((const half2 *) xr)[col2]);
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    ggml_cuda_mad(sumf[r][j], tmpx.x, tmpy[j].x);
                    ggml_cuda_mad(sumf[r][j], tmpx.y, tmpy[j].y);
                }
            } else {
                static_assert(std::is_same_v<T, nv_bfloat16>, "unsupported type");
                const nv_bfloat162 tmpx = ((const nv_bfloat162 *) xr)[col2];
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    ggml_cuda_mad(sumf[r][j], tmpx.x, tmpy[j].x);
                    ggml_cuda_mad(sumf[r][j], tmpx.y, tmpy[j].y);
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const float s = warp_reduce_sum<warp_size>(sumf[r][j]);
            if (tid % warp_size == 0) {
                buf[r*ncols_dst + j][tid/warp_size] = s;
            }
        }
    }
    __syncthreads();
    if (tid < warp_size) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                float v = tid < block_size/warp_size ? buf[r*ncols_dst + j][tid] : 0.0f;
                v = warp_reduce_sum<warp_size>(v);
                if (tid == j) {
                    dst[j*stride_col_dst + row0 + r] = v;
                }
            }
        }
    }
}

static bool kd_mmvf_gen_enabled() {
    static const bool v = [] {
        const char * e = getenv("GGML_CUDA_FFMA_PASCAL");
        return pascal_mmvq_float_enabled() && pascal_mmq_arithmetic_enabled() && PASCAL_ON("0233", !(e && atoi(e) == 0));
    }();
    return v;
}

static int kd_mmvf_gen_rows(const int64_t nrows, const int64_t ncols_dst, const bool is_16bit) {
    const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    if (is_16bit) {
        if (nrows % 4 == 0 && (ncols_dst >= 2 || nrows <= 256)) {
            return 4;
        }
        if (nrows % 2 == 0) {
            return 2;
        }
        return 0;
    }
    if (ncols_dst >= 7) {
        return (nrows % 2 == 0) ? 2 : 0;
    }
    if (ncols_dst >= 4 && nrows % 4 == 0) {
        return 4;
    }
    if (ncols_dst >= 2 && nrows < 12 * nsm && nrows % 2 == 0) {
        return 2;
    }
    return 0;
}

static bool kd_mmvf_enabled() {
    static const bool v = [] {
        const char * e = getenv("GGML_CUDA_KD_MMVF");
        return pascal_mmvq_float_enabled() && PASCAL_ON("kd-mmvf", !(e && atoi(e) == 0));
    }();
    return v;
}

// F32: 1 row per block (the unrolled loop is the gain); 16-bit weights at 2..4 columns: 2 rows (4 for <= 128 rows) share
// the activation loads. kd-bench medians, P5000, 2 rounds (us, unmodified -> patched), see RESULTS.txt.
#ifndef KD_MMVF_TABLE
#define KD_MMVF_TABLE(nrows, ncols_dst, is_16bit) ((is_16bit) && (ncols_dst) >= 2 ? ((nrows) <= 128 ? 4 : 2) : 1)
#endif
// rows per block, measured on P6000 (30 SMs) and P5000 (20 SMs), scaling across P2000..P6000; 0 = keep unmodified kernel
static int kd_mmvf_rows(const int64_t nrows, const int64_t ncols_dst, const bool is_16bit) {
    static const int ovr = [] { const char * e = getenv("GGML_CUDA_KD_MMVF_R"); return e ? atoi(e) : -1; }();
    const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    int R;
    if (ovr >= 0) {
        R = ovr;
    } else if (PASCAL_ON("0226", true)) {
        if (is_16bit) {
            if (ncols_dst == 1) {
                if (nrows <= 128 && nrows % 4 == 0) {
                    R = 4;
                } else if (nrows <= 512) {
                    R = (nsm >= 24 && nrows % 4 == 0) ? 4 : (nrows % 2 == 0 ? 2 : 1);
                } else {
                    R = 1;
                }
            } else if (ncols_dst >= 4 && (nsm >= 24 || nrows <= 128 || nrows > 512) && nrows % 4 == 0) {
                R = 4;
            } else if (nrows <= 128 && nrows % 4 == 0) {
                R = 4;
            } else {
                R = 2;
            }
        } else {
            if (ncols_dst == 1) {
                R = (nrows <= 256 && nrows % 2 == 0) ? 2 : 1;
            } else if (ncols_dst == 2) {
                R = (nrows <= 256 && nrows % 2 == 0) ? 2 : 1;
            } else if (ncols_dst == 3) {
                if (nrows <= 256 && nrows % 4 == 0) {
                    R = 4;
                } else if (nrows <= 20 * nsm && nrows % 2 == 0) {
                    R = 2;
                } else {
                    R = 1;
                }
            } else if (ncols_dst >= 4) {
                if (nsm >= 24) {
                    R = (nrows % 4 == 0) ? 4 : (nrows % 2 == 0 ? 2 : 1);
                } else if (nrows <= 256) {
                    R = (nrows % 2 == 0) ? 2 : 1;
                } else {
                    R = (nrows % 4 == 0) ? 4 : (nrows % 2 == 0 ? 2 : 1);
                }
            } else {
                R = 1;
            }
        }
        if (R != KD_MMVF_TABLE(nrows, ncols_dst, is_16bit)) {
            PASCAL_FIRED("0226");
        }
    } else {
        R = KD_MMVF_TABLE(nrows, ncols_dst, is_16bit);
    }
    if (R > 0 && nrows % R != 0) {
        R = 1;
    }
    return R;
}

template <typename T>
static bool kd_mmvf_try(const T * x, const float * y, const int32_t * ids, const ggml_cuda_mm_fusion_args_device & fusion, float * dst,
        const int64_t ncols, const int64_t nrows, const int64_t ncols_dst,
        const int64_t stride_row, const int64_t stride_col_y, const int stride_col_dst,
        const int64_t nchannels_x, const int64_t nchannels_y, const int64_t nchannels_dst,
        const int64_t nsamples_x, const int64_t nsamples_dst, cudaStream_t stream) {
    if (ids || fusion.gate || fusion.x_bias || fusion.gate_bias || fusion.x_scale || fusion.gate_scale) {
        return false;
    }
    if (ncols < 512 || ncols % 512 != 0 || ncols_dst < 1 || ncols_dst > 8 || nrows < 1 ||
            nchannels_x != 1 || nchannels_y != 1 || nchannels_dst != 1 || nsamples_x != 1 || nsamples_dst != 1 ||
            stride_row % 2 != 0 || stride_col_y % 2 != 0) {
        return false;
    }
    if (ggml_cuda_info().devices[ggml_cuda_get_device()].cc != GGML_CUDA_CC_DP4A) {
        return false;
    }
    if (ncols != 2048 || ncols_dst > 4) {
        if (!kd_mmvf_gen_enabled()) {
            return false;
        }
        const int R = kd_mmvf_gen_rows(nrows, ncols_dst, sizeof(T) == 2);
        if (R <= 0) {
            return false;
        }
        const int niter = int(ncols / 512);
        const int sy2   = int(stride_col_y / 2);
        const auto launch_g = [&](auto nc_tag, auto r_tag) {
            constexpr int nc = decltype(nc_tag)::value;
            constexpr int rr = decltype(r_tag)::value;
            kd_mmvf_gen<T, nc, rr><<<dim3(nrows / rr), dim3(256), 0, stream>>>(x, y, dst, niter, stride_row, sy2, stride_col_dst);
            PASCAL_FIRED("0233");
            PASCAL_FIRED_MODE("mmq-arithmetic", "fp32");
        };
        const auto by_r = [&](auto nc_tag) {
            if (R == 4) { launch_g(nc_tag, std::integral_constant<int, 4>{}); return true; }
            if (R == 2) { launch_g(nc_tag, std::integral_constant<int, 2>{}); return true; }
            return false;
        };
        switch (ncols_dst) {
            case 1: return by_r(std::integral_constant<int, 1>{});
            case 2: return by_r(std::integral_constant<int, 2>{});
            case 3: return by_r(std::integral_constant<int, 3>{});
            case 4: return by_r(std::integral_constant<int, 4>{});
            case 5: return by_r(std::integral_constant<int, 5>{});
            case 6: return by_r(std::integral_constant<int, 6>{});
            case 7: return by_r(std::integral_constant<int, 7>{});
            case 8: return by_r(std::integral_constant<int, 8>{});
            default: return false;
        }
    }
    if (!kd_mmvf_enabled()) {
        return false;
    }
    const int R = kd_mmvf_rows(nrows, ncols_dst, sizeof(T) == 2);
    if (R <= 0) {
        return false;
    }
    const int sy2 = int(stride_col_y/2);
    const auto launch = [&](auto nc_tag, auto r_tag) {
        constexpr int nc = decltype(nc_tag)::value;
        constexpr int rr = decltype(r_tag)::value;
        kd_mmvf_k2048<T, nc, rr><<<dim3(nrows/rr), dim3(256), 0, stream>>>(x, y, dst, stride_row, sy2, stride_col_dst);
        PASCAL_FIRED("kd-mmvf");
        PASCAL_FIRED_MODE("mmvq-float", "fp32");
    };
    const auto by_rows = [&](auto nc_tag) {
        switch (R) {
            case 1:  launch(nc_tag, std::integral_constant<int, 1>{}); return true;
            case 2:  launch(nc_tag, std::integral_constant<int, 2>{}); return true;
            case 4:  launch(nc_tag, std::integral_constant<int, 4>{}); return true;
            case 8:  launch(nc_tag, std::integral_constant<int, 8>{}); return true;
            default: return false;
        }
    };
    switch (ncols_dst) {
        case 1: return by_rows(std::integral_constant<int, 1>{});
        case 2: return by_rows(std::integral_constant<int, 2>{});
        case 3: return by_rows(std::integral_constant<int, 3>{});
        case 4: return by_rows(std::integral_constant<int, 4>{});
        default: return false;
    }
}
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// local patch kd-fuse: shared-expert tail. MUL_MAT with an F32 [2048, 1] weight (the dot exactly as kd_mmvf_k2048<float,
// ncols, 1>, i.e. as mul_mat_vec_f with block 256) -> sigmoid (1/(1+expf(-v)), as op_sigmoid) -> MUL by the broadcast
// gate -> ADD. The outputs before the ADD are written only when another node reads them (else null). Every block recomputes the (tiny) dot; each thread owns one row index (all columns) and loads its elementwise operands before the dot.
template <int ncols_dst>
__launch_bounds__(256, 1)
static __global__ void kd_shexp_tail_k(const float * __restrict__ w, const float * __restrict__ y, float * mmdst, float * sigdst,
        const float * sh, const float * moe, float * muldst, float * adddst,
        const int stride_col_y2, const int stride_col_mm, const int stride_col_sig,
        const int n, const int s_sh, const int s_moe, const int s_mul, const int s_add) {
    constexpr int block_size = 256;
    constexpr int warp_size  = 32;
    constexpr int niter      = 2048 / (2*block_size);
    const int tid = threadIdx.x;

    __shared__ float buf[ncols_dst][block_size/warp_size];
    __shared__ float gs[ncols_dst];

    // the elementwise operands do not depend on the dot: load them first so their latency overlaps it
    const int  i0  = blockIdx.x*block_size + tid;
    const bool own = i0 < n;
    float a[ncols_dst], b[ncols_dst];
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        a[j] = own ? sh[j*s_sh + i0]   : 0.0f;
        b[j] = own ? moe[j*s_moe + i0] : 0.0f;
    }

    float sumf[ncols_dst];
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        sumf[j] = 0.0f;
    }

    const float2 * y2 = (const float2 *) y;
#pragma unroll
    for (int i = 0; i < niter; ++i) {
        const int col2 = tid + i*block_size;
        float2 tmpy[ncols_dst];
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            tmpy[j] = y2[j*stride_col_y2 + col2];
        }
        const float2 tmpx = ((const float2 *) w)[col2];
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            mmvf_mad_f32(sumf[j], tmpx.x, tmpy[j].x);
            mmvf_mad_f32(sumf[j], tmpx.y, tmpy[j].y);
        }
    }

#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        const float s = warp_reduce_sum<warp_size>(sumf[j]);
        if (tid % warp_size == 0) {
            buf[j][tid/warp_size] = s;
        }
    }
    __syncthreads();
    if (tid < warp_size) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            float v = tid < block_size/warp_size ? buf[j][tid] : 0.0f;
            v = warp_reduce_sum<warp_size>(v);
            if (tid == j) {
                const float sg = 1.0f / (1.0f + expf(-v));
                gs[j] = sg;
                if (blockIdx.x == 0 && mmdst != nullptr) {
                    mmdst[j*stride_col_mm]   = v;
                    sigdst[j*stride_col_sig] = sg;
                }
            }
        }
    }
    __syncthreads();

    if (own) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const float m = __fmul_rn(a[j], gs[j]);   // rounded before the sum: a plain product becomes an fma
            if (muldst != nullptr) {
                muldst[j*s_mul + i0] = m;
            }
            adddst[j*s_add + i0] = b[j] + m;
        }
    }
}

bool kd_shexp_tail(ggml_backend_cuda_context & ctx, ggml_tensor * mm, ggml_tensor * sig, ggml_tensor * mul, ggml_tensor * add, bool inner) {
    const ggml_tensor * w   = mm->src[0];
    const ggml_tensor * y   = mm->src[1];
    const ggml_tensor * sh  = mul->src[0];
    const ggml_tensor * moe = add->src[0] == mul ? add->src[1] : add->src[0];
    const int64_t nt = y->ne[1];
    const int64_t n  = sh->ne[0];
    if (w->ne[0] != 2048 || y->ne[0] != 2048 || nt < 1 || nt > MMVF_MAX_BATCH_SIZE || n < 1 || n*nt > INT32_MAX) {
        return false;
    }
    const int G = (int) ((n + 255) / 256); // one thread per row index, all columns
    const int sy2 = int(y->nb[1] / sizeof(float) / 2);
    const int smm = int(mm->nb[1] / sizeof(float));
    const int ssg = int(sig->nb[1] / sizeof(float));
    const int ssh = int(sh->nb[1] / sizeof(float)), smoe = int(moe->nb[1] / sizeof(float));
    const int smul = int(mul->nb[1] / sizeof(float)), sadd = int(add->nb[1] / sizeof(float));
    cudaStream_t stream = ctx.stream();
#define KD_SHEXP_LAUNCH(NC) kd_shexp_tail_k<NC><<<G, 256, 0, stream>>>((const float *) w->data, (const float *) y->data, \
        inner ? nullptr : (float *) mm->data, (float *) sig->data, (const float *) sh->data, (const float *) moe->data, inner ? nullptr : (float *) mul->data, \
        (float *) add->data, sy2, smm, ssg, (int) n, ssh, smoe, smul, sadd)
    switch (nt) {
        case 1: KD_SHEXP_LAUNCH(1); break;
        case 2: KD_SHEXP_LAUNCH(2); break;
        case 3: KD_SHEXP_LAUNCH(3); break;
        case 4: KD_SHEXP_LAUNCH(4); break;
        case 5: KD_SHEXP_LAUNCH(5); break;
        case 6: KD_SHEXP_LAUNCH(6); break;
        case 7: KD_SHEXP_LAUNCH(7); break;
        case 8: KD_SHEXP_LAUNCH(8); break;
        default: return false;
    }
#undef KD_SHEXP_LAUNCH
    CUDA_CHECK(cudaGetLastError());
    return true;
}
#else
bool kd_shexp_tail(ggml_backend_cuda_context &, ggml_tensor *, ggml_tensor *, ggml_tensor *, ggml_tensor *, bool) {
    return false;
}
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

