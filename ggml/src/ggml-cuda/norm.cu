#include "norm.cuh"
#include "kd-fuse.cuh"
#include "mmq.cuh" // local patch kt-prefill r3: MMQ Q8_1 layout
#include "unary.cuh" // local patch 0023 v3: original SiLU helper
#include "convert.cuh"
#include <cstdint>

template <int block_size, bool do_multiply = false, bool do_add = false>
static __global__ void norm_f32(const float * x,
                                float *       dst,
                                const int     ncols,
                                const int     nchannels,
                                const int     nsamples,
                                const int64_t stride_row,
                                const int64_t stride_channel,
                                const int64_t stride_sample,
                                const float   eps,
                                const float * mul,
                                const float * add) {
    const int nrows = gridDim.x;
    const int row   = blockIdx.x;
    const int tid   = threadIdx.x;

    extern __shared__ float2 s_sum2[];

    ggml_cuda_pdl_sync();

    // grid.y and grid.z are clamped to the CUDA limit, iterate over the excess channels/samples
    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const float * xc   = x   + sample*stride_sample + channel*stride_channel + row*stride_row;
            float       * dstc = dst + ((sample*nchannels + channel)*nrows + row)*ncols;

            float2 mean_var = make_float2(0.0f, 0.0f);

            for (int col = tid; col < ncols; col += block_size) {
                const float xi = xc[col];
                mean_var.x += xi;
                mean_var.y += xi * xi;
            }

            // sum up partial sums
            mean_var = block_reduce<block_reduce_method::SUM, block_size>(mean_var, s_sum2);

            const float mean = mean_var.x / ncols;
            const float var = mean_var.y / ncols - mean * mean;
            const float inv_std = rsqrtf(var + eps);

            for (int col = tid; col < ncols; col += block_size) {
                float v = (xc[col] - mean) * inv_std;
                if constexpr (do_multiply) {
                    v *= mul[col];
                }
                if constexpr (do_add) {
                    v += add[col];
                }
                dstc[col] = v;
            }

            if constexpr (block_size > WARP_SIZE) {
                // sync is needed as we reuse s_sum2 across block_reduce invocations, see #26385
                __syncthreads();
            }
        }
    }
}

template <int block_size>
static __global__ void group_norm_f32(const float * x, float * dst, const int group_size, const int ne_elements, const float eps) {
    // blockIdx.x: num_groups idx
    // threadIdx.x: block_size idx
    const int start =     blockIdx.x*group_size + threadIdx.x;
    const int end   = min(blockIdx.x*group_size + group_size,  ne_elements);

    float tmp = 0.0f; // partial sum for thread in warp

    ggml_cuda_pdl_sync();
    for (int j = start; j < end; j += block_size) {
        tmp += x[j];
    }

    extern __shared__ float s_sum[];
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

    const float mean = tmp / group_size;
    tmp = 0.0f;

    for (int j = start; j < end; j += block_size) {
        const float xi = x[j] - mean;
        dst[j] = xi;
        tmp += xi * xi;
    }

    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum + 32);

    const float variance = tmp / group_size;
    const float scale = rsqrtf(variance + eps);
    for (int j = start; j < end; j += block_size) {
        dst[j] *= scale;
    }
}

// 4 consecutive values of x as float4, x + 4*i is aligned to 4 values
template <typename T>
static __device__ __forceinline__ float4 rms_norm_load4(const T * x, const int i) {
    if constexpr (std::is_same_v<T, nv_bfloat16>) {
        __align__(8) nv_bfloat162 v[2];
        ggml_cuda_memcpy_1<sizeof(v)>(v, x + 4*i);
        const float2 lo = ggml_cuda_cast<float2>(v[0]);
        const float2 hi = ggml_cuda_cast<float2>(v[1]);
        return make_float4(lo.x, lo.y, hi.x, hi.y);
    } else {
        return ((const float4 *) x)[i];
    }
}

template <typename T>
static __device__ __forceinline__ void rms_norm_store4(T * dst, const int i, const float4 r) {
    if constexpr (std::is_same_v<T, nv_bfloat16>) {
        const __align__(8) nv_bfloat16 v[4] = {
            ggml_cuda_cast<nv_bfloat16>(r.x), ggml_cuda_cast<nv_bfloat16>(r.y), ggml_cuda_cast<nv_bfloat16>(r.z), ggml_cuda_cast<nv_bfloat16>(r.w) };
        ggml_cuda_memcpy_1<sizeof(v)>(dst + 4*i, v);
    } else {
        ((float4 *) dst)[i] = r;
    }
}

// x and dst are float or nv_bfloat16, mul is float, add is float or the type of x
template <typename T, int block_size, int vpt, bool do_vec, bool do_multiply = false, bool do_add = false, bool do_scale = false, typename T_add = float>
static __global__ void rms_norm_f32(const T *     x,
                                    T *           dst,
                                    const int     ncols,
                                    const int     nchannels,
                                    const int     nsamples,
                                    const int64_t stride_row,
                                    const int64_t stride_channel,
                                    const int64_t stride_sample,
                                    const float   eps,
                                    const float * mul                  = nullptr,
                                    const int64_t mul_stride_row       = 0,
                                    const int64_t mul_stride_channel   = 0,
                                    const int64_t mul_stride_sample    = 0,
                                    const uint3   mul_ncols_packed     = make_uint3(0, 0, 0),
                                    const uint3   mul_nrows_packed     = make_uint3(0, 0, 0),
                                    const uint3   mul_nchannels_packed = make_uint3(0, 0, 0),
                                    const uint3   mul_nsamples_packed  = make_uint3(0, 0, 0),
                                    const T_add * add                  = nullptr,
                                    const int64_t add_stride_row       = 0,
                                    const int64_t add_stride_channel   = 0,
                                    const int64_t add_stride_sample    = 0,
                                    const uint3   add_ncols_packed     = make_uint3(0, 0, 0),
                                    const uint3   add_nrows_packed     = make_uint3(0, 0, 0),
                                    const uint3   add_nchannels_packed = make_uint3(0, 0, 0),
                                    const uint3   add_nsamples_packed  = make_uint3(0, 0, 0),
                                    const float   scale_out            = 1.0f) {
    ggml_cuda_pdl_lc();
    const int nrows = gridDim.x;
    const int row   = blockIdx.x;
    const int tid   = threadIdx.x;

    static_assert(!do_add || do_multiply, "fusing add is not supported without multiplying");
    static_assert(!do_scale || !do_multiply, "fusing scale is not supported with multiplying");

    extern __shared__ float s_sum[];

    ggml_cuda_pdl_sync();

    // grid.y and grid.z are clamped to the CUDA limit, iterate over the excess channels/samples
    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const T * xc   = x   + sample*stride_sample + channel*stride_channel + row*stride_row;
            T       * dstc = dst + ((sample*nchannels + channel)*nrows + row)*ncols;

            [[maybe_unused]] const float * mulc = nullptr;
            if constexpr (do_multiply) {
                const uint32_t mul_row     = fastmodulo(row, mul_nrows_packed);
                const uint32_t mul_channel = fastmodulo(channel, mul_nchannels_packed);
                const uint32_t mul_sample  = fastmodulo(sample, mul_nsamples_packed);
                mulc = mul + mul_sample * mul_stride_sample + mul_channel * mul_stride_channel + mul_row * mul_stride_row;
            }

            [[maybe_unused]] const T_add * addc = nullptr;
            if constexpr (do_add) {
                const int add_row     = fastmodulo(row, add_nrows_packed);
                const int add_channel = fastmodulo(channel, add_nchannels_packed);
                const int add_sample  = fastmodulo(sample, add_nsamples_packed);
                addc = add + add_sample * add_stride_sample + add_channel * add_stride_channel + add_row * add_stride_row;
            }

            if constexpr (do_vec) {
                const int      ncols4 = ncols / 4;
                const float4 * mul4   = (const float4 *) mulc;

                float4 xs[vpt];
                float  tmp = 0.0f;

#pragma unroll
                for (int k = 0; k < vpt; k++) {
                    const int i = tid + k*block_size;
                    if (i < ncols4) {
                        xs[k] = rms_norm_load4(xc, i);
                        tmp += xs[k].x*xs[k].x + xs[k].y*xs[k].y + xs[k].z*xs[k].z + xs[k].w*xs[k].w;
                    }
                }
                tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
                const float scale = rsqrtf(tmp / ncols + eps);

#pragma unroll
                for (int k = 0; k < vpt; k++) {
                    const int i = tid + k*block_size;
                    if (i < ncols4) {
                        float4 r = make_float4(scale*xs[k].x, scale*xs[k].y, scale*xs[k].z, scale*xs[k].w);
                        if constexpr (do_multiply) {
                            const float4 m = mul4[i];
                            r.x *= m.x;
                            r.y *= m.y;
                            r.z *= m.z;
                            r.w *= m.w;
                        }
                        if constexpr (do_add) {
                            const float4 a = rms_norm_load4(addc, i);
                            r.x += a.x;
                            r.y += a.y;
                            r.z += a.z;
                            r.w += a.w;
                        }
                        if constexpr (do_scale) {
                            r.x *= scale_out;
                            r.y *= scale_out;
                            r.z *= scale_out;
                            r.w *= scale_out;
                        }
                        rms_norm_store4(dstc, i, r);
                    }
                }
            } else {
                float tmp = 0.0f; // partial sum for thread in warp

                for (int col = tid; col < ncols; col += block_size) {
                    const float xi = ggml_cuda_cast<float>(xc[col]);
                    tmp += xi * xi;
                }

                // sum up partial sums
                tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

                const float mean = tmp / ncols;
                const float scale = rsqrtf(mean + eps);

                for (int col = tid; col < ncols; col += block_size) {
                    const float xi = ggml_cuda_cast<float>(xc[col]);
                    if constexpr (do_multiply && do_add) {
                        const int mul_col = fastmodulo(col, mul_ncols_packed);
                        const int add_col = fastmodulo(col, add_ncols_packed);
                        dstc[col]         = ggml_cuda_cast<T>(scale * xi * mulc[mul_col] + ggml_cuda_cast<float>(addc[add_col]));
                    } else if constexpr (do_multiply) {
                        const int mul_col = fastmodulo(col, mul_ncols_packed);
                        dstc[col]         = ggml_cuda_cast<T>(scale * xi * mulc[mul_col]);
                    } else if constexpr (do_scale) {
                        dstc[col] = ggml_cuda_cast<T>(scale_out * (scale * xi));
                    } else {
                        dstc[col] = ggml_cuda_cast<T>(scale * xi);
                    }
                }
            }

            if constexpr (block_size > WARP_SIZE) {
                // sync is needed as we reuse s_sum across block_reduce invocations, see #26385
                __syncthreads();
            }
        }
    }
}

template <int block_size>
static __global__ void rms_norm_back_f32(
        const float * grad, const float * xf, float * dst, const int ncols, const float eps) {
    const int row = blockIdx.x*blockDim.y + threadIdx.y;
    const int tid = threadIdx.x;

    grad += int64_t(row)*ncols;
    xf   += int64_t(row)*ncols;
    dst  += int64_t(row)*ncols;

    float sum_xx = 0.0f; // sum for squares of x, equivalent to forward pass
    float sum_xg = 0.0f; // sum for x * gradient, needed because RMS norm mixes inputs

    ggml_cuda_pdl_sync();
    for (int col = tid; col < ncols; col += block_size) {
        const float xfi = xf[col];
        sum_xx += xfi * xfi;
        sum_xg += xfi * grad[col];
    }

    // sum up partial sums
    sum_xx = warp_reduce_sum<WARP_SIZE, (block_size > WARP_SIZE)>(sum_xx);
    sum_xg = warp_reduce_sum<WARP_SIZE, (block_size > WARP_SIZE)>(sum_xg);
    if constexpr (block_size > WARP_SIZE) {
        static_assert(block_size == 1024, "unexpected block_size");
        __shared__ float s_sum_xx[32];
        __shared__ float s_sum_xg[32];
        const int warp_id = threadIdx.x / WARP_SIZE;
        const int lane_id = threadIdx.x % WARP_SIZE;
        if (lane_id == 0) {
            s_sum_xx[warp_id] = sum_xx;
            s_sum_xg[warp_id] = sum_xg;
        }
        __syncthreads();

        sum_xx = s_sum_xx[lane_id];
        sum_xx = warp_reduce_sum(sum_xx);

        sum_xg = s_sum_xg[lane_id];
        sum_xg = warp_reduce_sum(sum_xg);
    }

    const float mean_eps = sum_xx / ncols + eps;
    const float sum_eps  = sum_xx + ncols*eps;

    const float scale_grad = rsqrtf(mean_eps);
    const float scale_x    = -scale_grad * sum_xg/sum_eps;

    for (int col = tid; col < ncols; col += block_size) {
        dst[col] = scale_grad*grad[col] + scale_x*xf[col];
    }
}

// template <int block_size>
// static __global__ void l2_norm_f32(const float * x, float * dst, const int ncols, const float eps) {
//     const int row = blockIdx.x*blockDim.y + threadIdx.y;
//     const int tid = threadIdx.x;

//     float tmp = 0.0f; // partial sum for thread in warp

//     for (int col = tid; col < ncols; col += block_size) {
//         const float xi = x[row*ncols + col];
//         tmp += xi * xi;
//     }

//     // sum up partial sums
//     tmp = warp_reduce_sum(tmp);
//     if (block_size > WARP_SIZE) {
//         __shared__ float s_sum[32];
//         int warp_id = threadIdx.x / WARP_SIZE;
//         int lane_id = threadIdx.x % WARP_SIZE;
//         if (lane_id == 0) {
//             s_sum[warp_id] = tmp;
//         }
//         __syncthreads();
//         tmp = s_sum[lane_id];
//         tmp = warp_reduce_sum(tmp);
//     }

//     // from https://pytorch.org/docs/stable/generated/torch.nn.functional.normalize.html
//     const float scale = rsqrtf(fmaxf(tmp, eps * eps));

//     for (int col = tid; col < ncols; col += block_size) {
//         dst[row*ncols + col] = scale * x[row*ncols + col];
//     }
// }

template <int block_size>
static __global__ void l2_norm_f32(
        const float * x, float * dst, const int ncols, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps) {
    const int nrows = gridDim.x;
    const int row   = blockIdx.x;
    const int tid   = threadIdx.x;

    extern __shared__ float s_sum[];

    ggml_cuda_pdl_sync();

    // grid.y and grid.z are clamped to the CUDA limit, iterate over the excess channels/samples
    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const float * xc   = x   + sample*stride_sample + channel*stride_channel + row*stride_row;
            float       * dstc = dst + ((sample*nchannels + channel)*nrows + row)*ncols;

            float tmp = 0.0f; // partial sum for thread in warp

            for (int col = tid; col < ncols; col += block_size) {
                const float xi = xc[col];
                tmp += xi * xi;
            }

            // sum up partial sums
            tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

            // from https://pytorch.org/docs/stable/generated/torch.nn.functional.normalize.html
            const float scale = rsqrtf(fmaxf(tmp, eps * eps));

            for (int col = tid; col < ncols; col += block_size) {
                dstc[col] = scale * xc[col];
            }

            if constexpr (block_size > WARP_SIZE) {
                // sync is needed as we reuse s_sum across block_reduce invocations, see #26385
                __syncthreads();
            }
        }
    }
}

// l2_norm with an optional per-column weight before it and SCALE (+ an optional MUL by a per-channel/sample factor) after it,
// with the reduction of l2_norm_f32
template <int block_size, bool has_w, bool has_f>
static __global__ void l2_clip_f32(
        const float * x, const float * w, const float * f, float * dst, const int ncols, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample,
        const int64_t w_stride_row, const int64_t w_stride_channel, const int64_t w_stride_sample,
        const int64_t f_stride_channel, const int64_t f_stride_sample, const float eps, const float scale, const float bias) {
    ggml_cuda_pdl_lc();
    const int nrows = gridDim.x;
    const int row   = blockIdx.x;
    const int tid   = threadIdx.x;

    extern __shared__ float s_sum[];

    ggml_cuda_pdl_sync();

    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const float * xc   = x   + sample*stride_sample + channel*stride_channel + row*stride_row;
            const float * wc   = has_w ? w + sample*w_stride_sample + channel*w_stride_channel + row*w_stride_row : nullptr;
            float       * dstc = dst + ((sample*nchannels + channel)*nrows + row)*ncols;

            float tmp = 0.0f;

            for (int col = tid; col < ncols; col += block_size) {
                const float xi = has_w ? xc[col]*wc[col] : xc[col];
                tmp += xi * xi;
            }

            tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

            const float l2 = rsqrtf(fmaxf(tmp, eps * eps));
            const float fc = has_f ? f[sample*f_stride_sample + channel*f_stride_channel] : 1.0f;

            for (int col = tid; col < ncols; col += block_size) {
                const float xi = has_w ? xc[col]*wc[col] : xc[col];
                const float yi = scale*(l2*xi) + bias;
                dstc[col] = has_f ? yi*fc : yi;
            }

            if constexpr (block_size > WARP_SIZE) {
                __syncthreads();
            }
        }
    }
}

template <bool do_multiply = false, bool do_add = false>
static void norm_f32_cuda(const float * x,
                          float *       dst,
                          const int     ncols,
                          const int     nrows,
                          const int     nchannels,
                          const int     nsamples,
                          const int64_t stride_row,
                          const int64_t stride_channel,
                          const int64_t stride_sample,
                          const float   eps,
                          cudaStream_t  stream,
                          const float * mul = nullptr,
                          const float * add = nullptr) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    if (do_multiply && ncols <= 2048) {
        const dim3 block_dims(256, 1, 1);
        norm_f32<256, do_multiply, do_add><<<blocks_num, block_dims, 32 * sizeof(float2), stream>>>(
            x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, mul, add);
    } else if (!do_multiply && ncols < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        norm_f32<WARP_SIZE, do_multiply, do_add><<<blocks_num, block_dims, 0, stream>>>(
            x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, mul, add);
    } else {
        const dim3 block_dims(1024, 1, 1);
        norm_f32<1024, do_multiply, do_add><<<blocks_num, block_dims, 32 * sizeof(float2), stream>>>(
            x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, mul, add);
    }
}

// local patch kd-fuse: RMS_NORM + MUL, the vectorised path of rms_norm_f32<float, 512, 1, true, do_multiply> for
// ncols = 2048 (same loads, same squares, same block_reduce, same scale and products), plus the Q8_1 activation of the
// product (8 lanes per 32-value block, flat layout).
template <int block_size>
__launch_bounds__(block_size, 1)
static __global__ void kd_rms_norm_mul_q8_1_k(const float * x, float * dst, const float * mul, block_q8_1 * __restrict__ q,
        const int ncols, const int64_t stride_row, const int64_t stride_channel, const int mul_nrows,
        const int64_t mul_stride_row, const float eps) {
    const int nrows   = gridDim.x;
    const int row     = blockIdx.x;
    const int channel = blockIdx.y;
    const int tid     = threadIdx.x;

    extern __shared__ float s_sum[];

    const float * xc   = x + channel*stride_channel + row*stride_row;
    const int64_t orow = (int64_t) channel*nrows + row;
    float       * dstc = dst + orow*ncols;
    const float4 * mul4 = (const float4 *) (mul + (row % mul_nrows)*mul_stride_row);

    const int ncols4 = ncols / 4;
    float4 xs = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float  tmp = 0.0f;
    const int i = tid;
    if (i < ncols4) {
        xs = rms_norm_load4(xc, i);
        tmp += xs.x*xs.x + xs.y*xs.y + xs.z*xs.z + xs.w*xs.w;
    }
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
    const float scale = rsqrtf(tmp / ncols + eps);

    float4 r = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (i < ncols4) {
        r = make_float4(scale*xs.x, scale*xs.y, scale*xs.z, scale*xs.w);
        const float4 m = mul4[i];
        r.x *= m.x;
        r.y *= m.y;
        r.z *= m.z;
        r.w *= m.w;
        rms_norm_store4(dstc, i, r);
    }
    r.x = kd_opaque(r.x);
    r.y = kd_opaque(r.y);
    r.z = kd_opaque(r.z);
    r.w = kd_opaque(r.w);
    kd_q8_1_quad(r, q, orow*ncols + 4*i);
}

bool kd_rms_norm_mul_q8_1(ggml_backend_cuda_context & ctx, ggml_tensor * rms, ggml_tensor * mul_node, void * q) {
    const ggml_tensor * x = rms->src[0];
    const ggml_tensor * m = mul_node->src[0] == rms ? mul_node->src[1] : mul_node->src[0];
    constexpr int block_size = 512;
    const int64_t ncols = x->ne[0];
    if (x->type != GGML_TYPE_F32 || rms->type != GGML_TYPE_F32 || mul_node->type != GGML_TYPE_F32 || m->type != GGML_TYPE_F32) {
        return false;
    }
    if (ncols != 4*block_size || x->nb[0] != sizeof(float) || x->ne[3] != 1 || x->ne[2] > 65535 || x->ne[1] > INT32_MAX ||
            x->nb[1] % 16 != 0 || x->nb[2] % 16 != 0 || ((uintptr_t) x->data) % 16 != 0) {
        return false;
    }
    if (!ggml_is_contiguous(mul_node) || !ggml_are_same_shape(mul_node, x) || ((uintptr_t) mul_node->data) % 16 != 0) {
        return false;
    }
    if (m->ne[0] != ncols || m->ne[2] != 1 || m->ne[3] != 1 || m->nb[0] != sizeof(float) || x->ne[1] % m->ne[1] != 0 ||
            m->nb[1] % 16 != 0 || ((uintptr_t) m->data) % 16 != 0) {
        return false;
    }
    float eps = 0.0f;
    memcpy(&eps, rms->op_params, sizeof(float));
    const dim3 blocks((unsigned) x->ne[1], (unsigned) x->ne[2], 1);
    kd_rms_norm_mul_q8_1_k<block_size><<<blocks, block_size, 32*sizeof(float), ctx.stream()>>>(
        (const float *) x->data, (float *) mul_node->data, (const float *) m->data, (block_q8_1 *) q, (int) ncols,
        x->nb[1] / sizeof(float), x->nb[2] / sizeof(float), (int) m->ne[1], m->nb[1] / sizeof(float), eps);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// local patch 0190 (sm_61, GGML_CUDA_LP0190=1 enables): DSV4_HC_POST (identity comb, gated) + RMS_NORM + MUL + Q8_1 in
// one kernel. Block (row = stream, channel = token) owns the 2048 HC_POST outputs of its stream and token, which are
// exactly the values its RMS_NORM row reads, so no other block is involved. Each HC_POST element is computed with the
// expressions of kd_hc_post_f32 (dsv4-hc.cu) and stored; the norm, product and quantization below are a copy of
// kd_rms_norm_mul_q8_1_k with the loaded float4 replaced by the four just-computed (identical) floats.
template <int block_size>
__launch_bounds__(block_size, 1)
static __global__ void lp0190_hc_post_rms_norm_mul_q8_1_k(
        const float * bo, const float * res, const float * post, float * hcd,
        float * dst, const float * mul, block_q8_1 * __restrict__ q,
        const int ncols, const int sx1, const int sr1, const int sr2, const int sp0, const int sp1,
        const int64_t stride_row, const int64_t stride_channel, const int mul_nrows,
        const int64_t mul_stride_row, const float eps, const float gate_scale_in, const float gate_scale_out) {
    const int nrows   = gridDim.x;
    const int row     = blockIdx.x;
    const int channel = blockIdx.y;
    const int tid     = threadIdx.x;

    extern __shared__ float s_sum[];

    // HC_POST: idst = row, it = channel (kd_hc_post_f32 with gated = true)
    float p = post[row*sp0 + channel*sp1];
    p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));

    float       * hcc  = hcd + channel*stride_channel + row*stride_row;
    const int64_t orow = (int64_t) channel*nrows + row;
    float       * dstc = dst + orow*ncols;
    const float4 * mul4 = (const float4 *) (mul + (row % mul_nrows)*mul_stride_row);

    const int ncols4 = ncols / 4;
    float4 xs = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float  tmp = 0.0f;
    const int i = tid;
    if (i < ncols4) {
        float v[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int i0 = 4*i + c;
            const float xv = bo[i0 + channel*sx1];
            float sum = xv * p;
            sum += res[i0 + row*sr1 + channel*sr2];
            v[c] = sum;
        }
        xs = make_float4(v[0], v[1], v[2], v[3]);
        rms_norm_store4(hcc, i, xs);
        tmp += xs.x*xs.x + xs.y*xs.y + xs.z*xs.z + xs.w*xs.w;
    }
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
    const float scale = rsqrtf(tmp / ncols + eps);

    float4 r = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (i < ncols4) {
        r = make_float4(scale*xs.x, scale*xs.y, scale*xs.z, scale*xs.w);
        const float4 m = mul4[i];
        r.x *= m.x;
        r.y *= m.y;
        r.z *= m.z;
        r.w *= m.w;
        rms_norm_store4(dstc, i, r);
    }
    r.x = kd_opaque(r.x);
    r.y = kd_opaque(r.y);
    r.z = kd_opaque(r.z);
    r.w = kd_opaque(r.w);
    kd_q8_1_quad(r, q, orow*ncols + 4*i);
}

static bool lp0190_fits_i32(int64_t v) {
    return v >= 0 && v <= INT32_MAX;
}

bool lp0190_hc_post_rms_norm_mul_q8_1(ggml_backend_cuda_context & ctx, ggml_tensor * hc, const ggml_tensor * post,
        float gate_in, float gate_out, ggml_tensor * rms, ggml_tensor * mul_node, void * q) {
    const ggml_tensor * bo  = hc->src[0];
    const ggml_tensor * res = hc->src[1];
    const ggml_tensor * x   = rms->src[0];
    const ggml_tensor * m   = mul_node->src[0] == rms ? mul_node->src[1] : mul_node->src[0];
    constexpr int block_size = 512;
    if (x != hc || hc->src[3] != nullptr || !bo || !res || !post) {
        return false;
    }
    if (bo->type != GGML_TYPE_F32 || res->type != GGML_TYPE_F32 || post->type != GGML_TYPE_F32 || hc->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t ncols = hc->ne[0];
    const int64_t hcn   = hc->ne[1];
    const int64_t nt    = hc->ne[2];
    // HC_POST shapes and unit element strides (kd_hc_post_f32 reads x [n_embd, nt], residual [n_embd, hc, nt], post [hc, nt])
    if (hc->ne[3] != 1 || bo->ne[0] != ncols || bo->ne[1] != nt || bo->ne[2] != 1 || bo->ne[3] != 1 ||
            !ggml_are_same_shape(res, hc) || post->ne[0] < hcn || post->ne[1] != nt || post->ne[2] != 1 || post->ne[3] != 1 ||
            bo->nb[0] != sizeof(float) || res->nb[0] != sizeof(float) || hc->nb[0] != sizeof(float)) {
        return false;
    }
    if (!lp0190_fits_i32((int64_t) (ggml_nbytes(bo)/sizeof(float))) || !lp0190_fits_i32((int64_t) (ggml_nbytes(res)/sizeof(float))) ||
            !lp0190_fits_i32((int64_t) (ggml_nbytes(post)/sizeof(float))) || !lp0190_fits_i32((int64_t) (ggml_nbytes(hc)/sizeof(float)))) {
        return false;
    }
    // the preconditions of kd_rms_norm_mul_q8_1 on x (= the HC_POST output), the MUL output and the weight
    if (x->type != GGML_TYPE_F32 || rms->type != GGML_TYPE_F32 || mul_node->type != GGML_TYPE_F32 || m->type != GGML_TYPE_F32) {
        return false;
    }
    if (ncols != 4*block_size || x->nb[0] != sizeof(float) || x->ne[3] != 1 || x->ne[2] > 65535 || x->ne[1] > INT32_MAX ||
            x->nb[1] % 16 != 0 || x->nb[2] % 16 != 0 || ((uintptr_t) x->data) % 16 != 0) {
        return false;
    }
    if (!ggml_is_contiguous(mul_node) || !ggml_are_same_shape(mul_node, x) || ((uintptr_t) mul_node->data) % 16 != 0) {
        return false;
    }
    if (m->ne[0] != ncols || m->ne[2] != 1 || m->ne[3] != 1 || m->nb[0] != sizeof(float) || x->ne[1] % m->ne[1] != 0 ||
            m->nb[1] % 16 != 0 || ((uintptr_t) m->data) % 16 != 0) {
        return false;
    }
    float eps = 0.0f;
    memcpy(&eps, rms->op_params, sizeof(float));
    const dim3 blocks((unsigned) x->ne[1], (unsigned) x->ne[2], 1);
    lp0190_hc_post_rms_norm_mul_q8_1_k<block_size><<<blocks, block_size, 32*sizeof(float), ctx.stream()>>>(
        (const float *) bo->data, (const float *) res->data, (const float *) post->data, (float *) hc->data,
        (float *) mul_node->data, (const float *) m->data, (block_q8_1 *) q, (int) ncols,
        (int) (bo->nb[1] / sizeof(float)), (int) (res->nb[1] / sizeof(float)), (int) (res->nb[2] / sizeof(float)),
        (int) (post->nb[0] / sizeof(float)), (int) (post->nb[1] / sizeof(float)),
        x->nb[1] / sizeof(float), x->nb[2] / sizeof(float), (int) m->ne[1], m->nb[1] / sizeof(float), eps, gate_in, gate_out);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// local patch kt-prefill r3 (sm_61): kd_rms_norm_mul_q8_1_k with the Q8_1 activation in the MMQ layout of
// quantize_mmq_q8_1 (one column per token, D4 or DS4 scales), for a consumer MUL_MAT that reads the MUL output as
// [ncols*nrows, ntokens]. Norm and products as kd_rms_norm_mul_q8_1_k; quantization as quantize_mmq_q8_1.
template <int block_size, mmq_q8_1_ds_layout ds_layout>
__launch_bounds__(block_size, 1)
static __global__ void ktp_rms_norm_mul_q8mmq_k(const float * x, float * dst, const float * mul, block_q8_1_mmq * __restrict__ q,
        const int ncols, const int64_t stride_row, const int64_t stride_channel, const int mul_nrows,
        const int64_t mul_stride_row, const float eps) {
    static_assert(ds_layout == MMQ_Q8_1_DS_LAYOUT_D4 || ds_layout == MMQ_Q8_1_DS_LAYOUT_DS4, "layout");
    const int nrows   = gridDim.x;
    const int row     = blockIdx.x;
    const int channel = blockIdx.y;
    const int tid     = threadIdx.x;

    extern __shared__ float s_sum[];

    const float * xc   = x + channel*stride_channel + row*stride_row;
    const int64_t orow = (int64_t) channel*nrows + row;
    float       * dstc = dst + orow*ncols;
    const float4 * mul4 = (const float4 *) (mul + (row % mul_nrows)*mul_stride_row);

    const int ncols4 = ncols / 4;
    float4 xs = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float  tmp = 0.0f;
    const int i = tid;
    if (i < ncols4) {
        xs = rms_norm_load4(xc, i);
        tmp += xs.x*xs.x + xs.y*xs.y + xs.z*xs.z + xs.w*xs.w;
    }
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
    const float scale = rsqrtf(tmp / ncols + eps);

    float4 r = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (i < ncols4) {
        r = make_float4(scale*xs.x, scale*xs.y, scale*xs.z, scale*xs.w);
        const float4 m = mul4[i];
        r.x *= m.x;
        r.y *= m.y;
        r.z *= m.z;
        r.w *= m.w;
        rms_norm_store4(dstc, i, r);
    }
    r.x = kd_opaque(r.x);
    r.y = kd_opaque(r.y);
    r.z = kd_opaque(r.z);
    r.w = kd_opaque(r.w);

    // quantize_mmq_q8_1: 8 lanes per 32 values, column = token, k = row*ncols + 4*i inside the column
    float amax = fabsf(r.x);
    amax = fmaxf(amax, fabsf(r.y));
    amax = fmaxf(amax, fabsf(r.z));
    amax = fmaxf(amax, fabsf(r.w));
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, ggml_cuda_shfl_xor(amax, offset, WARP_SIZE));
    }
    const float d_inv = 127.0f / amax;
    char4 qv;
    qv.x = roundf(r.x*d_inv);
    qv.y = roundf(r.y*d_inv);
    qv.z = roundf(r.z*d_inv);
    qv.w = roundf(r.w*d_inv);
    const float d = 1.0f / d_inv;
    float sum = 0.0f;
    if (ds_layout != MMQ_Q8_1_DS_LAYOUT_D4) {
        int sum_q = int(qv.x) + int(qv.y) + int(qv.z) + int(qv.w);
#pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            sum_q += ggml_cuda_shfl_xor(sum_q, offset, WARP_SIZE);
        }
        sum = d * float(sum_q);
    }
    if (i < ncols4) {
        const int64_t k   = (int64_t) row*ncols + 4*i;
        const int64_t ib  = (k / QK8_1_MMQ)*gridDim.y + channel;
        const int     iqs = (int) (k % QK8_1_MMQ);
        ((char4 *) q[ib].qs)[iqs/4] = qv;
        if (iqs % 32 == 0) {
            if (ds_layout == MMQ_Q8_1_DS_LAYOUT_DS4) {
                q[ib].ds4[iqs/32] = make_half2(d, sum);
            } else {
                q[ib].d4[iqs/32]  = d;
            }
        }
    }
}

bool ktp_rms_norm_mul_q8mmq(ggml_backend_cuda_context & ctx, const ggml_tensor * rms, ggml_tensor * mul_node, void * q, int layout) {
    const ggml_tensor * x = rms->src[0];
    const ggml_tensor * m = mul_node->src[0] == rms ? mul_node->src[1] : mul_node->src[0];
    constexpr int block_size = 512;
    const int64_t ncols = x->ne[0];
    if (x->type != GGML_TYPE_F32 || rms->type != GGML_TYPE_F32 || mul_node->type != GGML_TYPE_F32 || m->type != GGML_TYPE_F32) {
        return false;
    }
    if (ncols != 4*block_size || x->nb[0] != sizeof(float) || x->ne[3] != 1 || x->ne[2] > 65535 || x->ne[1] > 65535 ||
            x->nb[1] % 16 != 0 || x->nb[2] % 16 != 0 || ((uintptr_t) x->data) % 16 != 0) {
        return false;
    }
    if (!ggml_is_contiguous(mul_node) || !ggml_are_same_shape(mul_node, x) || ((uintptr_t) mul_node->data) % 16 != 0) {
        return false;
    }
    if (m->ne[0] != ncols || m->ne[2] != 1 || m->ne[3] != 1 || m->nb[0] != sizeof(float) || x->ne[1] % m->ne[1] != 0 ||
            m->nb[1] % 16 != 0 || ((uintptr_t) m->data) % 16 != 0) {
        return false;
    }
    float eps = 0.0f;
    memcpy(&eps, rms->op_params, sizeof(float));
    const dim3 blocks((unsigned) x->ne[1], (unsigned) x->ne[2], 1);
    if (layout == (int) MMQ_Q8_1_DS_LAYOUT_D4) {
        ktp_rms_norm_mul_q8mmq_k<block_size, MMQ_Q8_1_DS_LAYOUT_D4><<<blocks, block_size, 32*sizeof(float), ctx.stream()>>>(
            (const float *) x->data, (float *) mul_node->data, (const float *) m->data, (block_q8_1_mmq *) q, (int) ncols,
            x->nb[1] / sizeof(float), x->nb[2] / sizeof(float), (int) m->ne[1], m->nb[1] / sizeof(float), eps);
    } else if (layout == (int) MMQ_Q8_1_DS_LAYOUT_DS4) {
        ktp_rms_norm_mul_q8mmq_k<block_size, MMQ_Q8_1_DS_LAYOUT_DS4><<<blocks, block_size, 32*sizeof(float), ctx.stream()>>>(
            (const float *) x->data, (float *) mul_node->data, (const float *) m->data, (block_q8_1_mmq *) q, (int) ncols,
            x->nb[1] / sizeof(float), x->nb[2] / sizeof(float), (int) m->ne[1], m->nb[1] / sizeof(float), eps);
    } else {
        return false;
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

static void group_norm_f32_cuda(
        const float * x, float * dst, const int num_groups, const float eps, const int group_size, const int ne_elements, cudaStream_t stream) {
    if (group_size < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        group_norm_f32<WARP_SIZE><<<num_groups, block_dims, 0, stream>>>(x, dst, group_size, ne_elements, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        group_norm_f32<1024><<<num_groups, block_dims, block_dims.x > WARP_SIZE ? 2 * 32 * sizeof(float): 0, stream>>>(x, dst, group_size, ne_elements, eps);
    }
}

#define RMS_NORM_LAUNCH(BLOCK_SIZE, VPT, VEC) \
    do { \
        const dim3 block_dims(BLOCK_SIZE, 1, 1); \
        const ggml_cuda_kernel_launch_params launch_params{ blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float) : 0, stream }; \
        ggml_cuda_kernel_launch(rms_norm_f32<T, BLOCK_SIZE, VPT, VEC, do_multiply, do_add, do_scale, T_add>, launch_params, \
            x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, \
            mul, mul_stride_row, mul_stride_channel, mul_stride_sample, \
            mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed, \
            add, add_stride_row, add_stride_channel, add_stride_sample, \
            add_ncols_packed, add_nrows_packed, add_nchannels_packed, add_nsamples_packed, scale_out); \
    } while (0)

template <bool do_multiply, bool do_add, bool do_scale, typename T_add = float, typename T>
static void rms_norm_f32_dispatch(
        const dim3     blocks_num,
        const ggml_tensor * x_t,   T * dst,       const int ncols, const int nchannels, const int nsamples,
        const int64_t  stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps,
        const ggml_tensor * mul_t, const int64_t mul_stride_row, const int64_t mul_stride_channel, const int64_t mul_stride_sample,
        const uint3    mul_ncols_packed, const uint3 mul_nrows_packed, const uint3 mul_nchannels_packed, const uint3 mul_nsamples_packed,
        const ggml_tensor * add_t, const int64_t add_stride_row, const int64_t add_stride_channel, const int64_t add_stride_sample,
        const uint3    add_ncols_packed, const uint3 add_nrows_packed, const uint3 add_nchannels_packed, const uint3 add_nsamples_packed,
        cudaStream_t   stream, const float scale_out = 1.0f) {
    static_assert(!do_add || do_multiply, "fusing add is not supported without multiplying");
    static_assert(!do_scale || !do_multiply, "fusing scale is not supported with multiplying");

    const T     * x   = (const T *) x_t->data;
    const float * mul = mul_t ? (const float *) mul_t->data : nullptr;
    const T_add * add = add_t ? (const T_add *) add_t->data : nullptr;

    // dst is written at row * ncols, i.e. always at a multiple of ncols, so only its base needs checking here
    bool vec = ncols % 4 == 0 && ncols > 0 && ((uintptr_t) dst % (4*sizeof(T))) == 0;
    vec = vec && ggml_cuda_is_aligned(x_t, 4*sizeof(T));
    if constexpr (do_multiply) {
        vec = vec && mul_ncols_packed.z == (uint32_t) ncols
            && ggml_cuda_is_aligned(mul_t, 16);
    }
    if constexpr (do_add) {
        vec = vec && add_ncols_packed.z == (uint32_t) ncols
            && ggml_cuda_is_aligned(add_t, 4*sizeof(T_add));
    }

    const int n4 = ncols / 4;
    if (vec) {
        if (n4 <= 32) {
            RMS_NORM_LAUNCH(32,   1, true);
        } else if (n4 <= 128) {
            RMS_NORM_LAUNCH(128,  1, true);
        } else if (n4 <= 256) {
            RMS_NORM_LAUNCH(256,  1, true);
        } else if (n4 <= 512) {
            RMS_NORM_LAUNCH(512,  1, true);
        } else if (n4 <= 1024) {
            RMS_NORM_LAUNCH(1024, 1, true);
        } else if (n4 <= 4096) {
            RMS_NORM_LAUNCH(1024, 4, true);
        } else {
            RMS_NORM_LAUNCH(1024, 1, false);
        }
    } else if (ncols < 1024) {
        RMS_NORM_LAUNCH(256,  1, false);
    } else {
        RMS_NORM_LAUNCH(1024, 1, false);
    }
}
#undef RMS_NORM_LAUNCH

template <bool do_scale = false, typename T>
static void rms_norm_f32_cuda(
        const ggml_tensor * x_t, T * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps, cudaStream_t stream,
        const float scale_out = 1.0f) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    rms_norm_f32_dispatch</*do_multiply*/false, /*do_add*/false, do_scale>(
        blocks_num, x_t, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps,
        nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0),
        nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0),
        stream, scale_out);
}

template <typename T>
static void rms_norm_mul_f32_cuda(const ggml_tensor * x_t,
                                  const ggml_tensor * mul_t,
                                  const ggml_tensor * add_t,
                                  T                 * dst,
                                  const int      ncols,
                                  const int      nrows,
                                  const int      nchannels,
                                  const int      nsamples,
                                  const int64_t  stride_row,
                                  const int64_t  stride_channel,
                                  const int64_t  stride_sample,
                                  const int64_t  mul_stride_row,
                                  const int64_t  mul_stride_channel,
                                  const int64_t  mul_stride_sample,
                                  const uint32_t mul_ncols,
                                  const uint32_t mul_nrows,
                                  const uint32_t mul_nchannels,
                                  const uint32_t mul_nsamples,
                                  const int64_t  add_stride_row,
                                  const int64_t  add_stride_channel,
                                  const int64_t  add_stride_sample,
                                  const uint32_t add_ncols,
                                  const uint32_t add_nrows,
                                  const uint32_t add_nchannels,
                                  const uint32_t add_nsamples,
                                  const float    eps,
                                  cudaStream_t   stream) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    if (mul_t == nullptr) {
        rms_norm_f32_cuda(x_t, dst, ncols, nrows, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, stream);
        return;
    }
    const uint3 mul_ncols_packed     = init_fastdiv_values(mul_ncols);
    const uint3 mul_nrows_packed     = init_fastdiv_values(mul_nrows);
    const uint3 mul_nchannels_packed = init_fastdiv_values(mul_nchannels);
    const uint3 mul_nsamples_packed  = init_fastdiv_values(mul_nsamples);
    const uint3 zero_packed          = make_uint3(0, 0, 0);

    if (add_t == nullptr) {
        rms_norm_f32_dispatch</*do_multiply*/true, /*do_add*/false, /*do_scale*/false>(
            blocks_num, x_t, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps,
            mul_t, mul_stride_row, mul_stride_channel, mul_stride_sample,
            mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
            nullptr, 0, 0, 0, zero_packed, zero_packed, zero_packed, zero_packed, stream);
    } else {
        const uint3 add_ncols_packed     = init_fastdiv_values(add_ncols);
        const uint3 add_nrows_packed     = init_fastdiv_values(add_nrows);
        const uint3 add_nchannels_packed = init_fastdiv_values(add_nchannels);
        const uint3 add_nsamples_packed  = init_fastdiv_values(add_nsamples);
        // the add operand is F32 or has the type of x (e.g. a BF16 residual)
        if (add_t->type == GGML_TYPE_F32) {
            rms_norm_f32_dispatch</*do_multiply*/true, /*do_add*/true, /*do_scale*/false, float>(
                blocks_num, x_t, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps,
                mul_t, mul_stride_row, mul_stride_channel, mul_stride_sample,
                mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
                add_t, add_stride_row, add_stride_channel, add_stride_sample,
                add_ncols_packed, add_nrows_packed, add_nchannels_packed, add_nsamples_packed, stream);
        } else {
            rms_norm_f32_dispatch</*do_multiply*/true, /*do_add*/true, /*do_scale*/false, T>(
                blocks_num, x_t, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps,
                mul_t, mul_stride_row, mul_stride_channel, mul_stride_sample,
                mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
                add_t, add_stride_row, add_stride_channel, add_stride_sample,
                add_ncols_packed, add_nrows_packed, add_nchannels_packed, add_nsamples_packed, stream);
        }
    }
}

// calls launch with the data of dst as float * or nv_bfloat16 *, the output types of the RMS_NORM kernels
template <typename F>
static void rms_norm_launch_typed(ggml_tensor * dst, const F & launch) {
    if (dst->type == GGML_TYPE_BF16) {
        launch((nv_bfloat16 *) dst->data);
    } else {
        launch((float *) dst->data);
    }
}

// local patch 0017: fused residual add + rms_norm + mul (see apply0017.py)
#include <climits>
template <int block_size, int vpt>
static __global__ void lp0017_add_rms_norm_mul_f32(const float * a, const float * b, float * sum, const float * w,
                                                   float * dst, const int ncols, const float eps) {
    ggml_cuda_pdl_lc();
    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    extern __shared__ float s_sum[];

    ggml_cuda_pdl_sync();

    const int      ncols4 = ncols / 4;
    const int64_t  off4   = (int64_t) row * ncols4;
    const float4 * a4     = (const float4 *) a + off4;
    const float4 * b4     = (const float4 *) b + off4;
    float4 *       sum4   = (float4 *) sum + off4;
    const float4 * w4     = (const float4 *) w;
    float4 *       dst4   = (float4 *) dst + off4;

    float4 xs[vpt];
    float  tmp = 0.0f;

#pragma unroll
    for (int k = 0; k < vpt; k++) {
        const int i = tid + k*block_size;
        if (i < ncols4) {
            const float4 p = a4[i];
            const float4 q = b4[i];
            xs[k] = make_float4(p.x + q.x, p.y + q.y, p.z + q.z, p.w + q.w);
            sum4[i] = xs[k];
            tmp += xs[k].x*xs[k].x + xs[k].y*xs[k].y + xs[k].z*xs[k].z + xs[k].w*xs[k].w;
        }
    }
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
    const float scale = rsqrtf(tmp / ncols + eps);

#pragma unroll
    for (int k = 0; k < vpt; k++) {
        const int i = tid + k*block_size;
        if (i < ncols4) {
            float4 r = make_float4(scale*xs[k].x, scale*xs[k].y, scale*xs[k].z, scale*xs[k].w);
            const float4 m = w4[i];
            r.x *= m.x;
            r.y *= m.y;
            r.z *= m.z;
            r.w *= m.w;
            dst4[i] = r;
        }
    }
}

bool lp0017_add_rms_norm_mul(ggml_backend_cuda_context & ctx, ggml_tensor * add, ggml_tensor * rms, ggml_tensor * mul) {
    if (rms->src[0] != add) {
        return false;
    }
    const ggml_tensor * w = mul->src[0] == rms ? mul->src[1] : (mul->src[1] == rms ? mul->src[0] : nullptr);
    const ggml_tensor * a = add->src[0];
    const ggml_tensor * b = add->src[1];
    if (!w || !a || !b) {
        return false;
    }
    for (const ggml_tensor * t : { a, b, (const ggml_tensor *) add, (const ggml_tensor *) rms, w, (const ggml_tensor *) mul }) {
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) {
            return false;
        }
    }
    if (!ggml_are_same_shape(a, add) || !ggml_are_same_shape(b, add) || !ggml_are_same_shape(mul, add)) {
        return false;
    }
    const int64_t ncols = add->ne[0];
    if (w->ne[0] != ncols || ggml_nrows(w) != 1 || ncols % 4 != 0 || ncols <= 0) {
        return false;
    }
    for (const ggml_tensor * t : { a, b, (const ggml_tensor *) add, w, (const ggml_tensor *) mul }) {
        if (((uintptr_t) t->data & 15) != 0) {
            return false;
        }
    }
    // aliasing: every element is read and then written by the same thread (rows never cross blocks), so an output may be
    // IDENTICAL to an input (in-place residual add) or disjoint from it. The normed output must never touch the sum or w.
    {
        auto lo = [](const ggml_tensor * t) { return (uintptr_t) t->data; };
        auto hi = [](const ggml_tensor * t) { return (uintptr_t) t->data + ggml_nbytes(t); };
        auto disjoint = [&](const ggml_tensor * x, const ggml_tensor * y) { return hi(x) <= lo(y) || hi(y) <= lo(x); };
        auto ok_out_in = [&](const ggml_tensor * o, const ggml_tensor * in) {
            return disjoint(o, in) || (o->data == in->data && ggml_nbytes(o) == ggml_nbytes(in));
        };
        if (!disjoint(mul, add) || !disjoint(mul, w) || !disjoint(add, w) ||
            !ok_out_in(add, a) || !ok_out_in(add, b) || !ok_out_in(mul, a) || !ok_out_in(mul, b)) {
            return false;
        }
    }
    const int64_t nrows = ggml_nrows(add);
    if (nrows <= 0 || nrows > INT_MAX) {
        return false;
    }
    float eps;
    memcpy(&eps, rms->op_params, sizeof(float));

    const float * ad = (const float *) a->data;
    const float * bd = (const float *) b->data;
    float *       sd = (float *) add->data;
    const float * wd = (const float *) w->data;
    float *       dd = (float *) mul->data;
    cudaStream_t stream = ctx.stream();
    const dim3 blocks_num((unsigned) nrows, 1, 1);
    const int  n4 = (int) (ncols / 4);

#define LP0017_LAUNCH(BS, VPT) \
    do { \
        const dim3 block_dims(BS, 1, 1); \
        const ggml_cuda_kernel_launch_params launch_params{ blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float) : 0, stream }; \
        ggml_cuda_kernel_launch(lp0017_add_rms_norm_mul_f32<BS, VPT>, launch_params, ad, bd, sd, wd, dd, (int) ncols, eps); \
    } while (0)
    // same block size / vpt choice as rms_norm_f32_dispatch's vectorised branch
    if (n4 <= 32) {
        LP0017_LAUNCH(32, 1);
    } else if (n4 <= 128) {
        LP0017_LAUNCH(128, 1);
    } else if (n4 <= 256) {
        LP0017_LAUNCH(256, 1);
    } else if (n4 <= 512) {
        LP0017_LAUNCH(512, 1);
    } else if (n4 <= 1024) {
        LP0017_LAUNCH(1024, 1);
    } else if (n4 <= 4096) {
        LP0017_LAUNCH(1024, 4);
    } else {
        return false;
    }
#undef LP0017_LAUNCH
    return true;
}

// local patch 0023 v3: preserve the original RMS block/reduction/multiply order.
// 0023b: sig = true gates with the sigmoid (Qwen4 GDN output norm) exactly as unary.cu op_sigmoid computes it
// 0023d: q8 = true also writes the Q8_1 activation of dst (flat [ncols*rows] layout, as quantize_q8_1 via
// kd_q8_1_quad) for the next MMVQ, which then skips its own quantize_q8_1 launch
template<int ncols, int block_size, bool sig, bool q8>
static __global__ void lp0023_rms_norm_silu_mul_f32(
        const float * x, const float * weight, const float * gate, float * dst, const float eps,
        const int64_t g_ne1, const int64_t g_ne2, const int64_t g_s1, const int64_t g_s2, const int64_t g_s3,
        block_q8_1 * __restrict__ q) {
    static_assert(!q8 || ncols/4 == block_size, "0023d: every thread holds one float4 of the row");
    ggml_cuda_pdl_lc();
    const int64_t row=blockIdx.x;
    // 0023c: gate row offset in float4 units (strides g_s* are float4 counts)
    const int64_t g_i1=row%g_ne1, g_i2=(row/g_ne1)%g_ne2, g_i3=row/(g_ne1*g_ne2);
    const int64_t g_row=g_i1*g_s1+g_i2*g_s2+g_i3*g_s3;
    const int tid=threadIdx.x;
    extern __shared__ float s_sum[];
    ggml_cuda_pdl_sync();
    constexpr int n4=ncols/4;
    float4 xs;
    float tmp=0.0f;
    if (tid<n4) {
        xs=((const float4 *)x)[row*n4+tid];
        tmp += xs.x*xs.x + xs.y*xs.y + xs.z*xs.z + xs.w*xs.w;
    }
    tmp=block_reduce<block_reduce_method::SUM,block_size>(tmp,s_sum);
    const float scale=rsqrtf(tmp/ncols+eps);
    if (tid<n4) {
        float4 r=make_float4(scale*xs.x,scale*xs.y,scale*xs.z,scale*xs.w);
        const float4 m=((const float4 *)weight)[tid];
        r.x*=m.x; r.y*=m.y; r.z*=m.z; r.w*=m.w;
        const float4 g=((const float4 *)gate)[g_row+tid];
        if constexpr (sig) {
            r.x=(1.0f/(1.0f+expf(-g.x)))*r.x;
            r.y=(1.0f/(1.0f+expf(-g.y)))*r.y;
            r.z=(1.0f/(1.0f+expf(-g.z)))*r.z;
            r.w=(1.0f/(1.0f+expf(-g.w)))*r.w;
        } else {
            r.x=ggml_cuda_op_silu_single(g.x)*r.x;
            r.y=ggml_cuda_op_silu_single(g.y)*r.y;
            r.z=ggml_cuda_op_silu_single(g.z)*r.z;
            r.w=ggml_cuda_op_silu_single(g.w)*r.w;
        }
        ((float4 *)dst)[row*n4+tid]=r;
        if constexpr (q8) {
            r.x=kd_opaque(r.x); r.y=kd_opaque(r.y); r.z=kd_opaque(r.z); r.w=kd_opaque(r.w);
            kd_q8_1_quad(r, q, row*ncols + 4*tid);
        }
    }
}

bool lp0023_gdn_gated_norm(ggml_backend_cuda_context & ctx,
        ggml_tensor * rms, ggml_tensor * weighted, ggml_tensor * silu, ggml_tensor * out, void * q) {
    // 0023b: the sigmoid-gated norm too (Qwen4); GGML_CUDA_LP0023_SIG=0 keeps it on the unfused path
    static const bool lp0023_sig=[] {const char *e=getenv("GGML_CUDA_LP0023_SIG");return !e || atoi(e)!=0;}();
    const bool sig=ggml_get_unary_op(silu)==GGML_UNARY_OP_SIGMOID;
    if (ggml_get_unary_op(silu)!=GGML_UNARY_OP_SILU && !(sig && lp0023_sig)) return false;
    const ggml_tensor *x=rms->src[0], *gate=silu->src[0];
    const ggml_tensor *weight=weighted->src[0]==rms ? weighted->src[1] :
        (weighted->src[1]==rms ? weighted->src[0] : nullptr);
    if (!x || !gate || !weight ||
        !((out->src[0]==weighted && out->src[1]==silu)||(out->src[1]==weighted && out->src[0]==silu))) return false;
    for (const ggml_tensor *t : {x,weight,(const ggml_tensor *)rms,(const ggml_tensor *)weighted,
                                (const ggml_tensor *)silu,(const ggml_tensor *)out}) {
        if (t->type!=GGML_TYPE_F32 || !ggml_is_contiguous(t)) return false;
    }
    // 0023c: the gate may be a row-strided view (Qwen4 decode); elements inside a row stay contiguous
    if (gate->type!=GGML_TYPE_F32 || gate->nb[0]!=sizeof(float) ||
        gate->nb[1]%16!=0 || gate->nb[2]%16!=0 || gate->nb[3]%16!=0) return false;
    const int64_t cols=x->ne[0], rows=ggml_nrows(x);
    if (q && cols!=128) return false; // 0023d: the Q8_1 output exists for the 128-column (32-thread) kernel only
    if ((cols!=64 && cols!=96 && cols!=128 && cols!=256 && cols!=512) || rows<1 || rows>256 ||
        weight->ne[0]!=cols || ggml_nrows(weight)!=1) return false;
    for (const ggml_tensor *t : {gate,(const ggml_tensor *)rms,(const ggml_tensor *)weighted,
                                (const ggml_tensor *)silu,(const ggml_tensor *)out}) {
        if (!ggml_are_same_shape(t,x)) return false;
    }
    for (const ggml_tensor *t : {x,gate,weight,(const ggml_tensor *)out}) {
        if (((uintptr_t)t->data & 15)!=0) return false;
    }
    auto disjoint=[](const ggml_tensor *a,const ggml_tensor *b) {
        const uintptr_t a0=(uintptr_t)a->data,b0=(uintptr_t)b->data;
        return a0+ggml_nbytes(a)<=b0 || b0+ggml_nbytes(b)<=a0;
    };
    auto exact_or_disjoint=[&](const ggml_tensor *a,const ggml_tensor *b) {
        return disjoint(a,b)||(a->data==b->data && ggml_nbytes(a)==ggml_nbytes(b));
    };
    if (!disjoint(out,weight)||!exact_or_disjoint(out,x)||
        !(ggml_is_contiguous(gate) ? exact_or_disjoint(out,gate) : disjoint(out,gate))) return false;
    const int64_t g_ne1=gate->ne[1], g_ne2=gate->ne[2];
    const int64_t g_s1=gate->nb[1]/16, g_s2=gate->nb[2]/16, g_s3=gate->nb[3]/16;
    float eps; memcpy(&eps,rms->op_params,sizeof(eps));
    if (!(eps>=0.0f)) return false;
    static const bool trace=[] {const char *e=getenv("GGML_CUDA_LP0023_TRACE");return e && atoi(e)==1;}();
    static thread_local unsigned traces=0;
    if (trace && traces++<16) fprintf(stderr,"LP0023_MATCH device=%d shape=%lld,%lld,%lld,%lld rows=%lld\n",
        ctx.device,(long long)cols,(long long)x->ne[1],(long long)x->ne[2],(long long)x->ne[3],(long long)rows);
#define LP0023_LAUNCH(C,B) do { \
    const ggml_cuda_kernel_launch_params p{dim3((unsigned)rows),dim3(B),B>32?32*sizeof(float):0,ctx.stream()}; \
    if (sig) ggml_cuda_kernel_launch(lp0023_rms_norm_silu_mul_f32<C,B,true,false>,p,(const float *)x->data,(const float *)weight->data,(const float *)gate->data,(float *)out->data,eps,g_ne1,g_ne2,g_s1,g_s2,g_s3,nullptr); else ggml_cuda_kernel_launch(lp0023_rms_norm_silu_mul_f32<C,B,false,false>,p,(const float *)x->data, \
        (const float *)weight->data,(const float *)gate->data,(float *)out->data,eps,g_ne1,g_ne2,g_s1,g_s2,g_s3,nullptr); \
} while (0)
    if (q) {
        const ggml_cuda_kernel_launch_params p{dim3((unsigned)rows),dim3(32),0,ctx.stream()};
        if (sig) ggml_cuda_kernel_launch(lp0023_rms_norm_silu_mul_f32<128,32,true,true>,p,(const float *)x->data,(const float *)weight->data,
            (const float *)gate->data,(float *)out->data,eps,g_ne1,g_ne2,g_s1,g_s2,g_s3,(block_q8_1 *)q);
        else ggml_cuda_kernel_launch(lp0023_rms_norm_silu_mul_f32<128,32,false,true>,p,(const float *)x->data,(const float *)weight->data,
            (const float *)gate->data,(float *)out->data,eps,g_ne1,g_ne2,g_s1,g_s2,g_s3,(block_q8_1 *)q);
        return true;
    }
    switch(cols) {
        case 64: LP0023_LAUNCH(64,32); break;
        case 96: LP0023_LAUNCH(96,32); break;
        case 128: LP0023_LAUNCH(128,32); break;
        case 256: LP0023_LAUNCH(256,128); break;
        case 512: LP0023_LAUNCH(512,128); break;
    }
#undef LP0023_LAUNCH
    return true;
}

static void rms_norm_back_f32_cuda(const float * grad, const float * xf, float * dst, const int ncols, const int nrows, const float eps, cudaStream_t stream) {
    if (ncols < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        rms_norm_back_f32<WARP_SIZE><<<nrows, block_dims, 0, stream>>>(grad, xf, dst, ncols, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        rms_norm_back_f32<1024><<<nrows, block_dims, 0, stream>>>(grad, xf, dst, ncols, eps);
    }
}

static void l2_norm_f32_cuda(
        const float * x, float * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps, cudaStream_t stream) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    if (ncols < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, 0, stream};
        ggml_cuda_kernel_launch(l2_norm_f32<WARP_SIZE>, launch_params, x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream};
        ggml_cuda_kernel_launch(l2_norm_f32<1024>, launch_params, x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps);
    }
}

template <bool has_w, bool has_f>
static void l2_clip_f32_cuda(
        const float * x, const float * w, const float * f, float * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample,
        const int64_t w_stride_row, const int64_t w_stride_channel, const int64_t w_stride_sample,
        const int64_t f_stride_channel, const int64_t f_stride_sample, const float eps, const float scale, const float bias, cudaStream_t stream) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    if (ncols < 1024) {
        const ggml_cuda_kernel_launch_params params(blocks_num, dim3(WARP_SIZE, 1, 1), 0, stream);
        ggml_cuda_kernel_launch(l2_clip_f32<WARP_SIZE, has_w, has_f>, params, x, w, f, dst, ncols, nchannels, nsamples,
                stride_row, stride_channel, stride_sample, w_stride_row, w_stride_channel, w_stride_sample,
                f_stride_channel, f_stride_sample, eps, scale, bias);
    } else {
        const ggml_cuda_kernel_launch_params params(blocks_num, dim3(1024, 1, 1), 32 * sizeof(float), stream);
        ggml_cuda_kernel_launch(l2_clip_f32<1024, has_w, has_f>, params, x, w, f, dst, ncols, nchannels, nsamples,
                stride_row, stride_channel, stride_sample, w_stride_row, w_stride_channel, w_stride_sample,
                f_stride_channel, f_stride_sample, eps, scale, bias);
    }
}

void ggml_cuda_op_l2_clip(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * w, const ggml_tensor * l2_norm,
        const ggml_tensor * scale, const ggml_tensor * f, ggml_tensor * dst) {
    GGML_ASSERT(x->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && x->nb[0] == sizeof(float));
    GGML_ASSERT(ggml_is_contiguous(dst) && ggml_are_same_shape(x, dst));

    GGML_TENSOR_LOCALS(int64_t, ne0, x, ne);
    GGML_TENSOR_LOCALS(size_t,  nb0, x, nb);

    // broadcast dimensions of w and f have a stride of 0
    auto bcast_stride = [](const ggml_tensor * t, int dim) -> int64_t {
        return t->ne[dim] == 1 ? 0 : (int64_t) (t->nb[dim]/sizeof(float));
    };

    const int64_t ws1 = w ? bcast_stride(w, 1) : 0;
    const int64_t ws2 = w ? bcast_stride(w, 2) : 0;
    const int64_t ws3 = w ? bcast_stride(w, 3) : 0;
    const int64_t fs2 = f ? bcast_stride(f, 2) : 0;
    const int64_t fs3 = f ? bcast_stride(f, 3) : 0;

    const float * x_d = (const float *) x->data;
    const float * w_d = w ? (const float *) w->data : nullptr;
    const float * f_d = f ? (const float *) f->data : nullptr;
    float       * d_d = (float *) dst->data;

    const float eps = ggml_get_op_params_f32(l2_norm, 0);
    const float s   = ggml_get_op_params_f32(scale, 0);
    const float b   = ggml_get_op_params_f32(scale, 1);

    const int64_t s01 = nb01/sizeof(float);
    const int64_t s02 = nb02/sizeof(float);
    const int64_t s03 = nb03/sizeof(float);

    cudaStream_t stream = ctx.stream();

    if (w && f) {
        l2_clip_f32_cuda<true,  true >(x_d, w_d, f_d, d_d, ne00, ne01, ne02, ne03, s01, s02, s03, ws1, ws2, ws3, fs2, fs3, eps, s, b, stream);
    } else if (w) {
        l2_clip_f32_cuda<true,  false>(x_d, w_d, f_d, d_d, ne00, ne01, ne02, ne03, s01, s02, s03, ws1, ws2, ws3, fs2, fs3, eps, s, b, stream);
    } else if (f) {
        l2_clip_f32_cuda<false, true >(x_d, w_d, f_d, d_d, ne00, ne01, ne02, ne03, s01, s02, s03, ws1, ws2, ws3, fs2, fs3, eps, s, b, stream);
    } else {
        l2_clip_f32_cuda<false, false>(x_d, w_d, f_d, d_d, ne00, ne01, ne02, ne03, s01, s02, s03, ws1, ws2, ws3, fs2, fs3, eps, s, b, stream);
    }
}

void ggml_cuda_op_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * mul, ggml_tensor * add) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *) src0->data;
    float *             dst_d  = (float *) (add ? add : mul ? mul : dst)->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    if (mul) {
        const ggml_tensor * weight   = mul->src[0] == dst ? mul->src[1] : mul->src[0];
        const float *       weight_d = (const float *) weight->data;
        if (add) {
            const ggml_tensor * bias = add->src[0] == mul ? add->src[1] : add->src[0];
            norm_f32_cuda<true, true>(src0_d, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream, weight_d,
                                      (const float *) bias->data);
        } else {
            norm_f32_cuda<true, false>(src0_d, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream, weight_d);
        }
    } else {
        norm_f32_cuda(src0_d, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream);
    }
}

void ggml_cuda_op_group_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *)src0->data;
    float * dst_d = (float *)dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    int num_groups = dst->op_params[0];

    float eps;
    memcpy(&eps, dst->op_params + 1, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    int group_size = src0->ne[0] * src0->ne[1] * ((src0->ne[2] + num_groups - 1) / num_groups);
    group_norm_f32_cuda(src0_d, dst_d, num_groups * src0->ne[3], eps, group_size, ggml_nelements(src0), stream);
}

void ggml_cuda_op_rms_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_BF16);
    GGML_ASSERT( dst->type == src0->type);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    rms_norm_launch_typed(dst, [&](auto * dst_d) {
        rms_norm_f32_cuda(src0, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream);
    });
}

void ggml_cuda_op_rms_norm_scale_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * scale_tensor) {
    const ggml_tensor * src0   = dst->src[0];
    float *             dst_d  = (float *) scale_tensor->data;
    cudaStream_t        stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(scale_tensor->type == GGML_TYPE_F32);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    float scale;
    memcpy(&scale, (const float *) scale_tensor->op_params + 0, sizeof(float));

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    rms_norm_f32_cuda<true>(src0, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream, scale);
}

void ggml_cuda_op_rms_norm_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * mul_tensor) {
    const ggml_tensor * rms_norm_src = (ggml_tensor *) dst->src[0];
    float eps = 0.0f;

    memcpy(&eps, dst->op_params, sizeof(float));

    const ggml_tensor * mul_src = nullptr;

    if (mul_tensor->src[0] == dst) {
        mul_src = mul_tensor->src[1];
    } else if(mul_tensor->src[1] == dst) {
        mul_src = mul_tensor->src[0];
    } else {
        GGML_ASSERT(false);
    }

    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(rms_norm_src->type == GGML_TYPE_F32 || rms_norm_src->type == GGML_TYPE_BF16);
    GGML_ASSERT(dst->type == rms_norm_src->type);
    GGML_ASSERT(mul_tensor->type == rms_norm_src->type);
    GGML_ASSERT(mul_src->type == GGML_TYPE_F32);
    GGML_ASSERT(eps >= 0.0f);

    const int64_t ne00 = rms_norm_src->ne[0];
    const int64_t ne01 = rms_norm_src->ne[1];
    const int64_t ne02 = rms_norm_src->ne[2];
    const int64_t ne03 = rms_norm_src->ne[3];

    const size_t ts0 = ggml_type_size(rms_norm_src->type);
    GGML_ASSERT(rms_norm_src->nb[0] == ts0);
    const int64_t s01 = rms_norm_src->nb[1] / ts0;
    const int64_t s02 = rms_norm_src->nb[2] / ts0;
    const int64_t s03 = rms_norm_src->nb[3] / ts0;

    const size_t ts_mul = ggml_type_size(mul_src->type);
    GGML_ASSERT(mul_src->nb[0] == ts_mul);
    const int64_t mul_s01 = mul_src->nb[1] / ts_mul;
    const int64_t mul_s02 = mul_src->nb[2] / ts_mul;
    const int64_t mul_s03 = mul_src->nb[3] / ts_mul;

    const int mul_ncols     = mul_src->ne[0];
    const int mul_nrows     = mul_src->ne[1];
    const int mul_nchannels = mul_src->ne[2];
    const int mul_nsamples  = mul_src->ne[3];

    rms_norm_launch_typed(mul_tensor, [&](auto * dst_d) {
        rms_norm_mul_f32_cuda(rms_norm_src, mul_src, nullptr, dst_d,
                              ne00, ne01, ne02, ne03,
                              /*s00*/ s01, s02, s03,
                              /*mul_s00*/ mul_s01, mul_s02, mul_s03,
                              mul_ncols, mul_nrows, mul_nchannels, mul_nsamples,
                              /*add_s00*/ 0, 0, 0,
                              0, 0, 0, 0,
                              eps, stream);
    });
}

void ggml_cuda_op_rms_norm_fused_add(ggml_backend_cuda_context & ctx,
                                     ggml_tensor *               dst,
                                     ggml_tensor *               mul_tensor,
                                     ggml_tensor *               add_tensor) {
    const ggml_tensor * rms_norm_src = (ggml_tensor *) dst->src[0];
    float               eps          = 0.0f;

    memcpy(&eps, dst->op_params, sizeof(float));

    const ggml_tensor * mul_src = nullptr;

    if (mul_tensor->src[0] == dst) {
        mul_src = mul_tensor->src[1];
    } else if (mul_tensor->src[1] == dst) {
        mul_src = mul_tensor->src[0];
    } else {
        GGML_ASSERT(false);
    }

    const ggml_tensor * add_src = nullptr;

    if (add_tensor->src[0] == mul_tensor) {
        add_src = add_tensor->src[1];
    } else if (add_tensor->src[1] == mul_tensor) {
        add_src = add_tensor->src[0];
    } else {
        GGML_ASSERT(false);
    }

    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(rms_norm_src->type == GGML_TYPE_F32 || rms_norm_src->type == GGML_TYPE_BF16);
    GGML_ASSERT(dst->type == rms_norm_src->type);
    GGML_ASSERT(mul_tensor->type == rms_norm_src->type);
    GGML_ASSERT(add_tensor->type == rms_norm_src->type);
    GGML_ASSERT(mul_src->type == GGML_TYPE_F32);
    GGML_ASSERT(add_src->type == GGML_TYPE_F32 || add_src->type == rms_norm_src->type);
    GGML_ASSERT(eps >= 0.0f);

    const int64_t ne00 = rms_norm_src->ne[0];
    const int64_t ne01 = rms_norm_src->ne[1];
    const int64_t ne02 = rms_norm_src->ne[2];
    const int64_t ne03 = rms_norm_src->ne[3];

    const size_t ts0 = ggml_type_size(rms_norm_src->type);
    GGML_ASSERT(rms_norm_src->nb[0] == ts0);
    const int64_t s01 = rms_norm_src->nb[1] / ts0;
    const int64_t s02 = rms_norm_src->nb[2] / ts0;
    const int64_t s03 = rms_norm_src->nb[3] / ts0;

    const size_t ts_mul = ggml_type_size(mul_src->type);
    GGML_ASSERT(mul_src->nb[0] == ts_mul);
    const int64_t mul_s01 = mul_src->nb[1] / ts_mul;
    const int64_t mul_s02 = mul_src->nb[2] / ts_mul;
    const int64_t mul_s03 = mul_src->nb[3] / ts_mul;

    const int mul_ncols     = mul_src->ne[0];
    const int mul_nrows     = mul_src->ne[1];
    const int mul_nchannels = mul_src->ne[2];
    const int mul_nsamples  = mul_src->ne[3];

    const size_t ts_add = ggml_type_size(add_src->type);
    GGML_ASSERT(add_src->nb[0] == ts_add);
    const int64_t add_s01 = add_src->nb[1] / ts_add;
    const int64_t add_s02 = add_src->nb[2] / ts_add;
    const int64_t add_s03 = add_src->nb[3] / ts_add;

    const int add_ncols     = add_src->ne[0];
    const int add_nrows     = add_src->ne[1];
    const int add_nchannels = add_src->ne[2];
    const int add_nsamples  = add_src->ne[3];

    rms_norm_launch_typed(add_tensor, [&](auto * dst_d) {
        rms_norm_mul_f32_cuda(rms_norm_src, mul_src, add_src, dst_d,
                              ne00, ne01, ne02, ne03,
                              /*s00*/ s01, s02, s03,
                              /*mul_s00*/ mul_s01, mul_s02, mul_s03,
                              mul_ncols, mul_nrows, mul_nchannels, mul_nsamples,
                              /*add_s00*/ add_s01, add_s02, add_s03,
                              add_ncols, add_nrows, add_nchannels, add_nsamples,
                              eps, stream);
    });
}

void ggml_cuda_op_rms_norm_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * grad  = dst->src[0]; // gradients
    const ggml_tensor * src0f = dst->src[1]; // src0 from forward pass

    const float * grad_d  = (const float *) grad->data;
    const float * src0f_d = (const float *) src0f->data;
    float       * dst_d   = (float       *) dst->data;

    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous(grad));

    GGML_ASSERT( grad->type == GGML_TYPE_F32);
    GGML_ASSERT(src0f->type == GGML_TYPE_F32);
    GGML_ASSERT(  dst->type == GGML_TYPE_F32);

    const int64_t ne00 = src0f->ne[0];
    const int64_t nrows = ggml_nrows(src0f);

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    rms_norm_back_f32_cuda(grad_d, src0f_d, dst_d, ne00, nrows, eps, stream);
}

void ggml_cuda_op_l2_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *) src0->data;
    float * dst_d = (float *) dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    l2_norm_f32_cuda(src0_d, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream);
}
