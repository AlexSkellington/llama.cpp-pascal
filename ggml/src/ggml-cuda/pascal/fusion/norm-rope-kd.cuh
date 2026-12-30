// RMS_NORM -> MUL -> ROPE [-> VIEW -> SET_ROWS | -> CPY] in one launch on sm_61, with the results of the single kernels.
// Alex_C.T Pascal fork, category "fusion". Fragment of ggml-cuda/rope.cu, not a standalone header; docs/backend/pascal/fusion.md.

// rms_norm_mul_rope with the sum of squares of rms_norm_f32: 4 neighbours per thread, blocks as in rms_norm_f32_dispatch
template <int block_size, bool has_ff, typename D>
static __global__ void Alex_C_T_norm_rope_k(const float * x, D * dst, const int ncols, const int nchannels, const int nsamples,
        const int64_t s01, const int64_t s02, const int64_t s03, const int64_t s1, const int64_t s2, const int64_t s3, const float eps,
        const float * mul, const int n_dims, const int32_t * pos, const float freq_scale, const float ext_factor, const float attn_factor,
        const rope_corr_dims corr_dims, const float theta_scale, const float * freq_factors, const mrope_sections sections,
        const int64_t * row_indices, const int set_rows_stride, const bool is_neox, const bool is_mrope, const bool is_imrope) {
    const int row     = blockIdx.x;
    const int channel = blockIdx.y;
    const int sample  = blockIdx.z;
    const int tid     = threadIdx.x;

    __shared__ float s_sum[WARP_SIZE];

    const float * xc = x + sample*s03 + channel*s02 + row*s01;

    float sum = 0.0f;
    if (tid < ncols/4) {
        const float4 v = ((const float4 *) xc)[tid];
        sum = v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
    }
    sum = block_reduce<block_reduce_method::SUM, block_size>(sum, s_sum);
    const float scale = rsqrtf(sum/ncols + eps);

    D * dstc = dst + (set_rows_stride != 0 ? row*s1 + row_indices[channel]*set_rows_stride : sample*s3 + channel*s2 + row*s1);

    for (int i0 = 2*tid; i0 < ncols; i0 += 2*block_size) {
        const bool split = (is_neox || is_mrope) && i0 < n_dims;
        const int  ix0   = split ? i0/2 : i0;
        const int  ix1   = split ? i0/2 + n_dims/2 : i0 + 1;

        const float x0 = scale*xc[ix0]*mul[ix0];
        const float x1 = scale*xc[ix1]*mul[ix1];
        if (i0 >= n_dims) {
            dstc[ix0] = ggml_cuda_cast<D>(x0);
            dstc[ix1] = ggml_cuda_cast<D>(x1);
            continue;
        }

        const int   pos_idx     = is_mrope ? rope_mrope_pos_idx(i0, channel, nchannels, sections, is_imrope) : channel;
        const float theta_base  = pos[pos_idx]*powf(theta_scale, i0/2.0f);
        const float freq_factor = has_ff ? freq_factors[i0/2] : 1.0f;

        float cos_theta;
        float sin_theta;
        rope_yarn<true>(theta_base/freq_factor, freq_scale, corr_dims, i0, ext_factor, attn_factor, cos_theta, sin_theta);

        // the compiler contracts the rope kernels to these two steps
        dstc[ix0] = ggml_cuda_cast<D>(__fmaf_rn(x0, cos_theta, -__fmul_rn(x1, sin_theta)));
        dstc[ix1] = ggml_cuda_cast<D>(__fmaf_rn(x0, sin_theta,  __fmul_rn(x1, cos_theta)));
    }
}

bool Alex_C_T_norm_rope(ggml_backend_cuda_context & ctx, ggml_tensor * rms_norm, ggml_tensor * mul, ggml_tensor * rope, ggml_tensor * out) {
    const ggml_tensor * x    = rms_norm->src[0];
    const ggml_tensor * w    = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];
    const ggml_tensor * dst  = out ? out : rope;
    const int           ncols = (int) x->ne[0];

    // only what the vector path of rms_norm_f32 takes with one float4 per thread
    if (x->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 || rope->type != GGML_TYPE_F32 || (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_F16) ||
            ncols % 4 != 0 || ncols > 2048 || !ggml_is_vector(w) || w->ne[0] != ncols || !ggml_cuda_is_aligned(x, 16) ||
            !ggml_cuda_is_aligned(w, 16) || (uintptr_t) mul->data % 16 != 0 || x->ne[2] > UINT16_MAX || x->ne[3] > UINT16_MAX) {
        return false;
    }

    const int32_t * op = (const int32_t *) rope->op_params;
    const int n_dims     = op[1];
    const int mode       = op[2];
    const int n_ctx_orig = op[4];
    float f[6]; // freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow
    memcpy(f, op + 5, sizeof(f));
    mrope_sections sections;
    memcpy(&sections.v, op + 11, sizeof(sections.v));
    rope_corr_dims corr_dims;
    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, f[0], f[4], f[5], ggml_rope_get_truncate(rope), corr_dims.v);

    const float   eps  = ggml_get_op_params_f32(rms_norm, 0);
    const float * ff   = rope->src[2] ? (const float *) rope->src[2]->data : nullptr;
    const bool    rows = out != nullptr && out->op == GGML_OP_SET_ROWS;
    const dim3    blocks(x->ne[1], x->ne[2], x->ne[3]);

    auto launch = [&](auto bs_tag, auto * dst_d) {
        using D = std::remove_pointer_t<decltype(dst_d)>;
        constexpr int bs = decltype(bs_tag)::value;
        const auto kernel = ff ? Alex_C_T_norm_rope_k<bs, true, D> : Alex_C_T_norm_rope_k<bs, false, D>;
        kernel<<<blocks, bs, 0, ctx.stream()>>>((const float *) x->data, dst_d, ncols, (int) x->ne[2], (int) x->ne[3],
            (int64_t) (x->nb[1]/4), (int64_t) (x->nb[2]/4), (int64_t) (x->nb[3]/4),
            (int64_t) (rope->nb[1]/4), (int64_t) (rope->nb[2]/4), (int64_t) (rope->nb[3]/4), eps, (const float *) w->data,
            n_dims, (const int32_t *) rope->src[1]->data, f[1], f[2], f[3], corr_dims, powf(f[0], -2.0f/n_dims), ff, sections,
            rows ? (const int64_t *) out->src[1]->data : nullptr, rows ? (int) (out->nb[1]/ggml_type_size(out->type)) : 0,
            (mode & GGML_ROPE_TYPE_NEOX) != 0, (mode & GGML_ROPE_TYPE_MROPE) != 0, mode == GGML_ROPE_TYPE_IMROPE);
    };
    auto launch_type = [&](auto bs_tag) {
        if (dst->type == GGML_TYPE_F16) {
            launch(bs_tag, (half *) dst->data);
        } else {
            launch(bs_tag, (float *) dst->data);
        }
    };
    if (ncols <= 128) {
        launch_type(std::integral_constant<int, 32>{});
    } else if (ncols <= 512) {
        launch_type(std::integral_constant<int, 128>{});
    } else if (ncols <= 1024) {
        launch_type(std::integral_constant<int, 256>{});
    } else {
        launch_type(std::integral_constant<int, 512>{});
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}
