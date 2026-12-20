// kt-prefill: GGML_PREC_Q8_KTPHC tile write-back.
// Alex_C.T Pascal fork, D5 category "hc". Fragment of ggml/src/ggml-cuda/mmq.cuh: included there at its old position (it uses the definitions above that point), not a standalone header. Moved verbatim; docs/backend/pascal/hc.md.
// local patch kt-prefill r3: write-back of a GGML_PREC_Q8_KTPHC tile (I = 64, 16 elements x 4 hc streams per column).
// Lane l < 16 holds streams 0 and 2 of element l, lane l + 16 streams 1 and 3. The matmul values are written as by
// ggml_cuda_mmq_write_back_dp4a when glu_op == SWIGLU (someone else reads them), then lane l < 16 computes
// DSV4_HC_PRE (gated) of its element with the expressions of kd_hc_pre_f32 / dsv4_hc_pre_f32 (streams in order 0..3).
// x_scale = hc_pre's x (contiguous [n, 4, ncols]), gate_scale = its dst (contiguous [n, ncols]), glu_limit = its scale.
template <ggml_type type, int J, bool fallback, ggml_prec prec_src1> static __device__ __forceinline__ void ktp_mmq_write_back_hc_pre(
        const float * __restrict__ sum, const int32_t * __restrict__ ids_dst, float * __restrict__ dst,
        const float * __restrict__ y_scale, const int stride, const int i_max, const int j_sup,
        const ggml_glu_op glu_op, const float glu_limit, const float * __restrict__ x_scale, const float * __restrict__ gate_scale) {
    GGML_UNUSED_VARS(y_scale, i_max);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = ggml_cuda_mmq_get_nthreads(type, J, fallback, prec_src1) / warp_size;
    constexpr int I         = ggml_cuda_mmq_get_I(type, J, fallback, prec_src1);
    if constexpr (I != 2*warp_size || fallback || type != GGML_TYPE_Q6_K) {
        GGML_UNUSED_VARS(sum, ids_dst, dst, stride, j_sup, glu_op, glu_limit, x_scale, gate_scale);
        NO_DEVICE_CODE;
    } else {
        constexpr int R = I/4;
        const int it   = blockIdx.y;
        const int jt   = blockIdx.x;
        const int n    = stride/4;
        const int lane = threadIdx.x;
        const int c0   = lane / R;          // stream of sum[.. + 0]; sum[.. + 1] holds stream c0 + 2
        const int e    = it*R + lane % R;
        float       * gate  = dst - it*I;   // dst points at row it*I of the tile's first column
        float       * mixed = (float *) gate_scale;
        const bool write_gate = glu_op == GGML_GLU_OP_SWIGLU;
        const float hc_scale  = glu_limit;
#pragma unroll
        for (int j0 = 0; j0 < J; j0 += nwarps) {
            const int j = j0 + threadIdx.y;
            if (j >= j_sup) {
                return;
            }
            const float g0 = sum[(j0/nwarps) * (I/warp_size) + 0];
            const float g1 = sum[(j0/nwarps) * (I/warp_size) + 1];
            if (write_gate) {
                gate[ids_dst[j]*stride + c0*n + e]       = g0;
                gate[ids_dst[j]*stride + (c0 + 2)*n + e] = g1;
            }
            const float p0 = __shfl_xor_sync(0xFFFFFFFF, g0, R, warp_size);
            const float p1 = __shfl_xor_sync(0xFFFFFFFF, g1, R, warp_size);
            if (lane < R) {
                const int64_t t  = (int64_t) jt*J + ids_dst[j];
                const float * xt = x_scale + t*stride;
                const float w[4] = {g0, p0, g1, p1};
                float s = 0.0f;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const float xv = xt[c*n + e];
                    const float wv = 1.0f / (1.0f + expf(-w[c]));
                    s += xv * wv;
                }
                mixed[t*n + e] = hc_scale * s;
            }
        }
    }
}

