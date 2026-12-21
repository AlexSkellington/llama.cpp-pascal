// 0158: quantize_f32_iq4_nl_block with one warp per block.
// Alex_C.T Pascal fork, D5 category "fusion". Fragment of ggml/src/ggml-cuda/cpy-utils.cuh: included there at its old position (it uses the definitions above that point), not a standalone header. Moved verbatim; docs/backend/pascal/fusion.md.
// local patch 0158: quantize_f32_iq4_nl_block with one warp per block. Lane j passes x[j]; every lane of the warp must
// call this (shuffles). kv = kvalues_iq4nl copied to shared memory. Same operations in the same order as the scalar
// function (first strict maximum of |x|, per-pair terms, serial j-order sums), so the output bytes are identical.
static __device__ __forceinline__ void lp0158_quantize_iq4_nl_warp(const float v, block_iq4_nl * __restrict__ y,
                                                                    const int8_t * kv, const int lane) {
    // scalar: if (amax < fabsf(v)) { amax = fabsf(v); vmax = v; } from amax = 0 -> first index of the largest |x| > 0
    const float a  = fabsf(v);
    const bool  ok = 0.0f < a;
    float ba = ok ? a : 0.0f;
    int   bj = ok ? lane : WARP_SIZE;
#pragma unroll
    for (int off = WARP_SIZE/2; off > 0; off >>= 1) {
        const float oa = __shfl_xor_sync(0xffffffff, ba, off, WARP_SIZE);
        const int   oj = __shfl_xor_sync(0xffffffff, bj, off, WARP_SIZE);
        if (oa > ba || (oa == ba && oj < bj)) {
            ba = oa;
            bj = oj;
        }
    }
    const float vsel = __shfl_sync(0xffffffff, v, bj & (WARP_SIZE - 1), WARP_SIZE);
    const float vmax = bj < WARP_SIZE ? vsel : 0.0f;

    const float d  = vmax / kv[0];
    const float id = d ? 1.0f/d : 0.0f;

    const float xh = __shfl_down_sync(0xffffffff, v, QK4_NL/2, WARP_SIZE); // lane j < 16: x[16 + j]
    float tqx = 0.0f;
    float tq2 = 0.0f;
    if (lane < QK4_NL/2) {
        const float x0 = v *id;
        const float x1 = xh*id;
        const uint8_t xi0 = best_index_int8(16, kv, x0);
        const uint8_t xi1 = best_index_int8(16, kv, x1);
        y->qs[lane] = xi0 | (xi1 << 4);
        const float v0 = kv[xi0];
        const float v1 = kv[xi1];
        const float w0 = v *v;
        const float w1 = xh*xh;
        tqx = w0*v0*v + w1*v1*xh;
        tq2 = w0*v0*v0 + w1*v1*v1;
    }
    float sumqx = 0, sumq2 = 0;
#pragma unroll
    for (int j = 0; j < QK4_NL/2; ++j) {
        sumqx += __shfl_sync(0xffffffff, tqx, j, WARP_SIZE);
        sumq2 += __shfl_sync(0xffffffff, tq2, j, WARP_SIZE);
    }
    if (lane == 0) {
        y->d = sumq2 > 0 ? sumqx/sumq2 : d;
    }
}

