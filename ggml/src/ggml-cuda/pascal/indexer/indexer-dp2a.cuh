
#pragma once

// One thread scores one key. Stage the queries once per CTA, in groups of 32
// with FP32 scales and pairs of signed INT16 values ready for DP2A.
template <typename K>
static __global__ void lp0252_indexer_rows(
        const float * __restrict__ Q, const char * __restrict__ K_rows, const float * __restrict__ W,
        const half * __restrict__ M, float * __restrict__ dst, const int32_t * __restrict__ R,
        int n_batch, int n_kv, size_t nb1, size_t nbq1, size_t nbq2, size_t nbk2, size_t nbw1, size_t nbm1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    constexpr int heads = 4;
    constexpr int q_blocks = 4;
    constexpr int q_block_size = 32;
    constexpr int pairs = q_block_size / 2;
    constexpr int max_queries = 4 * heads * q_blocks;
    __shared__ int query[max_queries][pairs];
    __shared__ float scale[max_queries];

    const int lane = threadIdx.x % WARP_SIZE;
    for (int i = threadIdx.x / WARP_SIZE; i < n_batch * heads * q_blocks; i += blockDim.x / WARP_SIZE) {
        const int t = i / (heads * q_blocks);
        const int h = i / q_blocks % heads;
        const int b = i % q_blocks;
        const float * q = (const float *) ((const char *) Q + t*nbq2 + h*nbq1);
        const float x = q[b*q_block_size + lane];
        float amax = fabsf(x);
#pragma unroll
        for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, offset));
        }
        const float d = amax / 32767.0f;
        const int v = d > 0.0f ? max(-32767, min(32767, __float2int_rn(x / d))) : 0;
        const int partner = __shfl_xor_sync(0xffffffff, v, 1);
        if (lane % 2 == 0) {
            query[i][lane / 2] = int(uint32_t(uint16_t(v)) | (uint32_t(uint16_t(partner)) << 16));
        }
        if (lane == 0) {
            scale[i] = d;
        }
    }
    __syncthreads();

    const int key = blockIdx.x*blockDim.x + threadIdx.x;
    if (key >= n_kv) {
        return;
    }
    const int row = R == nullptr ? key : R[key];
    const K * kb = (const K *) (K_rows + int64_t(row)*nbk2);
    for (int t = 0; t < n_batch; ++t) {
        float * out = (float *) ((char *) dst + t*nb1);
        const float mask = __half2float(((const half *) ((const char *) M + t*nbm1))[key]);
        if (row < 0 || mask == -INFINITY) {
            out[key] = -INFINITY;
            continue;
        }
        float sum[heads] = {};
        for (int b = 0; b < q_blocks; ++b) {
            const float dk = __half2float(kb[b].d);
            int dot[heads] = {};
#pragma unroll
            for (int j = 0; j < pairs; j += 2) {
                uint32_t w = 0;
                if constexpr (std::is_same_v<K, block_iq4_nl>) {
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const int e = 2*j + k;
                        const unsigned shift = e < 16 ? 0 : 4;
                        const auto value = uint8_t(kvalues_iq4nl[(kb[b].qs[e % 16] >> shift) & 15]);
                        w |= uint32_t(value) << (8*k);
                    }
                } else {
                    // Q8_0 blocks are halfword-aligned, including the payload after the scale.
                    const auto * q = (const uint16_t *) (kb[b].qs + 2*j);
                    w = uint32_t(__ldg(q)) | (uint32_t(__ldg(q + 1)) << 16);
                }
#pragma unroll
                for (int h = 0; h < heads; ++h) {
                    const int i = (t*heads + h)*q_blocks + b;
                    dot[h] = __dp2a_lo(query[i][j], int(w), dot[h]);
                    dot[h] = __dp2a_hi(query[i][j+1], int(w), dot[h]);
                }
            }
#pragma unroll
            for (int h = 0; h < heads; ++h) {
                const int i = (t*heads + h)*q_blocks + b;
                sum[h] += float(dot[h]) * (scale[i] * dk);
            }
        }
        const float * weight = (const float *) ((const char *) W + t*nbw1);
        float score = 0.0f;
#pragma unroll
        for (int h = 0; h < heads; ++h) {
            score += fmaxf(sum[h], 0.0f) * weight[h];
        }
        out[key] = score + mask;
    }
#else
    NO_DEVICE_CODE;
#endif
}
