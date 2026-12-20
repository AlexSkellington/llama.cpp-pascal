// Alex_C.T (Pascal projector rule, 2026-12-20): 32-value Hadamard rotation of matmul activations.
// Weights rotated offline per 32-value block of K (scripts/pascal/mmprojpad.py --had32) give the same product with
// activations rotated the same way: W x = (W H)(H x), H symmetric orthonormal. The rotation spreads activation outliers
// (GELU output, raw pixels) over the q8_1 block, so the DP4A int8 activations lose much less precision.
// Fragment included by ggml-cuda.cu.
#pragma once

// one warp per 32-value block: in-register FWHT with lane shuffles, scaled by 1/sqrt(32)
static __global__ void alexct_had32_f32(const float * __restrict__ x, float * __restrict__ y, const int64_t n_blocks) {
    const int64_t b = (int64_t) blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (b >= n_blocks) {
        return; // b is uniform per warp, so the shuffles below stay full-warp
    }
    const int lane = threadIdx.x % 32;
    float v = x[b * 32 + lane];
#pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        const float o = __shfl_xor_sync(0xffffffff, v, s, 32);
        v = (lane & s) ? o - v : v + o;
    }
    y[b * 32 + lane] = v * 0.17677669529663687f;
}

static void alexct_had32_f32_cuda(const float * x, float * y, const int64_t n_blocks, cudaStream_t stream) {
    const int warps = 8;
    const int64_t grid = (n_blocks + warps - 1) / warps;
    alexct_had32_f32<<<(unsigned) grid, warps * 32, 0, stream>>>(x, y, n_blocks);
}
