// f32-exact (Alex_C.T): checks the single precision arithmetic of the sampler (alex-c-t-f32-exact.cuh) against 64-bit arithmetic.
// exp: every float from -104 to 88; sums, products and quotients: 2^28 random pairs. Exits with 1 when a limit is missed.
//
// build: nvcc -O3 -use_fast_math -std=c++17 -arch=sm_61 -I ggml/src/ggml-cuda/pascal/sampling tests/pascal/sampling/f32-exact.cu
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include "alex-c-t-f32-exact.cuh"

static __device__ float rd(double x) { return __double2float_rn(x); }
static __device__ uint32_t rng(uint64_t & s) { s = s*6364136223846793005ull + 1442695040888963407ull; return (uint32_t) (s >> 32); }
// a float with a random mantissa and an exponent from -20 to 20
static __device__ float rf(uint64_t & s) { const uint32_t r = rng(s); return __int_as_float((r & 0x807fffffu) | ((107u + rng(s) % 41u) << 23)); }

// n: how many differ, w: the largest relative error of a pair, in units of 2^-40
static __global__ void k_exp(uint32_t from, uint32_t count, uint32_t sign, unsigned long long * n, uint32_t * w) {
    unsigned long long d = 0;
    double worst = 0;
    for (uint64_t i = blockIdx.x*(uint64_t) blockDim.x + threadIdx.x; i < count; i += (uint64_t) gridDim.x*blockDim.x) {
        const float x = __int_as_float((from + (uint32_t) i) | sign);
        const double e = exp((double) x);
        const Alex_C_T_f2 y = f2_exp(x, 0.0f);
        if (x <= -87.3f) { d += y.h != 0.0f || y.l != 0.0f; continue; }
        d += y.h != rd(e);
        if (x > -58.0f) { worst = fmax(worst, fabs(((double) y.h + (double) y.l)/e - 1.0)); }   // below, the low part is under 2^-126
    }
    atomicAdd(n, d);
    atomicMax(w, (uint32_t) fmin(worst*1099511627776.0, 4e9));
}

static __global__ void k_ops(unsigned long long * n, uint32_t * w) {
    unsigned long long d[4] = { 0, 0, 0, 0 };
    double worst = 0;
    uint64_t s = (blockIdx.x*(uint64_t) blockDim.x + threadIdx.x)*0x9E3779B97F4A7C15ull + 1;
    for (int i = 0; i < 4096; ++i) {
        const float a = rf(s), b = rf(s);
        d[0] += r_add(a, b) != rd(__dadd_rn(a, b));
        d[1] += r_mul(a, b) != rd(__dmul_rn(a, b));
        d[2] += r_div(a, b) != rd(__ddiv_rn(a, b));
        const Alex_C_T_f2 u = f2_norm(fabsf(a), fabsf(a)*2e-8f), v = f2_norm(fabsf(b), fabsf(b)*-1.7e-8f);
        const double ud = (double) u.h + u.l, vd = (double) v.h + v.l;
        d[3] += f2_div(a, v) != rd(__ddiv_rn(a, vd));
        const Alex_C_T_f2 p = f2_add(u, v), q = f2_mul(u, v);
        worst = fmax(worst, fmax(fabs(((double) p.h + p.l)/(ud + vd) - 1.0), fabs(((double) q.h + q.l)/(ud*vd) - 1.0)));
    }
    for (int i = 0; i < 4; ++i) { atomicAdd(n + i, d[i]); }
    atomicMax(w, (uint32_t) fmin(worst*1099511627776.0, 4e9));
}

int main() {
    unsigned long long * n;
    uint32_t * w;
    cudaMallocManaged(&n, 6*sizeof(*n));
    cudaMallocManaged(&w, 3*sizeof(*w));
    for (int i = 0; i < 6; ++i) { n[i] = 0; w[i/2] = 0; }
    const uint32_t neg = 0x42d00000u + 1, pos = 0x42b00000u + 1;   // 104, 88
    k_exp<<<2048, 256>>>(0, neg, 0x80000000u, n, w);
    k_exp<<<2048, 256>>>(0, pos, 0, n + 1, w + 1);
    k_ops<<<256, 256>>>(n + 2, w + 2);
    cudaDeviceSynchronize();
    if (cudaGetLastError() != cudaSuccess) { printf("CUDA error\n"); return 1; }
    printf("exp, negative: %llu of %u differ, pair error %.3f x 2^-40\n", n[0], neg, (double) w[0]);
    printf("exp, positive: %llu of %u differ, pair error %.3f x 2^-40\n", n[1], pos, (double) w[1]);
    printf("of 268435456 each: add %llu, mul %llu, div %llu, div by a pair %llu differ, pair error %.3f x 2^-40\n", n[2], n[3], n[4], n[5], (double) w[2]);
    // two floats in a million may round the other way (the 64-bit result lies next to the middle of two floats)
    const bool ok = n[0] < neg/500000 && n[1] < pos/500000 && n[2] + n[3] + n[4] == 0 && n[5] < 268 && w[0] < 16 && w[1] < 16 && w[2] < 4;
    printf(ok ? "PASSED\n" : "FAILED\n");
    return ok ? 0 : 1;
}
