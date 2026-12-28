// convert-exact (Alex_C.T): checks the FP32 and INT32 conversions of sm_61 (alex-c-t-convert.cuh) against the ones they replace,
// for every input: FP8 for all 2^32 floats, Q8_0 times F16 scale for all 2^24 pairs, 1/n for n up to 2^24 (pool2d).
// Runs in seconds. Exits with 1 when one result differs.
//
// build: nvcc -O3 -use_fast_math -std=c++17 -arch=sm_61 -I ggml/src/ggml-cuda/pascal tests/pascal/diag/convert-exact.cu
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include "alex-c-t-convert.cuh"

// n[0]: how many differ, n[1]: how many were checked, first: the smallest input that differs
template <typename F>
static __device__ void scan(uint64_t count, unsigned long long * n, unsigned long long * first, F same) {
    unsigned long long bad = 0, all = 0, at = ~0ull;
    for (uint64_t i = blockIdx.x*(uint64_t) blockDim.x + threadIdx.x; i < count; i += (uint64_t) gridDim.x*blockDim.x) {
        ++all;
        if (!same((uint32_t) i)) { ++bad; at = i < at ? i : at; }
    }
    atomicAdd(n, bad);
    atomicAdd(n + 1, all);
    atomicMin(first, at);
}

static __global__ void k_fp8(unsigned long long * n, unsigned long long * first) {
    scan(1ull << 32, n, first, [](uint32_t i) {
        const float x = __uint_as_float(i);
        return Alex_C_T_fp32_to_f8_e4m3(x) == __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
    });
}

static __global__ void k_q8_0(unsigned long long * n, unsigned long long * first) {
    scan(1ull << 24, n, first, [](uint32_t i) {
        const unsigned short bits = i >> 8;
        half d;
        memcpy(&d, &bits, sizeof(d));
        const int8_t q = (int8_t) (i & 0xFFu);
        const half a = Alex_C_T_mul_i8_f16(q, d), b = __hmul(__int2half_rn(q), d);
        unsigned short ab, bb;
        memcpy(&ab, &a, sizeof(ab));
        memcpy(&bb, &b, sizeof(bb));
        return ab == bb || ((ab & 0x7FFFu) > 0x7C00u && (bb & 0x7FFFu) > 0x7C00u);   // any NaN is a NaN
    });
}

static __global__ void k_rcp(unsigned long long * n, unsigned long long * first) {
    scan(1ull << 24, n, first, [](uint32_t i) { return __frcp_rn((float) (int) (i + 1)) == __double2float_rn(1.0/(int) (i + 1)); });
}

int main() {
    unsigned long long * n;
    if (cudaMallocManaged(&n, 9*sizeof(*n)) != cudaSuccess) { printf("no CUDA device\n"); return 1; }
    for (int i = 0; i < 9; ++i) { n[i] = i < 6 ? 0 : ~0ull; }
    k_fp8 <<<4096, 256>>>(n + 0, n + 6);
    k_q8_0<<<4096, 256>>>(n + 2, n + 7);
    k_rcp <<<4096, 256>>>(n + 4, n + 8);
    cudaDeviceSynchronize();
    if (cudaGetLastError() != cudaSuccess) { printf("CUDA error\n"); return 1; }
    const char * name[3] = { "FP32 to FP8", "Q8_0 to F16", "1/n" };
    const unsigned long long want[3] = { 1ull << 32, 1ull << 24, 1ull << 24 };
    bool ok = true;
    for (int i = 0; i < 3; ++i) {
        printf("%s: %llu of %llu differ", name[i], n[2*i], n[2*i + 1]);
        if (n[2*i]) { printf(", the first at 0x%08llx", n[6 + i]); }
        printf("\n");
        ok = ok && n[2*i] == 0 && n[2*i + 1] == want[i];
    }
    printf(ok ? "PASSED\n" : "FAILED\n");
    return ok ? 0 : 1;
}
