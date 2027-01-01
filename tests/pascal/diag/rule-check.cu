// Small kernels with a known verdict for scripts/pascal/rule_check.py --selftest (Alex_C.T).
// The name starts with the verdict: ok, or the kind of break. One KERNEL per line, the script counts them.
#include <cstdio>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#define KERNEL(name, T, U) extern "C" __global__ void name(T * a, const U * b, const long s)
#define I threadIdx.x

KERNEL(ok_fp32, float, float)            { a[I] = a[I]*b[I] + expf(b[I + 1])/sqrtf(b[I + 2]); }
KERNEL(ok_int32_mad, int, int)           { a[I] = a[I]*b[I] + b[I + 1]; }
KERNEL(ok_int32_div, int, int)           { a[I] = a[I]/b[I]; }
KERNEL(ok_dp4a, int, int)                { int r; asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a[I]), "r"(b[I]), "r"(b[I + 1])); a[I] = r; }
KERNEL(ok_dp2a, int, int)                { int r; asm("dp2a.lo.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a[I]), "r"(b[I]), "r"(b[I + 1])); a[I] = r; }
KERNEL(ok_address_64bit, float, float)   { a[I*s] = b[I*s + s]; }
KERNEL(ok_index_div_64bit, float, float) { a[I] = b[(I*s)/b[0] > 1.0f ? s/(I + 1) : s%(I + 3)]; }
KERNEL(ok_copy_64bit, double, double)    { a[I] = b[I]; }
KERNEL(ok_fp16_load, float, __half)      { a[I] = __half2float(b[I])*2.0f; }
KERNEL(ok_fp16_store, __half, float)     { a[I] = __float2half(b[I]*b[I + 1]); }
KERNEL(ok_bf16, __nv_bfloat16, __nv_bfloat16) { a[I] = __float2bfloat16(__bfloat162float(b[I])*3.0f); }
KERNEL(ok_atomic_fp32, float, float)     { atomicAdd(a, b[I]); }
KERNEL(ok_trap_stub, float, float)       { printf("no device code %ld\n", s); __trap(); }

KERNEL(fp64_mad, double, double)         { a[I] = a[I]*b[I] + 1.0; }
KERNEL(fp64_literal, float, float)       { a[I] = (float) (b[I]*0.1); }
KERNEL(fp64_div, double, double)         { a[I] = a[I]/b[I]; }
KERNEL(fp64_max, double, double)         { a[I] = fmax(a[I], b[I]); }
KERNEL(fp64_compare, int, double)        { a[I] = b[I] > b[I + 1]; }
KERNEL(fp64_from_int, double, int)       { a[I] = b[I]; }
KERNEL(fp64_atomic, double, double)      { atomicAdd(a, b[I]); }
KERNEL(fp16_add, __half, __half)         { a[I] = a[I] + b[I]; }
KERNEL(fp16_mad2, __half2, __half2)      { a[I] = __hfma2(a[I], b[I], b[I + 1]); }
KERNEL(fp16_compare, int, __half)        { a[I] = b[I] > b[I + 1]; }
KERNEL(video_mad, int, int)              { int r; asm("vmad.s32.s32.s32 %0, %1.h0, %2.h1, %3;" : "=r"(r) : "r"(a[I]), "r"(b[I]), "r"(b[I + 1])); a[I] = r; }
KERNEL(spill_local, float, float)        { float t[8]; t[s & 7] = b[I]; a[I] = t[(I + s) & 7]; }
