// Direct-P2P all-reduce for two GPUs (local patches 0029, 0077, 0077b, 0081, 0091, 0165, 0199), Alex_C.T Pascal fork,
// D5 category "allreduce". Moved verbatim from ggml-cuda.cu; see docs/backend/pascal/allreduce.md.
#include "p2p-allreduce.cuh"
#include "alex-c-t-ar-grid.h"
#include <string_view>

#include "ggml-backend-impl.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <mutex>

std::atomic<int> lp0077_moe_seen{0};

// ---------------------------------------------------------------------------
// local patch 0029: one-shot direct-P2P all-reduce for small FP32 tensors on 2 GPUs.
// ---------------------------------------------------------------------------
#define LP0029_MAX_BLOCKS 32

// local patch 0199: the direct-P2P all-reduces (0029, 0077) wait for the peer's flag inside a kernel. That wait had no limit: if
// the peer's kernel never runs, both GPUs spin at 100 % forever and the process cannot even be stopped cleanly. After
// LP0199_CYCLES the block that waited writes what it waited for to host memory and every later wait gives up at once, so both
// streams drain; the sums are wrong from there on, so lp0199_check() ends the process at the next synchronize, before any
// result is used. The wait itself is unchanged until then (a plain spin for the first 4096 polls, then the same spin with a clock).
// GGML_CUDA_LP0199=0 restores the unlimited wait. GGML_CUDA_LP0199_TEST=N leaves out the second GPU's kernel of the N-th
// all-reduce, to prove that the limit works.
#define LP0199_CYCLES 30000000000LL   // about 16 s at 1.9 GHz
#define LP0199_WORDS  6               // [0] set = given up, then kind, block, wanted, seen, elements
static unsigned int * lp0199_err = nullptr;   // pinned host memory, mapped on every device; nullptr = no limit

static void lp0199_init() {
    static std::once_flag once;
    std::call_once(once, [] {
        const char * e = getenv("GGML_CUDA_LP0199");
        if (!PASCAL_ON("0199", !(e && atoi(e) == 0))) {
            return;
        }
        void * ptr = nullptr;
        if (cudaHostAlloc(&ptr, LP0199_WORDS * sizeof(unsigned int), cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess) {
            (void) cudaGetLastError();
            GGML_LOG_WARN("LP0199: no pinned memory, the P2P all-reduce waits without a limit\n");
            return;
        }
        memset(ptr, 0, LP0199_WORDS * sizeof(unsigned int));
        lp0199_err = (unsigned int *) ptr;
        PASCAL_FIRED("0199");
    });
}

void lp0199_check() {
    const volatile unsigned int * e = lp0199_err;
    if (e != nullptr && e[0] != 0) {
        GGML_ABORT("LP0199: a GPU waited too long for the other one in the P2P all-reduce (patch %u, block %u, wanted call %u, saw %u, %u elements); results are not usable, ending the process\n",
                e[1], e[2], e[3], e[4], e[5]);
    }
}

static bool lp0199_skip(const int rank) {   // test hook
    static const long n = [] { const char * e = getenv("GGML_CUDA_LP0199_TEST"); return e ? atol(e) : 0L; }();
    static std::atomic<long> calls{0};
    return n > 0 && rank == 1 && ++calls == n;
}

static __device__ __noinline__ void lp0199_wait_slow(const unsigned int * my_flag, const unsigned int token, unsigned int * err,
        const unsigned int kind, const unsigned int b, const unsigned int ne) {
    volatile const unsigned int * f = (volatile const unsigned int *) my_flag;
    volatile unsigned int *       e = (volatile unsigned int *) err;
    const long long t0 = clock64();
    long long t_poll = t0;
    while ((int) (*f - token) < 0) {
        const long long t = clock64();
        if (t - t_poll < 2000000LL) {   // host memory is read about once per ms
            continue;
        }
        t_poll = t;
        if (e[0] != 0) {
            return;
        }
        if (t - t0 > LP0199_CYCLES) {
            e[1] = kind; e[2] = b; e[3] = token; e[4] = *f; e[5] = ne;
            __threadfence_system();
            e[0] = 1;
            __threadfence_system();
            return;
        }
    }
}

static __device__ __forceinline__ void lp0199_wait(const unsigned int * my_flag, const unsigned int token, unsigned int * err,
        const unsigned int kind, const unsigned int b, const int64_t ne) {
    volatile const unsigned int * f = (volatile const unsigned int *) my_flag;
    if (err == nullptr) {
        while ((int) (*f - token) < 0) { }
        return;
    }
    for (int i = 0; i < 4096; ++i) {
        if ((int) (*f - token) >= 0) {
            return;
        }
    }
    lp0199_wait_slow(my_flag, token, err, kind, b, (unsigned int) ne);
}

static __global__ void lp0029_allreduce_f32(
        float * __restrict__ data, float * __restrict__ peer_recv, unsigned int * __restrict__ peer_flag,
        const float * __restrict__ my_recv, const unsigned int * __restrict__ my_flag, unsigned int * __restrict__ my_cnt,
        const int64_t ne, const int64_t slot_stride, const bool vec4, unsigned int * err) {   // local patch 0081: vec4 = float4 payload; 0199: err
    __shared__ unsigned int token;
    const int b = blockIdx.x;
    if (threadIdx.x == 0) {
        token = my_cnt[b] + 1u;
        my_cnt[b] = token;
    }
    __syncthreads();
    const int64_t slot = (int64_t) (token & 1u) * slot_stride;
    // int: ne <= lp0029_max < 2^30, and a 64-bit division is several hundred instructions that every launch fetches again
    const int nv   = vec4 ? (int) ne / 4 : (int) ne;         // local patch 0081: work in float4 units
    const int per  = (nv + (int) gridDim.x - 1) / (int) gridDim.x;
    const int i0   = b * per;
    const int i1   = i0 + per < nv ? i0 + per : nv;
    if (vec4) {
        float4 * pr = (float4 *) (peer_recv + slot);
        const float4 * dv = (const float4 *) data;
        for (int i = i0 + threadIdx.x; i < i1; i += blockDim.x) {
            pr[i] = dv[i];                                   // 16-byte P2P store
        }
    } else {
    for (int i = i0 + threadIdx.x; i < i1; i += blockDim.x) {
        peer_recv[slot + i] = data[i];                       // P2P store into the peer's receive slot
    }
    }
    __threadfence_system();                                  // data visible system-wide before the flag
    __syncthreads();
    if (threadIdx.x == 0) {
        *((volatile unsigned int *) peer_flag + b) = token;
        lp0199_wait(my_flag + b, token, err, 29, b, ne);
        __threadfence();
    }
    __syncthreads();
    if (vec4) {   // local patch 0081
        float4 * dv = (float4 *) data;
        const float4 * mr = (const float4 *) (my_recv + slot);
        for (int i = i0 + threadIdx.x; i < i1; i += blockDim.x) {
            const float4 a = dv[i];
            const float4 o = __ldcg(mr + i);
            dv[i] = make_float4(a.x + o.x, a.y + o.y, a.z + o.z, a.w + o.w);
        }
        return;
    }
    for (int i = i0 + threadIdx.x; i < i1; i += blockDim.x) {
        data[i] = data[i] + __ldcg(my_recv + slot + i);      // a+b / b+a: commutative, identical on both ranks
    }
}

#include "alex-c-t-ar-f32.cuh"

static void lp0029_init(alexct_p2p_ar * c) {
    lp0199_init();   // local patch 0199
    const char * on = getenv("GGML_CUDA_LP0029");
    if (c->dev_ids.size() != 2 || (c->mode == pascal_ar_mode::legacy && !PASCAL_ON("0029", !(on && atoi(on) == 0)))) {
        return;
    }
    const int d0 = c->dev_ids[0], d1 = c->dev_ids[1];
    int a01 = 0, a10 = 0;
    if (cudaDeviceCanAccessPeer(&a01, d0, d1) != cudaSuccess || cudaDeviceCanAccessPeer(&a10, d1, d0) != cudaSuccess || !a01 || !a10) {
        (void) cudaGetLastError();
        GGML_LOG_WARN("LP0029: no peer access between devices %d and %d; keeping NCCL for small all-reduces\n", d0, d1);
        return;
    }
    const char * mx = getenv("GGML_CUDA_LP0029_MAX");
    const char * nb = getenv("GGML_CUDA_LP0029_BLOCKS");
    c->lp0029_max    = mx ? atoll(mx) : 32768;
    c->lp0029_blocks = nb ? atoi(nb) : 8;
    const int nsm = std::min(ggml_cuda_info().devices[d0].nsm, ggml_cuda_info().devices[d1].nsm);
    int per_sm = 0;
    if (Alex_C_T_ar_blocks_by_sm(nb, per_sm) && per_sm <= 1) {
        c->lp0029_nsm    = nsm;
        c->lp0029_blocks = std::min(std::max(nsm, Alex_C_T_ar_small_min), LP0029_MAX_BLOCKS);
    }
    if (c->lp0029_max <= 0 || c->lp0029_max >= (1 << 30) || c->lp0029_blocks < 1 || c->lp0029_blocks > LP0029_MAX_BLOCKS) {
        GGML_LOG_WARN("LP0029: invalid GGML_CUDA_LP0029_MAX/_BLOCKS; disabled\n");
        return;
    }
    for (int r = 0; r < 2; ++r) {
        ggml_cuda_set_device(c->dev_ids[r]);
        cudaError_t e = cudaDeviceEnablePeerAccess(c->dev_ids[1 - r], 0);
        if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) {
            (void) cudaGetLastError();
            GGML_LOG_WARN("LP0029: enabling peer access failed (%s); disabled\n", cudaGetErrorString(e));
            return;
        }
        (void) cudaGetLastError();
        CUDA_CHECK(cudaMalloc(&c->lp0029_recv[r], 2 * c->lp0029_max * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&c->lp0029_flag[r], LP0029_MAX_BLOCKS * sizeof(unsigned int)));
        CUDA_CHECK(cudaMalloc(&c->lp0029_cnt[r],  LP0029_MAX_BLOCKS * sizeof(unsigned int)));
        CUDA_CHECK(cudaMemset(c->lp0029_flag[r], 0, LP0029_MAX_BLOCKS * sizeof(unsigned int)));
        CUDA_CHECK(cudaMemset(c->lp0029_cnt[r],  0, LP0029_MAX_BLOCKS * sizeof(unsigned int)));
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    c->lp0029_ready = true;
    // WARN level on purpose: router children do not print ggml INFO, and the journal must show 0029 is active.
    GGML_LOG_WARN("LP0029: direct-P2P all-reduce for FP32 tensors < %lld elements (devices %d,%d, %s%d blocks)\n",
                  (long long) c->lp0029_max, d0, d1, c->lp0029_nsm ? "by size, at most " : "", c->lp0029_blocks);
}

// local patch 0081: float4 payload when both ranks can use it (same partition on both sides); GGML_CUDA_LP0081=0 disables
static bool lp0081_on() {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_LP0081"); return !(e && atoi(e) == 0); }();
    return on;
}

static void lp0029_launch(alexct_p2p_ar * c, ggml_tensor * tensor, const int r, const int64_t ne, const bool vec4, cudaStream_t stream) {
    if (c->lp0029_nsm > 0) {
        if (vec4) {
            Alex_C_T_allreduce_f32_launch<float4>(c, tensor, r, ne, stream);
        } else {
            Alex_C_T_allreduce_f32_launch<float>(c, tensor, r, ne, stream);
        }
        return;
    }
    lp0029_allreduce_f32<<<c->lp0029_blocks, 256, 0, stream>>>(
        (float *) tensor->data, c->lp0029_recv[1 - r], c->lp0029_flag[1 - r],
        c->lp0029_recv[r], c->lp0029_flag[r], c->lp0029_cnt[r], ne, c->lp0029_max, vec4, lp0199_err);
}

void lp0029_allreduce(alexct_p2p_ar * c, struct ggml_tensor ** tensors, const int64_t ne) {
    const bool vec4 = lp0081_on() && ne % 4 == 0 && c->lp0029_max % 4 == 0 &&
        ((uintptr_t) tensors[0]->data & 15) == 0 && ((uintptr_t) tensors[1]->data & 15) == 0;
    for (int r = 0; r < 2; ++r) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) c->backends[r]->context;
        ggml_cuda_set_device(cuda_ctx->device);
        if (lp0199_skip(r)) { continue; }
        if (c->mode == pascal_ar_mode::legacy) {
            PASCAL_FIRED("0029");
        } else if (r == 0) {
            PASCAL_FIRED_MODE("allreduce", "fp32");
        }
        lp0029_launch(c, tensors[r], r, ne, vec4, cuda_ctx->stream());
        CUDA_CHECK(cudaGetLastError());
    }
}

// ---------------------------------------------------------------------------
// local patch 0077: one-shot direct-P2P all-reduce with an int8 payload (32-element blocks, fp16 scale), 2 GPUs.
// ---------------------------------------------------------------------------
#define LP0077_MAX_BLOCKS 64
static_assert(Alex_C_T_ar_small_max == LP0029_MAX_BLOCKS && Alex_C_T_ar_large_max == LP0077_MAX_BLOCKS, "flags and counters per block");

// Each thread owns 16 consecutive elements; lanes 2k / 2k+1 form one 32-element group (one fp16 scale).
// All peer stores are 16 bytes wide (p2pbench, P5000 pair: 4-byte stores 2.5 GB/s, 8-byte 3.9, 16-byte 4.3).
static __device__ __forceinline__ float lp0077_amax(const float4 v) {
    return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
}

// mode 0: linear int8 (x = q*h, h = fp16(max/127)); mode 1: square-root companding (x = q*|q| * h/127^2, h = fp16(max));
// mode 2: cube-root companding (x = q^3 * h/127^3). Companding keeps small values next to a massive activation usable.
static __device__ __forceinline__ int lp0077_q1(const float x, const float inv, const int mode) {
    if (mode == 0) {
        return max(-127, min(127, __float2int_rn(__fmul_rn(x, inv))));
    }
    const float r = fminf(__fmul_rn(fabsf(x), inv), 1.0f);
    const int   q = __float2int_rn(__fmul_rn(127.0f, mode == 1 ? sqrtf(r) : cbrtf(r)));
    return x < 0.0f ? -q : q;
}

static __device__ __forceinline__ int lp0077_pack(const float4 v, const float inv, const int mode) {
    const int q0 = lp0077_q1(v.x, inv, mode), q1 = lp0077_q1(v.y, inv, mode), q2 = lp0077_q1(v.z, inv, mode), q3 = lp0077_q1(v.w, inv, mode);
    return (q0 & 0xFF) | ((q1 & 0xFF) << 8) | ((q2 & 0xFF) << 16) | ((q3 & 0xFF) << 24);
}

static __device__ __forceinline__ float lp0077_factor(const float h, const int mode) {   // dequant factor from the fp16 scale
    return mode == 0 ? h : __fmul_rn(h, mode == 1 ? (1.0f/16129.0f) : (1.0f/2048383.0f));
}

// h = the fp16 scale as sent (float), f = its dequant factor, q = 16 packed int8
static __device__ __forceinline__ void lp0077_quant(const float4 * v, const int mode, float & h, float & f, int4 & q) {
    float m = fmaxf(fmaxf(lp0077_amax(v[0]), lp0077_amax(v[1])), fmaxf(lp0077_amax(v[2]), lp0077_amax(v[3])));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
    h = __half2float(__float2half(fminf(mode == 0 ? m * (1.0f/127.0f) : m, 65000.0f)));   // fp16-exact, no overflow to inf
    f = lp0077_factor(h, mode);
    const float inv = h > 0.0f ? 1.0f/h : 0.0f;
    q = make_int4(lp0077_pack(v[0], inv, mode), lp0077_pack(v[1], inv, mode), lp0077_pack(v[2], inv, mode), lp0077_pack(v[3], inv, mode));
}

static __device__ __forceinline__ float lp0077_g(const int p, const int sh, const int mode) {   // exact integer in float
    const float b = (float) (int8_t) ((p >> sh) & 0xFF);
    return mode == 0 ? b : mode == 1 ? b*fabsf(b) : b*b*b;
}

static __device__ __forceinline__ float4 lp0077_sum(const int p, const float f, const int u, const float fp, const int mode) {
    float4 o;   // deq(own as sent) + deq(peer), explicit rounding: bit-identical on both ranks
    o.x = __fadd_rn(__fmul_rn(lp0077_g(p,  0, mode), f), __fmul_rn(lp0077_g(u,  0, mode), fp));
    o.y = __fadd_rn(__fmul_rn(lp0077_g(p,  8, mode), f), __fmul_rn(lp0077_g(u,  8, mode), fp));
    o.z = __fadd_rn(__fmul_rn(lp0077_g(p, 16, mode), f), __fmul_rn(lp0077_g(u, 16, mode), fp));
    o.w = __fadd_rn(__fmul_rn(lp0077_g(p, 24, mode), f), __fmul_rn(lp0077_g(u, 24, mode), fp));
    return o;
}

// One thread writes two aligned 16-byte stores when the payload uses int16.
struct alignas(16) lp0077_q16_packet {
    int4 lo;
    int4 hi;
};

template <bool wide>
using lp0077_packet = std::conditional_t<wide, lp0077_q16_packet, int4>;

template <bool wide, bool block16 = false>
using lp0077_scale = std::conditional_t<wide || block16, float, half>;

static __device__ __forceinline__ int lp0077_q16_pack(float x, float y, float inv) {
    const int qx = max(-32767, min(32767, __float2int_rn(__fmul_rn(x, inv))));
    const int qy = max(-32767, min(32767, __float2int_rn(__fmul_rn(y, inv))));
    return int(uint32_t(uint16_t(qx)) | (uint32_t(uint16_t(qy)) << 16));
}

static constexpr int lp0077_adaptive_mode = 3;

static __device__ __forceinline__ float lp0077_sum_abs(const float4 v) {
    return (fabsf(v.x) + fabsf(v.y)) + (fabsf(v.z) + fabsf(v.w));
}

static __device__ __forceinline__ float lp0077_block_max(const float4 * v) {
    return fmaxf(fmaxf(lp0077_amax(v[0]), lp0077_amax(v[1])),
                 fmaxf(lp0077_amax(v[2]), lp0077_amax(v[3])));
}

static __device__ __forceinline__ bool lp0077_choose_sqrt(const float4 * v, float amax) {
    // The squared quantization step of sqrt companding is proportional to 4*|x|/amax.
    const float total = (lp0077_sum_abs(v[0]) + lp0077_sum_abs(v[1])) +
                        (lp0077_sum_abs(v[2]) + lp0077_sum_abs(v[3]));
    return amax > 0.25f * total;
}

static __device__ __forceinline__ int4 lp0077_pack_block(const float4 * v, float amax, int mode, float & h, float & f) {
    h = mode == 0 ? __fmul_rn(amax, 1.0f/127.0f) : amax;
    f = lp0077_factor(h, mode);
    const float inv = h > 0.0f ? __fdividef(1.0f, h) : 0.0f;
    return make_int4(lp0077_pack(v[0], inv, mode), lp0077_pack(v[1], inv, mode),
                     lp0077_pack(v[2], inv, mode), lp0077_pack(v[3], inv, mode));
}

template <bool wide, bool block16 = false, bool adaptive = false>
static __device__ __forceinline__ void lp0077_pack_chunk(
        const float4 * v, int mode, float & h, float & f, lp0077_packet<wide> & q) {
    static_assert(!adaptive || block16);
    if constexpr (block16) {
        static_assert(!wide);
        const float amax = lp0077_block_max(v);
        if constexpr (adaptive) {
            if (lp0077_choose_sqrt(v, amax)) {
                q = lp0077_pack_block(v, amax, 1, h, f);
                f = __uint_as_float(__float_as_uint(f) | 0x80000000u);
            } else {
                q = lp0077_pack_block(v, amax, 0, h, f);
            }
        } else {
            q = lp0077_pack_block(v, amax, mode, h, f);
        }
    } else if constexpr (!wide) {
        lp0077_quant(v, mode, h, f, q);
    } else {
        float m = fmaxf(fmaxf(lp0077_amax(v[0]), lp0077_amax(v[1])), fmaxf(lp0077_amax(v[2]), lp0077_amax(v[3])));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
        h = f = __fdiv_rn(m, 32767.0f);
        const float inv = h > 0.0f ? __fdiv_rn(1.0f, h) : 0.0f;
        q.lo = make_int4(lp0077_q16_pack(v[0].x, v[0].y, inv), lp0077_q16_pack(v[0].z, v[0].w, inv),
                         lp0077_q16_pack(v[1].x, v[1].y, inv), lp0077_q16_pack(v[1].z, v[1].w, inv));
        q.hi = make_int4(lp0077_q16_pack(v[2].x, v[2].y, inv), lp0077_q16_pack(v[2].z, v[2].w, inv),
                         lp0077_q16_pack(v[3].x, v[3].y, inv), lp0077_q16_pack(v[3].z, v[3].w, inv));
    }
}

static __device__ __forceinline__ float lp0077_q16_sum(int x, float dx, int y, float dy, int shift) {
    const float a = float(int16_t(uint32_t(x) >> shift));
    const float b = float(int16_t(uint32_t(y) >> shift));
    return __fadd_rn(__fmul_rn(a, dx), __fmul_rn(b, dy));
}

static __device__ __forceinline__ float4 lp0077_q16_sum4(int a, int b, float f, int c, int d, float fp) {
    return make_float4(lp0077_q16_sum(a, f, c, fp, 0), lp0077_q16_sum(a, f, c, fp, 16),
                       lp0077_q16_sum(b, f, d, fp, 0), lp0077_q16_sum(b, f, d, fp, 16));
}

static __device__ __forceinline__ float lp0077_adaptive_value(int packet, int shift, bool square, float scale) {
    const float q = float(int8_t(uint32_t(packet) >> shift));
    return __fmul_rn(square ? q*fabsf(q) : q, scale);
}

static __device__ __forceinline__ float4 lp0077_adaptive_sum(int a, float fa, int b, float fb) {
    const bool square_a = (__float_as_uint(fa) >> 31) != 0;
    const bool square_b = (__float_as_uint(fb) >> 31) != 0;
    fa = fabsf(fa);
    fb = fabsf(fb);
    return make_float4(
        __fadd_rn(lp0077_adaptive_value(a,  0, square_a, fa), lp0077_adaptive_value(b,  0, square_b, fb)),
        __fadd_rn(lp0077_adaptive_value(a,  8, square_a, fa), lp0077_adaptive_value(b,  8, square_b, fb)),
        __fadd_rn(lp0077_adaptive_value(a, 16, square_a, fa), lp0077_adaptive_value(b, 16, square_b, fb)),
        __fadd_rn(lp0077_adaptive_value(a, 24, square_a, fa), lp0077_adaptive_value(b, 24, square_b, fb)));
}

// stride = distance of the two int4 halves of an int16 packet
template <bool wide, int stride = 1, bool adaptive = false>
static __device__ __forceinline__ void lp0077_combine_chunk(
        float4 * dst, const lp0077_packet<wide> & q, float f, const int4 * peer, float fp, int mode, bool peer_first) {
    if constexpr (wide) {
        const int4 lo = __ldcg(peer);
        const int4 hi = __ldcg(peer + stride);
        dst[0] = lp0077_q16_sum4(q.lo.x, q.lo.y, f, lo.x, lo.y, fp);
        dst[1] = lp0077_q16_sum4(q.lo.z, q.lo.w, f, lo.z, lo.w, fp);
        dst[2] = lp0077_q16_sum4(q.hi.x, q.hi.y, f, hi.x, hi.y, fp);
        dst[3] = lp0077_q16_sum4(q.hi.z, q.hi.w, f, hi.z, hi.w, fp);
    } else if constexpr (adaptive) {
        const int4 u = __ldcg(peer);
        const int4 first = peer_first ? u : q;
        const int4 second = peer_first ? q : u;
        const float first_scale = peer_first ? fp : f;
        const float second_scale = peer_first ? f : fp;
        dst[0] = lp0077_adaptive_sum(first.x, first_scale, second.x, second_scale);
        dst[1] = lp0077_adaptive_sum(first.y, first_scale, second.y, second_scale);
        dst[2] = lp0077_adaptive_sum(first.z, first_scale, second.z, second_scale);
        dst[3] = lp0077_adaptive_sum(first.w, first_scale, second.w, second_scale);
    } else {
        const int4 u = __ldcg(peer);
        dst[0] = lp0077_sum(q.x, f, u.x, fp, mode);
        dst[1] = lp0077_sum(q.y, f, u.y, fp, mode);
        dst[2] = lp0077_sum(q.z, f, u.z, fp, mode);
        dst[3] = lp0077_sum(q.w, f, u.w, fp, mode);
    }
}

template <bool wide, bool block16 = false>
static __device__ __forceinline__ float lp0077_peer_scale(const lp0077_scale<wide, block16> * src, int mode) {
    // Never read peer writes through the non-coherent read-only cache.
    if constexpr (wide || block16) {
        return __ldcg(src);
    } else {
        return lp0077_factor(__half2float(__ushort_as_half(__ldcg((const unsigned short *) src))), mode);
    }
}

// Peer payload of the direct path, in int4 units. INT16 sends two int4 per thread: a warp writes its 32 low halves, then its 32 high
// halves, so that each store instruction of the warp fills 512 contiguous bytes (as INT8 does) and can cross PCIe in
// full-size packets.
// With the halves of a thread side by side every store would leave a 16-byte gap to the next lane.
template <bool wide>
static __device__ __forceinline__ int64_t lp0077_slot(const int64_t c, const int lane) {   // c = 16-element chunk, lane = c % 32
    return wide ? 2*c - lane : c;
}

template <bool wide, bool block16 = false, bool adaptive = false>
static __global__ void lp0077_allreduce_quantized(
        float * __restrict__ data, int8_t * __restrict__ peer_qs, void * __restrict__ peer_d, unsigned int * __restrict__ peer_flag,
        const int8_t * __restrict__ my_qs, const void * __restrict__ my_d, const unsigned int * __restrict__ my_flag,
        unsigned int * __restrict__ my_cnt, const int64_t ne, const int64_t slot_stride, const int mode, const bool peer_first, unsigned int * err) {
    __shared__ unsigned int token;
    const int b = blockIdx.x;
    if (threadIdx.x == 0) {
        token = my_cnt[b] + 1u;
        my_cnt[b] = token;
    }
    __syncthreads();
    const int64_t slot = (int64_t) (token & 1u) * slot_stride;           // elements (multiple of 512)
    const int64_t nw   = ne / 512;                                       // warp rows of 32 threads x 16 elements
    const int64_t per  = (nw + gridDim.x - 1) / gridDim.x;
    const int64_t c0   = (int64_t) b * per * 32;                         // 16-element chunks, warp aligned
    const int64_t c1   = ((int64_t) b * per + per < nw ? (int64_t) b * per + per : nw) * 32;
    const float4 * d4  = (const float4 *) data;
    const int lane     = threadIdx.x & 31;
    int4 * pq = (int4 *) ((lp0077_packet<wide> *) peer_qs + slot/16);
    constexpr int chunks_per_scale = block16 ? 1 : 2;
    auto * pd = (int4 *) ((lp0077_scale<wide, block16> *) peer_d + slot/(16*chunks_per_scale));
    constexpr int scales_per_store = 16 / sizeof(lp0077_scale<wide, block16>);
    constexpr int scale_stores_per_warp = 32 / (chunks_per_scale*scales_per_store);
    for (int64_t cb = c0; cb < c1; cb += blockDim.x) {
        const int64_t c = cb + threadIdx.x;
        const bool act = c < c1;                                         // whole warps are active or inactive
        float4 v[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            v[k] = act ? d4[4*c + k] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        float h, f;
        lp0077_packet<wide> q;
        lp0077_pack_chunk<wide, block16, adaptive>(v, mode, h, f, q);
        int4 sc;
        if constexpr (wide || block16) {
            const int bits = __float_as_int(block16 ? f : h);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int source = ((lane % scale_stores_per_warp)*4 + j)*chunks_per_scale;
                ((int *) &sc)[j] = __shfl_sync(0xffffffffu, bits, source);
            }
        } else {
            const int hb = (int) __half_as_ushort(__float2half(h));
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int lo = __shfl_sync(0xffffffffu, hb, ((lane & 1) << 4) + 4*j);
                const int hi = __shfl_sync(0xffffffffu, hb, ((lane & 1) << 4) + 4*j + 2);
                ((int *) &sc)[j] = lo | (hi << 16);
            }
        }
        if (act) {
            const int64_t i = lp0077_slot<wide>(c, lane);
            if constexpr (wide) {
                pq[i]      = q.lo;
                pq[i + 32] = q.hi;
            } else {
                pq[i] = q;
            }
            if (lane < scale_stores_per_warp) {
                pd[(c - lane)/(chunks_per_scale*scales_per_store) + lane] = sc;
            }
        }
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        *((volatile unsigned int *) peer_flag + b) = token;
        lp0199_wait(my_flag + b, token, err, 77, b, ne);
        __threadfence();
    }
    __syncthreads();
    const int4 * mq = (const int4 *) ((const lp0077_packet<wide> *) my_qs + slot/16);
    const auto * md = (const lp0077_scale<wide, block16> *) my_d + slot/(16*chunks_per_scale);
    float4 * w4 = (float4 *) data;
    for (int64_t cb = c0; cb < c1; cb += blockDim.x) {
        const int64_t c = cb + threadIdx.x;
        const bool act = c < c1;
        float4 v[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            v[k] = act ? d4[4*c + k] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        float h, f;
        lp0077_packet<wide> q;
        lp0077_pack_chunk<wide, block16, adaptive>(v, mode, h, f, q);                                    // own value exactly as sent
        if (act) {
            const float fp = lp0077_peer_scale<wide, block16>(md + c/chunks_per_scale, mode);
            lp0077_combine_chunk<wide, 32, adaptive>(w4 + 4*c, q, f, mq + lp0077_slot<wide>(c, lane), fp, mode, peer_first);
        }
    }
}

template <bool wide, bool block16, bool compact>
using lp0091_scale = std::conditional_t<compact, uint16_t, lp0077_scale<wide, block16>>;

static __device__ __forceinline__ float lp0091_scale16_peak(uint16_t bits) {
    return __half2float(__ushort_as_half(bits & 0x7fffu));
}

static __device__ __forceinline__ float lp0091_expand_scale16(uint16_t bits) {
    const uint32_t tag = uint32_t(bits & 0x8000u) << 16;
    const float peak = lp0091_scale16_peak(bits);
    const float factor = tag ? lp0077_factor(peak, 1) : __fmul_rn(peak, 1.0f/127.0f);
    return __uint_as_float(__float_as_uint(factor) | tag);
}

template <bool adaptive>
static __device__ __forceinline__ int4 lp0091_pack_scale16(const float4 * v, uint16_t & scale) {
    const float amax = lp0077_block_max(v);
    const bool square = !adaptive || lp0077_choose_sqrt(v, amax);
    // E5M10 stores the block peak. Both codec stages derive their FP32 scale from
    // the rounded peak; its sign bit travels as the linear/square-root tag.
    scale = __half_as_ushort(__float2half_rn(fminf(amax, 65504.0f)));
    const float peak = lp0091_scale16_peak(scale);
    scale |= square ? 0x8000u : 0u;
    float h, f;
    return square ? lp0077_pack_block(v, peak, 1, h, f) : lp0077_pack_block(v, peak, 0, h, f);
}

// local patch 0091: copy-engine transport for 0077. Chunk c = 16 elements; 32-element group g = c/2 (one fp16 scale).
template <bool wide, bool block16, bool adaptive, bool compact>
static __global__ void lp0091_quant(const float * __restrict__ data, lp0077_packet<wide> * __restrict__ sq,
                                    lp0091_scale<wide, block16, compact> * __restrict__ sd,
                                    const int64_t nc, const int mode) {
    const float4 * d4 = (const float4 *) data;
    const int lane = threadIdx.x & 31;
    // nc % 32 == 0 and blockDim % 32 == 0: whole warps are active or inactive (lp0077_quant shuffles lane pairs)
    for (int64_t c = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; c < nc; c += (int64_t) gridDim.x * blockDim.x) {
        float4 v[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            v[k] = d4[4*c + k];
        }
        if constexpr (compact) {
            static_assert(block16 && !wide);
            uint16_t scale;
            sq[c] = lp0091_pack_scale16<adaptive>(v, scale);
            sd[c] = scale;
        } else {
            float h, f;
            lp0077_packet<wide> q;
            lp0077_pack_chunk<wide, block16, adaptive>(v, mode, h, f, q);
            sq[c] = q;
            if constexpr (block16) {
                sd[c] = f;
            } else if ((lane & 1) == 0) {
                if constexpr (wide) {
                    sd[c/2] = h;
                } else {
                    sd[c/2] = __float2half(h);  // h is fp16-exact
                }
            }
        }
    }
}

template <bool wide, bool block16, bool adaptive, bool compact>
static __global__ void lp0091_combine(float * __restrict__ data, const lp0077_packet<wide> * __restrict__ sq,
                                      const lp0091_scale<wide, block16, compact> * __restrict__ sd,
                                      const lp0077_packet<wide> * __restrict__ rq,
                                      const lp0091_scale<wide, block16, compact> * __restrict__ rd, const int64_t nc,
                                      const int mode, const bool peer_first) {
    float4 * w4 = (float4 *) data;
    for (int64_t c = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; c < nc; c += (int64_t) gridDim.x * blockDim.x) {
        const float f = [&] {
            if constexpr (compact) {
                return lp0091_expand_scale16(sd[c]);
            } else if constexpr (block16) {
                return sd[c];
            } else if constexpr (wide) {
                return sd[c/2];
            } else {
                return lp0077_factor(__half2float(sd[c/2]), mode);
            }
        }();
        const float fp = [&] {
            if constexpr (compact) {
                return lp0091_expand_scale16(__ldcg(rd + c));
            } else {
                return lp0077_peer_scale<wide, block16>(rd + c/(block16 ? 1 : 2), mode);
            }
        }();
        lp0077_combine_chunk<wide, 1, adaptive || compact>(w4 + 4*c, sq[c], f, (const int4 *) (rq + c), fp, mode, peer_first);
    }
}

static size_t lp0077_payload_bytes(int64_t n, bool wide) {
    return size_t(n) * (wide ? sizeof(int16_t) : sizeof(int8_t));
}

static size_t lp0077_scale_bytes(int64_t n, bool wide, bool block16 = false) {
    return size_t(n/(block16 ? 16 : 32)) * ((wide || block16) ? sizeof(float) : sizeof(half));
}

// Copy chunks have planar payload and scale arrays. The start and size of each
// region depend on the live span, not the capacity of the staging buffer.
template <bool wide, bool block16, bool compact>
struct lp0091_copy_span {
    const size_t payload_offset;
    const size_t scale_offset;
    const size_t payload_size;
    const size_t scale_size;

    lp0091_copy_span(int64_t offset, int64_t count) :
        payload_offset(lp0077_payload_bytes(offset, wide)),
        scale_offset(lp0077_scale_bytes(offset, wide, block16) / (compact ? 2 : 1)),
        payload_size(lp0077_payload_bytes(count, wide)),
        scale_size(lp0077_scale_bytes(count, wide, block16) / (compact ? 2 : 1)) {}

    // CUDA allocations and chunk starts are aligned. The boundary before scales
    // is also aligned because the transport admits only multiples of 512 elements.
    int8_t * payload(int8_t * base, bool packed) const {
        return base + payload_offset + (packed ? scale_offset : 0);
    }
    lp0091_scale<wide, block16, compact> * scales(int8_t * base, void * separate, bool packed) const {
        auto * data = packed ? payload(base, true) + payload_size : static_cast<int8_t *>(separate) + scale_offset;
        return reinterpret_cast<lp0091_scale<wide, block16, compact> *>(data);
    }
    void copy_peer(alexct_p2p_ar * c, int rank, cudaStream_t stream) const {
        const int peer = 1 - rank;
        const bool packed = c->lp0091_packed;
        CUDA_CHECK(cudaMemcpyPeerAsync(payload(c->lp0091_rq[peer], packed), c->dev_ids[peer],
            payload(c->lp0091_sq[rank], packed), c->dev_ids[rank], payload_size + (packed ? scale_size : 0), stream));
        if (!packed) {
            CUDA_CHECK(cudaMemcpyPeerAsync(scales(c->lp0091_rq[peer], c->lp0091_rd[peer], false), c->dev_ids[peer],
                scales(c->lp0091_sq[rank], c->lp0091_sd[rank], false), c->dev_ids[rank], scale_size, stream));
        }
    }
};

static void lp0091_init(alexct_p2p_ar * c) {
    const char * on = getenv("GGML_CUDA_LP0091");
    // INT16 goes over the copy engines unless GGML_CUDA_LP0091=0 forces the direct writes; INT8 stays direct unless asked
    const bool legacy_copy = on ? atoi(on) != 0 : c->lp0077_int16;
    const bool copy = c->mode == pascal_ar_mode::legacy ? PASCAL_ON("0091", legacy_copy) :
        c->transport == pascal_ar_transport::copy || (c->transport == pascal_ar_transport::automatic && c->lp0077_int16);
    if (!c->lp0077_ready || !copy) {
        return;
    }
    const bool unified = c->mode == pascal_ar_mode::int8 || c->mode == pascal_ar_mode::int16;
    const char * packed = getenv("GGML_CUDA_PASCAL_ALLREDUCE_PACKED_COPY");
    const char * scale16 = getenv("GGML_CUDA_PASCAL_ALLREDUCE_SCALE16");
    c->lp0091_packed = unified && (!packed || atoi(packed) != 0);
    c->lp0091_scale16 = c->mode == pascal_ar_mode::int8 && scale16 && atoi(scale16) != 0 &&
        (c->lp0077_mode == -1 || c->lp0077_mode == 1 || c->lp0077_mode == lp0077_adaptive_mode);
    const size_t payload = lp0077_payload_bytes(c->lp0077_max, c->lp0077_int16);
    const size_t scales = lp0077_scale_bytes(c->lp0077_max, c->lp0077_int16, c->mode == pascal_ar_mode::int8) /
        (c->lp0091_scale16 ? 2 : 1);
    const size_t staging = payload + (c->lp0091_packed ? scales : 0);
    for (int r = 0; r < 2; ++r) {
        ggml_cuda_set_device(c->dev_ids[r]);
        CUDA_CHECK(cudaMalloc(&c->lp0091_sq[r], staging));
        CUDA_CHECK(cudaMalloc(&c->lp0091_rq[r], staging));
        if (!c->lp0091_packed) {
            CUDA_CHECK(cudaMalloc(&c->lp0091_sd[r], scales));
            CUDA_CHECK(cudaMalloc(&c->lp0091_rd[r], scales));
        }
        CUDA_CHECK(cudaEventCreateWithFlags(&c->lp0091_ev_copy[r], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&c->lp0091_ev_done[r], cudaEventDisableTiming));
    }
    c->lp0091_on = true;
    GGML_LOG_WARN("LP0091: quantized all-reduce over copy engines (%s DMA, %s scales)\n",
        c->lp0091_packed ? "packed" : "separate", c->lp0091_scale16 ? "tagged E5M10 peak" : "standard");
}

template <bool wide, bool block16 = false, bool adaptive = false, bool compact = false>
static void lp0091_allreduce(alexct_p2p_ar * c, struct ggml_tensor ** tensors, const int64_t base, const int64_t ne, const int mode) {
    const int64_t nc = ne / 16;
    const int nb = (int) std::min<int64_t>((nc + 255) / 256, 1024);
    const lp0091_copy_span<wide, block16, compact> span(0, ne);
    const bool packed = c->lp0091_packed;
    cudaStream_t st[2];
    for (int r = 0; r < 2; ++r) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) c->backends[r]->context;
        st[r] = cuda_ctx->stream();
        ggml_cuda_set_device(cuda_ctx->device);
        lp0091_quant<wide, block16, adaptive, compact><<<nb, 256, 0, st[r]>>>((const float *) tensors[r]->data + base,
            reinterpret_cast<lp0077_packet<wide> *>(span.payload(c->lp0091_sq[r], packed)),
            span.scales(c->lp0091_sq[r], c->lp0091_sd[r], packed), nc, mode);
        CUDA_CHECK(cudaGetLastError());
    }
    for (int r = 0; r < 2; ++r) {
        ggml_cuda_set_device(c->dev_ids[r]);
        // the peer's previous combine must have read its receive buffer before r overwrites it
        CUDA_CHECK(cudaStreamWaitEvent(st[r], c->lp0091_ev_done[1 - r], 0));
        span.copy_peer(c, r, st[r]);
        CUDA_CHECK(cudaEventRecord(c->lp0091_ev_copy[r], st[r]));
    }
    for (int r = 0; r < 2; ++r) {
        ggml_cuda_set_device(c->dev_ids[r]);
        CUDA_CHECK(cudaStreamWaitEvent(st[r], c->lp0091_ev_copy[1 - r], 0));
        lp0091_combine<wide, block16, adaptive, compact><<<nb, 256, 0, st[r]>>>((float *) tensors[r]->data + base,
            reinterpret_cast<const lp0077_packet<wide> *>(span.payload(c->lp0091_sq[r], packed)),
            span.scales(c->lp0091_sq[r], c->lp0091_sd[r], packed),
            reinterpret_cast<const lp0077_packet<wide> *>(span.payload(c->lp0091_rq[r], packed)),
            span.scales(c->lp0091_rq[r], c->lp0091_rd[r], packed), nc, mode, r != 0);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(c->lp0091_ev_done[r], st[r]));
    }
}

bool lp0077_arch_on(const alexct_p2p_ar * c) {
    return lp0077_moe_seen.load(std::memory_order_relaxed) ? c->lp0077_moe : c->lp0077_dense;
}

static void lp0077_init(alexct_p2p_ar * c) {
    // GGML_CUDA_LP0077: 0 = off, 1 = every model, moe = MoE models only, dense = dense models only.
    // Built-in default = the architectures that passed the lab's KLD + speed gate.
    const char * on = getenv("GGML_CUDA_LP0077");
    c->lp0077_moe   = on ? (strcmp(on, "1") == 0 || strcmp(on, "moe") == 0)   : LP0077_DEFAULT_MOE;
    c->lp0077_dense = on ? (strcmp(on, "1") == 0 || strcmp(on, "dense") == 0) : LP0077_DEFAULT_DENSE;
    if (!c->lp0029_ready) {
        return;
    }
    if (c->mode == pascal_ar_mode::legacy) {
        if (!(c->lp0077_moe || c->lp0077_dense) || !PASCAL_ON("0077", true)) {
            return;
        }
        const char * int16 = getenv("GGML_CUDA_LP0077_INT16");
        c->lp0077_int16 = ggml_cuda_info().devices[c->dev_ids[0]].cc == GGML_CUDA_CC_DP4A &&
                         ggml_cuda_info().devices[c->dev_ids[1]].cc == GGML_CUDA_CC_DP4A &&
                         PASCAL_ON("0250", int16 && atoi(int16) != 0);
    } else {
        c->lp0077_moe = true;
        c->lp0077_dense = true;
        c->lp0077_int16 = c->mode == pascal_ar_mode::int16;
    }
    const char * mx = getenv("GGML_CUDA_LP0077_MAX");
    const char * nb = getenv("GGML_CUDA_LP0077_BLOCKS");
    c->lp0077_max    = mx ? atoll(mx) : 6291456;
    c->lp0077_blocks = nb ? atoi(nb) : 20;
    int per_sm = 0;
    if (Alex_C_T_ar_blocks_by_sm(nb, per_sm)) {
        c->lp0077_blocks = std::min(Alex_C_T_ar_large_blocks(ggml_cuda_info().devices[c->dev_ids[0]].nsm, per_sm),
                                    Alex_C_T_ar_large_blocks(ggml_cuda_info().devices[c->dev_ids[1]].nsm, per_sm));
    }
    const char * md = getenv("GGML_CUDA_LP0077_MODE");
    c->lp0077_mode   = md ? atoi(md) : -1;   // local patch 0077b: -1 = per-architecture default
    const int max_mode = c->mode == pascal_ar_mode::int8 ? lp0077_adaptive_mode : 2;
    if (c->lp0077_mode < -1 || c->lp0077_mode > max_mode) {
        c->lp0077_mode = -1;
    }
    if (c->lp0077_max <= 0 || c->lp0077_max > INT64_MAX/4 || c->lp0077_max % 512 != 0 || c->lp0077_blocks < 1 || c->lp0077_blocks > LP0077_MAX_BLOCKS) {
        GGML_LOG_WARN("LP0077: invalid GGML_CUDA_LP0077_MAX/_BLOCKS; disabled\n");
        return;
    }
    for (int r = 0; r < 2; ++r) {
        ggml_cuda_set_device(c->dev_ids[r]);
        CUDA_CHECK(cudaMalloc(&c->lp0077_qs[r],   2 * lp0077_payload_bytes(c->lp0077_max, c->lp0077_int16)));
        CUDA_CHECK(cudaMalloc(&c->lp0077_d[r],    2 * lp0077_scale_bytes(c->lp0077_max, c->lp0077_int16, c->mode == pascal_ar_mode::int8)));
        CUDA_CHECK(cudaMalloc(&c->lp0077_flag[r], LP0077_MAX_BLOCKS * sizeof(unsigned int)));
        CUDA_CHECK(cudaMalloc(&c->lp0077_cnt[r],  LP0077_MAX_BLOCKS * sizeof(unsigned int)));
        CUDA_CHECK(cudaMemset(c->lp0077_flag[r], 0, LP0077_MAX_BLOCKS * sizeof(unsigned int)));
        CUDA_CHECK(cudaMemset(c->lp0077_cnt[r],  0, LP0077_MAX_BLOCKS * sizeof(unsigned int)));
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    c->lp0077_ready = true;
    GGML_LOG_WARN("LP0077: %s payload for FP32 tensors <= %lld elements (%d blocks, mode %d, moe %d, dense %d)\n",
                  c->lp0077_int16 ? "int16" : "int8", (long long) c->lp0077_max, c->lp0077_blocks,
                  c->lp0077_mode, (int) c->lp0077_moe, (int) c->lp0077_dense);
}

// 0077b: the explicit mode, else the MoE or dense default picked by the first MoE node seen
static int lp0077_eff_mode(const alexct_p2p_ar * c) {
    if (c->lp0077_mode >= 0) {
        return c->lp0077_mode;
    }
    if (lp0077_moe_seen.load(std::memory_order_relaxed)) {
        return c->mode == pascal_ar_mode::int8 ? 1 : LP0077_MODE_MOE;
    }
    return c->mode == pascal_ar_mode::int8 ? lp0077_adaptive_mode : LP0077_MODE_DENSE;
}

#include "p2p-allreduce-mode.cuh"

template <bool wide, bool block16 = false, bool adaptive = false>
static void lp0077_launch_direct(alexct_p2p_ar * c, ggml_tensor * tensor,
        int rank, int64_t base, int64_t ne, int mode, cudaStream_t stream) {
    lp0077_allreduce_quantized<wide, block16, adaptive><<<c->lp0077_blocks, 256, 0, stream>>>(
        static_cast<float *>(tensor->data) + base, c->lp0077_qs[1 - rank], c->lp0077_d[1 - rank], c->lp0077_flag[1 - rank],
        c->lp0077_qs[rank], c->lp0077_d[rank], c->lp0077_flag[rank], c->lp0077_cnt[rank], ne, c->lp0077_max,
        mode, rank != 0, lp0199_err);
}

void lp0077_allreduce(alexct_p2p_ar * c, struct ggml_tensor ** tensors, const int64_t ne) {
    if (c->mode == pascal_ar_mode::legacy) {
        PASCAL_FIRED("0077");
        if (c->lp0077_int16) {
            PASCAL_FIRED("0250");
        }
    } else {
        PASCAL_FIRED_MODE("allreduce", c->lp0077_int16 ? "int16" : "int8");
    }
    const int mode = lp0077_eff_mode(c);
    static std::atomic<int> logged{0};
    if (logged.exchange(1) == 0) {
        GGML_LOG_WARN("LP0077: %s all-reduce in use (%s model, mode %d)\n", c->lp0077_int16 ? (c->lp0091_on ? "int16 copy-engine" : "int16 direct") : "int8",
                      lp0077_moe_seen.load() ? "MoE" : "dense",
                      mode);
    }
    for (int r = 0; r < 2; ++r) {
        if ((tensors[r]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) c->backends[r]->context;
            ggml_cuda_set_device(cuda_ctx->device);
            CUDA_CHECK(cudaMemsetAsync(tensors[r]->data, 0, ggml_nbytes(tensors[r]), cuda_ctx->stream()));
        }
    }
    if (c->lp0091_on) {   // local patch 0091
        if (c->mode == pascal_ar_mode::legacy) {
            PASCAL_FIRED("0091");
        }
        for (int64_t base = 0; base < ne; base += c->lp0077_max) {
            const int64_t chunk = std::min(c->lp0077_max, ne - base);
            if (c->mode == pascal_ar_mode::int8) {
                if (c->lp0091_scale16) {
                    if (mode == lp0077_adaptive_mode) {
                        pascal_allreduce_copy_quantized<false, true, true, true>(c, tensors, base, chunk, mode);
                    } else {
                        pascal_allreduce_copy_quantized<false, true, false, true>(c, tensors, base, chunk, mode);
                    }
                } else if (mode == lp0077_adaptive_mode) {
                    pascal_allreduce_copy_quantized<false, true, true>(c, tensors, base, chunk, mode);
                } else {
                    pascal_allreduce_copy_quantized<false, true>(c, tensors, base, chunk, mode);
                }
            } else if (c->mode == pascal_ar_mode::int16) {
                pascal_allreduce_copy_quantized<true, false>(c, tensors, base, chunk, 0);
            } else if (c->lp0077_int16) {
                lp0091_allreduce<true>(c, tensors, base, chunk, 0);
            } else {
                lp0091_allreduce<false>(c, tensors, base, chunk, mode);
            }
        }
        return;
    }
    for (int64_t base = 0; base < ne; base += c->lp0077_max) {
        const int64_t chunk = std::min(c->lp0077_max, ne - base);
        for (int r = 0; r < 2; ++r) {
            ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) c->backends[r]->context;
            ggml_cuda_set_device(cuda_ctx->device);
            if (lp0199_skip(r)) { continue; }
            if (c->lp0077_int16) {
                lp0077_launch_direct<true>(c, tensors[r], r, base, chunk, 0, cuda_ctx->stream());
            } else if (c->mode == pascal_ar_mode::int8) {
                if (mode == lp0077_adaptive_mode) {
                    lp0077_launch_direct<false, true, true>(c, tensors[r], r, base, chunk, mode, cuda_ctx->stream());
                } else {
                    lp0077_launch_direct<false, true>(c, tensors[r], r, base, chunk, mode, cuda_ctx->stream());
                }
            } else {
                lp0077_launch_direct<false>(c, tensors[r], r, base, chunk, mode, cuda_ctx->stream());
            }
            CUDA_CHECK(cudaGetLastError());
        }
    }
}

// local patch 0170b: one rank's half of the lp0029 all-reduce (moved from ggml_backend_cuda_comm_lp170_rank)
bool lp0029_rank(alexct_p2p_ar * c, struct ggml_tensor ** tensors, int rank, const int64_t ne) {
    const bool vec4 = lp0081_on() && ne % 4 == 0 && c->lp0029_max % 4 == 0 &&
        ((uintptr_t) tensors[0]->data & 15) == 0 && ((uintptr_t) tensors[1]->data & 15) == 0;
    const int r = rank;
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) c->backends[r]->context;
    ggml_cuda_set_device(cuda_ctx->device);
    if ((tensors[r]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
        CUDA_CHECK(cudaMemsetAsync(tensors[r]->data, 0, ggml_nbytes(tensors[r]), cuda_ctx->stream()));
    }
    if (lp0199_skip(r)) { return true; }
    if (c->mode == pascal_ar_mode::legacy) {
        PASCAL_FIRED("0029");
    } else if (r == 0) {
        PASCAL_FIRED_MODE("allreduce", "fp32");
    }
    lp0029_launch(c, tensors[r], r, ne, vec4, cuda_ctx->stream());
    CUDA_CHECK(cudaGetLastError());
    return true;
}

alexct_p2p_ar::~alexct_p2p_ar() {   // the fork part of ~ggml_backend_cuda_comm_context(), same loops
        pascal_allreduce_free_transports(this);
        for (int r = 0; r < 2; ++r) {   // local patch 0091
            if (lp0091_sq[r] || lp0091_ev_copy[r]) {
                ggml_cuda_set_device(dev_ids[r]);
                if (lp0091_sq[r]) { (void) cudaFree(lp0091_sq[r]); }
                if (lp0091_sd[r]) { (void) cudaFree(lp0091_sd[r]); }
                if (lp0091_rq[r]) { (void) cudaFree(lp0091_rq[r]); }
                if (lp0091_rd[r]) { (void) cudaFree(lp0091_rd[r]); }
                if (lp0091_ev_copy[r]) { (void) cudaEventDestroy(lp0091_ev_copy[r]); }
                if (lp0091_ev_done[r]) { (void) cudaEventDestroy(lp0091_ev_done[r]); }
            }
        }
        for (int r = 0; r < 2; ++r) {   // local patch 0077
            if (lp0077_qs[r] || lp0077_d[r] || lp0077_flag[r] || lp0077_cnt[r]) {
                ggml_cuda_set_device(dev_ids[r]);
                if (lp0077_qs[r])   { (void) cudaFree(lp0077_qs[r]);   }
                if (lp0077_d[r])    { (void) cudaFree(lp0077_d[r]);    }
                if (lp0077_flag[r]) { (void) cudaFree(lp0077_flag[r]); }
                if (lp0077_cnt[r])  { (void) cudaFree(lp0077_cnt[r]);  }
            }
        }
        for (int r = 0; r < 2; ++r) {   // local patch 0029
            if (lp0029_recv[r] || lp0029_flag[r] || lp0029_cnt[r]) {
                ggml_cuda_set_device(dev_ids[r]);
                if (lp0029_recv[r]) { (void) cudaFree(lp0029_recv[r]); }
                if (lp0029_flag[r]) { (void) cudaFree(lp0029_flag[r]); }
                if (lp0029_cnt[r])  { (void) cudaFree(lp0029_cnt[r]);  }
            }
        }
}
