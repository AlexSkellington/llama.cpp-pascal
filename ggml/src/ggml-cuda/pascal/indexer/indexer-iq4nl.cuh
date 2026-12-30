// 0173 / 0174: IQ4_NL indexer keys read in place.
// Alex_C.T Pascal fork, D5 category "indexer". Fragment of ggml-cuda/lightning-indexer.cu: included there at its old position (it
// uses the definitions above that point), not a standalone header. Moved verbatim; docs/backend/pascal/indexer.md.
// local patch 0173: 4 consecutive IQ4_NL values (i0 % 4 == 0) widened like get_rows' dequantize_iq4_nl_pair
static __device__ __forceinline__ float4 lp173_iq4nl_f4(const void * vx, const int i0) {
    const block_iq4_nl & b = ((const block_iq4_nl *) vx)[i0 / QK4_NL];
    const float d = __half2float(b.d);
    const int   p = i0 % QK4_NL;
    const int   j = p < QK4_NL/2 ? p : p - QK4_NL/2;
    const int   sh = p < QK4_NL/2 ? 0 : 4;
    float4 r;
    r.x = d*kvalues_iq4nl[(b.qs[j + 0] >> sh) & 15];
    r.y = d*kvalues_iq4nl[(b.qs[j + 1] >> sh) & 15];
    r.z = d*kvalues_iq4nl[(b.qs[j + 2] >> sh) & 15];
    r.w = d*kvalues_iq4nl[(b.qs[j + 3] >> sh) & 15];
    return r;
}

// local patch 0174: small-batch scores over IQ4_NL rows (the qwen4exp k-pool), one key per thread. The vec kernel below
// spends a warp per key: lane l multiplies elements 4l..4l+3 into a partial, then a xor butterfly (16, 8, 4, 2, 1) sums
// the 32 partials for every head. Here a thread replays exactly that: the same 4 multiply-adds per partial and the same
// addition tree (each butterfly add is a + b of the same two values, so lane 0's sum is reproduced bit for bit), with
// no shuffles, one row read per key for all heads and tokens. GGML_CUDA_LP174=0 keeps the vec kernel.
#define LP174_D     128
#define LP174_NHEAD 4

static constexpr int lp174_threads = 128;
static constexpr int lp174_words = 18;
static constexpr size_t lp174_row_bytes = lp174_threads*lp174_words*sizeof(uint32_t);

struct lp174_packed_row {
    uint32_t * data;

    __device__ __forceinline__ uint32_t & operator[](const int word) const {
        return data[word*lp174_threads];
    }
};

static bool lp174_enabled() {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_LP174"); return PASCAL_ON("0174", !(e && e[0] == '0')); }();
    return on;
}

// halfword hw of a row held as 18 packed words (4 IQ4_NL blocks of 18 bytes = 36 halfwords)
static __device__ __forceinline__ uint32_t lp174_hw(const uint32_t * wp, const int hw) {
    return (wp[(hw/2)*lp174_threads] >> (16*(hw & 1))) & 0xFFFFu;
}

// elements 4g..4g+3 widened like get_rows' dequantize_iq4_nl_pair / lp173_iq4nl_f4
static __device__ __forceinline__ float4 lp174_group(const uint32_t * wp, const int g) {
    const int b  = g / 8;
    const int p  = (g % 8) * 4;
    const int j  = p < 16 ? p : p - 16;
    const int sh = p < 16 ? 0 : 4;
    const float d = __half2float(__ushort_as_half((unsigned short) lp174_hw(wp, b*9)));
    const uint32_t q4 = lp174_hw(wp, b*9 + 1 + j/2) | (lp174_hw(wp, b*9 + 2 + j/2) << 16); // qs bytes j..j+3
    float4 r;
    r.x = d*kvalues_iq4nl[(q4 >> ( 0 + sh)) & 15];
    r.y = d*kvalues_iq4nl[(q4 >> ( 8 + sh)) & 15];
    r.z = d*kvalues_iq4nl[(q4 >> (16 + sh)) & 15];
    r.w = d*kvalues_iq4nl[(q4 >> (24 + sh)) & 15];
    return r;
}

// Keep two heads live at a time while replaying the same lane-0 butterfly.
static __device__ __forceinline__ float lp174_dot4(const float4 q, const float4 k) {
    float acc = 0.0f;
    ggml_cuda_mad(acc, q.x, k.x);
    ggml_cuda_mad(acc, q.y, k.y);
    ggml_cuda_mad(acc, q.z, k.z);
    ggml_cuda_mad(acc, q.w, k.w);
    return acc;
}

static __device__ __forceinline__ float2 lp174_butterfly(const uint32_t * wp, const float4 * qt) {
    // Bit-reversed leaf order visits the same subtrees as the lane-0
    // butterfly. Keep each unfinished left subtree in a named register.
    float2 l0 = {}, l1 = {}, l2 = {}, l3 = {}, l4 = {};
    float2 sum = {};
#pragma unroll (1)
    for (unsigned i = 0; i < LP174_D/4; ++i) {
        const unsigned g = __brev(i) >> 27;
        const float4 k = lp174_group(wp, int(g));
        float2 v = make_float2(lp174_dot4(qt[g], k), lp174_dot4(qt[LP174_D/4 + g], k));
        if ((i & 1u) == 0) { l0 = v; continue; }
        v = make_float2(__fadd_rn(l0.x, v.x), __fadd_rn(l0.y, v.y));
        if ((i & 2u) == 0) { l1 = v; continue; }
        v = make_float2(__fadd_rn(l1.x, v.x), __fadd_rn(l1.y, v.y));
        if ((i & 4u) == 0) { l2 = v; continue; }
        v = make_float2(__fadd_rn(l2.x, v.x), __fadd_rn(l2.y, v.y));
        if ((i & 8u) == 0) { l3 = v; continue; }
        v = make_float2(__fadd_rn(l3.x, v.x), __fadd_rn(l3.y, v.y));
        if ((i & 16u) == 0) { l4 = v; continue; }
        sum = make_float2(__fadd_rn(l4.x, v.x), __fadd_rn(l4.y, v.y));
    }
    return sum;
}

// 0174c: row8 = rows 8-byte aligned -> 9 x uint2 loads, else 36 x uint16. skip_masked (LLAMA_KV_PAGED) is a template
// parameter so the default instance compiles as before 69d40d179 (a runtime flag cost ~3 % of a 125k decode step on sm_61)
template <bool row8, bool skip_masked, bool stream_keys = false>
static __global__ void lp174_indexer_rows_iq4nl(
        const float * __restrict__ Q, const char * __restrict__ K, const float * __restrict__ W, const half * __restrict__ M,
        float * __restrict__ dst, const int32_t * __restrict__ R, const int n_batch, const int n_kv,
        const size_t nb1, const size_t nbq1, const size_t nbq2, const size_t nbk2, const size_t nbw1, const size_t nbm1) {
    extern __shared__ float lp174_smem[];
    float4 * q_s = (float4 *) lp174_smem;                          // [n_batch][head][D/4]
    float  * w_s = lp174_smem + n_batch*LP174_NHEAD*LP174_D;       // [n_batch][head]
    for (int i = threadIdx.x; i < n_batch*LP174_NHEAD*(LP174_D/4); i += blockDim.x) {
        const int t = i / (LP174_NHEAD*(LP174_D/4));
        const int h = (i / (LP174_D/4)) % LP174_NHEAD;
        const int e = i % (LP174_D/4);
        q_s[i] = *(const float4 *) ((const char *) Q + t*nbq2 + h*nbq1 + e*sizeof(float4));
    }
    for (int i = threadIdx.x; i < n_batch*LP174_NHEAD; i += blockDim.x) {
        w_s[i] = *(const float *) ((const char *) W + (i/LP174_NHEAD)*nbw1 + (i%LP174_NHEAD)*sizeof(float));
    }
    __syncthreads();

    const int i_kv = blockIdx.x*blockDim.x + threadIdx.x;
    if (i_kv >= n_kv) {
        return;
    }

    // LLAMA_KV_PAGED: a pool that a token's mask hides scores -inf for that token without the dot products (the same
    // value: a finite score plus -inf), so in a batch of several sequences no token pays for the other sequences' pools
    if constexpr (skip_masked) {
        bool any = false;
        for (int t = 0; t < n_batch; ++t) {
            const float mv = __half2float(((const half *) ((const char *) M + t*nbm1))[i_kv]);
            any = any || !(isinf(mv) && mv < 0.0f);
        }
        if (!any) {
            for (int t = 0; t < n_batch; ++t) {
                ((float *) ((char *) dst + t*nb1))[i_kv] = -INFINITY;
            }
            return;
        }
    }

    const char * rowp = K + int64_t(R ? R[i_kv] : i_kv)*nbk2;
    // Each lane owns a row. Store the indexed packed words explicitly in
    // shared memory so a dynamic leaf index never creates a local array.
    __shared__ uint32_t row_words[lp174_words*lp174_threads];
    const lp174_packed_row wp{row_words + threadIdx.x};
    if constexpr (row8) {
#pragma unroll
        for (int i = 0; i < 9; ++i) {
            const uint2 * word = reinterpret_cast<const uint2 *>(rowp) + i;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_DP4A && !defined(GGML_USE_MUSA)
            const uint2 v = stream_keys ? __ldcs(word) : *word;
#else
            const uint2 v = *word;
#endif
            wp[2*i + 0] = v.x;
            wp[2*i + 1] = v.y;
        }
    } else {
        const uint16_t * row = (const uint16_t *) rowp;
#pragma unroll
        for (int i = 0; i < 18; ++i) {
            wp[i] = uint32_t(row[2*i]) | (uint32_t(row[2*i + 1]) << 16);
        }
    }

    for (int t = 0; t < n_batch; ++t) {
        if constexpr (skip_masked) {
            const float mv = __half2float(((const half *) ((const char *) M + t*nbm1))[i_kv]);
            if (isinf(mv) && mv < 0.0f) {
                ((float *) ((char *) dst + t*nb1))[i_kv] = -INFINITY;
                continue;
            }
        }
        const float4 * qt = q_s + t*LP174_NHEAD*(LP174_D/4);
        float score = 0.0f;
#pragma unroll (1)
        for (int h = 0; h < LP174_NHEAD; h += 2) {
            const float2 dot = lp174_butterfly(wp.data, qt + h*(LP174_D/4));
            const float sum0 = (dot.x > 0.0f) ? dot.x : 0.0f;
            const float sum1 = (dot.y > 0.0f) ? dot.y : 0.0f;
            score += sum0 * w_s[t*LP174_NHEAD + h];
            score += sum1 * w_s[t*LP174_NHEAD + h + 1];
        }
        const half * m_base = (const half *) ((const char *) M + t*nbm1);
        float * dst_base = (float *) ((char *) dst + t*nb1);
        dst_base[i_kv] = score + __half2float(m_base[i_kv]);
    }
}

