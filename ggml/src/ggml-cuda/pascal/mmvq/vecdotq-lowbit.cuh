// Alex_C_T low-bit MMVQ dot products (Alex_C.T Pascal fork, D5 category "mmvq"). Opt-in: GGML_CUDA_MMVQ_LOWBIT=1.
// Fragment of ggml/src/ggml-cuda/mmvq.cu (included after vecdotq.cuh), not a standalone header.
//
// The same integer block sums as vec_dot_{iq2_xxs,iq2_xs,iq2_s,iq3_xxs,iq3_s}_q8_1 in vecdotq.cuh, computed with
// fewer instructions, followed by the same scale arithmetic, so the float result of every call is bit-identical:
// - signs: the byte mask (0xFF where the value is negative) is built in registers: each byte of the sign word holds
//   at most one set bit, adding 0x7F7F7F7F moves "nonzero" into the byte's top bit without carries, and one PRMT in
//   sign-replicate mode spreads that bit over the byte. This replaces __vcmpne4, which sm_61 emulates in several
//   instructions (a table lookup measured slower on a P5000);
// - signed dot: the IQ2 variants and IQ3_XXS use two DP4As instead of the emulated __vsub4 and one DP4A.
//   IQ3_S packs both signs before one DP4A, shortening the accumulator dependency chain;
// - grid tables are read through the read-only data cache (__ldg), as the original code already does; with
//   GGML_CUDA_MMVQ_LOWBIT=2 each block first copies its type's grid table into shared memory (1 to 8 KB, launched as
//   dynamic shared memory) and reads it from there. The values are the same, so the results stay bit-identical.

// Alex_C.T lowbit =2: bytes of the grid table of a type, 0 for the others
template <ggml_type type> static constexpr __host__ __device__ int alex_c_t_lowbit_grid_bytes() {
    return type == GGML_TYPE_IQ2_XXS ? 256*8 : type == GGML_TYPE_IQ2_XS ? 512*8 : type == GGML_TYPE_IQ2_S ? 1024*8 :
           type == GGML_TYPE_IQ3_XXS ? 256*4 : type == GGML_TYPE_IQ3_S ? 512*4 : 0;
}

extern __shared__ int alex_c_t_grid_smem[];   // the dynamic shared memory of the launch

// the launch gave the block at least `bytes` of dynamic shared memory: the table is there (the host sets it only for =2)
static __device__ __forceinline__ bool alex_c_t_grid_in_smem(const uint32_t bytes) {
    uint32_t n;
    asm("mov.u32 %0, %%dynamic_smem_size;" : "=r"(n));
    return n >= bytes;
}

static __device__ __forceinline__ uint2 alex_c_t_grid8(const uint64_t * grid, const int bytes, const int idx) {
    return alex_c_t_grid_in_smem(bytes) ? ((const uint2 *) alex_c_t_grid_smem)[idx] : __ldg(&((const uint2 *) grid)[idx]);
}
static __device__ __forceinline__ int alex_c_t_grid4(const uint32_t * grid, const int bytes, const int idx) {
    return alex_c_t_grid_in_smem(bytes) ? alex_c_t_grid_smem[idx] : (int) __ldg(&grid[idx]);
}

// at the start of the dense MMVQ kernel: every thread of the block copies its share of the table, then they meet
template <ggml_type type> static __device__ __forceinline__ void alex_c_t_lowbit_load_grid() {
    constexpr int bytes = alex_c_t_lowbit_grid_bytes<type>();
    if constexpr (bytes > 0) {
        if (alex_c_t_grid_in_smem(bytes)) {
            const int * src = type == GGML_TYPE_IQ2_XXS ? (const int *) iq2xxs_grid : type == GGML_TYPE_IQ2_XS ? (const int *) iq2xs_grid :
                              type == GGML_TYPE_IQ2_S ? (const int *) iq2s_grid : type == GGML_TYPE_IQ3_XXS ? (const int *) iq3xxs_grid :
                              (const int *) iq3s_grid;
            const int nthreads = blockDim.x*blockDim.y;
            for (int k = threadIdx.y*blockDim.x + threadIdx.x; k < bytes/4; k += nthreads) {
                alex_c_t_grid_smem[k] = __ldg(&src[k]);
            }
            __syncthreads();
        }
    }
}

// x has at most one set bit per byte: 0xFF in every byte of x that is nonzero, 0x00 elsewhere
static __device__ __forceinline__ int alex_c_t_byte_mask(const uint32_t x) {
    const uint32_t t = x + 0x7F7F7F7Fu;   // top bit of each byte set iff the byte was nonzero (no carry: at most 0xFF)
    uint32_t m;
    asm("prmt.b32 %0, %1, 0, 0xBA98;" : "=r"(m) : "r"(t));   // selector bit 3: replicate each byte's top bit
    return (int) m;
}

static __device__ __forceinline__ int alex_c_t_signed_dp4a(const int g, const int m, const int u, const int sumi) {
    return ggml_cuda_dp4a(m & 0x01010101, u, ggml_cuda_dp4a(g ^ m, u, sumi));
}

// IQ3_S magnitudes are in [1, 15], so subtracting one never borrows between bytes.
// Complementing gives the negative lanes, selected by the sign mask before the dot.
static __device__ __forceinline__ int alex_c_t_iq3_s_signed_grid(const int g, const int m) {
    const uint32_t grid = uint32_t(g);
    const uint32_t negative = ~(grid - 0x01010101u);
    const uint32_t mask = uint32_t(m);
    return int((grid & ~mask) | (negative & mask));
}

static __device__ __forceinline__ int alex_c_t_iq3_s_signed_dp4a(const int g, const int m, const int u, const int sumi) {
    return ggml_cuda_dp4a(alex_c_t_iq3_s_signed_grid(g, m), u, sumi);
}

static __device__ __forceinline__ float vec_dot_iq2_xxs_q8_1_alex_c_t(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const block_iq2_xxs * bq2 = (const block_iq2_xxs *) vbq + kbx;

    const int q2 = get_int_b2(bq2->qs, iqs);
    const uint8_t * aux8 = (const uint8_t *) &q2;
    const uint32_t aux32 = get_int_b2(bq2->qs, iqs + 1);

    int sumi = 0;
#pragma unroll
    for (int k0 = 0; k0 < 8; k0 += 2) {
        const uint2 grid_pos = alex_c_t_grid8(iq2xxs_grid, 256*8, aux8[k0/2]);
        const uint32_t signs = unpack_ksigns(aux32 >> (7 * k0 / 2));
        sumi = alex_c_t_signed_dp4a(grid_pos.x, alex_c_t_byte_mask(signs & 0x08040201), get_int_b4(bq8_1[iqs/2].qs, k0 + 0), sumi);
        sumi = alex_c_t_signed_dp4a(grid_pos.y, alex_c_t_byte_mask(signs & 0x80402010), get_int_b4(bq8_1[iqs/2].qs, k0 + 1), sumi);
    }

    const int ls = aux32 >> 27 | 1;
    sumi = sumi * ls / 8;
    const float d = __half2float(bq2->d) * __low2float(bq8_1[iqs/2].ds);
    return d * sumi;
}

static __device__ __forceinline__ float vec_dot_iq2_xs_q8_1_alex_c_t(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const block_iq2_xs * bq2 = (const block_iq2_xs *) vbq + kbx;

    const int2 q2_packed = make_int2(get_int_b2(bq2->qs, iqs + 0), get_int_b2(bq2->qs, iqs + 1));
    const uint16_t * q2 = (const uint16_t *) &q2_packed;
    const int ls0 = bq2->scales[iqs/2] & 0x0F;
    const int ls1 = bq2->scales[iqs/2] >> 4;

    int sumi0 = 0;
    int sumi1 = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint2 grid_pos = alex_c_t_grid8(iq2xs_grid, 512*8, q2[l0/2] & 0x1FF);
        const uint32_t signs = unpack_ksigns(q2[l0/2] >> 9);
        const uint2 m = make_uint2(alex_c_t_byte_mask(signs & 0x08040201), alex_c_t_byte_mask(signs & 0x80402010));
        const int u0 = get_int_b4(bq8_1[iqs/2].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs/2].qs, l0 + 1);
        if (l0 < 4) {
            sumi0 = alex_c_t_signed_dp4a(grid_pos.x, m.x, u0, sumi0);
            sumi0 = alex_c_t_signed_dp4a(grid_pos.y, m.y, u1, sumi0);
        } else {
            sumi1 = alex_c_t_signed_dp4a(grid_pos.x, m.x, u0, sumi1);
            sumi1 = alex_c_t_signed_dp4a(grid_pos.y, m.y, u1, sumi1);
        }
    }
    const int sumi = (sumi0*ls0 + sumi1*ls1 + (sumi0 + sumi1)/2)/4;
    const float d = __half2float(bq2->d) * __low2float(bq8_1[iqs/2].ds);
    return d * sumi;
}

static __device__ __forceinline__ float vec_dot_iq2_s_q8_1_alex_c_t(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const block_iq2_s * bq2 = (const block_iq2_s *) vbq + kbx;

    const int       qs_packed = get_int_b2(bq2->qs, iqs/2);
    const uint8_t * qs        = (const uint8_t *) &qs_packed;

    const int qh = bq2->qh[iqs/2];

    const int       signs_packed_32 = get_int_b2(bq2->qs, QK_K/32 + iqs/2);
    const uint8_t * signs_packed_8  = (const uint8_t *) &signs_packed_32;

    const int ls0 = bq2->scales[iqs/2] & 0x0F;
    const int ls1 = bq2->scales[iqs/2] >> 4;

    int sumi0 = 0;
    int sumi1 = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint2 grid_pos = alex_c_t_grid8(iq2s_grid, 1024*8, qs[l0/2] | ((qh << (8-l0)) & 0x300));
        const uint32_t sp = signs_packed_8[l0/2];
        const uint2 m = make_uint2(alex_c_t_byte_mask(((sp & 0x03) << 7) | ((sp & 0x0C) << 21)),
                                   alex_c_t_byte_mask(((sp & 0x30) << 3) | ((sp & 0xC0) << 17)));
        const int u0 = get_int_b4(bq8_1[iqs/2].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs/2].qs, l0 + 1);
        if (l0 < 4) {
            sumi0 = alex_c_t_signed_dp4a(grid_pos.x, m.x, u0, sumi0);
            sumi0 = alex_c_t_signed_dp4a(grid_pos.y, m.y, u1, sumi0);
        } else {
            sumi1 = alex_c_t_signed_dp4a(grid_pos.x, m.x, u0, sumi1);
            sumi1 = alex_c_t_signed_dp4a(grid_pos.y, m.y, u1, sumi1);
        }
    }
    const int sumi = (sumi0*ls0 + sumi1*ls1 + (sumi0 + sumi1)/2)/4;

    const float d = __half2float(bq2->d) * __low2float(bq8_1[iqs/2].ds);
    return d * sumi;
}

static __device__ __forceinline__ float vec_dot_iq3_xxs_q8_1_alex_c_t(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const block_iq3_xxs * bq3 = (const block_iq3_xxs *) vbq + kbx;

    const int2 q3_packed = make_int2(get_int_b2(bq3->qs, iqs), get_int_b2(bq3->qs, iqs+1));
    const uint8_t * q3 = (const uint8_t *) &q3_packed;
    const uint32_t aux32 = get_int_b2(bq3->qs, QK_K/16 + iqs/2);

    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int g0 = alex_c_t_grid4(iq3xxs_grid, 256*4, q3[l0 + 0]);
        const int g1 = alex_c_t_grid4(iq3xxs_grid, 256*4, q3[l0 + 1]);
        const uint32_t signs = unpack_ksigns(aux32 >> (7*l0/2));
        const uint2 m = make_uint2(alex_c_t_byte_mask(signs & 0x08040201), alex_c_t_byte_mask(signs & 0x80402010));
        sumi = alex_c_t_signed_dp4a(g0, m.x, get_int_b4(bq8_1[iqs/2].qs, l0 + 0), sumi);
        sumi = alex_c_t_signed_dp4a(g1, m.y, get_int_b4(bq8_1[iqs/2].qs, l0 + 1), sumi);
    }

    const int ls = aux32 >> 28;
    sumi = (ls*sumi + sumi/2)/2;
    const float d = __half2float(bq3->d) * __low2float(bq8_1[iqs/2].ds);
    return d * sumi;
}

struct pascal_iq3_s_w {
    int qs[8];   // signed weights, packed as bytes
    int scale;
    float d;
};

static __device__ __forceinline__ pascal_iq3_s_w pascal_iq3_s_unpack(
        const void * vbq, int kbx, int iqs) {
    const block_iq3_s * bq3 = (const block_iq3_s *) vbq + kbx;
    const int2 qs_packed = make_int2(get_int_b2(bq3->qs, iqs), get_int_b2(bq3->qs, iqs + 1));
    const uint8_t * qs = (const uint8_t *) &qs_packed;
    const int qh = bq3->qh[iqs/2];
    const int signs_packed = get_int_b2(bq3->signs, iqs/2);
    const uint8_t * signs8 = (const uint8_t *) &signs_packed;
    pascal_iq3_s_w w;
#pragma unroll
    for (int l = 0; l < 8; l += 2) {
        const int g0 = alex_c_t_grid4(iq3s_grid, 512*4, qs[l]     | ((qh << (8 - l)) & 0x100));
        const int g1 = alex_c_t_grid4(iq3s_grid, 512*4, qs[l + 1] | ((qh << (7 - l)) & 0x100));
        const uint32_t sp = signs8[l/2];
        w.qs[l]     = alex_c_t_iq3_s_signed_grid(g0, alex_c_t_byte_mask(((sp & 0x03) << 7) | ((sp & 0x0C) << 21)));
        w.qs[l + 1] = alex_c_t_iq3_s_signed_grid(g1, alex_c_t_byte_mask(((sp & 0x30) << 3) | ((sp & 0xC0) << 17)));
    }
    w.scale = 1 + 2*((bq3->scales[iqs/4] >> ((iqs << 1) & 0x04)) & 0x0F);
    w.d = __half2float(bq3->d);
    return w;
}

// Reuse one decoded IQ3_S block across a group of output columns.
template <int ncols>
static __device__ __forceinline__ void pascal_iq3_s_columns(
        const pascal_iq3_s_w & w, const block_q8_1 * y, uint32_t stride, float (&dots)[ncols]) {
    int sumi[ncols] = {};
#pragma unroll
    for (int l = 0; l < 8; ++l) {
#pragma unroll
        for (int col = 0; col < ncols; ++col) {
            sumi[col] = ggml_cuda_dp4a(w.qs[l], get_int_b4(y[col*stride].qs, l), sumi[col]);
        }
    }
#pragma unroll
    for (int col = 0; col < ncols; ++col) {
        const float d = w.d * __low2float(y[col*stride].ds);
        dots[col] = d * (sumi[col]*w.scale);
    }
}

static __device__ __forceinline__ float vec_dot_iq3_s_q8_1_alex_c_t(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const block_iq3_s * bq3 = (const block_iq3_s *) vbq + kbx;

    const int2      qs_packed = make_int2(get_int_b2(bq3->qs, iqs + 0), get_int_b2(bq3->qs, iqs + 1));
    const uint8_t * qs        = (const uint8_t *) &qs_packed;

    const int qh = bq3->qh[iqs/2];

    const int       signs_packed_32 = get_int_b2(bq3->signs, iqs/2);
    const uint8_t * signs_packed_8  = (const uint8_t *) &signs_packed_32;

    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int g0 = alex_c_t_grid4(iq3s_grid, 512*4, qs[l0 + 0] | ((qh << (8 - l0)) & 0x100));
        const int g1 = alex_c_t_grid4(iq3s_grid, 512*4, qs[l0 + 1] | ((qh << (7 - l0)) & 0x100));
        const uint32_t sp = signs_packed_8[l0/2];
        const uint2 m = make_uint2(alex_c_t_byte_mask(((sp & 0x03) << 7) | ((sp & 0x0C) << 21)),
                                   alex_c_t_byte_mask(((sp & 0x30) << 3) | ((sp & 0xC0) << 17)));
        sumi = alex_c_t_iq3_s_signed_dp4a(g0, m.x, get_int_b4(bq8_1[iqs/2].qs, l0 + 0), sumi);
        sumi = alex_c_t_iq3_s_signed_dp4a(g1, m.y, get_int_b4(bq8_1[iqs/2].qs, l0 + 1), sumi);
    }

    sumi *= 1 + 2*((bq3->scales[iqs/4] >> ((iqs << 1) & 0x04)) & 0x0F);

    const float d = __half2float(bq3->d) * __low2float(bq8_1[iqs/2].ds);
    return d * sumi;
}
