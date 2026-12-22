// Alex_C_T low-bit MMVQ dot products (Alex_C.T Pascal fork, D5 category "mmvq"). Opt-in: GGML_CUDA_MMVQ_LOWBIT=1.
// Fragment of ggml/src/ggml-cuda/mmvq.cu (included after vecdotq.cuh), not a standalone header.
//
// The same integer block sums as vec_dot_{iq2_xxs,iq2_xs,iq2_s,iq3_xxs,iq3_s}_q8_1 in vecdotq.cuh, computed with
// fewer instructions, followed by the same scale arithmetic, so the float result of every call is bit-identical:
// - signs: the byte mask (0xFF where the value is negative) is built in registers: each byte of the sign word holds
//   at most one set bit, adding 0x7F7F7F7F moves "nonzero" into the byte's top bit without carries, and one PRMT in
//   sign-replicate mode spreads that bit over the byte. This replaces __vcmpne4, which sm_61 emulates in several
//   instructions (a table lookup measured slower on a P5000);
// - signed dot: (g ^ m) - m is -g where m = 0xFF, so dp4a(g ^ m, u) + dp4a(m & 0x01010101, u) = dp4a((g ^ m) - m, u)
//   exactly, with two native dp4a in place of the emulated __vsub4 and one dp4a;
// - grid tables are read through the read-only data cache (__ldg), as the original code already does.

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

static __device__ __forceinline__ float vec_dot_iq2_xxs_q8_1_alex_c_t(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const block_iq2_xxs * bq2 = (const block_iq2_xxs *) vbq + kbx;

    const int q2 = get_int_b2(bq2->qs, iqs);
    const uint8_t * aux8 = (const uint8_t *) &q2;
    const uint32_t aux32 = get_int_b2(bq2->qs, iqs + 1);

    int sumi = 0;
#pragma unroll
    for (int k0 = 0; k0 < 8; k0 += 2) {
        const uint2 grid_pos = __ldg(&((const uint2 *) iq2xxs_grid)[aux8[k0/2]]);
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
        const uint2 grid_pos = __ldg(&((const uint2 *) iq2xs_grid)[q2[l0/2] & 0x1FF]);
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
        const uint2 grid_pos = __ldg(&((const uint2 *) iq2s_grid)[qs[l0/2] | ((qh << (8-l0)) & 0x300)]);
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
        const int g0 = __ldg(&iq3xxs_grid[q3[l0 + 0]]);
        const int g1 = __ldg(&iq3xxs_grid[q3[l0 + 1]]);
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
        const int g0 = __ldg(&iq3s_grid[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)]);
        const int g1 = __ldg(&iq3s_grid[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)]);
        const uint32_t sp = signs_packed_8[l0/2];
        const uint2 m = make_uint2(alex_c_t_byte_mask(((sp & 0x03) << 7) | ((sp & 0x0C) << 21)),
                                   alex_c_t_byte_mask(((sp & 0x30) << 3) | ((sp & 0xC0) << 17)));
        sumi = alex_c_t_signed_dp4a(g0, m.x, get_int_b4(bq8_1[iqs/2].qs, l0 + 0), sumi);
        sumi = alex_c_t_signed_dp4a(g1, m.y, get_int_b4(bq8_1[iqs/2].qs, l0 + 1), sumi);
    }

    sumi *= 1 + 2*((bq3->scales[iqs/4] >> ((iqs << 1) & 0x04)) & 0x0F);

    const float d = __half2float(bq3->d) * __low2float(bq8_1[iqs/2].ds);
    return d * sumi;
}
