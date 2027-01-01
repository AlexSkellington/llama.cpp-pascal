#pragma once

// Alex_C.T, 0256: decode / MTP verify flash attention for sm_61 with P.V on DP2A.
//
// The default path uses the 0111 / 0031 INT8 Q blocks and FP32 softmax. When q16 is selected, Q.K uses
// INT16 query blocks and DP2A. The value precision is selected independently. The FP32 tile expands V to FP32 (four stages of 8 rows, 8 KB each) and runs one
// FMA per value. Here V stays INT8, transposed to groups of 4 keys per dimension (all 32 rows in the same 8 KB, one stage), and
//
//   P[key]*d[key][block] = p16[key][block] * s[block],   s = p_max * d_max[block] / 32760,   p16 INT16
//   out[dim] += s * sum over 32 keys of p16*v8           two keys per DP2A, exact INT32 sum: |sum| <= 32*32760*128 < 2^31
//
// The rounding of p16 is the only approximation, at most half a step of p_max*d_max/32760 per key.
//
// Include after fattn-tile.cuh (lp111_* block readers).

static constexpr int   ALEXCT_PV_ROWS = 32;       // keys per tile
static constexpr float ALEXCT_PV_QMAX = 32760.0f; // INT16 range with room for the rounding of p*d
// Largest symmetric range representable by two signed bytes with radix 256.
static constexpr int ALEXCT_PV_DP4A_QMAX = 32639;

static constexpr __host__ __device__ int alexct_pv_nwarps(const int ncols) {
    return ncols <= 8 ? 4 : 8;
}

// 4 words of 4 bytes, row major -> column major (byte r of x[c] = byte c of old x[r])
static __device__ __forceinline__ void alexct_pv_transpose4(uint32_t * x) {
    const uint32_t a = (x[0] & 0x00FF00FFu) | ((x[1] << 8) & 0xFF00FF00u);
    const uint32_t b = ((x[0] >> 8) & 0x00FF00FFu) | (x[1] & 0xFF00FF00u);
    const uint32_t c = (x[2] & 0x00FF00FFu) | ((x[3] << 8) & 0xFF00FF00u);
    const uint32_t d = ((x[2] >> 8) & 0x00FF00FFu) | (x[3] & 0xFF00FF00u);
    x[0] = (a & 0xFFFFu) | (c << 16);
    x[1] = (b & 0xFFFFu) | (d << 16);
    x[2] = (a >> 16) | (c & 0xFFFF0000u);
    x[3] = (b >> 16) | (d & 0xFFFF0000u);
}

// shared memory tile of V: [8 groups of 4 keys][D dims] words, 4 dims per 128-bit access. With D = 256 a lane owns dims 8*lane + 0..7;
// the two halves of its dims are D/2 words apart, so that a warp reads consecutive words.
template <int D>
static constexpr __host__ __device__ int alexct_pv_v_index(const int dim4) { // dim4 = dim/4, result in int4
    return D == 256 ? (dim4 & 1)*(D/8) + (dim4 >> 1) : dim4;
}

// Ends a stage of the tile for the compiler. On sm_61 it adds no instruction. Without it ptxas mixes the shared memory reads and sums
// of consecutive column passes, and their values together need more than the 128 registers.
static __device__ __forceinline__ void alexct_pv_stage_fence() {
    __syncwarp();
}

// The loaders: a thread reads the same words of every nthr/per_row-th row, so that the addresses advance by constants
// (32-bit unsigned: the high word of an offset inside a tile is 0 and needs no register).

// 8 keys of one output dimension: INT16 P (4 pairs) x INT8 V (2 words of 4 keys)
static __device__ __forceinline__ int alexct_pv_dot8(const int4 & p, const int v0, const int v1, int acc) {
    acc = __dp2a_lo(p.x, v0, acc);
    acc = __dp2a_hi(p.y, v0, acc);
    acc = __dp2a_lo(p.z, v1, acc);
    return __dp2a_hi(p.w, v1, acc);
}

// K tile: words transposed to [word][row] with one FP32 scale per (block, row), as in lpdp4a_tile
template <int kt, int D, int nthr, int pitch, bool mapped>
static __device__ __forceinline__ void alexct_pv_load_K(const char * __restrict__ K, const int nb1,
        int * __restrict__ K_tile, const int * rows) {
    constexpr int words   = D/4;
    constexpr int wpi     = kt == GGML_TYPE_Q8_0 ? 1 : 2; // words per item: a 32-bit load holds one of Q8_0 or two of a nibble type
    constexpr int per_row = words/wpi;
    constexpr int wpb     = 8/wpi;                        // items per block
    constexpr int step    = nthr/per_row;
    static_assert(nthr % per_row == 0 && ALEXCT_PV_ROWS % step == 0, "bad K tile split");
    const int tid = threadIdx.y*32 + threadIdx.x, item = tid%per_row, block = item/wpb, j = item%wpb;
    const int r0 = tid/per_row;
    const char * blk = K + uint32_t(r0*nb1 + block*lp111_bsz(kt));
    int * dst = K_tile + r0;
#pragma unroll
    for (int row = 0; row < ALEXCT_PV_ROWS; row += step) {
        bool valid = true;
        if constexpr (mapped) {
            if (rows) {
                const int key = rows[r0 + row];
                valid = key >= 0;
                blk = K + int64_t(max(key, 0))*nb1 + block*lp111_bsz(kt);
            }
        }
        if constexpr (kt == GGML_TYPE_Q8_0) {
            dst[(block*8 + j)*pitch + row] = lp111_word<kt>(blk, j);
        } else {
            const int2 w = lp111_word_pair<kt>(blk, j);
            dst[(block*8 + j)*pitch     + row] = w.x;
            dst[(block*8 + j + 4)*pitch + row] = w.y;
        }
        if (j == 0) {
            ((float *) dst)[(words + block)*pitch + row] = valid ? lp111_dm<kt>(blk).x : 0.0f;
        }
        blk += uint32_t(step*nb1);
    }
}

// V tile: an item is 4 rows x 4 bytes of one block: 16 (Q8_0) or 32 (IQ4_NL) values. V_scale is [row][block].
template <int vt, int D, int nthr, bool mapped>
static __device__ __forceinline__ void alexct_pv_load_V(
        const char * __restrict__ V, const int nb1, int4 * __restrict__ V_tile, float * __restrict__ V_scale,
        const int * rows) {
    constexpr int nblk   = D/32;
    constexpr int per_b  = vt == GGML_TYPE_Q8_0 ? 8 : 4; // items per block
    constexpr int per_g  = nblk*per_b;                   // items per group of 4 rows
    constexpr int groups = ALEXCT_PV_ROWS/4;
    constexpr int step   = nthr/per_g;
    static_assert(nthr % per_g == 0, "bad V tile split");
    const int tid = threadIdx.y*32 + threadIdx.x, g0 = tid/per_g, b = (tid/per_b)%nblk, j = tid%per_b;
    if (step > groups && g0 >= groups) {
        return;
    }
    const char * blk = V + uint32_t(4*g0*nb1 + b*lp111_bsz(vt));
    int4  * dst   = V_tile + g0*(D/4) + alexct_pv_v_index<D>(8*b + j);
    float * scale = V_scale + 4*g0*nblk + b;
#pragma unroll
    for (int g = 0; g < groups; g += step) {
        uint32_t x[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            bool valid = true;
            if constexpr (mapped) {
                if (rows) {
                    const int key = rows[4*(g0 + g) + r];
                    valid = key >= 0;
                    blk = V + int64_t(max(key, 0))*nb1 + b*lp111_bsz(vt);
                }
            }
            x[r] = lp111_ld32(blk + lp111_qs_off(vt) + 4*j);
            if (j == 0) {
                scale[(4*g + r)*nblk] = valid ? lp111_dm<vt>(blk).x : 0.0f;
            }
            blk += uint32_t(nb1);
        }
        blk += uint32_t(4*(step - 1)*nb1);
        alexct_pv_transpose4(x);
        if constexpr (vt == GGML_TYPE_Q8_0) {
            dst[g*(D/4)] = make_int4(int(x[0]), int(x[1]), int(x[2]), int(x[3]));
        } else {
            const int2 w0 = get_int_from_table_16(int(x[0]), kvalues_iq4nl);
            const int2 w1 = get_int_from_table_16(int(x[1]), kvalues_iq4nl);
            const int2 w2 = get_int_from_table_16(int(x[2]), kvalues_iq4nl);
            const int2 w3 = get_int_from_table_16(int(x[3]), kvalues_iq4nl);
            constexpr int hi = alexct_pv_v_index<D>(4); // elements 16.. of the block
            dst[g*(D/4)]      = make_int4(w0.x, w1.x, w2.x, w3.x);
            dst[g*(D/4) + hi] = make_int4(w0.y, w1.y, w2.y, w3.y);
        }
    }
}

// ncols1 x ncols2 query columns per block, 32 keys per tile. fold: 6 heads of one K/V head share the 8 columns of ncols2 (0067).
// Arguments: fattn_kernel_t, byte strides (launch_fattn with T_K_stride = T_V_stride = char).
template <int kt, int vt, int D, int ncols1, int ncols2, bool fold, bool q16 = false, bool pv16 = true, bool pv8 = false, bool mapped = false>
__launch_bounds__(32*alexct_pv_nwarps(ncols1*ncols2), ncols1*ncols2 <= 8 ? 4 : 2)
static __global__ void alexct_fattn_dp2a_pv(
        const float2 * Q_f2,
        const char   * K_ptr,
        const char   * V_ptr,
        const half   * mask_ptr,
        const float  * sinks_ptr,
        const int    * KV_max_ptr,
        const int    * KV_rows_ptr, // compact indices, 0172 live-tile flags, or nullptr
        float        * dst_ptr,
        float2       * dst_meta_ptr,
        const float scale,
        const float max_bias,
        const float m0,
        const float m1,
        const uint32_t n_head_log2,
        const float logit_softcap,
        const int32_t ne00, const uint3   ne01, const int32_t ne02, const int32_t ne03,
                            const int32_t s01,  const int32_t s02,  const int32_t s03,
        const int32_t ne10, const int32_t ne11, const int32_t ne12, const int32_t ne13,
                            const int32_t nb11, const int32_t nb12, const int64_t nb13,
                            const int32_t nb21, const int32_t nb22, const int64_t nb23,
                            const int32_t ne31, const int32_t ne32, const int32_t ne33,
                            const int32_t s31,  const int64_t s32,  const int64_t s33,
        const fattn_bias_indexed bias) {
    GGML_UNUSED_VARS(sinks_ptr, max_bias, m0, m1, n_head_log2, logit_softcap, ne00, ne03, ne10, ne13, ne31, ne32, s32, bias);
#if defined(FLASH_ATTN_AVAILABLE) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_DP4A
    constexpr int ncols  = ncols1*ncols2;
    constexpr int nwarps = alexct_pv_nwarps(ncols);
    constexpr int nthr   = 32*nwarps;
    static_assert(!pv16 || !pv8);
    constexpr bool pv_quant = pv16 || pv8;
    // mapped template parameter: false for aligned dense KV, true for compact rows/partial tails/indexed bias
    constexpr int cpw    = (ncols + nwarps - 1)/nwarps;
    constexpr int columns = cpw*nwarps;     // query columns per warp
    constexpr int nrows  = ALEXCT_PV_ROWS;
    constexpr int words  = D/4;
    constexpr int nblk   = D/32;
    constexpr int dpl    = D/32;             // output dims per lane
    constexpr int qwords = q16 ? D/2 : words;
    constexpr int qst    = qwords + nblk;   // packed query words + scales
    constexpr int pitch  = nrows + 1;        // K tile row, padded against bank conflicts
    constexpr int ncols2_eff = fold ? 6 : ncols2;
    constexpr int ncols1_eff = fold ? ncols/6 : ncols1;
    constexpr int ncols_used = ncols1_eff*ncols2_eff;
    constexpr bool one_q = ncols2_eff % cpw == 0; // the columns of a warp belong to one query (one mask row)
    // The one-head tiles with rows keep the plain DP2A update. They do not spill, and stated rounding makes them run 1.7% more instructions.
    constexpr bool plain_update = mapped && ncols2 == 1;
    constexpr bool pv8_fence = pv8 && !q16 && mapped && D == 256 && cpw == 4;
    static_assert(D == 128 || D == 256, "bad head size");
    static_assert(ncols % nwarps == 0 || ncols2 == 1, "bad ncols");

    const int col_Q_0  = blockIdx.x*ncols1_eff;
    const int sequence = fold ? blockIdx.z/ne12 : blockIdx.z/(ne02/ncols2);
    const int head0    = fold ? (blockIdx.z%ne12)*6 : blockIdx.z*ncols2 - sequence*ne02;
    const int head_kv  = head0/(ne02/ne12);

    const float * Q = (const float *) (Q_f2 + int64_t(s03)*sequence + int64_t(s02)*head0);
    const char  * K = K_ptr + nb13*sequence + int64_t(nb12)*head_kv;
    const char  * V = V_ptr + nb23*sequence + int64_t(nb22)*head_kv;
    const half  * mask = mask_ptr ? mask_ptr + s33*(sequence%ne33) : nullptr;
    // launch_fattn zeroes both sequence strides only for explicit shared-cache rows.
    const bool indexed_rows = mapped && KV_rows_ptr && nb13 == 0 && nb23 == 0;
    const int * indices = indexed_rows ? KV_rows_ptr + int64_t(sequence)*ne11 : nullptr;

    // INT16 P: [column][4 groups of 8 keys][block] int4 (8 keys), in the place of the K tile once Q.K is done. One int4 of padding per
    // group keeps the writes (lane = key, one block) and the reads (lane = dims, one group) free of bank conflicts.
    constexpr int k_ints = (words + nblk)*pitch;
    constexpr int p_grp  = nblk + 1;            // int4 per group
    constexpr int p_col  = nrows/8*p_grp;       // int4 per column
    constexpr int p_ints = pv16 ? columns*p_col*4 : pv8 ? 2*columns*nblk*(nrows/4) : columns*nrows;
    constexpr float p_quant_max = pv16 ? ALEXCT_PV_QMAX : float(ALEXCT_PV_DP4A_QMAX);
    __align__(16) __shared__ int Q_tmp[columns*qst];
    __align__(16) __shared__ int KP_tile[k_ints > p_ints ? k_ints : p_ints];
    __shared__ int4  V_tile[nrows/4*(D/4)];
    __align__(16) __shared__ float V_scale[nrows*nblk];
    __align__(16) __shared__ float V_max[nblk]; // max |d| per block of the tile
    __align__(16) __shared__ float V_inv[nblk]; // ALEXCT_PV_QMAX / V_max

    // The wide tiles read their pointers from shared memory once per tile, or they would spill to local memory.
    constexpr bool ptr_shared = cpw > 2;
    // One narrow DP4A shape needs its mask pointer there too.
    constexpr bool mask_shared = ptr_shared || (pv8 && !q16 && !mapped && D == 256 && ncols == 8 && kt == GGML_TYPE_Q8_0 && vt == GGML_TYPE_Q8_0);
    __shared__ int4 ptrs[2]; // K, V, mask
    __shared__ int  row_map[mapped ? nrows : 1];
    __shared__ int  q_row[columns]; // mask row of each column
    if (mask_shared && threadIdx.x == 0 && threadIdx.y == 0) {
        ((const void **) ptrs)[0] = K;
        ((const void **) ptrs)[1] = V;
        ((const void **) ptrs)[2] = mask;
    }

    // what only the end of the kernel needs, kept out of the registers of the main loop
    __shared__ int4 at_end[nwarps];
    if (threadIdx.x == 0) {
        at_end[threadIdx.y] = make_int4(threadIdx.y*cpw, sequence, head0, col_Q_0);
    }

    float out[cpw][dpl] = {{0.0f}};
    float KQ_max[cpw];
    float KQ_sum[cpw];
#pragma unroll
    for (int jc = 0; jc < cpw; ++jc) {
        KQ_max[jc] = -FLT_MAX/2.0f;
        KQ_sum[jc] = 0.0f;
    }

    // Q -> INT8 blocks with one scale each, same rounding as lpdp4a_tile
#pragma unroll
    for (int jc0 = 0; jc0 < cpw; ++jc0) {
        const int  jc = jc0 + threadIdx.y*cpw, j = jc/ncols2_eff, head = jc%ncols2_eff;
        if (threadIdx.x == 0) {
            q_row[jc] = fastmodulo(col_Q_0 + j, ne01);
        }
        const bool used = jc < ncols_used && (!fold || col_Q_0 + j < int(ne01.z));
        const float * q = Q + int64_t(head)*(2*s02) + int64_t(fastmodulo(col_Q_0 + j, ne01))*(2*s01);
#pragma unroll
        for (int b = 0; b < nblk; ++b) {
            const float val  = used ? q[b*32 + threadIdx.x]*scale : 0.0f;
            const float amax = warp_reduce_max<32>(fabsf(val));
            if constexpr (q16) {
                const float d = amax*(1.0f/32767.0f);
                const int qi = d > 0.0f ? max(-32767, min(32767, __float2int_rn(val/d))) : 0;
                const uint32_t low = uint16_t(qi);
                const uint32_t high = __shfl_xor_sync(0xffffffffu, low, 1);
                if ((threadIdx.x & 1) == 0) {
                    Q_tmp[jc*qst + b*16 + threadIdx.x/2] = int(low | (high << 16));
                }
                if (threadIdx.x == 0) {
                    ((float *) Q_tmp)[jc*qst + qwords + b] = d;
                }
            } else {
                const float d    = amax/127.0f;
                const int   qi   = d > 0.0f ? max(-127, min(127, int(roundf(val/d)))) : 0;
                const uint32_t q0 = uint32_t(qi) & 255u;
                const uint32_t q1 = __shfl_sync(0xffffffffu, q0, (threadIdx.x & ~3) + 1);
                const uint32_t q2 = __shfl_sync(0xffffffffu, q0, (threadIdx.x & ~3) + 2);
                const uint32_t q3 = __shfl_sync(0xffffffffu, q0, (threadIdx.x & ~3) + 3);
                if (threadIdx.x%4 == 0) {
                    Q_tmp[jc*qst + b*8 + threadIdx.x/4] = int(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
                }
                if (threadIdx.x == 0) {
                    ((float *) Q_tmp)[jc*qst + qwords + b] = d;
                }
            }
        }
    }
    __syncthreads();

    const int k_max = KV_max_ptr ? KV_max_ptr[sequence*gridDim.x + blockIdx.x] : ne11;
    const int n32   = (ne11 + 31)/32;
    const uint8_t * live = KV_rows_ptr && !fold && !indexed_rows ? (const uint8_t *) KV_rows_ptr + (int64_t(sequence)*gridDim.x + blockIdx.x)*n32 : nullptr;
    auto next_tile = [&](int k) -> int { // 0172: skip the tiles without a visible key
        if (live != nullptr) {
            while (k < k_max && live[k/32] == 0) {
                k += gridDim.y*nrows;
            }
        }
        return k;
    };

    for (int k0 = next_tile(blockIdx.y*nrows); k0 < k_max; k0 = next_tile(k0 + gridDim.y*nrows)) {
        const char * K_t = K, * V_t = V;
        if constexpr (ptr_shared) {
            K_t = (const char *) ((const volatile unsigned long long *) ptrs)[0];
            V_t = (const char *) ((const volatile unsigned long long *) ptrs)[1];
        }
        const int * tile_rows = nullptr;
        if constexpr (mapped) {
            if (indices || k0 + nrows > k_max) {
                int row_index = -1;
                if (threadIdx.y == 0) {
                    const int row = k0 + threadIdx.x;
                    row_index = row < k_max ? (indices ? indices[row] : int(threadIdx.x)) : -1;
                    row_map[threadIdx.x] = row_index;
                }
                // Completely padded compact tiles do not need either weight load.
                if (!__syncthreads_or(row_index >= 0)) {
                    continue;
                }
                tile_rows = row_map;
            }
        }
        const int base = indexed_rows ? 0 : k0;
        if constexpr (mapped) {
            if (tile_rows) {
                alexct_pv_load_K<kt, D, nthr, pitch, true>(K_t + int64_t(base)*nb11, nb11, KP_tile, tile_rows);
                if constexpr (!q16 || pv_quant) {
                    alexct_pv_load_V<vt, D, nthr, true>(V_t + int64_t(base)*nb21, nb21, V_tile, V_scale, tile_rows);
                }
            } else {
                alexct_pv_load_K<kt, D, nthr, pitch, false>(K_t + int64_t(base)*nb11, nb11, KP_tile, nullptr);
                if constexpr (!q16 || pv_quant) {
                    alexct_pv_load_V<vt, D, nthr, false>(V_t + int64_t(base)*nb21, nb21, V_tile, V_scale, nullptr);
                }
            }
        } else {
            alexct_pv_load_K<kt, D, nthr, pitch, false>(K_t + int64_t(base)*nb11, nb11, KP_tile, nullptr);
            if constexpr (!q16 || pv_quant) {
                alexct_pv_load_V<vt, D, nthr, false>(V_t + int64_t(base)*nb21, nb21, V_tile, V_scale, nullptr);
            }
        }
        __syncthreads();

        if constexpr (pv_quant) {
            // largest |d| of each V block in this tile, one or two blocks per warp
#pragma unroll
            for (int b0 = 0; b0 < nblk; b0 += nwarps) {
                const int b = b0 + threadIdx.y;
                if (nwarps <= nblk || b < nblk) {
                    const float m = warp_reduce_max<32>(fabsf(V_scale[threadIdx.x*nblk + b]));
                    if (threadIdx.x == 0) {
                        V_max[b] = m;
                        V_inv[b] = m > 0.0f ? p_quant_max/m : 0.0f;
                    }
                }
            }
        }

        // lane = key
        float KQ[cpw] = {0.0f};
        constexpr int unroll_b = D == 256 && cpw > 2 ? (q16 ? 1 : 4) : nblk; // unrolled eight times, the wide tiles spill
        // Blocks per fence, 0 = none. Only the shapes that spill without one.
        constexpr bool qk_pair = q16 && mapped && ncols == 16;
        constexpr int qk_fence = D != 256 || pv16 ? 0 : pv8 && (cpw == 4 || qk_pair) ? 4 : qk_pair ? nblk : 0;
#pragma unroll (unroll_b)
        for (int b = 0; b < nblk; ++b) {
            if constexpr (qk_fence > 0) if (b % qk_fence == qk_fence/2) {
                alexct_pv_stage_fence();
            }
            int sum[cpw] = {0};
#pragma unroll
            for (int w = 0; w < 8; w += 2) {
                const int k0 = KP_tile[(b*8 + w + 0)*pitch + threadIdx.x];
                const int k1 = KP_tile[(b*8 + w + 1)*pitch + threadIdx.x];
#pragma unroll
                for (int jc = 0; jc < cpw; ++jc) {
                    const int qbase = (jc + threadIdx.y*cpw)*qst;
                    if constexpr (q16) {
                        const int4 q = *reinterpret_cast<const int4 *>(Q_tmp + qbase + b*16 + 2*w);
                        sum[jc] = __dp2a_lo(q.x, k0, sum[jc]);
                        sum[jc] = __dp2a_hi(q.y, k0, sum[jc]);
                        sum[jc] = __dp2a_lo(q.z, k1, sum[jc]);
                        sum[jc] = __dp2a_hi(q.w, k1, sum[jc]);
                    } else {
                        const int2 q = *reinterpret_cast<const int2 *>(Q_tmp + qbase + b*8 + w);
                        sum[jc] = ggml_cuda_dp4a(k0, q.x, sum[jc]);
                        sum[jc] = ggml_cuda_dp4a(k1, q.y, sum[jc]);
                    }
                }
            }
            const float dk = ((const float *) KP_tile)[(words + b)*pitch + threadIdx.x];
#pragma unroll
            for (int jc = 0; jc < cpw; ++jc) {
                KQ[jc] += float(sum[jc])*(dk*((const float *) Q_tmp)[(jc + threadIdx.y*cpw)*qst + qwords + b]);
            }
        }

        float pn[cpw]; // P relative to the largest P of the tile
        float ps[cpw]; // that largest P
        float out_scale[cpw]; // rescale of the sums so far, applied with the sums of this tile
        float m = 0.0f;
        // Both names are the same rows. Reading the array by name frees the register pair of the pointer, which only some shapes gain from.
        constexpr bool row_map_direct = D == 256 && (q16 ? (pv16 ? cpw == 4 : ncols == 16) : !fold && cpw == 4 && vt == GGML_TYPE_Q8_0);
        const half * mask_t = mask_shared ? (const half *) ((const volatile unsigned long long *) ptrs)[2] : mask;
#pragma unroll
        for (int jc = 0; jc < cpw; ++jc) {
            if (jc == 0 || !one_q) {
                const int query = ((const volatile int *) q_row)[jc + threadIdx.y*cpw];
                if constexpr (mapped) {
                    m = mask_t && k0 + threadIdx.x < k_max ?
                        __half2float(__ldg(mask_t + int64_t(query)*s31 + k0 + threadIdx.x)) : 0.0f;
                } else {
                    m = __half2float(__ldg(mask_t + int64_t(query)*s31 + k0 + threadIdx.x));
                }
            }
            float key_bias = m;
            if constexpr (mapped) {
                if (tile_rows && (row_map_direct ? row_map : tile_rows)[threadIdx.x] < 0) {
                    key_bias = -INFINITY;
                } else if (bias.bias_idxs) {
                    const int col = jc + threadIdx.y*cpw;
                    key_bias = bias.for_head(int64_t(sequence)*ne01.z, head0 + col%ncols2_eff)
                                   .add(m, q_row[col], k0 + threadIdx.x);
                }
            }
            KQ[jc] += key_bias;

            const float tile_max = warp_reduce_max<32>(KQ[jc]);
            const float max_new  = fmaxf(KQ_max[jc], tile_max + FATTN_KQ_MAX_OFFSET);
            const float rescale  = expf(KQ_max[jc] - max_new);
            KQ_max[jc] = max_new;
            const float weight = expf(KQ[jc] - max_new);
            KQ_sum[jc] = KQ_sum[jc]*rescale + weight;
            if constexpr (pv16 && !plain_update) {
                out_scale[jc] = rescale;
            } else {
#pragma unroll
                for (int i = 0; i < dpl; ++i) {
                    out[jc][i] *= rescale;
                }
            }
            if constexpr (pv_quant) {
                ps[jc] = expf(tile_max - max_new);
                pn[jc] = expf(KQ[jc] - (tile_max >= -FLT_MAX ? tile_max : 0.0f)); // all keys masked: 0
            } else {
                pn[jc] = weight;
            }
        }
        // The FP32 value path needs no V-scale reduction. Let the query
        // warps start scoring before issuing V loads, then join at the P handoff.
        if constexpr (q16 && !pv_quant) {
            const char * values = ptr_shared ? (const char *) ((const volatile unsigned long long *) ptrs)[1] : V;
            if (tile_rows) {
                alexct_pv_load_V<vt, D, nthr, true>(values + int64_t(base)*nb21, nb21, V_tile, V_scale, tile_rows);
            } else {
                alexct_pv_load_V<vt, D, nthr, false>(values + int64_t(base)*nb21, nb21, V_tile, V_scale, nullptr);
            }
        }
        __syncthreads(); // V is ready and all warps have finished reading K.

        if constexpr (pv16) {
            // INT16 P*d
            int16_t * p16 = (int16_t *) KP_tile + (threadIdx.y*cpw*p_col + threadIdx.x/8*p_grp)*8 + threadIdx.x%8;
#pragma unroll
            for (int b = 0; b < nblk; ++b) {
                const float dn = V_scale[threadIdx.x*nblk + b]*V_inv[b];
#pragma unroll
                for (int jc = 0; jc < cpw; ++jc) {
                    // adding 1.5*2^23 rounds to the nearest integer and leaves it in the low bits: no conversion (quarter rate)
                    const float r = __fmaf_rn(pn[jc], dn, 12582912.0f);
                    p16[(jc*p_col + b)*8] = int16_t(__float_as_int(r));
                }
            }
            __syncthreads();
    
            // lane = dims dpl*lane + 0..dpl-1, all in one block. The wide tiles take the dims in two passes: one pass would hold
            // cpw*dpl sums beside as many outputs, more than the 128 registers.
            const int   block = threadIdx.x*dpl/32;
            const float dmax  = V_max[block]*(1.0f/ALEXCT_PV_QMAX);
            constexpr int cols_per_pass = q16 && cpw > 2 ? 2 : cpw;
            constexpr int dpp = cpw > 2 ? 4 : dpl;
            // The sums are exact integers, so the fence changes the schedule and never the result.
            constexpr bool col_fence = q16 && D == 256 && cpw > 2 && (mapped || (cpw == 3 && !fold));
            const auto accumulate = [&](auto start) {
                constexpr int first = decltype(start)::value;
                constexpr int pass_cols = cpw - first < cols_per_pass ? cpw - first : cols_per_pass;
                if constexpr (col_fence) {
                    alexct_pv_stage_fence();
                }
#pragma unroll
                for (int d0 = 0; d0 < dpl; d0 += dpp) {
                    int acc[pass_cols][dpp];
#pragma unroll
                    for (int jc = 0; jc < pass_cols; ++jc) {
#pragma unroll
                        for (int i = 0; i < dpp; ++i) {
                            acc[jc][i] = 0;
                        }
                    }
#pragma unroll
                    for (int g = 0; g < nrows/8; ++g) {
                        int4 p[pass_cols];
#pragma unroll
                        for (int jc = 0; jc < pass_cols; ++jc) {
                            p[jc] = ((const int4 *) KP_tile)[threadIdx.y*cpw*p_col + block + (first + jc)*p_col + g*p_grp];
                        }
#pragma unroll
                        for (int i0 = 0; i0 < dpp; i0 += 4) {
                            const int  at = alexct_pv_v_index<D>(threadIdx.x*(dpl/4) + (d0 + i0)/4);
                            const int4 v0 = V_tile[(2*g + 0)*(D/4) + at];
                            const int4 v1 = V_tile[(2*g + 1)*(D/4) + at];
#pragma unroll
                            for (int jc = 0; jc < pass_cols; ++jc) {
                                acc[jc][i0 + 0] = alexct_pv_dot8(p[jc], v0.x, v1.x, acc[jc][i0 + 0]);
                                acc[jc][i0 + 1] = alexct_pv_dot8(p[jc], v0.y, v1.y, acc[jc][i0 + 1]);
                                acc[jc][i0 + 2] = alexct_pv_dot8(p[jc], v0.z, v1.z, acc[jc][i0 + 2]);
                                acc[jc][i0 + 3] = alexct_pv_dot8(p[jc], v0.w, v1.w, acc[jc][i0 + 3]);
                            }
                        }
                    }
#pragma unroll
                    for (int jc = 0; jc < pass_cols; ++jc) {
                        const float s = ps[first + jc]*dmax;
#pragma unroll
                        for (int i = 0; i < dpp; ++i) {
                            // Fixed rounding. Left to fast math, the compiler version and the shape of the loops pick which product
                            // is fused, and the last bit of the output changes with it. The mapped tiles fuse the sum for all columns
                            // of a warp but the last one, as CUDA 12.9 compiled them before the rounding was fixed.
                            float & o = out[first + jc][d0 + i];
                            if constexpr (plain_update) {
                                o += s*float(acc[jc][i]);
                            } else if (mapped && first + jc < cpw - 1) {
                                o = __fmaf_rn(s, float(acc[jc][i]), __fmul_rn(o, out_scale[first + jc]));
                            } else {
                                o = __fmaf_rn(o, out_scale[first + jc], __fmul_rn(s, float(acc[jc][i])));
                            }
                        }
                    }
                }
            };
            accumulate(std::integral_constant<int, 0>{});
            if constexpr (cols_per_pass < cpw) {
                accumulate(std::integral_constant<int, cols_per_pass>{});
            }
        } else if constexpr (pv8) {
            static_assert(cpw <= 4);
            // Store the rounded P*d as hi*256 + lo, with two signed byte planes.
            // A warp packs four keys without changing the order of the V tile.
            constexpr int groups = nrows/4;
            constexpr int group_unroll = pv8_fence ? groups : 2;
            constexpr int p_stride = nblk*groups;
            constexpr int cols_per_pass = cpw >= 4 ? 2 : 1;
            const int column = threadIdx.y*cpw;
            const int key = threadIdx.x;
            const int start = key & ~3;
            // Only the first lane of four uses the other three. A fixed distance needs no register for the source lane.
            constexpr bool shfl_fixed = D == 256 && (q16 ? qk_pair : (ncols == 8 || ncols == 32) && !(mapped && fold));
            int2 * const packed_p = reinterpret_cast<int2 *>(KP_tile);
#pragma unroll (1)
            for (int b = 0; b < nblk; ++b) {
                const float d = V_scale[key*nblk + b]*V_inv[b];
#pragma unroll
                for (int jc = 0; jc < cpw; ++jc) {
                    const int q = __float2int_rn(pn[jc]*d);
                    const int bounded = max(-ALEXCT_PV_DP4A_QMAX, min(ALEXCT_PV_DP4A_QMAX, q));
                    const int hi = (bounded + 128) >> 8;
                    const uint32_t bytes = uint32_t(uint8_t(bounded - 256*hi)) | (uint32_t(uint8_t(hi)) << 8);
                    const uint32_t p1 = shfl_fixed ? __shfl_down_sync(0xffffffffu, bytes, 1) : __shfl_sync(0xffffffffu, bytes, start + 1);
                    const uint32_t p2 = shfl_fixed ? __shfl_down_sync(0xffffffffu, bytes, 2) : __shfl_sync(0xffffffffu, bytes, start + 2);
                    const uint32_t p3 = shfl_fixed ? __shfl_down_sync(0xffffffffu, bytes, 3) : __shfl_sync(0xffffffffu, bytes, start + 3);
                    if ((key & 3) == 0) {
                        const int lo_word = int(__byte_perm(bytes | (p1 << 16), p2 | (p3 << 16), 0x6420));
                        const int hi_word = int(__byte_perm(bytes | (p1 << 16), p2 | (p3 << 16), 0x7531));
                        packed_p[(column + jc)*p_stride + b*groups + key/4] = make_int2(lo_word, hi_word);
                    }
                }
            }
            __syncthreads();
            const int block = threadIdx.x*dpl/32;
            const float v_scale = V_max[block]*(1.0f/p_quant_max);
            // Finish a small group of columns before opening accumulators for the next group.
            const auto accumulate = [&](auto first) {
                constexpr int start_col = decltype(first)::value;
                constexpr int count = cpw - start_col < cols_per_pass ? cpw - start_col : cols_per_pass;
                if constexpr (pv8_fence) {
                    alexct_pv_stage_fence();
                }
#pragma unroll
                for (int d0 = 0; d0 < dpl; d0 += 4) {
                    if (pv8_fence && d0 > 0) {
                        alexct_pv_stage_fence();
                    }
                    int lo[count][4] = {};
                    int hi[count][4] = {};
                    const int at = alexct_pv_v_index<D>(threadIdx.x*(dpl/4) + d0/4);
#pragma unroll (group_unroll)
                    for (int g = 0; g < groups; ++g) {
                        const int4 v = V_tile[g*(D/4) + at];
                        const int values[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                        for (int jc = 0; jc < count; ++jc) {
                            const int2 ab = packed_p[(column + start_col + jc)*p_stride + block*groups + g];
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                lo[jc][i] = ggml_cuda_dp4a(ab.x, values[i], lo[jc][i]);
                                hi[jc][i] = ggml_cuda_dp4a(ab.y, values[i], hi[jc][i]);
                            }
                        }
                    }
#pragma unroll
                    for (int jc = 0; jc < count; ++jc) {
                        const float s = ps[start_col + jc]*v_scale;
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            out[start_col + jc][d0 + i] += s*float(lo[jc][i] + 256*hi[jc][i]);
                        }
                    }
                }
            };
            accumulate(std::integral_constant<int, 0>{});
            if constexpr (cols_per_pass < cpw) {
                accumulate(std::integral_constant<int, cols_per_pass>{});
            }
            if constexpr (2*cols_per_pass < cpw) {
                accumulate(std::integral_constant<int, 2*cols_per_pass>{});
            }
        } else {
            float * probabilities = reinterpret_cast<float *>(KP_tile);
#pragma unroll
            for (int jc = 0; jc < cpw; ++jc) {
                probabilities[(threadIdx.y*cpw + jc)*nrows + threadIdx.x] = pn[jc];
            }
            __syncthreads();
            const int block = threadIdx.x*dpl/32;
#pragma unroll
            for (int group = 0; group < nrows/4; ++group) {
                float d[4];
#pragma unroll
                for (int row = 0; row < 4; ++row) {
                    d[row] = V_scale[(4*group + row)*nblk + block];
                }
#pragma unroll
                for (int i0 = 0; i0 < dpl; i0 += 4) {
                    const int idx = alexct_pv_v_index<D>(threadIdx.x*(dpl/4) + i0/4);
                    const int4 src = V_tile[group*(D/4) + idx];
                    const int words_v[4] = {src.x, src.y, src.z, src.w};
#pragma unroll
                    for (int row = 0; row < 4; ++row) {
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float val = __fmul_rn(d[row], float(int8_t(uint32_t(words_v[i]) >> (8*row))));
#pragma unroll
                            for (int jc = 0; jc < cpw; ++jc) {
                                const float prob = probabilities[(threadIdx.y*cpw + jc)*nrows + 4*group + row];
                                out[jc][i0 + i] = __fmaf_rn(prob, val, out[jc][i0 + i]);
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    const int4 e = at_end[threadIdx.y]; // first column, sequence, first head, first query
#pragma unroll
    for (int jc0 = 0; jc0 < cpw; ++jc0) {
        const int   j   = (e.x + jc0)/ncols2_eff, c = (e.x + jc0)%ncols2_eff;
        const float sum = warp_reduce_sum<32>(KQ_sum[jc0]);
        if (e.x + jc0 >= ncols_used || e.w + j >= int(ne01.z)) {
            return;
        }
        const float s    = gridDim.y == 1 ? (mapped && sum == 0.0f ? 0.0f : 1.0f/sum) : 1.0f;
        const int   jdst = ((e.y*int(ne01.z) + e.w + j)*ne02 + e.z + c)*gridDim.y + blockIdx.y;
        float * dst = dst_ptr + int64_t(jdst)*D + threadIdx.x*dpl;
#pragma unroll
        for (int i = 0; i < dpl; i += 4) {
            *(float4 *) (dst + i) = make_float4(out[jc0][i]*s, out[jc0][i + 1]*s, out[jc0][i + 2]*s, out[jc0][i + 3]*s);
        }
        if (gridDim.y != 1 && threadIdx.x == 0) {
            dst_meta_ptr[jdst] = make_float2(KQ_max[jc0], sum);
        }
    }
#else
    GGML_UNUSED_VARS(Q_f2, K_ptr, V_ptr, mask_ptr, KV_max_ptr, KV_rows_ptr, dst_ptr, dst_meta_ptr, scale, ne01, ne02, s01, s02, s03,
        ne11, ne12, nb11, nb12, nb13, nb21, nb22, nb23, ne33, s31, s33);
    NO_DEVICE_CODE;
#endif // FLASH_ATTN_AVAILABLE && sm_61
}
