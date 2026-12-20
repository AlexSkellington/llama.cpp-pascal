// Alex_C.T multi-column IQ4_XS mat-vec for sm_61 (MTP verify / small batches, 2..8 columns, dense, no ids, no fusion).
// Adapted from Strata's native_mmvq_iq4xs_r97_grp_kernel (MIT, see licenses/strata-MIT.txt): each IQ4_XS block is
// decoded once (codebook lookups) and reused for every column, and the columns' Q8_1 activations are staged in shared
// memory once per K step for all rows of the block. Credit: Alex_C.T.
//
// Same numbers as mul_mat_vec_q at its default shape: a row is summed by NW warps, thread `sub` of the row group takes
// blocks sub/8 + k*(4*NW) (the default K partition), the per-block float math is vec_dot_iq4_xs_q8_1's, warps > 0 hand
// their partial to warp 0 in warp order, and the final warp sum is the packed butterfly (bit-identical per value).
// Opt-in: GGML_CUDA_ALEXCT_MC=1. D5 category "mmvq".
#pragma once

#include "../../common.cuh"
#include "../../vecdotq.cuh"

static bool alexct_mc_on() {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_ALEXCT_MC"); return e != nullptr && atoi(e) != 0; }();
    return on;
}

template <int NCOLS, int NW>
__launch_bounds__(512, 1)
static __global__ void alexct_mmvq_iq4xs_mc(const void * __restrict__ vx, const void * __restrict__ vy, float * __restrict__ dst,
        const int blocks_per_row, const int nrows, const int stride_row_x, const int stride_col_y, const int stride_col_dst) {
    constexpr int GT      = NW*WARP_SIZE;     // threads per row group
    constexpr int NGRP    = 512/GT;           // rows per block
    constexpr int STEP_SB = 4*NW;             // IQ4_XS blocks per K step = one pass of the default K loop
    constexpr int S_BLKS  = 8*STEP_SB;        // Q8_1 blocks per column per step (one per thread of a group)
    __shared__ int   sxq[NCOLS][S_BLKS][9];   // +1 word: conflict-free column reads
    __shared__ float sxd[NCOLS][S_BLKS];
    __shared__ float partial[NW > 1 ? NGRP : 1][NW > 1 ? NW - 1 : 1][NCOLS][WARP_SIZE];

    const int tid  = threadIdx.x;
    const int grp  = tid / GT;
    const int sub  = tid % GT;
    const int warp = sub / WARP_SIZE;
    const int lane = sub % WARP_SIZE;
    const int row  = blockIdx.x*NGRP + grp;
    const int iqs  = 4*(sub % 8);
    const block_iq4_xs * x = (const block_iq4_xs *) vx + (int64_t) (row < nrows ? row : 0)*stride_row_x;
    const block_q8_1   * y = (const block_q8_1 *) vy;

    float tmp[NCOLS];
#pragma unroll
    for (int c = 0; c < NCOLS; ++c) {
        tmp[c] = 0.0f;
    }

    for (int kbase = 0; kbase < blocks_per_row; kbase += STEP_SB) {
        const int nq8 = 8*min(STEP_SB, blocks_per_row - kbase);
        __syncthreads();                                         // the previous step's reads are done
        for (int w = tid; w < NCOLS*S_BLKS*8; w += 512) {
            const int c = w / (S_BLKS*8), b = (w / 8) % S_BLKS, q = w % 8;
            if (b < nq8) {
                sxq[c][b][q] = get_int_b4(y[(int64_t) c*stride_col_y + 8*kbase + b].qs, q);
            }
        }
        for (int w = tid; w < NCOLS*S_BLKS; w += 512) {
            const int c = w / S_BLKS, b = w % S_BLKS;
            if (b < nq8) {
                sxd[c][b] = __low2float(y[(int64_t) c*stride_col_y + 8*kbase + b].ds);
            }
        }
        __syncthreads();
        const int kbx = kbase + sub/8;
        if (row < nrows && kbx < blocks_per_row) {
            const block_iq4_xs * bq4 = x + kbx;
            const int2 qa = *((const int2 *) (bq4->qs + 4*iqs) + 0);   // 0037: two 64-bit qs loads
            const int2 qb = *((const int2 *) (bq4->qs + 4*iqs) + 1);
            const int aux[4] = {qa.x, qa.y, qb.x, qb.y};
            int2 v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                v[j] = get_int_from_table_16(aux[j], kvalues_iq4nl);    // decoded once, used for every column
            }
            const int ls = ((bq4->scales_l[iqs/8] >> (iqs & 0x04)) & 0x0F) | (((bq4->scales_h >> (iqs/2)) & 0x03) << 4);
            const float dw = __half2float(bq4->d);
#pragma unroll
            for (int c = 0; c < NCOLS; ++c) {
                int sumi = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    sumi = ggml_cuda_dp4a(v[j].x, sxq[c][sub][j + 0], sumi);
                    sumi = ggml_cuda_dp4a(v[j].y, sxq[c][sub][j + 4], sumi);
                }
                sumi *= ls - 32;
                const float d = dw * sxd[c][sub];
                tmp[c] += d * sumi;
            }
        }
    }

    if constexpr (NW > 1) {
        if (warp > 0) {
#pragma unroll
            for (int c = 0; c < NCOLS; ++c) {
                partial[grp][warp - 1][c][lane] = tmp[c];
            }
        }
        __syncthreads();
        if (warp > 0) {
            return;
        }
#pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
#pragma unroll
            for (int l = 0; l < NW - 1; ++l) {
                tmp[c] += partial[grp][l][c][lane];
            }
        }
    }
    const float s = warp_reduce_sum_packed<WARP_SIZE>(tmp);
    constexpr int P = warp_reduce_packed_slots(NCOLS);
    const int slot = lane % (WARP_SIZE/P) == 0 ? lane / (WARP_SIZE/P) : P;
    if (slot < NCOLS && row < nrows) {
        dst[(int64_t) slot*stride_col_dst + row] = s;
    }
}

// true when launched; nw = the default kernel's warp count for this ncols (keeps the K partition and the bits)
static bool alexct_mmvq_iq4xs_mc_launch(const void * vx, const void * vy, float * dst, const int ncols_dst, const int nw,
        const int blocks_per_row, const int nrows, const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        cudaStream_t stream) {
    const auto go = [&](auto c_tag, auto nw_tag) -> bool {
        constexpr int C = decltype(c_tag)::value, W = decltype(nw_tag)::value;
        if (ncols_dst != C || nw != W) {
            return false;
        }
        constexpr int NGRP = 512/(W*WARP_SIZE);
        alexct_mmvq_iq4xs_mc<C, W><<<(nrows + NGRP - 1)/NGRP, 512, 0, stream>>>(vx, vy, dst, blocks_per_row, nrows,
            stride_row_x, stride_col_y, stride_col_dst);
        return true;
    };
    using W1 = std::integral_constant<int, 1>; using W2 = std::integral_constant<int, 2>;   // IQ4_XS defaults at 2..8 columns
    const auto by_nw = [&](auto c_tag) { return go(c_tag, W1{}) || go(c_tag, W2{}); };
    return by_nw(std::integral_constant<int, 2>{}) || by_nw(std::integral_constant<int, 3>{}) || by_nw(std::integral_constant<int, 4>{}) ||
           by_nw(std::integral_constant<int, 5>{}) || by_nw(std::integral_constant<int, 6>{}) || by_nw(std::integral_constant<int, 7>{}) ||
           by_nw(std::integral_constant<int, 8>{});
}
