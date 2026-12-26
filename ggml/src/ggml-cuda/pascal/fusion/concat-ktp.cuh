// 0025 / kt-prefill: dim-0 concat with a transposed src1.
// Alex_C.T Pascal fork, D5 category "fusion". Fragment of ggml/src/ggml-cuda/concat.cu: included there at its old position (it uses the definitions above that point), not a standalone header. Moved verbatim; docs/backend/pascal/fusion.md.
// local patch kt-prefill r3 (sm_61, GGML_CUDA_KTP_CONCAT=0 disables): dim-0 concat whose src1 is a transposed view
// (src1->nb[1] == element size), e.g. the GDN conv input concat(state, transpose(x)). The stock kernel walks i0 with
// consecutive threads, which reads src1 with a stride of one row per thread. Here a 32x32 tile is read along the
// contiguous dimension of each source and written along i0 through shared memory. Pure copy -> bit-identical.
template <typename T>
static __global__ void ktp_concat0_tr(const T * __restrict__ src0, const T * __restrict__ src1, T * __restrict__ dst,
        const int ne00, const int ne0, const int ne1, const int64_t s01, const int64_t s02, const int64_t s10,
        const int64_t s12, const int64_t s1, const int64_t s2) {
    __shared__ T tile[32][33];
    const int i0b = blockIdx.x*32, i1b = blockIdx.y*32;
    const int64_t i2 = blockIdx.z;
    const int tx = threadIdx.x, ty = threadIdx.y;
    src0 += i2*s02; src1 += i2*s12; dst += i2*s2;
#pragma unroll
    for (int j = 0; j < 32; j += 8) {
        {   // src1 part: consecutive threads walk i1 (contiguous in the transposed view)
            const int i0 = i0b + ty + j, i1 = i1b + tx;
            if (i0 >= ne00 && i0 < ne0 && i1 < ne1) {
                tile[tx][ty + j] = src1[(int64_t) (i0 - ne00)*s10 + i1];
            }
        }
        {   // src0 part: consecutive threads walk i0
            const int i0 = i0b + tx, i1 = i1b + ty + j;
            if (i0 < ne00 && i1 < ne1) {
                tile[ty + j][tx] = src0[(int64_t) i1*s01 + i0];
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 32; j += 8) {
        const int i0 = i0b + tx, i1 = i1b + ty + j;
        if (i0 < ne0 && i1 < ne1) {
            dst[(int64_t) i1*s1 + i0] = tile[ty + j][tx];
        }
    }
}

// 0243 (Alex_C_T): the same tile walk when both sources are transposed views. With token rollback (rs_replay, used by drafting)
// the conv history is gathered as columns too, so the kernel above did not apply and the stock one read both sources with a
// stride of one row per thread. Pure copy -> bit-identical.
template <typename T>
static __global__ void Alex_C_T_concat0_tr2(const T * __restrict__ src0, const T * __restrict__ src1, T * __restrict__ dst,
        const int ne00, const int ne0, const int ne1, const int64_t s00, const int64_t s02, const int64_t s10,
        const int64_t s12, const int64_t s1, const int64_t s2) {
    __shared__ T tile[32][33];
    const int i0b = blockIdx.x*32, i1b = blockIdx.y*32;
    const int64_t i2 = blockIdx.z;
    const int tx = threadIdx.x, ty = threadIdx.y;
    src0 += i2*s02; src1 += i2*s12; dst += i2*s2;
#pragma unroll
    for (int j = 0; j < 32; j += 8) {
        const int i0 = i0b + ty + j, i1 = i1b + tx; // consecutive threads walk i1, contiguous in both sources
        if (i0 < ne0 && i1 < ne1) {
            tile[tx][ty + j] = i0 < ne00 ? src0[(int64_t) i0*s00 + i1] : src1[(int64_t) (i0 - ne00)*s10 + i1];
        }
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 32; j += 8) {
        const int i0 = i0b + tx, i1 = i1b + ty + j;
        if (i0 < ne0 && i1 < ne1) {
            dst[(int64_t) i1*s1 + i0] = tile[ty + j][tx];
        }
    }
}

// local patch 0025: packed-row path for narrow strided CONCAT; original strided address calculation.
static bool lp0025_enabled() {
    static const bool on = PASCAL_ON("0025", kd_env_on("GGML_CUDA_LP0025"));
    return on;
}
// local patch 0025: packed-row kernel
template <typename T, int dim>
static __global__ void __launch_bounds__(CUDA_CONCAT_BLOCK_SIZE)
    lp0025_concat_packed(
        const char * src0,
        const char * src1,
              char * dst,
           int64_t   ne00,
           int64_t   ne01,
           int64_t   ne02,
           int64_t   ne03,
          uint64_t   nb00,
          uint64_t   nb01,
          uint64_t   nb02,
          uint64_t   nb03,
           int64_t /*ne10*/,
           int64_t /*ne11*/,
           int64_t /*ne12*/,
           int64_t /*ne13*/,
          uint64_t   nb10,
          uint64_t   nb11,
          uint64_t   nb12,
          uint64_t   nb13,
           int64_t   ne0,
           int64_t   ne1,
           int64_t /*ne2*/,
           int64_t /*ne3*/,
          uint64_t   nb0,
          uint64_t   nb1,
          uint64_t   nb2,
          uint64_t   nb3) {
    static_assert(dim >= 0 && dim <= 3, "dim must be in [0, 3]");

    const int64_t i3 = blockIdx.z;
    const int64_t i2 = blockIdx.y;
    const T * x;
    // lp0025: (i0, i1) flattened so one block copies many narrow rows. Host bounds n01 <= 2^30.
    const uint32_t n0 = (uint32_t) ne0;
    const uint32_t n01 = (uint32_t) (ne0 * ne1);
    for (uint32_t flat = blockIdx.x * blockDim.x + threadIdx.x;
         flat < n01; flat += blockDim.x * gridDim.x) {
        const int64_t i1 = flat / n0;
        const int64_t i0 = flat - (uint32_t) i1 * n0;
        if (i0 < ne00 && i1 < ne01 && i2 < ne02 && i3 < ne03) {
            x = (const T *)(src0 + i3*nb03 + i2*nb02 + i1*nb01 + i0*nb00);
        } else {
            if constexpr (dim == 0) {
                x = (const T *)(src1 + i3*nb13 + i2*nb12 + i1*nb11 + (i0 - ne00)*nb10);
            } else if constexpr (dim == 1) {
                x = (const T *)(src1 + i3*nb13 + i2*nb12 + (i1 - ne01)*nb11 + i0*nb10);
            } else if constexpr (dim == 2) {
                x = (const T *)(src1 + i3*nb13 + (i2 - ne02)*nb12 + i1*nb11 + i0*nb10);
            } else if constexpr (dim == 3) {
                x = (const T *)(src1 + (i3 - ne03)*nb13 + i2*nb12 + i1*nb11 + i0*nb10);
            }
        }

        T * y = (T *)(dst + i3*nb3 + i2*nb2 + i1*nb1 + i0*nb0);

        *y = *x;
    }
}

