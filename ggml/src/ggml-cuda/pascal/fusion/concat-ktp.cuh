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

// 0025 (Alex_C_T): the same tile walk when both sources are transposed views. With token rollback (rs_replay, used by drafting)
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
// 0025 (Alex_C_T): dim-0 concat of narrow rows, one thread per value and many rows per block. The launch shape gives i0 and i1, so
// there is no division, and all offsets fit in 32 bits (checked by the caller): a sixth of the code.
template <typename T>
static __global__ void Alex_C_T_concat_rows(const char * src0, const char * src1, char * dst, const int ne00, const int ne1,
        const int nb00, const int nb01, const int nb02, const int nb03, const int nb10, const int nb11, const int nb12, const int nb13,
        const int nb0, const int nb1, const int nb2, const int nb3) {
    const int i0 = threadIdx.x;
    const int i1 = blockIdx.x * blockDim.y + threadIdx.y;
    const int i2 = blockIdx.y;
    const int i3 = blockIdx.z;
    if (i1 >= ne1) {
        return;
    }
    const char * x = i0 < ne00 ? src0 + (i3*nb03 + i2*nb02 + i1*nb01 + i0*nb00) : src1 + (i3*nb13 + i2*nb12 + i1*nb11 + (i0 - ne00)*nb10);
    *(T *) (dst + (i3*nb3 + i2*nb2 + i1*nb1 + i0*nb0)) = *(const T *) x;
}
