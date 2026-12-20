// ggml_get_rows_raw: whole rows byte for byte (LLAMA_KV_PAGED).
// Alex_C.T Pascal fork, D5 category "fit". Fragment of ggml/src/ggml-cuda/getrows.cu: included there at its old position (it uses the definitions above that point), not a standalone header. Moved verbatim; docs/backend/pascal/fit.md.
// ggml_get_rows_raw: copy whole rows of src0 byte for byte (the result keeps the type of src0)
template <typename word_t>
static __global__ void k_get_rows_raw(
        const char * __restrict__ src0, const int32_t * __restrict__ src1, char * __restrict__ dst,
        const int64_t n_words, const int64_t ne10, const int64_t ne11,
        const size_t nb01, const size_t nb02, const size_t nb03,
        const size_t nb10, const size_t nb11, const size_t nb12,
        const size_t nb1, const size_t nb2, const size_t nb3) {
    const int64_t i10 = blockIdx.x;
    const int64_t i11 = blockIdx.y;
    const int64_t i12 = blockIdx.z;

    const int64_t i01 = *(const int32_t *) ((const char *) src1 + i10*nb10 + i11*nb11 + i12*nb12);

    const word_t * src = (const word_t *) (src0 + i01*nb01 + i11*nb02 + i12*nb03);
          word_t * out = (      word_t *) (dst  + i10*nb1  + i11*nb2  + i12*nb3);

    for (int64_t i = threadIdx.x; i < n_words; i += blockDim.x) {
        out[i] = src[i];
    }
    GGML_UNUSED(ne10);
    GGML_UNUSED(ne11);
}

static void ggml_cuda_op_get_rows_raw(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    const size_t rs = ggml_row_size(src0->type, ne00);
    GGML_ASSERT(ne10 <= INT32_MAX && ne11 <= 65535 && ne12 <= 65535);

    const dim3 grid((unsigned) ne10, (unsigned) ne11, (unsigned) ne12);
    const char    * s0 = (const char *) src0->data;
    const int32_t * s1 = (const int32_t *) src1->data;
    char          * d  = (char *) dst->data;

    const bool w4 = rs % 4 == 0 && nb01 % 4 == 0 && nb02 % 4 == 0 && nb03 % 4 == 0 && nb1 % 4 == 0 && nb2 % 4 == 0 &&
        nb3 % 4 == 0 && (uintptr_t) s0 % 4 == 0 && (uintptr_t) d % 4 == 0;
    if (w4) {
        const int64_t n = rs / 4;
        k_get_rows_raw<uint32_t><<<grid, (unsigned) std::min<int64_t>(256, std::max<int64_t>(32, n)), 0, ctx.stream()>>>(
            s0, s1, d, n, ne10, ne11, nb01, nb02, nb03, nb10, nb11, nb12, nb1, nb2, nb3);
    } else {
        k_get_rows_raw<uint8_t><<<grid, 256, 0, ctx.stream()>>>(
            s0, s1, d, (int64_t) rs, ne10, ne11, nb01, nb02, nb03, nb10, nb11, nb12, nb1, nb2, nb3);
    }
}

