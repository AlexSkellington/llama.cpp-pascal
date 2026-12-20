// packed GLU input quantized to Q8_1 for MMQ.
// Alex_C.T Pascal fork, D5 category "fusion". Fragment of ggml/src/ggml-cuda/quantize.cu: included there at its old position (it uses the definitions above that point), not a standalone header. Moved verbatim; docs/backend/pascal/fusion.md.
void quantize_glu_mmq_q8_1_cuda(
        const ggml_tensor * glu, const int32_t * ids, void * vy, ggml_type type_src0, int64_t ne0,
        int64_t ne1, int64_t ne2, int64_t ne3, cudaStream_t stream) {
    const ggml_tensor * gate = glu->src[0];
    const ggml_tensor * up   = glu->src[1] != nullptr ? glu->src[1] : gate;

    const float * gate_d = (const float *) gate->data;
    const float * up_d   = (const float *) up->data;
    if (glu->src[1] == nullptr) {
        // packed GLU input: gate and up are the two halves of a single tensor
        const bool swapped = ggml_get_op_params_i32(glu, 1);
        gate_d += swapped ? glu->ne[0] : 0;
        up_d   += swapped ? 0 : glu->ne[0];
    }

    const int64_t gs01 = gate->nb[1] / sizeof(float);
    const int64_t gs02 = gate->nb[2] / sizeof(float);
    const int64_t gs03 = gate->nb[3] / sizeof(float);
    const int64_t us01 = up->nb[1] / sizeof(float);
    const int64_t us02 = up->nb[2] / sizeof(float);
    const int64_t us03 = up->nb[3] / sizeof(float);

    const float alpha = ggml_get_op_params_f32(glu, 2);
    const float limit = ggml_get_op_params_f32(glu, 3);
    switch (ggml_get_glu_op(glu)) {
        case GGML_GLU_OP_SWIGLU:
            quantize_mmq_q8_1_cuda_impl<float, GGML_GLU_OP_SWIGLU>(gate_d, ids, vy, type_src0,
                glu->ne[0], gs01, gs02, gs03, ne0, ne1, ne2, ne3, stream, up_d, us01, us02, us03);
            break;
        case GGML_GLU_OP_GEGLU:
            quantize_mmq_q8_1_cuda_impl<float, GGML_GLU_OP_GEGLU>(gate_d, ids, vy, type_src0,
                glu->ne[0], gs01, gs02, gs03, ne0, ne1, ne2, ne3, stream, up_d, us01, us02, us03);
            break;
        case GGML_GLU_OP_SWIGLU_OAI:
            quantize_mmq_q8_1_cuda_impl<float, GGML_GLU_OP_SWIGLU_OAI>(gate_d, ids, vy, type_src0,
                glu->ne[0], gs01, gs02, gs03, ne0, ne1, ne2, ne3, stream, up_d, us01, us02, us03, alpha, limit);
            break;
        case GGML_GLU_OP_SWIGLU_CLAMP:
            quantize_mmq_q8_1_cuda_impl<float, GGML_GLU_OP_SWIGLU_CLAMP>(gate_d, ids, vy, type_src0,
                glu->ne[0], gs01, gs02, gs03, ne0, ne1, ne2, ne3, stream, up_d, us01, us02, us03, alpha, limit);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

