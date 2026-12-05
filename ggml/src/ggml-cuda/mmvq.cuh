#include "common.cuh"

#define MMVQ_MAX_BATCH_SIZE 8 // Max. batch size for which to use MMVQ kernels.
// local patch 0062: MUL_MAT_ID (MoE kernel) token cap, separate from the dense MMVQ cap
#ifndef MMVQ_MOE_MAX_BATCH_SIZE
#define MMVQ_MOE_MAX_BATCH_SIZE 16
#endif

bool ggml_cuda_should_use_mmvq(enum ggml_type type, int cc, int64_t ne11);

// Returns the maximum batch size for which MMVQ should be used for MUL_MAT_ID,
// based on the quantization type and GPU architecture (compute capability).
int get_mmvq_mmid_max_batch(ggml_type type, int cc);
bool ggml_cuda_should_use_pascal_iq4_mmvq(const ggml_tensor * dst, int cc);

void ggml_cuda_mul_mat_vec_q(ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion = nullptr);

void ggml_cuda_op_mul_mat_vec_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream);

// local patch 0018: run several MMVQ nodes on one shared Q8_1 activation; caller validates all dispatch/alias rules.
void lp0018_mul_mat_vec_q_group(ggml_backend_cuda_context & ctx, ggml_tensor * const * nodes, int n);
void kd_mul_mat_vec_q_prequant(ggml_backend_cuda_context & ctx, ggml_tensor * node, const void * q); // local patch kd-fuse
