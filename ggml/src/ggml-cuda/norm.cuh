#include "common-context.cuh"

void ggml_cuda_op_norm(ggml_backend_cuda_context & ctx,
                       ggml_tensor *               dst,
                       ggml_tensor *               mul = nullptr,
                       ggml_tensor *               add = nullptr);

void ggml_cuda_op_group_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rms_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rms_norm_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * mul_tensor);

void ggml_cuda_op_rms_norm_scale_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * scale_tensor);

void ggml_cuda_op_rms_norm_fused_add(ggml_backend_cuda_context & ctx,
                                     ggml_tensor *               dst,
                                     ggml_tensor *               mul_tensor,
                                     ggml_tensor *               add_tensor);

void ggml_cuda_op_rms_norm_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_l2_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// local patch 0017
// q: also write the Q8_1 activation of mul there (or null). gate: add = (add->src + sh*sigmoid(gate)) + res, see lp0017_fuse_shexp
bool lp0017_add_rms_norm_mul(ggml_backend_cuda_context & ctx, ggml_tensor * add, ggml_tensor * rms, ggml_tensor * mul, void * q = nullptr);
bool lp0017_shexp_add_rms_norm_mul(ggml_backend_cuda_context & ctx, const ggml_tensor * sh, const ggml_tensor * gate, const ggml_tensor * moe,
                                   const ggml_tensor * res, ggml_tensor * add, ggml_tensor * rms, ggml_tensor * mul, void * q);

// local patch 0023 v3: shape-based gated normalization.
bool lp0023_gdn_gated_norm(ggml_backend_cuda_context & ctx,
        ggml_tensor *rms, ggml_tensor *weighted, ggml_tensor *silu, ggml_tensor *out, void *q = nullptr);
// [MUL by w ->] L2_NORM -> SCALE [-> MUL by f], w broadcasts over the rows, f is one value per channel/sample
void ggml_cuda_op_l2_clip(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * w, const ggml_tensor * l2_norm,
        const ggml_tensor * scale, const ggml_tensor * f, ggml_tensor * dst);

// local patch kt-prefill r3: RMS_NORM + MUL (2048 columns) that also writes the MMQ Q8_1 activation (layout = mmq_q8_1_ds_layout)
bool ktp_rms_norm_mul_q8mmq(ggml_backend_cuda_context & ctx, const ggml_tensor * rms, ggml_tensor * mul_node, void * q, int layout);
