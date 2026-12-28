// Alex_C_T Pascal Tier-3 FP32/FFMA fused matmul (Alex_C.T Pascal fork, D5 category "mmq", patch 0233).
// Eliminates the VRAM F16/BF16 -> F32 dequant pass before cublasSgemm for mid-N (9..160) and accelerates skinny-M F32
// routers (9..48) on Pascal sm_61. Controlled by GGML_CUDA_FFMA_PASCAL (default on; =0 off).
#pragma once

#include "../common-all.cuh"

bool ggml_cuda_alex_c_t_ffma_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        ggml_tensor * dst);
