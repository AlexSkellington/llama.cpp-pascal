#pragma once

// 0256: decode flash attention with P.V on DP2A (INT16 P x INT8 V), see alexct-fattn-dp2a-pv.cu

#include "../common-all.cuh"

// one predicate for the kernel choice, the allocator and the launcher: true = K and V are read as they are, no F16 copies
bool ggml_cuda_fattn_packed_decode_eligible(const ggml_tensor * dst, int cc);
bool ggml_cuda_fattn_dp2a_pv_eligible(const ggml_tensor * dst, int cc);

// runs the operator and returns true if it is eligible
bool ggml_cuda_fattn_dp2a_pv(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
