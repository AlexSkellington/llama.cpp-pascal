#pragma once
// Alex_C.T: GGML_CUDA_KERNEL_REPORT=FILE, part of the patch GGML_CUDA_LAUNCH_COUNT: which kernel ran for which part of a model, and which
// parts ran on the processor. Every process writes FILE.<pid>; scripts/pascal/rule_check.py BUILD_DIR --ran FILE.<pid> adds what each
// kernel computes with and names everything outside DP4A, DP2A (INT16 x INT8), FP32 and INT32. Off by default: one test per launch.
#include "ggml.h"

#ifdef __cplusplus
extern "C" {
#endif

GGML_API bool ggml_kernel_report_on(void);
// the node whose kernels this thread launches from now on (null: none, e.g. the sum between the cards)
GGML_API void ggml_kernel_report_node(int device, const struct ggml_tensor * node);
// kernel == null: the node ran on the processor
GGML_API void ggml_kernel_report_add(const char * kernel);

#ifdef __cplusplus
}
#endif
