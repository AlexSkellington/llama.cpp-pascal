// local patch 0169b: scatter of staged graph inputs, one kernel per GPU and graph boundary.
// The segment table and the packed data live in pinned host memory (cudaMallocHost: mapped and portable under UVA),
// so the kernel reads them over PCIe directly; this replaces one cudaMemcpyAsync call per input (~4-5 us of host time each).
#include "common.cuh"
#include "sampling-device.cuh"
#include "ggml-cuda.h"
#include "ggml-backend-impl.h"

struct lp169_seg {
    unsigned long long src;
    unsigned long long dst;
    unsigned int       size;
    unsigned int       pad;
};

static __global__ void lp169_scatter_kernel(const lp169_seg * segs) {
    const lp169_seg s = segs[blockIdx.x];
    const char * src = (const char *) s.src;
    char       * dst = (char       *) s.dst;
    if (((s.src | s.dst | (unsigned long long) s.size) & 15) == 0) {
        const int4 * s4 = (const int4 *) src;
        int4       * d4 = (int4       *) dst;
        for (unsigned int i = threadIdx.x; i < s.size/16; i += blockDim.x) {
            d4[i] = s4[i];
        }
    } else if (((s.src | s.dst | (unsigned long long) s.size) & 3) == 0) {
        const int * s1 = (const int *) src;
        int       * d1 = (int       *) dst;
        for (unsigned int i = threadIdx.x; i < s.size/4; i += blockDim.x) {
            d1[i] = s1[i];
        }
    } else {
        for (unsigned int i = threadIdx.x; i < s.size; i += blockDim.x) {
            dst[i] = src[i];
        }
    }
}

bool ggml_backend_cuda_lp169_scatter(ggml_backend_t backend, const void * segs, int n) {
    if (n <= 0) {
        return true;
    }
    if (n > 65535 || !ggml_backend_is_cuda(backend)) {
        return false;
    }
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx->device);
    lp169_scatter_kernel<<<n, 256, 0, ctx->stream()>>>((const lp169_seg *) segs);
    CUDA_CHECK(cudaGetLastError());
    return true;
}
