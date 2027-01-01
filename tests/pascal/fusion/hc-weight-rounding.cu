
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "../../../ggml/src/ggml-cuda/pascal/hc/hc-weight-rounding.cuh"

#define CHECK(call) do { \
    const cudaError_t status = (call); \
    if (status != cudaSuccess) { \
        std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(status)); \
        std::exit(2); \
    } \
} while (false)

static constexpr int count = 65536;

template <int op>
__global__ void reference(float4 * values) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    float4 v = values[i];
    if constexpr (op == 0) v.x *= v.y;
    if constexpr (op == 1) v.x += v.z;
    if constexpr (op == 2) v.x = 1.0f / (1.0f + expf(-v.x));
    if constexpr (op == 3) v.x = v.w * v.x - 0.125f;
    values[i] = v;
}

template <bool exact>
__global__ void fused(const float4 * input, float4 * output) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const float4 v = input[i];
    output[i].x = dsv4_hc_weight<exact>(v.x, v.y, v.z, v.w, -0.125f);
}

int main() {
    std::vector<float4> values(count), ref(count), candidate(count);
    std::mt19937 random(39715);
    std::uniform_real_distribution<float> input(-4.0f, 4.0f);
    for (auto & v : values) {
        v = {input(random), input(random), input(random), input(random)};
    }

    float4 * x = nullptr, * out = nullptr;
    const size_t bytes = count * sizeof(float4);
    CHECK(cudaMalloc(&x, bytes));
    CHECK(cudaMalloc(&out, bytes));
    CHECK(cudaMemcpy(x, values.data(), bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(out, x, bytes, cudaMemcpyDeviceToDevice));
    reference<0><<<count/256, 256>>>(out);
    reference<1><<<count/256, 256>>>(out);
    reference<2><<<count/256, 256>>>(out);
    reference<3><<<count/256, 256>>>(out);
    CHECK(cudaMemcpy(ref.data(), out, bytes, cudaMemcpyDeviceToHost));

    auto mismatches = [&] {
        CHECK(cudaGetLastError());
        CHECK(cudaMemcpy(candidate.data(), out, bytes, cudaMemcpyDeviceToHost));
        int count_different = 0;
        for (int i = 0; i < count; ++i) {
            count_different += std::memcmp(&ref[i].x, &candidate[i].x, sizeof(float)) != 0;
        }
        return count_different;
    };
    fused<false><<<count/256, 256>>>(x, out);
    const int legacy_diff = mismatches();
    fused<true><<<count/256, 256>>>(x, out);
    const int exact_diff = mismatches();
    std::printf("values=%d legacy_mismatches=%d exact_mismatches=%d\n", count, legacy_diff, exact_diff);
    CHECK(cudaFree(x));
    CHECK(cudaFree(out));
    return exact_diff != 0;
}
