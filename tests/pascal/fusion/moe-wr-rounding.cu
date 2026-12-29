#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <type_traits>
#include <vector>

template <typename D, typename S>
__device__ __forceinline__ D ggml_cuda_cast(S x) {
    if constexpr (std::is_same_v<D, S>) return x;
    else if constexpr (std::is_same_v<D, nv_bfloat16>) return __float2bfloat16(x);
    else return __bfloat162float(x);
}

#include "../../../ggml/src/ggml-cuda/pascal/fusion/moe-wr-kd.cuh"

#define CHECK(call) do { cudaError_t code = (call); if (code != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(code)); std::exit(2); \
} } while (false)

template <typename T>
__global__ void reference_mul(const T * in, const float * factors, T * out, int n, int cols) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = ggml_cuda_cast<T>(ggml_cuda_cast<float>(in[i]) * factors[i / cols]);
}

template <typename T>
__global__ void reference_add(const T * weighted, T * out, int cols, int tokens, int experts, int expert) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cols * tokens) return;
    const T value = weighted[((i / cols) * experts + expert) * cols + i % cols];
    out[i] = expert == 0 ? value : ggml_cuda_cast<T>(ggml_cuda_cast<float>(out[i]) + ggml_cuda_cast<float>(value));
}

template <typename T>
T * buffer(size_t n) {
    T * p = nullptr;
    CHECK(cudaMalloc(&p, n * sizeof(T)));
    return p;
}

template <typename T>
bool run_case(int cols, int tokens, int experts, bool scaled) {
    const int outputs = cols * tokens, size = outputs * experts, rows = tokens * experts, threads = 256;
    const dim3 grid(tokens, (cols + threads - 1) / threads);
    std::mt19937 rng(74203 + experts + tokens);
    std::uniform_real_distribution<float> expert_value(-2, 2), factor(0.02f, 1.5f);
    std::vector<T> h_in(size), reference(outputs), original(outputs), fixed(outputs), unrolled(outputs);
    std::vector<float> h_scale(rows), h_weights(rows);
    for (T & x : h_in) x = static_cast<T>(expert_value(rng));
    for (float & x : h_scale) x = factor(rng);
    for (float & x : h_weights) x = factor(rng);
    T * input = buffer<T>(size), * tmp = buffer<T>(size), * product = buffer<T>(size), * dst = buffer<T>(outputs);
    float * scale = buffer<float>(rows), * weights = buffer<float>(rows);
    CHECK(cudaMemcpy(input, h_in.data(), size * sizeof(T), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(scale, h_scale.data(), rows * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(weights, h_weights.data(), rows * sizeof(float), cudaMemcpyHostToDevice));
    if (scaled) reference_mul<<<(size + threads - 1) / threads, threads>>>(input, scale, tmp, size, cols);
    reference_mul<<<(size + threads - 1) / threads, threads>>>(scaled ? tmp : input, weights, product, size, cols);
    for (int i = 0; i < experts; ++i) reference_add<<<(outputs + threads - 1) / threads, threads>>>(product, dst, cols, tokens, experts, i);
    CHECK(cudaMemcpy(reference.data(), dst, outputs * sizeof(T), cudaMemcpyDeviceToHost));

    const float * scale_arg = scaled ? scale : nullptr;
    moe_weighted_reduction<T, false><<<grid, threads>>>(input, scale_arg, weights, dst, cols, experts);
    CHECK(cudaMemcpy(original.data(), dst, outputs * sizeof(T), cudaMemcpyDeviceToHost));
    moe_weighted_reduction<T, true><<<grid, threads>>>(input, scale_arg, weights, dst, cols, experts);
    CHECK(cudaMemcpy(fixed.data(), dst, outputs * sizeof(T), cudaMemcpyDeviceToHost));
    int specialized = -1;
    auto mismatch = [&](const std::vector<T> & other) {
        int diffs = 0;
        for (int i = 0; i < outputs; ++i) diffs += std::memcmp(&reference[i], &other[i], sizeof(T)) != 0;
        return diffs;
    };
    if constexpr (std::is_same_v<T, float>) {
        switch (experts) {
            case 4: kd_moe_wr_f32<4, true><<<grid, threads>>>(input, scale_arg, weights, dst, cols); break;
            case 6: kd_moe_wr_f32<6, true><<<grid, threads>>>(input, scale_arg, weights, dst, cols); break;
            case 8: kd_moe_wr_f32<8, true><<<grid, threads>>>(input, scale_arg, weights, dst, cols); break;
            case 10: kd_moe_wr_f32<10, true><<<grid, threads>>>(input, scale_arg, weights, dst, cols); break;
            default: break;
        }
        if (experts == 4 || experts == 6 || experts == 8 || experts == 10) {
            CHECK(cudaMemcpy(unrolled.data(), dst, outputs * sizeof(T), cudaMemcpyDeviceToHost));
            specialized = mismatch(unrolled);
        }
    }
    const int bad_old = mismatch(original), bad_new = mismatch(fixed);
    printf("%s %4d %2d %2d %d %5d %5d %5d %5d\n", std::is_same_v<T, float> ? "F32 " : "BF16",
           cols, tokens, experts, scaled, outputs, bad_old, bad_new, specialized);
    CHECK(cudaFree(input)); CHECK(cudaFree(tmp)); CHECK(cudaFree(product)); CHECK(cudaFree(dst));
    CHECK(cudaFree(scale)); CHECK(cudaFree(weights));
    return bad_new == 0 && specialized <= 0;
}

int main() {
    puts("type cols tokens experts scaled elements original_diff fixed_diff unrolled_diff");
    bool passed = true;
    for (int tokens : {1, 7, 33}) for (int experts : {2, 4, 6, 8, 10, 15}) for (bool scaled : {false, true}) {
        passed &= run_case<float>(1027, tokens, experts, scaled);
        passed &= run_case<nv_bfloat16>(1027, tokens, experts, scaled);
    }
    return passed ? 0 : 1;
}
