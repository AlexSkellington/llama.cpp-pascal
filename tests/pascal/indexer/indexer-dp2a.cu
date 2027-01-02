
#include "common.cuh"
#include "pascal/indexer/indexer-dp2a.cuh"

#include <random>
#include <type_traits>
#include <vector>

#define CUDA_TEST(call) do { \
    const cudaError_t status = (call); \
    if (status != cudaSuccess) { \
        std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(status)); \
        std::exit(2); \
    } \
} while (false)

template <typename T>
static T * upload(const std::vector<T> & data) {
    T * dev = nullptr;
    CUDA_TEST(cudaMalloc(&dev, data.size() * sizeof(T)));
    CUDA_TEST(cudaMemcpy(dev, data.data(), data.size() * sizeof(T), cudaMemcpyHostToDevice));
    return dev;
}

template <typename K>
static bool check(int batch, bool indexed) {
    constexpr int rows = 1159;
    constexpr int heads = 4;
    constexpr int width = 128;
    constexpr int blocks = width / 32;
    constexpr int threads = 128;
    constexpr int iq_values[] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

    std::mt19937 rng(38193);
    std::uniform_real_distribution<float> input(-1.0f, 1.0f);
    std::vector<float> q(batch * heads * width), weights(batch * heads), output(batch * rows);
    std::vector<half> mask(batch * rows);
    std::vector<int32_t> row_list(rows);
    std::vector<K> keys(rows * blocks);

    for (size_t i = 32; i < q.size(); ++i) {
        q[i] = input(rng);
    }
    for (float & w : weights) {
        w = input(rng);
    }
    for (int i = 0; i < rows; ++i) {
        row_list[i] = rows - 1 - i;
    }
    for (size_t i = 0; i < mask.size(); ++i) {
        mask[i] = __float2half(i % 7 == 0 ? -INFINITY : input(rng));
    }
    for (K & key : keys) {
        key.d = __float2half(0.01f * input(rng));
        for (auto & qs : key.qs) {
            if constexpr (std::is_same_v<K, block_iq4_nl>) {
                qs = rng() % 256;
            } else {
                qs = int(rng() % 255) - 127;
            }
        }
    }
    float * dq = upload(q), * dw = upload(weights), * dst = upload(output);
    K * dk = upload(keys);
    half * dm = upload(mask);
    int32_t * dr = indexed ? upload(row_list) : nullptr;
    lp0252_indexer_rows<K><<<(rows + threads - 1)/threads, threads>>>(
        dq, reinterpret_cast<const char *>(dk), dw, dm, dst, dr, batch, rows,
        rows*sizeof(float), width*sizeof(float), width*heads*sizeof(float),
        blocks*sizeof(K), heads*sizeof(float), rows*sizeof(half));
    CUDA_TEST(cudaGetLastError());
    CUDA_TEST(cudaMemcpy(output.data(), dst, output.size()*sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_TEST(cudaFree(dq));
    CUDA_TEST(cudaFree(dw));
    CUDA_TEST(cudaFree(dst));
    CUDA_TEST(cudaFree(dk));
    CUDA_TEST(cudaFree(dm));
    if (dr != nullptr) {
        CUDA_TEST(cudaFree(dr));
    }

    float worst = 0.0f;
    bool ok = true;
    for (int t = 0; t < batch; ++t) {
        for (int row = 0; row < rows; ++row) {
            const float m = __half2float(mask[t*rows + row]);
            const float got = output[t*rows + row];
            if (m == -INFINITY) {
                ok &= got == -INFINITY;
                continue;
            }
            const K * key = &keys[(indexed ? row_list[row] : row)*blocks];
            float reference = m;
            for (int h = 0; h < heads; ++h) {
                float dot = 0.0f;
                for (int i = 0; i < width; ++i) {
                    const K & b = key[i / 32];
                    const int e = i % 32;
                    const int value = [&] {
                        if constexpr (std::is_same_v<K, block_iq4_nl>) {
                            return iq_values[(b.qs[e % 16] >> (e < 16 ? 0 : 4)) & 15];
                        } else {
                            return int(b.qs[e]);
                        }
                    }();
                    dot += q[(t*heads + h)*width + i] * (__half2float(b.d)*value);
                }
                reference += std::max(dot, 0.0f)*weights[t*heads + h];
            }
            const float error = std::fabs(got - reference);
            worst = std::max(worst, error);
            ok &= std::isfinite(got) && error < 0.002f;
        }
    }
    std::printf("%s batch=%d indexed=%d max_abs=%.8g %s\n",
        std::is_same_v<K, block_iq4_nl> ? "iq4_nl" : "q8_0", batch, indexed, worst, ok ? "OK" : "FAIL");
    return ok;
}

int main() {
    bool ok = true;
    for (int batch : {1, 2, 3, 4, 5, 6, 7, 8}) {
        for (bool indexed : {false, true}) {
            ok &= check<block_q8_0>(batch, indexed);
            ok &= check<block_iq4_nl>(batch, indexed);
        }
    }
    return ok ? 0 : 1;
}
