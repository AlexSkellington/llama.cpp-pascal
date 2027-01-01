#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-pascal.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

// The reference uses the same dequantized K/V blocks and compares the first query head.
static void reference(const float * q, const std::vector<float> & k, const std::vector<float> & v,
        const std::vector<int32_t> & rows, int width, int heads, int queries, float scale, const std::vector<float> & out) {
    float max_abs = 0.0f;
    double err2 = 0.0, ref2 = 0.0;
    std::vector<float> scores(rows.size());
    std::vector<float> values(width);
    for (int t = 0; t < queries; ++t) {
        float peak = -std::numeric_limits<float>::infinity();
        for (size_t r = 0; r < rows.size(); ++r) {
            float dot = 0.0f;
            if (rows[r] >= 0) {
                for (int d = 0; d < width; ++d) {
                    dot = std::fma(q[t*width + d]*scale, k[int64_t(rows[r])*width + d], dot);
                }
                peak = std::max(peak, dot);
            } else {
                dot = -std::numeric_limits<float>::infinity();
            }
            scores[r] = dot;
        }
        float sum = 0.0f;
        std::fill(values.begin(), values.end(), 0.0f);
        for (size_t r = 0; r < rows.size(); ++r) {
            if (rows[r] < 0) {
                continue;
            }
            const float prob = std::exp(scores[r] - peak);
            sum += prob;
            for (int d = 0; d < width; ++d) {
                values[d] = std::fma(prob, v[int64_t(rows[r])*width + d], values[d]);
            }
        }
        for (int d = 0; d < width; ++d) {
            const float ref = sum > 0.0f ? values[d]/sum : 0.0f;
            const float err = out[(int64_t(t)*heads)*width + d] - ref;
            max_abs = std::max(max_abs, std::abs(err));
            err2 += double(err)*err;
            ref2 += double(ref)*ref;
        }
    }
    std::printf(" max_abs=%.9g nmse=%.9g", max_abs, ref2 > 0.0 ? err2/ref2 : err2);
}

static bool run(ggml_backend_t backend, ggml_type type, int width, int queries, int kv, bool sparse, bool live_mask, int heads) {
    // An indexed bias enables compact row lists on the legacy path too.
    const int keys = sparse ? kv/2 : kv;
    ggml_context_ptr ctx(ggml_init({32*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true}));
    ggml_tensor * Q = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, width, queries, heads, 1);
    ggml_tensor * K = ggml_new_tensor_4d(ctx.get(), type, width, kv, 1, 1);
    ggml_tensor * V = ggml_new_tensor_4d(ctx.get(), type, width, kv, 1, 1);
    ggml_tensor * M = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, keys, queries, 1, 1);
    ggml_tensor * R = sparse ? ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, keys, 1) : nullptr;
    ggml_tensor * B = sparse ? ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 1, heads, queries) : nullptr;
    ggml_tensor * I = sparse ? ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, keys, queries) : nullptr;
    const float scale = 1.0f/std::sqrt(float(width));
    ggml_tensor * out = sparse ? ggml_flash_attn_ext_rows(ctx.get(), Q, K, V, M, R, scale, 0.0f, 0.0f) :
        ggml_flash_attn_ext(ctx.get(), Q, K, V, M, scale, 0.0f, 0.0f);
    if (sparse) {
        ggml_flash_attn_ext_set_bias(out, B, I);
    }
    if (live_mask) {
        ggml_flash_attn_ext_set_n_kv_max(out, kv/2 + 32);
    }
    if (!ggml_backend_dev_supports_op(ggml_backend_get_device(backend), out)) {
        std::printf("unsupported %s d=%d q=%d kv=%d rows=%d\n", ggml_type_name(type), width, queries, kv, sparse);
        return false;
    }
    ggml_cgraph * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, out);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (!buffer) {
        return false;
    }

    std::mt19937 gen(41);
    const auto fill = [&](std::vector<float> & data) {
        for (float & val : data) {
            val = float(int(gen() & 65535u) - 32768)*(1.0f/32768.0f);
        }
    };
    std::vector<float> q(ggml_nelements(Q));
    std::vector<float> k(ggml_nelements(K));
    std::vector<float> v(ggml_nelements(V));
    fill(q);
    fill(k);
    fill(v);
    ggml_backend_tensor_set(Q, q.data(), 0, ggml_nbytes(Q));
    const auto * traits = ggml_get_type_traits(type);
    const auto pack = [&](ggml_tensor * tensor, std::vector<float> & data) {
        std::vector<uint8_t> packed(ggml_nbytes(tensor));
        for (int row = 0; row < kv; ++row) {
            traits->from_float_ref(data.data() + int64_t(row)*width, packed.data() + row*tensor->nb[1], width);
            traits->to_float(packed.data() + row*tensor->nb[1], data.data() + int64_t(row)*width, width);
        }
        ggml_backend_tensor_set(tensor, packed.data(), 0, packed.size());
    };
    pack(K, k);
    pack(V, v);
    std::vector<int32_t> rows(keys);
    std::vector<ggml_fp16_t> mask(ggml_nelements(M), ggml_fp32_to_fp16(0.0f));
    for (int row = 0; row < keys; ++row) {
        rows[row] = sparse ? kv - 1 - 2*row : row;
    }
    if (sparse) {
        rows.back() = -1;
        for (int t = 0; t < queries; ++t) {
            mask[(t + 1)*keys - 1] = ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity());
        }
        std::vector<float> bias(ggml_nelements(B), 0.0f);
        std::vector<int32_t> bins(ggml_nelements(I), 0);
        ggml_backend_tensor_set(R, rows.data(), 0, ggml_nbytes(R));
        ggml_backend_tensor_set(B, bias.data(), 0, ggml_nbytes(B));
        ggml_backend_tensor_set(I, bins.data(), 0, ggml_nbytes(I));
    }
    if (live_mask) {
        for (int row = 0; row < keys; ++row) {
            if ((row/32) % 2 != 0) {
                rows[row] = -1;
                for (int t = 0; t < queries; ++t) {
                    mask[int64_t(t)*keys + row] = ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity());
                }
            }
        }
    }
    ggml_backend_tensor_set(M, mask.data(), 0, ggml_nbytes(M));
    const auto compute = [&] {
        return ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
    };
    if (!compute()) {
        return false;
    }
    constexpr int repeats = 10;
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < repeats; ++i) {
        if (!compute()) {
            return false;
        }
    }
    const auto end = std::chrono::steady_clock::now();
    std::vector<float> output(ggml_nelements(out));
    ggml_backend_tensor_get(out, output.data(), 0, ggml_nbytes(out));
    std::printf("%s d=%d q=%d kv=%d rows=%d heads=%d op_us=%.3f",
        ggml_type_name(type), width, queries, kv, keys, heads,
        std::chrono::duration<double, std::micro>(end - start).count()/repeats);
    reference(q.data(), k, v, rows, width, heads, queries, scale, output);
    const bool finite = std::all_of(output.begin(), output.end(), [](float x) { return std::isfinite(x); });
    std::printf(" %s\n", finite ? "finite" : "FAIL");
    return finite;
}

int main(int argc, char ** argv) {
    if (argc != 7 && argc != 8) {
        std::fprintf(stderr, "usage: %s CUDA0 iq4_nl|q8_0 128|256 queries kv dense|rows|mask [gqa-heads]\n", argv[0]);
        return 2;
    }
    ggml_backend_load_all();
    const auto dev = ggml_backend_dev_by_name(argv[1]);
    const auto sm61 = dev ? reinterpret_cast<bool (*)(ggml_backend_dev_t)>(ggml_backend_reg_get_proc_address(
        ggml_backend_dev_backend_reg(dev), "ggml_backend_cuda_device_is_sm61")) : nullptr;
    if (!sm61 || !sm61(dev)) {
        std::puts("SKIP: an SM 6.1 CUDA device is required");
        return 77;
    }
    const bool iq4 = std::strcmp(argv[2], "iq4_nl") == 0;
    const int width = std::atoi(argv[3]), queries = std::atoi(argv[4]), kv = std::atoi(argv[5]);
    const int heads = argc == 8 ? std::atoi(argv[7]) : 8;
    const bool sparse = std::strcmp(argv[6], "rows") == 0;
    const bool live_mask = std::strcmp(argv[6], "mask") == 0;
    if ((!iq4 && std::strcmp(argv[2], "q8_0") != 0) || (width != 128 && width != 256) ||
            heads < 1 || heads > 32 || queries < 1 || queries > 8 || kv < 32 || kv > 262144 || (!sparse && !live_mask && std::strcmp(argv[6], "dense") != 0)) {
        return 2;
    }
    ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
    if (!backend) {
        return 1;
    }
    const bool ok = run(backend.get(), iq4 ? GGML_TYPE_IQ4_NL : GGML_TYPE_Q8_0, width, queries, kv, sparse, live_mask, heads);
    std::string report(ggml_pascal_patch_report(nullptr, 0) + 1, '\0');
    ggml_pascal_patch_report(report.data(), report.size());
    std::puts(report.c_str());
    return ok ? 0 : 1;
}

