// 0256: the DP2A P.V decode tiles against today's tiles with FP32 P.V (0111 / 0031), same query columns, same keys.
//
//   test-fattn-dp2a-pv [max_rows]      default 262144; 0 = accuracy only
//
// Accuracy: both kernels against the same attention in FP64 on the CPU, once with the INT8 Q blocks that both kernels use ("exact":
// what is left is the arithmetic of the kernel) and once with the FP32 Q ("true": INT8 Q included). The softmax must be the same bits.
// Timing: ABBA, microseconds of the attention kernel alone, blocks per SM as launch_fattn picks them.

#include "fattn-tile.cuh"
#include "pascal/fattn/alexct-fattn-dp2a-pv-kernel.cuh"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CUDA_TEST(call) do {                                                                     \
    const cudaError_t status = (call);                                                           \
    if (status != cudaSuccess) {                                                                 \
        std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(status));      \
        std::exit(2);                                                                            \
    }                                                                                            \
} while (false)

// the only symbol of the ggml library that the headers above need
extern "C" void ggml_abort(const char * file, int line, const char * fmt, ...) {
    std::fprintf(stderr, "%s:%d %s\n", file, line, fmt);
    std::abort();
}

static constexpr int HEADS_KV = 2;
static constexpr int8_t IQ4[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

template <typename T>
static T * upload(const std::vector<T> & data) {
    T * dev = nullptr;
    CUDA_TEST(cudaMalloc(&dev, data.size()*sizeof(T)));
    CUDA_TEST(cudaMemcpy(dev, data.data(), data.size()*sizeof(T), cudaMemcpyHostToDevice));
    return dev;
}

static uint16_t half_bits(const float x) {
    const half h = __float2half(x);
    uint16_t   b;
    memcpy(&b, &h, 2);
    return b;
}

static float bits_half(const uint16_t b) {
    half h;
    memcpy(&h, &b, 2);
    return __half2float(h);
}

static size_t row_size(const int type, const int D) {
    return size_t(D/32)*(type == GGML_TYPE_Q8_0 ? sizeof(block_q8_0) : sizeof(block_iq4_nl));
}

// rows x HEADS_KV x D, rows of all heads together as in a KV cache. A few blocks have scale 0, one tile only such blocks.
static std::vector<uint16_t> random_cache(const int type, const int rows, const int D, std::mt19937 & rng) {
    const size_t bs = row_size(type, 32);
    std::vector<uint16_t> buf(rows*HEADS_KV*row_size(type, D)/2);
    std::uniform_real_distribution<float> u(0.002f, 0.02f);
    for (size_t i = 0; i < buf.size(); i += bs/2) {
        const int row = int(i*2/(HEADS_KV*row_size(type, D)));
        float d = u(rng);
        d = type == GGML_TYPE_IQ4_NL && rng()%2 ? -d : d;
        buf[i] = (rng()%50 == 0 || row/32 == 3) ? 0 : half_bits(d);
        for (size_t j = 1; j < bs/2; ++j) {
            buf[i + j] = uint16_t(rng());
        }
        for (size_t j = 0; type == GGML_TYPE_Q8_0 && j < 32; ++j) { // quantized rows never hold -128
            int8_t & v = ((int8_t *) &buf[i + 1])[j];
            v = std::max<int8_t>(v, -127);
        }
    }
    return buf;
}

static void dequantize(const int type, const uint16_t * row, const int D, double * out) {
    for (int b = 0; b < D/32; ++b) {
        const uint16_t * blk = row + b*row_size(type, 32)/2;
        const double     d   = bits_half(blk[0]);
        for (int e = 0; e < 32; ++e) {
            const uint8_t raw = ((const uint8_t *) (blk + 1))[type == GGML_TYPE_Q8_0 ? e : e%16];
            out[b*32 + e] = d*(type == GGML_TYPE_Q8_0 ? int(int8_t(raw)) : int(IQ4[(raw >> (e < 16 ? 0 : 4)) & 15]));
        }
    }
}

struct problem {
    int kt, vt, D, q, gqa, rows;
    std::vector<float>    Q;    // [q][heads][D]
    std::vector<uint16_t> K, V;
    std::vector<half>     mask; // [q][rows]
    std::vector<bool>     mask_v;
    float    * dQ;
    uint16_t * dK, * dV;
    half     * dmask;

    int heads() const { return gqa*HEADS_KV; }

    problem(int kt, int vt, int D, int q, int gqa, int rows) : kt(kt), vt(vt), D(D), q(q), gqa(gqa), rows(rows) {
        std::mt19937 rng(rows*31 + D + q*7 + gqa + kt*3 + vt);
        std::normal_distribution<float> n(0.0f, D == 256 ? 0.3f : 0.4f);
        Q.resize(size_t(q)*heads()*D);
        for (float & x : Q) {
            x = n(rng);
        }
        std::fill(Q.begin(), Q.begin() + 32, 0.0f); // a Q block with scale 0
        K = random_cache(kt, rows, D, rng);
        V = random_cache(vt, rows, D, rng);
        mask.resize(size_t(q)*rows);
        mask_v.resize(mask.size());
        for (int j = 0; j < q; ++j) {
            for (int i = 0; i < rows; ++i) { // one hidden tile, some hidden keys and the causal end
                const bool hidden = i/32 == 5 || i%97 == 11 || i > rows - 20 + j;
                mask_v[size_t(j)*rows + i] = !hidden;
                mask[size_t(j)*rows + i] = __float2half(hidden ? -INFINITY : 0.0f);
            }
        }
        dQ = upload(Q); dK = upload(K); dV = upload(V); dmask = upload(mask);
    }
    ~problem() {
        for (void * p : {(void *) dQ, (void *) dK, (void *) dV, (void *) dmask}) {
            cudaFree(p);
        }
    }
};

struct variant {
    fattn_kernel_t kernel;
    int nwarps, ncols1, ncols1_eff, grid_z;
    int nrows; // keys per tile
    bool fold;
};

// parallel_blocks as in launch_fattn
static int pick_blocks(const variant & v, const problem & p) {
    int per_sm = 0;
    cudaDeviceProp dev;
    CUDA_TEST(cudaGetDeviceProperties(&dev, 0));
    CUDA_TEST(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, v.kernel, 32*v.nwarps, 0));
    const int tiles_kv = (p.rows + v.nrows - 1)/v.nrows, tiles_dst = (p.q + v.ncols1_eff - 1)/v.ncols1_eff*v.grid_z;
    const int per_wave = dev.multiProcessorCount*per_sm;
    int blocks = std::min(per_sm, tiles_kv), waves_best = 0, eff_best = 0;
    for (int t = blocks; t <= tiles_kv; ++t) {
        const int waves = (tiles_dst*t + per_wave - 1)/per_wave, eff = 100*tiles_dst*t/(waves*per_wave);
        if (eff_best >= 95 && waves > waves_best) {
            break;
        }
        if (eff > eff_best) {
            waves_best = waves; eff_best = eff; blocks = t;
        }
    }
    return blocks;
}

static void launch(const variant & v, const problem & p, const int blocks, float * dst, float2 * meta, const uint8_t * live = nullptr) {
    const dim3 grid((p.q + v.ncols1_eff - 1)/v.ncols1_eff, blocks, v.grid_z), block(32, v.nwarps, 1);
    const int rk = int(row_size(p.kt, p.D)), rv = int(row_size(p.vt, p.D));
    v.kernel<<<grid, block>>>(
        (const float2 *) p.dQ, (const char *) p.dK, (const char *) p.dV, p.dmask, nullptr, nullptr, (const int *) live, dst, meta,
        1.0f, 0.0f, 1.0f, 1.0f, 1, 0.0f,
        p.D, init_fastdiv_values(p.q), p.heads(), 1, p.heads()*p.D/2, p.D/2, p.q*p.heads()*p.D/2,
        p.D, p.rows, HEADS_KV, 1, HEADS_KV*rk, rk, int64_t(p.rows)*HEADS_KV*rk, HEADS_KV*rv, rv, int64_t(p.rows)*HEADS_KV*rv,
        p.q, 1, 1, p.rows, int64_t(p.q)*p.rows, int64_t(p.q)*p.rows, fattn_bias_indexed{});
    CUDA_TEST(cudaGetLastError());
}

// 0172: one flag per query tile and 32 keys, 0 = no query of the tile sees them
static std::vector<uint8_t> live_tiles(const variant & v, const problem & p) {
    const int nx = (p.q + v.ncols1_eff - 1)/v.ncols1_eff, n32 = p.rows/32;
    std::vector<uint8_t> live(size_t(nx)*n32, 0);
    for (int j = 0; j < p.q; ++j) {
        for (int i = 0; i < p.rows; ++i) {
            live[size_t(j/v.ncols1_eff)*n32 + i/32] |= p.mask_v[size_t(j)*p.rows + i];
        }
    }
    return live;
}

struct output {
    std::vector<double> x;     // [q][heads][D]
    std::vector<float2> meta;
};

static output run(const variant & v, const problem & p, const int blocks, const bool flags = false) {
    const size_t n = size_t(p.q)*p.heads();
    std::vector<float>  part(n*blocks*p.D, NAN);
    std::vector<float2> meta(n*blocks, make_float2(0.0f, 1.0f));
    float  * dp = upload(part);
    float2 * dm = upload(meta);
    uint8_t * dl = flags ? upload(live_tiles(v, p)) : nullptr;
    launch(v, p, blocks, dp, dm, dl);
    CUDA_TEST(cudaDeviceSynchronize());
    CUDA_TEST(cudaMemcpy(part.data(), dp, part.size()*sizeof(float),  cudaMemcpyDeviceToHost));
    CUDA_TEST(cudaMemcpy(meta.data(), dm, meta.size()*sizeof(float2), cudaMemcpyDeviceToHost));
    CUDA_TEST(cudaFree(dp));
    CUDA_TEST(cudaFree(dm));
    CUDA_TEST(cudaFree(dl));
    output o;
    o.x.assign(n*p.D, 0.0);
    o.meta = meta;
    for (size_t i = 0; i < n; ++i) {
        float  kmax = -FLT_MAX;
        double sum  = 0.0;
        for (int b = 0; b < blocks; ++b) {
            kmax = std::max(kmax, meta[i*blocks + b].x);
        }
        for (int b = 0; b < blocks; ++b) {
            const double s = blocks == 1 ? 1.0 : std::exp(double(meta[i*blocks + b].x) - kmax);
            sum += blocks == 1 ? 1.0 : s*meta[i*blocks + b].y;
            for (int d = 0; d < p.D; ++d) {
                o.x[i*p.D + d] += s*part[(i*blocks + b)*p.D + d];
            }
        }
        for (int d = 0; d < p.D; ++d) {
            o.x[i*p.D + d] /= sum;
        }
    }
    return o;
}

// skipping the hidden tiles must not change a bit
static bool same_with_flags(const variant & v, const problem & p, const int blocks, const output & all) {
    return run(v, p, blocks, true).x == all.x;
}

static std::vector<double> reference(const problem & p, const bool q8) {
    const int D = p.D, H = p.heads();
    std::vector<double> out(size_t(p.q)*H*D, 0.0), Q(p.Q.begin(), p.Q.end());
    for (size_t b = 0; q8 && b < Q.size(); b += 32) {
        float amax = 0.0f;
        for (int e = 0; e < 32; ++e) {
            amax = std::max(amax, std::fabs(p.Q[b + e]));
        }
        const float d = amax/127.0f;
        for (int e = 0; e < 32; ++e) {
            Q[b + e] = d > 0.0f ? double(d)*std::max(-127, std::min(127, int(std::round(p.Q[b + e]/d)))) : 0.0;
        }
    }
    std::vector<double> k(size_t(p.rows)*D), v(size_t(p.rows)*D), s(p.rows);
    for (int hk = 0; hk < HEADS_KV; ++hk) {
        for (int i = 0; i < p.rows; ++i) {
            dequantize(p.kt, p.K.data() + (size_t(i)*HEADS_KV + hk)*row_size(p.kt, D)/2, D, &k[size_t(i)*D]);
            dequantize(p.vt, p.V.data() + (size_t(i)*HEADS_KV + hk)*row_size(p.vt, D)/2, D, &v[size_t(i)*D]);
        }
        for (int jh = 0; jh < p.q*p.gqa; ++jh) {
            const int j = jh/p.gqa, h = hk*p.gqa + jh%p.gqa;
            const double * q = &Q[(size_t(j)*H + h)*D];
            double smax = -INFINITY, sum = 0.0;
            for (int i = 0; i < p.rows; ++i) {
                const bool visible = p.mask_v[size_t(j)*p.rows + i];
                s[i] = visible ? 0.0 : -INFINITY;
                for (int d = 0; visible && d < D; ++d) {
                    s[i] += q[d]*k[size_t(i)*D + d];
                }
                smax = std::max(smax, s[i]);
            }
            double * o = &out[(size_t(j)*H + h)*D];
            for (int i = 0; i < p.rows; ++i) {
                const double w = std::exp(s[i] - smax);
                sum += w;
                for (int d = 0; w > 0.0 && d < D; ++d) {
                    o[d] += w*v[size_t(i)*D + d];
                }
            }
            for (int d = 0; d < D; ++d) {
                o[d] /= sum;
            }
        }
    }
    return out;
}

static double rel_l2(const std::vector<double> & a, const std::vector<double> & ref) {
    double e = 0.0, r = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        e += (a[i] - ref[i])*(a[i] - ref[i]);
        r += ref[i]*ref[i];
    }
    return std::sqrt(e/r); // NAN stays NAN and fails the comparisons
}

static double microseconds(const variant & v, const problem & p, const int blocks, const int reps, float * dst, float2 * meta) {
    cudaEvent_t begin, end;
    CUDA_TEST(cudaEventCreate(&begin));
    CUDA_TEST(cudaEventCreate(&end));
    launch(v, p, blocks, dst, meta);
    CUDA_TEST(cudaEventRecord(begin));
    for (int i = 0; i < reps; ++i) {
        launch(v, p, blocks, dst, meta);
    }
    CUDA_TEST(cudaEventRecord(end));
    CUDA_TEST(cudaEventSynchronize(end));
    float ms = 0.0f;
    CUDA_TEST(cudaEventElapsedTime(&ms, begin, end));
    CUDA_TEST(cudaEventDestroy(begin));
    CUDA_TEST(cudaEventDestroy(end));
    return 1000.0*ms/reps;
}

static bool compare(const char * name, const variant & fp32, const variant & dp2a, const problem & p, const bool time) {
    if (time) {
        const int bf = pick_blocks(fp32, p), bd = pick_blocks(dp2a, p), reps = std::max(5, std::min(200, 4000000/(p.rows*p.q)));
        const size_t n = size_t(p.q)*p.heads()*std::max(bf, bd);
        float * dst; float2 * meta;
        CUDA_TEST(cudaMalloc(&dst, n*p.D*sizeof(float)));
        CUDA_TEST(cudaMalloc(&meta, n*sizeof(float2)));
        std::vector<double> t[2];
        for (const int arm : {0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 1, 0}) {
            t[arm].push_back(microseconds(arm ? dp2a : fp32, p, arm ? bd : bf, reps, dst, meta));
        }
        CUDA_TEST(cudaFree(dst));
        CUDA_TEST(cudaFree(meta));
        for (auto & x : t) {
            std::sort(x.begin(), x.end());
        }
        const double a = (t[0][2] + t[0][3])/2, b = (t[1][2] + t[1][3])/2;
        std::printf("time  %s q=%d rows=%-6d FP32 %9.2f us (%.2f..%.2f)  DP2A %9.2f us (%.2f..%.2f)  %+.1f %%\n", name, p.q, p.rows,
            a, t[0].front(), t[0].back(), b, t[1].front(), t[1].back(), a > 0.0 ? 100.0*(b/a - 1.0) : 0.0);
        std::fflush(stdout);
        return true;
    }
    bool ok = true;
    const std::vector<double> exact = reference(p, true), truth = reference(p, false);
    for (const int blocks : {1, 4}) {
        const output f = run(fp32, p, blocks), d = run(dp2a, p, blocks);
        const double ef = rel_l2(f.x, exact), ed = rel_l2(d.x, exact), tf = rel_l2(f.x, truth), td = rel_l2(d.x, truth);
        const bool same = blocks == 1 || memcmp(f.meta.data(), d.meta.data(), f.meta.size()*sizeof(float2)) == 0;
        // 1e-4 of the output is far below what INT8 Q costs, and the error against the FP32 Q must not move
        const bool skip = dp2a.fold || same_with_flags(dp2a, p, blocks, d);
        const bool good = same && skip && ed < 1e-4 && td < tf*1.001 + 1e-6;
        std::printf("check %s q=%d rows=%-5d blocks=%d vs exact: FP32 %.2e DP2A %.2e  vs true: FP32 %.4e DP2A %.4e  softmax %s%s  %s\n",
            name, p.q, p.rows, blocks, ef, ed, tf, td, same ? "same bits" : "DIFFERS", skip ? "" : ", hidden tiles DIFFER", good ? "OK" : "FAIL");
        ok &= good;
    }
    std::fflush(stdout);
    return ok;
}

template <int kt, int vt, int ncols1, bool fold>
static bool test_256(const int q, const int max_rows) {
    constexpr int ncols = 8*ncols1, eff = fold ? ncols/6 : ncols1;
    char name[64];
    std::snprintf(name, sizeof(name), "K=%-6s V=%-6s head 256 gqa %d", kt == GGML_TYPE_Q8_0 ? "q8_0" : "iq4_nl", vt == GGML_TYPE_Q8_0 ? "q8_0" : "iq4_nl", fold ? 6 : 8);
    // q8_0 / q8_0 runs with vt = -1 today (0031, 0067)
    const variant fp32 = {lpdp4a_tile<256, 256, ncols1, 8, false, true, fold, false, false, kt, kt == GGML_TYPE_Q8_0 && vt == GGML_TYPE_Q8_0 ? -1 : vt>,
        ncols1 <= 2 ? 4 : 8, ncols1, eff, HEADS_KV, 32, fold};
    const variant dp2a = {alexct_fattn_dp2a_pv<kt, vt, 256, ncols1, 8, fold>, alexct_pv_nwarps(ncols), ncols1, eff, HEADS_KV, ALEXCT_PV_ROWS, fold};
    bool ok = true;
    ok &= compare(name, fp32, dp2a, problem(kt, vt, 256, q, fold ? 6 : 8, 1024), false);
    for (const int rows : {1024, 8192, 65536, 262144}) {
        if (rows <= max_rows) {
            compare(name, fp32, dp2a, problem(kt, vt, 256, q, fold ? 6 : 8, rows), true);
        }
    }
    return ok;
}

// head 128 has no DP4A decode tile today. The FP32 side is the fused q8_0 tile (FP32 Q.K and P.V), so there the softmax differs too:
// only the error against the exact result counts. The other pairs of types are converted to FP16 today, which has no tile to compare.
template <int kt, int vt, int ncols1>
static bool test_128(const int q, const int max_rows) {
    char name[64];
    std::snprintf(name, sizeof(name), "K=%-6s V=%-6s head 128 gqa 8", kt == GGML_TYPE_Q8_0 ? "q8_0" : "iq4_nl", vt == GGML_TYPE_Q8_0 ? "q8_0" : "iq4_nl");
    const variant dp2a = {alexct_fattn_dp2a_pv<kt, vt, 128, ncols1, 8, false>, alexct_pv_nwarps(8*ncols1), ncols1, ncols1, HEADS_KV, ALEXCT_PV_ROWS, false};
    bool ok = true;
    {
        const problem p(kt, vt, 128, q, 8, 1024);
        const std::vector<double> exact = reference(p, true), truth = reference(p, false);
        for (const int blocks : {1, 4}) {
            const output d = run(dp2a, p, blocks);
            const double e = rel_l2(d.x, exact), t = rel_l2(d.x, truth);
            const bool good = e < 1e-4 && same_with_flags(dp2a, p, blocks, d);
            std::printf("check %s q=%d rows=%-5d blocks=%d vs exact: DP2A %.2e  vs true: DP2A %.4e  %s\n", name, q, p.rows, blocks, e, t, good ? "OK" : "FAIL");
            ok &= good;
        }
    }
    if constexpr (kt == GGML_TYPE_Q8_0 && vt == GGML_TYPE_Q8_0 && ncols1 != 3) {
        constexpr int nthreads = ggml_cuda_fattn_tile_get_nthreads (GGML_TYPE_F16, GGML_TYPE_F16, 128, 128, 8*ncols1);
        constexpr int nrows    = ggml_cuda_fattn_tile_get_nbatch_fa(GGML_TYPE_F16, GGML_TYPE_F16, 128, 128, 8*ncols1);
        const variant fp32 = {lpt_flash_attn_tile<128, 128, ncols1, 8, false, true>, nthreads/32, ncols1, ncols1, HEADS_KV, nrows, false};
        for (const int rows : {1024, 8192, 65536, 262144}) {
            if (rows <= max_rows) {
                compare(name, fp32, dp2a, problem(kt, vt, 128, q, 8, rows), true);
            }
        }
    }
    return ok;
}

template <int kt, int vt>
static bool test_types(const int max_rows) {
    bool ok = true;
    ok &= test_256<kt, vt, 1, false>(1, max_rows);
    ok &= test_256<kt, vt, 2, false>(2, max_rows);
    ok &= test_256<kt, vt, 3, false>(3, max_rows);
    ok &= test_256<kt, vt, 4, false>(4, max_rows);
    ok &= test_256<kt, vt, 4, false>(5, 0); // a second, partly filled query tile
    ok &= test_256<kt, vt, 1, true >(1, max_rows);
    ok &= test_256<kt, vt, 2, true >(2, max_rows);
    ok &= test_256<kt, vt, 3, true >(3, max_rows);
    ok &= test_256<kt, vt, 4, true >(4, 0);
    ok &= test_256<kt, vt, 4, true >(5, max_rows);
    ok &= test_128<kt, vt, 1>(1, max_rows);
    ok &= test_128<kt, vt, 2>(2, max_rows);
    ok &= test_128<kt, vt, 3>(3, max_rows);
    ok &= test_128<kt, vt, 4>(4, max_rows);
    return ok;
}

int main(int argc, char ** argv) {
    const int max_rows = argc > 1 ? std::atoi(argv[1]) : 262144;
    cudaDeviceProp dev;
    CUDA_TEST(cudaGetDeviceProperties(&dev, 0));
    std::printf("%s, %d SMs, compute %d.%d\n", dev.name, dev.multiProcessorCount, dev.major, dev.minor);
    if (dev.major*100 + dev.minor*10 != 610) {
        std::printf("needs compute capability 6.1\n");
        return 2;
    }
    bool ok = true;
    ok &= test_types<GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_NL>(max_rows);
    ok &= test_types<GGML_TYPE_Q8_0,   GGML_TYPE_Q8_0  >(max_rows);
    ok &= test_types<GGML_TYPE_Q8_0,   GGML_TYPE_IQ4_NL>(max_rows);
    ok &= test_types<GGML_TYPE_IQ4_NL, GGML_TYPE_Q8_0  >(max_rows);
    std::printf(ok ? "all checks OK\n" : "FAIL\n");
    return ok ? 0 : 1;
}
