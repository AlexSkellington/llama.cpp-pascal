// test-exact-gdn-mmvf (Alex_C.T Pascal fork):
//   1. 0080 / MMVF: fast sm_61 MMVF routes (kd_mmvf_k2048, kd_mmvf_gen) vs generic mul_mat_vec_f (bit-exact check),
//      plus separate comparison against cuBLAS sgemm (GGML_CUDA_LP0080=0) for ne11=4..8.
//   2. 0049 / GDN: chunked GDN prefill (GGML_CUDA_LP0049=1) vs unchunked gated_delta_net (GGML_CUDA_LP0049=0),
//      including rollback tail bit-exactness (n_tokens=256, K=256), K=1/K=4 prefill accuracy + timing, and g=-inf safety.
//   3. GDN step: the opt-in generation kernel (GGML_CUDA_PASCAL_GDN=sm-cols) vs the default one (=auto), 1 to 32 tokens:
//      output and state bit-exact, with the time of both.
//
// Because GGML_CUDA_LP0049 / GGML_CUDA_LP0080 / GGML_CUDA_KD_MMVF are read once per process,
// the default driver spawns itself with --worker <suite> <outfile> under each env setting.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

#ifndef _WIN32
#include <sys/wait.h>
#include <unistd.h>
#endif

static uint32_t float_to_ordered_u32(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

static uint32_t ulp_diff(float a, float b) {
    if (std::isnan(a) || std::isnan(b)) {
        return UINT32_MAX;
    }
    if (a == b) {
        return 0;
    }
    uint32_t ua = float_to_ordered_u32(a);
    uint32_t ub = float_to_ordered_u32(b);
    return ua > ub ? ua - ub : ub - ua;
}

struct cmp_stats {
    size_t   n          = 0;
    size_t   mismatches = 0;
    size_t   nans       = 0;
    uint32_t max_ulp    = 0;
    double   max_abs    = 0.0;
    double   nmse       = 0.0;
};

static cmp_stats compare_buffers(const std::vector<float> & ref, const std::vector<float> & got) {
    cmp_stats s;
    GGML_ASSERT(ref.size() == got.size());
    s.n = ref.size();
    double sum_err2 = 0.0;
    double sum_ref2 = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const float a = ref[i];
        const float b = got[i];
        if (!std::isfinite(a) || !std::isfinite(b)) {
            s.nans++;
            s.mismatches++;
            continue;
        }
        uint32_t ua = 0, ub = 0;
        std::memcpy(&ua, &a, sizeof(ua));
        std::memcpy(&ub, &b, sizeof(ub));
        if (ua != ub) {
            s.mismatches++;
            const uint32_t u = ulp_diff(a, b);
            if (u > s.max_ulp) {
                s.max_ulp = u;
            }
            const double d = std::fabs((double) a - (double) b);
            if (d > s.max_abs) {
                s.max_abs = d;
            }
            sum_err2 += d * d;
        }
        sum_ref2 += (double) a * (double) a;
    }
    s.nmse = sum_ref2 > 0.0 ? sum_err2 / sum_ref2 : sum_err2;
    return s;
}

struct case_result {
    std::string        name;
    double             ms = 0.0;
    std::vector<float> data;
};

static void write_results(const std::string & path, const std::vector<case_result> & res) {
    FILE * f = std::fopen(path.c_str(), "wb");
    GGML_ASSERT(f != nullptr);
    const uint32_t ncases = (uint32_t) res.size();
    GGML_ASSERT(std::fwrite(&ncases, sizeof(ncases), 1, f) == 1);
    for (const auto & r : res) {
        const uint32_t nlen = (uint32_t) r.name.size();
        const uint64_t dlen = (uint64_t) r.data.size();
        GGML_ASSERT(std::fwrite(&nlen, sizeof(nlen), 1, f) == 1);
        GGML_ASSERT(std::fwrite(r.name.data(), 1, nlen, f) == nlen);
        GGML_ASSERT(std::fwrite(&r.ms, sizeof(r.ms), 1, f) == 1);
        GGML_ASSERT(std::fwrite(&dlen, sizeof(dlen), 1, f) == 1);
        if (dlen > 0) {
            GGML_ASSERT(std::fwrite(r.data.data(), sizeof(float), dlen, f) == dlen);
        }
    }
    std::fclose(f);
}

static std::vector<case_result> read_results(const std::string & path) {
    FILE * f = std::fopen(path.c_str(), "rb");
    GGML_ASSERT(f != nullptr);
    uint32_t ncases = 0;
    GGML_ASSERT(std::fread(&ncases, sizeof(ncases), 1, f) == 1);
    std::vector<case_result> res(ncases);
    for (uint32_t i = 0; i < ncases; ++i) {
        uint32_t nlen = 0;
        uint64_t dlen = 0;
        GGML_ASSERT(std::fread(&nlen, sizeof(nlen), 1, f) == 1);
        res[i].name.resize(nlen);
        GGML_ASSERT(std::fread(res[i].name.data(), 1, nlen, f) == nlen);
        GGML_ASSERT(std::fread(&res[i].ms, sizeof(res[i].ms), 1, f) == 1);
        GGML_ASSERT(std::fread(&dlen, sizeof(dlen), 1, f) == 1);
        res[i].data.resize(dlen);
        if (dlen > 0) {
            GGML_ASSERT(std::fread(res[i].data.data(), sizeof(float), dlen, f) == dlen);
        }
    }
    std::fclose(f);
    return res;
}

static ggml_backend_t init_cuda_backend() {
    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!dev) {
        return nullptr;
    }
    return ggml_backend_dev_init(dev, nullptr);
}

static case_result run_mmvf_case(ggml_backend_t backend, const std::string & name,
        int64_t K, int64_t M, int64_t N, int n_iters) {
    ggml_context_ptr ctx_ptr(ggml_init({ ggml_tensor_overhead()*32 + ggml_graph_overhead(), nullptr, true }));
    ggml_context * ctx = ctx_ptr.get();

    ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
    ggml_tensor * y = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
    ggml_tensor * d = ggml_mul_mat(ctx, w, y);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, d);

    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
    ggml_backend_buffer_ptr wbuf(ggml_backend_buft_alloc_buffer(buft, ggml_backend_buft_get_alloc_size(buft, w)));
    GGML_ASSERT(wbuf);
    ggml_backend_buffer_set_usage(wbuf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    GGML_ASSERT(ggml_backend_tensor_alloc(wbuf.get(), w, ggml_backend_buffer_get_base(wbuf.get())) == GGML_STATUS_SUCCESS);

    size_t act_sz = GGML_PAD(ggml_nbytes(y), 128) + 128 + GGML_PAD(ggml_nbytes(d), 128) + 128;
    ggml_backend_buffer_ptr abuf(ggml_backend_alloc_buffer(backend, act_sz));
    GGML_ASSERT(abuf);
    char * base = (char *) GGML_PAD((uintptr_t) ggml_backend_buffer_get_base(abuf.get()), 128);
    GGML_ASSERT(ggml_backend_tensor_alloc(abuf.get(), y, base) == GGML_STATUS_SUCCESS);
    GGML_ASSERT(ggml_backend_tensor_alloc(abuf.get(), d, base + GGML_PAD(ggml_nbytes(y), 128) + 128) == GGML_STATUS_SUCCESS);

    std::mt19937 rng(12345 + (uint32_t)(K + M*7 + N*31));
    std::normal_distribution<float> dist(0.0f, 0.5f);
    std::vector<float> hw(K * M), hy(K * N);
    for (float & v : hw) { v = dist(rng); }
    for (float & v : hy) { v = dist(rng); }
    ggml_backend_tensor_set(w, hw.data(), 0, ggml_nbytes(w));
    ggml_backend_tensor_set(y, hy.data(), 0, ggml_nbytes(y));

    GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(backend);

    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < n_iters; ++it) {
        GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
    }
    ggml_backend_synchronize(backend);
    const auto t1 = std::chrono::steady_clock::now();

    case_result out;
    out.name = name;
    out.ms   = std::chrono::duration<double, std::milli>(t1 - t0).count() / n_iters;
    out.data.resize(ggml_nelements(d));
    ggml_backend_tensor_get(d, out.data.data(), 0, ggml_nbytes(d));
    return out;
}

static ggml_tensor * make_gdn_node(ggml_context * ctx, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v,
        ggml_tensor * g, ggml_tensor * beta, ggml_tensor * state, int64_t K) {
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
    return ggml_gated_delta_net(ctx, q, k, v, g, beta, state, K);
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif
}

static case_result run_gdn_case(ggml_backend_t backend, const std::string & name,
        int64_t H, int64_t n_tokens, int64_t K, bool inject_neg_inf, int n_iters) {
    const int64_t D = 128;
    const int64_t n_seqs = 1;

    ggml_context_ptr ctx_ptr(ggml_init({ ggml_tensor_overhead()*64 + ggml_graph_overhead(), nullptr, true }));
    ggml_context * ctx = ctx_ptr.get();

    ggml_tensor * q_in  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, H, n_tokens, n_seqs);
    ggml_tensor * k_in  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, H, n_tokens, n_seqs);
    ggml_tensor * v     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, H, n_tokens, n_seqs);
    ggml_tensor * g     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H, n_tokens, n_seqs);
    ggml_tensor * beta  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H, n_tokens, n_seqs);
    ggml_tensor * state = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, D, H, n_seqs);

    ggml_tensor * q   = ggml_l2_norm(ctx, q_in, 1e-6f);
    ggml_tensor * k   = ggml_l2_norm(ctx, k_in, 1e-6f);
    ggml_tensor * out = make_gdn_node(ctx, q, k, v, g, beta, state, K);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx, backend));
    GGML_ASSERT(buf);

    std::mt19937 rng(777 + (uint32_t)(n_tokens*13 + K*3 + (inject_neg_inf ? 99 : 0)));
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::uniform_real_distribution<float> ug(-0.125f, -1e-4f);
    std::uniform_real_distribution<float> ub(0.05f, 0.95f);

    auto fill_norm = [&](ggml_tensor * t) {
        std::vector<float> buf(ggml_nelements(t));
        for (float & x : buf) { x = nd(rng); }
        ggml_backend_tensor_set(t, buf.data(), 0, ggml_nbytes(t));
    };
    fill_norm(q_in);
    fill_norm(k_in);
    fill_norm(v);
    fill_norm(state);

    {
        std::vector<float> hg(ggml_nelements(g));
        for (float & x : hg) { x = ug(rng); }
        if (inject_neg_inf) {
            for (int64_t h = 0; h < H; ++h) {
                if (n_tokens > 7)  { hg[7*H + h]   = -std::numeric_limits<float>::infinity(); }
                if (n_tokens > 23) { hg[23*H + h]  = -std::numeric_limits<float>::infinity(); }
                if (n_tokens > 130){ hg[130*H + h] = -std::numeric_limits<float>::infinity(); }
            }
        }
        ggml_backend_tensor_set(g, hg.data(), 0, ggml_nbytes(g));
    }
    {
        std::vector<float> hb(ggml_nelements(beta));
        for (float & x : hb) { x = ub(rng); }
        ggml_backend_tensor_set(beta, hb.data(), 0, ggml_nbytes(beta));
    }

    GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(backend);

    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < n_iters; ++it) {
        GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
    }
    ggml_backend_synchronize(backend);
    const auto t1 = std::chrono::steady_clock::now();

    case_result res;
    res.name = name;
    res.ms   = std::chrono::duration<double, std::milli>(t1 - t0).count() / n_iters;
    res.data.resize(ggml_nelements(out));
    ggml_backend_tensor_get(out, res.data.data(), 0, ggml_nbytes(out));
    return res;
}

static int run_worker(const std::string & suite, const std::string & outpath) {
    ggml_backend_t backend = init_cuda_backend();
    if (!backend) {
        std::fprintf(stderr, "SKIP: no GPU backend\n");
        return 2;
    }

    std::vector<case_result> res;
    if (suite == "mmvf") {
        struct shape { const char * label; int64_t K, M, N; };
        const shape shapes[] = {
            { "mmvf F32 ssm_ab K=2048 M=32 N=1",   2048, 32, 1 },
            { "mmvf F32 ssm_ab K=2048 M=32 N=2",   2048, 32, 2 },
            { "mmvf F32 ssm_ab K=2048 M=32 N=3",   2048, 32, 3 },
            { "mmvf F32 ssm_ab K=2048 M=32 N=4",   2048, 32, 4 },
            { "mmvf F32 ssm_ab K=2048 M=32 N=6",   2048, 32, 6 },
            { "mmvf F32 ssm_ab K=2048 M=32 N=8",   2048, 32, 8 },
            { "mmvf F32 shexp  K=2048 M=1  N=4",   2048,  1, 4 },
            { "mmvf F32 shexp  K=2048 M=1  N=8",   2048,  1, 8 },
            { "mmvf F32 gen    K=1024 M=64 N=4",   1024, 64, 4 },
            { "mmvf F32 gen    K=1024 M=64 N=8",   1024, 64, 8 },
            { "mmvf F32 gen    K=2048 M=64 N=6",   2048, 64, 6 },
            { "mmvf F32 gen    K=2048 M=64 N=8",   2048, 64, 8 },
        };
        for (const auto & s : shapes) {
            res.push_back(run_mmvf_case(backend, s.label, s.K, s.M, s.N, 50));
        }
    } else if (suite == "gdn") {
        res.push_back(run_gdn_case(backend, "gdn H=16 T=256  K=256 (tail-only)", 16,  256, 256, false,  3));
        res.push_back(run_gdn_case(backend, "gdn H=16 T=256  K=1",               16,  256,   1, false, 10));
        res.push_back(run_gdn_case(backend, "gdn H=16 T=256  K=4",               16,  256,   4, false, 10));
        res.push_back(run_gdn_case(backend, "gdn H=16 T=512  K=1",               16,  512,   1, false, 10));
        res.push_back(run_gdn_case(backend, "gdn H=16 T=512  K=4",               16,  512,   4, false, 10));
        res.push_back(run_gdn_case(backend, "gdn H=16 T=1024 K=1",               16, 1024,   1, false, 10));
        res.push_back(run_gdn_case(backend, "gdn H=16 T=1024 K=4",               16, 1024,   4, false, 10));
        res.push_back(run_gdn_case(backend, "gdn H=16 T=256  K=1 (-inf reset)",  16,  256,   1, true,   5));
        res.push_back(run_gdn_case(backend, "gdn H=16 T=256  K=4 (-inf reset)",  16,  256,   4, true,   5));
        res.push_back(run_gdn_case(backend, "gdn H=24 T=512  K=1",               24,  512,   1, false, 10));
        res.push_back(run_gdn_case(backend, "gdn H=24 T=512  K=4",               24,  512,   4, false, 10));
    } else if (suite == "gdn-step") {
        for (const int64_t H : { 8, 16, 24, 32, 48 }) {
            for (const int64_t T : { 1, 2, 5 }) {
                const std::string label = "gdn H=" + std::to_string(H) + " T=" + std::to_string(T);
                res.push_back(run_gdn_case(backend, label, H, T, 1, false, 2000));
            }
        }
        res.push_back(run_gdn_case(backend, "gdn H=16 T=32 (-inf reset)", 16, 32, 1, true, 200));
    } else {
        std::fprintf(stderr, "unknown suite: %s\n", suite.c_str());
        ggml_backend_free(backend);
        return 1;
    }

    write_results(outpath, res);
    ggml_backend_free(backend);
    return 0;
}

#ifndef _WIN32
static int spawn_worker(const char * self, const std::string & env_prefix,
        const std::string & suite, const std::string & outpath) {
    const std::string cmd = env_prefix + " \"" + std::string(self) + "\" --worker " + suite + " \"" + outpath + "\"";
    int rc = std::system(cmd.c_str()); // not const: the macOS WIFEXITED casts its address to int *
    if (WIFEXITED(rc)) {
        return WEXITSTATUS(rc);
    }
    return 1;
}
#endif

int main(int argc, char ** argv) {
    if (argc == 4 && std::strcmp(argv[1], "--worker") == 0) {
        return run_worker(argv[2], argv[3]);
    }
#ifdef _WIN32
    std::fprintf(stderr, "Run --worker <mmvf|gdn|gdn-step> <out.bin> on Windows.\n");
    return 2;
#else
    const pid_t pid = getpid();
    const std::string f_mmvf_fast   = "/tmp/exact_mmvf_fast_"   + std::to_string(pid) + ".bin";
    const std::string f_mmvf_gen    = "/tmp/exact_mmvf_gen_"    + std::to_string(pid) + ".bin";
    const std::string f_mmvf_cublas = "/tmp/exact_mmvf_cublas_" + std::to_string(pid) + ".bin";
    const std::string f_gdn_seq     = "/tmp/exact_gdn_seq_"     + std::to_string(pid) + ".bin";
    const std::string f_gdn_chunk   = "/tmp/exact_gdn_chunk_"   + std::to_string(pid) + ".bin";

    const std::string f_step_base   = "/tmp/exact_gdn_step_base_" + std::to_string(pid) + ".bin";
    const std::string f_step_cols   = "/tmp/exact_gdn_step_cols_" + std::to_string(pid) + ".bin";

    int rc = spawn_worker(argv[0], "GGML_CUDA_LP0080=1 GGML_CUDA_KD_MMVF=1 GGML_CUDA_KD_MMVF_GEN=1", "mmvf", f_mmvf_fast);
    if (rc == 2) { return 0; }
    GGML_ASSERT(rc == 0);
    GGML_ASSERT(spawn_worker(argv[0], "GGML_CUDA_LP0080=1 GGML_CUDA_KD_MMVF=0 GGML_CUDA_KD_MMVF_GEN=0", "mmvf", f_mmvf_gen) == 0);
    GGML_ASSERT(spawn_worker(argv[0], "GGML_CUDA_LP0080=0 GGML_CUDA_KD_MMVF=0 GGML_CUDA_KD_MMVF_GEN=0", "mmvf", f_mmvf_cublas) == 0);

    GGML_ASSERT(spawn_worker(argv[0], "GGML_CUDA_LP0049=0", "gdn", f_gdn_seq) == 0);
    GGML_ASSERT(spawn_worker(argv[0], "GGML_CUDA_LP0049=1", "gdn", f_gdn_chunk) == 0);
    GGML_ASSERT(spawn_worker(argv[0], "GGML_CUDA_PASCAL_GDN=legacy",  "gdn-step", f_step_base) == 0);
    GGML_ASSERT(spawn_worker(argv[0], "GGML_CUDA_PASCAL_GDN=auto",    "gdn-step", f_step_cols) == 0);

    const auto mmvf_fast   = read_results(f_mmvf_fast);
    const auto mmvf_gen    = read_results(f_mmvf_gen);
    const auto mmvf_cublas = read_results(f_mmvf_cublas);
    const auto gdn_seq     = read_results(f_gdn_seq);
    const auto gdn_chunk   = read_results(f_gdn_chunk);

    const auto step_base   = read_results(f_step_base);
    const auto step_cols   = read_results(f_step_cols);

    std::remove(f_step_base.c_str());
    std::remove(f_step_cols.c_str());
    std::remove(f_mmvf_fast.c_str());
    std::remove(f_mmvf_gen.c_str());
    std::remove(f_mmvf_cublas.c_str());
    std::remove(f_gdn_seq.c_str());
    std::remove(f_gdn_chunk.c_str());

    bool ok = true;

    std::printf("=== MMVF fast (kd_mmvf / kd_mmvf_gen) vs generic mul_mat_vec_f (must be bit-exact) ===\n");
    for (size_t i = 0; i < mmvf_fast.size(); ++i) {
        const cmp_stats st = compare_buffers(mmvf_gen[i].data, mmvf_fast[i].data);
        const bool pass = (st.mismatches == 0 && st.nans == 0);
        if (!pass) { ok = false; }
        std::printf("  %-34s  mismatch=%zu/%zu  max_ulp=%u  max_abs=%.3e  fast=%.4fms gen=%.4fms  %s\n",
            mmvf_fast[i].name.c_str(), st.mismatches, st.n, st.max_ulp, st.max_abs,
            mmvf_fast[i].ms, mmvf_gen[i].ms, pass ? "PASS" : "FAIL");
    }

    std::printf("\n=== 0080 (MMVF) vs cuBLAS sgemm (LP0080=0, ne11=4..8 reported separately) ===\n");
    for (size_t i = 0; i < mmvf_fast.size(); ++i) {
        const cmp_stats st = compare_buffers(mmvf_cublas[i].data, mmvf_fast[i].data);
        const bool pass = (st.nans == 0 && st.nmse < 1e-10);
        if (!pass) { ok = false; }
        std::printf("  %-34s  mismatch=%zu/%zu  max_ulp=%u  max_abs=%.3e  nmse=%.2e  mmvf=%.4fms cublas=%.4fms  %s\n",
            mmvf_fast[i].name.c_str(), st.mismatches, st.n, st.max_ulp, st.max_abs, st.nmse,
            mmvf_fast[i].ms, mmvf_cublas[i].ms, pass ? "PASS" : "FAIL");
    }

    std::printf("\n=== 0049 (chunked GDN) vs unchunked gated_delta_net (LP0049=0) ===\n");
    for (size_t i = 0; i < gdn_chunk.size(); ++i) {
        const cmp_stats st = compare_buffers(gdn_seq[i].data, gdn_chunk[i].data);
        const bool is_tail_only = (gdn_chunk[i].name.find("tail-only") != std::string::npos);
        const bool pass = is_tail_only
            ? (st.mismatches == 0 && st.nans == 0)
            : (st.nans == 0 && st.nmse < 1e-6);
        if (!pass) { ok = false; }
        const double speedup = gdn_chunk[i].ms > 0.0 ? gdn_seq[i].ms / gdn_chunk[i].ms : 0.0;
        std::printf("  %-34s  mismatch=%zu/%zu  nans=%zu  max_ulp=%u  max_abs=%.3e  nmse=%.2e  chunk=%.3fms seq=%.3fms (%.2fx)  %s\n",
            gdn_chunk[i].name.c_str(), st.mismatches, st.n, st.nans, st.max_ulp, st.max_abs, st.nmse,
            gdn_chunk[i].ms, gdn_seq[i].ms, speedup, pass ? "PASS" : "FAIL");
    }

    std::printf("\n=== GDN step kernel (GGML_CUDA_PASCAL_GDN=sm-cols) vs the default (must be bit-exact) ===\n");
    for (size_t i = 0; i < step_cols.size(); ++i) {
        const cmp_stats st = compare_buffers(step_base[i].data, step_cols[i].data);
        const bool pass = (st.mismatches == 0 && st.nans == 0);
        if (!pass) { ok = false; }
        std::printf("  %-34s  mismatch=%zu/%zu  max_ulp=%u  sm-cols=%.2fus default=%.2fus (%.2fx)  %s\n",
            step_cols[i].name.c_str(), st.mismatches, st.n, st.max_ulp, 1e3*step_cols[i].ms, 1e3*step_base[i].ms,
            step_cols[i].ms > 0.0 ? step_base[i].ms / step_cols[i].ms : 0.0, pass ? "PASS" : "FAIL");
    }

    std::printf("\nOVERALL: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
#endif
}