// opbench.cpp (Alex_C.T): time one MUL_MAT of any type and shape on the CUDA backend and compare outputs between two builds.
// usage: opbench LABEL OUTDIR type:m:n:k ...   (writes OUTDIR/<shape>.<LABEL>; compares with <shape>.live when it exists)
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>
int main(int argc, char ** argv) {
    ggml_backend_load_all(); ggml_backend_t b = ggml_backend_init_by_name("CUDA0", nullptr); if (!b) { printf("no CUDA0\n"); return 1; }
    for (int a = 3; a < argc; a++) {
        char tn[32]; long m, n, k; if (sscanf(argv[a], "%31[^:]:%ld:%ld:%ld", tn, &m, &n, &k) != 4) return 2;
        ggml_type t = GGML_TYPE_COUNT; for (int i = 0; i < GGML_TYPE_COUNT; i++) if (ggml_type_name((ggml_type) i) && !strcasecmp(ggml_type_name((ggml_type) i), tn)) t = (ggml_type) i;
        if (t == GGML_TYPE_COUNT) { printf("%s unknown\n", tn); continue; }
        const int R = std::max(4L, std::min(200L, (long) (6e10/(2.0*m*n*k) + 1)));
        ggml_context * c = ggml_init({ (size_t) 64 << 20, nullptr, true }); ggml_tensor * w = ggml_new_tensor_2d(c, t, k, m), * x = ggml_new_tensor_2d(c, GGML_TYPE_F32, k, n);
        ggml_cgraph * g = ggml_new_graph_custom(c, 512, false); ggml_tensor * y = nullptr; for (int r = 0; r < R; r++) { y = ggml_mul_mat(c, w, x); ggml_build_forward_expand(g, y); }
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c, b); std::mt19937 e(7); std::normal_distribution<float> N;
        std::vector<float> f(m*k), fx(n*k), im(k, 1.0f); for (auto & v : f) v = N(e); for (auto & v : fx) v = N(e); std::vector<char> q(ggml_nbytes(w));
        if (t == GGML_TYPE_F32) memcpy(q.data(), f.data(), q.size()); else ggml_quantize_chunk(t, f.data(), q.data(), 0, m, k, im.data());
        ggml_backend_tensor_set(w, q.data(), 0, q.size()); ggml_backend_tensor_set(x, fx.data(), 0, fx.size()*4);
        double best = 1e9; for (int i = 0; i < 12; i++) { ggml_backend_synchronize(b); auto s = std::chrono::steady_clock::now(); ggml_backend_graph_compute(b, g); if (i > 1) best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - s).count()/R); }
        std::vector<float> o(m*n), l(m*n); ggml_backend_tensor_get(y, o.data(), 0, o.size()*4); std::string p = std::string(argv[2]) + "/" + argv[a] + "."; char d[64] = "";
        if (FILE * h = fopen((p + argv[1]).c_str(), "wb")) { fwrite(o.data(), 4, o.size(), h); fclose(h); }
        if (strcmp(argv[1], "live")) if (FILE * h = fopen((p + "live").c_str(), "rb")) { size_t z = fread(l.data(), 4, l.size(), h); fclose(h); double s = 0, r = 0; for (size_t i = 0; i < z; i++) { s += pow((double) o[i] - l[i], 2); r += pow((double) l[i], 2); } snprintf(d, sizeof d, "  rel diff vs live %.1e", sqrt(s/r)); }
        printf("%-6s %-26s %9.2f us  %6.2f TOPS  %6.1f GB/s%s\n", argv[1], argv[a], best*1e6, 2.0*m*n*k/best/1e12, ggml_nbytes(w)/best/1e9, d); fflush(stdout); ggml_backend_buffer_free(buf); ggml_free(c); }
    ggml_backend_free(b); }