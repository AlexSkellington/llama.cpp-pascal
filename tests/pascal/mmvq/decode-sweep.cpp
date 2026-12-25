// decode-sweep (Alex_C.T, 0223): times the decode mat-vec kernels of one GPU for each launch setting that can be chosen
// at run time, and checks that every setting gives the same bits as the current one.
//
// Nothing here changes the server or the kernels. The launch settings of the decode kernels are read from environment
// switches once per process (kd-moe, kt, kd-kt, pf-rpb, 0166, 0145, kd-mmvf, LLAMA_PASCAL_OFF), so every setting runs in
// a child process of this binary with its own environment. The current setting is the environment this binary was started
// with (start it with the server's environment to measure what the server runs).
//
// usage: decode-sweep [options] [SPEC ...]
//   SPEC  mm:TYPE:ROWS:K          one weight of ROWS x K (the part on one card), times 1..4 tokens
//         id:TYPE:ROWS:K:NE:NU:B  NE experts of ROWS x K, NU used per token, B=1 when all used experts read the same
//                                 activation (gate/up), B=0 when each reads its own (down)
//   --defaults         the shapes named in the comments of the launch tables (several inferred, see the list it prints)
//   --gguf FILE        the matrix weights of a model file (shapes only, no weights are read)
//   --split N          with --gguf: the part on one card of N under tensor split (the split axis is inferred by name)
//   --cols 1,2,3,4     tokens per mat-vec (1 = decode, 2..4 = verify of a draft)
//   --device N         CUDA device (default 0)
//   --trials N         timed computes per setting (default 15, after 3 warm-up computes)
//   --only TEXT        only specs whose text contains TEXT
//   --out DIR          scratch files and results.csv (default ./decode-sweep-out)
//   --list             print the specs and settings, run nothing
// Prints, per spec and token count: the current setting's median and spread, the best setting with the same bits, the
// read bandwidth as a share of a copy's bandwidth on this card and per SM, and any setting whose bits differ (never picked).
// Exit code 0 when it ran; it does not judge speed.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "gguf.h"

#ifdef DECODE_SWEEP_CUDART
#include <cuda_runtime_api.h>
#endif

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

#ifndef _WIN32
#include <sys/wait.h>
#include <unistd.h>
#endif

struct spec {
    bool        id = false;
    ggml_type   type = GGML_TYPE_COUNT;
    int64_t     rows = 0, k = 0, ne = 1, nu = 1;
    bool        bc = true;
    std::string text;   // as given on the command line
    std::string note;   // where the shape comes from
};

struct variant {
    std::string name;
    std::vector<std::pair<std::string, std::string>> env;   // value "+x" appends x to a comma list
};

static bool same_name(const char * a, const char * b) {   // case-insensitive (strcasecmp is not on every platform)
    for (; *a && *b; a++, b++) {
        if (tolower((unsigned char) *a) != tolower((unsigned char) *b)) return false;
    }
    return *a == *b;
}

static ggml_type type_by_name(const char * s) {
    for (int i = 0; i < GGML_TYPE_COUNT; i++) {
        const char * n = ggml_type_name((ggml_type) i);
        if (n && same_name(n, s)) {
            return (ggml_type) i;
        }
    }
    return GGML_TYPE_COUNT;
}

static bool parse_spec(const std::string & t, spec & s) {
    char op[8], tn[32];
    long r, k, ne = 1, nu = 1, b = 1;
    s = spec();
    s.text = t;
    if (sscanf(t.c_str(), "%7[^:]:%31[^:]:%ld:%ld:%ld:%ld:%ld", op, tn, &r, &k, &ne, &nu, &b) < 4) {
        return false;
    }
    s.id   = strcmp(op, "id") == 0;
    s.type = type_by_name(tn);
    s.rows = r; s.k = k; s.ne = s.id ? ne : 1; s.nu = s.id ? nu : 1; s.bc = b != 0;
    if (s.type == GGML_TYPE_COUNT || (strcmp(op, "mm") != 0 && !s.id) || r <= 0 || k <= 0 || k % ggml_blck_size(s.type) != 0 ||
            (s.id && (ne < 1 || nu < 1 || nu > ne))) {
        return false;
    }
    return true;
}

static std::string spec_text(const spec & s) {
    char b[160];
    if (s.id) {
        snprintf(b, sizeof b, "id:%s:%lld:%lld:%lld:%lld:%d", ggml_type_name(s.type), (long long) s.rows, (long long) s.k,
                (long long) s.ne, (long long) s.nu, s.bc ? 1 : 0);
    } else {
        snprintf(b, sizeof b, "mm:%s:%lld:%lld", ggml_type_name(s.type), (long long) s.rows, (long long) s.k);
    }
    return b;
}

// Shapes named in the comments of the launch tables (kd-moe, kt, kd-kt, 0166, pf-rpb, kd-mmvf). Rows are the part on one
// card of two under tensor split. "inferred" marks a number the comment does not give.
static std::vector<spec> default_specs() {
    const struct { const char * t; const char * note; } d[] = {
        { "id:IQ4_XS:256:2048:256:8:1", "kd-moe: expert gate/up, K 2048 (comment); 256 rows, 256 experts, 8 used inferred" },
        { "id:Q4_K:2048:256:256:8:0",   "kd-moe: expert down, K 256 (comment); 2048 rows, 256 experts, 8 used inferred" },
        { "id:IQ4_XS:2048:256:256:8:0", "0145: expert down in IQ4_XS, K 256 tiny-K tier (comment); rows and experts inferred" },
        { "mm:Q8_0:1024:512",           "kt: shared expert down, K 512, rows 512..2048 (comment); 1024 picked" },
        { "mm:Q8_0:256:2048",           "kt: shared expert gate/up, K 2048, rows 128..512 (comment); 256 picked" },
        { "mm:Q8_0:130:8192",           "kt: down-inject, K 8192, rows 65..260 (comment); 130 picked" },
        { "mm:Q6_K:4096:256",           "kt: hc up, K 256, rows 2048..8192 (comment); 4096 picked" },
        { "mm:Q6_K:124160:2048",        "kt: output layer, K 2048, rows 62080..248320 (comment); half of 248320 picked" },
        { "mm:Q5_K:6144:2048",          "kt: attention qkv+gate, K 2048, rows 3072..12288 (comment); 6144 picked" },
        { "mm:IQ4_XS:4096:256",         "kd-kt: IQ4_XS K 256, rows 4096..8192 (comment); 4096 picked" },
        { "mm:IQ4_XS:4096:2048",        "pf-rpb: dense IQ4_XS K >= 2048 (comment); 4096 rows inferred" },
        { "mm:Q8_0:4096:256",           "0166: Q8_0 K 256, rows >= 1024 (comment); 4096 picked" },
        { "mm:F32:256:2048",            "kd-mmvf: F32 K 2048 (comment); 256 rows inferred (router)" },
        { "mm:F16:128:2048",            "kd-mmvf: 16-bit K 2048, <= 128 rows takes 4 rows per block (comment); 128 picked" },
    };
    std::vector<spec> v;
    for (const auto & e : d) {
        spec s;
        if (parse_spec(e.t, s)) {
            s.note = e.note;
            v.push_back(s);
        }
    }
    return v;
}

// matrix weights of a model file; one card's part of N under tensor split, by an inferred rule: tensors whose name has
// "down", "attn_output" or "o_proj" are split along K, all others along the rows
static std::vector<spec> gguf_specs(const char * fname, int split) {
    std::vector<spec> v;
    ggml_context * meta = nullptr;
    gguf_context * g = gguf_init_from_file(fname, { true, &meta });
    if (!g) {
        fprintf(stderr, "cannot read %s\n", fname);
        return v;
    }
    int64_t nu = 8;
    bool nu_known = false;
    const int64_t ka = gguf_find_key(g, "general.architecture");
    if (ka >= 0) {
        const std::string key = std::string(gguf_get_val_str(g, ka)) + ".expert_used_count";
        const int64_t ku = gguf_find_key(g, key.c_str());
        if (ku >= 0) {
            nu = gguf_get_val_u32(g, ku);
            nu_known = true;
        }
    }
    bool has_output = false;
    for (ggml_tensor * t = ggml_get_first_tensor(meta); t; t = ggml_get_next_tensor(meta, t)) {
        has_output |= strcmp(t->name, "output.weight") == 0;
    }
    std::set<std::string> seen;
    for (ggml_tensor * t = ggml_get_first_tensor(meta); t; t = ggml_get_next_tensor(meta, t)) {
        const std::string n = t->name;
        const bool embd = n.find("token_embd") != std::string::npos;
        if (ggml_n_dims(t) < 2 || ggml_n_dims(t) > 3 || (embd && (has_output || n != "token_embd.weight")) ||
                (n.find("embd") != std::string::npos && !embd)) {
            continue;
        }
        if (t->ne[0] % 32 != 0 || t->ne[1] < 8) {
            continue;   // not a mat-vec weight (conv kernels, small tables)
        }
        spec s;
        s.type = t->type;
        s.k    = t->ne[0];
        s.rows = t->ne[1];
        s.id   = ggml_n_dims(t) == 3;
        s.ne   = s.id ? t->ne[2] : 1;
        s.nu   = s.id ? std::min(nu, s.ne) : 1;
        s.bc   = n.find("down") == std::string::npos;
        const bool along_k = n.find("down") != std::string::npos || n.find("attn_output") != std::string::npos ||
            n.find("o_proj") != std::string::npos;
        if (split > 1) {
            if (along_k) {
                if (s.k % (split*ggml_blck_size(s.type)) != 0) continue;
                s.k /= split;
            } else {
                s.rows /= split;
            }
        }
        const std::string key = spec_text(s);
        if (!seen.insert(key).second) {
            continue;
        }
        s.text = key;
        s.note = std::string("from ") + n + (split > 1 ? (along_k ? ", split along K (inferred)" : ", split along the rows (inferred)") : "") +
            (s.id && !nu_known ? ", 8 experts used inferred" : "") + (embd ? ", tied output layer" : "");
        v.push_back(s);
    }
    gguf_free(g);
    ggml_free(meta);
    return v;
}

// the launch settings that can be chosen at run time for this shape
static std::vector<variant> variants_for(const spec & s) {
    std::vector<variant> v;
    const bool quant = ggml_is_quantized(s.type);
    if (s.id) {
        const bool kd = (s.type == GGML_TYPE_IQ4_XS && s.k == 2048) || (s.type == GGML_TYPE_Q4_K && s.k == 256);
        if (kd) {
            v.push_back({ "kd-moe off", { { "LLAMA_PASCAL_OFF", "+kd-moe" } } });
            const int G = s.type == GGML_TYPE_Q4_K ? 4 : 1;
            for (int rpb : { 1, 2, 4, 8 }) {
                if (s.rows % (rpb*G) != 0) continue;
                for (int swap : { 0, 1 }) {
                    for (int w8 : { 0, 1 }) {
                        if (w8 && s.type != GGML_TYPE_IQ4_XS) continue;
                        for (int minb : { 1, 8 }) {
                            char n[64], c[32];
                            snprintf(c, sizeof c, "%d,%d,%d,%d", rpb, swap, w8, minb);
                            snprintf(n, sizeof n, "kd-moe rpb %d swap %d w8 %d minb %d", rpb, swap, w8, minb);
                            v.push_back({ n, { { "GGML_CUDA_KD_MOE_CFG", c } } });
                        }
                    }
                }
            }
        }
        if (quant) {
            v.push_back({ "0145 off", { { "LLAMA_PASCAL_OFF", "+0145" } } });
        }
        return v;
    }
    if (quant) {
        v.push_back({ "kt off", { { "LLAMA_PASCAL_OFF", "+kt" } } });
        v.push_back({ "0145 off", { { "LLAMA_PASCAL_OFF", "+0145" } } });
    }
    if (s.type == GGML_TYPE_IQ4_XS) {
        v.push_back({ "kd-kt off", { { "LLAMA_PASCAL_OFF", "+kd-kt" } } });
        if (s.k >= 2048) {
            // pf-rpb kernels: 2/4/8 rows at 1 column, 1/4 at 2..3 (4 warps; the comment says not bit-identical)
            for (const char * c : { "2,1,1", "4,4,4", "8,1,1", "2,4,4" }) {
                v.push_back({ std::string("pf-rpb ") + c, { { "GGML_CUDA_PF_DENSE_RPB", c } } });
            }
        }
    }
    if (s.type == GGML_TYPE_Q8_0 && s.k == 256) {
        for (const char * r : { "0", "1", "2", "4", "8" }) {
            v.push_back({ std::string("0166 rpb ") + r, { { "GGML_CUDA_LP166_RPB", r } } });
        }
    }
    if ((s.type == GGML_TYPE_F32 || s.type == GGML_TYPE_F16 || s.type == GGML_TYPE_BF16) && s.k == 2048) {
        v.push_back({ "kd-mmvf off", { { "LLAMA_PASCAL_OFF", "+kd-mmvf" } } });
        for (const char * r : { "1", "2", "4", "8" }) {
            v.push_back({ std::string("kd-mmvf rows ") + r, { { "GGML_CUDA_KD_MMVF_R", r } } });
        }
    }
    return v;
}

static std::vector<int> parse_cols(const char * s) {
    std::vector<int> c;
    for (const char * p = s; *p;) {
        const int x = atoi(p);
        if (x >= 1 && x <= 8) c.push_back(x);
        const char * q = strchr(p, ',');
        if (!q) break;
        p = q + 1;
    }
    return c;
}

static double median_of(std::vector<double> v) { std::sort(v.begin(), v.end()); return v.empty() ? 0 : v[v.size()/2]; }
static double pct_of(std::vector<double> v, double p) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0 : v[std::min(v.size() - 1, (size_t) (p*(v.size() - 1) + 0.5))];
}

static std::string weights_file(const std::string & out, const spec & s) {
    std::string n = spec_text(s);
    std::replace(n.begin(), n.end(), ':', '_');
    return out + "/w_" + n + ".bin";
}

// parent: quantizes the weight once and stores it, so the children only read it
static bool prepare_weights(const std::string & out, const spec & s) {
    const std::string f = weights_file(out, s);
    const size_t rowb = ggml_row_size(s.type, s.k);
    const size_t want = rowb*s.rows*s.ne;
    if (FILE * h = fopen(f.c_str(), "rb")) {
        fseek(h, 0, SEEK_END);
        const long z = ftell(h);
        fclose(h);
        if ((size_t) z == want) return true;
    }
    ggml_quantize_init(s.type);
    std::mt19937 e(1234);
    std::normal_distribution<float> N(0.0f, 0.02f);
    std::vector<float> im(s.k, 1.0f);
    std::vector<uint8_t> q(want);
    const int64_t chunk = std::max<int64_t>(1, (int64_t) (64 << 20)/(4*s.k));
    std::vector<float> fbuf;
    for (int64_t r0 = 0; r0 < s.rows*s.ne; r0 += chunk) {
        const int64_t nr = std::min(chunk, s.rows*s.ne - r0);
        fbuf.resize(nr*s.k);
        for (auto & x : fbuf) x = N(e);
        if (s.type == GGML_TYPE_F32) {
            memcpy(q.data() + r0*rowb, fbuf.data(), nr*rowb);
        } else if (s.type == GGML_TYPE_F16) {
            ggml_fp32_to_fp16_row(fbuf.data(), (ggml_fp16_t *) (q.data() + r0*rowb), nr*s.k);
        } else if (s.type == GGML_TYPE_BF16) {
            ggml_fp32_to_bf16_row(fbuf.data(), (ggml_bf16_t *) (q.data() + r0*rowb), nr*s.k);
        } else {
            ggml_quantize_chunk(s.type, fbuf.data(), q.data() + r0*rowb, 0, nr, s.k, im.data());
        }
    }
    FILE * h = fopen(f.c_str(), "wb");
    if (!h) return false;
    const bool ok = fwrite(q.data(), 1, q.size(), h) == q.size();
    fclose(h);
    return ok;
}

// child: times one spec at every token count with the environment it was started with
static int run_child(const spec & s, const std::vector<int> & cols, int device, int trials, const std::string & out, const std::string & obase) {
    ggml_backend_load_all();
    char bn[16];
    snprintf(bn, sizeof bn, "CUDA%d", device);
    ggml_backend_t b = ggml_backend_init_by_name(bn, nullptr);
    if (!b) {
        printf("ERROR no %s\n", bn);
        return 1;
    }
    const size_t rowb = ggml_row_size(s.type, s.k);
    const size_t wb   = rowb*s.rows*s.ne;
    std::vector<uint8_t> q(wb);
    {
        FILE * h = fopen(weights_file(out, s).c_str(), "rb");
        if (!h || fread(q.data(), 1, wb, h) != wb) {
            printf("ERROR weights\n");
            return 1;
        }
        fclose(h);
    }
    // distinct copies so that the timed reads come from memory, not from L2, as with a model's different layers
    const int R = (int) std::max<int64_t>(4, std::min<int64_t>(256, (int64_t) ((512ull << 20)/std::max<size_t>(1, wb))));
    ggml_context * cw = ggml_init({ ggml_tensor_overhead()*(R + 1), nullptr, true });
    std::vector<ggml_tensor *> w(R);
    for (int r = 0; r < R; r++) {
        w[r] = s.id ? ggml_new_tensor_3d(cw, s.type, s.k, s.rows, s.ne) : ggml_new_tensor_2d(cw, s.type, s.k, s.rows);
    }
    ggml_backend_buffer_t bw = ggml_backend_alloc_ctx_tensors(cw, b);
    if (!bw) {
        printf("ERROR alloc %zu MiB\n", (size_t) (R*wb >> 20));
        return 1;
    }
    for (int r = 0; r < R; r++) {
        ggml_backend_tensor_set(w[r], q.data(), 0, wb);
    }
    for (int nc : cols) {
        ggml_context * c = ggml_init({ ggml_tensor_overhead()*(R + 8) + ggml_graph_overhead_custom(R + 8, false), nullptr, true });
        const int64_t n1 = s.id ? (s.bc ? 1 : s.nu) : nc;
        ggml_tensor * x   = s.id ? ggml_new_tensor_3d(c, GGML_TYPE_F32, s.k, n1, nc) : ggml_new_tensor_2d(c, GGML_TYPE_F32, s.k, nc);
        ggml_tensor * ids = s.id ? ggml_new_tensor_2d(c, GGML_TYPE_I32, s.nu, nc) : nullptr;
        ggml_cgraph * g = ggml_new_graph_custom(c, R + 8, false);
        ggml_tensor * y = nullptr;
        for (int r = 0; r < R; r++) {
            y = s.id ? ggml_mul_mat_id(c, w[r], x, ids) : ggml_mul_mat(c, w[r], x);
            ggml_build_forward_expand(g, y);
        }
        ggml_backend_buffer_t bx = ggml_backend_alloc_ctx_tensors(c, b);
        std::mt19937 e(77 + nc);
        std::normal_distribution<float> N;
        std::vector<float> fx(ggml_nelements(x));
        for (auto & v : fx) v = N(e);
        ggml_backend_tensor_set(x, fx.data(), 0, ggml_nbytes(x));
        int64_t used = 1;
        if (ids) {
            std::vector<int32_t> iv(s.nu*nc);
            std::set<int32_t> all;
            for (int t = 0; t < nc; t++) {
                std::vector<int32_t> p(s.ne);
                for (int i = 0; i < s.ne; i++) p[i] = i;
                std::shuffle(p.begin(), p.end(), e);
                for (int i = 0; i < s.nu; i++) { iv[t*s.nu + i] = p[i]; all.insert(p[i]); }
            }
            ggml_backend_tensor_set(ids, iv.data(), 0, ggml_nbytes(ids));
            used = (int64_t) all.size();
        }
        std::vector<double> t_us;
        for (int i = 0; i < 3 + trials; i++) {
            ggml_backend_synchronize(b);
            const auto t0 = std::chrono::steady_clock::now();
            ggml_backend_graph_compute(b, g);
            ggml_backend_synchronize(b);
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count()/R;
            if (i >= 3) t_us.push_back(us);
        }
        std::vector<uint8_t> o(ggml_nbytes(y));
        ggml_backend_tensor_get(y, o.data(), 0, o.size());
        char fo[600];
        snprintf(fo, sizeof fo, "%s.c%d", obase.c_str(), nc);
        if (FILE * h = fopen(fo, "wb")) { fwrite(o.data(), 1, o.size(), h); fclose(h); }
        const double bytes = s.id ? (double) rowb*s.rows*used : (double) wb;
        printf("COL %d %.3f %.3f %.3f %d %.0f\n", nc, median_of(t_us), pct_of(t_us, 0.1), pct_of(t_us, 0.9), R, bytes);
        fflush(stdout);
        ggml_backend_buffer_free(bx);
        ggml_free(c);
    }
    ggml_backend_buffer_free(bw);
    ggml_free(cw);
    ggml_backend_free(b);
    return 0;
}

struct col_result { double med = 0, p10 = 0, p90 = 0, bytes = 0; bool ok = false; };

#ifndef _WIN32
// runs this binary as a child with the variant's environment; returns its results per token count
static std::map<int, col_result> run_variant(const std::string & self, const spec & s, const variant & v, const std::string & cols_arg,
        int device, int trials, const std::string & outdir, const std::string & outbase) {
    std::map<int, col_result> res;
    int fd[2];
    if (pipe(fd) != 0) return res;
    const pid_t pid = fork();
    if (pid == 0) {
        dup2(fd[1], 1);
        close(fd[0]);
        close(fd[1]);
        for (const auto & [k, val] : v.env) {
            if (!val.empty() && val[0] == '+') {
                const char * old = getenv(k.c_str());
                const std::string nv = old && *old ? std::string(old) + "," + val.substr(1) : val.substr(1);
                setenv(k.c_str(), nv.c_str(), 1);
            } else {
                setenv(k.c_str(), val.c_str(), 1);
            }
        }
        const std::string dev = std::to_string(device), tr = std::to_string(trials);
        execl(self.c_str(), self.c_str(), "--child", s.text.c_str(), "--cols", cols_arg.c_str(), "--device", dev.c_str(),
                "--trials", tr.c_str(), "--out", outdir.c_str(), "--obase", outbase.c_str(), (char *) nullptr);
        _exit(127);
    }
    close(fd[1]);
    FILE * p = fdopen(fd[0], "r");
    char line[256];
    while (p && fgets(line, sizeof line, p)) {
        int nc, R;
        col_result r;
        if (sscanf(line, "COL %d %lf %lf %lf %d %lf", &nc, &r.med, &r.p10, &r.p90, &R, &r.bytes) == 6) {
            r.ok = true;
            res[nc] = r;
        } else if (strncmp(line, "ERROR", 5) == 0) {
            fprintf(stderr, "  %s: %s", v.name.c_str(), line);
        }
    }
    if (p) fclose(p);
    int st = 0;
    waitpid(pid, &st, 0);
    return res;
}
#endif

static bool same_bytes(const std::string & a, const std::string & b) {
    FILE * x = fopen(a.c_str(), "rb");
    FILE * y = fopen(b.c_str(), "rb");
    bool same = x && y;
    while (same) {
        const int i = fgetc(x), j = fgetc(y);
        if (i != j) same = false;
        if (i == EOF || j == EOF) break;
    }
    if (x) fclose(x);
    if (y) fclose(y);
    return same;
}

int main(int argc, char ** argv) {
    std::vector<spec> specs;
    std::string out = "decode-sweep-out", only, cols_arg = "1,2,3,4", gguf, child, obase;
    int device = 0, trials = 15, split = 1;
    bool list = false;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        const auto next = [&]() -> const char * { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--defaults") { const auto d = default_specs(); specs.insert(specs.end(), d.begin(), d.end()); }
        else if (a == "--gguf") gguf = next();
        else if (a == "--split") split = atoi(next());
        else if (a == "--cols") cols_arg = next();
        else if (a == "--device") device = atoi(next());
        else if (a == "--trials") trials = std::max(3, atoi(next()));
        else if (a == "--only") only = next();
        else if (a == "--out") out = next();
        else if (a == "--list") list = true;
        else if (a == "--child") child = next();
        else if (a == "--obase") obase = next();
        else {
            spec s;
            if (!parse_spec(a, s)) { fprintf(stderr, "bad spec %s\n", a.c_str()); return 2; }
            s.text = spec_text(s);
            s.note = "command line";
            specs.push_back(s);
        }
    }
    const std::vector<int> cols = parse_cols(cols_arg.c_str());
    if (!child.empty()) {
        spec s;
        if (!parse_spec(child, s)) return 2;
        return run_child(s, cols, device, trials, out, obase);
    }
    if (!gguf.empty()) {
        const auto g = gguf_specs(gguf.c_str(), split);
        specs.insert(specs.end(), g.begin(), g.end());
    }
    if (!only.empty()) {
        specs.erase(std::remove_if(specs.begin(), specs.end(), [&](const spec & s) {
            return s.text.find(only) == std::string::npos && s.note.find(only) == std::string::npos; }), specs.end());
    }
    if (specs.empty()) {
        fprintf(stderr, "no specs: give SPEC arguments, --defaults or --gguf FILE\n");
        return 2;
    }
    printf("decode-sweep: %zu specs, tokens %s\n", specs.size(), cols_arg.c_str());
    for (const auto & s : specs) {
        printf("  %-32s %2zu settings  %s\n", s.text.c_str(), variants_for(s).size() + 1, s.note.c_str());
    }
    if (list) return 0;
#ifdef _WIN32
    fprintf(stderr, "decode-sweep runs its settings as child processes and needs fork (Linux)\n");
    return 1;
#else
    if (system(("mkdir -p '" + out + "'").c_str()) != 0) return 1;
    char self[4096];
    const ssize_t n = readlink("/proc/self/exe", self, sizeof self - 1);
    if (n <= 0) return 1;
    self[n] = 0;

    double copy_gbs = 0;
    int nsm = 0;
    std::string devname = "?";
#ifdef DECODE_SWEEP_CUDART
    {
        cudaDeviceProp p;
        if (cudaSetDevice(device) == cudaSuccess && cudaGetDeviceProperties(&p, device) == cudaSuccess) {
            nsm = p.multiProcessorCount;
            devname = p.name;
            void * a = nullptr, * bb = nullptr;
            const size_t z = 256ull << 20;
            if (cudaMalloc(&a, z) == cudaSuccess && cudaMalloc(&bb, z) == cudaSuccess) {
                cudaEvent_t e0, e1;
                cudaEventCreate(&e0); cudaEventCreate(&e1);
                std::vector<double> v;
                for (int i = 0; i < 8; i++) {
                    cudaEventRecord(e0);
                    cudaMemcpy(bb, a, z, cudaMemcpyDeviceToDevice);
                    cudaEventRecord(e1);
                    cudaEventSynchronize(e1);
                    float ms = 0;
                    cudaEventElapsedTime(&ms, e0, e1);
                    if (i >= 2) v.push_back(2.0*z/(ms*1e-3)/1e9);
                }
                copy_gbs = median_of(v);
                cudaEventDestroy(e0); cudaEventDestroy(e1);
            }
            cudaFree(a); cudaFree(bb);
            cudaDeviceReset();
        }
    }
#endif
    printf("device %d: %s, %d SMs, copy %.0f GB/s (read + write)\n", device, devname.c_str(), nsm, copy_gbs);

    FILE * csv = fopen((out + "/results.csv").c_str(), "w");
    if (csv) fprintf(csv, "device,sms,spec,tokens,setting,median_us,p10_us,p90_us,same_bits,read_gbs,share_of_copy,gbs_per_sm,note\n");
    int n_diff = 0;
    for (size_t si = 0; si < specs.size(); si++) {
        const spec & s = specs[si];
        if (!prepare_weights(out, s)) { fprintf(stderr, "cannot write weights for %s\n", s.text.c_str()); continue; }
        std::vector<variant> vs = variants_for(s);
        vs.insert(vs.begin(), { "current", {} });
        const std::string base = out + "/o" + std::to_string(si);
        std::vector<std::map<int, col_result>> rr(vs.size());
        for (size_t vi = 0; vi < vs.size(); vi++) {
            rr[vi] = run_variant(self, s, vs[vi], cols_arg, device, trials, out, base + "_v" + std::to_string(vi));
        }
        printf("\n%s  (%s)\n", s.text.c_str(), s.note.c_str());
        for (int nc : cols) {
            const col_result & cur = rr[0][nc];
            if (!cur.ok) { printf("  %d tok: current setting did not run\n", nc); continue; }
            const std::string cf = base + "_v0.c" + std::to_string(nc);
            size_t best = 0;
            std::vector<std::string> diff;
            for (size_t vi = 0; vi < vs.size(); vi++) {
                const col_result & r = rr[vi][nc];
                if (!r.ok) continue;
                const bool same = vi == 0 || same_bytes(cf, base + "_v" + std::to_string(vi) + ".c" + std::to_string(nc));
                const double gbs = r.bytes/(r.med*1e-6)/1e9;
                if (csv) {
                    fprintf(csv, "%d,%d,%s,%d,%s,%.3f,%.3f,%.3f,%d,%.1f,%.3f,%.2f,\"%s\"\n", device, nsm, s.text.c_str(), nc, vs[vi].name.c_str(),
                            r.med, r.p10, r.p90, same ? 1 : 0, gbs, copy_gbs > 0 ? gbs/copy_gbs : 0.0, nsm ? gbs/nsm : 0.0, s.note.c_str());
                }
                if (!same) { diff.push_back(vs[vi].name); n_diff++; continue; }
                if (r.med < rr[best][nc].med) best = vi;
            }
            const col_result & bst = rr[best][nc];
            const double gc = cur.bytes/(cur.med*1e-6)/1e9, gb = bst.bytes/(bst.med*1e-6)/1e9;
            printf("  %d tok: current %8.2f us (p10 %.2f, p90 %.2f), %5.0f GB/s = %3.0f %% of copy, %5.1f GB/s per SM | best same-bits: %s %8.2f us (%+.1f %%), %5.0f GB/s per card\n",
                    nc, cur.med, cur.p10, cur.p90, gc, copy_gbs > 0 ? 100.0*gc/copy_gbs : 0.0, nsm ? gc/nsm : 0.0,
                    best == 0 ? "current" : vs[best].name.c_str(), bst.med, 100.0*(bst.med - cur.med)/cur.med, gb);
            if (!diff.empty()) {
                printf("         different bits (not picked):");
                for (const auto & d : diff) printf(" [%s]", d.c_str());
                printf("\n");
            }
        }
        fflush(stdout);
    }
    if (csv) fclose(csv);
    printf("\ndone: results in %s/results.csv; %d setting(s) gave different bits from the current one\n", out.c_str(), n_diff);
    return 0;
#endif
}
