// Alex_C.T: the context is set up while the weights are read (0215, LLAMA_DIRECT_LOAD_CTX=1). Loads a small model split over two
// simulated GPUs with common_init_from_params, with the switch off and on, each case in a process of its own, and compares
// the context size, the logits and the stored kv-plan. The progress callback holds the reading back until the context
// has its memory, so a context that waits for the weights fails the check.

#if !defined(__linux__)
int main() { return 0; }
#else

#include "common.h"
#include "llama.h"
#include "llama-cpp.h"
#include "ggml-cpp.h"
#include "gguf.h"

#include "sim-gpu.h"

#include <chrono>
#include <fstream>
#include <cstdio>
#include <filesystem>
#include <map>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>

namespace fs = std::filesystem;

static void write_model(const std::string & vocab, const std::string & path) {
    gguf_context_ptr g(gguf_init_from_file(vocab.c_str(), { true, nullptr }));
    GGML_ASSERT(g && "run it from the root of the repository");
    gguf_set_val_u32(g.get(), "llama.context_length", 1u << 20);
    gguf_set_val_u32(g.get(), "llama.embedding_length", 256);
    gguf_set_val_u32(g.get(), "llama.block_count", 4);
    gguf_set_val_u32(g.get(), "llama.feed_forward_length", 512);
    gguf_set_val_u32(g.get(), "llama.rope.dimension_count", 64);
    gguf_set_val_u32(g.get(), "llama.attention.head_count", 4);
    gguf_set_val_u32(g.get(), "llama.attention.head_count_kv", 4);
    gguf_set_val_f32(g.get(), "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    std::mt19937 rng(1);
    auto fill = [](ggml_tensor * t, void * ud) {
        std::normal_distribution<float> dis(0.0f, 0.05f);
        std::vector<float> v(ggml_nelements(t));
        for (float & x : v) {
            x = dis(*(std::mt19937 *) ud);
        }
        if (t->type == GGML_TYPE_F32) {
            ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
        } else {
            std::vector<uint8_t> q(ggml_nbytes(t));
            ggml_quantize_chunk(t->type, v.data(), q.data(), 0, ggml_nrows(t), t->ne[0], nullptr);
            ggml_backend_tensor_set(t, q.data(), 0, q.size());
        }
    };
    llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t cpu[] = { nullptr };
    mp.devices = cpu;
    llama_model_ptr model(llama_model_init_from_user(g.get(), fill, &rng, mp));
    GGML_ASSERT(model);
    // without the optional scales of an FP8 cache: a model that has them waits for its weights
    const std::string all = path + ".all";
    llama_model_save_to_file(model.get(), all.c_str());
    ggml_context * data = nullptr;
    gguf_context_ptr from(gguf_init_from_file(all.c_str(), { false, &data })), to(gguf_init_empty());
    ggml_context_ptr data_ptr(data);
    gguf_set_kv(to.get(), from.get());
    for (int64_t i = 0; i < gguf_get_n_tensors(from.get()); ++i) {
        const char * name = gguf_get_tensor_name(from.get(), i);
        if (!strstr(name, ".k_scale") && !strstr(name, ".v_scale")) {
            gguf_add_tensor(to.get(), ggml_get_tensor(data, name));
        }
    }
    GGML_ASSERT(gguf_write_to_file(to.get(), path.c_str(), false));
    fs::remove(all);
}

//
// one load, in a process of its own (the switches are read once)
//

struct load_state {
    std::string mode;
    std::string path;
    sim_gpu *   gpu;
    int         allocs = 0;     // device buffers on it once the context is set up, that of the weights included
    bool        seen   = false; // they were there while weights were still missing
};

static bool on_progress(float p, void * ud) {
    auto * s = (load_state *) ud;
    if (p > 0.2f && p < 1.0f) {
        if (s->mode == "cancel") {
            return false;
        }
        if (s->mode == "short") {   // the rest of the file is gone while it is read
            fs::resize_file(s->path, fs::file_size(s->path) / 2);
            s->mode = "";
        }
    }
    if (p > 0.4f && p < 1.0f && !s->seen && s->mode != "wait") {
        // hold the reading back until the context is there, or for a while
        for (int i = 0; i < (s->mode == "hold" ? 2000 : 20) && s->gpu->allocs < s->allocs; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        s->seen = s->gpu->allocs >= s->allocs;
        s->mode = "wait";
    }
    return true;
}

static int child(const std::string & path, const std::string & mode, int n_ctx, int other_mib, const std::string & split) {
    static sim_gpu g0("SIM0", 512u << 20), g1("SIM1", 512u << 20);
    ggml_backend_device_register(&g0.dev);
    ggml_backend_device_register(&g1.dev);
    llama_backend_init();
    g0.take((size_t) other_mib << 20);   // another program

    // a context takes two buffers, KV and compute; with a stored plan a small one is made first
    load_state st { mode, path, &g0, n_ctx == 0 ? 5 : 3 };
    common_params params;
    params.model.path   = path;
    params.n_ctx        = n_ctx;
    params.n_parallel   = 1;
    params.n_batch      = 512;
    params.n_ubatch     = 128;
    params.n_gpu_layers = 99;
    params.warmup       = true;
    params.split_mode   = split == "tensor" ? LLAMA_SPLIT_MODE_TENSOR : LLAMA_SPLIT_MODE_LAYER;
    params.fit_params   = n_ctx == 0;
    params.fit_params_target.assign(std::max<size_t>(params.fit_params_target.size(), 8), 64u << 20);
    params.fit_params_slots = 0;
    params.cpuparams.n_threads = params.cpuparams_batch.n_threads = 2;
    params.load_progress_callback           = on_progress;
    params.load_progress_callback_user_data = &st;
    const size_t used0 = g0.used, used1 = g1.used;
    {
        common_init_result_ptr res = common_init_from_params(params);
        if (!res->model()) {
            printf("loaded=0 ");
        } else {
            llama_context * ctx = res->context();
            GGML_ASSERT(ctx);
            std::vector<llama_token> toks;
            for (int i = 0; i < 300; ++i) {
                toks.push_back(100 + i*7 % 9000);
            }
            uint64_t h = 1469598103934665603ull;
            for (size_t i = 0; i < toks.size(); i += 100) {
                std::vector<llama_token> part(toks.begin() + i, toks.begin() + i + 100);
                common_batch batch = common_batch_get_one(ctx, part);
                GGML_ASSERT(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
                const float * l = llama_get_logits_ith(ctx, -1);
                for (int k = 0; k < llama_vocab_n_tokens(llama_model_get_vocab(res->model())); ++k) {
                    uint32_t w;
                    memcpy(&w, l + k, 4);
                    h = (h ^ w) * 1099511628211ull;
                }
            }
            common_kv_plan_started();
            printf("loaded=1 n_ctx=%u logits=%016llx ", llama_n_ctx(ctx), (unsigned long long) h);
        }
    }
    printf("parallel=%d left=%zu\n", st.seen, g0.used - used0 + g1.used - used1);
    return 0;
}

//
// the cases
//

static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); ++fails; } } while (0)

using fields = std::map<std::string, std::string>;

static fields run(const std::string & self, const std::string & model, bool on, const fs::path & plans, const std::string & mode = "",
        int n_ctx = 0, int other = 0, const std::string & split = "tensor") {
    const std::string log = plans.string() + ".log";
    const std::string cmd = "LLAMA_DIRECT_LOAD=1 LLAMA_DIRECT_LOAD_CHUNK_MB=1 LLAMA_DIRECT_LOAD_QD=2 LLAMA_LOAD_HASH=1 LLAMA_DIRECT_LOAD_CTX=" +
        std::string(on ? "1" : "0") + " LLAMA_KV_PLAN_CACHE_DIR='" + plans.string() + "' '" + self + "' --child '" + model + "' '" + mode + "' " +
        std::to_string(n_ctx) + " " + std::to_string(other) + " " + split + " 2>'" + log + "'";
    FILE * p = popen(cmd.c_str(), "r");
    std::string out;
    char buf[256];
    while (fgets(buf, sizeof(buf), p)) {
        out += buf;
    }
    fields f;
    f["exit"] = std::to_string(pclose(p));
    for (const std::string & w : string_split<std::string>(string_strip(out), ' ')) {
        const size_t eq = w.find('=');
        if (eq != std::string::npos) {
            f[w.substr(0, eq)] = w.substr(eq + 1);
        }
    }
    std::ifstream in(log);
    f["log"] = std::string(std::istreambuf_iterator<char>(in), {});
    const size_t h = f["log"].find("load hash ");
    f["hash"] = h == std::string::npos ? "" : f["log"].substr(h + 10, 16);
    printf("  %-6s %s n_ctx=%d other=%d %-6s: exit %s, %s", on ? "on" : "off", split.c_str(), n_ctx, other, mode.c_str(), f["exit"].c_str(), out.c_str());
    if (f["exit"] != "0") {
        fprintf(stderr, "%s\n", f["log"].c_str());
    }
    return f;
}

static bool has(const fields & f, const char * text) { return f.at("log").find(text) != std::string::npos; }

static void same(const char * what, fields & a, fields & b) {
    CHECK(a["loaded"] == "1" && b["loaded"] == "1", "%s: did not load", what);
    CHECK(a["n_ctx"] == b["n_ctx"], "%s: context %s and %s", what, a["n_ctx"].c_str(), b["n_ctx"].c_str());
    CHECK(a["logits"] == b["logits"], "%s: the logits differ", what);
    CHECK(a["hash"] == b["hash"] && !a["hash"].empty(), "%s: the weights differ", what);
    CHECK(a["left"] == "0" && b["left"] == "0", "%s: device memory left behind", what);
    CHECK(a["parallel"] == "0", "%s: the context was there early with the switch off", what);
}

// the first line of the stored plan without the time it took: n_ctx, capacity, free memory per GPU
static std::string plan_of(const fs::path & dir) {
    std::string res;
    for (const auto & e : fs::directory_iterator(dir)) {
        if (e.path().extension() == ".kvplan") {
            std::ifstream f(e.path());
            std::string a, b, ms, rest;
            f >> a >> b >> ms;
            std::getline(f, rest);
            res += a + " " + b + rest + ";";
        }
    }
    return res;
}

static int n_markers(const fs::path & dir) {
    int n = 0;
    for (const auto & e : fs::directory_iterator(dir)) {
        n += e.path().extension() == ".starting";
    }
    return n;
}

int main(int argc, char ** argv) {
    if (argc == 7 && std::string(argv[1]) == "--child") {
        return child(argv[2], argv[3], atoi(argv[4]), atoi(argv[5]), argv[6]);
    }
    const fs::path tmp = fs::temp_directory_path() / ("test-load-async-" + std::to_string(getpid()));
    for (const char * d : { "off", "on", "cancel", "short" }) {
        fs::create_directories(tmp / d);
    }
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    const std::string model = (tmp / "model.gguf").string();
    write_model("models/ggml-vocab-llama-spm.gguf", model);
    {
        const int fd = open(model.c_str(), O_RDONLY | O_DIRECT);
        void * p = aligned_alloc(4096, 4096);
        const bool direct = fd >= 0 && pread(fd, p, 4096, 0) == 4096;
        free(p);
        close(fd);
        if (!direct) {
            printf("no O_DIRECT in %s, nothing to check\n", tmp.c_str());
            fs::remove_all(tmp);
            return 0;
        }
    }
    const std::string self = fs::read_symlink("/proc/self/exe").string();
    const fs::path d_off = tmp / "off", d_on = tmp / "on";

    printf("no stored plan: the context has to wait, and the plan is the same\n");
    fields a = run(self, model, false, d_off), b = run(self, model, true, d_on);
    same("no stored plan", a, b);
    CHECK(b["parallel"] == "0" && has(b, "waiting for the weights"), "a plan was measured while the weights were read");
    CHECK(plan_of(d_off) == plan_of(d_on) && !plan_of(d_on).empty(), "plans: %s and %s", plan_of(d_off).c_str(), plan_of(d_on).c_str());

    printf("stored plan: the context is there before the weights\n");
    a = run(self, model, false, d_off);
    b = run(self, model, true, d_on, "hold");
    same("stored plan", a, b);
    CHECK(b["parallel"] == "1" && has(b, "kv-plan cache: HIT"), "the context waited for the weights");

    printf("less free memory than in the plan\n");
    a = run(self, model, false, d_off, "", 0, 300);
    b = run(self, model, true, d_on, "", 0, 300);
    same("less memory", a, b);
    CHECK(b["parallel"] == "0" && has(b, "kv-plan cache: STALE"), "the stored plan was used with less memory");

    printf("more free memory than in the plan\n");
    a = run(self, model, false, d_off);
    b = run(self, model, true, d_on);
    same("more memory", a, b);
    CHECK(b["parallel"] == "0" && has(b, "kv-plan cache: STALE"), "the stored plan was used with more memory");
    CHECK(plan_of(d_off) == plan_of(d_on), "plans: %s and %s", plan_of(d_off).c_str(), plan_of(d_on).c_str());

    printf("a given context size, split by tensor and by layer\n");
    for (const char * split : { "tensor", "layer" }) {
        a = run(self, model, false, d_off, "", 4096, 0, split);
        b = run(self, model, true, d_on, "hold", 4096, 0, split);
        same(split, a, b);
        CHECK(b["parallel"] == "1", "%s: the context waited for the weights", split);
    }

    printf("a cancelled load, and a file that ends while it is read\n");
    for (const char * mode : { "cancel", "short" }) {
        const std::string copy = (tmp / "copy.gguf").string();
        fs::copy_file(model, copy, fs::copy_options::overwrite_existing);
        const fs::path dir = tmp / mode;
        run(self, copy, true, dir);   // stores a plan
        b = run(self, copy, true, dir, mode);
        CHECK(b["exit"] == "0" && b["loaded"] == "0", "%s: the load did not stop cleanly", mode);
        CHECK(b["left"] == "0", "%s: device memory left behind", mode);
        CHECK(n_markers(dir) == 0, "%s: the stored plan is doubted next time", mode);
        CHECK(has(b, "failed to load model") && has(b, mode[0] == 'c' ? "cancelled model load" : "the file ends inside tensor"), "%s: no error line", mode);
    }
    fs::remove_all(tmp);
    printf(fails ? "%d checks failed\n" : "context while loading: all checks passed\n", fails);
    return fails ? 1 : 0;
}
#endif
