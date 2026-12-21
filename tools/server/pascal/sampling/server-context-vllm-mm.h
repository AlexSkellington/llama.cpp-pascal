// 0055: vLLM mm_processor_kwargs / media_io_kwargs per-request vision limits.
// Alex_C.T Pascal fork, D5 category "sampling". Fragment of tools/server/server-context.cpp: included there at its old position (it uses the definitions above that point), not a standalone header. Moved verbatim; docs/backend/pascal/sampling.md.
// local patch 0055: vLLM mm_processor_kwargs / media_io_kwargs -> per-request vision preprocessor pixel limits and
// video sampling. The limits live in the shared mtmd context, so multimodal tokenization is serialized.
static std::mutex g_vllm_mm_mutex;

struct vllm_mm_scope {
    mtmd_context * mctx = nullptr;
    std::unique_lock<std::mutex> lk;
    bool swapped = false;
    int old_min = 0, old_max = 0;
    float fps = 0.0f;
    int32_t n_frames = 0;

    vllm_mm_scope(mtmd_context * ctx, const json & data) {
        if (ctx == nullptr) { return; }
        const json mk = json_value(data, "mm_processor_kwargs", json());
        const json io = json_value(data, "media_io_kwargs", json());
        int mn = 0, mx = 0;
        if (mk.is_object()) {
            mn = json_value(mk, "min_pixels", 0);
            mx = json_value(mk, "max_pixels", 0);
            if (mk.contains("size") && mk.at("size").is_object()) {
                mn = json_value(mk.at("size"), "shortest_edge", mn);
                mx = json_value(mk.at("size"), "longest_edge", mx);
            }
            fps      = json_value(mk, "fps", 0.0f);
            n_frames = json_value(mk, "num_frames", 0);
        } else if (!mk.is_null()) {
            throw std::invalid_argument("mm_processor_kwargs must be an object");
        }
        if (io.is_object()) {
            if (io.contains("video") && io.at("video").is_object()) {
                const json & v = io.at("video");
                if (n_frames <= 0) { n_frames = json_value(v, "num_frames", 0); }
                if (fps <= 0.0f)   { fps      = json_value(v, "fps", 0.0f); }
            }
        } else if (!io.is_null()) {
            throw std::invalid_argument("media_io_kwargs must be an object");
        }
        if (mn < 0 || mx < 0 || fps < 0.0f || n_frames < 0) {
            throw std::invalid_argument("mm_processor_kwargs / media_io_kwargs: values must be positive");
        }
        lk = std::unique_lock<std::mutex>(g_vllm_mm_mutex);
        if (mn > 0 || mx > 0) {
            mtmd_get_image_pixel_limits(ctx, &old_min, &old_max);
            if (mn > 0 && mx > 0 && mx < mn) { throw std::invalid_argument("mm_processor_kwargs: max_pixels must be >= min_pixels"); }
            int nmin = mn > 0 ? mn : old_min;
            int nmax = mx > 0 ? mx : old_max;
            if (mn <= 0 && nmin > nmax) { nmin = nmax; } // only max_pixels given: the model's floor follows it down
            if (mx <= 0 && nmax < nmin) { nmax = nmin; } // only min_pixels given: the ceiling follows it up
            mtmd_set_image_pixel_limits(ctx, nmin, nmax);
            mctx = ctx;
            swapped = true;
        }
    }

    void apply(mtmd_helper_init_opt & opt) const {
        opt.video_params.fps_request      = fps;
        opt.video_params.n_frames_request = n_frames;
    }

    ~vllm_mm_scope() {
        if (swapped) { mtmd_set_image_pixel_limits(mctx, old_min, old_max); }
    }
};

static bool vllm_utf8_ok(const std::string & s) {
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = s[i];
        const int n = c < 0x80 ? 1 : (c >> 5) == 0x6 ? 2 : (c >> 4) == 0xe ? 3 : (c >> 3) == 0x1e ? 4 : 0;
        if (n == 0 || i + n > s.size()) { return false; }
        for (int k = 1; k < n; ++k) { if (((unsigned char) s[i + k] >> 6) != 0x2) { return false; } }
        i += n;
    }
    return true;
}

