#include <functional>
#include "fwht.cuh"    // local patch kt-prefill r3
#include "mmq-few.cuh" // local patch kt-prefill r3
#include "common-arch.cuh"
#include "common-context.cuh"
#include "mmq-config.cuh"
#include "pascal/mmq/mmq-mode.cuh"
#include "quantize.cuh"
#include "mmid.cuh"
#include "ggml-cuda.h"
#include "mmf.cuh"
#include "mmvf.cuh"
#include "mmvq.cuh"

#include <climits>
#include <cstdint>
#include <cstdlib>

// a319373bc: row-innermost MoE grid order on sm_61, on by default; GGML_CUDA_MMQ_ROW_INNERMOST=0 restores the
// column-innermost order of before it, for A/B tests. Read once per process.
bool ggml_cuda_mmq_row_innermost_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_MMQ_ROW_INNERMOST");
        return pascal_mmq_tiles_enabled() && PASCAL_ON("row-innermost", e == nullptr || atoi(e) != 0);
    }();
    return on;
}

// Alex_C.T 0210: SM-aware Stream-K split on Pascal (default: 2 = SM-aware, legacy = < nsm only, 0 = off).
int Alex_C_T_split_mode() {
    static const int mode = [] {
        const char * e = getenv("GGML_CUDA_ALEX_C_T_SPLIT");
        if (!pascal_mmq_tiles_enabled() || !PASCAL_ON("0210", true)) {
            return 0;
        }
        if (!e || !e[0]) {
            return 2;
        }
        if (e[0] == '0' || strcmp(e, "off") == 0) {
            return 0;
        }
        if (strcmp(e, "legacy") == 0) {
            return 1;
        }
        return 2;
    }();
    return mode;
}

int Alex_C_T_split_blocks(const int ntiles, const int k_chunks, const int nsm, const int occupancy,
        const int J, int * time, int mode) {
    if (mode < 0) {
        mode = Alex_C_T_split_mode();
    }
    if (mode <= 0 || ntiles <= 0 || k_chunks <= 0 || nsm <= 0) {
        if (time) { *time = 0; }
        return 0;
    }
    const int64_t work = int64_t(ntiles) * k_chunks;
    // Legacy 0210 equal-K split for ntiles < nsm
    int blocks = 0;
    int best   = 5 * k_chunks - 8;
    for (int s = 2; ntiles < nsm && s <= std::min(k_chunks, nsm * occupancy / ntiles); s++) {
        const int q    = (k_chunks + s - 1) / s;
        const int b    = ntiles * ((k_chunks + q - 1) / q);
        const int cost = q * (b > nsm ? 11 : 5);
        if (cost < best) {
            best   = cost;
            blocks = b;
        }
    }
    if (mode >= 2 && blocks == 0 && occupancy >= 2 && ntiles < 4 * nsm && k_chunks >= 8) {
        // SM-aware 2-blocks/SM Stream-K (b = nsm * occupancy: 60 on P6000, 40 on P5000, 28 on P4000, 20 on P2200, 16 on P2000).
        // Keeping 2 resident blocks/SM (16 warps) saturates all 4 Pascal warp schedulers while eliminating wave tails.
        // Cost model (calibrated on P6000/P5000): 2 concurrent blocks/SM = 10/chunk, 1 trailing block/SM = 7/chunk;
        // fixup overhead scales with J (16 for J<=32 fitting in L2, 36 for J>32) and requires a >= 12% modeled gain.
        const int b2 = nsm * occupancy;
        if ((ntiles % b2) != 0 && work >= b2) {
            const int m = (ntiles + nsm - 1) / nsm;
            const int tiling_cost = ((m / 2) * 10 + (m % 2) * 7) * k_chunks;
            const int q = int((work + b2 - 1) / b2);
            const int fixup_cost = (J <= 32) ? 16 : 36;
            const int sk_cost = q * 10 + fixup_cost;
            // For small K (k_chunks < 16), restrict to J <= 32 and low wave fill (ntiles <= b2) where fixup fits in L2.
            const bool k_ok = (k_chunks >= 16) || (J <= 32 && ntiles <= b2);
            if (k_ok && sk_cost * 100 <= tiling_cost * 88) {
                blocks = b2;
                if (time) { *time = (sk_cost + 1) / 2; }
                return blocks;
            }
        }
    }
    if (time) {
        *time = best + 8;
    }
    return blocks;
}

static void ggml_cuda_mul_mat_q_switch_type(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream, const ggml_prec prec_src1) {
    switch (args.type_x) {
        case GGML_TYPE_Q1_0:
            mul_mat_q_case<GGML_TYPE_Q1_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q2_0:
            mul_mat_q_case<GGML_TYPE_Q2_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_0:
            mul_mat_q_case<GGML_TYPE_Q4_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_1:
            mul_mat_q_case<GGML_TYPE_Q4_1, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_q_case<GGML_TYPE_Q5_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_q_case<GGML_TYPE_Q5_1, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q8_0:
            if (prec_src1 == GGML_PREC_Q8_KTP) { // local patch kt-prefill
                mul_mat_q_case<GGML_TYPE_Q8_0, GGML_PREC_Q8_KTP>(ctx, args, stream);
                break;
            }
            mul_mat_q_case<GGML_TYPE_Q8_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_TQ1_0:
            mul_mat_q_case<GGML_TYPE_TQ1_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_TQ2_0:
            mul_mat_q_case<GGML_TYPE_TQ2_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case GGML_TYPE_Q2_K:
            mul_mat_q_case<GGML_TYPE_Q2_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q3_K:
            if (prec_src1 == GGML_PREC_Q8_SCALED) { // Alex_C.T 0212
                mul_mat_q_case<GGML_TYPE_Q3_K, GGML_PREC_Q8_SCALED>(ctx, args, stream);
                break;
            }
            mul_mat_q_case<GGML_TYPE_Q3_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_K:
            if (prec_src1 == GGML_PREC_Q8_LPMOE) { // local patch 0068
                mul_mat_q_case<GGML_TYPE_Q4_K, GGML_PREC_Q8_LPMOE>(ctx, args, stream);
                break;
            }
            mul_mat_q_case<GGML_TYPE_Q4_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_K:
            if (prec_src1 == GGML_PREC_Q8_LPMOE) { // local patch 0068
                mul_mat_q_case<GGML_TYPE_Q5_K, GGML_PREC_Q8_LPMOE>(ctx, args, stream);
                break;
            }
            if (prec_src1 == GGML_PREC_Q8_KTP) { // local patch kt-prefill
                mul_mat_q_case<GGML_TYPE_Q5_K, GGML_PREC_Q8_KTP>(ctx, args, stream);
                break;
            }
            mul_mat_q_case<GGML_TYPE_Q5_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q6_K:
            if (prec_src1 == GGML_PREC_Q8_KTPHC) { // local patch kt-prefill r3
                mul_mat_q_case<GGML_TYPE_Q6_K, GGML_PREC_Q8_KTPHC>(ctx, args, stream);
                break;
            }
            if (prec_src1 == GGML_PREC_Q8_LPMOE) { // local patch 0068
                mul_mat_q_case<GGML_TYPE_Q6_K, GGML_PREC_Q8_LPMOE>(ctx, args, stream);
                break;
            }
            mul_mat_q_case<GGML_TYPE_Q6_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case GGML_TYPE_IQ1_S:
            mul_mat_q_case<GGML_TYPE_IQ1_S, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ1_M:
            PASCAL_FIRED("0211");
            mul_mat_q_case<GGML_TYPE_IQ1_M, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            mul_mat_q_case<GGML_TYPE_IQ2_XXS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_XS:
            mul_mat_q_case<GGML_TYPE_IQ2_XS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_S:
            mul_mat_q_case<GGML_TYPE_IQ2_S, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_q_case<GGML_TYPE_IQ3_XXS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_q_case<GGML_TYPE_IQ3_S, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            if (prec_src1 == GGML_PREC_Q8_LPMOE) { // local patch 0070
                mul_mat_q_case<GGML_TYPE_IQ4_XS, GGML_PREC_Q8_LPMOE>(ctx, args, stream);
                break;
            }
            mul_mat_q_case<GGML_TYPE_IQ4_XS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_q_case<GGML_TYPE_IQ4_NL, GGML_PREC_Q8>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case GGML_TYPE_MXFP4:
            // src1 at Q4 uses the native FP4 instructions, which are Blackwell-only
            if (prec_src1 == GGML_PREC_Q4) {
                mul_mat_q_case<GGML_TYPE_MXFP4, GGML_PREC_Q4>(ctx, args, stream);
                break;
            }
            mul_mat_q_case<GGML_TYPE_MXFP4, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_NVFP4:
            if (prec_src1 == GGML_PREC_Q4) {
                mul_mat_q_case<GGML_TYPE_NVFP4, GGML_PREC_Q4>(ctx, args, stream);
                break;
            }
            mul_mat_q_case<GGML_TYPE_NVFP4, GGML_PREC_Q8>(ctx, args, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

// overrides the src1 precision requested by the graph, "auto" keeps the requested one
static ggml_prec ggml_cuda_mmq_get_prec_env() {
    const char * env_c = getenv("GGML_CUDA_MMQ_PREC");
    if (env_c == nullptr) {
        return GGML_PREC_UNDEFINED;
    }
    std::string env_cpp = env_c;
    for (char & c : env_cpp) {
        c = std::tolower(c);
    }
    if (env_cpp == "q4") {
        return GGML_PREC_Q4;
    }
    if (env_cpp == "q8") {
        return GGML_PREC_Q8;
    }
    if (env_cpp != "auto") {
        GGML_LOG_WARN("%s: Unknown value for GGML_CUDA_MMQ_PREC: '%s'. Available: 'q4', 'q8', 'auto'.\n", __func__, env_cpp.c_str());
    }
    return GGML_PREC_UNDEFINED;
}

// GGML_CUDA_MMQ_PREC if set, else the src1 precision requested by the graph
static ggml_prec ggml_cuda_mmq_get_prec(const ggml_prec prec_requested) {
    static const ggml_prec prec_env = ggml_cuda_mmq_get_prec_env();
    return prec_env != GGML_PREC_UNDEFINED ? prec_env : prec_requested;
}

bool ggml_cuda_mmq_prec_src1_supported(const ggml_prec prec_requested) {
    const ggml_prec prec = ggml_cuda_mmq_get_prec(prec_requested);
    return prec == GGML_PREC_UNDEFINED || prec == GGML_PREC_Q8 || prec == GGML_PREC_Q4;
}

// src1 is quantized to Q8_1 unless the FP4 types can use 4-bit activations, in which case they
// default to the native W4A4 instructions on Blackwell.
ggml_prec ggml_cuda_mmq_get_prec_src1(const ggml_type type, const ggml_prec prec_requested, const int cc) {
    GGML_ASSERT(ggml_cuda_mmq_prec_src1_supported(prec_requested));
    const ggml_prec prec = ggml_cuda_mmq_get_prec(prec_requested);

    // Q4 only for the FP4 types on Blackwell
    const bool can_use_q4 = (type == GGML_TYPE_NVFP4 || type == GGML_TYPE_MXFP4) && blackwell_mma_available(cc);
    if (prec == GGML_PREC_Q8 || !can_use_q4) {
        return GGML_PREC_Q8;
    }
    return GGML_PREC_Q4;
}

// Tile width in ne11 (dense) / ne12 (MoE) direction with the fewest tiles that fits into shared memory, 0 if there is none.
// Alex_C.T 0211: IQ1_S/IQ2_XS/IQ2_S have 128-row tiles and, as their row fallback, 64-row tiles. The 64-row tile wins (P5000) when 128-row tiles
// give each SM at most one block, and for narrow single-column launches up to 3 blocks per SM unless both sizes fill the SMs evenly.
static bool Alex_C_T_small_tiles(const ggml_type type, const int64_t nrows, const int64_t ncols, const int nsm, const int cc) {
#ifndef PASCAL_BUILD_OFF_0229
    const bool is_q5 = (type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q5_1);
#else
    const bool is_q5 = false;
#endif
#ifndef PASCAL_BUILD_OFF_0228
    if ((!is_q5 && type != GGML_TYPE_IQ1_S && type != GGML_TYPE_IQ1_M && type != GGML_TYPE_IQ2_XS && type != GGML_TYPE_IQ2_S) || cc != GGML_CUDA_CC_DP4A || !PASCAL_ON("0211-rows", true)) {
        return false;
    }
    const int64_t J     = type == GGML_TYPE_IQ1_S ? (ncols <= 80 ? 80 : 64) : 64;
#else
    if ((!is_q5 && type != GGML_TYPE_IQ1_S && type != GGML_TYPE_IQ2_XS && type != GGML_TYPE_IQ2_S) || cc != GGML_CUDA_CC_DP4A || !PASCAL_ON("0211-rows", true)) {
        return false;
    }
    const int64_t J     = type == GGML_TYPE_IQ1_S ? (ncols <= 80 ? 80 : 64) : (is_q5 ? 64 : 48);
#endif
    const int64_t tiles = ((nrows + 127) / 128) * ((ncols + J - 1) / J);
    const int64_t per_sm_128 = (tiles + nsm - 1) / nsm;
    const int64_t per_sm_64  = (2*tiles + nsm - 1) / nsm;
    return per_sm_128 == 1 || (ncols <= 40 && per_sm_128 <= 3 && per_sm_64 != 4);
}

static int ggml_cuda_mmq_get_J_best(
        const ggml_type type, const int64_t ncols, const bool fallback, const int cc, const size_t smpbo, const ggml_prec prec_src1,
        int * nthreads_best = nullptr, const bool is_moe = false, const bool ktp_q6_jcap = false) {
    int J_best        = 0;
    int ntiles_J_best = INT_MAX;

    for (int J = 8; J <= 128 && ntiles_J_best > 1; J += 8) {
        const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(type, J, fallback, cc, prec_src1);
        if (config.type == GGML_TYPE_COUNT) {
            continue;
        }
        // local patch 0013: only the MoE caller caps Pascal J; dense/fusion callers keep wide tiles.
        if (is_moe && J > 64 && GGML_CUDA_CC_IS_NVIDIA(cc) && cc < GGML_CUDA_CC_VOLTA && PASCAL_ON("0013", true)) {
            PASCAL_FIRED("0013");
            continue;
        }
        // local patch 0032: the mid-J rows serve single-tile verify batches only. Without this, prefill chunks of types
        // whose widest tile was 64 (Q8_0, IQ4_XS/NL, IQ3_S) picked J=72 (15 tiles instead of 16) and ran 2-13% slower.
        if ((J == 56 || J == 72 || (J == 80 && (type == GGML_TYPE_Q8_0 || type == GGML_TYPE_IQ4_XS ||
                                               type == GGML_TYPE_IQ4_NL || type == GGML_TYPE_IQ3_S || type == GGML_TYPE_IQ1_S ||
                                               type == GGML_TYPE_IQ1_M || type == GGML_TYPE_IQ2_XS || type == GGML_TYPE_IQ2_S ||
                                               type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q5_1))) && ncols > J && PASCAL_ON("0032", true)) {
            PASCAL_FIRED("0032");
            continue;
        }

#ifdef PASCAL_BUILD_OFF_0228
        // Alex_C.T 0211: the 2-row J = 64 tile of IQ2_XS/IQ2_S only wins where it saves a whole 4-row J <= 48 tile (P5000).
        if ((type == GGML_TYPE_IQ2_XS || type == GGML_TYPE_IQ2_S) && cc == GGML_CUDA_CC_DP4A && !fallback && J == 64 && ncols > 64 && (ncols <= 96 || ncols > 128)) {
            continue;
        }
#endif

        // local patch kt-prefill: the I = 64 Q8_0 fallback tile only gains from J = 128 above 512 columns (measured on P5000).
        if (prec_src1 == GGML_PREC_Q8_KTP && type == GGML_TYPE_Q8_0 && J > 64 && ncols <= 512) {
            continue;
        }
        // local patch kt-prefill: dense Q6_K with short rows (Qwen4 hc_*_up, K = 256) is faster with J <= 64 on sm_61.
        if (ktp_q6_jcap && J > 64) {
            continue;
        }
        if (mmq_get_nbytes_shared(config, cc) > smpbo) {
            continue;
        }

        const int ntiles_x = (ncols + config.J - 1) / config.J;

        if (ntiles_x < ntiles_J_best) {
            J_best = J;
            if (nthreads_best) {
                *nthreads_best = config.nthreads;
            }
            ntiles_J_best = ntiles_x;
        }
    }
    return J_best;
}

// tiles on the busiest SM
static int64_t Alex_C_T_tiles_per_sm(const ggml_cuda_mmq_config & c, const int64_t nrows, const int64_t ncols, const int nsm) {
    return (((nrows + c.I - 1) / c.I) * ((ncols + c.J - 1) / c.J) + nsm - 1) / nsm;
}

// Alex_C.T 0212: sizes where the Q3_K tile with scaled int8 weights is faster than the old one (measured on a P5000, same result bits).
static bool Alex_C_T_scaled_q3_K(const int J, const int64_t n) {
    switch (J) {
        case  24: return n >= 3;
        case  32: return n >= 3 && n != 4;
        case  48: return true;
        case  64:
        case  96:
        case 128: return n != 3;
        default:  return false;
    }
}

// Alex_C.T 0214: an SM works on two tiles at a time, so an odd number of tiles on the busiest SM leaves half of it idle for one round.
// Returns the tile width with the lowest time in that model, or J_now if none is clearly better. Constants fitted on a P5000.
static int Alex_C_T_tile_width(
        const ggml_type type, const int64_t nk, const int64_t nrows, const int64_t ncols, const bool fallback, const int cc, const size_t smpbo, const int nsm,
        const ggml_prec prec_src1, const int J_now, int * nthreads) {
    // formats proven on a P5000 only: Q5_0 lost up to 29 %, IQ2_XS and IQ3_S lose at some sizes
    bool k_quant = false;
    switch (type) {
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q4_0:
#ifndef PASCAL_BUILD_OFF_0228
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
#endif
#ifndef PASCAL_BUILD_OFF_0229
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
#endif
            break;
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
            k_quant = true;
            break;
        default:
            return J_now;
    }
    const int J_min = k_quant ? J_now/3 + 1 : (J_now + 2)/3; // much narrower tiles than today's never paid off
    // time of a launch that 0210 splits, in 1/5 of a K chunk; 0 = not split
    const int split_mode = Alex_C_T_split_mode();
    const auto split_time = [&](const ggml_cuda_mmq_config & c) {
        const int tiles = ((nrows + c.I - 1) / c.I) * ((ncols + c.J - 1) / c.J);
        int time = 0;
        return c.stream_k && split_mode > 0 &&
            Alex_C_T_split_blocks(tiles, (nk + c.K_vram - 1) / c.K_vram, nsm, c.occupancy, c.J, &time, split_mode) > 0 ? time : 0;
    };
    const auto cost = [&](const ggml_cuda_mmq_config & c) -> int64_t {
        const int64_t n        = Alex_C_T_tiles_per_sm(c, nrows, ncols, nsm);
        const int64_t k_chunks = (nk + c.K_vram - 1) / c.K_vram;
        const int64_t full     = (20 + c.J) * (10*n + (n % 2 ? 3 : 0));
        // 0210 splits the sum over K when tiles under-fill or leave a wave tail on nsm SMs
        const int time = split_time(c);
        return time > 0 ? (20 + c.J) * (2 * int64_t(time)) / k_chunks : full;
    };
    const ggml_cuda_mmq_config config_now = ggml_cuda_mmq_get_config(type, J_now, fallback, cc, prec_src1);
    const bool split_now  = split_time(config_now) > 0;
    const bool keep_split = split_now && J_now <= (k_quant ? 64 : 48); // unsplit tiles narrower than these lost up to 17 %
    // how much better a width must be in the model, in %; at split launches the model is less exact away from 2048 (measured on 1600 sizes)
    const auto margin = [&](const ggml_cuda_mmq_config & c) {
        const int64_t k_chunks = (nk + c.K_vram - 1) / c.K_vram;
        if (split_now && (k_chunks < 8 || (k_chunks > 8 && split_time(c) == 0))) {
            return 130;
        }
        return split_now && type == GGML_TYPE_Q3_K ? 120 : 108;
    };
    const int64_t cost_now  = cost(config_now);
    int64_t       cost_best = cost_now;
    int           J_best    = J_now;
    for (const int J : { 128, 96, 72, 64, 48, 40, 32, 24, 16 }) {
        if (J < J_min) {
            break;
        }
        if (J == 72 && (!PASCAL_ON("0227", true) || type != GGML_TYPE_Q8_0 || ncols <= 72)) {
            continue;
        }
        const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(type, J, fallback, cc, prec_src1);
        if (config.type == GGML_TYPE_COUNT || mmq_get_nbytes_shared(config, cc) > smpbo || (keep_split && split_time(config) == 0)) {
            continue;
        }
        const int req_margin = (J == 72) ? 125 : margin(config);
        if (cost(config) < cost_best && 100*cost_now > req_margin*cost(config)) {
            cost_best = cost(config);
            J_best    = J;
            *nthreads = config.nthreads;
        }
    }
    if (J_best == J_now) {
        *nthreads = config_now.nthreads;
    }
    if (J_best == 72) { PASCAL_FIRED("0227"); }
    return J_best;
}

// local patch kt-prefill r3 (sm_61): the expert routing tables and the Q8_1 copy of the input of a MoE gate/up pair,
// kept from the first MUL_MAT_ID for the second one (same input, same ids, same tile size and Q8_1 layout).
struct ktp_moe_pack {
    ggml_cuda_pool_alloc<int32_t> ids_src1;
    ggml_cuda_pool_alloc<int32_t> ids_dst;
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tile_spec;
    ggml_cuda_pool_alloc<char> q8;
    bool    valid       = false;
    int     J_best      = 0;
    int     layout      = -1;
    int64_t ne_get_rows = 0;
    int64_t ne10_padded = 0;
    size_t  nbytes      = 0;
    explicit ktp_moe_pack(ggml_cuda_pool & pool) : ids_src1(pool), ids_dst(pool), tile_spec(pool), q8(pool) {}
};

// counts the patches that are compiled into the batch kernels, once per launch
static void mmq_count_built_in(const ggml_type type, const int cc) {
    if (cc != GGML_CUDA_CC_DP4A) {
        return;
    }
#ifndef PASCAL_BUILD_OFF_0117
    if (type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K) {
        PASCAL_FIRED("0117");
    }
#endif
#ifndef PASCAL_BUILD_OFF_0216
    if (type == GGML_TYPE_Q2_K) {
        PASCAL_FIRED("0216");
    }
#endif
#ifndef PASCAL_BUILD_OFF_0228
    if (type == GGML_TYPE_IQ1_M || type == GGML_TYPE_IQ2_XS || type == GGML_TYPE_IQ2_S) {
        PASCAL_FIRED("0228");
    }
#endif
#ifndef PASCAL_BUILD_OFF_0229
    if (type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q5_1) {
        PASCAL_FIRED("0229");
    }
#endif
#ifndef PASCAL_BUILD_OFF_q4i128
    if (type == GGML_TYPE_Q4_0) {
        PASCAL_FIRED("q4i128");
    }
#endif
}

static bool lab_mmq_mul_mat_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion, const bool fuse_glu, ggml_cuda_pool_alloc<char> * shared_pack,
        ktp_moe_pack * moe_pack = nullptr, const ggml_tensor * ktp_hc = nullptr, const bool ktp_hc_write_gate = true) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32 || dst->type  == GGML_TYPE_BF16);
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.

    // Fused gate/up/GLU: src0 is the up weight, dst the GLU output.
    // Fused scale (no gate): dst is the MUL_MAT whose attached weight scale is applied.
    const ggml_tensor * gate = fusion ? fusion->gate : nullptr;
    ggml_cuda_mm_fusion_args_device fusion_device = {};
    if (fusion) {
        GGML_ASSERT(!fusion->x_bias && !fusion->gate_bias);
        // NVFP4 weight scales (only applied for NVFP4): one value per tensor, or one per expert with ids.
        for (const ggml_tensor * scale : { fusion->x_scale, fusion->gate_scale }) {
            GGML_ASSERT(!scale || (src0->type == GGML_TYPE_NVFP4 && scale->type == GGML_TYPE_F32 && ggml_is_contiguous(scale) &&
                ggml_nelements(scale) == (ids ? src0->ne[2] : 1)));
        }
        if (gate) {
            GGML_ASSERT(!fusion->x_scale == !fusion->gate_scale);
            GGML_ASSERT(gate->type == src0->type && ggml_are_same_shape(gate, src0) && ggml_are_same_stride(gate, src0));
            fusion_device.gate       = gate->data;
            fusion_device.gate_scale = fusion->gate_scale ? fusion->gate_scale->data : nullptr;
            fusion_device.glu_op     = fusion->glu_op;
            fusion_device.glu_limit  = fusion->glu_limit;
        } else {
            GGML_ASSERT(!fusion->gate_scale && fusion->x_scale);
        }
        fusion_device.x_scale = fusion->x_scale ? fusion->x_scale->data : nullptr;
    }

    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();

    const int    id    = ggml_cuda_get_device();
    const int    cc    = ggml_cuda_info().devices[id].cc;
    const size_t smpbo = ggml_cuda_info().devices[id].smpbo;

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));

    const char  * src0_d = (const char  *) src0->data;
    void        *  dst_d =                  dst->data;

    // If src0 (or the fused gate weight) is a temporary compute buffer, clear any potential padding.
    for (const ggml_tensor * t : { src0, gate }) {
        if (t && ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
            const size_t size_data  = ggml_nbytes(t);
            const size_t size_alloc = ggml_backend_buffer_get_alloc_size(t->buffer, t);
            if (size_alloc > size_data) {
                GGML_ASSERT(ggml_is_contiguously_allocated(t));
                GGML_ASSERT(!t->view_src);
                CUDA_CHECK(cudaMemsetAsync((char *) t->data + size_data, 0, size_alloc - size_data, stream));
            }
        }
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const bool small_tiles = !ids && !fusion_device.gate &&
        Alex_C_T_small_tiles(src0->type, ne01, ne11, ggml_cuda_info().devices[ggml_cuda_get_device()].nsm, cc);
    const bool fallback = small_tiles || ggml_cuda_mmq_needs_fallback(ne01);
    if (small_tiles) {
        PASCAL_FIRED("0211-rows");
        PASCAL_FIRED_MODE("mmq-lowbit", "dp4a");
    }

    // With fusion dst is the GLU output or the scale node, not a MUL_MAT; the src1 precision requested by the fused MUL_MATs is in the fusion args.
    ggml_prec prec_src1 = ggml_cuda_mmq_get_prec_src1(src0->type, fusion ? fusion->prec_src1 : ggml_prec_get_src(dst, 1), cc);
    // local patch 0068: MoE K-quant tiles on Pascal DP4A take the 128-thread launch bounds (GGML_CUDA_LP0068=0 disables).
    {
        static const bool lp0068 = [] { const char * e = getenv("GGML_CUDA_LP0068"); return pascal_mmq_tiles_enabled() && PASCAL_ON("0068", true) && !(e && e[0] == '0'); }();
        if (lp0068 && ids && prec_src1 == GGML_PREC_Q8 && GGML_CUDA_CC_IS_NVIDIA(cc) &&
                ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_DP4A && ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_VOLTA &&
                (src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K || src0->type == GGML_TYPE_Q6_K ||
                 src0->type == GGML_TYPE_IQ4_XS)) { // + IQ4_XS: local patch 0070
            prec_src1 = GGML_PREC_Q8_LPMOE;
            PASCAL_FIRED("0068");
            PASCAL_FIRED_MODE("mmq-tiles", "auto");
        }
    }
    // local patch kt-prefill (sm_61 only): tile shapes for Qwen4 dense prefill matmuls, bit-identical (see ktp_dense_config).
    //   GGML_CUDA_KTP_MMQ_Q8=0: Q8_0 with nrows % 128 != 0 keeps I = 128.
    //   GGML_CUDA_KTP_MMQ_Q5=0: Q5_K with >= 4096 rows keeps J <= 96.
    //   GGML_CUDA_KTP_MMQ_Q6=0: Q6_K with K <= 256 keeps J up to 128.
    bool ktp_q6_jcap = false;
    if (!ids && prec_src1 == GGML_PREC_Q8 && cc == 610) {
        static const bool ktp_q8 = [] { const char * e = getenv("GGML_CUDA_KTP_MMQ_Q8"); return pascal_mmq_tiles_enabled() && PASCAL_ON("kt-prefill", !(e && e[0] == '0')); }();
        static const bool ktp_q5 = [] { const char * e = getenv("GGML_CUDA_KTP_MMQ_Q5"); return pascal_mmq_tiles_enabled() && PASCAL_ON("kt-prefill", e != nullptr && e[0] != '0'); }();
        static const bool ktp_q6 = [] { const char * e = getenv("GGML_CUDA_KTP_MMQ_Q6"); return pascal_mmq_tiles_enabled() && PASCAL_ON("kt-prefill", !(e && e[0] == '0')); }();
        if ((ktp_q8 && src0->type == GGML_TYPE_Q8_0 && fallback) ||
            (ktp_q5 && src0->type == GGML_TYPE_Q5_K && ne01 >= 4096)) {
            prec_src1 = GGML_PREC_Q8_KTP;
            PASCAL_FIRED("kt-prefill");
            PASCAL_FIRED_MODE("mmq-tiles", "auto");
        }
        ktp_q6_jcap = ktp_q6 && src0->type == GGML_TYPE_Q6_K && ne00 <= 256;
    }

    // local patch kt-prefill r3: the hc_up + hc_pre variant (same tile shape, J and k order as the GGML_PREC_Q8 launch)
    if (ktp_hc) {
        GGML_ASSERT(!ids && !fusion && !fuse_glu && src0->type == GGML_TYPE_Q6_K && prec_src1 == GGML_PREC_Q8 && cc == 610);
        prec_src1 = GGML_PREC_Q8_KTPHC;
        fusion_device.x_scale    = ktp_hc->src[0]->data;
        fusion_device.gate_scale = ktp_hc->data;
        fusion_device.glu_op     = ktp_hc_write_gate ? GGML_GLU_OP_SWIGLU : GGML_GLU_OP_GEGLU;
        fusion_device.glu_limit  = ggml_get_op_params_f32(ktp_hc, 0);
    }

    const bool use_native_fp4 = prec_src1 == GGML_PREC_Q4;
    const size_t y_block_size       = use_native_fp4 ? sizeof(block_fp4_mmq) : sizeof(block_q8_1_mmq);
    const size_t y_values_per_block = use_native_fp4 ? QK_FP4_MMQ            : QK8_1_MMQ;

    int J_best        = 0;
    int nthreads_best = 0;
    {
        int64_t ncols_opt = ne11;
        if (ids) {
            const int64_t n_expert_used = ids->ne[0];
            ncols_opt = ne12;

            // Each expert only sees ne12*n_expert_used/ne02 tokens on average.
            ncols_opt = (ne12*n_expert_used + ne02 - 1) / ne02;

            // local patch pf-moe-jwide (PascalForge 03, opt-in with GGML_CUDA_PF_MOE_JWIDE=1): routing is skewed, so the
            // busiest experts get well above the average column count and split across two J tiles, reading their weights
            // twice. On sm_61 with deep rows (K >= 1408) widen the target ~1.5x. Tile width only: the Pascal DP4A configs of
            // the affected types have no stream-k, so every output is still summed by one thread in the same k order.
            // The 0013 MoE cap (J <= 64) still applies, so prefill ubatches of 2048 with 8 of 256 experts are unchanged.
            static const bool pf_moe_jwide = [] {
                const char * e = getenv("GGML_CUDA_PF_MOE_JWIDE");
                const char * mode = pascal_mmq_tiles_mode(e && atoi(e) != 0);
                return strcmp(mode, "jwide") == 0 && PASCAL_ON("pf-moe-jwide", true);
            }();
            if (pf_moe_jwide && cc == GGML_CUDA_CC_DP4A && ne02 >= 32 && ne00 >= 1408 && ncols_opt >= 8) {
                ncols_opt = std::min<int64_t>(ne12, (ncols_opt*3 + 1) / 2);
                PASCAL_FIRED("pf-moe-jwide");
                PASCAL_FIRED_MODE("mmq-tiles", "jwide");
            }
            if (cc == GGML_CUDA_CC_BLACKWELL && !fallback && ncols_opt <= 16 &&
                    (src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K)) {
                ncols_opt = ncols_opt <= 8 ? 16 : 32;
            }
        }

        J_best = ggml_cuda_mmq_get_J_best(src0->type, ncols_opt, fallback, cc, smpbo, prec_src1, &nthreads_best, ids != nullptr, ktp_q6_jcap);

        if (J_best > 0 && !ids && ne12*ne13 == 1 && cc == GGML_CUDA_CC_DP4A && prec_src1 == GGML_PREC_Q8 && !ktp_q6_jcap && pascal_mmq_tiles_enabled() && PASCAL_ON("0214", true)) {
            const int J_new = Alex_C_T_tile_width(src0->type, ne00, ne01, ne11, fallback, cc, smpbo, ggml_cuda_info().devices[id].nsm, prec_src1, J_best, &nthreads_best);
            if (J_new != J_best) {
                J_best = J_new;
                PASCAL_FIRED("0214");
                PASCAL_FIRED_MODE("mmq-tiles", "auto");
            }
        }
        if (src0->type == GGML_TYPE_Q3_K && !ids && !fusion && ne12*ne13 == 1 && cc == GGML_CUDA_CC_DP4A && prec_src1 == GGML_PREC_Q8 && pascal_mmq_lowbit_enabled() && PASCAL_ON("0212", true) &&
                Alex_C_T_scaled_q3_K(J_best, Alex_C_T_tiles_per_sm(ggml_cuda_mmq_get_config(src0->type, J_best, fallback, cc, prec_src1), ne01, ne11, ggml_cuda_info().devices[id].nsm))) {
            prec_src1 = GGML_PREC_Q8_SCALED;
            PASCAL_FIRED("0212");
            PASCAL_FIRED_MODE("mmq-lowbit", "dp4a");
        }
    }
    GGML_ASSERT(J_best > 0);

    // A tile of size J can read in at most J - 1 extra columns.
    // For simplicity, round up the padding of a full tile to a multiple of the number of bytes that nthreads can load in parallel.
    const size_t src1_load_chunk_size = nthreads_best * sizeof(int);
    const size_t src1_q8_1_padding = ((J_best * sizeof(block_q8_1_mmq) + src1_load_chunk_size - 1) / src1_load_chunk_size)
        * src1_load_chunk_size;

    if (!ids) {
        const int ntj = (ne1 + J_best - 1) / J_best;

        const size_t nbytes_src1_q8_1 = ne13*ne12 * ne11*ne10_padded * y_block_size/y_values_per_block + src1_q8_1_padding;
        ggml_cuda_pool_alloc<char> private_pack(ctx.pool());
        auto & src1_q8_1 = shared_pack ? *shared_pack : private_pack;
        if (src1_q8_1.ptr && src1_q8_1.actual_size < nbytes_src1_q8_1) {
            // This is the only live pool allocation carried from the first call.
            src1_q8_1.pool->free(src1_q8_1.ptr, src1_q8_1.actual_size);
            src1_q8_1.ptr = nullptr;
        }
        const bool reused_pack = src1_q8_1.ptr != nullptr;
        if (!reused_pack) {
            src1_q8_1.alloc(nbytes_src1_q8_1);
        }
        ggml_cuda_pool_alloc<float> src1_scale(ctx.pool());
        if (src0->type == GGML_TYPE_NVFP4 && use_native_fp4) {
            src1_scale.alloc(ne13*ne12*ne11 + J_best-1); // Needs to be padded for unconditional memory access.
        }

        if (!reused_pack) {
            const int64_t s11 = src1->nb[1] / ts_src1;
            const int64_t s12 = src1->nb[2] / ts_src1;
            const int64_t s13 = src1->nb[3] / ts_src1;
            if (use_native_fp4) {
                static constexpr size_t align_float8 = 32;
                const bool use_aligned_float8 = ggml_cuda_is_aligned(src1, align_float8);
                static_assert(sizeof(block_fp4_mmq) == 4 * sizeof(block_q8_1));
                quantize_mmq_fp4_cuda(src1->data, src1->type, nullptr, src1_q8_1.get(), src1_scale.ptr, src0->type, use_aligned_float8, ne10, s11, s12, s13, ne10_padded,
                                        ne11, ne12, ne13, stream);

            } else if (fuse_glu) {
                quantize_glu_mmq_q8_1_cuda(src1, nullptr, src1_q8_1.get(), src0->type, ne10_padded,
                                           ne11, ne12, ne13, stream);
            } else {
                quantize_mmq_q8_1_cuda(src1->data, src1->type, nullptr, src1_q8_1.get(), src0->type, ne10, s11, s12, s13, ne10_padded,
                                       ne11, ne12, ne13, stream);
            }
            CUDA_CHECK(cudaGetLastError());
        }

        // Stride depends on quantization format
        const int64_t s12 = use_native_fp4 ?
                                ne11 * ne10_padded * sizeof(block_fp4_mmq) / (QK_FP4_MMQ * sizeof(int)) :
                                ne11 * ne10_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
        const int64_t s13 = ne12*s12;

        const mmq_args args = {
            src0_d, src0->type, (const int *) src1_q8_1.ptr, nullptr, nullptr, dst_d, dst->type,
            src0->type == GGML_TYPE_NVFP4 && use_native_fp4 ? src1_scale.ptr : nullptr,
            ne00, ne01, ne1, s01, ne11, s1,
            ne02, ne12, s02, s12, s2,
            ne03, ne13, s03, s13, s3,
            ntj, J_best, fusion_device, small_tiles};
        mmq_count_built_in(src0->type, ggml_cuda_info().devices[ctx.device].cc);
        ggml_cuda_mul_mat_q_switch_type(ctx, args, stream, prec_src1);
        return reused_pack;
    }

    GGML_ASSERT(ne13 == 1);
    GGML_ASSERT(nb12 % nb11 == 0);
    GGML_ASSERT(nb2  % nb1  == 0);

    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows = ne12 * n_expert_used;
    GGML_ASSERT(ne1 == n_expert_used);

    // kt-prefill r3: with a pair pack the second MUL_MAT_ID reuses the routing tables and the Q8_1 input of the first
    const int  ktp_layout = (int) mmq_get_q8_1_ds_layout(src0->type, ggml_cuda_info().devices[ctx.device].cc);
    const bool ktp_reuse  = moe_pack && moe_pack->valid && !use_native_fp4 && !fuse_glu && moe_pack->J_best == J_best &&
        moe_pack->layout == ktp_layout && moe_pack->ne_get_rows == ne_get_rows && moe_pack->ne10_padded == ne10_padded;
    const bool ktp_use_pack = moe_pack && !use_native_fp4 && !fuse_glu && (ktp_reuse || !moe_pack->valid);
    ggml_cuda_pool_alloc<int32_t> ids_src1_own(ctx.pool());
    ggml_cuda_pool_alloc<int32_t> ids_dst_own(ctx.pool());
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tile_spec_own(ctx.pool());
    ggml_cuda_pool_alloc<char> src1_q8_1_own(ctx.pool());
    auto & ids_src1  = ktp_use_pack ? moe_pack->ids_src1  : ids_src1_own;
    auto & ids_dst   = ktp_use_pack ? moe_pack->ids_dst   : ids_dst_own;
    auto & tile_spec = ktp_use_pack ? moe_pack->tile_spec : tile_spec_own;
    auto & src1_q8_1 = ktp_use_pack ? moe_pack->q8        : src1_q8_1_own;
    if (!ktp_reuse) {
        ids_src1.alloc(ne_get_rows);
        ids_dst.alloc(ne_get_rows + J_best-1); // Needs to be padded for unconditional memory access.
    }

    const int ntj = ggml_cuda_mm_ids_n_tiles(ne02, ne_get_rows, J_best);
    if (!ktp_reuse) {
        tile_spec.alloc(ntj);
    }

    // gate/up activations are broadcast across experts (ne11 == 1): quantize each token once and
    // scatter to its slots. ids_src1 then holds the inverse map (token slot -> compact row).
    const bool dedup_bcast = ne11 == 1 && n_expert_used > 1;

    if (!ktp_reuse) {
        GGML_ASSERT(ids->nb[0] == ggml_element_size(ids));
        const int si1  = ids->nb[1] / ggml_element_size(ids);
        const int sis1 = nb12 / nb11;

        ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, ids_src1.get(), ids_dst.get(), tile_spec.get(),
            ne02, ne12, n_expert_used, ne11, J_best, si1, sis1, /*write_inverse =*/ dedup_bcast, dst_d, ne0, s1, s2, dst->type, stream);
        CUDA_CHECK(cudaGetLastError());
    }

    const size_t nbytes_src1_q8_1 = ne12*n_expert_used*ne10_padded * y_block_size/y_values_per_block + src1_q8_1_padding;
    GGML_ASSERT(!ktp_reuse || moe_pack->nbytes == nbytes_src1_q8_1);
    if (!ktp_reuse) {
        src1_q8_1.alloc(nbytes_src1_q8_1);
    }
    ggml_cuda_pool_alloc<float> src1_scale(ctx.pool());
    if (src0->type == GGML_TYPE_NVFP4 && use_native_fp4) {
        src1_scale.alloc(ne12*n_expert_used + J_best-1); // Needs to be padded for unconditional memory access.
    }

    const int64_t ne11_flat = ne12*n_expert_used;
    const int64_t ne12_flat = 1;
    const int64_t ne13_flat = 1;

    if (!ktp_reuse) {
        const int64_t s11 = src1->nb[1] / ts_src1;
        const int64_t s12 = src1->nb[2] / ts_src1;
        const int64_t s13 = src1->nb[3] / ts_src1;

        if (use_native_fp4) {
            static constexpr size_t align_float8 = 32;
            const bool use_aligned_float8 = ggml_cuda_is_aligned(src1, align_float8);
            if (dedup_bcast) {
                quantize_scatter_mmq_fp4_cuda(src1->data, src1->type, ids_src1.get(), src1_q8_1.get(), src1_scale.ptr, src0->type, use_aligned_float8, ne10,
                                        /*stride_token=*/s12, ne10_padded, ne12, ne11_flat, n_expert_used, stream);
            } else {
                quantize_mmq_fp4_cuda(src1->data, src1->type, ids_src1.get(), src1_q8_1.get(), src1_scale.ptr, src0->type, use_aligned_float8, ne10, s11, s12, s13,
                                        ne10_padded, ne11_flat, ne12_flat, ne13_flat, stream);
            }
        } else if (dedup_bcast) {
            quantize_scatter_mmq_q8_1_cuda(src1->data, src1->type, ids_src1.get(), src1_q8_1.get(), src0->type, ne10,
                                    /*stride_token=*/s12, ne10_padded, ne12, ne11_flat, n_expert_used, stream);
        } else if (fuse_glu) {
            quantize_glu_mmq_q8_1_cuda(src1, ids_src1.get(), src1_q8_1.get(), src0->type, ne10_padded,
                                       ne11_flat, ne12_flat, ne13_flat, stream);
        } else {
            quantize_mmq_q8_1_cuda(src1->data, src1->type, ids_src1.get(), src1_q8_1.get(), src0->type, ne10, s11, s12, s13,
                                   ne10_padded, ne11_flat, ne12_flat, ne13_flat, stream);
        }
        CUDA_CHECK(cudaGetLastError());
    }

    if (ktp_use_pack && !ktp_reuse) {
        moe_pack->valid       = true;
        moe_pack->J_best      = J_best;
        moe_pack->layout      = ktp_layout;
        moe_pack->ne_get_rows = ne_get_rows;
        moe_pack->ne10_padded = ne10_padded;
        moe_pack->nbytes      = nbytes_src1_q8_1;
    }

    static_assert(QK_FP4_MMQ == 8 * QK_MXFP4, "QK_FP4_MMQ needs to be 8 * QK_MXFP4");
    const int64_t s12 = use_native_fp4 ? ne11 * ne10_padded * sizeof(block_fp4_mmq) / (QK_FP4_MMQ * sizeof(int)) :
                                         ne11 * ne10_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
    const int64_t s13 = ne12*s12;

    // Note that ne02 is used instead of ne12 because the number of y channels determines the z dimension of the CUDA grid.
    const mmq_args args = {
        src0_d, src0->type, (const int *) src1_q8_1.get(), ids_dst.get(), tile_spec.get(), dst_d, dst->type,
        src1_scale.ptr,
        ne00, ne01, ne_get_rows, s01, ne_get_rows, s1,
        ne02,    1, s02, s12, s2,
        ne03, ne13, s03, s13, s3,
        ntj, J_best, fusion_device};

    mmq_count_built_in(src0->type, ggml_cuda_info().devices[ctx.device].cc);
    ggml_cuda_mul_mat_q_switch_type(ctx, args, stream, prec_src1);
    return false;
}

void ggml_cuda_mul_mat_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion, const bool fuse_glu) {
    GGML_ASSERT(ggml_nelements(dst) <= INT32_MAX && "MMQ dst offsets are 32-bit (local patch 0118)");
    lab_mmq_mul_mat_q(ctx, src0, src1, ids, dst, fusion, fuse_glu, nullptr);
}

bool lab_mmq_prefill_pair(ggml_backend_cuda_context & ctx, ggml_tensor * first, ggml_tensor * second) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const ggml_tensor * x = first->src[1];
    if (cc != 610 || second->src[1] != x || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x)) {
        return false;
    }
    const auto buft = ggml_backend_cuda_buffer_type(ctx.device);
    if (!x->buffer || ggml_backend_buffer_get_type(x->buffer) != buft) {
        return false;
    }
    const int warp = ggml_cuda_info().devices[ctx.device].warp_size;
    for (const ggml_tensor * y : {first, second}) {
        const ggml_tensor * w = y->src[0];
        if (!w || !w->buffer || ggml_backend_buffer_get_type(w->buffer) != buft ||
                ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
                !y->buffer || ggml_backend_buffer_get_type(y->buffer) != buft || !(y->flags & GGML_TENSOR_FLAG_COMPUTE) ||
                y->type != GGML_TYPE_F32 || y->src[2] || !ggml_is_quantized(w->type) ||
                w->ne[0] != x->ne[0] || ggml_get_op_params_i32(y, 1) != GGML_HINT_NONE ||
                ggml_cuda_should_use_mmvf(w, x->type, GGML_TYPE_F32, cc, warp, x->ne[1], false) ||
                ggml_cuda_should_use_mmf(w->type, cc, warp, w->ne, w->nb, x->ne[1], false) ||
                ggml_cuda_should_use_mmvq(w->type, cc, x->ne[1]) ||
                !ggml_cuda_should_use_mmq(w->type, cc, x->ne[1], 0) ||
                ggml_cuda_mmq_get_prec_src1(w->type, ggml_prec_get_src(y, 1), cc) == GGML_PREC_Q4) {
            return false;
        }
    }
    if (mmq_get_q8_1_ds_layout(first->src[0]->type, cc) != mmq_get_q8_1_ds_layout(second->src[0]->type, cc)) {
        return false;
    }
    // Storage lives only across the two original-order, same-stream matmuls.
    ggml_cuda_pool_alloc<char> pack(ctx.pool());
    lab_mmq_mul_mat_q(ctx, first->src[0], x, nullptr, first, nullptr, false, &pack);
    const bool hit = lab_mmq_mul_mat_q(ctx, second->src[0], x, nullptr, second, nullptr, false, &pack);
    if (hit) {
        PASCAL_FIRED("lab-mmq-pack");
        PASCAL_FIRED_MODE("mmq-arithmetic", "pack");
    }
    static const bool trace = getenv("GGML_CUDA_LAB_MMQ_PACK_TRACE") != nullptr;
    if (trace) {
        fprintf(stderr, "LAB_MMQ_REUSE gpu=%d hit=%d q=%lld k=%lld layout=%d first=%s second=%s\n",
                ctx.device, int(hit), (long long) x->ne[1], (long long) x->ne[0],
                int(mmq_get_q8_1_ds_layout(first->src[0]->type, cc)), first->name, second->name);
    }
    return true;
}


// local patch kt-prefill r3: the activation of y is quantized to Q8_1 (not FP4)
bool ktp_mmq_prec_q8(ggml_type type, const ggml_tensor * y, int cc) {
    return ggml_cuda_mmq_get_prec_src1(type, ggml_prec_get_src(y, 1), cc) != GGML_PREC_Q4;
}

// local patch kt-prefill r3: the Q8_1 MMQ layout a plain dense MUL_MAT on the MMQ path would quantize its F32 src1 into,
// or -1 when mm would not take exactly that path (ggml_cuda_mul_mat at >= 128 columns, no fusion, no scale)
int ktp_mmq_prequant_layout(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, const bool padded_k) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const ggml_tensor * w = mm->src[0];
    const ggml_tensor * x = mm->src[1];
    if (cc != 610 || mm->op != GGML_OP_MUL_MAT || !w || !x || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) ||
            x->ne[1] < 128 || x->ne[2] != 1 || x->ne[3] != 1 || (padded_k && x->ne[0] % MATRIX_ROW_PADDING != 0)) {
        return -1;
    }
    const auto buft = ggml_backend_cuda_buffer_type(ctx.device);
    const int warp = ggml_cuda_info().devices[ctx.device].warp_size;
    if (!w->buffer || ggml_backend_buffer_get_type(w->buffer) != buft ||
            ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
            !mm->buffer || ggml_backend_buffer_get_type(mm->buffer) != buft || !(mm->flags & GGML_TENSOR_FLAG_COMPUTE) ||
            mm->type != GGML_TYPE_F32 || mm->src[2] || ggml_get_src_scale(mm, 0) != nullptr || !ggml_is_quantized(w->type) ||
            w->ne[0] != x->ne[0] || w->ne[2] != 1 || w->ne[3] != 1 || ggml_get_op_params_i32(mm, 1) != GGML_HINT_NONE ||
            ggml_cuda_op_mul_mat_use_fwht(mm) || ggml_nelements(mm) > INT32_MAX ||
            ggml_cuda_should_use_mmvf(w, x->type, GGML_TYPE_F32, cc, warp, x->ne[1], false) ||
            ggml_cuda_should_use_mmf(w->type, cc, warp, w->ne, w->nb, x->ne[1], false) ||
            ggml_cuda_should_use_mmq_few(w, x, nullptr, mm, cc) ||
            ggml_cuda_should_use_mmvq(w->type, cc, x->ne[1]) ||
            !ggml_cuda_should_use_mmq(w->type, cc, x->ne[1], 0) ||
            ggml_cuda_mmq_get_prec_src1(w->type, ggml_prec_get_src(mm, 1), cc) == GGML_PREC_Q4) {
        return -1;
    }
    const mmq_q8_1_ds_layout layout = mmq_get_q8_1_ds_layout(w->type, cc);
    return layout == MMQ_Q8_1_DS_LAYOUT_D4 || layout == MMQ_Q8_1_DS_LAYOUT_DS4 ? (int) layout : -1;
}

// local patch kt-prefill r3: mm (Q6_K, plain MMQ path) with hc (DSV4_HC_PRE gated, reading mm) in its write-back
bool ktp_mmq_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * mm, const ggml_tensor * hc, const bool write_gate) {
    GGML_ASSERT(ggml_nelements(mm) <= INT32_MAX);
    lab_mmq_mul_mat_q(ctx, mm->src[0], mm->src[1], nullptr, mm, nullptr, false, nullptr, nullptr, hc, write_gate);
    return true;
}

// allocates the activation (with the tile read-ahead padding), lets fill() write it, then runs mm on it
bool ktp_mmq_run_prequant(ggml_backend_cuda_context & ctx, ggml_tensor * mm, const std::function<bool(void *)> & fill) {
    const ggml_tensor * x = mm->src[1];
    const size_t nbytes = (size_t) x->ne[1]*x->ne[0]*sizeof(block_q8_1_mmq)/QK8_1_MMQ + 128*sizeof(block_q8_1_mmq) + 4096;
    ggml_cuda_pool_alloc<char> pack(ctx.pool(), nbytes);
    if (!fill(pack.get())) {
        return false;
    }
    const bool reused = lab_mmq_mul_mat_q(ctx, mm->src[0], x, nullptr, mm, nullptr, false, &pack);
    GGML_ASSERT(reused);
    return true;
}

// local patch kt-prefill r3: a MoE gate/up MUL_MAT_ID pair on the MMQ path (the caller checked eligibility and order)
void ktp_mmq_moe_pair(ggml_backend_cuda_context & ctx, ggml_tensor * first, ggml_tensor * second) {
    GGML_ASSERT(ggml_nelements(first) <= INT32_MAX && ggml_nelements(second) <= INT32_MAX);
    ktp_moe_pack pack(ctx.pool());
    lab_mmq_mul_mat_q(ctx, first->src[0],  first->src[1],  first->src[2],  first,  nullptr, false, nullptr, &pack);
    lab_mmq_mul_mat_q(ctx, second->src[0], second->src[1], second->src[2], second, nullptr, false, nullptr, &pack);
}

bool ggml_cuda_should_use_mmq(enum ggml_type type, int cc, int64_t ne11, int64_t n_experts) {
#ifdef GGML_CUDA_FORCE_CUBLAS
    return false;
#endif // GGML_CUDA_FORCE_CUBLAS

    bool mmq_supported;

    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
// -------------------------------------------------
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
// -------------------------------------------------
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ4_NL:
// -------------------------------------------------
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
            mmq_supported = true;
            break;
        case GGML_TYPE_IQ1_M: // Alex_C.T 0211: tiles are only configured for Pascal DP4A
            mmq_supported = GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_DP4A && pascal_mmq_lowbit_enabled() && PASCAL_ON("0211", true);
            break;
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
            // MMQ configs exist for NVIDIA only.
            mmq_supported = !GGML_CUDA_CC_IS_AMD(cc);
            break;
        default:
            mmq_supported = false;
            break;
    }

    if (!mmq_supported) {
        return false;
    }

    // MMQ tiles require at least 48 KiB per-block shared memory; fall back to BLAS otherwise.
    {
        const int    id    = ggml_cuda_get_device();
        const size_t smpbo = ggml_cuda_info().devices[id].smpbo;
        if (smpbo < 48 * 1024) {
            return false;
        }
    }

    // sm_80: MMQ saturates earlier than cuBLAS.
    if (cc == GGML_CUDA_CC_AMPERE && n_experts == 0) {
        switch (type) {
            case GGML_TYPE_IQ2_XS:
            case GGML_TYPE_IQ2_S:
            case GGML_TYPE_TQ1_0:
                return ne11 < 192;
            case GGML_TYPE_Q1_0:
                return ne11 < 512;
            case GGML_TYPE_Q2_0:
            case GGML_TYPE_Q4_0:
            case GGML_TYPE_Q4_1:
            case GGML_TYPE_Q5_0:
            case GGML_TYPE_Q5_1:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_IQ1_S:
            case GGML_TYPE_IQ4_XS:
            case GGML_TYPE_IQ4_NL:
            case GGML_TYPE_TQ2_0:
                return ne11 < 384;
            default:
                return ne11 < 256;
        }
    }

    if (turing_mma_available(cc)) {
        return true;
    }

    if (ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_DP4A) {
        // for MoE, mmq is faster even without native dp4a
        // TODO: check if cards older than pascal might benefit from this as well
        return cc >= GGML_CUDA_CC_PASCAL && n_experts > 0;
    }

#ifdef GGML_CUDA_FORCE_MMQ
    return true;
#endif //GGML_CUDA_FORCE_MMQ

    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        return !fp16_mma_hardware_available(cc) || ne11 < MMQ_DP4A_MAX_BATCH_SIZE || n_experts > 0;
    }

    if (amd_mfma_available(cc)) {
        // As of ROCM 7.0 rocblas/tensile performs very poorly on CDNA3 and hipblaslt (via ROCBLAS_USE_HIPBLASLT)
        // performs better but is currently suffering from a crash on this architecture.
        // TODO: Revisit when hipblaslt is fixed on CDNA3
        if (GGML_CUDA_CC_IS_CDNA3(cc)) {
            return true;
        }
        if (n_experts > 64 || ne11 <= 128) {
            return true;
        }
        if (type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q4_1 || type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q5_1) {
            return true;
        }
        if (ne11 <= 256 && (type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_IQ2_XS || type == GGML_TYPE_IQ2_S)) {
            return true;
        }
        return false;
    }

    if (amd_wmma_available(cc)) {
        if (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
            // High expert counts are almost always better on MMQ due to
            //     the synchronization overhead in the cuBLAS/hipBLAS path:
            // https://github.com/ggml-org/llama.cpp/pull/18202
            if (n_experts >= 64) {
                return true;
            }

            // For some quantization types MMQ can have lower peak TOPS than hipBLAS
            //     so it's only faster for sufficiently small batch sizes:
            switch (type) {
                case GGML_TYPE_Q6_K:
                    return ne11 <= (GGML_CUDA_CC_IS_RDNA3_0(cc) ? 128 : 256);
                case GGML_TYPE_IQ2_XS:
                case GGML_TYPE_IQ2_S:
                    return GGML_CUDA_CC_IS_RDNA3_5(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc) || ne11 <= 128;
                default:
                    return true;
            }
        }

        // For RDNA4 MMQ is consistently faster than dequantization + hipBLAS:
        // https://github.com/ggml-org/llama.cpp/pull/18537#issuecomment-3706422301
        return true;
    }

    // gfx900 (Vega 10), gfx909, and gfx90c lack native dp4a, losing to dequant + hipBLAS
    // for dense matrices; keep MMQ only for MoE, where the
    // hipBLAS path is much slower.
    if (cc == GGML_CUDA_CC_VEGA || GGML_CUDA_CC_IS_GCN_APU(cc)) {
        return n_experts > 0;
    }

    // MUSA: the MMQ kernels compute wrong values on PH1 (MTT S5000).
    if (cc == GGML_CUDA_CC_PH1) {
        return false;
    }

    return (!GGML_CUDA_CC_IS_CDNA(cc)) || ne11 < MMQ_DP4A_MAX_BATCH_SIZE;
}

bool ggml_cuda_mmq_fusion_is_efficient(
        const ggml_type type, const ggml_prec prec_requested, const int64_t nrows_x, const int64_t ncols, const int64_t nchannels, const int device) {
    const int    cc    = ggml_cuda_info().devices[device].cc;
    const int    nsm   = ggml_cuda_info().devices[device].nsm;
    const size_t smpbo = ggml_cuda_info().devices[device].smpbo;

    // Same tile width as ggml_cuda_mul_mat_q; the fused kernel has no fallback and writes I/2 output rows per tile.
    const bool      fallback  = false;
    const ggml_prec prec_src1 = ggml_cuda_mmq_get_prec_src1(type, prec_requested, cc);
    const int       J_best    = ggml_cuda_mmq_get_J_best(type, ncols, fallback, cc, smpbo, prec_src1);
    if (J_best == 0) {
        return false;
    }
    const int64_t nrows_tile = ggml_cuda_mmq_get_config(type, J_best, fallback, cc, prec_src1).I / 2;
    const int64_t ntiles     = (ncols + J_best - 1)/J_best * ((nrows_x + nrows_tile - 1)/nrows_tile) * nchannels;
    // Same condition as launch_mul_mat_q uses to run the stream-k kernel with one block per tile.
    const int64_t tiles_nwaves             = (ntiles + nsm - 1) / nsm;
    const int64_t tiles_efficiency_percent = 100 * ntiles / (nsm*tiles_nwaves);
    return tiles_efficiency_percent >= 90;
}
