#include "mmvq.cuh"
#if __has_include("mmvq-q40-tune.h")
#include "mmvq-q40-tune.h"
#endif
#if __has_include("lp83-knobs.h")
#include "lp83-knobs.h"
#endif
#ifndef LP83_NW
#define LP83_NW 1   // local patch 0083: IQ4_XS 4..8 tokens, big matrices
#endif
#ifndef LP83_RPB
#define LP83_RPB 4  // local patch 0083
#endif
// local patch kd-moe table: 2..3 tokens -> 4 rows per warp, slot-major grid, 64-bit IQ4_XS loads (rpb,swap,w8,minb = 4,1,1,1);
// 1 token takes the dense ids path, 4+ tokens were not measured -> unmodified dispatch
#ifndef KD_MOE_TABLE
#define KD_MOE_TABLE(type, ncols_dst) ((ncols_dst) == 2 || (ncols_dst) == 3 ? kd_moe_cfg{4, 1, 1, 1} : kd_moe_cfg{0, 0, 0, 0})
#endif
#if __has_include("mmvq-moe-tune.h")
#include "mmvq-moe-tune.h"
#endif
#if __has_include("mmvq-autotune.h")
#include "mmvq-autotune.h"
#endif
#if __has_include("mmvq-pascal-tune.h")
#include "mmvq-pascal-tune.h"
#endif
#include "quantize.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"

#include <cstdint>

const void * lp0191_cached_q8(const ggml_tensor * src1); // local patch 0191 (fusion.cu)
#include <type_traits>

// only enabled on DGX Spark, where it is a gain on every type below. On the higher-bandwidth parts the kernel
// has little exposed latency left to hide and the extra requests cost more than they save.
// For perf data, see https://github.com/ggml-org/llama.cpp/pull/26705#issuecomment-5569335031
#if __CUDA_ARCH__ == GGML_CUDA_CC_GB10
// returns true only for those quants that benefit from prefetch and false otherwise
static constexpr __host__ __device__ bool mmvq_should_prefetch(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
            return true;
        default:
            return false;
    }
}
#endif

typedef float (*vec_dot_q_cuda_t)(const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs);

static constexpr __device__ vec_dot_q_cuda_t get_vec_dot_q_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return vec_dot_q1_0_q8_1;
        case GGML_TYPE_Q2_0:    return vec_dot_q2_0_q8_1;
        case GGML_TYPE_Q4_0:    return vec_dot_q4_0_q8_1;
        case GGML_TYPE_Q4_1:    return vec_dot_q4_1_q8_1;
        case GGML_TYPE_Q5_0:    return vec_dot_q5_0_q8_1;
        case GGML_TYPE_Q5_1:    return vec_dot_q5_1_q8_1;
        case GGML_TYPE_Q8_0:    return vec_dot_q8_0_q8_1;
        case GGML_TYPE_MXFP4:   return vec_dot_mxfp4_q8_1;
        case GGML_TYPE_NVFP4:   return vec_dot_nvfp4_q8_1;
        case GGML_TYPE_Q2_K:    return vec_dot_q2_K_q8_1;
        case GGML_TYPE_Q3_K:    return vec_dot_q3_K_q8_1;
        case GGML_TYPE_Q4_K:    return vec_dot_q4_K_q8_1;
        case GGML_TYPE_Q5_K:    return vec_dot_q5_K_q8_1;
        case GGML_TYPE_Q6_K:    return vec_dot_q6_K_q8_1;
        case GGML_TYPE_IQ2_XXS: return vec_dot_iq2_xxs_q8_1;
        case GGML_TYPE_IQ2_XS:  return vec_dot_iq2_xs_q8_1;
        case GGML_TYPE_IQ2_S:   return vec_dot_iq2_s_q8_1;
        case GGML_TYPE_IQ3_XXS: return vec_dot_iq3_xxs_q8_1;
        case GGML_TYPE_IQ1_S:   return vec_dot_iq1_s_q8_1;
        case GGML_TYPE_IQ1_M:   return vec_dot_iq1_m_q8_1;
        case GGML_TYPE_IQ4_NL:  return vec_dot_iq4_nl_q8_1;
        case GGML_TYPE_IQ4_XS:  return vec_dot_iq4_xs_q8_1;
        case GGML_TYPE_IQ3_S:   return vec_dot_iq3_s_q8_1;
        default:                return nullptr;
    }
}

static constexpr __host__ __device__ int get_vdr_mmvq(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return VDR_Q1_0_Q8_1_MMVQ;
        case GGML_TYPE_Q2_0:    return VDR_Q2_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_0:    return VDR_Q4_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_1:    return VDR_Q4_1_Q8_1_MMVQ;
        case GGML_TYPE_Q5_0:    return VDR_Q5_0_Q8_1_MMVQ;
        case GGML_TYPE_Q5_1:    return VDR_Q5_1_Q8_1_MMVQ;
        case GGML_TYPE_Q8_0:    return VDR_Q8_0_Q8_1_MMVQ;
        case GGML_TYPE_MXFP4:   return VDR_MXFP4_Q8_1_MMVQ;
        case GGML_TYPE_NVFP4:   return VDR_NVFP4_Q8_1_MMVQ;
        case GGML_TYPE_Q2_K:    return VDR_Q2_K_Q8_1_MMVQ;
        case GGML_TYPE_Q3_K:    return VDR_Q3_K_Q8_1_MMVQ;
        case GGML_TYPE_Q4_K:    return VDR_Q4_K_Q8_1_MMVQ;
        case GGML_TYPE_Q5_K:    return VDR_Q5_K_Q8_1_MMVQ;
        case GGML_TYPE_Q6_K:    return VDR_Q6_K_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XXS: return VDR_IQ2_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XS:  return VDR_IQ2_XS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_S:   return VDR_IQ2_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_XXS: return VDR_IQ3_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_S:   return VDR_IQ3_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_NL:  return VDR_IQ4_NL_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_XS:  return VDR_IQ4_XS_Q8_1_MMVQ;
        default:                return 1;
    }
}

// local patch 0036: the DENSE MMVQ kernel uses 128-bit-load variants for Q4_K / Q5_K; the MoE kernel keeps the originals.
static constexpr __host__ __device__ int get_vdr_mmvq_dense(ggml_type type) {
    return type == GGML_TYPE_Q4_K ? VDR_Q4_K_Q8_1_MMVQ_W16 : type == GGML_TYPE_Q5_K ? VDR_Q5_K_Q8_1_MMVQ_W16 : get_vdr_mmvq(type);
}
static constexpr __device__ vec_dot_q_cuda_t get_vec_dot_q_cuda_dense(ggml_type type) {
    return type == GGML_TYPE_Q4_K ? vec_dot_q4_K_q8_1_w16 : type == GGML_TYPE_Q5_K ? vec_dot_q5_K_q8_1_w16 :
           type == GGML_TYPE_IQ4_XS ? vec_dot_iq4_xs_q8_1_w8 /* 0037 */ : get_vec_dot_q_cuda(type);
}

// local patch 0038 (q4k): MoE-kernel switch -- 128-bit loads for Q4_K only.
static constexpr __host__ __device__ int get_vdr_mmvq_moe(ggml_type type) {
    return type == GGML_TYPE_Q4_K ? VDR_Q4_K_Q8_1_MMVQ_W16 : type == GGML_TYPE_Q5_K ? VDR_Q5_K_Q8_1_MMVQ_W16 /* 0061 */ : get_vdr_mmvq(type);
}
static constexpr __device__ vec_dot_q_cuda_t get_vec_dot_q_cuda_moe(ggml_type type) {
    return type == GGML_TYPE_Q4_K ? vec_dot_q4_K_q8_1_w16 : type == GGML_TYPE_Q5_K ? vec_dot_q5_K_q8_1_w16 /* local patch 0061 */ : get_vec_dot_q_cuda(type);
}

enum mmvq_parameter_table_id {
    MMVQ_PARAMETERS_GENERIC = 0,
    MMVQ_PARAMETERS_TURING,
    MMVQ_PARAMETERS_GCN,
    MMVQ_PARAMETERS_RDNA1,
    MMVQ_PARAMETERS_RDNA2,
    MMVQ_PARAMETERS_RDNA3_0,
    MMVQ_PARAMETERS_RDNA4,
    MMVQ_PARAMETERS_GB10,
    MMVQ_PARAMETERS_ORIN
};

static constexpr __device__ mmvq_parameter_table_id get_device_table_id() {
#if defined(RDNA4)
    return MMVQ_PARAMETERS_RDNA4;
#elif defined(RDNA3_0)
    return MMVQ_PARAMETERS_RDNA3_0;
#elif defined(RDNA1)
    return MMVQ_PARAMETERS_RDNA1;
#elif defined(RDNA2) || defined(RDNA3_5) || defined(RDNA4_M)
    return MMVQ_PARAMETERS_RDNA2;
#elif defined(GCN) || defined(CDNA)
    return MMVQ_PARAMETERS_GCN;
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA && __CUDA_ARCH__ < GGML_CUDA_CC_AMPERE
    return MMVQ_PARAMETERS_TURING;
#elif __CUDA_ARCH__ == GGML_CUDA_CC_GB10
    return MMVQ_PARAMETERS_GB10;
#elif __CUDA_ARCH__ == GGML_CUDA_CC_ORIN
    return MMVQ_PARAMETERS_ORIN;
#else
    return MMVQ_PARAMETERS_GENERIC;
#endif
}

static __host__ mmvq_parameter_table_id get_device_table_id(int cc) {
    if (GGML_CUDA_CC_IS_RDNA4(cc)) {
        return MMVQ_PARAMETERS_RDNA4;
    }
    if (GGML_CUDA_CC_IS_RDNA3_0(cc)) {
        return MMVQ_PARAMETERS_RDNA3_0;
    }
    if (GGML_CUDA_CC_IS_RDNA1(cc)) {
        return MMVQ_PARAMETERS_RDNA1;
    }
    if (GGML_CUDA_CC_IS_RDNA2(cc) || GGML_CUDA_CC_IS_RDNA3_5(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
        return MMVQ_PARAMETERS_RDNA2;
    }
    if (GGML_CUDA_CC_IS_GCN(cc) || GGML_CUDA_CC_IS_CDNA(cc)) {
        return MMVQ_PARAMETERS_GCN;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_VOLTA && ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_AMPERE) {
        return MMVQ_PARAMETERS_TURING;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_GB10) {
        return MMVQ_PARAMETERS_GB10;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_ORIN) {
        return MMVQ_PARAMETERS_ORIN;
    }
    return MMVQ_PARAMETERS_GENERIC;
}

// Per-architecture maximum batch size for which MMVQ should be used for MUL_MAT_ID.
// Returns a value <= MMVQ_MAX_BATCH_SIZE. Default is MMVQ_MAX_BATCH_SIZE.
// Check https://github.com/ggml-org/llama.cpp/pull/20905#issuecomment-4145835627 for details

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_pascal_older(ggml_type type) {
    // local patch 0062: measured on sm_61 (P5000, moebench 2026-11-14); see apply0062.py
    switch (type) {
        case GGML_TYPE_Q8_0:    return 8;
        case GGML_TYPE_Q6_K:    return 14;
        case GGML_TYPE_NVFP4:   return 4;   // not measured: upstream value
        case GGML_TYPE_IQ1_S: case GGML_TYPE_IQ1_M: case GGML_TYPE_IQ2_S: case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ3_XXS:
                                return 8;   // not measured: MMVQ_MAX_BATCH_SIZE
        default:                return MMVQ_MOE_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_turing_plus(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 7;
        case GGML_TYPE_IQ3_S:   return 6;
        case GGML_TYPE_IQ3_XXS: return 7;
        case GGML_TYPE_MXFP4:   return 7;
        case GGML_TYPE_NVFP4:   return 8;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_gcn(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 5;
        case GGML_TYPE_IQ1_M:   return 5;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 5;
        case GGML_TYPE_Q4_1:    return 5;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_Q8_0:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_cdna(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 5;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna1_rdna2(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_K:    return 5;
        case GGML_TYPE_Q5_K:    return 6;
        case GGML_TYPE_Q6_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna3(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 6;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna4(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 7;
        case GGML_TYPE_IQ1_M:   return 7;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 7;
        case GGML_TYPE_IQ4_XS:  return 5;
        case GGML_TYPE_MXFP4:   return 5;
        case GGML_TYPE_NVFP4:   return 5;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 7;
        case GGML_TYPE_Q4_1:    return 7;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_0:    return 7;
        case GGML_TYPE_Q5_1:    return 7;
        case GGML_TYPE_Q5_K:    return 5;
        case GGML_TYPE_Q6_K:    return 5;
        case GGML_TYPE_Q8_0:    return 7;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

// Host function: returns the max batch size for the current arch+type at runtime.
int get_mmvq_mmid_max_batch(ggml_type type, int cc) {
    // NVIDIA: P100, Volta, Ada Lovelace, and Blackwell always use MMVQ for MUL_MAT_ID.
    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        cc = ggml_cuda_highest_compiled_arch(cc);
        if (cc == GGML_CUDA_CC_PASCAL || cc == GGML_CUDA_CC_VOLTA || cc >= GGML_CUDA_CC_ADA_LOVELACE) {
            return MMVQ_MAX_BATCH_SIZE;
        }
        if (cc >= GGML_CUDA_CC_TURING) {
            return get_mmvq_mmid_max_batch_turing_plus(type);
        }
        return get_mmvq_mmid_max_batch_pascal_older(type);
    }

    // AMD
    if (GGML_CUDA_CC_IS_AMD(cc)) {
        if (GGML_CUDA_CC_IS_RDNA4(cc)) {
            return get_mmvq_mmid_max_batch_rdna4(type);
        }
        if (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
            return get_mmvq_mmid_max_batch_rdna3(type);
        }
        if (GGML_CUDA_CC_IS_RDNA1(cc) || GGML_CUDA_CC_IS_RDNA2(cc)) {
            return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
        }
        if (GGML_CUDA_CC_IS_CDNA(cc)) {
            return get_mmvq_mmid_max_batch_cdna(type);
        }
        if (GGML_CUDA_CC_IS_GCN(cc)) {
            return get_mmvq_mmid_max_batch_gcn(type);
        }
    }
    return MMVQ_MAX_BATCH_SIZE;
}

bool ggml_cuda_should_use_pascal_iq4_mmvq(const ggml_tensor * dst, int cc) {
    const ggml_tensor * weights = dst->src[0];
    const ggml_tensor * activations = dst->src[1];
    const int64_t tokens = dst->ne[2];

    if (cc != GGML_CUDA_CC_DP4A || weights->ne[2] != 128 || dst->ne[1] != 8 ||
            activations->type != GGML_TYPE_F32 || (tokens != 6 && tokens != 7)) {
        return false;
    }

    // The measured SM 6.1 cases are the two expert shards. Keep other layouts
    // on the existing MMQ dispatch while retaining the same host API.
    const bool gate_up = weights->type == GGML_TYPE_IQ4_XS && weights->ne[0] == 2304 &&
            (weights->ne[1] == 1024 || weights->ne[1] == 1280);
    if (!gate_up || ggml_get_src_scale(dst, 0) || ggml_get_src_scale(dst, 1)) {
        return false;
    }

    static const bool enabled = [] {
        const char * env = std::getenv("GGML_CUDA_PASCAL_IQ4_MOE_MMVQ");
        return !env || env[0] != '0' || env[1] != '\0';
    }();
    return enabled;
}

bool ggml_cuda_should_use_mmvq(enum ggml_type type, int cc, int64_t ne11) {
    if (!ggml_is_quantized(type)) {
        return false;
    }
    // local patch 0063: measured on sm_61 (P5000, 2026-11-14); see apply0063.py
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= 610 && cc < GGML_CUDA_CC_VOLTA) {
        switch (type) {
            case GGML_TYPE_Q4_1:
            case GGML_TYPE_Q2_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    // k-quants cost more to decode and mvq redoes that per column, so MMQ wins sooner.
    // Only list quant-types MMQ supports, others would fall back to cuBLAS.
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_ADA_LOVELACE) {
        switch (type) { // tuned on RTX 4090
            case GGML_TYPE_Q2_K:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_BLACKWELL) {
        switch (type) { // tuned on RTX 5090
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
                return ne11 <= 5;
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            case GGML_TYPE_Q6_K:
                return ne11 <= 7;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_GB10) {
        switch (type) { // tuned on DGX Spark GB10
            case GGML_TYPE_Q2_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_ORIN) {
        switch (type) { // tuned for Jetson Orin
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
                return ne11 <= 1;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_VOLTA) {
        switch (type) {
            case GGML_TYPE_Q2_K:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
                return ne11 <= 6;
            case GGML_TYPE_Q4_K:
                return ne11 <= 5;
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            case GGML_TYPE_Q6_K:
                return ne11 <= 7;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_RDNA3_5(cc)) {
        switch (type) { // tuned on Radeon 8060S (gfx1151)
            case GGML_TYPE_Q8_0:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_CDNA(cc)) {
        if (GGML_CUDA_CC_IS_CDNA1(cc)) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                    return ne11 <= 7;
                case GGML_TYPE_Q5_1:
                    return ne11 <= 7;
                case GGML_TYPE_Q8_0:
                    return ne11 <= 6;
                case GGML_TYPE_Q2_K:
                    return ne11 <= 4;
                case GGML_TYPE_Q3_K:
                    return ne11 <= 3;
                case GGML_TYPE_Q4_K:
                    return ne11 <= 2;
                case GGML_TYPE_Q5_K:
                    return ne11 <= 3;
                case GGML_TYPE_Q6_K:
                    return ne11 <= 4;
                case GGML_TYPE_IQ1_S:
                    return ne11 <= 5;
                case GGML_TYPE_IQ2_XXS:
                case GGML_TYPE_IQ3_S:
                case GGML_TYPE_IQ4_XS:
                    return ne11 <= 6;
                default:
                    return ne11 <= MMVQ_MAX_BATCH_SIZE;
            }
        }
        switch (type) { // tuned for CDNA2
            case GGML_TYPE_Q2_K:
                return ne11 <= 5;
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
                return ne11 <= 3;
            case GGML_TYPE_Q6_K:
                return ne11 <= 5;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    // VEGA20 devices are the only devices with dense MMQ -> ggml_cuda_should_use_mmq()
    if (cc == GGML_CUDA_CC_VEGA20) {
        switch (type) { // tuned on MI50 (gfx906)
            case GGML_TYPE_Q4_K:
                return ne11 <= 7;
            case GGML_TYPE_NVFP4:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    return ne11 <= MMVQ_MAX_BATCH_SIZE;
}

// Device constexpr: returns the max batch size for the current arch+type at compile time.
template <ggml_type type>
static constexpr __device__ int get_mmvq_mmid_max_batch_for_device() {
#if defined(RDNA4)
    return get_mmvq_mmid_max_batch_rdna4(type);
#elif defined(RDNA3) || defined(RDNA4_M)
    return get_mmvq_mmid_max_batch_rdna3(type);
#elif defined(RDNA2) || defined(RDNA1)
    return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
#elif defined(CDNA)
    return get_mmvq_mmid_max_batch_cdna(type);
#elif defined(GCN)
    return get_mmvq_mmid_max_batch_gcn(type);
#elif !defined(GGML_USE_MUSA) && (__CUDA_ARCH__ == GGML_CUDA_CC_PASCAL || __CUDA_ARCH__ == GGML_CUDA_CC_VOLTA || __CUDA_ARCH__ >= GGML_CUDA_CC_ADA_LOVELACE)
    return MMVQ_MAX_BATCH_SIZE;
#elif !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_TURING
    return get_mmvq_mmid_max_batch_turing_plus(type);
#else
    return get_mmvq_mmid_max_batch_pascal_older(type);
#endif
}

// local patch 0072: small-matrix MMVQ launch shape (IQ4_XS, 4..8 tokens); knobs are compile-time macros
#ifndef LP72_NW
#define LP72_NW 1
#endif
#ifndef LP72_RPB
#define LP72_RPB 2
#endif
#ifndef LP72_MMAX
#define LP72_MMAX 512
#endif
#ifndef LP72_KMAX
#define LP72_KMAX 512
#endif
static constexpr __host__ __device__ bool lp72_has(ggml_type type) {
    return type == GGML_TYPE_IQ4_XS;
}
// local patch 0145: tiny-K tier for the listed types (one or two warp passes of K blocks per row), see apply0145.py
// per-type shapes from the 11-30 mvbench3 sweep (p0145/lp145sweep.sh, P5000): IQ4_NL 2 warps x 4 rows (Inkling MoE down
// 42.9 -> 38.0 us, bit-identical), IQ4_XS 1 x 4 up to 3 passes (Qwen3.6 MoE down 51.2 -> 25.2 us bit-identical, Inkling
// attn_gate 14.1 -> 12.1, gate_up 60.6 -> 57.2), Q8_0 1 x 4 (Qwen3.6 shexp down 9.4 -> 8.2, bit-identical).
// A sweep variant header (mmvq-lp145.h) defining LP145_NW / LP145_RPB / LP145_MAXPASS overrides every type uniformly.
#if __has_include("mmvq-lp145.h")
#include "mmvq-lp145.h"
#endif
static constexpr __host__ __device__ bool lp145_tiny(ggml_type type) {
    return type == GGML_TYPE_IQ4_NL || type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_Q8_0;
}
static constexpr __host__ __device__ int lp145_nw(ggml_type type) {
#ifdef LP145_NW
    return (void) type, LP145_NW;
#else
    return type == GGML_TYPE_IQ4_NL ? 2 : 1;
#endif
}
static constexpr __host__ __device__ int lp145_rpb(ggml_type type) {
#ifdef LP145_RPB
    return (void) type, LP145_RPB;
#else
    return (void) type, 4;
#endif
}
static constexpr __host__ __device__ int lp145_maxpass(ggml_type type) {
#ifdef LP145_MAXPASS
    return (void) type, LP145_MAXPASS;
#else
    return type == GGML_TYPE_IQ4_XS ? 1 : 2; // 0145b: 1 pass for IQ4_XS (Qwen3.6 fused gate+up K=2048 regressed at 3)
#endif
}
static bool lp145_on() {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_LP145"); return !e || atoi(e) != 0; }();
    return on;
}
static constexpr __host__ __device__ int calc_nwarps(ggml_type type, int ncols_dst, mmvq_parameter_table_id table_id, bool small_k = false, bool halve_iters = false) {
    if (table_id == MMVQ_PARAMETERS_GENERIC) {
        if (ncols_dst == 1 && small_k && halve_iters && lp145_tiny(type)) {
            return lp145_nw(type); // local patch 0145
        }
#ifdef MMVQ_Q40_TUNE
        if (type == GGML_TYPE_Q4_0 && ncols_dst >= 1 && ncols_dst <= 4) {
            if (ncols_dst == 1 && small_k) {
                return halve_iters ? MMVQ_Q40_TINY_NW : MMVQ_Q40_SK_NW;
            }
            return ncols_dst == 1 ? MMVQ_Q40_NW1 : MMVQ_Q40_NW24;
        }
#endif
        if (small_k && ncols_dst >= 4 && lp72_has(type)) {
            return LP72_NW; // local patch 0072
        }
        if (!small_k && ncols_dst >= 4 && type == GGML_TYPE_IQ4_XS) {
            return LP83_NW; // local patch 0083
        }
#ifdef MMVQ_AUTOTUNE
        if (const int w = mmvq_at_nw(type, ncols_dst, small_k, halve_iters); w > 0) {
            return w;
        }
#endif
#ifdef MMVQ_PASCAL_TUNE
        if (type == GGML_TYPE_Q8_0 && !small_k && ncols_dst >= 1 && ncols_dst <= 4) {
            return ncols_dst == 1 ? MMVQ_PT_NW1 : MMVQ_PT_NW24;
        }
#endif
        switch (ncols_dst) {
            case 1:
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    } else if (table_id == MMVQ_PARAMETERS_GCN) {
        switch (ncols_dst) {
            case 1:
                return 2;
            case 2:
            case 3:
                return type == GGML_TYPE_Q3_K ? 1 : 2;
            case 4:
                return type == GGML_TYPE_Q6_K? 1 : 2;
            case 5:
            case 6:
            case 7:
            case 8:
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_RDNA4) {
        // nwarps=8 benefits types with simple vec_dot on RDNA4 (ncols_dst=1).
        // Types with complex vec_dot (Q3_K, IQ2_*, IQ3_*) regress due to register
        // pressure and lookup table contention at higher thread counts.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                case GGML_TYPE_IQ4_XS:
                    return 8;
                default:
                    return 1;
            }
        }
        return 1;
    }
    if (table_id == MMVQ_PARAMETERS_RDNA3_0) {
        // RDNA3 (W7900): stricter whitelist than RDNA4.
        // Q2_K / Q5_K / IQ4_XS regress in full quant sweeps.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                    return 8;
                case GGML_TYPE_Q6_K:
                    return 2;
                case GGML_TYPE_IQ4_NL:
                    return 8;
                default:
                    return 1;
            }
        }
        return 1;
    }
    if (table_id == MMVQ_PARAMETERS_RDNA1) {
        switch (ncols_dst) {
            case 1:
                return 1;
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_TURING) {
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q3_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                    return 2;
                default:
                    return 4;
            }
        }
        switch (ncols_dst) {
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_GB10) {
        const int generic = calc_nwarps(type, ncols_dst, MMVQ_PARAMETERS_GENERIC);
        // Only worth the wider block when it actually retires the K loop in half the trips (Observation)
        if (ncols_dst == 1 && !small_k && halve_iters) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                    return 2 * generic;
                default:
                    break;
            }
        }
        return generic;
    }
    if (table_id == MMVQ_PARAMETERS_ORIN) {
        return calc_nwarps(type, ncols_dst, MMVQ_PARAMETERS_GENERIC);
    }
    return 1;
}

// Low bit types load few weight bytes per thread, a second row per block shares the q8_1 loads and adds memory parallelism.
static constexpr __host__ __device__ bool mmvq_two_rows_ncols1(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
            return true;
        default:
            return false;
    }
}

static constexpr __host__ __device__ int calc_rows_per_block(ggml_type type, int ncols_dst, int table_id, bool small_k = false, int nwarps = 1, bool halve_iters = false) {
    if (table_id == MMVQ_PARAMETERS_GENERIC && ncols_dst == 1 && small_k && halve_iters && lp145_tiny(type)) {
        return lp145_rpb(type); // local patch 0145
    }
#ifdef MMVQ_Q40_TUNE
    if (table_id == MMVQ_PARAMETERS_GENERIC && type == GGML_TYPE_Q4_0 && ncols_dst >= 1 && ncols_dst <= 4) {
        if (ncols_dst == 1 && small_k) {
            return nwarps == MMVQ_Q40_TINY_NW ? MMVQ_Q40_TINY_RPB : MMVQ_Q40_SK_RPB;
        }
        return ncols_dst == 1 ? MMVQ_Q40_RPB1 : MMVQ_Q40_RPB24;
    }
#endif
    if (table_id == MMVQ_PARAMETERS_GENERIC && small_k && ncols_dst >= 4 && lp72_has(type)) {
        return LP72_RPB; // local patch 0072
    }
    if (table_id == MMVQ_PARAMETERS_GENERIC && !small_k && ncols_dst >= 4 && type == GGML_TYPE_IQ4_XS) {
        return LP83_RPB; // local patch 0083
    }
#ifdef MMVQ_AUTOTUNE
    if (table_id == MMVQ_PARAMETERS_GENERIC) {
        if (const int r = mmvq_at_rpb(type, ncols_dst, small_k, nwarps); r > 0) {
            return r;
        }
    }
#endif
#ifdef MMVQ_PASCAL_TUNE
    if (table_id == MMVQ_PARAMETERS_GENERIC && type == GGML_TYPE_Q8_0 && !small_k && ncols_dst >= 1 && ncols_dst <= 4) {
        return ncols_dst == 1 ? MMVQ_PT_RPB1 : MMVQ_PT_RPB24;
    }
#endif
    if (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_GCN || table_id == MMVQ_PARAMETERS_TURING || table_id == MMVQ_PARAMETERS_GB10 || table_id == MMVQ_PARAMETERS_RDNA1) {
        switch (ncols_dst) {
            case 1:
                if (small_k) {
                    return nwarps;
                }
                if (table_id == MMVQ_PARAMETERS_GB10) {
                    return type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ3_S ? 2 : 1;
                }
                return (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_RDNA1) && mmvq_two_rows_ncols1(type) ? 2 : 1;
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_ORIN) {
        switch (ncols_dst) {
            case 1:
                if (small_k) {
                    return nwarps;
                }
                // One row per warp (more rows per block, more loads in flight) for these types, measured on Jetson Orin Nano.
                // Other types are faster in isolated mat-vec too, but gained at most 2 % end to end.
                switch (type) {
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_IQ4_NL:
                        return nwarps;
                    default:
                        break;
                }
                return mmvq_two_rows_ncols1(type) ? 2 : 1;
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    return 1;
}

// local patch 0084: IQ4_XS weight block decoded once, reused for every token column (bit-exact with 0037's dot).
#ifndef LP84
#define LP84 1
#endif
#ifndef LP84_MAXN
#define LP84_MAXN 6   // 8 tokens regressed in the microbench (225 -> 312 us, register pressure)
#endif
struct lp84_w { int v[8]; int ls; float dx; };
static __device__ __forceinline__ void lp84_load(const void * __restrict__ vbq, const int kbx, const int iqs, lp84_w & w) {
    const block_iq4_xs * bq4 = (const block_iq4_xs *) vbq + kbx;
    const int2 qa = *((const int2 *) (bq4->qs + 4*iqs) + 0);
    const int2 qb = *((const int2 *) (bq4->qs + 4*iqs) + 1);
    const int aux[4] = {qa.x, qa.y, qb.x, qb.y};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int2 v = get_int_from_table_16(aux[j], kvalues_iq4nl);
        w.v[2*j + 0] = v.x;
        w.v[2*j + 1] = v.y;
    }
    w.ls = (((bq4->scales_l[iqs/8] >> (iqs & 0x04)) & 0x0F) | (((bq4->scales_h >> (iqs/2)) & 0x03) << 4)) - 32;
    w.dx = __half2float(bq4->d);
}
static __device__ __forceinline__ float lp84_dot(const lp84_w & w, const block_q8_1 * __restrict__ bq8_1, const int iqs) {
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int u0 = get_int_b4(bq8_1[iqs/4].qs, j + 0);
        const int u1 = get_int_b4(bq8_1[iqs/4].qs, j + 4);
        sumi = ggml_cuda_dp4a(w.v[2*j + 0], u0, sumi);
        sumi = ggml_cuda_dp4a(w.v[2*j + 1], u1, sumi);
    }
    sumi *= w.ls;
    const float d = w.dx * __low2float(bq8_1[iqs/4].ds);
    return d * sumi;
}

template <ggml_type type, int ncols_dst, bool has_fusion, bool small_k = false, bool halve_iters = false, int kt_nw = 0, int kt_rpb = 0, int kt_g = 1, int lp_multi = 0>
__launch_bounds__((kt_nw > 0 ? kt_nw : calc_nwarps(type, ncols_dst, get_device_table_id(), small_k, halve_iters))*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion, float * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const uint32_t ids_stride) {
    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    float         * GGML_CUDA_RESTRICT dst = dst_ptr;

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq_dense(type); // 0036
    constexpr mmvq_parameter_table_id table_id = get_device_table_id();
    constexpr int nwarps = kt_nw > 0 ? kt_nw : calc_nwarps(type, ncols_dst, table_id, small_k, halve_iters); // local patch kt
    constexpr int rows_per_cuda_block = kt_rpb > 0 ? kt_rpb : calc_rows_per_block(type, ncols_dst, table_id, small_k, nwarps, halve_iters);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda_dense(type); // 0036

    // local patch kt: kt_g > 1 splits the (single) warp into kt_g lane groups of kt_w lanes, each on its own rows_per_cuda_block rows
    constexpr int kt_w = warp_size / kt_g;
    static_assert(kt_g == 1 || (nwarps == 1 && !has_fusion), "kt lane groups: one warp, no fusion");
    const     int tid = kt_g == 1 ? warp_size*threadIdx.y + threadIdx.x : threadIdx.x % kt_w;
    const     int row0 = kt_g == 1 ? rows_per_cuda_block*blockIdx.x : rows_per_cuda_block*(kt_g*blockIdx.x + threadIdx.x / kt_w);
    const     int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * nwarps*kt_w / qi;

    const bool shared_expert = has_fusion && fusion.shared_up && blockIdx.y == gridDim.y - 1;
    const uint32_t channel_dst = (lp_multi != 0 || shared_expert) ? 0 : blockIdx.y;
    if (shared_expert) {
        vx = fusion.shared_up;
        dst = fusion.shared_dst;
        stride_col_dst = fusion.shared_stride_col_dst;
    }
    if constexpr (lp_multi != 0) {
        // local patch 0192: two dense matmuls of the same instantiation and input in one launch. blockIdx.y selects the
        // matrix (1 = the second one, passed in the otherwise unused fusion fields); a block past that matrix's rows
        // (stride_col_dst == rows, checked on the host) leaves, every other block runs exactly as in its own launch.
        static_assert(!has_fusion, "0192: plain launches only");
        if (blockIdx.y == 1) {
            vx = fusion.shared_up;
            dst = fusion.shared_dst;
            stride_col_dst = fusion.shared_stride_col_dst;
        }
        if ((uint32_t) blockIdx.x*(uint32_t) (rows_per_cuda_block*kt_g) >= stride_col_dst) {
            return;
        }
    }

    uint32_t channel_x;
    uint32_t channel_y;
    uint32_t sample_dst;

    ggml_cuda_pdl_sync();
    channel_x  = shared_expert ? 0 : ncols_dst == 1 && ids ? ids[channel_dst] : fastdiv(channel_dst, channel_ratio);
    channel_y  = ncols_dst == 1 && ids ? fastmodulo(channel_dst, nchannels_y) : channel_dst;
    sample_dst = blockIdx.z;

    const uint32_t sample_x    = fastdiv(sample_dst, sample_ratio);
    const uint32_t sample_y    = sample_dst;

    // local patch up32159 (hand port of upstream PR #32159): with ids at one column the columns of dst are the expert
    // slots, stride_col_dst is the token stride and stride_channel_dst (= dst->nb[1]) the real row count. Bounding the
    // store by stride_col_dst let the last partial row block of a slot write into the next slot. No effect when the row
    // count is a multiple of the rows per block, which holds for the Qwen shapes.
    const uint32_t nrows_dst = (ncols_dst == 1 && ids && !shared_expert) ? stride_channel_dst : stride_col_dst;

    bool use_gate = false;
    bool use_bias = false;
    bool use_gate_bias = false;
    bool use_scale = false;
    bool use_gate_scale = false;
    [[maybe_unused]] const void * vgate = nullptr;
    const float * x_bias = nullptr;
    const float * gate_bias = nullptr;
    const float * x_scale = nullptr;
    const float * gate_scale = nullptr;
    ggml_glu_op active_glu;
    float glu_limit = 0.0f;

    if constexpr (has_fusion) {
        use_gate      = fusion.gate      != nullptr;
        use_bias      = fusion.x_bias    != nullptr;
        use_gate_bias = fusion.gate_bias != nullptr && use_gate;
        vgate         = shared_expert ? fusion.shared_gate : fusion.gate;
        x_bias        = (const float *) fusion.x_bias;
        gate_bias     = (const float *) fusion.gate_bias;
        active_glu    = fusion.glu_op;
        glu_limit     = fusion.glu_limit;
        if constexpr (type == GGML_TYPE_NVFP4) {
            use_scale      = fusion.x_scale    != nullptr;
            use_gate_scale = fusion.gate_scale != nullptr && use_gate;
            x_scale        = (const float *) fusion.x_scale;
            gate_scale     = (const float *) fusion.gate_scale;
        }
    }


    [[maybe_unused]] float x_biases[ncols_dst]    = { 0.0f };
    [[maybe_unused]] float gate_biases[ncols_dst] = { 0.0f };
    [[maybe_unused]] float x_scales = 1.0f;
    [[maybe_unused]] float gate_scales = 1.0f;
    if constexpr (has_fusion) {
        // 1. Hide latency by prefetching bias, gates and scales here
        // 2. load only on threads that won't die after partial sum calculation
        const uint32_t channel_bias = ids ? channel_x : channel_dst;
        if (threadIdx.x < rows_per_cuda_block && threadIdx.y == 0 &&
            (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_dst)) {
            if (use_bias) {
                x_bias = x_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    x_biases[j] = x_bias[j * stride_col_dst + threadIdx.x];
                }
            }
            if (use_gate_bias) {
                gate_bias = gate_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    gate_biases[j] = gate_bias[j * stride_col_dst + threadIdx.x];
                }
            }
            if constexpr (type == GGML_TYPE_NVFP4) {
                if (use_scale) {
                    x_scales = x_scale[ids ? channel_x : 0];
                }
                if (use_gate_scale) {
                    gate_scales = gate_scale[ids ? channel_x : 0];
                }
            }
        }
    }

    // partial sum for each thread
    float tmp[ncols_dst][rows_per_cuda_block] = {{0.0f}};
    float tmp_gate[ncols_dst][rows_per_cuda_block] = {{0.0f}};

    const block_q8_1 * y = ((const block_q8_1 *) vy) + sample_y*stride_sample_y + channel_y*stride_channel_y;
    const int kbx_offset = sample_x*stride_sample_x + channel_x*stride_channel_x + row0*stride_row_x;

    for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1); // y block index that aligns with kbx

        // x block quant index when casting the quants to int
        const int kqs = vdr * (tid % (qi/vdr));

#if __CUDA_ARCH__ == GGML_CUDA_CC_GB10
        // start the next iterations' weight loads early
        if constexpr (mmvq_should_prefetch(type)) {
            // loop iterations, not blocks; q3_K and q6_K keep the distance in blocks they had with vdr 1
            constexpr int pf_dist = type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q6_K ? 1 : 2;
            const int kbx_pf = kbx + pf_dist*blocks_per_iter;
            if (kbx_pf < blocks_per_row_x) {
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    const size_t off = (size_t)(kbx_offset + i*stride_row_x + kbx_pf) * ggml_cuda_type_traits<type>::bs;
                    ggml_cuda_prefetch_l2((const char *) vx + off);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            ggml_cuda_prefetch_l2((const char *) vgate + off);
                        }
                    }
                }
            }
        }
#endif

        if constexpr (LP84 && type == GGML_TYPE_IQ4_XS && ncols_dst >= 2 && ncols_dst <= LP84_MAXN) {   // local patch 0084
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                lp84_w w;
                lp84_load(vx, kbx_offset + i*stride_row_x + kbx, kqs, w);
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    tmp[j][i] += lp84_dot(w, &y[j*stride_col_y + kby], kqs);
                }
                if constexpr (has_fusion) {
                    if (use_gate) {
                        lp84_w wg;
                        lp84_load(vgate, kbx_offset + i*stride_row_x + kbx, kqs, wg);
#pragma unroll
                        for (int j = 0; j < ncols_dst; ++j) {
                            tmp_gate[j][i] += lp84_dot(wg, &y[j*stride_col_y + kby], kqs);
                        }
                    }
                }
            }
        } else {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                tmp[j][i] += vec_dot_q_cuda(
                    vx, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[j][i] += vec_dot_q_cuda(
                            vgate, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                    }
                }
            }
        }
        }
    }

    __shared__ float tmp_shared[nwarps-1 > 0 ? nwarps-1 : 1][ncols_dst][rows_per_cuda_block][warp_size];
    [[maybe_unused]] __shared__ float tmp_shared_gate[(has_fusion && (nwarps-1 > 0)) ? nwarps-1 : 1][ncols_dst][rows_per_cuda_block][warp_size];

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_DP4A
    constexpr bool reduce_four_rows = ncols_dst == 3 && rows_per_cuda_block == 4 && nwarps > 1 && !has_fusion &&
        type == GGML_TYPE_IQ4_XS;
#else
    constexpr bool reduce_four_rows = false;
#endif
    [[maybe_unused]] __shared__ float4 partials[reduce_four_rows ? nwarps - 1 : 1]
                                              [reduce_four_rows ? ncols_dst : 1]
                                              [reduce_four_rows ? warp_size : 1];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            if constexpr (reduce_four_rows) {
                partials[threadIdx.y - 1][j][threadIdx.x] = make_float4(
                    tmp[j][0], tmp[j][1], tmp[j][2], tmp[j][3]);
            } else {
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    tmp_shared[threadIdx.y-1][j][i][threadIdx.x] = tmp[j][i];
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmp_shared_gate[threadIdx.y-1][j][i][threadIdx.x] = tmp_gate[j][i];
                        }
                    }
                }
            }
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }

    dst += sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0;

    // Sum each output row in the original warp order.
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        if constexpr (reduce_four_rows) {
#pragma unroll
            for (int l = 0; l < nwarps - 1; ++l) {
                const float4 partial = partials[l][j][threadIdx.x];
                tmp[j][0] += partial.x;
                tmp[j][1] += partial.y;
                tmp[j][2] += partial.z;
                tmp[j][3] += partial.w;
            }
        }
#pragma unroll
        for (int i = 0; i < rows_per_cuda_block; ++i) {
#pragma unroll
            for (int l = 0; l < (reduce_four_rows ? 0 : nwarps - 1); ++l) {
                tmp[j][i] += tmp_shared[l][j][i][threadIdx.x];
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[j][i] += tmp_shared_gate[l][j][i][threadIdx.x];
                    }
                }
            }

            if constexpr (kt_g > 1) {
                // the full-warp butterfly's first step(s) only add the zeros of the idle lanes; + 0.0f reproduces them bit for bit
                tmp[j][i] = warp_reduce_sum<kt_w>(tmp[j][i] + 0.0f);
            } else {
            tmp[j][i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp[j][i]) : warp_reduce_sum<warp_size>(tmp[j][i]);
            }
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmp_gate[j][i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp_gate[j][i]) : warp_reduce_sum<warp_size>(tmp_gate[j][i]);
                }
            }

            if ((kt_g == 1 ? threadIdx.x == i : threadIdx.x % kt_w == i) &&
                    ((rows_per_cuda_block == 1 && kt_g == 1) || uint32_t(row0 + i) < nrows_dst)) {
                float result = tmp[j][i];
                if constexpr (has_fusion) {
                    if constexpr (type == GGML_TYPE_NVFP4) {
                        result *= x_scales;
                    }
                    result += x_biases[j];
                    if (use_gate) {
                        float gate_value = tmp_gate[j][i];
                        if constexpr (type == GGML_TYPE_NVFP4) {
                            gate_value *= gate_scales;
                        }
                        gate_value += gate_biases[j];
                        switch (active_glu) {
                            case GGML_GLU_OP_SWIGLU:
                                result *= ggml_cuda_op_silu_single(gate_value);
                                break;
                            case GGML_GLU_OP_GEGLU:
                                result *= ggml_cuda_op_gelu_single(gate_value);
                                break;
                            case GGML_GLU_OP_SWIGLU_OAI:
                                result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                                break;
                            case GGML_GLU_OP_SWIGLU_CLAMP:
                                result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                                break;
                            default:
                                result = result * gate_value;
                                break;
                        }
                    }
                }
                dst[j*stride_col_dst + i] = result;
            }
        }
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, use_scale, use_gate_scale, active_glu, glu_limit, gate_bias, x_bias, x_scale, gate_scale, tmp_gate);
    }
    if constexpr (type != GGML_TYPE_NVFP4) {
        GGML_UNUSED_VARS(use_scale, use_gate_scale, x_scale, gate_scale, x_scales, gate_scales);
    }
}

// Dedicated MoE multi-token kernel.
// Grid: (ceil(nrows_x / c_rows_per_block), nchannels_dst)
// Block: (warp_size, ncols_dst) - each warp handles one token independently.
// No shared memory reduction needed since each warp works alone.
// local patch kd-moe: c_kd bit 0 = grid (expert slot, row block) instead of (row block, expert slot) so the row blocks of all
// expert slots run together (tokens that share an expert read its rows while they are still in L2), bit 1 = IQ4_XS with the
// 64-bit qs loads of local patch 0037 (same integer arithmetic). c_minb > 1: __launch_bounds__(128, c_minb).
template <ggml_type type, int c_rows_per_block, bool has_fusion = false, int c_g = 1,
          int c_batch_limit = get_mmvq_mmid_max_batch_for_device<type>(), int c_kd = 0, int c_minb = 1>   // 0011 lane groups + PR #40 batch limit
__launch_bounds__(c_minb > 1 ? 128 : c_batch_limit*ggml_cuda_get_physical_warp_size(), c_minb)
static __global__ void mul_mat_vec_q_moe(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion,
        float * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride) {
    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    float         * GGML_CUDA_RESTRICT dst = dst_ptr;

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq_moe(type); // 0038
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    // local patch 0011: c_g lane groups per warp, each on its own rows (c_g == 1: lane == threadIdx.x, upstream)
    const int lane   = threadIdx.x % (warp_size/c_g);
    const int lane_g = threadIdx.x / (warp_size/c_g);

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = ((c_kd & 2) && type == GGML_TYPE_IQ4_XS) ? vec_dot_iq4_xs_q8_1_w8 : get_vec_dot_q_cuda_moe(type); // 0038, kd-moe

    const uint32_t blk_row = (c_kd & 1) ? blockIdx.y : blockIdx.x; // kd-moe
    const uint32_t blk_ch  = (c_kd & 1) ? blockIdx.x : blockIdx.y;
    const uint32_t grid_ch = (c_kd & 1) ? gridDim.x  : gridDim.y;

    const bool shared_expert = has_fusion && fusion.shared_up && blk_ch == grid_ch - 1;
    if (shared_expert) {
        vx = fusion.shared_up;
        dst = fusion.shared_dst;
        stride_col_dst = fusion.shared_stride_col_dst;
    }

    // fuse gate, bias, scales, and glu_op into the up projection
    bool use_gate = false;
    const void  * vgate      = nullptr;
    const float * x_bias     = nullptr;
    const float * gate_bias  = nullptr;
    const float * x_scale    = nullptr;
    const float * gate_scale = nullptr;
    ggml_glu_op   active_glu = GGML_GLU_OP_SWIGLU;
    float         glu_limit  = 0.0f;

    if constexpr (has_fusion) {
        use_gate   = fusion.gate != nullptr;
        vgate      = shared_expert ? fusion.shared_gate : fusion.gate;
        x_bias     = (const float *) fusion.x_bias;
        gate_bias  = (const float *) fusion.gate_bias;
        active_glu = fusion.glu_op;
        glu_limit  = fusion.glu_limit;
        if constexpr (type == GGML_TYPE_NVFP4) {
            x_scale    = (const float *) fusion.x_scale;
            gate_scale = (const float *) fusion.gate_scale;
        }
    }

    const uint32_t token_idx   = threadIdx.y;
    const int      row0        = c_rows_per_block*(c_g*blk_row + lane_g);
    const int      blocks_per_row_x = ncols_x / qk;
    constexpr int  blocks_per_iter  = vdr * warp_size / qi;

    const uint32_t channel_dst = shared_expert ? 0 : blk_ch;

    if (token_idx >= ncols_dst) {
        return;
    }

    ggml_cuda_pdl_sync();
    const uint32_t channel_x = shared_expert ? 0 : ids[channel_dst + token_idx * ids_stride];
    const uint32_t channel_y = fastmodulo(channel_dst, nchannels_y);

    const block_q8_1 * y = ((const block_q8_1 *) vy) + channel_y*stride_channel_y + token_idx*stride_col_y;
    const int kbx_offset  = channel_x*stride_channel_x + row0*stride_row_x;

    // partial sum for each thread
    float tmp[c_rows_per_block] = {0.0f};
    float tmp_gate[c_rows_per_block] = {0.0f};

    for (int kbx = lane / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter/c_g) {
        const int kby = kbx * (qk/QK8_1);
        const int kqs = vdr * (lane % (qi/vdr));

#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            tmp[i] += vec_dot_q_cuda(vx, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmp_gate[i] += vec_dot_q_cuda(vgate, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
                }
            }
        }
    }

    ggml_cuda_pdl_lc();

    // Warp-level reduction only - no shared memory needed
#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        tmp[i] = warp_reduce_sum<warp_size/c_g>(tmp[i]);
        if constexpr (has_fusion) {
            if (use_gate) {
                tmp_gate[i] = warp_reduce_sum<warp_size/c_g>(tmp_gate[i]);
            }
        }
    }

    // Write results
    if (lane < c_rows_per_block && (c_rows_per_block*c_g == 1 || uint32_t(row0 + lane) < nrows_x)) {
        float result = tmp[lane];
        if constexpr (has_fusion) {
            const uint32_t bias_idx = channel_x*stride_channel_dst + row0 + lane;

            if constexpr (type == GGML_TYPE_NVFP4) {
                if (x_scale) {
                    result *= x_scale[channel_x];
                }
            }
            if (x_bias) {
                result += x_bias[bias_idx];
            }
            if (use_gate) {
                float gate_value = tmp_gate[lane];
                if constexpr (type == GGML_TYPE_NVFP4) {
                    if (gate_scale) {
                        gate_value *= gate_scale[channel_x];
                    }
                }
                if (gate_bias) {
                    gate_value += gate_bias[bias_idx];
                }
                switch (active_glu) {
                    case GGML_GLU_OP_SWIGLU:
                        result *= ggml_cuda_op_silu_single(gate_value);
                        break;
                    case GGML_GLU_OP_GEGLU:
                        result *= ggml_cuda_op_gelu_single(gate_value);
                        break;
                    case GGML_GLU_OP_SWIGLU_OAI:
                        result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                        break;
                    case GGML_GLU_OP_SWIGLU_CLAMP:
                        result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                        break;
                    default:
                        result = result * gate_value;
                        break;
                }
            }
        }
        dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + lane] = result;
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, tmp_gate, vgate, x_bias, gate_bias, active_glu, glu_limit, x_scale, gate_scale);
    } else if constexpr (type != GGML_TYPE_NVFP4) {
        GGML_UNUSED_VARS(x_scale, gate_scale);
    }
}

template<ggml_type type>
static std::pair<dim3, dim3> calc_launch_params(
        const int ncols_dst, const int nrows_x, const int nchannels_dst, const int nsamples_or_ntokens,
        const int warp_size, const mmvq_parameter_table_id table_id, const bool small_k = false, const bool halve_iters = false) {
    const int nwarps = calc_nwarps(type, ncols_dst, table_id, small_k, halve_iters);
    const int rpb = calc_rows_per_block(type, ncols_dst, table_id, small_k, nwarps, halve_iters);
    const int64_t nblocks = (nrows_x + rpb - 1) / rpb;
    const dim3 block_nums(nblocks, nchannels_dst, nsamples_or_ntokens);
    const dim3 block_dims(warp_size, nwarps, 1);
    return {block_nums, block_dims};
}

// local patch 0192 (GGML_CUDA_LP0192=1): record-then-merge for the members of an lp0018 group (dense MUL_MATs on one
// Q8_1 activation). While lp0192_rec is set, the plain (no fusion, no ids) launch below is recorded instead of issued,
// with two launchers of exactly that kernel instantiation: `single` issues the recorded launch unchanged, `pair` issues
// it together with a second recorded launch of the same instantiation in one grid (mul_mat_vec_q<..., lp_multi = 1>).
struct lp0192_launch {
    void (*single)(const lp0192_launch &) = nullptr;
    void (*pair)(const lp0192_launch &, const lp0192_launch &) = nullptr;
    const void * vx = nullptr; const void * vy = nullptr; float * dst = nullptr;
    uint32_t ncols_x = 0; uint3 nchannels_y = {}; uint32_t stride_row_x = 0, stride_col_y = 0, stride_col_dst = 0;
    uint3 channel_ratio = {}; uint32_t stride_channel_x = 0, stride_channel_y = 0, stride_channel_dst = 0;
    uint3 sample_ratio = {}; uint32_t stride_sample_x = 0, stride_sample_y = 0, stride_sample_dst = 0;
    dim3 block_nums, block_dims; int nbytes_shared = 0; uint32_t ids_stride = 0; cudaStream_t stream = nullptr;
};
static thread_local std::vector<lp0192_launch> * lp0192_rec = nullptr;
static thread_local bool lp0192_rec_bypassed = false; // a launch while recording that could not be recorded (issued at once)

static constexpr bool lp0192_type_ok(ggml_type t) {
    return t == GGML_TYPE_IQ4_XS || t == GGML_TYPE_IQ4_NL || t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K ||
           t == GGML_TYPE_Q6_K || t == GGML_TYPE_Q8_0 || t == GGML_TYPE_Q4_0;
}

template<ggml_type type, int C, bool small_k, bool halve_iters, int kt_nw, int kt_rpb, int kt_g>
static void lp0192_single(const lp0192_launch & r) {
    const ggml_cuda_kernel_launch_params lp = ggml_cuda_kernel_launch_params(r.block_nums, r.block_dims, r.nbytes_shared, r.stream);
    ggml_cuda_kernel_launch(mul_mat_vec_q<type, C, false, small_k, halve_iters, kt_nw, kt_rpb, kt_g>, lp,
        r.vx, r.vy, (const int32_t *) nullptr, ggml_cuda_mm_fusion_args_device{}, r.dst, r.ncols_x, r.nchannels_y,
        r.stride_row_x, r.stride_col_y, r.stride_col_dst, r.channel_ratio, r.stride_channel_x, r.stride_channel_y,
        r.stride_channel_dst, r.sample_ratio, r.stride_sample_x, r.stride_sample_y, r.stride_sample_dst, r.ids_stride);
}

template<ggml_type type, int C, bool small_k, bool halve_iters, int kt_nw, int kt_rpb, int kt_g>
static void lp0192_pair(const lp0192_launch & a, const lp0192_launch & b) {
    ggml_cuda_mm_fusion_args_device f{};
    f.shared_up             = b.vx;
    f.shared_dst            = b.dst;
    f.shared_stride_col_dst = b.stride_col_dst;
    const dim3 bn(std::max(a.block_nums.x, b.block_nums.x), 2, 1);
    const ggml_cuda_kernel_launch_params lp = ggml_cuda_kernel_launch_params(bn, a.block_dims, a.nbytes_shared, a.stream);
    ggml_cuda_kernel_launch(mul_mat_vec_q<type, C, false, small_k, halve_iters, kt_nw, kt_rpb, kt_g, 1>, lp,
        a.vx, a.vy, (const int32_t *) nullptr, f, a.dst, a.ncols_x, a.nchannels_y,
        a.stride_row_x, a.stride_col_y, a.stride_col_dst, a.channel_ratio, a.stride_channel_x, a.stride_channel_y,
        a.stride_channel_dst, a.sample_ratio, a.stride_sample_x, a.stride_sample_y, a.stride_sample_dst, a.ids_stride);
}

template<ggml_type type, int c_ncols_dst, bool small_k = false, bool halve_iters = false, int kt_nw = 0, int kt_rpb = 0, int kt_g = 1>
static void mul_mat_vec_q_switch_fusion(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        const uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const dim3 & block_nums, const dim3 & block_dims, const int nbytes_shared,
        const uint32_t ids_stride, cudaStream_t stream) {

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                            fusion.x_scale != nullptr || fusion.gate_scale != nullptr;
    if constexpr (c_ncols_dst == 1 && kt_g == 1) { // local patch kt: lane-group launches never carry fusion
        if (has_fusion) {
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, nbytes_shared, stream);
            ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, true, small_k, halve_iters, kt_nw, kt_rpb, kt_g>, launch_params,
                 vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
            return;
        }
    }

    GGML_ASSERT(!has_fusion && "fusion only supported for ncols_dst=1");

    if (lp0192_rec != nullptr) { // local patch 0192: record instead of launching
        if (ids != nullptr || block_nums.y != 1 || block_nums.z != 1) {
            lp0192_rec_bypassed = true;
        } else {
            lp0192_launch r;
            r.single = lp0192_single<type, c_ncols_dst, small_k, halve_iters, kt_nw, kt_rpb, kt_g>;
            if constexpr (lp0192_type_ok(type) && c_ncols_dst <= 4) {
                r.pair = lp0192_pair<type, c_ncols_dst, small_k, halve_iters, kt_nw, kt_rpb, kt_g>;
            }
            r.vx = vx; r.vy = vy; r.dst = dst;
            r.ncols_x = ncols_x; r.nchannels_y = nchannels_y; r.stride_row_x = stride_row_x; r.stride_col_y = stride_col_y;
            r.stride_col_dst = stride_col_dst; r.channel_ratio = channel_ratio; r.stride_channel_x = stride_channel_x;
            r.stride_channel_y = stride_channel_y; r.stride_channel_dst = stride_channel_dst; r.sample_ratio = sample_ratio;
            r.stride_sample_x = stride_sample_x; r.stride_sample_y = stride_sample_y; r.stride_sample_dst = stride_sample_dst;
            r.block_nums = block_nums; r.block_dims = block_dims; r.nbytes_shared = nbytes_shared; r.ids_stride = ids_stride;
            r.stream = stream;
            lp0192_rec->push_back(r);
            return;
        }
    }

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, nbytes_shared, stream);
    ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, false, small_k, halve_iters, kt_nw, kt_rpb, kt_g>, launch_params,
        vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// local patch kd-moe (Pascal sm_61, P5000, Qwen4/Qwen3.6 decode experts): launch shape only -- rows per warp, grid order,
// IQ4_XS qs load width, register budget. Every row is still summed by the same lanes in the same order with the same
// warp butterfly, so results are bit-identical (kd-bench + cmp). Shapes: IQ4_XS K = 2048 (ffn_gate/up_exps), Q4_K K = 256
// (ffn_down_exps, 4 lane groups as before). GGML_CUDA_KD_MOE=0 disables; GGML_CUDA_KD_MOE_CFG=rpb,swap,w8,minb overrides.
// local patch pf-moe-rpb8 (PascalForge 02 MoE rpb 8): rpb 8 is compiled but never picked by KD_MOE_TABLE; try it with
// GGML_CUDA_KD_MOE_CFG=8,1,1,1 (IQ4_XS) or 8,1,0,1 (Q4_K). Same lanes, same order, same butterfly per row -> bit-identical.
struct kd_moe_cfg { int rpb; int swap; int w8; int minb; };
static kd_moe_cfg kd_moe_pick(ggml_type type, int ncols_dst) {
    static const int en = [] { const char * e = getenv("GGML_CUDA_KD_MOE"); return e ? atoi(e) : 1; }();
    static const kd_moe_cfg ovr = [] {
        kd_moe_cfg c = {0, 0, 0, 0};
        const char * e = getenv("GGML_CUDA_KD_MOE_CFG");
        if (e) { sscanf(e, "%d,%d,%d,%d", &c.rpb, &c.swap, &c.w8, &c.minb); }
        return c;
    }();
    if (en == 0) {
        return {0, 0, 0, 0};
    }
    if (ovr.rpb > 0) {
        return ovr;
    }
    (void) type; // Some tuning tables depend only on batch size.
    return KD_MOE_TABLE(type, ncols_dst);
}

template <ggml_type type>
static bool kd_moe_try(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride,
        const int warp_size, const int nchannels_dst, cudaStream_t stream) {
    constexpr int G = type == GGML_TYPE_Q4_K ? 4 : 1;   // the lane-group count the unmodified dispatch picks for these K
    constexpr uint32_t K = type == GGML_TYPE_Q4_K ? 256 : 2048;
    if (ncols_x != K || ncols_dst < 1 || ncols_dst > 4 || warp_size != 32 ||
            ggml_cuda_info().devices[ggml_cuda_get_device()].cc != GGML_CUDA_CC_DP4A) {
        return false;
    }
    const kd_moe_cfg c = kd_moe_pick(type, ncols_dst);
    if (c.rpb <= 0 || nrows_x % (c.rpb*G) != 0) {
        return false;
    }
    constexpr int bl = get_mmvq_mmid_max_batch_pascal_older(type);
    const uint32_t nrb = nrows_x / (c.rpb*G);
    const dim3 bn = c.swap ? dim3(nchannels_dst, nrb) : dim3(nrb, nchannels_dst);
    const dim3 bd(warp_size, ncols_dst);
    const ggml_cuda_kernel_launch_params lp = ggml_cuda_kernel_launch_params(bn, bd, 0, stream);
    bool done = false;
    const auto go = [&](auto rpb_t, auto kd_t, auto minb_t) {
        constexpr int RPB = decltype(rpb_t)::value, KD = decltype(kd_t)::value, MB = decltype(minb_t)::value;
        ggml_cuda_kernel_launch(mul_mat_vec_q_moe<type, RPB, false, G, bl, KD, MB>, lp,
            vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x, stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst, ncols_dst, ids_stride);
        done = true;
    };
    const int kd = (c.swap ? 1 : 0) | (c.w8 && type == GGML_TYPE_IQ4_XS ? 2 : 0);
    const auto by_minb = [&](auto rpb_t, auto kd_t) {
        if (c.minb > 1) { go(rpb_t, kd_t, std::integral_constant<int, 8>{}); } else { go(rpb_t, kd_t, std::integral_constant<int, 1>{}); }
    };
    const auto by_kd = [&](auto rpb_t) {
        switch (kd) {
            case 0: by_minb(rpb_t, std::integral_constant<int, 0>{}); break;
            case 1: by_minb(rpb_t, std::integral_constant<int, 1>{}); break;
            case 2: if constexpr (type == GGML_TYPE_IQ4_XS) { by_minb(rpb_t, std::integral_constant<int, 2>{}); } break;
            case 3: if constexpr (type == GGML_TYPE_IQ4_XS) { by_minb(rpb_t, std::integral_constant<int, 3>{}); } break;
        }
    };
    switch (c.rpb) {
        case 1: by_kd(std::integral_constant<int, 1>{}); break;
        case 2: by_kd(std::integral_constant<int, 2>{}); break;
        case 4: by_kd(std::integral_constant<int, 4>{}); break;
        case 8: by_kd(std::integral_constant<int, 8>{}); break; // local patch pf-moe-rpb8: opt-in only (GGML_CUDA_KD_MOE_CFG=8,...)
        default: break;
    }
    return done;
}
#endif

template <ggml_type type>
static void mul_mat_vec_q_moe_launch(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride,
        const int warp_size, const int nchannels_dst, cudaStream_t stream) {

#ifdef MMVQ_PT_MOE_RPB
    constexpr int rows_per_block = MMVQ_PT_MOE_RPB;
#else
    constexpr int rows_per_block = 2; // 2 gives best perf based on tuning
#endif
    const int64_t nblocks_rows = (nrows_x + rows_per_block - 1) / rows_per_block;
    const dim3 block_nums(nblocks_rows, nchannels_dst + (fusion.shared_up != nullptr));
    const dim3 block_dims(warp_size, ncols_dst);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                            fusion.x_scale != nullptr || fusion.gate_scale != nullptr;

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if constexpr (type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_Q4_K) { // local patch kd-moe
        if (!has_fusion && fusion.shared_up == nullptr &&
                kd_moe_try<type>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x, stride_row_x, stride_col_y, stride_col_dst,
                    stride_channel_x, stride_channel_y, stride_channel_dst, ncols_dst, ids_stride, warp_size, nchannels_dst, stream)) {
            return;
        }
    }
#endif
    if constexpr (type == GGML_TYPE_IQ4_XS) {
        if (!has_fusion && ncols_dst > get_mmvq_mmid_max_batch_pascal_older(type) &&
                ncols_dst <= 7 && ggml_cuda_info().devices[ggml_cuda_get_device()].cc == GGML_CUDA_CC_DP4A) {
            ggml_cuda_kernel_launch(mul_mat_vec_q_moe<type, rows_per_block, false, 1, 7>, launch_params,
                    vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x,
                    stride_row_x, stride_col_y, stride_col_dst,
                    stride_channel_x, stride_channel_y, stride_channel_dst, ncols_dst, ids_stride);
            return;
        }
    }

#ifdef MMVQ_MOE_LANEGROUPS
    {   // local patch 0011: tiny K -> G lane groups per warp, each on its own rows (bit-identical)
        const int bpi = get_vdr_mmvq_moe(type) * warp_size / ggml_cuda_type_traits<type>::qi; // 0038   // K blocks per warp pass
        const int bpr = int(ncols_x / ggml_cuda_type_traits<type>::qk);
        const auto go = [&](auto g_tag) {
            constexpr int G = decltype(g_tag)::value;
            const dim3 bn((nrows_x + rows_per_block*G - 1) / (rows_per_block*G), nchannels_dst + (fusion.shared_up != nullptr));
            const ggml_cuda_kernel_launch_params lp = ggml_cuda_kernel_launch_params(bn, block_dims, 0, stream);
            if (has_fusion) {
                ggml_cuda_kernel_launch(mul_mat_vec_q_moe<type, rows_per_block, true, G>, lp,
                    vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x, stride_row_x, stride_col_y, stride_col_dst,
                    stride_channel_x, stride_channel_y, stride_channel_dst, ncols_dst, ids_stride);
            } else {
                ggml_cuda_kernel_launch(mul_mat_vec_q_moe<type, rows_per_block, false, G>, lp,
                    vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x, stride_row_x, stride_col_y, stride_col_dst,
                    stride_channel_x, stride_channel_y, stride_channel_dst, ncols_dst, ids_stride);
            }
        };
        if (mmvq_moe_listed(type) && fusion.shared_up == nullptr) {
            if (bpr * 4 <= bpi && nrows_x % (rows_per_block*4) == 0) { go(std::integral_constant<int, 4>{}); return; }
            if (bpr * 2 <= bpi && nrows_x % (rows_per_block*2) == 0) { go(std::integral_constant<int, 2>{}); return; }
        }
    }
#endif
    if (has_fusion) {
        ggml_cuda_kernel_launch(mul_mat_vec_q_moe<type, rows_per_block, true>, launch_params,
            vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride);
    } else {
        ggml_cuda_kernel_launch(mul_mat_vec_q_moe<type, rows_per_block, false>, launch_params,
            vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride);
    }
}

// local patch kt: Pascal (sm_61, P5000) per-shape MMVQ launch shapes for the Qwen4-35B-A3B decode / verify matrices.
// Only the launch shape changes (warps, rows per block, and for Q6_K tiny K two 16-lane groups per warp); the dot product
// code and every per-row summation order are untouched, so results are bit-identical to the default shapes (checked on
// random data for every entry, kt-bench + cmp, 2026-12-04). Entries that change the warp count are only listed where all
// K blocks fit in the warps that keep them (the dropped warps would only add zeros). GGML_CUDA_KT_MMVQ=0 disables.
struct kt_shape { int nw; int rpb; int g; };
#ifndef LP166_DEFAULT_RPB
#define LP166_DEFAULT_RPB(ncols) ((ncols) == 1 ? 0 : 2) // local patch 0166: 2-3 cols 27.8 -> 16.9 us (nsys sweep 12-06); 1 col keeps 0145 (14.8 us)
#endif
#ifndef KD_KT_IQ4_ENTRIES
// local patch kd-kt: IQ4_XS K 256 (hc_*_up / output_hc_up of the all-IQ4_XS Qwen4 GGUF), 1 warp of 4 groups x 8 lanes
// kd-bench medians, P5000, 8192 rows, 2 rounds: 1 col 11.23 -> 7.28 us, 2 cols 24.10 -> 8.03, 3 cols 32.95 -> 8.70
#define KD_KT_IQ4_ENTRIES \
    { GGML_TYPE_IQ4_XS, 1, 1, 4096, 8192, 1, 4, 4 }, \
    { GGML_TYPE_IQ4_XS, 2, 1, 4096, 8192, 1, 4, 4 }, \
    { GGML_TYPE_IQ4_XS, 3, 1, 4096, 8192, 1, 2, 4 },
#endif
struct kt_entry { ggml_type type; int ncols; int kblocks; int mmin; int mmax; int nw; int rpb; int g; };
static constexpr kt_entry kt_table[] = {
    // type            cols  K blocks  rows (per card x0.5..x2)  warps rows/blk groups    default shape: default -> patched, us (kt-bench, P5000)
    { GGML_TYPE_Q8_0,   2,    16,   512,   2048, 2, 4, 1 }, // K 512 ffn_down_shexp   4x2: 5.19 -> 4.71
    { GGML_TYPE_Q8_0,   3,    16,   512,   2048, 2, 4, 1 }, //                        4x4: 5.45 -> 4.92
    { GGML_TYPE_Q8_0,   3,    64,   128,    512, 4, 2, 1 }, // K 2048 shexp gate/up   4x4: 4.69 -> 4.57
    { GGML_TYPE_Q8_0,   1,   256,    65,    260, 4, 2, 1 }, // K 8192 hc down_inject  4x4: 7.62 -> 7.31
    { GGML_TYPE_Q8_0,   3,   256,    65,    260, 4, 2, 1 }, //                        4x4: 8.20 -> 7.95
    { GGML_TYPE_Q6_K,   1,     1,  2048,   8192, 1, 2, 2 }, // K 256 hc up            2x8: 12.99 -> 6.34
    { GGML_TYPE_Q6_K,   2,     1,  2048,   8192, 1, 2, 2 }, //                        2x4: 12.25 -> 6.88
    { GGML_TYPE_Q6_K,   3,     1,  2048,   8192, 1, 2, 2 }, //                        2x4: 16.05 -> 7.57
    { GGML_TYPE_Q6_K,   1,     8, 62080, 248320, 2, 4, 1 }, // K 2048 output.weight   2x8: 932.9 -> 921.0
    { GGML_TYPE_Q5_K,   3,     8,  3072,  12288, 2, 2, 1 }, // K 2048 attn_qkv_gate  1x2: 47.05 -> 45.04
    // local patch kd-kt (2026-12-05): IQ4_XS K 256 = one block per row, 8 lanes per block -> 4 lane groups of 8 lanes
    KD_KT_IQ4_ENTRIES
    // local patch 0166: Q8_0 K 256 (hc_*_up / output_hc_up of the all-integer Qwen4 GGUF): 8 K blocks x 4 lanes = one warp,
    // so 1 warp per block keeps every lane busy (the default 4 warps leave 3 idle: they add exact zeros, bit-identical).
    // Never matched by the loop in kt_pick (mmin > mmax); lp166_pick selects one, GGML_CUDA_LP166_RPB=1/2/4/8 for sweeps, 0 = off.
    { GGML_TYPE_Q8_0, 1, 8, 1, 0, 1, 1, 1 }, { GGML_TYPE_Q8_0, 1, 8, 1, 0, 1, 2, 1 }, { GGML_TYPE_Q8_0, 1, 8, 1, 0, 1, 4, 1 }, { GGML_TYPE_Q8_0, 1, 8, 1, 0, 1, 8, 1 },
    { GGML_TYPE_Q8_0, 2, 8, 1, 0, 1, 1, 1 }, { GGML_TYPE_Q8_0, 2, 8, 1, 0, 1, 2, 1 }, { GGML_TYPE_Q8_0, 2, 8, 1, 0, 1, 4, 1 }, { GGML_TYPE_Q8_0, 2, 8, 1, 0, 1, 8, 1 },
    { GGML_TYPE_Q8_0, 3, 8, 1, 0, 1, 1, 1 }, { GGML_TYPE_Q8_0, 3, 8, 1, 0, 1, 2, 1 }, { GGML_TYPE_Q8_0, 3, 8, 1, 0, 1, 4, 1 }, { GGML_TYPE_Q8_0, 3, 8, 1, 0, 1, 8, 1 },
    // local patch pf-rpb: IQ4_XS K >= 2048, 4 warps (the default count) with 1/2/4 rows per block (8 at 1 column only). Never matched by the loop
    // in kt_pick (mmin > mmax); pf_dense_rpb selects one when GGML_CUDA_PF_DENSE_RPB is set.
    { GGML_TYPE_IQ4_XS, 1, 8, 1, 0, 4, 2, 1 }, { GGML_TYPE_IQ4_XS, 1, 8, 1, 0, 4, 4, 1 }, { GGML_TYPE_IQ4_XS, 1, 8, 1, 0, 4, 8, 1 },
    { GGML_TYPE_IQ4_XS, 2, 8, 1, 0, 4, 1, 1 }, { GGML_TYPE_IQ4_XS, 2, 8, 1, 0, 4, 4, 1 },
    { GGML_TYPE_IQ4_XS, 3, 8, 1, 0, 4, 1, 1 }, { GGML_TYPE_IQ4_XS, 3, 8, 1, 0, 4, 4, 1 },
    // (rpb 8 at 2-3 columns is left out: nvcc 12.0 sm_61 gives it a 64/96-byte stack frame and 126-151 registers.)
};
static constexpr __host__ __device__ bool kt_listed(ggml_type type) {
    return type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_IQ4_XS; // + kd-kt
}
static constexpr bool kt_compiled(ggml_type type, int ncols, int nw, int rpb, int g) {
    for (const kt_entry & e : kt_table) {
        if (e.type == type && e.ncols == ncols && e.nw == nw && e.rpb == rpb && e.g == g) {
            return true;
        }
    }
    return false;
}
static bool kt_on() {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_KT_MMVQ"); return !e || atoi(e) != 0; }();
    return on;
}
// local patch pf-rpb (opt-in, sm_61): GGML_CUDA_PF_DENSE_RPB=r1,r2,r3 sets the rows per block of dense IQ4_XS MMVQ with
// K >= 2048 at 1, 2 and 3 columns (1/2/4, plus 8 at 1 column; 0 = default). Idea from PascalForge 02 (8 rows at 1 column, 4 rows at 2 columns,
// Q4_0). The warp count stays 4 and each row keeps its lanes and order, so results are bit-identical to the default.
static int pf_dense_rpb(int ncols) {
    static const std::array<int, 3> v = [] {
        std::array<int, 3> a = {0, 0, 0};
        const char * e = getenv("GGML_CUDA_PF_DENSE_RPB");
        if (e) {
            sscanf(e, "%d,%d,%d", &a[0], &a[1], &a[2]);
        }
        return a;
    }();
    return ncols >= 1 && ncols <= 3 ? v[ncols - 1] : 0;
}

static kt_shape kt_pick(ggml_type type, int ncols, int kblocks, int nrows) {
    if (type == GGML_TYPE_Q8_0 && kblocks == 8 && nrows >= 1024 && ncols >= 1 && ncols <= 3) { // local patch 0166
        static const int env_rpb = [] { const char * e = getenv("GGML_CUDA_LP166_RPB"); return e ? atoi(e) : -1; }();
        const int rpb = env_rpb >= 0 ? env_rpb : LP166_DEFAULT_RPB(ncols);
        if (rpb == 1 || rpb == 2 || rpb == 4 || rpb == 8) {
            return {1, rpb, 1};
        }
        if (rpb == 0) {
            return {0, 0, 1};
        }
    }
    if (type == GGML_TYPE_IQ4_XS) { // local patch kd-kt: GGML_CUDA_KD_KT=0 restores the unmodified IQ4_XS dispatch
        static const bool kd_kt = [] { const char * e = getenv("GGML_CUDA_KD_KT"); return !e || atoi(e) != 0; }();
        if (!kd_kt) {
            return {0, 0, 1};
        }
        const int pf_rpb = pf_dense_rpb(ncols);
        if (kblocks >= 8 && (pf_rpb == 1 || pf_rpb == 2 || pf_rpb == 4 || (pf_rpb == 8 && ncols == 1)) && nrows % pf_rpb == 0) { // local patch pf-rpb
            return {4, pf_rpb, 1};
        }
    }
    for (const kt_entry & e : kt_table) {
        if (e.type == type && e.ncols == ncols && e.kblocks == kblocks && nrows >= e.mmin && nrows <= e.mmax) {
            return {e.nw, e.rpb, e.g};
        }
    }
    return {0, 0, 1};
}

template <ggml_type type>
static void mul_mat_vec_q_switch_ncols_dst(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int ncols_x, const int nrows_x, const int ncols_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream) {

    GGML_ASSERT(ncols_x % ggml_blck_size(type) == 0);
    GGML_ASSERT(ncols_dst <= (ids ? MMVQ_MOE_MAX_BATCH_SIZE : MMVQ_MAX_BATCH_SIZE)); // 0062

    const uint3 nchannels_y_fd   = ids ? init_fastdiv_values(nchannels_y) : make_uint3(0, 0, 0);
    const uint3 channel_ratio_fd = ids ? make_uint3(0, 0, 0)              : init_fastdiv_values(nchannels_dst / nchannels_x);
    const uint3 sample_ratio_fd  = init_fastdiv_values(nsamples_dst  / nsamples_x);

    const int device = ggml_cuda_get_device();
    const int                     cc        = ggml_cuda_info().devices[device].cc;
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    const mmvq_parameter_table_id table_id  = get_device_table_id(cc);

    const bool has_ids = ids != nullptr;

    // How the K loop divides up at the baseline block width, both decisions below use these.
    constexpr int qk                    = ggml_cuda_type_traits<type>::qk;
    constexpr int qi                    = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr                   = get_vdr_mmvq_dense(type); // 0036
    const int     blocks_per_row_x      = ncols_x / qk;
    const int     blocks_per_iter_1warp = vdr * warp_size / qi;

    const auto should_use_small_k = [&](int c_ncols_dst) {
        // When K is small, increase rows_per_block to match nwarps so each warp has more work to do
        // Trigger when the full thread block covers all K blocks in a single loop iteration and few threads remain idle.
        const int  nwarps = calc_nwarps(type, c_ncols_dst, table_id);
        bool       use    = nwarps > 1 && blocks_per_row_x < nwarps * blocks_per_iter_1warp;

        constexpr std::array<ggml_type, 2> iq_slow_turing = {
            GGML_TYPE_IQ3_XXS,
            GGML_TYPE_IQ3_S,
        };
        constexpr std::array<ggml_type, 8> iq_slow_other = {
            GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M,   GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS,
            GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,   GGML_TYPE_IQ4_XS,
        };
        constexpr std::array<ggml_type, 3> slow_pascal = {
            GGML_TYPE_IQ3_S,
            GGML_TYPE_Q2_K,
            GGML_TYPE_Q3_K,
        };

        const bool is_nvidia_turing_plus  = GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_TURING;
        const bool is_nvidia_pascal_older = GGML_CUDA_CC_IS_NVIDIA(cc) && cc < GGML_CUDA_CC_VOLTA;

        if (is_nvidia_turing_plus) {
            if (ncols_dst == 1 &&
                    std::find(iq_slow_turing.begin(), iq_slow_turing.end(), type) != iq_slow_turing.end()) {
                use = false;
            }
        } else if ((ncols_dst == 1 && std::find(iq_slow_other.begin(), iq_slow_other.end(), type) != iq_slow_other.end()) ||
                (is_nvidia_pascal_older && std::find(slow_pascal.begin(), slow_pascal.end(), type) != slow_pascal.end()) ||
                GGML_CUDA_CC_IS_RDNA(cc)) {
            use = false;
        }

        return use;
    };

    // Whether doubling nwarps pays off on the ncols_dst == 1 path, where K sets the K loop trip count.
    const auto should_halve_iters = [&] {
        if (table_id != MMVQ_PARAMETERS_GB10) {
            return false;
        }

        // Expert rows are gathered per token, so a wider block adds reduction work without reuse.
        if (has_ids) {
            return false;
        }

        const int blocks_per_iter = calc_nwarps(type, 1, table_id) * blocks_per_iter_1warp;
        const int iters           = (blocks_per_row_x + blocks_per_iter - 1) /  blocks_per_iter;
        const int iters_wide      = (blocks_per_row_x + blocks_per_iter * 2 - 1) / (blocks_per_iter * 2);

        // An odd trip count leaves half the wider block idle for its last iteration, that tail is
        // only affordable once the loop is long enough to dilute it to an eighth of the work (observation).
        const int idle = iters_wide * 2 - iters;

        return idle * 8 <= iters_wide * 2;
    };

    if constexpr (kt_listed(type)) { // local patch kt: per-shape launch shape on sm_61 (dense, 1..3 columns, no MoE ids)
        if (!has_ids && fusion.shared_up == nullptr && table_id == MMVQ_PARAMETERS_GENERIC && GGML_CUDA_CC_IS_NVIDIA(cc) &&
                cc == GGML_CUDA_CC_DP4A && ncols_dst >= 1 && ncols_dst <= 3 && kt_on()) {
            const kt_shape ks = kt_pick(type, ncols_dst, blocks_per_row_x, nrows_x);
            if (ks.nw > 0) {
                const bool kt_fused = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                                      fusion.x_scale != nullptr || fusion.gate_scale != nullptr;
                const auto go1 = [&](auto c_tag, auto nw_tag, auto rpb_tag, auto g_tag) -> bool {
                    constexpr int C   = decltype(c_tag)::value;
                    constexpr int NW  = decltype(nw_tag)::value;
                    constexpr int RPB = decltype(rpb_tag)::value;
                    constexpr int G   = decltype(g_tag)::value;
                    if constexpr (kt_compiled(type, C, NW, RPB, G)) {
                        // lane groups: whole K in one pass of one group, no fusion, no partial last block
                        if (ncols_dst == C && ks.nw == NW && ks.rpb == RPB && ks.g == G &&
                                (G == 1 || (!kt_fused && blocks_per_row_x*(qi/vdr) <= warp_size/G && nrows_x % (RPB*G) == 0))) {
                            const dim3 bn((nrows_x + RPB*G - 1) / (RPB*G), nchannels_dst, nsamples_dst);
                            const dim3 bd(warp_size, NW, 1);
                            mul_mat_vec_q_switch_fusion<type, C, false, false, NW, RPB, G>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd,
                                stride_row_x, stride_col_y, stride_col_dst, channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                                sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, bn, bd, 0, ids_stride, stream);
                            return true;
                        }
                    }
                    return false;
                };
                const auto go = [&](auto c_tag, auto nw_tag, auto rpb_tag) -> bool {
                    return go1(c_tag, nw_tag, rpb_tag, std::integral_constant<int, 1>{}) ||
                           go1(c_tag, nw_tag, rpb_tag, std::integral_constant<int, 2>{}) ||
                           go1(c_tag, nw_tag, rpb_tag, std::integral_constant<int, 4>{}); // kd-kt: 4 groups of 8 lanes
                };
                using I1 = std::integral_constant<int, 1>; using I2 = std::integral_constant<int, 2>;
                using I3 = std::integral_constant<int, 3>; using I4 = std::integral_constant<int, 4>;
                using I8 = std::integral_constant<int, 8>;
                const auto go_rpb = [&](auto c_tag, auto nw_tag) {
                    return go(c_tag, nw_tag, I1{}) || go(c_tag, nw_tag, I2{}) || go(c_tag, nw_tag, I4{}) || go(c_tag, nw_tag, I8{});
                };
                const auto go_nw = [&](auto c_tag) {
                    return go_rpb(c_tag, I1{}) || go_rpb(c_tag, I2{}) || go_rpb(c_tag, I4{}) || go_rpb(c_tag, I8{});
                };
                if (go_nw(I1{}) || go_nw(I2{}) || go_nw(I3{})) {
                    return;
                }
            }
        }
    }

    if (has_ids && ncols_dst > 1) {
        // Multi-token MUL_MAT_ID path - dedicated MoE kernel
        mul_mat_vec_q_moe_launch<type>(
            vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride, warp_size, nchannels_dst, stream);
        return;
    }

    switch (ncols_dst) {
        case 1: {
            // static, else MSVC lambda capture breaks the constexpr uses below
            static constexpr int c_ncols_dst = 1;

            // Tag types keep the flags compile-time, so __launch_bounds__ matches what is launched.
            const auto launch = [&](auto small_k_tag, auto halve_iters_tag) {
                constexpr bool c_small_k = decltype(small_k_tag)::value;
                // Types the table does not promote would compile a second, identical kernel.
                constexpr bool c_promoted =
                    calc_nwarps(type, c_ncols_dst, MMVQ_PARAMETERS_GB10, false, true) !=
                    calc_nwarps(type, c_ncols_dst, MMVQ_PARAMETERS_GB10, false, false) || lp145_tiny(type); // 0145

                constexpr bool c_halve_iters = decltype(halve_iters_tag)::value && c_promoted;

                const std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst + (fusion.shared_up != nullptr),
                                                                              nsamples_dst, warp_size, table_id, c_small_k, c_halve_iters);
                mul_mat_vec_q_switch_fusion<type, c_ncols_dst, c_small_k, c_halve_iters>(
                    vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd,
                    stride_sample_x, stride_sample_y, stride_sample_dst, dims.first, dims.second, 0, ids_stride,
                    stream);
            };

            // local patch 0145: tiny K on the listed types -> lp145_nw warps, lp145_rpb rows per block
            if (lp145_tiny(type) && table_id == MMVQ_PARAMETERS_GENERIC && lp145_on() &&
                    blocks_per_row_x <= lp145_maxpass(type)*lp145_nw(type)*blocks_per_iter_1warp) {
                launch(std::true_type{}, std::true_type{});
                break;
            }

            if (should_use_small_k(c_ncols_dst)) {
#ifdef MMVQ_Q40_TUNE
                if constexpr (type == GGML_TYPE_Q4_0) {
                    static_assert(MMVQ_Q40_NW1 == 4 && MMVQ_Q40_TINY_NW == 1 && MMVQ_Q40_SK_NW == 3, "tiers assume 1/3/4 warps");
                    if (table_id == MMVQ_PARAMETERS_GENERIC) {
                        if (blocks_per_row_x <= blocks_per_iter_1warp) {          // one warp holds every K block
                            launch(std::true_type{}, std::true_type{});
                            break;
                        }
                        if (blocks_per_row_x > 3*blocks_per_iter_1warp) {        // 49..63 blocks: keep 4 warps
                            launch(std::false_type{}, std::false_type{});
                            break;
                        }
                    }
                }
#endif
#ifdef MMVQ_AUTOTUNE
                if constexpr (mmvq_at_tiny(type)) {
                    if (table_id == MMVQ_PARAMETERS_GENERIC && blocks_per_row_x <= blocks_per_iter_1warp) {
                        launch(std::true_type{}, std::true_type{});   // local patch 0010: tiny K -> 1 warp, bit-identical
                        break;
                    }
                }
#endif
                launch(std::true_type{},  std::false_type{});
            } else if (should_halve_iters()) {
                launch(std::false_type{}, std::true_type{});
            } else {
                launch(std::false_type{}, std::false_type{});
            }
        } break;
        case 2: {
            constexpr int c_ncols_dst = 2;
            if constexpr (lp72_has(type) && c_ncols_dst >= 4) { // local patch 0072: small matrix (IQ4_XS, 4..8 tokens)
                if (table_id == MMVQ_PARAMETERS_GENERIC && (nrows_x <= LP72_MMAX || ncols_x <= LP72_KMAX)) {
                    std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id, true);
                    mul_mat_vec_q_switch_fusion<type, c_ncols_dst, true>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        break;
                }
            }
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 3: {
            constexpr int c_ncols_dst = 3;
            if constexpr (lp72_has(type) && c_ncols_dst >= 4) { // local patch 0072: small matrix (IQ4_XS, 4..8 tokens)
                if (table_id == MMVQ_PARAMETERS_GENERIC && (nrows_x <= LP72_MMAX || ncols_x <= LP72_KMAX)) {
                    std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id, true);
                    mul_mat_vec_q_switch_fusion<type, c_ncols_dst, true>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        break;
                }
            }
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 4: {
            constexpr int c_ncols_dst = 4;
            if constexpr (lp72_has(type) && c_ncols_dst >= 4) { // local patch 0072: small matrix (IQ4_XS, 4..8 tokens)
                if (table_id == MMVQ_PARAMETERS_GENERIC && (nrows_x <= LP72_MMAX || ncols_x <= LP72_KMAX)) {
                    std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id, true);
                    mul_mat_vec_q_switch_fusion<type, c_ncols_dst, true>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        break;
                }
            }
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 5: {
            constexpr int c_ncols_dst = 5;
            if constexpr (lp72_has(type) && c_ncols_dst >= 4) { // local patch 0072: small matrix (IQ4_XS, 4..8 tokens)
                if (table_id == MMVQ_PARAMETERS_GENERIC && (nrows_x <= LP72_MMAX || ncols_x <= LP72_KMAX)) {
                    std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id, true);
                    mul_mat_vec_q_switch_fusion<type, c_ncols_dst, true>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        break;
                }
            }
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 6: {
            constexpr int c_ncols_dst = 6;
            if constexpr (lp72_has(type) && c_ncols_dst >= 4) { // local patch 0072: small matrix (IQ4_XS, 4..8 tokens)
                if (table_id == MMVQ_PARAMETERS_GENERIC && (nrows_x <= LP72_MMAX || ncols_x <= LP72_KMAX)) {
                    std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id, true);
                    mul_mat_vec_q_switch_fusion<type, c_ncols_dst, true>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        break;
                }
            }
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 7: {
            constexpr int c_ncols_dst = 7;
            if constexpr (lp72_has(type) && c_ncols_dst >= 4) { // local patch 0072: small matrix (IQ4_XS, 4..8 tokens)
                if (table_id == MMVQ_PARAMETERS_GENERIC && (nrows_x <= LP72_MMAX || ncols_x <= LP72_KMAX)) {
                    std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id, true);
                    mul_mat_vec_q_switch_fusion<type, c_ncols_dst, true>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        break;
                }
            }
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 8: {
            constexpr int c_ncols_dst = 8;
            if constexpr (lp72_has(type) && c_ncols_dst >= 4) { // local patch 0072: small matrix (IQ4_XS, 4..8 tokens)
                if (table_id == MMVQ_PARAMETERS_GENERIC && (nrows_x <= LP72_MMAX || ncols_x <= LP72_KMAX)) {
                    std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id, true);
                    mul_mat_vec_q_switch_fusion<type, c_ncols_dst, true>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        break;
                }
            }
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        default:
            GGML_ABORT("fatal error");
    }
}
static void mul_mat_vec_q_switch_type(
        const void * vx, const ggml_type type_x, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int ncols_x, const int nrows_x, const int ncols_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream) {
    switch (type_x) {
        case GGML_TYPE_Q1_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q1_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q2_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_1>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_1>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q8_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_MXFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_MXFP4>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_NVFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_NVFP4>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q2_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q3_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q3_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q6_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XXS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_S>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_XXS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ1_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_S>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ1_M:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_M>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_NL>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_XS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_S>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

// local patch 0018: optional caller-owned Q8_1 activation (quantized once for several matmuls on the same input)
static void lp0018_mul_mat_vec_q_impl(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion, const void * quantized_src1) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.

    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));

    GGML_ASSERT(!ids || ne12 <= MMVQ_MOE_MAX_BATCH_SIZE); // 0062

    const int32_t *  ids_d = ids ? (const int32_t *)  ids->data : nullptr;
    float         *  dst_d =       (float         *)  dst->data;

    ggml_cuda_mm_fusion_args_device fusion_local{};

    if (fusion) {
        const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        GGML_ASSERT( !ids || dst->ne[2] <= get_mmvq_mmid_max_batch(src0->type, cc));
        GGML_ASSERT(  ids || dst->ne[1] == 1);
        // Scale fusion is only allowed for NVFP4 currently as the cost of checking this at run-time in the prologue is
        // non-negligible for some models such as gpt-oss-20b
        GGML_ASSERT((fusion->x_scale == nullptr && fusion->gate_scale == nullptr) || src0->type == GGML_TYPE_NVFP4);

        if (fusion->shared_up) {
            GGML_ASSERT(ids && fusion->gate && fusion->shared_gate && fusion->shared_dst);
            GGML_ASSERT(!fusion->x_bias && !fusion->gate_bias && !fusion->x_scale && !fusion->gate_scale);
            GGML_ASSERT(ne11 == 1 && ne03 == 1 && ne13 == 1);
            GGML_ASSERT(fusion->shared_up->type == src0->type && fusion->shared_gate->type == src0->type);
            GGML_ASSERT(ggml_are_same_shape(fusion->shared_up, fusion->shared_gate));
            GGML_ASSERT(ggml_is_contiguous(fusion->shared_up) && ggml_is_contiguous(fusion->shared_gate));
            GGML_ASSERT(fusion->shared_up->ne[0] == ne00 && fusion->shared_up->ne[1] == ne01);
            GGML_ASSERT(fusion->shared_up->nb[1] == nb01 && ggml_is_matrix(fusion->shared_up));
            GGML_ASSERT(fusion->shared_dst->type == GGML_TYPE_F32 && ggml_is_contiguous(fusion->shared_dst));
            GGML_ASSERT(fusion->shared_dst->ne[0] == ne0 && fusion->shared_dst->ne[1] == ne2);
            fusion_local.shared_up   = fusion->shared_up->data;
            fusion_local.shared_gate = fusion->shared_gate->data;
            fusion_local.shared_dst  = (float *) fusion->shared_dst->data;
            fusion_local.shared_stride_col_dst = fusion->shared_dst->nb[1] / ts_dst;
        }

        if (fusion->x_bias) {
            GGML_ASSERT(fusion->x_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->x_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->x_bias->ne[1] == src0->ne[2]);
            fusion_local.x_bias = fusion->x_bias->data;
        }
        if (fusion->gate) {
            GGML_ASSERT(fusion->gate->type == src0->type && ggml_are_same_stride(fusion->gate, src0));
            fusion_local.gate = fusion->gate->data;
        }
        if (fusion->gate_bias) {
            GGML_ASSERT(fusion->gate_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->gate_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->gate_bias->ne[1] == src0->ne[2]);
            fusion_local.gate_bias = fusion->gate_bias->data;
        }
        if (fusion->x_scale) {
            GGML_ASSERT(fusion->x_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->x_scale));
            GGML_ASSERT(ggml_nelements(fusion->x_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.x_scale = fusion->x_scale->data;
        }
        if (fusion->gate_scale) {
            GGML_ASSERT(fusion->gate_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->gate_scale));
            GGML_ASSERT(ggml_nelements(fusion->gate_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.gate_scale = fusion->gate_scale->data;
        }
        fusion_local.glu_op = fusion->glu_op;
        fusion_local.glu_limit = fusion->glu_limit;
    }

    // If src0 is a temporary compute buffer, clear any potential padding.
    if (ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        const size_t size_data  = ggml_nbytes(src0);
        const size_t size_alloc = ggml_backend_buffer_get_alloc_size(src0->buffer, src0);
        if (size_alloc > size_data) {
            GGML_ASSERT(ggml_is_contiguously_allocated(src0));
            GGML_ASSERT(!src0->view_src);
            CUDA_CHECK(cudaMemsetAsync((char *) src0->data + size_data, 0, size_alloc - size_data, stream));
        }
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool());
    if (!quantized_src1 && ne10_padded == ne10) {
        quantized_src1 = lp0191_cached_q8(src1); // local patch 0191: written by the producing HC_PRE, else nullptr
    }
    if (!quantized_src1) {
        src1_q8_1.alloc(ne13*ne12 * ne11*ne10_padded * sizeof(block_q8_1)/QK8_1);
        const int64_t s11 = src1->nb[1] / ts_src1;
        const int64_t s12 = src1->nb[2] / ts_src1;
        const int64_t s13 = src1->nb[3] / ts_src1;
        quantize_row_q8_1_cuda(src1->data, src1->type, src1_q8_1.get(), ne10, s11, s12, s13, ne10_padded, ne11, ne12, ne13, stream);
        quantized_src1 = src1_q8_1.get();
    }

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s11 = ne10_padded / QK8_1;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const int64_t s12 = ne11*s11;
    const int64_t s13 = ne12*s12;

    // For MUL_MAT_ID the memory layout is different than for MUL_MAT:
    const int64_t ncols_dst          = ids ? ne2  : ne1;
    const int64_t nchannels_y        = ids ? ne11 : ne12;
    const int64_t nchannels_dst      = ids ? ne1  : ne2;
    const int64_t stride_col_dst     = ids ? s2   : s1;
    const int64_t stride_col_y       = ids ? s12  : s11;
    const int64_t stride_channel_dst = ids ? s1   : s2;
    const int64_t stride_channel_y   = ids ? s11  : s12;

    const int64_t ids_stride = ids ? ids->nb[1] / ggml_type_size(ids->type) : 0;

    mul_mat_vec_q_switch_type(
        src0->data, src0->type, quantized_src1, ids_d, fusion_local, dst_d, ne00,
        ne01,              ncols_dst,     s01, stride_col_y,     stride_col_dst,
        ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
        ne03,              ne3,           s03, s13,              s3,               ids_stride, stream);
}

void ggml_cuda_mul_mat_vec_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    lp0018_mul_mat_vec_q_impl(ctx, src0, src1, ids, dst, fusion, nullptr);
}

// local patch kd-fuse: run node's ORIGINAL MMVQ on a Q8_1 activation that the producing kernel already wrote.
void kd_mul_mat_vec_q_prequant(ggml_backend_cuda_context & ctx, ggml_tensor * node, const void * q) {
    lp0018_mul_mat_vec_q_impl(ctx, node->src[0], node->src[1], node->op == GGML_OP_MUL_MAT_ID ? node->src[2] : nullptr,
        node, nullptr, q);
}

// local patch 0018: quantize nodes[0]->src[1] once, then run each node's ORIGINAL MMVQ on it, in the given order.
// The caller has validated every node (same src1, MMVQ-eligible, no aliasing). The buffer outlives all launches.
void lp0018_mul_mat_vec_q_group(ggml_backend_cuda_context & ctx, ggml_tensor * const * nodes, int n) {
    const ggml_tensor * x = nodes[0]->src[1];
    const int64_t padded = GGML_PAD(x->ne[0], MATRIX_ROW_PADDING);
    // local patch 0191: the activation written by the producing HC_PRE, if any (then no quantize launch here)
    const void * q_pre = padded == x->ne[0] ? lp0191_cached_q8(x) : nullptr;
    ggml_cuda_pool_alloc<char> q(ctx.pool());
    if (!q_pre) {
        q.alloc(x->ne[3]*x->ne[2]*x->ne[1]*padded*sizeof(block_q8_1)/QK8_1);
        const size_t ts = ggml_type_size(x->type);
        quantize_row_q8_1_cuda(x->data, x->type, q.get(),
                x->ne[0], x->nb[1]/ts, x->nb[2]/ts, x->nb[3]/ts, padded, x->ne[1], x->ne[2], x->ne[3], ctx.stream());
        q_pre = q.get();
    }
    // local patch 0192 (sm_61, GGML_CUDA_LP0192=1, default off): dense members whose launches turn out to be the same
    // kernel instantiation with the same shared arguments run two per launch; everything else is issued unchanged
    static const bool lp0192 = [] { const char * e = getenv("GGML_CUDA_LP0192"); return e != nullptr && atoi(e) != 0; }();
    bool rec_ok = lp0192 && n >= 2 && ggml_cuda_info().devices[ctx.device].cc == GGML_CUDA_CC_DP4A;
    for (int k = 0; k < n && rec_ok; k++) {
        const ggml_tensor * d = nodes[k];
        rec_ok = d->op == GGML_OP_MUL_MAT && d->src[2] == nullptr && ggml_is_contiguous(d) && d->ne[2] == 1 && d->ne[3] == 1 &&
                 d->src[0]->ne[2] == 1 && d->src[0]->ne[3] == 1 &&
                 ggml_backend_buffer_get_usage(d->src[0]->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE;
    }
    if (rec_ok) {
        std::vector<lp0192_launch> rec;
        rec.reserve(n);
        lp0192_rec          = &rec;
        lp0192_rec_bypassed = false;
        for (int k = 0; k < n; k++) {
            GGML_ASSERT(nodes[k]->src[1] == x);
            lp0018_mul_mat_vec_q_impl(ctx, nodes[k]->src[0], x, nodes[k]->src[2], nodes[k], nullptr, q_pre);
        }
        lp0192_rec = nullptr;
        const auto same3 = [](const uint3 & a, const uint3 & b) { return a.x == b.x && a.y == b.y && a.z == b.z; };
        const auto mergeable = [&](const lp0192_launch & a, const lp0192_launch & b) {
            return a.pair != nullptr && a.pair == b.pair && a.vy == b.vy && a.ncols_x == b.ncols_x &&
                same3(a.nchannels_y, b.nchannels_y) && a.stride_row_x == b.stride_row_x && a.stride_col_y == b.stride_col_y &&
                same3(a.channel_ratio, b.channel_ratio) && a.stride_channel_y == b.stride_channel_y &&
                same3(a.sample_ratio, b.sample_ratio) && a.stride_sample_y == b.stride_sample_y && a.ids_stride == b.ids_stride &&
                a.block_dims.x == b.block_dims.x && a.block_dims.y == b.block_dims.y && a.block_dims.z == b.block_dims.z &&
                a.nbytes_shared == b.nbytes_shared && a.stream == b.stream &&
                a.block_nums.y == 1 && a.block_nums.z == 1 && b.block_nums.y == 1 && b.block_nums.z == 1;
        };
        // every member's dst must be [rows, cols] with stride_col_dst == rows (the in-kernel bound of the merged grid)
        bool rows_ok = (int) rec.size() == n && !lp0192_rec_bypassed;
        for (int k = 0; k < n && rows_ok; k++) {
            rows_ok = rec[k].dst == nodes[k]->data && rec[k].stride_col_dst == (uint32_t) nodes[k]->ne[0] &&
                      nodes[k]->nb[1] == nodes[k]->ne[0]*sizeof(float);
        }
        static const bool lp0192_log = [] { const char * e = getenv("GGML_CUDA_LP0192_LOG"); return e != nullptr && atoi(e) != 0; }();
        static int lp0192_logged = 0;
        for (size_t k = 0; k < rec.size(); ) {
            if (rows_ok && k + 1 < rec.size() && mergeable(rec[k], rec[k + 1])) {
                rec[k].pair(rec[k], rec[k + 1]);
                k += 2;
            } else {
                if (lp0192_log && lp0192_logged < 64 && (int) k < n) {
                    lp0192_logged++;
                    GGML_LOG_INFO("lp0192: %s (%s, %lld rows) launched alone (next member %s)\n", nodes[k]->name,
                        ggml_type_name(nodes[k]->src[0]->type), (long long) nodes[k]->ne[0],
                        k + 1 < rec.size() ? "has another kernel or arguments" : "none");
                }
                rec[k].single(rec[k]);
                k += 1;
            }
        }
        return;
    }
    for (int k = 0; k < n; k++) {
        GGML_ASSERT(nodes[k]->src[1] == x);
        lp0018_mul_mat_vec_q_impl(ctx, nodes[k]->src[0], x, nodes[k]->src[2], nodes[k], nullptr, q_pre);
    }
}

void ggml_cuda_op_mul_mat_vec_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream) {

    const int64_t ne00 = src0->ne[0];
    const int64_t row_diff = row_high - row_low;

    const int64_t ne10 = src1->ne[0];
    GGML_ASSERT(ne10 % QK8_1 == 0);

    const int64_t ne0 = dst->ne[0];

    int id = ggml_cuda_get_device();

    // the main device has a larger memory buffer to hold the results from all GPUs
    // nrows_dst == nrows of the matrix that the kernel writes into
    const int64_t nrows_dst = id == ctx.device ? ne0 : row_diff;

    const int stride_row_x = ne00 / ggml_blck_size(src0->type);
    const int stride_col_y = src1_padded_row_size / QK8_1;

    ggml_cuda_mm_fusion_args_device fusion_local{};
    mul_mat_vec_q_switch_type(
        src0_dd_i, src0->type, src1_ddq_i, nullptr, fusion_local, dst_dd_i, ne00, row_diff, src1_ncols, stride_row_x, stride_col_y, nrows_dst,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, stream);

    GGML_UNUSED_VARS(src1, dst, src1_ddf_i, src1_ncols, src1_padded_row_size);
}
