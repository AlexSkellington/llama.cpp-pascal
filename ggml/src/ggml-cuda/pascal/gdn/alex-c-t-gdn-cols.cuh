// Alex_C_T gated delta net step for sm_61 (Alex_C.T Pascal fork, D5 category "gdn"). Opt-in: GGML_CUDA_PASCAL_GDN=sm-cols.
//
// Included by gated_delta_net.cu after gated_delta_net_cuda, whose results it repeats bit for bit: the same lanes own the same
// state rows, so every sum has the same terms in the same order. What changes is how the work is packed:
//
// - A thread runs ALEX_C_T_GDN_COLS state columns instead of one. They share the k and q rows, the norms and the gate, so a card
//   holds and computes these once per 8 columns instead of once per 4, with half the warps.
// - The grid is made of warps, not of fixed 4-warp blocks: gdn-gate.h picks the warps per block that give the busiest SM the
//   least work at the SM count of the card.
//
// Loading the rows as float4 would be wider, but it gives the lanes other rows and with that another order of the sums, so
// another last bit. The state is loaded as before, 32 contiguous bytes per column and instruction.

#include "gdn-gate.h"

constexpr int ALEX_C_T_GDN_COLS = 2;   // state columns per thread
static_assert(ALEX_C_T_GDN_COLS*gdn_cols_per_warp == ALEX_C_T_GDN_COLS_PER_WARP, "gdn-gate.h counts other warps");

#if defined(GGML_CUDA_SM61)
// The steps with the rounding that gated_delta_net_cuda has on sm_61, stated so that no compiler can pick another one.
static __device__ __forceinline__ float Alex_C_T_gdn_delta(const float v, const float g, const float kv, const float beta) {
    return __fmul_rn(beta, __fmaf_rn(-g, kv, v));
}

static __device__ __forceinline__ float Alex_C_T_gdn_update(const float s, const float g, const float k, const float delta) {
    return __fmaf_rn(g, s, __fmul_rn(delta, k));
}

// An index the compiler takes for a new value: addresses made from it are computed where they are used. Computed once ahead of
// the token loop they would hold 30 registers through a loop that mostly runs one to five times.
static __device__ __forceinline__ uint32_t Alex_C_T_gdn_index(uint32_t i) {
    asm volatile("" : "+r"(i));
    return i;
}
#endif // defined(GGML_CUDA_SM61)

// S_v 128, one gate per head, no snapshots. replay and prologue as in gated_delta_net_cuda.
template <typename T, bool replay, bool prologue>
__global__ void Alex_C_T_gdn_cols_cuda(
        const T * q, const T * k, const T * v, const float * g, const float * beta, const float * curr_state, float * dst, float * state,
        int64_t H, int64_t n_tokens, int64_t n_seqs, int64_t sq1, int64_t sq2, int64_t sq3, int64_t sv1, int64_t sv2, int64_t sv3,
        int64_t sb1, int64_t sb2, int64_t sb3, const uint3 neqk1_magic, const uint3 rq3_magic, float scale, const gdn_replay_args rep) {
#if defined(GGML_CUDA_SM61)
    constexpr int S_v  = 128;
    constexpr int C    = ALEX_C_T_GDN_COLS;
    constexpr int segs = gdn_cols_per_warp;  // lane segments per warp, each runs C columns
    constexpr int lpc  = WARP_SIZE / segs;   // lanes per column
    constexpr int rows = S_v / lpc;          // state rows per lane and column

    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;
    const int lane = threadIdx.x;
    const int seg  = lane / lpc;
    const int l    = lane % lpc;
    const int col0 = (blockIdx.z*blockDim.y + threadIdx.y)*(segs*C) + seg;   // column j of the thread is col0 + segs*j

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    const int64_t state_offset = (sequence*H + h_idx)*S_v*S_v + col0*S_v + l;
    curr_state += state_offset;
    state      += state_offset;

    float s[C][rows];
#pragma unroll
    for (int j = 0; j < C; ++j) {
#pragma unroll
        for (int r = 0; r < rows; ++r) {
            s[j][r] = curr_state[j*segs*S_v + r*lpc];
        }
    }

    const auto store_state = [&]() {
#pragma unroll
        for (int j = 0; j < C; ++j) {
#pragma unroll
            for (int r = 0; r < rows; ++r) {
                state[j*segs*S_v + r*lpc] = s[j][r];
            }
        }
    };

    if constexpr (replay) {
        const int n_r = rep.n_rep[sequence];
        for (int t = 0; t < n_r; ++t) {
            const uint32_t i_seq  = Alex_C_T_gdn_index(sequence);
            const uint32_t i_head = Alex_C_T_gdn_index(h_idx);

            const float * pk = rep.pk  + i_seq*rep.sk3 + t*rep.sk2 + iq1*rep.sk1 + l;
            const float * pv = rep.pv  + i_seq*rep.sv3 + t*rep.sv2 + i_head*rep.sv1 + col0;
            const float * pg = rep.pgb + i_seq*rep.sg3 + t*rep.sg2 + i_head*rep.sg1;

            float k_reg[rows];
#pragma unroll
            for (int r = 0; r < rows; ++r) {
                k_reg[r] = pk[r*lpc];
            }
            const float g_val    = expf(*pg);
            const float beta_val = pg[rep.n_pend*rep.sg2];

#pragma unroll
            for (int j = 0; j < C; ++j) {
                float kv = 0.0f;
#pragma unroll
                for (int r = 0; r < rows; ++r) {
                    kv = __fmaf_rn(s[j][r], k_reg[r], kv);
                }
                const float delta = Alex_C_T_gdn_delta(pv[j*segs], g_val, warp_reduce_sum<lpc>(kv), beta_val);
#pragma unroll
                for (int r = 0; r < rows; ++r) {
                    s[j][r] = Alex_C_T_gdn_update(s[j][r], g_val, k_reg[r], delta);
                }
            }
        }

        if (rep.keep) {
            store_state();
        }
    }

    for (int t = 0; t < n_tokens; ++t) {
        const uint32_t i_seq  = Alex_C_T_gdn_index(sequence);
        const uint32_t i_head = Alex_C_T_gdn_index(h_idx);

        const T *     q_t   = q + iq3*sq3 + t*sq2 + iq1*sq1;
        const T *     k_t   = k + iq3*sq3 + t*sq2 + iq1*sq1;
        const T *     v_t   = v + i_seq*sv3 + t*sv2 + i_head*sv1 + col0;
        const int64_t gb    = i_seq*sb3 + t*sb2 + i_head*sb1;

        float k_reg[rows];
#pragma unroll
        for (int r = 0; r < rows; ++r) {
            k_reg[r] = ggml_cuda_cast<float>((k_t + l)[r*lpc]);
        }
        float q_reg[rows];
        const auto load_q = [&]() {
#pragma unroll
            for (int r = 0; r < rows; ++r) {
                q_reg[r] = ggml_cuda_cast<float>((q_t + l)[r*lpc]);
            }
        };
        if constexpr (!prologue) {
            load_q();
        }
        float g_log    = g[gb];
        float beta_val = beta[gb];

        // each step of the prologue rounds as the op it stands for, to T
        const auto round_t = [](const float x) { return ggml_cuda_cast<float>(ggml_cuda_cast<T>(x)); };
        [[maybe_unused]] float scale_q = 0.0f;
        if constexpr (prologue) {
            const float scale_k = gdn_rms_norm_scale(k_t, lane, rep.eps);
            scale_q = gdn_rms_norm_scale(q_t, lane, rep.eps);
#pragma unroll
            for (int r = 0; r < rows; ++r) {
                k_reg[r] = round_t(round_t(scale_k*k_reg[r])*rep.qk_scale);
            }

            beta_val = 1.0f / (1.0f + expf(-beta_val));

            const float alpha = g_log + rep.dt[h_idx];
            g_log = ((alpha > 20.0f) ? alpha : log1pf(expf(alpha)))*rep.a[h_idx];
        }

        if constexpr (replay) {
            if (rep.st[0] != nullptr) {
                // keep the inputs of this token pending: one CTA per k head writes k, each column its v
                const bool first = col0 == 0;
                if (first && h_idx < neqk1_magic.z) {
                    float * dk = rep.st[0] + i_seq*rep.st3[0] + t*rep.st2[0] + i_head*S_v + l;
#pragma unroll
                    for (int r = 0; r < rows; ++r) {
                        dk[r*lpc] = k_reg[r];
                    }
                }
                if (l == 0) {
                    float * dv = rep.st[1] + i_seq*rep.st3[1] + t*rep.st2[1] + i_head*S_v + col0;
#pragma unroll
                    for (int j = 0; j < C; ++j) {
                        dv[j*segs] = ggml_cuda_cast<float>(v_t[j*segs]);
                    }
                }
                if (first && l == 0) {
                    rep.st[2][i_seq*rep.st3[2] + t*rep.st2[2] + i_head] = g_log;
                    rep.st[3][i_seq*rep.st3[3] + t*rep.st2[3] + i_head] = beta_val;
                }
            }
        }

        const float g_val = expf(g_log);

        float kv[C];
#pragma unroll
        for (int j = 0; j < C; ++j) {
            kv[j] = 0.0f;
        }
#pragma unroll
        for (int r = 0; r < rows; ++r) {
#pragma unroll
            for (int j = 0; j < C; ++j) {
                kv[j] = __fmaf_rn(s[j][r], k_reg[r], kv[j]);
            }
        }
        float delta[C];
        float attn[C];
#pragma unroll
        for (int j = 0; j < C; ++j) {
            delta[j] = Alex_C_T_gdn_delta(ggml_cuda_cast<float>(v_t[j*segs]), g_val, warp_reduce_sum<lpc>(kv[j]), beta_val);
            attn[j]  = 0.0f;
        }
        if constexpr (prologue) {
            // the norm has read this row already, so it comes late and holds no registers until here
            load_q();
#pragma unroll
            for (int r = 0; r < rows; ++r) {
                q_reg[r] = round_t(round_t(scale_q*q_reg[r])*rep.qk_scale);
            }
        }
#pragma unroll
        for (int r = 0; r < rows; ++r) {
#pragma unroll
            for (int j = 0; j < C; ++j) {
                s[j][r] = Alex_C_T_gdn_update(s[j][r], g_val, k_reg[r], delta[j]);
                attn[j] = __fmaf_rn(s[j][r], q_reg[r], attn[j]);
            }
        }
#pragma unroll
        for (int j = 0; j < C; ++j) {
            attn[j] = warp_reduce_sum<lpc, true>(attn[j]);
        }
        if (l == 0) {
#pragma unroll
            for (int j = 0; j < C; ++j) {
                dst[((i_seq*n_tokens + t)*H + i_head)*S_v + col0 + j*segs] = attn[j]*scale;
            }
        }
    }

    if (!(replay && rep.keep)) {
        store_state();
    }
#else
    GGML_UNUSED_VARS(q, k, v, g, beta, curr_state, dst, state, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
        neqk1_magic, rq3_magic, scale, rep);
    NO_DEVICE_CODE;
#endif // defined(GGML_CUDA_SM61)
}

// returns true when the step kernel handled the launch
template <typename T, bool replay>
static bool Alex_C_T_gdn_cols(
        const T * q_d, const T * k_d, const T * v_d, const float * g_d, const float * b_d, const float * s_d, float * dst_d, float * state_d,
        int64_t S_v, int64_t H, int64_t n_tokens, int64_t n_seqs, int64_t sq1, int64_t sq2, int64_t sq3, int64_t sv1, int64_t sv2, int64_t sv3,
        int64_t sb1, int64_t sb2, int64_t sb3, const uint3 neqk1_magic, const uint3 rq3_magic, float scale, const gdn_replay_args & rep,
        cudaStream_t stream, bool prologue) {
    const char * gdn_mode = ggml_pascal_gdn_mode();
    const bool force_sm_cols = std::strcmp(gdn_mode, "sm-cols") == 0;
    if (!force_sm_cols && std::strcmp(gdn_mode, "auto") != 0) {
        return false;
    }
    const auto & dev = ggml_cuda_info().devices[ggml_cuda_get_device()];
    if (dev.cc != GGML_CUDA_CC_DP4A || !alex_c_t_gdn_cols_ok(S_v, n_tokens)) {
        return false;
    }
    if (!force_sm_cols && !alex_c_t_gdn_cols_auto_ok(H * n_seqs, dev.nsm)) {
        return false;
    }
    PASCAL_FIRED_MODE("gdn-kernels", "sm-cols");
    const int warps = alex_c_t_gdn_cols_block_warps(H*n_seqs, dev.nsm);
    const ggml_cuda_kernel_launch_params params(dim3(H, n_seqs, ALEX_C_T_GDN_WARPS_PER_HEAD/warps), dim3(WARP_SIZE, warps), 0, stream);
    ggml_cuda_kernel_launch(prologue ? Alex_C_T_gdn_cols_cuda<T, replay, true> : Alex_C_T_gdn_cols_cuda<T, replay, false>, params,
        q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
        neqk1_magic, rq3_magic, scale, rep);
    return true;
}
