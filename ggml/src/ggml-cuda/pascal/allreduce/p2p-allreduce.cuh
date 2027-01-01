#pragma once
// Direct-P2P all-reduce for two GPUs (local patches 0029, 0077, 0077b, 0081, 0091, 0165, 0199), Alex_C.T Pascal fork,
// D5 category "allreduce". ggml-cuda.cu's ggml_backend_cuda_comm_context holds one alexct_p2p_ar (member p2p).
#include "../common-all.cuh"

#include <atomic>
#include <vector>

// local patch 0077: architecture detection. A model is MoE when it loads expert weights (tensor name contains
// "_exps") or runs MUL_MAT_ID; otherwise dense. Process-wide (a router child serves one model).
#ifndef LP0077_DEFAULT_MOE
#define LP0077_DEFAULT_MOE 1
#endif
#ifndef LP0077_DEFAULT_DENSE
#define LP0077_DEFAULT_DENSE 1   // local patch 0077b: dense passed against BF16 (Qwen3.8)
#endif
#ifndef LP0077_MODE_MOE
#define LP0077_MODE_MOE 0        // local patch 0077b: linear int8 for MoE
#endif
#ifndef LP0077_MODE_DENSE
#define LP0077_MODE_DENSE 2      // local patch 0077b: cube-root companding for dense
#endif
extern std::atomic<int> lp0077_moe_seen;   // set by ggml-cuda.cu when the model has expert weights / MUL_MAT_ID

enum class pascal_ar_mode { legacy, off, fp32, int8, int16 };
enum class pascal_ar_transport { automatic, direct, copy };

struct alexct_p2p_ar {
    pascal_ar_mode              mode = pascal_ar_mode::legacy;
    pascal_ar_transport         transport = pascal_ar_transport::automatic;

    bool                        fp32_copy_ready = false;
    float *                     fp32_recv[2] = {nullptr, nullptr};
    cudaEvent_t                 fp32_copied[2] = {nullptr, nullptr};
    cudaEvent_t                 fp32_consumed[2] = {nullptr, nullptr};

    static constexpr int        copy_chunks = 2;
    cudaStream_t                copy_stream[2] = {nullptr, nullptr};
    cudaEvent_t                 copy_input_ready[2][copy_chunks] = {};
    cudaEvent_t                 copy_complete[2][copy_chunks] = {};
    bool                        copy_pipeline_ready = false;

    std::vector<ggml_backend_t> backends;   // copies of the comm context's, taken before lp0029_init
    std::vector<int>            dev_ids;

    // local patch 0029: one-shot direct-P2P all-reduce for small FP32 tensors (2 GPUs).
    bool                        lp0029_ready  = false;
    int                         lp0029_blocks = 8;
    int                         lp0029_nsm    = 0;      // > 0: grid by size and SM count (GGML_CUDA_LP0029_BLOCKS=sm)
    int64_t                     lp0029_max    = 0;
    float *                     lp0029_recv[2] = {nullptr, nullptr};   // on device r: 2 slots x lp0029_max floats
    unsigned int *              lp0029_flag[2] = {nullptr, nullptr};   // on device r: written by the peer
    unsigned int *              lp0029_cnt[2]  = {nullptr, nullptr};   // on device r: per-block call counter
    // local patch 0077: one-shot direct-P2P int8 (q8_0-style) all-reduce for LARGE tensors (needs 0029's peer setup).
    bool                        lp0077_ready  = false;
    bool                        lp0077_moe    = false;  // enabled for MoE models (expert weights / MUL_MAT_ID seen)
    bool                        lp0077_dense  = false;  // enabled for dense models
    bool                        lp0077_int16  = false;
    int                         lp0077_blocks = 20;
    int                         lp0077_mode   = 0;      // 0 linear, 1 sqrt, 2 cube-root, 3 adaptive linear/sqrt (unified INT8)
    int64_t                     lp0077_max    = 0;
    int8_t *                    lp0077_qs[2]   = {nullptr, nullptr};
    void *                      lp0077_d[2]    = {nullptr, nullptr};
    unsigned int *              lp0077_flag[2] = {nullptr, nullptr};
    unsigned int *              lp0077_cnt[2]  = {nullptr, nullptr};
    // local patch 0091: copy-engine transport for 0077 (send = local quantized copy, recv = written by the peer's DMA)
    bool                        lp0091_on     = false;
    bool                        lp0091_packed = false;   // payload and scales share each owned send/recv allocation
    bool                        lp0091_scale16 = false;  // tagged E5M10 block peak for INT8 copy
    // local patch 0165: always reduce in FP32 (no BF16 squeeze, no 0077 int8): the tensor-split vision projector
    bool                        lp165_exact   = false;
    int8_t *                    lp0091_sq[2]  = {nullptr, nullptr};
    void *                      lp0091_sd[2]  = {nullptr, nullptr};
    int8_t *                    lp0091_rq[2]  = {nullptr, nullptr};
    void *                      lp0091_rd[2]  = {nullptr, nullptr};
    cudaEvent_t                 lp0091_ev_copy[2] = {nullptr, nullptr};   // on device r: r's DMA into the peer is done
    cudaEvent_t                 lp0091_ev_done[2] = {nullptr, nullptr};   // on device r: r's combine has read its recv

    ~alexct_p2p_ar();
};

void lp0199_check();
void pascal_allreduce_init(alexct_p2p_ar * c);
bool pascal_allreduce_direct_fp32(const alexct_p2p_ar * c, int64_t ne, bool small);
bool pascal_allreduce_copy_fp32(alexct_p2p_ar * c, struct ggml_tensor ** tensors, int64_t ne);
bool lp0077_arch_on(const alexct_p2p_ar * c);
void lp0029_allreduce(alexct_p2p_ar * c, struct ggml_tensor ** tensors, const int64_t ne);
void lp0077_allreduce(alexct_p2p_ar * c, struct ggml_tensor ** tensors, const int64_t ne);
bool lp0029_rank(alexct_p2p_ar * c, struct ggml_tensor ** tensors, int rank, const int64_t ne);
