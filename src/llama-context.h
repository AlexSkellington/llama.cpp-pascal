#pragma once

#include "llama.h"
#include "pascal/ubatch/llama-ub-profile.h"
#include "llama-ext.h"
#include "llama-cparams.h"
#include "llama-graph.h"
#include "llama-adapter.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-moe-cache.h"

#include "ggml-cpp.h"
#include "ggml-opt.h"

#include <array>
#include <map>
#include <random> // local patch 0140
#include <vector>
#include <unordered_map> // local patch 0140

struct llama_model;
class llama_batch_allocr;
class llama_moe_cache;

class llama_io_read_i;
class llama_io_write_i;

// "memory" as in abstract memory for the context
struct llama_memory_i;
struct llama_memory_context_i;

// stores copy of the memory in device buffer. used for fast state save/load
struct llama_memory_buffer {
    int n_tensors = 0;
    size_t total_size = 0;

    ggml_backend_buffer_ptr buf;

    ggml_context_ptr ctx;

    std::vector<ggml_tensor *> org;
    std::vector<ggml_tensor *> cpy;
};

using llama_memory_buffers = std::map<ggml_backend_buffer_type_t, llama_memory_buffer>;

struct llama_context {
    // init scheduler and compute buffers, reserve worst-case graphs
    llama_context(
            const llama_model & model,
                  llama_context_params params);

    ~llama_context();

    // reserve a new backend scheduler (if needed)
    // for example, when:
    //   - changing loras
    //   - changing samplers
    //   - changing attention type
    //   - etc.
    void sched_reserve();

    void synchronize();

    const llama_model   & get_model()   const;
    const llama_cparams & get_cparams() const;

    bool uses_kv_rows() const { return kv_rows_active; }

    ggml_backend_sched_t get_sched() const;

    uint32_t n_ctx()     const;
    uint32_t n_ctx_seq() const;
    uint32_t n_batch()   const;
    uint32_t n_ubatch()  const;
    uint32_t n_seq_max() const;

    uint32_t n_threads()       const;
    uint32_t n_threads_batch() const;

    llama_memory_t get_memory() const;

    // return true if the memory was updated
    bool memory_update(bool optimize);

    enum llama_pooling_type pooling_type() const;

    float * get_logits();
    float * get_logits_ith(int32_t i);

    float * get_embeddings();
    float * get_embeddings_ith(int32_t i);
    float * get_embeddings_seq(llama_seq_id seq_id);
    float * get_embeddings_span(int32_t span);

    float * get_embeddings_nextn();
    float * get_embeddings_nextn_ith(int32_t i);

    float * get_embeddings_layer_inp(uint32_t lid);

    ggml_tensor * get_layer_inp_dev() const { return layer_inp_dev; }
    ggml_tensor * get_h_nextn_dev()   const { return h_nextn_dev; }

    llama_token * get_sampled_tokens() const;
    llama_token   get_sampled_token_ith(int32_t idx);

    float * get_sampled_logits_ith(int32_t idx);
    size_t  get_sampled_logits_count(int32_t idx);

    float * get_sampled_probs_ith(int32_t idx);
    size_t  get_sampled_probs_count(int32_t idx);

    const llama_token * get_sampled_candidates_ith(int32_t idx);
    size_t get_sampled_candidates_count(int32_t idx);

    bool get_causal_attn() const;

    void attach_threadpool(
            ggml_threadpool_t threadpool,
            ggml_threadpool_t threadpool_batch);

    void detach_threadpool();

    void set_n_threads(int32_t n_threads, int32_t n_threads_batch);

    void set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data);

    void set_embeddings (bool value);
    void set_embeddings_nextn(bool value, bool masked);
    void set_embeddings_layer_inp(uint32_t lid, bool enable);
    void set_embeddings_layer_inp_dev(bool value);
    bool set_embeddings_layer_inp_attn(bool value);

    // whether decode accepts entries whose embd is a row of ctx_other's layer input device buffer
    bool supports_embd_row() const;

    // h_nextn device buffer, see llama_set_embeddings_nextn_dev()
    bool set_embeddings_nextn_dev(bool value);
    bool get_h_nextn_rows(int64_t row0, int64_t n_rows, float * out);
    bool set_h_nextn_rows(int64_t row0, int64_t n_rows, const float * data);
    void set_embeddings_nextn_min_pos(llama_seq_id seq_id, llama_pos pos_min); // MTP-KV-WINDOW
    bool nextn_rows_unused(const llama_ubatch & ubatch) const;                 // MTP-KV-WINDOW

    // 0239: see llama_set_nextn_reader()
    void    set_nextn_reader(llama_nextn_reader reader, void * user_data);
    int64_t get_nextn_reader_rows() const { return nextn_reader_rows; }
    bool    get_nextn_rows_dev()    const { return nextn_rows_dev; }
    void    nextn_reader_flush();

    // 0239: see llama_nextn_keep_row(), llama_nextn_get_row_async()
    bool nextn_keep_row(int64_t row_src, int64_t row_dst);
    bool nextn_get_row_async(int64_t row, float * dst, bool & pending);

    // state rows read from the h_nextn device buffer of ctx_src, see llama_set_ctx_state_src()
    bool set_ctx_state_src(llama_context * ctx_src);
    bool supports_state_row() const;
    void set_nextn_layer_offset(int32_t offset);
    void set_causal_attn(bool value);

    void set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales);

    bool adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales);

    bool set_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end);

    // process a single ubatch with a specific graph type
    // if memory_context is provided, it will be applied first to the context's memory
    // ret contains the status of the graph computation
    // returns nullptr only if ret != GGML_STATUS_SUCCESS
    llm_graph_result * process_ubatch(
                const llama_ubatch & ubatch,
                    llm_graph_type   gtype,
            llama_memory_context_i * mctx,
                       ggml_status & ret);

    int encode(const llama_batch_ext & batch_inp);
    int decode(const llama_batch_ext & batch_inp);

    // compat version
    int encode(const llama_batch & batch_inp);
    int decode(const llama_batch & batch_inp);

    //
    // state save/load
    //

    size_t state_get_size();
    size_t state_get_data(      uint8_t * dst, size_t size);
    size_t state_set_data(const uint8_t * src, size_t size);

    size_t state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags);

    size_t state_seq_get_data(llama_seq_id seq_id,       uint8_t * dst, size_t size, llama_state_seq_flags flags);
    size_t state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags);

    // 0092: see llama_state_seq_get_data_async(). check_n: number of this save for LLAMA_CKPT_CHECK, -1 = off
    size_t state_seq_get_data_async(llama_seq_id seq_id, uint8_t * dst, size_t size, llama_state_seq_flags flags, int check_n, bool & pending);
    void   state_async_backends(std::vector<ggml_backend_t> & res) const;

    bool state_load_file(
            const char * filepath,
           llama_token * tokens_out,
                size_t   n_token_capacity,
                size_t * n_token_count_out);

    bool state_save_file(
            const char * filepath,
     const llama_token * tokens,
                size_t   n_token_count);

    size_t state_seq_load_file(
          llama_seq_id   seq_id,
            const char * filepath,
           llama_token * tokens_out,
                size_t   n_token_capacity,
                size_t * n_token_count_out);

    size_t state_seq_save_file(
          llama_seq_id   seq_id,
            const char * filepath,
     const llama_token * tokens,
                size_t   n_token_count);

    //
    // perf
    //

    llama_perf_context_data perf_get_data() const;
    void perf_reset();

    llama_memory_breakdown memory_breakdown() const;

    // bytes on dev that the 0085 per-shape schedulers created on the first decode of a shape (not reserved at load) can
    // take at this context size, for decode batches of 1..N tokens (N = the most lazy slots); 0 when there are none
    size_t lazy_slots_size(ggml_backend_dev_t dev, int32_t * n_slots);

    void kv_layout(bool * kv_unified, uint32_t * n_ctx_seq, uint32_t * lp0198_kv) const {
        if (kv_unified) { *kv_unified = cparams.kv_unified; }
        if (n_ctx_seq)  { *n_ctx_seq  = cparams.n_ctx_seq; }
        if (lp0198_kv)  { *lp0198_kv  = lp87_kv; }
    }

    llama_test_moe_cache_borrow_info moe_cache_borrow_info(ggml_backend_dev_t dev) const;

    size_t moe_cache_borrow_size(ggml_backend_dev_t dev) const;

    // whether this context allows sched_shared_parent, as the parent or as the child
    bool sched_shareable() const;

    //
    // training
    //

    void opt_init(struct llama_model * model, struct llama_opt_params lopt_params);

    // TODO: more flexible combinations of logical/physical batch size and context size
    void opt_epoch(
            ggml_opt_dataset_t      dataset,
            ggml_opt_result_t       result_train,
            ggml_opt_result_t       result_eval,
            int64_t                 idata_split,
            ggml_opt_epoch_callback callback_train,
            ggml_opt_epoch_callback callback_eval);

    void opt_epoch_iter(
            ggml_opt_dataset_t               dataset,
            ggml_opt_result_t                result,
            const std::vector<llama_token> & tokens,
            const std::vector<llama_token> & labels_sparse,
            llama_batch_ext                & batch,
            ggml_opt_epoch_callback          callback,
            bool                             train,
            int64_t                          idata_in_loop,
            int64_t                          ndata_in_loop,
            int64_t                          t_loop_start);

private:
    //
    // output
    //

    // Make sure enough space is available for outputs.
    // Returns max number of outputs for which space was reserved.
    uint32_t output_reserve(int32_t n_outputs);

    void output_reorder();

    // copy t_embd_span rows to embd_span, see llama_ubatch_get_spans()
    void output_embd_spans(const llama_ubatch & ubatch, ggml_tensor * t_embd_span);

    // map the output row index `i` to batch index
    int64_t output_resolve_row(int32_t i) const;

    // async-copy enabled layer-input tensors (per cparams.output_layer_inp)
    // from backend into host-side embd_layer_inp buffers
    bool extract_layer_inputs(const llm_graph_result * res, size_t token_offset, size_t n_tokens);

    // (re)allocate the device buffer for cparams.embeddings_layer_inp_dev
    void layer_inp_dev_alloc();

    // (re)allocate the device buffer for cparams.embeddings_nextn_dev, false if it does not fit
    bool h_nextn_dev_alloc();

    ggml_backend_t backend_from_dev(ggml_backend_dev_t dev) const;

    //
    // graph
    //

public:
    uint32_t graph_max_nodes() const;

    // can reuse the llm_graph_result instance of the context (for example to update a memory module)
    llm_graph_result * get_gf_res_reserve() const;

    // returns the result of ggml_backend_sched_graph_compute_async execution
    ggml_status graph_compute(ggml_cgraph * gf, bool batched);

    ggml_backend_t lane_meta_backend() const; // 0170: the meta backend of the active lane, nullptr without tensor split

    // reserve a graph with a dummy ubatch of the specified size
    ggml_cgraph * graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only = false, size_t * sizes = nullptr, bool prompt_only = false);

    // graph_reserve() for a prompt ubatch. A model can build a prompt-only ubatch without K/V row lists, that graph needs
    // other buffers, so with the switch for it both graphs are reserved (sizes: the larger of the two)
    ggml_cgraph * graph_reserve_prompt(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only = false, size_t * sizes = nullptr);

    bool set_sampler(llama_seq_id seq_id, llama_sampler * sampler);

private:
    llm_graph_result * get_gf_res_prev();

    llm_graph_params graph_params(
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype) const;

    llm_graph_cb graph_get_cb() const;

    // parameters defining the backend scheduler instance
    struct sched_params {
        size_t max_nodes  = 0;
        bool   parallel   = false;
        bool   op_offload = false;

        // a scheduler grows to fit larger graphs, max_nodes only sizes a new one
        bool can_reuse(const sched_params & other) const {
            return parallel   == other.parallel
                && op_offload == other.op_offload;
        }
    };

    // create a new backend scheduler with the given parameters, unless the current one can be reused
    void sched_new(const sched_params & params);

    // local patch 0090: reserve the compute buffers of the active scheduler lane
    void sched_reserve_lane();

    // local patch 0175 (adaptive ubatch): measure, for each ubatch above n_ubatch_res, the largest KV length whose graph
    // fits in the compute buffers reserved for n_ubatch_res at the full context
    void ub_table_build();
    // --kv-unified on an indexer model: reserve the full ubatch at n_kv_floor (one sequence's share of the pool)
    bool kvu_floor_reserve(bool split_only, size_t * sizes);
    void cache_only_reserve(uint32_t n_tokens, uint32_t n_seqs, const llama_memory_context_i * mctx);   // 0236

    // local patch 0090: make a scheduler lane the active one (sched, sched_params_cur, gf_res_prev, backend_ptrs)
    void lane_switch(int lane);

    // reserve a small ubatch graph on a new scheduler, returns the compute buffer size it needs on each device that can lend it to the MoE cache
    std::vector<std::pair<ggml_backend_t, size_t>> moe_cache_borrow_reserve(const llama_memory_context_i * mctx);

    // ctx_parent if the scheduler can allocate its graphs in the compute buffers of the parent, see ggml_backend_sched_new_child
    llama_context * sched_shared_parent() const;

    // wait until the parent and the other children, which share the compute buffers, are done with them
    void sched_sync_family();

    // ggml_backend_sched copy callback, copies only the experts used by MUL_MAT_ID and updates the MoE cache
    static bool sched_copy_experts(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, void * user_data);

    // ggml_backend_sched realloc callback, counts and traces the graph reallocations of this context
    static void sched_graph_realloc(ggml_backend_sched_t sched, ggml_cgraph * gf, bool backend_ids_changed, bool graph_size_changed, void * user_data);

    // disable auto fused ops (Flash Attention, Gated Delta Net) whose op lands on a device
    // that differs from the layer it belongs to (usually due to missing backend support)
    // returns true if auto flash attention was resolved to disabled
    bool resolve_fused_ops(const llama_memory_context_i * mctx, uint32_t n_seqs);

    // build the graph of a dummy ubatch of the specified size, without passing it to the scheduler
    ggml_cgraph * graph_build_reserve(uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool prompt_only = false);

    // use the requested activation type (BF16) if the model, its devices and every op of the reserve graphs support it, else F32
    void resolve_act_type(const llama_memory_context_i * mctx, uint32_t n_seqs);

    // TODO: read/write lora adapters and cvec
    size_t state_write_data(llama_io_write_i & io);
    size_t state_read_data (llama_io_read_i  & io);

    size_t state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags);
    size_t state_seq_read_data (llama_io_read_i  & io, llama_seq_id seq_id, llama_state_seq_flags flags);

    //
    // members
    //

    const llama_model & model;

    llama_cparams cparams;
    bool kv_rows_active = false;

    llama_adapter_cvec_ptr  cvec;
    llama_adapter_loras_ptr loras;

    llama_cross cross; // TODO: tmp for handling cross-attention - need something better probably

    llama_memory_ptr memory;
    llama_memory_params params_mem = {}; // kept to recreate the memory if auto flash attention resolves to disabled
    llama_moe_cache_ptr moe_cache;

    // decode output (2-dimensional array: [n_outputs][n_vocab])
    buffer_view<float> logits = {nullptr, 0};

    // local patch 0066: GPU top-K candidates + lazy full-logits fetch (tensor split)
    struct lp66_state {
        bool pending = false;                     // full rows of the last decode not copied yet
        bool lazy = false;                        // local patch 0140: ids/vals/dev_min not merged on the host yet (lp66_fetch)
        ggml_backend_t be = nullptr;              // meta backend that holds t
        ggml_tensor * t = nullptr;                // logits tensor of the last decode
        int64_t n_out = 0;
        std::vector<int64_t> phys;                // logical row -> row in t
        std::vector<std::vector<int32_t>> ids;    // per logical row, merged, logit-descending
        std::vector<std::vector<float>> vals;
        std::vector<std::vector<float>> dev_min;  // per row: per device smallest returned logit (+inf if its list was complete)
        std::vector<uint8_t> full;                // per row: full logits materialized
        std::vector<ggml_gallocr_t> galloc;       // per device mini-graph allocators
        std::vector<int32_t> out_ids; std::vector<float> out_vals;  // last getter result
    } lp66;
    bool lp66_compute(ggml_backend_t be, ggml_tensor * t, int64_t n_out);
    void lp66_materialize();
    void lp66_flush(); // local patch 0141

    // local patch 0140: target sampling on the devices (tensor split)
    struct lp140_state {
        bool     valid = false;          // the device lists of the last decode are resident
        bool     materialized = false;   // the host fetched the full logits of the last decode
        uint64_t epoch = 0;
        bool     building = false;       // lists of a multi-ubatch decode partly written
        ggml_backend_t b0 = nullptr;     // device 0 (runs the sampling kernel)
        int k0 = 0, k1 = 0, off0 = 0, off1 = 0;
        bool single = false;             // local patch 0164: one device holds the whole row (k1 = 0)
        bool trunc0 = false, trunc1 = false;
        int64_t n_out = 0, cap_rows = 0;
        std::vector<int64_t> phys;       // logical output row -> row in the lists (output_reorder swaps it)
        ggml_context * lctx[2] = {}; ggml_backend_buffer_t lbuf[2] = {};
        ggml_tensor * lv[2] = {}; ggml_tensor * li[2] = {};      // device j's lists [k_j per row]
        ggml_tensor * rv = nullptr; ggml_tensor * ri = nullptr;  // copy of device 1's lists on device 0
        ggml_gallocr_t galloc[2] = {};
        std::vector<ggml_context *> pending;                     // mini-graph contexts of the last decode
        std::vector<llama_token> cand_ids; std::vector<float> cand_vals;
        ggml_context * ioctx = nullptr; ggml_backend_buffer_t iobuf = nullptr;
        ggml_tensor * ti = nullptr; ggml_tensor * toi = nullptr; ggml_tensor * tmap = nullptr;   // packed inputs, outputs, draft id map
        bool reduced = false, map_set = false;   // reduced draft head (local patch 0135) lists
        size_t cap_i = 0, cap_oi = 0;
        std::vector<int32_t> hi; std::vector<float> hf; std::vector<double> hd; std::vector<int32_t> hoi;
        ggml_tensor * rsb[2] = {}; ggml_tensor * rrs = nullptr;  // row statistics (max, sum exp) per device, device 1's on 0
        ggml_backend_t pb[2] = {}; void * pdata[2] = {}; ggml_backend_buffer_t pbuf[2] = {}; int64_t pnv[2] = {};
        bool parts_valid = false;                                // the logits of the decode are still on the devices
        uint64_t big_epoch = 0; int64_t cap_big = 0; int kb0 = 0, kb1 = 0;                // wide lists (open chains)
        uint64_t stats_epoch = 0;                                // row statistics computed for this decode
        ggml_context * bctx[2] = {}; ggml_backend_buffer_t bbuf[2] = {};
        ggml_tensor * lvb[2] = {}; ggml_tensor * lib[2] = {}; ggml_tensor * rvb = nullptr; ggml_tensor * rib = nullptr;
        int64_t cap_x = 0;                                       // gathered extra tokens
        ggml_context * xctx[2] = {}; ggml_backend_buffer_t xbuf[2] = {};
        ggml_tensor * xr[2] = {}; ggml_tensor * xi[2] = {}; ggml_tensor * xo[2] = {}; ggml_tensor * rxo = nullptr;
        std::unordered_map<int64_t, std::vector<llama_token>> bans;   // logical row -> banned ids (local patch 0053 controls)
        // local patch 0143: verify request of the next lp140_run (rejection sampler inputs) and where its results go
        const int32_t * v_draft = nullptr; int32_t v_n = 0, v_qk = 0; const int32_t * v_qid = nullptr;
        const float * v_qp = nullptr; const float * v_u = nullptr; std::vector<int32_t> * v_res = nullptr;
    } lp140;
    bool lp164_dbg_done = false;   // local patch 0164 debug
    struct lp140_cache {   // rows of one verify, prepared in one launch
        llama_sampler * chain = nullptr;
        uint64_t epoch = 0;
        bool has_dist = false;
        std::mt19937 rng0;
        std::vector<int32_t> idxs;
        std::vector<llama_devs_row> rows;
        std::vector<std::vector<int32_t>> pen_ids, pen_cnt;
        std::vector<int32_t> ver;          // local patch 0143: per row decision, draws before, draws after, residual token
        int32_t last_served = -1;          // the prepared row lp140_sample_ith handed out last
    } lp140c;
    bool lp140_lists(ggml_backend_t be, ggml_tensor * t, int64_t n_out, int64_t row_off, int64_t n_total);
    bool lp140_topk_into(int j, ggml_backend_t b, void * pdata, ggml_backend_buffer_t pbuf, int64_t nv, int64_t n_out,
                         int k, ggml_tensor * lv, ggml_tensor * li, int64_t row_off);
    void lp140_copy10(ggml_backend_t b1, ggml_backend_t b0, ggml_tensor * t1, ggml_tensor * t0, int64_t e0, int64_t n);
    bool lp140_big();
    bool lp140_stats();
    void lp140_apply_bans_host(int64_t lr);
    void lp140_fetch_rows(int64_t r0, int64_t n, std::vector<float> & v0, std::vector<int32_t> & i0,
                          std::vector<float> & v1, std::vector<int32_t> & i1);
    void lp66_fetch();
    int32_t lp140_run(llama_sampler * chain, const int32_t * idxs, int32_t n_rows, const llama_token * prefix, int32_t draw0,
                      const llama_token * dis, int32_t n_dis, llama_devs_row * out,
                      std::vector<std::vector<int32_t>> * pen_ids, std::vector<std::vector<int32_t>> * pen_cnt);
public:
    int32_t lp66_topk_ith(int32_t i, int32_t k, const int32_t ** ids, const float ** vals);
    void    lp140_prepare(llama_sampler * chain, const int32_t * idxs, int32_t n_rows, const llama_token * prefix);
    bool lp140_backend_samplers() const { return !sampling.samplers.empty(); }
    bool lp140_ready() const { return lp140.valid && !lp140.materialized; }
    int32_t lp140_sample_ith(llama_sampler * chain, int32_t idx, const llama_token * dis, int32_t n_dis, llama_devs_row * out);
    int32_t lp140_candidates(int32_t i, const llama_token ** ids, const float ** vals);
    void    lp140_set_bans(int32_t idx, const llama_token * ids, int32_t n);
    void    lp140_prepare_verify(llama_sampler * chain, const int32_t * idxs, int32_t n_rows, const llama_token * draft,
                                 int32_t n_draft, const llama_token * qid, const float * qp, int32_t qk, const float * u);
    int32_t lp140_verify_row(int32_t idx, int32_t * decision, int32_t * draws_before, int32_t * draws_after, llama_token * resid);
    int32_t lp140_token_probs(int32_t idx, int32_t n_top, llama_token tok, llama_token_data * out);
    bool        lp137_init();                 // local patch 0137
    llama_token lp137_token(llama_token id);
    llama_token lp137_row_token(int32_t row);
    bool        lp137_sample(struct ggml_tensor * t_logits, struct ggml_tensor * t_h); // stage B
    void        lp137_set_step(int step, float u);
    bool        lp137_feed(llama_token row, const float * h, int32_t n_embd);
    bool        lp137_results(int32_t n, int32_t * rows, int32_t * ids, float * p, int32_t k);
    struct {
        std::vector<ggml_gallocr_t>        galloc;
        std::vector<struct ggml_context *> ctx;
        std::vector<ggml_backend_buffer_t> buf;
        std::vector<struct ggml_tensor *>  rv, ri, orow, oids, op;
        std::vector<struct ggml_context *> pending; // per-step graph contexts, freed after the round's sync
        bool failed = false;
    } lp137b;

    // LLAMA_MTP_STEP_TIMING=1: per-phase wall time of the decodes of an MTP context, with a device sync at each phase
    // boundary (only when on). Bucket 0 = chained draft steps (lp137_step > 0), bucket 1 = other decodes (catch-up)
    enum { MTP_TM_PREP, MTP_TM_BUILD, MTP_TM_INPUTS, MTP_TM_LAUNCH, MTP_TM_GPU, MTP_TM_PICK, MTP_TM_POST, MTP_TM_N };
    struct {
        int64_t us[2][MTP_TM_N] = {};
        int64_t n_dec[2]     = {};
        int64_t n_tok[2]     = {};
        int64_t n_rebuild[2] = {};
        int64_t last = 0;
        int     b    = -1; // bucket of the decode in flight, -1 = not timing
    } mtp_tm;
    void mtp_tm_mark(int phase, bool sync);
    int32_t mtp_tm_get(int64_t * out, int32_t n, bool reset);
private:

    // embeddings output (2-dimensional array: [n_outputs][n_embd])
    // populated only when pooling_type == LLAMA_POOLING_TYPE_NONE
    buffer_view<float> embd = {nullptr, 0};

    // hidden state required by the nextn layers (2-dimensional array: [n_outputs][n_embd])
    // populated only when cparams.embeddings_nextn is enabled and the model graph
    // sets llm_graph_result::t_h_nextn
    buffer_view<float> embd_nextn = {nullptr, 0};

    // host buffers for output layer input embeddings, per layer
    // populated when cparams.output_layer_inp[il] is true
    std::vector<buffer_view<float>> embd_layer_inp;
    std::vector<int32_t> embd_batch_idxs; // extracted index -> original batch index

    struct sampling_info {
        // !samplers.empty() to check if any samplers are active
        std::map<llama_seq_id, llama_sampler *> samplers;

        buffer_view<float>       logits     = {nullptr, 0};
        buffer_view<llama_token> sampled    = {nullptr, 0};
        buffer_view<float>       probs      = {nullptr, 0};
        buffer_view<llama_token> candidates = {nullptr, 0};

        std::vector<uint32_t> logits_count;
        std::vector<uint32_t> probs_count;
        std::vector<uint32_t> candidates_count;

        // optimization
        std::vector<llama_token> token_ids_full_vocab;
    };

    sampling_info sampling;

    // sequence embeddings output (map of [n_embd] vectors)
    // populated only when pooling_type != LLAMA_POOLING_TYPE_NONE
    std::map<llama_seq_id, std::vector<float>> embd_seq;

    // span embeddings output, see llama_get_embeddings_pool_span()
    std::map<int32_t, std::vector<float>> embd_span;

    // reuse the batch_allocr to avoid unnecessary memory allocations
    std::unique_ptr<llama_batch_allocr> balloc;

    uint32_t n_input_tensors = 0; // number of tensors marked as input during the last graph reserve
    uint32_t n_outputs = 0; // number of actually-used outputs in the current ubatch or last logical batch

    std::vector<int32_t> output_ids; // map batch token positions to ids of the logits and embd buffers

    struct swap_info {
        uint32_t i0;
        uint32_t i1;
    };

    std::vector<swap_info> output_swaps;

    ggml_backend_sched_ptr sched;

    // the context passed as llama_context_params::ctx_other, e.g. the target of a draft context, it must outlive this context
    llama_context * ctx_parent = nullptr;

    // the scheduler is a child of the scheduler of ctx_parent and allocates its graphs in the compute buffers of the parent
    bool sched_child = false;

    // the contexts whose scheduler is a child of the scheduler of this context
    std::vector<llama_context *> ctx_children;

    sched_params sched_params_cur;

    bool sched_need_reserve = true;

    void split_ladder_probe(const llama_context_params & params);   // placement ladder (see llama-context.cpp)
    // the last result of resolve_act_type(), it is logged again only when it changes
    std::string act_type_msg;

    // whether the reserve graph has a logits tensor, set in sched_reserve()
    // true until then, because the first output_reserve() runs before any graph is reserved
    bool graph_has_logits = true;

    // state of sched_copy_experts, reset before each graph compute
    struct copy_experts_info {
        const ggml_tensor *  ids = nullptr;
        std::vector<int32_t> ids_data;
        std::vector<bool>    used;

        void reset() {
            ids = nullptr;
            ids_data.clear();
            used.clear();
        }
    };

    copy_experts_info copy_experts;

    // graph reallocations during inference where the backend assignments did not change, split by whether the
    // graph size is the same as the previously scheduled one (unexpected) or different
    int32_t n_reallocs_same = 0;
    int32_t n_reallocs_diff = 0;

    ggml_backend_t backend_cpu = nullptr;
    std::vector<ggml_backend_ptr> backends;

    // training
    ggml_opt_context_t opt_ctx = nullptr;

    ggml_threadpool_t threadpool       = nullptr;
    ggml_threadpool_t threadpool_batch = nullptr;

    ggml_abort_callback abort_callback      = nullptr;
    void *              abort_callback_data = nullptr;

    std::vector<std::pair<ggml_backend_t, ggml_backend_set_n_threads_t>> set_n_threads_fns;

    // pointers and buffer types used for the compute buffer of each backend
    std::vector<ggml_backend_t>             backend_ptrs;
    std::vector<ggml_backend_buffer_type_t> backend_buft;
    std::vector<size_t>                     backend_buf_exp_size; // expected buffer sizes

    // local patch 0175: (ubatch, largest n_kv bound it fits at; UINT32_MAX = any), ascending; empty = adaptive ubatch off
    std::vector<llama_ub_speed_row> ub_speed_rows;
    std::vector<std::pair<uint32_t, uint32_t>> ub_table;
    std::vector<std::pair<uint32_t, uint32_t>> ub_table1;    // 0175c: batches of one sequence in a non-unified cache
    std::vector<size_t>                        ub_ref_size;  // the reserved compute buffer of each backend
    uint32_t                                   ub_n_outputs = 0; // outputs per batch the table was measured with

    // Separate arenas give batches with and without outputs distinct CUDA graph cache keys.
    std::array<llm_graph_result_ptr, 2> gf_res_prev;
    llm_graph_result_ptr gf_res_reserve;

    llm_graph_result * gf_res_prev_active = nullptr;

    // local patch 0090 (PR Piggidragon#17): lanes (split_overlap, split mode tensor). Consecutive large ubatches
    // alternate between two schedulers whose meta backends compute on their own streams, so that the AllReduce of
    // one ubatch overlaps with the compute of the other. Each lane has its own compute buffers. The inactive lane
    // keeps its state here; outside of decode() lane 0 is always the active one.
    struct sched_lane {
        ggml_backend_sched_ptr              sched;
        sched_params                        params_cur;
        std::array<llm_graph_result_ptr, 2> gf_res_prev;
        llm_graph_result *                  gf_res_prev_active = nullptr;
        std::vector<ggml_backend_t>         backend_ptrs;
    };
    sched_lane       lane_other;
    int              lane_active = 0;
    int              lane_next   = 1;      // the lane of the next large ubatch
    bool             lanes       = false;
    const uint32_t   lanes_min_tokens = 64; // smaller ubatches stay on lane 0
    ggml_backend_ptr backend_lane1;         // the meta backend of lane 1

    // local patch 0085: per-shape schedulers for the MTP draft context
    struct lp85_slot {
        uint32_t n_tokens  = 0;
        uint32_t n_outputs = 0;
        int      lp137     = 0; // local patch 0137: 0 = plain, 1/2 = odd/even step of a chained draft round
        int      gtype     = -1; // graph type of the slot (MTP draft or, with LLAMA_LP0085_MAIN, short main-decoder batches)
        int      lane      = 0;  // local patch 0185c: the 0090 lane whose backends the slot's scheduler holds
        uint32_t cap       = 0;  // local patch 0187: batch size the slot was reserved for at load (0 = lazy slot)
        std::vector<size_t> rsize;   // local patch 0187: per backend, the reserved compute buffer size
        bool     shared    = false;  // local patch 0188: reserved in the shared arena (lp88_arena)
        uint64_t last_used = 0;
        ggml_backend_sched_ptr            sched;
        std::unique_ptr<llm_graph_result> gf_res;
        llm_graph_result *                alloced = nullptr; // graph result whose allocation is live in this slot's scheduler
    };
    // local patch 0188: the compute buffers that all reserved decode slots (0187) share; declared before lp85_pool so that
    // it is destroyed after the slot schedulers that borrow its buffers
    ggml_gallocr_ptr       lp88_arena;
    std::vector<lp85_slot> lp85_pool;
    uint64_t               lp85_tick = 0;
    ggml_backend_sched_t   sched_active = nullptr; // scheduler of the most recent ubatch (nullptr = main)
    ggml_backend_sched_t   sched_cur() const { return sched_active ? sched_active : sched.get(); }
    void                   lp85_invalidate();

    // local patch 0187: the 0085 slots of short main-decoder batches (LLAMA_LP0085_MAIN) are created and reserved at load,
    // each for one batch size at the full context and inside a fixed budget, so decoding never allocates or grows one
    bool                   lp87_on = false;  // slots were reserved at load: no lazy slot for main-decoder shapes
    int                    lp87_n  = 0;      // number of reserved slots (0 with lp87_on = the shapes run on the main scheduler)
    uint32_t               lp87_kv = 0;      // local patch 0198: KV length the slots were reserved for (0 = the full context)
    std::vector<size_t>    lp87_exp_size;    // per backend: total of the reserved slots (also the model.no_alloc() sizing)
    std::vector<size_t>    lp87_short;       // local patch 0187f: per backend, the part of the full reservation not reserved
    int                    lp87_missing = 0; // local patch 0187f: slots of the ladder not reserved (built on demand)
    bool                   lp87_init_done = false; // local patch 0187f: the first reservation of this context ran
    void                   lp87_reserve();
    ggml_cgraph * lp87_build(ggml_backend_sched_t s, uint32_t n_batch, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx);
    ggml_cgraph *          lp87_graph(ggml_backend_sched_t s, uint32_t n_tokens, const llama_memory_context_i * mctx, size_t * sizes,
                                      ggml_gallocr_t arena = nullptr);
    // local patch 0187e: reserve compute buffers after checking the smallest GPU of a tensor split
    static bool            lp87e_reserve(ggml_backend_sched_t s, ggml_cgraph * gf, uint32_t n_ctx);

public:
    // local patch 0206: see llama_fit_unallocated_bytes
    size_t fit_unallocated() const;
    // local patch 0205: see llama_probe_depth
    bool     probe_depth(uint32_t n_kv_cap, uint32_t n_tokens, const ggml_backend_dev_t * devs = nullptr, size_t n_devs = 0, int64_t * scratch_delta = nullptr);
    uint32_t probe_depth_ubatch() const;
    uint32_t probe_depth_kv(uint32_t n_ctx) const;
private:

    // host buffer for the model output (logits and embeddings)
    ggml_backend_buffer_ptr buf_output;

    // device buffer with enabled layer inputs, [n_layer_inp*n_embd, n_batch], row = batch index
    ggml_context_ptr        ctx_layer_inp_dev;
    ggml_backend_buffer_ptr buf_layer_inp_dev;
    ggml_tensor *           layer_inp_dev = nullptr;
    ggml_backend_dev_t      layer_inp_dev_dev = nullptr;
    ggml_backend_t          layer_inp_backend = nullptr;

    // ordering with the reader context (no host sync):
    //   written - recorded by this context after the batch, waited on by the reader
    //   read    - recorded by the reader after it consumed the rows, waited on by this context
    ggml_backend_event_ptr ev_layer_inp_written;
    ggml_backend_event_ptr ev_layer_inp_read;
    bool ev_layer_inp_read_recorded = false;

    // device buffer with the h_nextn rows, F32 [n_embd_nextn, n_batch + n_seq_max]:
    // row r < n_batch is the token at batch index r of the last decode, row n_batch + s is set by the host for seq s
    // ordered with the reader context like the layer input buffer
    std::vector<llama_pos> nextn_min_pos; // MTP-KV-WINDOW: [seq] h_nextn rows below this position are not needed

    // 0239: the ubatch whose rows the reader has not got yet
    struct nextn_open_ubatch {
        std::vector<llama_token>  tokens;
        std::vector<llama_pos>    pos;
        std::vector<llama_seq_id> seq_id;
        int64_t row0  = 0;
        int     ev    = 0;
        bool    valid = false;
    };

    bool nextn_reader_takes(const llama_ubatch & ubatch) const;
    void nextn_reads_synchronize(); // the host waits for all reads of the rows
    void nextn_reader_run(const nextn_open_ubatch & ub);

    llama_nextn_reader     nextn_reader      = nullptr;
    void *                 nextn_reader_ud   = nullptr;
    int64_t                nextn_reader_rows = 0;
    bool                   nextn_rows_dev    = false; // the rows of the last decode are on the device only
    nextn_open_ubatch      nextn_open;
    ggml_backend_event_ptr ev_nextn_ub[2];          // recorded after an ubatch, on the queue of its lane
    ggml_backend_event_t   ev_nextn_src = nullptr;  // set while the reader runs: its rows are complete after this event

    ggml_context_ptr        ctx_h_nextn_dev;
    ggml_backend_buffer_ptr buf_h_nextn_dev;
    ggml_tensor *           h_nextn_dev = nullptr;
    ggml_backend_dev_t      h_nextn_dev_dev = nullptr;
    ggml_backend_t          h_nextn_backend = nullptr;
    ggml_backend_event_ptr  ev_h_nextn_written;
    ggml_backend_event_ptr  ev_h_nextn_read;
    bool ev_h_nextn_written_recorded = false;
    bool ev_h_nextn_read_recorded    = false;

    // 0239: ev_h_nextn_read covers the rows [nextn_read_r0, nextn_read_r1), the event before it everything older
    ggml_backend_event_ptr  ev_h_nextn_read_prev;
    bool    ev_h_nextn_read_prev_recorded = false;
    int64_t nextn_read_r0 = 0;
    int64_t nextn_read_r1 = INT64_MAX;

    ggml_backend_t nextn_reader_backend() const; // on the reader: the queue that reads the source rows, nullptr = wait on the host

    // keep copies of the per-sequence memory on the device
    std::map<llama_seq_id, llama_memory_buffers> mem_storage;

    bool has_evaluated_once = false;

    // env: LLAMA_GRAPH_REUSE_DISABLE
    bool graph_reuse_disable = false;

    // true after the prism.hadamard coverage check passes on a reserved graph
    bool hadamard_verified = false;

    // perf
    mutable int64_t t_start_us  = 0;
    mutable int64_t t_load_us   = 0;
    mutable int64_t t_p_eval_us = 0;
    mutable int64_t t_eval_us   = 0;

    mutable int64_t t_compute_start_us = 0;
    mutable int64_t n_queued_tokens    = 0;

    mutable int32_t n_p_eval = 0; // number of tokens in eval calls for the prompt (with batch size > 1)
    mutable int32_t n_eval   = 0; // number of eval calls

    mutable int32_t n_reused = 0; // number of times the previous graph was reused
};
