// new prompt: rows kept from the last request continue the draft memory.
// Alex_C.T Pascal fork, D5 category "spec". Fragment of common/speculative.cpp: included there at its old position (it uses the definitions above that point), not a standalone header. Moved verbatim; docs/backend/pascal/spec.md.
    void set_prompt_end(llama_seq_id seq_id, llama_pos pos_end) override {
        // a new prompt: rows kept from the last request go in first if they still continue the draft memory
        reader_flush();
        flush(seq_id);
        if (kv_win > 0 && seq_id >= 0 && seq_id < (llama_seq_id) n_seq) {
            kv_win_skip[seq_id] = pos_end - kv_win;
            llama_set_embeddings_nextn_min_pos(this->params.ctx_tgt, seq_id, kv_win_skip[seq_id] - 1); // MTP-KV-WINDOW: the first token pairs with the row before it
            // the cache may still hold anything from an earlier request (prefix reuse, a restored state): check from 0
            kv_win_lo[seq_id]   = 0;
        }
    }

    // drop the oldest positions of the sequences of the last catch-up once their span passes the window plus a quarter
    void kv_win_trim() {
        auto * mem_dft = llama_get_memory(this->params.ctx_dft);
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_end[seq_id] < 0) {
                continue;
            }
            const llama_pos pmax = llama_memory_seq_pos_max(mem_dft, seq_id);
            if (pmax < 0 || pmax - kv_win_lo[seq_id] + 1 <= kv_win + kv_win/4) {
                continue;
            }
            const llama_pos cut = pmax + 1 - kv_win;
            // front removal: the attention and indexer caches drop the cells, the (layer-less) recurrent part keeps
            // its tail; the k-pools of the sequence regroup from its new first position on the next ubatch
            if (!llama_memory_seq_rm(mem_dft, seq_id, -1, cut)) {
                SPC_WRN("draft KV window: seq_rm [0, %d) of seq %d refused, window disabled\n", (int) cut, (int) seq_id);
                kv_win = 0;
                return;
            }
            kv_win_lo[seq_id] = cut;
        }
    }

    // LLAMA_MTP_DRAFT_CTX_FIT: the draft memory had no room for the batch in process(). Level 0 keeps the last half
    // window of every sequence, level 1 keeps only the last position of the sequences in the batch (the cell the next
    // rows continue; the recurrent part refuses a removal of its last position).
    void kv_fit_trim(int lvl) {
        auto * mem_dft = llama_get_memory(this->params.ctx_dft);
        int n_cut = 0;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            const llama_pos pmax = llama_memory_seq_pos_max(mem_dft, seq_id);
            if (pmax < 0) {
                continue;
            }
            llama_pos cut = pmax + 1 - kv_win/2;
            if (lvl > 0) {
                if (i_batch_end[seq_id] < 0) {
                    continue;
                }
                cut = pmax;
            }
            if (cut <= 0 || cut <= kv_win_lo[seq_id]) {
                continue;
            }
            if (llama_memory_seq_rm(mem_dft, seq_id, -1, cut)) {
                kv_win_lo[seq_id] = cut;
                n_cut++;
            }
        }
        SPC_WRN("draft KV window: draft memory full (%u cells), trimmed %d sequences at level %d\n",
                llama_n_ctx(this->params.ctx_dft), n_cut, lvl);
    }

