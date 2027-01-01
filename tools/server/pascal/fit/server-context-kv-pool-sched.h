// --kv-pool-sched: vLLM-style admit / queue / swap of the shared KV pool.
// Alex_C.T Pascal fork, D5 category "fit". Fragment of tools/server/server-context.cpp: included there at its old position (it uses the definitions above that point), not a standalone header. Moved verbatim; docs/backend/pascal/fit.md.
    //
    // --kv-pool-sched: vLLM-style scheduling of the shared KV pool (--kv-unified)
    //
    // Every slot may use the whole pool (n_ctx_slot() is the pool, capped by the trained context). The pool is
    // accounted in cells from the server's own token counts, which is conservative (cells shared between a parent and
    // its children are counted once per slot):
    //  - admission: a request starts only when its prompt fits in the cells the other slots do not hold or still need
    //    (their unprocessed prompt, their next step), keeping --kv-pool-watermark of the pool free; idle slots are
    //    saved to the prompt cache and cleared first; otherwise the request waits in the queue
    //  - preemption: when the running slots need more cells than the pool has, idle slots are cleared first, then the
    //    newest generating slot is swapped out to host RAM (its sequence state, as the prompt cache saves it) and its
    //    cells freed; it resumes, oldest first, when it fits again with the watermark. No slot is ever given cells
    //    outside the pool, and the last running slot is never swapped out.
    //

    int32_t kvp_pool() const {
        return (int32_t) llama_n_ctx(ctx_tgt);
    }

    int32_t kvp_watermark() const {
        return std::max<int32_t>(16, (int32_t) (params_base.kv_pool_watermark * (float) kvp_pool()));
    }

    // cells the slot holds now and cells it still needs before its next token is decoded
    static int32_t kvp_held(const server_slot & slot) {
        return slot.kvp_swapped ? 0 : slot.prompt.n_tokens();
    }

    // get_n_draft_max() bounds a request by *remaining context and output*.
    // Only reserve what a configured drafter can actually emit this step.
    // Count a partially verified draft even if the remaining budget has changed.
    static int32_t kvp_next_batch(const server_slot & slot) {
        const int32_t limit = std::max(0, slot.get_n_draft_max());
        const int32_t draft = PASCAL_ON("KV-POOL-SPEC-RESERVE", true) ? std::min(limit, common_speculative_n_max(slot.spec)) : limit;
        if (draft < limit) {
            PASCAL_FIRED("KV-POOL-SPEC-RESERVE");
        }
        return 1 + std::max<int32_t>(draft, slot.spec_draft.size());
    }

    static int32_t kvp_pending(const server_slot & slot) {
        if (!slot.is_processing() || slot.kvp_swapped || !slot.task) {
            return 0;
        }
        switch (slot.state) {
            case SLOT_STATE_WAIT_OTHER:
            case SLOT_STATE_STARTED:
            case SLOT_STATE_PROCESSING_PROMPT:
                return std::max<int32_t>(0, slot.task->n_tokens() - slot.prompt.n_tokens()) + 1;
            case SLOT_STATE_GENERATING:
                return kvp_next_batch(slot);
            default:
                return 1;
        }
    }

    // cells committed by every slot except `skip` (and the ones in `skip_also`): held, still needed, or swapped out
    int32_t kvp_committed(const server_slot * skip = nullptr, const std::vector<server_slot *> * skip_also = nullptr) const {
        int32_t res = 0;
        for (const auto & slot : slots) {
            if (&slot == skip) {
                continue;
            }
            if (skip_also && std::find(skip_also->begin(), skip_also->end(), &slot) != skip_also->end()) {
                continue;
            }
            res += slot.kvp_swapped ? slot.prompt.n_tokens() + kvp_next_batch(slot) : kvp_held(slot) + kvp_pending(slot);
        }
        return res;
    }

    // cells in use or needed this step by the slots that are not swapped out
    int32_t kvp_in_use() const {
        int32_t res = 0;
        for (const auto & slot : slots) {
            res += kvp_held(slot) + kvp_pending(slot);
        }
        return res;
    }

    // save the least recently used idle slot that holds cells (not `keep`) to the prompt cache and clear it
    bool kvp_purge_idle(const server_slot * keep = nullptr, const std::vector<server_slot *> * keep_also = nullptr) {
        server_slot * lru = nullptr;
        for (auto & slot : slots) {
            if (slot.is_processing() || slot.prompt.n_tokens() == 0 || &slot == keep) {
                continue;
            }
            if (keep_also && std::find(keep_also->begin(), keep_also->end(), &slot) != keep_also->end()) {
                continue;
            }
            if (lru == nullptr || slot.t_last_used < lru->t_last_used) {
                lru = &slot;
            }
        }
        if (lru == nullptr) {
            return false;
        }
        const int32_t n = lru->prompt.n_tokens();
        if (prompt_cache && lru->prompt_save(*prompt_cache)) {
            prompt_cache->update();
        }
        lru->prompt_clear();
        SLT_INF(*lru, "kv-pool: cleared idle slot (%d cells), saved to the prompt cache: %s\n", n, prompt_cache ? "yes" : "no");
        return true;
    }

    // a request may start on `slot` when its prompt fits in the pool; false = it waits in the queue
    std::set<int> kvp_waiting_logged;
    uint64_t      n_kvp_queued    = 0;     // requests that had to wait for cells at least once
    uint64_t      n_kvp_swaps     = 0;     // slots swapped out to host RAM
    bool          kvp_full_logged = false;

    bool kvp_admit(server_slot & slot, const server_task & task, const std::vector<server_slot *> & child_slots) {
        const int32_t pool = kvp_pool();
        const int32_t wm   = kvp_watermark();
        const int32_t need = task.n_tokens() + 1;

        int32_t other = kvp_committed(&slot, &child_slots);
        while (other + need + wm > pool && kvp_purge_idle(&slot, &child_slots)) {
            other = kvp_committed(&slot, &child_slots);
        }
        if (other + need + wm <= pool) {
            if (kvp_waiting_logged.erase(task.id) > 0) {
                SLT_INF(slot, "kv-pool: queued request %d admitted, %d cells for its prompt, %d of %d committed by other slots\n",
                        task.id, need, other, pool);
            }
            return true;
        }

        bool others_active = false;
        for (const auto & s : slots) {
            if (&s != &slot && s.is_processing()) {
                others_active = true;
            }
        }
        if (!others_active) {
            // nothing will free cells by waiting: the per-slot context limit decides (a prompt longer than the pool fails there)
            kvp_waiting_logged.erase(task.id);
            return true;
        }

        if (kvp_waiting_logged.insert(task.id).second) {
            n_kvp_queued++;
            PASCAL_FIRED("KV-POOL-SCHED");
            PASCAL_FIRED_MODE("fit-kv-pool", "auto");
            SRV_INF("kv-pool: request %d queued, its prompt needs %d cells, %d of %d are committed by other slots (watermark %d)\n",
                    task.id, need, other, pool, wm);
        }
        return false;
    }

    bool kvp_swap_out(server_slot & slot) {
        const int64_t t_start = ggml_time_us();
        if (spec) {
            common_speculative_flush(spec.get(), slot.id);
        }
        const size_t n_tgt = llama_state_seq_get_size_ext(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE);
        const size_t n_dft = ctx_dft ? llama_state_seq_get_size_ext(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE) : 0;
        try {
            slot.kvp_state_tgt.resize(n_tgt);
            slot.kvp_state_dft.resize(n_dft);
        } catch (const std::bad_alloc &) {
            slot.kvp_state_tgt.clear();
            slot.kvp_state_dft.clear();
            SLT_WRN(slot, "kv-pool: no host memory for a swap of %.1f MiB\n", (n_tgt + n_dft) / 1048576.0);
            return false;
        }
        if (llama_state_seq_get_data_ext(ctx_tgt, slot.kvp_state_tgt.data(), n_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE) != n_tgt ||
            (ctx_dft && llama_state_seq_get_data_ext(ctx_dft, slot.kvp_state_dft.data(), n_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE) != n_dft)) {
            slot.kvp_state_tgt.clear();
            slot.kvp_state_dft.clear();
            SLT_WRN(slot, "%s", "kv-pool: could not save the slot state, not swapped out\n");
            return false;
        }
        slot.mem.seq_rm(slot.id, -1, -1);
        slot.kvp_swapped = true;
        n_kvp_swaps++;
        PASCAL_FIRED("KV-POOL-SCHED");
        PASCAL_FIRED_MODE("fit-kv-pool", "auto");
        SLT_INF(slot, "kv-pool: swapped out request %d (%d cells, %.1f MiB to host RAM in %.1f ms) to keep the pool within %d cells\n",
                slot.task ? slot.task->id : -1, slot.prompt.n_tokens(), (n_tgt + n_dft) / 1048576.0,
                (ggml_time_us() - t_start) / 1000.0, kvp_pool());
        return true;
    }

    void kvp_swap_in(server_slot & slot) {
        const int64_t t_start = ggml_time_us();
        const size_t n_tgt = slot.kvp_state_tgt.size();
        const size_t n_dft = slot.kvp_state_dft.size();
        const bool ok =
            llama_state_seq_set_data_ext(ctx_tgt, slot.kvp_state_tgt.data(), n_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE) == n_tgt &&
            (n_dft == 0 || (ctx_dft && llama_state_seq_set_data_ext(ctx_dft, slot.kvp_state_dft.data(), n_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE) == n_dft));
        slot.kvp_swapped = false;
        slot.kvp_state_tgt.clear();
        slot.kvp_state_tgt.shrink_to_fit();
        slot.kvp_state_dft.clear();
        slot.kvp_state_dft.shrink_to_fit();
        if (!ok) {
            SLT_ERR(slot, "%s", "kv-pool: restoring the swapped-out state failed\n");
            send_error(slot, "the request was paused to free KV cache and could not be resumed", ERROR_TYPE_SERVER);
            slot.prompt_clear();
            slot.release();
            return;
        }
        SLT_INF(slot, "kv-pool: resumed request %d (%d cells, %.1f MiB from host RAM in %.1f ms)\n",
                slot.task ? slot.task->id : -1, slot.prompt.n_tokens(), (n_tgt + n_dft) / 1048576.0, (ggml_time_us() - t_start) / 1000.0);
    }

    // a generating slot that is between two steps, with no draft in flight, can be swapped out
    static bool kvp_can_swap(const server_slot & slot) {
        return slot.state == SLOT_STATE_GENERATING && !slot.kvp_swapped && slot.task &&
               slot.task->type != SERVER_TASK_TYPE_TTS && slot.task->type != SERVER_TASK_TYPE_REALTIME &&
               !slot.task->is_parent() && !slot.task->is_child() && !slot.audio_stream && !slot.rt &&
               slot.i_batch == -1 && slot.spec_draft.empty() && slot.spec_i_batch.empty();
    }

    // called before the batch of an iteration is built
    void kvp_schedule() {
        if (!ggml_pascal_fit_kv_pool_on() || !params_base.kv_pool_sched || !PASCAL_ON("KV-POOL-SCHED", true)) {
            return;
        }
        const int32_t pool = kvp_pool();
        const int32_t wm   = kvp_watermark();

        // resume swapped-out slots, oldest request first, while they fit with the watermark
        while (true) {
            server_slot * oldest = nullptr;
            for (auto & slot : slots) {
                if (slot.kvp_swapped && (oldest == nullptr || slot.task->id < oldest->task->id)) {
                    oldest = &slot;
                }
            }
            if (oldest == nullptr) {
                break;
            }
            const int32_t need = oldest->prompt.n_tokens() + kvp_next_batch(*oldest);
            int32_t used = kvp_in_use();
            while (used + need + wm > pool && kvp_purge_idle()) {
                used = kvp_in_use();
            }
            bool alone = true;
            for (const auto & slot : slots) {
                if (&slot != oldest && slot.is_processing() && !slot.kvp_swapped) {
                    alone = false;
                }
            }
            if (used + need + wm > pool && !(alone && used + need <= pool)) {
                break; // first in, first out: a younger swapped slot does not overtake it
            }
            kvp_swap_in(*oldest);
        }

        // swap out the newest generating slots while the running slots need more cells than the pool has
        int32_t used = kvp_in_use();
        while (used > pool) {
            if (kvp_purge_idle()) {
                used = kvp_in_use();
                continue;
            }
            int n_running = 0;
            server_slot * victim = nullptr;
            for (auto & slot : slots) {
                if (!slot.is_processing() || slot.kvp_swapped) {
                    continue;
                }
                n_running++;
                if (kvp_can_swap(slot) && (victim == nullptr || slot.task->id > victim->task->id)) {
                    victim = &slot;
                }
            }
            if (victim == nullptr || n_running < 2 || !kvp_swap_out(*victim)) {
                if (!kvp_full_logged) {
                    SRV_WRN("kv-pool: the running slots need %d cells of %d and none can be swapped out\n", used, pool);
                    kvp_full_logged = true;
                }
                break;
            }
            used = kvp_in_use();
        }
        if (used <= pool) {
            kvp_full_logged = false;
        }
    }

