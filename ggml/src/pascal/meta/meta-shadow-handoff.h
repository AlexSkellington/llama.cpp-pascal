// 0185: shadow container handed to the next graph generation.
// Alex_C.T Pascal fork, D5 category "meta". Fragment of ggml/src/ggml-backend-meta.cpp: included there at its old position (it uses the definitions above that point), not a standalone header. Moved verbatim; docs/backend/pascal/meta.md.
    ggml_backend_meta_simple_tensor_container * find_graph_stc(uint64_t uid) {
        for (size_t i = 0; i < stc_graphs.size(); i++) {
            if (stc_graphs[i].first == uid) {
                // move to the back: eviction takes from the front
                auto e = std::move(stc_graphs[i]);
                stc_graphs.erase(stc_graphs.begin() + i);
                stc_graphs.push_back(std::move(e));
                return stc_graphs.back().second.get();
            }
        }
        return nullptr;
    }

    // local patch 0185: hand a graph's shadow container to the graph's next generation (new uid, same caller graph
    // object), so the rebuild refills the same arena in the same order and the shadows keep their addresses
    bool relabel_graph_stc(uint64_t uid_old, uint64_t uid_new) {
        if (uid_old == uid_new || find_graph_stc(uid_new) != nullptr) {
            return false;
        }
        for (auto & e : stc_graphs) {
            if (e.first == uid_old) {
                e.first = uid_new;
                return true;
            }
        }
        return false;
    }

    ggml_backend_meta_simple_tensor_container * create_graph_stc(uint64_t uid) {
        ggml_backend_meta_simple_tensor_container * stc = find_graph_stc(uid);
        if (stc != nullptr) {
            stc->reset();
            return stc;
        }
        if (stc_graphs.size() >= N_GRAPH_STCS) {
            auto victim = std::move(stc_graphs.front());
            stc_graphs.erase(stc_graphs.begin());
            if (stc_active == victim.second.get()) {
                stc_active = nullptr;
            }
            victim.second->reset();
            stc_graphs.emplace_back(uid, std::move(victim.second));
        } else {
            stc_graphs.emplace_back(uid,
                    std::make_unique<ggml_backend_meta_simple_tensor_container>(stc_params, n_simple));
        }
        return stc_graphs.back().second.get();
    }

