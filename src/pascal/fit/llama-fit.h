#pragma once
// Decode slots, lane reserve and KV-unified floor (local patches 0087, 0187, 0198, KV-UNIFIED-SIZING), Alex_C.T Pascal fork, D5 category "fit". The llama_context members of this category are defined in
// llama-fit.cpp; these are the declarations llama-context.cpp and llama-fit.cpp share.
#include "ggml.h"
#include "ggml-backend.h"

#include <cstdint>
#include <vector>

llm_graph_type ctx_type_to_graph_type(llama_context_type ctx_type);
bool lp85_main();
bool lp85_main_all();
int lp85_slots();
void ubatch_prepare_reserve(
              llama_ubatch                            & ubatch,
              uint32_t                                  n_outputs,
        const std::map<llama_seq_id, llama_sampler *> & samplers,
              uint32_t                                  n_outputs_max_per_seq);
