#pragma once
// Adaptive ubatch (local patch 0175 + UB-KV-BUDGET + UB-SPEED-TABLE), Alex_C.T Pascal fork, D5 category "ubatch".
// llama_context::ub_table_build() is defined in llama-ubatch.cpp next to these helpers.
#include "llama-ub-profile.h"

#include <cstdint>
#include <vector>

struct llama_model;
struct llama_cparams;

uint64_t llama_ub_kv_budget(const llama_model & model, const llama_cparams & cparams);
uint32_t llama_ub_for_kv(uint32_t n_ubatch, uint64_t n_kv, uint64_t budget);
std::vector<llama_ub_speed_row> llama_ub_speed_load(const llama_model & model);
bool llama_ub_kv_log();
