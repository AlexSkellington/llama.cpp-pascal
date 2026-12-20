#pragma once
// MTP draft chain on the devices (local patch 0137, MTP step timing), Alex_C.T Pascal fork, D5 category "spec". The llama_context members of this category are defined in
// llama-spec.cpp; these are the declarations llama-context.cpp and llama-spec.cpp share.
#include "ggml.h"
#include "ggml-backend.h"

#include <cstdint>
#include <vector>

bool mtp_tm_enabled();
