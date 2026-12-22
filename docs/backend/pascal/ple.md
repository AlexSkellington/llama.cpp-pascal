# ple: Per-layer embedding (PLE) table placement and reads

D5 category page (draft). Folder after the move: `ggml/src/ggml-cuda/pascal/ple/` for CUDA code, `src/pascal/ple/` for llama code, tests under `tests/pascal/ple/`.

## Fork-only files that move here

- `tests/test-cuda-host-mapped.cpp`
- `tests/test-get-rows-raw.cpp`

## Status

- Layout: D5 moves under way: fork-only blocks of 40+ lines now sit in `pascal/ple/` folders (each is included at its old position, moved verbatim); smaller hooks stay in the upstream files.
