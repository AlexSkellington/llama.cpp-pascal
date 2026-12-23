# hc: Hyper-connection (HC) fusions

D5 category page (draft). Folder after the move: `ggml/src/ggml-cuda/pascal/hc/` for CUDA code, `src/pascal/hc/` for llama code, tests under `tests/pascal/hc/`.

## Patches

From [patches.json](patches.json), written by `scripts/pascal/patches.py --update`.

| id | name | what it does | switch | probe | state |
|---|---|---|---|---|---|
| 0190 | fuse-hc-combine | qwen4exp hc combine (SIGMOID->SCALE->DSV4_HC_POST) fused into the next norm+Q8_1 kernel | `GGML_CUDA_LP0190`, `LLAMA_PASCAL_ON=0190` | yes | opt-in |
| 0191 | hc-writes-quantized-activation | DSV4_HC_PRE also writes the Q8_1 activation for its MMVQ consumers | `GGML_CUDA_LP0191`, `LLAMA_PASCAL_ON=0191` | yes | opt-in |

## Switches

Full rows in [switches.md](switches.md#hc).

- `GGML_CUDA_KD_HC` (on (=0 off)): kd: DSV4 hyper-connection kernels
- `GGML_CUDA_KTP_FUSE_HC` (on (=0 off)): kt-prefill: Q6_K hc_up MUL_MAT -> DSV4_HC_PRE runs in the MMQ write-back
- `GGML_CUDA_LP0190` (off (=1 on)): qwen4exp hc combine (SIGMOID->SCALE->DSV4_HC_POST) fused into the next norm+Q8_1 kernel
- `GGML_CUDA_LP0191` (off (=1 on)): DSV4_HC_PRE also writes the Q8_1 activation for its MMVQ consumers

## Status

- Layout: D5 moves under way: fork-only blocks of 40+ lines now sit in `pascal/hc/` folders (each is included at its old position, moved verbatim); smaller hooks stay in the upstream files.
