# hc: Hyper-connection (HC) fusions

D5 category page (draft). Folder after the move: `ggml/src/ggml-cuda/pascal/hc/` for CUDA code, `src/pascal/hc/` for llama code, tests under `tests/pascal/hc/`.

## Patches

From [patches.json](patches.json), written by `scripts/pascal/patches.py --update`.

| id | name | what it does | switch | probe | state |
|---|---|---|---|---|---|
| 0190 | fuse-hc-combine | qwen4exp hc combine (SIGMOID->SCALE->DSV4_HC_POST) fused into the next norm+Q8_1 kernel; keeps the inputs allocated until the kernel is done, with tensor split too, so that it runs in every layer | `GGML_CUDA_LP0190`, `LLAMA_PASCAL_OFF=0190` | yes | default-on |
| 0191 | hc-writes-quantized-activation | DSV4_HC_PRE, or the norm in front of a matmul (0017, kd-fuse), also writes the Q8_1 activation for its MMVQ consumers | `GGML_CUDA_LP0191`, `LLAMA_PASCAL_ON=0191` | yes | opt-in |
| 0235 | ple-conv-low-vram | Alex_C.T: keep the streaming 3-tap shift loop for Qwen4 PLE conv1d instead of upstream #33380's ggml_im2col + K=3 mul_mat, which materializes a [kern, n_tokens, hc_dim] F32 tensor (+240 MiB/GPU at ubatch=2048, reducing Qwen4 KV context from 630k to 374k on 2x P5000) and is ~10% slower on Pascal sm_61. Disable via LLAMA_PLE_CONV_LOW_VRAM=0 or LLAMA_PASCAL_OFF=0235. | `LLAMA_PLE_CONV_LOW_VRAM`, `LLAMA_PASCAL_OFF=0235` | yes | on |
| 0254 | exact-hc-weights | Match the separate MUL, ADD, SIGMOID and SCALE nodes in fused SM 6.1 hyper-connection weights. | `GGML_CUDA_EXACT_HC_WEIGHTS`, `LLAMA_PASCAL_ON=0254` | yes | opt-in |

## Switches

Full rows in [switches.md](switches.md#hc).

- `GGML_CUDA_KD_HC` (on (=0 off)): kd: DSV4 hyper-connection kernels
- `GGML_CUDA_KTP_FUSE_HC` (on (=0 off)): kt-prefill: Q6_K hc_up MUL_MAT -> DSV4_HC_PRE runs in the MMQ write-back
- `GGML_CUDA_LP0190` (off (=1 on)): qwen4exp hc combine (SIGMOID->SCALE->DSV4_HC_POST) fused into the next norm+Q8_1 kernel
- `GGML_CUDA_LP0191` (off (=1 on)): DSV4_HC_PRE also writes the Q8_1 activation for its MMVQ consumers

## Status

- Layout: D5 moves under way: fork-only blocks of 40+ lines now sit in `pascal/hc/` folders (each is included at its old position, moved verbatim); smaller hooks stay in the upstream files.

## Separate-step hyper-connection weights

Set `GGML_CUDA_EXACT_HC_WEIGHTS=1` on SM 6.1 to preserve the rounding of
the separate MUL, ADD, SIGMOID and SCALE nodes when the weights are
computed in their own fused kernel or inside HC_PRE. Accumulation inside
HC_PRE and the fused multiply-add inside SCALE keep their original
semantics.

```sh
nvcc -arch=sm_61 -std=c++17 -O3 --use_fast_math \
    tests/pascal/fusion/hc-weight-rounding.cu -o test-hc-weight-rounding
./test-hc-weight-rounding
```
