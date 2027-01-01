# hc: Hyper-connection (HC) fusions

D5 category page (draft). Folder after the move: `ggml/src/ggml-cuda/pascal/hc/` for CUDA code, `src/pascal/hc/` for llama code, tests under `tests/pascal/hc/`.

## Patches

From [registry/hc.json](registry/hc.json), written by `scripts/pascal/patches.py --update`.

| id | name | what it does | switch | probe | state |
|---|---|---|---|---|---|
| hc-execution | Hc execution | Hyper-connection fusions, shared quantized activations and PLE convolution memory. | `GGML_CUDA_PASCAL_HC`, `LLAMA_PASCAL_OFF=hc-execution` | yes | default-on |

Historical IDs and legacy probe aliases

- `hc-execution` owns `0190`, `0191`, `0235`

## Switches

See the [category switch table](registry/hc-switches.md).

- `GGML_CUDA_KD_HC` (on (=0 off)): kd: DSV4 hyper-connection kernels
- `GGML_CUDA_KTP_FUSE_HC` (on (=0 off)): kt-prefill: Q6_K hc_up MUL_MAT -> DSV4_HC_PRE runs in the MMQ write-back
- `GGML_CUDA_LP0190` (off (=1 on)): qwen4exp hc combine (SIGMOID->SCALE->DSV4_HC_POST) fused into the next norm+Q8_1 kernel
- `GGML_CUDA_LP0191` (off (=1 on)): DSV4_HC_PRE also writes the Q8_1 activation for its MMVQ consumers

## Status

- Layout: D5 moves under way: fork-only blocks of 40+ lines now sit in `pascal/hc/` folders (each is included at its old position, moved verbatim); smaller hooks stay in the upstream files.

## Separate-step hyper-connection weights

On SM 6.1, `dsv4-hc.cu` always preserves the rounding of
the separate MUL, ADD, SIGMOID and SCALE nodes when the weights are
computed in their own fused kernel or inside HC_PRE. Accumulation inside
HC_PRE and the fused multiply-add inside SCALE keep their original
semantics.

```sh
nvcc -arch=sm_61 -std=c++17 -O3 --use_fast_math \
    tests/pascal/fusion/hc-weight-rounding.cu -o test-hc-weight-rounding
./test-hc-weight-rounding
```

## Subsystem modes

Unset or `auto` uses the existing switches and shape guards. `off` bypasses the grouped paths.

- `GGML_CUDA_PASCAL_HC` (`off`, `auto`). Specialized HC pre/post, activation-sharing and norm fusion paths.

Disabling the group bypasses the specialized HC execution and HC activation sharing. The regular HC operations and the separate PLE convolution policy remain available.
