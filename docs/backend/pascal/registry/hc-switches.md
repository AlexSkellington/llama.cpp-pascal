# hc switches

From [hc.json](hc.json).

| switch | kind | default | patch | meaning | read at | origin | source |
|---|---|---|---|---|---|---|---|
| `GGML_CUDA_KD_HC` | env | on (=0 off) | hc-execution | kd: DSV4 hyper-connection kernels | `ggml/src/ggml-cuda/pascal/hc/hc-kd.cuh:62` | pascal | code (read by eye) |
| `GGML_CUDA_KTP_FUSE_HC` | env | on (=0 off) | hc-execution | kt-prefill: Q6_K hc_up MUL_MAT -> DSV4_HC_PRE runs in the MMQ write-back | `ggml/src/ggml-cuda/pascal/fusion/fusion-kd.cuh:872` | pascal | code (read by eye) |
| `GGML_CUDA_LP0190` | env | on (=0 off) | hc-execution | qwen4exp hc combine (SIGMOID->SCALE->DSV4_HC_POST) fused into the next norm+Q8_1 kernel | `ggml/src/ggml-cuda/pascal/fusion/alloc-deps.cuh:13`<br>`ggml/src/ggml-cuda/pascal/fusion/fusion-kd.cuh:496` | pascal | ledger |
| `GGML_CUDA_LP0191` | env | on (=0 off) | hc-execution | DSV4_HC_PRE also writes the Q8_1 activation for its MMVQ consumers | `ggml/src/ggml-cuda/pascal/fusion/fusion-kd.cuh:619`<br>`ggml/src/ggml-cuda/pascal/fusion/fusion-kd.cuh:685` | pascal | ledger |
| `GGML_CUDA_PASCAL_HC` | env | auto (existing eligibility and switches) | hc-execution | Specialized HC pre/post, activation-sharing and norm fusion paths. | `ggml/include/ggml-pascal-modes.h:54` | pascal | code |
| `LLAMA_PLE_CONV_LOW_VRAM` | env | on (=0 off) | hc-execution | keep the low-VRAM 3-tap shift loop for Qwen4 PLE conv1d instead of upstream #33380 im2col (+240 MiB/GPU, -255k KV on 2x P5000) (0235) | `src/models/qwen4exp.cpp:2263` | pascal | code |
