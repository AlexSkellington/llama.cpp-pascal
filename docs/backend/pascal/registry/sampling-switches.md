# sampling switches

From [sampling.json](sampling.json).

| switch | kind | default | patch | meaning | read at | origin | source |
|---|---|---|---|---|---|---|---|
| `GGML_CUDA_KTP_TOPK` | env | on (=0 off) | sampling-selection | kt-prefill: sm_61 radix top-k path | `ggml/src/ggml-cuda/top-k.cu:261` | pascal | code (read by eye) |
| `GGML_CUDA_PASCAL_SAMPLING_DEVICE` | env | auto (existing eligibility and switches) | sampling-device | Device-resident sampling and speculative verification; off uses the host chain. | `ggml/include/ggml-pascal-modes.h:70` | pascal | code |
| `GGML_CUDA_PASCAL_SAMPLING_SELECTION` | env | auto (existing eligibility and switches) | sampling-selection | GPU top-k lists and host top-k shortcut; the normal samplers stay available. | `ggml/include/ggml-pascal-modes.h:62` | pascal | code |
| `LLAMA_LP131` | env | on (=0 off) | sampling-selection | keep the top-k shortcuts under a ban-only (-inf) logit bias | `common/pascal/sampling/sampling-ban-shortcut.h:18` | pascal | ledger |
| `LLAMA_LP135` | env | on | sampling-selection | GPU top-k also for reduced-vocab MTP draft heads (lists map draft rows to ids) | `src/pascal/sampling/llama-sampling.cpp:102` | pascal | ledger |
| `LLAMA_LP140` | env | on | sampling-device | sampler chain + speculative verify on the devices (vLLM-parity placement) | `common/pascal/sampling/sampling-device-chain.h:7`<br>`src/pascal/sampling/llama-sampling.cpp:323` | pascal | ledger |
| `LLAMA_LP140_DRAFT` | env | on | sampling-device | sampler chain + speculative verify on the devices (vLLM-parity placement) | `src/pascal/sampling/llama-sampling.cpp:328` | pascal | ledger |
| `LLAMA_LP140_STATS` | env | 4096 | sampling-device | sampler chain + speculative verify on the devices (vLLM-parity placement) | `common/pascal/sampling/sampling-device-chain.h:22` | pascal | ledger |
| `LLAMA_LP164` | env | on | sampling-device | device sampling on one non-meta CUDA backend (separate drafts, -sm none/layer) | `src/pascal/sampling/llama-sampling.cpp:115` | pascal | ledger |
| `LLAMA_LP66` | env | on | sampling-selection | GPU top-k candidate lists under tensor split + lazy full-logits fetch | `src/pascal/sampling/llama-sampling.cpp:107` | pascal | ledger |
