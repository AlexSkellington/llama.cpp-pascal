# sampling switches

From [sampling.json](sampling.json).

| switch | kind | default | patch | meaning | read at | origin | source |
|---|---|---|---|---|---|---|---|
| `GGML_CUDA_KTP_TOPK` | env | on (=0 off) | sampling-selection | kt-prefill: sm_61 radix top-k path | `ggml/src/ggml-cuda/top-k.cu:272` | pascal | code (read by eye) |
| `LLAMA_LP131` | env | on (=0 off) | sampling-selection | keep the top-k shortcuts under a ban-only (-inf) logit bias | `common/pascal/sampling/sampling-ban-shortcut.h:18` | pascal | ledger |
| `LLAMA_LP135` | env | on | sampling-selection | GPU top-k also for reduced-vocab MTP draft heads (lists map draft rows to ids) | `src/pascal/sampling/llama-sampling.cpp:101` | pascal | ledger |
| `LLAMA_LP140` | env | on | sampling-device | sampler chain + speculative verify on the devices (vLLM-parity placement) | `common/pascal/sampling/sampling-device-chain.h:7`<br>`src/pascal/sampling/llama-sampling.cpp:322` | pascal | ledger |
| `LLAMA_LP140_DRAFT` | env | on | sampling-device | sampler chain + speculative verify on the devices (vLLM-parity placement) | `src/pascal/sampling/llama-sampling.cpp:327` | pascal | ledger |
| `LLAMA_LP140_STATS` | env | 4096 | sampling-device | sampler chain + speculative verify on the devices (vLLM-parity placement) | `common/pascal/sampling/sampling-device-chain.h:22` | pascal | ledger |
| `LLAMA_LP164` | env | on | sampling-device | device sampling on one non-meta CUDA backend (separate drafts, -sm none/layer) | `src/pascal/sampling/llama-sampling.cpp:114` | pascal | ledger |
| `LLAMA_LP66` | env | on | sampling-selection | GPU top-k candidate lists under tensor split + lazy full-logits fetch | `src/pascal/sampling/llama-sampling.cpp:106` | pascal | ledger |
