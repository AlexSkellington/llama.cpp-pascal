# gdn switches

From [gdn.json](gdn.json).

| switch | kind | default | patch | meaning | read at | origin | source |
|---|---|---|---|---|---|---|---|
| `GGML_CUDA_GDN_FUSE` | env | off (=1 on) | gdn-kernels | GDN conv-state / conv-history / prologue fusions (port, opt-in) | `ggml/src/ggml-cuda/pascal/fusion/fusion-graph.cuh:7` | pascal | ledger |
| `GGML_CUDA_KTP_GDN_NC` | env | 64 | gdn-kernels | kt-prefill: state columns per block in the gated delta net kernel (32 = opt-in split, within 0.5 %) | `ggml/src/ggml-cuda/pascal/gdn/gdn-chunked.cuh:540` | pascal | code (read by eye) |
| `GGML_CUDA_LP0049` | env | on | gdn-kernels | chunked gated-delta-net prefill scan for GPUs without the MMA path (>=256 tokens, D=128, grid fits <=2 waves) | `ggml/src/ggml-cuda/pascal/gdn/gdn-chunked.cuh:524` | pascal | ledger |
| `GGML_CUDA_LP0122` | env | on | gdn-kernels | rs-replay GDN without input stores: replay launch then the 85-register plain kernel in place (>=64 tokens) | `ggml/src/ggml-cuda/gated_delta_net.cu:669` | pascal | ledger |
| `GGML_CUDA_PASCAL_GDN` | env | auto (existing eligibility and switches) | gdn-kernels | off bypasses the chunked scan and replay optimization; nc32 requests 32 state columns per scan block; sm-cols runs 1 to 32 tokens on the step kernel with two state columns per thread and blocks sized by SM count. | `ggml/include/ggml-pascal-modes.h:46` | pascal | code |
| `LLAMA_CONV_REPLAY_TIME_MAJOR` | env | on (=0 upstream layout) | gdn-kernels | build the rs-replay conv input time-major (one strided concat, no transpose copy) | `src/models/delta-net-base.cpp:198` | pascal | ledger |
