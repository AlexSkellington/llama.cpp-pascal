# allreduce switches

From [allreduce.json](allreduce.json).

| switch | kind | default | patch | meaning | read at | origin | source |
|---|---|---|---|---|---|---|---|
| `GGML_CUDA_PASCAL_ALLREDUCE` | env | unset (legacy) | allreduce | off, fp32, int8 or int16; append :auto, :direct or :copy to numerical modes. | `ggml/src/ggml-cuda/pascal/allreduce/p2p-allreduce-mode.cuh:13` | pascal | code |
| `GGML_CUDA_LP0029` | env | on (=0 off) | allreduce | Legacy alias or tuning control. one-shot direct-P2P FP32 all-reduce for small tensors on 2 GPUs (replaces NCCL for decode-size AllReduce) | `ggml/src/ggml-cuda/pascal/allreduce/p2p-allreduce.cu:157` | pascal | ledger |
| `GGML_CUDA_LP0029_BLOCKS` | env | 8 | allreduce | Legacy alias or tuning control. one-shot direct-P2P FP32 all-reduce for small tensors on 2 GPUs (replaces NCCL for decode-size AllReduce) | `ggml/src/ggml-cuda/pascal/allreduce/p2p-allreduce.cu:169` | pascal | ledger |
| `GGML_CUDA_LP0029_MAX` | env | 32768 elements | allreduce | Legacy alias or tuning control. one-shot direct-P2P FP32 all-reduce for small tensors on 2 GPUs (replaces NCCL for decode-size AllReduce) | `ggml/src/ggml-cuda/pascal/allreduce/p2p-allreduce.cu:168` | pascal | ledger |
| `GGML_CUDA_LP0077` | env | unset = LP0077_DEFAULT_MOE(1)/DENSE(1); '1' both, 'moe', 'dense', anything else off | allreduce | Legacy alias or tuning control. direct-P2P int8 (32-elem groups, fp16 scale) all-reduce for large FP32 tensors (prefill), per-architecture | `ggml/src/ggml-cuda/pascal/allreduce/p2p-allreduce.cu:589` | pascal | ledger |
| `GGML_CUDA_LP0077_BLOCKS` | env | 20 | allreduce | Legacy alias or tuning control. direct-P2P int8 (32-elem groups, fp16 scale) all-reduce for large FP32 tensors (prefill), per-architecture | `ggml/src/ggml-cuda/pascal/allreduce/p2p-allreduce.cu:609` | pascal | ledger |
| `GGML_CUDA_LP0077_MAX` | env | 6291456 elements | allreduce | Legacy alias or tuning control. direct-P2P int8 (32-elem groups, fp16 scale) all-reduce for large FP32 tensors (prefill), per-architecture | `ggml/src/ggml-cuda/pascal/allreduce/p2p-allreduce.cu:608` | pascal | ledger |
| `GGML_CUDA_LP0077_MODE` | env | -1 = per arch (MoE 0 linear, dense 2 cube-root); 0/1/2 force | allreduce | Legacy alias or tuning control. direct-P2P int8 (32-elem groups, fp16 scale) all-reduce for large FP32 tensors (prefill), per-architecture | `ggml/src/ggml-cuda/pascal/allreduce/p2p-allreduce.cu:612` | pascal | ledger |
| `GGML_CUDA_LP0081` | env | on (=0 scalar) | allreduce | Legacy alias or tuning control. 16-byte (float4) P2P payload in the 0029 kernel | `ggml/src/ggml-cuda/pascal/allreduce/p2p-allreduce.cu:200` | pascal | ledger |
| `GGML_CUDA_LP0091` | env | off (=1 on; needs 0077 ready) | allreduce | Legacy alias or tuning control. copy-engine transport for the 0077 int8 all-reduce (quantize, cudaMemcpyPeerAsync, combine) so the AllReduce uses no SMs (for 0090 overlap) | `ggml/src/ggml-cuda/pascal/allreduce/p2p-allreduce.cu:526` | pascal | ledger |
| `GGML_CUDA_LP0199` | env | on (=0 unlimited wait) | 0199 | in-kernel P2P flag wait gives up after ~16 s, process aborts at the next synchronize | `ggml/src/ggml-cuda/pascal/allreduce/p2p-allreduce.cu:34` | pascal | ledger |
| `GGML_CUDA_LP0199_TEST` | env | 0 (test hook: drop rank 1 kernel of the N-th all-reduce) | 0199 | in-kernel P2P flag wait gives up after ~16 s, process aborts at the next synchronize | `ggml/src/ggml-cuda/pascal/allreduce/p2p-allreduce.cu:59` | pascal | ledger |
| `GGML_CUDA_SCHED` | env | unset = driver auto; spin\|yield\|block; other non-empty = cudaDeviceScheduleAuto | 0182 | spin-then-yield in the 0170 pool/waiter; GGML_CUDA_SCHED device schedule flag | `ggml/src/ggml-cuda/ggml-cuda.cu:542` | pascal | ledger |
| `GGML_META_LP170_PURE_US` | env | 50 | 0182 | spin-then-yield in the 0170 pool/waiter; GGML_CUDA_SCHED device schedule flag | `ggml/src/pascal/meta/meta-launch.h:46` | pascal | ledger |
| `GGML_META_LP170_YIELD` | env | on | 0182 | spin-then-yield in the 0170 pool/waiter; GGML_CUDA_SCHED device schedule flag | `ggml/src/pascal/meta/meta-launch.h:42` | pascal | ledger |
| `GGML_CUDA_LP0077_INT16` | env | off | allreduce | Legacy alias or tuning control. Use the optional INT16 payload for SM 6.1 AllReduce: over the copy engines, or direct with GGML_CUDA_LP0091=0. | `ggml/src/ggml-cuda/pascal/allreduce/p2p-allreduce.cu:599` | pascal | code |
