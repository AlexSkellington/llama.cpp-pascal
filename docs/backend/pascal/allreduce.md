# allreduce: Peer-to-peer all-reduce and host waits between the two GPUs

D5 category page (draft). Folder after the move: `ggml/src/ggml-cuda/pascal/allreduce/` for CUDA code, `src/pascal/allreduce/` for llama code, tests under `tests/pascal/allreduce/`.

## Patches

From [patches.json](patches.json), written by `scripts/pascal/patches.py --update`.

| id | name | what it does | switch | probe | state |
|---|---|---|---|---|---|
| 0029 | direct-small-all-reduce | one-shot direct-P2P FP32 all-reduce for small tensors on 2 GPUs (replaces NCCL for decode-size AllReduce); 32-bit indices, no 64-bit division | `GGML_CUDA_LP0029`, `GGML_CUDA_LP0029_BLOCKS`, `GGML_CUDA_LP0029_MAX`, `LLAMA_PASCAL_OFF=0029` | yes | default-on |
| 0077 | int8-all-reduce | direct-P2P int8 (32-elem groups, fp16 scale) all-reduce for large FP32 tensors (prefill), per-architecture | `GGML_CUDA_LP0077`, `GGML_CUDA_LP0077_BLOCKS`, `GGML_CUDA_LP0077_MAX`, `GGML_CUDA_LP0077_MODE`, `LLAMA_PASCAL_OFF=0077` | yes | default-on |
| 0077b |  | 0077 enabled for dense models too, quantisation mode per architecture | `GGML_CUDA_LP0077_MODE` | - | part of 0077 |
| 0081 |  | 16-byte (float4) P2P payload in the 0029 kernel | `GGML_CUDA_LP0081` | - | part of 0029 |
| 0091 | copy-engine-all-reduce | copy-engine transport for the 0077 quantized all-reduce (quantize, cudaMemcpyPeerAsync, combine) so the AllReduce uses no SMs (for 0090 overlap); used by default for the 0250 INT16 payload | `GGML_CUDA_LP0091`, `LLAMA_PASCAL_ON=0091` | yes | opt-in |
| 0165 | exact-vision-all-reduce | exact FP32 all-reduce mode for the tensor-split vision projector (no BF16, no 0077 int8) | `MTMD_LP165`, `LLAMA_PASCAL_OFF=0165` | yes | default-on |
| 0182 | spin-then-yield-wait | spin-then-yield in the 0170 pool/waiter; GGML_CUDA_SCHED device schedule flag | `GGML_CUDA_SCHED`, `GGML_META_LP170_PURE_US`, `GGML_META_LP170_YIELD`, `LLAMA_PASCAL_OFF=0182` | yes | default-on |
| 0199 | all-reduce-timeout | in-kernel P2P flag wait gives up after ~16 s, process aborts at the next synchronize | `GGML_CUDA_LP0199`, `GGML_CUDA_LP0199_TEST`, `LLAMA_PASCAL_OFF=0199` | yes | default-on |
| 0250 | int16-p2p-allreduce | Optional SM 6.1 block-scaled INT16 payload with FP32 scales for AllReduce, over the copy engines (0091) unless GGML_CUDA_LP0091=0 forces direct peer writes. | `GGML_CUDA_LP0077_INT16`, `LLAMA_PASCAL_ON=0250` | yes | opt-in |

## Switches

Full rows in [switches.md](switches.md#allreduce).

- `GGML_CUDA_LP0029` (on (=0 off)): one-shot direct-P2P FP32 all-reduce for small tensors on 2 GPUs (replaces NCCL for decode-size AllReduce)
- `GGML_CUDA_LP0029_BLOCKS` (8): one-shot direct-P2P FP32 all-reduce for small tensors on 2 GPUs (replaces NCCL for decode-size AllReduce)
- `GGML_CUDA_LP0029_MAX` (32768 elements): one-shot direct-P2P FP32 all-reduce for small tensors on 2 GPUs (replaces NCCL for decode-size AllReduce)
- `GGML_CUDA_LP0077` (unset = LP0077_DEFAULT_MOE(1)/DENSE(1); '1' both, 'moe', 'dense', anything else off): direct-P2P int8 (32-elem groups, fp16 scale) all-reduce for large FP32 tensors (prefill), per-architecture
- `GGML_CUDA_LP0077_BLOCKS` (20): direct-P2P int8 (32-elem groups, fp16 scale) all-reduce for large FP32 tensors (prefill), per-architecture
- `GGML_CUDA_LP0077_MAX` (6291456 elements): direct-P2P int8 (32-elem groups, fp16 scale) all-reduce for large FP32 tensors (prefill), per-architecture
- `GGML_CUDA_LP0077_MODE` (-1 = per arch (MoE 0 linear, dense 2 cube-root); 0/1/2 force): direct-P2P int8 (32-elem groups, fp16 scale) all-reduce for large FP32 tensors (prefill), per-architecture
- `GGML_CUDA_LP0081` (on (=0 scalar)): 16-byte (float4) P2P payload in the 0029 kernel
- `GGML_CUDA_LP0091` (off (=1 on; needs 0077 ready)): copy-engine transport for the 0077 int8 all-reduce (quantize, cudaMemcpyPeerAsync, combine) so the AllReduce u
- `GGML_CUDA_LP0199` (on (=0 unlimited wait)): in-kernel P2P flag wait gives up after ~16 s, process aborts at the next synchronize
- `GGML_CUDA_LP0199_TEST` (0 (test hook: drop rank 1 kernel of the N-th all-reduce)): in-kernel P2P flag wait gives up after ~16 s, process aborts at the next synchronize
- `GGML_CUDA_SCHED` (unset = driver auto; spin|yield|block; other non-empty = cudaDeviceScheduleAuto): spin-then-yield in the 0170 pool/waiter; GGML_CUDA_SCHED device schedule flag
- `GGML_META_LP170_PURE_US` (50): spin-then-yield in the 0170 pool/waiter; GGML_CUDA_SCHED device schedule flag
- `GGML_META_LP170_YIELD` (on): spin-then-yield in the 0170 pool/waiter; GGML_CUDA_SCHED device schedule flag

## Status

- Layout: D5 moves under way: fork-only blocks of 40+ lines now sit in `pascal/allreduce/` folders (each is included at its old position, moved verbatim); smaller hooks stay in the upstream files.

## INT16 qualification

`GGML_CUDA_LP0077_INT16=1` sends INT16 over the copy engines (0091). `GGML_CUDA_LP0091=0` forces direct peer
writes for testing. The log line `LP0077: int16 copy-engine all-reduce in use` or `int16 direct` names the transport.

Run both transports on two stock-clock SM 6.1 GPUs. The test requires
an NCCL-enabled build and an INT16 launch for each active-rank case and checks rank symmetry and
the maximum absolute error against the FP32 reference. `perf` measures the transports without a model.

```sh
export GGML_CUDA_LP0077=1 GGML_CUDA_LP0077_INT16=1
for copy in 0 1; do
    GGML_CUDA_LP0091=$copy test-backend-allreduce test -n 2 -m nccl -t f32 \
        -s 65536,262144,1048576,6291456 --int16-exact-ranks
    GGML_CUDA_LP0091=$copy test-backend-allreduce perf -n 2 -m nccl -t f32 \
        -s 65536,262144,1048576,6291456
done
```
