# allreduce: Peer-to-peer all-reduce and host waits between the two GPUs

D5 category page (draft). Folder after the move: `ggml/src/ggml-cuda/pascal/allreduce/` for CUDA code, `src/pascal/allreduce/` for llama code, tests under `tests/pascal/allreduce/`.

## Patches

From [registry/allreduce.json](registry/allreduce.json), written by `scripts/pascal/patches.py --update`.

| id | name | what it does | switch | probe | state |
|---|---|---|---|---|---|
| allreduce | pascal-allreduce | Select legacy, NCCL-only, exact FP32, block-scaled INT8 or INT16 transport on two SM 6.1 GPUs. | `GGML_CUDA_PASCAL_ALLREDUCE`, `LLAMA_PASCAL_OFF=allreduce` | yes | default-on |
| 0182 | spin-then-yield-wait | spin-then-yield in the 0170 pool/waiter; GGML_CUDA_SCHED device schedule flag | `GGML_CUDA_SCHED`, `GGML_META_LP170_PURE_US`, `GGML_META_LP170_YIELD`, `LLAMA_PASCAL_OFF=0182` | yes | default-on |
| 0199 | all-reduce-timeout | in-kernel P2P flag wait gives up after ~16 s, process aborts at the next synchronize | `GGML_CUDA_LP0199`, `GGML_CUDA_LP0199_TEST`, `LLAMA_PASCAL_OFF=0199` | yes | default-on |

Historical IDs and legacy probe aliases

- `allreduce` owns `0029`, `0077`, `0077b`, `0081`, `0091`, `0165`, `0250`

## Switches

See the [category switch table](registry/allreduce-switches.md).

`GGML_CUDA_PASCAL_ALLREDUCE` selects a mode on two physical SM 6.1
devices in an NCCL communicator. An unset value uses the legacy
dispatcher and the existing environment controls.

| Mode | Automatic transport | Representation |
|---|---|---|
| `off` | NCCL | Existing NCCL precision policy |
| `fp32` | Direct through the configured small limit, then peer copies | FP32 |
| `int8` | Direct for eligible large tensors | 16 values per FP32 scale |
| `int16` | Peer copies for eligible large tensors | 32 values per FP32 scale |

Append `:direct` or `:copy` to override the numerical mode’s transport.
The unified FP32, INT8, and INT16 copy modes can pipeline two chunks from
262,144 elements. Quantized modes encode on the compute stream and copy on
the DMA stream. FP32 uses two spans of its existing receive allocation and
keeps the same rank-ordered addition. The compute stream joins each incoming
and outgoing DMA before combining that chunk. Small calls and unavailable
pipeline resources use the existing one-chunk transport. Both variants share
receive-completion events. The legacy dispatcher keeps its original transport.

The INT8 mode uses square-root companding for MoE and cube-root
companding for dense. `GGML_CUDA_LP0077_MODE=0`, `1`, or `2` enables
paired linear, square-root, or cube-root qualification. The direct
INT8 payload already writes adjacent 16-byte packets across a warp.
Its FP32 block scales now use contiguous 16-byte warp stores as well.

Explicit INT8 and INT16 keep small reductions exact and use NCCL FP32
if an eligible quantized route is unavailable. Explicit FP32 also
falls back to exact NCCL FP32. The projector’s exactness policy takes
precedence over quantization. `LLAMA_PASCAL_OFF=allreduce` bypasses the
fork reductions on eligible devices. Broadcasts are separate operations.

The mode probe reports the selected precision and counts the actual
fork launches by precision. NCCL fallbacks do not increment those
counters. Legacy probes remain available during migration.

## Qualification handoff

Pin one stock-clock GPU pair and compare the same communicator and sizes.
The accuracy fixture compares real GPU outputs against the unquantized
sum and reports NMSE, maximum error, and rank symmetry. Dense and MoE
inputs are deterministic synthetic profiles. Activation captures and
model KLD are separate release checks.

```sh
# Use the matching CUDA device order for the pair under qualification.
sizes=65536,262144,1048576,4194304
for profile in dense moe; do
    for cfg in fp32:copy int8:direct int8:copy int16:copy; do
        GGML_CUDA_PASCAL_ALLREDUCE=$cfg test-backend-allreduce test \
            -d CUDA0,CUDA1 -n 2 -m nccl -t f32 -s "$sizes" \
            --pascal-check "${cfg%:*}" --activation "$profile"
    done
    for companding in 0 2; do
        GGML_CUDA_PASCAL_ALLREDUCE=legacy GGML_CUDA_LP0077=1 \
            GGML_CUDA_LP0077_INT16=0 GGML_CUDA_LP0077_MODE=$companding \
            test-backend-allreduce test -d CUDA0,CUDA1 -n 2 -m nccl -t f32 \
            -s "$sizes" --pascal-check legacy-int8 --activation "$profile"
    done
done
for cfg in off fp32:auto fp32:copy int8:direct int8:copy int16:copy; do
    LLAMA_PASCAL_REPORT=1 GGML_CUDA_PASCAL_ALLREDUCE=$cfg \
        test-backend-allreduce perf -d CUDA0,CUDA1 -n 2 -m nccl -t f32 -s "$sizes"
done
```

Compare the pre-pipeline build and this build on each stock-clock pair with
identical devices, iteration counts, and activation profiles. For this draft,
also include the crossover, odd FP32 tails, and mixed pipeline/sequential calls.

```sh
# Run this block for both the baseline and candidate binaries on each pair.
for cfg in fp32:copy int16:copy; do
    sizes=261632,262144,262656,1048576,1310720,4194304
    [ "$cfg" != fp32:copy ] || sizes="$sizes,262143,262145,1048611"
    for profile in dense moe; do
        GGML_CUDA_PASCAL_ALLREDUCE="$cfg" test-backend-allreduce test \
            -d CUDA0,CUDA1 -n 2 -m nccl -t f32 -s "$sizes" \
            --pascal-check "${cfg%:*}" --activation "$profile"
    done
    GGML_CUDA_PASCAL_ALLREDUCE="$cfg" test-backend-allreduce perf \
        -d CUDA0,CUDA1 -n 2 -m nccl -t f32 -s "$sizes"
done
```

Include the existing INT8 controls and captured graph replay in qualification.
Compare FP32 outputs bit-for-bit and require identical rank outputs for INT16.
Record both transfer and full-inference results before enabling promotion.

For intermediate FP32 sizes, compare the existing direct reduction with
NCCL FP32 fallback by using `fp32:direct` and varying
`GGML_CUDA_LP0029_MAX` and `GGML_CUDA_LP0029_BLOCKS`. Check both active
ranks, either inactive rank, repeat buffer reuse, mixed small/large graph
captures, and a forced NCCL fallback. Record the transport, register and
local memory use, KLD, prefill, and draft acceptance before changing
production defaults.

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
