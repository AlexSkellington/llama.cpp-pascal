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

Unified INT8 defaults to square-root companding for MoE and adaptive
linear or square-root companding for dense. Legacy modes keep their defaults. `GGML_CUDA_LP0077_MODE=0`, `1`, or `2` enables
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

## Blocks by SM count

The direct reductions launch a fixed number of blocks on every card: 8 for the small FP32 one (0029), 20 for the quantized one (0077). 20 is the SM
count of a P5000: a P6000 leaves 10 of its 30 SMs without work for the whole reduction. Two settings follow the card instead. Both are off by default.

- `GGML_CUDA_LP0029_BLOCKS=sm`: enough blocks that each has one pass of 256 threads, at least 8 and at most one per SM. Up to 8,192 values nothing
  changes (one token), above that a block no longer repeats its passes (several tokens: drafts, parallel chats). Kernel `Alex_C_T_allreduce_f32`.
- `GGML_CUDA_LP0077_BLOCKS=sm`: the same number of blocks on every SM and at least 20 in all. `sm:N` sets N blocks per SM, at most 64 in all.

| | P6000, 30 SMs | P5000, 20 SMs | P4000, 14 SMs | P2200, 10 SMs | P2000, 8 SMs |
|---|---|---|---|---|---|
| FP32, 12,288 values: blocks (passes), fixed 8 (2) | 12 (1) | 12 (1) | 12 (1) | 10 (2) | 8 (2) |
| FP32, 16,384 values: fixed 8 (2) | 16 (1) | 16 (1) | 13 (2) | 10 (2) | 8 (2) |
| FP32, 24,576 values: fixed 8 (3) | 24 (1) | 20 (2) | 14 (2) | 10 (3) | 8 (3) |
| Quantized: blocks, fixed 20 | 30 | 20 | 28 | 20 | 24 |
| Quantized: share of the tensor on the busiest SM, fixed 20 | 1/30, was 1/20 | 1/20 | 1/14, was 1/10 | 1/10 | 1/8, was 3/20 |

Two unlike cards use the smaller of their two counts, because block b of one card adds what block b of the other one sent.

The output is the same to the last bit for every count. A value is `a + b` whichever block adds it, and the 16 or 32 values that share a scale are
fixed by their position in the tensor. The copy-engine transports already size their grids by the tensor and have no such setting.

What only a card can tell: the transfer itself is bound by the PCIe link, so the gain is limited to the part that runs on the card (quantize, read,
add). Not timed yet. Sweep plain numbers first, then set the best count as `sm:N`:

```sh
for b in 8 16 30 sm; do
    GGML_CUDA_PASCAL_ALLREDUCE=fp32:direct GGML_CUDA_LP0029_BLOCKS=$b test-backend-allreduce perf -n 2 -m nccl -t f32 -s 4096,8192,12288,16384,24576
done
for b in 20 30 40 60 sm; do
    GGML_CUDA_PASCAL_ALLREDUCE=int8:direct GGML_CUDA_LP0077_BLOCKS=$b test-backend-allreduce perf -n 2 -m nccl -t f32 -s 65536,1048576,4194304
done
```

## Adaptive INT8 and packed-copy qualification

Unified INT8 defaults to mode 3 for dense and mode 1 for MoE.
Unified INT8 and INT16 copy default to packed DMA. The scale experiment
remains opt-in.

| Setting | Effect |
|---|---|
| `GGML_CUDA_LP0077_MODE=3` | Unified INT8 direct or copy. Use linear quantization unless the peak exceeds four times the block's mean absolute value. Use square-root companding for those blocks. Store the rule in the FP32 scale's sign bit. |
| `GGML_CUDA_PASCAL_ALLREDUCE_PACKED_COPY=0` | Use separate payload and scale transfers for unified INT8 and INT16 copy. The default submits one transfer per chunk, including below the pipeline crossover. |
| `GGML_CUDA_PASCAL_ALLREDUCE_SCALE16=1` | Unified INT8 copy in mode 1 or 3. Store the peak as tagged E5M10, with the mode in bit 15. Encode and reconstruct with FP32 scales derived from that same rounded peak. |

The adaptive mode uses a separate kernel specialization without cube-root
companding. Each rank decodes both terms using the scale tags and adds
the reconstructed values in rank order. With FP32 scales the payload
remains 20 bytes per 16 values, whether copied together or separately.
The optional scale representation sends 18 bytes. Peak conversion uses
IEEE half conversion only. Arithmetic after conversion is FP32. The peak
is clamped at 65,504 and can round to zero for very small blocks. Use FP32
scales as the control for extreme activation ranges. Direct INT8 and INT16
keep their usual scale formats. Packed DMA uses the existing
staging capacity, and both copy layouts keep the same receive-completion
events for sequential and pipelined calls.

Run with stock clocks and matching device order on both GPU pairs.
Use the same binary for switch A/B and pin `3b61fd361` as an additional
untoggled build reference. The pairs below cover both activation shapes,
both ranks active, either inactive rank, and the pipeline crossover:

```sh
sizes=131072,262144,1048576,2097152,4194304
for transport in direct copy; do
    for mode in 1 2 3; do
        for profile in dense moe; do
            GGML_CUDA_PASCAL_ALLREDUCE=int8:$transport GGML_CUDA_LP0077_MODE=$mode \
                GGML_CUDA_PASCAL_ALLREDUCE_PACKED_COPY=0 GGML_CUDA_PASCAL_ALLREDUCE_SCALE16=0 \
                test-backend-allreduce test -d CUDA0,CUDA1 -n 2 -m nccl -t f32 -s "$sizes" \
                --pascal-check int8 --activation "$profile"
        done
        GGML_CUDA_PASCAL_ALLREDUCE=int8:$transport GGML_CUDA_LP0077_MODE=$mode \
            GGML_CUDA_PASCAL_ALLREDUCE_PACKED_COPY=0 GGML_CUDA_PASCAL_ALLREDUCE_SCALE16=0 \
            test-backend-allreduce perf -d CUDA0,CUDA1 -n 2 -m nccl -t f32 -s "$sizes"
    done
done

# Compare E5M10 against FP32 in both companders with identical packed DMA.
for mode in 1 3; do
    for scale16 in 0 1; do
        for profile in dense moe; do
            GGML_CUDA_PASCAL_ALLREDUCE=int8:copy GGML_CUDA_LP0077_MODE=$mode \
                GGML_CUDA_PASCAL_ALLREDUCE_PACKED_COPY=1 GGML_CUDA_PASCAL_ALLREDUCE_SCALE16=$scale16 \
                test-backend-allreduce test -d CUDA0,CUDA1 -n 2 -m nccl -t f32 -s "$sizes" \
                --pascal-check int8 --activation "$profile"
        done
        GGML_CUDA_PASCAL_ALLREDUCE=int8:copy GGML_CUDA_LP0077_MODE=$mode \
            GGML_CUDA_PASCAL_ALLREDUCE_PACKED_COPY=1 GGML_CUDA_PASCAL_ALLREDUCE_SCALE16=$scale16 \
            test-backend-allreduce perf -d CUDA0,CUDA1 -n 2 -m nccl -t f32 -s "$sizes"
    done
done

# Isolate packed DMA from all format changes.
for mode in int8 int16; do
    for packed in 0 1; do
        for profile in dense moe; do
            GGML_CUDA_PASCAL_ALLREDUCE=$mode:copy GGML_CUDA_LP0077_MODE=-1 \
                GGML_CUDA_PASCAL_ALLREDUCE_PACKED_COPY=$packed GGML_CUDA_PASCAL_ALLREDUCE_SCALE16=0 \
                test-backend-allreduce test -d CUDA0,CUDA1 -n 2 -m nccl -t f32 -s "$sizes" \
                --pascal-check "$mode" --activation "$profile"
        done
        GGML_CUDA_PASCAL_ALLREDUCE=$mode:copy GGML_CUDA_LP0077_MODE=-1 \
            GGML_CUDA_PASCAL_ALLREDUCE_PACKED_COPY=$packed GGML_CUDA_PASCAL_ALLREDUCE_SCALE16=0 \
            test-backend-allreduce perf -d CUDA0,CUDA1 -n 2 -m nccl -t f32 -s "$sizes"
    done
done
```

The INT8 test's pass criterion includes finite outputs and bit-identical
ranks. Compare the reported NMSE and maximum absolute error separately.
The previous handoff reports dense NMSE of 4.98e-05 and MoE NMSE of
9.76e-07. Compare the dense default to mode 2 and the MoE default to mode 1 at
matched sizes. Compare compact scales against FP32 with the same
compander and DMA setting. Target a maximum absolute error of at most
0.020 for dense and about 0.017 to 0.025 for MoE. Keep the experiment
opt-in until it clears those quality targets and the paired throughput gate. For packed
DMA alone, compare the output fingerprint against the same input case
with separate copies, and check that the trace shows one copy per chunk.
Compare direct versus copy fingerprints for adaptive FP32 scales as well. Also check alternating sizes, a non-even
partition such as 262,656 elements, and CUDA Graph capture and replay. Run
the SM 6.1 instruction audit on all new specializations.

The throughput fixture repeatedly reduces zeros. Its “bus” column uses
logical FP32 tensor bytes and does not measure transferred wire bytes.
Use it to compare reduction time to the reported 14.93 GB/s result.
For physical PCIe throughput, take transfer size and time from a separate
trace. Run paired dense and MoE model prefill, KLD, and MTP checks because
the synthetic throughput fixture does not exercise real activation mixes.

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
