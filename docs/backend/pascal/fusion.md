# fusion: CUDA graph fusions (norm, gate, Q8 sharing, KD/KTP fusions, element-wise ops)

D5 category page (draft). Folder after the move: `ggml/src/ggml-cuda/pascal/fusion/` for CUDA code, `src/pascal/fusion/` for llama code, tests under `tests/pascal/fusion/`.

## Fork-only files that move here

- `ggml/src/ggml-cuda/kd-fuse.cuh`

## Patches

From [patches.json](patches.json), written by `scripts/pascal/patches.py --update`.

| id | name | what it does | switch | probe | state |
|---|---|---|---|---|---|
| 0017 | fuse-add-norm-scale | residual ADD -> RMS_NORM -> MUL(weight) in one kernel, ADD result kept; also with the gated shared expert in front (sigmoid, product, sum), and with the Q8_1 activation for the matmuls that read the row | `LLAMA_PASCAL_OFF=0017` | yes | default-on |
| 0018 | shared-quantized-activation | one Q8_1 activation shared by every MMVQ consumer of the same input (dense groups up to 8, MoE adjacent pair) | `GGML_CUDA_LP0018`, `LLAMA_PASCAL_OFF=0018` | yes | default-on |
| 0023 | fuse-gdn-output-norm | RMS_NORM -> MUL -> SILU(gate) -> MUL in one kernel (GDN output norm), original reduction order | `GGML_CUDA_LP0023`, `GGML_CUDA_LP0023_TRACE`, `LLAMA_PASCAL_OFF=0023` | yes | default-on |
| 0023b |  | sigmoid-gated variant of 0023 (Qwen4 GDN output norm), same kernel with op_sigmoid | `GGML_CUDA_LP0023_SIG` | - | part of 0023 |
| 0023c |  | 0023 accepts a row-strided gate view | - | - | part of 0023 |
| 0023d |  | 0023 kernel also writes the Q8_1 activation of the following ssm_out MMVQ (128 columns, sm_61) | `GGML_CUDA_LP0023_Q8` | - | part of 0023 |
| 0025 | narrow-row-concat | CONCAT along dim 0: packed-row path for narrow rows (ne0<=32, ne1>=128), and a tiled kernel for two transposed sources, the conv input of recurrent layers as soon as drafting asks for token rollback; the narrow rows, the general kernel, the row copies of one matrix, the transposed copy and the expert selection (up to 32 used experts; the values and the order of every sum are those of the single kernels) use short code: each launch fetches its code again | `GGML_CUDA_LP0025`, `GGML_CUDA_LP0025_TRACE`, `LLAMA_PASCAL_OFF=0025` | yes | default-on |
| 0144 | fuse-depth-mix | Inkling decode depth-mix split over the hidden dimension | `GGML_CUDA_LP144`, `LLAMA_PASCAL_OFF=0144` | yes | default-on |
| 0146 | narrow-row-pad | PAD with narrow rows: one thread per dst element over the flattened dst | `GGML_CUDA_LP146`, `LLAMA_PASCAL_OFF=0146` | yes | default-on |
| 0148 |  | 0018 groups also for single-column (decode) consumers | `GGML_CUDA_LP0148_N1` | - | part of 0018 |
| 0152 | fuse-relative-position-bias | PAD -> MUL_MAT -> SUB relative-position bias table in one kernel | `GGML_CUDA_LP152`, `LLAMA_PASCAL_OFF=0152` | yes | default-on |
| 0158 | iq4_nl-cache-write | IQ4_NL SET_ROWS with one warp per 32-value block (KV-cache writes), bit-identical | `GGML_CUDA_LP0158`, `LLAMA_PASCAL_OFF=0158` | yes | default-on |
| 0192 | paired-matvec-launch | two dense MMVQs of one 0018 group in one launch (fusion part: group recording); Record-then-merge paired launches for lp0018 groups (MMVQ part) | `GGML_CUDA_LP0192`, `GGML_CUDA_LP0192_LOG`, `LLAMA_PASCAL_ON=0192` | yes | opt-in |
| 0193 | fuse-linear-attention-gate | qwen4exp linear-attention gate chain (ADD->softplus->MUL [+ sigmoid beta]) in one kernel | `GGML_CUDA_LP0193`, `LLAMA_PASCAL_ON=0193` | yes | opt-in |
| FUSE-STRIDED-GATE | fuse-attention-output-gate | opt-in CONT(strided view) -> UNARY -> MUL in one launch (gated-attention output gate) | `LLAMA_PASCAL_OFF=FUSE-STRIDED-GATE` | yes | new |
| FUSE-VIEW-SUM | fuse-slice-sum | opt-in CONT -> ADD of strided slices [-> SCALE] in one launch (sum or mean over slices) | `LLAMA_PASCAL_OFF=FUSE-VIEW-SUM` | yes | new |
| inkling-short-conv-pr39 | in-place-short-conv | Inkling short-conv fusion allowed with in-place one-token history on sm_61 | `GGML_CUDA_INKLING_SHORT_CONV_IN_PLACE`, `LLAMA_PASCAL_OFF=inkling-short-conv-pr39` | yes | default-on |
| kd-fuse | fuse-decode-activations | sm_61 decode fusions: scale+silu+Q8, norm+Q8, shared-expert tail, GLU+Q8 (fusion.cu matchers only) | `LLAMA_PASCAL_OFF=kd-fuse` | yes | default-on |
| leejet-ops |  | leejet ggml ops: QUANTIZE_I8_CONVROT + I8 tensorwise matmul, F8_E5M2 type, SAGE_ATTN, SOL_ATTN, ROPE_APPLY (CPU/CUDA) | - | - | dead |

## Switches

Full rows in [switches.md](switches.md#fusion).

- `GGML_CUDA_FUSE_STRIDED_GATE` (on (=0 off)): CONT(strided view) -> silu/sigmoid/softplus -> MUL in one launch (gated-attention output gate)
- `GGML_CUDA_FUSE_VIEW_SUM` (on (=0 off)): CONT -> ADD chain over row-strided slices (-> SCALE) in one launch
- `GGML_CUDA_INKLING_SHORT_CONV_IN_PLACE` (on (only the exact string '0' disables)): Inkling short-conv fusion allowed with in-place one-token history on sm_61
- `GGML_CUDA_KD_BCAST` (on (=0 off)): sm_61 broadcast binary-op kernel (kd)
- `GGML_CUDA_KD_FUSE_GLU` (on (=0 off)): kd graph fusion: GLU step
- `GGML_CUDA_KD_FUSE_NORM` (on (=0 off)): kd graph fusion: norm step
- `GGML_CUDA_KD_FUSE_SHEXP` (on (=0 off)): kd graph fusion: shared-expert step
- `GGML_CUDA_KD_FUSE_SILU` (on (=0 off)): kd graph fusion: SILU step
- `GGML_CUDA_KD_MOEWR` (on (=0 off)): sm_61 MoE weighted reduction kernel (expert outputs x scale x weight, summed per token)
- `GGML_CUDA_KD_USTRIDED` (on (=0 off)): sm_61 unary op on strided input without a copy
- `GGML_CUDA_KTP_CONCAT` (on (=0 off)): kt-prefill: sm_61 CONCAT along dim 0 with strided src1
- `GGML_CUDA_KTP_FUSE_NORM` (on (=0 off)): kt-prefill: RMS_NORM -> MUL -> MUL_MAT (MMQ, >= 128 cols): the norm writes the Q8_1 activation, same values an
- `GGML_CUDA_LP0018` (on): one Q8_1 activation shared by every MMVQ consumer of the same input (dense groups up to 8, MoE adjacent pair)
- `GGML_CUDA_LP0023` (on): RMS_NORM -> MUL -> SILU(gate) -> MUL in one kernel (GDN output norm), original reduction order
- `GGML_CUDA_LP0023_Q8` (on (kd_env_on)): 0023 kernel also writes the Q8_1 activation of the following ssm_out MMVQ (128 columns, sm_61)
- `GGML_CUDA_LP0023_SIG` (on): sigmoid-gated variant of 0023 (Qwen4 GDN output norm), same kernel with op_sigmoid
- `GGML_CUDA_LP0025` (on): packed-row CONCAT path for narrow (ne0<=32, ne1>=128) dim-0 concats
- `GGML_CUDA_LP0148_N1` (on (=0 min 2 columns)): 0018 groups also for single-column (decode) consumers
- `GGML_CUDA_LP0158` (on): IQ4_NL SET_ROWS with one warp per 32-value block (KV-cache writes), bit-identical
- `GGML_CUDA_LP0192` (off (=1 on)): two dense MMVQs of one 0018 group in one launch (fusion part: group recording)
- `GGML_CUDA_LP0192_LOG` (off): two dense MMVQs of one 0018 group in one launch (fusion part: group recording)
- `GGML_CUDA_LP0193` (off (=1 on)): qwen4exp linear-attention gate chain (ADD->softplus->MUL [+ sigmoid beta]) in one kernel
- `GGML_CUDA_LP144` (on): Inkling decode depth-mix split over the hidden dimension
- `GGML_CUDA_LP146` (on): PAD with narrow rows: one thread per dst element over the flattened dst
- `GGML_CUDA_LP152` (on): PAD -> MUL_MAT -> SUB relative-position bias table in one kernel

## Status

- Layout: D5 moves under way: fork-only blocks of 40+ lines now sit in `pascal/fusion/` folders (each is included at its old position, moved verbatim); smaller hooks stay in the upstream files.

## Separate-step MoE weighted reduction

On SM 6.1, `moe-weighted-reduction.cu` (`kd-moewr` and the general kernel) always preserves the rounding of the
separate multiply and add nodes, including BF16 intermediate storage.
Run the standalone test with the same fast-math flags as the production
kernels.

```sh
nvcc -arch=sm_61 -std=c++17 -O3 --use_fast_math \
    tests/pascal/fusion/moe-wr-rounding.cu -o test-moe-wr-rounding
./test-moe-wr-rounding
```

## Fused kernels and their single kernels

On SM 6.1 a fused kernel has to give bit for bit what its nodes give one by one: the single kernels are the reference. Otherwise the output depends on the memory layout, because the allocator decides whether a group can be fused. This is a property of the kernels, there is no switch for it. Other architectures keep the upstream kernels.

A fused kernel can differ in three ways: the compiler joins a MUL and an ADD of two nodes to one FFMA (one rounding, the single kernels have two), a sum has another order, or a value between two nodes is not rounded to F16 or BF16.

"Values" is the share of result values that differed from the single kernels with random inputs before the fix, in most cases in the last bit. "By layout": the graph took the fused or the single path depending on where the tensors lie.

| group | difference before | values | by layout | now |
|---|---|---|---|---|
| expert outputs x weight, added per token | FFMA per expert | 48% | yes | fused, equal (`moe-wr-kd.cuh`) |
| hc weights: MUL, ADD, SIGMOID, SCALE, also inside HC_PRE | FFMA of MUL and ADD | 5-13% | yes | fused, equal (`hc-weight-rounding.cuh`) |
| expert choice, all score forms, up to 32 used experts | softmax and weight sums in another order, division as a product | 14-100% of the weights | yes | fused, equal (`topk-moe-kd.cuh`) |
| expert choice with more than 32 used experts | as above | not measured | yes | single kernels |
| RMS_NORM, MUL, ROPE (also with SET_ROWS or CPY), rows of up to 2048 values | another order of the sum of squares, FFMA of the product into the rotation | 14-39% | yes | fused, equal (`norm-rope-kd.cuh`) |
| the same with longer rows, or a row length that is not a multiple of 4 | as above | not measured | yes | single kernels |
| RMS_NORM, MUL, ADD | FFMA of MUL and ADD | 24-30% | no | fused, equal |
| NORM, MUL and NORM, MUL, ADD | another block size for the sums, FFMA | 5-30% | no | fused, equal |
| a norm with a weight or bias of one value | another order of the sum of squares | 16% | no | single kernels |
| MUL, SIN, SQR, MUL, ADD (snake) | FFMA of the last MUL and ADD | 10-12% | no | fused, equal |
| a group that starts with an F16 or BF16 node, except the expert sum | the value in between stayed in F32 | not measured | some | single kernels |
| Inkling: depth mix, loop control, short conv, relative bias and table | the single path has MUL_MAT nodes, some of them in cuBLAS | not measured | some | unchanged, not equal |

These groups were equal before and are not changed: RMS_NORM with MUL or SCALE; 0017 and 0023 with and without Q8_1; norm, SWIGLU, GEGLU or SCALE and SILU with the Q8_1 rows of the next matmul (kd-fuse, kt-prefill, 0018, 0190, 0191); the shared expert tail; SILU, SIGMOID or SOFTPLUS and MUL, also of a slice; sums of slices; four ADD or MUL in one kernel; ROPE with SET_ROWS or CPY; SCALE, TANH, SCALE; RELU, SQR; SSM_CONV (ADD) SILU; SIGMOID (SCALE) with HC_POST. Every use of `kd_opaque` is in this list: it already keeps the rounding of the MUL node.

`test-exact-fusion` runs every group fused and one node at a time on each GPU and compares all bits. It has to end with `PASS` on SM 6.1.

```sh
cmake --build build --target test-exact-fusion
./build/bin/test-exact-fusion
```
