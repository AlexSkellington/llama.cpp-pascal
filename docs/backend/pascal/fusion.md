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
| 0025 | narrow-row-concat | CONCAT along dim 0: packed-row path for narrow rows (ne0<=32, ne1>=128), and a tiled kernel for two transposed sources, the conv input of recurrent layers as soon as drafting asks for token rollback; the narrow rows, the general kernel, the row copies of one matrix, the transposed copy and the expert selection (softmax scores, up to 32 used experts, no bias or groups) use short code: each launch fetches its code again | `GGML_CUDA_LP0025`, `GGML_CUDA_LP0025_TRACE`, `LLAMA_PASCAL_OFF=0025` | yes | default-on |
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
| 0251 | exact-moe-reduction | Preserve intermediate rounding in the SM 6.1 fused MoE weighted reduction. | `GGML_CUDA_EXACT_MOE_WR`, `LLAMA_PASCAL_ON=0251` | yes | opt-in |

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

Set `GGML_CUDA_EXACT_MOE_WR=1` on SM 6.1 to preserve the rounding of the
separate multiply and add nodes, including BF16 intermediate storage.
Run the standalone test with the same fast-math flags as the production
kernels.

```sh
nvcc -arch=sm_61 -std=c++17 -O3 --use_fast_math \
    tests/pascal/fusion/moe-wr-rounding.cu -o test-moe-wr-rounding
./test-moe-wr-rounding
```
