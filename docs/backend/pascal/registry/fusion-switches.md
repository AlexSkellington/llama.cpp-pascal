# fusion switches

From [fusion.json](fusion.json).

| switch | kind | default | patch | meaning | read at | origin | source |
|---|---|---|---|---|---|---|---|
| `GGML_CUDA_FUSE_STRIDED_GATE` | env | on (=0 off) | fusion-normalize | CONT(strided view) -> silu/sigmoid/softplus -> MUL in one launch (gated-attention output gate) | `ggml/src/ggml-cuda/pascal/fusion/fusion-kd.cuh:959` | #70 | code (read by eye) |
| `GGML_CUDA_FUSE_VIEW_SUM` | env | on (=0 off) | fusion-ops | CONT -> ADD chain over row-strided slices (-> SCALE) in one launch | `ggml/src/ggml-cuda/pascal/fusion/fusion-kd.cuh:1026` | #70 | code (read by eye) |
| `GGML_CUDA_INKLING_SHORT_CONV_IN_PLACE` | env | on (only the exact string '0' disables) | fusion-ops | Inkling short-conv fusion allowed with in-place one-token history on sm_61 | `ggml/src/ggml-cuda/inkling2.cu:1288` | pascal | ledger |
| `GGML_CUDA_KD_BCAST` | env | on (=0 off) | fusion-ops | sm_61 broadcast binary-op kernel (kd) | `ggml/src/ggml-cuda/binbcast.cu:360` | pascal | code (read by eye) |
| `GGML_CUDA_KD_FUSE_GLU` | env | on (=0 off) | fusion-normalize | kd graph fusion: GLU step | `ggml/src/ggml-cuda/pascal/fusion/fusion-kd.cuh:448` | pascal | code (read by eye) |
| `GGML_CUDA_KD_FUSE_NORM` | env | on (=0 off) | fusion-normalize | kd graph fusion: norm step | `ggml/src/ggml-cuda/pascal/fusion/fusion-kd.cuh:446` | pascal | code (read by eye) |
| `GGML_CUDA_KD_FUSE_SHEXP` | env | on (=0 off) | fusion-matvec | kd graph fusion: shared-expert step | `ggml/src/ggml-cuda/pascal/fusion/fusion-kd.cuh:447` | pascal | code (read by eye) |
| `GGML_CUDA_KD_FUSE_SILU` | env | on (=0 off) | fusion-normalize | kd graph fusion: SILU step | `ggml/src/ggml-cuda/pascal/fusion/fusion-kd.cuh:445` | pascal | code (read by eye) |
| `GGML_CUDA_KD_MOEWR` | env | on (=0 off) | fusion-matvec | sm_61 MoE weighted reduction kernel (expert outputs x scale x weight, summed per token) | `ggml/src/ggml-cuda/moe-weighted-reduction.cu:10` | pascal | code (read by eye) |
| `GGML_CUDA_KD_USTRIDED` | env | on (=0 off) | fusion-ops | sm_61 unary op on strided input without a copy | `ggml/src/ggml-cuda/unary.cu:198` | pascal | code (read by eye) |
| `GGML_CUDA_KTP_CONCAT` | env | on (=0 off) | fusion-ops | kt-prefill: sm_61 CONCAT along dim 0 with strided src1 | `ggml/src/ggml-cuda/concat.cu:306` | pascal | code (read by eye) |
| `GGML_CUDA_KTP_FUSE_NORM` | env | on (=0 off) | fusion-normalize | kt-prefill: RMS_NORM -> MUL -> MUL_MAT (MMQ, >= 128 cols): the norm writes the Q8_1 activation, same values and order | `ggml/src/ggml-cuda/pascal/fusion/fusion-kd.cuh:831` | pascal | code (read by eye) |
| `GGML_CUDA_LP0018` | env | on | fusion-matvec | one Q8_1 activation shared by every MMVQ consumer of the same input (dense groups up to 8, MoE adjacent pair) | `ggml/src/ggml-cuda/pascal/fusion/fusion-kd.cuh:84` | pascal | ledger |
| `GGML_CUDA_LP0023` | env | on | fusion-normalize | RMS_NORM -> MUL -> SILU(gate) -> MUL in one kernel (GDN output norm), original reduction order | `ggml/src/ggml-cuda/fusion.cu:2250` | pascal | ledger |
| `GGML_CUDA_LP0023_Q8` | env | on (kd_env_on) | fusion-normalize | 0023 kernel also writes the Q8_1 activation of the following ssm_out MMVQ (128 columns, sm_61) | `ggml/src/ggml-cuda/fusion.cu:2264` | pascal | ledger |
| `GGML_CUDA_LP0023_SIG` | env | on | fusion-normalize | sigmoid-gated variant of 0023 (Qwen4 GDN output norm), same kernel with op_sigmoid | `ggml/src/ggml-cuda/pascal/fusion/norm-add-gdn.cuh:266` | pascal | ledger |
| `GGML_CUDA_LP0025` | env | on | fusion-ops | packed-row CONCAT path for narrow (ne0<=32, ne1>=128) dim-0 concats | `ggml/src/ggml-cuda/pascal/fusion/concat-ktp.cuh:72` | pascal | ledger |
| `GGML_CUDA_LP0148_N1` | env | on (=0 min 2 columns) | fusion-matvec | 0018 groups also for single-column (decode) consumers | `ggml/src/ggml-cuda/pascal/fusion/fusion-kd.cuh:53` | pascal | ledger |
| `GGML_CUDA_LP0158` | env | on | fusion-ops | IQ4_NL SET_ROWS with one warp per 32-value block (KV-cache writes), bit-identical | `ggml/src/ggml-cuda/pascal/fusion/set-rows-iq4nl.cuh:5` | pascal | ledger |
| `GGML_CUDA_LP0192` | env | off (=1 on) | fusion-matvec | two dense MMVQs of one 0018 group in one launch (fusion part: group recording) | `ggml/src/ggml-cuda/pascal/fusion/mmvq-prequant.cuh:34` | pascal | ledger |
| `GGML_CUDA_LP0192_LOG` | env | off | fusion-matvec | two dense MMVQs of one 0018 group in one launch (fusion part: group recording) | `ggml/src/ggml-cuda/pascal/fusion/mmvq-prequant.cuh:69` | pascal | ledger |
| `GGML_CUDA_LP0193` | env | off (=1 on) | fusion-normalize | qwen4exp linear-attention gate chain (ADD->softplus->MUL [+ sigmoid beta]) in one kernel | `ggml/src/ggml-cuda/pascal/fusion/fusion-kd.cuh:762` | pascal | ledger |
| `GGML_CUDA_LP144` | env | on | fusion-ops | Inkling decode depth-mix split over the hidden dimension | `ggml/src/ggml-cuda/inkling2.cu:329` | pascal | ledger |
| `GGML_CUDA_LP146` | env | on | fusion-ops | PAD with narrow rows: one thread per dst element over the flattened dst | `ggml/src/ggml-cuda/pad.cu:69` | pascal | ledger |
| `GGML_CUDA_LP152` | env | on | fusion-ops | PAD -> MUL_MAT -> SUB relative-position bias table in one kernel | `ggml/src/ggml-cuda/pascal/fusion/rel-table.cuh:30` | pascal | ledger |
| `GGML_CUDA_PASCAL_FUSION_MATVEC` | env | auto (existing eligibility and switches) | fusion-matvec | Shared activations, paired projections and fused shared-expert matvec. | `ggml/include/ggml-pascal-modes.h:30` | pascal | code |
| `GGML_CUDA_PASCAL_FUSION_NORMALIZE` | env | auto (existing eligibility and switches) | fusion-normalize | Norm, gate and activation fusion dispatch. | `ggml/include/ggml-pascal-modes.h:22` | pascal | code |
| `GGML_CUDA_PASCAL_FUSION_OPS` | env | auto (existing eligibility and switches) | fusion-ops | View-sum, depth-mix/short-convolution and IQ4_NL cache-write fusions. | `ggml/include/ggml-pascal-modes.h:38` | pascal | code |
