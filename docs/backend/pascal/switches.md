

## mmvq

Quantized mat-vec (MMVQ, MMVF) launch shapes, tables and vec-dot widths. Page: [mmvq.md](mmvq.md).

| switch | kind | default | patch | meaning | read at | origin | source |
|---|---|---|---|---|---|---|---|
| `GGML_CUDA_KD_KT` | env | 1 | kd-kt | IQ4_XS K=256 dense: 1 warp, 4 lane groups of 8 | `ggml/src/ggml-cuda/pascal/mmvq/mmvq-kt.cuh:95` | pascal | ledger |
| `GGML_CUDA_KD_MMVF` | env | 1 | kd-mmvf | kd-mmvf: unrolled K=2048 F32/F16/BF16 matvec with R rows per block | `ggml/src/ggml-cuda/pascal/mmvq/mmvf-kd.cuh:217` | pascal | ledger |
| `GGML_CUDA_KD_MMVF_R` | env | -1 (table) | kd-mmvf | kd-mmvf: unrolled K=2048 F32/F16/BF16 matvec with R rows per block | `ggml/src/ggml-cuda/pascal/mmvq/mmvf-kd.cuh:228` | pascal | ledger |
| `GGML_CUDA_KD_MOE` | env | 1 | kd-moe | kd-moe MoE launch shape (rpb/swap/w8/minb) for IQ4_XS K=2048 and Q4_K K=256 | `ggml/src/ggml-cuda/pascal/mmvq/mmvq-kd-moe.cuh:13` | pascal | ledger |
| `GGML_CUDA_KD_MOE_CFG` | env | unset (table: ncols 2..3 -> 4,1,1,1) | kd-moe, pf-moe-rpb8 | kd-moe MoE launch shape (rpb/swap/w8/minb) for IQ4_XS K=2048 and Q4_K K=256 | `ggml/src/ggml-cuda/pascal/mmvq/mmvq-kd-moe.cuh:16` | pascal | ledger |
| `GGML_CUDA_KSCALE_INT_VMMQ` | build macro | undefined (build-time off-switch) | 0117b | sm_61 mat-vec K-quant scale multiply in fp32 (vmmq_kscale_t) | `ggml/src/ggml-cuda/vecdotq.cuh:455` | pascal | ledger |
| `GGML_CUDA_KT_MMVQ` | env | 1 | kt, sam-qwen4-shapes | kt: per-shape dense MMVQ launch shapes on sm_61 (kt_table) | `ggml/src/ggml-cuda/pascal/mmvq/mmvq-kt.cuh:61` | pascal | ledger |
| `GGML_CUDA_LP0080` | env | 1 | 0080 | MMVF for Pascal small F32 matrices at 4..8 tokens | `ggml/src/ggml-cuda/mmvf.cu:1182` | pascal | ledger |
| `GGML_CUDA_LP145` | env | 1 | 0145 | Tiny-K single-column MMVQ tier for IQ4_NL/IQ4_XS/Q8_0 | `ggml/src/ggml-cuda/pascal/mmvq/mmvq-lp72.cuh:53` | pascal | ledger |
| `GGML_CUDA_LP166_RPB` | env | -1 (use LP166_DEFAULT_RPB: ncols 1 -> 0/off, 2..3 -> 2) | 0166 | Q8_0 K=256 (8 blocks) dense 1..3 col: 1 warp, rpb from LP166 | `ggml/src/ggml-cuda/pascal/mmvq/mmvq-kt.cuh:84` | pascal | ledger |
| `GGML_CUDA_MMQ_MAGIC_I2F` | build macro | undefined (build-time) | pf-magic | pf-magic: magic-float I2F in Q4_K/Q5_K/Q6_K MMQ dots | `ggml/src/ggml-cuda/vecdotq.cuh:472` | pascal | ledger |
| `GGML_CUDA_MMVQ_LOWBIT` | env | off (=1 dot products, =2 also grid tables in shared memory) | 0220 | Alex_C.T low-bit MMVQ dot products for IQ2_XXS/XS/S and IQ3_XXS/S, same result bits | `ggml/src/ggml-cuda/mmvq.cu:58` | pascal | code |
| `GGML_CUDA_PASCAL_BF16_MMVF` | env | 1 | pascal-bf16-mmvf | BF16 narrow matvec for sm_61 (K=256, 8192 rows, 1..4 cols) | `ggml/src/ggml-cuda/mmvf.cu:1025` | pascal | ledger |
| `GGML_CUDA_PF_DENSE_RPB` | env | 0,0,0 | pf-rpb | pf-rpb: dense IQ4_XS K>=2048 rows-per-block override at 1..3 cols | `ggml/src/ggml-cuda/pascal/mmvq/mmvq-kt.cuh:70` | pascal | ledger |
| `KD_KT_IQ4_ENTRIES` | build macro | build-time macro | kd-kt | IQ4_XS K=256 dense: 1 warp, 4 lane groups of 8 | `ggml/src/ggml-cuda/mmvq.cu:1716` | pascal | ledger |
| `KD_MMVF_TABLE` | build macro | build-time macro | kd-mmvf | kd-mmvf: unrolled K=2048 F32/F16/BF16 matvec with R rows per block | `ggml/src/ggml-cuda/mmvf.cu:774` | pascal | ledger |
| `KD_MOE_TABLE` | build macro | build-time macro | kd-moe | kd-moe MoE launch shape (rpb/swap/w8/minb) for IQ4_XS K=2048 and Q4_K K=256 | `ggml/src/ggml-cuda/mmvq.cu:16` | pascal | ledger |
| `LP145_NW/RPB/MAXPASS` | build macro | unset (build-time; optional mmvq-lp145.h, absent) | 0145 | Tiny-K single-column MMVQ tier for IQ4_NL/IQ4_XS/Q8_0 | `ggml/src/ggml-cuda/mmvq.cu:538` | pascal | ledger |
| `LP166_DEFAULT_RPB` | build macro | build-time macro | 0166 | Q8_0 K=256 (8 blocks) dense 1..3 col: 1 warp, rpb from LP166 | `ggml/src/ggml-cuda/mmvq.cu:1713` | pascal | ledger |
| `LP72_NW/RPB/MMAX/KMAX` | build macro | 1/2/512/512 (build-time) | 0072 | IQ4_XS small-matrix (rows<=512 or K<=512) 4..8 token shape: 1 warp x 2 rows | `ggml/src/ggml-cuda/mmvq.cu:519` | pascal | ledger |
| `LP83_NW/LP83_RPB` | build macro | 1/4 (build-time; optional lp83-knobs.h, absent) | 0083 | IQ4_XS large matrix 4..8 tokens: 1 warp x 4 rows | `ggml/src/ggml-cuda/mmvq.cu:8` | pascal | ledger |
| `LP84` | build macro | 1 (build-time) | 0084 | Dense IQ4_XS MMVQ: decode each weight block once for 2..6 tokens (PR #21) | `ggml/src/ggml-cuda/mmvq.cu:841` | pascal | ledger |
| `LP84_MAXN` | build macro | 6 (build-time) | 0084 | Dense IQ4_XS MMVQ: decode each weight block once for 2..6 tokens (PR #21) | `ggml/src/ggml-cuda/mmvq.cu:844` | pascal | ledger |
| `MMVQ_MOE_MAX_BATCH_SIZE` | build macro | 16 (build-time #ifndef) | 0062 | MoE MMVQ token cap separate from dense (MMVQ_MOE_MAX_BATCH_SIZE=16) + sm_61 per-type MoE caps | `ggml/src/ggml-cuda/fusion.cu:2718` | pascal | ledger |

## mmq

Quantized mat-mat (MMQ) Pascal DP4A tiles and conversion. Page: [mmq.md](mmq.md).

| switch | kind | default | patch | meaning | read at | origin | source |
|---|---|---|---|---|---|---|---|
| `GGML_CUDA_ALEX_C_T_SPLIT` | env | 1 | 0210 | Split MUL_MAT launches with fewer tiles than SMs into equal K ranges on Pascal (Alex_C.T) | `ggml/src/ggml-cuda/mmq.cu:30` | pascal | code |
| `GGML_CUDA_KTP_MMQ_Q5` | env | 1 | kt-prefill | kt-prefill: Qwen4 dense MMQ tile overrides + batched quantize | `ggml/src/ggml-cuda/mmq.cu:545` | pascal | ledger |
| `GGML_CUDA_KTP_MMQ_Q6` | env | 1 | kt-prefill | kt-prefill: Qwen4 dense MMQ tile overrides + batched quantize | `ggml/src/ggml-cuda/mmq.cu:546` | pascal | ledger |
| `GGML_CUDA_KTP_MMQ_Q8` | env | 1 | kt-prefill | kt-prefill: Qwen4 dense MMQ tile overrides + batched quantize | `ggml/src/ggml-cuda/mmq.cu:544` | pascal | ledger |
| `GGML_CUDA_KTP_MOE_PAIR` | env | on (=0 off) |  | kt-prefill: pair adjacent MUL_MAT_ID launches on sm_61 | `ggml/src/ggml-cuda/pascal/mmq/ggml-cuda-moe-pair.cuh:25` | pascal | code (read by eye) |
| `GGML_CUDA_KTP_QUANT` | env | 1 | kt-prefill | kt-prefill: Qwen4 dense MMQ tile overrides + batched quantize | `ggml/src/ggml-cuda/quantize.cu:874` | pascal | ledger |
| `GGML_CUDA_LAB_MMQ_PACK` | env | 0 | lab-mmq-pack | GGML_CUDA_LAB_MMQ_PACK prefill matmul pairs sharing one Q8_1 pack | `ggml/src/ggml-cuda/ggml-cuda.cu:2999` | pascal | ledger |
| `GGML_CUDA_LP0068` | env | 1 | 0068 | MoE K-quant MMQ 128-thread launch bounds (GGML_PREC_Q8_LPMOE) | `ggml/src/ggml-cuda/mmq.cu:529` | pascal | ledger |
| `GGML_CUDA_MMQ_ROW_INNERMOST` | env | 1 | row-innermost | Row-innermost MoE MMQ grid order (PascalForge P1) | `ggml/src/ggml-cuda/mmq.cu:22` | pascal | ledger |
| `GGML_CUDA_PASCAL_IQ4_WIDE` | env | off (=1 on) |  | opt-in: wider IQ4_XS to F16/F32 dequantization on sm_61 (Strata-derived, MIT notice kept) | `ggml/src/ggml-cuda/convert.cu:449` | #70 | code (read by eye) |
| `GGML_CUDA_PF_MOE_JWIDE` | env | 0 | pf-moe-jwide | pf-moe-jwide: widen MoE MMQ J target 1.5x on sm_61 | `ggml/src/ggml-cuda/mmq.cu:585` | pascal | ledger |
| `KTP_QUANT_NT` | build macro | 4 (build-time) | kt-prefill | kt-prefill: Qwen4 dense MMQ tile overrides + batched quantize | `ggml/src/ggml-cuda/quantize.cu:787` | pascal | ledger |
| `LP70_IQ4_JMAX` | build macro | 32 (build-time) | 0070 | 0068 extended to IQ4_XS | `ggml/src/ggml-cuda/mmq.cuh:224` | pascal | ledger |
| `LP70_IQ4_NT/OCC/I/JMAX` | build macro | 128/3/64/32 (build-time) | 0068 | MoE K-quant MMQ 128-thread launch bounds (GGML_PREC_Q8_LPMOE) | `ggml/src/ggml-cuda/mmq.cuh:215` | pascal | ledger |
| `GGML_CUDA_DP2A_PREFILL` | env | off (=1 batches of 64+, N = smallest batch) | 0221 | Alex_C.T DP2A prefill matmul: Q8_0 weights x int16 activations (W8A16) | `ggml/src/ggml-cuda/pascal/mmq/alex-c-t-dp2a.cu:441` | pascal | code |
| `GGML_CUDA_DP2A_PREFILL_PREFETCH` | env | 1 (=0 off) | 0221 | register prefetch of the next weight stage in the Alex_C.T DP2A prefill matmul (0221) | `ggml/src/ggml-cuda/pascal/mmq/alex-c-t-dp2a.cu:433` | pascal | code |
| `GGML_CUDA_DP2A_W4A16` | env | auto (on for native F16 src1 N>=16; follows GGML_CUDA_DP2A_PREFILL for F32 src1; =0 off, =1 N>=64, =N min batch) | 0232 | Alex_C.T DP2A W4A16 prefill matmul (Q4_0/Q4_K/IQ4_XS x int16) and native F16 A16 activation routing (0232) | `ggml/src/ggml-cuda/pascal/mmq/alex-c-t-dp2a.cu:450` | pascal | code |
| `GGML_CUDA_FFMA_PASCAL` | env | 1 (=0 off) | 0233 | Pascal Tier-3 FP32/FFMA fused matmul (generalized kd-mmvf N=1..8/K%512==0 + zero-dequant F16/BF16/F32 FFMA N=9..160) (0233) | `ggml/src/ggml-cuda/pascal/mmq/alex-c-t-ffma.cu:416`<br>`ggml/src/ggml-cuda/pascal/mmvq/mmvf-kd.cuh:187` | pascal | code |

## fattn

Flash attention: DP4A prefill and decode tiles, pre-passes, kernel choice, attention allocator. Page: [fattn.md](fattn.md).

| switch | kind | default | patch | meaning | read at | origin | source |
|---|---|---|---|---|---|---|---|
| `GGML_CUDA_LP0022` | env | on | 0022 | F16 K/V (vision) launches start at parallel_blocks=1 when the KV-split fp32 temporary would not fit with a 256 MiB margin | `ggml/src/ggml-cuda/fattn-common.cuh:749` | pascal | ledger |
| `GGML_CUDA_LP0024` | env | on | 0024 | GQA-6 fold layout: six real heads packed into the 8-column tile for 1-3 token q8_0 decode (lpt_flash_attn_tile fold_gqa) + launch_fattn fold_gqa template | `ggml/src/ggml-cuda/pascal/fattn/fattn-tile-lpt.cuh:2215`<br>`ggml/src/ggml-cuda/pascal/fattn/fattn-tile-lpt.cuh:2417` | pascal | ledger |
| `GGML_CUDA_LP0024_MIN_KV` | env | 0 (was 1024 until 12-20) | 0024 | GQA-6 fold layout: six real heads packed into the 8-column tile for 1-3 token q8_0 decode (lpt_flash_attn_tile fold_gqa) + launch_fattn fold_gqa template | `ggml/src/ggml-cuda/pascal/fattn/fattn-tile-lpt.cuh:2220` | pascal | ledger |
| `GGML_CUDA_LP0027` | env | on | 0027 | DP4A prefill kernel (lpdp4a_tile, int8 Q blocks, FP32 softmax) for head 256 q8_0 K/V, >=128 queries, >=1024 KV | `ggml/src/ggml-cuda/pascal/fattn/fattn-tile-lpt.cuh:2150` | pascal | ledger |
| `GGML_CUDA_LP0031` | env | on | 0031 | DP4A Q.K decode / MTP-verify route (<128 queries) for q8_0 K and q8_0/q4_0 V with a KV gate of 1024/2048/4096 | `ggml/src/ggml-cuda/pascal/fattn/fattn-tile-lpt.cuh:2377` | pascal | ledger |
| `GGML_CUDA_LP0031_MAX_TOKENS` | env | 127 | 0031 | DP4A Q.K decode / MTP-verify route (<128 queries) for q8_0 K and q8_0/q4_0 V with a KV gate of 1024/2048/4096 | `ggml/src/ggml-cuda/pascal/fattn/fattn-tile-lpt.cuh:2379` | pascal | ledger |
| `GGML_CUDA_LP0031_MIN_KV` | env | -1 = no floor (was 1024/2048/4096 rows by batch size until 12-20) | 0031 | DP4A Q.K decode / MTP-verify route (<128 queries) for q8_0 K and q8_0/q4_0 V with a KV gate of 1024/2048/4096 | `ggml/src/ggml-cuda/pascal/fattn/fattn-tile-lpt.cuh:2378` | pascal | ledger |
| `GGML_CUDA_LP0067` | env | on | 0067 | long-context GQA-6 decode on the DP4A tile using the 0024 fold layout | `ggml/src/ggml-cuda/pascal/fattn/fattn-tile-lpt.cuh:2418`<br>`ggml/src/ggml-cuda/pascal/fattn/fattn-tile-lpt.cuh:3080` | pascal | ledger |
| `GGML_CUDA_LP0071` | env | on | 0071 | q8_0 K + q4_0 V on every lab q8 route (q4 V loader, V8T q4 decode, v_q4 kernels) | `ggml/src/ggml-cuda/pascal/fattn/fattn-tile-lpt.cuh:2133` | pascal | ledger |
| `GGML_CUDA_LP0079` | env | on | 0079 | 1-2 token batches with a quantized KV use the lab tile/DP4A kernels instead of vec when those read the cache directly | `ggml/src/ggml-cuda/fattn.cu:1079` | pascal | ledger |
| `GGML_CUDA_LP0108` | env | off | 0108, PR#28 | allocator: do not reserve F16 K/V workspace for the native DP4A prefill routes (opt-in) | `ggml/src/ggml-cuda/fattn.cu:1111` | pascal | ledger |
| `GGML_CUDA_LP0111` | env | on | 0111 | low-bit KV (q4_0/q4_1/q5_0/q5_1/iq4_nl, mixed with q8_0) on the Pascal DP4A decode/verify/fold/prefill routes; IQ4_NL as an FA KV type | `ggml/src/ggml-cuda/pascal/fattn/fattn-tile-lpt.cuh:2341` | pascal | ledger |
| `GGML_CUDA_FATTN_DP2A_PV` | env | off (=1 on) | 0256 | opt-in: decode and MTP-verify attention with P.V on DP2A (INT16 P x INT8 V) for IQ4_NL and Q8_0 caches, head 128 and 256 | `ggml/src/ggml-cuda/pascal/fattn/alexct-fattn-dp2a-pv.cu:21` | pascal | code |
| `GGML_CUDA_LP0201` | env | on (=0 off) | 0201 | hidden keys (masked from every row) do not set the DP4A prefill V8T scale; =0 for an A/B against the old pre-pass | `ggml/src/ggml-cuda/pascal/fattn/fattn-tile-lpt.cuh:2597` | pascal | code (read by eye) |
| `GGML_CUDA_PASCAL_DUAL_KV_STAGING` | env | on | GGML_CUDA_PASCAL_DUAL_KV_STAGING, PR#32 | opt-out for #32/#34/#35 staged Q8 prefill | `ggml/src/ggml-cuda/pascal/fattn/fattn-tile-lpt.cuh:2852` | pascal | ledger |
| `GGML_CUDA_PASCAL_IQ4_NL_STAGED_PREFILL` | env | on | GGML_CUDA_PASCAL_IQ4_NL_STAGED_PREFILL, PR#37 | opt-out for #37 staged IQ4_NL-V prefill | `ggml/src/ggml-cuda/pascal/fattn/fattn-tile-lpt.cuh:2915` | pascal | ledger |
| `GGML_CUDA_PASCAL_PACK_PAIR` | env | off (=1 on) | 0111 | opt-in: pack the IQ4_NL K and V pre-pass tiles of the 0111 prefill in one launch (Strata-derived); hidden keys are zero (0201) | `ggml/src/ggml-cuda/pascal/fattn/fattn-tile-lpt.cuh:2732` | #70 | code (read by eye) |
| `GGML_CUDA_PASCAL_Q8_SHORT_TILES` | env | on | 0111, GGML_CUDA_PASCAL_Q8_SHORT_TILES, PR#30 | low-bit KV (q4_0/q4_1/q5_0/q5_1/iq4_nl, mixed with q8_0) on the Pascal DP4A decode/verify/fold/prefill routes; IQ4_NL as an FA KV type | `ggml/src/ggml-cuda/pascal/fattn/fattn-tile-lpt.cuh:2277`<br>`ggml/src/ggml-cuda/pascal/fattn/fattn-tile-lpt.cuh:2449` | pascal | ledger |
| `GGML_CUDA_PASCAL_Q8_VERIFY_TILES` | env | on | 0111, GGML_CUDA_PASCAL_Q8_VERIFY_TILES, PR#31 | low-bit KV (q4_0/q4_1/q5_0/q5_1/iq4_nl, mixed with q8_0) on the Pascal DP4A decode/verify/fold/prefill routes; IQ4_NL as an FA KV type | `ggml/src/ggml-cuda/pascal/fattn/fattn-tile-lpt.cuh:2295`<br>`ggml/src/ggml-cuda/pascal/fattn/fattn-tile-lpt.cuh:2453` | pascal | ledger |
| `GGML_CUDA_PASCAL_SHORT_TILE_MIN_KV` | env | 8192 (32 to 8192, steps of 32) | PR#30, PR#31 | smallest KV length that uses the 1/2/3-query DP4A tiles. A start below 8192 changes the last digits of the attention result, so check the model's output first. Any other value: one warning and 8192. The caches of this route are multiples of 256 rows long, so 4000 acts like 4096. GQA 6 with K and V in q8_0 starts at 4096 (0067), so a lower value changes nothing there. K in q8_0 with V in q4_0 has no short tiles | `ggml/src/ggml-cuda/pascal/fattn/fattn-tile-lpt.cuh:2259` | pascal | code (read by eye) |
| `GGML_CUDA_PASCAL_STAGED_PREFILL_WIDE` | env | off (=1 on) | PR#32 | opt-in, unmeasured: stage any nq >= 128 and lift the 262144-row cap of the staged-V prefill shape | `ggml/src/ggml-cuda/pascal/fattn/fattn-tile-lpt.cuh:2793` | #70 | code (read by eye) |
| `GGML_CUDA_TILE_FUSED_Q8` | env | on | fused-q8 | GGML_CUDA_TILE_FUSED_Q8*: fused q8_0 (and q4_0 V) loads in the forked FP32 tile kernel lpt_flash_attn_tile (no F16 conversion) for <=16 tokens | `ggml/src/ggml-cuda/pascal/fattn/fattn-tile-lpt.cuh:2188` | pascal | ledger |
| `GGML_CUDA_TILE_FUSED_Q8_D512` | env | on | 0051, fused-q8 | head 512 on the fused q8_0 FP32 tile (Gemma task models) | `ggml/src/ggml-cuda/pascal/fattn/fattn-tile-lpt.cuh:2200` | pascal | ledger |
| `GGML_CUDA_TILE_FUSED_Q8_MAX_TOKENS` | env | 16 | fused-q8 | GGML_CUDA_TILE_FUSED_Q8*: fused q8_0 (and q4_0 V) loads in the forked FP32 tile kernel lpt_flash_attn_tile (no F16 conversion) for <=16 tokens | `ggml/src/ggml-cuda/pascal/fattn/fattn-tile-lpt.cuh:2195` | pascal | ledger |

## fusion

CUDA graph fusions (norm, gate, Q8 sharing, KD/KTP fusions, element-wise ops). Page: [fusion.md](fusion.md).

| switch | kind | default | patch | meaning | read at | origin | source |
|---|---|---|---|---|---|---|---|
| `GGML_CUDA_FUSE_STRIDED_GATE` | env | on (=0 off) |  | CONT(strided view) -> silu/sigmoid/softplus -> MUL in one launch (gated-attention output gate) | `ggml/src/ggml-cuda/pascal/fusion/fusion-kd.cuh:947` | #70 | code (read by eye) |
| `GGML_CUDA_FUSE_VIEW_SUM` | env | on (=0 off) |  | CONT -> ADD chain over row-strided slices (-> SCALE) in one launch | `ggml/src/ggml-cuda/pascal/fusion/fusion-kd.cuh:1011` | #70 | code (read by eye) |
| `GGML_CUDA_INKLING_SHORT_CONV_IN_PLACE` | env | on (only the exact string '0' disables) | inkling-short-conv-pr39 | Inkling short-conv fusion allowed with in-place one-token history on sm_61 | `ggml/src/ggml-cuda/inkling2.cu:1357` | pascal | ledger |
| `GGML_CUDA_KD_BCAST` | env | on (=0 off) |  | sm_61 broadcast binary-op kernel (kd) | `ggml/src/ggml-cuda/binbcast.cu:360` | pascal | code (read by eye) |
| `GGML_CUDA_KD_FUSE_GLU` | env | on (=0 off) |  | kd graph fusion: GLU step | `ggml/src/ggml-cuda/pascal/fusion/fusion-kd.cuh:441` | pascal | code (read by eye) |
| `GGML_CUDA_KD_FUSE_NORM` | env | on (=0 off) |  | kd graph fusion: norm step | `ggml/src/ggml-cuda/pascal/fusion/fusion-kd.cuh:439` | pascal | code (read by eye) |
| `GGML_CUDA_KD_FUSE_SHEXP` | env | on (=0 off) |  | kd graph fusion: shared-expert step | `ggml/src/ggml-cuda/pascal/fusion/fusion-kd.cuh:440` | pascal | code (read by eye) |
| `GGML_CUDA_KD_FUSE_SILU` | env | on (=0 off) |  | kd graph fusion: SILU step | `ggml/src/ggml-cuda/pascal/fusion/fusion-kd.cuh:438` | pascal | code (read by eye) |
| `GGML_CUDA_KD_MOEWR` | env | on (=0 off) |  | sm_61 MoE weighted reduction kernel (expert outputs x scale x weight, summed per token) | `ggml/src/ggml-cuda/moe-weighted-reduction.cu:10` | pascal | code (read by eye) |
| `GGML_CUDA_KD_USTRIDED` | env | on (=0 off) |  | sm_61 unary op on strided input without a copy | `ggml/src/ggml-cuda/unary.cu:195` | pascal | code (read by eye) |
| `GGML_CUDA_KTP_CONCAT` | env | on (=0 off) |  | kt-prefill: sm_61 CONCAT along dim 0 with strided src1 | `ggml/src/ggml-cuda/concat.cu:306` | pascal | code (read by eye) |
| `GGML_CUDA_KTP_FUSE_NORM` | env | on (=0 off) |  | kt-prefill: RMS_NORM -> MUL -> MUL_MAT (MMQ, >= 128 cols): the norm writes the Q8_1 activation, same values and order | `ggml/src/ggml-cuda/pascal/fusion/fusion-kd.cuh:819` | pascal | code (read by eye) |
| `GGML_CUDA_LP0018` | env | on | 0018 | one Q8_1 activation shared by every MMVQ consumer of the same input (dense groups up to 8, MoE adjacent pair) | `ggml/src/ggml-cuda/pascal/fusion/fusion-kd.cuh:80` | pascal | ledger |
| `GGML_CUDA_LP0023` | env | on | 0023 | RMS_NORM -> MUL -> SILU(gate) -> MUL in one kernel (GDN output norm), original reduction order | `ggml/src/ggml-cuda/fusion.cu:2098` | pascal | ledger |
| `GGML_CUDA_LP0023_Q8` | env | on (kd_env_on) | 0023d | 0023 kernel also writes the Q8_1 activation of the following ssm_out MMVQ (128 columns, sm_61) | `ggml/src/ggml-cuda/fusion.cu:2112` | pascal | ledger |
| `GGML_CUDA_LP0023_SIG` | env | on | 0023b | sigmoid-gated variant of 0023 (Qwen4 GDN output norm), same kernel with op_sigmoid | `ggml/src/ggml-cuda/pascal/fusion/norm-add-gdn.cuh:266` | pascal | ledger |
| `GGML_CUDA_LP0025` | env | on | 0025 | packed-row CONCAT path for narrow (ne0<=32, ne1>=128) dim-0 concats | `ggml/src/ggml-cuda/pascal/fusion/concat-ktp.cuh:72` | pascal | ledger |
| `GGML_CUDA_LP0148_N1` | env | on (=0 min 2 columns) | 0148 | 0018 groups also for single-column (decode) consumers | `ggml/src/ggml-cuda/pascal/fusion/fusion-kd.cuh:53` | pascal | ledger |
| `GGML_CUDA_LP0158` | env | on | 0158 | IQ4_NL SET_ROWS with one warp per 32-value block (KV-cache writes), bit-identical | `ggml/src/ggml-cuda/pascal/fusion/set-rows-iq4nl.cuh:5` | pascal | ledger |
| `GGML_CUDA_LP0192` | env | off (=1 on) | 0192 | two dense MMVQs of one 0018 group in one launch (fusion part: group recording) | `ggml/src/ggml-cuda/pascal/fusion/mmvq-prequant.cuh:32` | pascal | ledger |
| `GGML_CUDA_LP0192_LOG` | env | off | 0192 | two dense MMVQs of one 0018 group in one launch (fusion part: group recording) | `ggml/src/ggml-cuda/pascal/fusion/mmvq-prequant.cuh:66` | pascal | ledger |
| `GGML_CUDA_LP0193` | env | off (=1 on) | 0193 | qwen4exp linear-attention gate chain (ADD->softplus->MUL [+ sigmoid beta]) in one kernel | `ggml/src/ggml-cuda/pascal/fusion/fusion-kd.cuh:750` | pascal | ledger |
| `GGML_CUDA_LP144` | env | on | 0144 | Inkling decode depth-mix split over the hidden dimension | `ggml/src/ggml-cuda/inkling2.cu:335` | pascal | ledger |
| `GGML_CUDA_LP146` | env | on | 0146 | PAD with narrow rows: one thread per dst element over the flattened dst | `ggml/src/ggml-cuda/pad.cu:69` | pascal | ledger |
| `GGML_CUDA_LP152` | env | on | 0152 | PAD -> MUL_MAT -> SUB relative-position bias table in one kernel | `ggml/src/ggml-cuda/pascal/fusion/rel-table.cuh:30` | pascal | ledger |

## allreduce

Peer-to-peer all-reduce and host waits between the two GPUs. Page: [allreduce.md](allreduce.md).

| switch | kind | default | patch | meaning | read at | origin | source |
|---|---|---|---|---|---|---|---|
| `GGML_CUDA_LP0029` | env | on (=0 off) | 0029 | one-shot direct-P2P FP32 all-reduce for small tensors on 2 GPUs (replaces NCCL for decode-size AllReduce) | `ggml/src/ggml-cuda/pascal/allreduce/p2p-allreduce.cu:156` | pascal | ledger |
| `GGML_CUDA_LP0029_BLOCKS` | env | 8 | 0029 | one-shot direct-P2P FP32 all-reduce for small tensors on 2 GPUs (replaces NCCL for decode-size AllReduce) | `ggml/src/ggml-cuda/pascal/allreduce/p2p-allreduce.cu:168` | pascal | ledger |
| `GGML_CUDA_LP0029_MAX` | env | 32768 elements | 0029 | one-shot direct-P2P FP32 all-reduce for small tensors on 2 GPUs (replaces NCCL for decode-size AllReduce) | `ggml/src/ggml-cuda/pascal/allreduce/p2p-allreduce.cu:167` | pascal | ledger |
| `GGML_CUDA_LP0077` | env | unset = LP0077_DEFAULT_MOE(1)/DENSE(1); '1' both, 'moe', 'dense', anything else off | 0077 | direct-P2P int8 (32-elem groups, fp16 scale) all-reduce for large FP32 tensors (prefill), per-architecture | `ggml/src/ggml-cuda/pascal/allreduce/p2p-allreduce.cu:567` | pascal | ledger |
| `GGML_CUDA_LP0077_BLOCKS` | env | 20 | 0077 | direct-P2P int8 (32-elem groups, fp16 scale) all-reduce for large FP32 tensors (prefill), per-architecture | `ggml/src/ggml-cuda/pascal/allreduce/p2p-allreduce.cu:578` | pascal | ledger |
| `GGML_CUDA_LP0077_MAX` | env | 6291456 elements | 0077 | direct-P2P int8 (32-elem groups, fp16 scale) all-reduce for large FP32 tensors (prefill), per-architecture | `ggml/src/ggml-cuda/pascal/allreduce/p2p-allreduce.cu:577` | pascal | ledger |
| `GGML_CUDA_LP0077_MODE` | env | -1 = per arch (MoE 0 linear, dense 2 cube-root); 0/1/2 force | 0077, 0077b | direct-P2P int8 (32-elem groups, fp16 scale) all-reduce for large FP32 tensors (prefill), per-architecture | `ggml/src/ggml-cuda/pascal/allreduce/p2p-allreduce.cu:581` | pascal | ledger |
| `GGML_CUDA_LP0081` | env | on (=0 scalar) | 0081 | 16-byte (float4) P2P payload in the 0029 kernel | `ggml/src/ggml-cuda/pascal/allreduce/p2p-allreduce.cu:199` | pascal | ledger |
| `GGML_CUDA_LP0091` | env | off (=1 on; needs 0077 ready) | 0091 | copy-engine transport for the 0077 int8 all-reduce (quantize, cudaMemcpyPeerAsync, combine) so the AllReduce uses no SMs (for 0090 overlap) | `ggml/src/ggml-cuda/pascal/allreduce/p2p-allreduce.cu:506` | pascal | ledger |
| `GGML_CUDA_LP0199` | env | on (=0 unlimited wait) | 0199 | in-kernel P2P flag wait gives up after ~16 s, process aborts at the next synchronize | `ggml/src/ggml-cuda/pascal/allreduce/p2p-allreduce.cu:33` | pascal | ledger |
| `GGML_CUDA_LP0199_TEST` | env | 0 (test hook: drop rank 1 kernel of the N-th all-reduce) | 0199 | in-kernel P2P flag wait gives up after ~16 s, process aborts at the next synchronize | `ggml/src/ggml-cuda/pascal/allreduce/p2p-allreduce.cu:58` | pascal | ledger |
| `GGML_CUDA_SCHED` | env | unset = driver auto; spin\|yield\|block; other non-empty = cudaDeviceScheduleAuto | 0182 | spin-then-yield in the 0170 pool/waiter; GGML_CUDA_SCHED device schedule flag | `ggml/src/ggml-cuda/ggml-cuda.cu:542` | pascal | ledger |
| `GGML_META_LP170_PURE_US` | env | 50 | 0182 | spin-then-yield in the 0170 pool/waiter; GGML_CUDA_SCHED device schedule flag | `ggml/src/pascal/meta/meta-launch.h:46` | pascal | ledger |
| `GGML_META_LP170_YIELD` | env | on | 0182 | spin-then-yield in the 0170 pool/waiter; GGML_CUDA_SCHED device schedule flag | `ggml/src/pascal/meta/meta-launch.h:42` | pascal | ledger |
| `GGML_CUDA_LP0077_INT16` | env | off | 0250 | Use the optional INT16 payload for SM 6.1 AllReduce: over the copy engines, or direct with GGML_CUDA_LP0091=0. | `ggml/src/ggml-cuda/pascal/allreduce/p2p-allreduce.cu:573` | pascal | code |

## sampling

Sampling on the devices and on the host. Page: [sampling.md](sampling.md).

| switch | kind | default | patch | meaning | read at | origin | source |
|---|---|---|---|---|---|---|---|
| `GGML_CUDA_KTP_TOPK` | env | on (=0 off) |  | kt-prefill: sm_61 radix top-k path | `ggml/src/ggml-cuda/top-k.cu:272` | pascal | code (read by eye) |
| `LLAMA_LP131` | env | on (=0 off) | 0131 | keep the top-k shortcuts under a ban-only (-inf) logit bias | `common/pascal/sampling/sampling-ban-shortcut.h:18` | pascal | ledger |
| `LLAMA_LP135` | env | on | 0135 | GPU top-k also for reduced-vocab MTP draft heads (lists map draft rows to ids) | `src/pascal/sampling/llama-sampling.cpp:101` | pascal | ledger |
| `LLAMA_LP140` | env | on | 0140 | sampler chain + speculative verify on the devices (vLLM-parity placement) | `common/pascal/sampling/sampling-device-chain.h:7`<br>`src/pascal/sampling/llama-sampling.cpp:322` | pascal | ledger |
| `LLAMA_LP140_DRAFT` | env | on | 0140 | sampler chain + speculative verify on the devices (vLLM-parity placement) | `src/pascal/sampling/llama-sampling.cpp:327` | pascal | ledger |
| `LLAMA_LP140_STATS` | env | 4096 | 0140 | sampler chain + speculative verify on the devices (vLLM-parity placement) | `common/pascal/sampling/sampling-device-chain.h:22` | pascal | ledger |
| `LLAMA_LP164` | env | on | 0164 | device sampling on one non-meta CUDA backend (separate drafts, -sm none/layer) | `src/pascal/sampling/llama-sampling.cpp:114` | pascal | ledger |
| `LLAMA_LP66` | env | on | 0066 | GPU top-k candidate lists under tensor split + lazy full-logits fetch | `src/pascal/sampling/llama-sampling.cpp:106` | pascal | ledger |

## indexer

QSA lightning indexer, hybrid index memory and sparse attention. Page: [indexer.md](indexer.md).

| switch | kind | default | patch | meaning | read at | origin | source |
|---|---|---|---|---|---|---|---|
| `GGML_CUDA_LP0186` | env | on | 0186 | sparse masks keep the 0172 live tiles for prompt ubatches >= 1024 rows (they used to lose to the dense KV_max scan) | `ggml/src/ggml-cuda/fattn-common.cuh:975` | pascal | ledger |
| `GGML_CUDA_LP172` | env | on | 0172, 0172-live-tiles | sparse (QSA, n_kv_max>0) masks: per-(query tile, 32-cell) live flags and the DP4A kernels skip dead KV tiles (bit-exact) | `ggml/src/ggml-cuda/fattn-common.cuh:759` | pascal | ledger |
| `GGML_CUDA_LP174` | env | on (only exact leading '0' disables) | 0174 | small-batch lightning indexer over IQ4_NL k-pool rows, one key per thread, bit-exact | `ggml/src/ggml-cuda/pascal/indexer/indexer-iq4nl.cuh:28` | pascal | ledger |
| `LLAMA_IDX_POOLED_COMPACT` | env | off | IDX-POOLED-COMPACT | LLAMA_IDX_POOLED_COMPACT: pooled indexer keys in a per-layer store with one row per pool | `src/llama-memory-hybrid-idx.cpp:126` | pascal | ledger |
| `LLAMA_LP171` | env | on | 0171, 0171b | k-pool mark generations kept in the memory (one vector per idx cache), not rebuilt per batch | `src/llama-memory-hybrid-idx.cpp:957` | pascal | ledger |
| `LLAMA_LP173` | env | on (first char '0' = off) | 0173 | QSA: small batches score k-pool rows in place (no full-context gather per layer) + diagnostics | `src/llama-context.cpp:2569`<br>`src/models/qwen4exp.cpp:1209` | pascal | ledger |
| `LLAMA_LP173_MTP` | env | on (diag) | 0173 | QSA: small batches score k-pool rows in place (no full-context gather per layer) + diagnostics | `src/llama-context.cpp:2569`<br>`src/models/qwen4exp.cpp:1211` | pascal | ledger |
| `LLAMA_QSA_CHUNK` | env | 0 = off (0176d) | 0176, 0176d | QSA scores/selects/attends per token chunk inside a large ubatch | `src/models/qwen4exp.cpp:1684` | pascal | ledger |
| `LLAMA_QSA_CHUNK_KV` | env | 32768 | 0176, 0176c | QSA scores/selects/attends per token chunk inside a large ubatch | `src/models/qwen4exp.cpp:1688` | pascal | ledger |
| `LLAMA_QSA_PREFIX_BYPASS` | env | on (=0 off) | QSA-PREFIX-BYPASS | upstream PR #33873: skip the QSA indexer while every live pool fits in top-k | `src/models/qwen4exp.cpp:830` | pascal | ledger |
| `GGML_CUDA_INDEXER_DP2A` | env | off | 0252 | Stage INT16 queries for the SM 6.1 short-batch indexer. | `ggml/src/ggml-cuda/lightning-indexer.cu:733` | pascal | code |
| `LLAMA_IDX_KV_TYPE` | env | off | 0253 | Set to q8_0 for Qwen4 with IQ4_NL main keys and indexer layers on SM 6.1. | `src/llama-memory-hybrid-idx.cpp:86` | pascal | code |

## gdn

Gated delta net (linear attention) kernels and graph. Page: [gdn.md](gdn.md).

| switch | kind | default | patch | meaning | read at | origin | source |
|---|---|---|---|---|---|---|---|
| `GGML_CUDA_GDN_FUSE` | env | off (=1 on) | upstream-33868 | GDN conv-state / conv-history / prologue fusions (port, opt-in) | `ggml/src/ggml-cuda/pascal/fusion/fusion-graph.cuh:7` | pascal | ledger |
| `GGML_CUDA_KTP_GDN_NC` | env | 64 |  | kt-prefill: state columns per block in the gated delta net kernel (32 = opt-in split, within 0.5 %) | `ggml/src/ggml-cuda/pascal/gdn/gdn-chunked.cuh:430` | pascal | code (read by eye) |
| `GGML_CUDA_LP0049` | env | on | 0049 | chunked gated-delta-net prefill scan for GPUs without the MMA path (>=256 tokens, D=128, grid fits <=2 waves) | `ggml/src/ggml-cuda/pascal/gdn/gdn-chunked.cuh:393` | pascal | ledger |
| `GGML_CUDA_LP0122` | env | on | 0122 | rs-replay GDN without input stores: replay launch then the 85-register plain kernel in place (>=64 tokens) | `ggml/src/ggml-cuda/gated_delta_net.cu:648` | pascal | ledger |
| `LLAMA_CONV_REPLAY_TIME_MAJOR` | env | on (=0 upstream layout) | 0119 | build the rs-replay conv input time-major (one strided concat, no transpose copy) | `src/models/delta-net-base.cpp:187` | pascal | ledger |

## hc

Hyper-connection (HC) fusions. Page: [hc.md](hc.md).

| switch | kind | default | patch | meaning | read at | origin | source |
|---|---|---|---|---|---|---|---|
| `GGML_CUDA_KD_HC` | env | on (=0 off) |  | kd: DSV4 hyper-connection kernels | `ggml/src/ggml-cuda/pascal/hc/hc-kd.cuh:60` | pascal | code (read by eye) |
| `GGML_CUDA_KTP_FUSE_HC` | env | on (=0 off) |  | kt-prefill: Q6_K hc_up MUL_MAT -> DSV4_HC_PRE runs in the MMQ write-back | `ggml/src/ggml-cuda/pascal/fusion/fusion-kd.cuh:860` | pascal | code (read by eye) |
| `GGML_CUDA_LP0190` | env | on (=0 off) | 0190 | qwen4exp hc combine (SIGMOID->SCALE->DSV4_HC_POST) fused into the next norm+Q8_1 kernel | `ggml/src/ggml-cuda/pascal/fusion/alloc-deps.cuh:13`<br>`ggml/src/ggml-cuda/pascal/fusion/fusion-kd.cuh:484` | pascal | ledger |
| `GGML_CUDA_LP0191` | env | on (=0 off) | 0191 | DSV4_HC_PRE also writes the Q8_1 activation for its MMVQ consumers | `ggml/src/ggml-cuda/pascal/fusion/fusion-kd.cuh:607`<br>`ggml/src/ggml-cuda/pascal/fusion/fusion-kd.cuh:673` | pascal | ledger |
| `LLAMA_PLE_CONV_LOW_VRAM` | env | on (=0 off) | 0235 | keep the low-VRAM 3-tap shift loop for Qwen4 PLE conv1d instead of upstream #33380 im2col (+240 MiB/GPU, -255k KV on 2x P5000) (0235) | `src/models/qwen4exp.cpp:2227` | pascal | code |

## meta

Tensor-split meta backend: placement, split rules, staging, launch, plan cache. Page: [meta.md](meta.md).

| switch | kind | default | patch | meaning | read at | origin | source |
|---|---|---|---|---|---|---|---|
| `GGML_CUDA_PLE_TENSOR_GATHER` | env | on | PLE-UVA | with LLAMA_PLE_UVA under -sm tensor each GPU gathers the table rows itself; 0 = the CPU gathers them | `ggml/src/ggml-backend.cpp:1543`<br>`src/llama-model.cpp:2305` | pascal | code |
| `GGML_META_LP169` | env | 2 (0 off, 1 async copy per input, 2 scatter kernel; any other value acts as 1) | 0169, 0169b | deferred upload of small MIRRORED compute-buffer inputs, staged on the host and uploaded at the next meta graph_compute | `ggml/src/pascal/meta/meta-input-staging.h:80` | pascal | ledger |
| `GGML_META_LP169_MAX` | env | 262144 bytes | 0169, 0169e | deferred upload of small MIRRORED compute-buffer inputs, staged on the host and uploaded at the next meta graph_compute | `ggml/src/pascal/meta/meta-input-staging.h:95` | pascal | ledger |
| `GGML_META_LP170` | env | 2 (0 off, 1 first subgraph only, 2 every subgraph, 3 whole-graph per-device threads; >=4 acts as 2, <0 as 0) | 0170, 0170b | concurrent per-device graph launch: worker threads launch devices 1.. while main thread launches device 0 | `ggml/src/pascal/meta/meta-launch.h:19` | pascal | ledger |
| `GGML_META_LP170_MAX_NE` | env | 65536 | 0170e | launch threads only for decode-sized graphs (first AllReduce tensor <= GGML_META_LP170_MAX_NE) | `ggml/src/pascal/meta/meta-launch.h:27` | pascal | ledger |
| `GGML_META_LP170_QUEUE` | env | 1 | 0170 | one launch thread takes prompt graphs without outputs, the caller prepares the next graph meanwhile; 0 = the caller launches them | `ggml/src/pascal/meta/meta-launch-queue.h:10` | pascal | ledger |
| `GGML_META_LP170_SPIN_US` | env | 3000 | 0170 | concurrent per-device graph launch: worker threads launch devices 1.. while main thread launches device 0 | `ggml/src/pascal/meta/meta-launch.h:31` | pascal | ledger |
| `GGML_META_PLAN_BY_GRAPH` | env | on (=0 LRU eviction) | 0185b | plan-by-graph relabels only buffers the graph uses now (fix use of freed buffers) | `ggml/src/ggml-backend-meta.cpp:3004` | pascal | ledger |
| `LLAMA_ARG_SPLIT_OVERLAP` | CLI env alias | as --split-overlap |  | env form of --split-overlap / --no-split-overlap: split mode tensor: alternate ubatches of at least 64 tokens between two schedulers, so that the AllReduce of... | `common/arg.cpp:1724` | pascal | code (arg help) |
| `LLAMA_LP0188` | env | on | 0188 | shared compute arena: schedulers whose graphs never overlap borrow one set of compute buffers (ggml-alloc/sched part) | `src/pascal/fit/llama-fit.cpp:185` | pascal | ledger |
| `LLAMA_LP150` | env | on | 0150 | split granularity that splits a segment evenly (Inkling 1152 = 9x128) | `src/llama-model.cpp:1277` | pascal | ledger |
| `LLAMA_LP153` | env | on | 0153 | VIEW that trims the tail of an axis-0 split keeps exact per-device sizes | `src/llama-model.cpp:926` | pascal | ledger |
| `LLAMA_PLE_UVA` | env | off | PLE-UVA | per-layer token embedding (PLE) table in mapped pinned host memory, gathered on the GPU | `src/llama-model.cpp:2294` | split ladder | code (read by eye) |
| `LLAMA_PLE_UVA_COPY` | env | off | PLE-UVA | =1 with LLAMA_PLE_UVA: a pinned copy of the PLE table instead of registering its file mapping in place | `src/llama-model.cpp:2312` | pascal | code |
| `LLAMA_QWEN4_IDX_UNMIRROR` | env | off | QWEN4-IDX-UNMIRROR | old name: =1 is LLAMA_SPLIT_LADDER=layer, =0 is =mirror (still works, warns) | `src/pascal/meta/llama-split-ladder.h:17` | pascal | ledger |
| `LLAMA_QWEN4_PLE_UVA` | env | off | PLE-UVA | old name of LLAMA_PLE_UVA (still works, warns) | `src/llama-model.cpp:2294` | pascal | ledger |
| `LLAMA_QWEN4_SPLIT_SHEXP` | env | on (=0 mirrored) | 0179, QWEN4-SPLIT-SHEXP | old name of LLAMA_SPLIT_SHEXP (still works, warns) | `src/llama-model.cpp:548` | pascal | ledger |
| `LLAMA_SPLIT_FORCE` | env | unset | 0180 | LLAMA_SPLIT_FORCE regex override + split report at load | `src/llama-model.cpp:467` | pascal | ledger |
| `LLAMA_SPLIT_LADDER` | env | layer | QWEN4-IDX-UNMIRROR | placement ladder under -sm tensor: layer (default) = a per-layer cache the rules mirror goes one device per layer when the context's probe finds the graph can keep it there; mirror keeps such caches mirrored | `src/pascal/meta/llama-split-ladder.h:5` | split ladder | code (read by eye) |
| `LLAMA_SPLIT_REPORT` | env | 1 | 0180 | split report at load, logged at WARN with the ladder rung per group (split, layer, mirrored, pinned dN, host); 2 = every group and every cache tensor | `src/llama-model.cpp:1327`<br>`src/llama-model.cpp:1417` | pascal | ledger |
| `LLAMA_SPLIT_SHEXP` | env | on (=0 mirrored) | 0179, QWEN4-SPLIT-SHEXP | split a shared expert across devices (gate/up rows, down columns) instead of mirroring | `src/llama-model.cpp:548` | split ladder | code (read by eye) |
| `LLAMA_SPLIT_TENSOR_AUTO` | env | on (=0 off) |  | -sm tensor: split by free memory when the GPUs differ (P5000 + P6000); =0 keeps the even split | `src/llama-model.cpp:509` | #67 | code (read by eye) |
| `LLAMA_META_BCAST_PASS` | env | off (=1 on) | 0234 | meta backend pre-allocation broadcast pass (flags one-device tensors meeting split sources with GGML_TENSOR_FLAG_BCAST) (0234) | `ggml/src/pascal/meta/meta-bcast-pass.h:19`<br>`tests/pascal/meta/test-meta-bcast-pass.cpp:91` | pascal | code |

## fit

Memory fit: KV plan, shared KV pool, decode slots, padding. Page: [fit.md](fit.md).

| switch | kind | default | patch | meaning | read at | origin | source |
|---|---|---|---|---|---|---|---|
| `LLAMA_ARG_FIT_LAZY` | CLI env alias | as --fit-lazy |  | env form of --fit-lazy / --no-fit-lazy: with the measured KV planner (-c 0, --fit on, tensor split or --fit-util), also count the compute buffers that are... | `common/arg.cpp:3022` | pascal | code (arg help) |
| `LLAMA_ARG_FIT_SLOTS` | CLI env alias | as --fit-slots |  | env form of --fit-slots: local patch 0113: with the measured KV planner (-c 0, --fit on, tensor split or --fit-util), add slots while every slot keeps >= 90% of... | `common/arg.cpp:3010` | pascal | code (arg help) |
| `LLAMA_ARG_FIT_UTIL` | CLI env alias | as --fit-util |  | env form of --fit-util: local patch 0112: with -c 0 and --fit on, size the context so this process uses at most F (0..1] of each GPU's total memory (vLLM... | `common/arg.cpp:3002` | pascal | code (arg help) |
| `LLAMA_ARG_KV_POOL_SCHED` | CLI env alias | as --kv-pool-sched |  | env form of --kv-pool-sched / --no-kv-pool-sched: with --kv-unified, schedule the shared KV pool like vLLM: any slot may use the whole pool (up to the trained... | `common/arg.cpp:1744` | pascal | code (arg help) |
| `LLAMA_ARG_KV_POOL_WATERMARK` | CLI env alias | as --kv-pool-watermark |  | env form of --kv-pool-watermark: with --kv-pool-sched, fraction of the KV pool kept free when a request is admitted or a swapped-out slot is resumed, so running... | `common/arg.cpp:1755` | pascal | code (arg help) |
| `LLAMA_KV_PAD_DECODE` | env | 0 = off | 0184 | pad n_kv / k-pools of decode-sized batches coarsely (fewer rebuilds) | `src/llama-kv-cache.cpp:1330` | pascal | ledger |
| `LLAMA_KV_PAGED` | env | off | KV-PAGED | LLAMA_KV_PAGED: decode/verify gathers each chat's own cells from a shared pool | `ggml/src/ggml-cuda/lightning-indexer.cu:758`<br>`src/llama-kv-cache.cpp:1342` | pascal | ledger |
| `LLAMA_KV_PAGED_MIN_RATIO` | env | 2 | KV-PAGED | LLAMA_KV_PAGED: decode/verify gathers each chat's own cells from a shared pool | `src/models/qwen4exp.cpp:1358` | pascal | ledger |
| `LLAMA_KV_PLAN_CACHE` | env | on | 0203 | local patch 0203: reuse a stored kv-plan result (fast model switching; one verification probe instead of the probe contexts); 0 = off | `common/pascal/fit/common-kv-plan.h:37` | pascal | code |
| `LLAMA_KV_PLAN_CACHE_DIR` | env | <llama.cpp cache dir>/kv-plan | 0203 | local patch 0203: where the kv-plan cache entries are stored; unset (0213) = next to the model, this folder when that one is read-only | `common/pascal/fit/common-kv-plan.h:42`<br>`common/pascal/fit/common-kv-plan.h:493` | pascal | code |
| `LLAMA_KV_PLAN_CACHE_VERIFY` | env | off | 0213 | Alex_C.T 0213: 1 = always verify a stored kv-plan with one probe; off = trust it when nothing changed | `common/pascal/fit/common-kv-plan.h:532` | pascal | code |
| `LLAMA_KV_PLAN_DEPTH` | env | on | 0205 | local patch 0205: the kv-plan measures the kernels' run-time scratch at the adaptive ubatch's operating point and counts it; 0 = off | `common/pascal/fit/common-kv-plan.h:90`<br>`common/pascal/fit/common-kv-plan.h:90`<br>`common/pascal/fit/common-kv-plan.h:317` | pascal | code |
| `LLAMA_KV_POOL_REFINE` | env | off (=1 on) |  | kv-plan with --kv-unified and --kv-pool-sched: refine the shared pool size with per-device margins | `common/pascal/fit/common-kv-plan.h:711` | #69 | code (read by eye) |
| `LLAMA_LP0085` | env | on (=0 no slots) | 0085 | per-shape schedulers (slots) for MTP draft shapes; optional main-decoder shapes | `src/llama-context.cpp:983` | pascal | ledger |
| `LLAMA_LP0085_MAIN` | env | 0 (1 = 2..4 tok, 2 = 1..8 tok) | 0085, 0185 | per-shape schedulers (slots) for MTP draft shapes; optional main-decoder shapes | `src/llama-context.cpp:977` | pascal | ledger |
| `LLAMA_LP0085_MTP_SLOTS` | env | 0 = lp85_slots() | 0085 | per-shape schedulers (slots) for MTP draft shapes; optional main-decoder shapes | `src/llama-context.cpp:1010` | pascal | ledger |
| `LLAMA_LP0085_SLOTS` | env | 8 (16 with MAIN>=2) | 0085 | per-shape schedulers (slots) for MTP draft shapes; optional main-decoder shapes | `src/llama-context.cpp:987` | pascal | ledger |
| `LLAMA_LP0187` | env | on when MAIN set (=0 lazy slots) | 0187 | reserve the main-decoder slots at load inside a per-device budget; decode only hands out reserved slots | `src/pascal/fit/llama-fit.cpp:105` | pascal | ledger |
| `LLAMA_LP0187_FIXED` | env | on (=0 restores the budget rule) | 0187 | decode slots: the reservation is fixed even with a fixed ctx-size, not limited by LLAMA_LP0187_MIB (D4) | `src/pascal/fit/llama-fit.cpp:254` | #69 | code (read by eye) |
| `LLAMA_LP0187_KEEP_MIB` | env | 768 | 0187 | reserve the main-decoder slots at load inside a per-device budget; decode only hands out reserved slots | `src/pascal/fit/llama-fit.cpp:107` | pascal | ledger |
| `LLAMA_LP0187_KV` | env | 0 (off) | 0198 | LLAMA_LP0187_KV=N: reserve decode slots for a capped KV length, main scheduler above it; reported via llama_kv_layout and /props | `src/pascal/fit/llama-fit.cpp:164` | pascal | ledger |
| `LLAMA_LP0187_LOG` | env | 0 (diag MiB) | 0187 | reserve the main-decoder slots at load inside a per-device budget; decode only hands out reserved slots | `src/pascal/fit/llama-fit.cpp:211` | pascal | ledger |
| `LLAMA_LP0187_MIB` | env | 384 | 0187 | reserve the main-decoder slots at load inside a per-device budget; decode only hands out reserved slots | `src/pascal/fit/llama-fit.cpp:106` | pascal | ledger |
| `LLAMA_LP0187_STRICT` | env | off (=1 on) | 0187 | decode slots: fail the first reservation instead of warning when slots are left unreserved (D4) | `src/pascal/fit/llama-fit.cpp:341` | #69 | code (read by eye) |
| `LLAMA_LP137_KEYMOD` | env | 2 | 0085 | per-shape schedulers (slots) for MTP draft shapes; optional main-decoder shapes | `src/llama-context.cpp:2558` | pascal | ledger |
| `LLAMA_LP167` | env | on | 0167 | kv-plan loads a separate draft model for its probes; speculative init takes it over | `common/pascal/fit/common-kv-plan.h:262` | pascal | ledger |

## ubatch

Adaptive ubatch and the per-card ubatch speed table. Page: [ubatch.md](ubatch.md).

| switch | kind | default | patch | meaning | read at | origin | source |
|---|---|---|---|---|---|---|---|
| `LLAMA_ARG_UBATCH_RESERVE` | CLI env alias | as --ubatch-reserve |  | env form of --ubatch-reserve: adaptive ubatch: size the compute buffer for ubatches of N tokens at the full context, and run larger ones (up to --ubatch-size)... | `common/arg.cpp:1673` | pascal | code (arg help) |
| `LLAMA_KVU_POOL_FULL` | env | off (=1 old pool count) | KV-UNIFIED-SIZING | --kv-unified on an indexer model: buffers sized as the per-sequence cache (n_kvu_floor) and shared-pool pools counted once | `src/llama-memory-hybrid-idx.cpp:680` | pascal | ledger |
| `LLAMA_KV_UNIFIED_RES` | env | on (=0 old reserve) | KV-UNIFIED-SIZING | --kv-unified on an indexer model: buffers sized as the per-sequence cache (n_kvu_floor) and shared-pool pools counted once | `src/llama-context.cpp:457` | pascal | ledger |
| `LLAMA_RESERVE_LOG` | env | 0 (diag MiB) | KV-UNIFIED-SIZING | --kv-unified on an indexer model: buffers sized as the per-sequence cache (n_kvu_floor) and shared-pool pools counted once | `src/llama-context.cpp:4296` | pascal | ledger |
| `LLAMA_UB_ADAPT` | env | on (=0 off) | 0175 | adaptive ubatch for any model: reserve --ubatch-reserve N at full context, measure the KV length each larger ubatch fits, pick per batch from the memory n_kv bound | `src/pascal/ubatch/llama-ubatch.cpp:144` | pascal | ledger |
| `LLAMA_UB_KV_BUDGET` | env | 0 = off | UB-KV-BUDGET | LLAMA_UB_KV_BUDGET / LLAMA_UB_KV_MIN_CTX: halve n_ubatch until n_ubatch * n_kv <= budget (indexer models) | `src/pascal/ubatch/llama-ubatch.cpp:23` | pascal | ledger |
| `LLAMA_UB_KV_MIN_CTX` | env | 0 | UB-KV-BUDGET | LLAMA_UB_KV_BUDGET / LLAMA_UB_KV_MIN_CTX: halve n_ubatch until n_ubatch * n_kv <= budget (indexer models) | `src/pascal/ubatch/llama-ubatch.cpp:27` | pascal | ledger |
| `LLAMA_UB_RESERVE` | env | unset (overrides 0) | 0175 | adaptive ubatch for any model: reserve --ubatch-reserve N at full context, measure the KV length each larger ubatch fits, pick per batch from the memory n_kv bound | `src/llama-context.cpp:408` | pascal | ledger |
| `LLAMA_UB_SPEED_TABLE` | env | unset (no cap) |  | file of the fastest ubatch per model, GPU set and KV length (key <model>\|<gpus>, D1); ub_calibrate.py writes it | `src/pascal/ubatch/llama-ubatch.cpp:55` | #68 | code (read by eye) |

## spec

Speculative decoding: MTP chain, draft length, placement, sync. Page: [spec.md](spec.md).

| switch | kind | default | patch | meaning | read at | origin | source |
|---|---|---|---|---|---|---|---|
| `LLAMA_ARG_SPEC_DRAFT_N_ADAPT` | CLI env alias | as --spec-draft-n-adapt |  | env form of --spec-draft-n-adapt: draft-mtp: choose the draft length of each round from the past rounds of the sequence, between with every draft token accepted,... | `common/arg.cpp:4363` | pascal | code (arg help) |
| `LLAMA_ARG_SPEC_DRAFT_N_ADAPT_GOODPUT` | CLI env alias | as --spec-draft-n-adapt-goodput | SPEC-N-ADAPT | env form of --spec-draft-n-adapt-goodput: adaptive draft length rule, implies --spec-draft-n-adapt: per sequence, the length with the most tokens per time, from the acceptance of each draft position and the measured round time | - | pascal | code (arg help) |
| `LLAMA_ARG_SPEC_DRAFT_N_ADAPT_MIN` | CLI env alias | as --spec-draft-n-adapt-min |  | env form of --spec-draft-n-adapt-min: floor and start value of the adaptive draft length, see --spec-draft-n-adapt | `common/arg.cpp:4373` | pascal | code (arg help) |
| `LLAMA_ARG_SPEC_DRAFT_N_ADAPT_STREAK` | CLI env alias | as --spec-draft-n-adapt-streak |  | env form of --spec-draft-n-adapt-streak: adaptive draft length rule, see --spec-draft-n-adapt: 0 = follow the running rate of fully accepted rounds, N = go up by... | `common/arg.cpp:4383` | pascal | code (arg help) |
| `LLAMA_ARG_SPEC_SELECT` | CLI env alias | as --spec-select |  | env form of --spec-select: with several --spec-type: per step, each sequence uses the draft with the most expected tokens per time (e.g. an n-gram draft of... | `common/arg.cpp:4521` | pascal | code (arg help) |
| `LLAMA_DRAFT_NMAX_LONG` | env | unset = off | 0138 | context-dependent MTP draft length cap | `common/speculative.cpp:2160` | pascal | ledger |
| `LLAMA_DRAFT_NMAX_LONG_CTX` | env | 32768 | 0138 | context-dependent MTP draft length cap | `common/speculative.cpp:2163` | pascal | ledger |
| `LLAMA_DRAFT_PIN` | env | off (=1 upstream pinned) | 0160, DRAFT-PIN | with -sm tensor a separate draft is split over the target devices; fallback to one card | `common/speculative.cpp:3726` | pascal | ledger |
| `LLAMA_LP137` | env | 2 (0 off, 1 table only) | 0137 | MTP draft chain on the devices (stage A: draft-vocab embedding table; stage B: chained steps sampled on device) | `common/speculative.cpp:32` | pascal | ledger |
| `LLAMA_LP155` | env | on | 0155 | DFlash/DSpark drafts gather target features from a row-bucketed view | `src/llama-graph.h:139` | pascal | ledger |
| `LLAMA_MTP_DRAFT_CTX_FIT` | env | on when LLAMA_MTP_DRAFT_KV_WINDOW > 0 (=0 off) | MTP-CTX-FIT | LLAMA_MTP_DRAFT_CTX_FIT: size the draft context to the KV window | `common/pascal/fit/common-kv-plan.h:368`<br>`common/speculative.cpp:3849` | pascal | ledger |
| `LLAMA_MTP_DRAFT_KV_WINDOW` | env | unset = off (alias when the CLI value is -1) | MTP-KV-WINDOW | MTP draft KV window (keep last N positions per sequence in the draft context) | `common/pascal/fit/common-kv-plan.h:366`<br>`common/speculative.cpp:2252`<br>`common/speculative.cpp:3848` | pascal | ledger |
| `LLAMA_MTP_DRAFT_NO_PP` | env | off | UP-33767 | opt-in: no pipeline parallelism for the MTP draft context | `src/llama-context.cpp:192` | pascal | ledger |
| `LLAMA_MTP_DRAFT_VOCAB` | env | on (=0 full head) | 0045 | reduced-vocabulary MTP draft head: logits extraction + row split like output.weight + LLAMA_MTP_DRAFT_VOCAB opt-out | `src/models/qwen35.cpp:717`<br>`src/models/qwen35moe.cpp:781`<br>`src/models/qwen4exp.cpp:774` | pascal | ledger |
| `LLAMA_SPEC_N_ADAPT` | env | default weights 0.10,0.88,0.92,0.94,0.60,0.72 | SPEC-N-ADAPT | adaptive MTP draft length (--spec-draft-n-adapt) + LLAMA_SPEC_N_ADAPT tuning | `common/speculative.cpp:2934` | pascal | ledger |
| `LLAMA_SPEC_N_ADAPT_GP` | env | 0.85,0.03,0.40,0.70,0.05 | SPEC-N-ADAPT | --spec-draft-n-adapt-goodput tuning: decay of the acceptance counts per round, hysteresis, prior cost of a draft token (x a round without draft), prior acceptance of position 1, weight of a new round time | `common/speculative.cpp:2241` | pascal | code |
| `LLAMA_SPEC_N_ADAPT_TRACE` | env | off | SPEC-N-ADAPT | --spec-draft-n-adapt-goodput: one INFO line per verified draft (sequence, drafted, accepted, next length) | `common/speculative.cpp:2234` | pascal | code |
| `LLAMA_SPEC_SYNC_DFT` | env | on | 0200 | a step without a draft waits for the draft context's catch-up decode (no overlapping all-reduces) | `tools/server/server-context.cpp:5321` | pascal | ledger |
| `LLAMA_SPEC_TEST_NODRAFT` | env | 0 (test hook) | 0200 | a step without a draft waits for the draft context's catch-up decode (no overlapping all-reduces) | `tools/server/server-context.cpp:4427` | pascal | ledger |
| `LLAMA_SPEC_N_ADAPT_SELF` | env | 1 = on | 0231 | enable self-calibrating draft cost, direct drift-scaled per-length timing, and concurrency-aware shared-batch timing in --spec-draft-n-adapt-goodput (0 = legacy) | `common/speculative.cpp:2236` | pascal | ledger |

## server

Server: batching, prompt cache, checkpoints, disk cache. Page: [server.md](server.md).

| switch | kind | default | patch | meaning | read at | origin | source |
|---|---|---|---|---|---|---|---|
| `LLAMA_ARG_CACHE_DISK_IDLE` | CLI env alias | as --cache-disk-idle |  | env form of --cache-disk-idle: save slot states to the on-disk prompt cache after this many idle seconds | `common/arg.cpp:1790` | pascal | code (arg help) |
| `LLAMA_ARG_CACHE_DISK_MIB` | CLI env alias | as --cache-disk-mib |  | env form of --cache-disk-mib: size budget in MiB of the whole on-disk prompt cache directory, shared by every model; least recently used files (of any model) are... | `common/arg.cpp:1783` | pascal | code (arg help) |
| `LLAMA_ARG_CACHE_DISK_MIN_TOKENS` | CLI env alias | as --cache-disk-min-tokens |  | env form of --cache-disk-min-tokens: prompts shorter than this are neither saved to nor looked up in the on-disk prompt cache | `common/arg.cpp:1797` | pascal | code (arg help) |
| `LLAMA_ARG_CACHE_DISK_PATH` | CLI env alias | as --cache-disk-path |  | env form of --cache-disk-path: directory for the on-disk prompt cache (one subdirectory per model file): slot states are saved when the server is idle and on... | `common/arg.cpp:1775` | pascal | code (arg help) |
| `LLAMA_ARG_CHAT_INPUT_SPECIAL` | CLI env alias | as --chat-input-special |  | env form of --chat-input-special / --no-chat-input-special: whether special tokens written in chat message text (user, tool, system and assistant history) are... | `common/arg.cpp:3982` | pascal | code (arg help) |
| `LLAMA_CKPT_DEEP` | env | auto: on unless -sm tensor | 0121 | drop the 4 + n_ubatch checkpoint (now only under -sm tensor) | `tools/server/server-context.cpp:5126` | pascal | ledger |
| `LLAMA_CKPT_SKIP_RESTORED` | env | on | 0093 | skip re-copying a just-restored checkpoint; no own checkpoint for a last user message near the prompt end | `tools/server/server-context.cpp:3205` | pascal | ledger |
| `LLAMA_CKPT_USER_MIN_GAP` | env | 64 | 0093 | skip re-copying a just-restored checkpoint; no own checkpoint for a last user message near the prompt end | `tools/server/server-context.cpp:5108` | pascal | ledger |
| `LLAMA_GEN_PROMPT_BUDGET` | env | 0 = off | 0136 | prompt-token budget while another slot generates | `tools/server/server-context.cpp:4558` | pascal | ledger |
| `LLAMA_STATE_DEFER` | env | on | 0124 | state copies: one stream sync per device (deferred CUDA syncs) + threaded stage memcpy | `src/llama-context.cpp:4867` | pascal | ledger |
| `LLAMA_STATE_MEMCPY_THREADS` | env | 8 | 0124 | state copies: one stream sync per device (deferred CUDA syncs) + threaded stage memcpy | `src/llama-context.cpp:4898` | pascal | ledger |
| `LLAMA_STATE_PINNED` | env | on | 0092 | pinned staging buffer for host-side sequence state reads/writes; THP-aligned checkpoint vectors | `src/llama-context.cpp:4786` | pascal | ledger |
| `LLAMA_SERVER_POST_SPEC_WARMUP` | env | 1 = on | 0230 | defer llama-server warmup until after common_speculative_init() and warm target prefill/decode/verify + draft context | `tools/server/pascal/server/server-post-spec-warmup.h:16` | pascal | ledger |

## mtmd

Multimodal projector split and reservation. Page: [mtmd.md](mtmd.md).

| switch | kind | default | patch | meaning | read at | origin | source |
|---|---|---|---|---|---|---|---|
| `LLAMA_MMPROJ_SPLIT` | env | 1 (0 off, 2 any type) | 0163 | tensor-split projector with -sm tensor | `tools/mtmd/mtmd-model.cpp:50` | pascal | ledger |
| `MTMD_LP165` | env | on | 0165 | mtmd side: split projector all-reduces in exact FP32 | `tools/mtmd/mtmd-subcontext.cpp:101` | pascal | ledger |

## diag

Diagnostics and traces (off by default). Page: [diag.md](diag.md).

| switch | kind | default | patch | meaning | read at | origin | source |
|---|---|---|---|---|---|---|---|
| `GGML_CUDA_DISPATCH_TRACE` | env | 0 | PLE-UVA | N > 0: print how every node of the first N graph evaluations was run on each GPU (tests/pascal/tools/dispatch_diff.py compares two runs) | `ggml/src/ggml-backend-meta.cpp:3775`<br>`ggml/src/ggml-cuda/common.cuh:302`<br>`ggml/src/ggml-cuda/ggml-cuda.cu:217`<br>`ggml/src/ggml-cuda/ggml-cuda.cu:241` | pascal | code |
| `GGML_CUDA_LAB_MMQ_PACK_TRACE` | env | unset | lab-mmq-pack | GGML_CUDA_LAB_MMQ_PACK prefill matmul pairs sharing one Q8_1 pack | `ggml/src/ggml-cuda/mmq.cu:836` | pascal | ledger |
| `GGML_CUDA_KERNEL_REPORT` | env | unset | GGML_CUDA_LAUNCH_COUNT | file for the kernel behind every part of a model and the parts on the processor (FILE.<pid>), read with scripts/pascal/rule_check.py BUILD_DIR --ran | `ggml/src/pascal/diag/kernel-report.cpp:48` | pascal | ledger |
| `GGML_CUDA_LAUNCH_COUNT` | env | off | GGML_CUDA_LAUNCH_COUNT | kernel-launch counter per graph compute (CUDA + per meta compute) | `ggml/src/ggml-cuda/pascal/diag/ggml-cuda-launch-count.cuh:42`<br>`ggml/src/pascal/diag/meta-launch-count.h:8` | pascal | ledger |
| `GGML_CUDA_LAUNCH_COUNT_EVERY` | env | 1000 | GGML_CUDA_LAUNCH_COUNT | kernel-launch counter per graph compute (CUDA + per meta compute) | `ggml/src/ggml-cuda/pascal/diag/ggml-cuda-launch-count.cuh:46`<br>`ggml/src/pascal/diag/meta-launch-count.h:21` | pascal | ledger |
| `GGML_CUDA_LP0023_TRACE` | env | off (=1 traces) | 0023 | RMS_NORM -> MUL -> SILU(gate) -> MUL in one kernel (GDN output norm), original reduction order | `ggml/src/ggml-cuda/pascal/fusion/norm-add-gdn.cuh:305` | pascal | ledger |
| `GGML_CUDA_LP0024_TRACE` | env | off (diagnostic) | 0024, fa-trace-flags | GQA-6 fold layout: six real heads packed into the 8-column tile for 1-3 token q8_0 decode (lpt_flash_attn_tile fold_gqa) + launch_fattn fold_gqa template | `ggml/src/ggml-cuda/fattn-common.cuh:1158`<br>`ggml/src/ggml-cuda/pascal/fattn/fattn-tile-lpt.cuh:2314` | pascal | ledger |
| `GGML_CUDA_LP0025_TRACE` | env | off (set = trace) | 0025 | packed-row CONCAT path for narrow (ne0<=32, ne1>=128) dim-0 concats | `ggml/src/ggml-cuda/concat.cu:292` | pascal | ledger |
| `GGML_CUDA_LP0027_TRACE` | env | off (diagnostic, getenv per call) | 0027, 0111, fa-trace-flags | DP4A prefill kernel (lpdp4a_tile, int8 Q blocks, FP32 softmax) for head 256 q8_0 K/V, >=128 queries, >=1024 KV | `ggml/src/ggml-cuda/pascal/fattn/fattn-tile-lpt.cuh:2144` | pascal | ledger |
| `GGML_CUDA_POOL_LOG` | env | off | GGML_CUDA_POOL_LOG | log every CUDA pool growth (vmm and legacy pools) | `ggml/src/ggml-cuda/ggml-cuda.cu:618` | pascal | ledger |
| `LLAMA_BUF_GROW_LOG` | env | off (=1 on) |  | log each compute buffer growth after load (main, decode slot or lazy slot) | `src/llama-context.cpp:2788` | pascal | code (read by eye) |
| `GGML_CUDA_STATE_READ_NOWAIT` | env | off (test) | 0245 | test: the next ubatch does not wait for the queued state copies, to prove that scripts/pascal/ckpt_check.py sees an overwritten state | `ggml/src/ggml-cuda/pascal/server/state-async.cuh:101` | pascal | code |
| `LLAMA_CKPT_CHECK` | env | off (diag) | 0245 | N > 0: log a hash of every saved sequence state (compare two runs); a background save holds its bytes back for N ms, so a reader that does not wait gets wrong data | `src/pascal/server/llama-state-async-context.h:8` | pascal | code |
| `LLAMA_CKPT_TIMING` | env | off (diag) | 0124 | state copies: one stream sync per device (deferred CUDA syncs) + threaded stage memcpy | `src/llama-context.cpp:4890` | pascal | ledger |
| `LLAMA_GRAPH_REUSE_DEBUG` | env | off | 0183 | LLAMA_GRAPH_REUSE_DEBUG names every graph rebuild | `src/llama-context.cpp:2663` | pascal | ledger |
| `LLAMA_LP0187E_LOG` | env | off (diag) | 0187e | --fit probes and every tensor-split reserve refuse a compute buffer the GPUs cannot hold (measured, not tried) | `src/llama-context.cpp:4423` | pascal | ledger |
| `LLAMA_LP131_CHECK` | env | off (diag) | 0131 | keep the top-k shortcuts under a ban-only (-inf) logit bias | `common/pascal/sampling/sampling-ban-shortcut.h:76` | pascal | ledger |
| `LLAMA_LP140_CHECK` | env | off (diag) | 0140 | sampler chain + speculative verify on the devices (vLLM-parity placement) | `common/pascal/sampling/sampling-device-chain.h:12`<br>`src/pascal/sampling/llama-sampling.cpp:332` | pascal | ledger |
| `LLAMA_LP140_DEBUG` | env | off (diag) | 0140 | sampler chain + speculative verify on the devices (vLLM-parity placement) | `src/llama-context.cpp:45` | pascal | ledger |
| `LLAMA_LP173_DEP` | env | off (diag) | 0173 | QSA: small batches score k-pool rows in place (no full-context gather per layer) + diagnostics | `src/models/qwen4exp.cpp:1214` | pascal | ledger |
| `LLAMA_LP66_CHECK` | env | off (diag) | 0066 | GPU top-k candidate lists under tensor split + lazy full-logits fetch | `src/pascal/sampling/llama-sampling.cpp:298` | pascal | ledger |
| `LLAMA_MTP_STEP_TIMING` | env | off (diag) | 0137, MTP-OPT | MTP draft chain on the devices (stage A: draft-vocab embedding table; stage B: chained steps sampled on device) | `common/pascal/spec/speculative-mtp-chain.h:10`<br>`src/pascal/spec/llama-spec.cpp:39` | pascal | ledger |
| `LLAMA_PASCAL_OFF` | env | empty |  | Comma-separated patch ids to turn off, for example 0210,0211 (ids: patches.json) | `ggml/src/pascal/diag/patch-registry.cpp:60`<br>`ggml/src/pascal/diag/patch-registry.cpp:75` | pascal | code |
| `LLAMA_PASCAL_ON` | env | empty |  | Comma-separated ids of opt-in patches to turn on | `ggml/src/pascal/diag/patch-registry.cpp:60` | pascal | code |
| `LLAMA_PASCAL_REPORT` | env | 0 |  | 1 = print which patches fired, and how often, when the process ends | `ggml/src/pascal/diag/patch-registry.cpp:46` | pascal | code |
| `LLAMA_UB_KV_LOG` | env | off (diag) | 0175, UB-KV-BUDGET | adaptive ubatch for any model: reserve --ubatch-reserve N at full context, measure the KV length each larger ubatch fits, pick per batch from the memory n_kv bound | `src/pascal/ubatch/llama-ubatch.cpp:124` | pascal | ledger |
| `TOOL_INJECTION_DEBUG` | env | off (diag) | chat-tool-injection | test-chat-tool-injection: print each injected tool block | `tests/pascal/server/test-chat-tool-injection.cpp:343` | pascal | code (read by eye) |
| `GGML_CUDA_ALEX_C_T_OPTIME` | env | off (=1 step times, =2 also op times, CUDA graphs off) | 0218 | Alex_C.T step timer: per device and graph size the step time, GPU time, host enqueue time and idle rest; =2 adds GPU time per op and shape | `ggml/src/ggml-cuda/pascal/diag/alex-c-t-optime.cuh:31` | pascal | code |
| `GGML_CUDA_ALEX_C_T_OPTIME_EVERY` | env | 200 | 0218 | computes per device between two lines of the Alex_C.T step timer (0218) | `ggml/src/ggml-cuda/pascal/diag/alex-c-t-optime.cuh:217` | pascal | code |
| `GGML_CUDA_ALEX_C_T_OPTIME_HOLD` | env | on (=0 off) | 0218 | op mode of the Alex_C.T step timer (0218): hold the stream until a compute is enqueued, so op times leave out the host's launch gaps | `ggml/src/ggml-cuda/pascal/diag/alex-c-t-optime.cuh:242` | pascal | code |
| `GGML_CUDA_ALEX_C_T_OPTIME_HOLD_MS` | env | 100 | 0218 | longest hold per compute in op mode of the Alex_C.T step timer (0218); a compute that waits for its own stream times out and its op times are left out | `ggml/src/ggml-cuda/pascal/diag/alex-c-t-optime.cuh:289` | pascal | code |
| `GGML_CUDA_ALEX_C_T_OPTIME_TOP` | env | 20 | 0218 | ops printed per line of the Alex_C.T op timer (0218, =2) | `ggml/src/ggml-cuda/pascal/diag/alex-c-t-optime.cuh:143` | pascal | code |

## load

Reading model files straight from disk to the GPUs. Page: [load.md](load.md).

| switch | kind | default | patch | meaning | read at | origin | source |
|---|---|---|---|---|---|---|---|
| `LLAMA_DIRECT_LOAD` | env | off | 0215 | GPU tensors (model and projector) read with O_DIRECT, several reads in flight, into a small pinned ring and uploaded to every GPU while the next chunks are read; no page cache | `src/pascal/load/llama-direct-load.cpp:30` | pascal | code (read by eye) |
| `LLAMA_DIRECT_LOAD_ALIGN` | env | 4096 | 0215 | direct loader: O_DIRECT alignment of offsets and sizes, bytes | `src/pascal/load/llama-direct-load.cpp:213` | pascal | code (read by eye) |
| `LLAMA_DIRECT_LOAD_CHUNK_MB` | env | 8 | 0215 | direct loader: size of one read and one ring slot, MiB | `src/pascal/load/llama-direct-load.cpp:214` | pascal | code (read by eye) |
| `LLAMA_DIRECT_LOAD_CTX` | env | off | 0215 | needs LLAMA_DIRECT_LOAD=1: a thread reads the weights while the contexts are set up; with no stored kv-plan that fits, planning waits for the weights | `src/pascal/load/llama-load-async.cpp:18` | pascal | code (read by eye) |
| `LLAMA_DIRECT_LOAD_QD` | env | 8 | 0215 | direct loader: reads in flight (the ring has twice as many slots) | `src/pascal/load/llama-direct-load.cpp:215` | pascal | code (read by eye) |
| `LLAMA_LOAD_HASH` | env | off | 0215 | log a hash over every loaded tensor read back from the device (2 = also one line per tensor), to compare load modes | `src/pascal/load/llama-direct-load.cpp:518` | pascal | code (read by eye) |
