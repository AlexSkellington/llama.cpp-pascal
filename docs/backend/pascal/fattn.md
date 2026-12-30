# fattn: Flash attention: DP4A prefill and decode tiles, pre-passes, kernel choice, attention allocator

D5 category page (draft). Folder after the move: `ggml/src/ggml-cuda/pascal/fattn/` for CUDA code, `src/pascal/fattn/` for llama code, tests under `tests/pascal/fattn/`.

## Fork-only files that move here

- `ggml/src/ggml-cuda/pascal-attention-policy.h`
- `ggml/src/ggml-cuda/sage-attn.cu`
- `ggml/src/ggml-cuda/sage-attn.cuh`
- `ggml/src/ggml-cuda/sageattention/LICENSE`
- `ggml/src/ggml-cuda/sageattention/README.md`
- `ggml/src/ggml-cuda/sageattention/attn.cuh`
- `ggml/src/ggml-cuda/sageattention/attn_fp8.cuh`
- `ggml/src/ggml-cuda/sageattention/attn_utils.cuh`
- `ggml/src/ggml-cuda/sageattention/cp_async.cuh`
- `ggml/src/ggml-cuda/sageattention/math.cuh`
- `ggml/src/ggml-cuda/sageattention/mma.cuh`
- `ggml/src/ggml-cuda/sageattention/numeric_conversion.cuh`
- `ggml/src/ggml-cuda/sageattention/permuted_smem.cuh`
- `ggml/src/ggml-cuda/sol-attn.cu`
- `ggml/src/ggml-cuda/sol-attn.cuh`
- `ggml/src/ggml-cuda/template-instances/fattn-tile-lp111-kiq4_nl.cu`
- `ggml/src/ggml-cuda/template-instances/fattn-tile-lp111-kq4_0.cu`
- `ggml/src/ggml-cuda/template-instances/fattn-tile-lp111-kq4_1.cu`
- `ggml/src/ggml-cuda/template-instances/fattn-tile-lp111-kq5_0.cu`
- `ggml/src/ggml-cuda/template-instances/fattn-tile-lp111-kq5_1.cu`
- `ggml/src/ggml-cuda/template-instances/fattn-tile-lp111-kq8_0.cu`
- `tests/pascal/fattn/pair.cu`
- `tests/test-fattn-v8t-masked.cpp`
- `tests/test-pascal-policy.cpp`

## Patches

From [patches.json](patches.json), written by `scripts/pascal/patches.py --update`.

| id | name | what it does | switch | probe | state |
|---|---|---|---|---|---|
| 0022 | vision-attention-memory-guard | F16 K/V (vision) launches start at parallel_blocks=1 when the KV-split fp32 temporary would not fit with a 256 MiB margin | `GGML_CUDA_LP0022`, `LLAMA_PASCAL_OFF=0022` | yes | default-on |
| 0024 | six-head-fold | GQA-6 fold layout: six real heads packed into the 8-column tile for 1-3 token q8_0 decode (lpt_flash_attn_tile fold_gqa) + launch_fattn fold_gqa template | `GGML_CUDA_LP0024`, `GGML_CUDA_LP0024_MIN_KV`, `GGML_CUDA_LP0024_TRACE`, `LLAMA_PASCAL_OFF=0024` | yes | default-on |
| 0027 | dp4a-attention-prefill | DP4A prefill kernel (lpdp4a_tile, int8 Q blocks, FP32 softmax) for head 256 q8_0 K/V, >=128 queries, >=1024 KV | `GGML_CUDA_LP0027`, `GGML_CUDA_LP0027_TRACE`, `LLAMA_PASCAL_OFF=0027` | yes | default-on |
| 0031 | dp4a-attention-decode | DP4A Q.K decode / MTP-verify route (<128 queries) for q8_0 K and q8_0/q4_0 V with a KV gate of 1024/2048/4096 | `GGML_CUDA_LP0031`, `GGML_CUDA_LP0031_MAX_TOKENS`, `GGML_CUDA_LP0031_MIN_KV`, `LLAMA_PASCAL_OFF=0031` | yes | default-on |
| 0044 |  | launch_bounds minimum blocks for the DP4A tiles (2 for q8 ncols2=8, else 3) | - | - | build-time |
| 0050 |  | V8T pre-pass: V re-quantised per (32-key tile, dim) and transposed so P.V runs in DP4A | - | - | part of 0111 |
| 0051 | fused-q8-head-512 | head 512 on the fused q8_0 FP32 tile (Gemma task models) | `GGML_CUDA_TILE_FUSED_Q8_D512`, `LLAMA_PASCAL_OFF=0051` | yes | default-on |
| 0051f |  | fold commit that brought 0051 (head-512 fused q8 FA) from the small-model server tree into pascal | - | - | part of 0051 |
| 0067 | six-head-fold-long-context | long-context GQA-6 decode on the DP4A tile using the 0024 fold layout | `GGML_CUDA_LP0067`, `LLAMA_PASCAL_OFF=0067` | yes | default-on |
| 0071 | q4-value-cache | q8_0 K + q4_0 V on every lab q8 route (q4 V loader, V8T q4 decode, v_q4 kernels) | `GGML_CUDA_LP0071`, `LLAMA_PASCAL_OFF=0071` | yes | default-on |
| 0073 |  | K8T pre-pass: q8_0 K copied once per call into the 0027 shared-memory tile layout (aligned 16-byte tile loads) | - | - | part of 0111 |
| 0079 | dp4a-attention-1-2-tokens | 1-2 token batches with a quantized KV use the lab tile/DP4A kernels instead of vec when those read the cache directly | `GGML_CUDA_LP0079`, `LLAMA_PASCAL_OFF=0079` | yes | default-on |
| 0108 | no-float-workspace-for-dp4a | allocator: do not reserve F16 K/V workspace for the native DP4A prefill routes (opt-in) | `GGML_CUDA_LP0108`, `LLAMA_PASCAL_ON=0108` | yes | opt-in |
| 0111 | low-bit-kv-attention | low-bit KV (q4_0/q4_1/q5_0/q5_1/iq4_nl, mixed with q8_0) on the Pascal DP4A decode/verify/fold/prefill routes; IQ4_NL as an FA KV type | `GGML_CUDA_LP0111`, `GGML_CUDA_PASCAL_PACK_PAIR`, `GGML_CUDA_PASCAL_Q8_SHORT_TILES`, `GGML_CUDA_PASCAL_Q8_VERIFY_TILES`, `GGML_CUDA_LP0027_TRACE`, `LLAMA_PASCAL_OFF=0111` | yes | default-on |
| 0111b |  | low-bit K loader decodes two nibble words per 32-bit load | - | - | part of 0111 |
| 0111c |  | low-bit V tile loader loads each byte once (commit pair with 0111d) | - | - | part of 0111 |
| 0111d |  | low-bit V loader: one 4-byte load yields both nibble halves (8 elements) | - | - | part of 0111 |
| 0123 |  | DP4A verify/decode tile prefetches the next K tile's raw words (q4_0 / iq4_nl K, ncols2=8, 8 warps) | - | - | build-time |
| 0130 |  | DP4A prefill tiles with ncols2<8 (GQA 6) use min 2 blocks/SM (no spills) | - | - | build-time |
| 0162 |  | one predicate (lp31_decode_eligible) shared by the 0031 launcher and the allocator, so no unused F16 reserve on the 0031 route | - | - | part of 0031 |
| 0196 |  | IQ4_NL decode on the 0111 DP4A route from 1024 KV rows (gate bypass) | - | - | archived |
| 0209 | attention-tiles-without-spills | DP4A prefill tiles without register spills: GQA-8 loop state in shared memory by hand (CUDA 12.9 cannot spill there), packed P loaded from shared memory, P.V in two passes; fixed-length tile copy loops for every GQA | - | - | part of 0027 |
| FATTN-VEC-PACKED-KQ | packed-attention-dots | build opt-in: packed warp sums for the FA vec KQ dot products, same bits, more registers for one column | `build: -DGGML_CUDA_FATTN_VEC_PACKED_KQ` | yes | new |
| GGML_CUDA_PASCAL_DUAL_KV_STAGING | staged-q8-prefill-switch | opt-out for #32/#34/#35 staged Q8 prefill | `GGML_CUDA_PASCAL_DUAL_KV_STAGING` | - | part of PR#32 |
| GGML_CUDA_PASCAL_IQ4_NL_STAGED_PREFILL | staged-iq4_nl-prefill-switch | opt-out for #37 staged IQ4_NL-V prefill | `GGML_CUDA_PASCAL_IQ4_NL_STAGED_PREFILL` | - | part of PR#37 |
| GGML_CUDA_PASCAL_Q8_SHORT_TILES | short-query-tiles-switch | opt-out flag for the #30 1/2-query tiles (q8 and lp111) | `GGML_CUDA_PASCAL_Q8_SHORT_TILES` | - | part of PR#30 |
| GGML_CUDA_PASCAL_Q8_VERIFY_TILES | verify-tile-switch | opt-out flag for the #31 3-query tile | `GGML_CUDA_PASCAL_Q8_VERIFY_TILES` | - | part of PR#31 |
| IQ4NL-PACK-PAIR | iq4_nl-paired-loads | opt-in fused IQ4_NL K/V tile preparation for DP4A attention, paired nibble loads, grid by SM count | `LLAMA_PASCAL_OFF=IQ4NL-PACK-PAIR` | yes | new |
| PASCAL-POLICY | attention-shape-policy | one shape policy header (pascal-attention-policy.h) for the DP4A decode and staged prefill gates, launcher and allocator | - | - | part of 0031 |
| PR#28 |  | avoid unused F16 workspace in Pascal Q8 prefill (lp27_prefill_eligible shared with allocator; opt-in) | - | - | part of 0108 |
| PR#30 | short-query-tiles | 8/16-column DP4A tiles for 1-2 query decode from 8192 cells on (GQA 6/8); below, the 4-query tile stays, because the last digits of the two differ; GGML_CUDA_PASCAL_SHORT_TILE_MIN_KV sets an earlier start | `GGML_CUDA_PASCAL_Q8_SHORT_TILES`, `GGML_CUDA_PASCAL_SHORT_TILE_MIN_KV`, `LLAMA_PASCAL_OFF=PR#30` | yes | default-on |
| PR#31 | three-query-verify-tile | 24-column 8-warp DP4A tile for exactly 3 queries (MTP verify), from 8192 cells on or from GGML_CUDA_PASCAL_SHORT_TILE_MIN_KV | `GGML_CUDA_PASCAL_Q8_VERIFY_TILES`, `GGML_CUDA_PASCAL_SHORT_TILE_MIN_KV`, `LLAMA_PASCAL_OFF=PR#31` | yes | default-on |
| PR#32 | staged-q8-prefill | staged V8T prefill (separate shared buffer, one barrier fewer) for q8/q8, GQA 6/8, 1024 queries | `GGML_CUDA_PASCAL_DUAL_KV_STAGING`, `LLAMA_PASCAL_OFF=PR#32` | yes | default-on |
| PR#33 |  | integration merge of #32 staged prefill with #30/#31 short-query decode | - | - | part of PR |
| PR#34 |  | staged prefill reuses the tile's raw score maximum for the Q8 probability scale (one warp max-reduction fewer) | - | - | part of PR |
| PR#35 | staged-prefill-to-262k | raise the staged Q8 prefill cap from 131072 to 262144 KV rows | `LLAMA_PASCAL_OFF=PR#35` | yes | default-on |
| PR#37 | staged-iq4_nl-prefill | staged-V prefill for IQ4_NL V (K q8_0 or iq4_nl), same gate as #32 | `GGML_CUDA_PASCAL_IQ4_NL_STAGED_PREFILL`, `LLAMA_PASCAL_OFF=PR#37` | yes | default-on |
| fused-q8 | fused-q8-attention-loads | GGML_CUDA_TILE_FUSED_Q8*: fused q8_0 (and q4_0 V) loads in the forked FP32 tile kernel lpt_flash_attn_tile (no F16 conversion) for <=16 tokens | `GGML_CUDA_TILE_FUSED_Q8`, `GGML_CUDA_TILE_FUSED_Q8_D512`, `GGML_CUDA_TILE_FUSED_Q8_MAX_TOKENS`, `LLAMA_PASCAL_OFF=fused-q8` | yes | default-on |
| lp111-template-instances |  | fattn-tile-lp111-k{q8_0,q4_0,q4_1,q5_0,q5_1,iq4_nl}.cu: 34 lp111_launch_decode<kt,vt> instances | - | - | build-time |
| upstream-34597 | shared-attention-mask-scan | FA mask scan reads a mask shared by every sequence (fastmodulo(sequence, ne33)) | `build: -DPASCAL_BUILD_OFF_upstream_34597` | yes | default-on |
| 0238 | keep-quant-kv-paths | Alex_C.T: with a q4_0 or q8_0 KV cache, sm_61 keeps the attention paths it had (the lpt tiles, else a conversion to F16) instead of upstream's new tile kernels that read q4_0/q8_0 directly. Upstream's kernels are not timed on Pascal; LLAMA_PASCAL_OFF=0238 turns them on. | `LLAMA_PASCAL_OFF=0238` | yes | default-on |

## Switches

Full rows in [switches.md](switches.md#fattn).

- `GGML_CUDA_LP0022` (on): F16 K/V (vision) launches start at parallel_blocks=1 when the KV-split fp32 temporary would not fit with a 256
- `GGML_CUDA_LP0024` (on): GQA-6 fold layout: six real heads packed into the 8-column tile for 1-3 token q8_0 decode (lpt_flash_attn_tile
- `GGML_CUDA_LP0024_MIN_KV` (1024): GQA-6 fold layout: six real heads packed into the 8-column tile for 1-3 token q8_0 decode (lpt_flash_attn_tile
- `GGML_CUDA_LP0027` (on): DP4A prefill kernel (lpdp4a_tile, int8 Q blocks, FP32 softmax) for head 256 q8_0 K/V, >=128 queries, >=1024 KV
- `GGML_CUDA_LP0031` (on): DP4A Q.K decode / MTP-verify route (<128 queries) for q8_0 K and q8_0/q4_0 V with a KV gate of 1024/2048/4096
- `GGML_CUDA_LP0031_MAX_TOKENS` (127): DP4A Q.K decode / MTP-verify route (<128 queries) for q8_0 K and q8_0/q4_0 V with a KV gate of 1024/2048/4096
- `GGML_CUDA_LP0031_MIN_KV` (-1 (auto gate)): DP4A Q.K decode / MTP-verify route (<128 queries) for q8_0 K and q8_0/q4_0 V with a KV gate of 1024/2048/4096
- `GGML_CUDA_LP0067` (on): long-context GQA-6 decode on the DP4A tile using the 0024 fold layout
- `GGML_CUDA_LP0071` (on): q8_0 K + q4_0 V on every lab q8 route (q4 V loader, V8T q4 decode, v_q4 kernels)
- `GGML_CUDA_LP0079` (on): 1-2 token batches with a quantized KV use the lab tile/DP4A kernels instead of vec when those read the cache d
- `GGML_CUDA_LP0108` (off): allocator: do not reserve F16 K/V workspace for the native DP4A prefill routes (opt-in)
- `GGML_CUDA_LP0111` (on): low-bit KV (q4_0/q4_1/q5_0/q5_1/iq4_nl, mixed with q8_0) on the Pascal DP4A decode/verify/fold/prefill routes;
- `GGML_CUDA_LP0201` (on (=0 off)): hidden keys (masked from every row) do not set the DP4A prefill V8T scale; =0 for an A/B against the old pre-p
- `GGML_CUDA_PASCAL_DUAL_KV_STAGING` (on): opt-out for #32/#34/#35 staged Q8 prefill
- `GGML_CUDA_PASCAL_IQ4_NL_STAGED_PREFILL` (on): opt-out for #37 staged IQ4_NL-V prefill
- `GGML_CUDA_PASCAL_PACK_PAIR` (off (=1 on)): opt-in: pack the IQ4_NL K and V pre-pass tiles of the 0111 prefill in one launch (Strata-derived); hidden keys
- `GGML_CUDA_PASCAL_Q8_SHORT_TILES` (on): low-bit KV (q4_0/q4_1/q5_0/q5_1/iq4_nl, mixed with q8_0) on the Pascal DP4A decode/verify/fold/prefill routes;
- `GGML_CUDA_PASCAL_Q8_VERIFY_TILES` (on): low-bit KV (q4_0/q4_1/q5_0/q5_1/iq4_nl, mixed with q8_0) on the Pascal DP4A decode/verify/fold/prefill routes;
- `GGML_CUDA_PASCAL_SHORT_TILE_MIN_KV` (8192): smallest KV length that uses the 1/2/3-query DP4A tiles (PR#30, PR#31), 32 to 8192 in steps of 32; below 8192 the last digits of the result change, any other value gives a warning and 8192
- `GGML_CUDA_PASCAL_STAGED_PREFILL_WIDE` (off (=1 on)): opt-in, unmeasured: stage any nq >= 128 and lift the 262144-row cap of the staged-V prefill shape
- `GGML_CUDA_TILE_FUSED_Q8` (on): GGML_CUDA_TILE_FUSED_Q8*: fused q8_0 (and q4_0 V) loads in the forked FP32 tile kernel lpt_flash_attn_tile (no
- `GGML_CUDA_TILE_FUSED_Q8_D512` (on): head 512 on the fused q8_0 FP32 tile (Gemma task models)
- `GGML_CUDA_TILE_FUSED_Q8_MAX_TOKENS` (16): GGML_CUDA_TILE_FUSED_Q8*: fused q8_0 (and q4_0 V) loads in the forked FP32 tile kernel lpt_flash_attn_tile (no

## Status

- Layout: D5 moves under way: fork-only blocks of 40+ lines now sit in `pascal/fattn/` folders (each is included at its old position, moved verbatim); smaller hooks stay in the upstream files.

## ViT attention on DP4A (Alex_C.T, 2026-12-20)

`ggml-cuda/pascal/fattn/alexct-vit-fattn.cuh`: flash attention for F32 Q/K/V with head size 64 / 72 / 80 (SigLIP-style
vision encoders), dispatch family `BEST_FATTN_KERNEL_ALEXCT_VIT`; mtmd keeps F32 K/V for those head sizes (no F16).
Q and K rows are rotated by R = H8 x DCT (Q.K exact), int8 with one scale per row; V int8 per key row, transposed per
64-key tile; register-tiled DP4A for Q.K and P.V, online softmax in FP32.

Measured on Qwen3.8 (2x P5000, one 4K image): attention 12.0 -> 6.8 s GPU time, image prompt 16.8 -> 14.1 s.
Accepted cost (user 12-20, speed and VRAM over precision): projector embedding relL2 vs the true-F32 projector
5.8 -> 8.8 %, step KLD 0.0051 -> 0.0056. Tried and dropped: V rotation, two-digit int8 P (slower than the FP32 tile),
SageAttention-style K/V mean smoothing (no gain).

Also measured 12-20 (Qwen3.8, 6 images x 3 questions vs the true-F32 projector): P.V with int16 P on DP2A was slower
(4K prompt 16.1 vs 14.3 s) and not more precise (step KLD 0.0084 vs 0.0056): dropped.
