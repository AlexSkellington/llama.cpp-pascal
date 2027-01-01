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

From [registry/fattn.json](registry/fattn.json), written by `scripts/pascal/patches.py --update`.

| id | name | what it does | switch | probe | state |
|---|---|---|---|---|---|
| fattn-prefill | pascal-flash-attention-prefill | Native attention prefill, staging and packed K/V pre-passes. | `GGML_CUDA_PASCAL_FATTN_PREFILL`, `GGML_CUDA_LP0027`, `LLAMA_PASCAL_OFF=fattn-prefill` | yes | default-on |
| fattn-decode-qk | pascal-flash-attention-decode-scores | Pascal decode and verification Q.K tile selection with DP4A or INT16-by-INT8 DP2A. | `GGML_CUDA_PASCAL_FATTN_DECODE_QK`, `GGML_CUDA_PASCAL_FATTN_SHORT_TILE_MIN_KV`, `GGML_CUDA_LP0031`, `LLAMA_PASCAL_OFF=fattn-decode-qk` | yes | default-on |
| fattn-decode-pv | pascal-flash-attention-decode-values | Select FP32, INT16 DP2A or INT8 DP4A value accumulation for Pascal decode and verification. | `GGML_CUDA_PASCAL_FATTN_DECODE_PV`, `GGML_CUDA_FATTN_DP2A_PV`, `LLAMA_PASCAL_OFF=fattn-decode-pv` | yes | default-on |
| fattn-fp32-tile | Fattn fp32 tile | Floating-point and fused-cache attention tiles, including folded heads and vector readers. | `GGML_CUDA_PASCAL_FATTN_FP32_TILE`, `LLAMA_PASCAL_OFF=fattn-fp32-tile` | yes | default-on |
| fattn-guards | Fattn guards | Attention dispatch guards, shared mask scans and cache conversion safety. | `GGML_CUDA_PASCAL_FATTN_GUARDS`, `LLAMA_PASCAL_OFF=fattn-guards` | yes | default-on |

Historical IDs and legacy probe aliases

- `fattn-prefill` owns `0027`, `0050`, `0073`, `0108`, `0130`, `GGML_CUDA_PASCAL_DUAL_KV_STAGING`, `GGML_CUDA_PASCAL_IQ4_NL_STAGED_PREFILL`, `IQ4NL-PACK-PAIR`, `PR#28`, `PR#32`, `PR#33`, `PR#34`, `PR#35`, `PR#37`, `0201`
- `fattn-decode-qk` owns `0031`, `0067`, `0079`, `0111`, `0111b`, `0111c`, `0111d`, `0123`, `0162`, `0196`, `GGML_CUDA_PASCAL_Q8_SHORT_TILES`, `GGML_CUDA_PASCAL_Q8_VERIFY_TILES`, `PR#30`, `PR#31`, `lp111-template-instances`
- `fattn-decode-pv` owns `0256`
- `fattn-fp32-tile` owns `0024`, `0044`, `0051`, `0051f`, `0071`, `0209`, `FATTN-VEC-PACKED-KQ`, `fused-q8`
- `fattn-guards` owns `0022`, `PASCAL-POLICY`, `upstream-34597`, `0238`

## Switches

See the [category switch table](registry/fattn-switches.md).

| Switch | Modes | Unset |
|---|---|---|
| `GGML_CUDA_PASCAL_FATTN_DECODE_PV` | `off`, `fp32`, `dp2a`, `dp2a-decode`, `dp4a` | Existing value path, or DP2A via `GGML_CUDA_FATTN_DP2A_PV=1` |
| `GGML_CUDA_PASCAL_FATTN_DECODE_QK` | `off`, `dp4a`, `dp2a` | Existing decode gates, including the legacy LP0027 dependency |
| `GGML_CUDA_PASCAL_FATTN_PREFILL` | `off`, `dp4a` | Existing prefill gates |
| `GGML_CUDA_PASCAL_FATTN_SHORT_TILE_MIN_KV` | Cache rows from 32 to 8192, in steps of 32 | `GGML_CUDA_PASCAL_SHORT_TILE_MIN_KV`, then the existing default |

P.V `fp32` keeps the regular decode tiles' existing FP32 value accumulation.
`off` uses that fallback without counting it as selected by the P.V switch.
The P.V probe counts native DP2A and the regular packed-cache decode tiles.
Other attention routes keep their own value representation and probes.

Q.K `off` bypasses the Pascal DP4A decode tiles, including the long-context
six-head fold and the DP2A P.V tile that depends on DP4A Q.K. Existing vector
and generic tile fallbacks keep their own math. Short-tile and verify gates
still apply within the decode route. Explicit prefill selection affects the
128-query-and-larger native prefill tiles independently. Workspace estimation
and dispatch use the same native-path eligibility predicates. The counters
report host dispatches, including CUDA Graph capture, and omit graph replay.

Qualify unset switches and old aliases against the base, then compare each
mode on stock P5000 and P6000 pairs. Cover one- through four-query decode and
MTP verification, the short-tile crossover, prefill at 127 and 128 queries,
all four IQ4_NL/Q8_0 K/V combinations, and both captured and uncaptured
execution. Include sparse masks, unsupported head sizes, and memory reservation
when a native path is disabled. Record KLD and output agreement independently
from throughput.

## INT16 decode query qualification

`GGML_CUDA_PASCAL_FATTN_DECODE_QK=dp2a` quantizes each 32-element query
block to INT16 on SM 6.1. It reads IQ4_NL or Q8_0 keys in place. It covers
D=128 or 256 and one to eight queries, including compact K/V row lists.
For sparse masks with an advertised row limit, the existing live-tile
scan can omit masked blocks. The value switch independently allows
FP32 accumulation or DP2A. The default query mode, fallback shapes,
and prefill dispatch remain on their existing paths.

For the latency and numerical comparison, change only Q.K and P.V.
Wide decode kernels read INT16 query words in aligned groups of four.
The packed INT8 query path reads pairs of words. Two- and three-query
batches use their own column counts. The dense six-head fold keeps
multiple heads on each cache load, and split-K sizing is unchanged.
The wide P.V DP2A path accumulates a subset of query columns at a time
to reduce its live register set.

The experimental `P.V=dp4a` path quantizes the product of the
softmax probability times the stored V-block scale to a signed integer
in [-32639, 32639]. Two signed byte planes reconstruct that integer as
high × 256 + low. Two DP4A instructions process four keys, with the two
integer sums combined before FP32 scale application. Each tile accumulates
in INT32 before applying the block scale in FP32. This adds rounding
compared with DP2A and remains opt-in.

The fixture compares its first output head with an FP32 reference
using dequantized K/V and prints synchronized operator latency and
actual mode probes. Profile CUDA kernel latency separately. On stock
P5000 and P6000 pairs, cover all six mode combinations:

```sh
for qk in dp4a dp2a; do
    for pv in fp32 dp2a dp4a; do
        for kind in iq4_nl q8_0; do
            for d in 128 256; do
                for q in 1 2 3 4; do
                    for kv in 4096 16384 65536 262144; do
                        GGML_CUDA_PASCAL_FATTN_DECODE_QK=$qk \
                            GGML_CUDA_PASCAL_FATTN_DECODE_PV=$pv \
                            test-fattn-dp2a-qk CUDA0 $kind $d $q $kv dense
                    done
                    for layout in rows mask; do
                        GGML_CUDA_PASCAL_FATTN_DECODE_QK=$qk \
                            GGML_CUDA_PASCAL_FATTN_DECODE_PV=$pv \
                            test-fattn-dp2a-qk CUDA0 $kind $d $q 16384 $layout
                    done
                done
            done
        done
    done
done

# Exercise the dense six-head fold and the single-head fallback.
for heads in 6 1; do
    GGML_CUDA_PASCAL_FATTN_DECODE_QK=dp2a \
        GGML_CUDA_PASCAL_FATTN_DECODE_PV=dp2a \
        test-fattn-dp2a-qk CUDA0 iq4_nl 256 4 65536 dense $heads
done
```

The sparse DP4A reference can select an existing vector or generic tile.
Record the actual route rather than attributing every fallback to DP4A.
Include Qwen4 sparse long-context KLD and MTP acceptance, shared-cache
allocation, and paired prefill checks before selecting a default.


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

## Decode attention with P.V on DP2A (0256, Alex_C.T, 2026-12-29, opt-in, not timed on a card yet)

`GGML_CUDA_FATTN_DP2A_PV=1`. Kernel: `pascal/fattn/alexct-fattn-dp2a-pv-kernel.cuh`, launcher and conditions: `alexct-fattn-dp2a-pv.cu`.
Off (default), nothing changes. On, it takes the decode and MTP-verify batches (fewer than 128 queries) of sm_61 with

- K and V in IQ4_NL or Q8_0, any mix,
- head size 256 with 8 query heads per K/V head (or a multiple) or the six-head fold, head size 128 with a multiple of 8,
- a shared FP16 mask, cache rows in multiples of 256, no ALiBi, soft cap, sinks or row lists.

Everything else takes the path it takes today. Head size 128 has no DP4A decode tile today: with the switch on it also stops converting such a
cache to FP16 for each call.

Q.K (INT8, DP4A) and the FP32 softmax are those of 0111 / 0031 and give the same bits. The 32 rows of V of a tile stay INT8 in 8 KB of shared
memory; the FP32 tile needs four stages of 8 KB. The scale of each V block goes into P, `P*d` becomes INT16 against the largest `P` and `d` of the
tile, and DP2A sums two keys at a time in INT32. The rounding of `P*d` is the only approximation, so **the output is not bit for bit that of the
FP32 tile**: 3e-5 to 5e-5 of its length away from the exact product, where the FP32 tile is 5e-7 away and the INT8 Q of both tiles costs 1e-2.

An INT16 P on DP2A was slower in the ViT attention above. There it replaced DP4A; here it replaces FP32 with a V that is unpacked in each tile.

Accuracy and timing against today's tiles, same query columns (last argument: largest cache, `0` for accuracy only):

```sh
nvcc -arch=sm_61 -std=c++17 -O3 -use_fast_math -extended-lambda \
    -Iggml/include -Iggml/src -Iggml/src/ggml-cuda \
    tests/pascal/fattn/fattn-dp2a-pv.cu -o test-fattn-dp2a-pv
./test-fattn-dp2a-pv 262144
```

## Subsystem modes

Unset or `auto` uses the existing switches and shape guards. `off` bypasses the grouped paths.

- `GGML_CUDA_PASCAL_FATTN_FP32_TILE` (`off`, `auto`). Fused packed-cache and head-folded floating-point tiles.
- `GGML_CUDA_PASCAL_FATTN_GUARDS` (`off`, `auto`). Prefer the fork's quantized-cache dispatch over upstream quantized tiles. Capacity guards remain in effect.

Off for the FP32-tile group bypasses its fused cache readers. Off for the guards group lets the upstream quantized route qualify under its usual rules. Required mask scans and vision memory safeguards still run when needed.

### DP4A resource qualification

Compare against 5ebf405ea on stock-clock P5000 and P6000. Check ptxas spill
loads/stores separately from stack frame size. For value accumulation compare
all six QK/PV pairs and include dense GQA6 and compact row-list tails. The
two-plane value path expands shared probability storage. Record occupancy,
shared memory and both error and time before considering a default change.

For the legacy QK tile compare D=256, GQA2/4/6/8, aligned and partial KV, Q8_0
and IQ4_NL. Include packed prefill independently from decode and verify the
emitted shared-load width and the two- versus three-block configurations.

### DP2A generation with FP32 prompt values

Set `GGML_CUDA_PASCAL_FATTN_DECODE_QK=dp2a` and
`GGML_CUDA_PASCAL_FATTN_DECODE_PV=dp2a-decode` to opt in on SM 6.1.
A model opts in by setting `attn_prompt_route` in its graph. Its prompt-only
server batches then omit K/V row lists and FlashAttention uses the regular
Pascal prefill route (identical to leaving the decode switches unset).
Generation and speculative verification keep row lists and DP2A. Mixed
batches and clients without a prompt hint follow the ordinary DP2A mode.

The mark matters only to a model that puts its prompts on row lists: with the
lists, a prompt is cut into groups of eight queries, and each group goes
through the packed decode tile. Without them, prompts of 128 queries and more
already take the prefill route. For a model that does not opt in,
`dp2a-decode` and `dp2a` build the same graphs and launch the same kernels, for
prompts and for decode. A speed difference between the two modes on such a
model is measurement noise.

The prompt graph without row lists has cache-wide masks, and its attention can
need FP16 copies of a packed K/V. Both graphs are therefore reserved at load,
so the compute buffers are as large as with the decode switches unset.

This mode can change generated text. Compare against both ordinary DP2A
and the unset modes at matched stock clocks. Record which attention
routes fire, and check incremental prompts, prompt tails and MTP
verification as well as bulk prefill.

### What can change the output bits of an attention kernel

Two changes that leave the source arithmetic alone can still move the last bits
and, after many tokens, a greedy text:

- **Blocks per SM.** `launch_fattn` splits the keys by the occupancy of the
  kernel, and the parts are summed in FP32. A launch bound, register count or
  shared memory size that changes the occupancy changes the split. A minimum of
  two blocks for the 32-column `lpdp4a_tile` took it from 80 to 128 registers
  and from three blocks per SM to two.
- **Loop shape under fast math.** In `a*b + c*d`, the compiler version and the
  surrounding loops decide which product is fused. The DP2A tiles fix it with
  explicit FMAs. The mapped tiles fuse the new sum for all columns of a warp but
  the last one, and the last column fuses the rescale. This is what CUDA 12.9 made
  of the plain source that reference texts come from, so keep both forms.
  One-head tiles with rows (`ncols2 == 1`) still use the plain source.
  The unmapped tiles fuse the rescale for every column.

`__syncwarp()` between two column passes adds no instruction on sm_61. It keeps
ptxas from mixing the passes, which is what filled the 128 registers.

The DP2A tiles do not spill at 128 registers with CUDA 12.9. The fences and the
choice between `row_map` and its pointer are tuned per shape for that compiler.
Check `ptxas -v` for stack use again after a change to the tile or the compiler.
