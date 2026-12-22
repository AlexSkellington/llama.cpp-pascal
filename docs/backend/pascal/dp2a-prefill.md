# DP2A prefill (int16 activations)

Opt-in: `GGML_CUDA_DP2A_PREFILL=1` takes prefill matmuls of 64 columns and more; a larger value (for example `=128`) is the smallest batch it takes. Off (unset or `0`): the matmul path is unchanged, bit for bit.

Code: `ggml/src/ggml-cuda/pascal/mmq/alex-c-t-dp2a.cu` (kernels `alex_c_t_quantize_q16`, `alex_c_t_mul_mat_dp2a_q8_0`). Hook: one call at the top of the quantized path in `ggml_cuda_mul_mat` (`ggml-cuda.cu`), before MMVQ and MMQ. No change to `mmq.cuh`, `mmq.cu`, `mmq-load-tiles.cuh` or `mmq-config-pascal-dp4a.cuh`.

## What it does

- **Activations:** `block_q16_alex_c_t`, 32 int16 values and one float scale (`d = max|x| / 32767`, `q = round(x / d)`), 68 bytes. One warp quantizes one block.
- **Weights:** Q8_0 as stored (int8, one half scale per 32).
- **Inner step:** one int8 weight word `w` (4 weights) with two int16 activation words: `s = __dp2a_lo(a0, w, s); s = __dp2a_hi(a1, w, s)`, then one scale multiply per 32 weights. A block sum stays below `32 * 127 * 32767 < 2^31`.
- **Tile:** the reviewer's best standalone shape, 128 weight rows x 64 columns per 256-thread block, 4 x 8 outputs per thread, K staged 128 at a time, 36 608 bytes shared memory, `__launch_bounds__(256, 2)`. 128 registers, no spills (sm_61, ptxas). A thread owns rows `lane + 32*i`, so weight reads from shared memory are conflict-free (row stride 33 words); the 8 columns are shared by the warp, so activation reads are broadcasts. The block loop over the 4 blocks of a stage is not unrolled, which keeps the loop body about 4 KB.
- **Applies when:** Q8_0 weights, F32 activations and output, contiguous weights, `K % 128 == 0`, no batch dimensions (`ne2 == ne3 == 1`), compute capability 6.1 or newer, not HIP or MUSA. Anything else takes the usual path.

## Which weight formats can share the kernel

The kernel needs int8 weight values with one scale per 32. In `mmq.cuh` the DP4A loaders that expand a format to that layout are the ones whose dot is `vec_dot_q8_0_q8_1_dp4a`. A W*n*A16 version of those is mostly selector work: reuse the loader's expansion into shared memory, then this inner loop.

| Shares the int8 + one-scale-per-32 layout | Needs more than the selector |
|---|---|
| Q1_0, Q2_0, Q5_0, Q8_0, IQ2_XXS, IQ3_XXS, IQ3_S, IQ4_XS, IQ4_NL, MXFP4 | **One scale per 16** (`vec_dot_q8_0_16_q8_1`): IQ2_XS, IQ2_S, NVFP4. A half-block scale, so two scale multiplies per 32. |
| | **Needs the activation block sum** (`vec_dot_q8_1_q8_1`, a min or offset term): Q5_1, IQ1_S. The quantizer has to store the int16 sum per block too. |
| | **Own dot, packed values** (`vec_dot_q4_0`, `q4_1`, `q2_K`, `q3_K`, `q4_K`, `q5_K`, `q6_K`): Q4_0, Q4_1, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K. Their loaders keep nibbles or 2-bit groups. Q4_0 can expand to int8 (minus 8) and share the kernel. Q4_1, Q4_K and Q5_K have 32-value groups with a min, so they need the block sums. Q3_K and Q6_K have 16-value sub-block scales (the one-scale-per-16 variant), and Q2_K has both 16-value scales and mins. |

## Status

- CPU only: a C++ model of the kernel's tiling and integer math (same indices, same `dp2a` arithmetic, partial tiles M=200, N=70, K=256) matches an integer reference to 4e-7 of the RMS, and a float reference to NMSE 2.9e-5 (the int8 weights). The CUDA objects compile for sm_61 with no warnings, and the SASS uses `IDP.2A.LO/HI.S16.S8`.
- Not run on a GPU. New `test-backend-ops` cases: Q8_0 x F32, m 128 and 200, n 64, 70 and 512, k 128 and 1024.

## GPU checks

1. `GGML_CUDA_DP2A_PREFILL=1 ./test-backend-ops -o MUL_MAT -b CUDA0`: PASS when every MUL_MAT case passes (the Q8_0 cases with n >= 64 and k % 128 == 0 run the new kernel). Run it once without the switch too: the same result as on `pascal`.
2. Speed: `GGML_CUDA_DP2A_PREFILL=1 ./test-backend-ops perf -o MUL_MAT -b CUDA0 -p "type_a=q8_0"` against the same run without the switch, and the standalone 4x8 figure (13.18 TOPS).
3. Model: a Q8_0 model (or Q8_0 tensors in production) with `llama-perplexity` on and off; int16 activations should be at least as close as the default int8 path.
