# mtmd: Multimodal projector split and reservation

D5 category page (draft). Folder after the move: `ggml/src/ggml-cuda/pascal/mtmd/` for CUDA code, `src/pascal/mtmd/` for llama code, tests under `tests/pascal/mtmd/`.

## Fork-only files that move here

- `tools/mtmd/mtmd-pool-reserve.h`

## Patches

From [registry/mtmd.json](registry/mtmd.json), written by `scripts/pascal/patches.py --update`.

| id | name | what it does | switch | probe | state |
|---|---|---|---|---|---|
| mtmd-projector | Mtmd projector | Device-split multimodal projector and its exact communication policy. | `LLAMA_PASCAL_MTMD_PROJECTOR`, `LLAMA_PASCAL_OFF=mtmd-projector` | yes | default-on |

Historical IDs and legacy probe aliases

- `mtmd-projector` owns `0163`, `0165-mtmd`

## Switches

See the [category switch table](registry/mtmd-switches.md).

- `LLAMA_MMPROJ_SPLIT` (1 (0 off, 2 any type)): tensor-split projector with -sm tensor
- `MTMD_LP165` (on): mtmd side: split projector all-reduces in exact FP32

## Pascal projector rule (Alex_C.T, 2026-12-20)

Every projector (mmproj) matmul runs on DP4A: no F16 or BF16 weights are left on Pascal.

**Build:**

```
python3 scripts/pascal/mmprojpad.py mmproj-BF16.gguf mmproj-Pascal-Q8_0-H32.gguf --all --had32
```

Build from the BF16 projector, never from a Q8_0 one: the rotation must be applied before the only quantization.

**What it does:**
- Every float matmul weight becomes Q8_0.
- ViT `ffn_down` rows that are not a multiple of 32 (SigLIP n_ff = 4304) are zero-padded to 4320. The matching `ffn_up` (+ bias) gets 16 zero output rows, so GELU(0) = 0 meets zero weights and the 0163 split still cuts the FFN at 2144 / 2176.
- With `--had32`, every weight row is rotated per 32-value block by the orthonormal Hadamard H32, and the GGUF lists the rotated tensors in `clip.vision.alexct_had32`.
- The patch kernel and the lookup tables become lossless F32.

**Runtime:**
- `build_mm` marks the listed matmuls with `GGML_HINT_ALEXCT_SRC1_HAD32`.
- CUDA rotates src1 with `alexct_had32_f32` (warp-shuffle FWHT, `ggml-cuda/pascal/mtmd/alexct-had32.cuh`) before the usual MMQ path. W x = (W H)(H x), and the int8 (q8_1) activations see their outliers spread over the block.
- The CPU backend asserts on the hint instead of computing without the rotation.

**Order matters:** a runtime without this change ignores the key and computes garbage with a rotated projector. Roll back the mmproj line before (or together with) the runtime.

**Measured 2026-12-20** (P5000 x2, `-sm tensor`, 6 images x 3 questions, greedy):
- References: the true-F32 projector built from BF16, `projtest.py`, and the embedding dump (`MTMD_DEBUG_EMBEDDINGS`).

| model | embedding relL2: production -> rule | step KLD: production -> rule | image prompt |
|---|---|---|---|
| Qwen3.8-27B | 6.8 % -> 5.8 % | 0.0066 -> 0.0051 | -1.0 % |
| Qwen4-35B-A3B | 10.0 % -> 8.8 % | 0.163 -> 0.118 | -1.9 % |
| Qwen3.6-35B-A3B | 12.0 % -> 8.2 % | 0.0054 -> 0.0058 (flat) | -1.9 % |

The rule also gives about 60 MiB less VRAM per GPU and files about 100 MB smaller.

**What does not work:**
- **Q8_0 without the rotation:** relL2 9.7 / 11.4 / 18.1 %.
- **A Q8_0 patch kernel:** pixel patches are smooth. Unrotated, relL2 goes up 2-8 points. Rotated it is worse, because the Hadamard piles the energy into one coefficient.

**Still open:** vision attention stays on the FP32 tile with F16 K/V (head 72).
- It is 79-81 % of the encoder's kernel time: about 12 s of GPU time per 4K image on Qwen3.8, both GPUs summed.
- The F32 ring all-reduce (0165) is another 7 %.
- A DP4A attention route for head 72 is the next lead.

## Status

- Layout: not moved yet (D5 waits for #67 to #70 to merge).

### Patch embedding on DP4A (pix8, 2026-12-20)

`mmprojpad.py --all --had32 --pix8`: the patch kernel is stored 2D Q8_0 with the image normalization folded in
(W / 255 std, constant part into `v.patch_embd.bias`); `v.alexct_pix_scale` / `v.alexct_pix_shift` turn the
normalized pixels back into u - 128, which int8 holds exactly, and `build_patch_conv` runs a patch gather + DP4A
matmul. Qwen3.8: step KLD vs the true-F32 projector 0.0056 -> 0.0048 (best of all arms), image prompt unchanged.
Projectors without the pix tensors keep the F32 im2col conv (`build_conv_2d_f32`, no F16 anywhere).

## Subsystem modes

Unset or `auto` uses the existing switches and shape guards. `off` bypasses the grouped paths.

- `LLAMA_PASCAL_MTMD_PROJECTOR` (`off`, `auto`). Experimental tensor split for eligible vision projectors. Off uses the ordinary projector placement.

Auto applies the existing projector type and device eligibility rules.
