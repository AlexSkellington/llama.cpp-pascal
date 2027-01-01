# sampling: Sampling on the devices and on the host

D5 category page (draft). Folder after the move: `ggml/src/ggml-cuda/pascal/sampling/` for CUDA code, `src/pascal/sampling/` for llama code, tests under `tests/pascal/sampling/`.

## Fork-only files that move here

- `ggml/src/ggml-cuda/lp137.cu`
- `ggml/src/ggml-cuda/lp140.cu`
- `ggml/src/ggml-cuda/sampling-device.cuh`
- `src/llama-lp140.h`

## Patches

From [registry/sampling.json](registry/sampling.json), written by `scripts/pascal/patches.py --update`.

| id | name | what it does | switch | probe | state |
|---|---|---|---|---|---|
| sampling-selection | Sampling selection | CPU prefilters, top-k candidate lists, token bans and constrained selection. | `GGML_CUDA_PASCAL_SAMPLING_SELECTION`, `LLAMA_PASCAL_OFF=sampling-selection` | yes | default-on |
| sampling-device | Sampling device | GPU sampling, speculative verification, deferred logits, and single-device routing. | `GGML_CUDA_PASCAL_SAMPLING_DEVICE`, `LLAMA_PASCAL_OFF=sampling-device` | yes | default-on |

Historical IDs and legacy probe aliases

- `sampling-selection` owns `0005`, `0015`, `0053`, `0054`, `0055`, `0056`, `0066`, `0131`, `0135`
- `sampling-device` owns `0140`, `0140c`, `0141`, `0143`, `0149`, `0164`, `0164b`

## Switches

See the [category switch table](registry/sampling-switches.md).

- `GGML_CUDA_KTP_TOPK` (on (=0 off)): kt-prefill: sm_61 radix top-k path
- `LLAMA_LP131` (on (=0 off)): keep the top-k shortcuts under a ban-only (-inf) logit bias
- `LLAMA_LP135` (on): GPU top-k also for reduced-vocab MTP draft heads (lists map draft rows to ids)
- `LLAMA_LP140` (on): sampler chain + speculative verify on the devices (vLLM-parity placement)
- `LLAMA_LP140_DRAFT` (on): sampler chain + speculative verify on the devices (vLLM-parity placement)
- `LLAMA_LP140_STATS` (4096): sampler chain + speculative verify on the devices (vLLM-parity placement)
- `LLAMA_LP164` (on): device sampling on one non-meta CUDA backend (separate drafts, -sm none/layer)
- `LLAMA_LP66` (on): GPU top-k candidate lists under tensor split + lazy full-logits fetch

## Status

- Layout: D5 moves under way: fork-only blocks of 40+ lines now sit in `pascal/sampling/` folders (each is included at its old position, moved verbatim); smaller hooks stay in the upstream files.

## Subsystem modes

Unset or `auto` uses the existing switches and shape guards. `off` bypasses the grouped paths.

- `GGML_CUDA_PASCAL_SAMPLING_SELECTION` (`off`, `auto`). GPU top-k lists and host top-k shortcut; the normal samplers stay available.
- `GGML_CUDA_PASCAL_SAMPLING_DEVICE` (`off`, `auto`). Device-resident sampling and speculative verification; off uses the host chain.

The device path accumulates normalization in compensated FP32, while the host chain sums sequentially. No rounding policy changes in this migration. Compare output probabilities at matching retained token IDs and sampler settings before tuning arithmetic.
