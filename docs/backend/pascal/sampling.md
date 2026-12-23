# sampling: Sampling on the devices and on the host

D5 category page (draft). Folder after the move: `ggml/src/ggml-cuda/pascal/sampling/` for CUDA code, `src/pascal/sampling/` for llama code, tests under `tests/pascal/sampling/`.

## Fork-only files that move here

- `ggml/src/ggml-cuda/lp137.cu`
- `ggml/src/ggml-cuda/lp140.cu`
- `ggml/src/ggml-cuda/sampling-device.cuh`
- `src/llama-lp140.h`

## Patches

From [patches.json](patches.json), written by `scripts/pascal/patches.py --update`.

| id | name | what it does | switch | probe | state |
|---|---|---|---|---|---|
| 0005 | cpu-top-k-prefilter | CPU top-k prefilter when the chain starts with top-k | `LLAMA_PASCAL_OFF=0005` | yes | default-on |
| 0015 | avx2-top-k-prefilter | AVX2 skip-below helper for the 0005 prefilter (runtime dispatch) | `LLAMA_PASCAL_OFF=0015` | yes | default-on |
| 0053 | vllm-token-bans | vLLM min_tokens/bad_words/spaces_between_special bans; p==0 candidates skipped in dist | `LLAMA_PASCAL_OFF=0053` | yes | default-on |
| 0054 | vllm-output-options | vLLM output extras: repetition_detection, stream_interval, logprob_token_ids, prompt_token_ids/prompt_text, return_tokens_as_token_ids | `LLAMA_PASCAL_OFF=0054` | yes | default-on |
| 0055 | vllm-structured-input | vLLM structural_tag, prompt_logprobs, mm_processor_kwargs/media_io_kwargs pixel/fps limits | `LLAMA_PASCAL_OFF=0055` | yes | default-on |
| 0056 | prefilter-safe-with-grammar | caller decides whether the prefilter may be used; grammar/reasoning-budget first pass gets the full vocab | `LLAMA_PASCAL_OFF=0056` | yes | default-on |
| 0066 | gpu-top-k-lists | GPU top-k candidate lists under tensor split + lazy full-logits fetch | `LLAMA_LP66`, `LLAMA_LP66_CHECK`, `LLAMA_PASCAL_OFF=0066` | yes | default-on |
| 0131 | top-k-with-token-bans | keep the top-k shortcuts under a ban-only (-inf) logit bias | `LLAMA_LP131`, `LLAMA_LP131_CHECK`, `LLAMA_PASCAL_OFF=0131` | yes | default-on |
| 0135 | gpu-top-k-draft-heads | GPU top-k also for reduced-vocab MTP draft heads (lists map draft rows to ids) | `LLAMA_LP135`, `LLAMA_PASCAL_OFF=0135` | yes | default-on |
| 0140 | gpu-sampling | sampler chain + speculative verify on the devices (vLLM-parity placement) | `LLAMA_LP140`, `LLAMA_LP140_DRAFT`, `LLAMA_LP140_STATS`, `LLAMA_LP140_CHECK`, `LLAMA_LP140_DEBUG`, `LLAMA_PASCAL_OFF=0140` | yes | default-on |
| 0140c |  | verify-request state (lp140c) of the next lp140 run | - | - | part of 0143 |
| 0141 | keep-deferred-logits | copy deferred logits rows before the next ubatch reuses them | `LLAMA_PASCAL_OFF=0141` | yes | default-on |
| 0143 | gpu-speculative-verify | rejection sampler of a speculative verify on the devices | `LLAMA_PASCAL_OFF=0143` | yes | default-on |
| 0149 |  | LLAMA_LP140_DEBUG bail diagnostics (lp149_dbg / lp149_chain) | - | - | part of 0140 |
| 0164 | gpu-sampling-one-card | device sampling on one non-meta CUDA backend (separate drafts, -sm none/layer) | `LLAMA_LP164`, `LLAMA_PASCAL_OFF=0164` | yes | default-on |
| 0164b |  | single-GPU lists = the pair merged count; backend-sampled rows counted apart | - | - | part of 0164 |

## Switches

Full rows in [switches.md](switches.md#sampling).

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
