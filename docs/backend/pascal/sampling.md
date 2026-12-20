# sampling: Sampling on the devices and on the host

D5 category page (draft). Folder after the move: `ggml/src/ggml-cuda/pascal/sampling/` for CUDA code, `src/pascal/sampling/` for llama code, tests under `tests/pascal/sampling/`.

## Fork-only files that move here

- `ggml/src/ggml-cuda/lp137.cu`
- `ggml/src/ggml-cuda/lp140.cu`
- `ggml/src/ggml-cuda/sampling-device.cuh`
- `src/llama-lp140.h`

## Patches

From the ledger ([consolidation.md](../pascal-62/consolidation.md)).

| id | title | live | disposition |
|---|---|---|---|
| 0005 | CPU top-k prefilter when the chain starts with top-k | default-on | KEEP |
| 0015 | AVX2 skip-below helper for the 0005 prefilter (runtime dispatch) | default-on | KEEP |
| 0053 | vLLM min_tokens/bad_words/spaces_between_special bans; p==0 candidates skipped in dist | default-on | KEEP |
| 0054 | vLLM output extras: repetition_detection, stream_interval, logprob_token_ids, prompt_token_ids/prompt_text, return_tokens_as_token_ids | default-on | KEEP |
| 0055 | vLLM structural_tag, prompt_logprobs, mm_processor_kwargs/media_io_kwargs pixel/fps limits | default-on | KEEP |
| 0056 | caller decides whether the prefilter may be used; grammar/reasoning-budget first pass gets the full vocab | default-on | KEEP |
| 0066 | GPU top-k candidate lists under tensor split + lazy full-logits fetch | default-on | KEEP |
| 0131 | keep the top-k shortcuts under a ban-only (-inf) logit bias | default-on | KEEP |
| 0135 | GPU top-k also for reduced-vocab MTP draft heads (lists map draft rows to ids) | default-on | KEEP |
| 0140 | sampler chain + speculative verify on the devices (vLLM-parity placement) | default-on | KEEP |
| 0140c | verify-request state (lp140c) of the next lp140 run | default-on | MERGE INTO 0143 |
| 0141 | copy deferred logits rows before the next ubatch reuses them | default-on | KEEP |
| 0143 | rejection sampler of a speculative verify on the devices | default-on | KEEP |
| 0149 | LLAMA_LP140_DEBUG bail diagnostics (lp149_dbg / lp149_chain) | diagnostic-only | MERGE INTO 0140 |
| 0164 | device sampling on one non-meta CUDA backend (separate drafts, -sm none/layer) | default-on | KEEP |
| 0164b | single-GPU lists = the pair merged count; backend-sampled rows counted apart | default-on | MERGE INTO 0164 |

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
