# diag: Diagnostics and traces (off by default)

D5 category page (draft). Folder after the move: `ggml/src/ggml-cuda/pascal/diag/` for CUDA code, `src/pascal/diag/` for llama code, tests under `tests/pascal/diag/`.

## Patches

From [registry/diag.json](registry/diag.json), written by `scripts/pascal/patches.py --update`.

| id | name | what it does | switch | probe | state |
|---|---|---|---|---|---|
| diag-tracing | Diag tracing | Execution traces, CUDA Graph and launch reporting, and per-step timing and sweeps. | `GGML_PASCAL_DIAG_TRACING`, `LLAMA_PASCAL_OFF=diag-tracing` | yes | default-on |
| diag-state | Diag state | Registry controls, buffer and allocator diagnostics, and checkpoint/state diagnostics. | `GGML_PASCAL_DIAG_STATE`, `LLAMA_PASCAL_OFF=diag-state` | yes | default-on |

Historical IDs and legacy probe aliases

- `diag-tracing` owns `0181`, `0183`, `0218`, `0223`, `DISPATCH-TRACE`, `GGML_CUDA_LAUNCH_COUNT`, `fa-trace-flags`, `chat-tool-injection`
- `diag-state` owns `GGML_CUDA_POOL_LOG`, `GGML_META_DEBUG`, `0245`

## Switches

See the [category switch table](registry/diag-switches.md).

- `GGML_CUDA_LAB_MMQ_PACK_TRACE` (unset): GGML_CUDA_LAB_MMQ_PACK prefill matmul pairs sharing one Q8_1 pack
- `GGML_CUDA_LAUNCH_COUNT` (off): kernel-launch counter per graph compute (CUDA + per meta compute)
- `GGML_CUDA_LAUNCH_COUNT_EVERY` (1000): kernel-launch counter per graph compute (CUDA + per meta compute)
- `GGML_CUDA_LP0023_TRACE` (off (=1 traces)): RMS_NORM -> MUL -> SILU(gate) -> MUL in one kernel (GDN output norm), original reduction order
- `GGML_CUDA_LP0024_TRACE` (off (diagnostic)): GQA-6 fold layout: six real heads packed into the 8-column tile for 1-3 token q8_0 decode (lpt_flash_attn_tile
- `GGML_CUDA_LP0025_TRACE` (off (set = trace)): packed-row CONCAT path for narrow (ne0<=32, ne1>=128) dim-0 concats
- `GGML_CUDA_LP0027_TRACE` (off (diagnostic, getenv per call)): DP4A prefill kernel (lpdp4a_tile, int8 Q blocks, FP32 softmax) for head 256 q8_0 K/V, >=128 queries, >=1024 KV
- `GGML_CUDA_POOL_LOG` (off): log every CUDA pool growth (vmm and legacy pools)
- `LLAMA_BUF_GROW_LOG` (off (=1 on)): log each compute buffer growth after load (main, decode slot or lazy slot)
- `LLAMA_CKPT_TIMING` (off (diag)): state copies: one stream sync per device (deferred CUDA syncs) + threaded stage memcpy
- `LLAMA_GRAPH_REUSE_DEBUG` (off): LLAMA_GRAPH_REUSE_DEBUG names every graph rebuild
- `LLAMA_LP0187E_LOG` (off (diag)): --fit probes and every tensor-split reserve refuse a compute buffer the GPUs cannot hold (measured, not tried)
- `LLAMA_LP131_CHECK` (off (diag)): keep the top-k shortcuts under a ban-only (-inf) logit bias
- `LLAMA_LP140_CHECK` (off (diag)): sampler chain + speculative verify on the devices (vLLM-parity placement)
- `LLAMA_LP140_DEBUG` (off (diag)): sampler chain + speculative verify on the devices (vLLM-parity placement)
- `LLAMA_LP173_DEP` (off (diag)): QSA: small batches score k-pool rows in place (no full-context gather per layer) + diagnostics
- `LLAMA_LP66_CHECK` (off (diag)): GPU top-k candidate lists under tensor split + lazy full-logits fetch
- `LLAMA_MTP_STEP_TIMING` (off (diag)): MTP draft chain on the devices (stage A: draft-vocab embedding table; stage B: chained steps sampled on device
- `LLAMA_UB_KV_LOG` (off (diag)): adaptive ubatch for any model: reserve --ubatch-reserve N at full context, measure the KV length each larger u

## Status

- Layout: D5 moves under way: fork-only blocks of 40+ lines now sit in `pascal/diag/` folders (each is included at its old position, moved verbatim); smaller hooks stay in the upstream files.

## Subsystem modes

Unset or `auto` uses the existing switches and shape guards. `off` bypasses the grouped paths.

- `GGML_PASCAL_DIAG_TRACING` (`off`, `auto`). CUDA dispatch tracing and operator timing. Off suppresses these traces.
- `GGML_PASCAL_DIAG_STATE` (`off`, `auto`). CUDA allocator pool growth logging. The patch report is available in both modes.

The patch registry reports configured host modes even if the corresponding operation did not run.
