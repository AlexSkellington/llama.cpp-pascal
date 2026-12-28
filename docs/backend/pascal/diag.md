# diag: Diagnostics and traces (off by default)

D5 category page (draft). Folder after the move: `ggml/src/ggml-cuda/pascal/diag/` for CUDA code, `src/pascal/diag/` for llama code, tests under `tests/pascal/diag/`.

## Patches

From [patches.json](patches.json), written by `scripts/pascal/patches.py --update`.

| id | name | what it does | switch | probe | state |
|---|---|---|---|---|---|
| 0181 |  | GGML_CUDA_GRAPH_DEBUG names every brand-new CUDA graph | - | - | diagnostic-only |
| 0183 |  | LLAMA_GRAPH_REUSE_DEBUG names every graph rebuild | `LLAMA_GRAPH_REUSE_DEBUG` | - | diagnostic-only |
| 0218 | step-and-op-timer | Alex_C.T: GGML_CUDA_ALEX_C_T_OPTIME=1 logs per device and graph size the time of one step, the GPU time inside it, the host enqueue time and the idle rest, with CUDA graphs left on, and the GPU timeline split into computes, all-reduces (with the wait for the other device) and the gaps between them; =2 also logs the GPU time per op and shape, with CUDA graphs off and the stream held until each compute is enqueued, so launch gaps stay out. Events are read once done, so it adds no synchronization. For comparing decode on cards with different SM counts and clocks (P5000 against P6000). | `GGML_CUDA_ALEX_C_T_OPTIME`, `GGML_CUDA_ALEX_C_T_OPTIME_EVERY`, `GGML_CUDA_ALEX_C_T_OPTIME_TOP`, `GGML_CUDA_ALEX_C_T_OPTIME_HOLD`, `GGML_CUDA_ALEX_C_T_OPTIME_HOLD_MS`, `LLAMA_PASCAL_OFF=0218` | yes | diagnostic-only |
| 0223 | decode-sweep | Alex_C.T: tests/pascal/mmvq/decode-sweep times the decode mat-vec kernels (MUL_MAT and MUL_MAT_ID at 1 to 4 tokens) on one GPU for every launch setting that the run-time switches of kd-moe, kt, kd-kt, pf-rpb, 0166, 0145 and kd-mmvf can choose, each in its own child process, with CUDA graphs and distinct weight copies so launch gaps and L2 stay out. It reports the current setting's median and spread, the fastest setting with the same output bits (a setting with other bits is listed, never picked), and the read bandwidth against a device copy and per SM, so a P6000 (30 SMs) and a P5000 (20 SMs) can be compared. Shapes from --defaults (the launch tables' comments), --gguf FILE --split N, or the command line. A standalone binary; nothing in the server or the kernels changes. | - | - | diagnostic-only |
| DISPATCH-TRACE |  | GGML_CUDA_DISPATCH_TRACE: per-node dispatch, fusion, in-place and all-reduce path log, DT-UNPACK notes, dispatch_diff.py | - | - | diagnostic-only |
| GGML_CUDA_LAUNCH_COUNT | launch-count-and-kernel-report | kernel-launch counter per graph compute (CUDA + per meta compute); GGML_CUDA_KERNEL_REPORT=FILE lists the kernel behind every part of a model and the parts on the processor, rule_check.py --ran names what computes outside DP4A, DP2A, FP32 and INT32 | `GGML_CUDA_LAUNCH_COUNT`, `GGML_CUDA_LAUNCH_COUNT_EVERY`, `GGML_CUDA_KERNEL_REPORT` | - | diagnostic-only |
| GGML_CUDA_POOL_LOG |  | log every CUDA pool growth (vmm and legacy pools) | `GGML_CUDA_POOL_LOG` | - | diagnostic-only |
| GGML_META_DEBUG |  | meta debug: split-state dump (upstream) + per-compute plan hit/miss log (fork) | - | - | diagnostic-only |
| fa-trace-flags |  | GGML_CUDA_LP0027_TRACE / GGML_CUDA_LP0024_TRACE route tracing | `GGML_CUDA_LP0024_TRACE`, `GGML_CUDA_LP0027_TRACE` | - | diagnostic-only |

## Switches

Full rows in [switches.md](switches.md#diag).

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
