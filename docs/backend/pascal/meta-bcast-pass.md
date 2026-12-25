# Meta broadcast pass (design note)

Opt-in: `LLAMA_META_BCAST_PASS=1`. Code: `ggml/src/pascal/meta/meta-bcast-pass.h`, test: `tests/pascal/meta/test-meta-bcast-pass.cpp`.

## Problem

Under `-sm tensor`, a tensor computed on one device (split state NONE, e.g. `P x` with a weight pinned by `LLAMA_SPLIT_FORCE`) may only meet MIRRORED sources and sources on the same device. Where it meets a split or partial source, the split state rule rejects the node and the load aborts. `GGML_TENSOR_FLAG_BCAST` fixes that one tensor: it is computed on its device and copied to the others (graph compute syncs right after it), so its state becomes MIRRORED. Today only model code sets the flag (qwen4exp, two places), and #96 avoids the rest with placement rules (a pin mirrors vectors, the MoE router keeps its default, groups close).

The flag changes how the tensor is allocated, so it has to be set before allocation. Split states are worked out at allocation (`init_tensor`), from `tensor->buffer`, and cached per buffer. Before allocation a computed tensor has no buffer.

## Where to hook

`graph_optimize`. The scheduler calls it for each graph split in `ggml_backend_sched_split_graph`, before it copies the split inputs and before allocation (`ggml-backend.cpp`, the loop after `opt_params`). Both `sched_reserve` and `sched_alloc_graph` go through it, so the reserve sizes the buffers with the flags set. The meta backend had no `graph_optimize`; it now has `ggml_backend_meta_graph_optimize`, which returns at once unless the switch is on.

## Split states without buffers

The rule that computes a state from the sources' states is the one allocation uses (`calculate_split_state` in `ggml_backend_meta_get_split_state`). It reads the buffer in only three places: the device count, the weight branch, and the per-buffer cache. While the pass runs, a thread-local context (`g_meta_bcast_pass`) supplies the first and third for tensors that have no buffer:

- a computed tensor of this graph split: its state from its sources' states and the op's rule, kept in the pass's own map;
- a weight or cache (allocated already): its state as allocation gave it, through the normal cache;
- anything else (a tensor another split computes, a graph input, a host tensor): MIRRORED, since the scheduler copies it in as an input.

Each round walks the nodes in order. At a node where a NONE source meets a split, partial or other-device source, the pass flags the computed tensor behind that source (through any views) and recomputes it, now MIRRORED. A flag can change consumers that were worked out earlier in the round, so rounds repeat until one adds no flag (at most 8; in practice 2). A clash with a weight or cache on one device cannot be fixed by a broadcast; the pass leaves it, and allocation reports it as before.

## Cost

Per graph build, one split state computation per node per round, the same work allocation does once. With graph reuse a reused graph is not split again, so the pass does not run. On the CPU test graph it takes 0.04 ms; it has not been timed on a production graph. A graph with nothing to fix takes one round and sets no flag.

At run time each flag costs a copy from one device to the others and a sync, every time the graph runs. The placement rules in #96 avoid both, so they stay the default: the pass is a safety net that turns an abort into a working (slower) graph, and a way to try pins the rules do not allow.

## Status

- CPU, two CPU devices under one meta device: a pinned `P x` that meets a split `W x` aborts without the pass (`LLAMA_META_BCAST_PASS=0`) and gives the exact single-device result with it; a graph with nothing to fix gets no flag. `test-meta-split-gate` still passes.
- Not yet run on GPUs. A GPU check: a `LLAMA_SPLIT_FORCE` pin that aborts today, with the pass on, compared with the single-placement output, plus decode and prefill t/s against the #96 placement.
