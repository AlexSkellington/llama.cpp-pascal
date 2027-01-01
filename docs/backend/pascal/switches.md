

The per-category tables list the existing switches, defaults, and source locations. Their JSON files own the entries. The root switches.json keeps category metadata.

## mmvq

Quantized mat-vec (MMVQ, MMVF) launch shapes, tables and vec-dot widths. Page: [mmvq.md](mmvq.md).

[Category switch table](registry/mmvq-switches.md).


## mmq

Quantized mat-mat (MMQ) Pascal DP4A tiles and conversion. Page: [mmq.md](mmq.md).

[Category switch table](registry/mmq-switches.md).


## fattn

Flash attention: DP4A prefill and decode tiles, pre-passes, kernel choice, attention allocator. Page: [fattn.md](fattn.md).

[Category switch table](registry/fattn-switches.md).


## fusion

CUDA graph fusions (norm, gate, Q8 sharing, KD/KTP fusions, element-wise ops). Page: [fusion.md](fusion.md).

[Category switch table](registry/fusion-switches.md).


## allreduce

Peer-to-peer all-reduce and host waits between the two GPUs. Page: [allreduce.md](allreduce.md).

[Category switch table](registry/allreduce-switches.md).


## sampling

Sampling on the devices and on the host. Page: [sampling.md](sampling.md).

[Category switch table](registry/sampling-switches.md).


## indexer

QSA lightning indexer, hybrid index memory and sparse attention. Page: [indexer.md](indexer.md).

[Category switch table](registry/indexer-switches.md).


## gdn

Gated delta net (linear attention) kernels and graph. Page: [gdn.md](gdn.md).

[Category switch table](registry/gdn-switches.md).


## hc

Hyper-connection (HC) fusions. Page: [hc.md](hc.md).

[Category switch table](registry/hc-switches.md).


## meta

Tensor-split meta backend: placement, split rules, staging, launch, plan cache. Page: [meta.md](meta.md).

[Category switch table](registry/meta-switches.md).


## fit

Memory fit: KV plan, shared KV pool, decode slots, padding. Page: [fit.md](fit.md).

[Category switch table](registry/fit-switches.md).


## ubatch

Adaptive ubatch and the per-card ubatch speed table. Page: [ubatch.md](ubatch.md).

[Category switch table](registry/ubatch-switches.md).


## spec

Speculative decoding: MTP chain, draft length, placement, sync. Page: [spec.md](spec.md).

[Category switch table](registry/spec-switches.md).


## server

Server: batching, prompt cache, checkpoints, disk cache. Page: [server.md](server.md).

[Category switch table](registry/server-switches.md).


## mtmd

Multimodal projector split and reservation. Page: [mtmd.md](mtmd.md).

[Category switch table](registry/mtmd-switches.md).


## diag

Diagnostics and traces (off by default). Page: [diag.md](diag.md).

[Category switch table](registry/diag-switches.md).


## other

Not yet placed. Page: [other.md](other.md).

[Category switch table](registry/other-switches.md).


## load

Reading model files straight from disk to the GPUs. Page: [load.md](load.md).

[Category switch table](registry/load-switches.md).

