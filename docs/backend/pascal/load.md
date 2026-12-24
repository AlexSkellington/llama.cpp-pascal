# load: Reading model files straight from disk to the GPUs (opt-in: `LLAMA_DIRECT_LOAD=1`)

Alex_C.T Pascal fork. Code: `src/pascal/load/llama-direct-load.{h,cpp}` and `llama-direct-load-core.h`; CPU test
`tests/pascal/load/test-direct-load.cpp`. Off by default; with the switch off nothing changes.

## Today's path, and why it is slow

`load_all_data` (`src/llama-model-loader.cpp`) uses async uploads only when the first buffer of a context has the
*default* buffer type of its device. A tensor-split (`-sm tensor`) model is in a meta buffer, so it takes the slow path:
each tensor is read whole (one request at a time) into a pageable staging buffer, and the meta buffer's `set_tensor`
copies each GPU's part with synchronous `cudaMemcpy2D` calls, one GPU after the other. Reading and uploading never
overlap, and only one GPU uploads at a time. With the default mmap mode the whole file is also prefetched into the page
cache first.

## What the switch does

- Each byte is read once: a run of tensors only spans the padding between them, so the bytes of host tensors (and of
  tensors left to the usual path) are never read by this loader too; at most one 4 KiB block is read on each side of a run.
  The log line gives the bytes read next to the tensor bytes; compare it with `read_bytes` in `/proc/<pid>/io`, because
  a cold-looking run can still be served from the ZFS ARC.
- Tensors in GPU buffers (plain device buffers and meta buffers) are grouped into runs in file order and read in chunks
  (`LLAMA_DIRECT_LOAD_CHUNK_MB`, default 8) with `O_DIRECT`, `LLAMA_DIRECT_LOAD_QD` reads in flight (default 8), by as many
  threads. The file is reopened with `O_DIRECT`, so nothing goes through the page cache.
- Chunks land in a fixed ring of 2 x QD pinned slots (128 MiB by default), freed when the load ends.
- Each chunk is uploaded while the next ones are read: every GPU has its own stream, so all GPUs upload at the same time.
  A split tensor's per-GPU parts are cut straight from the pinned slot with 2-D async copies (no extra full copy).
  A slot is read again only after the events of its uploads have completed.
- Mirrored and one-device tensors go to each GPU that holds them. Layouts it does not handle (fused tensors with several
  segments, partial sums, non-default buffer types such as `-sm row`) and all host tensors go through the usual path.
- With mmap, the whole-file prefetch is skipped; host tensors that stay mapped (for example a PLE table read during chat)
  are read into the page cache by a background thread once the GPU tensors are loaded. The model can be used meanwhile; its
  first prompts are a little slower until that is done.
- If `O_DIRECT` is refused (open or first read fails), it logs one line and the usual path loads everything.
- Linux only. ZFS before 2.3 accepts `O_DIRECT` but reads through the ARC.

One log line at the end (numbers here are placeholders):

```
llama_direct_load: direct load: <G> GB read for <T> GB of tensors in <S> s (<R> GB/s), waited <D> s on disk and <U> s on uploads; <N> tensors to 2 GPU(s), 0 left to the usual loader; 8 reads of 8 MiB in flight
```

A large disk wait means the disk limits; a large upload wait means PCIe limits (raise QD or chunk size only in the
first case).

## Same bytes as today

`LLAMA_LOAD_HASH=1` logs one hash over the name and bytes of every loaded tensor, read back from the device after the
load (`=2` adds one line per tensor). Run once with and once without `LLAMA_DIRECT_LOAD=1`; the two hashes must match.

## Run-only check (GPU)

```sh
M=<model.gguf>; ARGS="-sm tensor -ngl 999 -c 4096 -n 8 -p hello"   # plus the usual production arguments
LLAMA_LOAD_HASH=1 ./build/bin/llama-cli -m $M $ARGS 2>&1 | grep 'load hash'                    # A
LLAMA_LOAD_HASH=1 LLAMA_DIRECT_LOAD=1 ./build/bin/llama-cli -m $M $ARGS 2>&1 | grep -E 'load hash|direct load'   # B
```

Pass: the two `load hash` values are equal, B prints `direct load: ... 0 left to the usual loader` for a `-sm tensor`
model, and the generated text is the same. For cold timings drop the page cache first (`echo 3 > /proc/sys/vm/drop_caches`,
on the test box only).

## Patches

From [patches.json](patches.json), written by `scripts/pascal/patches.py --update`.

| id | name | what it does | switch | probe | state |
|---|---|---|---|---|---|
| 0215 | direct-disk-loader | Loads the GPU tensors straight from disk: O_DIRECT reads, several in flight, into a small pinned ring, uploaded to every GPU while the next parts are read. Nothing stays in the page cache. Off by default; falls back to the usual loader and names the reason when the disk or driver refuses. | `LLAMA_DIRECT_LOAD`, `LLAMA_PASCAL_ON=0215` | yes | opt-in |
