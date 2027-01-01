# load: Reading model files straight from disk to the GPUs (opt-in: `LLAMA_DIRECT_LOAD=1`)

Alex_C.T Pascal fork. Code: `src/pascal/load/llama-direct-load.{h,cpp}` and `llama-direct-load-core.h`; CPU tests
`tests/pascal/load/test-direct-load.cpp`, `test-direct-load-projector.cpp` and `test-load-async.cpp`. Off by default; with the switch off nothing changes.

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
- The projector (`--mmproj`) goes the same way, on one GPU or split over several (0163); `load_tensors` in
  `tools/mtmd/mtmd-model.cpp` calls the loader. Nothing is read ahead: its tensors are read when the projector is loaded.
  Only the file header still goes through the page cache. A projector on the CPU and the text models inside some audio
  projectors keep the usual path.
- A file that gets shorter while it is read is an error that names the tensor.
- If `O_DIRECT` is refused (open or first read fails), it logs one line and the usual path loads everything.
- Linux only. ZFS before 2.3 accepts `O_DIRECT` but reads through the ARC.

One log line at the end (numbers here are placeholders):

```
llama_direct_load: direct load: <G> GB read for <T> GB of tensors in <S> s (<R> GB/s), waited <D> s on disk and <U> s on uploads; <N> tensors to 2 GPU(s), 0 left to the usual loader; 8 reads of 8 MiB in flight
```

The projector gives a second line of this kind and `load_tensors: direct load: <N> of <N> projector tensors read straight from disk`.

A large disk wait means the disk limits; a large upload wait means PCIe limits (raise QD or chunk size only in the
first case).

## Same bytes as today

`LLAMA_LOAD_HASH=1` logs one hash over the name and bytes of every loaded tensor, read back from the device after the
load (`=2` adds one line per tensor). The projector gets a line of its own. Run once with and once without `LLAMA_DIRECT_LOAD=1`; the two hashes must match.

## Run-only check (GPU)

```sh
M=<model.gguf>; ARGS="-sm tensor -ngl 999 -c 4096 -n 8 -p hello"   # plus the usual production arguments
LLAMA_LOAD_HASH=1 ./build/bin/llama-cli -m $M $ARGS 2>&1 | grep 'load hash'                    # A
LLAMA_LOAD_HASH=1 LLAMA_DIRECT_LOAD=1 ./build/bin/llama-cli -m $M $ARGS 2>&1 | grep -E 'load hash|direct load'   # B
```

Pass: the two `load hash` values are equal, B prints `direct load: ... 0 left to the usual loader` for a `-sm tensor`
model, and the generated text is the same. For cold timings drop the page cache first (`echo 3 > /proc/sys/vm/drop_caches`,
on the test box only).

## Run-only check of the projector (GPU)

```sh
python3 scripts/pascal/proj_check.py --server ./build/bin/llama-server --model <model.gguf> --mmproj <mmproj.gguf> \
    -- -sm tensor -ngl 999 -c 4096   # plus the usual production arguments
```

Pass: the last line is `PASS`. It starts the server four times: the projector split over the GPUs and whole on one (`--mmproj-device CUDA1`,
change it with `--device`), each with the usual and with the direct loader. The hashes of the model and the projector and the answer to
a question about an image have to match, every projector tensor has to come from the direct loader, and at most 4 MiB of the projector
file may be in the page cache afterwards (on ZFS before 2.3 this says nothing about the ARC).

## Context set-up while the weights are read (opt-in: `LLAMA_DIRECT_LOAD_CTX=1` next to `LLAMA_DIRECT_LOAD=1`)

Code: `src/pascal/load/llama-load-async.{h,cpp}`, `llama_model_load_async` in `src/llama-ext.h`. A context needs the
buffers, shapes and places of the weights, not their bytes. So the model is allocated as always, then one thread runs
`load_all_data` and the caller goes on: kv-plan, target context, and in the server the draft-mtp context. Before anything
is computed (warm-up, projector, the first probe batch) it waits for the thread. `llama_decode` waits as well.

- **Free memory.** All weight buffers are allocated before the thread starts, so the plan sees them as used. While weights
  are read, the kv-plan decides one thing only: reuse a stored size (0203, 0213). Without a stored plan, with less or clearly
  more free memory than in it, or when it has to be probed again, the plan waits for the weights, reads the free memory again
  and goes on as without the switch. The size is the same in every case.
- **Split tables.** A tensor-split buffer keeps tables without a lock. The caller gets the model once the loader has looked up
  every layout. If tensors of such a buffer are left to the usual loader, that is when all of them are loaded.
- **Failure.** A read error, a cancelled load or a file that ends early frees the contexts, then the model, and reports
  `failed to load model` as before. A stored plan is not doubted because of it. A context that cannot be made while weights
  are read is tried once more after them.
- **Not covered**, these load as before: a separate draft model, LoRA, the MoE cache, `--mlock`, `--check-tensors`, models
  with Hadamard-folded weights, FP8 cache scales or a scaled PLE table. The log says so when it depends on the model.

Is it firing: `load_wait: direct load: the weights are in, <S> s after the context set-up`.

```sh
python3 scripts/pascal/ctx_load_check.py --server ./build/bin/llama-server --model <model.gguf> \
    -- -sm tensor -ngl 999   # plus the usual production arguments
```

Pass: the last line is `PASS`. It compares weights, context size and an answer with the switch off and on, needs the context
to be there before the weights, starts once with a context that is far too large (an error, not a crash), and prints the
median time until the server is ready.

## Patches

From [registry/load.json](registry/load.json), written by `scripts/pascal/patches.py --update`.

| id | name | what it does | switch | probe | state |
|---|---|---|---|---|---|
| load-model | Load model | Direct model reads from disk with staged device load controls. | `LLAMA_PASCAL_LOAD_MODEL`, `LLAMA_PASCAL_OFF=load-model` | yes | default-on |

Historical IDs and legacy probe aliases

- `load-model` owns `0215`

## Subsystem modes

Unset or `auto` uses the existing switches and shape guards. `off` bypasses the grouped paths.

- `LLAMA_PASCAL_LOAD_MODEL` (`off`, `auto`). Optional staged direct disk reads. Off uses the standard loader.

Auto retains the opt-in direct-load flag and its platform and model checks.
