# fit: Memory fit: KV plan, shared KV pool, decode slots, padding

D5 category page (draft). Folder after the move: `ggml/src/ggml-cuda/pascal/fit/` for CUDA code, `src/pascal/fit/` for llama code, tests under `tests/pascal/fit/`.

## Fork-only files that move here

- `common/kv-pool-fit.h`
- `src/llama-decode-reserve.h`
- `tests/test-decode-reserve.cpp`
- `tests/test-kv-pool-fit.cpp`
- `tools/server/tests/unit/test_kv_pool_sched.py`

## Patches

From [patches.json](patches.json), written by `scripts/pascal/patches.py --update`.

| id | name | what it does | switch | probe | state |
|---|---|---|---|---|---|
| 0014 | fast-sequence-remove | seq_rm with seq_id < 0 scans only [used_min, used_max_p1) per stream | `LLAMA_PASCAL_OFF=0014` | yes | default-on |
| 0085 | scheduler-per-draft-shape | per-shape schedulers (slots) for MTP draft shapes; optional main-decoder shapes | `LLAMA_LP0085`, `LLAMA_LP0085_MAIN`, `LLAMA_LP0085_MTP_SLOTS`, `LLAMA_LP0085_SLOTS`, `LLAMA_LP137_KEYMOD`, `LLAMA_PASCAL_OFF=0085` | yes | default-on |
| 0112 | measured-context-planning | measured KV capacity planning on the real devices (-c 0, --fit on, tensor split or --fit-util) | `LLAMA_PASCAL_OFF=0112` | yes | default-on |
| 0113 | add-slots-at-full-context | KV planner adds slots while each keeps >= 90% of the trained context | `LLAMA_PASCAL_OFF=0113` | yes | default-on |
| 0167 | plan-with-draft-model | kv-plan loads a separate draft model for its probes; speculative init takes it over | `LLAMA_LP167`, `LLAMA_PASCAL_OFF=0167` | yes | default-on |
| 0184 | coarse-decode-padding | pad n_kv / k-pools of decode-sized batches coarsely (fewer rebuilds) | `LLAMA_KV_PAD_DECODE`, `LLAMA_PASCAL_ON=0184` | yes | opt-in |
| 0184b |  | decode pad grows with the length (1/8, power of two, 256..LLAMA_KV_PAD_DECODE) | - | - | part of 0184 |
| 0185 |  | LLAMA_LP0085_MAIN=2: every decode-sized main batch (1..8 tokens, any output count) gets a slot; rebuild shadows (ggml side) | `LLAMA_LP0085_MAIN` | - | part of 0085 |
| 0185c |  | 0085 slots are per 0090 lane; sched_active cleared on scheduler reuse and lane switch | - | - | part of 0085 |
| 0187 | reserved-decode-slots | reserve the main-decoder slots at load inside a per-device budget; decode only hands out reserved slots | `LLAMA_LP0187`, `LLAMA_LP0187_FIXED`, `LLAMA_LP0187_KEEP_MIB`, `LLAMA_LP0187_LOG`, `LLAMA_LP0187_MIB`, `LLAMA_LP0187_STRICT`, `LLAMA_PASCAL_ON=0187` | yes | opt-in |
| 0187b |  | size each slot before allocating (reserve_size), one batch size per slot, within the budget | - | - | part of 0187 |
| 0187c |  | keep the reserved slots across a later reserve on the same scheduler | - | - | part of 0187 |
| 0187d |  | reserve the slots for all sequences (n_tokens rounded up to n_seq_max) | - | - | part of 0187 |
| 0187e-fit |  | --fit probes and every tensor-split reserve refuse a compute buffer the GPUs cannot hold (measured, not tried) | `LLAMA_LP0187E_LOG` | - | part of 0187e |
| 0188-fit |  | reserved decode slots share one compute arena (ggml_gallocr arena) | `LLAMA_LP0188` | - | part of 0187 |
| 0198 | reserved-slots-capped-length | LLAMA_LP0187_KV=N: reserve decode slots for a capped KV length, main scheduler above it; reported via llama_kv_layout and /props | `LLAMA_LP0187_KV`, `LLAMA_PASCAL_ON=0198` | yes | opt-in |
| 0202 | bisect-largest-context | kv-plan bisects between the largest verified size and the smallest failed one instead of halving (finds the largest pool the GPUs hold) | `LLAMA_PASCAL_OFF=0202` | yes | default-on |
| 0203 | saved-context-plan | kv-plan result cache: a model loads again without the probe contexts (fast model switching); one verification probe | `LLAMA_KV_PLAN_CACHE`, `LLAMA_KV_PLAN_CACHE_DIR`, `LLAMA_PASCAL_OFF=0203` | yes | default-on |
| 0205 | plan-at-working-batch-size | kv-plan runs the adaptive ubatch's operating shape at two KV lengths in the 16384 probe and counts the kernels' run-time scratch (CUDA pool) at each size's full KV length | `LLAMA_KV_PLAN_DEPTH`, `LLAMA_PASCAL_OFF=0205` | yes | default-on |
| 0206 | count-released-buffers | kv-plan counts the compute buffers a probe context expects but does not hold (0187e released one, then refused the larger reserve) | `LLAMA_PASCAL_OFF=0206` | yes | always on |
| FIT-LAZY | plan-counts-lazy-buffers | --fit-lazy: KV planner counts the lazy 0085 slot buffers | `LLAMA_PASCAL_ON=FIT-LAZY` | yes | opt-in |
| KV-PAGED | gather-own-cells | LLAMA_KV_PAGED: decode/verify gathers each chat's own cells from a shared pool | `LLAMA_KV_PAGED`, `LLAMA_KV_PAGED_MIN_RATIO`, `LLAMA_PASCAL_ON=KV-PAGED` | yes | opt-in |
| KV-POOL-SCHED | shared-context-scheduler | --kv-pool-sched / --kv-pool-watermark: vLLM-style admit/queue/swap for a shared KV pool | `--kv-pool-sched`, `LLAMA_PASCAL_OFF=KV-POOL-SCHED` | yes | opt-in |
| KV-POOL-SPEC-RESERVE | reserve-next-draft-step | shared KV pool reserves the next speculative step by the active draft depth, not the whole generation budget | `LLAMA_PASCAL_OFF=KV-POOL-SPEC-RESERVE` | yes | new |
| 0246 | replan-with-more-free-memory | Alex_C_T: a stored kv-plan made while another program held GPU memory is planned again once clearly more is free. Before, only less free memory made a plan stale, so one start under memory pressure kept its small context on every later start. Clearly more: over 256 MiB and over 1/16 of the memory the plan could spend, on any GPU. A plan at the trained maximum is kept. | `LLAMA_PASCAL_OFF=0246` | yes | default-on |

## Switches

Full rows in [switches.md](switches.md#fit).

- `LLAMA_ARG_FIT_LAZY` (as --fit-lazy): env form of --fit-lazy / --no-fit-lazy: with the measured KV planner (-c 0, --fit on, tensor split or --fit-ut
- `LLAMA_ARG_FIT_SLOTS` (as --fit-slots): env form of --fit-slots: local patch 0113: with the measured KV planner (-c 0, --fit on, tensor split or --fit
- `LLAMA_ARG_FIT_UTIL` (as --fit-util): env form of --fit-util: local patch 0112: with -c 0 and --fit on, size the context so this process uses at mos
- `LLAMA_ARG_KV_POOL_SCHED` (as --kv-pool-sched): env form of --kv-pool-sched / --no-kv-pool-sched: with --kv-unified, schedule the shared KV pool like vLLM: an
- `LLAMA_ARG_KV_POOL_WATERMARK` (as --kv-pool-watermark): env form of --kv-pool-watermark: with --kv-pool-sched, fraction of the KV pool kept free when a request is adm
- `LLAMA_KV_PAD_DECODE` (0 = off): pad n_kv / k-pools of decode-sized batches coarsely (fewer rebuilds)
- `LLAMA_KV_PAGED` (off): LLAMA_KV_PAGED: decode/verify gathers each chat's own cells from a shared pool
- `LLAMA_KV_PAGED_MIN_RATIO` (2): LLAMA_KV_PAGED: decode/verify gathers each chat's own cells from a shared pool
- `LLAMA_KV_POOL_REFINE` (off (=1 on)): kv-plan with --kv-unified and --kv-pool-sched: refine the shared pool size with per-device margins
- `LLAMA_LP0085` (on (=0 no slots)): per-shape schedulers (slots) for MTP draft shapes; optional main-decoder shapes
- `LLAMA_LP0085_MAIN` (0 (1 = 2..4 tok, 2 = 1..8 tok)): per-shape schedulers (slots) for MTP draft shapes; optional main-decoder shapes
- `LLAMA_LP0085_MTP_SLOTS` (0 = lp85_slots()): per-shape schedulers (slots) for MTP draft shapes; optional main-decoder shapes
- `LLAMA_LP0085_SLOTS` (8 (16 with MAIN>=2)): per-shape schedulers (slots) for MTP draft shapes; optional main-decoder shapes
- `LLAMA_LP0187` (on when MAIN set (=0 lazy slots)): reserve the main-decoder slots at load inside a per-device budget; decode only hands out reserved slots
- `LLAMA_LP0187_FIXED` (on (=0 restores the budget rule)): decode slots: the reservation is fixed even with a fixed ctx-size, not limited by LLAMA_LP0187_MIB (D4)
- `LLAMA_LP0187_KEEP_MIB` (768): reserve the main-decoder slots at load inside a per-device budget; decode only hands out reserved slots
- `LLAMA_LP0187_KV` (0 (off)): LLAMA_LP0187_KV=N: reserve decode slots for a capped KV length, main scheduler above it; reported via llama_kv
- `LLAMA_LP0187_LOG` (0 (diag MiB)): reserve the main-decoder slots at load inside a per-device budget; decode only hands out reserved slots
- `LLAMA_LP0187_MIB` (384): reserve the main-decoder slots at load inside a per-device budget; decode only hands out reserved slots
- `LLAMA_LP0187_STRICT` (off (=1 on)): decode slots: fail the first reservation instead of warning when slots are left unreserved (D4)
- `LLAMA_LP137_KEYMOD` (2): per-shape schedulers (slots) for MTP draft shapes; optional main-decoder shapes
- `LLAMA_LP167` (on): kv-plan loads a separate draft model for its probes; speculative init takes it over

## Status

- Layout: D5 moves under way: fork-only blocks of 40+ lines now sit in `pascal/fit/` folders (each is included at its old position, moved verbatim); smaller hooks stay in the upstream files.


## Fast model switching and the largest pool (0202, 0203; 2026-12-21)

What they do:

- **0202, bisection.** The planner projects the pool size from two probe contexts (4k and 16k cells per stream) along a
  straight line, then verifies it. Buffers that grow faster than that line at large sizes (the adaptive-ubatch prompt
  buffers) can make the projected size fail. The old fallback halved it: Qwen3.6 with 4 slots went from 1048576 to
  524288 cells with 2.5 GiB still free per GPU. The planner now bisects between the largest size that verified and the
  smallest that did not, to within ~1.5 %, so the pool is the largest the GPUs hold with the margin kept.
- **0203, plan cache.** The probes cost 5-20 s per load on 2x P5000, on every load and every model switch. The result is
  stored under a key made of everything the probes depend on, and reused while every GPU has at least as much free
  memory as when it was measured. The key covers the model, projector and draft files (path, size, mtime), the
  memory-relevant context and speculative settings, the margins, split, devices, every `LLAMA_*` / `GGML_*` switch and
  the runtime build.
- **0213, plan next to the model.** The stored plan is a small text file beside the GGUF (`<model>.gguf.<key>.kvplan`,
  the newest 4 per model are kept), and a load that finds it with nothing changed and enough free memory starts without
  any probe. Before trusting it, the start leaves a `.starting` marker that goes away when the server is ready: if a
  start dies, the next one verifies the size with one probe first. If the context cannot be created at the stored size,
  the entry is dropped and measured again in the same start. The key also covers the NVIDIA driver version; API keys are
  never written. Test: `tests/pascal/fit/test-kv-plan-file.cpp`.
- **0246, plan again with more free memory.** The file holds the free memory of every GPU when the plan was made. 0203
  only checked for less. A plan made while another program held GPU memory was therefore reused forever: 56320 cells
  instead of 2192384. Now the plan is also measured again when a GPU has clearly more free memory than then: more than
  256 MiB and more than 1/16 of the memory the plan could spend on that GPU (its free memory then, minus the fit
  target). Both are 4 times what the planner does not resolve (64 MiB headroom, 1/64 search step), so drift between
  loads never costs a new plan, and a new plan can be about 6 % larger or more. The new plan replaces the file, also
  when it is not larger, so the same memory is planned once. A plan at the trained maximum is kept: more memory cannot
  change it. Off: `LLAMA_PASCAL_OFF=0246` (the switch is part of the key, so it uses another file).

Is it firing: every load logs one of

- `kv-plan cache: HIT <key>: n_ctx N (capacity C cells) from <file>, nothing changed, not probed (X ms instead of Y ms)`
- `kv-plan cache: HIT <key>: n_ctx N (capacity C cells), one verification probe in X ms instead of the full plan (Y ms when measured)`
- `kv-plan cache: MISS <key>: planning (stored for the next load ...)`, then `kv-plan cache: stored <key> (plan took Y ms)`
- `kv-plan cache: STALE <key>: <GPU> has X MiB free, Y MiB when the plan (n_ctx N) was measured; planning again` (less free
  memory, or with 0246 clearly more), or `STALE <key>: the stored n_ctx N no longer verifies`
- `kv-plan cache: off (LLAMA_KV_PLAN_CACHE=0)`
- 0202: `kv-plan: bisected the verified size A -> B cells (C does not fit the margins or cannot be built)`

Switches: `LLAMA_KV_PLAN_CACHE` (default on, `0` = off), `LLAMA_KV_PLAN_CACHE_DIR` (default: next to the model, or
`<llama.cpp cache dir>/kv-plan` when that folder is read-only; entries are small text files named by the key hash, safe to
delete), `LLAMA_KV_PLAN_CACHE_VERIFY=1` (always verify with one probe).


## Compute buffers a probe does not hold count as used (0206, 2026-12-21)

What it does: under tensor split, 0187e measures a larger compute reserve by first releasing the buffer that has to
grow, and refuses the reserve when the GPUs cannot hold it. A large probe context can then hold no compute buffer at
all, although it expects one (its adaptive-ubatch shapes run in it); the buffer is allocated on the first batch. The
probe read that memory as free, and the 0202 search climbed past the measured projection: Qwen4 with the shared pool
planned 763648-878848 cells against a projected 639444 (about 600 MiB per GPU, 120k cells), and a 4K image at depth
then ran out of memory (643072 passed the same stress test). Each probe now subtracts what its contexts expect but do
not hold (`llama_fit_unallocated_bytes`: expected minus allocated, split buffers only) from every GPU's free memory.
Counting the refused reserve itself instead was tried and is wrong: it is a worst-case graph the adaptive ubatch never
runs (3.4 GiB at 645k cells; counting it planned 374016 cells).

Is it firing: `kv-plan: n_ctx N: M MiB of compute buffers per GPU not held at load (0187e), counted as used` on the
probes it affects. No switch (it is a correctness fix to the planner).


## Run-time scratch at the operating point (0205, 2026-12-21)

What it does: kernels take scratch from the CUDA memory pool while they run (the indexer and attention), sized by
ubatch x KV length, and no graph reserve sees it. Under --kv-unified on an indexer model the adaptive ubatch (0175) runs
the reserve ubatch at one sequence's share of the pool, so that product, and the scratch, grows with the pool. Qwen4
(shared pool, 4 slots) used about 1.5 GiB per GPU after load during a deep prompt with a 4K image at 643072 cells. The
16384-cell probe (it fits by construction) now executes that operating ubatch with the KV view at a quarter and at four
times its operating KV length (`llama_probe_depth`, inputs zeroed: always in bounds), reads what each allocated, and
every larger probe counts the line through the two readings at its full KV length: a batch in a shared pool runs over
every chat's cells (counting it at the operating length, a quarter of the pool, left 83 MiB of the fit target in the
Qwen4 worst-case stress at 715776 cells).
Larger probes do not execute: a failed device allocation aborts under tensor split. Only indexer models under
--kv-unified measure: elsewhere the reserves cover the deepest batch and the fit target covers the constant scratch
(measuring it too cut Qwen3.8 from a stress-proven 564992 cells to 377856).

Is it firing: `kv-plan:   CUDA0 run-time scratch: A MiB @ KV x, B MiB @ KV y -> C MiB at the chosen size (counted)`.
Switch: `LLAMA_KV_PLAN_DEPTH` (default on, `0` = off).
