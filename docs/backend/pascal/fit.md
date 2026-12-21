# fit: Memory fit: KV plan, shared KV pool, decode slots, padding

D5 category page (draft). Folder after the move: `ggml/src/ggml-cuda/pascal/fit/` for CUDA code, `src/pascal/fit/` for llama code, tests under `tests/pascal/fit/`.

## Fork-only files that move here

- `common/kv-pool-fit.h`
- `src/llama-decode-reserve.h`
- `tests/test-decode-reserve.cpp`
- `tests/test-kv-pool-fit.cpp`
- `tools/server/tests/unit/test_kv_pool_sched.py`

## Patches

From the ledger ([consolidation.md](../pascal-62/consolidation.md)).

| id | title | live | disposition |
|---|---|---|---|
| 0014 | seq_rm with seq_id < 0 scans only [used_min, used_max_p1) per stream | default-on | KEEP |
| 0085 | per-shape schedulers (slots) for MTP draft shapes; optional main-decoder shapes | default-on | REWORK |
| 0112 | measured KV capacity planning on the real devices (-c 0, --fit on, tensor split or --fit-util) | default-on | KEEP |
| 0113 | KV planner adds slots while each keeps >= 90% of the trained context | default-on | KEEP |
| 0167 | kv-plan loads a separate draft model for its probes; speculative init takes it over | default-on | KEEP |
| 0184 | pad n_kv / k-pools of decode-sized batches coarsely (fewer rebuilds) | opt-in | NEEDS HARDWARE |
| 0184b | decode pad grows with the length (1/8, power of two, 256..LLAMA_KV_PAD_DECODE) | opt-in | MERGE INTO 0184 |
| 0185 | LLAMA_LP0085_MAIN=2: every decode-sized main batch (1..8 tokens, any output count) gets a slot; rebuild shadows (ggml side) | opt-in | MERGE INTO 0085 |
| 0185c | 0085 slots are per 0090 lane; sched_active cleared on scheduler reuse and lane switch | default-on | MERGE INTO 0085 |
| 0187 | reserve the main-decoder slots at load inside a per-device budget; decode only hands out reserved slots | opt-in | NEEDS HARDWARE |
| 0187b | size each slot before allocating (reserve_size), one batch size per slot, within the budget | opt-in | MERGE INTO 0187 |
| 0187c | keep the reserved slots across a later reserve on the same scheduler | opt-in | MERGE INTO 0187 |
| 0187d | reserve the slots for all sequences (n_tokens rounded up to n_seq_max) | opt-in | MERGE INTO 0187 |
| 0187e | --fit probes and every tensor-split reserve refuse a compute buffer the GPUs cannot hold (measured, not tried) | default-on | KEEP |
| 0188 | reserved decode slots share one compute arena (ggml_gallocr arena) | opt-in | MERGE INTO 0187 |
| 0198 | LLAMA_LP0187_KV=N: reserve decode slots for a capped KV length, main scheduler above it; reported via llama_kv_layout and /props | opt-in | NEEDS HARDWARE |
| 0205 | kv-plan executes one full-depth batch in its small probes and counts the kernels' run-time scratch (CUDA pool), extrapolated to the chosen size | default-on | NEW |
| 0202 | kv-plan bisects between the largest verified size and the smallest failed one instead of halving (finds the largest pool the GPUs hold) | default-on | NEW |
| 0203 | kv-plan result cache: a model loads again without the probe contexts (fast model switching); one verification probe | default-on | NEW |
| FIT-LAZY | --fit-lazy: KV planner counts the lazy 0085 slot buffers | opt-in | KEEP |
| KV-PAGED | LLAMA_KV_PAGED: decode/verify gathers each chat's own cells from a shared pool | opt-in | NEEDS HARDWARE |
| KV-POOL-SCHED | --kv-pool-sched / --kv-pool-watermark: vLLM-style admit/queue/swap for a shared KV pool | opt-in | NEEDS HARDWARE |
| KV-POOL-SPEC-RESERVE | shared KV pool reserves the next speculative step by the active draft depth, not the whole generation budget | new | NEEDS HARDWARE |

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
  the runtime build. One verification probe at the stored size still runs, so a stale entry can never load a pool that
  does not fit.

Is it firing: every load logs one of

- `kv-plan cache: HIT <key>: n_ctx N (capacity C cells), one verification probe in X ms instead of the full plan (Y ms when measured)`
- `kv-plan cache: MISS <key>: planning (stored for the next load ...)`, then `kv-plan cache: stored <key> (plan took Y ms)`
- `kv-plan cache: STALE <key>: ...` (less free memory than when measured, or the stored size no longer verifies)
- `kv-plan cache: off (LLAMA_KV_PLAN_CACHE=0)`
- 0202: `kv-plan: bisected the verified size A -> B cells (C does not fit the margins or cannot be built)`

Switches: `LLAMA_KV_PLAN_CACHE` (default on, `0` = off), `LLAMA_KV_PLAN_CACHE_DIR` (default `<llama.cpp cache dir>/kv-plan`;
entries are small text files named by the key hash, safe to delete).


## Run-time scratch of a deep context (0205, 2026-12-21)

What it does: a context reserves its graph buffers at load, but some kernels (the indexer, the attention pre-passes)
take scratch from the CUDA memory pool while they run, sized by the KV depth. No reserve sees it, so the planner did
not count it: Qwen4 with the shared pool grew 0.8 GiB per GPU during a 700k-token prompt and a 4K image then ran out
of memory at the planned pool. Now the 16384-cell probe (per stream) executes one reserve-shaped batch twice in its context
(`llama_probe_depth`): with the KV view capped at 4096 cells, then at its full 16384, and measures what each
allocated (the CUDA pool only grows, so the second reading includes the first). The 4096 probe is charged its
measured scratch, so the projection slope includes it, and every larger probe subtracts the line through the two
measurements at its own size (larger probes do not execute: a failed device allocation would abort the load). One
context computes: a second probe context that computed after the first one crashed in the split (meta) backend.
A cache hit (0203) runs the 16384 probe too, so it verifies against the same line.

Is it firing: `kv-plan:   CUDA0 ... run-time scratch of a full-depth batch: A MiB @ 4096, B MiB @ 16384 -> C MiB at the
chosen size (counted)`. Switch: `LLAMA_KV_PLAN_DEPTH` (default on, `0` = off).
