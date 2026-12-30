# fit switches

From [fit.json](fit.json).

| switch | kind | default | patch | meaning | read at | origin | source |
|---|---|---|---|---|---|---|---|
| `LLAMA_ARG_FIT_LAZY` | CLI env alias | as --fit-lazy | fit-planning | env form of --fit-lazy / --no-fit-lazy: with the measured KV planner (-c 0, --fit on, tensor split or --fit-util), also count the compute buffers that are... | `common/arg.cpp:3022` | pascal | code (arg help) |
| `LLAMA_ARG_FIT_SLOTS` | CLI env alias | as --fit-slots | fit-planning | env form of --fit-slots: local patch 0113: with the measured KV planner (-c 0, --fit on, tensor split or --fit-util), add slots while every slot keeps >= 90% of... | `common/arg.cpp:3010` | pascal | code (arg help) |
| `LLAMA_ARG_FIT_UTIL` | CLI env alias | as --fit-util | fit-planning | env form of --fit-util: local patch 0112: with -c 0 and --fit on, size the context so this process uses at most F (0..1] of each GPU's total memory (vLLM... | `common/arg.cpp:3002` | pascal | code (arg help) |
| `LLAMA_ARG_KV_POOL_SCHED` | CLI env alias | as --kv-pool-sched | fit-kv-pool | env form of --kv-pool-sched / --no-kv-pool-sched: with --kv-unified, schedule the shared KV pool like vLLM: any slot may use the whole pool (up to the trained... | `common/arg.cpp:1744` | pascal | code (arg help) |
| `LLAMA_ARG_KV_POOL_WATERMARK` | CLI env alias | as --kv-pool-watermark | fit-kv-pool | env form of --kv-pool-watermark: with --kv-pool-sched, fraction of the KV pool kept free when a request is admitted or a swapped-out slot is resumed, so running... | `common/arg.cpp:1755` | pascal | code (arg help) |
| `LLAMA_KV_PAD_DECODE` | env | 0 = off | fit-decode | pad n_kv / k-pools of decode-sized batches coarsely (fewer rebuilds) | `src/llama-kv-cache.cpp:1330` | pascal | ledger |
| `LLAMA_KV_PAGED` | env | off | fit-kv-pool | LLAMA_KV_PAGED: decode/verify gathers each chat's own cells from a shared pool | `ggml/src/ggml-cuda/lightning-indexer.cu:776`<br>`src/llama-kv-cache.cpp:1342` | pascal | ledger |
| `LLAMA_KV_PAGED_MIN_RATIO` | env | 2 | fit-kv-pool | LLAMA_KV_PAGED: decode/verify gathers each chat's own cells from a shared pool | `src/models/qwen4exp.cpp:1358` | pascal | ledger |
| `LLAMA_KV_PLAN_CACHE` | env | on | fit-planning | local patch 0203: reuse a stored kv-plan result (fast model switching; one verification probe instead of the probe contexts); 0 = off | `common/pascal/fit/common-kv-plan.h:37` | pascal | code |
| `LLAMA_KV_PLAN_CACHE_DIR` | env | <llama.cpp cache dir>/kv-plan | fit-planning | local patch 0203: where the kv-plan cache entries are stored; unset (0213) = next to the model, this folder when that one is read-only | `common/pascal/fit/common-kv-plan.h:42`<br>`common/pascal/fit/common-kv-plan.h:493` | pascal | code |
| `LLAMA_KV_PLAN_CACHE_VERIFY` | env | off | fit-planning | Alex_C.T 0213: 1 = always verify a stored kv-plan with one probe; off = trust it when nothing changed | `common/pascal/fit/common-kv-plan.h:532` | pascal | code |
| `LLAMA_KV_PLAN_DEPTH` | env | on | fit-planning | local patch 0205: the kv-plan measures the kernels' run-time scratch at the adaptive ubatch's operating point and counts it; 0 = off | `common/pascal/fit/common-kv-plan.h:90`<br>`common/pascal/fit/common-kv-plan.h:90`<br>`common/pascal/fit/common-kv-plan.h:317` | pascal | code |
| `LLAMA_KV_POOL_REFINE` | env | off (=1 on) | fit-kv-pool | kv-plan with --kv-unified and --kv-pool-sched: refine the shared pool size with per-device margins | `common/pascal/fit/common-kv-plan.h:711` | #69 | code (read by eye) |
| `LLAMA_LP0085` | env | on (=0 no slots) | fit-decode | per-shape schedulers (slots) for MTP draft shapes; optional main-decoder shapes | `src/llama-context.cpp:983` | pascal | ledger |
| `LLAMA_LP0085_MAIN` | env | 0 (1 = 2..4 tok, 2 = 1..8 tok) | fit-decode | per-shape schedulers (slots) for MTP draft shapes; optional main-decoder shapes | `src/llama-context.cpp:977` | pascal | ledger |
| `LLAMA_LP0085_MTP_SLOTS` | env | 0 = lp85_slots() | fit-decode | per-shape schedulers (slots) for MTP draft shapes; optional main-decoder shapes | `src/llama-context.cpp:1010` | pascal | ledger |
| `LLAMA_LP0085_SLOTS` | env | 8 (16 with MAIN>=2) | fit-decode | per-shape schedulers (slots) for MTP draft shapes; optional main-decoder shapes | `src/llama-context.cpp:987` | pascal | ledger |
| `LLAMA_LP0187` | env | on when MAIN set (=0 lazy slots) | fit-decode | reserve the main-decoder slots at load inside a per-device budget; decode only hands out reserved slots | `src/pascal/fit/llama-fit.cpp:105` | pascal | ledger |
| `LLAMA_LP0187_FIXED` | env | on (=0 restores the budget rule) | fit-decode | decode slots: the reservation is fixed even with a fixed ctx-size, not limited by LLAMA_LP0187_MIB (D4) | `src/pascal/fit/llama-fit.cpp:254` | #69 | code (read by eye) |
| `LLAMA_LP0187_KEEP_MIB` | env | 768 | fit-decode | reserve the main-decoder slots at load inside a per-device budget; decode only hands out reserved slots | `src/pascal/fit/llama-fit.cpp:107` | pascal | ledger |
| `LLAMA_LP0187_KV` | env | 0 (off) | fit-decode | LLAMA_LP0187_KV=N: reserve decode slots for a capped KV length, main scheduler above it; reported via llama_kv_layout and /props | `src/pascal/fit/llama-fit.cpp:164` | pascal | ledger |
| `LLAMA_LP0187_LOG` | env | 0 (diag MiB) | fit-decode | reserve the main-decoder slots at load inside a per-device budget; decode only hands out reserved slots | `src/pascal/fit/llama-fit.cpp:211` | pascal | ledger |
| `LLAMA_LP0187_MIB` | env | 384 | fit-decode | reserve the main-decoder slots at load inside a per-device budget; decode only hands out reserved slots | `src/pascal/fit/llama-fit.cpp:106` | pascal | ledger |
| `LLAMA_LP0187_STRICT` | env | off (=1 on) | fit-decode | decode slots: fail the first reservation instead of warning when slots are left unreserved (D4) | `src/pascal/fit/llama-fit.cpp:341` | #69 | code (read by eye) |
| `LLAMA_LP137_KEYMOD` | env | 2 | fit-decode | per-shape schedulers (slots) for MTP draft shapes; optional main-decoder shapes | `src/llama-context.cpp:2558` | pascal | ledger |
| `LLAMA_LP167` | env | on | fit-planning | kv-plan loads a separate draft model for its probes; speculative init takes it over | `common/pascal/fit/common-kv-plan.h:262` | pascal | ledger |
