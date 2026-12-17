# Test plan: branch claude/qwen-pascal-shapes (P5000, sm_61)

For the tester on the lab box. Everything is already written: build three trees, set the paths, run the commands below in order, send Alex the result files. Nothing to edit, nothing to decide. If a step says STOP, stop and report.

Base: `pascal` at `a319373bc` for round 1. Since round 1 the branch has `pascal` at `fe6bcdc64` merged in (the 8 picks, the PLE arm and its tensor-split guard), so **round 2 (section 6) uses `fe6bcdc64` as its base**. The branch adds opt-in changes for Qwen4-35B-A3B (MoE, IQ4_XS), Qwen3.6-35B-A3B (MoE) and Qwen3.8-27B (dense), plus two small default-on bug fixes from upstream. Every opt-in is off unless its environment variable (or the magic build flag, or a server flag) is set, so the branch default must give the same logits as pascal on these models. The driver checks that.

## Lab rules

- Never push to, merge into or deploy `pascal` (a push there reaches production in about 20 minutes). Git work on CT120.
- Don't read, edit or copy anything under `/etc/llamacpp`. Use your own preset copy (`$P` from issue 51: live models.ini with fit off and ctx-size 327680).
- Never restart the production router (port 8081). Every GPU step runs inside `guard_window_ct201.py`, which stops production for the window and restores it after.
- Test builds only, in their own directories. Install nothing into `/opt/llamacpp`.
- No gain counts without numbers: a change is a GAIN only if it is above +1 % in both pairs of D A A D (the driver applies this).
- Send results to Alex. Don't comment on GitHub, open PRs or merge anything.

## What is on the branch

| # | Change | Switch | Shape it targets | Numerics | Expected |
|---|---|---|---|---|---|
| 1 | pf-rpb: dense IQ4_XS mat-vec rows per block at 1, 2, 3 columns | `GGML_CUDA_PF_DENSE_RPB=r1,r2,r3` (0 = default; r1 in 2/4/8, r2 and r3 in 1/4) | Qwen3.8 decode and MTP verify (1-3 tokens), Qwen4 dense layers | identical by construction | 0-3 % decode on the dense model |
| 2 | pf-moe-rpb8: MoE mat-vec 8 rows per block | `GGML_CUDA_KD_MOE_CFG=8,1,1,1` or `8,1,1,8` | Qwen4 / Qwen3.6 expert mat-vec at 1-4 tokens | identical by construction | 0-3 % decode |
| 3 | pf-moe-jwide: wider MoE MMQ tiles when tiles are under-filled | `GGML_CUDA_PF_MOE_JWIDE=1` | Qwen4 / Qwen3.6 expert GEMM at ubatch 512-1024 | identical expected (no stream-k on Pascal DP4A), checked | 0-4 % prefill |
| 4 | upstream #33868: GDN conv state and prologue fusion | `GGML_CUDA_GDN_FUSE=1` | gated delta net layers at under 256 tokens (decode, verify, short prefill); off at 256+ so local patch 0049 keeps its path | may differ in the last bits (fused kernels) | 1-4 % decode |
| 5 | upstream #33873: QSA indexer bypass while every pool fits in top-k | `LLAMA_QSA_PREFIX_BYPASS=1` | Qwen4 (qwen4exp) at short contexts; logs `QSA indexer bypassed` when used | identical expected (same pools selected) | small, short contexts only |
| 6 | pf-magic: exact magic-float int-to-float in Q4_K/Q5_K/Q6_K MMQ dot products | build flag `-DGGML_CUDA_MMQ_MAGIC_I2F` | Q4_K/Q5_K/Q6_K tensors in the IQ4_XS mixes, prefill | identical by construction (exact for the ranges used) | 0-2 % prefill; SASS shows I2F cut 7824 to 1808 (q4_K) and 17664 to 2464 (q6_K) |
| 7 | upstream #33767: no pipeline parallelism for the MTP draft context | `LLAMA_MTP_DRAFT_NO_PP=1` | Qwen4 MTP draft through the router | output identical | less VRAM (draft PP buffers), checked in the server step |
| 8 | upstream #34597: FA mask scan with a shared mask | default on (bug fix) | only when one mask serves several Q sequences; not the Qwen server path | unchanged on Qwen | correctness |
| 9 | upstream #32159: one-column MoE mat-vec store bound | default on (bug fix) | stores past the expert's rows; no change on valid shapes | unchanged on Qwen | correctness |
| 10 | vLLM port: Qwen4 PLE table in pinned host RAM, rows gathered by the GPU over PCIe (UVA, zero copy); merged in pascal, off in production after the 12-15 rollback | `LLAMA_QWEN4_PLE_UVA=1` | Qwen4 PLE gather, every token | GPU instead of CPU dequantizes the gathered rows: identical for F16/BF16/Q8_0 tables, last bit may move for K-quant tables (judged by KLD) | small: removes the CPU gather and the copy of the gathered rows; no VRAM saving here (see below) |
| 11 | vLLM-style slots: shared KV pool with admission, a queue and swap-out preemption | server `--kv-pool-sched` (needs `--kv-unified` or `--parallel auto`), `--kv-pool-watermark F` | any slot can use the whole pool; a full pool queues or swaps the youngest request to host RAM instead of failing every request with "Context size has been exceeded." | a swapped request resumes with the same output (checked on CPU) | no more 500s when the pool fills; checked in the pool step |
| 12 | KV auto-sizing: counts the MTP draft's on-demand decode buffers, larger pool cap with `--kv-pool-sched` | `--fit-lazy` (with `-c 0 --fit on`) | the KV planner left no room for the draft's per-shape compute buffers (the audit's gap, likely the Dec 8 crash) | unchanged | the planned pool stays inside `--fit-util`; checked in the pool step |

About change 10. In vLLM the table moved from VRAM to host RAM. Here it is already in host RAM by default: the CPU gathers the rows (read lazily from the mmap when the table is over 4 GiB) and the scheduler copies them to the GPU. With the switch the whole table is loaded into pinned, GPU-mapped host memory at model load (it takes that much host RAM, pinned, for as long as the model is loaded) and the first GPU gathers the rows itself. Both P5000s may read the same buffer. It works with `-sm layer`, `-sm none` and `-sm tensor`; under `-sm tensor` the split backend can't read that buffer, so the CPU gathers the rows from the pinned table (the load line says which: `rows gathered on the GPU` or `rows gathered by the CPU (-sm tensor)`). If the pinned allocation fails, or a GPU can't read it at its host address (no UVA), the table falls back to a normal CPU buffer and the run behaves like the default. The driver checks free RAM first and skips this arm if MemAvailable is under the table size plus 8 GiB.

Left out on purpose: llamascal Q6_K VDR 4 (rejected Nov 2, 36 % slower), llamascal paired 8-byte loads (needs a data layout change), the head-256 FA tile pick (it also drives pascal's quantized-KV verify tile, so it would touch production KV paths).

## 1. Get the source (CT120)

```
cd <your fork clone on CT120>
git fetch origin pascal claude/qwen-pascal-shapes
git rev-parse origin/claude/qwen-pascal-shapes      # record this sha in your report
git archive --format=tar --prefix=br/   origin/claude/qwen-pascal-shapes > /tmp/qps-br.tar
git archive --format=tar --prefix=base/ a319373bc                          > /tmp/qps-base.tar
```

Copy both tars to CT201 the same way as the issue 51 build sources, and unpack them in `/root/qps/` (giving `/root/qps/br` and `/root/qps/base`).

## 2. Build (CT201)

Same flags as issue 51. Three trees: pascal base, branch, branch with the magic flag.

```
cd /root/qps
CF="-DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=61 \
 -DCMAKE_CUDA_COMPILER=/root/lab-20261201/cuda-fix/bin/nvcc -DCUDAToolkit_ROOT=/root/lab-20261201/cuda-fix \
 -DGGML_CUDA_NCCL=ON -DNCCL_INCLUDE_DIR=/root/qwen4-lab/nccl-dl/nvidia/nccl/include -DNCCL_LIBRARY=/usr/lib/x86_64-linux-gnu/libnccl.so.2 \
 -DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON -DGGML_BACKEND_DL=OFF \
 -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF"
T="--target llama-server test-backend-ops llama-bench llama-batched-bench llama-perplexity test-cuda-host-mapped"
(cd base && cmake -B build-61 $CF && nice -n 19 cmake --build build-61 -j 8 ${T% test-cuda-host-mapped})
(cd br   && cmake -B build-61 $CF && nice -n 19 cmake --build build-61 -j 8 $T)
(cd br   && cmake -B build-61-magic $CF -DCMAKE_CUDA_FLAGS=-DGGML_CUDA_MMQ_MAGIC_I2F && nice -n 19 cmake --build build-61-magic -j 8 $T)
```

PASS: all three finish. A compile error is a result: report it with the first error lines and stop.
(Compiled here with nvcc 12.0 for sm_61: every changed CUDA file builds; only the untouched `sage-attn.cu` fails on nvcc 12.0, which the lab's 12.9 builds fine.)

## 3. Paths

```
cd /root/qps/br
export BASE_BIN=/root/qps/base/build-61/bin BR_BIN=/root/qps/br/build-61/bin MAGIC_BIN=/root/qps/br/build-61-magic/bin
export M_Q4=<Qwen4-35B-A3B-IQ4_XS gguf> M_Q36=<Qwen3.6-35B-A3B-IQ4_XS gguf> M_Q38=<Qwen3.8-27B-IQ4_XS gguf>   # the paths in your $P
export OUT=/root/qps/results-$(date +%Y%m%d)
D="python3 scripts/pascal-qwen-shapes-test.py"
G=<path to guard_window_ct201.py>
```

The driver splits both models across the two GPUs with `-sm layer -ts 1,1` and uses this repo's docs as the text, so every run is the same. It prints `STOP: ...` and exits if a path is missing or the GPUs are busy.

## 4. Runs

Each line is one guard window (production is down only for that line). Run them in this order. All results append to `$OUT`.

```
python3 $G qps-ops      $D ops
python3 $G qps-ident    $D identity
python3 $G qps-perf-rpb env ONLY=rpb_c1_2,rpb_c1_4,rpb_c1_8,rpb_c2_1,rpb_c2_4,rpb_c3_1,rpb_c3_4 $D perf
python3 $G qps-perf-moe env ONLY=moe_rpb8,moe_rpb8b,moe_jwide $D perf
python3 $G qps-perf-gdn env ONLY=gdn_fuse,qsa_bypass,magic $D perf
python3 $G qps-perf-ple env ONLY=ple_uva $D perf
python3 $G qps-ple      $D ple
python3 $G qps-server   env PRESET=$P MODEL_NAME_Q4=<Qwen4 section name in $P> $D server
```

If identity shows `DEFAULT CHANGED`, skip the perf and server lines and report.

### What each step checks, and its pass rule

- **ops** (`ops.csv`): `test-backend-ops test -b CUDA0` against the CPU for MUL_MAT, MUL_MAT_ID, FLASH_ATTN_EXT, GATED_DELTA_NET, SSM_CONV at default, then each switch on its ops (including the new SSM_CONV_STATE and GDN_PROLOGUE cases). PASS = exit code 0 and no FAIL line in every row. Row `ops_ple_uva` runs `test-cuda-host-mapped`: on every GPU, rows gathered from the mapped host table must be bit-identical to the same table in VRAM, for F32, F16, BF16, Q8_0, Q6_K and Q4_K tables, at 16 and 8192 rows. PASS = its last line is PASS.
- **identity** (`identity.csv`): llama-perplexity logits (512 tokens) hashed per model and ubatch. The branch default runs twice and pascal once.
  - `DEFAULT_vs_pascal` must be IDENTICAL (or NONDETERMINISTIC when two default runs already differ). `DEFAULT CHANGED` = the branch is not safe: stop and report.
  - Each arm: IDENTICAL = PASS. On a nondeterministic group the arm is judged by KLD against the noise of the second default run: WITHIN NOISE = PASS. NUMERICS CHANGED = that arm fails and is dropped; report it.
  - `qsa_bypass` rows also say `bypass-engaged` or `bypass-NOT-engaged`. NOT-engaged means the arm did nothing at that shape; that is a result, not a failure.
  - `ple_uva` rows say `uva-engaged` or `uva-NOT-engaged` (NOT-engaged = the table fell back to the CPU path; report it). This arm alone may pass as WITHIN TOLERANCE when its hash differs: mean KLD at most 1e-4 and same top token at least 99 %.
- **perf** (`perf.csv`): D A A D against the branch default. `tg` arms: llama-batched-bench decode at 1-4 sequences. `pp` arms: llama-bench prefill 512 and 2048 tokens at ubatch 512/1024/2048, 3 repetitions. GAIN = both pairs at or above +1 %, REGRESSION = both at or below -1 %, otherwise NEUTRAL. Only arms that passed identity count.
- **ple** (`ple.csv`): Qwen4 decode benchmark once without and once with `LLAMA_QWEN4_PLE_UVA=1`, sampling GPU memory and the process's host memory every second. PASS = the switched run logs `rows gathered on the GPU`, both runs finish, and no GPU peaks more than 64 MiB above the default. Expect host RSS to grow by about the table size (the log line gives it) and VRAM to stay the same.
- **server** (`server.csv`): the router on test port 8091 with your preset copy, once without and once with `LLAMA_MTP_DRAFT_NO_PP=1`, one greedy request to Qwen4. PASS = replies identical. Useful if the arm shows one fewer `pipeline parallelism enabled` line and lower GPU memory.

## 5. Report to Alex

Send: the branch sha, `ops.csv`, `identity.csv`, `perf.csv`, `ple.csv`, `server.csv`, `run.log`, and any STOP message or build error. `$OUT/logs/` has every command's full output if Alex asks. A short line per arm is enough: PASS/FAIL, then GAIN/NEUTRAL/REGRESSION with the pair numbers.

## 6. Round 2 (after the 12-15 results)

What changed because of round 1:

- **PLE gate false negative**: the driver now drops every `LLAMA_ARG_*` and `LLAMA_LOG_*` variable from the shell before a run (a `LLAMA_ARG_LOG_VERBOSITY` below 3 hides every INFO line, which matches "WARNs captured, INFO lines lost"), passes `-lv 3`, and has each run also write its own `--log-file`. If the load line is still missing, the step says so and uses named fallback evidence (no fallback warning and host RSS up by at least 90 % of the table).
- **PLE under `-sm tensor`**: by the code, the tensor-split backend only reads its own buffers, so there the scheduler gives the PLE gather to the CPU: the "rows gathered on the GPU" line was wrong for the production topology, and the arm also moved the gather after the token embedding, which can add a CPU part between two GPU parts in every graph. The arm now keeps the default graph order under `-sm tensor` and the load line says `rows gathered by the CPU (-sm tensor)`. Under `-sm tensor` the arm now only pins the table.
- **Production slowdown (-21-25 %)**: not reproduced here (no GPU). Suspects ranked by the code: (1) the extra graph split above, (2) host memory pressure: a 20.7 GiB pin can push the mmap'd model file out of the page cache, (3) split-overlap lanes. `ple_prod` measures the first two with the exact production arguments.
- **New steps**: `ple_prod`, `determinism` (item 3), `rep` (item 6: magic and the noisy qsa_bypass pp512_ub512), `pool` (items 11 and 12).

Source: as in section 1, at the new branch sha. Build the branch tree (`build-61`, add `llama-server` to `$T` if it is missing; `rep` also needs `build-61-magic`). For the identity line below, build the base tree from `fe6bcdc64` instead of `a319373bc`.

Your copies, never files under `/etc/llamacpp`:

```
# the production Qwen4 child command line, as ps shows it (ctx 819200, mmproj, --split-overlap, -np 2, spec args, override-tensor)
ARGS_Q4=/root/qps/args-q4.txt     ARGS_Q36=/root/qps/args-q36.txt     ARGS_Q38=/root/qps/args-q38.txt
export SERVER_BIN=$BR_BIN
```

Runs, one guard window each, in this order:

```
python3 $G qps2-ident   env ONLY=ple_uva $D identity
python3 $G qps2-ple     $D ple
python3 $G qps2-pleprod env SERVER_ARGS_FILE=$ARGS_Q4 $D ple_prod
python3 $G qps2-det36   env SERVER_ARGS_FILE=$ARGS_Q36 $D determinism
python3 $G qps2-det38   env SERVER_ARGS_FILE=$ARGS_Q38 $D determinism
python3 $G qps2-rep     $D rep
python3 $G qps2-pool    env POOL_ARGS_FILE=$ARGS_Q4 $D pool
```

If `qps2-ident` shows `DEFAULT CHANGED`, stop and report. Each determinism window is about 4 variants x 2 server loads plus two 64k-token prefills per load; set `DET_VARIANTS=as_is,no_cache` (then `no_spec,no_overlap` in a second window) if a window must be shorter. The pool step loads the model 7 times (one planned pool, two stress, four throughput).

Pass rules:

- **ple** (`ple.csv`): as before, now under `SPLIT_PLE` (default `-sm tensor -ts 1,1`). The row names how engagement was shown (`engaged_by`) and where the rows were gathered (`gather`: CPU under tensor split). PASS = both runs finish, engaged, VRAM within 64 MiB of the default.
- **ple_prod** (`ple_prod.csv`): OFF ON ON OFF, fresh server each on port 8092 with the exact production arguments, 1 warm-up and 5 greedy 150-token probes. Per arm: median tok/s, major page faults during the probes, MemAvailable and Cached before/after, whether the split-overlap lanes were on, peak VRAM, the load line. PASS = not a REGRESSION by the two-pair rule. A REGRESSION with many more major faults in the ON arms points at page-cache eviction; a REGRESSION with no extra faults points at the graph or the lanes. Optional, only if RAM allows: `PLE_EXTRA=--mlock` for the ON arms in a second window. Enabling it in production stays Alex's call even on PASS.
- **determinism** (`determinism.csv`): per variant, two fresh servers on port 8094; each sends a 64k-token greedy request (192 new tokens) twice (cold, then cached). PASS = all four outputs identical. Read across the variants: if only `no_cache` passes, the difference comes from the prompt cache restored from RAM or disk with other ubatch boundaries; only `no_spec`: from the draft/verify batch widths (mat-vec vs MMQ numerics); only `no_overlap`: from the 0090 lanes; none: from the TP2 all-reduce or the kernels. That tells Alex whether a 64k A/B can be made strict by a flag or needs the waiver.
- **rep** (`rep.csv`): D A A D twice (4 pairs) of llama-bench prefill for `magic` (Q38, Q4, Q36) and `qsa_bypass` (Q4). GAIN only if all 4 pairs are at or above +1 %, REGRESSION only if all 4 are at or below -1 %; the median, min and max pair are listed so one outlier shows.
- **pool** (`pool.csv`), port 8093, model args from `POOL_ARGS_FILE` without its context, slot and fit flags:
  - a: with `-c 0 --fit on --fit-util 0.90 --fit-lazy --parallel 4 --kv-unified --kv-pool-sched` the log has `kv-plan: --kv-pool-sched: one shared pool of X cells for 4 slot(s), any slot up to Y cells`. The `--fit-lazy` line (MiB counted for the MTP draft's decode buffers) is recorded.
  - b: one request with a prompt of 90 % of Y answers 64 tokens while 3 other requests run. PASS = all four answer.
  - c: no GPU above 0.90 x its total + 64 MiB during a and b.
  - d: with a small fixed pool (`-c 32768 --parallel 4 --kv-unified`), 24 mixed requests (prompts 256-8192, outputs 64-2048, every 4th dropped mid-stream) without and with `--kv-pool-sched`. The A run PASSES if every request answers in full, the log has no "Context size has been exceeded", cudaMalloc failure or CUDA error, and the server is healthy after. The D row is for comparison (expect "Context size has been exceeded" failures there).
  - e: throughput D A A D, 8 concurrent requests that fit the pool. PASS = A is not a REGRESSION.

Report as in section 5, adding `ple_prod.csv`, `determinism.csv`, `rep.csv`, `pool.csv`.

## 7. Round 3 (the 12-16 asks)

Branch head and the pascal tip it contains are given in the copy of this plan in the project files. Build as in section 6 (branch tree only; `llama-server` must be in `$T`). Nothing here changes a default: every new piece is a read-only report or a run-only step.

### Answers from the code

- **a. PLE engagement under the production arguments.** No argument skips the loader: `load_tensors` is the only path that loads a model, and the switch is read there on every load. What the bisect saw is the log level. This fork maps library INFO lines to the trace level (`common_log_get_verbosity`: INFO -> 4), so at the default `-lv 3` neither `loading model tensors` nor the switch's `kept in ... rows read in place` line ever prints; WARN lines still print. Round 2's `-lv 3` advice was wrong for that reason; the driver now uses `-lv 4` for those lines. RSS cannot show it either under `--lazy-mode off`, where the table is resident with or without the switch. Second suspect, from your own process note: a production env dump with `LD_LIBRARY_PATH` set loads that directory's libraries, not the new binary's. The new `ple_engage` step settles both by asking the server: `GET /props` now has `layout.ple_table.buffer` (`CUDA_Host_Mapped` when the switch took effect).
- **b. LLAMA_LP0187_KV above 262144.** Host RAM does not limit it. The cap is the KV length the decode slots' compute buffers are reserved for, on every GPU. A slot is only reserved while it fits `LLAMA_LP0187_MIB` (384 by default) and leaves `LLAMA_LP0187_KEEP_MIB` (768) free, so a cap that is too high loses slots for every chat, short ones included (at 671k it was 0 of 14). Whether 393216 or 524288 still reserves every slot on 16 GiB cards with ctx 819200 can only be measured: `lp0187_cap`.
- **c. LLAMA_SPEC_SYNC_DFT.** In the code (42d4e5bfa) the switch is on unless it is set to `0`: `return !(e && atoi(e) == 0)`. So "stays off" is either a `LLAMA_SPEC_SYNC_DFT=0` in the production environment or a misreading; please check the child's environment. It costs nothing (a draft round has already waited) and guards against the draft context's catch-up decode overlapping the next target decode, both of which hold kernels in which the two GPUs wait for each other. The symptom without it is a child that stops at the end of an answer with `LP0199: a GPU waited too long for the other one in the P2P all-reduce` (before 0199: both GPUs at 100 % for good). `LLAMA_SPEC_TEST_NODRAFT=N` forces such steps for a test.
- **d. GGML_CUDA_MMQ_ROW_INNERMOST=0.** Only the order in which MoE blocks are scheduled changes, and only when an expert gets more tokens than one MMQ tile (large prefill ubatches); at decode both orders launch the same blocks in the same order. Row-innermost keeps an expert's token tile in the 2 MiB L2 while the weight rows stream; column-innermost keeps a weight tile while token tiles stream, which can win when many tokens go to each expert (ubatch 2048 and up). That fits the unattributed prefill -1 % band. The `row_outer` arm measures it.

### Full context per chat (Alex's ask)

`--kv-unified` works on `qwen4exp` as it is: no arch wiring is missing (the HY_V4_FLASH line only forces it on for that arch). Checked on CPU with a random qwen4exp model: an 8192-cell pool with 2 slots took a 7950-token prompt in one slot, greedy answers matched the non-unified layout and `-np 1`, and 4 concurrent chats gave the same tokens as each alone. Sizing does not have to be `n_parallel x per_slot`: with `--kv-unified` the pool is `n_ctx` and any slot may use all of it (capped at `n_ctx_train`, shown as `layout.kv.n_ctx_slot` in `/props`), so ctx 819200 with `-np 2` lets one chat use up to 819200 while the other is idle. When the chats together need more than the pool, `--kv-pool-sched` (round 2) queues a request or moves the youngest chat's KV to host RAM and brings it back later; `--cache-ram` with `--cache-idle-slots` also frees idle chats' cells to RAM.

What changes, from the code, and what `pool_prod` measures:

- **One stream**: attention, QSA scoring and the KV mask span the pool's used cells, not one chat's, so a short chat beside a long one may decode slower than in its own half. FA skips fully masked 32-cell tiles under QSA (0172), and kv_rows (on with a unified cache) narrows plain attention to a chat's own cells, so the cost may be small; check d measures it.
- **LP0187/0198**: the slot choice uses the pool's used span, so once the pool holds more than `LLAMA_LP0187_KV` cells (262144) every chat's decode runs on the main scheduler, short ones too, until cells are freed. Keep `LLAMA_LP0187_KV` set with `--kv-unified`: without it the slots would be sized for 819200 and none would fit.
- **0175 adaptive ubatch**: one table instead of one per stream; nothing to change.
- **MTP draft**: the draft context copies `--kv-unified` and keeps the same total size (51200 with `LLAMA_MTP_DRAFT_CTX_FIT`); its window trim is per chat. Not exercised on CPU (the random model has no MTP head): checks b, c and e run with the production spec arguments.
- **Interim without code**: a `-np 1` child gives one chat the whole 819200 today, at the cost of concurrency.

### Runs

```
ENV_Q4=/root/qps/env-q4.txt      # optional: your copy of the Q4 child's environment (KEY=VALUE lines or /proc/<pid>/environ)
PRODSW="GGML_CUDA_GDN_FUSE=1 GGML_CUDA_KD_MOE_CFG=8,1,1,1"   # the live production switches, as you run them
python3 $G qps3-engage env SERVER_ARGS_FILE=$ARGS_Q4 ENGAGE_ENV_FILE=$ENV_Q4 $D ple_engage
python3 $G qps3-cap     env SERVER_ARGS_FILE=$ARGS_Q4 PROD_ENV="$PRODSW" $D lp0187_cap
python3 $G qps3-pool    env SERVER_ARGS_FILE=$ARGS_Q4 PROD_ENV="$PRODSW LLAMA_LP0187_KV=262144" $D pool_prod
python3 $G qps3-rowout  env ONLY=row_outer $D identity
python3 $G qps3-rowoutp env ONLY=row_outer $D perf
```

`qps3-engage` and `qps3-cap` only load the model (plus three short probes per cap). `qps3-cap` with `LP_LONG_TOKENS=300000` adds a D A A D at a 300k KV length (four 300k prefills); run it in its own window, and only if a cap above 262144 passed. `qps3-pool` prefills a 450k prompt once and a 300k prompt four times.

Pass rules:

- **ple_engage** (`ple_engage.csv`, port 8095, verbosity 4): PASS = OFF reports a PLE buffer other than `CUDA_Host_Mapped` and ON reports `CUDA_Host_Mapped`. The rows also list the libraries each process loaded (flagged when not from `SERVER_BIN`), whether `loading model tensors` now shows, and the production verbosity flags. If ON passes and `ON_LD` (ON with the environment file's `LD_LIBRARY_PATH`) does not, the bisect ran an older build. The driver never passes an environment file's `LD_LIBRARY_PATH` otherwise.
- **lp0187_cap** (`lp0187_cap.csv`, port 8096): per cap, PASS = the server starts, `/props` `layout.kv.lp0198_kv` equals the cap, the log says `N of N decode slots reserved` and every GPU keeps 768 MiB free after load. Pick the highest passing cap; the optional long-KV row raises it only if it is a GAIN by the two-pair rule.
- **pool_prod** (`pool_prod.csv`, port 8097, the production arguments plus `--kv-unified --kv-pool-sched`): a `layout.kv.unified` and a per-chat limit above 409600; b one 450k-token chat answers while a second chat runs, log clean, healthy; c the same greedy 200 tokens as today's layout; d a short chat's decode beside a 300k chat, D U U D: PASS = not a REGRESSION (a REGRESSION is the cost of sharing to weigh, not a failure of the feature); e 12 mixed requests up to 32768-token prompts, all answered, log clean; f peak VRAM per GPU at most 256 MiB above today's. Enabling it in production stays Alex's call after a PASS.
- **row_outer** (`identity.csv`, `perf.csv`): identity must be bit-identical at ubatch 512 and 2048; the off-switch is worth keeping only for a prefill GAIN by the two-pair rule.

Report as in section 5, adding `ple_engage.csv`, `lp0187_cap.csv`, `pool_prod.csv`.

## 8. Round 4: a shared pool with no slowdown for a short chat (LLAMA_KV_PAGED)

Alex's ask (12-16): one pool that any chat can fill, without a short chat paying for a long neighbour. Branch head and the pascal tip it contains are in the copy of this plan in the project files. Build as in section 6; the build now also makes `test-get-rows-raw`.

### From your round-3 interim results (issue 54, 12-16 03:48 UTC)

- **The driver now holds the server's stdin open** (a pipe closed only at stop), so a headless window no longer loses the server 0.1 s after it listens. No wrapper is needed for that any more.
- **`PROD_ENV` has to be the full production child environment** (every `KEY=VALUE` except `LD_LIBRARY_PATH`), as in your run 2. The 2254.96 MiB screen in run 1 is the main scheduler's reserve at n_ctx 819200; the production switches that shrink it were missing. It is not about the cap.
- **lp0187_cap**: `lp0198_kv = 0` with no `decode slots reserved` line at every cap means the decode slots are off in that environment. They exist only with `LLAMA_LP0085_MAIN=1` or `2` (and without `LLAMA_LP0085=0` / `LLAMA_LP0187=0`); without them `LLAMA_LP0187_KV` changes nothing. The step now says `NOT RUN` with that reason instead of failing every cap. If the production child's environment has no `LLAMA_LP0085_MAIN`, the live `LLAMA_LP0187_KV=262144` does nothing there either, which matches the missing slot line in your production logs. Please check that variable; turning the slots on in production would be its own A/B, and Alex's call.
- **ple_engage PASS** settles the bisect: the switch engages under the production arguments.

### Why `--kv-unified` alone is not enough

With one pool, every decode step of every chat reads the whole span of used cells: the QSA keep/mask tensors are `[n_kv]`, and flash attention walks all of them (0172 skips tiles that are fully masked, but still reads the mask). Correction to section 7: the fork's `kv_rows` (per-chat cell lists) only runs on Turing and newer MMA kernels; on the P5000 it falls back to the dense masked path, so it does not help here. The decode slots (LP0187/0198) also use the pool span, so a long neighbour pushes short chats off them.

### What `LLAMA_KV_PAGED=1` does (opt-in, default unchanged)

For decode and MTP-verify steps (ubatches under 8 tokens) of a QSA model with `--kv-unified` and flash attention: Qwen4's own QSA pick list already names the cells each token attends to (at most top_k plus the recent tail). The graph gathers exactly those K/V rows, still in IQ4_NL / Q8_0 (a byte copy, no dequantisation), and runs the same flash-attention kernels on that small set, one stream per token. A token's attention work then depends on its own selection, not on the pool or the neighbours. Also under the switch: the lightning indexer skips pools that a token's mask excludes (same result bit for bit), and the decode slots size by the ubatch's own pools, not the pool span. The server log says `LLAMA_KV_PAGED: on, ...` once, or `off` with the reason (for example "add --kv-unified").

Reused, not rewritten: the QSA pick lists and pool order, the lp173 indexer rows, the existing FA / DP4A decode kernels, the `-sm tensor` split rules (a gather of the head-split cache stays split by head), the decode slots and `--kv-pool-sched`. Written: `ggml_get_rows_raw` (CPU and CUDA), the gather path in `qwen4exp.cpp`, the indexer skip, the slot bound, `test-get-rows-raw`, backend-op cases and the `paged` step.

Checked here, CPU only: `test-get-rows-raw` (IQ4_NL, Q8_0, Q4_0, F16, BF16 up to 70000-row caches) passes; `test-llama-archs` passes with the switch on; on a random qwen4exp model the logits match the default unified path to 2e-8 with the same greedy tokens, and a short chat's decode graph holds no tensor of pool size. sm_61 compile of the changed CUDA files: OK. Not run on a GPU, not run under `-sm tensor`.

What it cannot remove, and the gate allows for: when a short and a long chat share one decode step, the step waits for both, in any batched server (vLLM too); the short chat's selection is then bounded by top_k (its dead picks are masked), and the indexer's top_k still runs over both chats' pools. The graph is still rebuilt when the pool span crosses a padding step. The gate below is the case Alex described: a short chat beside a long one that is not decoding at the same moment.

### Run

```
PRODENV="..."   # every KEY=VALUE of the production child except LD_LIBRARY_PATH (as in your round-3 run 2)
python3 $G qps4-paged env SERVER_ARGS_FILE=$ARGS_Q4 PROD_ENV="$PRODENV" $D paged
```

`PROD_ENV` is the full production child environment as above. Port 8098. Both arms run the production arguments plus `--kv-unified --kv-pool-sched`; U is today's unified pool, P adds `LLAMA_KV_PAGED=1`. It prefills a 300k neighbour about six times, a 20k prompt twice and an 800k prompt once; give it its own window. Sizes: `PAGED_NEIGHBOR` (300000), `PAGED_FULL` (800000), `PAGED_MATCH_LONG` (20000), `PAGED_STRESS_N` (12), `PAGED_STRESS_MAX` (32768).

Pass rules (`paged.csv`):

- **slots** (INFO): whether the decode slots are on in this environment; when they are off, the slot part of the switch is simply not exercised.
- **a. engaged**: P's log has `LLAMA_KV_PAGED: on`; U's has no `LLAMA_KV_PAGED` line. If P says `off`, the reason is on the row.
- **b. THE GATE**: one P server; a short chat's decode alone, beside an idle 300k chat (twice), and alone after the neighbour is erased (median of 3 greedy 150-token probes each). PASS = both alone/beside pairs within 1 % (beside no more than 1 % slower). The same on U is an INFO row: today's cost.
- **c. two chats decoding at once**, U P P U total tok/s: PASS = not a REGRESSION by the two-pair rule; a GAIN is reported as such.
- **d. same answers** as U: greedy 200 tokens on a 2000-token and a 20000-token prompt. PASS = identical; PASS (near) = the short prompt identical and the long one identical for at least 100 tokens (the gather sums the same cells in another order); FAIL otherwise.
- **e. one chat at nearly the full context** on P: an 800k prompt plus 64 tokens while a second chat runs; HTTP 200, no context or CUDA error in the log, healthy after.
- **f. VRAM**: P's peak per GPU at most U's + 256 MiB.
- **g. stress** on P: 12 mixed requests up to 32768-token prompts, a quarter dropped mid-stream; all answered, log clean, healthy.

Report as in section 5 with `paged.csv` and `logs/paged_*.log`. Enabling it in production stays Alex's call after a PASS.

## 9. Round 5: the shared pool loads (fix for the U-arm abort)

### From your round-4 results (issue 54, 12-16 04:09 and 04:23 UTC)

- **The U arm's load abort is valid and reproducible** (5/5 on a358ff29e and 69d40d179, `GGML_ASSERT(meta_buf_ctx->bufs[i])` while the mmproj loads). 69d40d179 did not touch it. Cause, measured on CPU with a random qwen4exp (`-c 131072 -np 2`, ubatch 512): `--kv-unified` reserved 396 MiB of compute buffers against 218 MiB without it. The prompt graph's indexer scores, top-k mask and pooled-key gather are `[n_kv, n_ubatch]`, and n_kv of one shared pool reaches n_ctx where a per-sequence stream reached n_ctx/n_seq. At 819200 and `-sm tensor` that is GiBs per GPU (a meta buffer takes its size on every GPU), so the mmproj, loaded after the text context, found no room.
- **The fix (on the branch, active only with `--kv-unified` on a model with an indexer)**: the compute buffers are sized for the full ubatch at one sequence's share of the pool (n_ctx/n_seq), exactly what the per-sequence cache reserved, and the ubatch reserved at the full pool is divided by n_seq so it fits in them. The adaptive ubatch (0175) keeps the full ubatch while the pool's span stays under about n_ctx/n_seq, which covers every prompt the per-sequence cache could hold. CPU: 217.64 MiB with and without `--kv-unified`; table `384@88320 512@65280`; logits bit-identical to the old reserve. `LLAMA_KV_UNIFIED_RES=0` restores the old reserve (for the confirmation arm only). The log line to look for: `--kv-unified: compute buffers sized for ubatch ... at KV ...`.
- **A failed split-buffer allocation now says so** before the assert: `could not allocate X MiB on <device> (part i of a split buffer): out of device memory?`.
- **LLAMA_KV_PAGED no longer gathers a short pool span**: with one short chat alone the step runs today's path (a CPU check showed the gather cost a short chat alone, a REGRESSION on that small model). It gathers once the span is at least `LLAMA_KV_PAGED_MIN_RATIO` (default 2) times the padded kept cells. The new check **h** covers it.
- **The iq4_nl-iq4_nl FA warning**: it is about the vector kernel, which is not built for IQ4_NL K/V; decode over 4096 or more cells takes the DP4A tiles (patches 0031/0111), which read IQ4_NL directly, and shorter spans convert to f16. Paged does not need `GGML_CUDA_FA_QUANTS` changed: when it gathers fewer than 4096 cells (top_k plus tail), those few cells take the f16 route, in both arms equally for short spans. Building the vector kernel for IQ4_NL is a separate build choice, Alex's call. Optional arm below.
- **Slots confirmed off in production** (no `LLAMA_LP0085_MAIN`): the live `LLAMA_LP0187_KV=262144` does nothing there. Nothing to run; turning slots on would be its own A/B.
- `LLAMA_RESERVE_LOG=<MiB>` (any run) prints every tensor of a reserved graph of at least that size: what a context's compute buffers are made of.

### Run, in this order, each on its own

```
PRODENV="..."   # every KEY=VALUE of the production child except LD_LIBRARY_PATH
python3 $G qps5-load  env SERVER_ARGS_FILE=$ARGS_Q4 PROD_ENV="$PRODENV" KVU_LOAD_OLD=1 $D kvu_load
# only if kvu_load PASSes:
python3 $G qps5-pool  env SERVER_ARGS_FILE=$ARGS_Q4 PROD_ENV="$PRODENV LLAMA_LP0187_KV=262144" $D pool_prod
python3 $G qps5-paged env SERVER_ARGS_FILE=$ARGS_Q4 PROD_ENV="$PRODENV" $D paged
# optional: DP4A on the gathered cells too (both arms get it)
python3 $G qps5-paged-dp4a env SERVER_ARGS_FILE=$ARGS_Q4 PROD_ENV="$PRODENV GGML_CUDA_LP0031_MIN_KV=1024" $D paged
```

`kvu_load` (port 8099, `-lv 4`): D = the production arguments as today, U = plus `--kv-unified --kv-pool-sched`, U0 (with `KVU_LOAD_OLD=1`) = U with the old reserve. Pass rules (`kvu_load.csv`):

- **load (U)**: PASS = U answers /health and a 32-token completion, no `GGML_ASSERT` / out of memory in its log.
- **load (D)**: INFO, the reference; FAIL only if today's arguments do not load.
- **load (U0)**: INFO; expected to abort as before, which confirms the cause.
- **buffers U vs D**: INFO; U's compute buffers should be at or below D's. The rows carry peak VRAM per GPU after load; every buffer line, the `0187e` lines and the `0175` table are in `run.log` and `logs/kvu_load_*.log`.

`paged` is as in section 8 plus **h. a short chat alone**, U P P U at the start of the c servers: PASS = not a REGRESSION by the two-pair rule. If **load (U)** fails, stop there and send `kvu_load.csv` and the U log: the next fix depends on which buffer line is too large.

## 10. Round 6: the shared pool reserves no more than today

### From your kvu_load results (issue 54, 12-16 04:55 UTC)

- **Valid, and they found two over-reserves.** U0 still aborts with the old reserve (cause confirmed); U no longer asserts but stops cleanly at load because lane 1's reserve did not fit (2770.74 MiB needed, 541.94 MiB free).
- **Over-reserve 1 (mine, round 5):** the floor graph used the full ubatch (2048) at n_ctx/n_seq. Production reserves 256 of 2048 (adaptive ubatch), so the floor asked for far more than today's setup ever reserves. It now uses the reserve ubatch the per-sequence cache would have used (256 in production): the log line reads `compute buffers sized for ubatch 256 at KV 409600`.
- **Over-reserve 2 (older, the larger part):** for a full-context reserve, the indexer counted `n_ctx/kpool` pools per sequence times n_seq. With one shared pool that is each chat filling the whole pool, so the indexer scores and the pooled-key re-pooling chain (`[128, n_kv/2]` tensors and a `[128, 2*n_kv]` gather, which do not shrink with the ubatch) were reserved twice. A shared pool holds `n_ctx/kpool` pools in all, plus one partly filled pool per sequence; that is what it reserves now. A cell copied into several chats (`llama_memory_seq_cp`, used by the server only for requests with `n` > 1 sharing a prompt) counts once per chat; `LLAMA_KVU_POOL_FULL=1` reserves for that case as before.
- **CPU check with production's batch settings** (`-c 131072 -np 2 -b 2048 -ub 2048`, `LLAMA_UB_RESERVE=256`): compute buffers D 101.74 MiB, U 92.00 MiB (U was 181.87 MiB with the round-5 floor). U's adaptive table: `256@72448 512@32000 ... 1152@4864` against D's `512@32256 ... 1280@1280`. Logits unchanged (bit-identical to the old reserve), `test-llama-archs` passes with and without `LLAMA_KV_PAGED=1`.
- Still to expect: with a shared pool, a prompt's attention spans the whole pool, so a short chat's prefill next to a long one costs more than in a per-sequence cache and its ubatch shrinks with the pool span. `LLAMA_KV_PAGED` covers decode only. pool_prod measures this.

### Run

Same commands as section 9, on the new head: `kvu_load` first (with `KVU_LOAD_OLD=1`), then `pool_prod` and `paged` only if load (U) PASSes. If U still fails, send `kvu_load.csv` and `logs/kvu_load_U.log` as before; the `0187e` lines with the needed and free MiB per lane are what the next step depends on.

## 11. Round 7: the shared pool's two FAILs and the paged gate under production's environment

### From your results on 80516adfd (issue 54, 12-16 05:30, 06:04 and 08:15 UTC)

- **kvu_load: valid.** U loads with smaller buffers than D (3383 vs 3834 MiB). **U0 passing was my control's fault**: it set only `LLAMA_KV_UNIFIED_RES=0`, and round 6's shared pool count is a separate switch, so U0 no longer had the old reserve. U0 now sets both (`LLAMA_KV_UNIFIED_RES=0 LLAMA_KVU_POOL_FULL=1`); on CPU it is back to the old size (32 vs 21 MiB).
- **pool_prod c (greedy differs from token 4): most likely the prompt split, not the layout.** The shared pool measures its own adaptive-ubatch table, and its one-sequence entries stop lower than today's one-sequence table (CPU, production batch settings: a 2000-token prompt runs as 1152 + 848 on U, 1280 + 720 on D). On the GPU a different split gives slightly different numbers (MMQ and FA pick kernels by batch size), and a near tie flips. On CPU, where those kernels do not change with the batch, D and U give bit-identical logits for 60 greedy tokens (alone, with a neighbor chat, with production's indexer switches). c now runs both arms again with `LLAMA_UB_FIXED=512` (new, test only: every batch split at 512) and reports D's top-5 next tokens where the as-is answers differ. **c-fixed is the PASS/FAIL row**; as-is is INFO.
- **pool_prod f (+634/+598 MiB): two things.** (1) The check compared different work: U's peak included b (a 446k-token chat) and stress, D's only the 2000-token answer, and the attention's scratch (the DP4A K/V repack, `ntiles*2304` ints per head) grows with the chat's length. f now runs the same work on both arms first (the greedy answer and one `POOLP_SAME_LONG`-token chat, default 400000, with a second chat beside it) and compares the peaks at that point; U's peak over the whole step is INFO with the card's total. (2) A real mismatch from round 6: the decode pad's pool cap (0184) still allowed `n_seq` times the pools, while round 6 reserved a shared pool's pools once, so a decode near the full pool (your 800k run) could pad past the reserve and grow the compute buffer at run time. The cap and the reserve now use one count. Default (per-sequence) caches: unchanged.
- **pool_prod d (GAIN) and g (new)**: d's probes now use one fixed prompt, and g measures a `POOLP_PP`-token prefill alone (default 32000), D U U D, since the shared pool's ubatch table is its own.
- **paged: your reading is right.** Production's `LLAMA_QWEN4_IDX_UNMIRROR=1` turned the gather off at graph build, so P ran as U in both runs. The gather now runs with it: the pick list is copied to both GPUs and a pick's liveness comes from the pool mask, exactly as the fused mask path does under that switch. CPU: output identical to the mirrored gather (maxdiff 0), `test-llama-archs` 160/160 with `LLAMA_KV_PAGED=1` and `LLAMA_QWEN4_IDX_UNMIRROR=1`. **This is the first GPU run of the gather under `-sm tensor`**: a meta-backend assert or a CUDA error in P's log is the thing to send.
- **Run 1's 800k OOM** was the unified pool without the gather: decode at 800k attends over the whole pool and its scratch scales with it. With the gather on, a decode step attends over the kept cells only; check e is the test of that. Run 1 lost its rows because they were written at the end of the step: pool_prod and paged now write each row as soon as it is decided.
- **b's noise (~8 % between alone reps)**: every probe had its own prompt, so its own greedy text and MTP acceptance. All short-chat probes (paged b and h, pool_prod d) now use one fixed prompt and take the median of 5.

### Run, in this order, each on its own

```
PRODENV="..."   # every KEY=VALUE of the production child except LD_LIBRARY_PATH (LLAMA_QWEN4_IDX_UNMIRROR=1 included)
python3 $G qps7-load  env SERVER_ARGS_FILE=$ARGS_Q4 PROD_ENV="$PRODENV" KVU_LOAD_OLD=1 $D kvu_load
python3 $G qps7-pool  env SERVER_ARGS_FILE=$ARGS_Q4 PROD_ENV="$PRODENV LLAMA_LP0187_KV=262144" $D pool_prod
python3 $G qps7-paged env SERVER_ARGS_FILE=$ARGS_Q4 PROD_ENV="$PRODENV" $D paged
```

Pass rules as in sections 8 to 10, with these changes: kvu_load **load (U0)** should abort again (INFO); pool_prod **c-fixed** PASS = identical, **f** compares peaks after the same work, **g** PASS = not a REGRESSION; paged **a** should now say `LLAMA_KV_PAGED: on` under the production environment. Enabling any of this in production stays Alex's decision.

## 12. Round 8: model-agnostic placement, do the patches fire, and why the GPUs idle

Three asks from Alex (12-17), run in one pass. Nothing here changes production: production's environment keeps working as it is, and every step runs on a test port.

### What changed on the branch

- **Placement is no longer keyed by a model family.** `LLAMA_QWEN4_IDX_UNMIRROR=1` (added Dec 11, live in production since Dec 13) is now the old name of `LLAMA_SPLIT_LADDER=layer`. The ladder is the same for every model: a tensor is split across the GPUs if the rules can split it; if not, and the model's graph can read it from one GPU (today: the QSA indexer cache, which the graph already computes on one GPU and copies), it is placed on one GPU per layer, alternating; otherwise mirrored. `LLAMA_SPLIT_LADDER=mirror` (the default) keeps the mirror step, as before Dec 13. Pinning a tensor to one GPU stays `LLAMA_SPLIT_FORCE "regex=dN"`. The old name still works and logs that it is the old name.
- **Renamed, old names still work:** `LLAMA_QWEN4_SPLIT_SHEXP` → `LLAMA_SPLIT_SHEXP` (default on), `LLAMA_QWEN4_PLE_UVA` → `LLAMA_PLE_UVA` (now any model with a per-layer token embedding table).
- **CPU checks:** every weight and cache tensor of the test Qwen4 model is placed the same with `LLAMA_SPLIT_LADDER=layer` as with `LLAMA_QWEN4_IDX_UNMIRROR=1`, and the same as the build before this change; the default is unchanged. `test-llama-archs` 160/160 at default, with `LLAMA_SPLIT_LADDER=layer LLAMA_KV_PAGED=1`, with `LLAMA_QWEN4_IDX_UNMIRROR=1 LLAMA_KV_PAGED=1`, and with `LLAMA_PLE_UVA=1`.
- **New steps:** `placement`, `patch_fire`, `nsys`, `knobs` (ports 8100-8103), and `scripts/local-patch-catalog.py` (reads the source, lists every `local patch NNNN` with its switches and log lines).

### Run, in this order, each on its own

```
PRODENV="..."   # every KEY=VALUE of the production child except LD_LIBRARY_PATH (LLAMA_QWEN4_IDX_UNMIRROR=1 included), as in section 11
python3 $G qps8-place env SERVER_ARGS_FILE=$ARGS_Q4 PROD_ENV="$PRODENV" $D placement
python3 $G qps8-fire  env SERVER_ARGS_FILE=$ARGS_Q4 PROD_ENV="$PRODENV" $D patch_fire
python3 $G qps8-nsys  env SERVER_ARGS_FILE=$ARGS_Q4 PROD_ENV="$PRODENV" NSYS_UB=1,0.5,0.25 $D nsys
python3 $G qps8-knobs env SERVER_ARGS_FILE=$ARGS_Q4 PROD_ENV="$PRODENV" $D knobs
```

`nsys` needs Nsight Systems on CT201 (`NSYS=/path/to/nsys` if it is not on PATH). If it is not installed, the step prints `STOP: nsys not found`: stop and report, since installing it is Alex's call. The `nsys` line may need a longer guard window (about 3 fills × 3 scenarios × 3 ubatches × 15 s of capture plus three server loads); split it into one line per `NSYS_UB` value if the window is too short. Optional: `PLACE_MIRROR=1` on the placement line adds the mirror arm (more VRAM, may not load at production's context; INFO only).

### Pass rules

- **placement** (`placement.csv`, `placement.json`): **a** PASS = arm O (production's environment as is) and arm G (the same with the new names: `LLAMA_SPLIT_LADDER=layer` for `LLAMA_QWEN4_IDX_UNMIRROR=1`) place every weight group and every cache tensor the same, from the `split report (0180)` lines at `-lv 4`. **b** PASS = identical 64-token greedy answer. **c** PASS = O's log says each old name it used is an old name, G's log names none. **d** INFO = how many cache tensors are on one GPU, mirrored or split.
- **patch_fire** (`patch_fire.csv`, `patch_catalog.csv`, `layout.json`): one server, production's arguments and environment at `-lv 4`, with a short chat, a prompt of 2 % of one slot's context (`FIRE_PP_FRAC`) and two chats at once. Each row of `patch_fire.csv`: **PASS** = enabled (by production's environment, arguments or default) and its proof line is in the log; **FAIL** = enabled but the proof line is missing (set but not running: send these first); **NOT-ENABLED** = production leaves it off. Rows: CUDA graphs (from the `lp0190 launch count` lines: kernels launched from graphs), the placement ladder, the shared-expert split (0179), adaptive ubatch (0175), decode slots (0187/0198), PLE from host RAM, the paged pool, direct-P2P all-reduce (0029) and its int8 form (0077). `patch_catalog.csv` lists all local patches: **SEEN** = one of its own log lines printed; **NOT SEEN** = it has log lines but none printed (many print only on an event, so this is for review); **NO LOG LINE** = a kernel or path change that prints nothing (the `nsys` kernel list covers those).
- **nsys** (`nsys.csv`, `nsys_detail.json`, `nsys/*.nsys-rep`): no PASS/FAIL. Per ubatch (fractions of production's `-ub`), per fill (fractions of one slot's context from `/props`: 0.5 %, 5 %, 25 % by default, `NSYS_FILL`), per scenario (prefill, decode, two chats at once) and per GPU: nvidia-smi utilization (mean, p10) sampled in the same window, kernel busy %, kernel gaps (count, p50, p95, share of time) and what sits in them (an all-reduce, a memcpy, a host synchronize, the CPU launching late, other), NCCL and memcpy share, share of kernels launched from CUDA graphs, tok/s. Send `nsys.csv` and `nsys_detail.json`; keep the `.nsys-rep` files for Alex.
- **knobs** (`knobs.csv`): D A A D per runtime switch (`KNOBS`, default: `GGML_CUDA_GRAPH_CHUNK_SIZE=0`, `=2048`, `GGML_META_PLAN_BY_GRAPH=0`, `GGML_META_LP170=0`, `LLAMA_SPEC_SYNC_DFT=0`, `LLAMA_MTP_OPT_RESULTS_ASYNC=1`). Per arm: decode tok/s, prefill tok/s (median of three prompts of 1 % of a slot), two chats at once, peak VRAM, and the greedy answer. GAIN / REGRESSION by the > 1 % in both pairs rule per metric; **answer** must be SAME, otherwise the switch is not usable as is. Add `GGML_CUDA_ALLREDUCE=internal` to `KNOBS` only if `patch_fire` shows NCCL in use.

The GitHub issue Alex asked for (GPU underutilization, prefill and decode) points to this section for the runs. Enabling anything in production stays Alex's decision.
