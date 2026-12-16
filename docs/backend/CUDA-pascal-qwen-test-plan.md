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
