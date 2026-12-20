# Split ladder (PR #91): run-only GPU checks

Run-only steps for the reviewer's GPU gate on #91. Same conventions as
[qualification-claude.md](../pascal-62/qualification-claude.md): `$OUT` for results, `$OUT/prod-env.txt` for the
production environment, models `$Q4`, `$Q36`, `$Q38`, the driver `scripts/pascal/pascal-qwen-shapes-test.py identity`
(`scripts/pascal-qwen-shapes-test.py` on trees from before batch 3). Tree P = pascal at the merge base of #91, tree L =
the #91 head. Build both with the production CMake args, in their own build dirs, on a test port.

What changed on L, in short:

- `LLAMA_SPLIT_LADDER=layer` is the default under `-sm tensor` with two or more devices. Today the only tensors that take
  the layer rung are the qwen4exp indexer caches, which production already puts there with `LLAMA_QWEN4_IDX_UNMIRROR=1`.
  `LLAMA_SPLIT_LADDER=mirror` (or `LLAMA_QWEN4_IDX_UNMIRROR=0`) keeps the old mirrored placement.
- A split tensor times (or plus) a mirrored tensor of the same extent on the split axis no longer aborts at
  `ggml-backend-meta.cpp:843`: each device reads its own slice of the mirrored operand.
- A split buffer part that does not fit no longer aborts at the `bufs[i]` assert: the load fails with
  `out of device memory: could not allocate ... MiB on <device> ...` and the largest tensors on that device with their
  placement.
- The split report logs at WARN, with the rung per group: `split`, `layer`, `mirrored`, `pinned dN`, `host`, `other`.

## 1. Bit-identical to production (all 3 models)

Driver identity, base = P with the production environment (it sets `LLAMA_QWEN4_IDX_UNMIRROR=1`), branch = L with the
production environment minus `LLAMA_QWEN4_IDX_UNMIRROR`. Models Q4, Q36, Q38, ubatch 1, 2, 3, 4, 512, 2048.

PASS: every hash equals the base's. Then once more with branch = L and the production environment unchanged (the old
name). PASS: the same hashes, and the log has one line
`LLAMA_QWEN4_IDX_UNMIRROR=1 is the old name of LLAMA_SPLIT_LADDER=layer`.

## 2. Placement lines

Load each model on L with the production args and `LLAMA_SPLIT_REPORT=2`, no `LLAMA_QWEN4_IDX_UNMIRROR`, to the first
`server is listening` line, and keep stderr (`$OUT/report-<model>.log`).

PASS:
- the `split report (0180): split ... layer ... MIRRORED ...` totals line shows at the default log level (WARN);
- Q4: every `cache cache_idx_*_lN [NONE]` line says `layer on device d`, and d alternates with N; no indexer cache says `mirrored`;
- Q36 and Q38: no group or cache says `layer` (nothing in those models takes that rung yet), so their placement is P's;
- with `LLAMA_SPLIT_LADDER=mirror`, Q4's indexer caches say `mirrored`.

## 3. Fit and VRAM (both P5000 boxes)

On each box, load Q4 and Q38 with the production args on P (production environment) and on L (environment minus
`LLAMA_QWEN4_IDX_UNMIRROR`). Record `nvidia-smi --query-gpu=memory.used --format=csv` per GPU after load and after a
32k-token prompt, and the fit lines.

PASS: per-GPU memory on L within 16 MiB of P, the same fit decision (context and ubatch), no new warning.

## 4. The mirrored x split crash (arm M of /root/ladder.sh)

Rerun arm M (`LLAMA_SPLIT_FORCE` with `m` on the attention weights) on Q4 and Q38 on L.

PASS: no `meta split UNKNOWN` line and no abort; the model answers. Numerics: KLD against `-sm layer` on the same model,
same rule as the other ladder arms. Without a GPU this is covered by `test-meta-split-gate` (two CPU devices, split x
mirrored for MUL both ways and ADD, exact against one CPU backend).

## 5. Out of memory says so

Force a mirror that cannot fit, e.g. `LLAMA_SPLIT_FORCE='blk\..*\.ffn_(up|gate|down)_exps.*=m'` on Q4 on L.

PASS: the load stops with `out of device memory: could not allocate ... MiB on CUDA<n>` followed by the largest tensors,
marked `[MIRRORED]`, then `unable to allocate` from the loader; no `GGML_ASSERT` and no core dump. The process exit
code is non-zero.

## 6. All rungs (the ladder scripts)

Run the ladder scripts on L, all arms, KLD against `-sm layer`, Q4 and Q38. PASS: each arm within the KLD rule it has on
P; arms that aborted on P (arm M) now finish.

Report the hashes, the report logs, the memory table and the KLD table under #91.
