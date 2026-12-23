# Event wait for host-read input copies (opt-in)

Alex_C.T Pascal fork. Two switches, both off by default; with both off nothing changes.

## Why

The reviewer's GPU check of PLE direct reads (#104) measured about 31 ms of CPU time per written token at about 10 ms
per token on 2x P5000 (Qwen4, live server): roughly three cores busy during decode, with the patch on or off. One
likely part is in `ggml_backend_sched_compute_splits` (`ggml/src/ggml-backend.cpp`): after the input copies of a split,
when one of them read host memory, the scheduler calls `ggml_backend_synchronize(split_backend)`, a full stream sync.
CUDA's default scheduling spins a whole core while it waits, and the sync waits for everything queued on the stream so
far, not only for the copy that read host memory.

## Switches

- `GGML_SCHED_HOST_READ_EVENT=1`: the scheduler records an event right after each copy that reads host memory and waits
  on that event (the last one) instead of a full stream sync. Backends without events, and the CPU, keep the full sync.
  The order of all GPU work is unchanged, so results are bit-identical.
- `GGML_CUDA_EVENT_BLOCKING=1`: the CUDA backend creates its events with `cudaEventBlockingSync`, so a thread that waits
  on one sleeps instead of spinning. This covers every event the scheduler waits on, not only the one above. Waking up
  takes longer than spinning, so it can cost decode time; that is what the measurement decides.

The existing `GGML_CUDA_SCHED=block` (local patch 0182) makes every CUDA wait sleep, device-wide, which is the
upper bound for the CPU saving and the lower bound for speed.

## Measure (run-only)

Same server arguments as production, one chat, the same prompt each run, a few hundred written tokens. For each
setting, read the decode time per token from the server log and the CPU time of the server process:

```sh
# CPU time per written token: utime + stime of the server between two points, divided by the tokens written
pid=$(pgrep -f llama-server | head -1)
t0=$(awk '{print $14+$15}' /proc/$pid/stat)   # clock ticks (usually 100 per second)
# ... send the prompt, wait for the answer, note the tokens written (n) ...
t1=$(awk '{print $14+$15}' /proc/$pid/stat)
echo "CPU ms per token: $(( (t1 - t0) * 10 / n ))"
```

Settings, in order A B C D A:

| | Environment |
|---|---|
| A | none (today) |
| B | `GGML_SCHED_HOST_READ_EVENT=1` |
| C | `GGML_SCHED_HOST_READ_EVENT=1 GGML_CUDA_EVENT_BLOCKING=1` |
| D | `GGML_CUDA_SCHED=block` (0182, for comparison) |

Pass for B or C: the same text as A (greedy), lower CPU ms per token, and decode time per token within noise of A.
