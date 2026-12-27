#!/usr/bin/env python3
"""Restore points saved in the background (Alex_C_T, 0092): correctness check and speed.

  python3 scripts/pascal/ckpt_check.py check --server BIN --model GGUF [--tokens 12000] [-- server args]
  python3 scripts/pascal/ckpt_check.py race  --server BIN --model GGUF [--tokens 12000] [-- server args]
  python3 scripts/pascal/ckpt_check.py speed --server BIN --model GGUF [--tokens 16400] [--rounds 3] [-- server args]

check  Runs the same requests one after the other with 0092 on and off. The hash of every saved state (LLAMA_CKPT_CHECK), the tokens
       and a saved slot file have to match. With 0092 on every copy is held back for 40 ms, so a reader that does not wait gets
       wrong bytes. Use a fixed draft length: an adaptive one follows the clock, and then the two runs save different states.
race   The same, but the next ubatch does not wait for the copies (GGML_CUDA_STATE_READ_NOWAIT). The hashes have to DIFFER, which
       shows that check sees this error on this machine. "same" means that nothing was overwritten in time, not that 0092 is wrong.
speed  Reads one prompt with 0092 off / on / on / off ... on fresh servers, and prints the median of each.

The last line is PASS or FAIL (exit code 0 or 1).
"""
import argparse
import hashlib
import json
import os
import random
import re
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request


class Server:
    def __init__(self, args, env, extra=()):
        self.port = args.port
        self.log = tempfile.NamedTemporaryFile("w+", prefix="ckpt-check-", suffix=".log", delete=False)
        cmd = [args.server, "-m", args.model, "--port", str(args.port), "--host", "127.0.0.1", *extra, *args.rest]
        self.proc = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT, env={**os.environ, **env})

    def __enter__(self):
        end = time.time() + 900
        while time.time() < end:
            if self.proc.poll() is not None:
                sys.exit(f"FAIL: the server ended while loading, see {self.log.name}")
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2)
                return self
            except OSError:
                time.sleep(0.5)
        sys.exit(f"FAIL: the server did not start, see {self.log.name}")

    def __exit__(self, *exc):
        self.proc.terminate()
        try:
            self.proc.wait(120)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            print("the server did not stop within 120 s")  # noqa: NP100

    def post(self, path, body):
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=900) as r:
            return json.load(r)

    def complete(self, prompt, slot, n):
        return self.post("/completion", {"prompt": prompt, "n_predict": n, "temperature": 0, "id_slot": slot, "cache_prompt": True,
                                         "return_tokens": True, "ignore_eos": True})

    def text(self):
        with open(self.log.name, errors="replace") as f:
            return f.read()


def tokens(rng, n):
    return [rng.randrange(20, 100) for _ in range(n)]


def requests(args, env):
    """tokens of every answer, state hashes in the order of the saves, hash of a slot file, log text"""
    out = []
    with tempfile.TemporaryDirectory(prefix="ckpt-check-") as slots:
        with Server(args, env, ("-np", "2", "--slot-save-path", slots)) as s:
            rng, n = random.Random(5), args.tokens
            a, b = tokens(rng, n), tokens(rng, n * 3 // 4)

            def ask(prompt, slot, n_predict=24):
                res = s.complete(prompt, slot, n_predict)["tokens"]
                out.append(res)
                return res

            first = ask(a, 0)
            ask(a[:n - 10] + [7, 8, 9], 0)               # back to a restore point
            ask(a + first + [31] * (n // 3), 0)          # goes on from the end
            ask(b, 1)
            ask(b[:-10] + [33] * 5, 1)
            s.post("/slots/0?action=save", {"filename": "s0.bin"})
            ask(b, 0)                                    # overwrites slot 0
            s.post("/slots/0?action=restore", {"filename": "s0.bin"})
            ask(a + first + [31] * (n // 3 - 10) + [32] * 4, 0)  # a restore point out of the file
            ask(a[:n // 2], 0)
            for k in range(3):
                ask(a[:n // 2 + k * 600] + [40 + k] * 9, k % 2, 8)
            with open(os.path.join(slots, "s0.bin"), "rb") as f:
                slot = hashlib.sha256(f.read()).hexdigest()
        text = s.text()
    found = re.findall(r"ckpt-check: save (\d+) (seq -?\d+ size \d+ hash \w+)", text)
    return out, [h for _, h in sorted(found, key=lambda x: int(x[0]))], slot, text, s.log.name


def fired(text):
    m = re.search(r'"0092": \{"on": (\w+), "fired": (\d+), "skipped": (\{[^}]*\})', text)
    return (m[1], int(m[2]), m[3]) if m else ("?", 0, "{}")


def compare(args, race):
    env = {"LLAMA_PASCAL_REPORT": "1"}
    on = requests(args, {**env, "LLAMA_CKPT_CHECK": "40", **({"GGML_CUDA_STATE_READ_NOWAIT": "1"} if race else {})})
    off = requests(args, {**env, "LLAMA_CKPT_CHECK": "1", "LLAMA_PASCAL_OFF": ",".join(filter(None, [os.environ.get("LLAMA_PASCAL_OFF"), "0092"]))})
    n_on = fired(on[3])
    bad = [i for i, (x, y) in enumerate(zip(on[1], off[1])) if x != y]
    print(f"0092: {n_on[1]} background saves, fallbacks {n_on[2]}")  # noqa: NP100
    print(f"saved states: {len(on[1])} on, {len(off[1])} off, {len(bad)} differ" + (f" (first: save {bad[0]})" if bad else ""))  # noqa: NP100
    print(f"answers: {'same' if on[0] == off[0] else 'DIFFERENT'}, slot file: {'same' if on[2] == off[2] else 'DIFFERENT'}")  # noqa: NP100
    print(f"logs: {on[4]} {off[4]}")  # noqa: NP100
    if n_on[1] == 0 or not on[1]:
        print("0092 did not run, nothing was checked")  # noqa: NP100
        return False
    same = len(on[1]) == len(off[1]) and not bad and on[0] == off[0] and on[2] == off[2]
    return not same if race else same


def speed(args):
    ms = {"off": [], "on": []}
    prompt = tokens(random.Random(9), args.tokens)
    for r in range(args.rounds):
        for name in (("off", "on") if r % 2 == 0 else ("on", "off")):
            env = {} if name == "on" else {"LLAMA_PASCAL_OFF": ",".join(filter(None, [os.environ.get("LLAMA_PASCAL_OFF"), "0092"]))}
            with Server(args, env) as s:
                s.complete(prompt[:2000][::-1], 0, 16)   # warm up
                t = s.complete(prompt, 0, 16)["timings"]
            ms[name].append(t["prompt_ms"])
            print(f"round {r + 1} {name:3}: {t['prompt_ms']:.0f} ms for {t['prompt_n']} tokens")  # noqa: NP100
    off, on = statistics.median(ms["off"]), statistics.median(ms["on"])
    print(f"median off {off:.0f} ms, on {on:.0f} ms: {100 * (off - on) / off:+.1f} % (positive = 0092 is faster)")  # noqa: NP100
    return on <= off * 1.005


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["check", "race", "speed"])
    ap.add_argument("--server", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokens", type=int)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--port", type=int, default=8137)
    argv = sys.argv[1:]
    cut = argv.index("--") if "--" in argv else len(argv)
    args = ap.parse_args(argv[:cut])
    args.rest = argv[cut + 1:]
    args.tokens = args.tokens or (16400 if args.mode == "speed" else 12000)
    ok = speed(args) if args.mode == "speed" else compare(args, args.mode == "race")
    print("PASS" if ok else "FAIL")  # noqa: NP100
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
