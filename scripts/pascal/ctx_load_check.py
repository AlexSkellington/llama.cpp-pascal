#!/usr/bin/env python3
"""Context set-up while the weights are read (Alex_C_T, 0215, LLAMA_DIRECT_LOAD_CTX=1): correctness and start time.

  python3 scripts/pascal/ctx_load_check.py --server BIN --model GGUF [--runs 2] [-- server args]

Starts the server with LLAMA_DIRECT_LOAD=1 and the switch off and on. The first start stores the kv-plan, so the others can reuse
it. PASS needs:
  - the same LLAMA_LOAD_HASH value (first pair only, the hash itself takes a while)
  - the same context size and the same answer, temperature 0, in every start
  - with the switch on, the context set up before the weights were in, on every start
  - a context that is far too large ends the server with an error line, not with a crash
It prints the median time until the server is ready, off and on; that is for you to judge. Give -sm tensor and the other usual
server arguments after "--". The last line is PASS or FAIL (exit code 0 or 1).
"""
import argparse
import json
import re
import statistics
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ckpt_check import Server  # noqa: E402

PROMPT = "The three things to know about loading a large file from disk are"


class Timed(Server):
    def __enter__(self):
        t0 = time.time()
        while time.time() - t0 < 900:
            if self.proc.poll() is not None:
                sys.exit(f"FAIL: the server ended while loading, see {self.log.name}")
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2)
                self.ready = time.time() - t0
                return self
            except OSError:
                time.sleep(0.05)
        self.proc.kill()
        sys.exit(f"FAIL: the server did not start, see {self.log.name}")


def env_of(on, hashed=False):
    return {"LLAMA_DIRECT_LOAD": "1", "LLAMA_DIRECT_LOAD_CTX": str(int(on)), "LLAMA_LOAD_HASH": str(int(hashed)), "LLAMA_ARG_LOG_VERBOSITY": "4"}


def start(args, on, hashed=False):
    with Timed(args, env_of(on, hashed)) as s:
        with urllib.request.urlopen(f"http://127.0.0.1:{s.port}/props", timeout=60) as r:
            n_ctx = json.load(r)["default_generation_settings"]["n_ctx"]
        res = s.post("/completion", {"prompt": PROMPT, "n_predict": 64, "temperature": 0, "ignore_eos": True, "return_tokens": True})["tokens"]
        ready = s.ready
    log = s.text()
    early = re.search(r"the weights are in, ([\d.]+) s after the context set-up", log)
    plan = re.findall(r"kv-plan cache: (\w+)", log)
    r = {"on": on, "hash": re.findall(r"load hash (\w+) over ([1-9]\d*) tensors", log)[:1], "n_ctx": (n_ctx, re.findall(r"llama_context: n_ctx +=\s+(\d+)", log)[-1:]),
         "tokens": res, "early": float(early[1]) if early else 0.0, "ready": ready, "log": s.log.name}
    print(f"{'on ' if on else 'off'}: ready after {ready:.1f} s, context {n_ctx}, kv-plan {plan[0] if plan else 'none'}"  # noqa: NP100
          + (f", weights in {r['early']:.1f} s after the context" if on else "") + f", log {r['log']}")
    return r


def too_large(args, cells):
    """the context cannot be made while the weights are read: an error, not a crash"""
    s = Server(args, env_of(True), ("-c", str(cells)))   # the last -c counts
    end = time.time() + 900
    while s.proc.poll() is None and time.time() < end:
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{s.port}/health", timeout=2)
            s.proc.terminate()
            print(f"context of {cells} cells: it fits, so this says nothing; log {s.log.name}")  # noqa: NP100
            s.proc.wait(120)
            return True
        except OSError:
            time.sleep(0.5)
    code = s.proc.poll()
    s.proc.kill()
    ok = code is not None and code > 0 and "exiting due to model loading error" in s.text()
    print(f"context of {cells} cells, too large: exit code {code}, {'ok' if ok else 'FAILED'}, log {s.log.name}")  # noqa: NP100
    return ok


def main():
    argv = sys.argv[1:]
    cut = argv.index("--") if "--" in argv else len(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--runs", type=int, default=2, help="timed starts with the switch off, and as many with it on")
    ap.add_argument("--port", type=int, default=18099)
    args = ap.parse_args(argv[:cut])
    args.rest = argv[cut + 1:]
    off, on = start(args, False, True), start(args, True, True)
    timed = [start(args, x) for i in range(args.runs) for x in ((False, True) if i % 2 == 0 else (True, False))]
    every = [off, on, *timed]
    tests = {
        "same weights": off["hash"] == on["hash"] and len(on["hash"]) == 1,
        "same context size": all(r["n_ctx"] == off["n_ctx"] for r in every),
        "same answer": len(off["tokens"]) > 0 and all(r["tokens"] == off["tokens"] for r in every),
        "context before the weights": all(r["early"] > 0 for r in every if r["on"]),
        "clean stop": too_large(args, 32 * int(off["n_ctx"][1][0])),
    }
    med = [statistics.median(r["ready"] for r in timed if r["on"] == x) for x in (False, True)] if timed else [0, 0]
    print(f"ready after (median of {args.runs}): off {med[0]:.1f} s, on {med[1]:.1f} s")  # noqa: NP100
    print(", ".join(k + (" ok" if v else " FAILED") for k, v in tests.items()))  # noqa: NP100
    print("PASS" if all(tests.values()) else "FAIL")  # noqa: NP100
    return 0 if all(tests.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
