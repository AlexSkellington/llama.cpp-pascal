#!/usr/bin/env python3
"""Replay fixed prompts or the concurrent cancellation case on a disposable test server."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import time
import urllib.request


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:18081")
    p.add_argument("--model", required=True)
    p.add_argument("--corpus", type=Path, required=True)
    p.add_argument("--depths", nargs="+", type=int, default=[4096, 32768])
    p.add_argument("--predict", type=int, default=96)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--pool", action="store_true")
    p.add_argument("--log", type=Path, help="Fresh isolated server log for the small-prompt swap assertion")
    args = p.parse_args()

    def request(path, **params):
        data = json.dumps(dict(model=args.model, **params)).encode()
        req = urllib.request.Request(args.url.rstrip("/") + "/" + path, data,
                                     headers={"Content-Type": "application/json"})
        return urllib.request.urlopen(req, timeout=640)

    def tokens(text):
        with request("tokenize", content=text) as resp:
            return json.load(resp)["tokens"]

    def complete(prompt, seed, n):
        with request("completion", prompt=prompt, n_predict=n, seed=seed, temperature=0.0, top_k=20,
                     top_p=0.95, min_p=0, presence_penalty=1.5, samplers="kedsypmxt",
                     cache_prompt=True, ignore_eos=True) as resp:
            return json.load(resp)

    def stream(prompt):
        times = []
        # The unlimited request is important. Cancel each stream after 64 content events.
        with request("completion", prompt=prompt, stream=True, n_predict=-1, temperature=0.0,
                     ignore_eos=True, cache_prompt=False) as resp:
            for line in resp:
                if line.startswith(b"data: ") and b"[DONE]" not in line and json.loads(line[6:]).get("content"):
                    times.append(time.monotonic())
                    if len(times) == 64:
                        break
        if len(times) != 64:
            raise RuntimeError("stream ended early")
        return times

    corpus = args.corpus.read_text(errors="replace")
    complete("Warm up.", 1, 8)
    for d in args.depths:
        prompt = tokens("Document " + str(d) + "\n" + corpus[:d * 6])[:d - 12]
        prompt += tokens("\nSummarize this article in detail.")
        if abs(d - len(prompt)) > 16:
            raise ValueError("corpus too short for selected depth")
        for rep in range(args.repeats):
            r = complete(prompt, 42 + rep, args.predict)
            row = dict(depth=d, count=len(prompt), rep=rep, timings=r["timings"],
                       output=hashlib.sha256(r["content"].encode()).hexdigest()[:16])
            sys.stdout.write(json.dumps(row) + "\n")
            sys.stdout.flush()

    if args.pool:
        offset = args.log.stat().st_size if args.log else 0
        with ThreadPoolExecutor(2) as workers:
            x, y = workers.map(stream, ["Explain chemistry", "Explain gravity"])
        overlap = min(x[-1], y[-1]) - max(x[0], y[0])
        sys.stdout.write(json.dumps(dict(overlap_seconds=overlap)) + "\n")
        time.sleep(1)
        complete("Post cancel.", 1, 8)
        if overlap <= 0:
            raise RuntimeError("did not exercise overlapping clients")
        if args.log:
            with args.log.open("rb") as log:
                log.seek(offset)
                if b"kv-pool: swapped out request" in log.read():
                    raise RuntimeError("short concurrent requests triggered a KV swap")


if __name__ == "__main__":
    main()
