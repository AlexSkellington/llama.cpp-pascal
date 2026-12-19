#!/usr/bin/env python3
"""Replay fixed prompts or the concurrent cancellation case on a disposable test server."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import struct
import sys
import time
import urllib.request
import zlib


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
    p.add_argument("--long-images", type=int, default=0, metavar="TEXT_TOKENS")
    args = p.parse_args()

    def request(path, **params):
        data = json.dumps(dict(model=args.model, **params)).encode()
        req = urllib.request.Request(args.url.rstrip("/") + "/" + path, data,
                                     headers={"Content-Type": "application/json"})
        return urllib.request.urlopen(req, timeout=2400)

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

    if args.long_images:
        # Synthetic PNGs keep the test reproducible without storing large inputs.
        def image(rgb, w, h):
            def chunk(k, v):
                return struct.pack(">I", len(v)) + k + v + struct.pack(">I", zlib.crc32(k + v) & 0xffffffff)

            raw = (b"\x00" + bytes(rgb) * w) * h
            header = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
            png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
            url = "data:image/png;base64," + base64.b64encode(png).decode()
            return dict(type="image_url", image_url=dict(url=url))

        raw = tokens(corpus)
        if not raw or args.long_images < 1:
            raise ValueError("need a nonempty corpus and positive image test depth")
        prefix = (raw * (1 + args.long_images // len(raw)))[:args.long_images]
        with request("detokenize", tokens=prefix) as resp:
            doc = json.load(resp)["content"]
        parts = [
            dict(type="text", text="Ignore the following background and answer the final question.\n" + doc + "\nEnd of background.\n"),
            image((0, 0, 230), 4032, 3024),
            image((230, 0, 0), 3024, 4032),
            image((255, 230, 0), 1920, 1080),
            image((0, 190, 0), 2048, 1536),
            dict(type="text", text="Name the four solid colors in order. Respond only with four English color names separated by commas."),
        ]
        messages = [dict(role="user", content=parts)]
        for turn in range(2):
            start = time.monotonic()
            with request("v1/chat/completions", messages=messages, temperature=0, max_tokens=72, cache_prompt=True,
                         chat_template_kwargs=dict(reasoning_effort="off", enable_thinking=False)) as resp:
                result = json.load(resp)
            answer = result["choices"][0]["message"]["content"]
            usage = result["usage"]
            ok = re.search(r"blue.*red.*yellow.*green", answer, re.I | re.S) is not None
            row = dict(turn=turn, elapsed=time.monotonic() - start, correct=ok, usage=usage)
            sys.stdout.write(json.dumps(row) + "\n")
            sys.stdout.flush()
            if not ok or usage["prompt_tokens"] < args.long_images:
                raise RuntimeError("image answer or minimum context check failed")
            messages.extend([dict(role="assistant", content=answer),
                             dict(role="user", content="Repeat the four colors in the same order.")])
        if complete("Check server health.", 1, 8)["timings"]["predicted_n"] != 8:
            raise RuntimeError("post-image text completion failed")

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
