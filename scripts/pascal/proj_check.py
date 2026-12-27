#!/usr/bin/env python3
"""Projector through the direct disk loader (Alex_C_T, 0215): correctness and page cache check.

  python3 scripts/pascal/proj_check.py --server BIN --model GGUF --mmproj GGUF [--place split|one|both] [--device CUDA1]
                                       [--image FILE] [-- server args]

For each placement of the projector, split over the GPUs of -sm tensor and whole on --device, it starts the server with the usual
loader and with LLAMA_DIRECT_LOAD=1. PASS needs:
  - the same LLAMA_LOAD_HASH values, for the model and for the projector
  - the same answer to a question about an image, temperature 0
  - every projector tensor read by the direct loader, and the projector split or whole as asked
  - at most 4 MiB of the projector file in the page cache after the load (says nothing about the ARC of ZFS)
Give -sm tensor and the other usual server arguments after "--". The last line is PASS or FAIL (exit code 0 or 1).
"""
import argparse
import base64
import ctypes
import json
import mmap
import os
import re
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ckpt_check import Server  # noqa: E402

LIMIT = 4 << 20


def drop(path):
    """the clean pages of one file leave the page cache"""
    fd = os.open(path, os.O_RDONLY)
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    os.close(fd)


def cached(path):
    """bytes of a file in the page cache"""
    size, page = os.path.getsize(path), mmap.PAGESIZE
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
    fd = os.open(path, os.O_RDONLY)
    p = libc.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
    os.close(fd)
    if p in (None, ctypes.c_void_p(-1).value):
        raise OSError(ctypes.get_errno(), "mmap")
    seen = (ctypes.c_ubyte * ((size + page - 1) // page))()
    bad = libc.mincore(ctypes.c_void_p(p), ctypes.c_size_t(size), seen)
    libc.munmap(ctypes.c_void_p(p), ctypes.c_size_t(size))
    if bad:
        raise OSError(ctypes.get_errno(), "mincore")
    return sum(b & 1 for b in seen) * page


def marker(s):
    with urllib.request.urlopen(f"http://127.0.0.1:{s.port}/props", timeout=60) as r:
        return json.load(r).get("media_marker", "<__media__>")


def run(args, extra, direct):
    drop(args.mmproj)
    env = {"LLAMA_LOAD_HASH": "1", "LLAMA_DIRECT_LOAD": "1" if direct else "0", "LLAMA_ARG_LOG_VERBOSITY": "4"}
    with Server(args, env, ("--mmproj", args.mmproj, *extra)) as s:
        in_cache = cached(args.mmproj)
        image = base64.b64encode(Path(args.image).read_bytes()).decode()
        text = f"{marker(s)}\nWhat is in this picture?"
        res = s.post("/completion", {"prompt": {"prompt_string": text, "multimodal_data": [image]}, "n_predict": 48, "temperature": 0,
                                     "ignore_eos": True, "return_tokens": True})
    log = s.text()
    return {"hash": sorted(set(re.findall(r"load hash (\w+) over ([1-9]\d*) tensors", log))), "tokens": res["tokens"], "cache": in_cache,
            "read": re.findall(r"direct load: (\d+) of (\d+) projector tensors", log), "split": "projector tensor split over" in log, "log": s.log.name}


def check(args, place):
    extra = () if place == "split" else ("--mmproj-device", args.device)
    usual, direct = run(args, extra, False), run(args, extra, True)
    tests = {
        "same hashes": usual["hash"] == direct["hash"] and len(direct["hash"]) >= 2,
        "same answer": usual["tokens"] == direct["tokens"] and len(direct["tokens"]) > 0,
        "straight from disk": bool(direct["read"]) and all(a == b != "0" for a, b in direct["read"]),
        "placement": usual["split"] == direct["split"] == (place == "split"),
        "page cache": direct["cache"] <= LIMIT,
    }
    print(f"{place}: {', '.join(k + (' ok' if v else ' FAILED') for k, v in tests.items())}")  # noqa: NP100
    print(f"{place}: projector in the page cache: usual {usual['cache'] / 2**20:.1f} MiB, direct {direct['cache'] / 2**20:.1f} MiB")  # noqa: NP100
    print(f"{place}: logs {usual['log']} {direct['log']}")  # noqa: NP100
    return all(tests.values())


def main():
    argv = sys.argv[1:]
    cut = argv.index("--") if "--" in argv else len(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--mmproj", required=True)
    ap.add_argument("--place", choices=("split", "one", "both"), default="both")
    ap.add_argument("--device", default="CUDA1", help="the GPU for the whole projector; not the first one of -sm tensor")
    ap.add_argument("--image", default=str(Path(__file__).resolve().parents[2] / "tools/mtmd/test-1.jpeg"))
    ap.add_argument("--port", type=int, default=18099)
    args = ap.parse_args(argv[:cut])
    args.rest = argv[cut + 1:]
    ok = [check(args, p) for p in (("split", "one") if args.place == "both" else (args.place,))]
    print("PASS" if all(ok) else "FAIL")  # noqa: NP100
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
