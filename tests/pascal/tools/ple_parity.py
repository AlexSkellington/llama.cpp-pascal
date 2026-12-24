#!/usr/bin/env python3
"""Run an opt-in PLE control against the same two-GPU probe."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys


def check_log(log, enabled):
    devices = set(re.findall(r"CUDA(\d+): mapped GET_ROWS dispatched for per_layer_token_embd\.weight", log))
    expected = {"0", "1"} if enabled else set()
    if devices != expected:
        raise ValueError(f"expected mapped GET_ROWS on {sorted(expected)}, saw {sorted(devices)}")
    rows = [tuple(map(int, x)) for x in re.findall(r"probe width=(\d+) rows=(\d+) nv=(\d+) pass", log)]
    widths = [512] + [1, 2, 3, 4, 8] * 2
    if [w for w, _, _ in rows] != widths or any(n != (1 if w == 512 else w) for w, n, _ in rows):
        raise ValueError("missing or unexpected logit groups")
    if len({v for _, _, v in rows}) != 1 or rows[0][2] <= 0:
        raise ValueError("invalid vocabulary dimensions")
    return rows


def probe(binary, model, enabled):
    env = dict(os.environ, LLAMA_PLE_UVA=str(int(enabled)), LLAMA_QWEN4_PLE_UVA="0",
               GGML_CUDA_PLE_TENSOR_GATHER=str(int(enabled)))
    result = subprocess.run([binary, model], env=env, capture_output=True, timeout=300)
    log = result.stderr.decode(errors="replace")
    if result.returncode:
        raise RuntimeError(log[-2000:])
    groups = check_log(log, enabled)
    if len(result.stdout) != sum(4 * n * v for _, n, v in groups):
        raise ValueError("short or contaminated logit output")
    return groups, result.stdout


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("probe", type=Path, help="compiled ple-probe executable")
    parser.add_argument("model", type=Path, help="Qwen4 GGUF with a Q8_0 per-layer embedding table")
    args = parser.parse_args()
    a = probe(args.probe.resolve(), args.model, False)
    b = probe(args.probe.resolve(), args.model, True)
    if a != b:
        raise SystemExit("mapped PLE changed the output")
    sys.stdout.write(json.dumps({"groups": a[0], "sha256": hashlib.sha256(a[1]).hexdigest()}) + "\n")


if __name__ == "__main__":
    main()
