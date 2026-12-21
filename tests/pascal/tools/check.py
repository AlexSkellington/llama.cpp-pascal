#!/usr/bin/env python3
"""Compile the actual packing and conversion kernels without instantiating every FA tile."""
import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def section(text, first, stop):
    if text.count(first) != 1:
        raise RuntimeError("kernel boundary changed: " + first)
    start = text.index(first)
    return text[start:text.index(stop, start)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nvcc", default="nvcc")
    parser.add_argument("--limit", type=int, help="maximum rows (pair) or blocks (wide)")
    parser.add_argument("--check", choices=["memcheck", "racecheck"])
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    root = here.parents[2]
    cuda = root / "ggml/src/ggml-cuda"
    tile = (cuda / "pascal/fattn/fattn-tile-lpt.cuh").read_text()  # the lp111 kernels moved there in D5
    convert = (cuda / "convert.cu").read_text()
    kernels = {
        "pair": (section(tile, "// local patch 0111: low-bit KV on", "// any supported type ->")
                 + section(tile, "// local patch 0111: 0073's K8T", "static bool lp111_try_pair") + "\n#endif\n"),
        "wide": section(convert, "// Adapted from Strata wide8", "template<typename dst_t>\nstatic __global__ void dequantize_block_mxfp4"),
    }
    with TemporaryDirectory() as tmp:
        for name, body in kernels.items():
            (Path(tmp) / (name + ".inc")).write_text(body)
            exe = str(Path(tmp) / name)
            subprocess.run([args.nvcc, "-I" + tmp, "-I" + str(cuda), "-Iggml/include", "-Iggml/src",
                            "-Iinclude", "-arch=sm_61", "--use_fast_math", "-std=c++17",
                            "--extended-lambda", "-O3", "-Xptxas=-v", str(root / "tests/pascal" / {"pair": "fattn", "wide": "mmq"}[name] / (name + ".cu")),
                            "-o", exe], cwd=root, check=True)
            cmd = ["compute-sanitizer", "--tool", args.check, "--error-exitcode", "3"] if args.check else []
            subprocess.run(cmd + [exe] + ([str(args.limit)] if args.limit else []), check=True)


if __name__ == "__main__":
    main()
