#!/usr/bin/env python3
# Measure prefill speed per ubatch and KV depth with llama-bench and write a LLAMA_UB_SPEED_TABLE file.
# Run once per model and GPU set. Each run writes one section keyed "<model>|<gpus>" (model = the GGUF general.name, or
# the file name when it has none) and replaces only that section; sections of other models and GPU sets are kept.
#
#   python3 ub_calibrate.py --bench build/bin/llama-bench --model M.gguf --out ub-speed.txt -- -sm tensor -fa 1
#   LLAMA_UB_SPEED_TABLE=ub-speed.txt llama-server ...
import argparse
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def norm_model(name):
    """The same rule as llama_ub_profile_model() in src/llama-ub-profile.h: whitespace and '|' become '_'."""
    return re.sub(r"[|\s]", "_", name)


def model_key(path, override=""):
    """The model part of the table key: --model-name, else the GGUF general.name, else the file name."""
    if override:
        return norm_model(override)
    name = ""
    try:
        sys.path.insert(0, os.path.join(HERE, "..", "..", "gguf-py"))
        from gguf import GGUFReader  # noqa: E402
        field = GGUFReader(path).get_field("general.name")
        name = str(field.contents()) if field is not None else ""
    except Exception as error:  # noqa: BLE001
        raise ValueError("cannot read general.name from %s (%s); give --model-name" % (path, error))
    if not name or name == "n/a":
        name = os.path.basename(path)
    return norm_model(name)


def section_order(key):
    """Write order = match order (the first matching key wins): named models before '*|...', more GPUs first, '*' last."""
    if key == "*":
        return (2, 0)
    model, _, gpus = key.partition("|")
    return (1 if model == "*" else 0, -len(gpus.split("+")))


def merge_table(old_lines, key, new_lines):
    """old_lines with the section of key replaced by new_lines, sections sorted by section_order."""
    kept = []
    for line in old_lines:
        tok = line.split()
        if tok and not line.startswith("#") and tok[0] == key:
            continue
        if line.startswith("# " + key + "  "):
            continue
        kept.append(line.rstrip("\n"))
    sections = {}
    order = []
    for line in kept + new_lines:
        tok = line.split()
        k = tok[1] if line.startswith("# ") and len(tok) > 1 else (tok[0] if tok else None)
        if k is None:
            continue
        if k not in sections:
            sections[k] = []
            order.append(k)
        sections[k].append(line)
    order.sort(key=section_order)
    return [line for k in order for line in sections[k]]


def parse_rows(text):
    text = text.strip()
    if not text:
        return []
    if text.startswith("["):
        return json.loads(text)
    return [json.loads(line) for line in text.splitlines() if line.strip().startswith("{")]


def gpu_key(rows, override=""):
    # gpu_info lists visible devices, including those excluded with --device.
    # Benchmark repetitions repeat the complete inventory, including duplicates.
    inventories = set()
    for r in rows:
        names = tuple(n.strip().replace(" ", "_") for n in str(r.get("gpu_info", "")).split(",") if n.strip())
        inventories.add((r.get("devices", "auto"), names))
    if len(inventories) != 1:
        raise ValueError("expected a single device layout per calibration")
    selection, names = inventories.pop()
    if override:
        return override.replace(" ", "_")
    if selection != "auto" or not names:
        raise ValueError("use --gpu with one name per selected GPU in device order")
    return "+".join(names)


def choose(rows, tol):
    # depth -> {ubatch: (avg_ts, stddev_ts)}
    by_depth = {}
    for r in rows:
        if int(r.get("n_prompt", 0)) <= 0 or int(r.get("n_gen", 0)) != 0:
            continue
        by_depth.setdefault(int(r["n_depth"]), {})[int(r["n_ubatch"])] = (float(r["avg_ts"]), float(r.get("stddev_ts", 0.0)))
    picks = []
    for d in sorted(by_depth):
        res = by_depth[d]
        best = max(res, key=lambda u: res[u][0])
        largest = max(res)
        # keep the largest ubatch (today's choice) unless a smaller one is clearly faster
        if res[largest][0] >= res[best][0] * (1.0 - tol):
            best = largest
        picks.append((d, best, res))
    return picks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True, help="llama-bench binary")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True, help="table file; sections of other GPU sets are kept")
    ap.add_argument("--ubatch", default="128,256,512,1024,2048")
    ap.add_argument("--depth", default="0,2048,8192,16384,32768,65536")
    ap.add_argument("--prompt", type=int, default=0, help="tokens per test (default: the largest ubatch)")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--tol", type=float, default=0.02, help="a smaller ubatch must be this much faster to be picked")
    ap.add_argument("--gpu", default="", help="GPU part of the key (default: the GPU names llama-bench reports, joined by +)")
    ap.add_argument("--model-name", default="", help="model part of the key (default: the GGUF general.name, else the "
                    "file name; must match what llama-server reads from the same file)")
    ap.add_argument("--json-in", default="", help="reuse a saved llama-bench JSON instead of running it")
    ap.add_argument("extra", nargs=argparse.REMAINDER, help="after --: more llama-bench arguments (-sm, -fa, -ctk ...)")
    args = ap.parse_args()

    ubs = [int(x) for x in args.ubatch.split(",")]
    n_p = args.prompt or max(ubs)
    if args.json_in:
        with open(args.json_in) as f:
            text = f.read()
    else:
        extra = [x for x in args.extra if x != "--"]
        cmd = [args.bench, "-m", args.model, "-p", str(n_p), "-n", "0", "-b", str(max(n_p, max(ubs))),
               "-ub", args.ubatch, "-d", args.depth, "-r", str(args.reps), "-o", "json"] + extra
        env = dict(os.environ)
        env.pop("LLAMA_UB_SPEED_TABLE", None)
        env["LLAMA_UB_ADAPT"] = "0"   # every -ub value is run as given
        sys.stderr.write("running: " + " ".join(cmd) + "\n")
        p = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, text=True)
        if p.returncode != 0:
            sys.stdout.write(("FAIL: llama-bench exit code %d" % p.returncode) + "\n")
            return 1
        text = p.stdout
        with open(args.out + ".bench.json", "w") as f:
            f.write(text)

    rows = parse_rows(text)
    picks = choose(rows, args.tol)
    if not picks:
        sys.stdout.write(("FAIL: no prefill rows in the llama-bench output") + "\n")
        return 1
    try:
        key = model_key(args.model, args.model_name) + "|" + gpu_key(rows, args.gpu)
    except ValueError as error:
        ap.error(str(error))

    lines = ["# %s  model=%s  tokens/test=%d  tol=%.3f" % (key, os.path.basename(args.model), n_p, args.tol)]
    for i, (d, best, res) in enumerate(picks):
        # a row covers KV ends up to halfway to the next measured depth; the last covers the rest
        upto = "any" if i + 1 == len(picks) else str((d + picks[i + 1][0]) // 2 + n_p)
        speeds = " ".join("%d:%.0f" % (u, res[u][0]) for u in sorted(res))
        lines.append("%s %s %d   # depth %d t/s %s" % (key, upto, best, d, speeds))

    # replace only this model's section for this GPU set; keep the others
    old = []
    if os.path.exists(args.out):
        with open(args.out) as f:
            old = f.readlines()
    merged = merge_table(old, key, lines)
    with open(args.out, "w") as f:
        f.write("\n".join(merged) + "\n")
    for line in lines:
        sys.stdout.write((line) + "\n")
    sys.stdout.write(("WROTE %s (%s)" % (args.out, key)) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
