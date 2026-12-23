#!/usr/bin/env python3
# Diff two GGML_CUDA_DISPATCH_TRACE logs (stderr of two runs, e.g. default vs a switch that should not change output).
# Nodes are matched by (op, name) in graph order; the first nodes whose dispatch differs are the suspects.
import argparse
import difflib
import re
import sys

DT = re.compile(r"\bDT dev=(\d+) ev=(\d+) i=(\d+) op=(.*?) name=(.*?) act=(\S+) n=(\d+) type=(\S+) ne=(\S+) off=(-?\d+) al=(\d+) inpl=(\d)")
AR = re.compile(r"\bDT-AR (.*)$")


def load(path):
    graphs = {}
    ars = []
    with open(path, errors="replace") as f:
        for line in f:
            m = DT.search(line)
            if m:
                dev, ev = int(m.group(1)), int(m.group(2))
                graphs.setdefault((dev, ev), []).append({
                    "i": int(m.group(3)), "op": m.group(4), "name": m.group(5), "act": m.group(6),
                    "n": int(m.group(7)), "type": m.group(8), "ne": m.group(9), "off": int(m.group(10)),
                    "al": int(m.group(11)), "inpl": int(m.group(12)),
                })
                continue
            m = AR.search(line)
            if m:
                ars.append(re.sub(r" al[01]=\d+", "", m.group(1)))
    return graphs, ars


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--max", type=int, default=20, help="differences to print per graph")
    ap.add_argument("--fields", default="act,n,inpl,type,ne", help="node fields compared (off/al are layout only)")
    args = ap.parse_args()
    fields = [f for f in args.fields.split(",") if f]

    ga, ara = load(args.a)
    gb, arb = load(args.b)
    if not ga or not gb:
        sys.stdout.write(("FAIL: no DT lines (was GGML_CUDA_DISPATCH_TRACE set?)") + "\n")
        return 2

    total = 0
    for key in sorted(set(ga) ^ set(gb)):
        total += 1
        sys.stdout.write("dev=%d ev=%d graph only in %s\n" % (*key, "A" if key in ga else "B"))
    for key in sorted(set(ga) & set(gb)):
        na, nb = ga[key], gb[key]
        ka = [(x["op"], x["name"]) for x in na]
        kb = [(x["op"], x["name"]) for x in nb]
        sm = difflib.SequenceMatcher(a=ka, b=kb, autojunk=False)
        shown = 0
        only = []
        for tag, a0, a1, b0, b1 in sm.get_opcodes():
            if tag != "equal":
                only.append((tag, ka[a0:a1], kb[b0:b1]))
                continue
            for x, y in zip(na[a0:a1], nb[b0:b1]):
                diff = [f for f in fields if x[f] != y[f]]
                if not diff:
                    continue
                total += 1
                if shown < args.max:
                    sys.stdout.write(("dev=%d ev=%d  %s %s:" % (key[0], key[1], x["op"], x["name"])) + "\n")
                    for f in diff + [f for f in ("off", "al") if f not in diff]:
                        sys.stdout.write(("    %-5s A=%s  B=%s" % (f, x[f], y[f])) + "\n")
                    shown += 1
        if only:
            total += len(only)
            sys.stdout.write(("dev=%d ev=%d  nodes present in one run only:" % key) + "\n")
            for tag, xa, xb in only[:args.max]:
                sys.stdout.write(("    %s A=%s B=%s" % (tag, xa[:4], xb[:4])) + "\n")
    if ara != arb:
        sm = difflib.SequenceMatcher(a=ara, b=arb, autojunk=False)
        for tag, a0, a1, b0, b1 in sm.get_opcodes():
            if tag != "equal":
                total += 1
                sys.stdout.write(("all-reduce %s: A=%s B=%s" % (tag, ara[a0:a1][:3], arb[b0:b1][:3])) + "\n")
                break
    sys.stdout.write(("RESULT: %s (%d dispatch differences)" % ("SAME" if total == 0 else "DIFFERENT", total)) + "\n")
    return 0 if total == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
