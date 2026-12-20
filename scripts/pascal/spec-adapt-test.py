#!/usr/bin/env python3
"""Run-only GPU check of the adaptive MTP draft length rules (--spec-draft-n-adapt, --spec-draft-n-adapt-goodput).

Uses the Server helper of scripts/pascal/pascal-qwen-shapes-test.py (same lab rules: test port only, OUT/logs per run).

Required environment:
  OUT               results dir (created)
  SERVER_BIN        bin dir of the branch build (llama-server)
  SERVER_ARGS_FILE  your copy of the production Qwen4 child command line (never a file under /etc/llamacpp)
Optional:
  PROD_ENV          production switches as "K=V K=V" (LLAMA_ARG_SPEC_DRAFT_* keys are dropped, the arms set them)
  SPEC_FIXED        fixed draft lengths to measure (default 2,3,4,5)
  SPEC_MIN, SPEC_MAX   bounds of the adaptive arms (default 2, 5)
  SPEC_TOKENS       tokens per request (default 384)
  SPEC_TEMPS        temperatures (default 0,1.0); only temperature 0 is checked for identical output
  SPEC_PORT         test port (default 8104)
  SPEC_CTX          context size for every arm in place of the file's (shorter loads; default: the file's)
  DRY_RUN=1         no server is started (checks the script only)

Arms, one server load each, in this order: nospec, fixed L for each L in SPEC_FIXED, rate, goodput, goodput, rate.
The SERVER_ARGS_FILE draft length flags are dropped; each arm sets its own.
  nospec:  --spec-type none
  fixed L: --spec-draft-n-max L
  rate:    --spec-draft-n-adapt --spec-draft-n-adapt-min SPEC_MIN --spec-draft-n-max SPEC_MAX (the existing rule)
  goodput: --spec-draft-n-adapt-goodput --spec-draft-n-adapt-min SPEC_MIN --spec-draft-n-max SPEC_MAX
Each server answers the same requests: three text kinds (prose, code, copy) x SPEC_TEMPS, one warm-up first.
A last load, goodput_trace, runs the goodput rule with LLAMA_SPEC_N_ADAPT_TRACE=1 (one log line per verified draft) on
the three kinds plus a mixed request (prose, then a copied paragraph) at temperature 0, and writes the length of every
draft to spec_adapt_trace.csv.

Output: spec_adapt.csv (one row per arm, kind, temperature), spec_adapt_trace.csv (one row per draft of the trace
load), spec_adapt_verdict.csv (the pass rules in the plan).
"""

import importlib.util
import os
import re
import shlex
import sys
import time
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("qps", os.path.join(HERE, "pascal-qwen-shapes-test.py"))
assert _spec is not None and _spec.loader is not None
qps = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(qps)

PORT = int(os.environ.get("SPEC_PORT", "8104"))
FIXED = [int(x) for x in os.environ.get("SPEC_FIXED", "2,3,4,5").split(",") if x]
N_MIN = int(os.environ.get("SPEC_MIN", "2"))
N_MAX = int(os.environ.get("SPEC_MAX", "5"))
TOKENS = int(os.environ.get("SPEC_TOKENS", "384"))
TEMPS = [float(x) for x in os.environ.get("SPEC_TEMPS", "0,1.0").split(",") if x]
CTX = os.environ.get("SPEC_CTX", "")

SPEC_LEN_FLAGS = {"--spec-draft-n-max": 1, "--draft": 1, "--draft-n": 1, "--draft-max": 1, "--spec-draft-n-min": 1,
                  "--draft-min": 1, "--draft-n-min": 1, "--spec-draft-n-adapt": 0, "--spec-draft-n-adapt-min": 1,
                  "--spec-draft-n-adapt-streak": 1, "--spec-draft-n-adapt-goodput": 0}

PROSE = ("The old lighthouse keeper had not spoken to anyone in three weeks when the storm finally reached the island. "
         "He wrote in his journal every evening, and that night he began:\n\n")
CODE = ("# Python 3\n# A small LRU cache with a maximum size, a time-to-live per entry and hit/miss counters,\n"
        "# with docstrings and type hints, followed by unit tests.\n\nfrom __future__ import annotations\n\n")


def copy_prompt():
    """A paragraph of the fixed text and the request to write it out again with one word changed (an edit: the
    draft can copy most of it, as in a code or document edit)."""
    text = open(qps.TEXT, errors="replace").read()
    para = max((p for p in text.split("\n\n")[:400] if 800 < len(p) < 1600), key=len, default=text[:1200])
    return ("Here is a paragraph:\n\n" + para + "\n\nThe same paragraph, written out again in full with the word "
            "\"the\" replaced by \"THE\" everywhere:\n\n")


def arms():
    out = [("nospec", ["--spec-type", "none"])]
    for n in FIXED:
        out.append((f"fixed{n}", ["--spec-draft-n-max", str(n)]))
    rate = ["--spec-draft-n-adapt", "--spec-draft-n-adapt-min", str(N_MIN), "--spec-draft-n-max", str(N_MAX)]
    good = ["--spec-draft-n-adapt-goodput", "--spec-draft-n-adapt-min", str(N_MIN), "--spec-draft-n-max", str(N_MAX)]
    out += [("rate", rate), ("goodput", good), ("goodput", good), ("rate", rate)]  # D A A D
    out += [("goodput_trace", good)]
    return out


def prod_env():
    kv = [x for x in shlex.split(os.environ.get("PROD_ENV", "")) if not x.startswith("LLAMA_ARG_SPEC_DRAFT_")]
    return " ".join(kv)


def mixed_prompt():
    para = copy_prompt().split("\n\n")[1]
    return ("Write two paragraphs about the history of lighthouses. Then write out this paragraph again, word for "
            "word:\n\n" + para + "\n\nFirst paragraph:\n\n")


def trace(kind, log_text):
    """One row per verified draft of this request (LLAMA_SPEC_N_ADAPT_TRACE lines), then the d_dynamic verdict."""
    rounds = [tuple(int(x) for x in m) for m in
              re.findall(r"goodput trace: seq \d+ drafted (\d+) accepted (\d+) next (\d+)", log_text)]
    for i, (drafted, accepted, nxt) in enumerate(rounds):
        qps.write_row("spec_adapt_trace.csv", dict(kind=kind, round=i + 1, drafted=drafted, accepted=accepted, next=nxt))
    lens = [r[0] for r in rounds]
    changes = sum(1 for a, b in zip(lens, lens[1:]) if a != b)
    hist = " ".join(f"{n}={lens.count(n)}" for n in sorted(set(lens)))
    if not lens:
        res = "FAIL: no trace lines (LLAMA_SPEC_N_ADAPT_TRACE not seen)"
    elif kind == "copy":
        first = next((i + 1 for i, n in enumerate(lens) if n >= 4), 0)
        res = (f"PASS: length 4+ from draft {first}" if 0 < first <= 20 else
               f"CHECK: length 4+ {'from draft ' + str(first) if first else 'never'} (expected within 20 drafts)")
    else:
        res = "INFO"
    half = len(lens) // 2
    if kind == "mixed" and lens:
        res += (f" (mean length first half {sum(lens[:half]) / max(half, 1):.2f},"
                f" second half {sum(lens[half:]) / max(len(lens) - half, 1):.2f})")
    qps.write_row("spec_adapt_verdict.csv", dict(check="d_dynamic", arm="goodput_trace", rep=1, kind=kind, temp=0.0,
                                                 result=f"{res}; {len(lens)} drafts, {changes} length changes, {hist}"))


mixed: list[tuple[str, str]] = []


def run_arm(name, extra, base_args, prompts, rep):
    args = qps.strip_args(base_args, SPEC_LEN_FLAGS)
    if CTX:
        args = qps.strip_args(args, {"-c": 1, "--ctx-size": 1}) + ["-c", CTX]
    if name == "nospec":
        args = qps.strip_args(args, {"--spec-type": 1})
    env = prod_env() + (" LLAMA_SPEC_N_ADAPT_TRACE=1" if name == "goodput_trace" else "")
    srv = qps.Server(args + extra, env.strip(), f"spec_adapt_{name}_{rep}", PORT)
    rows: list[dict[str, Any]] = []
    try:
        if not qps.DRY and not srv.ready():
            qps.log(f"STOP: {name} did not load, see {srv.logf}")
            return rows, False
        log_text = srv.text()
        if name == "goodput" and not qps.DRY and "goodput rule" not in log_text:
            qps.log(f"FAIL: {name}: no 'goodput rule' line in {srv.logf}")
        srv.post("/completion", dict(prompt=PROSE, n_predict=32, temperature=0, cache_prompt=False))  # warm-up
        for kind, prompt in prompts + (mixed if name == "goodput_trace" else []):
            for temp in (TEMPS if name != "goodput_trace" else [0.0]):
                n0 = len(srv.text()) if not qps.DRY else 0
                t0 = time.time()
                st, j = srv.post("/completion", dict(prompt=prompt, n_predict=TOKENS, temperature=temp, seed=1234,
                                                     cache_prompt=False, ignore_eos=True))
                wall = time.time() - t0
                ok = st == 200 and isinstance(j, dict)
                tim = j.get("timings", {}) if ok else {}
                hist = ""
                for _ in range(10 if not qps.DRY else 0):  # the slot prints its draft lengths as it is released
                    m = re.findall(r"draft n: ([0-9= ]+)", srv.text()[n0:])
                    if m:
                        hist = m[-1].strip()
                        break
                    time.sleep(0.5)
                dn, da = tim.get("draft_n", 0), tim.get("draft_n_accepted", 0)
                if name == "goodput_trace":
                    trace(kind, srv.text()[n0:] if not qps.DRY else "")
                rows.append(dict(arm=name, rep=rep, kind=kind, temp=temp, status=st,
                                 tok_s=round(tim.get("predicted_per_second", 0.0), 2), wall_s=round(wall, 2),
                                 draft_n=dn, draft_accepted=da, accept=round(da / dn, 4) if dn else "",
                                 draft_lengths=hist, content=(j.get("content", "") if ok else "")))
        return rows, True
    finally:
        srv.stop()


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return -1 if len(a) == len(b) else min(len(a), len(b))


def main():
    if not qps.OUT:
        sys.exit("STOP: set OUT")
    os.makedirs(qps.OUT, exist_ok=True)
    qps.make_text()
    base_args = qps.args_from_file("SERVER_ARGS_FILE")
    prompts = [("prose", PROSE), ("code", CODE), ("copy", copy_prompt())]
    mixed.append(("mixed", mixed_prompt()))
    qps.log(f"=== spec_adapt {time.strftime('%Y-%m-%d %H:%M:%S')} fixed {FIXED} adaptive {N_MIN}..{N_MAX} temps {TEMPS}")
    qps.step_idle()
    allrows: list[dict[str, Any]] = []
    seen: dict[str, int] = {}
    for name, extra in arms():
        seen[name] = seen.get(name, 0) + 1
        rows, ok = run_arm(name, extra, base_args, prompts, seen[name])
        for r in rows:
            qps.write_row("spec_adapt.csv", {k: v for k, v in r.items() if k != "content"})
        allrows += rows
        if not ok:
            return 1

    def get(arm, kind, temp, rep=None):
        return [r for r in allrows
                if r["arm"] == arm and r["kind"] == kind and r["temp"] == temp
                and (rep is None or r["rep"] == rep) and r["status"] == 200]

    for kind, _ in prompts:
        # a: greedy output identical to no speculation
        ref = get("nospec", kind, 0.0)
        fixed_diff = []
        for n in FIXED:
            f = get(f"fixed{n}", kind, 0.0)
            if ref and f and f[0]["content"] != ref[0]["content"]:
                fixed_diff.append(n)
        for arm in ("rate", "goodput"):
            for r in get(arm, kind, 0.0):
                d = first_diff(r["content"], ref[0]["content"]) if ref else -2
                if d == -1:
                    res = "PASS"
                elif fixed_diff:
                    res = f"DIFFERS at char {d} (fixed {fixed_diff} differ too: verify width numerics)"
                else:
                    res = f"DIFFERS at char {d} (no fixed length differs: report)"
                qps.write_row("spec_adapt_verdict.csv", dict(check="a_identical", arm=arm, rep=r["rep"], kind=kind,
                                                             temp=0.0, result=res))
        for temp in TEMPS:
            fixed_rows: list[list[dict[str, Any]]] = [get(f"fixed{n}", kind, temp) for n in FIXED]
            best = max(fixed_rows, key=lambda x: x[0]["tok_s"] if x else 0, default=[])
            g = get("goodput", kind, temp)
            rt = get("rate", kind, temp)
            if best and g:
                gm = sum(x["tok_s"] for x in g) / len(g)
                pct = 100.0 * (gm / best[0]["tok_s"] - 1.0)
                # b: the goodput rule is within 3 % of the best fixed length of this text kind
                qps.write_row("spec_adapt_verdict.csv", dict(
                    check="b_vs_best_fixed", arm="goodput", rep="mean", kind=kind, temp=temp,
                    result=f"{'PASS' if pct >= -3.0 else 'FAIL'} {pct:+.1f}% vs {best[0]['arm']} "
                           f"({best[0]['tok_s']} tok/s)"))
            if len(g) == 2 and len(rt) == 2:
                # c: goodput vs rate in the order rate goodput goodput rate (D A A D), Alex's > 1 % in both pairs rule
                v, res = qps.pct_pairs([rt[0]["tok_s"], rt[1]["tok_s"]], [g[0]["tok_s"], g[1]["tok_s"]])
                qps.write_row("spec_adapt_verdict.csv", dict(check="c_goodput_vs_rate", arm="goodput", rep="pairs",
                                                             kind=kind, temp=temp,
                                                             result=res + " pairs " + " ".join("%+.1f%%" % x for x in v)))
    qps.log(f"spec_adapt: results in {os.path.join(qps.OUT, 'spec_adapt.csv')} and spec_adapt_verdict.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
