#!/usr/bin/env python3
"""Does a new build change what the models write? Alex_C.T. Python standard library only.

  python3 scripts/pascal/output_check.py --example-config > check.json   # then set the paths in it
  python3 scripts/pascal/output_check.py check.json --out results --check # checks the setup, loads nothing
  python3 scripts/pascal/output_check.py check.json --out results         # the words check, a few minutes per model
  python3 scripts/pascal/output_check.py check.json --out results --steps long     # the long context test, can take hours

It reads the same config file as ab_bench.py (build "a" is the old one, "b" the new one); its own settings are in "output".

  words   Each build answers the same requests, one at a time, on a fresh server: a cold first request, a long prompt, prose,
          code, JSON and a copy-edit, and the images if the model sees. Each kind is written once as in daily use and once with
          the probabilities of the best n_probs words. Text and probabilities must be equal to the last bit. The check stops at
          the first difference and names the word. Then it asks build A again: if A does not repeat its own answer, the
          difference says nothing about B and the result is NO VERDICT.
  long    ctx-kld (built with the tests: cmake --build BUILD --target ctx-kld) reads one long text with 24 hidden numbers. At
          every depth it scores text read in batches, text read word by word and an answer that the model writes there. "runs"
          are BUILD:K/V, the context memory types; "args" takes the types of the model's own arguments, @N ends a run after
          depth N, for a type that does not fit in full. The reference runs first and its probabilities stay on the disk (4
          bytes per word of the vocabulary and scored word) until the model is done. Result: KLD per depth and hidden numbers
          for every run. The same K/V type on both builds must be equal to the last bit, as in the words check.

Not covered: requests at the same time. Their batches depend on timing, so even one build does not repeat itself.

The script starts and stops its own processes only, as ab_bench.py does. Output in --out: summary.md (no paths or host names),
words.jsonl (every answer with its probabilities), long/ (rows of every run), logs/ (these do contain local paths).

Exit code: 0 no difference, 1 a difference, a missed number or a failed run, 2 could not run (setup), 3 no verdict (build A
does not repeat itself).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import shlex
import signal
import statistics
import subprocess
import sys
import time
from typing import Any, NamedTuple

import ab_bench as ab
from ab_bench import RunFailed, Stop, out

OUTPUT: dict[str, Any] = {          # "output" in the config, for all models or in one model
    "drafting": ["off"],            # "on" too: then drafts must repeat, which an adaptive draft length may not do
    "n_predict": 128,               # words per answer
    "n_probs": 20,                  # words with their probabilities at each place
    "first_tokens": 1024,           # prompt of the cold first request
    "prompt_tokens": 8192,          # prompt of the long request
    "images": True,                 # use the images of "vision" if the model sees
    "long": {},
}
LONG: dict[str, Any] = {            # "long" in "output"
    "ctx": 0,                       # context length, 0 = -c of the model's arguments
    "depths": [8192, 32768, 65536, 131072],  # the end of the context is always added
    "reference": "b:f16/f16",
    "runs": ["a:args", "b:args"],
    "args": "",                     # more arguments, for example a smaller -ub so that f16 fits
    "max_kld": None,                # most KLD of the own answers at any depth, for every run
    "text": None,                   # text file; default: files of this repository
    "facts": 24,                    # hidden numbers
    "answer_tokens": 256,           # words that the model writes at each depth
    "timeout_s": 28800,
    "dir": None,                    # where the reference file goes; default: the --out directory
}
EXAMPLE: dict[str, Any] = {
    "port": 8110,
    "gpus": "0,1",
    "builds": ab.EXAMPLE["builds"],
    "output": {"drafting": ["off"], "n_predict": 128},
    "models": [
        {"name": "model-1", "args_file": "/path/to/copy/of/model-1.args",
         "output": {"long": {"ctx": 262144, "runs": ["a:args", "b:args", "b:q8_0/q8_0"]}}},
        {"name": "model-2", "args_file": "/path/to/copy/of/model-2.args",
         "output": {"long": {"ctx": 1048576, "depths": [8192, 65536, 262144, 524288], "reference": "b:f16/f16@524288"}}},
    ],
}
CITIES = ("Bremen Lisbon Oslo Turin Ghent Malmo Porto Basel Krakow Dublin Lyon Graz Bergen Seville Leipzig Zagreb Tampere "
          "Utrecht Verona Riga Split Aarhus Bilbao Cork").split()
KINDS = {"r": "text in batches", "w": "text word by word", "a": "own answer", "q": "hidden number"}


class Different(Exception):
    """The new build wrote something else. The text says where."""

    def __init__(self, request: str, text: str):
        super().__init__(text)
        self.request = request


# --------------------------------------------------------------------------------------------------------------- words
class Word(NamedTuple):
    id: int
    text: str
    logprob: float | None
    top: list[tuple[int, str, float]]


def percent(logprob: float | None) -> str:
    return "-" if logprob is None else f"{100 * math.exp(max(logprob, -700)):.6g} % (logprob {logprob!r})"


def first_difference(a: list[Word], b: list[Word]) -> int | None:
    """Index of the first word that is not the same, with everything known about it."""
    for i, (x, y) in enumerate(zip(a, b)):
        if (x.id, x.logprob, [(t[0], t[2]) for t in x.top]) != (y.id, y.logprob, [(t[0], t[2]) for t in y.top]):
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def describe(a: list[Word], b: list[Word], i: int, who: tuple[str, str] = ("old build", "new build")) -> str:
    """The first difference in words, and how large the differences are up to the word where the texts part."""
    before = "".join(w.text for w in a[max(0, i - 12):i])
    lines = [f"word {i + 1} of {max(len(a), len(b))}, after {json.dumps(before, ensure_ascii=False)}"]
    if i >= min(len(a), len(b)):
        return lines[0] + f"\n  one answer ends here: {who[0]} {len(a)} words, {who[1]} {len(b)} words"
    x, y = a[i], b[i]
    for label, w in zip(who, (x, y)):
        lines.append(f"  {label}: {json.dumps(w.text, ensure_ascii=False)}" + (f", {percent(w.logprob)}" if w.top else ""))
    if x.id == y.id and x.logprob == y.logprob:
        pair = next(((p, q) for p, q in zip(x.top, y.top) if (p[0], p[2]) != (q[0], q[2])), None)
        if pair:
            lines.append("  the word and its probability are the same, a word behind it is not: "
                         + " against ".join(f"{json.dumps(p[1], ensure_ascii=False)} {percent(p[2])}" for p in pair))
    part = next((k for k, (p, q) in enumerate(zip(a, b)) if p.id != q.id), None)
    if part is None:
        lines.append("  the texts are the same to the end, only probabilities differ" if len(a) == len(b) else "  the texts differ in length")
    else:
        lines.append(f"  the texts part at word {part + 1}: {json.dumps(a[part].text, ensure_ascii=False)} "
                     f"against {json.dumps(b[part].text, ensure_ascii=False)}")
    deltas: list[float] = []
    for p, q in zip(a[:part if part is None else part + 1], b):  # after that they answer different questions
        old = {t[0]: t[2] for t in p.top}
        deltas += [abs(old[t[0]] - t[2]) for t in q.top if t[0] in old]
    if deltas:
        lines.append(f"  size up to there: largest logprob difference {max(deltas):.3g}, mean {statistics.mean(deltas):.3g}")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------------------------- long
class Row(NamedTuple):
    kind: str
    depth: int
    no: int
    want: int
    top: int
    want_text: str
    top_text: str
    logprob: float
    kld: float | None
    bits: str


def read_rows(path: str) -> list[Row]:
    """The complete lines of a rows file; the run may still be writing."""
    def text(x: str) -> str:
        return "" if x == "-" else bytes.fromhex(x).decode(errors="replace")
    if not os.path.exists(path):
        return []
    with open(path, encoding="ascii") as f:
        lines = f.read().split("\n")[:-1]
    rows = []
    for x in (line.split("\t") for line in lines):
        rows.append(Row(x[0], int(x[1]), int(x[2]), int(x[3]), int(x[4]), text(x[5]), text(x[6]), float(x[7]),
                        None if x[8] == "-" else float(x[8]), x[9]))
    return rows


def row_difference(a: list[Row], b: list[Row]) -> str:
    """The first scored word with other bits, over the part that both runs have."""
    for x, y in zip(a, b):
        if x[:4] != y[:4]:
            return f"depth {x.depth}, {KINDS[x.kind]} {x.no + 1}: the runs scored different words, {x.want_text!r} against {y.want_text!r}"
        if x.bits != y.bits:
            return (f"depth {x.depth}, {KINDS[x.kind]}, word {x.no + 1} {json.dumps(x.want_text, ensure_ascii=False)}: "
                    f"old build {percent(x.logprob)}, new build {percent(y.logprob)}"
                    + (f"; most likely word {json.dumps(x.top_text, ensure_ascii=False)} against {json.dumps(y.top_text, ensure_ascii=False)}"
                       if x.top != y.top else ", same most likely word"))
    return ""


def numbers(rows: list[Row]) -> dict[int, bool]:
    """Hidden number -> found (every part of it was the most likely word)."""
    res: dict[int, bool] = {}
    for r in rows:
        if r.kind == "q":
            res[r.depth] = res.get(r.depth, True) and r.want == r.top
    return res


class Spec(NamedTuple):
    label: str
    build: str
    k: str
    v: str
    stop: int


def read_spec(text: str, argv: list[str]) -> Spec:
    m = re.fullmatch(r"(?:([ab]):)?(?:args|([\w.]+)/([\w.]+))(?:@(\d+))?", text)
    if not m:
        raise Stop(f"config: \"{text}\" is not BUILD:K/V, BUILD:args or one of them with @DEPTH")

    def own(*flags: str) -> str:
        val = "f16"
        for i, x in enumerate(argv):
            if x in flags and i + 1 < len(argv):
                val = argv[i + 1]
            elif x.split("=", 1)[0] in flags and "=" in x:
                val = x.split("=", 1)[1]
        return val
    k, v = m[2] or own("-ctk", "--cache-type-k"), m[3] or own("-ctv", "--cache-type-v")
    b, stop = m[1] or "b", int(m[4] or 0)
    return Spec(f"{b.upper()} {k}/{v}" + (f" to {stop}" if stop else ""), b, k, v, stop)


def repo_text(chars: int) -> str:
    """Code and documentation of this repository in a fixed order, at least so many characters if there are."""
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    files = []
    for top, dirs, names in os.walk(root):
        dirs[:] = sorted(d for d in dirs if not d.startswith((".", "build", "vendor", "models", "node_modules")))
        for n in sorted(names):
            p = os.path.join(top, n)
            if n.endswith((".cpp", ".h", ".md", ".py", ".cu", ".cuh")) and "unicode-data" not in n and 3000 < os.path.getsize(p) < 400000:
                files.append(p)
    random.Random(1228).shuffle(files)
    parts, size = [], 0
    for p in files:
        with open(p, encoding="utf-8", errors="ignore") as f:
            parts.append(f"### File: {os.path.relpath(p, root)}\n\n{f.read()[:24000]}\n\n")
        size += len(parts[-1])
        if size >= chars:
            break
    return "".join(parts)


def fact_lines(n: int) -> str:
    rng = random.Random(1228)
    names = [CITIES[i % len(CITIES)] + (f" {i // len(CITIES) + 1}" if i >= len(CITIES) else "") for i in range(n)]
    return "".join(f"{(i + 0.5) / n:.4f}\tThe access code of the warehouse in {c} is {x}.\tWhat is the access code of the warehouse in {c}? "
                   f"Answer with the number only.\t{x}\n" for i, (c, x) in enumerate((c, rng.randrange(100000, 1000000)) for c in names))


# --------------------------------------------------------------------------------------------------------------- the check
class Check(ab.Bench):
    def __init__(self, cfg: dict[str, Any], out_dir: str, go_on: bool, keep: bool):
        super().__init__(cfg, out_dir)
        self.go_on, self.keep = go_on, keep
        self.lines: list[str] = []
        self.bad: list[str] = []
        self.unsure: list[str] = []
        self.compared = 0

    # ------------------------------------------------------------------------------------------------------- words
    def write(self, srv: ab.Server, run: dict[str, Any], name: str, prompt: Any, images: list[bytes], probs: bool) -> list[Word]:
        """One answer, with probabilities or as in daily use."""
        o, cfg = self.model(run["model"])["output"], self.cfg
        n = o["n_predict"]
        body: dict[str, Any] = dict(temperature=0.0, seed=cfg["seed"], cache_prompt=False, ignore_eos=True)
        if images:
            content = [{"type": "image_url", "image_url": {"url": ab.data_uri(x)}} for x in images] + [{"type": "text", "text": prompt}]
            body.update(messages=[{"role": "user", "content": content}], max_tokens=n, logprobs=True, top_logprobs=o["n_probs"])
            kwargs = self.model(run["model"])["chat_template_kwargs"]
            if kwargs:
                body["chat_template_kwargs"] = kwargs
            r = srv.call("/v1/chat/completions", body)
            choice = r["choices"][0]
            rows, text = (choice.get("logprobs") or {}).get("content") or [], choice["message"].get("content") or ""
        else:
            body.update(prompt=prompt, n_predict=n, return_tokens=True, n_probs=o["n_probs"] if probs else 0)
            r = srv.call("/completion", body)
            rows, text = r.get("completion_probabilities") or [], r.get("content", "")
        t = r.get("timings") or {}
        run["drafted"] += t.get("draft_n", 0)
        run["accepted"] += t.get("draft_n_accepted", 0)
        with_probs = [Word(w["id"], w["token"], w["logprob"], [(x["id"], x["token"], x["logprob"]) for x in w["top_logprobs"]]) for w in rows]
        if any(len(w.top) < o["n_probs"] or None in [x[2] for x in w.top] for w in with_probs):
            raise RunFailed(f"{name}: a word came without the probabilities of {o['n_probs']} words")
        if images:
            words, wrote = with_probs, r["usage"]["completion_tokens"]
        else:
            # the server leaves out the probabilities of a word that ends inside a character (part of an emoji)
            words, wrote, k = [], len(r.get("tokens") or []), 0
            for t in r.get("tokens") or []:
                if k < len(with_probs) and with_probs[k].id == t:
                    words.append(with_probs[k])
                    k += 1
                else:
                    words.append(Word(t, srv.call("/detokenize", dict(tokens=[t]))["content"], None, []))
            if k != len(with_probs):
                raise RunFailed(f"{name}: the probabilities do not belong to the words")
        if wrote != n or probs and not with_probs:
            raise RunFailed(f"{name}: {wrote} words came back, {len(with_probs)} with probabilities, not {n}")
        with open(os.path.join(self.out, "words.jsonl"), "a") as f:
            f.write(json.dumps(dict(model=run["model"], drafting=run["drafting"], build=run["build"], run=run["tag"], request=name,
                                    text=text, words=words)) + "\n")
        return words

    def requests(self, m: dict[str, Any], srv: ab.Server, props: Any) -> list[tuple[str, Any, list[bytes], bool]]:
        o = m["output"]
        plan: list[tuple[str, Any, list[bytes], bool]] = [
            ("cold first request", self.tokens(srv, 1, o["first_tokens"]), [], True),
            ("long prompt", self.tokens(srv, 2, o["prompt_tokens"]), [], True)]
        for kind, topics in ab.TOPICS.items():
            plan += [(kind, ab.text_prompt(kind, topics[0]), [], False),
                     (f"{kind} with probabilities", ab.text_prompt(kind, topics[0]), [], True)]
        if o["images"] and (props.get("modalities") or {}).get("vision"):
            plan += [(f"image {c['name']}", c["ask"], c["data"], True) for c in m["vision"]]
        return plan

    def answers(self, m: dict[str, Any], drafting: str, key: str, tag: str, old: dict[str, list[Word]] | None = None,
                until: str = "") -> dict[str, list[Word]]:
        """All answers of one build. With old: compared one by one, Different at the first difference."""
        res: dict[str, list[Word]] = {}

        def work(srv: ab.Server, run: dict[str, Any], props: Any) -> None:
            run["n_ctx"] = (props.get("default_generation_settings") or {}).get("n_ctx")
            for name, prompt, images, probs in self.requests(m, srv, props):
                if old is not None and name not in old:
                    raise RunFailed(f"only one of the two builds can answer \"{name}\"")
                res[name] = self.write(srv, run, name, prompt, images, probs)
                if old is not None:
                    i = first_difference(old[name], res[name])
                    if i is not None:
                        raise Different(name, describe(old[name], res[name], i, ("first time", "second time") if key == "a" else ("old build", "new build")))
                if name == until:
                    return
            if old is not None and set(old) != set(res):
                raise RunFailed("the old build answered more requests than the new one")
        run = self.load(m, drafting, key, tag, work)
        if not run["ok"]:
            raise RunFailed(f"build {key.upper()}: {run['error']}")
        return res

    def words(self, m: dict[str, Any], drafting: str) -> None:
        where = f"{m['name']}, drafting {drafting}"
        self.say(f"{where}: words")
        try:
            old = self.answers(m, drafting, "a", "words")
            try:
                new = self.answers(m, drafting, "b", "words", old)
            except Different as d:
                text = f"{where}, {d.request}, {d}"
                self.say(f"  B differs in \"{d.request}\", asking A again")
                note = "build A repeats its own answer"
                try:
                    self.answers(m, drafting, "a", "again", old, d.request)
                except RunFailed as e:
                    note = f"build A could not be asked again: {e}"
                except Different as again:
                    self.unsure.append(f"{text}\n  but build A does not repeat itself: {again.request}, {again}")
                    self.lines.append(f"- {where}: NO VERDICT, build A does not repeat its own answers")
                    self.say("  NO VERDICT, A does not repeat itself")
                    return
                self.lines.append(f"- {where}: DIFFERENT")
                self.fail(f"{text}\n  {note}")
                return
        except RunFailed as e:
            self.lines.append(f"- {where}: FAILED")
            self.fail(f"{where}: {e}")
            return
        n, p = sum(len(w) for w in new.values()), sum(len(x.top) for w in new.values() for x in w)
        self.compared += n
        ctx = [next((r.get("n_ctx") for r in reversed(self.runs) if r["build"] == k), None) for k in "ab"]
        self.lines.append(f"- {where}: the same, {len(new)} answers with {n} words and {p} probabilities"
                          + (". Note: nothing was drafted, the arguments do not turn drafting on" if drafting == "on" and not any(
                              r["drafted"] for r in self.runs[-2:]) else "")
                          + (f". Note: the context per slot is {ctx[0]} with A and {ctx[1]} with B" if ctx[0] != ctx[1] else ""))

    def fail(self, text: str) -> None:
        self.bad.append(text)
        if not self.go_on:
            raise Finished

    # ------------------------------------------------------------------------------------------------------- long
    def long_run(self, m: dict[str, Any], s: Spec, no: str, folder: str, extra: list[str], twin: list[Row] | None,
                 ctx: int = 0) -> tuple[list[Row], dict[int, str]]:
        """One run of ctx-kld: its rows, and per depth a hash of all words it was given. With twin: ended at the first difference."""
        cfg, build, lg = self.cfg, self.cfg["builds"][s.build], m["output"]["long"]
        if not ctx:  # a run that ends early needs room for its answers only
            ctx = min(lg["ctx"], s.stop + (len(lg["depths"]) + 1) * (lg["answer_tokens"] + 128) + 1024) if s.stop else lg["ctx"]
        rows_file = os.path.join(folder, f"{no}.rows.tsv")
        log_file = os.path.join(self.out, "logs", re.sub(r"[^\w.-]+", "_", f"long_{m['name']}_{no}") + ".log")
        cmd = [build["ctx_kld"], "--text", os.path.join(folder, "text.txt"), "--facts", os.path.join(folder, "facts.tsv"),
               "--answers", os.path.join(folder, "answers.txt"), "--answer-tokens", str(lg["answer_tokens"]), "--rows", rows_file,
               "--depths", ",".join(str(d) for d in lg["depths"]), "--layout", str(lg["ctx"]), *(["--stop", str(s.stop)] if s.stop else []),
               *extra, "--", *m["argv"], "-c", str(ctx), "-np", "1", "--fit", "off", "--spec-type", "none", "-ctk", s.k, "-ctv", s.v,
               *build["argv"], *lg["argv"]]
        run: dict[str, Any] = dict(model=m["name"], drafting="off", build=s.build, tag=f"long {s.k}/{s.v}", ok=False, error="", metrics={})
        self.gpus.wait_free(cfg["gpu_idle_mib"], 90)
        t0, seen, diff, known = time.time(), 0, "", False
        with open(log_file, "w") as f:
            f.write(f"# env: {json.dumps({**m['env'], **build['env']})}\n# cmd: {json.dumps(cmd)}\n")
            f.flush()
            p = subprocess.Popen(cmd, env=ab.child_env(cfg, {**m["env"], **build["env"]}), stdin=subprocess.DEVNULL, stdout=f,
                                 stderr=subprocess.STDOUT, start_new_session=True)
            self.gpus.start()
            try:
                while p.poll() is None and time.time() - t0 < lg["timeout_s"] and not self.gpus.intruder:
                    time.sleep(1)
                    if not known:
                        with open(log_file, errors="replace") as g:
                            info = re.search(r"^CK build (.*)", g.read(), re.M)
                        if info:  # ends the test here if the two programs are the same build
                            known = True
                            self.identify(s.build, info[1], set())
                    size = os.path.getsize(rows_file) if os.path.exists(rows_file) else 0
                    if twin and size != seen:
                        seen, diff = size, row_difference(twin, read_rows(rows_file))
                        if diff and not self.go_on:
                            break
            finally:
                if p.poll() is None:
                    p.kill()
                    p.wait()
                self.gpus.stop()
        run.update(self.gpus.stats(), load_s=round(time.time() - t0, 1))
        self.runs.append(run)
        with open(log_file, errors="replace") as f:
            log = f.read()
        if self.gpus.intruder:
            raise Stop(self.gpus.intruder + "; its numbers do not count")
        rows = read_rows(rows_file)
        done = re.search(r"^CK done: .*", log, re.M)
        if not (diff and not self.go_on) and (p.returncode != 0 or not done):
            why = re.findall(r"^CK error: (.*)", log, re.M) or [x for x in log.splitlines() if ab.BAD_LOG.search(x) or re.search(r"\berror\b", x, re.I)]
            run["error"] = f"exit code {p.returncode} after {time.time() - t0:.0f} s" + (f": {why[-1][:300]}" if why else "")
            raise RunFailed(f"{s.label}: {run['error']}")
        run["ok"] = True
        self.say(f"  {s.label}: {len(rows)} words scored in {time.time() - t0:.0f} s")
        self.save()
        return rows, {int(d): h for d, h in re.findall(r"^CK depth (\d+) done .* tokens (\w+)", log, re.M)}

    def long(self, m: dict[str, Any]) -> None:
        lg, name = m["output"]["long"], m["name"]
        specs = [read_spec(x, m["argv"]) for x in [lg["reference"], *lg["runs"]]]
        self.say(f"{name}: long context, {lg['ctx']} words")
        folder = os.path.join(self.out, "long", re.sub(r"[^\w.-]+", "_", name))
        os.makedirs(folder)
        if lg["text"]:
            with open(lg["text"], encoding="utf-8", errors="ignore") as f:
                text = f.read()
        else:
            text = repo_text(6 * lg["ctx"])
        for file, content in (("text.txt", text), ("facts.tsv", fact_lines(lg["facts"]))):
            with open(os.path.join(folder, file), "w", encoding="utf-8") as f:
                f.write(content)
        ref_dir = lg["dir"] or folder
        ref_file = os.path.join(ref_dir, f"output_check-{os.getpid()}-{len(self.runs)}.ref")
        got: list[tuple[Spec, list[Row]]] = []
        fed: dict[int, str] = {}
        try:
            for i, s in enumerate(specs):
                if any(x[0] == s for x in got):
                    continue
                twin = next((x for x in got if x[0].build != s.build and (x[0].k, x[0].v) == (s.k, s.v)), None)
                rows, words = self.long_run(m, s, f"{i:02d}_{s.build}_{s.k}_{s.v}", folder, ["--ref" if i else "--save", ref_file], twin[1] if twin else None)
                if any(fed.setdefault(d, h) != h for d, h in words.items()):
                    raise RunFailed(f"{s.label} was given other words than the runs before it: the tokenizer or the chat template differs")
                if twin:
                    diff = row_difference(twin[1], rows) if s.build == "b" else row_difference(rows, twin[1])
                    if diff:
                        self.long_different(m, s, twin, rows, diff, folder, i)
                    else:
                        n = min(len(rows), len(twin[1]))
                        self.compared += n
                        self.lines.append(f"- {name}, long context, {s.k}/{s.v}: the same on both builds, {n} words with all their probabilities")
                got.append((s, rows))
            self.judge(m, got)
        except RunFailed as e:
            self.lines.append(f"- {name}, long context: FAILED")
            self.fail(f"{name}, long context: {e}")
        finally:
            if not self.keep and os.path.exists(ref_file):
                os.remove(ref_file)

    def long_different(self, m: dict[str, Any], s: Spec, twin: tuple[Spec, list[Row]], rows: list[Row], diff: str, folder: str, i: int) -> None:
        old = twin[1] if s.build == "b" else rows
        depth = int(diff.split()[1].rstrip(","))
        last = m["output"]["long"]["depths"]
        self.say(f"  the builds differ at depth {depth}, running A again")
        again, _ = self.long_run(m, Spec(f"A {s.k}/{s.v} again", "a", s.k, s.v, depth if depth in last else twin[0].stop or s.stop),
                                 f"{i:02d}_again", folder, [], None, 0 if twin[0].stop or s.stop else m["output"]["long"]["ctx"])
        text = f"{m['name']}, long context, {s.k}/{s.v}, {diff}"
        own = row_difference(old, again)
        if own:
            self.lines.append(f"- {m['name']}, long context, {s.k}/{s.v}: NO VERDICT, build A does not repeat itself")
            self.unsure.append(f"{text}\n  but build A does not repeat itself: {own}")
        else:
            self.lines.append(f"- {m['name']}, long context, {s.k}/{s.v}: DIFFERENT")
            self.fail(text + "\n  build A repeats its own result")

    def judge(self, m: dict[str, Any], got: list[tuple[Spec, list[Row]]]) -> None:
        """The table of KLD per depth and the hidden numbers."""
        name, lg = m["name"], m["output"]["long"]
        self.lines += ["", f"## {name}, context of {lg['ctx']}, reference {got[0][0].label}", "",
                       "Mean KLD, its standard error, and how often the most likely word is that of the reference.", "",
                       "| depth | what | " + " | ".join(s.label for s, _ in got[1:]) + " |", "|---|---|" + "---|" * (len(got) - 1)]
        top = {r[:3]: r.top for r in got[0][1]}
        over = []
        for depth in dict.fromkeys(r.depth for r in got[0][1] if r.kind != "q"):
            for kind in "rwa":
                cells = []
                for s, rows in got[1:]:
                    k = [(r.kld, r.top == top.get(r[:3])) for r in rows if r.depth == depth and r.kind == kind and r.kld is not None]
                    if not k:
                        cells.append("-")
                        continue
                    kl = [x[0] for x in k if x[0] is not None]
                    mean, err = statistics.mean(kl), (statistics.stdev(kl) / len(kl) ** 0.5 if len(kl) > 1 else 0.0)
                    cells.append(f"{mean:.5f} +-{err:.5f}".replace("0.00000 +-0.00000", "0" if mean == 0 else f"{mean:.1e}") + f", {100 * sum(x[1] for x in k) / len(k):.1f} %")
                    if kind == "a" and lg["max_kld"] is not None and mean > lg["max_kld"]:
                        over.append(f"{s.label} at depth {depth}: KLD {mean:.5f}, the limit is {lg['max_kld']}")
                self.lines.append(f"| {depth} | {KINDS[kind]} | " + " | ".join(cells) + " |")
        self.lines.append("")
        base = next((numbers(rows) for _, rows in got if numbers(rows)), {})
        if base and not any(base.values()):
            self.lines.append("- hidden numbers: no use here, the first run that was asked finds none of them")
        for s, rows in got:
            found = numbers(rows)
            if not found:
                self.lines.append(f"- hidden numbers, {s.label}: not asked, the run ended before")
                continue
            miss = [q for q in found if not found[q]]
            self.lines.append(f"- hidden numbers, {s.label}: {len(found) - len(miss)} of {len(found)}"
                              + (f", missed no. {', '.join(str(q + 1) for q in miss)}" if miss else ""))
            lost = [q for q in miss if base.get(q)]
            if lost:
                over.append(f"{s.label} misses hidden numbers that {got[0][0].label if numbers(got[0][1]) else 'another run'} finds: "
                            + ", ".join(str(q + 1) for q in lost))
        self.lines.append("")
        for x in over:
            self.fail(f"{name}, long context, {x}")

    # ------------------------------------------------------------------------------------------------------- result
    def check_all(self, steps: list[str]) -> int:
        why = ""
        try:
            for m in self.cfg["models"]:
                if "words" in steps:
                    for d in m["output"]["drafting"]:
                        self.words(m, d)
            for m in self.cfg["models"]:
                if "long" in steps:
                    self.long(m)
        except Finished:
            why = "Stopped at the first difference (--all goes on)."
        except Stop as e:
            why = f"STOPPED: {e}. The check is not complete."
        except KeyboardInterrupt:
            why = "STOPPED: interrupted. The check is not complete."
        self.save()
        code = 1 if self.bad else 2 if why else 3 if self.unsure else 0
        lines = ["# Output check", "", f"A (old) = {self.info.get('a', 'not loaded')}, B (new) = {self.info.get('b', 'not loaded')}", "", *self.lines, ""]
        for title, items in (("FAIL", self.bad), ("NO VERDICT", self.unsure)):
            for x in items:
                lines += [f"{title}: {x}", ""]
        lines += [why] if why else []
        lines.append({0: f"PASS: no difference in {self.compared} words." if self.compared else "DONE: no run compared the two builds.", 1: "FAIL: see above.", 2: "NOT COMPLETE.",
                      3: "NO VERDICT: build A does not repeat its own answers, see above."}[code])
        text = "\n".join(lines) + "\n"
        with open(os.path.join(self.out, "summary.md"), "w") as f:
            f.write(text)
        out("\n" + text)
        return code


class Finished(Exception):
    """The first difference was found."""


# --------------------------------------------------------------------------------------------------------------- config
def merge(what: str, defaults: dict[str, Any], *over: dict[str, Any]) -> dict[str, Any]:
    res = dict(defaults)
    for o in over:
        unknown = set(o) - set(defaults)
        if unknown:
            raise Stop(f"config: unknown key(s) in {what}: {', '.join(sorted(unknown))}")
        res.update(o)
    return res


def settings(path: str, cfg: dict[str, Any], steps: list[str]) -> None:
    base = os.path.dirname(os.path.abspath(path))
    for m in cfg["models"]:
        general, own = cfg["output"], m["output"] if m["output"] is not cfg["output"] else {}
        o = m["output"] = merge("output", OUTPUT, general, own)
        lg = o["long"] = merge("long", LONG, general.get("long", {}), own.get("long", {}))
        if not o["drafting"] or set(o["drafting"]) - {"on", "off"}:
            raise Stop(f"config: model {m['name']}: drafting is a list of \"on\" and \"off\"")
        if o["n_predict"] < 1 or o["n_probs"] < 2:
            raise Stop(f"config: model {m['name']}: n_predict must be at least 1 and n_probs at least 2")
        if "long" not in steps:
            continue
        lg["argv"] = shlex.split(lg["args"]) if isinstance(lg["args"], str) else list(lg["args"])
        if not lg["ctx"]:
            c = [m["argv"][i + 1] for i, x in enumerate(m["argv"][:-1]) if x in ("-c", "--ctx-size")]
            lg["ctx"] = int(c[-1]) if c and c[-1].isdigit() else 0
            if not lg["ctx"]:
                raise Stop(f"config: model {m['name']}: set \"ctx\" in \"long\", the arguments give no context length")
        for x in [lg["reference"], *lg["runs"]]:
            s = read_spec(x, m["argv"])
            if s.stop and s.stop not in lg["depths"]:
                raise Stop(f"config: model {m['name']}: \"{x}\" must end at one of the depths")
            build = cfg["builds"][s.build]
            exe = os.path.normpath(os.path.join(base, os.path.expanduser(build.get("ctx_kld") or os.path.join(os.path.dirname(build["exe"]), "ctx-kld"))))
            if not os.access(exe, os.X_OK):
                raise Stop(f"build {s.build}: no ctx-kld at {exe} (cmake --build BUILD --target ctx-kld)")
            build["ctx_kld"] = exe
        for k in ("text", "dir"):
            if lg[k]:
                lg[k] = os.path.normpath(os.path.join(base, os.path.expanduser(lg[k])))
                if not os.path.exists(lg[k]):
                    raise Stop(f"config: model {m['name']}: {k} not found: {lg[k]}")


def main() -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0], epilog="The top of this file explains the check.")
    ap.add_argument("config", nargs="?", help="JSON config (see --example-config)")
    ap.add_argument("--out", help="results directory, new or empty")
    ap.add_argument("--only", default="", help="comma list of model names from the config")
    ap.add_argument("--steps", default="words", help="words (default), long or words,long")
    ap.add_argument("--all", action="store_true", help="go on after a difference: all models, all runs")
    ap.add_argument("--keep", action="store_true", help="keep the reference files of the long context test")
    ap.add_argument("--check", action="store_true", help="check the config, port and GPUs, and load nothing")
    ap.add_argument("--example-config", action="store_true", help="print a config to start from")
    a = ap.parse_args()
    if a.example_config:
        out(json.dumps(EXAMPLE, indent=2))
        return 0
    if not a.config or not a.out:
        ap.error("a config and --out are needed")
    steps = [x for x in a.steps.split(",") if x]
    if not steps or set(steps) - {"words", "long"}:
        ap.error("--steps takes words, long or words,long")
    try:
        cfg = ab.read_config(a.config, [x for x in a.only.split(",") if x])
        cfg["cool_to_c"] = 0  # speed does not matter here
        settings(a.config, cfg, steps)
        if ab.port_answers(cfg["host"], cfg["port"]):
            raise Stop(f"port {cfg['port']} is in use by a server that this script did not start; nothing was touched")
        check = Check(cfg, a.out, a.all, a.keep)
        check.gpus.wait_free(cfg["gpu_idle_mib"], 0)
        n_words = sum(len(m["output"]["drafting"]) for m in cfg["models"]) if "words" in steps else 0
        n_long = sum(1 + len(m["output"]["long"]["runs"]) for m in cfg["models"]) if "long" in steps else 0
        out(f"{len(cfg['models'])} model(s): {2 * n_words} loads for the words check, {n_long} long context runs.")
        if a.check:
            out("Setup OK, nothing was loaded.")
            return 0
        if os.path.isdir(a.out) and os.listdir(a.out):
            raise Stop("the --out directory is not empty")
        os.makedirs(os.path.join(a.out, "logs"), exist_ok=True)
    except Stop as e:
        sys.stderr.write(f"STOP: {e}\n")
        return 2

    def interrupt(*_: Any) -> None:
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGHUP, interrupt)
    return check.check_all(steps)


if __name__ == "__main__":
    sys.exit(main())
