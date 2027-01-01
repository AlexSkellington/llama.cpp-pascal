#!/usr/bin/env python3
"""Alternating A/B speed test of two llama-server builds, with image and memory checks. Python standard library only.

  python3 scripts/pascal/ab_bench.py --example-config > ab.json     # then set the paths in it
  python3 scripts/pascal/ab_bench.py ab.json --out results --check  # checks the setup, loads nothing
  python3 scripts/pascal/ab_bench.py ab.json --out results          # the run

Build "a" is the old one, "b" the new one. For every model (and with drafting on and off, if the config asks for both):

  speed   One server load per run, in the order A B B A (B A A B for the next two pairs), so heat and drift hit both
          builds alike. Each load measures, with fixed prompts and seeds and no prompt reuse:
            cold    the very first request of a fresh server, before any warm-up
            single  one request at a time: a long prompt (reading), then prose, code, JSON and a copy-edit (writing)
            conc    one request per slot at the same time: long prompts (reading), then the four kinds (writing)
  checks  One more load per build, after the speed runs, so that they can't influence them:
            answers short questions with a known answer
            vision  generated images with a known answer (3 per model, so 9 of 9 with 3 models)
            memory  4K images and long texts at the same time on all slots; nothing may fail, crash or run out of
                    memory, and the server must still answer afterwards

A metric counts as FASTER or SLOWER only if every A/B pair moves by at least gain_pct in the same direction. With 2 pairs
noise can do that now and then: repeat a surprising result with "pairs": 4, or run one build against itself
("same_build_ok": true) to see the noise.

The script starts and stops its own servers on 127.0.0.1 and the given port. It never talks to a server that it did not
start: it stops if the port answers, if the chosen GPUs are in use, or if another process shows up on them mid-run.
LLAMA_ARG_* and LLAMA_LOG_* variables of the shell are not passed on, and flags that would write outside the test (disk
prompt cache, slot files, log file) are dropped from the server arguments.

Output in --out: summary.md (no paths or host names, safe to paste), runs.json (every run and metric), requests.jsonl
(every request with its timings and text), logs/ (one server log per load; these do contain local paths).

Exit code: 0 all checks pass and nothing is slower, 1 a check or a run failed, 2 could not run (setup), 3 all checks
pass but a metric is SLOWER.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import random
import re
import shlex
import signal
import socket
import statistics
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import zlib
from typing import Any

EXAMPLE: dict[str, Any] = {
    "port": 8110,
    "gpus": "0,1",
    "builds": {
        "a": {"bin": "/path/to/old/build/bin", "commit": "97745fcc1"},
        "b": {"bin": "/path/to/new/build/bin", "commit": ""},
    },
    "models": [
        {"name": "model-1", "args_file": "/path/to/copy/of/model-1.args", "drafting": ["on", "off"]},
        {"name": "model-2", "args_file": "/path/to/copy/of/model-2.args", "drafting": ["on", "off"]},
        {"name": "model-3", "args": "-m model.gguf --mmproj mmproj.gguf -c 65536 -ngl 99", "env": {}, "drafting": ["on"]},
    ],
}

# Every key can be set in the config; models can override the ones marked (m).
DEFAULTS: dict[str, Any] = {
    "host": "127.0.0.1",
    "port": 8110,
    "gpus": "0",                    # indices as nvidia-smi shows them, or "none" for a CPU-only build
    "gpu_idle_mib": 600,            # a chosen GPU with more memory in use than this counts as busy
    "slots": 4,                     # server slots, and requests at the same time in the conc runs
    "pairs": 2,                     # A/B pairs per model
    "gain_pct": 1.0,                # smallest change that counts, needed in every pair
    "cool_to_c": 60,                # before each load wait until the GPUs are this cool ...
    "cool_max_s": 180,              # ... but no longer than this
    "load_timeout_s": 2400,
    "request_timeout_s": 1800,
    "seed": 1234,
    "temperature": 0.0,
    "n_predict": 256,               # (m) tokens written per measured request
    "cold_tokens": 1024,            # (m) prompt length of the cold request
    "long_tokens": 8192,            # (m) prompt length of the single reading run
    "conc_tokens": 4096,            # (m) prompt length per slot of the conc reading run
    "single_topics": 2,             # requests per text kind in the single writing run
    "conc_bursts": 2,               # bursts of one request per slot in the conc writing run
    "chat_template_kwargs": {"enable_thinking": False},  # (m) for the answers, vision and memory checks
    "check_tokens": 256,            # (m) most tokens per answer in the checks
    "answers": None,                # (m) [{"name", "ask", "expect" (regex)}]; default ANSWERS, [] = none
    "vision": None,                 # (m) [{"name", "images": [file, ...], "ask", "expect"}]; default VISION, [] = none
    "memory": {                     # (m) null = no memory check
        "image_requests": 2,        # slots that get images
        "images_per_request": 1,
        "text_requests": 2,         # slots that get a long text
        "text_tokens": 8192,
        "width": 3840,
        "height": 2160,
        "n_predict": 128,
        "rounds": 2,
    },
    "output": {},                   # (m) settings of output_check.py, which reads the same config; not used here
}
PER_MODEL = ("n_predict", "cold_tokens", "long_tokens", "conc_tokens", "chat_template_kwargs", "check_tokens",
             "answers", "vision", "memory", "output")

ANSWERS: list[dict[str, Any]] = [
    {"name": "sum", "ask": "What is 17 + 25? Reply with the number only.", "expect": r"\b42\b"},
    {"name": "capital", "ask": "What is the capital of France? Reply with one word.", "expect": r"\bparis\b"},
    {"name": "copy", "ask": "Repeat this code exactly and write nothing else: heron-4071", "expect": r"heron-4071"},
]
# "@name" images are drawn by draw() below, any other entry is an image file
VISION: list[dict[str, Any]] = [
    {"name": "shape", "images": ["@circle"], "expect": r"red.*circle|circle.*red",
     "ask": "Which shape is in this image and what colour is it? Reply with the colour and the shape."},
    {"name": "digits", "images": ["@digits"], "expect": r"\b4071\b",
     "ask": "Which number is written in this image? Reply with the number only."},
    {"name": "two-images", "images": ["@green", "@yellow"], "expect": r"green.*yellow",
     "ask": "What is the colour of the first image and what is the colour of the second image? "
            "Reply with the two colours in that order."},
]

# flags the test sets itself, or that would reach outside the test (flag: number of values)
DROP = {"--host": 1, "--port": 1, "-np": 1, "--parallel": 1, "-lv": 1, "--verbosity": 1, "--log-verbosity": 1,
        "--log-file": 1, "--log-disable": 0, "--reuse-port": 0, "--api-prefix": 1, "--api-key": 1, "--api-key-file": 1,
        "--ssl-key-file": 1, "--ssl-cert-file": 1, "--slot-save-path": 1, "--sleep-idle-seconds": 1,
        "--cache-disk-path": 1, "--cache-disk-mib": 1, "--cache-disk-idle": 1, "--cache-disk-min-tokens": 1}
DROP_ENV = re.compile(r"^LLAMA_ARG_(CACHE_DISK|SLOT_SAVE|API_KEY|API_PREFIX|SSL|MODELS_)|^LLAMA_(API_KEY|LOG_FILE)|^LLAMA_ARG_LOG_FILE")
ROUTER_FLAGS = ("--models-dir", "--models-preset")
# printed after the load finished, any of these is a failure (while loading, the fit may try sizes that do not fit)
BAD_LOG = re.compile(r"out of memory|OUT_OF_MEMORY|(?:failed|unable) to allocate|could not allocate|"
                     r"error \(failed to allocate memory\)|GGML_ASSERT|unexpected graph reallocation", re.I)

METRICS = [  # key, label, unit, higher is better
    ("cold_s", "cold: first answer", "s", False),
    ("single_read", "single: reading", "tok/s", True),
    ("single_write", "single: writing", "tok/s", True),
    ("conc_read", "conc{n}: reading, all", "tok/s", True),
    ("conc_write", "conc{n}: writing, all", "tok/s", True),
]


def out(text: str) -> None:
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


class Stop(Exception):
    """The test can't run or must not go on."""


class RunFailed(Exception):
    """One server load failed; the others still run."""


# -------------------------------------------------------------------------------------------------------------- prompts
TOPICS: dict[str, list[Any]] = {
    "prose": ["a lighthouse keeper on the night of a storm", "a baker who opens a shop in a mountain village",
              "a train that stops at a station nobody knows", "two sisters who repair an old wooden boat"],
    "code": ["an LRU cache with a time-to-live per entry", "a parser for arithmetic expressions with brackets",
             "a rate limiter with a sliding window", "a priority queue that can change priorities"],
    "json": ["library books", "weather stations", "bicycle parts", "train departures"],
    "copy": [11, 12, 13, 14],  # seeds of the paragraph
}
SUBJECT = ["The harbour master", "A young engineer", "The night train", "Our neighbour", "The old mill", "A group of students",
           "The museum guide", "The river pilot", "A patient gardener", "The town council", "The radio operator", "A visiting doctor"]
VERB = ["measured", "repaired", "described", "counted", "painted", "followed", "remembered", "collected", "opened", "compared"]
OBJECT = ["the stone bridge", "a box of brass keys", "the winter timetable", "seven copper lamps", "the northern road", "an unfinished map",
          "the flooded cellar", "a letter from the coast", "the glass roof", "a row of apple trees", "the broken clock", "the village well"]
WHEN = ["before sunrise", "during the long summer", "after the last market day", "while the snow was melting", "on the first of March",
        "between two storms", "in the quiet hour after lunch", "when the ferry was late"]


def sentences(seed: int, n: int) -> str:
    rng = random.Random(seed)
    out = []
    for i in range(n):
        out.append(f"{rng.choice(SUBJECT)} {rng.choice(VERB)} {rng.choice(OBJECT)} {rng.choice(WHEN)}, "
                   f"and entry {rng.randint(100, 9999)} of the logbook says so.")
        if i % 6 == 5:
            out.append("\n\n")
    return " ".join(out)


def text_prompt(kind: str, topic: Any) -> str:
    if kind == "prose":
        return f"A short story about {topic}, in long, detailed paragraphs.\n\nChapter 1\n\n"
    if kind == "code":
        return f"# Python 3\n# {topic}, with docstrings, type hints and unit tests.\n\nfrom __future__ import annotations\n\n"
    if kind == "json":
        return (f"A JSON array of 40 objects about {topic}, each with the fields id, name, category, year, price and tags:\n\n"
                "```json\n[\n  {\"id\": 1, \"name\": ")
    para = sentences(topic, 14).replace("\n\n", "").replace("  ", " ")
    return (f"Here is a paragraph:\n\n{para}\n\nThe same paragraph, written out again in full with the word \"the\" "
            "replaced by \"THE\" everywhere:\n\n")


# --------------------------------------------------------------------------------------------------------------- images
FONT = {"0": "01110 10001 10011 10101 11001 10001 01110", "1": "00100 01100 00100 00100 00100 00100 01110",
        "4": "00010 00110 01010 10010 11111 00010 00010", "7": "11111 00001 00010 00100 01000 01000 01000"}


def png(width: int, height: int, rows: list[bytes]) -> bytes:
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(b"".join(b"\0" + r for r in rows), 6)) + chunk(b"IEND", b""))


def draw(name: str) -> bytes:
    if name in ("green", "yellow"):
        rgb = {"green": b"\x00\xa0\x30", "yellow": b"\xff\xe0\x00"}[name]
        return png(448, 448, [rgb * 448] * 448)
    if name == "circle":
        rows = []
        for y in range(448):
            half = int(max(0, 150 ** 2 - (y - 224) ** 2) ** 0.5)
            rows.append(b"\xff\xff\xff" * (224 - half) + b"\xe0\x10\x10" * (2 * half) + b"\xff\xff\xff" * (224 - half))
        return png(448, 448, rows)
    if name == "digits":
        s, rows = 24, []
        for line in range(-2, 9):
            bits = "00"
            for ch in "4071":
                bits += (FONT[ch].split()[line] if 0 <= line < 7 else "00000") + "00"
            rows += [b"".join((b"\x00\x00\x00" if b == "1" else b"\xff\xff\xff") * s for b in bits)] * s
        return png(len(rows[0]) // 3, len(rows), rows)
    raise Stop(f"config: no built-in image '@{name}'")


def big_image(width: int, height: int, seed: int) -> bytes:
    """A photo-sized picture with structure everywhere (gradients and boxes), different for every seed."""
    rng = random.Random(seed)
    boxes = [(rng.randrange(width), rng.randrange(height), rng.randrange(80, 600), rng.randrange(80, 600),
              bytes(rng.randrange(256) for _ in range(3))) for _ in range(60)]
    shift, rows = rng.randrange(256), []
    ramp = bytes((x * 255 // width + shift) & 255 for x in range(width))
    for y in range(height):
        row = bytearray(3 * width)
        row[0::3] = ramp
        row[1::3] = bytes([(y * 255 // height + shift) & 255]) * width
        row[2::3] = ramp[::-1]
        for bx, by, bw, bh, rgb in boxes:
            if by <= y < by + bh:
                w = min(bw, width - bx)
                row[3 * bx:3 * (bx + w)] = rgb * w
        rows.append(bytes(row))
    return png(width, height, rows)


def data_uri(data: bytes) -> str:
    mime = "image/png" if data[:4] == b"\x89PNG" else "image/webp" if data[8:12] == b"WEBP" else "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(data).decode()


# ----------------------------------------------------------------------------------------------------------------- GPUs
def smi(*args: str) -> list[list[str]]:
    try:
        p = subprocess.run(["nvidia-smi", *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise Stop(f"nvidia-smi does not work ({type(e).__name__}); set \"gpus\": \"none\" for a CPU-only build")
    if p.returncode != 0:
        raise Stop(f"nvidia-smi failed: {(p.stderr or p.stdout).strip()[:300]}")
    return [[x.strip() for x in line.split(",")] for line in p.stdout.splitlines() if line.strip()]


def num(s: str) -> int:
    return int(s) if s.isdigit() else 0


class Gpus:
    """The chosen GPUs: are they free, how warm are they, and a sampler that runs beside a server."""

    def __init__(self, which: str):
        self.ids = "" if which.lower() == "none" else which.replace(" ", "")
        self.samples: list[tuple[float, dict[str, tuple[int, int, int, int]]]] = []
        self.intruder = ""
        self._stop = threading.Event()
        self._t: threading.Thread | None = None

    def query(self) -> dict[str, tuple[int, int, int, int]]:
        rows = smi("-i", self.ids, "--query-gpu=index,memory.used,temperature.gpu,clocks.sm,utilization.gpu",
                   "--format=csv,noheader,nounits")
        return {r[0]: (num(r[1]), num(r[2]), num(r[3]), num(r[4])) for r in rows}

    def procs(self) -> dict[str, set[str]]:
        out: dict[str, set[str]] = {}
        for r in smi("-i", self.ids, "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"):
            if len(r) == 2:
                out.setdefault(r[0], set()).add(r[1])
        return out

    def busy(self, idle_mib: int) -> str:
        """Why the GPUs are not free, or "". The memory is checked too: in a container the process list can be empty."""
        n = sum(len(p) for p in self.procs().values())
        if n:
            return f"{n} process(es) on GPU {self.ids}"
        used = {i: q[0] for i, q in self.query().items() if q[0] > idle_mib}
        return "memory in use on GPU " + ", ".join(f"{i}: {m} MiB" for i, m in used.items()) if used else ""

    def wait_free(self, idle_mib: int, timeout: float) -> None:
        if not self.ids:
            return
        t0 = time.time()
        while True:
            why = self.busy(idle_mib)
            if not why:
                return
            if time.time() - t0 > timeout:
                raise Stop(f"the GPUs are in use: {why}. Stop what runs there first (is a watchdog restarting it?)")
            time.sleep(2)

    def cool(self, to_c: int, max_s: float) -> None:
        t0 = time.time()
        while self.ids and to_c and time.time() - t0 < max_s and max(q[1] for q in self.query().values()) > to_c:
            time.sleep(3)

    def start(self) -> None:
        self.samples, self.intruder = [], ""
        self._stop.clear()
        if self.ids:
            self._t = threading.Thread(target=self._run, daemon=True)
            self._t.start()

    def _run(self) -> None:
        last = False
        while not last:  # every 2 s, and once more at the end
            last = self._stop.wait(2.0) if self.samples else False
            try:
                self.samples.append((time.time(), self.query()))
                # our server is one process per GPU (its pid can look different from inside a container)
                if any(len(p) > 1 for p in self.procs().values()):
                    self.intruder = "another process started on the GPUs during the run"
            except Stop:
                last = self._stop.wait(2.0)

    def stop(self) -> None:
        self._stop.set()
        if self._t:
            self._t.join()
            self._t = None

    def stats(self) -> dict[str, Any]:
        if not self.samples:
            return {}
        ids = self.samples[0][1].keys()
        clocks = [q[2] for _, s in self.samples for q in s.values() if q[3] >= 50]
        return {"peak_mib": {i: max(s[i][0] for _, s in self.samples if i in s) for i in ids},
                "max_temp_c": max(q[1] for _, s in self.samples for q in s.values()),
                "mean_clock_mhz": round(statistics.mean(clocks)) if clocks else 0}


# --------------------------------------------------------------------------------------------------------------- server
def strip_args(args: list[str], drop: dict[str, int]) -> list[str]:
    out, i = [], 0
    while i < len(args):
        flag = args[i].split("=", 1)[0]
        if args[i] in drop:
            i += 1 + drop[args[i]]
        elif args[i].startswith("--") and "=" in args[i] and flag in drop:
            i += 1
        else:
            out.append(args[i])
            i += 1
    return out


def port_answers(host: str, port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(2)
        return s.connect_ex((host, port)) == 0


def child_env(cfg: dict[str, Any], env: dict[str, str]) -> dict[str, str]:
    e = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_ARG_", "LLAMA_LOG_"))}
    e.update({"CUDA_DEVICE_ORDER": "PCI_BUS_ID",
              "CUDA_VISIBLE_DEVICES": "" if cfg["gpus"].lower() == "none" else cfg["gpus"].replace(" ", "")})
    e.update(env)
    return e


class Server:
    """One llama-server that this script started."""

    def __init__(self, cfg: dict[str, Any], build: dict[str, Any], args: list[str], env: dict[str, str], logf: str):
        self.url = f"http://{cfg['host']}:{cfg['port']}"
        self.timeout, self.logf, self.loaded_at = cfg["request_timeout_s"], logf, 0
        if port_answers(cfg["host"], cfg["port"]):
            raise Stop(f"port {cfg['port']} is in use by a server that this script did not start; nothing was touched")
        cmd = [build["exe"], *args, "-np", str(cfg["slots"]), "--host", cfg["host"], "--port", str(cfg["port"])]
        self.fh = open(logf, "w")
        self.fh.write(f"# env: {shlex.join(f'{k}={v}' for k, v in env.items())}\n# cmd: {shlex.join(cmd)}\n")
        self.fh.flush()
        self.t0 = time.time()
        # stdin stays open until stop(): the server shuts down when it reaches the end of its stdin. A session of its own
        # keeps a Ctrl-C for this script, which then stops the server itself.
        self.p = subprocess.Popen(cmd, env=child_env(cfg, env), stdin=subprocess.PIPE, stdout=self.fh, stderr=subprocess.STDOUT,
                                  start_new_session=True)

    def log(self, start: int = 0) -> str:
        with open(self.logf, errors="replace") as f:
            f.seek(start)
            return f.read()

    def died(self) -> str:
        rc = self.p.poll()
        if rc is None:
            return ""
        how = f"signal {signal.Signals(-rc).name}" if rc < 0 else f"exit code {rc}"
        return f"the server stopped by itself ({how})"

    def wait_ready(self, timeout: float) -> float:
        while time.time() - self.t0 < timeout:
            if self.died():
                bad = [x for x in self.log().splitlines() if BAD_LOG.search(x)]
                raise RunFailed(f"load: {self.died()}" + (", out of memory" if bad else ""))
            try:
                with urllib.request.urlopen(self.url + "/health", timeout=10) as r:
                    if r.status == 200:
                        took, self.loaded_at = time.time() - self.t0, os.path.getsize(self.logf)
                        time.sleep(1)  # ours exits at once if another server took the port in the meantime
                        if self.died():
                            raise Stop(f"another server answers on the port, {self.died()}")
                        return took
            except (OSError, urllib.error.URLError):
                pass
            time.sleep(0.25)
        raise RunFailed(f"load: not ready after {timeout:.0f} s")

    def call(self, path: str, body: dict[str, Any] | None = None) -> Any:
        """The parsed answer; RunFailed with a reason for an HTTP error, no answer or a crash."""
        req = urllib.request.Request(self.url + path, None if body is None else json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            raise RunFailed(f"HTTP {e.code}: {e.read().decode(errors='replace')[:300]}")
        except (OSError, ValueError) as e:
            time.sleep(1)
            raise RunFailed(self.died() or f"no answer ({type(e).__name__})")

    def problem(self) -> str:
        """A crash or a memory error printed since the load finished, or ""."""
        self.fh.flush()
        for line in self.log(self.loaded_at).splitlines():
            m = BAD_LOG.search(line)
            if m:
                return f"server log: \"{m.group(0)}\""
        return self.died()

    def libs(self) -> set[str]:
        """The llama and ggml libraries it really loaded (empty for a static build)."""
        try:
            with open(f"/proc/{self.p.pid}/maps") as f:
                return {os.path.realpath(x.split()[-1]) for x in f if re.search(r"/lib(llama|ggml|mtmd)[^/]*\.so", x)}
        except OSError:
            return set()

    def stop(self) -> None:
        if self.p.poll() is None:
            self.p.terminate()
            try:
                self.p.wait(60)
            except subprocess.TimeoutExpired:
                self.p.kill()
                self.p.wait()
        if self.p.stdin:
            self.p.stdin.close()
        self.fh.close()


# ------------------------------------------------------------------------------------------------------------- the test
class Bench:
    def __init__(self, cfg: dict[str, Any], out: str):
        self.cfg, self.out, self.gpus = cfg, out, Gpus(cfg["gpus"])
        self.runs: list[dict[str, Any]] = []
        self.checks: list[dict[str, Any]] = []
        self.texts: dict[tuple[str, str, str, int], str] = {}  # (model/drafting, build, request, pair) -> text
        self.info: dict[str, str] = {}
        self.libs: dict[str, set[str]] = {}
        self.loads = 0
        self.lock = threading.Lock()

    def say(self, msg: str) -> None:
        out(f"{time.strftime('%H:%M:%S')} {msg}")

    # one server load, with everything that must hold for each of them
    def load(self, model: dict[str, Any], drafting: str, key: str, tag: str, work: Any) -> dict[str, Any]:
        cfg, build = self.cfg, self.cfg["builds"][key]
        run: dict[str, Any] = dict(model=model["name"], drafting=drafting, build=key, tag=tag, ok=False, error="", metrics={},
                                   drafted=0, accepted=0)
        self.gpus.wait_free(cfg["gpu_idle_mib"], 90)
        self.gpus.cool(cfg["cool_to_c"], cfg["cool_max_s"])
        args = list(model["argv"])
        if drafting == "off":
            args = strip_args(args, {"--spec-type": 1}) + ["--spec-type", "none"]
        self.loads += 1
        safe = re.sub(r"[^\w.-]+", "_", f"{self.loads:02d}_{model['name']}_draft-{drafting}_{tag}_{key}")
        srv = Server(cfg, build, args + build["argv"], {**model["env"], **build["env"]}, os.path.join(self.out, "logs", safe + ".log"))
        self.gpus.start()
        try:
            run["load_s"] = round(srv.wait_ready(cfg["load_timeout_s"]), 2)
            props = srv.call("/props")
            self.identify(key, str(props.get("build_info", "")), srv.libs())
            if props.get("total_slots") != cfg["slots"]:
                raise RunFailed(f"the server has {props.get('total_slots')} slots, not {cfg['slots']}")
            work(srv, run, props)
            if srv.problem():
                raise RunFailed(srv.problem())
            if drafting == "off" and run["drafted"]:
                raise RunFailed("drafting is off, but the server drafted tokens")
            run["ok"] = True
        except (RunFailed, LookupError, TypeError) as e:
            # a crash or a memory error explains the failed request better than the request does
            why = srv.problem()
            run["error"] = (str(e) if isinstance(e, RunFailed) else f"unexpected answer ({e!r})") + (f"; {why}" if why and why not in str(e) else "")
        finally:
            self.gpus.stop()
            srv.stop()
            run.update(self.gpus.stats())
            self.runs.append(run)
            self.save()
        if self.gpus.intruder:
            run["ok"], run["error"] = False, self.gpus.intruder
            raise Stop(self.gpus.intruder + "; its numbers do not count")
        self.say(f"  {tag} {key.upper()}: " + ("ok" if run["ok"] else f"FAILED, {run['error']} (logs/{safe}.log)")
                 + (f", loaded in {run['load_s']} s" if "load_s" in run else ""))
        return run

    def identify(self, key: str, info: str, libs: set[str]) -> None:
        """The two servers must really be the two builds."""
        want, sha = self.cfg["builds"][key]["commit"], info.rsplit("-", 1)[-1]
        if want and not (sha and (sha.startswith(want) or want.startswith(sha))):
            raise Stop(f"build {key.upper()} says it is {info or 'unknown'}, the config expects commit {want}")
        self.info[key], self.libs[key] = info, libs
        other = "b" if key == "a" else "a"
        if other in self.info and not self.cfg.get("same_build_ok"):
            if libs & self.libs[other]:
                raise Stop("both builds load the same llama/ggml library file (LD_LIBRARY_PATH?); this is not an A/B test")
            if info == self.info[other]:
                raise Stop(f"both builds are {info}; set \"same_build_ok\": true to measure the noise of one build")

    def complete(self, srv: Server, run: dict[str, Any], name: str, prompt: Any, n: int) -> dict[str, Any]:
        cfg, t0 = self.cfg, time.time()
        r = srv.call("/completion", dict(prompt=prompt, n_predict=n, temperature=cfg["temperature"], seed=cfg["seed"],
                                         cache_prompt=False, ignore_eos=True))
        t = r.get("timings") or {}
        rec: dict[str, Any] = dict(model=run["model"], drafting=run["drafting"], build=run["build"], run=run["tag"],
                                   request=name, wall_s=round(time.time() - t0, 4), timings=t, text=r.get("content", ""))
        self.record(rec)
        if t.get("cache_n", 0):
            raise RunFailed(f"{name}: {t['cache_n']} prompt tokens came from a cache, so the reading speed is not real")
        if t.get("predicted_n") != n:
            raise RunFailed(f"{name}: {t.get('predicted_n')} tokens written, not {n}")
        if n >= 32 and not rec["text"].strip():
            raise RunFailed(f"{name}: the answer is empty")
        with self.lock:
            run["drafted"] += t.get("draft_n", 0)
            run["accepted"] += t.get("draft_n_accepted", 0)
        return rec

    def record(self, rec: dict[str, Any]) -> None:
        with self.lock, open(os.path.join(self.out, "requests.jsonl"), "a") as f:
            f.write(json.dumps(rec) + "\n")

    def together(self, jobs: list[Any]) -> tuple[list[Any], float]:
        """Runs the jobs at the same moment. (results or RunFailed, seconds until the last one is done)"""
        gate = threading.Barrier(len(jobs) + 1)
        res: list[Any] = [RunFailed("the request ended without a result")] * len(jobs)

        def one(i: int) -> None:
            gate.wait()
            try:
                res[i] = jobs[i]()
            except (RunFailed, LookupError, TypeError) as e:
                res[i] = e if isinstance(e, RunFailed) else RunFailed(f"unexpected answer ({e!r})")
        # daemon threads, so that an interrupt gets to the server's stop() without waiting for the requests
        ts = [threading.Thread(target=one, args=(i,), daemon=True) for i in range(len(jobs))]
        for t in ts:
            t.start()
        gate.wait()
        t0 = time.time()
        for t in ts:
            t.join()
        return res, time.time() - t0

    def burst(self, srv: Server, run: dict[str, Any], jobs: list[tuple[str, Any, int]]) -> tuple[list[dict[str, Any]], float]:
        res, wall = self.together([lambda j=j: self.complete(srv, run, *j) for j in jobs])
        for r in res:
            if isinstance(r, RunFailed):
                raise r
        return res, wall

    def tokens(self, srv: Server, seed: int, n: int) -> list[int]:
        """The first n tokens of a fixed text."""
        count = n // 12 + 8
        while True:
            toks = srv.call("/tokenize", dict(content=sentences(seed, count)))["tokens"]
            if len(toks) >= n:
                return toks[:n]
            if not toks or count > 10 * n + 100:
                raise RunFailed("the server does not tokenize the test text")
            count *= 2

    def speed(self, model: dict[str, Any], drafting: str, pair: int, key: str) -> None:
        cfg, m = self.cfg, model
        slots, n = cfg["slots"], m["n_predict"]

        def work(srv: Server, run: dict[str, Any], _props: Any) -> None:
            met = run["metrics"]
            # tokenized before the cold request (no model work), so that the cold request is the first thing it computes
            cold = self.tokens(srv, 1, m["cold_tokens"])
            long1 = self.tokens(srv, 2, m["long_tokens"])
            longs = [self.tokens(srv, 100 + i, m["conc_tokens"]) for i in range(slots)]
            met["cold_s"] = self.complete(srv, run, "cold", cold, 32)["wall_s"]
            self.complete(srv, run, "warm-up", "The quick brown fox", 48)
            self.burst(srv, run, [(f"warm-up-{i}", f"Number {i + 1} in a list of rivers is", 16) for i in range(slots)])
            r = self.complete(srv, run, "single-long", long1, 1)
            met["single_read"] = r["timings"]["prompt_per_second"]
            tok = ms = 0.0
            for i in range(cfg["single_topics"]):
                for kind in TOPICS:
                    r = self.complete(srv, run, f"single-{kind}-{i + 1}", text_prompt(kind, TOPICS[kind][i]), n)
                    tok += r["timings"]["predicted_n"]
                    ms += r["timings"]["predicted_ms"]
                    self.texts[(f"{m['name']}/{drafting}", key, r["request"], pair)] = r["text"]
            met["single_write"] = 1000.0 * tok / ms
            rs, wall = self.burst(srv, run, [(f"conc-long-{i + 1}", longs[i], 1) for i in range(slots)])
            met["conc_read"] = sum(x["timings"]["prompt_n"] for x in rs) / wall
            tok = total = 0.0
            kinds = list(TOPICS)
            for b in range(cfg["conc_bursts"]):
                jobs = []
                for i in range(slots):
                    kind = kinds[i % len(kinds)]
                    # topics from the end of the list: the single run used the ones at its start
                    topic = TOPICS[kind][-1 - (b + i // len(kinds)) % len(TOPICS[kind])]
                    jobs.append((f"conc-{b + 1}-{i + 1}-{kind}", text_prompt(kind, topic), n))
                rs, wall = self.burst(srv, run, jobs)
                tok += sum(x["timings"]["predicted_n"] for x in rs)
                total += wall
            met["conc_write"] = tok / total

        self.load(m, drafting, key, f"pair{pair + 1}", work)

    # ------------------------------------------------------------------------------------------------------- checks
    def ask(self, srv: Server, run: dict[str, Any], name: str, text: str, images: list[bytes], n: int, exact: bool = False) -> str:
        m = self.model(run["model"])
        content: Any = [{"type": "image_url", "image_url": {"url": data_uri(x)}} for x in images] + [{"type": "text", "text": text}]
        body: dict[str, Any] = dict(messages=[{"role": "user", "content": content if images else text}], max_tokens=n, temperature=0,
                                    seed=self.cfg["seed"], cache_prompt=False)
        if m["chat_template_kwargs"]:
            body["chat_template_kwargs"] = m["chat_template_kwargs"]
        if exact:
            body["ignore_eos"] = True
        t0 = time.time()
        r = srv.call("/v1/chat/completions", body)
        msg = r["choices"][0]["message"]
        answer = msg.get("content") or ""
        self.record(dict(model=run["model"], drafting=run["drafting"], build=run["build"], run=run["tag"], request=name,
                         wall_s=round(time.time() - t0, 4), timings=r.get("timings"), text=answer, reasoning=msg.get("reasoning_content")))
        with self.lock:
            run["drafted"] += (r.get("timings") or {}).get("draft_n", 0)
        wrote = (r.get("usage") or {}).get("completion_tokens")
        if exact and wrote != n:
            raise RunFailed(f"{wrote} tokens written, not {n}")
        if not exact and not answer.strip() and msg.get("reasoning_content"):
            raise RunFailed("only reasoning, no answer (raise check_tokens or set chat_template_kwargs)")
        return answer

    def model(self, name: str) -> dict[str, Any]:
        return next(m for m in self.cfg["models"] if m["name"] == name)

    def check(self, run: dict[str, Any], group: str, name: str, ok: bool, detail: str = "") -> None:
        self.checks.append(dict(model=run["model"], build=run["build"], group=group, name=name, ok=ok, detail=detail))
        if not ok:
            self.say(f"  {group} {name} {run['build'].upper()}: FAILED, {detail}")

    def quality(self, model: dict[str, Any], key: str) -> None:
        mem = model["memory"]
        planned = ([("answers", c) for c in model["answers"]] + [("vision", c) for c in model["vision"]])
        n_done = len(self.checks)

        def work(srv: Server, run: dict[str, Any], props: Any) -> None:
            can_see = (props.get("modalities") or {}).get("vision", False)
            for group, c in planned:
                try:
                    if group == "vision" and not can_see:
                        raise RunFailed("the server has no image input (is --mmproj missing?)")
                    got = self.ask(srv, run, f"{group}-{c['name']}", c["ask"], c.get("data", []), model["check_tokens"])
                    ok = re.search(c["expect"], got, re.I | re.S) is not None
                    self.check(run, group, c["name"], ok, "" if ok else f"expected /{c['expect']}/, got \"{' '.join(got.split())[:120]}\"")
                except RunFailed as e:
                    self.check(run, group, c["name"], False, str(e))
                    if srv.died():
                        raise
            if mem:
                self.memory(srv, run, mem, can_see)

        run = self.load(model, model["drafting"][0], key, "checks", work)
        # what a crash or a failed load left undone has failed too
        done = {(c["group"], c["name"]) for c in self.checks[n_done:]}
        for group, name in [(g, c["name"]) for g, c in planned] + ([("memory", "all slots")] if mem else []):
            if (group, name) not in done:
                self.check(run, group, name, False, f"not run: {run['error']}")
        if not run["ok"] and all(c["ok"] for c in self.checks[n_done:]):
            self.check(run, "server", "healthy", False, run["error"])

    def memory(self, srv: Server, run: dict[str, Any], mem: dict[str, Any], can_see: bool) -> None:
        n_img, n_txt, n = mem["image_requests"], mem["text_requests"], mem["n_predict"]
        try:
            if n_img and not can_see:
                raise RunFailed("the server has no image input (is --mmproj missing?)")
            for rnd in range(mem["rounds"]):
                jobs: list[Any] = []
                for i in range(n_img):
                    pics = [big_image(mem["width"], mem["height"], 1000 * rnd + 10 * i + k) for k in range(mem["images_per_request"])]
                    jobs.append(lambda i=i, pics=pics: self.ask(srv, run, f"memory-{rnd + 1}-image-{i + 1}",
                                                                "Describe everything in this image in detail.", pics, n, exact=True))
                for i in range(n_txt):
                    toks = self.tokens(srv, 500 + 10 * rnd + i, mem["text_tokens"])
                    jobs.append(lambda i=i, toks=toks: self.complete(srv, run, f"memory-{rnd + 1}-text-{i + 1}", toks, n))
                res, _ = self.together(jobs)
                bad = [str(r) for r in res if isinstance(r, RunFailed)]
                if bad:
                    raise RunFailed(f"round {rnd + 1}: {len(bad)} of {len(jobs)} requests failed: {bad[0]}")
            self.complete(srv, run, "memory-after", "The quick brown fox", 16)
            if srv.problem():
                raise RunFailed(srv.problem())
            self.check(run, "memory", "all slots", True)
        except RunFailed as e:
            time.sleep(1)
            why = srv.problem()
            self.check(run, "memory", "all slots", False, str(e) + (f"; {why}" if why and why not in str(e) else ""))

    # ------------------------------------------------------------------------------------------------------ results
    def pairs(self, model: str, drafting: str, metric: str) -> list[tuple[float, float]]:
        out = []
        for p in range(self.cfg["pairs"]):
            v = [next((r["metrics"].get(metric) for r in self.runs if r["ok"] and (r["model"], r["drafting"], r["build"], r["tag"])
                       == (model, drafting, k, f"pair{p + 1}")), None) for k in "ab"]
            if v[0] and v[1]:
                out.append((v[0], v[1]))
        return out

    def verdict(self, prs: list[tuple[float, float]], up: bool) -> tuple[list[float], str]:
        """Change per pair in percent, plus = B is better, and what it means."""
        ch = [100.0 * ((b / a if up else a / b) - 1.0) for a, b in prs]
        g = self.cfg["gain_pct"]
        if len(ch) < self.cfg["pairs"]:
            return ch, "INCOMPLETE"
        return ch, "FASTER" if min(ch) >= g else "SLOWER" if max(ch) <= -g else "same"

    def summary(self, steps: list[str]) -> tuple[str, int]:
        cfg, lines, slower, incomplete = self.cfg, [], [], []
        lines += ["# A/B speed test", "", f"A = {self.info.get('a', 'never loaded')}, B = {self.info.get('b', 'never loaded')}. "
                  f"{cfg['pairs']} pairs, {cfg['slots']} slots, seed {cfg['seed']}, temperature {cfg['temperature']}. "
                  "Change per pair, plus = B is faster.", ""]
        for m in cfg["models"]:
            if "speed" in steps:
                for d in m["drafting"]:
                    lines += [f"## {m['name']}, drafting {d}", "", "| | A | B | change per pair | result |", "|---|---|---|---|---|"]
                    for key, label, unit, up in METRICS:
                        prs = self.pairs(m["name"], d, key)
                        ch, res = self.verdict(prs, up)
                        label = label.format(n=cfg["slots"])
                        if res == "SLOWER":
                            slower.append(f"{m['name']} (drafting {d}) {label}")
                        if res == "INCOMPLETE":
                            incomplete.append(f"{m['name']} (drafting {d}) {label}")
                        a, b = ([f"{statistics.mean(x[i] for x in prs):.2f} {unit}" for i in (0, 1)] if prs else ["-", "-"])
                        lines.append(f"| {label} | {a} | {b} | {' '.join(f'{x:+.1f}%' for x in ch) or '-'} | {res} |")
                    lines += ["", self.notes(m["name"], d), ""]
            mine = [c for c in self.checks if c["model"] == m["name"]]
            if mine:
                parts = []
                for group in dict.fromkeys(c["group"] for c in mine):
                    for k in "ab":
                        g = [c for c in mine if c["group"] == group and c["build"] == k]
                        if g:
                            parts.append(f"{group} {k.upper()} {sum(c['ok'] for c in g)}/{len(g)}")
                peak = [f"{r['build'].upper()} " + " + ".join(str(x) for x in r["peak_mib"].values()) + " MiB"
                        for r in self.runs if r["model"] == m["name"] and r["tag"] == "checks" and r.get("peak_mib")]
                lines += [f"{m['name']} checks: " + ", ".join(parts) + (f". Peak GPU memory: {', '.join(peak)}" if peak else "") + ".", ""]
        lines += ["## Result", ""]
        # a check that only the old build fails is worth knowing, but it is no fault of the new build
        real: list[str] = []
        old: list[str] = []
        for k in "ba":
            for group in ("answers", "vision", "memory", "server"):
                g = [c for c in self.checks if c["build"] == k and c["group"] == group]
                if g:
                    lines.append(f"- {group}, build {k.upper()}: {sum(c['ok'] for c in g)}/{len(g)}")
                (real if k == "b" else old).extend(f"{c['model']}, {group} {c['name']}: {c['detail']}" for c in g if not c["ok"])
        real += [f"{r['model']} (drafting {r['drafting']}), build {r['build'].upper()}, {r['tag']}: {r['error']}"
                 for r in self.runs if not r["ok"] and r["tag"] != "checks"]
        lines += [f"- FAILED: {f}" for f in real] + [f"- Old build A fails this, does not count: {f}" for f in old]
        lines += [f"- SLOWER: {s}" for s in slower]
        if incomplete:
            lines.append(f"- INCOMPLETE: {len(incomplete)} metrics have no full set of pairs")
        code = 1 if real or incomplete else 3 if slower else 0
        lines += ["", {0: "PASS: every check passed and nothing is slower.", 1: "FAIL: see above.",
                       3: f"SLOWER: every check passed, but {len(slower)} metric(s) are slower in every pair."}[code]]
        return "\n".join(lines) + "\n", code

    def notes(self, model: str, drafting: str) -> str:
        rs = [r for r in self.runs if (r["model"], r["drafting"]) == (model, drafting) and r["tag"] != "checks"]
        out = []
        both = [(k[2], k[3]) for k in self.texts if k[0] == f"{model}/{drafting}" and k[1] == "a"
                and (k[0], "b", k[2], k[3]) in self.texts]
        if both:
            same = sum(self.texts[(f"{model}/{drafting}", "a", *k)] == self.texts[(f"{model}/{drafting}", "b", *k)] for k in both)
            out.append(f"A and B wrote the same text in {same} of {len(both)} single requests")
        for label, key in (("start-up", "load_s"), ("mean GPU clock", "mean_clock_mhz")):
            v = {k: [r[key] for r in rs if r["build"] == k and r.get(key)] for k in "ab"}
            if v["a"] and v["b"]:
                unit = "s" if key == "load_s" else "MHz"
                out.append(f"{label} A {'/'.join(f'{x:g}' for x in v['a'])} {unit}, B {'/'.join(f'{x:g}' for x in v['b'])} {unit}")
        for k in "ab":
            d, acc = (sum(r[x] for r in rs if r["build"] == k) for x in ("drafted", "accepted"))
            if d:
                out.append(f"{k.upper()} accepted {100 * acc / d:.0f}% of its drafts")
        if drafting == "on" and rs and not any(r["drafted"] for r in rs):
            out.append("no tokens were drafted: these server arguments do not turn drafting on")
        return "; ".join(out) + "." if out else ""

    def save(self) -> None:
        with open(os.path.join(self.out, "runs.json"), "w") as f:
            json.dump(dict(builds=self.info, runs=self.runs, checks=self.checks), f, indent=1)

    def run(self, steps: list[str]) -> int:
        cfg, why = self.cfg, ""
        try:
            for m in cfg["models"]:
                if "speed" in steps:
                    for d in m["drafting"]:
                        self.say(f"{m['name']}, drafting {d}: speed")
                        for p in range(cfg["pairs"]):
                            for key in ("ab" if p % 2 == 0 else "ba"):
                                self.speed(m, d, p, key)
                if "checks" in steps:
                    self.say(f"{m['name']}: checks")
                    for key in "ab":
                        self.quality(m, key)
        except Stop as e:
            why = f"STOPPED: {e}"
        except KeyboardInterrupt:
            why = "STOPPED: interrupted"
        self.save()
        text, code = self.summary(steps)
        if why:
            text, code = text.rsplit("\n\n", 1)[0] + f"\n\n{why}. The results above are not complete.\n", 2
        with open(os.path.join(self.out, "summary.md"), "w") as f:
            f.write(text)
        out("\n" + text)
        return code


# --------------------------------------------------------------------------------------------------------------- config
def read_config(path: str, only: list[str]) -> dict[str, Any]:
    base = os.path.dirname(os.path.abspath(path))

    def at(p: str) -> str:
        return os.path.normpath(os.path.join(base, os.path.expanduser(p)))
    try:
        with open(path) as f:
            user = json.load(f)
    except (OSError, ValueError) as e:
        raise Stop(f"config: {e}")
    unknown = set(user) - set(DEFAULTS) - {"builds", "models", "same_build_ok"}
    if unknown:
        raise Stop(f"config: unknown key(s): {', '.join(sorted(unknown))}")
    cfg: dict[str, Any] = {**DEFAULTS, **user}
    cfg["gpus"] = str(cfg["gpus"])
    if cfg["host"] not in ("127.0.0.1", "localhost"):
        raise Stop("config: host must be 127.0.0.1, the test servers stay on this machine")
    if cfg["pairs"] < 1 or cfg["slots"] < 1:
        raise Stop("config: pairs and slots must be at least 1")
    if not 1 <= cfg["single_topics"] <= 2 or not 1 <= cfg["conc_bursts"] <= 2:
        raise Stop("config: single_topics and conc_bursts can be 1 or 2, so that no prompt repeats within one server load")
    builds = user.get("builds", {})
    if set(builds) != {"a", "b"}:
        raise Stop("config: builds needs \"a\" (old) and \"b\" (new)")
    for k, b in builds.items():
        exe = at(b["bin"])
        b["exe"] = os.path.join(exe, "llama-server") if os.path.isdir(exe) else exe
        if not os.path.isfile(b["exe"]) or not os.access(b["exe"], os.X_OK):
            raise Stop(f"build {k}: no llama-server at {b['exe']}")
        b["commit"], b["env"] = b.get("commit", ""), b.get("env", {})
        b["argv"] = shlex.split(b.get("args", "")) if isinstance(b.get("args", ""), str) else list(b["args"])
    names = [m.get("name", "") for m in user.get("models", [])]
    if not names or len(set(names)) != len(names) or "" in names:
        raise Stop("config: every model needs a name of its own")
    if set(only) - set(names):
        raise Stop(f"--only: no model {', '.join(sorted(set(only) - set(names)))} in the config")
    cfg["models"] = [m for m in user["models"] if not only or m["name"] in only]
    for m in cfg["models"]:
        bad = set(m) - set(PER_MODEL) - {"name", "args", "args_file", "env", "drafting"}
        if bad:
            raise Stop(f"config: model {m['name']}: unknown key(s): {', '.join(sorted(bad))}")
        for k in PER_MODEL:
            if k in ("memory",) and m.get(k, cfg[k]):
                m[k] = {**DEFAULTS[k], **(cfg[k] or {}), **(m.get(k) or {})}
            else:
                m.setdefault(k, cfg[k])
        raw = m.get("args", "")
        if m.get("args_file"):
            try:
                with open(at(m["args_file"])) as f:
                    raw = f.read()
            except OSError as e:
                raise Stop(f"config: model {m['name']}: {e}")
        argv = shlex.split(raw, comments=True) if isinstance(raw, str) else [str(x) for x in raw]
        if argv and os.path.basename(argv[0]).startswith("llama-server"):
            argv = argv[1:]
        if any(a.split("=", 1)[0] in ROUTER_FLAGS for a in argv):
            raise Stop(f"config: model {m['name']}: these are router arguments; use the ones of the model's own server")
        m["argv"] = strip_args(argv, DROP)
        m["env"] = {str(k): str(v) for k, v in m.get("env", {}).items() if not DROP_ENV.search(k)}
        for i, a in enumerate(m["argv"][:-1]):
            if a in ("-m", "--model", "--mmproj", "-mm", "-md", "--model-draft", "--spec-draft-model"):
                p = m["argv"][i + 1] = at(m["argv"][i + 1])
                if not os.path.isfile(p):
                    raise Stop(f"config: model {m['name']}: {a} file not found: {p}")
        m.setdefault("drafting", ["on"])
        if not m["drafting"] or set(m["drafting"]) - {"on", "off"}:
            raise Stop(f"config: model {m['name']}: drafting is a list of \"on\" (as the arguments say) and \"off\"")
        m["answers"] = ANSWERS if m["answers"] is None else m["answers"]
        m["vision"] = [dict(c) for c in (VISION if m["vision"] is None else m["vision"])]
        for c in m["vision"]:
            c["data"] = []
            for img in c["images"]:
                if img.startswith("@"):
                    c["data"].append(draw(img[1:]))
                else:
                    try:
                        with open(at(img), "rb") as fb:
                            c["data"].append(fb.read())
                    except OSError as e:
                        raise Stop(f"config: model {m['name']}: vision {c['name']}: {e}")
        mem = m["memory"]
        if mem and mem["image_requests"] + mem["text_requests"] != cfg["slots"]:
            raise Stop(f"config: model {m['name']}: memory: image_requests + text_requests must be {cfg['slots']}, one per slot")
    return cfg


def main() -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0], epilog="The top of this file explains the test.")
    ap.add_argument("config", nargs="?", help="JSON config (see --example-config)")
    ap.add_argument("--out", help="results directory, new or empty")
    ap.add_argument("--only", default="", help="comma list of model names from the config")
    ap.add_argument("--steps", default="speed,checks", help="speed, checks or both (default)")
    ap.add_argument("--check", action="store_true", help="check the config, port and GPUs, print the plan and load nothing")
    ap.add_argument("--example-config", action="store_true", help="print a config to start from")
    a = ap.parse_args()
    if a.example_config:
        out(json.dumps(EXAMPLE, indent=2))
        return 0
    if not a.config or not a.out:
        ap.error("a config and --out are needed")
    steps = [x for x in a.steps.split(",") if x]
    if not steps or set(steps) - {"speed", "checks"}:
        ap.error("--steps takes speed, checks or speed,checks")
    try:
        cfg = read_config(a.config, [x for x in a.only.split(",") if x])
        if port_answers(cfg["host"], cfg["port"]):
            raise Stop(f"port {cfg['port']} is in use by a server that this script did not start; nothing was touched")
        bench = Bench(cfg, a.out)
        bench.gpus.wait_free(cfg["gpu_idle_mib"], 0)
        n_speed = sum(len(m["drafting"]) for m in cfg["models"]) * 2 * cfg["pairs"] if "speed" in steps else 0
        n_check = 2 * len(cfg["models"]) if "checks" in steps else 0
        n_vis = sum(len(m["vision"]) for m in cfg["models"]) if "checks" in steps else 0
        out(f"{len(cfg['models'])} model(s): {n_speed} loads for speed, {n_check} for checks, {n_vis} image checks per build.")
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
    return bench.run(steps)


if __name__ == "__main__":
    sys.exit(main())
