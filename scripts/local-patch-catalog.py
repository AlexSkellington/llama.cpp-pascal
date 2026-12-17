#!/usr/bin/env python3
"""Catalog of this fork's local patches, read from the source: for every "local patch NNNN" comment, the switches
(environment variables) read near it, their default, and the log lines that can prove the patch ran.

Used by the patch_fire step of scripts/pascal-qwen-shapes-test.py; also runs alone:
    python3 scripts/local-patch-catalog.py [repo_root] > patches.json
It only reads files. A switch is tied to a patch when its getenv is within WINDOW lines of the patch's comment; a log line
is tied when it is within WINDOW lines of the comment or names the patch number. The default is
read from the common forms `e == nullptr || atoi(e) != 0` (on unless 0), `e && atoi(e) != 0` (off unless set) and
`env != nullptr ? atoi(env) : N`; anything else is "unknown"."""
import json, os, re, sys

WINDOW = 25
ROOTS = ("src", "ggml/src", "common", "tools/server")
EXTS = (".c", ".cpp", ".h", ".cu", ".cuh")
PATCH_RE = re.compile(r"local patch (\d{4})")
ENV_RE = re.compile(r'(?:getenv|llama_env_flag|llama_env_get|ggml_cuda_env_set|env_on|dsv41_env_on)\(\s*"([A-Z][A-Z0-9_]+)"')
LOG_RE = re.compile(r'(?:LLAMA_LOG_(INFO|WARN|ERROR|DEBUG)|GGML_LOG_(INFO|WARN|ERROR|DEBUG)|LOG_(INF|WRN|ERR|DBG)|SRV_(INF|WRN|ERR|DBG)|fprintf\(stderr)\s*\(?\s*,?\s*"((?:[^"\\]|\\.)*)"')


def default_of(lines, i):
    s = " ".join(lines[i:i + 3])
    if re.search(r"(==\s*nullptr|!\s*e\b|!\s*env\b)\s*\|\|", s):
        return "on"
    if re.search(r"(e|env)\s*(!=\s*nullptr\s*)?&&\s*(atoi|std::atoi|strcmp|\*)", s) or "!= nullptr)" in s and "&&" in s:
        return "off"
    m = re.search(r"\?\s*(?:std::)?atoi\([^)]*\)\s*:\s*(-?\d+)", s)
    if m:
        return "value, default " + m.group(1)
    if "llama_env_flag" in s:
        m = re.search(r'llama_env_flag\([^,]+,[^,]+,\s*(true|false)\)', s)
        if m:
            return "on" if m.group(1) == "true" else "off"
    if "ggml_cuda_env_set" in s:
        return "off"
    return "unknown"


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    patches = {}
    for r in ROOTS:
        for dp, _, fns in os.walk(os.path.join(root, r)):
            for fn in fns:
                if not fn.endswith(EXTS):
                    continue
                path = os.path.join(dp, fn)
                rel = os.path.relpath(path, root)
                try:
                    lines = open(path, encoding="utf-8", errors="replace").read().split("\n")
                except OSError:
                    continue
                envs = [(i, m.group(1)) for i, l in enumerate(lines) for m in ENV_RE.finditer(l)]
                logs = [(i, m.group(5)) for i, l in enumerate(lines) for m in LOG_RE.finditer(l)]
                for i, l in enumerate(lines):
                    for m in PATCH_RE.finditer(l):
                        pid = m.group(1)
                        p = patches.setdefault(pid, {"id": pid, "where": [], "switches": {}, "logs": [], "about": ""})
                        p["where"].append(f"{rel}:{i + 1}")
                        if not p["about"]:
                            p["about"] = l.split(m.group(0), 1)[1].lstrip(":) ").strip()[:160]
                        for j, name in envs:
                            if abs(j - i) <= WINDOW and name not in p["switches"]:
                                p["switches"][name] = default_of(lines, j)
                        for j, text in logs:
                            if abs(j - i) <= WINDOW or f"({pid})" in text or f" {pid}" in text:
                                if text not in p["logs"]:
                                    p["logs"].append(text)
    out = sorted(patches.values(), key=lambda p: p["id"])
    json.dump(out, sys.stdout, indent=1)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
