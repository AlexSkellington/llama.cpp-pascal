#!/usr/bin/env python3
"""Pascal switch registry check (Alex_C.T fork, D5).

docs/backend/pascal/switches.json is the one table of every environment switch and build macro this fork adds on
top of upstream (name, kind, default, category, patch, meaning, read_at). This script keeps it honest:

  python3 scripts/pascal/switches.py            check: every fork-only switch the code reads is in the table,
                                                every table row is still read where it says; exit 1 otherwise
  python3 scripts/pascal/switches.py --update   rewrite read_at from the current tree (keeps every other field)
  python3 scripts/pascal/switches.py --list [CATEGORY]   print name, default and meaning

"Fork-only" = read in this tree but not in the upstream merge base (git merge-base HEAD upstream/master, or
--base REF). Reads are getenv("X"), and the fork helpers kd_env_on("X") / set_env("X")
and llama_env_get / llama_env_flag("X", "OLD_X").
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TABLE = ROOT / "docs/backend/pascal/switches.json"
READ = re.compile(r'\b(?:getenv|kd_env_on|kd_env_int|set_env)\s*\(\s*"([A-Z][A-Z0-9_]+)"')
# llama_env_get("NEW", "OLD") / llama_env_flag("NEW", "OLD", def): both the name and its older name are reads
RENAMED = re.compile(r'\bllama_env_(?:get|flag)\s*\(\s*"([A-Z][A-Z0-9_]+)"\s*,\s*"([A-Z][A-Z0-9_]+)"')
EXTS = (".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hpp")


def git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], check=True, capture_output=True, text=True).stdout


def reads(ref=None):
    """{name: [path:line, ...]} for the working tree (ref None) or a commit."""
    out = {}
    if ref is None:
        files = [p for p in git("ls-files").splitlines() if p.endswith(EXTS)]
        for f in files:
            try:
                text = (ROOT / f).read_text(errors="replace")
            except OSError:
                continue
            for i, line in enumerate(text.splitlines(), 1):
                for m in READ.finditer(line):
                    out.setdefault(m.group(1), []).append(f"{f}:{i}")
                for m in RENAMED.finditer(line):
                    for name in m.groups():
                        out.setdefault(name, []).append(f"{f}:{i}")
    else:
        pat = r'(getenv|kd_env_on|kd_env_int|set_env)[[:space:]]*\([[:space:]]*"[A-Z][A-Z0-9_]+"'
        grep = subprocess.run(["git", "-C", str(ROOT), "grep", "-hoE", pat, ref, "--", *[f"*{e}" for e in EXTS]],
                              capture_output=True, text=True).stdout
        out = {m.group(1): [] for m in READ.finditer(grep)}
    return out


def macros(table):
    """Build macros are checked by presence of the name anywhere in the source (no getenv)."""
    missing = []
    for r in table:
        if r["kind"] != "env":
            first = r["name"].split("/")[0]          # "LP72_NW/RPB/MMAX" names several macros of one family
            hit = subprocess.run(["git", "-C", str(ROOT), "grep", "-qw", first, "--", *[f"*{e}" for e in EXTS]])
            if hit.returncode:
                missing.append(r["name"])
    return missing


def cell(v):
    return str(v).replace("|", "\\|")


def markdown(table):
    """switches.md: the intro kept from the file, then one table per category, generated from switches.json."""
    md = (ROOT / "docs/backend/pascal/switches.md").read_text()
    intro = md.split("\n## ", 1)[0].rstrip() + "\n"
    out = [intro]
    for name, what in table["categories"].items():
        rows = [r for r in table["switches"] if r["category"] == name]
        if not rows:
            continue
        out.append(f"\n## {name}\n\n{what}. Page: [{name}.md]({name}.md).\n\n"
                   "| switch | kind | default | patch | meaning | read at | origin | source |\n"
                   "|---|---|---|---|---|---|---|---|\n")
        for r in rows:
            at = "<br>".join(f"`{x}`" for x in r["read_at"]) or "-"
            out.append(f"| `{r['name']}` | {r['kind']} | {cell(r['default'])} | {cell(r['patch'])} | "
                       f"{cell(r['meaning'])} | {at} | {r['origin']} | {r['source']} |\n")
    return "".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", help="upstream ref (default: merge-base HEAD upstream/master)")
    ap.add_argument("--update", action="store_true")
    ap.add_argument("--list", nargs="?", const="", metavar="CATEGORY")
    a = ap.parse_args()
    table = json.loads(TABLE.read_text())
    rows = table["switches"]
    if a.list is not None:
        for r in rows:
            if a.list in ("", r["category"]):
                sys.stdout.write(f'{r["category"]:10} {r["name"]:42} {r["default"]:28.28} {r["meaning"][:90]}' + "\n")
        return 0
    base = a.base or git("merge-base", "HEAD", "upstream/master").strip()
    now, up = reads(), reads(base)
    fork = {n: locs for n, locs in now.items() if n not in up}
    by_name = {r["name"]: r for r in rows}
    bad = 0
    for n in sorted(set(fork) - set(by_name)):
        sys.stdout.write(f"NOT IN TABLE: {n} read at {', '.join(fork[n][:3])}" + "\n")
        bad += 1
    for r in rows:
        if r["kind"] == "env" and r["name"] not in fork:
            sys.stdout.write(f"STALE ROW: {r['name']} is no longer read (or upstream reads it too)" + "\n")
            bad += 1
        elif r["kind"] == "env" and sorted(r["read_at"]) != sorted(fork[r["name"]]):
            if a.update:
                r["read_at"] = fork[r["name"]]
            else:
                sys.stdout.write(f"MOVED: {r['name']} read at {', '.join(fork[r['name']][:3])} (table: {', '.join(r['read_at'][:3])})" + "\n")
                bad += 1
    for n in macros(rows):
        sys.stdout.write(f"STALE MACRO: {n} not found in the source" + "\n")
        bad += 1
    if not a.update and (ROOT / "docs/backend/pascal/switches.md").read_text() != markdown(table):
        sys.stdout.write("switches.md differs from switches.json: run with --update" + "\n")
        bad += 1
    if a.update:
        table["generated_from"]["tree"] = "pascal " + git("rev-parse", "--short=9", "HEAD").strip()
        table["generated_from"]["upstream_base"] = base[:9]
        TABLE.write_text(json.dumps(table, indent=1, ensure_ascii=False) + "\n")
        (ROOT / "docs/backend/pascal/switches.md").write_text(markdown(table))
        sys.stdout.write(f"read_at refreshed for {len(rows)} rows (base {base[:9]})" + "\n")
        bad = sum(1 for n in fork if n not in by_name) + sum(1 for r in rows if r["kind"] == "env" and r["name"] not in fork)
    sys.stdout.write(f"{len(rows)} rows, {len(fork)} fork-only switches read in the tree, {bad} problem(s)" + "\n")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
