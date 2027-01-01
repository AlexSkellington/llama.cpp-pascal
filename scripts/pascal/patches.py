#!/usr/bin/env python3
"""Pascal patch table check (Alex_C.T fork).

The legacy patch table and per-category registry describe the patches of this fork. Every patch needs a name, a description,
a switch and a probe (PASCAL_FIRED in the code, see ggml/include/ggml-pascal.h):

  python3 scripts/pascal/patches.py            check the table against the code; exit 1 on a problem
  python3 scripts/pascal/patches.py --update   rewrite the patch tables in the category pages from the category registry
  python3 scripts/pascal/patches.py --todo     list what each older patch still lacks

A patch inside a GPU kernel cannot be switched while the server runs: its switch is "build: -D<macro>" (pass it with
-DCMAKE_CUDA_FLAGS=-D<macro>) and PASCAL_FIRED counts the launches of that kernel. "no_switch" says why a row has none. Every other active patch has to use PASCAL_ON, so LLAMA_PASCAL_OFF reaches it.

"todo" in a row names the parts an older patch still lacks. The number of open parts may only go down (max_todo), so a
new patch has to be complete. Consolidated entries group legacy IDs without
introducing a new runtime control. The original probes are still validated by name.

The check also refuses agent names in the files of this fork: they are signed by their owner only.
"""
import re
import subprocess
import sys
from registry import DOCS, ROOT, Registry

CODE = ["*.c", "*.cpp", "*.cu", "*.cuh", "*.h"]
# this fork is signed by its owner only: no agent names in its own files (split, so that this line is not a hit itself)
AGENTS = "cla" "ude|cod" "ex|gem" "ini|du" "et"
OWN = ["docs/backend/pascal*", "docs/backend/CUDA-pascal*", "scripts/pascal", ":(glob)**/pascal/**"]
HEAD = "| id | name | what it does | switch | probe | state |\n|---|---|---|---|---|---|\n"


def used(macro):
    """ids the code passes to PASCAL_ON / PASCAL_FIRED (the registry itself and its test left out)"""
    r = subprocess.run(["git", "-C", str(ROOT), "grep", "-hE", macro + r'\("', "--", *CODE,
                        ":!ggml/include/ggml-pascal.h", ":!tests/pascal/diag/test-patch-registry.cpp"],
                       capture_output=True, text=True)
    return set(re.findall(macro + r'\("([^"]+)"', r.stdout))


def needs_all(p):
    """merged, archived and inactive rows keep their history, but are not a patch of their own"""
    return not p.get("part_of") and p["state"] in ("default-on", "opt-in", "new", "always on")


def lacks(p, on, fired):
    out = [] if p["name"] and p["name"] != p["id"] else ["name"]
    out += [] if len(p["description"]) >= 30 else ["description"]
    out += [] if p["id"] in on or p.get("no_switch") or any(s.startswith("build:") for s in p["switch"]) else ["switch"]
    return out + ([] if p["id"] in fired else ["probe"])


def rows(patches, on, fired):
    out = HEAD
    legacy = []
    for p in patches:
        sw = [f"`{s}`" for s in p["switch"]]
        if p["id"] in on:
            opt_in = p["state"] == "opt-in" and not any(s.startswith("--") for s in p["switch"])
            sw.append(f"`LLAMA_PASCAL_{'ON' if opt_in else 'OFF'}={p['id']}`")
        if p.get("no_switch"):
            sw.append("none, " + p["no_switch"])
        state = f"part of {p['part_of']}" if p.get("part_of") else p["state"]
        aliases = p.get("legacy_probes", ())
        probe = "yes" if p["id"] in fired else "legacy" if fired.intersection(aliases) else "-"
        cells = (p["id"], p["name"], p["description"], ", ".join(sw) or "-", probe, state)
        if aliases:
            ids = ", ".join(f"`{alias}`" for alias in aliases)
            legacy.append(f"- `{p['id']}` owns {ids}\n")
        out += "| " + " | ".join(str(c).replace("|", "\\|") for c in cells) + " |\n"
    if legacy:
        out += "\nHistorical IDs and legacy probe aliases\n\n" + "".join(legacy)
    return out


def main():
    registry = Registry()
    table = registry.patches
    patches = table["patches"]
    update = "--update" in sys.argv
    on, fired = used("PASCAL_ON"), used("PASCAL_FIRED")
    mode, mode_fired = used("PASCAL_MODE"), used("PASCAL_FIRED_MODE")
    on |= mode
    fired |= mode_fired
    ids = [p["id"] for p in patches]
    bad = [f"{i} is listed twice" for i in sorted({i for i in ids if ids.count(i) > 1})]
    aliases = {alias for p in patches for alias in p.get("legacy_probes", ())}
    bad += [f"{i} is used in the code but is absent from the registry" for i in sorted((on | fired) - set(ids) - aliases)]
    mode_ids = {p["id"] for p in patches if p.get("modes")}
    bad += [f"{i}: missing mode selection or mode-specific probe" for i in sorted(mode_ids - (mode & mode_fired))]
    bad += [f"{i}: mode probe has no modes in the registry" for i in sorted((mode | mode_fired) - mode_ids)]
    for p in patches:
        for s in p["switch"] + p.get("legacy_controls", []):
            macro = re.match(r"build: -D(\w+)", s)
            if macro and subprocess.run(["git", "-C", str(ROOT), "grep", "-qw", macro[1], "--", *CODE]).returncode:
                bad.append(f"{p['id']}: build switch {macro[1]} is not in the code")
    names = subprocess.run(["git", "-C", str(ROOT), "grep", "-nIwiE", AGENTS, "--", *OWN], capture_output=True, text=True, encoding="utf-8").stdout
    bad += [f"agent name: {line[:160]}" for line in names.splitlines()]
    count = 0
    for p in patches:
        want = lacks(p, on, fired) if needs_all(p) else []
        count += len(want)
        if update:
            p.pop("todo", None)
            p.update({"todo": want} if want else {})
        elif want != p.get("todo", []):
            bad.append(f"{p['id']} ({p['category']}): lacks {want or 'nothing'}, todo says {p.get('todo', [])}")
        if "--todo" in sys.argv and want:
            sys.stdout.write(f"{p['category']:10} {p['id']:28} {', '.join(want)}\n")
    if count > table["max_todo"]:
        bad.append(f"{count} open parts, {table['max_todo']} allowed: a new patch needs a name, a description, a switch and a probe")
    for c in sorted({p["category"] for p in patches}):
        page = DOCS / f"{c}.md"
        old = page.read_text(encoding="utf-8")
        where = f"registry/{c}.json" if c in registry.modules else "patches.json"
        text = f"\n## Patches\n\nFrom [{where}]({where}), written by `scripts/pascal/patches.py --update`.\n\n"
        text += rows([p for p in patches if p["category"] == c], on, fired)
        new = re.sub(r"\n## Patches\n.*?(?=\n## |\Z)", lambda _: text, old, count=1, flags=re.S)
        if update:
            page.write_text(new, encoding="utf-8")
        elif new != old:
            bad.append(f"{page.name} differs from the Pascal registry: run with --update")
    if update:
        registry.legacy_patches["max_todo"] = min(table["max_todo"], count)
        registry.save()
    for b in bad:
        sys.stdout.write(b + "\n")
    own = sum(map(needs_all, patches))
    sys.stdout.write(f"{len(patches)} patches, {own} active on their own, {count} open parts, {len(bad)} problem(s)\n")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
