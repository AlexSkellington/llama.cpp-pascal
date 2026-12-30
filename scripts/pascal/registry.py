#!/usr/bin/env python3
"""Load the Pascal category registry and expose its combined view.

Category files own patch entries and switches. The root tables keep metadata
and the compatibility shape of the combined view. --combined writes a JSON view to stdout.
--update and --check use the existing code and documentation validators.
"""
import argparse
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs/backend/pascal"
DIRECTORY = DOCS / "registry"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    current = path.read_text(encoding="utf-8")
    if json.loads(current) != value:
        path.write_text(json.dumps(value, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


class Registry:
    def __init__(self):
        self.legacy_patches = read_json(DOCS / "patches.json")
        self.legacy_switches = read_json(DOCS / "switches.json")
        self.modules = {p.stem: read_json(p) for p in sorted(DIRECTORY.glob("*.json"))}

        for category, module in self.modules.items():
            if category not in self.legacy_switches["categories"]:
                raise ValueError(f"unknown Pascal registry category: {category}")
            if module.get("category") != category:
                raise ValueError(f"{category}.json: category must match the file name")
            for key in ("patches", "switches"):
                if any(row.get("category") != category for row in module[key]):
                    raise ValueError(f"{category}.json: {key} contains a row owned by another category")

        self.patches = {
            **self.legacy_patches,
            "patches": self.legacy_patches["patches"] + self.module_rows("patches"),
        }
        self.switches = {
            **self.legacy_switches,
            "switches": self.legacy_switches["switches"] + self.module_rows("switches"),
        }
        patch_ids = [p["id"] for p in self.patches["patches"]]
        aliases = [alias for p in self.patches["patches"] for alias in p.get("legacy_probes", ())]
        for what, keys in (
            ("patch or legacy probe", patch_ids + aliases),
            ("switch", [s["name"] for s in self.switches["switches"]]),
        ):
            duplicates = sorted(k for k, count in Counter(keys).items() if count != 1)
            if duplicates:
                raise ValueError(f"duplicate {what}: {', '.join(duplicates)}")
        known = set(patch_ids)
        for category, module in self.modules.items():
            for switch in module["switches"]:
                refs = {ref.strip() for ref in switch["patch"].split(",")}
                unknown = refs - known
                if unknown:
                    raise ValueError(f"{category}.json: unknown patch {', '.join(sorted(unknown))}")
            for patch in module["patches"]:
                if patch["state"] == "consolidated" and not patch.get("legacy_probes"):
                    raise ValueError(f"{category}.json: missing historical IDs for {patch['id']}")
                self.validate_modes(category, patch)

    @staticmethod
    def validate_modes(category, patch):
        modes = patch.get("modes")
        if modes is None:
            return
        if (not modes or any(not isinstance(m, str) or not re.fullmatch(r"[a-z][a-z0-9_-]*", m) for m in modes)
                or len(modes) != len(set(modes)) or "off" not in modes or patch.get("default_mode") not in modes):
            raise ValueError(f"{category}.json: invalid modes or default for {patch['id']}")

    def module_rows(self, key):
        return [row for module in self.modules.values() for row in module[key]]

    def save(self):
        write_json(DOCS / "patches.json", self.legacy_patches)
        write_json(DOCS / "switches.json", self.legacy_switches)
        for category, module in self.modules.items():
            write_json(DIRECTORY / f"{category}.json", module)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--combined", action="store_true")
    actions.add_argument("--check", action="store_true")
    actions.add_argument("--update", action="store_true")
    parser.add_argument("--base", help="upstream reference for the switch validator")
    args = parser.parse_args()
    if args.combined:
        registry = Registry()
        sys.stdout.write(str(json.dumps({"patches": registry.patches, "switches": registry.switches}, ensure_ascii=False, indent=1)) + "\n")
        return 0
    failed = False
    for name in ("patches", "switches"):
        command = [sys.executable, str(Path(__file__).with_name(f"{name}.py"))]
        if args.update:
            command.append("--update")
        if name == "switches" and args.base:
            command.extend(("--base", args.base))
        failed |= subprocess.run(command, cwd=ROOT).returncode != 0
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
