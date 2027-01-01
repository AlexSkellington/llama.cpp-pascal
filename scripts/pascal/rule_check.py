#!/usr/bin/env python3
"""Pascal arithmetic and zero-spill rule check (Alex_C.T fork).

Kernels for sm_61 compute with DP4A (everything INT8), DP2A (INT16 only), FP32 and INT32 multiply-add only, and must have zero
register/local-memory spills (docs/backend/pascal/README.md). This script reads the machine code and resource usage the compiler
made, not the source, and reports every kernel that breaks either rule:

  python3 scripts/pascal/rule_check.py BUILD_DIR       every *.cu.o of a build (names the source of each kernel)
  python3 scripts/pascal/rule_check.py libggml-cuda.so one or more libraries, objects or cubins
    --list      every breaking kernel with its template arguments, opcodes and length
    --notes     also what is allowed but worth a look (see NOTES)
    --update    write the kernels that break the rule now to rule-check.json (rows of sources that were not built stay)
    --ran FILE  the model parts of a GGML_CUDA_KERNEL_REPORT file with what their kernels compute with: the breaks, the sums and what ran on the
                processor, every part with --list; exit 1 when one breaks the rule
    --selftest  compile tests/pascal/diag/rule-check.cu and check that each kernel in it gets the right verdict

docs/backend/pascal/rule-check.json holds the breaks that are known. Exit 1: a kernel breaks the rule and is not in it, or more
instances of a known one do. Exit 2: nothing could be checked. A known break that is gone is only reported: run --update then.

What counts as a break:
  fp64   D* opcodes, every opcode with an F64 operand (conversions and atomics too) and the 64-bit MUFU steps
  fp16   H* opcodes. F2F between F16 and F32 is no break: that is how a stored F16 value becomes FP32 and back
  video  V* opcodes, the SIMD integer instructions other than DP2A and DP4A
  new    an opcode this script does not know: put it in OK or in a kind
  spill  STACK > 0 or LOCAL > 0 in cuobjdump -res-usage on an active kernel (unreachable NO_DEVICE_CODE trap stubs with BPT.TRAP
         and no LDL/EXIT are excluded)

BF16 and FP8 have no opcode on sm_61. Their values are converted with shifts and computed in FP32, so the machine code cannot
show them. 64-bit addresses are no break either: they are pairs of INT32 instructions.

Needs cuobjdump from the CUDA 12 toolkit (in PATH, or beside CUDACXX) and reads sm_61 code only.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TABLE = ROOT / "docs/backend/pascal/rule-check.json"
SELFTEST = ROOT / "tests/pascal/diag/rule-check.cu"

# one instruction of cuobjdump -sass: "/*0038*/  @P0 FFMA.FTZ R0, ...", a dual-issued pair starts with "{"
LINE = re.compile(r"^\s*(?:Function : (?P<fn>\S+)|/\*[0-9a-f]{4,}\*/\s+(?:\{\s*)?(?:@!?\w+\s+)?(?P<op>[A-Z]\w*)(?P<mod>[.\w]*))", re.M)
# per-function resource usage from cuobjdump -res-usage
RES = re.compile(r"^\s*Function\s+(?P<fn>\S+):\s*\n\s*REG:(?P<reg>\d+)\s+STACK:(?P<stack>\d+)\s+SHARED:(?P<shared>\d+)\s+LOCAL:(?P<local>\d+)", re.M)

OK = set("""
    FADD FADD32I FCHK FCMP FFMA FFMA32I FMNMX FMUL FMUL32I FSET FSETP FSWZADD MUFU RRO IDP
    BFE BFI FLO IADD IADD3 IADD32I ICMP IMAD IMAD32I IMADSP IMNMX IMUL IMUL32I ISCADD ISCADD32I ISET ISETP LEA LOP LOP3 LOP32I
    POPC SHF SHL SHR XMAD F2F F2I I2F I2I MOV MOV32I PRMT SEL SHFL CSET CSETP PSET PSETP P2R R2P
    LD LDC LDG LDL LDS ST STG STL STS ATOM ATOMS RED CCTL CCTLL MEMBAR
    BRA BRX JMP JMX SSY SYNC CAL JCAL PRET RET BRK PBK CONT PCNT EXIT PEXIT BPT KIL NOP CS2R S2R B2R R2B BAR VOTE DEPBAR
    TEX TEXS TLD TLDS TLD4 TLD4S TXQ TXD TMML SULD SUST SUATOM SURED SUEAU SUBFM SUCLAMP
""".split())
FP64 = {"DADD", "DFMA", "DMNMX", "DMUL", "DSET", "DSETP"}
FP16 = {"HADD2", "HADD2_32I", "HFMA2", "HFMA2_32I", "HMUL2", "HMUL2_32I", "HSET2", "HSETP2"}
VIDEO = {"VABSDIFF", "VABSDIFF4", "VADD", "VMAD", "VMNMX", "VSET", "VSETP", "VSHL", "VSHR"}
KINDS = ("fp64", "fp16", "video", "new", "spill")
NOTES = {
    "int64-div": "a 64-bit integer division (32-bit when both values fit, else a long routine)",
    "no-dp": "a matmul or attention kernel without DP4A or DP2A",
}
MATMUL = re.compile(r"^(?!.*(fixup|combine|quantize|norm)).*(mul_mat|mmvq|mmq|mmvf|mmf|flash_attn|fattn)", re.I)


def kind(op, mod):
    if op in FP64 or ".F64" in mod or "64H" in mod:
        return "fp64"
    if op in FP16:
        return "fp16"
    if op in VIDEO:
        return "video"
    return None if op in OK else "new"


def scan(text):
    """[(mangled name, instructions, {opcode: count}, (reg, stack, local))] of a cuobjdump -res-usage -sass listing"""
    res = {m["fn"]: (int(m["reg"]), int(m["stack"]), int(m["local"])) for m in RES.finditer(text)}
    out = []
    for m in LINE.finditer(text):
        if m["fn"]:
            out.append((m["fn"], Counter()))
        elif out:
            out[-1][1][m["op"] + m["mod"]] += 1
    return [(f, sum(n for o, n in c.items() if o != "NOP"), dict(c), res.get(f, (0, 0, 0))) for f, c in out]


def dump(args):
    tool, path = args
    r = subprocess.run([tool, "-arch", "sm_61", "-res-usage", "-sass", str(path)], capture_output=True, text=True, errors="replace")
    return scan(r.stdout), r.returncode, r.stderr.strip()


def find_tool(name):
    cxx = os.environ.get("CUDACXX") or os.environ.get("NVCC") or ""
    if name == "nvcc" and cxx:
        return cxx
    beside = [str(Path(p).resolve().parent) for p in (cxx, shutil.which("nvcc")) if p]
    return shutil.which(name) or shutil.which(name, path=os.pathsep.join(beside))


def demangle(names):
    tool = shutil.which("c++filt") or find_tool("cu++filt")
    if not tool:
        return dict(zip(names, names))
    r = subprocess.run([tool], input="\n".join(names), capture_output=True, text=True, check=True)
    return dict(zip(names, (re.sub(r"_INTERNAL_[0-9a-f]+_\w+?_cu_[0-9a-f]+(_\d+)?::", "", x) for x in r.stdout.splitlines())))


def base(name):
    """the kernel name without return type, template arguments and parameters"""
    name = name.replace("(anonymous namespace)::", "")
    out, depth = "", 0
    for c in name:
        depth += c in "<("
        if c == "(" and depth == 1:
            break
        if not depth:
            out += c
        depth -= c in ">)"
    return out.split()[-1] if out.split() else name


def collect(paths, tool):
    """([{source, name, base, len, ops}, ...], {source, ...}): every sm_61 function in the given files and build directories"""
    files = []
    for p in map(Path, paths):
        if not p.exists():
            sys.exit(f"{p} does not exist")
        files += sorted(p.rglob("*.cu.o")) + sorted(p.rglob("*.cu.obj")) if p.is_dir() else [p]
    with tempfile.TemporaryDirectory() as tmp:
        jobs = []   # (source, file)
        for i, f in enumerate(files):
            src = re.sub(r"\.o(bj)?$", "", f.name) if ".cu.o" in f.name else "-"
            if src != "-" or f.suffix == ".cubin":
                jobs.append((src, f))
                continue
            d = Path(tmp) / str(i)   # a library holds one cubin per source: take them apart, they are read in parallel
            d.mkdir()
            subprocess.run([tool, "-arch", "sm_61", "-xelf", "all", str(f.resolve())], cwd=d, capture_output=True, text=True)
            jobs += [("-", c) for c in sorted(d.iterdir())]
        with ProcessPoolExecutor() as pool:
            found = list(pool.map(dump, [(tool, f) for _, f in jobs], chunksize=1))
    bad = [f"{f.name}: {err or 'cuobjdump failed'}" for (_, f), (fns, rc, err) in zip(jobs, found) if rc and not fns]
    # a source without kernels has no sm_61 code: cuobjdump says so and that is fine
    bad = [b for b in bad if "does not contain device code" not in b]
    if bad:
        sys.exit("\n".join(bad))
    names = demangle(sorted({f for fns, _, _ in found for f, _, _, _ in fns}))
    kernels = [{"source": s, "symbol": f, "name": names[f], "base": base(names[f]), "len": n, "ops": ops,
                "reg": r[0], "stack": r[1], "local": r[2]}
               for (s, _), (fns, _, _) in zip(jobs, found) for f, n, ops, r in fns]
    return kernels, {s for s, _ in jobs}


def is_trap_stub(k):
    """NO_DEVICE_CODE / unreachable trap stub: formats a printf error frame and traps without returning or reading local memory."""
    ops = k["ops"]
    return (
        k["local"] == 0
        and any(o.startswith("BPT") for o in ops)
        and not any(o.startswith("LDL") for o in ops)
        and "EXIT" not in ops
    )


def judge(k):
    """({kind: {opcode: count}}, [note, ...]) of one function"""
    broken = {}
    for op, n in k["ops"].items():
        kd = kind(op.split(".")[0], op)
        if kd:
            broken.setdefault(kd, {})[op] = n
    if (k["stack"] or k["local"]) and not is_trap_stub(k):
        sp = {}
        if k["stack"]:
            sp["stack-bytes"] = k["stack"]
        if k["local"]:
            sp["local-bytes"] = k["local"]
        broken["spill"] = sp
    notes = ["int64-div"] if any(re.match(r"I2F.*\.U64", o) for o in k["ops"]) and any(o.startswith("F2I.U64") for o in k["ops"]) else []
    if MATMUL.search(k["base"]) and any(o.startswith("FFMA") for o in k["ops"]) and not any(o.startswith("IDP") for o in k["ops"]):
        notes.append("no-dp")
    return broken, notes


FAMILY = [("DP4A (INT8)", r"IDP\.4A"), ("DP2A (INT16)", r"IDP\.2A"), ("FP32", r"F(ADD|MUL|FMA|MNMX)|MUFU"), ("INT32", r"XMAD|IMAD"), ("reads F16", r"F2F\.F32\.F16"), ("stores F16", r"F2F\.F16")]


def ran(path, kernels, full):
    """prints one report of GGML_CUDA_KERNEL_REPORT (full: every part, else the breaks and the sums); returns the number of parts whose kernel breaks the rule"""
    by = {k["symbol"]: k for k in kernels}
    rows, cpu, sums, bad = {}, Counter(), Counter(), 0
    for line in Path(path).read_text(encoding="utf-8").splitlines()[1:]:
        n, where, op, part, fmt, symbol = line.split("\t")
        if where == "processor":
            cpu[op, part, fmt] += int(n)
        else:
            rows.setdefault((part, op, fmt, symbol), Counter())[where] += int(n)
    say(f"== {path}: {len(rows)} parts on the cards, {len(cpu)} on the processor")
    for (part, op, fmt, symbol), where in sorted(rows.items()):
        k = by.get(symbol)
        broken = judge(k)[0] if k else {}
        uses = [f for f, p in FAMILY if k and any(re.match(p, o) for o in k["ops"])]
        slow = k and re.match(r"i?q\d", fmt) and MATMUL.search(k["base"]) and not any(o.startswith("IDP") for o in k["ops"])   # quantized, but no DP4A or DP2A
        bad += bool(broken or slow) or not k
        flag = "BREAK " + ", ".join(f"{n} {o}" for ops in broken.values() for o, n in ops.items()) if broken else "NO DP4A OR DP2A" if slow else "ok" if k else "NOT IN THIS BUILD"
        sums[("matrix, " if MATMUL.search(k["base"]) and fmt[:1] in "qi" else "other, ") + ", ".join(uses or ["moves data only"]) if k else "unknown"] += 1
        if full or flag != "ok":
            say(f"{flag:<5} {part} [{op}, {fmt}]: {', '.join(uses) or 'moves data only'} | {k['base'] if k else symbol} | {sum(where.values())} launches")
    for what, n in sums.most_common():
        say(f"{n:6d} x {what}")
    for (op, part, fmt), n in sorted(cpu.items()):
        say(f"processor: {part} [{op}, {fmt}] {n} times")
    return bad


def say(text):
    sys.stdout.write(text + "\n")


def selftest(tool):
    nvcc = find_tool("nvcc")
    if not nvcc:
        sys.exit("nvcc not found: set CUDACXX")
    with tempfile.TemporaryDirectory() as tmp:
        obj = Path(tmp) / "rule-check.cu.o"
        host = ["-ccbin", os.environ["CUDAHOSTCXX"]] if os.environ.get("CUDAHOSTCXX") else []
        flags = ["-O3", "-use_fast_math", "-std=c++17", "-Wno-deprecated-declarations", "--generate-code=arch=compute_61,code=[sm_61]"]
        subprocess.run([nvcc, *host, *flags, "-c", str(SELFTEST), "-o", str(obj)], check=True)
        kernels, _ = collect([obj], tool)
    wrong = 0
    for k in kernels:
        want = k["base"].split("_")[0]
        got = ",".join(judge(k)[0]) or "ok"
        wrong += want != got
        say(f"{'ok   ' if want == got else 'WRONG'} {k['base']}: {got}")
    want = len(re.findall(r"^KERNEL\(", SELFTEST.read_text(encoding="utf-8"), re.M))
    say(f"self test: {len(kernels)} of {want} kernels read, {wrong} wrong")
    return 1 if wrong or len(kernels) != want else 0


def main():
    ap = argparse.ArgumentParser(description="reports sm_61 kernels that break Pascal arithmetic (DP4A, DP2A, FP32, INT32) or zero-spill rules")
    ap.add_argument("paths", nargs="*")
    for flag in ("list", "notes", "update", "selftest"):
        ap.add_argument("--" + flag, action="store_true")
    ap.add_argument("--ran", nargs="+", default=[], metavar="FILE")
    a = ap.parse_args()
    tool = find_tool("cuobjdump")
    if not tool:
        say("cuobjdump not found: put the CUDA 12 toolkit in PATH or set CUDACXX")
        return 2
    if a.selftest:
        return selftest(tool)
    if not a.paths:
        ap.error("give a build directory or a library")
    kernels, read = collect(a.paths, tool)
    if not kernels:
        say("no sm_61 code found")
        return 2

    if a.ran:
        bad = sum(ran(f, kernels, a.list) for f in a.ran)
        say(f"{bad} part(s) outside the rule")
        return 1 if bad else 0

    now, notes, opcodes, max_spill = {}, {}, {}, {}
    for k in kernels:
        k["broken"], k["notes"] = judge(k)
        for kd, ops in k["broken"].items():
            row = now.setdefault((k["base"], kd), {"instances": 0, "sources": set()})
            row["instances"] += 1
            row["sources"] |= {k["source"]} - {"-"}
            opcodes.setdefault((k["base"], kd), Counter()).update(o.split(".")[0] for o in ops)
            if kd == "spill":
                max_spill[k["base"], kd] = max(max_spill.get((k["base"], kd), 0), k["stack"] + k["local"])
        for n in k["notes"]:
            notes.setdefault(n, Counter())[k["base"]] += 1
    known = {(r["kernel"], r["kind"]): r for r in json.loads(TABLE.read_text(encoding="utf-8"))["known"]} if TABLE.exists() else {}

    if a.list:
        for k in sorted((k for k in kernels if k["broken"] or a.notes and k["notes"]), key=lambda k: (k["source"], k["name"])):
            what = "; ".join([f"{kd}: " + ", ".join(f"{n} {o}" for o, n in ops.items()) for kd, ops in k["broken"].items()] + (k["notes"] if a.notes else []))
            say(f"{k['source']}  {k['name'][:200]}\n    {k['len']} instructions, {what}")
    if a.notes:
        for n, c in sorted(notes.items()):
            say(f"note {n}: {NOTES[n]}; {sum(c.values())} in {len(c)} kernels: " + ", ".join(f"{b} ({i})" for b, i in c.most_common()))

    def seen(r):
        return "-" in read or set(r["sources"]) <= read   # "-": a library, it holds every source

    bad = 0
    for (b, kd), r in sorted(now.items()):
        old = known.get((b, kd), {}).get("instances", 0)
        if r["instances"] > old and not a.update:
            bad += 1
            src = ", ".join(sorted(r["sources"])) or "library"
            detail = f"max {max_spill[b, kd]} B ({', '.join(sorted(opcodes[b, kd]))})" if kd == "spill" else f"opcodes {', '.join(sorted(opcodes[b, kd]))}"
            say(f"RULE BREAK {kd}: {b} ({src}), {r['instances']} instance(s), {old} known, {detail}")
    if not a.update:
        for (b, kd), r in sorted(known.items()):
            n = now.get((b, kd), {}).get("instances", 0)
            if seen(r) and n < r["instances"]:
                say(f"fixed {kd}: {b}, {n} instance(s) left of {r['instances']}: run with --update")
    if a.update:
        if "-" in read:
            ap.error("--update needs a build directory: a library does not name the sources")
        now.update({key: r for key, r in known.items() if not seen(r) and r["instances"] > now.get(key, r | {"instances": 0})["instances"]})   # not all built here
        rows = [{"kernel": b, "kind": kd, "instances": r["instances"], "sources": sorted(r["sources"])} for (b, kd), r in sorted(now.items())]
        about = "Kernels that break the Pascal arithmetic or zero-spill rules and are known. Written by scripts/pascal/rule_check.py --update."
        TABLE.write_text(json.dumps({"about": about, "known": rows}, indent=1) + "\n", encoding="utf-8")
    broken = [k for k in kernels if k["broken"]]
    say(f"{len(kernels)} sm_61 functions read, {len(broken)} break the rule ({len({k['base'] for k in broken})} kernels), "
        f"{len(known) if not a.update else len(now)} known rows, {bad} problem(s)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
