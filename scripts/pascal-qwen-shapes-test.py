#!/usr/bin/env python3
"""Run-only test driver for branch claude/qwen-pascal-shapes on the P5000 lab box.

Every check, its arms and its pass/fail rule live in this file; the tester sets the paths below and runs it.
See docs/backend/CUDA-pascal-qwen-test-plan.md for the lab rules and the order of the steps.

Required environment:
  BASE_BIN   bin dir of the pascal a319373bc build (llama-perplexity, llama-bench, llama-batched-bench, test-backend-ops)
  BR_BIN     bin dir of the branch build (default flags)
  MAGIC_BIN  bin dir of the branch build with -DGGML_CUDA_MMQ_MAGIC_I2F
  M_Q4       Qwen4-35B-A3B-IQ4_XS gguf     M_Q36  Qwen3.6-35B-A3B-IQ4_XS gguf     M_Q38  Qwen3.8-27B-IQ4_XS gguf
  OUT        results dir (created)
Optional:
  SPLIT      split args for every run (default "-sm layer -ts 1,1"; llama-bench gets the same with 1/1)
  TEXT       text file for llama-perplexity (default: OUT/text.txt, made once from this repo's docs/*.md)
  ONLY       comma list of arm names: identity and perf run only those arms (ops and ple ignore it)
  PRESET, MODEL_NAME_Q4, SERVER_BIN   only for the "server" step (see the plan)

Steps: idle | ops | identity | perf | ple | server | all   (all = idle ops identity perf ple; server is run on its own)
"""

import csv
import json
import os
import re
import shlex
import subprocess
import sys
import time
import urllib.request
import hashlib

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("OUT", "")
SPLIT = shlex.split(os.environ.get("SPLIT", "-sm layer -ts 1,1"))
TEXT = os.environ.get("TEXT", "")
DRY = os.environ.get("DRY_RUN", "") == "1"  # used only to test this script without a GPU

BINS = {k: os.environ.get(v, "") for k, v in (("BASE", "BASE_BIN"), ("BR", "BR_BIN"), ("MAGIC", "MAGIC_BIN"))}
MODELS = {k: os.environ.get(v, "") for k, v in (("Q4", "M_Q4"), ("Q36", "M_Q36"), ("Q38", "M_Q38"))}

# ---------------------------------------------------------------------------------------------------------------------
# The arms. env "" = no variable. bin = which build. Each arm is compared with the branch default (bin BR, no env),
# except MAGIC, which is the branch default binary flags plus -DGGML_CUDA_MMQ_MAGIC_I2F.
#   id_ubs:   ubatch sizes of the bit-identity check (1-4 = mat-vec widths, 512+ = MMQ)
#   perf:     "tg" = llama-batched-bench decode at 1-4 sequences, "pp" = llama-bench prefill at ubatch 512/1024/2048
ARMS = [
    # pf-rpb: dense IQ4_XS mat-vec rows per block at 1, 2 and 3 columns (0 = default)
    dict(name="rpb_c1_2",  env="GGML_CUDA_PF_DENSE_RPB=2,0,0", bin="BR", models=["Q38", "Q4"], id_ubs=[1],    perf=["tg"]),
    dict(name="rpb_c1_4",  env="GGML_CUDA_PF_DENSE_RPB=4,0,0", bin="BR", models=["Q38", "Q4"], id_ubs=[1],    perf=["tg"]),
    dict(name="rpb_c1_8",  env="GGML_CUDA_PF_DENSE_RPB=8,0,0", bin="BR", models=["Q38", "Q4"], id_ubs=[1],    perf=["tg"]),
    dict(name="rpb_c2_1",  env="GGML_CUDA_PF_DENSE_RPB=0,1,0", bin="BR", models=["Q38", "Q4"], id_ubs=[2],    perf=["tg"]),
    dict(name="rpb_c2_4",  env="GGML_CUDA_PF_DENSE_RPB=0,4,0", bin="BR", models=["Q38", "Q4"], id_ubs=[2],    perf=["tg"]),
    dict(name="rpb_c3_1",  env="GGML_CUDA_PF_DENSE_RPB=0,0,1", bin="BR", models=["Q38", "Q4"], id_ubs=[3],    perf=["tg"]),
    dict(name="rpb_c3_4",  env="GGML_CUDA_PF_DENSE_RPB=0,0,4", bin="BR", models=["Q38", "Q4"], id_ubs=[3],    perf=["tg"]),
    # pf-moe-rpb8: MoE mat-vec 8 rows per block (minimum blocks 1, then 8)
    dict(name="moe_rpb8",  env="GGML_CUDA_KD_MOE_CFG=8,1,1,1", bin="BR", models=["Q4", "Q36"], id_ubs=[1, 2, 3, 4], perf=["tg"]),
    dict(name="moe_rpb8b", env="GGML_CUDA_KD_MOE_CFG=8,1,1,8", bin="BR", models=["Q4", "Q36"], id_ubs=[1, 2, 3, 4], perf=["tg"]),
    # pf-moe-jwide: wider MoE MMQ tiles at prefill (ubatch 2048 is a control: no change expected)
    dict(name="moe_jwide", env="GGML_CUDA_PF_MOE_JWIDE=1",     bin="BR", models=["Q4", "Q36"], id_ubs=[512, 1024], perf=["pp"]),
    # upstream #33868: GDN conv state and prologue fusion (decode and verify widths, under 256 tokens)
    dict(name="gdn_fuse",  env="GGML_CUDA_GDN_FUSE=1",         bin="BR", models=["Q4", "Q36"], id_ubs=[1, 4, 32], perf=["tg"]),
    # upstream #33873: QSA indexer bypass while every pool fits in top-k (qwen4exp only)
    dict(name="qsa_bypass", env="LLAMA_QSA_PREFIX_BYPASS=1",   bin="BR", models=["Q4"],        id_ubs=[1, 512], perf=["tg", "pp"]),
    # vLLM port: Qwen4 PLE table in mapped pinned host RAM, rows gathered by the GPU over PCIe (UVA, zero copy).
    # The GPU dequantizes the rows instead of the CPU; for a K-quant table that may move the last bit, so this arm
    # alone is judged by KLD when its hash differs (kld_ok).
    dict(name="ple_uva",   env="LLAMA_QWEN4_PLE_UVA=1",        bin="BR", models=["Q4"], id_ubs=[1, 512], perf=["tg", "pp"],
         kld_ok=True),
    # pf-magic: build-time I2F replacement in the Q4_K/Q5_K/Q6_K MMQ dot products
    dict(name="magic",     env="",                             bin="MAGIC", models=["Q38", "Q4", "Q36"], id_ubs=[512], perf=["pp"]),
]

# ONLY=name,name limits identity and perf to those arms, so each guard window stays short (the plan splits the runs).
_ONLY = [x for x in os.environ.get("ONLY", "").split(",") if x]
if _ONLY:
    _bad = [x for x in _ONLY if x not in [a["name"] for a in ARMS]]
    if _bad:
        sys.exit("STOP: unknown arm in ONLY: " + ",".join(_bad))
    ARMS = [a for a in ARMS if a["name"] in _ONLY]

# ple_uva only (GPU instead of CPU dequantization of the gathered rows): pass if mean KLD <= this and same top token >= this %
PLE_KLD_MAX = 1e-4
PLE_TOP_MIN = 99.0

GAIN_PCT = 1.0  # Alex's rule: a change counts only if it is > 1 % in both pairs of D A A D


def log(msg):
    print(msg, flush=True)
    with open(os.path.join(OUT, "run.log"), "a") as f:
        f.write(msg + "\n")


def tool(bin_key, name):
    path = os.path.join(BINS[bin_key], name)
    if not DRY and not os.access(path, os.X_OK):
        sys.exit(f"STOP: {path} not found or not executable (check {bin_key}_BIN)")
    return path


SWITCHES = ("GGML_CUDA_PF_DENSE_RPB", "GGML_CUDA_KD_MOE_CFG", "GGML_CUDA_PF_MOE_JWIDE", "GGML_CUDA_GDN_FUSE",
            "LLAMA_QSA_PREFIX_BYPASS", "LLAMA_MTP_DRAFT_NO_PP", "LLAMA_QWEN4_PLE_UVA")


def clean_env():
    """The caller's environment without any of this branch's switches, so D runs are always the true default."""
    return {k: v for k, v in os.environ.items() if k not in SWITCHES}


def run(cmd, env_str, tag):
    """Run cmd with env_str ("" or "A=B C=D") added; output goes to OUT/logs/<tag>.log. Returns (rc, output)."""
    env = clean_env()
    for kv in env_str.split():
        k, v = kv.split("=", 1)
        env[k] = v
    os.makedirs(os.path.join(OUT, "logs"), exist_ok=True)
    logf = os.path.join(OUT, "logs", tag + ".log")
    t0 = time.time()
    p = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    with open(logf, "w") as f:
        f.write(f"# env: {env_str}\n# cmd: {shlex.join(cmd)}\n# rc: {p.returncode}  {time.time() - t0:.1f}s\n")
        f.write(p.stdout)
    return p.returncode, p.stdout


def write_row(fname, row):
    path = os.path.join(OUT, fname)
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(row.keys())
        w.writerow(row.values())


# --------------------------------------------------------------------------------------------------------------- idle
def step_idle():
    """The GPUs must be free: run every GPU step inside guard_window (it stops and restores production)."""
    if DRY:
        log("idle: DRY_RUN, skipped")
        return
    q = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
                       stdout=subprocess.PIPE, text=True)
    if q.stdout.strip():
        sys.exit("STOP: GPU processes are running (production not stopped?). Run this inside guard_window. Found:\n" + q.stdout)
    log("idle: OK, no GPU processes")


# ---------------------------------------------------------------------------------------------------------------- ops
OPS = [
    # (tag, bin, env, ops)
    ("ops_default",   "BR",    "",                              ["MUL_MAT", "MUL_MAT_ID", "FLASH_ATTN_EXT", "GATED_DELTA_NET", "SSM_CONV"]),
    ("ops_rpb_c1_8",  "BR",    "GGML_CUDA_PF_DENSE_RPB=8,0,0",  ["MUL_MAT"]),
    ("ops_rpb_c1_2",  "BR",    "GGML_CUDA_PF_DENSE_RPB=2,1,1",  ["MUL_MAT"]),
    ("ops_rpb_4",     "BR",    "GGML_CUDA_PF_DENSE_RPB=4,4,4",  ["MUL_MAT"]),
    ("ops_moe_rpb8",  "BR",    "GGML_CUDA_KD_MOE_CFG=8,1,1,1",  ["MUL_MAT_ID"]),
    ("ops_moe_rpb8b", "BR",    "GGML_CUDA_KD_MOE_CFG=8,1,1,8",  ["MUL_MAT_ID"]),
    ("ops_moe_q4k",   "BR",    "GGML_CUDA_KD_MOE_CFG=8,1,0,1",  ["MUL_MAT_ID"]),
    ("ops_jwide",     "BR",    "GGML_CUDA_PF_MOE_JWIDE=1",      ["MUL_MAT_ID"]),
    ("ops_gdn_fuse",  "BR",    "GGML_CUDA_GDN_FUSE=1",          ["SSM_CONV_STATE", "GDN_PROLOGUE", "GATED_DELTA_NET", "SSM_CONV"]),
    ("ops_magic",     "MAGIC", "",                              ["MUL_MAT", "MUL_MAT_ID"]),
]


def step_ops():
    """test-backend-ops: CUDA0 against the CPU. PASS = exit code 0 and no FAIL line, for every op of every row."""
    ok_all = True
    for tag, b, env, ops in OPS:
        for op in ops:
            rc, out = run([tool(b, "test-backend-ops"), "test", "-b", "CUDA0", "-o", op], env, f"{tag}_{op}")
            fails = [l for l in out.splitlines() if "FAIL" in l]
            npass = re.findall(r"(\d+)/(\d+) tests passed", out)
            ok = rc == 0 and not fails
            ok_all &= ok
            write_row("ops.csv", dict(row=tag, op=op, env=env or "-", rc=rc,
                                      passed="/".join(npass[-1]) if npass else "?", fails=len(fails),
                                      result="PASS" if ok else "FAIL"))
            log(f"ops {tag} {op}: {'PASS' if ok else 'FAIL'} (rc {rc}, {len(fails)} FAIL lines)")
    # LLAMA_QWEN4_PLE_UVA: rows gathered from mapped pinned host memory must equal a VRAM copy, on every GPU
    rc, out = run([tool("BR", "test-cuda-host-mapped")], "", "ops_ple_uva_mapped")
    ok = rc == 0 and out.strip().splitlines()[-1:] == ["PASS"]
    ok_all &= ok
    write_row("ops.csv", dict(row="ops_ple_uva", op="GET_ROWS mapped host", env="-", rc=rc,
                              passed=str(out.count(" PASS")), fails=out.count(" FAIL"), result="PASS" if ok else "FAIL"))
    log(f"ops ops_ple_uva mapped gather: {'PASS' if ok else 'FAIL'} (rc {rc})")
    log(f"ops: {'ALL PASS' if ok_all else 'SOME FAILED, see ops.csv and logs/'}")
    return ok_all


# ----------------------------------------------------------------------------------------------------------- identity
def ppl_cmd(b, model, ub, base_file, kld):
    cmd = [tool(b, "llama-perplexity"), "-m", MODELS[model], "-f", TEXT, "-c", "512", "--chunks", "1", "-b", "512",
           "-ub", str(ub), "-ngl", "99", "--seed", "1"] + SPLIT
    cmd += ["--kl-divergence-base", base_file] + (["--kl-divergence"] if kld else [])
    return cmd


def logits_hash(b, model, ub, env, tag):
    f = os.path.join(OUT, "tmp", f"{tag}.kld")
    os.makedirs(os.path.dirname(f), exist_ok=True)
    rc, out = run(ppl_cmd(b, model, ub, f, False), env, tag)
    if rc != 0 or not os.path.exists(f):
        return None, out, f
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest(), out, f


def kld_stats(b, model, ub, env, base_file, tag):
    rc, out = run(ppl_cmd(b, model, ub, base_file, True), env, tag)
    m = re.search(r"Mean\s+KLD:\s*([-0-9.eE+]+)", out)
    s = re.search(r"Same top p:\s*([0-9.]+)", out)
    return (float(m.group(1)) if m else None), (float(s.group(1)) if s else None)


def step_identity():
    """Bit identity of the logits (llama-perplexity --kl-divergence-base files, sha256).

    Per model and ubatch: D1 and D2 = branch default twice, B = pascal baseline.
    - D1 != D2: the run is not deterministic; arms of that group are judged by KLD against D1 instead (rule below).
    - B != D1 (deterministic group): DEFAULT CHANGED -> the branch is not safe, stop and report.
    - arm hash == D1: IDENTICAL (PASS). Otherwise NUMERICS CHANGED (FAIL: drop the arm).
    KLD rule (non-deterministic groups only): PASS if mean KLD(arm) <= 2 x mean KLD(D2) + 1e-6 and
    same-top-p(arm) >= same-top-p(D2) - 0.2.
    """
    groups = {}
    for a in ARMS:
        for m in a["models"]:
            for ub in a["id_ubs"]:
                groups.setdefault((m, ub), []).append(a)
    ok_all = True
    for (m, ub), arms in sorted(groups.items()):
        g = f"{m}_ub{ub}"
        d1, out_d1, f_d1 = logits_hash("BR", m, ub, "", f"id_{g}_D1")
        if d1 is None:
            log(f"identity {g}: STOP, branch default run failed, see logs/id_{g}_D1.log")
            ok_all = False
            continue
        d2, _, f_d2 = logits_hash("BR", m, ub, "", f"id_{g}_D2")
        bh, _, f_b = logits_hash("BASE", m, ub, "", f"id_{g}_BASE")
        det = d1 == d2
        if det and bh != d1:
            write_row("identity.csv", dict(model=m, ub=ub, arm="DEFAULT_vs_pascal", env="-", result="DEFAULT CHANGED",
                                           detail=f"{d1[:12]} vs {str(bh)[:12]}"))
            log(f"identity {g}: DEFAULT CHANGED (branch default differs from pascal a319373bc). Stop and report.")
            ok_all = False
        else:
            write_row("identity.csv", dict(model=m, ub=ub, arm="DEFAULT_vs_pascal", env="-",
                                           result="IDENTICAL" if bh == d1 else "NONDETERMINISTIC",
                                           detail=f"D1==D2 {det}"))
        noise = (None, None)
        if not det:
            noise = kld_stats("BR", m, ub, "", f_d1, f"id_{g}_D2kld")
            log(f"identity {g}: not deterministic (D1 != D2), KLD noise floor {noise}")
        for a in arms:
            tag = f"id_{g}_{a['name']}"
            h, out, f = logits_hash(a["bin"], m, ub, a["env"], tag)
            extra = ""
            if a["name"] == "qsa_bypass":
                extra = " bypass-engaged" if "QSA indexer bypassed" in out else " bypass-NOT-engaged"
            if a["name"] == "ple_uva":
                extra = " uva-engaged" if "rows gathered on the GPU" in out else " uva-NOT-engaged"
            if h is None:
                res, detail = "RUN FAILED", f"see logs/{tag}.log"
            elif det and h == d1:
                res, detail = "IDENTICAL", ""
            elif det and a.get("kld_ok"):
                kl, top = kld_stats(a["bin"], m, ub, a["env"], f_d1, tag + "_kld")
                okk = kl is not None and top is not None and kl <= PLE_KLD_MAX and top >= PLE_TOP_MIN
                res, detail = ("WITHIN TOLERANCE" if okk else "NUMERICS CHANGED"), f"KLD {kl} same-top-p {top}"
            elif det:
                res, detail = "NUMERICS CHANGED", f"{h[:12]} vs {d1[:12]}"
            else:
                kl, top = kld_stats(a["bin"], m, ub, a["env"], f_d1, tag + "_kld")
                okk = kl is not None and noise[0] is not None and kl <= 2 * noise[0] + 1e-6 and top >= noise[1] - 0.2
                res, detail = ("WITHIN NOISE" if okk else "NUMERICS CHANGED"), f"KLD {kl} top {top} noise {noise}"
            ok_all &= res in ("IDENTICAL", "WITHIN NOISE", "WITHIN TOLERANCE")
            write_row("identity.csv", dict(model=m, ub=ub, arm=a["name"], env=a["env"] or "-", result=res,
                                           detail=(detail + extra).strip()))
            log(f"identity {g} {a['name']}: {res}{extra} {detail}")
            if os.path.exists(f):
                os.remove(f)
        for f in (f_d1, f_d2, f_b):
            if os.path.exists(f):
                os.remove(f)
    log(f"identity: {'ALL PASS' if ok_all else 'SOME FAILED, see identity.csv'}")
    return ok_all


# --------------------------------------------------------------------------------------------------------------- perf
def bench_tg(b, model, env, tag):
    """Decode speed at 1-4 sequences: {"tg_npl1": t/s, ...}."""
    cmd = [tool(b, "llama-batched-bench"), "-m", MODELS[model], "-c", "4096", "-b", "2048", "-ub", "512",
           "-npp", "512", "-ntg", "128", "-npl", "1,2,3,4", "-ngl", "99", "--output-format", "jsonl"] + SPLIT
    rc, out = run(cmd, env, tag)
    res = {}
    for line in out.splitlines():
        line = line.strip()
        if line.startswith("{") and '"speed_tg"' in line:
            j = json.loads(line)
            res[f"tg_npl{j['pl']}"] = j["speed_tg"]
    return res if rc == 0 else {}


def bench_pp(b, model, env, tag):
    """Prefill speed: {"pp2048_ub512": t/s, ...} (llama-bench, 3 repetitions each)."""
    split = [x.replace(",", "/") if i > 0 and SPLIT[i - 1] in ("-ts", "--tensor-split") else x for i, x in enumerate(SPLIT)]
    cmd = [tool(b, "llama-bench"), "-m", MODELS[model], "-p", "512,2048", "-n", "0", "-b", "2048",
           "-ub", "512,1024,2048", "-r", "3", "-ngl", "99", "-o", "jsonl"] + split
    rc, out = run(cmd, env, tag)
    res = {}
    for line in out.splitlines():
        line = line.strip()
        if line.startswith("{") and '"avg_ts"' in line:
            j = json.loads(line)
            if j.get("n_prompt", 0) > 0 and j.get("n_gen", 0) == 0:
                if j["n_prompt"] < j["n_ubatch"]:
                    continue  # pp512 at ubatch 1024/2048 repeats pp512 at ubatch 512
                res[f"pp{j['n_prompt']}_ub{j['n_ubatch']}"] = j["avg_ts"]
    return res if rc == 0 else {}


def step_perf():
    """D A A D per arm and model (D = branch default). pair1 = A1/D1 - 1, pair2 = A2/D2 - 1.
    GAIN if both pairs >= +1 %, REGRESSION if both <= -1 %, else NEUTRAL. Only arms that passed identity count."""
    for a in ARMS:
        for m in a["models"]:
            for kind in a["perf"]:
                fn = bench_tg if kind == "tg" else bench_pp
                t = f"perf_{a['name']}_{m}_{kind}"
                d1 = fn("BR", m, "", t + "_D1")
                a1 = fn(a["bin"], m, a["env"], t + "_A1")
                a2 = fn(a["bin"], m, a["env"], t + "_A2")
                d2 = fn("BR", m, "", t + "_D2")
                for metric in sorted(d1):
                    try:
                        p1 = 100.0 * (a1[metric] / d1[metric] - 1.0)
                        p2 = 100.0 * (a2[metric] / d2[metric] - 1.0)
                    except (KeyError, ZeroDivisionError):
                        write_row("perf.csv", dict(arm=a["name"], model=m, metric=metric, D1="", A1="", A2="", D2="",
                                                   pair1="", pair2="", verdict="RUN FAILED"))
                        continue
                    v = "GAIN" if p1 >= GAIN_PCT and p2 >= GAIN_PCT else \
                        "REGRESSION" if p1 <= -GAIN_PCT and p2 <= -GAIN_PCT else "NEUTRAL"
                    write_row("perf.csv", dict(arm=a["name"], model=m, metric=metric,
                                               D1=f"{d1[metric]:.2f}", A1=f"{a1[metric]:.2f}",
                                               A2=f"{a2[metric]:.2f}", D2=f"{d2[metric]:.2f}",
                                               pair1=f"{p1:+.2f}%", pair2=f"{p2:+.2f}%", verdict=v))
                    log(f"perf {a['name']} {m} {metric}: {p1:+.2f}% {p2:+.2f}% {v}")
                if not d1:
                    log(f"perf {a['name']} {m} {kind}: RUN FAILED, see logs/{t}_D1.log")


# ---------------------------------------------------------------------------------------------------------------- ple
PLE_RAM_MARGIN = 8 << 30  # free host RAM kept beyond the pinned PLE table


def ple_table_bytes(path):
    """Size of per_layer_token_embd.weight in the gguf (all shards), or None if it can't be read."""
    try:
        sys.path.insert(0, os.path.join(HERE, "..", "gguf-py"))
        import glob
        from gguf import GGUFReader
        files = [path]
        m = re.match(r"(.*)-\d{5}-of-(\d{5})\.gguf$", path)
        if m:
            files = sorted(glob.glob(f"{m.group(1)}-*-of-{m.group(2)}.gguf"))
        for f in files:
            for t in GGUFReader(f).tensors:
                if t.name == "per_layer_token_embd.weight":
                    return int(t.n_bytes)
    except Exception as e:  # noqa: BLE001
        log(f"ple: could not read the PLE table size ({e})")
    return None


def ple_ram_ok():
    """The table is pinned whole in host RAM: need MemAvailable >= table + 8 GiB, else the ple_uva arm is skipped."""
    if DRY:
        return True
    need = ple_table_bytes(MODELS["Q4"])
    avail = 0
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                avail = int(line.split()[1]) * 1024
    if need is None:
        log(f"ple: table size unknown, MemAvailable {avail >> 20} MiB; going ahead")
        return True
    ok = avail >= need + PLE_RAM_MARGIN
    log(f"ple: table {need >> 20} MiB, MemAvailable {avail >> 20} MiB -> {'OK' if ok else 'NOT ENOUGH RAM, ple_uva SKIPPED'}")
    return ok


def run_sampled(cmd, env_str, tag):
    """run() plus peak GPU memory per GPU (nvidia-smi, every second) and peak resident host memory of the process."""
    env = clean_env()
    for kv in env_str.split():
        k, v = kv.split("=", 1)
        env[k] = v
    os.makedirs(os.path.join(OUT, "logs"), exist_ok=True)
    logf = os.path.join(OUT, "logs", tag + ".log")
    peak_gpu, peak_rss = {}, 0
    with open(logf, "w") as fh:
        fh.write(f"# env: {env_str}\n# cmd: {shlex.join(cmd)}\n")
        fh.flush()
        p = subprocess.Popen(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT)
        while p.poll() is None:
            time.sleep(1)
            if not DRY:
                q = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                                   stdout=subprocess.PIPE, text=True).stdout
                for line in q.strip().splitlines():
                    i, mib = [x.strip() for x in line.split(",")]
                    peak_gpu[i] = max(peak_gpu.get(i, 0), int(mib))
            try:
                with open(f"/proc/{p.pid}/status") as st:
                    for line in st:
                        if line.startswith("VmRSS:"):
                            peak_rss = max(peak_rss, int(line.split()[1]) // 1024)
            except OSError:
                pass
    out = open(logf, errors="replace").read()
    return p.returncode, out, peak_gpu, peak_rss


def step_ple():
    """LLAMA_QWEN4_PLE_UVA memory check on Qwen4: the tg benchmark once without (D) and once with (A) the switch.
    PASS = A loads the table into mapped host memory ('rows gathered on the GPU' in its log), both runs finish, and
    no GPU uses more than 64 MiB above D. Host RSS is recorded: A holds the whole table in pinned RAM."""
    cmd = [tool("BR", "llama-batched-bench"), "-m", MODELS["Q4"], "-c", "4096", "-b", "2048", "-ub", "512",
           "-npp", "512", "-ntg", "128", "-npl", "1,2,3,4", "-ngl", "99", "--output-format", "jsonl"] + SPLIT
    res = {}
    for arm, env in (("D", ""), ("A", "LLAMA_QWEN4_PLE_UVA=1")):
        rc, out, gpu, rss = run_sampled(cmd, env, f"ple_mem_{arm}")
        line = next((l for l in out.splitlines() if "LLAMA_QWEN4_PLE_UVA:" in l and not l.startswith("#")), "")
        res[arm] = dict(rc=rc, gpu=gpu, rss=rss, line=line.strip())
        log(f"ple {arm}: rc {rc}, peak GPU MiB {gpu}, peak RSS {rss} MiB, {line.strip() or 'no PLE_UVA line'}")
    d, a = res["D"], res["A"]
    engaged = "rows gathered on the GPU" in a["line"]
    vram_ok = all(a["gpu"].get(i, 0) <= d["gpu"].get(i, 0) + 64 for i in set(d["gpu"]) | set(a["gpu"]))
    ok = d["rc"] == 0 and a["rc"] == 0 and engaged and vram_ok
    for arm in ("D", "A"):
        r = res[arm]
        write_row("ple.csv", dict(arm=arm, rc=r["rc"], peak_vram_mib=" ".join(f"gpu{i}:{v}" for i, v in sorted(r["gpu"].items())),
                                  peak_rss_mib=r["rss"], load_line=r["line"] or "-",
                                  result=("PASS" if ok else "FAIL") if arm == "A" else "-"))
    log(f"ple: {'PASS' if ok else 'FAIL'} (engaged {engaged}, VRAM within 64 MiB of default {vram_ok}, "
        f"host RSS {d['rss']} -> {a['rss']} MiB)")
    return ok


# ------------------------------------------------------------------------------------------------------------- server
def step_server():
    """LLAMA_MTP_DRAFT_NO_PP=1 (upstream #33767): Qwen4 with its MTP draft through the router on test port 8091.

    D then A, each: start the router with the preset copy, load MODEL_NAME_Q4 with one greedy request, record
    'pipeline parallelism enabled' lines, GPU memory used and the reply. PASS = replies identical; the arm is useful
    if A shows one fewer 'pipeline parallelism enabled' line and lower GPU memory.
    """
    preset, name = os.environ.get("PRESET", ""), os.environ.get("MODEL_NAME_Q4", "")
    srv = os.path.join(os.environ.get("SERVER_BIN", BINS["BR"]), "llama-server")
    if not preset or not name:
        sys.exit("STOP: set PRESET (your copy of the issue 51 preset, never /etc/llamacpp/models.ini) and MODEL_NAME_Q4")
    if os.path.realpath(preset).startswith("/etc/llamacpp"):
        sys.exit("STOP: PRESET points into /etc/llamacpp; use your own copy")
    body = json.dumps(dict(model=name, messages=[dict(role="user", content="List the first 20 prime numbers, comma separated.")],
                           temperature=0, seed=1, max_tokens=128)).encode()
    results = {}
    for arm, env in (("D", ""), ("A", "LLAMA_MTP_DRAFT_NO_PP=1")):
        e = clean_env()
        if env:
            k, v = env.split("=")
            e[k] = v
        lf = os.path.join(OUT, "logs", f"server_{arm}.log")
        os.makedirs(os.path.dirname(lf), exist_ok=True)
        with open(lf, "w") as fh:
            p = subprocess.Popen([srv, "--models-preset", preset, "--models-max", "1", "--host", "127.0.0.1",
                                  "--port", "8091"], env=e, stdout=fh, stderr=subprocess.STDOUT)
        try:
            reply = None
            for _ in range(180):  # up to 15 minutes for router start and model load
                time.sleep(5)
                try:
                    req = urllib.request.Request("http://127.0.0.1:8091/v1/chat/completions", data=body,
                                                 headers={"Content-Type": "application/json"})
                    reply = json.load(urllib.request.urlopen(req, timeout=600))
                    break
                except Exception:
                    continue
            mem = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader"],
                                 stdout=subprocess.PIPE, text=True).stdout.strip().replace("\n", " ; ")
        finally:
            p.terminate()
            try:
                p.wait(60)
            except subprocess.TimeoutExpired:
                p.kill()
        text = open(lf, errors="replace").read()
        content = reply["choices"][0]["message"]["content"] if reply else None
        results[arm] = dict(pp_lines=text.count("pipeline parallelism enabled"), mem=mem, content=content,
                            timings=json.dumps(reply.get("timings", {})) if reply else "")
        log(f"server {arm}: pp lines {results[arm]['pp_lines']}, GPU mem {mem}, reply {'ok' if reply else 'NONE'}")
    same = results["D"]["content"] is not None and results["D"]["content"] == results["A"]["content"]
    for arm in ("D", "A"):
        r = results[arm]
        write_row("server.csv", dict(arm=arm, pp_lines=r["pp_lines"], gpu_mem=r["mem"],
                                     reply_same=same, timings=r["timings"]))
    log(f"server: replies {'IDENTICAL (PASS)' if same else 'DIFFERENT (FAIL)'}")


def make_text():
    """The same text for every run: this repo's docs, in name order, about 60k tokens (llama-perplexity needs 1024)."""
    global TEXT
    if TEXT:
        return
    TEXT = os.path.join(OUT, "text.txt")
    if os.path.exists(TEXT):
        return
    docs = os.path.join(HERE, "..", "docs")
    parts = []
    for root, _, files in sorted(os.walk(docs)):
        for fn in sorted(files):
            if fn.endswith(".md") and "pascal-qwen" not in fn:
                parts.append(open(os.path.join(root, fn), errors="replace").read())
    with open(TEXT, "w") as f:
        f.write("\n\n".join(parts)[:250000])


def main():
    global ARMS
    if not OUT:
        sys.exit("STOP: set OUT")
    os.makedirs(OUT, exist_ok=True)
    make_text()
    step = sys.argv[1] if len(sys.argv) > 1 else "all"
    missing = [k for k, v in list(BINS.items()) + list(MODELS.items()) if not v]
    if missing and step != "server":
        sys.exit("STOP: set " + ", ".join(missing))
    log(f"=== {step} {time.strftime('%Y-%m-%d %H:%M:%S')} arms {[a['name'] for a in ARMS]} split {SPLIT} text {TEXT}")
    if step in ("idle", "all", "ops", "identity", "perf", "ple", "server"):
        step_idle()
    ple_ok = True
    if step in ("ple", "all") or (step in ("identity", "perf") and any(a["name"] == "ple_uva" for a in ARMS)):
        ple_ok = ple_ram_ok()
        if not ple_ok:
            ARMS = [a for a in ARMS if a["name"] != "ple_uva"]
            write_row("ple.csv", dict(arm="A", rc="-", peak_vram_mib="-", peak_rss_mib="-", load_line="-",
                                      result="SKIPPED: not enough free RAM"))
    if step in ("ops", "all"):
        step_ops()
    if step in ("identity", "all"):
        step_identity()
    if step in ("perf", "all"):
        step_perf()
    if step in ("ple", "all") and ple_ok:
        step_ple()
    if step == "server":
        step_server()


if __name__ == "__main__":
    main()
