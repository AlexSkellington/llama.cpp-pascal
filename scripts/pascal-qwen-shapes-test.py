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

  SPLIT_PLE  split args for the ple step (default "-sm tensor -ts 1,1", the production topology)
  SERVER_ARGS_FILE  your copy of a production child command line (ple_prod, determinism); never /etc/llamacpp
  PLE_PROBES, PLE_EXTRA        ple_prod: probes per arm (5), extra args for the ON arms only
  DET_VARIANTS, DET_TOKENS     determinism: variants (as_is,no_cache,no_spec,no_overlap), prompt tokens (64000)
  REP_ARMS, REP_PAIRS          rep: arms (magic,qsa_bypass), pairs (4)
  POOL_ARGS_FILE, POOL_UTIL, POOL_NP, POOL_LONG_FRAC, POOL_STRESS_CTX, POOL_STRESS_N   pool (see step_pool)
Variables LLAMA_ARG_* and LLAMA_LOG_* in the shell are not passed to any run (they change arguments silently).

Steps: idle | ops | identity | perf | ple | rep | all   (all = idle ops identity perf ple)
       server | ple_prod | determinism | pool   (llama-server on test ports 8091-8094, each run on its own)
"""

import csv
import json
import os
import re
import shlex
import subprocess
import sys
import time
import urllib.error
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


_ENV_DROPPED_LOGGED = False


def clean_env():
    """The caller's environment without any of this branch's switches, so D runs are always the true default.
    LLAMA_ARG_* and LLAMA_LOG_* are dropped too: a LLAMA_ARG_LOG_VERBOSITY below 3 in the shell (production drop-ins
    set such variables) hides every INFO line, which made the 12-15 ple gate read engaged=False."""
    global _ENV_DROPPED_LOGGED
    dropped = sorted(k for k in os.environ if k.startswith(("LLAMA_ARG_", "LLAMA_LOG_")))
    if dropped and not _ENV_DROPPED_LOGGED:
        _ENV_DROPPED_LOGGED = True
        log("env: not passed to the runs: " + " ".join(dropped))
    return {k: v for k, v in os.environ.items() if k not in SWITCHES and k not in dropped}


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


PLE_LINE = "LLAMA_QWEN4_PLE_UVA:"
PLE_FALLBACK = ("cannot gather", "using a CPU buffer instead", "needs the CUDA backend", "ignored")


def step_ple():
    """LLAMA_QWEN4_PLE_UVA memory check on Qwen4: the tg benchmark once without (D) and once with (A) the switch,
    under SPLIT_PLE (default the production topology "-sm tensor -ts 1,1").

    Every run logs at verbosity 3 to its own file (--log-file), besides the captured output, so INFO lines can't be
    lost. engaged = A's load line "LLAMA_QWEN4_PLE_UVA: ... kept in CUDA_Host_Mapped" (it also says whether the GPU or
    the CPU gathers the rows: -sm tensor gathers on the CPU). If neither copy has the line, the fallback evidence is
    used and named: no fallback warning and A's host RSS at least 90 % of the table above D's.
    PASS = both runs finish, engaged, and no GPU uses more than 64 MiB above D."""
    split = shlex.split(os.environ.get("SPLIT_PLE", "-sm tensor -ts 1,1"))
    table = ple_table_bytes(MODELS["Q4"]) if not DRY else None
    res = {}
    for arm, env in (("D", ""), ("A", "LLAMA_QWEN4_PLE_UVA=1")):
        lfile = os.path.join(OUT, "logs", f"ple_mem_{arm}.logfile")
        cmd = [tool("BR", "llama-batched-bench"), "-m", MODELS["Q4"], "-c", "4096", "-b", "2048", "-ub", "512",
               "-npp", "512", "-ntg", "128", "-npl", "1,2,3,4", "-ngl", "99", "--output-format", "jsonl",
               "-lv", "3", "--log-file", lfile] + split
        rc, out, gpu, rss = run_sampled(cmd, env, f"ple_mem_{arm}")
        text = out + ("\n" + open(lfile, errors="replace").read() if os.path.exists(lfile) else "")
        line = next((l.strip() for l in text.splitlines() if PLE_LINE in l and "kept in" in l and not l.startswith("#")), "")
        warn = next((l.strip() for l in text.splitlines() if PLE_LINE in l and any(w in l for w in PLE_FALLBACK)), "")
        res[arm] = dict(rc=rc, gpu=gpu, rss=rss, line=line, warn=warn, n_lines=len(out.splitlines()))
        log(f"ple {arm}: rc {rc}, {res[arm]['n_lines']} lines captured, peak GPU MiB {gpu}, peak RSS {rss} MiB, "
            f"{line or warn or 'no PLE_UVA line'}")
    d, a = res["D"], res["A"]
    if a["line"]:
        engaged, how = True, "load line"
    elif not a["warn"] and table and a["rss"] - d["rss"] >= 0.9 * (table >> 20):
        engaged, how = True, f"no load line; RSS +{a['rss'] - d['rss']} MiB >= 90% of the {table >> 20} MiB table"
    else:
        engaged, how = False, a["warn"] or "no load line and RSS did not grow by the table"
    gather = "CPU" if "by the CPU" in a["line"] else "GPU" if "on the GPU" in a["line"] else "?"
    vram_ok = all(a["gpu"].get(i, 0) <= d["gpu"].get(i, 0) + 64 for i in set(d["gpu"]) | set(a["gpu"]))
    ok = d["rc"] == 0 and a["rc"] == 0 and engaged and vram_ok
    for arm in ("D", "A"):
        r = res[arm]
        write_row("ple.csv", dict(arm=arm, split=" ".join(split), rc=r["rc"],
                                  peak_vram_mib=" ".join(f"gpu{i}:{v}" for i, v in sorted(r["gpu"].items())),
                                  peak_rss_mib=r["rss"], load_line=r["line"] or r["warn"] or "-",
                                  engaged_by=how if arm == "A" else "-", gather=gather if arm == "A" else "-",
                                  result=("PASS" if ok else "FAIL") if arm == "A" else "-"))
    log(f"ple: {'PASS' if ok else 'FAIL'} (engaged {engaged} by {how}, rows gathered on the {gather}, "
        f"VRAM within 64 MiB of default {vram_ok}, host RSS {d['rss']} -> {a['rss']} MiB)")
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


# ------------------------------------------------------------------------------------------- server-based steps: tools
def strip_args(args, drop):
    """args without the flags in drop ({flag: number of values}); also handles --flag=value."""
    out, i = [], 0
    while i < len(args):
        a = args[i]
        if a in drop:
            i += 1 + drop[a]
            continue
        if a.startswith("--") and "=" in a and a.split("=", 1)[0] in drop:
            i += 1
            continue
        out.append(a)
        i += 1
    return out


def args_from_file(var):
    """The llama-server arguments in the file named by env var (your copy of a production child command line;
    never a file under /etc/llamacpp). A leading llama-server path, --host and --port are dropped."""
    path = os.environ.get(var, "")
    if not path:
        sys.exit(f"STOP: set {var} to your copy of the server arguments (see the plan)")
    if os.path.realpath(path).startswith("/etc/llamacpp"):
        sys.exit(f"STOP: {var} points into /etc/llamacpp; use your own copy")
    a = shlex.split(open(path).read(), comments=True)
    if a and os.path.basename(a[0]).startswith("llama-server"):
        a = a[1:]
    return strip_args(a, {"--port": 1, "--host": 1})


class Server:
    """One llama-server on a test port with its own log file; the production router (8081) is never touched."""

    def __init__(self, args, env_str, tag, port):
        self.port, self.tag = port, tag
        env = clean_env()
        for kv in env_str.split():
            k, v = kv.split("=", 1)
            env[k] = v
        os.makedirs(os.path.join(OUT, "logs"), exist_ok=True)
        self.logf = os.path.join(OUT, "logs", tag + ".log")
        srv = os.path.join(os.environ.get("SERVER_BIN", BINS["BR"]), "llama-server")
        self.cmd = [srv] + args + ["-lv", "3", "--host", "127.0.0.1", "--port", str(port)]
        self.fh = open(self.logf, "w")
        self.fh.write(f"# env: {env_str}\n# cmd: {shlex.join(self.cmd)}\n")
        self.fh.flush()
        self.p = subprocess.Popen(self.cmd, env=env, stdout=self.fh, stderr=subprocess.STDOUT)

    def ready(self, timeout=2400):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.p.poll() is not None:
                return False
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=10) as r:
                    if r.status == 200:
                        return True
            except Exception:  # noqa: BLE001
                pass
            time.sleep(5)
        return False

    def post(self, path, body, timeout=7200):
        """(http status, parsed json or text); status 0 = no answer."""
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, json.load(r)
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode(errors="replace")
        except Exception as e:  # noqa: BLE001
            return 0, str(e)

    def stream_and_cancel(self, body, n_chunks):
        """Stream a completion and drop the connection after n_chunks chunks (a client that goes away)."""
        import http.client
        try:
            c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=3600)
            c.request("POST", "/completion", json.dumps(dict(body, stream=True)), {"Content-Type": "application/json"})
            r = c.getresponse()
            st, n = r.status, 0
            for line in r:
                if line.startswith(b"data:"):
                    n += 1
                    if n >= n_chunks:
                        break
            c.close()
            return st
        except Exception:  # noqa: BLE001
            return 0

    def n_tokens(self, text):
        st, j = self.post("/tokenize", dict(content=text))
        return len(j["tokens"]) if st == 200 else 0

    def healthy(self):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=30) as r:
                return r.status == 200
        except Exception:  # noqa: BLE001
            return False

    def majflt(self):
        """Major page faults of the server so far (pages read back from disk, e.g. an evicted mmap'd model file)."""
        try:
            return int(open(f"/proc/{self.p.pid}/stat").read().rsplit(")", 1)[1].split()[9])
        except Exception:  # noqa: BLE001
            return -1

    def text(self):
        self.fh.flush()
        return open(self.logf, errors="replace").read()

    def stop(self):
        self.p.terminate()
        try:
            self.p.wait(120)
        except subprocess.TimeoutExpired:
            self.p.kill()
            self.p.wait()
        self.fh.close()


class GpuSampler:
    """Peak memory.used per GPU, sampled every second in a thread, and memory.total."""

    def __init__(self):
        import threading
        self.peak, self.total, self._stop = {}, {}, False
        if not DRY:
            q = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.total", "--format=csv,noheader,nounits"],
                               stdout=subprocess.PIPE, text=True).stdout
            for line in q.strip().splitlines():
                i, mib = [x.strip() for x in line.split(",")]
                self.total[i] = int(mib)
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self):
        while not self._stop:
            if not DRY:
                q = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                                   stdout=subprocess.PIPE, text=True).stdout
                for line in q.strip().splitlines():
                    i, mib = [x.strip() for x in line.split(",")]
                    self.peak[i] = max(self.peak.get(i, 0), int(mib))
            time.sleep(1)

    def stop(self):
        self._stop = True
        self.t.join()
        return self.peak


def meminfo():
    m = {}
    with open("/proc/meminfo") as f:
        for line in f:
            k, v = line.split(":", 1)
            m[k] = int(v.split()[0]) >> 10  # MiB
    return m


def prompt_of(srv, n_tokens, salt=0):
    """A prompt of about n_tokens tokens (within 1 %) from the fixed text; salt changes it so caches can't share it."""
    base = open(TEXT, errors="replace").read()
    unit = f"[{salt}]\n" + base
    unit_n = max(1, srv.n_tokens(unit))
    text = unit * (n_tokens // unit_n + 1)
    lo, hi = 0, len(text)  # bisect on the length in characters
    for _ in range(30):
        mid = (lo + hi) // 2
        n = srv.n_tokens(text[:mid])
        if n == 0 or abs(n - n_tokens) <= max(16, n_tokens // 100):
            return text[:mid]
        lo, hi = (mid, hi) if n < n_tokens else (lo, mid)
    return text[:hi]


def pct_pairs(d, a):
    """Alex's rule for one metric over D A A D pairs: GAIN if every pair > +1 %, REGRESSION if every pair < -1 %."""
    ps = [100.0 * (x / y - 1.0) for x, y in zip(a, d) if y]
    if not ps:
        return ps, "RUN FAILED"
    if all(p >= GAIN_PCT for p in ps):
        return ps, "GAIN"
    if all(p <= -GAIN_PCT for p in ps):
        return ps, "REGRESSION"
    return ps, "NEUTRAL"


# ---------------------------------------------------------------------------------------------------------- ple_prod
def step_ple_prod():
    """LLAMA_QWEN4_PLE_UVA at production scale (the 12-15 enablement lost 21-25 % decode in production).

    SERVER_ARGS_FILE = your copy of the production Q4 child arguments (ctx 819200, mmproj, --split-overlap, -np 2, the
    spec args, the override-tensor; never /etc/llamacpp). Arms OFF ON ON OFF, each a fresh server on port 8092: load,
    one warm-up, then PLE_PROBES (default 5) greedy 150-token probes. Per arm: median decode tok/s, the load line,
    major page faults of the server during the probes, host MemAvailable/Cached before and after, peak GPU memory.
    Verdict by Alex's rule on the two pairs. The page faults and Cached test the host-memory-pressure suspect: a
    20.7 GiB pin can push the mmap'd model file out of the page cache.
    PLE_EXTRA = extra arguments for the ON arms only (for example "--mlock" if RAM allows), to try a fix."""
    base = args_from_file("SERVER_ARGS_FILE")
    probes = int(os.environ.get("PLE_PROBES", "5"))
    extra = shlex.split(os.environ.get("PLE_EXTRA", ""))
    body = dict(prompt="Write a short story about a lighthouse keeper and a storm.", n_predict=150, temperature=0,
                seed=1, ignore_eos=True, cache_prompt=False)
    res = {}
    for arm in ("OFF1", "ON1", "ON2", "OFF2"):
        on = arm.startswith("ON")
        srv = Server(base + (extra if on else []), "LLAMA_QWEN4_PLE_UVA=1" if on else "", f"ple_prod_{arm}", 8092)
        gs = GpuSampler()
        r = dict(tps=[], ok=False)
        try:
            if not srv.ready():
                log(f"ple_prod {arm}: server did not start, see logs/ple_prod_{arm}.log")
            else:
                srv.post("/completion", body)
                m0, f0 = meminfo(), srv.majflt()
                for _ in range(probes):
                    st, j = srv.post("/completion", body)
                    if st == 200:
                        r["tps"].append(j.get("timings", {}).get("predicted_per_second", 0.0))
                m1, f1 = meminfo(), srv.majflt()
                r.update(ok=len(r["tps"]) == probes, majflt=f1 - f0, avail=(m0["MemAvailable"], m1["MemAvailable"]),
                         cached=(m0["Cached"], m1["Cached"]))
        finally:
            text = srv.text()
            srv.stop()
            peak = gs.stop()
        r["line"] = next((l.strip() for l in text.splitlines() if PLE_LINE in l), "-")
        r["overlap"] = "split overlap (0090)" in text
        r["med"] = sorted(r["tps"])[len(r["tps"]) // 2] if r["tps"] else 0.0
        r["peak"] = " ".join(f"gpu{i}:{v}" for i, v in sorted(peak.items()))
        res[arm] = r
        log(f"ple_prod {arm}: median {r['med']:.2f} tok/s of {r['tps']}, major faults {r.get('majflt')}, "
            f"MemAvailable {r.get('avail')} MiB, Cached {r.get('cached')} MiB, lanes {r['overlap']}, {r['line']}")
    ps, v = pct_pairs([res["OFF1"]["med"], res["OFF2"]["med"]], [res["ON1"]["med"], res["ON2"]["med"]])
    for arm, r in res.items():
        write_row("ple_prod.csv", dict(arm=arm, median_tps=f"{r['med']:.2f}", probes=" ".join(f"{x:.2f}" for x in r["tps"]),
                                       major_faults=r.get("majflt", "-"), mem_available=r.get("avail", "-"),
                                       cached=r.get("cached", "-"), lanes=r["overlap"], peak_vram_mib=r["peak"],
                                       load_line=r["line"], extra=" ".join(extra) if arm.startswith("ON") else "",
                                       pairs=" ".join(f"{p:+.2f}%" for p in ps), verdict=v))
    log(f"ple_prod: pairs {' '.join(f'{p:+.2f}%' for p in ps)} -> {v} "
        f"(PASS = not a REGRESSION; enabling in production needs Alex's go even then)")


# ------------------------------------------------------------------------------------------------------ determinism
DET_VARIANTS = {
    # name: (args to drop {flag: values}, args to add)
    "as_is":      ({}, []),
    "no_cache":   ({"--cache-ram": 1, "-cram": 1, "--cache-disk-path": 1, "--cache-disk-mib": 1,
                    "--cache-disk-idle": 1, "--cache-disk-min-tokens": 1}, ["--cache-ram", "0"]),
    "no_spec":    ({"--spec-type": 1}, []),
    "no_overlap": ({}, ["--no-split-overlap"]),
}


def step_determinism():
    """Item 3: long cached decode differed between two flags-OFF legs for Q36 and Q38 under TP2.

    SERVER_ARGS_FILE = your copy of one model's production child arguments; run once per model. For each variant in
    DET_VARIANTS (env DET_VARIANTS = comma list, default all), two legs, each a fresh server on port 8094: a greedy
    request of DET_TOKENS (default 64000) prompt tokens and 192 new tokens (cold), then the same request again (cached).
    PASS for a variant = the four outputs are identical. Which variants pass tells where the difference comes from:
    no_cache = prompt cache restored from RAM/disk with other ubatch boundaries; no_spec = draft and verify batch
    widths (mat-vec vs MMQ numerics); no_overlap = the 0090 lanes; none pass = the TP2 all-reduce or kernels."""
    base = args_from_file("SERVER_ARGS_FILE")
    names = [x for x in os.environ.get("DET_VARIANTS", ",".join(DET_VARIANTS)).split(",") if x]
    n_tok = int(os.environ.get("DET_TOKENS", "64000"))
    for name in names:
        drop, add = DET_VARIANTS[name]
        args = strip_args(base, drop) + add
        outs = []
        for leg in (1, 2):
            srv = Server(args, "", f"det_{name}_{leg}", 8094)
            try:
                if not srv.ready():
                    log(f"determinism {name} leg {leg}: server did not start")
                    outs += [None, None]
                    continue
                body = dict(prompt=prompt_of(srv, n_tok), n_predict=192, temperature=0, seed=1, ignore_eos=True,
                            cache_prompt=True)
                for run_ in ("cold", "cached"):
                    st, j = srv.post("/completion", body)
                    outs.append(j.get("content") if st == 200 else None)
                    log(f"determinism {name} leg {leg} {run_}: http {st}, prompt evaluated "
                        f"{j.get('timings', {}).get('prompt_n') if st == 200 else '-'}")
            finally:
                srv.stop()

        def first_diff(x, y):
            if x is None or y is None:
                return "no output"
            if x == y:
                return "same"
            return f"differ at char {next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), min(len(x), len(y)))}"
        ok = all(o is not None for o in outs) and len(set(outs)) == 1
        row = dict(variant=name, args_added=" ".join(add), args_dropped=" ".join(drop),
                   leg1_cold_vs_leg2_cold=first_diff(outs[0], outs[2]),
                   leg1_cached_vs_leg2_cached=first_diff(outs[1], outs[3]),
                   cold_vs_cached_leg1=first_diff(outs[0], outs[1]), result="PASS" if ok else "FAIL")
        write_row("determinism.csv", row)
        log(f"determinism {name}: {row['result']} ({row['leg1_cold_vs_leg2_cold']} / "
            f"{row['leg1_cached_vs_leg2_cached']} / {row['cold_vs_cached_leg1']})")


# -------------------------------------------------------------------------------------------------------------- rep
def step_rep():
    """Item 6: repeated counterbalanced runs for arms whose prefill result was noisy (magic: +1.40/-16.62;
    qsa_bypass pp512_ub512: -14.04/-1.58). REP_ARMS (default magic,qsa_bypass), REP_PAIRS (default 4, even):
    the block D A A D is repeated REP_PAIRS/2 times, each llama-bench run already 3 repetitions. Only the prefill
    ("pp") metrics. GAIN only if every pair >= +1 %, REGRESSION only if every pair <= -1 %; the median pair and the
    spread are recorded so a single outlier is visible."""
    names = [x for x in os.environ.get("REP_ARMS", "magic,qsa_bypass").split(",") if x]
    n_pairs = int(os.environ.get("REP_PAIRS", "4"))
    for a in [a for a in ARMS if a["name"] in names]:
        if "pp" not in a["perf"]:
            continue
        for m in a["models"]:
            ds, as_ = [], []
            for blk in range(max(1, n_pairs // 2)):
                t = f"rep_{a['name']}_{m}_{blk}"
                d1 = bench_pp("BR", m, "", t + "_D1")
                a1 = bench_pp(a["bin"], m, a["env"], t + "_A1")
                a2 = bench_pp(a["bin"], m, a["env"], t + "_A2")
                d2 = bench_pp("BR", m, "", t + "_D2")
                ds += [d1, d2]
                as_ += [a1, a2]
            for metric in sorted(ds[0]):
                try:
                    d = [x[metric] for x in ds]
                    av = [x[metric] for x in as_]
                except KeyError:
                    write_row("rep.csv", dict(arm=a["name"], model=m, metric=metric, verdict="RUN FAILED"))
                    continue
                ps, v = pct_pairs(d, av)
                srt = sorted(ps)
                write_row("rep.csv", dict(arm=a["name"], model=m, metric=metric, pairs=" ".join(f"{p:+.2f}%" for p in ps),
                                          median=f"{srt[len(srt) // 2]:+.2f}%", min=f"{srt[0]:+.2f}%",
                                          max=f"{srt[-1]:+.2f}%", verdict=v))
                log(f"rep {a['name']} {m} {metric}: {' '.join(f'{p:+.2f}%' for p in ps)} -> {v}")


# ------------------------------------------------------------------------------------------------------------- pool
def pool_base():
    """The model arguments for the pool step: POOL_ARGS_FILE (your copy of a production child command line) without
    its context, slot and fit flags, or else Qwen4 with -ngl 99 and SPLIT."""
    if os.environ.get("POOL_ARGS_FILE"):
        a = args_from_file("POOL_ARGS_FILE")
    else:
        a = ["-m", MODELS["Q4"], "-ngl", "99"] + SPLIT
    return strip_args(a, {"-c": 1, "--ctx-size": 1, "-np": 1, "--parallel": 1, "-kvu": 0, "--kv-unified": 0,
                          "-no-kvu": 0, "--no-kv-unified": 0, "--kv-unified-per-slot": 1, "-fit": 1, "--fit": 1,
                          "-fitu": 1, "--fit-util": 1, "-fitc": 1, "--fit-ctx": 1, "-fits": 1, "--fit-slots": 1,
                          "--fit-lazy": 0, "--no-fit-lazy": 0, "--kv-pool-sched": 0, "--no-kv-pool-sched": 0})


def load_run(srv, n_req, n_prompt, n_predict, salt):
    """n_req concurrent greedy requests; returns (generated tokens per second over the wall time, statuses)."""
    import threading
    texts = [prompt_of(srv, n_prompt, salt=salt * 1000 + i) for i in range(n_req)]
    res = [None] * n_req

    def one(i):
        res[i] = srv.post("/completion", dict(prompt=texts[i], n_predict=n_predict, temperature=0, seed=1,
                                              ignore_eos=True, cache_prompt=False))
    th = [threading.Thread(target=one, args=(i,)) for i in range(n_req)]
    t0 = time.time()
    for t in th:
        t.start()
    for t in th:
        t.join()
    wall = time.time() - t0
    toks = sum(j.get("tokens_predicted", 0) for st, j in res if st == 200)
    return toks / wall if wall > 0 else 0.0, [st for st, _ in res]


def stress_run(srv, n_req, max_prompt, max_predict, seed):
    """Mixed prompt lengths and outputs, every 4th request streamed and dropped after 40 chunks.
    Returns (number answered with 200 or dropped on purpose, list of failures)."""
    import random
    import threading
    rnd = random.Random(seed)
    jobs = [(rnd.randint(256, max_prompt), rnd.randint(64, max_predict), i % 4 == 3) for i in range(n_req)]
    texts = [prompt_of(srv, p, salt=seed * 1000 + i) for i, (p, _, _) in enumerate(jobs)]
    bad, good = [], [0]
    lock = threading.Lock()

    def one(i):
        p, n, cancel = jobs[i]
        body = dict(prompt=texts[i], n_predict=n, temperature=0, ignore_eos=True, cache_prompt=False)
        if cancel:
            st = srv.stream_and_cancel(body, 40)
            ok, why = st == 200, f"stream http {st}"
        else:
            st, j = srv.post("/completion", body)
            ok = st == 200 and j.get("tokens_predicted", 0) == n
            why = f"http {st} {str(j)[:200]}" if st != 200 else f"{j.get('tokens_predicted')} of {n} tokens"
        with lock:
            if ok:
                good[0] += 1
            else:
                bad.append(f"request {i} (prompt {p}, n_predict {n}): {why}")
    th = [threading.Thread(target=one, args=(i,)) for i in range(n_req)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    return good[0], bad


POOL_BAD_LOG = ("Context size has been exceeded", "cudaMalloc failed", "out of memory", "CUDA error")


def step_pool():
    """vLLM-style slots: --kv-pool-sched (admission, queue, swap out) and the KV planner with --fit-lazy.

    Part 1, planned pool (port 8093): -c 0 --fit on --fit-util POOL_UTIL (default 0.90) --fit-lazy --parallel POOL_NP
    (default 4) --kv-unified --kv-pool-sched. Checks: (a) the log has the "kv-plan: --kv-pool-sched: one shared pool"
    line, and the --fit-lazy line when the model has an MTP draft; (b) one request with a prompt of POOL_LONG_FRAC
    (default 0.9) of the per-slot maximum answers while POOL_NP-1 other requests run; (c) no GPU above
    POOL_UTIL x total + 64 MiB during part 1.
    Part 2, fixed small pool (-c POOL_STRESS_CTX, default 32768, so the requests overrun it), D = --kv-unified only,
    A = plus --kv-pool-sched: (d) stress on D then on A: POOL_STRESS_N (default 24) requests, prompts 256 to 8192
    tokens, outputs 64 to 2048, a quarter dropped mid-stream; A must answer every request, log none of
    "Context size has been exceeded", cudaMalloc failures or CUDA errors, and stay healthy (D's failures are recorded
    for comparison); (e) throughput D A A D: 2 x POOL_NP requests of 1024 prompt and 256 new tokens (less if the pool is small, so
    the load always fits and only the scheduling overhead is measured); A must not be a
    REGRESSION by Alex's rule."""
    base = pool_base()
    util = float(os.environ.get("POOL_UTIL", "0.90"))
    n_np = int(os.environ.get("POOL_NP", "4"))
    long_frac = float(os.environ.get("POOL_LONG_FRAC", "0.9"))
    sctx = int(os.environ.get("POOL_STRESS_CTX", "32768"))
    n_stress = int(os.environ.get("POOL_STRESS_N", "24"))
    rows = []

    # part 1: the planned pool
    args = base + ["-c", "0", "--fit", "on", "--fit-util", f"{util}", "--fit-lazy", "--parallel", str(n_np),
                   "--kv-unified", "--kv-pool-sched"]
    gs = GpuSampler()
    srv = Server(args, "", "pool_plan", 8093)
    try:
        up = srv.ready()
        text = srv.text()
        m = re.search(r"one shared pool of (\d+) cells for (\d+) slot\(s\), any slot up to (\d+) cells", text)
        lazy = re.search(r"kv-plan: .*on-demand decode compute buffers \(--fit-lazy, (\d+) shapes\) counted: (\d+) MiB", text)
        rows.append(dict(check="a: pool line", result="PASS" if up and m else "FAIL",
                         detail=m.group(0) if m else ("server did not start" if not up else "no kv-plan pool line")))
        rows.append(dict(check="a: --fit-lazy line", result="INFO",
                         detail=lazy.group(0) if lazy else "no line (no MTP draft, or nothing lazy to count)"))
        if up and m:
            per_slot = int(m.group(3))
            n_long = int(per_slot * long_frac)
            import threading
            others = []

            def other(i):
                others.append(srv.post("/completion", dict(prompt=prompt_of(srv, 2048, salt=900 + i), n_predict=1024,
                                                          temperature=0, ignore_eos=True))[0])
            th = [threading.Thread(target=other, args=(i,)) for i in range(n_np - 1)]
            for t in th:
                t.start()
            long_text = prompt_of(srv, n_long, salt=777)
            st, j = srv.post("/completion", dict(prompt=long_text, n_predict=64, temperature=0, ignore_eos=True))
            for t in th:
                t.join()
            ok = st == 200 and j.get("tokens_predicted", 0) == 64 and all(x == 200 for x in others)
            rows.append(dict(check="b: long session", result="PASS" if ok else "FAIL",
                             detail=f"prompt about {n_long} tokens ({long_frac:.0%} of {per_slot}): http {st}, "
                                    f"{j.get('tokens_predicted', 0) if st == 200 else 0} tokens; others {others}; "
                                    f"{str(j)[:200] if st != 200 else ''}"))
    finally:
        srv.stop()
        peak = gs.stop()
    over = {i: v for i, v in peak.items() if v > util * gs.total.get(i, 0) + 64}
    rows.append(dict(check="c: VRAM within budget", result="FAIL" if over or not peak and not DRY else "PASS",
                     detail=" ".join(f"gpu{i}:{v}/{gs.total.get(i)} MiB (limit {util * gs.total.get(i, 0) + 64:.0f})"
                                     for i, v in sorted(peak.items()))))

    # part 2: a small fixed pool that the load overruns
    fixed = base + ["-c", str(sctx), "--parallel", str(n_np), "--kv-unified"]
    for arm, extra in (("D", []), ("A", ["--kv-pool-sched"])):
        srv = Server(fixed + extra, "", f"pool_stress_{arm}", 8093)
        try:
            if not srv.ready():
                rows.append(dict(check=f"d: stress {arm}", result="FAIL", detail="server did not start"))
                continue
            good, bad = stress_run(srv, n_stress, min(8192, sctx // 4), min(2048, sctx // 4), seed=5)
            healthy = srv.healthy()
            text = srv.text()
            hits = {w: text.count(w) for w in POOL_BAD_LOG if w in text}
            swaps, queued = text.count("kv-pool: swapped out"), text.count("queued, its prompt needs")
            ok = not bad and not hits and healthy
            rows.append(dict(check=f"d: stress {arm}", result=("PASS" if ok else "FAIL") if arm == "A" else "INFO",
                             detail=f"{good}/{n_stress} ok, healthy {healthy}, log {hits or 'clean'}, "
                                    f"{swaps} swaps, {queued} queued; " + "; ".join(bad[:4])))
        finally:
            srv.stop()
    tps = {}
    for i, arm in enumerate(("D", "A", "A", "D")):
        srv = Server(fixed + (["--kv-pool-sched"] if arm == "A" else []), "", f"pool_tput_{arm}{i}", 8093)
        try:
            if srv.ready():
                n_p = min(1024, sctx // (8 * n_np))  # the load fits in the pool: this measures overhead only
                load_run(srv, n_np, n_p, 64, salt=50 + i)  # warm-up
                tps[i] = load_run(srv, 2 * n_np, n_p, n_p // 4, salt=60 + i)[0]
            else:
                tps[i] = 0.0
        finally:
            srv.stop()
    ps, v = pct_pairs([tps[0], tps[3]], [tps[1], tps[2]])
    rows.append(dict(check="e: throughput D A A D", result="FAIL" if v in ("REGRESSION", "RUN FAILED") else "PASS",
                     detail=f"tok/s {tps[0]:.1f} {tps[1]:.1f} {tps[2]:.1f} {tps[3]:.1f}, pairs "
                            f"{' '.join(f'{p:+.2f}%' for p in ps)} -> {v}"))
    for r in rows:
        write_row("pool.csv", r)
        log(f"pool {r['check']}: {r['result']} - {r['detail']}")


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
    server_steps = ("server", "ple_prod", "determinism", "pool")
    if step not in ("idle", "all", "ops", "identity", "perf", "ple", "rep") + server_steps:
        sys.exit("STOP: unknown step " + step)
    missing = [k for k in missing if not (step in server_steps and k in ("BASE", "MAGIC", "Q36", "Q38"))]
    if step == "rep":
        missing = [k for k in missing if k not in ("BASE",)]
    if missing and step != "server":
        sys.exit("STOP: set " + ", ".join(missing))
    log(f"=== {step} {time.strftime('%Y-%m-%d %H:%M:%S')} arms {[a['name'] for a in ARMS]} split {SPLIT} text {TEXT}")
    if step in ("idle", "all", "ops", "identity", "perf", "ple", "rep") + server_steps:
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
    if step == "ple_prod":
        step_ple_prod()
    if step == "determinism":
        step_determinism()
    if step == "rep":
        step_rep()
    if step == "pool":
        step_pool()


if __name__ == "__main__":
    main()
