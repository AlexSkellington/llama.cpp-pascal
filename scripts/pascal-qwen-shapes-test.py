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
  ENGAGE_ENV_FILE              ple_engage: your copy of the production child environment (optional)
  PROD_ENV                     lp0187_cap, pool_prod, paged, kvu_load: production switches as "K=V K=V"
  LP_CAPS, LP_MARGIN_MIB, LP_LONG_TOKENS                   lp0187_cap (see step_lp0187_cap)
  POOLP_LONG, POOLP_NEIGHBOR, POOLP_STRESS_N, POOLP_STRESS_MAX   pool_prod (see step_pool_prod)
  PAGED_NEIGHBOR, PAGED_FULL, PAGED_MATCH_LONG, PAGED_STRESS_N, PAGED_STRESS_MAX   paged (see step_paged)
  KVU_LOAD_OLD                 kvu_load: 1 also loads the old reserve (LLAMA_KV_UNIFIED_RES=0), expected to abort
Variables LLAMA_ARG_* and LLAMA_LOG_* in the shell are not passed to any run (they change arguments silently).

Steps: idle | ops | identity | perf | ple | rep | all   (all = idle ops identity perf ple)
       server | ple_prod | determinism | pool   (llama-server on test ports 8091-8094, each run on its own)
       ple_engage | lp0187_cap | pool_prod      (12-16 asks, ports 8095-8097, each run on its own)
       paged                                    (LLAMA_KV_PAGED, port 8098, on its own)
       kvu_load                                 (shared-pool load canary, port 8099; run before pool_prod and paged)
       placement | patch_fire | nsys | knobs    (round 8, ports 8100-8103, each run on its own; nsys needs Nsight Systems)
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
    dict(name="ple_uva",   env="LLAMA_PLE_UVA=1",        bin="BR", models=["Q4"], id_ubs=[1, 512], perf=["tg", "pp"],
         kld_ok=True),
    # pascal 0362302c2: GGML_CUDA_MMQ_ROW_INNERMOST=0 goes back to the column-innermost MoE grid order (issue 54, 12-16 d).
    # The order only differs once an expert gets more tokens than one MMQ tile, so only big prefill ubatches can move;
    # decode is the same kernel launch either way. Outputs must stay bit-identical (only the block order changes).
    dict(name="row_outer", env="GGML_CUDA_MMQ_ROW_INNERMOST=0", bin="BR", models=["Q4", "Q36"], id_ubs=[512, 2048],
         perf=["pp"]),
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
            "LLAMA_QSA_PREFIX_BYPASS", "LLAMA_MTP_DRAFT_NO_PP", "LLAMA_QWEN4_PLE_UVA", "LLAMA_PLE_UVA", "LLAMA_KV_PAGED")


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


PLE_LINE = "PLE_UVA"  # every load line and warning of the switch names it (LLAMA_PLE_UVA, old name LLAMA_QWEN4_PLE_UVA)
PLE_FALLBACK = ("cannot gather", "using a CPU buffer instead", "needs the CUDA backend", "ignored", "no mapped pinned buffer")
# library INFO lines (the PLE load line, "loading model tensors") print at verbosity 4 in this fork, not at 3
LV_INFO = "4"


def step_ple():
    """LLAMA_QWEN4_PLE_UVA memory check on Qwen4: the tg benchmark once without (D) and once with (A) the switch,
    under SPLIT_PLE (default the production topology "-sm tensor -ts 1,1").

    Every run logs at verbosity 4 to its own file (--log-file), besides the captured output: this fork prints library
    INFO lines at verbosity 4, so at 3 the load line never shows. engaged = A's load line "LLAMA_QWEN4_PLE_UVA: ...
    kept in CUDA_Host_Mapped". The rows are gathered by the CPU under -sm tensor and by a GPU otherwise. If neither copy has the line, the fallback evidence is
    used and named: no fallback warning and A's host RSS at least 90 % of the table above D's.
    PASS = both runs finish, engaged, and no GPU uses more than 64 MiB above D."""
    split = shlex.split(os.environ.get("SPLIT_PLE", "-sm tensor -ts 1,1"))
    table = ple_table_bytes(MODELS["Q4"]) if not DRY else None
    res = {}
    for arm, env in (("D", ""), ("A", "LLAMA_PLE_UVA=1")):
        lfile = os.path.join(OUT, "logs", f"ple_mem_{arm}.logfile")
        cmd = [tool("BR", "llama-batched-bench"), "-m", MODELS["Q4"], "-c", "4096", "-b", "2048", "-ub", "512",
               "-npp", "512", "-ntg", "128", "-npl", "1,2,3,4", "-ngl", "99", "--output-format", "jsonl",
               "-lv", LV_INFO, "--log-file", lfile] + split
        rc, out, gpu, rss = run_sampled(cmd, env, f"ple_mem_{arm}")
        text = out + ("\n" + open(lfile, errors="replace").read() if os.path.exists(lfile) else "")
        line = next((l.strip() for l in text.splitlines() if PLE_LINE in l and "kept in" in l and not l.startswith("#")), "")
        warn = next((l.strip() for l in text.splitlines()
                     if PLE_LINE in l and not l.startswith("#") and any(w in l for w in PLE_FALLBACK)), "")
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
    sm = split[split.index("-sm") + 1] if "-sm" in split else split[split.index("--split-mode") + 1] if "--split-mode" in split else "layer"
    gather = "-" if not engaged else "CPU" if sm == "tensor" else "GPU"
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

    def __init__(self, args, env_str, tag, port, lv="3", env_extra=None, wrap=None):
        self.port, self.tag = port, tag
        env = clean_env()
        for k, v in (env_extra or {}).items():
            env[k] = v
        for kv in env_str.split():
            k, v = kv.split("=", 1)
            env[k] = v
        os.makedirs(os.path.join(OUT, "logs"), exist_ok=True)
        self.logf = os.path.join(OUT, "logs", tag + ".log")
        srv = os.path.join(os.environ.get("SERVER_BIN", BINS["BR"]), "llama-server")
        args = strip_args(args, {"-lv": 1, "--verbosity": 1, "--log-verbosity": 1})  # the test sets its own
        self.cmd = list(wrap or []) + [srv] + args + ["-lv", lv, "--host", "127.0.0.1", "--port", str(port)]
        self.fh = open(self.logf, "w")
        self.fh.write(f"# env: {env_str} {' '.join(f'{k}={v}' for k, v in (env_extra or {}).items())}\n"
                      f"# cmd: {shlex.join(self.cmd)}\n")
        self.fh.flush()
        # stdin is a pipe held open until stop(): the fork's server shuts down when its stdin reaches EOF, which a
        # headless runner (closed stdin) hit 0.1 s after listening (tester's note on issue 54, 12-16)
        self.p = subprocess.Popen(self.cmd, env=env, stdout=self.fh, stderr=subprocess.STDOUT, stdin=subprocess.PIPE)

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

    def layout(self):
        """GET /props "layout": where the PLE table lives and the KV layout, as the server runs ({} if missing)."""
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/props", timeout=60) as r:
                return json.load(r).get("layout", {})
        except Exception:  # noqa: BLE001
            return {}

    def libs(self):
        """Paths of the llama and ggml libraries the server process has loaded (to catch an LD_LIBRARY_PATH that
        points at another build)."""
        try:
            paths = {l.split()[-1] for l in open(f"/proc/{self.p.pid}/maps") if "/lib" in l and ".so" in l}
        except OSError:
            return []
        return sorted(x for x in paths if re.search(r"lib(llama|ggml)[^/]*\.so", x))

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
        try:
            self.p.stdin.close()
        except Exception:  # noqa: BLE001
            pass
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

    def snap(self):
        return dict(self.peak)

    @staticmethod
    def total_mib(i):
        if DRY:
            return "?"
        q = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.total", "--format=csv,noheader,nounits"],
                           stdout=subprocess.PIPE, text=True).stdout
        for line in q.strip().splitlines():
            k, mib = [x.strip() for x in line.split(",")]
            if k == str(i):
                return mib
        return "?"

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


SHORT_PROBE = "Chat 0: write a short story about a lighthouse."  # one prompt: the same greedy text and MTP acceptance


def top_at(srv, prompt, prefix, n_probs=5):
    """The n_probs most likely next tokens after prompt + prefix (token ids), as [(id, logprob)], greedy."""
    st, j = srv.post("/tokenize", dict(content=prompt, add_special=True))
    if st != 200:
        return []
    st, j = srv.post("/completion", dict(prompt=j["tokens"] + list(prefix), n_predict=1, temperature=0, n_probs=n_probs,
                                         cache_prompt=False))
    if st != 200:
        return []
    cp = (j.get("completion_probabilities") or [{}])[0]
    top = cp.get("top_logprobs") or cp.get("top_probs") or cp.get("probs") or []
    out = []
    for t in top:
        v = t.get("logprob", t.get("prob"))
        if "prob" in t and "logprob" not in t and v:
            import math
            v = math.log(max(v, 1e-30))
        out.append((t.get("id", t.get("tok_str")), v))
    return out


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
        srv = Server(base + (extra if on else []), "LLAMA_PLE_UVA=1" if on else "", f"ple_prod_{arm}", 8092)
        gs = GpuSampler()
        r = dict(tps=[], ok=False)
        try:
            if not srv.ready():
                log(f"ple_prod {arm}: server did not start, see logs/ple_prod_{arm}.log")
            else:
                r["ple"] = srv.layout().get("ple_table", {}).get("buffer", "-")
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
        r["line"] = next((l.strip() for l in text.splitlines() if PLE_LINE in l and not l.startswith("#")), "-")
        r["overlap"] = "split overlap (0090)" in text
        r["med"] = sorted(r["tps"])[len(r["tps"]) // 2] if r["tps"] else 0.0
        r["peak"] = " ".join(f"gpu{i}:{v}" for i, v in sorted(peak.items()))
        res[arm] = r
        log(f"ple_prod {arm}: median {r['med']:.2f} tok/s of {r['tps']}, major faults {r.get('majflt')}, "
            f"MemAvailable {r.get('avail')} MiB, Cached {r.get('cached')} MiB, lanes {r['overlap']}, "
            f"PLE table in {r.get('ple', '-')}, {r['line']}")
    ps, v = pct_pairs([res["OFF1"]["med"], res["OFF2"]["med"]], [res["ON1"]["med"], res["ON2"]["med"]])
    for arm, r in res.items():
        write_row("ple_prod.csv", dict(arm=arm, median_tps=f"{r['med']:.2f}", probes=" ".join(f"{x:.2f}" for x in r["tps"]),
                                       major_faults=r.get("majflt", "-"), mem_available=r.get("avail", "-"),
                                       cached=r.get("cached", "-"), lanes=r["overlap"], peak_vram_mib=r["peak"],
                                       ple_buffer=r.get("ple", "-"), load_line=r["line"], extra=" ".join(extra) if arm.startswith("ON") else "",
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


# ------------------------------------------------------------------------------------------------------- ple_engage
def env_from_file(var):
    """The environment in the file named by env var: KEY=VALUE lines (an "export " prefix is allowed) or a
    NUL-separated /proc/<pid>/environ dump. {} if the variable is unset. Never a file under /etc/llamacpp."""
    path = os.environ.get(var, "")
    if not path:
        return {}
    if os.path.realpath(path).startswith("/etc/llamacpp"):
        sys.exit(f"STOP: {var} points into /etc/llamacpp; use your own copy")
    raw = open(path, "rb").read().decode(errors="replace")
    items = raw.split("\0") if "\0" in raw else raw.splitlines()
    env = {}
    for it in items:
        it = it.strip()
        if it.startswith("export "):
            it = it[7:].strip()
        if not it or it.startswith("#") or "=" not in it:
            continue
        k, v = it.split("=", 1)
        env[k.strip()] = v.strip().strip('"').strip("'")
    return env


VERBOSITY_FLAGS = ("-lv", "--verbosity", "--log-verbosity", "-v", "--verbose", "--log-disable", "--log-file",
                   "--log-colors", "--log-prefix", "--log-timestamps")


def step_ple_engage():
    """Item 1a (12-16): does LLAMA_QWEN4_PLE_UVA take effect under the production arguments?

    The evidence so far was the log and RSS, and neither can show it: this fork prints library INFO lines (the PLE load
    line and "loading model tensors") only at verbosity 4, and under --lazy-mode off the table is resident either way.
    This step asks the server instead: GET /props "layout" -> ple_table.buffer is CUDA_Host_Mapped when the switch
    took effect.

    SERVER_ARGS_FILE = your copy of the production Q4 child arguments. ENGAGE_ENV_FILE (optional) = your copy of the
    production child's environment (KEY=VALUE lines or a /proc/<pid>/environ dump); its LLAMA_QWEN4_PLE_UVA is
    replaced by each arm's value. Arms, each a fresh server on port 8095 at verbosity 4:
      OFF   the production arguments and environment, without the switch
      ON    the same with LLAMA_QWEN4_PLE_UVA=1, LD_LIBRARY_PATH of the environment file left out
      ON_LD the same with that LD_LIBRARY_PATH kept (only if the file has one): tells whether it loads another build
    Per arm: ple_table from /props, the libllama/libggml files the process loaded, the PLE lines in the log, whether
    "loading model tensors" shows now, and the verbosity flags of the production arguments.
    PASS = OFF reports a buffer other than CUDA_Host_Mapped and ON reports CUDA_Host_Mapped. If ON_LD differs from ON,
    the environment's LD_LIBRARY_PATH explains the bisect result. The server only loads; no request is sent."""
    base = args_from_file("SERVER_ARGS_FILE")
    penv = env_from_file("ENGAGE_ENV_FILE")
    penv.pop("LLAMA_QWEN4_PLE_UVA", None)
    penv.pop("LLAMA_PLE_UVA", None)
    ld = penv.pop("LD_LIBRARY_PATH", None)
    vflags = [f"{x} {base[i + 1]}" if i + 1 < len(base) and not base[i + 1].startswith("-") else x
              for i, x in enumerate(base) if x in VERBOSITY_FLAGS]
    venv = {k: v for k, v in penv.items() if k.startswith("LLAMA_LOG") or k == "LLAMA_ARG_LOG_VERBOSITY"}
    log(f"ple_engage: production verbosity flags {vflags or 'none'} env {venv or 'none'} (library INFO lines need 4); "
        f"environment file: {len(penv)} variables, LD_LIBRARY_PATH {'set' if ld else 'not set'}")
    arms = [("OFF", "", None), ("ON", "LLAMA_PLE_UVA=1", None)]
    if ld:
        arms.append(("ON_LD", "LLAMA_PLE_UVA=1", ld))
    srv_dir = os.path.realpath(os.environ.get("SERVER_BIN", BINS["BR"]))
    res = {}
    for arm, env, ldp in arms:
        extra = dict(penv)
        if ldp:
            extra["LD_LIBRARY_PATH"] = ldp
        srv = Server(base, env, f"ple_engage_{arm}", 8095, lv=LV_INFO, env_extra=extra)
        r = dict(up=False, ple={}, libs=[])
        try:
            r["up"] = srv.ready()
            if r["up"]:
                r["ple"] = srv.layout().get("ple_table", {})
                r["libs"] = srv.libs()
        finally:
            text = srv.text()
            srv.stop()
        r["lines"] = [l.strip() for l in text.splitlines() if PLE_LINE in l and not l.startswith("#")]
        r["load_info"] = "loading model tensors" in text
        r["foreign_libs"] = [x for x in r["libs"] if not os.path.realpath(x).startswith(srv_dir)]
        res[arm] = r
        log(f"ple_engage {arm}: started {r['up']}, ple_table {r['ple'] or '-'}, libraries {r['libs'] or '-'}"
            f"{' (NOT from ' + srv_dir + ')' if r['foreign_libs'] else ''}, 'loading model tensors' shown {r['load_info']}, "
            f"PLE lines {r['lines'] or 'none'}")
    off_buf = res["OFF"]["ple"].get("buffer", "-")
    on_buf = res["ON"]["ple"].get("buffer", "-")
    ok = res["OFF"]["up"] and res["ON"]["up"] and "Host_Mapped" not in off_buf and "Host_Mapped" in on_buf
    for arm, r in res.items():
        write_row("ple_engage.csv", dict(arm=arm, started=r["up"], ple_buffer=r["ple"].get("buffer", "-"),
                                         ple_mib=r["ple"].get("mib", "-"), lazy=r["ple"].get("lazy", "-"),
                                         libs=" ".join(r["libs"]) or "-", libs_not_from_server_bin=" ".join(r["foreign_libs"]) or "-",
                                         loading_line_shown=r["load_info"], ple_lines=" | ".join(r["lines"]) or "-",
                                         prod_verbosity=" ".join(vflags) or "-",
                                         result=("PASS" if ok else "FAIL") if arm == "ON" else "-"))
    msg = f"ple_engage: {'PASS' if ok else 'FAIL'} (OFF {off_buf}, ON {on_buf}"
    if "ON_LD" in res:
        msg += f", ON with the environment's LD_LIBRARY_PATH {res['ON_LD']['ple'].get('buffer', '-')}"
    log(msg + ")")
    return ok


# ------------------------------------------------------------------------------------------------------- lp0187_cap
def gpu_free():
    """Free MiB per GPU now (memory.total - memory.used)."""
    if DRY:
        return {}
    q = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.total,memory.used", "--format=csv,noheader,nounits"],
                       stdout=subprocess.PIPE, text=True).stdout
    res = {}
    for line in q.strip().splitlines():
        i, tot, used = [x.strip() for x in line.split(",")]
        res[i] = int(tot) - int(used)
    return res


def slots_off_reason(env_str):
    """Why the 0187 decode slots are off for a server started with env_str on top of this environment, or None.
    They exist only with LLAMA_LP0085_MAIN=1 or 2 (and not LLAMA_LP0085=0 / LLAMA_LP0187=0); without them
    LLAMA_LP0187_KV changes nothing, /props shows lp0198_kv 0 and no "decode slots reserved" line prints."""
    env = {k: v for k, v in os.environ.items() if k not in SWITCHES}
    for kv in env_str.split():
        k, v = kv.split("=", 1)
        env[k] = v
    num = lambda k: int(env[k]) if env.get(k, "").lstrip("-").isdigit() else None  # noqa: E731
    if num("LLAMA_LP0085") == 0:
        return "LLAMA_LP0085=0"
    if num("LLAMA_LP0187") == 0:
        return "LLAMA_LP0187=0"
    if not num("LLAMA_LP0085_MAIN"):
        return "LLAMA_LP0085_MAIN is not set (the slots need 1 or 2)"
    return None


def step_lp0187_cap():
    """Item 5b (12-16): how high can LLAMA_LP0187_KV go on the Hub? The cap does not use host RAM: it is the KV length
    the decode slots (0187) are reserved for, so a higher cap makes every slot's compute buffer larger on every GPU.
    A slot is only reserved while it fits LLAMA_LP0187_MIB (384 MiB by default) and leaves LLAMA_LP0187_KEEP_MIB
    (768) free; a cap too high loses slots for every chat, short ones included (that is what 0198 fixed at 671k).

    SERVER_ARGS_FILE = your copy of the production Q4 child arguments (ctx 819200), PROD_ENV (optional) = the
    production switches as "K=V K=V" (for example the live GDN/MoE switches) without LLAMA_LP0187_KV.
    LP_CAPS (default 262144,393216,524288): one fresh server per cap on port 8096; per cap /props kv.lp0198_kv, the
    log's "N of M decode slots reserved" line, free MiB per GPU after load, and the median of 3 greedy 150-token
    probes on a short prompt. A cap PASSES if the server starts, lp0198_kv equals it, every slot is reserved (N == M,
    as at 262144) and every GPU keeps LP_MARGIN_MIB (default 768) free after load.
    LP_LONG_TOKENS (default 0 = skip; about 300000 to test the range Alex wants): D A A D at that KV length, D = cap
    262144 (the length is above it, so the main scheduler runs the batch), A = the highest passing cap (the slot
    runs it): each arm prefills the prompt once, then 3 cached greedy 150-token probes. A GAIN by Alex's rule is the
    case for raising the cap; NEUTRAL means 262144 is enough."""
    base = args_from_file("SERVER_ARGS_FILE")
    penv = os.environ.get("PROD_ENV", "")
    if "LLAMA_LP0187_KV" in penv:
        sys.exit("STOP: PROD_ENV must not set LLAMA_LP0187_KV (this step sets it)")
    caps = [int(x) for x in os.environ.get("LP_CAPS", "262144,393216,524288").split(",") if x]
    off = slots_off_reason(penv)
    if off:
        # 12-16 round 3: every cap read lp0198_kv 0 with no slot line; that is this case, not a failing cap
        write_row("lp0187_cap.csv", dict(cap="-", started="-", lp0198_kv="-", result="NOT RUN",
                                         detail=f"decode slots are off in this environment: {off}; the cap does nothing"))
        log(f"lp0187_cap: NOT RUN - decode slots are off in this environment ({off}); LLAMA_LP0187_KV does nothing")
        return
    margin = int(os.environ.get("LP_MARGIN_MIB", "768"))
    n_long = int(os.environ.get("LP_LONG_TOKENS", "0"))
    short = dict(prompt="Write a short story about a lighthouse keeper and a storm.", n_predict=150, temperature=0,
                 seed=1, ignore_eos=True, cache_prompt=False)
    passed = []
    for cap in caps:
        srv = Server(base, f"{penv} LLAMA_LP0187_KV={cap}".strip(), f"lp0187_cap_{cap}", 8096)
        r = dict(up=False, kv={}, free={}, tps=[])
        try:
            r["up"] = srv.ready()
            if r["up"]:
                r["kv"] = srv.layout().get("kv", {})
                r["free"] = gpu_free()
                srv.post("/completion", short)
                for _ in range(3):
                    st, j = srv.post("/completion", short)
                    if st == 200:
                        r["tps"].append(j.get("timings", {}).get("predicted_per_second", 0.0))
        finally:
            text = srv.text()
            srv.stop()
        m = re.search(r"(\d+) of (\d+) decode slots reserved[^\n]*", text)
        arena = re.search(r"shared arena of (\d+) MiB per device", text)
        n_res, n_all = (int(m.group(1)), int(m.group(2))) if m else (-1, -1)
        min_free = min(r["free"].values()) if r["free"] else -1
        ok = r["up"] and r["kv"].get("lp0198_kv") == cap and n_res == n_all > 0 and (DRY or min_free >= margin)
        if ok:
            passed.append(cap)
        med = sorted(r["tps"])[len(r["tps"]) // 2] if r["tps"] else 0.0
        write_row("lp0187_cap.csv", dict(cap=cap, started=r["up"], lp0198_kv=r["kv"].get("lp0198_kv", "-"),
                                         n_ctx_seq=r["kv"].get("n_ctx_seq", "-"), slots=f"{n_res} of {n_all}",
                                         arena_mib=arena.group(1) if arena else "-",
                                         free_mib=" ".join(f"gpu{i}:{v}" for i, v in sorted(r["free"].items())) or "-",
                                         short_tps=f"{med:.2f}", result="PASS" if ok else "FAIL"))
        log(f"lp0187_cap {cap}: {'PASS' if ok else 'FAIL'} - started {r['up']}, lp0198_kv {r['kv'].get('lp0198_kv')}, "
            f"{m.group(0) if m else 'no slot line'}, free MiB {r['free']}, short decode {med:.2f} tok/s")
    if n_long <= 0:
        log("lp0187_cap: long-KV A/B skipped (LP_LONG_TOKENS not set)")
        return
    hi = max([c for c in passed if c > 262144], default=0)
    if not hi:
        log("lp0187_cap: no cap above 262144 passed; long-KV A/B skipped")
        return
    if not 262144 < n_long < hi:
        log(f"lp0187_cap: LP_LONG_TOKENS {n_long} must lie between 262144 and {hi} to compare the two paths; skipped")
        return
    tps = {}
    for i, cap in enumerate((262144, hi, hi, 262144)):
        srv = Server(base, f"{penv} LLAMA_LP0187_KV={cap}".strip(), f"lp0187_long_{i}_{cap}", 8096)
        vals = []
        try:
            if srv.ready():
                text = prompt_of(srv, n_long, salt=4242)
                body = dict(prompt=text, n_predict=150, temperature=0, seed=1, ignore_eos=True, cache_prompt=True)
                srv.post("/completion", body)  # prefill once; the probes reuse the cached prompt
                for _ in range(3):
                    st, j = srv.post("/completion", body)
                    if st == 200:
                        vals.append(j.get("timings", {}).get("predicted_per_second", 0.0))
        finally:
            srv.stop()
        tps[i] = sorted(vals)[len(vals) // 2] if vals else 0.0
        log(f"lp0187_cap long {i} cap {cap}: {vals}")
    ps, v = pct_pairs([tps[0], tps[3]], [tps[1], tps[2]])
    write_row("lp0187_cap.csv", dict(cap=f"long {n_long}: 262144 vs {hi}", started="-", lp0198_kv="-", n_ctx_seq="-",
                                     slots="-", arena_mib="-", free_mib="-",
                                     short_tps=" ".join(f"{tps[k]:.2f}" for k in range(4)),
                                     result=f"{' '.join(f'{p:+.2f}%' for p in ps)} {v}"))
    log(f"lp0187_cap long-KV {n_long}: 262144 vs {hi}: {' '.join(f'{p:+.2f}%' for p in ps)} -> {v}")


# --------------------------------------------------------------------------------------------------------- pool_prod
def step_pool_prod():
    """Alex's ask (12-16): any single chat can use the whole 819200 context, the pool shared between the chats.

    SERVER_ARGS_FILE = your copy of the production Q4 child arguments (ctx 819200, -np 2, spec args, mmproj, tensor
    split); PROD_ENV (optional) = the production switches as "K=V K=V", LLAMA_LP0187_KV=262144 included. Port 8097.
    D = the arguments as they are (two separate halves of 409600); U = the same plus --kv-unified --kv-pool-sched.
    Checks:
      a. U's /props kv: unified, n_ctx_slot above n_ctx / n_slots (it is min(n_ctx, n_ctx_train))
      b. U answers one chat with a prompt of POOLP_LONG tokens (default 450000, more than half of 819200) and a
         second chat during it; no "Context size has been exceeded", no CUDA error, healthy after
      c. correctness: the same greedy 200-token answer to a 2000-token prompt on D and on U (as_is, MTP draft on).
         Round 7: on 80516adfd the answers differed from token 4. The shared pool measures its own ubatch table, which
         stops lower than today's one-sequence table (CPU: 1152 vs 1280 tokens), so the 2000-token prompt is split
         differently, and on the GPU a different split gives slightly different numbers. c now also runs D and U with
         LLAMA_UB_FIXED=POOLP_FIXED_UB (default 512: the same split on both) and reports, where D and U differ, D's
         top-5 next tokens at the first differing position (a near tie flips on any change of split or kernel).
         PASS = identical with the same split (c-fixed); the as-is row is INFO
      d. cost of sharing: decode speed of a short chat while the other chat holds POOLP_NEIGHBOR tokens (default
         300000) in its slot, D U U D. In one pool every chat's attention, QSA scoring and the 0198 slot choice span
         the pool's used cells, so a short chat next to a long one may decode slower than in its own half; this
         measures it. PASS = not a REGRESSION by Alex's rule (a REGRESSION is a finding to weigh, not a crash)
      e. stress on U: POOLP_STRESS_N (default 12) requests, prompts 256 to POOLP_STRESS_MAX (32768), a quarter dropped mid-stream: all
         answered, log clean, healthy
      f. peak VRAM per GPU on U at most D's peak + 256 MiB after the same work on both: the greedy answer and one
         chat of POOLP_SAME_LONG tokens (default 400000, what one half holds today) with a second chat beside it.
         On 80516adfd only U ran a long chat (446k), D only the 2000-token answer, so the +634/+598 MiB compared
         different work: the attention's scratch for a long chat grows with its length. U's peak after b (more than
         half) and e is INFO with the headroom left
      g. prefill speed of a POOLP_PP-token prompt alone (default 32000), D U U D, in the d servers before the neighbor:
         PASS = not a REGRESSION (the shared pool's ubatch table is its own, so its prompt split can differ)
    Rows are written as each check finishes, so a crash later in the step keeps them.
    Enabling it in production needs Alex's go after a PASS."""
    base = args_from_file("SERVER_ARGS_FILE")
    base = strip_args(base, {"-kvu": 0, "--kv-unified": 0, "-no-kvu": 0, "--no-kv-unified": 0,
                             "--kv-pool-sched": 0, "--no-kv-pool-sched": 0})
    penv = os.environ.get("PROD_ENV", "")
    n_long = int(os.environ.get("POOLP_LONG", "450000"))
    n_nb = int(os.environ.get("POOLP_NEIGHBOR", "300000"))
    n_stress = int(os.environ.get("POOLP_STRESS_N", "12"))
    max_stress = int(os.environ.get("POOLP_STRESS_MAX", "32768"))
    n_same = int(os.environ.get("POOLP_SAME_LONG", "400000"))
    n_pp = int(os.environ.get("POOLP_PP", "32000"))
    fixed_ub = os.environ.get("POOLP_FIXED_UB", "512")
    uni = base + ["--kv-unified", "--kv-pool-sched"]
    rows, peaks, answers, same_pk, prompts = [], {}, {}, {}, {}

    def check(name, ok, detail, info=False):
        r = dict(check=name, result="INFO" if info else "PASS" if ok else "FAIL", detail=detail)
        rows.append(r)
        write_row("pool_prod.csv", r)
        log(f"pool_prod {r['check']}: {r['result']} - {r['detail']}")

    def greedy(srv):
        prompts["c"] = prompt_of(srv, 2000, salt=31)
        st, j = srv.post("/completion", dict(prompt=prompts["c"], n_predict=200, temperature=0,
                                             seed=1, cache_prompt=False, return_tokens=True))
        return j.get("tokens") if st == 200 else None

    def same_work(srv):
        """the work both arms run before f's peak: one chat of n_same tokens and a second chat beside it"""
        if n_same <= 0:
            return
        import threading
        side = []
        th = threading.Thread(target=lambda: side.append(srv.post("/completion", dict(
            prompt=prompt_of(srv, 4000, salt=79), n_predict=256, temperature=0, ignore_eos=True))[0]))
        text = prompt_of(srv, n_same, salt=57)
        th.start()
        srv.post("/completion", dict(prompt=text, n_predict=32, temperature=0, ignore_eos=True))
        th.join()

    def first_diff(x, y):
        return next((k for k, (a, b) in enumerate(zip(x or [], y or [])) if a != b), None)

    # a, b, c(U), e, f(U)
    gs = GpuSampler()
    srv = Server(uni, penv, "pool_prod_U", 8097)
    try:
        if not srv.ready():
            check("a: unified layout", False, "server did not start, see logs/pool_prod_U.log")
        else:
            kv = srv.layout().get("kv", {})
            half = kv.get("n_ctx", 0) // max(1, kv.get("n_slots", 1))
            check("a: unified layout", kv.get("unified") is True and kv.get("n_ctx_slot", 0) > half,
                  f"{kv} (per chat {kv.get('n_ctx_slot')} vs {half} today)")
            answers["U"] = greedy(srv)
            same_work(srv)
            same_pk["U"] = gs.snap()
            import threading
            side = []
            th = threading.Thread(target=lambda: side.append(srv.post("/completion", dict(
                prompt=prompt_of(srv, 4000, salt=77), n_predict=512, temperature=0, ignore_eos=True))[0]))
            text_long = prompt_of(srv, n_long, salt=55)
            th.start()
            t0 = time.time()
            st, j = srv.post("/completion", dict(prompt=text_long, n_predict=64, temperature=0, ignore_eos=True))
            th.join()
            took = time.time() - t0
            log_text = srv.text()
            hits = {w: log_text.count(w) for w in POOL_BAD_LOG if w in log_text}
            ok = st == 200 and j.get("tokens_predicted", 0) == 64 and side == [200] and not hits and srv.healthy()
            check("b: one chat beyond half", ok,
                  f"prompt {j.get('tokens_evaluated', '?') if st == 200 else n_long} tokens: http {st} in {took:.0f} s, "
                  f"second chat {side}, log {hits or 'clean'}; {str(j)[:200] if st != 200 else ''}")
            good, bad = stress_run(srv, n_stress, max_stress, 1024, seed=9)
            log_text = srv.text()
            hits = {w: log_text.count(w) for w in POOL_BAD_LOG if w in log_text}
            check("e: stress", not bad and not hits and srv.healthy(),
                  f"{good}/{n_stress} ok, log {hits or 'clean'}, {log_text.count('kv-pool: swapped out')} swaps; "
                  + "; ".join(bad[:4]))
    finally:
        srv.stop()
        peaks["U"] = gs.stop()

    # c(D), f(D)
    gs = GpuSampler()
    srv = Server(base, penv, "pool_prod_D", 8097)
    tie = []
    try:
        if srv.ready():
            answers["D"] = greedy(srv)
            k = first_diff(answers.get("D"), answers.get("U"))
            if k is not None:
                tie = top_at(srv, prompts["c"], answers["D"][:k])
            same_work(srv)
            same_pk["D"] = gs.snap()
    finally:
        srv.stop()
        peaks["D"] = gs.stop()
    same = answers.get("D") is not None and answers.get("D") == answers.get("U")
    first = first_diff(answers.get("D"), answers.get("U"))
    tie_s = ""
    if first is not None:
        tie_s = (f"; D's top-5 at token {first}: " + " ".join(f"{t}:{lp:.3f}" for t, lp in tie) +
                 f" (D took {answers['D'][first]}, U took {answers['U'][first]})")
    check("c: same greedy answer (as is)", same, ("identical 200 tokens" if same else
          f"differ from token {first}{tie_s}" if first is not None else f"missing answer (D {answers.get('D') is not None}, "
                                                                        f"U {answers.get('U') is not None})"), info=True)

    # c-fixed: the same prompt split on both (LLAMA_UB_FIXED), a short server each
    fx = {}
    for arm in ("D", "U"):
        srv = Server(uni if arm == "U" else base, (penv + f" LLAMA_UB_FIXED={fixed_ub}").strip(),
                     f"pool_prod_cfix_{arm}", 8097)
        try:
            if srv.ready():
                fx[arm] = greedy(srv)
        finally:
            srv.stop()
    ffirst = first_diff(fx.get("D"), fx.get("U"))
    fsame = fx.get("D") is not None and fx.get("D") == fx.get("U")
    check(f"c-fixed: same greedy answer, both split at {fixed_ub}", fsame,
          "identical 200 tokens: the as-is difference is the prompt split, not the layout" if fsame else
          f"differ from token {ffirst} with the same split: a layout difference to look at" if ffirst is not None else
          f"missing answer (D {fx.get('D') is not None}, U {fx.get('U') is not None})")

    # d (and g): short chat next to a long one, D U U D; g first, before the neighbor
    tps, pps = {}, {}
    for i, arm in enumerate(("D", "U", "U", "D")):
        srv = Server(uni if arm == "U" else base, penv, f"pool_prod_cost_{i}{arm}", 8097)
        vals = []
        try:
            if srv.ready():
                if n_pp > 0:
                    st, j = srv.post("/completion", dict(prompt=prompt_of(srv, n_pp, salt=90 + i), n_predict=1,
                                                         id_slot=1, cache_prompt=False))
                    pps[i] = j.get("timings", {}).get("prompt_per_second", 0.0) if st == 200 else 0.0
                srv.post("/completion", dict(prompt=prompt_of(srv, n_nb, salt=66), n_predict=1, id_slot=0,
                                             cache_prompt=True))
                # one prompt for every probe: the same greedy text, so the MTP acceptance is the same in every probe
                for k in range(6):
                    st, j = srv.post("/completion", dict(prompt=SHORT_PROBE, n_predict=150, temperature=0, seed=1,
                                                         ignore_eos=True, id_slot=1, cache_prompt=False))
                    if st == 200 and k > 0:
                        vals.append(j.get("timings", {}).get("predicted_per_second", 0.0))
        finally:
            srv.stop()
        tps[i] = sorted(vals)[len(vals) // 2] if vals else 0.0
    if n_pp > 0:
        ps, v = pct_pairs([pps.get(0, 0), pps.get(3, 0)], [pps.get(1, 0), pps.get(2, 0)])
        check("g: prefill alone, U vs D", v not in ("REGRESSION", "RUN FAILED"),
              f"{n_pp}-token prompt; tok/s D {pps.get(0, 0):.1f} U {pps.get(1, 0):.1f} U {pps.get(2, 0):.1f} "
              f"D {pps.get(3, 0):.1f}, pairs {' '.join(f'{p:+.2f}%' for p in ps)} -> {v}")
    ps, v = pct_pairs([tps[0], tps[3]], [tps[1], tps[2]])
    check("d: short chat beside a long one", v not in ("REGRESSION", "RUN FAILED"),
          f"neighbor {n_nb} tokens; tok/s D {tps[0]:.2f} U {tps[1]:.2f} U {tps[2]:.2f} D {tps[3]:.2f}, pairs "
          f"{' '.join(f'{p:+.2f}%' for p in ps)} -> {v}")
    su, sd = same_pk.get("U", {}), same_pk.get("D", {})
    over = {i: (su.get(i, 0), sd.get(i, 0)) for i in su if su.get(i, 0) > sd.get(i, 0) + 256}
    check("f: VRAM after the same work", bool(su) and bool(sd) and not over,
          f"after the greedy answer and a {n_same}-token chat with a second beside it: " +
          (" ".join(f"gpu{i}: U {su.get(i)} D {sd.get(i)} MiB" for i in sorted(set(su) | set(sd))) or "-"))
    check("f-info: U's peak over the whole step", True,
          " ".join(f"gpu{i}: U {peaks['U'].get(i)} of {GpuSampler.total_mib(i)} MiB" for i in sorted(peaks.get("U", {})))
          + f" (b: {n_long} tokens, e: stress)", info=True)


# ------------------------------------------------------------------------------------------------------------- paged
PAGED_GATE_PCT = 1.0  # Alex's ask (12-16): a short chat's decode next to a long one within 1 % of the same chat alone


def kvu_load_lines(text):
    """The lines that say how a context sized its compute buffers, and the abort if there was one."""
    keep = ("reserve ubatch", "compute buffer size", "0187e", "n_ubatch_reserve", "GGML_ASSERT", "0175", "failed to")
    return [ln.strip() for ln in text.splitlines() if any(k in ln for k in keep)][:40]


def kvu_compute_mib(text):
    """Sum of the 'compute buffer size = X MiB' lines (the text context, then the mmproj if it logs one)."""
    return sum(float(m) for m in re.findall(r"compute buffer size = +([\d.]+) MiB", text))


def step_kvu_load():
    """Load canary for the shared pool (round 5): production arguments, with and without --kv-unified --kv-pool-sched.

    SERVER_ARGS_FILE and PROD_ENV as for pool_prod. Port 8099. On a358ff29e the U arm aborted at load on every try
    (GGML_ASSERT(meta_buf_ctx->bufs[i]) while the mmproj loaded): under --kv-unified the prompt graph's indexer and mask
    tensors span the whole pool (n_ctx) rather than one sequence's share (n_ctx/n_seq), so the text context reserved
    about twice the compute buffers and left the mmproj too little VRAM. The branch now reserves those buffers for
    n_ubatch/n_seq tokens under --kv-unified (the adaptive ubatch keeps the full ubatch wherever it fits).
    Arms, one server each, -lv 4 so the buffer lines show:
      D   production arguments as today (reference)
      U   plus --kv-unified --kv-pool-sched
      U0  U with LLAMA_KV_UNIFIED_RES=0 LLAMA_KVU_POOL_FULL=1 (the old reserve), only when KVU_LOAD_OLD=1: expected
          to abort as before. Round 7: on 80516adfd U0 had only RES=0, which left round 6's shared pool count on, so
          it loaded; both switches give the reserve of a358ff29e
    Checks:
      load (U): PASS = U answers /health and a 32-token completion, and its log has no GGML_ASSERT / out of memory
      buffers: INFO = compute buffer MiB D vs U from the log, peak VRAM per GPU after load, the 'reserve ubatch' line
      U0: INFO = whether the old reserve still aborts (confirms the cause)"""
    base = args_from_file("SERVER_ARGS_FILE")
    base = strip_args(base, {"-kvu": 0, "--kv-unified": 0, "-no-kvu": 0, "--no-kv-unified": 0,
                             "--kv-pool-sched": 0, "--no-kv-pool-sched": 0})
    uni = base + ["--kv-unified", "--kv-pool-sched"]
    penv = os.environ.get("PROD_ENV", "")
    arms = [("D", base, penv), ("U", uni, penv)]
    if os.environ.get("KVU_LOAD_OLD", "") == "1":
        arms.append(("U0", uni, (penv + " LLAMA_KV_UNIFIED_RES=0 LLAMA_KVU_POOL_FULL=1").strip()))
    rows, info = [], {}
    for name, a, e in arms:
        gs = GpuSampler()
        srv = Server(a, e, f"kvu_load_{name}", 8099, lv="4")
        try:
            up = srv.ready()
            st = 0
            if up:
                st, _ = srv.post("/completion", dict(prompt="Write one sentence about the sea.", n_predict=32,
                                                     temperature=0))
            text = srv.text()
            rc = srv.p.poll()
        finally:
            srv.stop()
            pk = gs.stop()
        bad = [w for w in ("GGML_ASSERT", "out of memory", "cudaMalloc failed") if w in text]
        info[name] = dict(up=up, st=st, rc=rc, bad=bad, mib=kvu_compute_mib(text), pk=pk, lines=kvu_load_lines(text))
        res = "PASS" if up and st == 200 and not bad else "FAIL"
        if name == "U0":
            res = "INFO"
        rows.append(dict(check=f"load ({name})", result=res if name != "D" else ("INFO" if up else "FAIL"),
                         detail=f"health {'ok' if up else 'no'}, completion http {st}, exit {rc}, "
                                f"{', '.join(bad) or 'log clean'}; compute buffers {info[name]['mib']:.0f} MiB; "
                                f"peak VRAM {' '.join(f'gpu{i} {v}' for i, v in sorted(pk.items())) or '-'} MiB; "
                                + " | ".join(ln for ln in info[name]["lines"] if "reserve ubatch" in ln or "GGML_ASSERT" in ln)[:400]))
    if "D" in info and "U" in info:
        rows.append(dict(check="buffers U vs D", result="INFO",
                         detail=f"compute buffers U {info['U']['mib']:.0f} MiB vs D {info['D']['mib']:.0f} MiB "
                                f"(logs/kvu_load_*.log hold every buffer line)"))
    for r in rows:
        write_row("kvu_load.csv", r)
        log(f"kvu_load {r['check']}: {r['result']} - {r['detail']}")
    for name, i in info.items():
        for ln in i["lines"]:
            log(f"kvu_load {name} | {ln}")


def step_paged():
    """LLAMA_KV_PAGED=1 (opt-in): a shared pool in which a decode step attends only over each chat's own cells.

    SERVER_ARGS_FILE and PROD_ENV as for pool_prod (LLAMA_LP0187_KV=262144 included). Port 8098. Every arm runs the
    production arguments plus --kv-unified --kv-pool-sched; U = as today's unified pool, P = U plus LLAMA_KV_PAGED=1.
    Checks:
      a. engaged: P's log says "LLAMA_KV_PAGED: on", U's does not mention it
      b. THE GATE, a short chat beside a long idle one, on P: in one server, short-chat decode alone (A), then with a
         neighbor of PAGED_NEIGHBOR tokens (default 300000) held in slot 0 (B), B again, neighbor erased, alone (A).
         Median of 5 greedy 150-token probes of one fixed prompt each (round 7: one prompt, so every probe decodes the
         same text with the same MTP acceptance). PASS = both A/B pairs within 1 % (B no more than 1 % slower).
         The same run on U is reported as INFO: it is the cost P removes.
      c. two chats decoding at once (a long one continuing, a short one new), U P P U, total tok/s: PASS = not a
         REGRESSION by the two-pair rule; a GAIN is reported. A chat that shares a decode step with a long one waits
         for that step in any batched server (vLLM too), so this compares P with today's pool, not with a chat alone.
      d. same answers as today's pool: greedy 200 tokens for a 2000-token prompt and for a PAGED_MATCH_LONG-token
         prompt (default 20000, past the QSA selection budget so the selection matters), U vs P. PASS = identical;
         PASS (near) = the short prompt identical and the long one identical for at least 100 tokens (the gather adds
         the same cells in another order, so the last bit can move); FAIL otherwise
      e. one chat at nearly the full context on P: a PAGED_FULL-token prompt (default 800000) plus 64 tokens while a
         second chat runs; no context error, no CUDA error, healthy after
      f. peak VRAM per GPU on P at most U's peak + 256 MiB (the gathered cells are a few MiB per step)
      g. stress on P: PAGED_STRESS_N (default 12) mixed requests up to PAGED_STRESS_MAX (32768) tokens, a quarter dropped
         mid-stream: all answered, log clean, healthy
      h. a short chat alone (no neighbor), measured at the start of the c servers, U P P U: PASS = not a REGRESSION by
         the two-pair rule. This is "no slowdown" against today for the common case of one short chat
    Round 7: with production's LLAMA_QWEN4_IDX_UNMIRROR=1 the gather was off on 80516adfd (a says why); it now runs
    with it (the pick list is copied to both GPUs and a pick's liveness comes from the pool mask, as the fused mask
    path does), so P differs from U under the production environment.
    Run kvu_load first: on a358ff29e the U arm aborted at load. Enabling it in production needs Alex's go after a PASS."""
    import threading
    base = args_from_file("SERVER_ARGS_FILE")
    base = strip_args(base, {"-kvu": 0, "--kv-unified": 0, "-no-kvu": 0, "--no-kv-unified": 0,
                             "--kv-pool-sched": 0, "--no-kv-pool-sched": 0})
    uni = base + ["--kv-unified", "--kv-pool-sched"]
    penv = os.environ.get("PROD_ENV", "")
    envs = {"U": penv, "P": (penv + " LLAMA_KV_PAGED=1").strip()}
    n_nb = int(os.environ.get("PAGED_NEIGHBOR", "300000"))
    n_full = int(os.environ.get("PAGED_FULL", "800000"))
    n_match = int(os.environ.get("PAGED_MATCH_LONG", "20000"))
    n_stress = int(os.environ.get("PAGED_STRESS_N", "12"))
    max_stress = int(os.environ.get("PAGED_STRESS_MAX", "32768"))
    rows, peaks, answers = [], {"U": {}, "P": {}}, {}
    off = slots_off_reason(envs["P"])
    r0 = dict(check="slots", result="INFO", detail=f"decode slots off ({off}): the slot part of the switch is not tested"
              if off else "decode slots on: P sizes them by each chat's own cells")
    rows.append(r0)
    write_row("paged.csv", r0)

    def check(name, ok, detail, info=False):
        r = dict(check=name, result="INFO" if info else ok if isinstance(ok, str) else "PASS" if ok else "FAIL",
                 detail=detail)
        rows.append(r)
        write_row("paged.csv", r)
        log(f"paged {r['check']}: {r['result']} - {r['detail']}")

    def short_tps(srv, k0):
        # round 7: one prompt for every probe (k0 kept for the call sites). On 80516adfd each probe had its own prompt,
        # so its own greedy text and MTP acceptance: the alone baseline moved ~8 % between reps, more than the gate
        vals = []
        for k in range(6):
            st, j = srv.post("/completion", dict(prompt=SHORT_PROBE,
                                                 n_predict=150, temperature=0, seed=1, ignore_eos=True, id_slot=1,
                                                 cache_prompt=False))
            if st == 200 and k > 0:
                vals.append(j.get("timings", {}).get("predicted_per_second", 0.0))
        return sorted(vals)[len(vals) // 2] if vals else 0.0

    def greedy(srv, n_prompt, salt):
        st, j = srv.post("/completion", dict(prompt=prompt_of(srv, n_prompt, salt=salt), n_predict=200, temperature=0,
                                             seed=1, cache_prompt=False, return_tokens=True, id_slot=1))
        return j.get("tokens") if st == 200 else None

    def peak_merge(arm, pk):
        for i, v in pk.items():
            peaks[arm][i] = max(peaks[arm].get(i, 0), v)

    # a, b: one server per pool kind; P carries the gate, U is the reference
    for arm in ("P", "U"):
        gs = GpuSampler()
        srv = Server(uni, envs[arm], f"paged_b_{arm}", 8098)
        try:
            if not srv.ready():
                check(f"b: short chat beside a long one ({arm})", False, f"server did not start, logs/paged_b_{arm}.log")
                continue
            tps = [short_tps(srv, 0)]
            srv.post("/completion", dict(prompt=prompt_of(srv, n_nb, salt=66), n_predict=1, id_slot=0,
                                         cache_prompt=True))
            tps += [short_tps(srv, 10), short_tps(srv, 20)]
            srv.post("/slots/0?action=erase", {})
            tps.append(short_tps(srv, 30))
            log_text = srv.text()
            if arm == "P":
                check("a: engaged", "LLAMA_KV_PAGED: on" in log_text,
                      "log says on" if "LLAMA_KV_PAGED: on" in log_text else
                      (re.findall(r"LLAMA_KV_PAGED: off[^\n]*", log_text) or ["no LLAMA_KV_PAGED line"])[0])
            elif "LLAMA_KV_PAGED" in log_text:
                check("a: engaged", False, "U mentions LLAMA_KV_PAGED (the switch leaked into U)")
            ps = [100.0 * (b / a - 1.0) for a, b in ((tps[0], tps[1]), (tps[3], tps[2])) if a]
            ok = len(ps) == 2 and all(p >= -PAGED_GATE_PCT for p in ps)
            check(f"b: short chat beside a long one ({arm})", ok,
                  f"neighbor {n_nb} tokens; tok/s alone {tps[0]:.2f}, beside {tps[1]:.2f} {tps[2]:.2f}, alone "
                  f"{tps[3]:.2f}; pairs {' '.join(f'{p:+.2f}%' for p in ps)} (gate: both >= -{PAGED_GATE_PCT}%)",
                  info=arm == "U")
        finally:
            srv.stop()
            peak_merge(arm, gs.stop())

    # c, d, f, h: U P P U
    tot, alone = {}, {}
    for i, arm in enumerate(("U", "P", "P", "U")):
        gs = GpuSampler()
        srv = Server(uni, envs[arm], f"paged_c_{i}{arm}", 8098)
        try:
            if not srv.ready():
                tot[i] = 0.0
                continue
            alone[i] = short_tps(srv, 40 + 10 * i)
            if i in (0, 1):
                answers[arm] = (greedy(srv, 2000, 31), greedy(srv, n_match, 32))
            nb_prompt = prompt_of(srv, n_nb, salt=67)
            srv.post("/completion", dict(prompt=nb_prompt, n_predict=1, id_slot=0, cache_prompt=True))
            res = []
            th = threading.Thread(target=lambda: res.append(srv.post("/completion", dict(
                prompt=nb_prompt, n_predict=200, temperature=0, ignore_eos=True, id_slot=0, cache_prompt=True))))
            t0 = time.time()
            th.start()
            st, j = srv.post("/completion", dict(prompt="Write a short story about a lighthouse.", n_predict=200,
                                                 temperature=0, ignore_eos=True, id_slot=1, cache_prompt=False))
            th.join()
            wall = time.time() - t0
            got = (j.get("tokens_predicted", 0) if st == 200 else 0) + sum(
                r[1].get("tokens_predicted", 0) for r in res if r[0] == 200)
            # the long chat's own prefill is cached; its first step re-evaluates at most one token
            tot[i] = got / wall if wall > 0 else 0.0
        finally:
            srv.stop()
            peak_merge(arm, gs.stop())
    ps, v = pct_pairs([tot.get(0, 0), tot.get(3, 0)], [tot.get(1, 0), tot.get(2, 0)])
    check("c: two chats decoding at once, P vs U", v not in ("REGRESSION", "RUN FAILED"),
          f"neighbor {n_nb} tokens; total tok/s U {tot.get(0, 0):.2f} P {tot.get(1, 0):.2f} P {tot.get(2, 0):.2f} "
          f"U {tot.get(3, 0):.2f}, pairs {' '.join(f'{p:+.2f}%' for p in ps)} -> {v}")

    ps, v = pct_pairs([alone.get(0, 0), alone.get(3, 0)], [alone.get(1, 0), alone.get(2, 0)])
    check("h: a short chat alone, P vs U", v not in ("REGRESSION", "RUN FAILED"),
          f"tok/s U {alone.get(0, 0):.2f} P {alone.get(1, 0):.2f} P {alone.get(2, 0):.2f} U {alone.get(3, 0):.2f}, "
          f"pairs {' '.join(f'{p:+.2f}%' for p in ps)} -> {v} (a short pool span is not gathered, so P runs today's path "
          f"here; LLAMA_KV_PAGED_MIN_RATIO sets where the gather starts)")

    au, ap = answers.get("U"), answers.get("P")
    if not au or not ap or None in au or None in ap:
        check("d: same answers as today's pool", False, f"missing answers (U {au is not None}, P {ap is not None})")
    else:
        def first_diff(x, y):
            return next((k for k, (a, b) in enumerate(zip(x, y)) if a != b), None if len(x) == len(y) else min(len(x), len(y)))
        d_short, d_long = first_diff(au[0], ap[0]), first_diff(au[1], ap[1])
        res = "PASS" if d_short is None and d_long is None else \
              "PASS (near)" if d_short is None and d_long >= 100 else "FAIL"
        check("d: same answers as today's pool", res,
              f"2000-token prompt: {'identical' if d_short is None else f'differs from token {d_short}'}; "
              f"{n_match}-token prompt: {'identical' if d_long is None else f'differs from token {d_long}'}")

    over = {i: (peaks["P"].get(i, 0), peaks["U"].get(i, 0)) for i in peaks["P"]
            if peaks["P"].get(i, 0) > peaks["U"].get(i, 0) + 256}
    check("f: VRAM", not over, " ".join(f"gpu{i}: P {peaks['P'].get(i)} U {peaks['U'].get(i)} MiB"
                                       for i in sorted(set(peaks["P"]) | set(peaks["U"]))) or "-")

    # e, g on P
    srv = Server(uni, envs["P"], "paged_e_P", 8098)
    try:
        if not srv.ready():
            check("e: one chat at nearly the full context", False, "server did not start, logs/paged_e_P.log")
        else:
            side = []
            th = threading.Thread(target=lambda: side.append(srv.post("/completion", dict(
                prompt=prompt_of(srv, 4000, salt=78), n_predict=512, temperature=0, ignore_eos=True))[0]))
            text_full = prompt_of(srv, n_full, salt=56)
            th.start()
            t0 = time.time()
            st, j = srv.post("/completion", dict(prompt=text_full, n_predict=64, temperature=0, ignore_eos=True))
            th.join()
            took = time.time() - t0
            log_text = srv.text()
            hits = {w: log_text.count(w) for w in POOL_BAD_LOG if w in log_text}
            ok = st == 200 and j.get("tokens_predicted", 0) == 64 and side == [200] and not hits and srv.healthy()
            check("e: one chat at nearly the full context", ok,
                  f"prompt {j.get('tokens_evaluated', '?') if st == 200 else n_full} tokens: http {st} in {took:.0f} s, "
                  f"decode {j.get('timings', {}).get('predicted_per_second', 0) if st == 200 else 0:.2f} tok/s, "
                  f"second chat {side}, log {hits or 'clean'}; {str(j)[:200] if st != 200 else ''}")
            srv.post("/slots/0?action=erase", {})
            srv.post("/slots/1?action=erase", {})
            good, bad = stress_run(srv, n_stress, max_stress, 1024, seed=19)
            log_text = srv.text()
            hits = {w: log_text.count(w) for w in POOL_BAD_LOG if w in log_text}
            check("g: stress", not bad and not hits and srv.healthy(),
                  f"{good}/{n_stress} ok, log {hits or 'clean'}, {log_text.count('kv-pool: swapped out')} swaps; "
                  + "; ".join(bad[:4]))
    finally:
        srv.stop()


# ------------------------------------------------------------------------------------------- round 8: placement
def env_swap(env_str, drop=(), add=()):
    """env_str with the KEY=VALUE items whose key is in drop removed and the items of add appended."""
    items = [kv for kv in env_str.split() if kv.split("=", 1)[0] not in drop]
    return " ".join(items + list(add))


def split_report_lines(text):
    """The split report lines of a -lv 4 log (weights by group and, at LLAMA_SPLIT_REPORT=2, every cache tensor)."""
    out = []
    for ln in text.splitlines():
        if "split report (0180)" in ln or "llama_meta_split_report:   " in ln:
            out.append(re.sub(r"^.*?(split report \(0180\)|llama_meta_split_report:)", r"\1", ln).strip())
    return out


def placement_of(lines):
    """{name or group: state} from split_report_lines; the totals line is left out (it holds sizes)."""
    out = {}
    for ln in lines:
        m = re.search(r"cache (\S+) \[([^\]]+)\](?: on device (\d+))?", ln)
        if m:
            out[m.group(1)] = m.group(2) + (f"@{m.group(3)}" if m.group(3) else "")
            continue
        m = re.search(r"llama_meta_split_report:\s+(\S+ \[[^\]]+\])\s+x(\d+)", ln)
        if m:
            out[m.group(1)] = "x" + m.group(2)
    return out


def step_placement():
    """Round 8: the placement ladder is the same for every model, and production's placement does not change.

    Alex asked for no switch keyed by a model family: LLAMA_QWEN4_IDX_UNMIRROR (Dec 11, merged into pascal Dec 13) is now
    the old name of LLAMA_SPLIT_LADDER=layer, which applies to any tensor the rules cannot split and the model's graph
    can read from one GPU (today: the QSA indexer cache). SERVER_ARGS_FILE and PROD_ENV as for pool_prod. Port 8100.
    Arms, one server each, -lv 4 with LLAMA_SPLIT_REPORT=2 (every weight group and every cache tensor with its placement):
      O  production's environment as is (with LLAMA_QWEN4_IDX_UNMIRROR=1 if production sets it)
      G  the same with the generic names: LLAMA_QWEN4_IDX_UNMIRROR=1 -> LLAMA_SPLIT_LADDER=layer,
         LLAMA_QWEN4_SPLIT_SHEXP -> LLAMA_SPLIT_SHEXP, LLAMA_QWEN4_PLE_UVA -> LLAMA_PLE_UVA (same values)
      M  only with PLACE_MIRROR=1: G with LLAMA_SPLIT_LADDER=mirror (the indexer cache mirrored as before Dec 13; needs
         more VRAM and may not load at production's context: INFO only)
    Checks:
      a. same placement: PASS = O and G place every weight group and every cache tensor the same
      b. same answer: PASS = the 64-token greedy answer to the fixed prompt is identical in O and G
      c. old names: PASS = O's log says each old name it used still works (and names the new one), G's log names none
      d. ladder used: INFO = how many cache tensors are on one GPU (NONE), mirrored, split, per arm"""
    base = args_from_file("SERVER_ARGS_FILE")
    penv = os.environ.get("PROD_ENV", "")
    olds = {"LLAMA_QWEN4_IDX_UNMIRROR": "LLAMA_SPLIT_LADDER", "LLAMA_QWEN4_SPLIT_SHEXP": "LLAMA_SPLIT_SHEXP",
            "LLAMA_QWEN4_PLE_UVA": "LLAMA_PLE_UVA"}
    pmap = dict(kv.split("=", 1) for kv in penv.split() if "=" in kv)
    gadd = []
    for o, n in olds.items():
        if o in pmap:
            if o == "LLAMA_QWEN4_IDX_UNMIRROR":
                gadd.append("LLAMA_SPLIT_LADDER=" + ("layer" if pmap[o].strip() not in ("", "0") else "mirror"))
            else:
                gadd.append(f"{n}={pmap[o]}")
    genv = env_swap(penv, drop=olds.keys(), add=gadd)
    arms = [("O", penv), ("G", genv)]
    if os.environ.get("PLACE_MIRROR", "") == "1":
        arms.append(("M", env_swap(genv, drop=("LLAMA_SPLIT_LADDER",), add=("LLAMA_SPLIT_LADDER=mirror",))))
    info, rows = {}, []
    for name, e in arms:
        srv = Server(base, e, f"placement_{name}", 8100, lv="4", env_extra={"LLAMA_SPLIT_REPORT": "2"})
        try:
            up = srv.ready()
            st, j = (srv.post("/completion", dict(prompt=SHORT_PROBE, n_predict=64, temperature=0, cache_prompt=False))
                     if up else (0, {}))
            text = srv.text()
        finally:
            srv.stop()
        lines = split_report_lines(text)
        info[name] = dict(up=up, st=st, ans=(j.get("content") if isinstance(j, dict) else None), place=placement_of(lines),
                          old=[ln.strip() for ln in text.splitlines() if "is the old name of" in ln], env=e)
        if DRY:
            info[name]["place"] = {"cache_idx_k_l3": "NONE@1", "blk.N.ffn_up_shexp.weight [1]": "x40"}
            info[name]["ans"] = "dry"
            info[name]["old"] = (["LLAMA_QWEN4_IDX_UNMIRROR=1 is the old name of LLAMA_SPLIT_LADDER=layer"]
                                 if "QWEN4" in e else [])
    o, g = info.get("O", {}), info.get("G", {})
    diff = sorted(k for k in set(o.get("place", {})) | set(g.get("place", {}))
                  if o.get("place", {}).get(k) != g.get("place", {}).get(k))
    ok_a = o.get("up") and g.get("up") and bool(o.get("place")) and not diff
    rows.append(dict(check="a: same placement", result="PASS" if ok_a else "FAIL",
                     detail=(f"{len(o.get('place', {}))} weight groups and cache tensors compared" if ok_a else
                             f"O up {o.get('up')}, G up {g.get('up')}, {len(o.get('place', {}))} entries; differ: "
                             + "; ".join(f"{k}: O {o.get('place', {}).get(k)} G {g.get('place', {}).get(k)}" for k in diff[:12]))))
    ok_b = o.get("st") == 200 and g.get("st") == 200 and o.get("ans") == g.get("ans")
    rows.append(dict(check="b: same answer", result="PASS" if ok_b else "FAIL",
                     detail=f"O http {o.get('st')}, G http {g.get('st')}, answers {'identical' if ok_b else 'differ'}"))
    used_old = [k for k in olds if k in pmap]
    ok_c = all(any(k in ln for ln in o.get("old", [])) for k in used_old) and not g.get("old")
    rows.append(dict(check="c: old names", result="PASS" if ok_c else "FAIL",
                     detail=f"production sets {', '.join(used_old) or 'none of the old names'}; O warns {len(o.get('old', []))}x, "
                            f"G warns {len(g.get('old', []))}x; G env adds {' '.join(gadd) or '-'}"))
    for name, i in info.items():
        cache = {k: v for k, v in i.get("place", {}).items() if k.startswith("cache_")}
        cnt = {}
        for v in cache.values():
            cnt[v.split("@")[0]] = cnt.get(v.split("@")[0], 0) + 1
        rows.append(dict(check=f"d: ladder ({name})", result="INFO",
                         detail=f"up {i.get('up')}; cache tensors: " + (", ".join(f"{k} {v}" for k, v in sorted(cnt.items())) or "none logged")))
    for r in rows:
        write_row("placement.csv", r)
        log(f"placement {r['check']}: {r['result']} - {r['detail']}")
    with open(os.path.join(OUT, "placement.json"), "w") as f:
        json.dump({k: dict(v, place=v.get("place")) for k, v in info.items()}, f, indent=1)


# ------------------------------------------------------------------------------------------ round 8: patch_fire
def catalog():
    """The local patch catalog (scripts/local-patch-catalog.py) of the source tree in REPO (default: this checkout)."""
    repo = os.environ.get("REPO", os.path.join(HERE, ".."))
    r = subprocess.run([sys.executable, os.path.join(HERE, "local-patch-catalog.py"), repo], stdout=subprocess.PIPE,
                       text=True)
    return json.loads(r.stdout or "[]")


def fmt_probe(fmt):
    """The fixed text of a printf format that a log line must contain: the longest run without a % spec, >= 10 chars."""
    parts = re.split(r"%[-+ #0]*\d*(?:\.\d+)?(?:hh|h|ll|l|z|j|t|L)?[diouxXeEfFgGcspn%]", fmt.replace("\\n", " "))
    best = max((p.strip() for p in parts), key=len, default="")
    return best if len(best) >= 10 else ""


def switch_value(name, penv):
    m = dict(kv.split("=", 1) for kv in penv.split() if "=" in kv)
    return m.get(name)


# the patches and opt-ins whose effect a log line, /props or the split report proves. Each: what it is, the switch that
# turns it on (None = always on), how it is on by default, and the proof: a regex over the -lv 4 log.
FIRE_CHECKS = [
    dict(name="CUDA graphs on Pascal (0006) + graph chunks", switch=None, default="on",
         proof=r"lp0190 launch count: CUDA\d+ last \d+ computes: [1-9]\d* kernels in CUDA graphs"),
    dict(name="placement ladder: indexer cache on one GPU per layer", switch="LLAMA_SPLIT_LADDER|LLAMA_QWEN4_IDX_UNMIRROR",
         default="off", proof=r"split report \(0180\): cache cache_idx_k_l\d+ \[NONE\] on device"),
    dict(name="shared expert split (0179)", switch="LLAMA_SPLIT_SHEXP|LLAMA_QWEN4_SPLIT_SHEXP", default="on",
         proof=r"ffn_(up|gate|down)_shexp\.weight \[[0-3]\]"),
    dict(name="adaptive ubatch (0175)", arg=("-ubr", "--ubatch-reserve"), switch="LLAMA_UB_RESERVE", default="off",
         proof=r"adaptive ubatch \(0175\): reserve"),
    dict(name="decode slots (0187/0198)", switch="LLAMA_LP0085_MAIN", default="off",
         proof=r"0187: .*decode slots reserved|0198: decode slots are sized"),
    dict(name="PLE table from host RAM (LLAMA_PLE_UVA)", switch="LLAMA_PLE_UVA|LLAMA_QWEN4_PLE_UVA", default="off",
         proof=r"LLAMA_PLE_UVA: \S+ \(.*\) kept in"),
    dict(name="paged shared pool (LLAMA_KV_PAGED)", switch="LLAMA_KV_PAGED", default="off",
         proof=r"LLAMA_KV_PAGED: on"),
    dict(name="direct-P2P all-reduce for small tensors (0029)", switch="GGML_CUDA_LP0029", default="on",
         proof=r"LP0029: direct-P2P all-reduce"),
    dict(name="direct-P2P int8 all-reduce (0077)", switch="GGML_CUDA_LP0077", default="on",
         proof=r"LP0077: direct-P2P int8 all-reduce"),
]


def step_patch_fire():
    """Round 8: does every relevant patch actually run under production's arguments? (Alex, 12-17)

    SERVER_ARGS_FILE and PROD_ENV as for pool_prod. Port 8101. One server, production's arguments and environment plus
    the logging switches (-lv 4, LLAMA_SPLIT_REPORT=2, GGML_CUDA_LAUNCH_COUNT=1 every 20 computes), then: a short chat
    (128 tokens), a prompt of FIRE_PP_FRAC (default 0.02) of one slot's context, and two chats at once. The log, /props
    and the patch catalog (scripts/local-patch-catalog.py: every "local patch NNNN" in the source, its switches and log
    lines) give:
      patch_fire.csv, one row per check of FIRE_CHECKS:
        PASS = enabled (by production's environment or by default) and its proof line is in the log
        FAIL = enabled but the proof line is missing (the patch is set but does not run)
        NOT-ENABLED = production leaves it off (its row says which switch would turn it on)
      patch_catalog.csv, one row per local patch: its switches with production's value (or the default), and SEEN when
        one of its own log lines printed, NOT SEEN when it has log lines but none printed (many print only on an event,
        so NOT SEEN is for review, not a failure), NO LOG LINE when the patch prints nothing (a kernel-level patch: the
        nsys step's kernel list, and its kernels check, prove those)
      layout.json: the "layout" of /props as the server ran (PLE buffer, KV layout, slots)"""
    base = args_from_file("SERVER_ARGS_FILE")
    penv = os.environ.get("PROD_ENV", "")
    extra = {"LLAMA_SPLIT_REPORT": "2", "GGML_CUDA_LAUNCH_COUNT": "1", "GGML_CUDA_LAUNCH_COUNT_EVERY": "20"}
    srv = Server(base, penv, "patch_fire", 8101, lv="4", env_extra=extra)
    props = {}
    try:
        up = srv.ready()
        if up:
            props = srv.layout()
            n_slot = int((props.get("kv") or {}).get("n_ctx_slot") or 0)
            srv.post("/completion", dict(prompt=SHORT_PROBE, n_predict=128, temperature=0, cache_prompt=False))
            frac = float(os.environ.get("FIRE_PP_FRAC", "0.02"))
            if n_slot and TEXT:
                srv.post("/completion", dict(prompt=prompt_of(srv, max(256, int(n_slot * frac))), n_predict=16,
                                             temperature=0, cache_prompt=False))
            import threading
            th = [threading.Thread(target=srv.post, args=("/completion", dict(prompt=f"Chat {i}: " + SHORT_PROBE,
                  n_predict=96, temperature=0, cache_prompt=False))) for i in (1, 2)]
            for t in th:
                t.start()
            for t in th:
                t.join()
            time.sleep(2)
        text = srv.text()
    finally:
        srv.stop()
    with open(os.path.join(OUT, "layout.json"), "w") as f:
        json.dump(props, f, indent=1)
    if DRY:
        text += ("\nlp0190 launch count: CUDA0 last 20 computes: 9000 kernels in CUDA graphs (450.00 per compute)\n"
                 "llama_model_load: split report (0180): cache cache_idx_k_l3 [NONE] on device 1\n"
                 "llama_meta_split_report:   blk.N.ffn_up_shexp.weight [1] x40   12.0 MiB\n"
                 "llama_context: adaptive ubatch (0175): reserve 256 at n_ctx 819200\n")

    def enabled(chk):
        if chk.get("arg"):
            hit = [a for a in base if a.split("=", 1)[0] in chk["arg"]]
            if hit:
                return True, f"{hit[0]} in production's arguments"
        if chk.get("switch") is None:
            return True, "always on"
        for sw in chk["switch"].split("|"):
            v = switch_value(sw, penv)
            if v is not None:
                on = v.strip() not in ("", "0", "mirror")
                return on, f"{sw}={v} in production"
        return chk["default"] == "on", (f"{chk['switch'].split('|')[0]} unset (default {chk['default']})"
                                        + (f" and {chk['arg'][-1]} not in production's arguments" if chk.get("arg") else ""))

    up_ok = up or DRY
    for chk in FIRE_CHECKS:
        on, why = enabled(chk)
        seen = re.search(chk["proof"], text) is not None
        res = ("NOT-ENABLED" if not on else "PASS" if seen else "FAIL") if up_ok else "RUN FAILED"
        write_row("patch_fire.csv", dict(patch=chk["name"], result=res, why=why,
                                         proof=("line found" if seen else "line missing: /" + chk["proof"] + "/")))
        log(f"patch_fire {chk['name']}: {res} ({why})")
    n = dict(SEEN=0, NOT_SEEN=0, NO_LOG=0)
    for p in catalog():
        probes = [x for x in (fmt_probe(l) for l in p["logs"]) if x]
        sws = "; ".join(f"{k}={switch_value(k, penv) if switch_value(k, penv) is not None else '(default ' + v + ')'}"
                        for k, v in p["switches"].items())
        if not probes:
            res = "NO LOG LINE"
            n["NO_LOG"] += 1
        elif any(x in text for x in probes):
            res = "SEEN"
            n["SEEN"] += 1
        else:
            res = "NOT SEEN"
            n["NOT_SEEN"] += 1
        write_row("patch_catalog.csv", dict(patch=p["id"], result=res, switches=sws or "none (always on)",
                                            about=p["about"][:100], where=p["where"][0]))
    log(f"patch_fire catalog: {n['SEEN']} seen, {n['NOT_SEEN']} not seen, {n['NO_LOG']} without a log line "
        f"(patch_catalog.csv)")


# ------------------------------------------------------------------------------------- round 8: nsys utilization
NSYS = os.environ.get("NSYS", "nsys")


def nsys_cmd(*a):
    return subprocess.run([NSYS] + list(a), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


class UtilSampler:
    """nvidia-smi utilization.gpu per GPU every 100 ms into a list, between start() and stop() (mean, p10 per GPU)."""

    def __init__(self):
        self.p, self.f = None, None

    def start(self, path):
        self.path = path
        if DRY:
            return
        self.f = open(path, "w")
        self.p = subprocess.Popen(["nvidia-smi", "--query-gpu=index,utilization.gpu", "--format=csv,noheader,nounits",
                                   "-lms", "100"], stdout=self.f, stderr=subprocess.DEVNULL)

    def stop(self):
        if self.p:
            self.p.terminate()
            self.p.wait()
            self.f.close()
        out = {}
        if not DRY and os.path.exists(self.path):
            for ln in open(self.path):
                try:
                    i, u = [x.strip() for x in ln.split(",")]
                    out.setdefault(i, []).append(float(u))
                except ValueError:
                    pass
        return {i: dict(mean=sum(v) / len(v), p10=sorted(v)[len(v) // 10], n=len(v)) for i, v in out.items() if v}


def nsys_analyze(sqlite_path, gap_us=(20, 100)):
    """Per GPU: busy % (union of kernel time over the capture span), kernel gaps and their likely cause, NCCL / P2P
    share, CUDA graph coverage, host API rates. Reads the sqlite export of nsys; column names differ by nsys version, so
    every lookup checks the table first."""
    import sqlite3
    con = sqlite3.connect(sqlite_path)
    cur = con.cursor()

    def cols(t):
        try:
            return [r[1] for r in cur.execute(f"PRAGMA table_info({t})")]
        except sqlite3.Error:
            return []
    strs = {}
    if cols("StringIds"):
        strs = dict(cur.execute("SELECT id, value FROM StringIds"))
    kc = cols("CUPTI_ACTIVITY_KIND_KERNEL")
    if not kc:
        return {"error": "no kernel table (was CUDA tracing on?)"}
    name_col = "shortName" if "shortName" in kc else ("demangledName" if "demangledName" in kc else None)
    gcol = "graphNodeId" if "graphNodeId" in kc else None
    sel = f"SELECT start, end, deviceId, correlationId, {name_col or 'NULL'}, {gcol or 'NULL'} FROM CUPTI_ACTIVITY_KIND_KERNEL"
    ks = cur.execute(sel).fetchall()
    rt = {}
    rc = cols("CUPTI_ACTIVITY_KIND_RUNTIME")
    rt_rows = []
    if rc:
        rt_rows = cur.execute("SELECT start, end, nameId, correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME").fetchall()
        rt = {r[3]: r for r in rt_rows}
    mc = cols("CUPTI_ACTIVITY_KIND_MEMCPY")
    mem = cur.execute("SELECT start, end, deviceId, bytes, copyKind FROM CUPTI_ACTIVITY_KIND_MEMCPY").fetchall() if mc else []
    if not ks:
        return {"error": "no kernels in the capture"}
    t0 = min(k[0] for k in ks)
    t1 = max(k[1] for k in ks)
    span = max(1, t1 - t0)
    syncs = sorted((r[0], r[1]) for r in rt_rows if "Synchronize" in strs.get(r[2], ""))
    api_count = {}
    for r in rt_rows:
        nm = strs.get(r[2], "?").split("_v")[0]
        api_count[nm] = api_count.get(nm, 0) + 1

    def overlaps(iv, a, b):
        import bisect
        i = bisect.bisect_left(iv, (a, 0)) - 1
        for s, e in iv[max(0, i):]:
            if s > b:
                break
            if e >= a and s <= b:
                return True
        return False
    out = {"span_ms": span / 1e6, "api_per_s": {k: v / (span / 1e9) for k, v in sorted(api_count.items(), key=lambda x: -x[1])[:12]}}
    for dev in sorted({k[2] for k in ks}):
        kd = sorted(k for k in ks if k[2] == dev)
        md = sorted((m[0], m[1]) for m in mem if m[2] == dev)
        busy, gaps = 0, []
        cs, ce, prev = kd[0][0], kd[0][1], kd[0]
        for k in kd[1:]:
            if k[0] > ce:
                busy += ce - cs
                gaps.append((ce, k[0], prev, k))
                cs, ce = k[0], k[1]
            elif k[1] > ce:
                ce = k[1]
            prev = k if k[1] >= prev[1] else prev
        busy += ce - cs
        cause = {}
        for a, b, kp, kn in gaps:
            if b - a < gap_us[0] * 1000:
                continue
            npn = strs.get(kp[4], "") if kp[4] is not None else ""
            nnn = strs.get(kn[4], "") if kn[4] is not None else ""
            api = strs.get(rt.get(kn[3], (0, 0, None))[2], "") if kn[3] in rt else ""
            if "nccl" in (npn + nnn).lower() or "all_reduce" in (npn + nnn).lower() or "allreduce" in (npn + nnn).lower():
                c = "around an all-reduce (waits for the other GPU)"
            elif overlaps(md, a, b):
                c = "a memcpy (P2P or host) in the gap"
            elif overlaps(syncs, a, b):
                c = "host synchronize in the gap"
            elif kn[3] in rt and rt[kn[3]][0] > a:
                c = f"CPU launched the next work late ({api.split('_v')[0] or 'launch'})"
            else:
                c = "other"
            d = cause.setdefault(c, [0, 0])
            d[0] += 1
            d[1] += b - a
        gl = sorted(b - a for a, b, _, _ in gaps)
        n_graph = sum(1 for k in kd if k[5] is not None) if gcol else None
        tk = {}
        for k in kd:
            nm = strs.get(k[4], str(k[4])) if k[4] is not None else "?"
            tk[nm] = tk.get(nm, 0) + (k[1] - k[0])
        out[f"gpu{dev}"] = dict(
            busy_pct=100.0 * busy / span, kernels=len(kd), gaps=len(gl),
            gap_p50_us=(gl[len(gl) // 2] / 1e3 if gl else 0), gap_p95_us=(gl[int(len(gl) * 0.95)] / 1e3 if gl else 0),
            gaps_over_20us=sum(1 for g in gl if g >= gap_us[0] * 1000), gaps_over_100us=sum(1 for g in gl if g >= gap_us[1] * 1000),
            gap_time_pct=100.0 * sum(gl) / span,
            gap_causes={c: dict(n=v[0], ms=v[1] / 1e6, pct=100.0 * v[1] / span) for c, v in sorted(cause.items(), key=lambda x: -x[1][1])},
            graph_kernel_pct=(100.0 * n_graph / len(kd) if n_graph is not None else None),
            nccl_pct=100.0 * sum(k[1] - k[0] for k in kd if "nccl" in strs.get(k[4], "").lower()) / span,
            memcpy_pct=100.0 * sum(e - s for s, e in md) / span,
            top_kernels=[(n, t / 1e6) for n, t in sorted(tk.items(), key=lambda x: -x[1])[:15]],
            kernel_names=sorted(tk))
    return out


def ub_of(args):
    for i, a in enumerate(args):
        if a in ("-ub", "--ubatch-size") and i + 1 < len(args):
            return int(args[i + 1])
    return 512


def step_nsys():
    """Round 8: why do the P5000s sit at 85-95 % busy (vLLM on the 3090s reaches 99-100 %)? (Alex, 12-17)

    Nsight Systems on production's arguments and environment (SERVER_ARGS_FILE, PROD_ENV as for pool_prod), port 8102.
    Needs nsys (NSYS=path if it is not on PATH). The server runs under `nsys launch` once per ubatch; every scenario is
    captured for NSYS_WIN seconds (default 15) with `nsys start/stop`, while nvidia-smi samples utilization every 100 ms.
    Nothing is sized by a fixed context: the fills are fractions of one slot's context from /props, the ubatches fractions
    of production's -ub.
      NSYS_FILL  fractions of a slot's context for the prompts (default 0.005,0.05,0.25)
      NSYS_UB    fractions of production's -ub, one server each (default 1; e.g. 1,0.5,0.25 for a microbatch sweep)
      NSYS_TG    tokens per decode request (default 512, long enough to fill the window)
      NSYS_GRAPH_TRACE  node (default: every kernel inside a CUDA graph is traced, so graph coverage and gaps inside
                 graphs show) or graph (one range per graph launch, less overhead, but busy_pct and the gaps then
                 miss the kernels inside graphs: use it only to see what the tracer costs, from tok_per_s)
    Tracing adds some overhead of its own: the nvidia-smi columns are sampled during the same window, so a large gap
    between smi_util_mean and busy_pct points at the tracer rather than the server.
    Scenarios per fill: prefill (one prompt, captured mid-prefill), decode (the same prompt cached, captured while it
    generates), concurrent (two different prompts of that fill, then both decode together: one per slot).
    Results:
      nsys.csv, one row per scenario and GPU: nvidia-smi mean/p10 utilization, kernel busy %, kernel gaps (count, p50,
        p95, share of time), the gap time by likely cause (around an all-reduce, a memcpy, a host synchronize, the CPU
        launching late, other), NCCL and memcpy share, share of kernels launched from CUDA graphs, tokens/s
      nsys/*.nsys-rep and *.sqlite (open in the Nsight Systems GUI), nsys_detail.json (top kernels, API call rates,
        kernel names per scenario: the patch_fire step's kernel proof reads it)
    There is no PASS/FAIL here: the rows are the measurements the issue asks for; the knobs step tests fixes by A/B."""
    if not DRY and subprocess.run(["which", NSYS], stdout=subprocess.DEVNULL).returncode != 0 and not os.path.exists(NSYS):
        sys.exit("STOP: nsys not found (set NSYS to its path)")
    base = args_from_file("SERVER_ARGS_FILE")
    penv = os.environ.get("PROD_ENV", "")
    fills = [float(x) for x in os.environ.get("NSYS_FILL", "0.005,0.05,0.25").split(",") if x]
    ubf = [float(x) for x in os.environ.get("NSYS_UB", "1").split(",") if x]
    win = float(os.environ.get("NSYS_WIN", "15"))
    n_tg = int(os.environ.get("NSYS_TG", "512"))
    ub0 = ub_of(base)
    os.makedirs(os.path.join(OUT, "nsys"), exist_ok=True)
    detail = {}
    for uf in ubf:
        ub = max(1, int(ub0 * uf))
        args = strip_args(base, {"-ub": 1, "--ubatch-size": 1}) + ["-ub", str(ub)]
        sess = f"qps8_{ub}"
        wrap = [NSYS, "launch", f"--session-new={sess}", "--trace=cuda,nvtx,osrt",
                "--cuda-graph-trace=" + os.environ.get("NSYS_GRAPH_TRACE", "node"),
                "--sample=none", "--cpuctxsw=none"]
        srv = Server(args, penv, f"nsys_ub{ub}", 8102, lv="3", wrap=None if DRY else wrap)
        try:
            if not srv.ready():
                write_row("nsys.csv", dict(scenario=f"ub {ub}", gpu="-", result="RUN FAILED: server did not start"))
                continue
            kv = srv.layout().get("kv") or {}
            n_slot = int(kv.get("n_ctx_slot") or 0) or (4096 if DRY else 0)
            for f in fills:
                n_p = max(64, int(n_slot * f))
                for sc in ("prefill", "decode", "concurrent"):
                    tag = f"ub{ub}_fill{f}_{sc}"
                    import threading
                    prompts = [prompt_of(srv, n_p, salt=s) for s in ((1,) if sc != "concurrent" else (2, 3))]
                    if sc in ("decode", "concurrent"):  # prefill first, outside the capture
                        for pr in prompts:
                            srv.post("/completion", dict(prompt=pr, n_predict=0, cache_prompt=True))
                    res = {}

                    def go(i, pr):
                        t = time.time()
                        st, j = srv.post("/completion", dict(prompt=pr, n_predict=(1 if sc == "prefill" else n_tg),
                                                             temperature=0, cache_prompt=(sc != "prefill")))
                        res[i] = (st, j if isinstance(j, dict) else {}, time.time() - t)
                    th = [threading.Thread(target=go, args=(i, pr)) for i, pr in enumerate(prompts)]
                    for t in th:
                        t.start()
                    time.sleep(min(3.0, win / 5))  # let the work start (a prefill at a small fill may end sooner)
                    us = UtilSampler()
                    us.start(os.path.join(OUT, "nsys", tag + ".smi.csv"))
                    rep = os.path.join(OUT, "nsys", tag)
                    if not DRY:
                        nsys_cmd("start", f"--session={sess}", "-o", rep, "--force-overwrite=true")
                    time.sleep(win)
                    if not DRY:
                        nsys_cmd("stop", f"--session={sess}")
                    util = us.stop()
                    for t in th:
                        t.join()
                    tps = []
                    for st, j, dt in res.values():
                        tm = j.get("timings") or {}
                        tps.append(tm.get("prompt_per_second") if sc == "prefill" else tm.get("predicted_per_second"))
                    an = {}
                    if not DRY and os.path.exists(rep + ".nsys-rep"):
                        nsys_cmd("export", "--type=sqlite", "--force-overwrite=true", "-o", rep + ".sqlite", rep + ".nsys-rep")
                        an = nsys_analyze(rep + ".sqlite") if os.path.exists(rep + ".sqlite") else {"error": "export failed"}
                    detail[tag] = dict(n_prompt=n_p, util=util, tps=tps, analysis=an)
                    for g in sorted({k for k in an if k.startswith("gpu")} or {"-"}):
                        a = an.get(g, {})
                        smi = util.get(g[3:], {}) if g != "-" else {}
                        write_row("nsys.csv", dict(
                            scenario=tag, gpu=g, n_prompt=n_p, smi_util_mean=round(smi.get("mean", 0), 1),
                            smi_util_p10=smi.get("p10", ""), busy_pct=round(a.get("busy_pct", 0), 1),
                            gaps=a.get("gaps", ""), gap_p50_us=round(a.get("gap_p50_us", 0), 1),
                            gap_p95_us=round(a.get("gap_p95_us", 0), 1), gap_time_pct=round(a.get("gap_time_pct", 0), 1),
                            gap_causes="; ".join(f"{c}: {v['pct']:.1f}% ({v['n']})" for c, v in (a.get("gap_causes") or {}).items()),
                            nccl_pct=round(a.get("nccl_pct", 0), 1), memcpy_pct=round(a.get("memcpy_pct", 0), 1),
                            graph_kernel_pct=("" if a.get("graph_kernel_pct") is None else round(a["graph_kernel_pct"], 1)),
                            tok_per_s=" ".join(f"{x:.1f}" for x in tps if x), error=an.get("error", "")))
                    log(f"nsys {tag}: util {', '.join(f'gpu{i} {v['mean']:.0f}%' for i, v in util.items()) or '-'}; "
                        + "; ".join(f"{g} busy {an[g]['busy_pct']:.1f}% gaps {an[g]['gap_time_pct']:.1f}%" for g in an if g.startswith("gpu")))
        finally:
            srv.stop()
            if not DRY:
                nsys_cmd("shutdown", f"--session={sess}")
    with open(os.path.join(OUT, "nsys_detail.json"), "w") as f:
        json.dump(detail, f, indent=1)


# ---------------------------------------------------------------------------------------- round 8: runtime knobs
KNOBS_DEFAULT = ("GGML_CUDA_GRAPH_CHUNK_SIZE=0", "GGML_CUDA_GRAPH_CHUNK_SIZE=2048", "GGML_META_PLAN_BY_GRAPH=0",
                 "GGML_META_LP170=0", "LLAMA_SPEC_SYNC_DFT=0", "LLAMA_MTP_OPT_RESULTS_ASYNC=1")


def knob_metrics(srv, n_slot):
    """Decode tok/s (fixed short prompt, median of 3 after a warm-up), prefill tok/s (median of three different prompts of
    KNOB_PP_FRAC of a slot's context, default 0.01), two chats at once (sum of their decode tok/s), and the 64-token greedy answer for the correctness check."""
    import statistics
    import threading
    dec = []
    for i in range(4):
        st, j = srv.post("/completion", dict(prompt=SHORT_PROBE, n_predict=256, temperature=0, cache_prompt=False))
        if st == 200 and i > 0:
            dec.append((j.get("timings") or {}).get("predicted_per_second", 0))
    st, j = srv.post("/completion", dict(prompt=SHORT_PROBE, n_predict=64, temperature=0, cache_prompt=False))
    ans = j.get("content") if st == 200 and isinstance(j, dict) else None
    pps = []
    if TEXT and n_slot:
        n_pp = max(256, int(n_slot * float(os.environ.get("KNOB_PP_FRAC", "0.01"))))
        for salt in (7, 8, 9):  # three different prompts (no cache reuse), median
            st, j = srv.post("/completion", dict(prompt=prompt_of(srv, n_pp, salt=salt), n_predict=1, temperature=0,
                                                 cache_prompt=False))
            pps.append((j.get("timings") or {}).get("prompt_per_second", 0) if st == 200 else 0)
    pp = statistics.median(pps) if pps else 0
    res = {}

    def go(i):
        st, j = srv.post("/completion", dict(prompt=f"Chat {i}: " + SHORT_PROBE, n_predict=256, temperature=0,
                                             cache_prompt=False))
        res[i] = (j.get("timings") or {}).get("predicted_per_second", 0) if st == 200 else 0
    th = [threading.Thread(target=go, args=(i,)) for i in (1, 2)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    return dict(dec=statistics.median(dec) if dec else 0, pp=pp, conc=sum(res.values()), ans=ans)


def step_knobs():
    """Round 8: A/B of the runtime switches that change how the GPUs are fed (launch chunking, scheduling, syncs).

    SERVER_ARGS_FILE and PROD_ENV as for pool_prod. Port 8103. KNOBS = space-separated KEY=VALUE arms (default:
    KNOBS_DEFAULT); each arm is production's environment with that one key set. Per arm D A A D (D = production as is),
    a fresh server each time: decode tok/s, prefill tok/s, two chats at once, peak VRAM, and the greedy answer.
      result: GAIN / REGRESSION / NEUTRAL by Alex's rule (> 1 % in both pairs) per metric, written as dec/pp/conc;
      answer: SAME or DIFFERS vs D (a scheduling switch must not change the answer; a DIFFERS arm is not adoptable as is)
    The arms are the existing switches; a switch that wins goes into the issue's results for Alex to decide."""
    base = args_from_file("SERVER_ARGS_FILE")
    penv = os.environ.get("PROD_ENV", "")
    knobs = os.environ.get("KNOBS", "").split() or list(KNOBS_DEFAULT)
    for kn in knobs:
        k = kn.split("=", 1)[0]
        aenv = env_swap(penv, drop=(k,), add=(kn,))
        m = {"D": [], "A": []}
        pk = {"D": [], "A": []}
        ans = {}
        for i, arm in enumerate("DAAD"):
            gs = GpuSampler()
            srv = Server(base, penv if arm == "D" else aenv, f"knob_{k}_{i}{arm}", 8103)
            try:
                if not srv.ready():
                    m[arm].append(None)
                    continue
                n_slot = int((srv.layout().get("kv") or {}).get("n_ctx_slot") or 0)
                r = knob_metrics(srv, n_slot)
                m[arm].append(r)
                ans.setdefault(arm, r["ans"])
            finally:
                srv.stop()
                pk[arm].append(max(gs.stop().values(), default=0))
        if None in m["D"] + m["A"]:
            write_row("knobs.csv", dict(knob=kn, result="RUN FAILED", detail="a server did not start"))
            continue
        out = []
        for met in ("dec", "pp", "conc"):
            d = [m["D"][0][met], m["D"][1][met]]
            a = [m["A"][0][met], m["A"][1][met]]
            ps, verdict = pct_pairs(d, a)
            out.append(f"{met} {verdict} ({' / '.join(f'{p:+.2f}%' for p in ps)})")
        same = ans.get("D") == ans.get("A")
        row = dict(knob=kn, result=", ".join(out), answer="SAME" if same else "DIFFERS",
                   peak_vram_mib=f"D {max(pk['D'])} A {max(pk['A'])}",
                   detail=f"D dec {[round(x['dec'], 2) for x in m['D']]} A dec {[round(x['dec'], 2) for x in m['A']]}; "
                          f"D pp {[round(x['pp'], 1) for x in m['D']]} A pp {[round(x['pp'], 1) for x in m['A']]}; "
                          f"D conc {[round(x['conc'], 2) for x in m['D']]} A conc {[round(x['conc'], 2) for x in m['A']]}")
        write_row("knobs.csv", row)
        log(f"knobs {kn}: {row['result']}; answer {row['answer']}")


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
    server_steps = ("server", "ple_prod", "determinism", "pool", "ple_engage", "lp0187_cap", "pool_prod", "paged", "kvu_load",
                    "placement", "patch_fire", "nsys", "knobs")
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
    if step == "ple_engage":
        step_ple_engage()
    if step == "lp0187_cap":
        step_lp0187_cap()
    if step == "pool_prod":
        step_pool_prod()
    if step == "paged":
        step_paged()
    if step == "kvu_load":
        step_kvu_load()
    if step == "placement":
        step_placement()
    if step == "patch_fire":
        step_patch_fire()
    if step == "nsys":
        step_nsys()
    if step == "knobs":
        step_knobs()


if __name__ == "__main__":
    main()
