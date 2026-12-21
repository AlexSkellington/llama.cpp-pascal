#!/usr/bin/env python3
"""mmprojpad.py IN.gguf OUT.gguf [--all] [--had32]  -- Pascal projector rule: no F16/BF16/F32 matmul weights (Alex_C.T, 2026-12-20).

Why: Q8_0 needs rows that are a multiple of 32. ViT FFNs such as SigLIP's n_ff = 4304 leave ffn_down [4304, n_embd] at
F16/BF16, which Pascal runs on a slow conversion path instead of DP4A.
What (all other tensors and the whole KV block byte-identical):
  * v.blk.N.ffn_down with ne0 % 32 != 0: zero columns up to the next multiple of 32, then Q8_0 from the exact F16/BF16/F32.
    The matching ffn_up / ffn_gate (+ bias) get the same number of zero output rows, so the FFN width itself grows:
    the padded activations are act(0 + 0) = 0 and meet zero weights, so the result is unchanged and the 0163 tensor
    split still sees up->ne[1] == down->ne[0] (no graph change needed).
  * --all (input = the BF16/F16 projector): every other float matmul weight with rows of 32k values -> Q8_0 as well
    (with --had32 rotated too); any other F16/BF16 tensor (patch kernel, tables) becomes lossless F32. A Q8_0 patch
    kernel was tested and rejected (2026-12-20): pixel patches are smooth, int8 pixels cost embedding precision.
  * --pix8: the patch embedding runs on DP4A from exact int8 pixels. The kernel [KW, KH, IC, OC] becomes 2D
    [KW*KH*IC, OC] Q8_0 of W / (255 std_c); its constant part sum W (128/255 - mean_c) / std_c goes into
    v.patch_embd.bias; v.alexct_pix_scale / v.alexct_pix_shift [1, 1, 3] (255 std_c, 255 mean_c - 128) let the graph
    turn the normalized pixels back into u - 128 (8-bit pixels, exact in int8 up to the resize's fractions).
  * --had32: every rewritten weight row is rotated per 32-value block by the orthonormal Sylvester Hadamard H32 before
    Q8_0 (W -> W H) and the key clip.vision.alexct_had32 (string array: the rotated tensor names) is added. The runtime
    rotates the activations the same way (GGML_HINT_ALEXCT_SRC1_HAD32, CUDA only), so W x = (W H)(H x) while the int8
    (q8_1) activations see their outliers spread over the block.
Q8_0 matches ggml's quantize_row_q8_0_ref (d = amax/127 stored as F16, q = roundf(x/d)). Needs numpy only."""
import os
import re
import struct
import sys

import numpy as np

F32, F16, Q8_0, BF16 = 0, 1, 8, 30
BLK = {0: (1, 4), 1: (1, 2), 30: (1, 2), 8: (32, 34), 12: (256, 144), 13: (256, 176), 14: (256, 210), 2: (32, 18),
       3: (32, 20), 6: (32, 22), 7: (32, 24), 10: (256, 84), 11: (256, 110), 20: (32, 18), 21: (256, 110), 23: (256, 136)}
SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

src, out = sys.argv[1:3]
do_had = "--had32" in sys.argv[3:]
do_all = "--all" in sys.argv[3:]   # build from a BF16/F16 source: every float matmul weight -> Q8_0 (rotated with --had32)
do_pix8 = "--pix8" in sys.argv[3:]   # patch embedding on DP4A from exact int8 pixels (see the docstring)
H32 = np.array([[1.0]])
while H32.shape[0] < 32:
    H32 = np.block([[H32, H32], [H32, -H32]])
H32 = H32 / np.sqrt(32)
assert np.allclose(H32 @ H32, np.eye(32)) and np.allclose(H32, H32.T)
_w, _x = np.random.default_rng(1).standard_normal((3, 64)), np.random.default_rng(2).standard_normal(64)
assert np.allclose(((_w.reshape(-1, 32) @ H32).reshape(3, 64)) @ (_x.reshape(-1, 32) @ H32).ravel(), _w @ _x)  # (W H)(H x) = W x


def had32(rows):
    """--had32: rotate each 32-value block of every row by H32 (W -> W H); identity otherwise"""
    if not do_had:
        return rows
    return (rows.astype(np.float64).reshape(-1, 32) @ H32).astype(np.float32).reshape(rows.shape)


f = open(src, "rb")


def rd(fmt):
    return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]


def rstr():
    return f.read(rd("Q"))


def skip(t):
    if t == 8:
        f.seek(rd("Q"), 1)
    elif t == 9:
        et = rd("I")
        n = rd("Q")
        if et in SZ:
            f.seek(SZ[et] * n, 1)
        else:
            for _ in range(n):
                skip(et)
    else:
        f.seek(SZ[t], 1)


def nbytes(dims, ty):
    be, bb = BLK[ty]
    n = int(np.prod(dims))
    assert n % be == 0 and dims[0] % be == 0, (dims, ty)
    return n // be * bb


def to_f32(raw, ty):
    if ty == F32:
        return np.frombuffer(raw, dtype=np.float32)
    if ty == F16:
        return np.frombuffer(raw, dtype=np.float16).astype(np.float32)
    if ty == BF16:
        return (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
    raise ValueError(ty)


def q8_0(x):
    x = np.ascontiguousarray(x, dtype=np.float32).reshape(-1, 32)
    d = np.abs(x).max(axis=1) / np.float32(127)
    idd = np.divide(np.float32(1), d, out=np.zeros_like(d), where=d != 0)
    q = x * idd[:, None]
    q = (np.sign(q) * np.floor(np.abs(q) + np.float32(0.5))).astype(np.int8)    # roundf: half away from zero
    blk = np.empty((x.shape[0], 34), dtype=np.uint8)
    blk[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    blk[:, 2:] = q.view(np.uint8)
    return blk.tobytes()


def selftest():
    # q8_0 round trip error <= d/2 per value, zeros stay zero
    r = np.random.default_rng(0).standard_normal(64 * 32).astype(np.float32)
    r[:32] = 0
    b = np.frombuffer(q8_0(r), dtype=np.uint8).reshape(-1, 34)
    d = b[:, :2].copy().view(np.float16).astype(np.float32).ravel()
    q = b[:, 2:].view(np.int8).astype(np.float32)
    deq = (q * d[:, None]).ravel()
    assert np.all(deq[:32] == 0) and np.all(np.abs(deq - r).reshape(-1, 32) <= d[:, None] * 0.56 + 1e-6)  # d is stored as F16


selftest()
assert f.read(4) == b"GGUF"
ver = rd("I")
n_t = rd("Q")
n_kv = rd("Q")
kv0 = f.tell()
align = 32
kvf = {}
for _ in range(n_kv):
    key = rstr()
    t = rd("I")
    if key == b"general.alignment":
        align = rd("I") if t == 4 else rd("Q")
    elif key in (b"clip.vision.image_mean", b"clip.vision.image_std") and t == 9:
        et = rd("I")
        n = rd("Q")
        assert et == 6, et
        kvf[key] = np.array(struct.unpack("<%df" % n, f.read(4 * n)), dtype=np.float64)
    else:
        skip(t)
kv1 = f.tell()
infos = {}
order = []
for _ in range(n_t):
    name = rstr().decode()
    nd = rd("I")
    dims = [rd("Q") for _ in range(nd)]
    ty = rd("I")
    off = rd("Q")
    infos[name] = (dims, ty, off)
    order.append(name)
data0 = (f.tell() + align - 1) // align * align


def raw(name):
    dims, ty, off = infos[name]
    f.seek(data0 + off)
    return f.read(nbytes(dims, ty))


# plan: name -> (new dims, new type, producer)
plan = {}
log = []
rot = []   # weights whose rows get the Hadamard rotation (named in the GGUF so the runtime rotates their activations)
for name in order:
    m = re.fullmatch(r"(.+\.)ffn_down\.weight", name)
    if not m:
        continue
    dims, ty, _ = infos[name]
    n_ff, n_out = dims[0], dims[1]
    if n_ff % 32 == 0 or ty not in (F32, F16, BF16) or len(dims) != 2:
        continue
    P = (n_ff + 31) // 32 * 32
    pre = m.group(1)
    plan[name] = ([P, n_out], Q8_0,
                  lambda name=name, n_ff=n_ff, n_out=n_out, P=P, ty=ty:
                  q8_0(had32(np.pad(to_f32(raw(name), ty).reshape(n_out, n_ff), ((0, 0), (0, P - n_ff))))))
    rot.append(name)
    for g in ("ffn_up", "ffn_gate"):
        w = pre + g + ".weight"
        if w in infos:
            wd, wt, _ = infos[w]
            assert len(wd) == 2 and wd[1] == n_ff, (w, wd)
            if do_all and wt in (F32, F16, BF16):   # zero output rows, then rotated Q8_0 like every other matmul
                plan[w] = ([wd[0], P], Q8_0, lambda w=w, wt=wt, wd=wd, k=P - n_ff:
                           q8_0(had32(np.pad(to_f32(raw(w), wt).reshape(wd[1], wd[0]), ((0, k), (0, 0))))))
                rot.append(w)
            else:
                rowb = nbytes([wd[0], 1], wt)
                plan[w] = ([wd[0], P], wt, lambda w=w, rowb=rowb, k=P - n_ff: raw(w) + b"\0" * (rowb * k))  # zero rows (Q8_0 d=0)
        b = pre + g + ".bias"
        if b in infos:
            bd, bt, _ = infos[b]
            assert bd == [n_ff] and bt == F32, (b, bd, bt)
            plan[b] = ([P], F32, lambda b=b, k=P - n_ff: raw(b) + b"\0" * (4 * k))
    log.append(f"{pre}ffn_down {n_ff}->{P}")
if do_all:   # every other float matmul weight (rows of 32k values) -> Q8_0; lookup tables (position/class/token embd) stay
    for name in order:
        dims, ty, _ = infos[name]
        if (name in plan or ty not in (F32, F16, BF16) or len(dims) != 2 or not name.endswith(".weight")
                or dims[0] % 32 or re.search(r"position_embd|class_embd|token_embd", name)):
            continue
        plan[name] = (dims, Q8_0, lambda name=name, ty=ty, dims=dims: q8_0(had32(to_f32(raw(name), ty).reshape(dims[1], dims[0]))))
        rot.append(name)
    left = [n for n in order if n not in plan and infos[n][1] in (F16, BF16)]
    for name in left:   # no F16/BF16 left on Pascal: the rest (patch kernel, tables) -> lossless F32
        dims, ty, _ = infos[name]
        plan[name] = (dims, F32, lambda name=name, ty=ty: to_f32(raw(name), ty).tobytes())
    log.append(f"--all: {len(rot)} matmul weights -> Q8_0, {len(left)} F16/BF16 tensors -> F32 ({', '.join(left[:3])})")
if do_pix8:
    mean, std = kvf[b"clip.vision.image_mean"], kvf[b"clip.vision.image_std"]
    kern = [n for n in ("v.patch_embd.weight", "v.patch_embd.weight.1") if n in infos]
    bias_add = None
    for name in kern:
        dims, ty, _ = infos[name]
        KW, KH, IC, OC = dims
        assert len(dims) == 4 and ty in (F32, F16, BF16) and IC == len(std) and (KW * KH * IC) % 32 == 0, dims
        W = to_f32(raw(name), ty).astype(np.float64).reshape(OC, IC, KH, KW)
        c = ((128.0 / 255.0 - mean) / std)[None, :, None, None]
        b = (W * c).sum(axis=(1, 2, 3))
        bias_add = b if bias_add is None else bias_add + b
        Wq = (W / (255.0 * std)[None, :, None, None]).reshape(OC, IC * KH * KW).astype(np.float32)
        plan[name] = ([KW * KH * IC, OC], Q8_0, lambda Wq=Wq: q8_0(Wq))
        log.append(f"{name} {dims} -> [{KW * KH * IC}, {OC}] Q8_0 (pix8)")
    bn = "v.patch_embd.bias"
    bdims, bty, _ = infos[bn]
    assert bty == F32 and bdims == [OC], (bdims, bty)
    plan[bn] = (bdims, F32, lambda bn=bn, bias_add=bias_add: (to_f32(raw(bn), F32).astype(np.float64) + bias_add).astype(np.float32).tobytes())
    for nm, val in (("v.alexct_pix_scale", 255.0 * std), ("v.alexct_pix_shift", 255.0 * mean - 128.0)):
        infos[nm] = ([1, 1, len(std)], F32, 0)
        order.append(nm)
        plan[nm] = ([1, 1, len(std)], F32, lambda val=val: val.astype(np.float32).tobytes())
    log.append(f"pix8: bias folded, scale {np.round(255 * std, 3).tolist()}, shift {np.round(255 * mean - 128, 3).tolist()}")
if not do_had:
    rot = []

off = 0
ti = b""
lay = []
for name in order:
    dims, ty, doff = infos[name]
    nd, nt, prod = plan.get(name, (dims, ty, None))
    nb = name.encode()
    ti += struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(nd)) + struct.pack("<%dQ" % len(nd), *nd) + struct.pack("<IQ", nt, off)
    lay.append((name, nd, nt, prod, off))
    off = (off + nbytes(nd, nt) + align - 1) // align * align

extra = b""
if rot:   # tells the runtime which matmuls take rotated activations: string array (GGUF type 9 of type 8)
    key = b"clip.vision.alexct_had32"
    extra = struct.pack("<Q", len(key)) + key + struct.pack("<IIQ", 9, 8, len(rot))
    for n in rot:
        extra += struct.pack("<Q", len(n.encode())) + n.encode()
    log.append(f"clip.vision.alexct_had32 = {len(rot)} tensor names")
tmp = out + ".part"
with open(tmp, "wb") as o:
    o.write(b"GGUF" + struct.pack("<IQQ", ver, len(order), n_kv + (1 if rot else 0)))
    f.seek(kv0)
    o.write(f.read(kv1 - kv0) + extra)
    o.write(ti)
    o.write(b"\0" * ((-o.tell()) % align))
    base = o.tell()
    for name, nd, nt, prod, d in lay:
        o.write(b"\0" * (base + d - o.tell()))
        data = prod() if prod else raw(name)
        assert len(data) == nbytes(nd, nt), (name, len(data), nbytes(nd, nt))
        o.write(data)
os.replace(tmp, out)
sys.stdout.write(f"{src}: {len(plan)} tensors rewritten ({len(log)} rules); {os.path.getsize(src) / 2**20:.1f} -> {os.path.getsize(out) / 2**20:.1f} MiB\n")
for line in (log if len(log) <= 4 else log[:2] + ["..."] + log[-2:]):
    sys.stdout.write(f"   {line}\n")
