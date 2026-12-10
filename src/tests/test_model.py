"""P1 golden-vector check: C integer inference (libtabc) vs the numpy reference (intnet.py), stage by stage.
Real contexts from held-out photos (all 3 components, decoded-so-far masks for every group) plus a synthetic set of
extreme inputs (saturating coefficients, 16-bit quant tables). Exit 0 only if every stage is bit-identical.
--checker: the same on a CHECKERBOARD model (trunk input + feat(L*q), feat(R*q), flag L, flag R): build/test_cb/, made
from fastC-int-v1 by appending seeded random int16 columns to t.0 (a test model, not a trained one), with real L / R
blocks for half the rows (pass 2) and zeros for the rest (pass 1).
--w8: the same on a W8A16 model (format "w8a16", model.bin TCMODEL2, int8 weights): made from the model above by
W8 = round(W / 258) (within [-127, 127]) and M8 = 258 M, so it computes about the same function (build/test_w8[_cb]/).
--model DIR: instead of a synthetic model, DIR/model.npz + DIR/model.bin (any format / order; e.g. a real export).
TC_BUILD=DIR: the libtabc.dylib in src/DIR (default build)."""
import ctypes, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; SRC = HERE.parent
sys.path.insert(0, str(SRC.parent / "tabcodec"))
import common as C, intnet as I

import os
BUILD = SRC / os.environ.get("TC_BUILD", "build"); lib = ctypes.CDLL(str(BUILD / "libtabc.dylib"))
P = ctypes.c_void_p; I64 = ctypes.c_int64
lib.tc_model_load.argtypes = [P, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
for fn, args in [("tc_trunk", [P, I64, P, P, ctypes.c_int, P, P, P]), ("tc_head", [P, I64, P, P, P, ctypes.c_int, P]),
                 ("tc_stage1", [P, I64, P, ctypes.c_int, P]), ("tc_tail", [P, I64, P, P, ctypes.c_int, P]),
                 ("tc_freqs", [P, I64, ctypes.c_int, P, P])]:
    getattr(lib, fn).argtypes = args; getattr(lib, fn).restype = None
CB = "--checker" in sys.argv; W8 = "--w8" in sys.argv; WD = SRC.parent / "weights/fastC-int-v1"
import subprocess
if "--model" in sys.argv:                                                         # a given model (e.g. a real export)
    WD = Path(sys.argv[sys.argv.index("--model") + 1]); CB = I.is_checker(I.load(WD / "model.npz")); W8 = I.model_format(I.load(WD / "model.npz")) == "w8a16"
elif CB or W8:
    M = I.load(WD / "model.npz")
    if CB:                                                                        # synthetic checkerboard model
        r0 = np.random.default_rng(971)
        M["t.0.W"] = np.concatenate([M["t.0.W"], r0.integers(-6000, 6001, (M["t.0.W"].shape[0], I.CB_EXTRA))], axis=1); M["cfg"]["checker"] = 1
    if W8:                                                                        # synthetic w8a16 model
        for k in [k for k in M if k.endswith(".W")]:
            M[k] = np.clip(np.round(M[k] / 258.0), -127, 127).astype(np.int64); M[k[:-2] + ".M"] = M[k[:-2] + ".M"] * 258
        M["cfg"]["format"] = "w8a16"
    WD = BUILD / ("test_" + "_".join((["w8"] if W8 else []) + (["cb"] if CB else []))); WD.mkdir(parents=True, exist_ok=True); I.save(M, WD / "model.npz")
    subprocess.run([sys.executable, str(SRC / "export_model.py"), str(WD / "model.npz"), str(WD / "model.bin")], check=True, capture_output=True)
print(f"model {WD}: format {'w8a16' if W8 else 'int16'}, {'checkerboard' if CB else 'row-parallel'}")
model = ctypes.create_string_buffer(4096); err = ctypes.create_string_buffer(256)
if lib.tc_model_load(model, str(WD / "model.bin").encode(), err, 256): sys.exit(err.value.decode())
NP = I.IntNet(I.load(WD / "model.npz"), "numpy"); assert NP.checker == CB and (NP.format == "w8a16") == W8
ptr = lambda a: a.ctypes.data_as(P)

def check(label, a, b):
    ok = a.shape == b.shape and np.array_equal(a.astype(np.int64), b.astype(np.int64))
    print(f"  {'OK ' if ok else 'BAD'} {label}: {a.shape}" + ("" if ok else f"  {int((a.astype(np.int64) != b.astype(np.int64)).sum())} differ"))
    return ok

def run(label, ctx, fl, ci, q, qa):
    print(f"{label}: n = {len(ctx)}, component {ci}"); n = len(ctx); good = True
    ctx = np.ascontiguousarray(ctx.astype(np.int16)); fl8 = np.ascontiguousarray(fl.astype(np.uint8))
    q32 = np.ascontiguousarray(q.astype(np.int32)); qa32 = np.ascontiguousarray(qa.astype(np.int32))
    kw = dict(R=ctx[:, 7], flR=fl[:, 6]) if CB else {}
    t = time.time(); h_ref = NP.trunk(ctx[:, :7], fl[:, :6], ci, q.astype(np.int64), qa.astype(np.int64), **kw); tn = time.time() - t
    h = np.zeros((n, NP.cfg["trunk"]), np.int32); t = time.time(); lib.tc_trunk(model, n, ptr(ctx), ptr(fl8), ci, ptr(q32), ptr(qa32), ptr(h)); tc = time.time() - t
    good &= check(f"trunk (numpy {tn*1e3:.0f} ms, C {tc*1e3:.0f} ms)", h, h_ref)
    cur = np.ascontiguousarray(ctx[:, 4])                                        # true block values: every mask sees real data
    for g in range(C.NG):
        z_ref = NP.head_hidden(h_ref, cur, q.astype(np.int64), g); z = np.zeros((n, NP.cfg["head"]), np.int32)
        lib.tc_head(model, n, ptr(h), ptr(cur), ptr(q32), g, ptr(z)); good &= check(f"head {g}", z, z_ref)
        l_ref = NP.stage1(z_ref, g); npos = C.NPOS[g]; l = np.zeros((n, npos, I.K1 + 1), np.int32)
        lib.tc_stage1(model, n, ptr(z), g, ptr(l)); good &= check(f"stage1 {g}", l, l_ref)
        f_ref = NP.freqs(l_ref.reshape(-1, I.K1 + 1)); f = np.zeros(f_ref.shape, np.uint16)
        lib.tc_freqs(model, len(f), I.K1 + 1, ptr(np.ascontiguousarray(l.reshape(-1, I.K1 + 1))), ptr(f)); good &= check(f"freqs {g}", f, f_ref)
        rows = np.ascontiguousarray(np.arange(0, n * npos, 7, dtype=np.int64))
        t_ref = NP.tail(z_ref[rows // npos], C.POS[g][rows % npos]); tl = np.zeros((len(rows), I.NT), np.int32)
        lib.tc_tail(model, len(rows), ptr(z), ptr(rows), g, ptr(tl)); good &= check(f"tail {g}", tl, t_ref)
        ft_ref = NP.freqs(t_ref); ft = np.zeros(ft_ref.shape, np.uint16)
        lib.tc_freqs(model, len(ft), I.NT, ptr(np.ascontiguousarray(tl)), ptr(ft)); good &= check(f"tail freqs {g}", ft, ft_ref)
    return good

ok = True; rng = np.random.default_rng(0)
_, test = C.split()
for k, name in enumerate(test[:3]):                                              # ~3,000 real blocks: 3 photos x 3 components
    comps, qt, qidx = C.load(name)
    for ci in range(len(comps)):
        H, W = comps[ci].shape[:2]; idx = rng.choice(H * W, 340, replace=False); r, c = idx // W, idx % W
        ctx, fl, _ = C.contexts(comps, ci, r, c, want_dct=False)
        if CB:                                                                    # + R; pass-1 rows: L, R and flags zero
            okR = c + 1 < W; R = np.zeros((len(r), 64), np.int16); R[okR] = comps[ci][r[okR], c[okR] + 1]
            ctx = np.concatenate([ctx, R[:, None]], axis=1); fl = np.concatenate([fl, okR[:, None].astype(np.uint8)], axis=1)
            p1 = rng.random(len(r)) < 0.5; ctx[p1, 3] = 0; ctx[p1, 7] = 0; fl[p1, 3] = 0; fl[p1, 6] = 0
        q = np.repeat(qt[qidx[ci]][None], len(r), 0); qa = np.repeat(np.stack([qt[qidx[0]], qt[qidx[1] if len(comps) > 1 else 0]])[None], len(r), 0)
        ok &= run(f"{name} comp {ci}", ctx, fl, ci, q, qa)
n = 2000                                                                         # extremes: saturation and 16-bit quant tables
nb = 8 if CB else 7
ctx = rng.integers(-32767, 32768, (n, nb, 64)); ctx[rng.random((n, nb, 64)) < 0.5] = 0
fl = rng.integers(0, 2, (n, nb - 1)); q = rng.choice([1, 2, 255, 1000, 65535], (n, 64)); qa = rng.choice([1, 16, 65535], (n, 2, 64))
ok &= run("synthetic extremes", ctx, fl, 2, q, qa)
print("ALL STAGES BIT-IDENTICAL" if ok else "MISMATCH"); sys.exit(0 if ok else 1)
