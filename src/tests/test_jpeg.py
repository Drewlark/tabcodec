"""P2 check: C JPEG module (tc_prepare / tc_meta_info / tc_rebuild) vs the Python reference (codec_fast.prepare).
Files: the 100 held-out photos + a seeded sample of training photos (read only). Per file: same verdict (codable or
not, and kind), identical coefficient grids, quant tables, qidx and metadata bytes; C rebuild from metadata + grids
gives the original bytes; decoder-side shapes / tables from metadata alone match. Usage: test_jpeg.py [N_EXTRA]"""
import ctypes, sys, time, random
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; SRC = HERE.parent
sys.path.insert(0, str(SRC.parent / "tabcodec"))
import common as C, codec_fast as K

class Prep(ctypes.Structure):
    _fields_ = [("kind", ctypes.c_int), ("ncomp", ctypes.c_int), ("rows", ctypes.c_int * 4), ("cols", ctypes.c_int * 4),
                ("grid", ctypes.POINTER(ctypes.c_int16) * 4), ("nqt", ctypes.c_int), ("qt", (ctypes.c_int32 * 64) * 4),
                ("qidx", ctypes.c_int * 4), ("meta", ctypes.POINTER(ctypes.c_uint8)), ("metalen", ctypes.c_int64), ("why", ctypes.c_char * 96)]
lib = ctypes.CDLL(str(SRC / "build/libtabc.dylib"))
lib.tc_prepare.argtypes = [ctypes.c_char_p, ctypes.c_int64, ctypes.POINTER(Prep)]
lib.tc_meta_info.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int64, ctypes.POINTER(Prep)]
lib.tc_rebuild.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int64, ctypes.POINTER(ctypes.POINTER(ctypes.c_int16)),
                           ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)), ctypes.POINTER(ctypes.c_int64)]
lib.tc_prep_free.argtypes = [ctypes.POINTER(Prep)]
libc = ctypes.CDLL(None); libc.free.argtypes = [ctypes.c_void_p]

n_extra = int(sys.argv[1]) if len(sys.argv) > 1 else 400
train, test = C.split(); files = list(test) + random.Random(7).sample(train, n_extra)
bad = []; stats = dict(B=0, P=0, none=0); tp = tc = 0.0
for k, name in enumerate(files):
    b = open(C.SRC / name, "rb").read()
    t = time.time()
    try: r, why = K.prepare(C.SRC / name)
    except Exception as e: r, why = None, repr(e)[:60]
    tp += time.time() - t
    P = Prep(); t = time.time(); lib.tc_prepare(b, len(b), ctypes.byref(P)); tc += time.time() - t
    kind = chr(P.kind) if P.kind else None
    if r is None:
        stats["none"] += 1
        if kind is not None: bad.append((name, f"C codes it ({kind}), Python doesn't ({why})"))
        lib.tc_prep_free(ctypes.byref(P)); continue
    pk, grids, qt, qidx, meta = r; stats[pk] += 1
    if kind != pk: bad.append((name, f"kind C {kind} ({P.why.decode()}) vs Python {pk}")); lib.tc_prep_free(ctypes.byref(P)); continue
    errs = []
    if P.ncomp != len(grids): errs.append("ncomp")
    for c, g in enumerate(grids[:P.ncomp]):
        if (P.rows[c], P.cols[c]) != g.shape[:2]: errs.append(f"shape {c}"); continue
        cg = np.ctypeslib.as_array(P.grid[c], shape=(g.size,)).reshape(g.shape)
        if not np.array_equal(cg, g): errs.append(f"grid {c}: {int((cg != g).sum())} differ")
    cqt = np.array([list(P.qt[q]) for q in range(P.nqt)])
    if not np.array_equal(cqt, qt.astype(np.int64)) or list(P.qidx)[:P.ncomp] != list(qidx): errs.append("qt/qidx")
    cmeta = ctypes.string_at(P.meta, P.metalen)
    if cmeta != meta: errs.append("meta bytes")
    M = Prep()
    if lib.tc_meta_info(P.kind, cmeta, len(cmeta), ctypes.byref(M)) or M.ncomp != P.ncomp or list(M.rows) != list(P.rows) or list(M.cols) != list(P.cols) \
            or list(M.qidx) != list(P.qidx) or [list(M.qt[q]) for q in range(M.nqt)] != [list(P.qt[q]) for q in range(P.nqt)]:
        errs.append("meta_info")
    G = (ctypes.POINTER(ctypes.c_int16) * 4)(*P.grid); out = ctypes.POINTER(ctypes.c_uint8)(); ol = ctypes.c_int64()
    if lib.tc_rebuild(P.kind, cmeta, len(cmeta), G, ctypes.byref(out), ctypes.byref(ol)) or ctypes.string_at(out, ol.value) != b: errs.append("rebuild")
    if out: libc.free(out)
    lib.tc_prep_free(ctypes.byref(P))
    if errs: bad.append((name, ", ".join(errs)))
    if (k + 1) % 100 == 0: print(f"{k + 1}/{len(files)} files, {len(bad)} problems", flush=True)
print(f"{len(files)} files: {stats}; Python prepare {tp:.0f}s, C {tc:.1f}s ({tp / max(tc, 1e-9):.0f}x)")
for n, e in bad[:20]: print("  BAD", n, e)
print("JPEG MODULE IDENTICAL ON ALL FILES" if not bad else f"{len(bad)} FILES DIFFER"); sys.exit(1 if bad else 0)
