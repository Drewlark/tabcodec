"""Shared pieces for the neural JPEG-coefficient codec (used identically by extract, train and eval).

Block context for block (r, c) of component ci, everything a raster-order (or c + 2r wavefront) decoder already has:
  AL = (r-1, c-1), A = (r-1, c), AR = (r-1, c+1), L = (r, c-1)   same component, quantised, zigzag order
  CUR = the block itself (the model only sees the groups already coded; masking happens in the model)
  AUX1 = co-located luma block (chroma only, when the grids match), AUX2 = co-located Cb block (Cr only)
  flags = availability of AL, A, AR, L, AUX1, AUX2
DC target = residual of the quantised DC from the MED prediction over L, A, AL DCs (available ones).
Coefficient groups (zigzag index): G0 = {0} (DC residual), G1 = 1-5, G2 = 6-14, G3 = 15-27, G4 = 28-63.
Value classes (87): |v| <= 31 exact (63); signed log buckets for 32..2047 (11 x 2, offset inside the bucket charged
raw as log2(width) bits); |v| >= 2048 escape (2), payload = Exp-Golomb(0) length of |v| - 2048 bits.
"""
import random
from pathlib import Path

import jpeglib
import numpy as np

import os
SRC = Path(os.environ.get("TABCODEC_PHOTOS", ".")).expanduser()   # a folder of tablet JPEGs (tests and tools only)
ZZ = np.array([0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14,
               21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53,
               60, 61, 54, 47, 55, 62, 63])
GROUP = np.zeros(64, np.int64)
GROUP[1:6] = 1; GROUP[6:15] = 2; GROUP[15:28] = 3; GROUP[28:] = 4
NG = 5
NPOS = [int((GROUP == g).sum()) for g in range(NG)]                # coefficients per zigzag group (= model_fast.NPOS)
POS = [np.where(GROUP == g)[0] for g in range(NG)]
EDGES = np.array([32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 2048])
NB = len(EDGES) - 1      # 11 buckets
NX = 63                  # exact classes |v| <= 31
NC = NX + 2 * NB + 2     # 87
WIDTH_BITS = np.log2(np.diff(EDGES)).astype(np.float64)


def split():
    names = sorted(p.name for p in SRC.iterdir() if p.suffix.lower() == ".jpg")
    k = min(1000, len(names)); s = random.Random(20261207).sample(names, k); t = min(100, max(1, k // 10))
    return s[t:], s[:t]              # train / test; with >= 1,000 photos: 900 / 100 (the published evaluation split)


def load(name):
    j = jpeglib.read_dct(str(SRC / name))
    comps = [j.Y] + ([j.Cb, j.Cr] if j.has_chrominance else [])
    comps = [C.reshape(C.shape[0], C.shape[1], 64)[..., ZZ].astype(np.int16) for C in comps]
    qt = np.array(j.qt, dtype=np.float32).reshape(-1, 64)[:, ZZ]
    qidx = [0] + ([1, 1] if j.has_chrominance else [])
    if j.has_chrominance and len(qt) > 2:
        qidx = [0, 1, 2] if len(qt) == 3 else qidx
    return comps, qt, qidx


def med_pred(D, r, c):
    """MED prediction of DC at (r, c) from L, A, AL (D = DC grid, int); r, c arrays."""
    H, W = D.shape
    hasL, hasA = c > 0, r > 0
    L = np.where(hasL, D[r, np.maximum(c - 1, 0)], 0).astype(np.int64)
    A = np.where(hasA, D[np.maximum(r - 1, 0), c], 0).astype(np.int64)
    AL = np.where(hasL & hasA, D[np.maximum(r - 1, 0), np.maximum(c - 1, 0)], 0).astype(np.int64)
    mx, mn = np.maximum(L, A), np.minimum(L, A)
    med = np.where(AL >= mx, mn, np.where(AL <= mn, mx, L + A - AL))
    return np.where(hasL & hasA, med, np.where(hasL, L, np.where(hasA, A, 0)))


from numba import njit as _njit, prange as _prange


@_njit(parallel=True, cache=True)
def _ctx_nb(C, Y, Cb, r, c, use_y, use_cb, ctx, fl):
    H, W = C.shape[0], C.shape[1]
    for t in _prange(len(r)):
        rr = r[t]; cc = c[t]
        for k in range(4):
            dr = -1 if k < 3 else 0; dc = (k - 1) if k < 3 else -1
            r2 = rr + dr; c2 = cc + dc
            ok = r2 >= 0 and c2 >= 0 and c2 < W
            fl[t, k] = 1 if ok else 0
            if ok:
                for j in range(64): ctx[t, k, j] = C[r2, c2, j]
        for j in range(64): ctx[t, 4, j] = C[rr, cc, j]
        if use_y:
            fl[t, 4] = 1
            for j in range(64): ctx[t, 5, j] = Y[rr, cc, j]
        if use_cb:
            fl[t, 5] = 1
            for j in range(64): ctx[t, 6, j] = Cb[rr, cc, j]


def contexts(comps, ci, r, c, want_dct=True):
    if not want_dct:                                              # fast parallel path (same output as below)
        C = comps[ci]; N = len(r)
        ctx = np.zeros((N, 7, 64), np.int16); fl = np.zeros((N, 6), np.uint8)
        use_y = ci >= 1 and comps[0].shape[:2] == C.shape[:2]; use_cb = ci == 2 and comps[1].shape[:2] == C.shape[:2]
        _ctx_nb(C, comps[0] if use_y else C, comps[1] if use_cb else C, np.asarray(r, np.int64), np.asarray(c, np.int64), use_y, use_cb, ctx, fl)
        return ctx, fl, None
    return _contexts_ref(comps, ci, r, c, want_dct)


def _contexts_ref(comps, ci, r, c, want_dct=True):
    """-> ctx int16 (N, 7, 64) [AL, A, AR, L, CUR, AUX1, AUX2], flags uint8 (N, 6), dc_target int (N,)"""
    C = comps[ci]; H, W = C.shape[:2]; N = len(r)
    ctx = np.zeros((N, 7, 64), np.int16); fl = np.zeros((N, 6), np.uint8)
    for k, (dr, dc_) in enumerate(((-1, -1), (-1, 0), (-1, 1), (0, -1))):
        rr, cc = r + dr, c + dc_
        ok = (rr >= 0) & (cc >= 0) & (cc < W)
        ctx[ok, k] = C[rr[ok], cc[ok]]; fl[:, k] = ok
    ctx[:, 4] = C[r, c]
    if ci >= 1 and comps[0].shape[:2] == C.shape[:2]:
        ctx[:, 5] = comps[0][r, c]; fl[:, 4] = 1
    if ci == 2 and comps[1].shape[:2] == C.shape[:2]:
        ctx[:, 6] = comps[1][r, c]; fl[:, 5] = 1
    if not want_dct:
        return ctx, fl, None
    D = C[..., 0].astype(np.int64)
    dct = D[r, c] - med_pred(D, r, c)
    return ctx, fl, dct


def classes(v):
    """value (int array) -> class index (int64) and extra bits (float64)"""
    v = np.asarray(v, np.int64); a = np.abs(v)
    cls = np.where(a <= 31, v + 31, 0)
    b = np.clip(np.searchsorted(EDGES, a, side="right") - 1, 0, NB - 1)
    big = (a >= 32) & (a < 2048)
    cls = np.where(big, NX + 2 * b + (v < 0), cls)
    esc = a >= 2048
    cls = np.where(esc, NX + 2 * NB + (v < 0), cls)
    extra = np.where(big, WIDTH_BITS[b], 0.0)
    x = np.maximum(a - 2048, 0)
    extra = np.where(esc, 2 * np.floor(np.log2(x + 1)) + 1, extra)
    return cls, extra


def targets(ctx, dct):
    """(N, 64) target values: position 0 = DC residual, 1..63 = quantised AC"""
    t = ctx[:, 4].astype(np.int64).copy()
    t[:, 0] = dct
    return t
