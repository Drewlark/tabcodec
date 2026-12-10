"""Fast archive codec (speed pass), v2: FastNet + bands + lockstep chunks + parallel two-stage range streams.

A CHUNK of baseline JPEGs is coded together. Decode order: component ci -> row k within band (0..BAND-1) -> group g.
At each step every (photo, band) with a row b*BAND + k decodes that whole block row (trunk: row above, zeroed at band
tops, plus co-located luma/Cb). DC residuals first; DC values rebuilt left to right (MED of L, A, AL; L only at band
tops) before groups 1-4.
TWO-STAGE coding (exactly the model's distribution, factorised): stage 1 alphabet = the 9 smallest-magnitude classes
(0, +1, -1, ... +4, -4) + TAIL; stage 2 (only for TAIL) = the remaining 78 classes renormalised. Per (photo, ci, band):
stream A (stage 1), stream B (stage 2), raw bits (in-bucket offsets, escape payloads). Streams decode in parallel.
Probabilities: logits rounded to 1/256, softmax, 16-bit frequencies (each >= 1) on the GPU; tail tables are cut from
the same softmax rows, so encoder and decoder see bit-identical tables (same batch shapes, same device).
"""
import json, lzma, struct
from pathlib import Path

try:                                                              # MLX is optional: the integer net's numpy path,
    import mlx.core as mx                                         # the archival decoder, runs on any machine
except ImportError:
    mx = None
import numpy as np
from numba import njit, prange

import common as C
import jpegcodec as JC
try:
    import model_fast as F
except ImportError:
    F = C                                                         # NPOS / POS only (the integer path)
from codec2 import setup, _rc_encode

TOT_BITS = 16; TOT = 1 << TOT_BITS
_rep = np.zeros(C.NC); _rep[:C.NX] = np.abs(np.arange(-31, 32)) * 2 + (np.arange(-31, 32) < 0)
_rep[C.NX:C.NX + 2 * C.NB] = 100 + np.arange(2 * C.NB); _rep[C.NX + 2 * C.NB:] = 1000 + np.arange(2)
PERM = np.argsort(_rep, kind="stable"); INV = np.argsort(PERM); PERM_MX = mx.array(PERM) if mx is not None else None
K1 = 9                                   # stage-1 explicit slots; slot K1 = TAIL
NT = C.NC - K1                           # 78 tail classes
PERM_NB = PERM.astype(np.int64)


def _quant(p, n):
    f = 1 + mx.floor(p * (TOT - n)).astype(mx.int32)
    am = mx.argmax(f, axis=1); rem = TOT - f.sum(axis=1)
    return f + (mx.arange(n)[None, :] == am[:, None]).astype(mx.int32) * rem[:, None]


def stage_probs(logits):
    """(n, npos, NC) -> permuted softmax rows (n*npos, NC) fp32 (kept on GPU) and stage-1 freqs (n*npos, K1+1) int32"""
    lg = mx.take(mx.round(logits * 256.0) / 256.0, PERM_MX, axis=-1).reshape(-1, C.NC)
    p = mx.softmax(lg, axis=-1)
    p1 = mx.concatenate([p[:, :K1], p[:, K1:].sum(axis=1, keepdims=True)], axis=1)
    return p, _quant(p1, K1 + 1)


def tail_freqs(p, rows):
    pt = mx.take(p, rows, axis=0)[:, K1:]
    return _quant(pt / pt.sum(axis=1, keepdims=True), NT)


def step_tables(net, h_tr, cur, qm, g):
    """returns (f1 (n*npos, K1+1), tail_fn(rows np.int) -> (len(rows), NT)) for any model type.
    Integer model (intnet.IntNet): numpy int64 tables, exact on any backend; qm is then the int64 quant-table array."""
    if getattr(net, "is_int", False):
        z = net.head_hidden(h_tr, cur, qm, g); npos = F.NPOS[g]
        f1 = net.freqs(net.stage1(z, g).reshape(-1, K1 + 1))
        if hasattr(net, "tail_rows"):                              # MLX-resident integer net
            tail_fn = lambda rows: net.freqs(net.tail_rows(z, rows, g))
        else:
            tail_fn = lambda rows: net.freqs(net.tail(z[rows // npos], F.POS[g][rows % npos]))
        return f1, tail_fn
    hf = F.head_features(mx.array(cur), qm, g)
    if hasattr(net, "stage1"):                                     # FastNet2: factorised output
        z = net.head_hidden(h_tr, hf, g); l1 = net.stage1(z, g)
        l1 = (mx.round(l1 * 256.0) / 256.0).reshape(-1, K1 + 1)
        f1 = _quant(mx.softmax(l1, axis=-1), K1 + 1)
        npos = F.NPOS[g]; posg = mx.array(F.POS[g])
        def tail_fn(rows):
            r = mx.array(rows.astype(np.int32))
            lt = net.tail(mx.take(z, r // npos, axis=0), mx.take(posg, r % npos))
            return _quant(mx.softmax(mx.round(lt * 256.0) / 256.0, axis=-1), NT)
        return f1, tail_fn
    p_rows, f1 = stage_probs(net.head(h_tr, hf, g))
    return f1, (lambda rows: tail_freqs(p_rows, mx.array(rows.astype(np.int32))))


def _pick(f, sym):
    """cum and freq of the given symbol per row; returns numpy int64 arrays"""
    if isinstance(f, np.ndarray):
        cs = np.cumsum(f, axis=1) - f; i = np.arange(len(sym))
        return cs[i, sym].astype(np.int64), f[i, sym].astype(np.int64)
    cs = mx.cumsum(f, axis=1) - f
    s = mx.array(sym.astype(np.int32))[:, None]
    return np.array(mx.take_along_axis(cs, s, axis=1)[:, 0]).astype(np.int64), np.array(mx.take_along_axis(f, s, axis=1)[:, 0]).astype(np.int64)


@njit(parallel=True, cache=True)
def _rc_encode_ranges(starts, counts, sids, cums, freqs, low, rng, cache, csize, out, out_off, out_len, cap):
    """incremental LZMA-style range encoding of counts[k] symbols into stream sids[k]'s slice of `out`.
    Returns 1 if some stream would exceed its capacity (caller grows the buffer and retries the whole step)."""
    over = 0
    for k in prange(len(starts)):
        s = sids[k]; lo = np.uint64(low[s]); rg = np.uint64(rng[s]); ca = np.uint64(cache[s]); cz = csize[s]; n = out_len[s]
        base = out_off[s]; lim = cap[s] - 16
        for i in range(starts[k], starts[k] + counts[k]):
            r = rg >> np.uint64(TOT_BITS); lo += r * np.uint64(cums[i]); rg = r * np.uint64(freqs[i])
            while rg < np.uint64(1 << 24):
                if lo < np.uint64(0xFF000000) or lo >= np.uint64(1 << 32):
                    carry = lo >> np.uint64(32); temp = ca
                    while True:
                        if n < lim: out[base + n] = np.uint8((temp + carry) & np.uint64(0xFF))
                        n += 1; temp = np.uint64(0xFF); cz -= 1
                        if cz == 0: break
                    ca = (lo >> np.uint64(24)) & np.uint64(0xFF)
                cz += 1; lo = (lo & np.uint64(0x00FFFFFF)) << np.uint64(8); rg <<= np.uint64(8)
        over += 1 if n >= lim else 0                      # prange reduction (a plain assignment would not propagate)
        low[s] = np.int64(lo); rng[s] = np.int64(rg); cache[s] = np.int64(ca); csize[s] = cz; out_len[s] = n
    return over > 0


@njit(cache=True)
def _rc_flush(low, cache, csize, out, out_off, out_len, s):
    lo = np.uint64(low[s]); ca = np.uint64(cache[s]); cz = csize[s]; n = out_len[s]; base = out_off[s]
    for _ in range(5):
        if lo < np.uint64(0xFF000000) or lo >= np.uint64(1 << 32):
            carry = lo >> np.uint64(32); temp = ca
            while True:
                out[base + n] = np.uint8((temp + carry) & np.uint64(0xFF)); n += 1; temp = np.uint64(0xFF); cz -= 1
                if cz == 0: break
            ca = (lo >> np.uint64(24)) & np.uint64(0xFF)
        cz += 1; lo = (lo & np.uint64(0x00FFFFFF)) << np.uint64(8)
    out_len[s] = n


class StreamSet:
    """per-stream incremental range encoders sharing one growable byte buffer"""
    def __init__(self, ns, cap_each):
        self.ns = ns; self.cap = np.full(ns, cap_each, np.int64); self.off = np.concatenate([[0], np.cumsum(self.cap)[:-1]]).astype(np.int64)
        self.out = np.zeros(int(self.cap.sum()), np.uint8); self.len = np.zeros(ns, np.int64)
        self.low = np.zeros(ns, np.int64); self.rng = np.full(ns, 0xFFFFFFFF, np.int64); self.cache = np.zeros(ns, np.int64); self.csz = np.ones(ns, np.int64)
    def grow(self):
        new_cap = self.cap * 2; new_off = np.concatenate([[0], np.cumsum(new_cap)[:-1]]).astype(np.int64); new = np.zeros(int(new_cap.sum()), np.uint8)
        for s in range(self.ns): new[new_off[s]:new_off[s] + self.len[s]] = self.out[self.off[s]:self.off[s] + self.len[s]]
        self.cap, self.off, self.out = new_cap, new_off, new
    def add(self, starts, counts, sids, cums, freqs):
        while True:
            saved = (self.low.copy(), self.rng.copy(), self.cache.copy(), self.csz.copy(), self.len.copy())
            if not _rc_encode_ranges(starts, counts, sids, cums, freqs, self.low, self.rng, self.cache, self.csz, self.out, self.off, self.len, self.cap):
                return
            self.low, self.rng, self.cache, self.csz, self.len = saved; self.grow()
    def finish(self):
        for s in range(self.ns):
            if self.len[s] + 32 > self.cap[s]: self.grow()
            _rc_flush(self.low, self.cache, self.csz, self.out, self.off, self.len, s)
        return [self.out[self.off[s]:self.off[s] + self.len[s]].tobytes() for s in range(self.ns)]


@njit(parallel=True, cache=True)
def _rc_decode_ranges(starts, counts, sids, freqs, st_code, st_rng, st_pos, data, data_off, out):
    """decode counts[k] symbols for stream sids[k] using freqs rows starts[k].. ; writes symbol indices to out"""
    for k in prange(len(starts)):
        s = sids[k]; code = np.uint64(st_code[s]); rng = np.uint64(st_rng[s]); pos = st_pos[s]; base = data_off[s]
        for i in range(starts[k], starts[k] + counts[k]):
            r = rng >> np.uint64(TOT_BITS); v = code // r
            if v >= np.uint64(TOT): v = np.uint64(TOT - 1)
            cum = 0; j = 0
            while cum + freqs[i, j] <= v:
                cum += freqs[i, j]; j += 1
            out[i] = j
            code -= r * np.uint64(cum); rng = r * np.uint64(freqs[i, j])
            while rng < np.uint64(1 << 24):
                code = ((code << np.uint64(8)) | np.uint64(data[base + pos])) & np.uint64(0xFFFFFFFFFFFFFFFF); pos += 1
                rng <<= np.uint64(8)
        st_code[s] = np.int64(code); st_rng[s] = np.int64(rng); st_pos[s] = pos


@njit(parallel=True, cache=True)
def _values(starts, counts, sids, slots, rawbits, raw_off, raw_pos, edges, nx, nb, perm, out):
    for k in prange(len(starts)):
        s = sids[k]; rp = raw_pos[s]; rbase = raw_off[s]
        for i in range(starts[k], starts[k] + counts[k]):
            c = perm[slots[i]]
            if c < nx:
                out[i] = c - 31
            elif c < nx + 2 * nb:
                b = (c - nx) // 2; neg = (c - nx) % 2; lo = edges[b]; w = edges[b + 1] - edges[b]; nbits = 0
                while (1 << nbits) < w: nbits += 1
                off = 0
                for _ in range(nbits): off = (off << 1) | rawbits[rbase + rp]; rp += 1
                out[i] = -(lo + off) if neg else lo + off
            else:
                neg = c - (nx + 2 * nb); z = 0
                while rawbits[rbase + rp] == 0: z += 1; rp += 1
                rp += 1; x = 1
                for _ in range(z): x = (x << 1) | rawbits[rbase + rp]; rp += 1
                x -= 1
                out[i] = -(2048 + x) if neg else 2048 + x
        raw_pos[s] = rp


@njit(cache=True)
def _dc_rebuild_row(dcgrid, resid, r, band):
    W = dcgrid.shape[1]; top = (r % band) == 0
    for c in range(W):
        L = dcgrid[r, c - 1] if c > 0 else 0
        if top:
            pred = L if c > 0 else 0
        else:
            A = dcgrid[r - 1, c]
            if c > 0:
                AL = dcgrid[r - 1, c - 1]; mx_ = L if L > A else A; mn = L if L < A else A
                pred = mn if AL >= mx_ else (mx_ if AL <= mn else L + A - AL)
            else:
                pred = A
        dcgrid[r, c] = resid[c] + pred


def _dc_resid_row(D, r, band):
    row = D[r]; W = len(row); L = np.concatenate([[0], row[:-1]])
    if r % band == 0:
        pred = np.where(np.arange(W) > 0, L, 0)
    else:
        A = D[r - 1]; AL = np.concatenate([[0], A[:-1]]); mx_ = np.maximum(L, A); mn = np.minimum(L, A)
        med = np.where(AL >= mx_, mn, np.where(AL <= mn, mx_, L + A - AL)); pred = np.where(np.arange(W) > 0, med, A)
    return row - pred


@njit(cache=True)
def _dc_pred_s(D, r, c, s, top):
    """DC predictor with left distance s (s = 1: L = (r, c-1), AL = (r-1, c-1); s = 2: the checkerboard's pass-1 L2, AL2).
    Band top: the left value (0 at the row start); else MED(L, A, AL), or A when there is no left value."""
    if top:
        return D[r, c - s] if c >= s else 0
    A = D[r - 1, c]
    if c < s:
        return A
    L = D[r, c - s]; AL = D[r - 1, c - s]; mx_ = L if L > A else A; mn = L if L < A else A
    return mn if AL >= mx_ else (mx_ if AL <= mn else L + A - AL)


@njit(cache=True)
def _dc_rebuild_cb(dcgrid, resid, r, band, par):
    """CHECKERBOARD pass par (0 = even columns, rebuilt left to right with L2 / AL2; 1 = odd columns with the usual MED,
    whose L is a pass-1 block)"""
    W = dcgrid.shape[1]; top = (r % band) == 0; s = 2 if par == 0 else 1; j = 0
    for c in range(par, W, 2):
        dcgrid[r, c] = resid[j] + _dc_pred_s(dcgrid, r, c, s, top); j += 1


@njit(cache=True)
def _dc_resid_cb(D, r, band, par):
    W = D.shape[1]; top = (r % band) == 0; s = 2 if par == 0 else 1
    out = np.zeros((W - par + 1) // 2, np.int64); j = 0
    for c in range(par, W, 2):
        out[j] = D[r, c] - _dc_pred_s(D, r, c, s, top); j += 1
    return out


def extra_bits(v):
    a = abs(int(v))
    if a < 32: return []
    if a < 2048:
        b = int(np.searchsorted(C.EDGES, a, side="right") - 1); w = int(C.EDGES[b + 1] - C.EDGES[b])
        return [(a - int(C.EDGES[b]), int(np.log2(w)))]
    x = a - 2048 + 1; z = x.bit_length() - 1
    return [(0, z), (1, 1), (x - (1 << z), z)] if z else [(1, 1)]


def load_int_net(npz_path, backend="numpy"):
    """backend: 'numpy' (CPU reference), 'mlx' (numpy glue + GPU limb matmuls), 'mx' (MLX-resident, fast GPU)"""
    import intnet as I
    if backend == "mx":
        import intnet_mx as IM
        M = I.load(npz_path)
        if I.is_checker(M): raise NotImplementedError("checkerboard models: use the C core (metal / cpu) or numpy")
        return IM.IntNetMX(M)
    net = I.IntNet(I.load(npz_path), backend); net.is_int = True
    return net


def load_net(ck, fp16=False):
    cfg = json.load(open(Path(ck) / "final.json"))
    if cfg.get("factorised"):
        import model_fast2 as F2
        net = F2.FastNet2(cfg["trunk"], cfg["tdepth"], cfg["head"], cfg["hdepth"])
    else:
        net = F.FastNet(cfg["trunk"], cfg["tdepth"], cfg["head"], cfg["hdepth"])
    net.load_weights(str(Path(ck) / "best.safetensors"))
    if fp16:
        from mlx.utils import tree_map
        net.update(tree_map(lambda a: a.astype(mx.float16), net.parameters()))
    mx.eval(net.parameters()); return net, cfg.get("band", 64)


_NET_STATE = ("_q", "_SA", "_SB", "_hXh", "_hXl", "_hacc")             # per-step tensors the MX net keeps between calls


ORDERS = ("row", "checker")


def lockstep(net, band, photos, mode, st=None, order="row"):
    for r in _lockstep_gen(net, band, photos, mode, st, order=order): pass
    return r


def _lockstep_gen(net, band, photos, mode, st=None, sid0=0, lazy=False, order="row"):
    """Generator form of lockstep. With lazy=True (decode, MLX-resident integer net with freqs_mx) it yields while the
    GPU computes each frequency table, so a driver can interleave several photo groups (pipelined_decode); sid0 offsets
    the stream ids so a group of consecutive photos addresses its own streams in the chunk's shared decoder state.
    order "row": each step decodes whole block rows. order "checker" (CHECKERBOARD, a checkerboard model): each row in
    two steps, pass 1 = the even columns (trunk context as "row", L and R zero), pass 2 = the odd columns, whose trunk
    also sees L = (r, c-1) and R = (r, c+1), complete pass-1 blocks. DC predictor: pass 1 MED on (r, c-2), A,
    (r-1, c-2) rebuilt left to right; pass 2 the usual MED. Symbols of a stream: row by row, pass 1 then pass 2."""
    checker = order == "checker"
    if order not in ORDERS: raise ValueError(f"unknown decode order {order!r}")
    if checker != bool(getattr(net, "checker", False)):
        raise ValueError(f"decode order {order!r} needs a {'checkerboard' if checker else 'row-parallel'} model")
    if checker and not getattr(net, "is_int", False) or checker and lazy:
        raise NotImplementedError("the checkerboard order runs on the integer numpy reference (or the C core)")
    dec = [[np.zeros((h, w, 64), np.int16) for h, w in p["shapes"]] for p in photos]
    dcg = [[np.zeros((h, w), np.int64) for h, w in p["shapes"]] for p in photos]
    if mode == "enc":
        tdc = [[g[..., 0].astype(np.int64) for g in p["grids"]] for p in photos]
    sid = {}
    for pi, p in enumerate(photos):
        for ci, (h, w) in enumerate(p["shapes"]):
            for b in range(-(-h // band)): sid[(pi, ci, b)] = sid0 + len(sid)
    RAW = [[] for _ in sid]
    if mode == "enc":
        SA = StreamSet(len(sid), 1 << 16); SB = StreamSet(len(sid), 1 << 12)
    for ci in range(max(len(p["shapes"]) for p in photos)):
        for k, par in [(k, par) for k in range(band) for par in ((0, 1) if checker else (None,))]:
            items = []; ctxs = []; fls = []; qs = []; qas = []; Rs = []; fRs = []; colss = {}
            for pi, p in enumerate(photos):                        # one contexts call per photo for all its active rows
                if ci >= len(p["shapes"]): continue
                h, w = p["shapes"][ci]; bs = [b for b in range(-(-h // band)) if b * band + k < h]
                cols = np.arange(w) if par is None else np.arange(par, w, 2)   # this step's columns of each row
                if not bs or not len(cols): continue
                colss[pi] = cols; nc = len(cols)
                rows = np.array([b * band + k for b in bs]); rr = np.repeat(rows, nc); cc = np.tile(cols, len(rows))
                ctx, fl, _ = C.contexts(dec[pi], ci, rr, cc, want_dct=False)
                if k == 0: ctx[:, :3] = 0; fl[:, :3] = 0
                if checker:                                         # L (ctx[:, 3]) and R: pass 2 only
                    R = np.zeros((len(rr), 64), np.int16); fR = (cc + 1 < w) & (par == 1)
                    if par == 0: ctx[:, 3] = 0; fl[:, 3] = 0
                    else: R[fR] = dec[pi][ci][rr[fR], cc[fR] + 1]
                    Rs.append(R); fRs.append(fR.astype(np.uint8))
                ctxs.append(ctx); fls.append(fl)
                q = p["qt"][p["qidx"][ci]]; qa = np.stack([p["qt"][p["qidx"][0]], p["qt"][p["qidx"][1] if len(p["shapes"]) > 1 else 0]])
                qs.append(np.broadcast_to(q, (len(rr), 64))); qas.append(np.broadcast_to(qa, (len(rr), 2, 64)))
                for b in bs: items.append((pi, b, b * band + k, nc))
            if not items: continue
            ctx = np.concatenate(ctxs); n = len(ctx)
            counts = np.array([it[3] for it in items]); offs = np.concatenate([[0], np.cumsum(counts)])
            sids = np.array([sid[(pi, ci, b)] for pi, b, r, w in items], np.int64)
            if getattr(net, "is_int", False):
                qm = np.concatenate(qs).astype(np.int64)
                kw = dict(R=np.concatenate(Rs), flR=np.concatenate(fRs)) if checker else {}
                h_tr = net.trunk(ctx, np.concatenate(fls), ci, qm, np.concatenate(qas).astype(np.int64), **kw)
                if lazy: S = {a: getattr(net, a) for a in _NET_STATE if hasattr(net, a)}
            else:
                qm = mx.array(np.concatenate(qs).astype(np.float32))
                h_tr = net.trunk(F.trunk_features(mx.array(ctx), mx.array(np.concatenate(fls)), mx.array(np.full(n, ci, np.int32)), qm,
                                                 mx.array(np.concatenate(qas).astype(np.float32))))
            cur = np.zeros((n, 64), np.int16)
            for g in range(C.NG):
                pos = F.POS[g]; npos = len(pos)
                if lazy:
                    for a, v in S.items(): setattr(net, a, v)
                    z = net.head_hidden(h_tr, cur, qm, g); f1m = net.freqs_mx(net.stage1(z, g)); mx.async_eval(f1m)
                    yield
                else:
                    f1, tail_fn = step_tables(net, h_tr, cur, qm, g)
                starts = (offs[:-1] * npos).astype(np.int64); cnts = (counts * npos).astype(np.int64)
                if mode == "enc":
                    if g == 0:
                        tv = np.concatenate([_dc_resid_row(tdc[pi][ci], r, band) if par is None else _dc_resid_cb(tdc[pi][ci], r, band, par)
                                             for pi, b, r, w in items])[:, None]
                    elif par is None:
                        tv = np.concatenate([photos[pi]["grids"][ci][r][:, pos].astype(np.int64) for pi, b, r, w in items])
                    else:
                        tv = np.concatenate([photos[pi]["grids"][ci][r][colss[pi]][:, pos].astype(np.int64) for pi, b, r, w in items])
                    flat = tv.ravel(); cls, _ = C.classes(flat); slot = INV[cls]
                    s1 = np.minimum(slot, K1); cu, fr = _pick(f1, s1)
                    tail = np.where(slot >= K1)[0]
                    if len(tail):
                        ft = tail_fn(tail); tcu, tfr = _pick(ft, slot[tail] - K1)
                    SA.add(starts, cnts, sids, cu, fr)
                    if len(tail):
                        tst = np.searchsorted(tail, starts).astype(np.int64); tcn = (np.searchsorted(tail, starts + cnts) - tst).astype(np.int64)
                        SB.add(tst, tcn, sids, tcu, tfr)
                    big = np.where(np.abs(flat) >= 32)[0]
                    if len(big):
                        owner = np.searchsorted(starts + cnts, big, side="right")
                        for i, o in zip(big, owner): RAW[sids[o]].extend(extra_bits(flat[i]))
                    vals = flat
                else:
                    if lazy: f1n = np.array(f1m)
                    else: f1n = f1.astype(np.uint16) if isinstance(f1, np.ndarray) else np.array(f1.astype(mx.uint16))
                    s1 = np.zeros(n * npos, np.int64)
                    _rc_decode_ranges(starts, cnts, sids, f1n, st["Ac"], st["Ar"], st["Ap"], st["Ad"], st["Ao"], s1)
                    tail = np.where(s1 == K1)[0]; slot = s1.copy()
                    if len(tail):
                        if lazy:
                            ftm = net.freqs_mx(net.tail_rows(z, tail, g)); mx.async_eval(ftm)
                            yield
                            ftn = np.array(ftm)
                        else:
                            tf_ = tail_fn(tail); ftn = tf_.astype(np.uint16) if isinstance(tf_, np.ndarray) else np.array(tf_.astype(mx.uint16))
                        tstarts = np.searchsorted(tail, starts).astype(np.int64); tcnts = (np.searchsorted(tail, starts + cnts) - tstarts).astype(np.int64)
                        s2 = np.zeros(len(tail), np.int64)
                        _rc_decode_ranges(tstarts, tcnts, sids, ftn, st["Bc"], st["Br"], st["Bp"], st["Bd"], st["Bo"], s2)
                        slot[tail] = K1 + s2
                    vals = np.zeros(n * npos, np.int64)
                    _values(starts, cnts, sids, slot, st["raw"], st["raw_off"], st["raw_pos"], C.EDGES.astype(np.int64), C.NX, C.NB, PERM_NB, vals)
                vals = vals.reshape(n, npos)
                if g == 0 and par is not None:
                    for j, (pi, b, r, w) in enumerate(items):
                        cols = colss[pi]
                        if mode == "enc":
                            dcg[pi][ci][r, cols] = tdc[pi][ci][r, cols]
                        else:
                            _dc_rebuild_cb(dcg[pi][ci], vals[offs[j]:offs[j + 1], 0], r, band, par)
                        dec[pi][ci][r, cols, 0] = dcg[pi][ci][r, cols]; cur[offs[j]:offs[j + 1], 0] = dcg[pi][ci][r, cols]
                elif g == 0:
                    for j, (pi, b, r, w) in enumerate(items):
                        if mode == "enc":
                            dcg[pi][ci][r] = tdc[pi][ci][r]
                        else:
                            _dc_rebuild_row(dcg[pi][ci], vals[offs[j]:offs[j + 1], 0], r, band)
                        dec[pi][ci][r, :, 0] = dcg[pi][ci][r]; cur[offs[j]:offs[j + 1], 0] = dcg[pi][ci][r]
                else:
                    v16 = vals.astype(np.int16)
                    for j, (pi, b, r, w) in enumerate(items):
                        if par is None: dec[pi][ci][r][:, pos] = v16[offs[j]:offs[j + 1]]
                        else: dec[pi][ci][r][np.ix_(colss[pi], pos)] = v16[offs[j]:offs[j + 1]]
                    cur[:, pos] = v16
    if mode == "enc":
        yield SA.finish(), SB.finish(), RAW, sid; return
    yield dec


def pipelined_decode(net, band, photos, st, groups=2, order="row"):
    """lockstep decode of `groups` consecutive photo groups interleaved round-robin: while the GPU computes one group's
    table, the CPU range-decodes another's. Exact: the integer net gives the same tables at any batch shape."""
    if groups < 2 or len(photos) < 2 or getattr(net, "freqs_mx", None) is None or order != "row":
        return lockstep(net, band, photos, "dec", st, order=order)
    nstr = [sum(-(-h // band) for h, w in p["shapes"]) for p in photos]; size = [sum(h * w for h, w in p["shapes"]) for p in photos]
    cut = np.searchsorted(np.cumsum(size), np.sum(size) * np.arange(1, groups) / groups)
    bounds = sorted(set([0] + [int(min(max(c, 1), len(photos) - 1)) for c in cut] + [len(photos)]))
    gens = [_lockstep_gen(net, band, photos[a:b], "dec", st, sid0=sum(nstr[:a]), lazy=True) for a, b in zip(bounds, bounds[1:])]
    res = [None] * len(gens); live = list(range(len(gens)))
    while live:
        for i in list(live):
            r = next(gens[i], None)
            if r is not None: res[i] = r; live.remove(i)
    return [g for r in res for g in r]


def _rc_bytes(cums, freqs):
    out = np.zeros(len(cums) * 4 + 64, np.uint8); n = _rc_encode(cums.astype(np.int64), freqs.astype(np.int64), out)
    return out[:n].tobytes()


def _pack_pieces(pieces):
    return struct.pack(">I", len(pieces)) + b"".join(struct.pack(">I", len(x)) for x in pieces) + b"".join(pieces)


def _unpack_pieces(mt):
    n = struct.unpack(">I", mt[:4])[0]; lens = struct.unpack(">" + "I" * n, mt[4:4 + 4 * n]); p = 4 + 4 * n; out = []
    for l in lens: out.append(mt[p:p + l]); p += l
    return out


def prepare(path):
    """-> (kind, grids int16 list, meta bytes) or (None, reason). kind 'B' baseline, 'P' progressive"""
    import jpegprog as JP
    b = open(path, "rb").read(); info = JC.parse(b)
    if JC.supported(info):
        grids, pos, bad = JC.decode_scan(b, info)
        if pos != info["scan_end"] or bad or JC.encode_scan(info, grids) != b[info["scan_start"]: info["scan_end"]]:
            return None, "baseline re-encode mismatch"
        head, tail = b[: info["scan_start"]], b[info["scan_end"]:]
        qt, qidx = setup(info, head)
        return ("B", [g.astype(np.int16) for g in grids], qt, qidx, struct.pack(">I", len(head)) + head + tail), None
    pinfo = JP.parse_prog(b)
    if pinfo.get("sof") == 0xC2:
        G = JP.full_grids(path, b, pinfo)
        scans = JP.encode_scans(pinfo, G)
        if b"".join(p + x for p, x in zip(pinfo["pieces"], scans + [b""])) != b:
            return None, "progressive re-encode mismatch"
        qt, qidx = setup(pinfo, pinfo["pieces"][0])
        grids = [G[c["id"]].astype(np.int16) for c in pinfo["comps"]]
        return ("P", grids, qt, qidx, _pack_pieces(pinfo["pieces"])), None
    return None, "unsupported JPEG type"


def encode_chunk(paths, net, band):
    photos, metas, names, kinds, skipped = [], [], [], [], []
    for p in paths:
        r, why = prepare(p)
        if r is None: skipped.append(p.name); continue
        kind, grids, qt, qidx, meta = r
        if np.abs(np.concatenate([g.reshape(-1) for g in grids])).max() > 32767: skipped.append(p.name); continue
        photos.append(dict(shapes=[g.shape[:2] for g in grids], qt=qt, qidx=qidx, grids=grids))
        metas.append(lzma.compress(meta, preset=9 | lzma.PRESET_EXTREME)); names.append(p.name); kinds.append(kind)
    order = "checker" if getattr(net, "checker", False) else "row"       # the model decides the decode order
    A, B, RAWS, sid = lockstep(net, band, photos, "enc", order=order)
    R = []
    for raw in RAWS:
        bits = [((val >> k) & 1) for val, nb in raw for k in range(nb - 1, -1, -1)]
        R.append(np.packbits(np.array(bits, np.uint8)).tobytes() if bits else b"")
    index = dict(names=names, kinds=kinds, band=band, n=len(A), a=[len(x) for x in A], b=[len(x) for x in B], r=[len(x) for x in R], m=[len(x) for x in metas])
    if order != "row": index.update(v=3, order=order)                  # v3: the decode order field (older readers refuse)
    ib = json.dumps(index).encode()
    blob = b"NJF2" + struct.pack(">I", len(ib)) + ib + b"".join(metas) + b"".join(A) + b"".join(B) + b"".join(R)
    attr = {n: len(m) for n, m in zip(names, metas)}
    for (pi, ci, bb), s in sid.items(): attr[names[pi]] += len(A[s]) + len(B[s]) + len(R[s])
    return blob, dict(index_bytes=len(ib) + 8, per_photo=attr, skipped=skipped)


PIPE = int(__import__("os").environ.get("NJF_PIPE", "4"))       # photo groups interleaved by the GPU decoder


def _streams(parts):
    data = np.concatenate([np.frombuffer(x, np.uint8) for x in parts] + [np.zeros(16, np.uint8)]).astype(np.int64)
    off = np.concatenate([[0], np.cumsum([len(x) for x in parts])[:-1]]).astype(np.int64)
    ns = len(parts); code = np.zeros(ns, np.int64)
    for s in range(ns):
        c = 0
        for k in range(5): c = (c << 8) | int(data[off[s] + k])
        code[s] = c
    return data, off, code, np.full(ns, 0xFFFFFFFF, np.int64), np.full(ns, 5, np.int64)


def decode_chunk(blob, net, band):
    assert blob[:4] == b"NJF2"; L = struct.unpack(">I", blob[4:8])[0]; idx = json.loads(blob[8:8 + L]); p = 8 + L
    if idx.get("v", 1) > 3: raise ValueError("NJF2 chunk written by a newer tabcodec")
    order = idx.get("order", "row")
    if order not in ORDERS: raise ValueError(f"NJF2 chunk: unknown decode order {order!r}")
    if (order == "checker") != bool(getattr(net, "checker", False)):
        raise ValueError(f"this chunk uses the {order!r} decode order; the model given is {'checkerboard' if getattr(net, 'checker', False) else 'row-parallel'}")
    if any(idx.get("side", [])): raise NotImplementedError("side information (v2) needs a conditioned model")
    take = lambda lens: [blob[q0:q0 + l] for q0, l in zip(np.cumsum([0] + lens[:-1]) + p, lens)]
    metas = [lzma.decompress(x) for x in take(idx["m"])]; p += sum(idx["m"])
    A = take(idx["a"]); p += sum(idx["a"]); B = take(idx["b"]); p += sum(idx["b"]); R = take(idx["r"])
    import jpegprog as JP
    photos, heads = [], []
    for mt, kind in zip(metas, idx.get("kinds", ["B"] * len(metas))):
        if kind == "B":
            hl = struct.unpack(">I", mt[:4])[0]; head = mt[4:4 + hl]; tail = mt[4 + hl:]
            info = JC.parse(head + b"\xff\xd9"); qt, qidx = setup(info, head); lay, _, _, _ = JC.layout(info)
            photos.append(dict(shapes=[(l[2], l[3]) for l in lay], qt=qt, qidx=qidx)); heads.append(("B", head, tail, info))
        else:
            pieces = _unpack_pieces(mt); pinfo = JP.parse_prog(b"".join(pieces))
            qt, qidx = setup(pinfo, pieces[0]); lay, _, _ = JP.comp_layout(pinfo)
            photos.append(dict(shapes=[(lay[c["id"]]["ph"], lay[c["id"]]["pw"]) for c in pinfo["comps"]], qt=qt, qidx=qidx))
            heads.append(("P", pieces, None, pinfo))
    Ad, Ao, Ac, Ar, Ap = _streams(A); Bd, Bo, Bc, Br, Bp = _streams(B)
    raw = np.concatenate([np.unpackbits(np.frombuffer(x, np.uint8)) for x in R] + [np.zeros(8, np.uint8)]).astype(np.int64)
    raw_off = np.concatenate([[0], np.cumsum([len(x) * 8 for x in R])[:-1]]).astype(np.int64)
    st = dict(Ad=Ad, Ao=Ao, Ac=Ac, Ar=Ar, Ap=Ap, Bd=Bd, Bo=Bo, Bc=Bc, Br=Br, Bp=Bp, raw=raw, raw_off=raw_off, raw_pos=np.zeros(len(R), np.int64))
    grids = pipelined_decode(net, band, photos, st, PIPE, order=order)
    out = {}
    for name, (kind, head, tail, info), g in zip(idx["names"], heads, grids):
        if kind == "B":
            out[name] = head + JC.encode_scan(info, [x.astype(np.int64) for x in g]) + tail
        else:
            G = {c["id"]: x.astype(np.int64) for c, x in zip(info["comps"], g)}
            scans = JP.encode_scans(info, G)
            out[name] = b"".join(p + x for p, x in zip(head, scans + [b""]))
    return out
