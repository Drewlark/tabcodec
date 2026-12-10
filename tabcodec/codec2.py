"""Step (2): a real encoder/decoder for the neural coefficient model, with byte-exact JPEG reconstruction.

Container (per photo): magic 'NJC1' | u32 len + xz(non-scan bytes: everything before the scan + everything after it)
| u32 len + range-coded class stream | raw-bit stream (in-bucket offsets and escape payloads, MSB first).
Decode order (shared by encoder and decoder): component Y, Cb, Cr; within a component, wavefronts t = c + 2r (all blocks
on a wave are independent given earlier waves), within a wave group 0..4, within a group block order (by r), then
zigzag position. The ENCODER runs the same loop on a 'decoded so far' copy, so the model sees bit-identical inputs.
Probabilities: logits (fp32, same batch shapes on both sides) rounded to 1/256, float64 softmax, 16-bit frequency
table with every class >= 1.
Only baseline sequential files (jpegcodec.supported); others are left to JXL (the pre-registered fallback).
"""
import hashlib, json, lzma, struct, sys, time
from pathlib import Path

try:                                                              # MLX is optional: the integer net's numpy path,
    import mlx.core as mx                                         # the archival decoder, runs on any machine
except ImportError:
    mx = None
import numpy as np
from numba import njit

import common as C
import jpegcodec as JC
try:
    import model as M
except ImportError:
    M = None

TOT_BITS = 16; TOT = 1 << TOT_BITS


# ---------------------------------------------------------------- range coder (LZMA-style, multi-symbol)
@njit(cache=True)
def _rc_encode(cums, freqs, out):
    low = np.uint64(0); rng = np.uint64(0xFFFFFFFF); cache = np.uint64(0); csize = 1; n = 0
    for i in range(len(cums)):
        r = rng >> np.uint64(TOT_BITS)
        low += r * np.uint64(cums[i]); rng = r * np.uint64(freqs[i])
        while rng < np.uint64(1 << 24):
            # shift low
            if low < np.uint64(0xFF000000) or low >= np.uint64(1 << 32):
                carry = low >> np.uint64(32); temp = cache
                while True:
                    out[n] = np.uint8((temp + carry) & np.uint64(0xFF)); n += 1; temp = np.uint64(0xFF)
                    csize -= 1
                    if csize == 0: break
                cache = (low >> np.uint64(24)) & np.uint64(0xFF)
            csize += 1
            low = (low & np.uint64(0x00FFFFFF)) << np.uint64(8)
            rng <<= np.uint64(8)
    for _ in range(5):
        if low < np.uint64(0xFF000000) or low >= np.uint64(1 << 32):
            carry = low >> np.uint64(32); temp = cache
            while True:
                out[n] = np.uint8((temp + carry) & np.uint64(0xFF)); n += 1; temp = np.uint64(0xFF)
                csize -= 1
                if csize == 0: break
            cache = (low >> np.uint64(24)) & np.uint64(0xFF)
        csize += 1
        low = (low & np.uint64(0x00FFFFFF)) << np.uint64(8)
    return n


@njit(cache=True)
def _rc_decode(state, data, freq_tab, out_sym):
    """state = [code, range, pos]; freq_tab (n, NC) int64; decodes n symbols into out_sym"""
    code = np.uint64(state[0]); rng = np.uint64(state[1]); pos = state[2]
    for i in range(freq_tab.shape[0]):
        r = rng >> np.uint64(TOT_BITS)
        v = code // r
        if v >= np.uint64(TOT): v = np.uint64(TOT - 1)
        cum = 0; s = 0
        while cum + freq_tab[i, s] <= v:
            cum += freq_tab[i, s]; s += 1
        out_sym[i] = s
        code -= r * np.uint64(cum); rng = r * np.uint64(freq_tab[i, s])
        while rng < np.uint64(1 << 24):
            b = data[pos] if pos < len(data) else 0
            code = ((code << np.uint64(8)) | np.uint64(b)) & np.uint64(0xFFFFFFFFFFFFFFFF); pos += 1
            rng <<= np.uint64(8)
    state[0] = np.int64(code); state[1] = np.int64(rng); state[2] = pos


def freq_tables(logits):
    """(n, NC) fp32 logits -> (n, NC) int64 frequencies summing to TOT, each >= 1 (deterministic)"""
    lg = np.round(logits.astype(np.float64) * 256.0) / 256.0
    lg -= lg.max(1, keepdims=True); p = np.exp(lg); p /= p.sum(1, keepdims=True)
    f = 1 + np.floor(p * (TOT - C.NC)).astype(np.int64)
    f[np.arange(len(f)), f.argmax(1)] += TOT - f.sum(1)
    return f


# ---------------------------------------------------------------- class <-> value
def value_of(cls, bits_reader):
    """inverse of common.classes for one array of classes; bits_reader(nbits) -> int"""
    cls = np.asarray(cls, np.int64); out = cls - 31
    for i in np.where(cls >= C.NX)[0]:                          # only buckets / escapes carry raw bits
        c = int(cls[i])
        if c < C.NX + 2 * C.NB:
            b = (c - C.NX) // 2; neg = (c - C.NX) % 2; lo = int(C.EDGES[b]); w = int(C.EDGES[b + 1] - C.EDGES[b])
            off = bits_reader(int(np.log2(w))); out[i] = -(lo + off) if neg else lo + off
        else:
            neg = c - (C.NX + 2 * C.NB)
            z = 0
            while bits_reader(1) == 0: z += 1                  # Exp-Golomb(0) of x = |v| - 2048
            x = ((1 << z) | bits_reader(z)) - 1 if z else 0
            out[i] = -(2048 + x) if neg else 2048 + x
    return out


def extra_bits_of(v):
    """the raw bits (list of (value, nbits)) that accompany value v"""
    a = abs(int(v))
    if a < 32: return []
    if a < 2048:
        b = int(np.searchsorted(C.EDGES, a, side="right") - 1); w = int(C.EDGES[b + 1] - C.EDGES[b])
        return [(a - int(C.EDGES[b]), int(np.log2(w)))]
    x = a - 2048 + 1; z = x.bit_length() - 1
    return [(0, z), (1, 1), (x - (1 << z), z)] if z else [(1, 1)]


class BitWriter:
    def __init__(self): self.bits = []
    def put(self, val, n):
        for k in range(n - 1, -1, -1): self.bits.append((val >> k) & 1)
    def bytes(self):
        b = np.packbits(np.array(self.bits, np.uint8)) if self.bits else np.zeros(0, np.uint8); return b.tobytes()


class BitReader:
    def __init__(self, data): self.bits = np.unpackbits(np.frombuffer(data, np.uint8)); self.p = 0
    def __call__(self, n):
        v = 0
        for _ in range(n): v = (v << 1) | int(self.bits[self.p]); self.p += 1
        return v


# ---------------------------------------------------------------- shared decode-order loop
def waves(H, W):
    for t in range(W + 2 * (H - 1)):
        r0 = max(0, -(-(t - (W - 1)) // 2)); r1 = min(H - 1, t // 2)
        if r0 > r1: continue
        r = np.arange(r0, r1 + 1); yield r, t - 2 * r


def run(net, shapes, qt, qidx, true_grids=None, sym_source=None):
    """Walks the decode order. Encode mode (true_grids given): returns (cums, freqs, raw BitWriter, model bits).
    Decode mode (sym_source = (state, data, BitReader)): returns the decoded grids."""
    dec = [np.zeros((h, w, 64), np.int16) for h, w in shapes]
    qa = np.stack([qt[qidx[0]], qt[qidx[1] if len(shapes) > 1 else 0]]).astype(np.float32)
    cums, freqs, ideal = [], [], 0.0
    raw = BitWriter() if true_grids is not None else None
    for ci, (H, W) in enumerate(shapes):
        q = qt[qidx[ci]]
        for r, c in waves(H, W):
            n = len(r)
            for g in range(C.NG):
                ctx, fl, dct = C.contexts(dec, ci, r, c)
                f = M.features(mx.array(ctx), mx.array(fl), mx.array(np.full(n, ci, np.int32)), mx.array(np.repeat(q[None], n, 0)),
                               mx.array(np.repeat(qa[None], n, 0)), mx.array(np.full(n, g, np.int32)))
                pos = np.where(C.GROUP == g)[0]
                lg = np.array(net(f))[:, pos, :].reshape(-1, C.NC)          # (n * len(pos), NC), block-major
                ft = freq_tables(lg)
                pred = C.med_pred(dec[ci][..., 0].astype(np.int64), r, c) if g == 0 else None
                if true_grids is not None:
                    tv = true_grids[ci][r, c][:, pos].astype(np.int64)      # (n, len(pos))
                    if g == 0: tv = tv - pred[:, None]
                    cls, _ = C.classes(tv.ravel())
                    cs = np.cumsum(ft, 1) - ft
                    cums.append(cs[np.arange(len(cls)), cls]); freqs.append(ft[np.arange(len(cls)), cls])
                    ideal += float(-np.log2(ft[np.arange(len(cls)), cls] / TOT).sum())
                    flat = tv.ravel()
                    for v in flat[np.abs(flat) >= 32]:
                        for val, nb in extra_bits_of(v): raw.put(val, nb)
                    vals = tv
                else:
                    state, data, br = sym_source
                    sym = np.zeros(len(ft), np.int64); _rc_decode(state, data, ft, sym)
                    vals = value_of(sym, br).reshape(n, len(pos))
                if g == 0: vals = vals + pred[:, None]
                blk = dec[ci][r, c]; blk[:, pos] = vals; dec[ci][r, c] = blk
    if true_grids is not None:
        return np.concatenate(cums), np.concatenate(freqs), raw, ideal
    return dec


def parse_dqt(header):
    """quant tables (zigzag order, as stored) from the raw non-scan bytes"""
    qt = {}; i = 2; b = header
    while i < len(b) - 1:
        if b[i] != 0xFF: break
        m = b[i + 1]
        if m == 0xDA: break
        L = struct.unpack(">H", b[i + 2:i + 4])[0]
        if m == 0xDB:
            j = i + 4
            while j < i + 2 + L:
                pq, tq = b[j] >> 4, b[j] & 15; n = 64 * (2 if pq else 1)
                arr = np.frombuffer(b[j + 1:j + 1 + n], ">u2" if pq else np.uint8).astype(np.float32); qt[tq] = arr; j += 1 + n
        i += 2 + L
    return qt


def setup(info, header):
    dq = parse_dqt(header)
    comps = info["comps"]; tq = [c["tq"] for c in comps]
    qt = np.stack([dq[t] for t in sorted(set(tq))]); order = sorted(set(tq)); qidx = [order.index(t) for t in tq]
    return qt, qidx


def encode_file(path, net):
    b = open(path, "rb").read(); info = JC.parse(b)
    if not JC.supported(info): return None, "unsupported"
    grids, pos, bad = JC.decode_scan(b, info)
    if pos != info["scan_end"] or bad: return None, "nonstandard scan"
    head = b[: info["scan_start"]]; tail = b[info["scan_end"]:]
    if JC.encode_scan(info, grids) != b[info["scan_start"]: info["scan_end"]]: return None, "re-encode mismatch"
    qt, qidx = setup(info, head)
    grids16 = [g.astype(np.int16) for g in grids]
    cums, freqs, raw, ideal = run(net, [g.shape[:2] for g in grids16], qt, qidx, true_grids=grids16)
    out = np.zeros(len(cums) * 4 + 64, np.uint8); n = _rc_encode(cums.astype(np.int64), freqs.astype(np.int64), out)
    meta = lzma.compress(struct.pack(">I", len(head)) + head + tail, preset=9 | lzma.PRESET_EXTREME)
    rawb = raw.bytes()
    blob = b"NJC1" + struct.pack(">I", len(meta)) + meta + struct.pack(">I", n) + out[:n].tobytes() + struct.pack(">I", len(raw.bits)) + rawb
    return blob, dict(bytes=len(blob), meta=len(meta), rc=int(n), raw=len(rawb), ideal_bits=ideal)


def decode_blob(blob, net):
    assert blob[:4] == b"NJC1"; p = 4
    L = struct.unpack(">I", blob[p:p + 4])[0]; p += 4; mt = lzma.decompress(blob[p:p + L]); p += L
    hl = struct.unpack(">I", mt[:4])[0]; head = mt[4:4 + hl]; tail = mt[4 + hl:]
    n = struct.unpack(">I", blob[p:p + 4])[0]; p += 4; rc = np.frombuffer(blob[p:p + n], np.uint8).astype(np.int64); p += n
    nraw = struct.unpack(">I", blob[p:p + 4])[0]; p += 4; br = BitReader(blob[p:])
    info = JC.parse(head + b"\xff\xd9")                           # header parse only (scan bytes absent)
    qt, qidx = setup(info, head)
    lay, my, mx_, inter = JC.layout(info)
    shapes = [(l[2], l[3]) for l in lay]
    state = np.zeros(3, np.int64); code = 0
    for k in range(5): code = (code << 8) | int(rc[k])
    state[0] = code; state[1] = 0xFFFFFFFF; state[2] = 5
    grids = run(net, shapes, qt, qidx, sym_source=(state, rc, br))
    scan = JC.encode_scan(info, [g.astype(np.int64) for g in grids])
    return head + scan + tail


def load_net(ck):
    cfg = json.load(open(Path(ck) / "final.json"))
    net = M.Net(cfg["hidden"], cfg["depth"]); net.load_weights(str(Path(ck) / "best.safetensors")); mx.eval(net.parameters())
    return net
