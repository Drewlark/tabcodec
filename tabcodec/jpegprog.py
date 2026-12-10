"""Byte-exact re-encoding of PROGRESSIVE (SOF2, Huffman) JPEG scans from their final coefficients, after libjpeg's
jcphuff.c: DC first / DC refine / AC first (EOBRUN) / AC refine (EOBRUN + buffered correction bits, MAX_CORR_BITS=1000).

parse_prog(b)  -> frame info + list of scans (params, active Huffman tables, DRI, byte span) + non-scan byte pieces
reencode(b)    -> (ok, detail): coefficients from jpeglib, every scan re-encoded and compared with the original bytes
Grids are per component, padded to the MCU grid for interleaved DC scans (dummy blocks need DC values; AC scans are
non-interleaved and cover only real blocks).
"""
import struct
import numpy as np
from numba import njit

import jpegcodec as JC

ZZ = JC_ZZ = np.array([0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14,
                       21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53,
                       60, 61, 54, 47, 55, 62, 63])


def parse_prog(b):
    """walk all segments; for each SOS record the Huffman tables in force, DRI, scan params and entropy byte span"""
    assert b[:2] == b"\xff\xd8"
    i = 2; dht = {}; dri = 0; info = {"scans": [], "pieces": []}; piece_start = 0
    while i < len(b):
        assert b[i] == 0xFF, f"marker expected at {i}"
        while b[i] == 0xFF: i += 1
        m = b[i]; i += 1
        if m == 0xD9: break
        if m == 0x01 or 0xD0 <= m <= 0xD7: continue
        L = struct.unpack(">H", b[i:i + 2])[0]; seg = b[i + 2:i + L]
        if m in (0xC0, 0xC1, 0xC2):
            info["sof"] = m; P, H, W, nc = struct.unpack(">BHHB", seg[:6])
            info.update(H=H, W=W, comps=[dict(id=seg[6 + 3 * k], h=seg[7 + 3 * k] >> 4, v=seg[7 + 3 * k] & 15, tq=seg[8 + 3 * k]) for k in range(nc)])
        elif m in (0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
            info["sof"] = m
        elif m == 0xC4:
            j = 0
            while j < len(seg):
                tc, th = seg[j] >> 4, seg[j] & 15; counts = list(seg[j + 1:j + 17]); n = sum(counts)
                dht[(tc, th)] = (counts, list(seg[j + 17:j + 17 + n])); j += 17 + n
        elif m == 0xDD:
            dri = struct.unpack(">H", seg[:2])[0]
        elif m == 0xDA:
            ns = seg[0]
            sc = dict(comps=[(seg[1 + 2 * k], seg[2 + 2 * k] >> 4, seg[2 + 2 * k] & 15) for k in range(ns)],
                      Ss=seg[1 + 2 * ns], Se=seg[2 + 2 * ns], Ah=seg[3 + 2 * ns] >> 4, Al=seg[3 + 2 * ns] & 15, dri=dri,
                      dht={k: v for k, v in dht.items()})
            start = i + L; j = start
            while True:
                j = b.index(b"\xff", j)
                if b[j + 1] == 0x00 or 0xD0 <= b[j + 1] <= 0xD7: j += 2; continue
                break
            sc["start"], sc["end"] = start, j
            info["pieces"].append(b[piece_start:start]); piece_start = j
            info["scans"].append(sc); i = j; continue
        i += L
    info["pieces"].append(b[piece_start:])
    return info


# ------------------------------------------------------------------ bit writer with byte stuffing (shared)
@njit(cache=True)
def _put(buf, st, code, length):
    """st = [n, acc, nb]"""
    if length == 0: return
    acc = (st[1] << length) | (code & ((1 << length) - 1)); nb = st[2] + length; n = st[0]
    while nb >= 8:
        nb -= 8; byte = (acc >> nb) & 0xFF; buf[n] = byte; n += 1
        if byte == 0xFF: buf[n] = 0; n += 1
    st[0] = n; st[1] = acc & ((1 << nb) - 1) if nb > 0 else 0; st[2] = nb


@njit(cache=True)
def _flush(buf, st):
    if st[2] > 0: _put(buf, st, (1 << (8 - st[2])) - 1, 8 - st[2])


@njit(cache=True)
def _bitlen(x):
    n = 0
    while x > 0: n += 1; x >>= 1
    return n


@njit(cache=True)
def _emit_eobrun(buf, st, eob, aco, ale, corr, nbe):
    """eob = [EOBRUN]; corr = buffered correction bits; nbe = [BE]"""
    if eob[0] > 0:
        temp = eob[0]; nbits = _bitlen(temp) - 1
        _put(buf, st, aco[nbits << 4], ale[nbits << 4])
        if nbits: _put(buf, st, eob[0], nbits)
        eob[0] = 0
        for t in range(nbe[0]): _put(buf, st, corr[t], 1)
        nbe[0] = 0


@njit(cache=True)
def _scan_dc(coef, rows, cols, hs, vs, offs, nmy, nmx, inter, Ah, Al, dco, dle, dri, buf):
    st = np.zeros(3, np.int64); ncomp = len(hs); last = np.zeros(ncomp, np.int64); rst = 0
    total = nmy * nmx
    for mcu in range(total):
        if dri > 0 and mcu > 0 and mcu % dri == 0:
            _flush(buf, st); buf[st[0]] = 0xFF; buf[st[0] + 1] = 0xD0 + (rst & 7); st[0] += 2; rst += 1
            for k in range(ncomp): last[k] = 0
        my = mcu // nmx; mx = mcu % nmx
        for k in range(ncomp):
            for by in range(vs[k] if inter else 1):
                for bx in range(hs[k] if inter else 1):
                    r = my * vs[k] + by if inter else my; c = mx * hs[k] + bx if inter else mx
                    v = coef[offs[k] + (r * cols[k] + c) * 64]
                    if Ah == 0:
                        t = v >> Al                       # arithmetic shift (IRIGHT_SHIFT)
                        d = t - last[k]; last[k] = t
                        a = -d if d < 0 else d; s = _bitlen(a)
                        _put(buf, st, dco[k, s], dle[k, s])
                        if s: _put(buf, st, d if d >= 0 else d - 1, s)
                    else:
                        _put(buf, st, (v >> Al) & 1, 1)
    _flush(buf, st)
    return st[0]


@njit(cache=True)
def _scan_ac(coef, rows, cols, off, Ss, Se, Ah, Al, aco, ale, dri, buf):
    """non-interleaved AC scan of one component over its real blocks (rows x cols), libjpeg jcphuff logic"""
    st = np.zeros(3, np.int64); eob = np.zeros(1, np.int64); nbe = np.zeros(1, np.int64)
    corr = np.zeros(1100, np.int64); rst = 0; total = rows * cols; absv = np.zeros(64, np.int64)
    blkcorr = np.zeros(64, np.int64)
    for blk in range(total):
        if dri > 0 and blk > 0 and blk % dri == 0:
            _emit_eobrun(buf, st, eob, aco, ale, corr, nbe)
            _flush(buf, st); buf[st[0]] = 0xFF; buf[st[0] + 1] = 0xD0 + (rst & 7); st[0] += 2; rst += 1
        base = off + blk * 64
        if Ah == 0:                                                     # AC first
            r = 0
            for k in range(Ss, Se + 1):
                temp = coef[base + k]
                if temp == 0:
                    r += 1; continue
                if temp < 0:
                    temp = -temp; temp >>= Al; temp2 = ~temp
                else:
                    temp >>= Al; temp2 = temp
                if temp == 0:
                    r += 1; continue
                if eob[0] > 0: _emit_eobrun(buf, st, eob, aco, ale, corr, nbe)
                while r > 15:
                    _put(buf, st, aco[0xF0], ale[0xF0]); r -= 16
                nbits = _bitlen(temp)
                _put(buf, st, aco[(r << 4) + nbits], ale[(r << 4) + nbits]); _put(buf, st, temp2, nbits); r = 0
            if r > 0:
                eob[0] += 1
                if eob[0] == 0x7FFF: _emit_eobrun(buf, st, eob, aco, ale, corr, nbe)
        else:                                                           # AC refine
            EOB = 0
            for k in range(Ss, Se + 1):
                t = coef[base + k]; t = -t if t < 0 else t; t >>= Al; absv[k] = t
                if t == 1: EOB = k
            r = 0; br = 0
            for k in range(Ss, Se + 1):
                temp = absv[k]
                if temp == 0:
                    r += 1; continue
                while r > 15 and k <= EOB:
                    _emit_eobrun(buf, st, eob, aco, ale, corr, nbe)
                    _put(buf, st, aco[0xF0], ale[0xF0]); r -= 16
                    for t in range(br): _put(buf, st, blkcorr[t], 1)
                    br = 0
                if temp > 1:
                    blkcorr[br] = temp & 1; br += 1; continue
                _emit_eobrun(buf, st, eob, aco, ale, corr, nbe)
                _put(buf, st, aco[(r << 4) + 1], ale[(r << 4) + 1])
                _put(buf, st, 0 if coef[base + k] < 0 else 1, 1)
                for t in range(br): _put(buf, st, blkcorr[t], 1)
                br = 0; r = 0
            if r > 0 or br > 0:
                eob[0] += 1
                for t in range(br): corr[nbe[0] + t] = blkcorr[t]
                nbe[0] += br
                if eob[0] == 0x7FFF or nbe[0] > (1000 - 64 + 1): _emit_eobrun(buf, st, eob, aco, ale, corr, nbe)
    _emit_eobrun(buf, st, eob, aco, ale, corr, nbe)
    _flush(buf, st)
    return st[0]


@njit(cache=True)
def _decode_dc(data, start, end, rows, cols, hs, vs, offs, nmy, nmx, inter, Ah, Al, dmin, dmax, dval, dhv, dri, out):
    """decode one DC scan into out (DC slot of each block, MCU-padded grids): first pass sets value << Al,
    refinement ORs in bit Al. Mirrors _scan_dc. Returns the end position (or < 0 on error)."""
    pos = start; acc = 0; nbits = 0; ncomp = len(hs); last = np.zeros(ncomp, np.int64)
    total = nmy * nmx
    for mcu in range(total):
        if dri > 0 and mcu > 0 and mcu % dri == 0:
            acc = 0; nbits = 0
            if data[pos] == 0xFF and 0xD0 <= data[pos + 1] <= 0xD7: pos += 2
            else: return -1
            for k in range(ncomp): last[k] = 0
        my = mcu // nmx; mx = mcu % nmx
        for k in range(ncomp):
            for by in range(vs[k] if inter else 1):
                for bx in range(hs[k] if inter else 1):
                    r = my * vs[k] + by if inter else my; c = mx * hs[k] + bx if inter else mx
                    idx = offs[k] + (r * cols[k] + c) * 64
                    if Ah == 0:
                        code = 0; l = 0; s = -1
                        while l < 16:
                            if nbits == 0:
                                byte = data[pos]; pos += 1
                                if byte == 0xFF:
                                    if data[pos] == 0: pos += 1
                                    else: return -2
                                acc = (acc << 8) | byte; nbits = 8
                            nbits -= 1; code = (code << 1) | ((acc >> nbits) & 1); l += 1
                            if code <= dmax[k, l]:
                                s = dhv[k, dval[k, l] + code - dmin[k, l]]; break
                        if s < 0: return -3
                        v = 0
                        for _ in range(s):
                            if nbits == 0:
                                byte = data[pos]; pos += 1
                                if byte == 0xFF:
                                    if data[pos] == 0: pos += 1
                                    else: return -2
                                acc = (acc << 8) | byte; nbits = 8
                            nbits -= 1; v = (v << 1) | ((acc >> nbits) & 1)
                        if s > 0 and v < (1 << (s - 1)): v = v - (1 << s) + 1
                        last[k] += v; out[idx] = last[k] << Al
                    else:
                        if nbits == 0:
                            byte = data[pos]; pos += 1
                            if byte == 0xFF:
                                if data[pos] == 0: pos += 1
                                else: return -2
                            acc = (acc << 8) | byte; nbits = 8
                        nbits -= 1; bit = (acc >> nbits) & 1
                        out[idx] |= bit << Al
    return pos


def padded_dc(b, info):
    """DC values of every block of the MCU-padded grids, decoded from the file's DC scans (first + refinements)"""
    lay, my, mx = comp_layout(info); ids = [c["id"] for c in info["comps"]]
    G = {c: np.zeros((lay[c]["ph"], lay[c]["pw"], 64), np.int64) for c in ids}
    data = np.frombuffer(b + b"\x00" * 8, np.uint8).astype(np.int64)
    for sc in info["scans"]:
        if sc["Ss"] != 0: continue
        sids = [cid for cid, _, _ in sc["comps"]]; inter = len(sids) > 1
        if inter:
            rows = np.array([lay[c]["ph"] for c in sids]); cols = np.array([lay[c]["pw"] for c in sids])
            hs = np.array([lay[c]["h"] for c in sids]); vs = np.array([lay[c]["v"] for c in sids]); nmy, nmx = my, mx
        else:
            c = sids[0]; rows = np.array([lay[c]["bh"]]); cols = np.array([lay[c]["pw"]]); hs = vs = np.array([1]); nmy, nmx = lay[c]["bh"], lay[c]["bw"]
        flat = np.concatenate([G[c].reshape(-1) for c in sids])
        offs = np.concatenate([[0], np.cumsum(np.array([G[c].size for c in sids]))[:-1]]).astype(np.int64)
        if sc["Ah"] == 0:
            T = [JC.canon(*sc["dht"][(0, td)]) for _, td, _ in sc["comps"]]
        else:
            T = [JC.canon([0] * 16, []) for _ in sids]
        st = lambda j: np.stack([t[j] for t in T])
        pos = _decode_dc(data, sc["start"], sc["end"], rows, cols, hs, vs, offs, nmy, nmx, inter, sc["Ah"], sc["Al"],
                         st(2), st(3), st(4), st(5), sc["dri"], flat)
        if pos < 0: raise ValueError(f"DC decode error {pos}")
        o = 0
        for c in sids:
            n = G[c].size; G[c] = flat[o:o + n].reshape(G[c].shape); o += n
    return G


def comp_layout(info):
    Hm = max(c["h"] for c in info["comps"]); Vm = max(c["v"] for c in info["comps"])
    mx = -(-info["W"] // (8 * Hm)); my = -(-info["H"] // (8 * Vm)); out = {}
    for c in info["comps"]:
        bw = -(-(-(-info["W"] * c["h"] // Hm)) // 8); bh = -(-(-(-info["H"] * c["v"] // Vm)) // 8)
        out[c["id"]] = dict(h=c["h"], v=c["v"], bw=bw, bh=bh, pw=mx * c["h"], ph=my * c["v"])
    return out, my, mx


def encode_scans(info, grids):
    """grids: {comp id: (ph, pw, 64) zigzag-ordered int64, MCU padded}; returns list of scan byte strings"""
    lay, my, mx = comp_layout(info); outs = []
    for sc in info["scans"]:
        ids = [cid for cid, _, _ in sc["comps"]]
        big = max(g.size for g in grids.values()) * 2 + 4096
        buf = np.zeros(big, np.uint8)
        if sc["Ss"] == 0:                                               # DC scan (possibly interleaved)
            inter = len(ids) > 1
            if inter:
                rows = np.array([lay[c]["ph"] for c in ids]); cols = np.array([lay[c]["pw"] for c in ids])
                hs = np.array([lay[c]["h"] for c in ids]); vs = np.array([lay[c]["v"] for c in ids]); nmy, nmx = my, mx
                coef = np.concatenate([grids[c].reshape(-1) for c in ids])
                cols_used = cols
            else:
                c = ids[0]; rows = np.array([lay[c]["bh"]]); cols_used = np.array([lay[c]["bw"]]); hs = vs = np.array([1]); nmy, nmx = rows[0], cols_used[0]
                coef = np.ascontiguousarray(grids[c][:rows[0], :cols_used[0]]).reshape(-1)
            offs = np.concatenate([[0], np.cumsum(rows * cols_used * 64)[:-1]]).astype(np.int64)
            T = [JC.canon(*sc["dht"][(0, td)]) for _, td, _ in sc["comps"]] if sc["Ah"] == 0 else [JC.canon([0] * 16, []) for _ in ids]
            dco = np.stack([t[0] for t in T]); dle = np.stack([t[1] for t in T])
            n = _scan_dc(coef, rows, cols_used, hs, vs, offs, nmy, nmx, inter, sc["Ah"], sc["Al"], dco, dle, sc["dri"], buf)
        else:                                                           # AC scan: one component, real blocks only
            c = ids[0]; bh, bw = lay[c]["bh"], lay[c]["bw"]
            coef = np.ascontiguousarray(grids[c][:bh, :bw]).reshape(-1)
            t = JC.canon(*sc["dht"][(1, sc["comps"][0][2])])
            n = _scan_ac(coef, bh, bw, 0, sc["Ss"], sc["Se"], sc["Ah"], sc["Al"], t[0], t[1], sc["dri"], buf)
        outs.append(bytes(buf[:n]))
    return outs


def grids_from_jpeglib(path, info):
    """final coefficients per component (zigzag), padded to the MCU grid (padding blocks from jpeglib if present, else 0)"""
    import jpeglib
    j = jpeglib.read_dct(str(path)); comps = [j.Y] + ([j.Cb, j.Cr] if j.has_chrominance else [])
    lay, my, mx = comp_layout(info); out = {}
    for c, C in zip(info["comps"], comps):
        g = C.reshape(C.shape[0], C.shape[1], 64)[..., ZZ].astype(np.int64)
        L = lay[c["id"]]; G = np.zeros((L["ph"], L["pw"], 64), np.int64)
        G[:min(g.shape[0], L["ph"]), :min(g.shape[1], L["pw"])] = g[:L["ph"], :L["pw"]]
        out[c["id"]] = G
    return out


def full_grids(path, b, info):
    """jpeglib's coefficients for real blocks + the file's own DC values for MCU padding blocks"""
    grids = grids_from_jpeglib(path, info); dc = padded_dc(b, info); lay, _, _ = comp_layout(info)
    for c, G in grids.items():
        L = lay[c]; pad = np.ones((L["ph"], L["pw"]), bool); pad[:L["bh"], :L["bw"]] = False
        G[pad, 0] = dc[c][pad, 0]
    return grids


def reencode(path):
    b = open(path, "rb").read(); info = parse_prog(b)
    if info.get("sof") != 0xC2: return None, "not progressive"
    grids = full_grids(path, b, info)
    scans = encode_scans(info, grids)
    bad = [k for k, (sc, enc) in enumerate(zip(info["scans"], scans)) if enc != b[sc["start"]:sc["end"]]]
    rebuilt = b"".join(p + s for p, s in zip(info["pieces"], scans + [b""]))
    return rebuilt == b, ("ok" if rebuilt == b else f"{len(bad)}/{len(scans)} scans differ: {[(k, info['scans'][k]['Ss'], info['scans'][k]['Se'], info['scans'][k]['Ah'], info['scans'][k]['Al']) for k in bad[:4]]}")
