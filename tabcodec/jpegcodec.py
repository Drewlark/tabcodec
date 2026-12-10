"""Byte-exact baseline (SOF0/SOF1, sequential, Huffman) JPEG scan decode/re-encode, for step (2).

parse(b)            -> frame/scan info, Huffman tables, byte offsets of the entropy-coded segment
decode_scan(info)   -> coefficient grids per component, PADDED to the MCU grid (zigzag order, int32), as the file
                       stores them (interleaved scans include edge padding blocks that libjpeg's arrays trim)
encode_scan(info, grids) -> entropy-coded bytes (stuffing, RSTn markers, 1-bit padding), like libjpeg
roundtrip(path)     -> True if header + re-encoded scan + tail == original bytes
Progressive / arithmetic / multi-scan files are not handled here (the codec falls back to JXL for them).
"""
import struct
import numpy as np
from numba import njit


def parse(b):
    assert b[:2] == b"\xff\xd8"
    i = 2; info = {"dht": {}, "dri": 0, "sof": None}
    while i < len(b):
        assert b[i] == 0xFF, f"marker expected at {i}"
        while b[i] == 0xFF: i += 1
        m = b[i]; i += 1
        if m == 0xD9:
            info["eoi"] = i; break
        if m == 0x01 or 0xD0 <= m <= 0xD7:
            continue
        L = struct.unpack(">H", b[i:i + 2])[0]; seg = b[i + 2:i + L]
        if m in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
            info["sof"] = m; P, H, W, nc = struct.unpack(">BHHB", seg[:6])
            info.update(H=H, W=W, comps=[dict(id=seg[6 + 3 * k], h=seg[7 + 3 * k] >> 4, v=seg[7 + 3 * k] & 15, tq=seg[8 + 3 * k]) for k in range(nc)])
        elif m == 0xC4:
            j = 0
            while j < len(seg):
                tc, th = seg[j] >> 4, seg[j] & 15; counts = list(seg[j + 1:j + 17]); n = sum(counts)
                info["dht"][(tc, th)] = (counts, list(seg[j + 17:j + 17 + n])); j += 17 + n
        elif m == 0xDD:
            info["dri"] = struct.unpack(">H", seg[:2])[0]
        elif m == 0xDA:
            ns = seg[0]
            info["scan"] = dict(comps=[(seg[1 + 2 * k], seg[2 + 2 * k] >> 4, seg[2 + 2 * k] & 15) for k in range(ns)],
                                Ss=seg[1 + 2 * ns], Se=seg[2 + 2 * ns], Ah=seg[3 + 2 * ns] >> 4, Al=seg[3 + 2 * ns] & 15)
            start = i + L; j = start
            while True:                                            # end of entropy-coded data: first non-RST marker
                j = b.index(b"\xff", j)
                if b[j + 1] == 0x00 or 0xD0 <= b[j + 1] <= 0xD7: j += 2; continue
                break
            info["scan_start"], info["scan_end"] = start, j
            info["nscans"] = info.get("nscans", 0) + 1
            i = j; continue
        i += L
    return info


def canon(counts, syms):
    """canonical Huffman: code and length per symbol (256), and decode arrays mincode/maxcode/valptr (17) + huffval"""
    code = 0; k = 0; ehuf = np.zeros(256, np.int64); elen = np.zeros(256, np.int64)
    mincode = np.zeros(17, np.int64); maxcode = np.full(17, -1, np.int64); valptr = np.zeros(17, np.int64)
    for l in range(1, 17):
        valptr[l] = k; mincode[l] = code
        for _ in range(counts[l - 1]):
            s = syms[k]; ehuf[s] = code; elen[s] = l; code += 1; k += 1
        maxcode[l] = code - 1 if counts[l - 1] else -1
        code <<= 1
    hv = np.zeros(257, np.int64); hv[:len(syms)] = syms
    return ehuf, elen, mincode, maxcode, valptr, hv


def layout(info):
    """per scan component: (h, v, padded block rows, padded block cols); MCU grid; interleaved?"""
    comps = {c["id"]: c for c in info["comps"]}
    Hm = max(c["h"] for c in info["comps"]); Vm = max(c["v"] for c in info["comps"])
    sc = info["scan"]["comps"]
    if len(sc) == 1:
        c = comps[sc[0][0]]
        bw = -(-(-(-info["W"] * c["h"] // Hm)) // 8); bh = -(-(-(-info["H"] * c["v"] // Vm)) // 8)
        return [(1, 1, bh, bw)], bh, bw, False
    mx = -(-info["W"] // (8 * Hm)); my = -(-info["H"] // (8 * Vm))
    return [(comps[cid]["h"], comps[cid]["v"], my * comps[cid]["v"], mx * comps[cid]["h"]) for cid, _, _ in sc], my, mx, True


def tables(info):
    T = []
    for cid, td, ta in info["scan"]["comps"]:
        T.append((canon(*info["dht"][(0, td)]), canon(*info["dht"][(1, ta)])))
    return T


@njit(cache=True)
def _decode(data, start, end, nmcu_y, nmcu_x, hs, vs, rows, cols, dmin, dmax, dval, dhv, amin, amax, aval, ahv, dri, out, offs):
    pos = start; acc = 0; nbits = 0; ncomp = len(hs); pred = np.zeros(ncomp, np.int64); bad_pad = 0; mcu = 0
    total = nmcu_y * nmcu_x
    for mcu in range(total):
        if dri > 0 and mcu > 0 and mcu % dri == 0:
            # padding bits must be all ones
            if nbits > 0 and (acc & ((1 << nbits) - 1)) != (1 << nbits) - 1:
                bad_pad += 1
            acc = 0; nbits = 0
            if data[pos] == 0xFF and 0xD0 <= data[pos + 1] <= 0xD7:
                pos += 2
            else:
                return -1, bad_pad
            for k in range(ncomp): pred[k] = 0
        my = mcu // nmcu_x; mx = mcu % nmcu_x
        for k in range(ncomp):
            for by in range(vs[k]):
                for bx in range(hs[k]):
                    r = my * vs[k] + by; c = mx * hs[k] + bx
                    base = offs[k] + (r * cols[k] + c) * 64
                    for t in range(2):                            # t=0 DC table, t=1 AC table
                        pass
                    # ---- DC
                    code = 0; l = 0; s = -1
                    while l < 16:
                        if nbits == 0:
                            byte = data[pos]; pos += 1
                            if byte == 0xFF:
                                nxt = data[pos]
                                if nxt == 0: pos += 1
                                else: return -2, bad_pad
                            acc = (acc << 8) | byte; nbits = 8
                        nbits -= 1; bit = (acc >> nbits) & 1; code = (code << 1) | bit; l += 1
                        if code <= dmax[k, l]:
                            s = dhv[k, dval[k, l] + code - dmin[k, l]]; break
                    if s < 0: return -3, bad_pad
                    v = 0
                    for _ in range(s):
                        if nbits == 0:
                            byte = data[pos]; pos += 1
                            if byte == 0xFF:
                                if data[pos] == 0: pos += 1
                                else: return -2, bad_pad
                            acc = (acc << 8) | byte; nbits = 8
                        nbits -= 1; v = (v << 1) | ((acc >> nbits) & 1)
                    if s > 0 and v < (1 << (s - 1)): v = v - (1 << s) + 1
                    pred[k] += v; out[base] = pred[k]
                    # ---- AC
                    i = 1
                    while i < 64:
                        code = 0; l = 0; rs = -1
                        while l < 16:
                            if nbits == 0:
                                byte = data[pos]; pos += 1
                                if byte == 0xFF:
                                    if data[pos] == 0: pos += 1
                                    else: return -2, bad_pad
                                acc = (acc << 8) | byte; nbits = 8
                            nbits -= 1; bit = (acc >> nbits) & 1; code = (code << 1) | bit; l += 1
                            if code <= amax[k, l]:
                                rs = ahv[k, aval[k, l] + code - amin[k, l]]; break
                        if rs < 0: return -4, bad_pad
                        run = rs >> 4; s = rs & 15
                        if s == 0:
                            if run == 15: i += 16; continue
                            break
                        i += run
                        v = 0
                        for _ in range(s):
                            if nbits == 0:
                                byte = data[pos]; pos += 1
                                if byte == 0xFF:
                                    if data[pos] == 0: pos += 1
                                    else: return -2, bad_pad
                                acc = (acc << 8) | byte; nbits = 8
                            nbits -= 1; v = (v << 1) | ((acc >> nbits) & 1)
                        if v < (1 << (s - 1)): v = v - (1 << s) + 1
                        if i < 64: out[base + i] = v
                        i += 1
    if nbits > 0 and (acc & ((1 << nbits) - 1)) != (1 << nbits) - 1:
        bad_pad += 1
    return pos, bad_pad


@njit(cache=True)
def _emit(buf, n, acc, nb, code, length):
    acc = (acc << length) | code; nb += length
    while nb >= 8:
        nb -= 8; byte = (acc >> nb) & 0xFF; buf[n] = byte; n += 1
        if byte == 0xFF: buf[n] = 0; n += 1
    acc &= (1 << nb) - 1 if nb > 0 else 0
    return n, acc, nb


@njit(cache=True)
def _encode(coef, nmcu_y, nmcu_x, hs, vs, rows, cols, offs, dco, dle, aco, ale, dri, buf):
    n = 0; acc = 0; nb = 0; ncomp = len(hs); pred = np.zeros(ncomp, np.int64); rst = 0
    total = nmcu_y * nmcu_x
    for mcu in range(total):
        if dri > 0 and mcu > 0 and mcu % dri == 0:
            if nb > 0:
                n, acc, nb = _emit(buf, n, acc, nb, (1 << (8 - nb)) - 1, 8 - nb)
            buf[n] = 0xFF; buf[n + 1] = 0xD0 + (rst & 7); n += 2; rst += 1
            for k in range(ncomp): pred[k] = 0
        my = mcu // nmcu_x; mx = mcu % nmcu_x
        for k in range(ncomp):
            for by in range(vs[k]):
                for bx in range(hs[k]):
                    r = my * vs[k] + by; c = mx * hs[k] + bx
                    base = offs[k] + (r * cols[k] + c) * 64
                    d = coef[base] - pred[k]; pred[k] = coef[base]
                    a = -d if d < 0 else d; s = 0
                    while a > 0: s += 1; a >>= 1
                    n, acc, nb = _emit(buf, n, acc, nb, dco[k, s], dle[k, s])
                    if s > 0:
                        vv = d if d >= 0 else d + (1 << s) - 1
                        n, acc, nb = _emit(buf, n, acc, nb, vv & ((1 << s) - 1), s)
                    run = 0
                    for i in range(1, 64):
                        v = coef[base + i]
                        if v == 0:
                            run += 1; continue
                        while run > 15:
                            n, acc, nb = _emit(buf, n, acc, nb, aco[k, 0xF0], ale[k, 0xF0]); run -= 16
                        a = -v if v < 0 else v; s = 0
                        while a > 0: s += 1; a >>= 1
                        rs = (run << 4) | s
                        n, acc, nb = _emit(buf, n, acc, nb, aco[k, rs], ale[k, rs])
                        vv = v if v >= 0 else v + (1 << s) - 1
                        n, acc, nb = _emit(buf, n, acc, nb, vv & ((1 << s) - 1), s); run = 0
                    if run > 0:
                        n, acc, nb = _emit(buf, n, acc, nb, aco[k, 0], ale[k, 0])
    if nb > 0:
        n, acc, nb = _emit(buf, n, acc, nb, (1 << (8 - nb)) - 1, 8 - nb)
    return n


def _prep(info):
    lay, my, mx, inter = layout(info); T = tables(info)
    hs = np.array([l[0] for l in lay]); vs = np.array([l[1] for l in lay])
    rows = np.array([l[2] for l in lay]); cols = np.array([l[3] for l in lay])
    offs = np.concatenate([[0], np.cumsum(rows * cols * 64)[:-1]]).astype(np.int64)
    nm_y, nm_x = (my, mx) if inter else (rows[0], cols[0])
    st = lambda i, j: np.stack([t[i][j] for t in T])
    return lay, nm_y, nm_x, hs, vs, rows, cols, offs, st


def supported(info):
    return info["sof"] in (0xC0, 0xC1) and info.get("nscans") == 1 and info["scan"]["Ss"] == 0 and info["scan"]["Se"] == 63


def decode_scan(b, info):
    lay, nm_y, nm_x, hs, vs, rows, cols, offs, st = _prep(info)
    out = np.zeros(int((rows * cols).sum() * 64), np.int64)
    data = np.frombuffer(b, np.uint8).astype(np.int64)
    pos, bad = _decode(data, info["scan_start"], info["scan_end"], nm_y, nm_x, hs, vs, rows, cols,
                       st(0, 2), st(0, 3), st(0, 4), st(0, 5), st(1, 2), st(1, 3), st(1, 4), st(1, 5), info["dri"], out, offs)
    grids = [out[offs[k]: offs[k] + rows[k] * cols[k] * 64].reshape(rows[k], cols[k], 64) for k in range(len(lay))]
    return grids, pos, bad


def encode_scan(info, grids):
    lay, nm_y, nm_x, hs, vs, rows, cols, offs, st = _prep(info)
    coef = np.concatenate([g.reshape(-1) for g in grids]).astype(np.int64)
    buf = np.zeros(len(coef) * 4 + 1024, np.uint8)
    n = _encode(coef, nm_y, nm_x, hs, vs, rows, cols, offs, st(0, 0), st(0, 1), st(1, 0), st(1, 1), info["dri"], buf)
    return bytes(buf[:n])


def roundtrip(path):
    b = open(path, "rb").read(); info = parse(b)
    if not supported(info):
        return None, "unsupported (progressive or multi-scan)"
    grids, pos, bad = decode_scan(b, info)
    if pos < 0:
        return False, f"decode error {pos}"
    if pos != info["scan_end"]:
        return False, f"decode ended at {pos}, scan ends {info['scan_end']}"
    enc = encode_scan(info, grids)
    rebuilt = b[: info["scan_start"]] + enc + b[info["scan_end"]:]
    return rebuilt == b, ("ok" if rebuilt == b else f"mismatch (bad padding {bad}, len {len(enc)} vs {info['scan_end'] - info['scan_start']})"), grids
