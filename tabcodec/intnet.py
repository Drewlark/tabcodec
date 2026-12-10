"""fastC-int-v1: an exactly specified INTEGER version of FastNet2 (fastC), so neural decoding is bit-identical on any
machine. Simulated cost vs the float model: +0.001% bits.

Number formats: activations Q8.8 in int64 arrays, saturated to [-32767, 32767]. Weights int16 per output channel
(W_int = round(W * s_o), s_o = 32767 / max|W_o|). Requantisation y = round_div(acc * M_o, 2^32) + b_int,
M_o = round(2^32 / s_o). Biases Q8.8. Everything after construction is integer arithmetic on int64:
  - matmul acc = sum W_int * x_int, exact by either backend:
      'numpy': float64 BLAS (every partial sum is an integer < 2^53, so the result is exact in any order);
      'mlx':   GPU fp32 on 8-bit limbs over K-slices of <= 256 terms (every partial sum an integer < 2^24), combined in int64;
  - LayerNorm: integer mean / variance (round_div), integer floor-sqrt, gamma / beta in Q8.8;
  - GELU, log1p (input features), log2 (quant tables) and exp (softmax) are LOOKUP TABLES stored in the model file;
  - logits come out in 1/256 units; frequency tables come from an integer softmax.
round_div(a, b) = floor((2a + b) / (2b)) for b > 0 (round half up), on int64.

FORMATS (cfg "format"; absent = "int16"):
  "int16"  the above (fastC-int-v1 and every export before 12-09).
  "w8a16"  8-bit weights, 16-bit activations (codec v2, trained with QUANT=w8a16, qmodel.fq_w): every Linear's
           W_int = round(W * s_o) on the training grid, s_o = 127 / (max|W_o| + 1e-12) computed in float32 exactly as
           fq_w does (so W_int / s_o == fq_w(W) elementwise), |W_int| <= 127; M_o = round(2^32 / s_o). The integer
           arithmetic after construction is IDENTICAL to int16 (same requantise rule, same LN / LUTs / softmax): only
           the weight range differs, which lets the Metal backend use one weight limb (2 limb products, not 4).
"""
import hashlib, json
from pathlib import Path

import numpy as np

import common as C
try:
    import model_fast as F
except ImportError:
    F = C                                                         # NPOS / POS

QMAX = 32767; S = 32; K1 = 9; NT = C.NC - K1
TOT = 1 << 16
TRUNK_IN = 713                      # row-parallel trunk input (AL, A, AR, AUX1, AUX2 features, log2 q, flags, comp)
CB_EXTRA = 2 * 128 + 2              # CHECKERBOARD (cfg "checker"): + feat(L * q), feat(R * q), flag L, flag R


def rdiv(a, b):
    a = np.asarray(a, np.int64); b = np.asarray(b, np.int64)
    return np.floor_divide(2 * a + b, 2 * b)


def sat(x):
    return np.clip(x, -QMAX, QMAX)


def isqrt(v):
    """exact floor sqrt for int64 v >= 0 (float estimate, then integer correction)"""
    v = np.asarray(v, np.int64); r = np.sqrt(v.astype(np.float64)).astype(np.int64)
    for _ in range(2):
        r = np.where(r * r > v, r - 1, r); r = np.where((r + 1) * (r + 1) <= v, r + 1, r)
    return r


# ----------------------------------------------------------------------------- construction (float -> integer model)
FORMATS = ("int16", "w8a16")
W8MAX = 127


def model_format(M):
    f = M["cfg"].get("format", "int16")
    if f not in FORMATS: raise ValueError(f"unknown integer model format {f!r} (this reader knows {FORMATS})")
    return f


def linear_names(float_params):
    return sorted({k.rsplit(".", 1)[0] for k in float_params if k.endswith(".weight") and float_params[k].ndim == 2} - {"pos_emb"})


def build(float_params, cfg, wq=None):
    """float_params: dict name -> np.float64 array (from the FastNet2 checkpoint). Returns the integer model dict.
    wq (format "w8a16"): dict layer name -> (W_int (out, in) ints in [-127, 127], s (out,) the float32 training scales);
    every Linear must be in it. Then W = W_int and M = round(2^32 / s); everything else as int16."""
    M = {"cfg": dict(cfg)}
    if wq is not None:
        M["cfg"]["format"] = "w8a16"
        if set(wq) != set(linear_names(float_params)): raise ValueError("w8a16: wq must cover exactly the model's Linear layers")
    for name in linear_names(float_params):
        W = float_params[name + ".weight"]; b = float_params[name + ".bias"]
        if wq is None:
            s = QMAX / (np.abs(W).max(axis=1) + 1e-12)
            M[name + ".W"] = np.round(W * s[:, None]).astype(np.int64)
        else:
            Wi, s = np.asarray(wq[name][0], np.int64), np.asarray(wq[name][1], np.float64)
            if Wi.shape != W.shape or np.abs(Wi).max() > W8MAX: raise ValueError(f"{name}: bad 8-bit weights")
            M[name + ".W"] = Wi
        M[name + ".M"] = np.round(2.0 ** S / s).astype(np.int64)
        M[name + ".b"] = np.round(b * 256).astype(np.int64)
        if wq is not None:                                              # the requantise product stays inside int64 / int32
            K = W.shape[1]; Mo = M[name + ".M"]; wmax = np.abs(M[name + ".W"]).max(axis=1)
            if Mo.max() >= (1 << 31) or (2.0 * K * wmax * QMAX * Mo.astype(np.float64)).max() >= 2.0 ** 62:   # |acc| <= K max|W_o| QMAX; floats: no wrap
                raise ValueError(f"{name}: requantise multiplier out of the exact range")
    for k in float_params:                                             # LayerNorm gamma / beta
        if k.startswith("tn.") and k.endswith(".weight"):
            n = k[:-7]; M[n + ".g"] = np.round(float_params[n + ".weight"] * 256).astype(np.int64)
            M[n + ".beta"] = np.round(float_params[n + ".bias"] * 256).astype(np.int64)
    M["pos_emb"] = sat(np.round(float_params["pos_emb.weight"] * 256).astype(np.int64))
    from scipy.special import erf
    x = np.arange(-QMAX, QMAX + 1) / 256.0
    M["T_gelu"] = sat(np.round(0.5 * x * (1 + erf(x / np.sqrt(2))) * 256)).astype(np.int64)      # index = x_int + QMAX
    M["T_log1p"] = np.round(np.log1p(np.arange(0, 1 << 20) / 4.0) * 256).astype(np.int64)        # |d| clamped to 2^20-1
    M["T_log2"] = np.round(np.log2(np.maximum(np.arange(0, 65536), 1)) * 256).astype(np.int64)   # q (1..65535)
    M["T_exp"] = np.round(np.exp(-np.arange(0, 1 << 17) / 256.0) * (1 << 30)).astype(np.int64)  # exp(-delta/256) * 2^30
    return M


def save(M, path):
    arrs = {k: v for k, v in M.items() if k != "cfg"}
    if model_format(M) == "w8a16": arrs = {k: (v.astype(np.int8) if k.endswith(".W") else v) for k, v in arrs.items()}
    np.savez_compressed(path, cfg=np.array(json.dumps(M["cfg"])), **arrs)
    h = hashlib.sha256(open(path, "rb").read()).hexdigest()
    Path(str(path) + ".SHA256").write_text(h + "  " + Path(path).name + "\n"); return h


def is_checker(M):
    """the trunk's first layer decides the decode order: TRUNK_IN inputs = row-parallel, + CB_EXTRA = checkerboard"""
    k = M["t.0.W"].shape[1]
    if k not in (TRUNK_IN, TRUNK_IN + CB_EXTRA) or bool(M["cfg"].get("checker", 0)) != (k == TRUNK_IN + CB_EXTRA):
        raise ValueError(f"unexpected trunk input width {k} for cfg {M['cfg']}")
    return k == TRUNK_IN + CB_EXTRA


def check_format(M):
    """w8a16: every weight within the 8-bit range (the Metal kernels rely on it)"""
    if model_format(M) == "w8a16":
        bad = [k for k in M if k.endswith(".W") and np.abs(M[k]).max() > W8MAX]
        if bad: raise ValueError(f"w8a16 model with weights outside [-{W8MAX}, {W8MAX}]: {bad[:3]}")
    return M


def load(path):
    z = np.load(path); M = {k: z[k].astype(np.int64) for k in z.files if k != "cfg"}; M["cfg"] = json.loads(str(z["cfg"]))
    return check_format(M)


# ----------------------------------------------------------------------------- exact integer matmul backends
def mm_numpy(x, W):
    return np.rint(x.astype(np.float64) @ W.T.astype(np.float64)).astype(np.int64)


_MLX_CACHE = {}
def mm_mlx(x, W):
    import mlx.core as mx
    key = id(W)
    if key not in _MLX_CACHE:
        Wh = np.floor_divide(W, 256); Wl = W - 256 * Wh
        _MLX_CACHE[key] = (W, mx.array(Wh.T.astype(np.float32)), mx.array(Wl.T.astype(np.float32)))
    _, WhT, WlT = _MLX_CACHE[key]
    xh = np.floor_divide(x, 256); xl = x - 256 * xh
    Xh = mx.array(xh.astype(np.float32)); Xl = mx.array(xl.astype(np.float32))
    K = x.shape[1]; outs = [0, 0, 0, 0]
    parts = []
    for k0 in range(0, K, 256):
        sl = slice(k0, min(k0 + 256, K))
        parts.append([(Xh[:, sl] @ WhT[sl]).astype(mx.int32), ((Xh[:, sl] @ WlT[sl]) ).astype(mx.int32),
                      (Xl[:, sl] @ WhT[sl]).astype(mx.int32), (Xl[:, sl] @ WlT[sl]).astype(mx.int32)])
    hh = sum(np.array(p[0]).astype(np.int64) for p in parts); hl = sum(np.array(p[1]).astype(np.int64) for p in parts)
    lh = sum(np.array(p[2]).astype(np.int64) for p in parts); ll = sum(np.array(p[3]).astype(np.int64) for p in parts)
    return hh * 65536 + (hl + lh) * 256 + ll


# ----------------------------------------------------------------------------- fused numba kernels (same semantics)
from numba import njit, prange


@njit(parallel=True, cache=True)
def _requant(accf, Mv, bv, saturate, gelu, T_gelu, out):
    """out = [gelu](sat(round_div(acc * M, 2^32) + b)); accf holds exact integers (float64 from BLAS)"""
    n, m = accf.shape
    for i in prange(n):
        for j in range(m):
            a = np.int64(accf[i, j]) * Mv[j]
            y = ((2 * a + (np.int64(1) << 32)) >> 33) + bv[j]          # floor((2a + 2^32) / 2^33) = round_div(a, 2^32)
            if saturate:
                if y > 32767: y = 32767
                elif y < -32767: y = -32767
            if gelu: y = T_gelu[y + 32767]
            out[i, j] = y


@njit(parallel=True, cache=True)
def _ln_gelu(x, g, beta, T_gelu, out):
    n, m = x.shape
    for i in prange(n):
        ssum = 0
        for j in range(m): ssum += x[i, j]
        mu = (2 * ssum + m) // (2 * m)
        v = 0
        for j in range(m):
            d = x[i, j] - mu; v += d * d
        var = (2 * v + m) // (2 * m) + 1
        sd = np.int64(np.sqrt(np.float64(var)))
        while sd * sd > var: sd -= 1
        while (sd + 1) * (sd + 1) <= var: sd += 1
        if sd < 1: sd = 1
        for j in range(m):
            num = (x[i, j] - mu) * g[j]
            y = (2 * num + sd) // (2 * sd) + beta[j]
            if y > 32767: y = 32767
            elif y < -32767: y = -32767
            out[i, j] = T_gelu[y + 32767]


@njit(parallel=True, cache=True)
def _freqs(lg, T_exp, out):
    n, k = lg.shape; L = len(T_exp)
    for i in prange(n):
        mxv = lg[i, 0]
        for j in range(1, k):
            if lg[i, j] > mxv: mxv = lg[i, j]
        tot = 0
        for j in range(k):
            d = mxv - lg[i, j]
            if d > L - 1: d = L - 1
            out[i, j] = T_exp[d]; tot += out[i, j]
        fs = 0; am = 0; best = -1
        for j in range(k):
            f = 1 + (out[i, j] * (65536 - k)) // tot
            out[i, j] = f; fs += f
            if f > best: best = f; am = j
        out[i, am] += 65536 - fs


class IntNet:
    def __init__(self, M, backend="numpy"):
        self.M = check_format(M); self.cfg = M["cfg"]; self.format = model_format(M); self.checker = is_checker(M); self.mm = mm_numpy if backend == "numpy" else mm_mlx; self.backend = backend
        self.mmf = (lambda x, W: x.astype(np.float64) @ W.T.astype(np.float64)) if backend == "numpy" else (lambda x, W: mm_mlx(x, W).astype(np.float64))

    def lin(self, x, name, saturate=True, gelu=False):
        accf = self.mmf(x, self.M[name + ".W"])                     # exact integers as float64
        out = np.empty(accf.shape, np.int64)
        _requant(accf, self.M[name + ".M"], self.M[name + ".b"], saturate, gelu, self.M["T_gelu"], out)
        return out

    def lin_ln_gelu(self, x, name, lnname):
        y = self.lin(x, name); out = np.empty_like(y)
        _ln_gelu(y, self.M[lnname + ".g"], self.M[lnname + ".beta"], self.M["T_gelu"], out)
        return out

    def ln(self, x, name):
        n = x.shape[1]; mu = rdiv(x.sum(1, keepdims=True), n); dx = x - mu
        var = rdiv((dx * dx).sum(1, keepdims=True), n) + 1                      # Q16.16; +1 ~ eps
        sd = np.maximum(isqrt(var), 1)                                          # Q8.8
        return sat(rdiv(dx * self.M[name + ".g"][None, :], sd) + self.M[name + ".beta"][None, :])

    def gelu(self, x):
        return self.M["T_gelu"][x + QMAX]

    def feat(self, d):
        """d = dequantised coefficients (int). Q8.8: linear = d (d/256 * 256), slog = sign(d) * log1p(|d|/4)"""
        a = np.minimum(np.abs(d), (1 << 20) - 1)
        return np.concatenate([sat(d), np.sign(d) * self.M["T_log1p"][a]], axis=-1)

    def trunk(self, ctx, fl, ci, q, qa, R=None, flR=None):
        """checkerboard models also take R (n, 64) = block (r, c+1) and flR (n,); L = ctx[:, 3] with flag fl[:, 3]. Both
        are pass-1 blocks for a pass-2 block, and zero (with zero flags) for a pass-1 block (train_ring2.py CHECKER)."""
        n = len(ctx); x = ctx.astype(np.int64)
        blocks = np.concatenate([x[:, :3] * q[:, None, :], x[:, 5:7] * qa], axis=1)          # (n, 5, 64) ints
        flg = np.concatenate([fl[:, :3], fl[:, 4:6]], axis=1).astype(np.int64) * 256
        comp = np.zeros((n, 3), np.int64); comp[:, ci] = 256
        parts = [self.feat(blocks).reshape(n, -1), self.M["T_log2"][q.astype(np.int64)], flg, np.zeros((n, 1), np.int64), comp]
        if self.checker:
            Rx = np.asarray(R, np.int64)
            parts += [self.feat(x[:, 3] * q), self.feat(Rx * q), fl[:, 3:4].astype(np.int64) * 256, np.asarray(flR, np.int64).reshape(n, 1) * 256]
        elif R is not None:
            raise ValueError("L / R context given to a row-parallel model")
        h = np.concatenate(parts, axis=1)
        for i in range(self.cfg["tdepth"]):
            h = self.lin_ln_gelu(h, f"t.{i}", f"tn.{i}")
        return h

    def head_hidden(self, h, cur, q, g):
        n = len(h); known = (C.GROUP < g).astype(np.int64)[None, :]
        d = cur.astype(np.int64) * q * known
        hf = np.concatenate([self.feat(d), np.broadcast_to(known * 256, (n, 64)), np.broadcast_to(np.eye(C.NG, dtype=np.int64)[g][None] * 256, (n, C.NG))], axis=1)
        z = self.lin(np.concatenate([h, hf], axis=1), f"h_in.{g}", gelu=True)
        for j in range(self.cfg["hdepth"] - 1):
            z = self.lin(z, f"h_mid.{g}.{j}", gelu=True)
        return z

    def stage1(self, z, g):
        return self.lin(z, f"h_out.{g}", saturate=False).reshape(len(z), F.NPOS[g], K1 + 1)     # logits in 1/256 units

    def tail(self, z_rows, pos_idx):
        x = np.concatenate([z_rows, self.M["pos_emb"][pos_idx]], axis=1)
        return self.lin(self.lin(x, "t1", gelu=True), "t2", saturate=False)

    def freqs(self, logits):
        """(m, n) integer logits (1/256 units) -> 16-bit frequency tables (each >= 1, sum TOT), all integer"""
        out = np.empty(logits.shape, np.int64); _freqs(np.ascontiguousarray(logits), self.M["T_exp"], out); return out

    def freqs_ref(self, logits):
        d = logits.max(1, keepdims=True) - logits
        e = self.M["T_exp"][np.minimum(d, len(self.M["T_exp"]) - 1)]
        n = logits.shape[1]; f = 1 + (e * (TOT - n)) // e.sum(1, keepdims=True)
        am = f.argmax(1); f[np.arange(len(f)), am] += TOT - f.sum(1)
        return f
