"""fastC-int-v1 on the GPU, MLX-resident (an earlier limb path spent 57% of decode time in numpy glue).
Same model file and the SAME integer semantics as intnet.IntNet (numpy reference); outputs must be bit-identical.
- Activations stay on the device as int32/int64 MLX arrays between layers.
- Exact matmul: x and W split into 8-bit limbs (hi = floor(v / 256), lo = v - 256 hi), fp32 matmuls per K-slice of 256
  (every partial sum an integer < 2^24), cast to int32, summed, combined in int64: acc = hh*65536 + (hl+lh)*256 + ll.
- Requantisation, saturation, LayerNorm (integer mean / variance / floor-sqrt / rounding division), LUT gathers and
  the integer softmax are all MLX integer ops. Only the frequency tables leave the device (for the CPU range coder).
"""
import numpy as np
import mlx.core as mx

import common as C
import model_fast as F

QMAX = 32767; S = 32; K1 = 9; TOT = 1 << 16


def _rdiv(a, b):
    return mx.floor_divide(2 * a + b, 2 * b)


class IntNetMX:
    is_int = True

    def __init__(self, M):
        self.cfg = M["cfg"]; self.D = {}
        for k, v in M.items():
            if k == "cfg": continue
            if k.endswith(".W"):
                Wh = np.floor_divide(v, 256); Wl = v - 256 * Wh
                self.D[k + "hT"] = mx.array(Wh.T.astype(np.float32)); self.D[k + "lT"] = mx.array(Wl.T.astype(np.float32))
                Ch = np.floor_divide(v + 128, 256); Cl = v - 256 * Ch                 # centred limbs: |Ch| <= 128, Cl in [-128, 127]
                self.D[k + "cat"] = mx.array(np.concatenate([Ch.T, Cl.T], axis=1).astype(np.float32))   # (K, 2m)
            else:
                self.D[k] = mx.array(v.astype(np.int64))
        self.posg = [mx.array(F.POS[g].astype(np.int32)) for g in range(C.NG)]
        self.group_eye = mx.array(np.eye(C.NG, dtype=np.int64) * 256)
        self.known = [mx.array((C.GROUP < g).astype(np.int64)) for g in range(C.NG)]

    # -------------------------------------------------------------- exact integer building blocks
    def mm(self, x, name):
        """x int64/int32 (n, K) with |x| <= 32767 -> exact int64 acc = x @ W.T"""
        xh = mx.floor_divide(x, 256); xl = x - 256 * xh
        Xh = xh.astype(mx.float32); Xl = xl.astype(mx.float32)
        WhT = self.D[name + ".WhT"]; WlT = self.D[name + ".WlT"]; K = x.shape[1]
        hh = hl = lh = ll = None
        for k0 in range(0, K, 256):
            a, b = Xh[:, k0:k0 + 256], Xl[:, k0:k0 + 256]; wh, wl = WhT[k0:k0 + 256], WlT[k0:k0 + 256]
            p = [(a @ wh).astype(mx.int32), (a @ wl).astype(mx.int32), (b @ wh).astype(mx.int32), (b @ wl).astype(mx.int32)]
            if hh is None: hh, hl, lh, ll = p
            else: hh, hl, lh, ll = hh + p[0], hl + p[1], lh + p[2], ll + p[3]
        return hh.astype(mx.int64) * 65536 + (hl.astype(mx.int64) + lh.astype(mx.int64)) * 256 + ll.astype(mx.int64)

    def lin(self, x, name, saturate=True, gelu=False):
        if getattr(self, "fast", False):
            assert x.shape[1] <= 1024
            Xh, Xl = self._split(x.astype(mx.int32)); Wc = self.D[name + ".Wcat"]
            return self._rq[(saturate, gelu)](Xh @ Wc, Xl @ Wc, self.D[name + ".M"], self.D[name + ".b"])
        if getattr(self, "compiled", False):
            return self._cl[(saturate, gelu)](x, self.D[name + ".WhT"], self.D[name + ".WlT"], self.D[name + ".M"], self.D[name + ".b"])
        acc = self.mm(x, name)
        y = mx.floor_divide(2 * acc * self.D[name + ".M"][None, :] + (1 << 32), 1 << 33) + self.D[name + ".b"][None, :]
        if saturate: y = mx.clip(y, -QMAX, QMAX)
        if gelu: y = mx.take(self.D["T_gelu"], (y + QMAX).astype(mx.int32))
        return y

    def ln_gelu(self, y, name):
        if getattr(self, "compiled", False):
            return self._cln(y, self.D[name + ".g"], self.D[name + ".beta"])
        n = y.shape[1]
        mu = _rdiv(y.sum(axis=1, keepdims=True), n); dx = y - mu
        var = _rdiv((dx * dx).sum(axis=1, keepdims=True), n) + 1
        sd = mx.sqrt(var.astype(mx.float32)).astype(mx.int64)
        for _ in range(3):
            sd = mx.where(sd * sd > var, sd - 1, sd); sd = mx.where((sd + 1) * (sd + 1) <= var, sd + 1, sd)
        sd = mx.maximum(sd, 1)
        z = mx.clip(_rdiv(dx * self.D[name + ".g"][None, :], sd) + self.D[name + ".beta"][None, :], -QMAX, QMAX)
        return mx.take(self.D["T_gelu"], (z + QMAX).astype(mx.int32))

    def feat32(self, d):
        a = mx.minimum(mx.abs(d), (1 << 20) - 1)
        return mx.concatenate([mx.clip(d, -QMAX, QMAX), mx.sign(d) * mx.take(self.D["T_log1p32"], a)], axis=-1)

    def feat(self, d):
        a = mx.minimum(mx.abs(d), (1 << 20) - 1).astype(mx.int32)
        return mx.concatenate([mx.clip(d, -QMAX, QMAX), mx.sign(d) * mx.take(self.D["T_log1p"], a)], axis=-1)

    def enable_fast2(self):
        """int32 activations / features / LUTs; trunk-side matmul for all 5 head input layers at once; uint16 tables"""
        self.enable_fast(); D = self.D
        for t in ("T_gelu", "T_log1p", "T_log2", "T_exp"): D[t + "32"] = D[t].astype(mx.int32)
        th = self.cfg["trunk"]; cat_h = []; self._hf_cat = {}
        for g in range(C.NG):
            W = np.array(D[f"h_in.{g}.WhT"]).T * 256 + np.array(D[f"h_in.{g}.WlT"]).T       # reconstruct int W (m, K)
            W = W.astype(np.int64); Wa, Wb = W[:, :th], W[:, th:]
            def cent(Wp):
                Ch = np.floor_divide(Wp + 128, 256); Cl = Wp - 256 * Ch; return Ch.T, Cl.T
            ha, la = cent(Wa); hb, lb = cent(Wb)
            cat_h.append((ha, la)); self._hf_cat[g] = mx.array(np.concatenate([hb, lb], axis=1).astype(np.float32))
        m = cat_h[0][0].shape[1]; self._hm = m
        # columns: [g0 hi | g1 hi | ... | g4 hi | g0 lo | ... | g4 lo]
        self._h_cat = mx.array(np.concatenate([c[0] for c in cat_h] + [c[1] for c in cat_h], axis=1).astype(np.float32))
        def comb(A, B, m):                               # A = Xh @ [Wh | Wl], B = Xl @ [Wh | Wl] -> exact int64 acc (n, m)
            return (A[:, :m].astype(mx.int64) * 65536 + (A[:, m:].astype(mx.int64) + B[:, :m].astype(mx.int64)) * 256 + B[:, m:].astype(mx.int64))
        self._comb = comb
        def head_rq(acc, Mv, bv):
            y = mx.clip(mx.right_shift(2 * acc * Mv[None, :] + (1 << 32), 33) + bv[None, :], -QMAX, QMAX)
            return mx.take(D["T_gelu32"], (y + QMAX).astype(mx.int32))
        self._head_rq = mx.compile(head_rq)
        self.fast2 = True

    def enable_fast(self):
        """fast exact path: centred 8-bit limbs (every product <= 2^14, so one fp32 K-slice of up to 1024 terms is exact),
        2 matmuls per layer against [Wh | Wl], int32 activations, int64 only inside one compiled requantise kernel"""
        D = self.D
        def split(x):                                   # x int32, |x| <= 32767 -> centred limbs as fp32
            h = mx.right_shift(x + 128, 8); l = x - mx.left_shift(h, 8)
            return h.astype(mx.float32), l.astype(mx.float32)
        def requant(A, B, Mv, bv, sat_, gel):
            m = Mv.shape[0]
            hh = A[:, :m].astype(mx.int64); hl = A[:, m:].astype(mx.int64); lh = B[:, :m].astype(mx.int64); ll = B[:, m:].astype(mx.int64)
            acc = hh * 65536 + (hl + lh) * 256 + ll
            y = mx.right_shift(2 * acc * Mv[None, :] + (1 << 32), 33) + bv[None, :]
            if sat_: y = mx.clip(y, -QMAX, QMAX)
            if gel: y = mx.take(D["T_gelu"], (y + QMAX).astype(mx.int32))
            return y.astype(mx.int32) if sat_ else y
        self._rq = {k: mx.compile(lambda A, B, Mv, bv, _s=k[0], _g=k[1]: requant(A, B, Mv, bv, _s, _g)) for k in ((True, False), (True, True), (False, False))}
        self._split = mx.compile(split)
        self.fast = True

    def enable_compile(self):
        """fuse each layer's integer graph with mx.compile (shape-specialised; few distinct batch sizes per chunk)"""
        D = self.D
        def lin_core(x, WhT, WlT, Mv, bv, sat_, gel):
            xh = mx.floor_divide(x, 256); xl = x - 256 * xh; Xh = xh.astype(mx.float32); Xl = xl.astype(mx.float32); K = x.shape[1]
            hh = hl = lh = ll = None
            for k0 in range(0, K, 256):
                a, b = Xh[:, k0:k0 + 256], Xl[:, k0:k0 + 256]; wh, wl = WhT[k0:k0 + 256], WlT[k0:k0 + 256]
                p = [(a @ wh).astype(mx.int32), (a @ wl).astype(mx.int32), (b @ wh).astype(mx.int32), (b @ wl).astype(mx.int32)]
                if hh is None: hh, hl, lh, ll = p
                else: hh, hl, lh, ll = hh + p[0], hl + p[1], lh + p[2], ll + p[3]
            acc = hh.astype(mx.int64) * 65536 + (hl.astype(mx.int64) + lh.astype(mx.int64)) * 256 + ll.astype(mx.int64)
            y = mx.floor_divide(2 * acc * Mv[None, :] + (1 << 32), 1 << 33) + bv[None, :]
            if sat_: y = mx.clip(y, -QMAX, QMAX)
            if gel: y = mx.take(D["T_gelu"], (y + QMAX).astype(mx.int32))
            return y
        self._cl = {k: mx.compile(lambda x, a, b, c, d, _s=k[0], _g=k[1]: lin_core(x, a, b, c, d, _s, _g)) for k in ((True, False), (True, True), (False, False))}
        self._cln = mx.compile(lambda y, g_, b_: self._ln_gelu_core(y, g_, b_))
        self.compiled = True

    def _ln_gelu_core(self, y, gam, bet):
        y = y.astype(mx.int64)                                  # (dx)^2 can exceed int32
        n = y.shape[1]
        mu = _rdiv(y.sum(axis=1, keepdims=True), n); dx = y - mu
        var = _rdiv((dx * dx).sum(axis=1, keepdims=True), n) + 1
        sd = mx.sqrt(var.astype(mx.float32)).astype(mx.int64)
        for _ in range(3):
            sd = mx.where(sd * sd > var, sd - 1, sd); sd = mx.where((sd + 1) * (sd + 1) <= var, sd + 1, sd)
        sd = mx.maximum(sd, 1)
        z = mx.clip(_rdiv(dx * gam[None, :], sd) + bet[None, :], -QMAX, QMAX)
        return mx.take(self.D["T_gelu"], (z + QMAX).astype(mx.int32))

    # -------------------------------------------------------------- network (numpy in at the boundary, mx out)
    def trunk(self, ctx, fl, ci, q, qa):
        if getattr(self, "fast2", False): return self._trunk2(ctx, fl, ci, q, qa)
        n = len(ctx)
        self._q = mx.array(q.astype(np.int64))                              # kept for the heads of this step
        x = mx.array(ctx.astype(np.int64))
        blocks = mx.concatenate([x[:, :3] * self._q[:, None, :], x[:, 5:7] * mx.array(qa.astype(np.int64))], axis=1)
        flg = mx.array(np.concatenate([fl[:, :3], fl[:, 4:6]], axis=1).astype(np.int64) * 256)
        comp = np.zeros((n, 3), np.int64); comp[:, ci] = 256
        h = mx.concatenate([self.feat(blocks).reshape(n, -1), mx.take(self.D["T_log2"], self._q.astype(mx.int32)), flg,
                            mx.zeros((n, 1), mx.int64), mx.array(comp)], axis=1)
        for i in range(self.cfg["tdepth"]):
            h = self.ln_gelu(self.lin(h, f"t.{i}"), f"tn.{i}")
        return h

    def _trunk2(self, ctx, fl, ci, q, qa):
        n = len(ctx); D = self.D
        self._q = mx.array(q.astype(np.int32))
        x = mx.array(ctx.astype(np.int32))
        blocks = mx.concatenate([x[:, :3] * self._q[:, None, :], x[:, 5:7] * mx.array(qa.astype(np.int32))], axis=1)
        flg = mx.array(np.concatenate([fl[:, :3], fl[:, 4:6]], axis=1).astype(np.int32) * 256)
        comp = np.zeros((n, 3), np.int32); comp[:, ci] = 256
        h = mx.concatenate([self.feat32(blocks).reshape(n, -1), mx.take(D["T_log232"], self._q), flg, mx.zeros((n, 1), mx.int32), mx.array(comp)], axis=1)
        for i in range(self.cfg["tdepth"]):
            h = self.ln_gelu(self.lin(h, f"t.{i}"), f"tn.{i}").astype(mx.int32)
        Xh, Xl = self._split(h); m5 = 5 * self._hm
        accs = self._comb(Xh @ self._h_cat, Xl @ self._h_cat, m5)                        # (n, 5m) exact int64
        self._hacc = [accs[:, g * self._hm:(g + 1) * self._hm] for g in range(C.NG)]
        return h

    def head_hidden(self, h, cur, q, g):
        if getattr(self, "fast2", False):
            n = h.shape[0]; known = self.known[g][None, :].astype(mx.int32)
            d = mx.array(cur.astype(np.int32)) * self._q * known
            hf = mx.concatenate([self.feat32(d), mx.broadcast_to(known * 256, (n, 64)), mx.broadcast_to(self.group_eye[g][None].astype(mx.int32), (n, C.NG))], axis=1)
            Xh, Xl = self._split(hf); Wc = self._hf_cat[g]
            acc = self._hacc[g] + self._comb(Xh @ Wc, Xl @ Wc, self._hm)
            z = self._head_rq(acc, self.D[f"h_in.{g}.M"], self.D[f"h_in.{g}.b"])
            for j in range(self.cfg["hdepth"] - 1):
                z = self.lin(z, f"h_mid.{g}.{j}", gelu=True)
            return z
        n = h.shape[0]; known = self.known[g][None, :]
        d = mx.array(cur.astype(np.int64)) * self._q * known
        hf = mx.concatenate([self.feat(d), mx.broadcast_to(known * 256, (n, 64)), mx.broadcast_to(self.group_eye[g][None], (n, C.NG))], axis=1)
        z = self.lin(mx.concatenate([h, hf], axis=1), f"h_in.{g}", gelu=True)
        for j in range(self.cfg["hdepth"] - 1):
            z = self.lin(z, f"h_mid.{g}.{j}", gelu=True)
        return z

    def stage1(self, z, g):
        return self.lin(z, f"h_out.{g}", saturate=False).reshape(z.shape[0], F.NPOS[g], K1 + 1)

    def tail_rows(self, z, rows, g):
        npos = F.NPOS[g]; r = mx.array(rows.astype(np.int32))
        zr = mx.take(z, r // npos, axis=0); pos = mx.take(self.posg[g], r % npos)
        x = mx.concatenate([zr, mx.take(self.D["pos_emb"], pos, axis=0)], axis=1)
        return self.lin(self.lin(x, "t1", gelu=True), "t2", saturate=False)

    def freqs(self, logits):
        """integer softmax -> 16-bit frequency tables; returns numpy int64 (the one sync per table)"""
        lg = logits.reshape(-1, logits.shape[-1]); k = lg.shape[1]; L = self.D["T_exp"].shape[0]
        d = mx.minimum(lg.max(axis=1, keepdims=True) - lg, L - 1).astype(mx.int32)
        e = mx.take(self.D["T_exp"], d)
        f = 1 + mx.floor_divide(e * (TOT - k), e.sum(axis=1, keepdims=True))
        am = mx.argmax(f, axis=1); rem = TOT - f.sum(axis=1)
        f = f + (mx.arange(k)[None, :] == am[:, None]).astype(mx.int64) * rem[:, None]
        return np.array(f.astype(mx.uint16))                 # values <= 65527: 4x less to copy than int64


# ------------------------------------------------------------------------------------------- Metal kernels (fused)
_HDR = """
inline long fdiv(long a, long b) { long q = a / b; if ((a % b != 0) && ((a < 0) != (b < 0))) q -= 1; return q; }
"""
_RQ_SRC = """
    uint e = thread_position_in_grid.x;
    int m = Mv_shape[0];
    uint i = e / m; uint j = e % m;
    long hh = (long)A[i * 2 * m + j], hl = (long)A[i * 2 * m + m + j];
    long lh = (long)B[i * 2 * m + j], ll = (long)B[i * 2 * m + m + j];
    long acc = hh * 65536 + (hl + lh) * 256 + ll;
    if (SHARED) {
        int S5 = SA_shape[1] / 2; int off = GOFF * m;
        long h2 = (long)SA[i * 2 * S5 + off + j], hl2 = (long)SA[i * 2 * S5 + S5 + off + j];
        long lh2 = (long)SB[i * 2 * S5 + off + j], ll2 = (long)SB[i * 2 * S5 + S5 + off + j];
        acc += h2 * 65536 + (hl2 + lh2) * 256 + ll2;
    }
    long y = fdiv(2 * acc * Mv[j] + (1L << 32), 1L << 33) + bv[j];
    if (SAT) { if (y > 32767) y = 32767; if (y < -32767) y = -32767; }
    if (GELU) y = (long)Tg[y + 32767];
    out[e] = (int)y;
"""
_LN_SRC = """
    uint i = thread_position_in_grid.x;
    int m = g_shape[0];
    long s = 0;
    for (int j = 0; j < m; j++) s += (long)y[i * m + j];
    long mu = fdiv(2 * s + m, 2 * m);
    long v = 0;
    for (int j = 0; j < m; j++) { long d = (long)y[i * m + j] - mu; v += d * d; }
    long var = fdiv(2 * v + m, 2 * m) + 1;
    long sd = (long)metal::sqrt((float)var);
    while (sd * sd > var) sd -= 1;
    while ((sd + 1) * (sd + 1) <= var) sd += 1;
    if (sd < 1) sd = 1;
    for (int j = 0; j < m; j++) {
        long d = (long)y[i * m + j] - mu;
        long z = fdiv(2 * d * (long)g[j] + sd, 2 * sd) + (long)beta[j];
        if (z > 32767) z = 32767; if (z < -32767) z = -32767;
        out[i * m + j] = Tg[z + 32767];
    }
"""
_FQ_SRC = """
    uint i = thread_position_in_grid.x;
    int k = lg_shape[1]; int L = Te_shape[0];
    long mxv = (long)lg[i * k];
    for (int j = 1; j < k; j++) { long v = (long)lg[i * k + j]; if (v > mxv) mxv = v; }
    long e[96]; long tot = 0;
    for (int j = 0; j < k; j++) { long d = mxv - (long)lg[i * k + j]; if (d > L - 1) d = L - 1; e[j] = (long)Te[d]; tot += e[j]; }
    long fs = 0; int am = 0; long best = -1;
    for (int j = 0; j < k; j++) {
        long f = 1 + (e[j] * (65536 - k)) / tot;
        e[j] = f; fs += f;
        if (f > best) { best = f; am = j; }
    }
    e[am] += 65536 - fs;
    for (int j = 0; j < k; j++) out[i * k + j] = (ushort)e[j];
"""


def enable_metal(self):
    """fused Metal kernels for requantise / LayerNorm / integer softmax; int64 only in registers"""
    self.enable_fast2(); D = self.D
    D["Mv"] = None
    self._k_rq = mx.fast.metal_kernel(name="int_rq", input_names=["A", "B", "SA", "SB", "Mv", "bv", "Tg"], output_names=["out"],
                                      source=_RQ_SRC, header=_HDR)
    self._k_ln = mx.fast.metal_kernel(name="int_ln", input_names=["y", "g", "beta", "Tg"], output_names=["out"], source=_LN_SRC, header=_HDR)
    self._k_fq = mx.fast.metal_kernel(name="int_fq", input_names=["lg", "Te"], output_names=["out"], source=_FQ_SRC, header=_HDR)
    self._dummy = mx.zeros((1, 2), mx.float32)
    self.metal = True


def _rq_metal(self, A, B, name, sat, gelu, SA=None, SB=None, goff=0):
    n = A.shape[0]; m = self.D[name + ".M"].shape[0]; shared = SA is not None
    out = self._k_rq(inputs=[A, B, SA if shared else self._dummy, SB if shared else self._dummy, self.D[name + ".M"], self.D[name + ".b"], self.D["T_gelu32"]],
                     template=[("SAT", int(sat)), ("GELU", int(gelu)), ("SHARED", int(shared)), ("GOFF", int(goff))],
                     grid=(n * m, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(n, m)], output_dtypes=[mx.int32])
    return out[0]


def _lin_metal(self, x, name, saturate=True, gelu=False):
    Xh, Xl = self._split(x.astype(mx.int32)); Wc = self.D[name + ".Wcat"]
    return self._rq_metal(Xh @ Wc, Xl @ Wc, name, saturate, gelu)


def _ln_metal(self, y, name):
    n, m = y.shape
    return self._k_ln(inputs=[y.astype(mx.int32), self.D[name + ".g"].astype(mx.int32), self.D[name + ".beta"].astype(mx.int32), self.D["T_gelu32"]],
                      grid=(n, 1, 1), threadgroup=(64, 1, 1), output_shapes=[(n, m)], output_dtypes=[mx.int32])[0]


def _freqs_metal(self, logits):
    lg = logits.reshape(-1, logits.shape[-1]).astype(mx.int32); n, k = lg.shape
    out = self._k_fq(inputs=[lg, self.D["T_exp32"]], grid=(n, 1, 1), threadgroup=(64, 1, 1), output_shapes=[(n, k)], output_dtypes=[mx.uint16])[0]
    return np.array(out)


def _freqs_mx(self, logits):
    """the Metal frequency tables left on the device (uint16, lazy), for pipelined decoding"""
    lg = logits.reshape(-1, logits.shape[-1]).astype(mx.int32); n, k = lg.shape
    return self._k_fq(inputs=[lg, self.D["T_exp32"]], grid=(n, 1, 1), threadgroup=(64, 1, 1), output_shapes=[(n, k)], output_dtypes=[mx.uint16])[0]


IntNetMX.freqs_mx = property(lambda self: (lambda lg: _freqs_mx(self, lg)) if getattr(self, "metal", False) else None)
IntNetMX.enable_metal = enable_metal; IntNetMX._rq_metal = _rq_metal
_lin_orig = IntNetMX.lin; _ln_orig = IntNetMX.ln_gelu; _fq_orig = IntNetMX.freqs; _trunk2_orig = IntNetMX._trunk2; _hh_orig = IntNetMX.head_hidden


def _lin_dispatch(self, x, name, saturate=True, gelu=False):
    return _lin_metal(self, x, name, saturate, gelu) if getattr(self, "metal", False) else _lin_orig(self, x, name, saturate, gelu)


def _ln_dispatch(self, y, name):
    return _ln_metal(self, y, name) if getattr(self, "metal", False) else _ln_orig(self, y, name)


def _fq_dispatch(self, logits):
    return _freqs_metal(self, logits) if getattr(self, "metal", False) else _fq_orig(self, logits)


def _trunk_metal(self, ctx, fl, ci, q, qa):
    if not getattr(self, "metal", False): return _trunk2_orig(self, ctx, fl, ci, q, qa)
    n = len(ctx); D = self.D
    self._q = mx.array(q.astype(np.int32)); x = mx.array(ctx.astype(np.int32))
    blocks = mx.concatenate([x[:, :3] * self._q[:, None, :], x[:, 5:7] * mx.array(qa.astype(np.int32))], axis=1)
    flg = mx.array(np.concatenate([fl[:, :3], fl[:, 4:6]], axis=1).astype(np.int32) * 256)
    comp = np.zeros((n, 3), np.int32); comp[:, ci] = 256
    h = mx.concatenate([self.feat32(blocks).reshape(n, -1), mx.take(D["T_log232"], self._q), flg, mx.zeros((n, 1), mx.int32), mx.array(comp)], axis=1)
    for i in range(self.cfg["tdepth"]):
        h = _ln_metal(self, _lin_metal(self, h, f"t.{i}"), f"tn.{i}")
    Xh, Xl = self._split(h)
    self._SA = Xh @ self._h_cat; self._SB = Xl @ self._h_cat             # shared head partials, fp32 (exact), no int64
    return h


def _head_metal(self, h, cur, q, g):
    if not getattr(self, "metal", False): return _hh_orig(self, h, cur, q, g)
    n = h.shape[0]; known = self.known[g][None, :].astype(mx.int32)
    d = mx.array(cur.astype(np.int32)) * self._q * known
    hf = mx.concatenate([self.feat32(d), mx.broadcast_to(known * 256, (n, 64)), mx.broadcast_to(self.group_eye[g][None].astype(mx.int32), (n, C.NG))], axis=1)
    Xh, Xl = self._split(hf); Wc = self._hf_cat[g]
    z = self._rq_metal(Xh @ Wc, Xl @ Wc, f"h_in.{g}", True, True, self._SA, self._SB, g)
    for j in range(self.cfg["hdepth"] - 1):
        z = _lin_metal(self, z, f"h_mid.{g}.{j}", gelu=True)
    return z


IntNetMX.lin = _lin_dispatch; IntNetMX.ln_gelu = _ln_dispatch; IntNetMX.freqs = _fq_dispatch
IntNetMX._trunk2 = _trunk_metal; IntNetMX.head_hidden = _head_metal


# ------------------------------------------------------------------------------- limb-output kernels (no split pass)
_LIMB = """
inline void limbs(long v, device float* H, device float* L, uint idx) {
    long h = fdiv(v + 128, 256); H[idx] = (float)h; L[idx] = (float)(v - 256 * h);
}
"""
_RQL_SRC = _RQ_SRC.replace("    out[e] = (int)y;\n", "    limbs(y, outh, outl, e);\n")
_LNL_SRC = _LN_SRC.replace("        out[i * m + j] = Tg[z + 32767];\n", "        limbs((long)Tg[z + 32767], outh, outl, i * m + j);\n")
_TIN_SRC = """
    uint e = thread_position_in_grid.x;
    const int K = 713; uint i = e / K; int c = e % K;
    long v = 0;
    if (c < 640) {
        int blk = c / 128; int j = c % 128; int jj = j % 64;
        int chan = blk < 3 ? blk : blk + 2;                      // AL, A, AR, AUX1 (ch 5), AUX2 (ch 6)
        long coef = (long)ctx[i * 448 + chan * 64 + jj];
        long qs = blk < 3 ? (long)q[i * 64 + jj] : (long)qa[i * 128 + (blk - 3) * 64 + jj];
        long d = coef * qs;
        if (j < 64) { v = d > 32767 ? 32767 : (d < -32767 ? -32767 : d); }
        else { long a = d < 0 ? -d : d; if (a > 1048575) a = 1048575; long t = (long)Tl[a]; v = d > 0 ? t : (d < 0 ? -t : 0); }
    } else if (c < 704) { v = (long)T2[q[i * 64 + (c - 640)]]; }
    else if (c < 709) { int f = c - 704; int col = f < 3 ? f : f + 1; v = (long)fl[i * 6 + col] * 256; }
    else if (c == 709) { v = 0; }
    else { v = (c - 710) == CI ? 256 : 0; }
    limbs(v, outh, outl, e);
"""


def enable_limbs(self):
    self.enable_metal()
    self._k_rql = mx.fast.metal_kernel(name="int_rql", input_names=["A", "B", "SA", "SB", "Mv", "bv", "Tg"], output_names=["outh", "outl"],
                                       source=_RQL_SRC, header=_HDR + _LIMB)
    self._k_lnl = mx.fast.metal_kernel(name="int_lnl", input_names=["y", "g", "beta", "Tg"], output_names=["outh", "outl"], source=_LNL_SRC, header=_HDR + _LIMB)
    self._k_tin = mx.fast.metal_kernel(name="int_tin", input_names=["ctx", "q", "qa", "fl", "Tl", "T2"], output_names=["outh", "outl"], source=_TIN_SRC, header=_HDR + _LIMB)
    self.limbmode = True


def _rql(self, A, B, name, sat, gelu, SA=None, SB=None, goff=0):
    n = A.shape[0]; m = self.D[name + ".M"].shape[0]; shared = SA is not None
    o = self._k_rql(inputs=[A, B, SA if shared else self._dummy, SB if shared else self._dummy, self.D[name + ".M"], self.D[name + ".b"], self.D["T_gelu32"]],
                    template=[("SAT", int(sat)), ("GELU", int(gelu)), ("SHARED", int(shared)), ("GOFF", int(goff))],
                    grid=(n * m, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(n, m), (n, m)], output_dtypes=[mx.float32, mx.float32])
    return o[0], o[1]


def _lnl(self, y, name):
    n, m = y.shape
    o = self._k_lnl(inputs=[y, self.D[name + ".g"].astype(mx.int32), self.D[name + ".beta"].astype(mx.int32), self.D["T_gelu32"]],
                    grid=(n, 1, 1), threadgroup=(64, 1, 1), output_shapes=[(n, m), (n, m)], output_dtypes=[mx.float32, mx.float32])
    return o[0], o[1]


def _trunk_limbs(self, ctx, fl, ci, q, qa):
    if not getattr(self, "limbmode", False): return _trunk_metal(self, ctx, fl, ci, q, qa)
    n = len(ctx); D = self.D
    self._q = mx.array(q.astype(np.int32))
    Xh, Xl = self._k_tin(inputs=[mx.array(np.ascontiguousarray(ctx.astype(np.int16)).reshape(n, 448)), self._q, mx.array(qa.astype(np.int32)).reshape(n, 128),
                                 mx.array(fl.astype(np.int32)), D["T_log1p32"], D["T_log232"]],
                         template=[("CI", int(ci))], grid=(n * 713, 1, 1), threadgroup=(256, 1, 1),
                         output_shapes=[(n, 713), (n, 713)], output_dtypes=[mx.float32, mx.float32])
    for i in range(self.cfg["tdepth"]):
        Wc = D[f"t.{i}.Wcat"]
        y = self._rq_metal(Xh @ Wc, Xl @ Wc, f"t.{i}", True, False)            # int32 (LN needs the full row)
        Xh, Xl = _lnl(self, y, f"tn.{i}")
    self._hXh, self._hXl = Xh, Xl
    self._SA = Xh @ self._h_cat; self._SB = Xl @ self._h_cat
    return Xh                                                             # opaque handle for the codec (heads use the limbs)


def _head_limbs(self, h, cur, q, g):
    if not getattr(self, "limbmode", False): return _head_metal(self, h, cur, q, g)
    n = self._hXh.shape[0]; known = self.known[g][None, :].astype(mx.int32)
    d = mx.array(cur.astype(np.int32)) * self._q * known
    hf = mx.concatenate([self.feat32(d), mx.broadcast_to(known * 256, (n, 64)), mx.broadcast_to(self.group_eye[g][None].astype(mx.int32), (n, C.NG))], axis=1)
    Xh, Xl = self._split(hf); Wc = self._hf_cat[g]
    Zh, Zl = _rql(self, Xh @ Wc, Xl @ Wc, f"h_in.{g}", True, True, self._SA, self._SB, g)
    for j in range(self.cfg["hdepth"] - 1):
        Wc = self.D[f"h_mid.{g}.{j}.Wcat"]; Zh, Zl = _rql(self, Zh @ Wc, Zl @ Wc, f"h_mid.{g}.{j}", True, True)
    return (Zh, Zl)


_stage1_orig = IntNetMX.stage1; _tail_orig = IntNetMX.tail_rows


def _stage1_limbs(self, z, g):
    if not isinstance(z, tuple): return _stage1_orig(self, z, g)
    Zh, Zl = z; Wc = self.D[f"h_out.{g}.Wcat"]
    return self._rq_metal(Zh @ Wc, Zl @ Wc, f"h_out.{g}", False, False).reshape(Zh.shape[0], F.NPOS[g], K1 + 1)


def _tail_limbs(self, z, rows, g):
    if not isinstance(z, tuple): return _tail_orig(self, z, rows, g)
    Zh, Zl = z; npos = F.NPOS[g]; r = mx.array(rows.astype(np.int32))
    bi = r // npos; pos = mx.take(self.posg[g], r % npos)
    pe = mx.take(self.D["pos_emb"], pos, axis=0).astype(mx.int32); Ph, Pl = self._split(pe)
    Xh = mx.concatenate([mx.take(Zh, bi, axis=0), Ph], axis=1); Xl = mx.concatenate([mx.take(Zl, bi, axis=0), Pl], axis=1)
    Wc = self.D["t1.Wcat"]; Th, Tl_ = _rql(self, Xh @ Wc, Xl @ Wc, "t1", True, True)
    Wc = self.D["t2.Wcat"]
    return self._rq_metal(Th @ Wc, Tl_ @ Wc, "t2", False, False)


IntNetMX.enable_limbs = enable_limbs
IntNetMX._trunk2 = _trunk_limbs; IntNetMX.head_hidden = _head_limbs; IntNetMX.stage1 = _stage1_limbs; IntNetMX.tail_rows = _tail_limbs


# ------------------------------------------------------------------- head-feature and tail-input kernels (limbs out)
_HF_SRC = """
    uint e = thread_position_in_grid.x;
    const int K = 197; uint i = e / K; int c = e % K;
    long v = 0;
    if (c < 128) {
        int j = c % 64;
        int grp = j == 0 ? 0 : (j < 6 ? 1 : (j < 15 ? 2 : (j < 28 ? 3 : 4)));
        long d = grp < G ? (long)cur[i * 64 + j] * (long)q[i * 64 + j] : 0;
        if (c < 64) { v = d > 32767 ? 32767 : (d < -32767 ? -32767 : d); }
        else { long a = d < 0 ? -d : d; if (a > 1048575) a = 1048575; long t = (long)Tl[a]; v = d > 0 ? t : (d < 0 ? -t : 0); }
    } else if (c < 192) {
        int j = c - 128; int grp = j == 0 ? 0 : (j < 6 ? 1 : (j < 15 ? 2 : (j < 28 ? 3 : 4)));
        v = grp < G ? 256 : 0;
    } else { v = (c - 192) == G ? 256 : 0; }
    limbs(v, outh, outl, e);
"""
_TAILIN_SRC = """
    uint e = thread_position_in_grid.x;
    int K = Zh_shape[1] + PD; uint t = e / K; int c = e % K;
    int r = rows[t]; int bi = r / NPOS; int p = posg[r % NPOS];
    if (c < Zh_shape[1]) { outh[e] = Zh[bi * Zh_shape[1] + c]; outl[e] = Zl[bi * Zh_shape[1] + c]; }
    else { limbs((long)pe[p * PD + (c - Zh_shape[1])], outh, outl, e); }
"""


def enable_limbs2(self):
    self.enable_limbs()
    self._k_hf = mx.fast.metal_kernel(name="int_hf", input_names=["cur", "q", "Tl"], output_names=["outh", "outl"], source=_HF_SRC, header=_HDR + _LIMB)
    self._k_tail = mx.fast.metal_kernel(name="int_tailin", input_names=["Zh", "Zl", "rows", "posg", "pe"], output_names=["outh", "outl"],
                                        source=_TAILIN_SRC, header=_HDR + _LIMB)
    self._pe32 = self.D["pos_emb"].astype(mx.int32)
    self.limbs2 = True


_head_l1 = IntNetMX.head_hidden; _tail_l1 = IntNetMX.tail_rows


def _head_limbs2(self, h, cur, q, g):
    if not getattr(self, "limbs2", False): return _head_l1(self, h, cur, q, g)
    n = self._hXh.shape[0]
    Hh, Hl = self._k_hf(inputs=[mx.array(cur.astype(np.int32)), self._q, self.D["T_log1p32"]], template=[("G", int(g))],
                        grid=(n * 197, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(n, 197), (n, 197)], output_dtypes=[mx.float32, mx.float32])
    Wc = self._hf_cat[g]
    Zh, Zl = _rql(self, Hh @ Wc, Hl @ Wc, f"h_in.{g}", True, True, self._SA, self._SB, g)
    for j in range(self.cfg["hdepth"] - 1):
        Wc = self.D[f"h_mid.{g}.{j}.Wcat"]; Zh, Zl = _rql(self, Zh @ Wc, Zl @ Wc, f"h_mid.{g}.{j}", True, True)
    return (Zh, Zl)


def _tail_limbs2(self, z, rows, g):
    if not (getattr(self, "limbs2", False) and isinstance(z, tuple)): return _tail_l1(self, z, rows, g)
    Zh, Zl = z; m = len(rows); PD = self._pe32.shape[1]; K = Zh.shape[1] + PD
    Xh, Xl = self._k_tail(inputs=[Zh, Zl, mx.array(rows.astype(np.int32)), self.posg[g], self._pe32], template=[("NPOS", F.NPOS[g]), ("PD", PD)],
                          grid=(m * K, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(m, K), (m, K)], output_dtypes=[mx.float32, mx.float32])
    Wc = self.D["t1.Wcat"]; Th, Tl_ = _rql(self, Xh @ Wc, Xl @ Wc, "t1", True, True)
    Wc = self.D["t2.Wcat"]
    return self._rq_metal(Th @ Wc, Tl_ @ Wc, "t2", False, False)


IntNetMX.enable_limbs2 = enable_limbs2; IntNetMX.head_hidden = _head_limbs2; IntNetMX.tail_rows = _tail_limbs2
