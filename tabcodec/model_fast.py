"""Fast variant of the block model (speed pass, 12-07): row-parallel and band-friendly.
- TRUNK, once per block, on context a row-parallel decoder has: AL, A, AR (row above; zeroed at band tops), AUX1
  (co-located luma, for chroma), AUX2 (co-located Cb, for Cr), this component's quant table, flags, component.
  No left neighbour, so a whole row (of every band of every photo in a chunk) decodes in one step.
- GROUP HEADS g = 0..4, each on [trunk, this block's already-coded groups (masked), one-hot g], each outputting logits
  only for its own positions (|G0|=1, |G1|=5, |G2|=9, |G3|=13, |G4|=36).
Context channel layout follows common.contexts: [AL, A, AR, L, CUR, AUX1, AUX2]; L (index 3) is ignored.
"""
import mlx.core as mx
import mlx.nn as nn
import numpy as np

import common as C

NPOS = [int((C.GROUP == g).sum()) for g in range(C.NG)]
POS = [np.where(C.GROUP == g)[0] for g in range(C.NG)]
POS_MX = [mx.array(p) for p in POS]
GROUP = mx.array(C.GROUP)
TRUNK_IN = 5 * 64 * 2 + 64 + 6 + 3
HEAD_IN_CUR = 64 * 2 + 64 + C.NG


def _feat(d):
    return mx.concatenate([d / 256.0, mx.sign(d) * mx.log1p(mx.abs(d) / 4.0)], axis=-1)


def trunk_features(ctx, fl, comp, q, qa):
    x = ctx.astype(mx.float32)
    B = ctx.shape[0]
    nb = mx.stack([x[:, 0], x[:, 1], x[:, 2]], 1) * q[:, None]                 # AL, A, AR dequantised
    aux = x[:, 5:7] * qa                                                       # AUX1 (luma table), AUX2 (Cb table)
    blocks = mx.concatenate([nb, aux], axis=1)                                 # (B, 5, 64)
    flg = mx.concatenate([fl[:, :3], fl[:, 4:6]], axis=1).astype(mx.float32)  # drop the L flag
    return mx.concatenate([_feat(blocks).reshape(B, -1), mx.log2(q), flg, mx.zeros((B, 1)), mx.eye(3)[comp]], axis=1)


def head_features(cur, q, g):
    """cur (B,64) quantised current block (only groups < g are used); g python int"""
    known = (GROUP < g).astype(mx.float32)[None, :]
    d = cur.astype(mx.float32) * q * known
    B = cur.shape[0]
    return mx.concatenate([_feat(d), mx.broadcast_to(known, (B, 64)), mx.broadcast_to(mx.eye(C.NG)[g][None], (B, C.NG))], axis=1)


class FastNet(nn.Module):
    def __init__(self, trunk=512, tdepth=3, head=256, hdepth=2):
        super().__init__()
        dims = [TRUNK_IN] + [trunk] * tdepth
        self.t = [nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:])]
        self.tn = [nn.LayerNorm(b) for b in dims[1:]]
        self.h_in = [nn.Linear(trunk + HEAD_IN_CUR, head) for _ in range(C.NG)]
        self.h_mid = [[nn.Linear(head, head) for _ in range(hdepth - 1)] for _ in range(C.NG)]
        self.h_out = [nn.Linear(head, NPOS[g] * C.NC) for g in range(C.NG)]

    def trunk(self, f):
        h = f.astype(self.t[0].weight.dtype)
        for L, Nm in zip(self.t, self.tn):
            h = nn.gelu(Nm(L(h)))
        return h

    def head(self, h, hf, g):
        z = nn.gelu(self.h_in[g](mx.concatenate([h, hf.astype(h.dtype)], axis=1)))
        for L in self.h_mid[g]:
            z = nn.gelu(L(z))
        return self.h_out[g](z).reshape(h.shape[0], NPOS[g], C.NC).astype(mx.float32)


def group_bits(logits, cls_g):
    """logits (B, npos, NC), cls_g (B, npos) -> bits per row (B,)"""
    lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    picked = mx.take_along_axis(lp, cls_g[..., None].astype(mx.int32), axis=-1)[..., 0]
    return -picked.sum(1) / np.log(2.0)
