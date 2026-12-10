"""MLP over a block's causal context -> 59-way class logits for every coefficient position (loss only on the group
being coded). Features (all from what the decoder already has):
  7 context blocks (AL, A, AR, L, CUR-masked-to-earlier-groups, AUX1 luma, AUX2 Cb), dequantised by their own tables:
  linear (x / 256) and signed log (sign * log1p(|x| / 4)); log2 of this component's quant table; availability flags;
  component one-hot; group one-hot; the known-position mask.
"""
import mlx.core as mx
import mlx.nn as nn
import numpy as np

import common as C

GROUP = mx.array(C.GROUP)
NFEAT = 7 * 64 * 2 + 64 + 6 + 3 + C.NG + 64


def features(ctx, fl, comp, q, qa, g):
    """ctx (B,7,64) int16; fl (B,6); comp (B,) int; q (B,64) this comp's table; qa (B,2,64) luma/Cb tables; g (B,)"""
    x = ctx.astype(mx.float32)
    known = (GROUP[None, :] < g[:, None]).astype(mx.float32)                           # (B,64)
    scale = mx.concatenate([mx.repeat(q[:, None], 5, axis=1), qa], axis=1)             # (B,7,64)
    d = x * scale
    d = mx.concatenate([d[:, :4], (d[:, 4] * known)[:, None], d[:, 5:]], axis=1)
    lin = d / 256.0
    slog = mx.sign(d) * mx.log1p(mx.abs(d) / 4.0)
    B = ctx.shape[0]
    return mx.concatenate([lin.reshape(B, -1), slog.reshape(B, -1), mx.log2(q), fl.astype(mx.float32),
                           mx.eye(3)[comp], mx.eye(C.NG)[g], known], axis=1)


class Net(nn.Module):
    def __init__(self, hidden=1024, depth=3):
        super().__init__()
        dims = [NFEAT] + [hidden] * depth
        self.layers = [nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:])]
        self.norms = [nn.LayerNorm(b) for b in dims[1:]]
        self.out = nn.Linear(hidden, 64 * C.NC)

    def __call__(self, f):
        h = f
        for L, Nm in zip(self.layers, self.norms):
            h = nn.gelu(Nm(L(h)))
        return self.out(h).reshape(f.shape[0], 64, C.NC)


def bits(logits, cls, g):
    """-log2 p(class) summed over the positions of group g, per row (B,)"""
    lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    picked = mx.take_along_axis(lp, cls[..., None].astype(mx.int32), axis=-1)[..., 0]  # (B,64)
    m = (GROUP[None, :] == g[:, None]).astype(mx.float32)
    return -(picked * m).sum(1) / np.log(2.0)
