"""FastNet2: FastNet with a FACTORISED output (speed pass, 12-08). The micro-benchmark showed the 87-class softmax per
coefficient costs ~70% of a decode step (94 ms vs trunk 22 ms at 50k blocks), whatever the model size.
- Group head g emits, per position, 10 STAGE-1 logits: the 9 smallest-magnitude classes in codec order
  (0, +1, -1, +2, -2, +3, -3, +4, -4) + TAIL.
- A TAIL module emits 78 logits (the remaining classes, in codec slot order) only for the (block, position) pairs that
  need them: input = the head's last hidden state of that block + an embedding of the zigzag position.
Likelihood = P(stage-1 symbol) x P(tail class | TAIL), i.e. exactly the two-stage code the codec writes.
"""
import mlx.core as mx
import mlx.nn as nn
import numpy as np

import common as C
import model_fast as F

K1 = 9; NT = C.NC - K1
_rep = np.zeros(C.NC); _rep[:C.NX] = np.abs(np.arange(-31, 32)) * 2 + (np.arange(-31, 32) < 0)
_rep[C.NX:C.NX + 2 * C.NB] = 100 + np.arange(2 * C.NB); _rep[C.NX + 2 * C.NB:] = 1000 + np.arange(2)
PERM = np.argsort(_rep, kind="stable"); INV = np.argsort(PERM)          # same slot order as codec_fast
INV_MX = mx.array(INV)


class FastNet2(F.FastNet):
    def __init__(self, trunk=256, tdepth=3, head=128, hdepth=2, tail_hidden=128, pos_dim=16):
        super().__init__(trunk, tdepth, head, hdepth)
        self.h_out = [nn.Linear(head, F.NPOS[g] * (K1 + 1)) for g in range(C.NG)]
        self.pos_emb = nn.Embedding(64, pos_dim)
        self.t1 = nn.Linear(head + pos_dim, tail_hidden); self.t2 = nn.Linear(tail_hidden, NT)

    def head_hidden(self, h, hf, g):
        z = nn.gelu(self.h_in[g](mx.concatenate([h, hf.astype(h.dtype)], axis=1)))
        for L in self.h_mid[g]:
            z = nn.gelu(L(z))
        return z

    def stage1(self, z, g):
        return self.h_out[g](z).reshape(z.shape[0], F.NPOS[g], K1 + 1).astype(mx.float32)

    def tail(self, z_rows, pos_idx):
        """z_rows (m, head) hidden states, pos_idx (m,) zigzag positions -> (m, NT) logits"""
        x = mx.concatenate([z_rows, self.pos_emb(pos_idx).astype(z_rows.dtype)], axis=1)
        return self.t2(nn.gelu(self.t1(x))).astype(mx.float32)


def bits_group(net, z, g, cls_g):
    """exact two-stage bits for group g; cls_g (B, npos) ORIGINAL class indices"""
    slot = mx.take(INV_MX, cls_g.astype(mx.int32))                            # codec slot
    s1 = mx.minimum(slot, K1)
    l1 = net.stage1(z, g); lp1 = l1 - mx.logsumexp(l1, axis=-1, keepdims=True)
    b = -mx.take_along_axis(lp1, s1[..., None], axis=-1)[..., 0].sum(1)
    # tail term for every (row, position) with slot >= K1; computed densely here (training), masked
    B, npos = cls_g.shape
    zr = mx.repeat(z[:, None, :], npos, axis=1).reshape(B * npos, -1)
    pos = mx.broadcast_to(mx.array(F.POS[g])[None, :], (B, npos)).reshape(-1)
    lt = net.tail(zr, pos); lpt = lt - mx.logsumexp(lt, axis=-1, keepdims=True)
    ts = mx.maximum(slot.reshape(-1) - K1, 0)
    tb = -mx.take_along_axis(lpt, ts[:, None], axis=-1)[:, 0]
    tb = (tb * (slot.reshape(-1) >= K1)).reshape(B, npos).sum(1)
    return (b + tb) / np.log(2.0)
