#!/usr/bin/env python3
"""A trained FastNet2 checkpoint (float or fake-quantised latent weights: train_v2.py / train_ring2.py) -> the integer
model (intnet.build) -> OUT_DIR/model.npz (+ .SHA256, SHA256) and the C core's model.bin.
The trunk's first layer decides the decode order: 713 inputs = row-parallel (fastC-int-v1 layout); 971 = CHECKERBOARD
(train_ring2.py CHECKER=1: + feat(L*q), feat(R*q), flag L, flag R), recorded as cfg "checker": 1.
Formats:
  (default)  int16 weights (fastC-int-v1 numerics): W_int = round(W * 32767 / max|W_o|) from the latent weights.
  --w8a16    8-bit weights on the TRAINING grid of a QUANT=w8a16 checkpoint (qmodel.fq_w): per output channel, in float32
             exactly as fq_w computes it, s = 127 / (max|W_o| + 1e-12), W_int = round(W * s); checked: W_int / s equals
             fq_w(W) elementwise for every layer. M = round(2^32 / s). Every Linear (t.*, h_in.*, h_mid.*, h_out.*, t1,
             t2: what qmodel.apply_quant wraps) is 8-bit; pos_emb, LayerNorm and the biases as in int16. cfg "format":
             "w8a16"; model.bin magic TCMODEL2 with int8 weight tensors.
Usage: export_ckpt.py [--w8a16] CKPT_DIR OUT_DIR   (needs mlx to read the safetensors, and scipy)"""
import json, subprocess, sys
from pathlib import Path
import numpy as np
import mlx.core as mx
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent / "tabcodec"))
import intnet as I
args = [a for a in sys.argv[1:] if a != "--w8a16"]; W8 = "--w8a16" in sys.argv
ck, od = Path(args[0]), Path(args[1]); od.mkdir(parents=True, exist_ok=True)
cfg0 = json.load(open(ck / "final.json")); RAW = mx.load(str(ck / "best.safetensors"))
P = {k: np.array(v, np.float64) for k, v in RAW.items()}
cfg = {k: cfg0[k] for k in ("trunk", "tdepth", "head", "hdepth")}
k0 = P["t.0.weight"].shape[1]
if k0 == I.TRUNK_IN + I.CB_EXTRA: cfg["checker"] = 1
elif k0 != I.TRUNK_IN: sys.exit(f"t.0 has {k0} inputs: neither row-parallel ({I.TRUNK_IN}) nor checkerboard ({I.TRUNK_IN + I.CB_EXTRA})")
wq = None; info = {}
if W8:
    if cfg0.get("quant") != "w8a16": sys.exit(f"--w8a16 needs a QUANT=w8a16 checkpoint (final.json quant = {cfg0.get('quant')!r})")
    def fq_w(W):                                                   # qmodel.fq_w, forward value (stop_gradient is the identity)
        s = 127.0 / (mx.max(mx.abs(W), axis=1, keepdims=True) + 1e-12)
        return W + (mx.round(W * s) / s - W)
    wq = {}
    for name in I.linear_names(P):
        W = RAW[name + ".weight"]; assert W.dtype == mx.float32, (name, W.dtype)
        s = 127.0 / (mx.max(mx.abs(W), axis=1, keepdims=True) + 1e-12); q = mx.round(W * s)
        same = mx.array_equal(q / s, fq_w(W)).item()
        if not same: sys.exit(f"{name}: W_int / s differs from fq_w(W)")
        Wi = np.array(q).astype(np.int64); assert np.array_equal(Wi.astype(np.float32), np.array(q)) and np.abs(Wi).max() <= 127
        wq[name] = (Wi, np.array(s, np.float32)[:, 0].astype(np.float64))
    info = dict(w8a16_layers=len(wq), w8a16_grid_checked="W_int / s == fq_w(W) on every layer")
M = I.build(P, cfg, wq); h = I.save(M, od / "model.npz"); (od / "SHA256").write_text(h + "  model.npz\n")
subprocess.run([sys.executable, str(HERE / "export_model.py"), str(od / "model.npz"), str(od / "model.bin")], check=True)
print(json.dumps(dict(out=str(od), cfg=M["cfg"], sha256=h, **info)))
