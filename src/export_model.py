#!/usr/bin/env python3
"""Export an integer tabcodec model (model.npz, as written by intnet.save) to the C core's flat format.

  export_model.py weights/fastC-int-v1/model.npz weights/fastC-int-v1/model.bin

model.bin, little-endian:
  "TCMODEL1" | sha256(model.npz) 32 B | u32 len + cfg JSON | u32 count |
  count x ( u16 len + name | u8 dtype (1 int16, 2 int32, 3 int8) | u8 ndim | u32 dims[ndim] | data ) |
  sha256 of all preceding bytes 32 B
Every tensor is stored in the narrowest of int16 / int32 that holds it exactly (checked); the C loader refuses a file
whose trailing sha256 doesn't match.
Format "w8a16" (cfg "format", intnet.py): magic "TCMODEL2" (so readers without int8 tensors refuse it) and the ".W"
weight tensors stored as int8 (dtype 3); everything else as above. int16 models are written exactly as before."""
import hashlib, json, struct, sys
import numpy as np

src, dst = sys.argv[1], sys.argv[2]
raw = open(src, "rb").read(); z = np.load(src)
cfg = json.loads(str(z["cfg"]))
fmt = cfg.get("format", "int16")
if fmt not in ("int16", "w8a16"): sys.exit(f"unknown model format {fmt!r}")
out = bytearray(b"TCMODEL2" if fmt == "w8a16" else b"TCMODEL1") + hashlib.sha256(raw).digest()
cj = json.dumps(cfg, sort_keys=True).encode(); out += struct.pack("<I", len(cj)) + cj
names = sorted(k for k in z.files if k != "cfg"); out += struct.pack("<I", len(names))
for k in names:
    a = z[k].astype(np.int64)
    if fmt == "w8a16" and k.endswith(".W"):
        if a.min() < -127 or a.max() > 127: sys.exit(f"{k}: w8a16 weights outside [-127, 127]")
        dt, code = np.int8, 3
    elif a.min() >= -32768 and a.max() <= 32767: dt, code = np.int16, 1
    elif a.min() >= -(1 << 31) and a.max() < (1 << 31): dt, code = np.int32, 2
    else: sys.exit(f"{k}: values outside int32")
    b = a.astype(dt)
    assert (b.astype(np.int64) == a).all()
    nb = k.encode(); out += struct.pack("<H", len(nb)) + nb + struct.pack("<BB", code, a.ndim) + struct.pack(f"<{a.ndim}I", *a.shape)
    out += np.ascontiguousarray(b).astype("<" + np.dtype(dt).str[1:]).tobytes()
out += hashlib.sha256(bytes(out)).digest()
open(dst, "wb").write(bytes(out))
print(f"{dst}: {len(names)} tensors, {len(out)} bytes, source sha256 {hashlib.sha256(raw).hexdigest()}")
