"""Vendored liblzma vs Python's lzma: tc_xz_compress must equal lzma.compress(x, preset=9 | PRESET_EXTREME) byte for
byte, and tc_xz_decompress must invert it. Inputs: the metadata of photos (headers + tails, progressive pieces) and
synthetic data (empty, tiny, random, repetitive, > 1 MB)."""
import ctypes, lzma, random, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; SRC = HERE.parent
sys.path.insert(0, str(SRC.parent / "tabcodec"))
import common as C, codec_fast as K
lib = ctypes.CDLL(str(SRC / "build/libtabc.dylib")); libc = ctypes.CDLL(None); libc.free.argtypes = [ctypes.c_void_p]
for fn in ("tc_xz_compress", "tc_xz_decompress"):
    getattr(lib, fn).argtypes = [ctypes.c_char_p, ctypes.c_int64, ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)), ctypes.POINTER(ctypes.c_int64)]
def call(fn, x):
    o = ctypes.POINTER(ctypes.c_uint8)(); n = ctypes.c_int64()
    if getattr(lib, fn)(x, len(x), ctypes.byref(o), ctypes.byref(n)): return None
    r = ctypes.string_at(o, n.value); libc.free(o); return r
n_photos = int(sys.argv[1]) if len(sys.argv) > 1 else 40
_, test = C.split(); inputs = []
for name in test[:n_photos]:
    r, _ = K.prepare(C.SRC / name)
    if r: inputs.append((name, r[4]))
rng = random.Random(1)
inputs += [("empty", b""), ("1 byte", b"x"), ("random 100k", bytes(rng.getrandbits(8) for _ in range(100000))),
           ("repetitive 3 MB", b"cuneiform tablet " * 180000), ("mixed", bytes(rng.choice(b"\xff\x00ab") for _ in range(70000)))]
bad = 0
for label, x in inputs:
    want = lzma.compress(x, preset=9 | lzma.PRESET_EXTREME); got = call("tc_xz_compress", x); back = call("tc_xz_decompress", want)
    ok = got == want and back == x
    bad += not ok
    if not ok: print("BAD", label, len(x), None if got is None else len(got), len(want), back == x)
print(f"{len(inputs)} inputs ({n_photos} photos' metadata + synthetic): {'ALL BYTE-IDENTICAL' if not bad else f'{bad} differ'}")
sys.exit(1 if bad else 0)
