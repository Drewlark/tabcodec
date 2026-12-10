"""CHECKERBOARD order, three implementations: the numpy reference (codec_fast + intnet), the C CPU backend and Metal
must write byte-identical chunks with a checkerboard model, and each must decode every chunk sha256-exactly. Also: a
row-parallel model must refuse the checkerboard chunk (and the checkerboard model a row-parallel chunk).
Usage: test_checker.py MODEL_DIR (model.npz + model.bin) JPEG...   [TC_SKIP_NUMPY=1: C backends only]
Exit 0 only if everything holds."""
import hashlib, json, os, subprocess, sys, tempfile, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; SRC = HERE.parent; TABC = SRC / __import__("os").environ.get("TC_BUILD", "build") / "tabc"   # TC_BUILD=DIR: src/DIR/tabc
sys.path.insert(0, str(SRC.parent / "tabcodec"))
import codec_fast as K
md = Path(sys.argv[1]); photos = [Path(p) for p in sys.argv[2:]]; ROWM = SRC.parent / "weights/fastC-int-v1/model.bin"
sha = lambda b: hashlib.sha256(b).hexdigest(); want = {p.name: sha(p.read_bytes()) for p in photos}; ok = True
td = Path(tempfile.mkdtemp(prefix="tc_cb_")); blobs = {}; MB = sum(p.stat().st_size for p in photos) / 1e6

def tabc(*a):
    return subprocess.run([str(TABC)] + [str(x) for x in a], capture_output=True, text=True)
def report(label, good, extra=""):
    global ok; ok &= bool(good); print(f"  {'OK ' if good else 'BAD'} {label} {extra}", flush=True)

for be in ("cpu", "metal"):
    t = time.time(); r = tabc("encode", "--backend", be, "--model", md / "model.bin", "-o", td / f"{be}.njf", *photos)
    report(f"{be} encode", r.returncode == 0 and not json.loads(r.stdout)["skipped"], f"{time.time() - t:.1f} s {r.stderr[-200:]}")
    if r.returncode == 0: blobs[be] = (td / f"{be}.njf").read_bytes()
if os.environ.get("TC_SKIP_NUMPY") != "1":
    net = K.load_int_net(md / "model.npz", "numpy"); t = time.time()
    blobs["numpy"], _ = K.encode_chunk(photos, net, 32); report("numpy encode", True, f"{time.time() - t:.1f} s")
    (td / "numpy.njf").write_bytes(blobs["numpy"])
    t = time.time(); dec = K.decode_chunk(blobs["numpy"], net, 32)
    report("numpy decode", all(sha(dec.get(n, b"")) == h for n, h in want.items()), f"{time.time() - t:.1f} s")
ref = next(iter(blobs.values()), b"")
L = int.from_bytes(ref[4:8], "big"); idx = json.loads(ref[8:8 + L]) if ref else {}
report("index order field", idx.get("order") == "checker" and idx.get("v") == 3, json.dumps({k: idx.get(k) for k in ("v", "order")}))
report("chunks byte-identical across " + " / ".join(blobs), len(blobs) >= 2 and all(b == ref for b in blobs.values()), f"({len(ref)} bytes, {len(ref) / 1e6 / MB:.3f} of the JPEGs)")
for be in ("cpu", "metal"):
    t = time.time(); r = tabc("decode", "--backend", be, "--model", md / "model.bin", "--sha256", td / f"{'numpy' if 'numpy' in blobs else be}.njf")
    got = dict(reversed(l.split("  ", 1)) for l in r.stdout.strip().splitlines()) if r.returncode == 0 else {}
    report(f"{be} decode", got == want, f"{sum(got.get(n) == h for n, h in want.items())}/{len(want)} sha256-exact, {time.time() - t:.1f} s")
r = tabc("decode", "--backend", "cpu", "--model", ROWM, "--sha256", td / "cpu.njf")
report("row-parallel model refuses the checkerboard chunk", r.returncode != 0, r.stderr.strip()[-80:])
r = tabc("encode", "--backend", "cpu", "-o", td / "row.njf", photos[0]); r2 = tabc("decode", "--backend", "cpu", "--model", md / "model.bin", "--sha256", td / "row.njf")
report("checkerboard model refuses a row-parallel chunk", r.returncode == 0 and r2.returncode != 0, r2.stderr.strip()[-80:])
for f in td.iterdir(): f.unlink()
td.rmdir(); print("CHECKERBOARD OK" if ok else "CHECKERBOARD FAILED"); sys.exit(0 if ok else 1)
