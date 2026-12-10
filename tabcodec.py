#!/usr/bin/env python3
"""tabcodec: byte-exact archives of tablet-photo JPEGs with a learned coefficient codec (fastC), JXL fallback.

  tabcodec pack   SRC_DIR ARCHIVE_DIR [--chunk 10] [--band 32] [--model fastC-int-v1] [--backend metal|cpu|gpu|numpy]
  tabcodec verify ARCHIVE_DIR [--backend metal|cpu|gpu|numpy]
  tabcodec unpack ARCHIVE_DIR OUT_DIR [--backend metal|cpu|gpu|numpy]

pack:   *.jpg / *.jpeg in SRC_DIR (non-recursive). Baseline JPEGs that the codec re-encodes byte-exactly go to neural
        chunks (CHUNK photos coded together); every chunk is DECODED straight back and each file's sha256 compared with
        the original before it counts as packed. Files that fail, and progressive / unsupported files, go to JXL
        (cjxl --lossless_jpeg=1, also round-trip verified). Baseline AND progressive Huffman JPEGs are coded neurally. A file that no method reproduces is left out, named, and
        pack exits 1. Writes ARCHIVE_DIR/chunks/*.njf, jxl/*.jxl, MANIFEST.jsonl, SUMMARY.json. NEVER touches SRC_DIR.
verify: checks every archive file's own sha256 (bit rot), decodes everything, compares with the manifest. Exit 0 = all ok.
unpack: decodes into OUT_DIR via temp files + rename, sha256-checked; never overwrites an existing file.
Determinism: the default model fastC-int-v1 is INTEGER inference: the probability tables are exact integers, so
the numpy backend (CPU, any machine, no MLX needed) and the gpu backend (MLX + Metal on Apple silicon, ~4x faster)
write and read the same bytes. Tested: identical archives and 100/100 sha256-exact decodes on the 100 held-out photos.
Float models (legacy; none included) are read only on the gpu backend and need the same MLX version and kind of Apple GPU
as at pack time. Needs numba, jpeglib, numpy (+ MLX for the gpu backend); cjxl/djxl for the JXL fallback; the C core
(src/build/tabc) for the metal and cpu backends.
"""
import argparse, hashlib, json, os, platform, shutil, subprocess, sys, tempfile, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TABC = HERE / "src/build/tabc"                                     # the C core (make -C src); backends metal / cpu
C_BACKENDS = ("metal", "cpu")
sys.path.insert(0, str(HERE / "tabcodec"))
EXTS = (".jpg", ".jpeg", ".JPG", ".JPEG")


def sha256_bytes(b): return hashlib.sha256(b).hexdigest()
def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def have_mlx():
    try:
        import mlx.core  # noqa: F401
        return True
    except ImportError:
        return False


def env_info():
    mlx = None
    if have_mlx():
        import mlx.core as mx
        mlx = mx.__version__
    chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip() or platform.machine()
    return {"mlx": mlx, "chip": chip, "python": platform.python_version()}


def tabc(args, **kw):
    if not TABC.exists(): sys.exit(f"{TABC} not built: run make -C {HERE / 'src'}")
    return subprocess.run([str(TABC)] + [str(a) for a in args], capture_output=True, **kw)


def tabc_model(name):
    """the C core's model file for an integer model (exported from model.npz, whose sha256 it carries)"""
    wd = HERE / "weights" / name
    if not (wd / "model.npz").exists(): sys.exit(f"the {name} weights are not an integer model; the C core reads integer models only")
    if not (wd / "model.bin").exists(): sys.exit(f"{wd / 'model.bin'} missing: run make -C {HERE / 'src'}")
    return wd / "model.bin"


def load_model(name, backend):
    """returns (net, weights sha256, integer?). Integer models (model.npz) run on 'numpy' or 'gpu' with identical
    tables; float models (best.safetensors, legacy) only on the GPU."""
    wd = HERE / "weights" / name
    want = (wd / "SHA256").read_text().split()[0]
    integer = (wd / "model.npz").exists()
    got = sha256_file(wd / ("model.npz" if integer else "best.safetensors"))
    if got != want:
        sys.exit(f"weights {name}: sha256 mismatch ({got} != {want}); refusing to use them")
    if backend == "gpu" or not integer:
        if not have_mlx(): sys.exit("the gpu backend (and any float model) needs MLX; use --backend numpy with an integer model")
        import mlx.core as mx
        mx.set_cache_limit(1 << 30)
    import codec_fast as K
    if integer:
        if backend == "gpu":
            net = K.load_int_net(wd / "model.npz", "mx"); net.enable_compile(); net.enable_limbs2()
        else:
            net = K.load_int_net(wd / "model.npz", "numpy")
        return net, want, True
    net, band = K.load_net(wd, fp16=True)
    return net, want, False


def jxl_roundtrip(src, dst_jxl):
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / "x.jxl"; back = Path(td) / "x.jpg"
        r = subprocess.run(["cjxl", "--lossless_jpeg=1", "-e", "7", "--quiet", str(src), str(tmp)], capture_output=True, text=True)
        if r.returncode: return False, "cjxl: " + r.stderr[-200:]
        r = subprocess.run(["djxl", "--quiet", str(tmp), str(back)], capture_output=True, text=True)
        if r.returncode: return False, "djxl: " + r.stderr[-200:]
        if sha256_file(back) != sha256_file(src): return False, "jxl round trip not identical"
        shutil.move(str(tmp), dst_jxl)
    return True, "ok"


def cmd_pack(a):
    import codec_fast as K, jpegcodec as JC
    src, arch = Path(a.src).resolve(), Path(a.archive).resolve()
    if not src.is_dir(): sys.exit(f"not a directory: {src}")
    if arch == src or src in arch.parents: sys.exit("ARCHIVE_DIR must be outside SRC_DIR")
    if (arch / "MANIFEST.jsonl").exists(): sys.exit(f"{arch} already holds an archive")
    for d in ("chunks", "jxl"): (arch / d).mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in src.iterdir() if p.is_file() and p.suffix in EXTS)
    if not files: sys.exit("no JPEGs found")
    if a.backend in C_BACKENDS:
        wsha = (HERE / "weights" / a.model / "SHA256").read_text().split()[0]; integer = True; mbin = tabc_model(a.model)
        if sha256_file(HERE / "weights" / a.model / "model.npz") != wsha: sys.exit("weights: sha256 mismatch; refusing to use them")
    else:
        net, wsha, integer = load_model(a.model, a.backend)
    rows, neural, failed = [], [], []
    for p in files:                                                   # which files the neural coder can reproduce
        if a.backend in C_BACKENDS: neural.append(p); continue        # (the C core checks this itself and lists what it skips)
        try:
            r, why = K.prepare(p)                                     # baseline or progressive, re-encode checked
        except Exception as e:
            r, why = None, repr(e)[:100]
        (neural if r is not None else failed).append(p); del r
    t0 = time.time(); ci = 0; to_jxl = list(failed)
    i = 0
    while i < len(neural):
        group = neural[i:i + a.chunk]; i += a.chunk
        while group:
            if a.backend in C_BACKENDS:
                tmp = arch / "chunks" / ".encoding.njf"
                r = tabc(["encode", "--model", mbin, "--backend", a.backend, "--band", a.band, "-o", tmp] + group, text=True)
                if r.returncode: sys.exit(f"tabc encode failed: {r.stderr[-300:]}")
                js = json.loads(r.stdout); blob = tmp.read_bytes(); tmp.unlink()
                skipped = {d["name"] for d in js["skipped"]}
                if skipped: to_jxl += [p for p in group if p.name in skipped]; group = [p for p in group if p.name not in skipped]; continue
                st = dict(index_bytes=js["index_bytes"], per_photo=dict(zip(js["names"], js["attributed"])))
                out = _tabc_decode(blob, mbin, a.backend)
            else:
                blob, st = K.encode_chunk(group, net, a.band)
                out = K.decode_chunk(blob, net, a.band)
            bad = [p for p in group if sha256_bytes(out.get(p.name, b"")) != sha256_file(p)]
            if not bad: break
            to_jxl += bad; group = [p for p in group if p not in bad]          # re-code the chunk without them
        if not group: continue
        name = f"chunk_{ci:05d}.njf"; (arch / "chunks" / name).write_bytes(blob); ci += 1
        csha = sha256_bytes(blob); share = st["index_bytes"] / len(group)
        for p in group:
            rows.append(dict(name=p.name, bytes=p.stat().st_size, sha256=sha256_file(p), method="neural", file=f"chunks/{name}",
                             file_sha256=csha, stored_bytes=round(st["per_photo"][p.name] + share)))
        print(f"chunk {ci}: {len(group)} files verified", flush=True)
    bad_all = []
    for p in to_jxl:
        dst = arch / "jxl" / (p.name + ".jxl"); ok, why = jxl_roundtrip(p, dst)
        if ok:
            rows.append(dict(name=p.name, bytes=p.stat().st_size, sha256=sha256_file(p), method="jxl", file=f"jxl/{dst.name}",
                             file_sha256=sha256_file(dst), stored_bytes=dst.stat().st_size))
        else:
            bad_all.append((p.name, why))
    with open(arch / "MANIFEST.jsonl", "w") as f:
        for r in sorted(rows, key=lambda r: r["name"]): f.write(json.dumps(r) + "\n")
    stored = sum(f.stat().st_size for f in arch.rglob("*") if f.is_file() and f.suffix in (".njf", ".jxl"))
    summ = dict(source=str(src), files=len(files), packed=len(rows), neural=sum(r["method"] == "neural" for r in rows),
                jxl=sum(r["method"] == "jxl" for r in rows), failed=[{"name": n, "error": e} for n, e in bad_all],
                orig_bytes=sum(r["bytes"] for r in rows), stored_bytes=stored, model=a.model, weights_sha256=wsha,
                chunk=a.chunk, band=a.band, integer=integer, fp16=not integer, backend=a.backend, env=env_info(), seconds=round(time.time() - t0, 1))
    summ["saving"] = 1 - stored / summ["orig_bytes"] if rows else None
    (arch / "SUMMARY.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps({k: v for k, v in summ.items() if k != "failed"}, indent=1))
    if bad_all:
        for n, e in bad_all: print(f"  NOT PACKED {n}: {e}", file=sys.stderr)
        sys.exit(1)
    print(f"OK: all {len(rows)} files verified byte-identical ({summ['neural']} neural, {summ['jxl']} JXL). Originals untouched.")


def _tabc_decode(blob, mbin, backend):
    """decode one chunk with the C core -> {name: bytes}"""
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "c.njf"; src.write_bytes(blob); od = Path(td) / "out"; od.mkdir()
        r = tabc(["decode", "--model", mbin, "--backend", backend, "-o", od, src], text=True)
        if r.returncode: return {}
        return {f.name: f.read_bytes() for f in od.iterdir() if not f.name.startswith(".")}


def _decode_all(arch, backend, out_dir=None):
    import codec_fast as K
    summ = json.loads((arch / "SUMMARY.json").read_text()); rows = [json.loads(l) for l in open(arch / "MANIFEST.jsonl")]
    env = env_info()
    if not summ.get("integer") and (env["mlx"] != summ["env"]["mlx"] or env["chip"] != summ["env"]["chip"]):
        print(f"WARNING: float-model archive packed with {summ['env']}, now {env}; neural decoding may not be bit-identical", file=sys.stderr)
    problems = []
    for f in sorted({r["file"] for r in rows}):                       # bit rot
        want = next(r["file_sha256"] for r in rows if r["file"] == f)
        if sha256_file(arch / f) != want: problems.append((f, "archive file sha256 mismatch"))
    net = None
    def emit(r, data):
        if sha256_bytes(data) != r["sha256"]: problems.append((r["name"], "decoded sha256 mismatch")); return
        if out_dir is None: return
        dst = Path(out_dir) / r["name"]
        if dst.exists(): problems.append((r["name"], "refusing to overwrite")); return
        tmp = dst.with_name("." + dst.stem + ".part" + dst.suffix); tmp.write_bytes(data); os.replace(tmp, dst)
    for f in sorted({r["file"] for r in rows if r["method"] == "neural"}):
        if any(p[0] == f for p in problems): continue
        if backend in C_BACKENDS and summ.get("integer"):
            if net is None:
                wsha = (HERE / "weights" / summ["model"] / "SHA256").read_text().split()[0]; net = tabc_model(summ["model"])
                if wsha != summ["weights_sha256"] or sha256_file(HERE / "weights" / summ["model"] / "model.npz") != wsha:
                    sys.exit(f"weights {summ['model']} differ from the ones this archive was packed with")
            out = _tabc_decode((arch / f).read_bytes(), net, backend)
        else:
            if net is None:
                net, wsha, _ = load_model(summ["model"], "gpu" if backend in C_BACKENDS else backend)
                if wsha != summ["weights_sha256"]: sys.exit(f"weights {summ['model']} differ from the ones this archive was packed with")
            out = K.decode_chunk((arch / f).read_bytes(), net, summ["band"])
        for r in rows:
            if r["file"] == f: emit(r, out.get(r["name"], b""))
    for r in rows:
        if r["method"] != "jxl" or any(p[0] == r["file"] for p in problems): continue
        with tempfile.TemporaryDirectory() as td:
            back = Path(td) / "x.jpg"
            rr = subprocess.run(["djxl", "--quiet", str(arch / r["file"]), str(back)], capture_output=True, text=True)
            if rr.returncode: problems.append((r["name"], "djxl failed")); continue
            emit(r, back.read_bytes())
    return rows, problems


def cmd_verify(a):
    rows, problems = _decode_all(Path(a.archive).resolve(), a.backend)
    for n, e in problems: print(f"  {n}: {e}", file=sys.stderr)
    if problems: sys.exit(f"VERIFY FAILED: {len(problems)} problem(s) in {len(rows)} files")
    print(f"OK: {len(rows)} files decode byte-identically (sha256 = manifest; backend {a.backend}).")


def cmd_unpack(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows, problems = _decode_all(Path(a.archive).resolve(), a.backend, out)
    for n, e in problems: print(f"  {n}: {e}", file=sys.stderr)
    if problems: sys.exit(f"UNPACK FAILED: {len(problems)} problem(s); those files were not written")
    print(f"OK: {len(rows)} files restored to {out}, sha256 verified.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("pack"); p.add_argument("src"); p.add_argument("archive")
    p.add_argument("--chunk", type=int, default=10); p.add_argument("--band", type=int, default=32); p.add_argument("--model", default="fastC-int-v1")
    p2 = sp.add_parser("verify"); p2.add_argument("archive")
    p3 = sp.add_parser("unpack"); p3.add_argument("archive"); p3.add_argument("out")
    for q in (p, p2, p3):
        q.add_argument("--backend", choices=["metal", "cpu", "gpu", "numpy"], default="metal" if (TABC.exists() and platform.system() == "Darwin") else ("cpu" if TABC.exists() else "numpy"),
                       help="integer models: identical bytes on every backend. metal / cpu = the C core (src/); gpu = MLX; numpy = Python reference")
    a = ap.parse_args()
    {"pack": cmd_pack, "verify": cmd_verify, "unpack": cmd_unpack}[a.cmd](a)


if __name__ == "__main__":
    main()
