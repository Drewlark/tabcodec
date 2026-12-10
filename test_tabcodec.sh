#!/bin/bash
# Self-test on a temporary copy of 10 tablet photos (8 baseline + 2 progressive JPEGs when available) from the folder in
# $TABCODEC_PHOTOS. Deletes its temp dir at the end. PY=<python with numpy, numba, jpeglib> (default python3); MLX optional.
set -u
make -s -C "$(dirname "$0")/src" >/dev/null || { echo "build failed"; exit 1; }
PY=${PY:-python3}
[ -d "${TABCODEC_PHOTOS:-}" ] || { echo "set TABCODEC_PHOTOS to a folder of tablet JPEGs"; exit 1; }
T=$(mktemp -d); mkdir -p $T/src
$PY - "$T/src" <<'PYEOF'
import sys, shutil, random
sys.path.insert(0, "tabcodec")
import common as C, jpegcodec as JC
names = sorted(p.name for p in C.SRC.iterdir() if p.suffix.lower() == ".jpg"); r = random.Random(3); base, prog = [], []
for n in r.sample(names, min(200, len(names))):
    info = JC.parse(open(C.SRC / n, "rb").read())
    (base if JC.supported(info) else prog).append(n)
    if len(base) >= 8 and len(prog) >= 2: break
for n in base[:8] + prog[:2]: shutil.copy(C.SRC / n, sys.argv[1])
print("sample:", base[:8], "progressive:", prog[:2])
PYEOF
echo "== pack";   $PY tabcodec.py pack $T/src $T/arch --chunk 5 | tail -3; echo "exit=$?"
echo "== verify (metal, the default)"; $PY tabcodec.py verify $T/arch; echo "exit=$?"
echo "== verify (C cpu)"; $PY tabcodec.py verify $T/arch --backend cpu; echo "exit=$?"
if $PY -c "import mlx.core" 2>/dev/null; then echo "== verify (MLX gpu)"; $PY tabcodec.py verify $T/arch --backend gpu; echo "exit=$?"; fi
echo "== verify (numpy backend, MLX blocked: the archival decoder)"
$PY -c "import sys, runpy; sys.modules.update({'mlx': None, 'mlx.core': None, 'mlx.nn': None}); sys.argv = ['tabcodec.py', 'verify', '$T/arch', '--backend', 'numpy']; runpy.run_path('tabcodec.py', run_name='__main__')"; echo "exit=$?"
echo "== numpy-backend pack of 3 files must give byte-identical chunks to the metal pack"
mkdir -p $T/src3; ls $T/src | head -3 | while read f; do cp "$T/src/$f" $T/src3/; done
$PY tabcodec.py pack $T/src3 $T/arch3g --backend metal --chunk 3 | tail -1; $PY tabcodec.py pack $T/src3 $T/arch3n --backend numpy --chunk 3 | tail -1
cmp -s $T/arch3g/chunks/chunk_00000.njf $T/arch3n/chunks/chunk_00000.njf && echo "metal/numpy chunks identical: yes" || echo "metal/numpy chunks identical: NO"
echo "== checkerboard order (synthetic checkerboard model from make test): numpy / C cpu / Metal chunks identical, decodes exact, order refusals"
[ -f src/build/test_cb/model.bin ] || $PY src/tests/test_model.py --checker > /dev/null
$PY src/tests/test_checker.py src/build/test_cb $T/src3/* | tail -4; echo "exit=${PIPESTATUS[0]}"
echo "== w8a16 format (synthetic 8-bit-weight checkerboard model from make test; Metal two-limb matmuls): numpy / C cpu / Metal chunks identical, decodes exact"
[ -f src/build/test_w8_cb/model.bin ] || $PY src/tests/test_model.py --checker --w8 > /dev/null
$PY src/tests/test_checker.py src/build/test_w8_cb $T/src3/* | tail -4; echo "exit=${PIPESTATUS[0]}"
echo "== w8a16 format, row-parallel (synthetic, make test): C cpu / Metal chunks identical to numpy, decodes exact"
[ -f src/build/test_w8/model.bin ] || $PY src/tests/test_model.py --w8 > /dev/null
for be in cpu metal; do src/build/tabc encode --backend $be --model src/build/test_w8/model.bin -o $T/w8_$be.njf $T/src3/* > /dev/null; done
$PY -c "import sys; sys.path.insert(0, 'tabcodec'); import codec_fast as K; from pathlib import Path; net = K.load_int_net('src/build/test_w8/model.npz', 'numpy'); b, _ = K.encode_chunk([Path(p) for p in sys.argv[1:]], net, 32); open('$T/w8_numpy.njf', 'wb').write(b)" $T/src3/*
cmp -s $T/w8_cpu.njf $T/w8_numpy.njf && cmp -s $T/w8_metal.njf $T/w8_numpy.njf && echo "w8a16 row-parallel numpy / cpu / metal identical: yes" || echo "w8a16 row-parallel numpy / cpu / metal identical: NO"
(cd $T/src3 && shasum -a 256 *) | sort > $T/w8_want.txt
for be in cpu metal; do src/build/tabc decode --backend $be --model src/build/test_w8/model.bin --sha256 $T/w8_numpy.njf | sort | diff -q - $T/w8_want.txt > /dev/null && echo "w8a16 row-parallel $be decode exact: yes" || echo "w8a16 row-parallel $be decode exact: NO"; done
echo "== the shipped checkerboard model (v2cb-w8-v2, band 128): pack + verify"
$PY tabcodec.py pack $T/src3 $T/arch3c --model v2cb-w8-v2 --band 128 --chunk 3 | tail -1; $PY tabcodec.py verify $T/arch3c | tail -1
echo "== unpack"; $PY tabcodec.py unpack $T/arch $T/out | tail -1
n=0; for f in $T/src/*; do cmp -s "$f" "$T/out/$(basename "$f")" || { echo "DIFF $f"; n=1; }; done; echo "cmp all identical: $([ $n = 0 ] && echo yes || echo NO)"
echo "== unpack again (must refuse)"; $PY tabcodec.py unpack $T/arch $T/out 2>&1 | tail -1
echo "== flip one bit in a neural chunk (verify must fail)"
C1=$(ls $T/arch/chunks/*.njf | head -1); $PY -c "p='$C1'; b=bytearray(open(p,'rb').read()); b[len(b)//2]^=1; open(p,'wb').write(b)"
$PY tabcodec.py verify $T/arch 2>&1 | tail -2
du -sh $T/src $T/arch; rm -rf $T; echo cleaned
