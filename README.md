# tabcodec

Lossless, byte-exact recompression of JPEG photographs of cuneiform tablets with a small learned model. tabcodec
re-codes a JPEG's quantised DCT coefficients with a neural probability model and a range coder, and restores the
original file **bit for bit** (sha256-identical). Files it can't handle go to JPEG XL's lossless JPEG transcoding.

On 100 held-out tablet photos (184.6 MB of JPEGs, baseline and progressive):

| method | smaller than the JPEGs | vs JPEG XL e7 |
|---|---|---|
| JPEG XL (`cjxl --lossless_jpeg=1`, effort 7) | 25.62% | (baseline) |
| tabcodec, `fastC-int-v1` (row-parallel) | 31.55% | +5.93 points |
| **tabcodec, `v2cb-w8-v2` (checkerboard, 8-bit weights, `--band 128`)** | **35.50%** | **+9.88 points [+8.89, +11.01]** |

"Points" are percentage points of the original bytes; the interval is a 95% bootstrap over photos. Decoding with the
`v2cb-w8-v2` model runs at ~3.5 MB/s on an Apple M-series Mac mini (Metal) and ~0.5 MB/s on its CPU cores. Every
number above comes from decoding the archives back and checking each file's sha256. How we got there, including what
didn't work: [docs/NOTES.md](docs/NOTES.md).

## Quick start (macOS, Apple silicon)

```bash
pip install -r requirements.txt          # numpy, numba, jpeglib
make -C src                              # the C core + Metal backend (src/build/tabc), and the models' model.bin
python3 tabcodec.py pack   PHOTOS_DIR ARCHIVE_DIR --model v2cb-w8-v2 --band 128
python3 tabcodec.py verify ARCHIVE_DIR
python3 tabcodec.py unpack ARCHIVE_DIR OUT_DIR
```

`--backend metal` (the default when the C core is built), `cpu` (the same C core, any machine) or `numpy` (the Python
reference, slow; needs only numpy, numba and jpeglib) all read and write the same bytes. JPEG XL's `cjxl` / `djxl` are
needed only for files that fall back to JXL. The default model is still `fastC-int-v1`; pass
`--model v2cb-w8-v2 --band 128` for the best one.

The C core alone: `src/build/tabc encode|decode` (see [src/README.md](src/README.md)).

## Guarantees
- `pack` never modifies or deletes anything in PHOTOS_DIR, refuses an archive inside it or one that already holds a
  manifest, and counts a file as packed only after its stored form has been decoded and its sha256 matched:
  - neural chunks are decoded straight back after encoding; a file that fails is taken out and the chunk re-encoded;
  - unsupported JPEGs (arithmetic-coded, lossless, hierarchical) and any neural failure go to JXL, also round-trip
    verified; a file no method reproduces is named and pack exits 1.
- `MANIFEST.jsonl` records each file's name, size, sha256, method, the archive file holding it and that file's sha256,
  so `verify` catches bit rot as well as decode errors. `unpack` writes through temp files, checks every sha256 and
  never overwrites. Deleting originals is deliberately not part of the tool.

## Exactness
Every number that decides a symbol is an integer computed exactly: integer weights and activations, integer
requantisation and LayerNorm, lookup tables for GELU / log / exp, an integer softmax to 16-bit tables. Matrix products
run as exact integer GEMMs: float64 BLAS on the CPU (all partial sums are integers below 2^53), and on Metal as 8-bit
limb products on the matrix units with int32 accumulation and an int64 epilogue. So the decoder's output doesn't
depend on float rounding, operation order, compiler or GPU, and the three implementations (C CPU, Metal, numpy) are
checked against each other byte for byte. Build flags forbid fast math everywhere.

## Models (`weights/`)
- `v2cb-w8-v2`: checkerboard decode order (two passes per block row; the second pass sees each block's left and right
  neighbours), 8-bit weights on the grid it was trained with, 0.8M parameters. Use with `--band 128`.
- `fastC-int-v1`: the first integer model (row-parallel, int16 weights); the CLI default, kept so its archives stay
  readable.
- An archive records its model's sha256 and decode order; the tool refuses weights whose checksum differs. Keep a copy
  of the code and weights with any archive.

## Limits
- Memory: the C core needs ~4-5 GB for a chunk of 10 photos; the numpy reference much more (~16 GB at chunk 10).
- Baseline and progressive Huffman JPEGs are coded neurally; the progressive re-encoder follows libjpeg's jcphuff.c
  and is byte-exact on every progressive file tested. Everything else goes to JXL.
- The model was trained on museum photographs of tablets (studio lighting, black backdrop, scale bars). It works on
  any JPEG, but the gains are specific to that kind of image.
- macOS / Apple silicon is the tested platform. The CPU backend is portable C11 + pthreads but untested elsewhere.

## Layout
- `tabcodec.py`: the CLI (pack / verify / unpack, manifest, JXL fallback).
- `tabcodec/`: the Python reference codec: `codec_fast.py` (archive codec), `intnet.py` (integer network, numpy),
  `jpegcodec.py` / `jpegprog.py` (byte-exact baseline / progressive scan re-encoders), `intnet_mx.py` (MLX path),
  `model_fast*.py` (the float networks used in training).
- `src/`: the C core and Metal backend, the NJF2 container, tests, `export_ckpt.py` (checkpoint to integer model).
- `test_tabcodec.sh`: end-to-end self-test on 10 photos from `$TABCODEC_PHOTOS` (pack, verify on every backend,
  numpy with MLX blocked, unpack + cmp, overwrite refusal, bit-rot detection, the checkerboard and 8-bit formats).
- `docs/NOTES.md`: the research notes.

## Licence
Code: MIT (see `LICENSE`), © 2026 Andrew Carlisle and Claude. Model weights: CC BY-NC-SA 4.0 (see
`weights/LICENSE.md`); they were trained on tablet photographs published by the electronic Babylonian Library (eBL),
mostly © The Trustees of the British Museum. No photographs are included. The vendored xz / liblzma is 0BSD.
