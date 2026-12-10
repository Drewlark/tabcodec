# tabcodec C core (`src/`)

The encoder and decoder of tabcodec's neural chunks in C, with a Metal backend for the probability model. MLX is
for training only; this is the software that reads and writes archives. Archives are byte-identical to the Python
integer path (`tabcodec/codec_fast.py` + `intnet.py`), and the same container, so existing archives stay readable.

```bash
make            # build/libtabc.dylib, build/tabc, ../weights/fastC-int-v1/model.bin (exported from model.npz)
make test       # golden-vector stage checks: C inference vs intnet.py, on both GEMM paths, row-parallel + checkerboard, int16 + w8a16 models
build/tabc encode [--backend metal|cpu] [--band 32] [--groups G] -o chunk.njf a.jpg b.jpg ...   # prints JSON stats
build/tabc decode [--backend metal|cpu] [--groups G] (-o DIR | --sha256) chunk.njf
```
`tools/tabcodec/tabcodec.py` (pack / verify / unpack with a manifest and the JXL fallback) uses this binary by
default (`--backend metal`).

## Decode orders (presets)
The model decides the order; the archive records it, so the decoder picks it up from the chunk.
- **row** (fastC-int-v1; index has no "order" field): each step decodes one block row of every band of every photo.
  Trunk context: AL, A, AR (row above, zeroed at band tops) + co-located AUX blocks; the left block is not used.
  DC residual against MED(L, A, AL), rebuilt left to right after group 0.
- **checker** (CHECKERBOARD; a model trained with train_ring2.py CHECKER=1, t[0] 713 + 258 inputs, cfg "checker": 1;
  index `"v": 3, "order": "checker"`, so older readers refuse the chunk): each row in two steps. Pass 1 = the even
  columns, with exactly the row-parallel context and the extra inputs zero. Pass 2 = the odd columns, whose trunk also
  gets feat(L*q), feat(R*q), flag L, flag R, where L = (r, c-1) and R = (r, c+1) are complete pass-1 blocks. DC: pass 1
  MED on L2 = (r, c-2), A, AL2 = (r-1, c-2), rebuilt left to right over the even columns; pass 2 the usual MED (its L
  is a pass-1 block). Band tops: the same-pass left value (even c-2, odd c-1), 0 at the row start. Within each pass:
  group 0, DC rebuild, groups 1-4. Streams stay one per (photo, component, band); a stream's symbols go row by row,
  pass 1 then pass 2. Twice the steps of "row", each half as wide.
- A row-parallel model refuses a checkerboard chunk and vice versa (tabc decode exits 1 with the reason).
- `export_ckpt.py [--w8a16] CKPT_DIR OUT_DIR`: a trained FastNet2 checkpoint (train_v2 / train_ring2, any QAT mode) ->
  model.npz (fastC-int-v1 integer numerics) + model.bin; the order follows from t[0]'s width. The C loader and the Metal
  kernels accept both widths (713 and 971 inputs). The MLX GPU path of tabcodec.py (`--backend gpu`) runs row-parallel
  models only; checkerboard chunks use metal, cpu or numpy.

## Weight formats
The model file says which (cfg "format"; absent = int16); the archive doesn't depend on it, only on the model.
- **int16** (fastC-int-v1 and every earlier export; model.bin magic TCMODEL1): W_int = round(W 32767 / max|W_o|) per
  output channel, from the (latent) float weights.
- **w8a16** (`export_ckpt.py --w8a16`, for checkpoints trained with QUANT=w8a16; magic TCMODEL2, ".W" tensors int8):
  8-bit weights on the training grid of qmodel.fq_w: s_o = 127 / (max|W_o| + 1e-12) in float32 exactly as fq_w
  computes it, W_int = round(W s_o) in [-127, 127] (the export checks W_int / s_o == fq_w(W) elementwise), M_o =
  round(2^32 / s_o). Every Linear is 8-bit (t.*, h_in.*, h_mid.*, h_out.*, t1, t2: what qmodel.apply_quant wraps);
  biases, LayerNorm, pos_emb and the tables as int16. Activations stay 16-bit (Q8.8), and all arithmetic after loading
  is the same as int16 (same requantise rule y = floor((2 acc M + 2^32) / 2^33) + b), so numpy and C CPU run it
  unchanged; the Metal backend uses one weight limb (below). The export checks that 2 K max|W_o| 32767 M_o < 2^62.
  Loaders refuse unknown formats, a format that disagrees with the magic, and w8a16 weights outside [-127, 127].
  For the same w8a16-trained checkpoint (cb_model) the w8a16 export is ~0.7% smaller than its int16 export (the int16
  export rounds latent weights the network never used in training).

## Layout
- `tc_jpeg.c`: baseline + progressive JPEG parsing, Huffman decoding (incl. a progressive decoder after libjpeg's
  jdphuff.c) and byte-exact re-encoding (after jcphuff.c). No libjpeg.
- `tc_model.c`: the C reference of the integer network fastC-int-v1. Matmuls are exact integer GEMMs: Accelerate's
  dgemm on macOS (every product and partial sum is an integer < 2^53, so doubles are exact in any order), a portable
  int64 loop elsewhere or with `TC_NO_BLAS=1`. Portable C11 + pthreads.
- `tc_metal.m` + `tc_metal_kernels.h`: the Metal backend. Kernels are compiled at run time (Metal 4 +
  MetalPerformancePrimitives). Matmul inputs are stored offset (v + 32768) as two uint8 limbs, the four limb
  products run on the matrix units with int32 accumulation (exact: K * 255^2 < 2^31), and the epilogue combines them
  in 64-bit integers, removes the offset (per-row and per-column sums) and requantises, all in registers. w8a16
  models (kernel `lin8`): the weight is ONE offset limb w' = w + 128 in [1, 255], so TWO limb products, XH W' and
  XL W', each exact in int32 (every term <= 255^2, K <= 32768 terms: < 2^31, in any order); sum v'w' = (XH W') 2^8 +
  XL W', and sum v w = sum v'w' - 128 sum v - 32768 sum w - K 2^22 (v' = v + 32768; the same per-row / per-column
  real-value sums; padding limbs 0 add nothing). Same epilogue as the four-limb kernel. LayerNorm,
  features and the integer softmax are integer kernels; float estimates (sqrt, division) are always followed by an
  exact integer correction loop.
- `tc_codec.c`: the wavefront driver (component -> row in band -> group, every band of every photo in lockstep), the
  two-stage LZMA-style range coder, raw offset bits, the NJF2 container and its JSON index. `--groups G` runs G photo
  groups concurrently (each its own backend instance) so CPU range coding overlaps GPU work; bytes are unchanged.
- `tc_xz.c` + `third_party/xz-5.8.4/`: the metadata compression, liblzma vendored (0BSD; only its C sources are
  compiled, by this Makefile), byte-identical to Python's `lzma.compress(preset=9 | PRESET_EXTREME)`.
- `export_model.py`: model.npz -> model.bin (narrow integer tensors, the source sha256, a trailing checksum; int8 weight
  tensors and magic TCMODEL2 for w8a16; int16 models are written byte-identically to before).
- `tests/`: `test_model.py` (stage golden vectors; `--checker`: on a synthetic checkerboard model; `--w8`: on a synthetic
  w8a16 model, W8 = round(W / 258), M8 = 258 M; `--model DIR`: on a given export; `TC_BUILD=DIR`: src/DIR's library), `test_checker.py`
  (checkerboard chunks: numpy / C CPU / Metal byte-identical, all decodes sha256-exact, order refusals), `test_jpeg.py` (1,000 photos vs the Python JPEG path),
  `test_xz.py`, `bench_metal.m` (per-kernel GPU time, `make bench_metal`).

## Validation (2026-12-08)
- Model stages (`make test`): C inference bit-identical to intnet.py at every stage (trunk, 5 heads, stage-1 and tail
  logits and tables) on ~3,060 real blocks and 2,000 synthetic extremes, on both GEMM paths.
- JPEG (`tests/test_jpeg.py 900`): identical to the Python path on 1,000 photos (796 baseline, 204 progressive):
  same verdicts, coefficient grids, quant tables and metadata; every rebuild byte-exact.
- xz (`tests/test_xz.py`): byte-identical to Python's lzma on 105 inputs.
- The 100 held-out photos (chunks of 10, band 32; the validation script needs the held-out photos and is not included), against the precomputed numpy archives:

  | backend | archives identical | decodes sha256-exact | encode MB/s | decode MB/s |
  |---|---|---|---|---|
  | C CPU (12 cores, Accelerate) | 10/10 | 100/100 | 0.43 | 0.45 |
  | Metal (M6, 3 groups) | 10/10 | 100/100 | 2.12 | 2.14 |
  | (Python numpy reference) | | | 0.19 | 0.23 |
  | (Python MLX GPU path) | | | 0.49 | 0.82 |

  Speeds are raw, on a shared machine (another GPU job ran throughout).
- Idle GPU (GPU probe 7.4-9.1 TFLOPS, idle ~9-12), Metal, two full passes
  over the 100 photos after the shared-head and fused-rowsum changes: decode 3.30 / 3.37 MB/s, encode 3.16 / 3.21
  MB/s; every chunk byte-identical and 100/100 sha256-exact in both passes.

- CHECKERBOARD order (2026-12-09): numpy / C CPU / Metal chunks byte-identical
  and every decode sha256-exact on 5 held-out photos with three checkerboard models (random-L/R dev model, zero-column
  control, cb_smoke); fastC-int-v1 archives unchanged (held-out chunk 0 == reference on numpy, CPU, Metal). Decode,
  10 held-out photos, same build, shared GPU (a training job ran): Metal 2.67 -> 2.46 MB/s, CPU 0.41 -> 0.39 MB/s
  (checkerboard / row-parallel ~0.92-0.94).
  All 100 held-out photos with the trained checkerboard model (30k steps): numpy / C
  CPU / Metal chunks byte-identical 10/10, C CPU and Metal decodes 100/100 sha256-exact each, fastC-int-v1 chunks still
  identical to the reference 10/10. Saving 33.67% (fastC-int-v1 31.55% on the same photos).
- W8A16 format (2026-12-09): export of cb_model on its training grid (W_int / s == fq_w
  on all 20 layers; integer vs float +0.0146 bits/block teacher-forced, like v1's +0.0145). All 100 held-out photos: numpy / C CPU / Metal chunks byte-identical 10/10, C CPU and Metal decodes 100/100
  sha256-exact, fastC-int-v1 chunks identical to the reference 10/10, the int16 export's bytes unchanged. Saving 34.22%
  vs 33.67% for the int16 export of the same checkpoint (paired -0.55 points [-0.73, -0.42], smaller on 100/100 photos).
  Decode, same build, shared machine (raw): Metal 3.86 vs 3.28 MB/s (+18%; per chunk median x1.22), C CPU 0.515 vs
  0.515 MB/s (the CPU GEMM does the same work for 8-bit weights).

## Determinism
Every number that decides a symbol is an integer computed exactly, so the decoder's output doesn't depend on float
rounding, operation order, compiler flags or fast math. The CPU reference, the Metal backend and the Python numpy
reference are three independent implementations that must agree byte for byte (checked on all 100 held-out photos).

## Next speed levers
- A per-step timeline (TC_TRACE + tests/trace_report.py) of the checkerboard W8A16 model on 10 photos: at band 32 the GPU
  is 91% busy (GPU-bound); at band 128 71% and at band 4096 64%, the rest being ~0.1-0.6 ms CPU handoffs per round trip
  (the CPU range-decodes between stage 1 and the tail). A GPU-resident decoder (GPU range decoding, one thread per
  stream) is therefore bounded at x1.41 (band 128) / x1.56 (band 4096); beyond that, kernel fusion.
- The CPU path gains nothing from 8-bit weights (double-precision BLAS); an int8 GEMM would be needed.
