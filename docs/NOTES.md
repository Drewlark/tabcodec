# Research notes

How tabcodec got from "can a learned model beat JPEG XL on tablet photos at all?" to 35.5% smaller than the JPEGs,
written up in December 2026. All numbers are on the same 100 held-out photos (184.6 MB of baseline and progressive
JPEGs from museum photography of cuneiform tablets), measured as real archive bytes, with every file decoded back and
sha256-checked, unless a line says "bits" (the model's ideal code length on validation blocks). Intervals are 95%
bootstrap intervals over photos; paired comparisons are paired per photo. "Points" are percentage points of the
original bytes; the baseline is JPEG XL's lossless JPEG transcoding at effort 7 (25.62% smaller than the JPEGs).

## 1. The codec

A JPEG is already a set of quantised DCT coefficients plus Huffman coding. tabcodec keeps the coefficients exactly and
replaces the Huffman stage with arithmetic (range) coding under a learned probability model:

- Each 8x8 block of each colour component is coded in five coefficient groups (DC, then increasingly high
  frequencies). A small network (FastNet2) sees the already-decoded neighbouring blocks (above-left, above, above-right;
  the luma block when coding chroma) and the block's own earlier groups, and outputs a distribution per coefficient.
- The output is factorised in two stages: 9 small values plus a TAIL symbol, then the tail renormalised over the rest.
  This removed an 87-way softmax per coefficient that cost ~70% of each step.
- Photos are cut into horizontal bands decoded in parallel, and a chunk of photos is decoded in lockstep (component,
  then row within band, then coefficient group), so each model call sees tens of thousands of blocks.
- The DC coefficient is coded as a residual against a MED (LOCO-I) prediction from its neighbours' DCs.
- Everything that decides a symbol is integer arithmetic, so the C CPU, Metal and numpy implementations agree byte for
  byte (see the README's "Exactness").

## 2. Milestones

| step | vs JPEG XL e7 | notes |
|---|---|---|
| first model, wavefront order, 9.9M parameters | +5.43 | proof of concept, decode 0.02 MB/s |
| row-parallel FastNet, factorised output, bands | +3.84 | ~50x faster; progressive JPEGs still sent to JXL |
| + progressive JPEGs coded (byte-exact libjpeg-style re-encoder) | +5.94 | |
| integer inference (`fastC-int-v1`) | +5.93 | the integer model costs 0.01 points |
| C core + Metal backend | (same bytes) | decode ~3.3 MB/s on an idle GPU |
| v2: larger, collection-balanced training pool, 8-bit weight QAT | +6.46 | |
| checkerboard order, 30k steps, int16 export | +8.05 | section 5 |
| + W8A16 export | +8.60 | section 6: smaller and 22% faster |
| + 128-row bands (`v2cb-w8-v1`) | +8.87 | release gate: +2.32 [+1.83, +2.97] over the same-schedule control, same 3.44 MB/s decode |
| trained 4x longer (`v2cb-w8-v2`) | **+9.88** [+8.89, +11.01] | +1.01 [+0.87, +1.17] over v1, smaller on 100/100 photos, same speed |

## 3. What the photos carry (metadata study)

We measured bits(photo) - bits(photo | field) for catalogue fields, against shuffled-field controls, after
controlling for the photographic setup. Only magnification mattered noticeably. The transliteration (the text on the
tablet) helped by +0.011% [+0.001, +0.020] of the bits beyond its shuffled control: real, but tiny. To this kind of
model, a photo is almost entirely surface, lighting and texture; the text is a rounding error.

## 4. Non-local repetition: a real signal, and a confound

Tablets repeat themselves: the same scribe impresses similar wedges many times, and museum photos repeat printed
scale bars and labels. Pixel-domain probes (template matching against already-decoded areas, against a
phase-randomised texture null) found about twice the information of the null, more with small rotations (+-10-30
degrees). A prototype added attention over the 4 best rotated matches found in the decoded part of the photo:

- +0.84% [+0.74, +0.93] of luma bits over a random-candidate control (the bar was 0.5%); rotation added ~20% of that.
- Where it paid: the largest single-block gains were the scale bar's printed lettering; 59% of the total gain was on
  clay, mostly slanted wedge edges and heads (rotation helped on curves in print and on oblique wedges on clay).
- A shared bank of patches from other photos helped a little once trained on (+0.19%), including on clay: other
  tablets' wedges carry some information about this one.

Then the decoder said no. The codec decodes a whole block row in parallel, so a block can't see its left neighbour,
and the prototype's match template had included the left neighbour's pixels. Measured in the codec's real decode
order, retrieval was worth +0.057% [+0.017, +0.095]; with the whole photo above searchable, +0.051%; and even in a
decode order where the left block is available (a wavefront), retrieval on top of a model that sees the left block
added only +0.041% [+0.012, +0.070].

So the prototype's gain was a confound, not a leak: its template supplied left-neighbour context to a model that
lacked it. The left neighbour itself was worth +3.5% of luma bits. Lesson: price a new feature on top of the strongest
standard context (left, right, above-band), not on top of a deliberately reduced baseline. The search did its job,
though: it found the left neighbour as the lever.

## 5. Decode order: getting the left neighbour back

Row-parallel decoding drops the left neighbour so that a row decodes in one step. Measured in bits (same data and
schedule, paired on 238 validation photos):

| decode order | context gained | bits vs row-parallel | steps per band |
|---|---|---|---|
| row-parallel (v1) | above only | (baseline) | band |
| checkerboard: even columns, then odd columns with left + right | L + R for half the blocks | -2.26% [-2.38, -2.13] | 2 x band |
| wavefront: (r, c) after (r, c-1) and (r-1, c+1) | L for every block | -3.48% [-3.64, -3.33] | ~W + 2 x band |

The checkerboard keeps full row parallelism and needs no extra photos in flight. Its first-pass blocks can't predict
their DC from the (undecoded) left block, so they predict from the block two columns left, which the first pass has
already rebuilt; second-pass blocks keep the usual predictor. A gate rebuilds whole DC grids in two-pass order from
the residuals, exactly. Real bytes: +1.51 points [+1.17, +1.93] for 6-8% of decode speed. The wavefront would add
about 0.8 points more but takes ~11x the sequential steps (estimated ~1.8-2 MB/s); it isn't built.

Band height trades the context lost at band tops against sequential steps (checkerboard model, Metal, 10 photos per
chunk, clean timing, all decodes exact):

| band | vs band 32 (points) | decode MB/s |
|---|---|---|
| 32 | | 3.26 |
| 64 | +0.18 [+0.15, +0.21] | 3.08 |
| 128 | +0.27 [+0.23, +0.32] | 2.82 |
| 256 | +0.32 [+0.27, +0.37] | 2.61 |
| whole photo | +0.35 [+0.30, +0.42] | 1.94 |

Adding photos in flight doesn't win back the speed of tall bands. A timeline of one decode shows why: at band 32 the
GPU is 91% busy; at band 4096, 64%, the rest being tens of thousands of ~0.1 ms CPU-GPU handoffs (the CPU range-decodes
between the model's two stages). A GPU-resident decoder is therefore worth at most x1.4 (band 128) to x1.6 (whole
photo).

## 6. 8-bit weights

The v2 models were trained with 8-bit per-channel fake-quantised weights. Exporting them as int16 rounds the latent
weights the network never used in training; exporting the int8 values themselves (exactly the training grid) is both
closer to the trained model and cheaper: -0.55 points [-0.73, -0.42] of original bytes (smaller on 100/100 photos), and
Metal decode x1.22, because each matmul needs two 8-bit limb products on the matrix units instead of four. The CPU
path gains nothing (double-precision BLAS does the same work for 8-bit weights).

## 7. Scale and training length

Checkerboard + W8A16, from scratch, real bytes at band 128:

| model (trunk x heads) | 30k steps | 120k steps | decode MB/s |
|---|---|---|---|
| 128 x 64 | +6.11 | | 4.2 |
| 256 x 128 | +8.05 | +9.88 | 3.5 |
| 512 x 256 | +9.39 | +10.79 [+9.73, +11.92] | 2.3 |
| 1024 x 512 | +10.06 | (running) | 1.2 |

At 30k steps each doubling adds +1.9, +1.3, +0.7 points while decode speed roughly halves. Training 4x longer adds
+1.4 to +1.8 points at the same speed, more than doubling the model. `v2cb-w8-v2` is the 256 x 128 model at 120k
steps; 512 x 256 at 120k (+10.8 at ~2.3 MB/s) is the candidate for a maximum-compression preset.

## 8. What the codec sees

Per-block code lengths (`tabc encode --stats`) make cheap feature maps:

- Bits per block: ~0 on the black backdrop; concentrated on clay and strongly modulated by lighting (lit faces carry
  visible texture and sensor noise). After subtracting each photo's typical cost at the same brightness, inscribed
  surfaces stand out from smooth clay, with the lines of writing visible, but rough broken surfaces stand out too: it
  measures texture, not writing.
- The share of bits in high-frequency groups behaves like a focus map: low on shaded or out-of-focus regions.
- Compositing: on some photos the codec outlines a rotated rectangle around the tablet that is invisible in the image,
  showing the tablet shot was rotated and pasted onto black, with the scale bar added separately.
- What left / right neighbours save varies by tablet (3.8% of luma bits on a densely written tablet vs ~1.9% on two
  others): a possible measure of writing density, untested.

## 9. Open directions

- A wavefront decode order for maximum compression (~+0.8 points over the checkerboard), ideally with a GPU-resident
  decoder (GPU range decoding) so tall bands and wavefronts stop paying for CPU-GPU handoffs.
- An int8 GEMM for the CPU backend; a WebAssembly / WebGPU decoder so archives can be read in the browser.
- Larger models trained longer, for a maximum-compression preset.
- Conditioning on more of what accompanies a photo (transliteration, hand copy), and per-tablet side information.
