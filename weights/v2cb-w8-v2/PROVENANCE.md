# v2cb-w8-v2

Checkerboard (two-pass) decode order, W8A16 integer model (8-bit weights, 16-bit activations), trunk 256 x heads 128
(~0.8M parameters). Trained from scratch for 120k steps with quantisation-aware training on ~11M blocks from ~4,900
tablet photos (collection-balanced), then exported with `src/export_ckpt.py --w8a16` (the int8 weights are exactly the
training grid). `model.npz` sha256 is in `SHA256`; `make` builds `model.bin` (magic TCMODEL2) from it.

On 100 held-out photos (184.6 MB of JPEGs; band 128; C Metal path; every decode sha256-exact): 35.50% smaller than the
JPEGs, +9.88 points [+8.89, +11.01] over JPEG XL (lossless JPEG recompression, effort 7, 25.62%); +1.01 points
[+0.87, +1.17] over the 30k-step checkerboard model it replaces, smaller on 100/100 photos. Decode ~3.5 MB/s (Metal,
Apple M-series Mac mini). Use with `--band 128`. Writes NJF2 v3 archives (order "checker").
