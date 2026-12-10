/* .xz compression of the per-photo metadata, byte-identical to Python's lzma.compress(data, preset=9 | PRESET_EXTREME)
   (vendored xz 5.8.4, single-threaded stream encoder fed as Python's _lzma does: LZMA_RUN, then LZMA_FINISH). */
#ifndef TC_XZ_H
#define TC_XZ_H
#include <stdint.h>
int tc_xz_compress(const uint8_t *in, int64_t n, uint8_t **out, int64_t *outlen);     /* 0 = ok; *out malloc'd */
int tc_xz_decompress(const uint8_t *in, int64_t n, uint8_t **out, int64_t *outlen);
#endif
