#include "tc_xz.h"
#include <lzma.h>
#include <stdlib.h>

static int run(lzma_stream *s, const uint8_t *in, int64_t n, uint8_t **out, int64_t *outlen, int finish_only) {
    int64_t cap = n / 2 + 4096; uint8_t *buf = (uint8_t *)malloc(cap); int64_t len = 0;
    s->next_in = in; s->avail_in = (size_t)n;
    for (int phase = finish_only ? 1 : 0; phase < 2; phase++) {
        lzma_action act = phase == 0 ? LZMA_RUN : LZMA_FINISH;
        for (;;) {
            if (cap - len < 4096) { cap *= 2; buf = (uint8_t *)realloc(buf, cap); }
            s->next_out = buf + len; s->avail_out = (size_t)(cap - len);
            lzma_ret r = lzma_code(s, act);
            len = cap - (int64_t)s->avail_out;
            if (r == LZMA_STREAM_END) { phase = 2; break; }
            if (r != LZMA_OK && r != LZMA_BUF_ERROR) { free(buf); lzma_end(s); return -2; }
            if (act == LZMA_RUN && s->avail_in == 0 && s->avail_out > 0) break;    /* all input consumed */
            if (r == LZMA_BUF_ERROR && s->avail_out > 0) { free(buf); lzma_end(s); return -3; }
        }
    }
    lzma_end(s); *out = buf; *outlen = len; return 0;
}

int tc_xz_compress(const uint8_t *in, int64_t n, uint8_t **out, int64_t *outlen) {
    lzma_stream s = LZMA_STREAM_INIT;
    if (lzma_easy_encoder(&s, 9 | LZMA_PRESET_EXTREME, LZMA_CHECK_CRC64) != LZMA_OK) return -1;
    return run(&s, in, n, out, outlen, 0);
}

int tc_xz_decompress(const uint8_t *in, int64_t n, uint8_t **out, int64_t *outlen) {
    lzma_stream s = LZMA_STREAM_INIT;
    if (lzma_stream_decoder(&s, UINT64_MAX, 0) != LZMA_OK) return -1;
    return run(&s, in, n, out, outlen, 1);
}
