/* Chunk codec: the wavefront driver, two-stage range coding and the NJF2 container, a port of codec_fast.py
   (encode_chunk / decode_chunk / lockstep). Archives are byte-identical to the Python integer path. */
#ifndef TC_CODEC_H
#define TC_CODEC_H
#include <stdint.h>
#include "tc_model.h"

/* probability-model backend (C CPU reference, or Metal) */
typedef struct tc_backend {
    void *self;
    /* begin a wavefront step over n blocks (component ci). cond: (n, cdim) per-block copy of each photo's conditioning
       vector (the side information of a conditioned model); cdim = 0 and cond = NULL for fastC-int-v1 */
    int (*trunk)(void *self, int64_t n, const int16_t *ctx, const uint8_t *fl, int ci, const int32_t *q, const int32_t *qa,
                 const int32_t *cond, int cdim);
    /* stage-1 tables of group g given the coefficients decoded so far: (n * NPOS[g], K1 + 1) */
    int (*stage1)(void *self, int g, const int16_t *cur, uint16_t *f1);
    /* tail tables for flat rows (row * NPOS[g] + p) of the last stage1 call: (len, NT) */
    int (*tail)(void *self, int g, int64_t len, const int64_t *rows, uint16_t *ft);
    void (*destroy)(void *self);
    int checker;      /* the model is a checkerboard model: trunk ctx / fl use its layout (tc_model.h) and the codec the
                         two-pass order (index "order": "checker", "v": 3) */
} tc_backend;

tc_backend *tc_backend_cpu(const tc_model *m);
void tc_backend_free(tc_backend *b);

typedef struct {
    int nfiles; char **names; int64_t *attributed;    /* coded files and the archive bytes attributed to each */
    int nskipped; char **skipped; char **why;
    int64_t index_bytes;
} tc_encstats;

/* paths -> one NJF2 chunk (files that can't be coded are listed in st->skipped). 0 = ok */
int tc_encode_chunk(tc_backend *be, int band, int nfiles, const char *const *paths, uint8_t **blob, int64_t *bloblen, tc_encstats *st);
void tc_encstats_free(tc_encstats *st);
/* the same with photo groups run concurrently, one backend instance each (identical bytes) */
int tc_encode_chunk_groups(tc_backend **bes, int nbe, int band, int nfiles, const char *const *paths, uint8_t **blob, int64_t *bloblen, tc_encstats *st);
int tc_encode_chunk_stats(tc_backend **bes, int nbe, int band, int nfiles, const char *const *paths, uint8_t **blob, int64_t *bloblen, tc_encstats *st,
                          const char *stats_dir);

typedef struct tc_decoded_s { int nfiles; char **names; uint8_t **data; int64_t *len; } tc_decoded;
int tc_decode_chunk(tc_backend *be, const uint8_t *blob, int64_t bloblen, tc_decoded *out);
void tc_decoded_free(tc_decoded *d);
int tc_decode_chunk_groups(tc_backend **bes, int nbe, const uint8_t *blob, int64_t bloblen, tc_decoded *out);
#endif
