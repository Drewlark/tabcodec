/* Byte-exact JPEG coefficient extraction and re-encoding (baseline + progressive Huffman), a port of the research
   modules jpegcodec.py / jpegprog.py / codec_fast.prepare. Progressive coefficients are decoded here (after libjpeg's
   jdphuff.c) instead of through libjpeg. */
#ifndef TC_JPEG_H
#define TC_JPEG_H
#include <stdint.h>

#define TC_MAXC 4

typedef struct {
    int kind;                         /* 'B' baseline, 'P' progressive, 0 = not codable (see why) */
    int ncomp; int rows[TC_MAXC], cols[TC_MAXC];
    int16_t *grid[TC_MAXC];           /* (rows, cols, 64) zigzag order, MCU padded */
    int nqt; int32_t qt[TC_MAXC][64]; int qidx[TC_MAXC];
    uint8_t *meta; int64_t metalen;   /* 'B': u32be len(head) + head + tail; 'P': packed non-scan pieces */
    char why[96];
} tc_prep;

/* file bytes -> coefficients + metadata; checks that re-encoding reproduces the file exactly (else kind = 0) */
int  tc_prepare(const uint8_t *b, int64_t n, tc_prep *out);
/* the decoder side: shapes, quant tables from metadata alone (grids left NULL) */
int  tc_meta_info(int kind, const uint8_t *meta, int64_t metalen, tc_prep *out);
/* metadata + coefficient grids -> the original file bytes (malloc'd) */
int  tc_rebuild(int kind, const uint8_t *meta, int64_t metalen, int16_t *const *grids, uint8_t **out, int64_t *outlen);
void tc_prep_free(tc_prep *p);
#endif
