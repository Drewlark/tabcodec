/* fastC-int-v1 integer inference, C reference (portable, bit-identical to intnet.py's numpy path). Formats "int16" and
   "w8a16" (8-bit weights) share the arithmetic; only the weight range differs.
   Activations are int32 holding Q8.8 values; all arithmetic is integer (int64 accumulators, exact). */
#ifndef TC_MODEL_H
#define TC_MODEL_H
#include <stdint.h>

#define TC_NG 5
#define TC_K1 9                     /* stage-1 classes: 9 small magnitudes + TAIL */
#define TC_NT 78                    /* tail classes */
#define TC_TOT 65536                /* frequency-table total */
#define TC_TRUNK_IN 713             /* row-parallel trunk input width (fastC-int-v1) */
#define TC_CB_EXTRA 258             /* CHECKERBOARD models: + feat(L * q), feat(R * q), flag L, flag R (train_ring2.py CHECKER) */

typedef struct { int out, in; int16_t *W; int32_t *M; int32_t *b; double *Wd; } tc_lin;   /* Wd: W as doubles (exact) for BLAS */

typedef struct {
    uint8_t src_sha256[32];          /* sha256 of the model.npz this was exported from */
    int trunk, tdepth, head, hdepth;
    int cond_dim;                    /* per-photo conditioning vector length (cfg "cond_dim"; 0 for fastC-int-v1) */
    int checker;                     /* 1: checkerboard model (t[0].in = TC_TRUNK_IN + TC_CB_EXTRA, cfg "checker": 1) */
    int w8;                          /* 1: format "w8a16" (model.bin TCMODEL2): every Linear weight in [-127, 127] (int8 on disk) */
    tc_lin t[4], h_in[TC_NG], h_mid[TC_NG][4], h_out[TC_NG], t1, t2;
    int32_t *tn_g[4], *tn_beta[4];
    int32_t *pos_emb; int pe_dim;    /* (64, pe_dim) */
    int32_t *T_gelu, *T_log1p, *T_log2, *T_exp;
    int n_gelu, n_log1p, n_log2, n_exp;
    void *mem;                       /* owns every array above */
} tc_model;

extern const int TC_GROUP[64];       /* zigzag group of each coefficient */
extern const int TC_NPOS[TC_NG];
extern const int TC_POS[TC_NG][64];  /* coefficient indices of each group, in order */

int  tc_model_load(tc_model *m, const char *path, char *err, int errlen);   /* 0 = ok */
void tc_model_free(tc_model *m);

/* trunk: ctx (n,7,64) int16 [AL, A, AR, L, CUR, AUX1, AUX2], fl (n,6) uint8, q (n,64), qa (n,2,64) -> h (n,trunk).
   Checkerboard models: ctx (n,8,64) [.., AUX2, R], fl (n,7) [.., flag R]; L / R (and flags) zero for pass-1 blocks. */
#define TC_CTX_BLOCKS(m) ((m)->checker ? 8 : 7)
#define TC_CTX_FLAGS(m) ((m)->checker ? 7 : 6)
void tc_trunk(const tc_model *m, int64_t n, const int16_t *ctx, const uint8_t *fl, int ci, const int32_t *q, const int32_t *qa, int32_t *h);
/* head hidden of group g: h (n,trunk), cur (n,64) int16 (decoded so far), q (n,64) -> z (n,head) */
void tc_head(const tc_model *m, int64_t n, const int32_t *h, const int16_t *cur, const int32_t *q, int g, int32_t *z);
/* stage-1 logits (n, NPOS[g], K1+1), 1/256 units */
void tc_stage1(const tc_model *m, int64_t n, const int32_t *z, int g, int32_t *logits);
/* tail logits for flat (row, pos) indices r = row * NPOS[g] + p: (len, NT) */
void tc_tail(const tc_model *m, int64_t len, const int32_t *z, const int64_t *rows, int g, int32_t *logits);
/* integer softmax -> 16-bit frequency tables (each >= 1, sum TC_TOT) for (rows, k) logits */
void tc_freqs(const tc_model *m, int64_t rows, int k, const int32_t *logits, uint16_t *f);
#endif
