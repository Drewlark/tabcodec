#include "tc_codec.h"
#include "tc_jpeg.h"
#include "tc_util.h"
#include "tc_xz.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

/* ------------------------------------------------------------------------------------------- value classes */
#define NX 63
#define NB 11
#define NC (NX + 2 * NB + 2)                   /* 87 */
#define K1 TC_K1
#define NT TC_NT
static const int64_t EDGES[NB + 1] = {32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 2048};
static int PERM[NC], INV[NC], g_tables = 0;

static void init_tables(void) {                 /* codec_fast: PERM = argsort(_rep, stable); INV = argsort(PERM) */
    if (g_tables) return;
    int64_t rep[NC];
    for (int c = 0; c < NX; c++) { int v = c - 31; rep[c] = (v < 0 ? -v : v) * 2 + (v < 0); }
    for (int c = NX; c < NX + 2 * NB; c++) rep[c] = 100 + (c - NX);
    for (int c = NX + 2 * NB; c < NC; c++) rep[c] = 1000 + (c - NX - 2 * NB);
    for (int c = 0; c < NC; c++) PERM[c] = c;
    for (int i = 1; i < NC; i++) { int x = PERM[i], j = i - 1; while (j >= 0 && rep[PERM[j]] > rep[x]) { PERM[j + 1] = PERM[j]; j--; } PERM[j + 1] = x; }
    for (int s = 0; s < NC; s++) INV[PERM[s]] = s;
    g_tables = 1;
}
static inline int bucket(int64_t a) { int b = 0; while (b + 1 <= NB && EDGES[b + 1] <= a) b++; return b > NB - 1 ? NB - 1 : b; }
static inline int value_class(int64_t v) {      /* common.classes */
    int64_t a = v < 0 ? -v : v;
    if (a <= 31) return (int)(v + 31);
    if (a < 2048) return NX + 2 * bucket(a) + (v < 0);
    return NX + 2 * NB + (v < 0);
}
static inline int bitlen64(int64_t x) { int n = 0; while (x > 0) { n++; x >>= 1; } return n; }

/* ------------------------------------------------------------------------------------------- byte / bit buffers */
typedef struct { uint8_t *b; int64_t n, cap; } bytes_t;
static inline void bpush(bytes_t *v, uint8_t x) { if (v->n == v->cap) { v->cap = v->cap ? 2 * v->cap : 256; v->b = (uint8_t *)realloc(v->b, v->cap); } v->b[v->n++] = x; }
static void bappend(bytes_t *v, const void *p, int64_t n) { for (int64_t i = 0; i < n; i++) bpush(v, ((const uint8_t *)p)[i]); }
typedef struct { bytes_t bytes; uint32_t acc; int nb; } bits_t;           /* MSB-first, like np.packbits */
static inline void bitput(bits_t *w, int64_t val, int n) {
    for (int k = n - 1; k >= 0; k--) {
        w->acc = (w->acc << 1) | (uint32_t)((val >> k) & 1); w->nb++;
        if (w->nb == 8) { bpush(&w->bytes, (uint8_t)w->acc); w->acc = 0; w->nb = 0; }
    }
}
static void bitfinish(bits_t *w) { if (w->nb) { bpush(&w->bytes, (uint8_t)(w->acc << (8 - w->nb))); w->acc = 0; w->nb = 0; } }
static void extra_bits(bits_t *w, int64_t v) {    /* codec_fast.extra_bits */
    int64_t a = v < 0 ? -v : v;
    if (a < 32) return;
    if (a < 2048) { int b = bucket(a); int64_t wd = EDGES[b + 1] - EDGES[b]; int nb = bitlen64(wd) - 1; bitput(w, a - EDGES[b], nb); return; }
    int64_t x = a - 2048 + 1; int z = bitlen64(x) - 1;
    if (z) { bitput(w, 0, z); bitput(w, 1, 1); bitput(w, x - ((int64_t)1 << z), z); } else bitput(w, 1, 1);
}

/* ------------------------------------------------------------------------------------------- range coder (LZMA style) */
typedef struct { uint64_t low; uint32_t rng; uint8_t cache; int64_t csize; bytes_t out; } rcenc;
static void rc_init(rcenc *e) { memset(e, 0, sizeof *e); e->rng = 0xFFFFFFFFu; e->csize = 1; }
static inline void rc_shift(rcenc *e) {
    if (e->low < 0xFF000000ULL || e->low >= (1ULL << 32)) {
        uint64_t carry = e->low >> 32; uint64_t temp = e->cache;
        do { bpush(&e->out, (uint8_t)((temp + carry) & 0xFF)); temp = 0xFF; } while (--e->csize != 0);
        e->cache = (uint8_t)((e->low >> 24) & 0xFF);
    }
    e->csize++; e->low = (e->low & 0x00FFFFFFULL) << 8;
}
static inline void rc_encode(rcenc *e, uint32_t cum, uint32_t freq) {
    uint32_t r = e->rng >> 16; e->low += (uint64_t)r * cum; e->rng = r * freq;
    while (e->rng < (1u << 24)) { rc_shift(e); e->rng <<= 8; }
}
static void rc_flush(rcenc *e) { for (int i = 0; i < 5; i++) rc_shift(e); }

typedef struct { const uint8_t *data; int64_t base, pos; uint64_t code, rng; } rcdec;
static inline int rc_decode(rcdec *d, const uint16_t *f, int k) {
    uint64_t r = d->rng >> 16, v = d->code / r;
    if (v >= 65536) v = 65535;
    uint64_t cum = 0; int j = 0;
    while (j < k - 1 && cum + f[j] <= v) { cum += f[j]; j++; }
    d->code -= r * cum; d->rng = r * f[j];
    while (d->rng < (1u << 24)) { d->code = (d->code << 8) | d->data[d->base + d->pos]; d->pos++; d->rng <<= 8; }
    return j;
}

/* ------------------------------------------------------------------------------------------- the wavefront */
typedef struct {
    int ncomp, rows[TC_MAXC], cols[TC_MAXC]; int32_t qt[TC_MAXC][64]; int qidx[TC_MAXC];
    int16_t *dec[TC_MAXC]; int64_t *dcg[TC_MAXC];          /* decoded grids, DC values */
    const int16_t *truth[TC_MAXC];                        /* encode: the true coefficients */
    int sid0[TC_MAXC];
    const uint8_t *side; int64_t side_len;                 /* side information (v2 archives); conditioning = int16 LE values */
    float *bits[TC_MAXC];                                 /* encode stats (optional): bits per block per group, (rows, cols, NG) */
} photo_t;
/* one (photo, band) row of a step: w blocks at columns c0, c0 + cs, ... of a row W wide (row-parallel: c0 0, cs 1, w W;
   checkerboard pass par: c0 = par, cs 2). s = the DC predictor's left distance (2 in checkerboard pass 1, else 1) */
typedef struct { int pi, b, r, w; int64_t off; int sid; int W, c0, cs, s; } item_t;
typedef struct {                                          /* per-stream coder state */
    rcenc *A, *B; bits_t *R;                              /* encode */
    rcdec *dA, *dB; const uint8_t *raw; int64_t *raw_off, *raw_pos;   /* decode */
} streams_t;

typedef struct {
    photo_t *P; item_t *it; int nit, ci, k, band, checker, par; int16_t *ctx; uint8_t *fl; int32_t *q, *qa;
} ctx_job;
static void ctx_range(void *p, int64_t lo, int64_t hi) {   /* common.contexts (want_dct=False) + band-top zeroing */
    ctx_job *J = (ctx_job *)p; const int NBk = J->checker ? 8 : 7, NF = J->checker ? 7 : 6;
    for (int64_t t = lo; t < hi; t++) {
        item_t *I = &J->it[t]; photo_t *ph = &J->P[I->pi]; int ci = J->ci;
        const int16_t *Cg = ph->dec[ci]; int W = ph->cols[ci];
        int use_y = ci >= 1 && ph->rows[0] == ph->rows[ci] && ph->cols[0] == ph->cols[ci];
        int use_cb = ci == 2 && ph->rows[1] == ph->rows[ci] && ph->cols[1] == ph->cols[ci];
        const int32_t *q = ph->qt[ph->qidx[ci]];
        const int32_t *qa0 = ph->qt[ph->qidx[0]], *qa1 = ph->qt[ph->ncomp > 1 ? ph->qidx[1] : 0];
        for (int j = 0; j < I->w; j++) {
            int c = I->c0 + j * I->cs;
            int64_t i = I->off + j; int16_t *cx = J->ctx + i * NBk * 64; uint8_t *f = J->fl + i * NF;
            memset(cx, 0, NBk * 64 * 2); memset(f, 0, NF);
            for (int k = 0; k < 4; k++) {
                int dr = k < 3 ? -1 : 0, dc = k < 3 ? k - 1 : -1; int r2 = I->r + dr, c2 = c + dc;
                int ok = r2 >= 0 && c2 >= 0 && c2 < W;
                if (k < 3 && J->k == 0) ok = 0;
                if (k == 3 && J->checker && J->par == 0) ok = 0;      /* checkerboard pass 1: no L (and no R) */
                f[k] = (uint8_t)ok;
                if (ok) memcpy(cx + k * 64, Cg + ((int64_t)r2 * W + c2) * 64, 128);
            }
            if (J->checker && J->par == 1 && c + 1 < W) { f[6] = 1; memcpy(cx + 7 * 64, Cg + ((int64_t)I->r * W + c + 1) * 64, 128); }   /* R */
            memcpy(cx + 4 * 64, Cg + ((int64_t)I->r * W + c) * 64, 128);
            if (use_y) { f[4] = 1; memcpy(cx + 5 * 64, ph->dec[0] + ((int64_t)I->r * W + c) * 64, 128); }
            if (use_cb) { f[5] = 1; memcpy(cx + 6 * 64, ph->dec[1] + ((int64_t)I->r * W + c) * 64, 128); }
            memcpy(J->q + i * 64, q, 256); memcpy(J->qa + i * 128, qa0, 256); memcpy(J->qa + i * 128 + 64, qa1, 256);
        }
    }
}

/* DC predictor with left distance s (codec_fast._dc_pred_s): band top -> the left value (0 at the row start); else
   MED(L, A, AL) with L = (r, c-s), AL = (r-1, c-s), or A when there is no left value. s = 1 is the row-parallel
   predictor and the checkerboard's pass 2; s = 2 is checkerboard pass 1 (L2, AL2). */
static inline int64_t dc_pred(const int64_t *D, int W, int r, int c, int s, int top) {
    if (top) return c >= s ? D[(int64_t)r * W + c - s] : 0;
    int64_t A = D[(int64_t)(r - 1) * W + c];
    if (c < s) return A;
    int64_t L = D[(int64_t)r * W + c - s], AL = D[(int64_t)(r - 1) * W + c - s], mx = L > A ? L : A, mn = L < A ? L : A;
    return AL >= mx ? mn : (AL <= mn ? mx : L + A - AL);
}
static void dc_resid_row(const int64_t *D, const item_t *I, int band, int64_t *out) {   /* _dc_resid_row / _dc_resid_cb */
    int top = (I->r % band) == 0;
    for (int j = 0; j < I->w; j++) { int c = I->c0 + j * I->cs; out[j] = D[(int64_t)I->r * I->W + c] - dc_pred(D, I->W, I->r, c, I->s, top); }
}
static void dc_rebuild_row(int64_t *D, const item_t *I, int band, const int64_t *resid) {   /* _dc_rebuild_row / _dc_rebuild_cb */
    int top = (I->r % band) == 0;
    for (int j = 0; j < I->w; j++) { int c = I->c0 + j * I->cs; D[(int64_t)I->r * I->W + c] = resid[j] + dc_pred(D, I->W, I->r, c, I->s, top); }
}

typedef struct {
    photo_t *P; item_t *it; int ci, g, npos, band, enc; streams_t *S;
    const uint16_t *f1, *ft; int64_t *vals; int32_t *slot; const int64_t *tail_start; const int64_t *tail_cnt;
} sym_job;

/* encode pass 1: values and slots of every symbol (parallel over items) */
static void enc_vals_range(void *p, int64_t lo, int64_t hi) {
    sym_job *J = (sym_job *)p;
    for (int64_t t = lo; t < hi; t++) {
        item_t *I = &J->it[t]; photo_t *ph = &J->P[I->pi]; int64_t base = I->off * J->npos;
        if (J->g == 0) dc_resid_row(ph->dcg[J->ci], I, J->band, J->vals + base);       /* dcg holds the true DC in encode */
        else {
            const int16_t *row = ph->truth[J->ci] + (int64_t)I->r * I->W * 64;
            for (int b = 0; b < I->w; b++) { int c = I->c0 + b * I->cs;
                for (int j = 0; j < J->npos; j++) J->vals[base + (int64_t)b * J->npos + j] = row[(int64_t)c * 64 + TC_POS[J->g][j]]; }
        }
        for (int64_t i = base; i < base + (int64_t)I->w * J->npos; i++) J->slot[i] = INV[value_class(J->vals[i])];
    }
}
/* encode pass 2: stage-1 and tail symbols + raw bits into each item's stream */
static void enc_code_range(void *p, int64_t lo, int64_t hi) {
    sym_job *J = (sym_job *)p;
    for (int64_t t = lo; t < hi; t++) {
        item_t *I = &J->it[t]; int64_t base = I->off * J->npos, cnt = (int64_t)I->w * J->npos; int s = I->sid;
        int64_t tp = J->tail_start[t];
        for (int64_t i = base; i < base + cnt; i++) {
            int sl = J->slot[i], s1 = sl < K1 ? sl : K1; const uint16_t *f = J->f1 + i * (K1 + 1);
            uint32_t cum = 0; for (int j = 0; j < s1; j++) cum += f[j];
            rc_encode(&J->S->A[s], cum, f[s1]);
            if (sl >= K1) {
                const uint16_t *ft = J->ft + tp * NT; int s2 = sl - K1; uint32_t c2 = 0;
                for (int j = 0; j < s2; j++) c2 += ft[j];
                rc_encode(&J->S->B[s], c2, ft[s2]); tp++;
            }
            extra_bits(&J->S->R[s], J->vals[i]);
            float *bb = J->P[I->pi].bits[J->ci];
            if (bb) {                                             /* the ideal code length of this symbol (stats only) */
                double b = 16.0 - log2((double)f[s1]);
                if (sl >= K1) b += 16.0 - log2((double)J->ft[(tp - 1) * NT + (sl - K1)]);
                int64_t a = J->vals[i] < 0 ? -J->vals[i] : J->vals[i];
                if (a >= 32 && a < 2048) { int bk = bucket(a); b += bitlen64(EDGES[bk + 1] - EDGES[bk]) - 1; }
                else if (a >= 2048) { int z = bitlen64(a - 2048 + 1) - 1; b += 2 * z + 1; }
                int64_t blk = I->c0 + (i - base) / J->npos * I->cs;
                bb[((int64_t)I->r * I->W + blk) * TC_NG + J->g] += (float)b;
            }
        }
    }
}
/* decode pass 1: stage-1 symbols */
static void dec_s1_range(void *p, int64_t lo, int64_t hi) {
    sym_job *J = (sym_job *)p;
    for (int64_t t = lo; t < hi; t++) {
        item_t *I = &J->it[t]; int64_t base = I->off * J->npos, cnt = (int64_t)I->w * J->npos; rcdec *d = &J->S->dA[I->sid];
        for (int64_t i = base; i < base + cnt; i++) J->slot[i] = rc_decode(d, J->f1 + i * (K1 + 1), K1 + 1);
    }
}
/* decode pass 2: tail symbols, then values (raw bits) */
static void dec_vals_range(void *p, int64_t lo, int64_t hi) {
    sym_job *J = (sym_job *)p;
    for (int64_t t = lo; t < hi; t++) {
        item_t *I = &J->it[t]; int64_t base = I->off * J->npos, cnt = (int64_t)I->w * J->npos; int s = I->sid;
        rcdec *d = &J->S->dB[s]; int64_t tp = J->tail_start[t];
        const uint8_t *raw = J->S->raw; int64_t rb = J->S->raw_off[s], rp = J->S->raw_pos[s];
        for (int64_t i = base; i < base + cnt; i++) {
            int sl = J->slot[i];
            if (sl == K1) { sl = K1 + rc_decode(d, J->ft + tp * NT, NT); tp++; }
            int c = PERM[sl]; int64_t v;
            if (c < NX) v = c - 31;
            else if (c < NX + 2 * NB) {
                int b = (c - NX) / 2, neg = (c - NX) % 2; int64_t lo2 = EDGES[b], w = EDGES[b + 1] - EDGES[b]; int nbits = 0;
                while (((int64_t)1 << nbits) < w) nbits++;
                int64_t off = 0; for (int q = 0; q < nbits; q++) { off = (off << 1) | raw[rb + rp]; rp++; }
                v = neg ? -(lo2 + off) : lo2 + off;
            } else {
                int neg = c - (NX + 2 * NB); int z = 0;
                while (raw[rb + rp] == 0) { z++; rp++; }
                rp++; int64_t x = 1;
                for (int q = 0; q < z; q++) { x = (x << 1) | raw[rb + rp]; rp++; }
                x -= 1; v = neg ? -(2048 + x) : 2048 + x;
            }
            J->vals[i] = v;
        }
        J->S->raw_pos[s] = rp;
    }
}
/* write the group's values into the grids and the step's cur */
typedef struct { photo_t *P; item_t *it; int ci, g, npos, band, enc; const int64_t *vals; int16_t *cur; } put_job;
static void put_range(void *p, int64_t lo, int64_t hi) {
    put_job *J = (put_job *)p;
    for (int64_t t = lo; t < hi; t++) {
        item_t *I = &J->it[t]; photo_t *ph = &J->P[I->pi]; int W = I->W; int64_t base = I->off * J->npos;
        int16_t *drow = ph->dec[J->ci] + (int64_t)I->r * W * 64;
        if (J->g == 0) {
            int64_t *D = ph->dcg[J->ci];
            if (!J->enc) dc_rebuild_row(D, I, J->band, J->vals + base);
            for (int b = 0; b < I->w; b++) { int c = I->c0 + b * I->cs; int16_t v = (int16_t)D[(int64_t)I->r * W + c]; drow[(int64_t)c * 64] = v; J->cur[(I->off + b) * 64] = v; }
        } else {
            for (int b = 0; b < I->w; b++) { int c = I->c0 + b * I->cs;
                for (int j = 0; j < J->npos; j++) {
                    int16_t v = (int16_t)J->vals[base + (int64_t)b * J->npos + j]; int pos = TC_POS[J->g][j];
                    drow[(int64_t)c * 64 + pos] = v; J->cur[(I->off + b) * 64 + pos] = v;
                } }
        }
    }
}

static int lockstep(tc_backend *be, int band, photo_t *P, int np, int enc, streams_t *S, int sid0) {
    init_tables();
    int maxc = 0, nsid = sid0;
    for (int p = 0; p < np; p++) {
        if (P[p].ncomp > maxc) maxc = P[p].ncomp;
        for (int c = 0; c < P[p].ncomp; c++) { P[p].sid0[c] = nsid; nsid += (P[p].rows[c] + band - 1) / band; }
    }
    int rc = 0; const int cb = be->checker, npass = cb ? 2 : 1;    /* checkerboard: each row in two passes (even, odd columns) */
    for (int ci = 0; ci < maxc && !rc; ci++)
        for (int kp = 0; kp < band * npass && !rc; kp++) {
            int k = kp / npass, par = cb ? kp % npass : -1;
            int nit = 0, cap = 0; item_t *it = NULL; int64_t n = 0;
            for (int p = 0; p < np; p++) {
                if (ci >= P[p].ncomp) continue;
                int h = P[p].rows[ci], W = P[p].cols[ci], w = cb ? (W - par + 1) / 2 : W;
                if (w <= 0) continue;
                for (int b = 0; b * band < h; b++) {
                    int r = b * band + k; if (r >= h) continue;
                    if (nit == cap) { cap = cap ? 2 * cap : 256; it = (item_t *)realloc(it, cap * sizeof(item_t)); }
                    it[nit++] = (item_t){p, b, r, w, n, P[p].sid0[ci] + b, W, cb ? par : 0, cb ? 2 : 1, cb && par == 0 ? 2 : 1}; n += w;
                }
            }
            if (!nit) { free(it); continue; }
            int step = ci * band * npass + kp; double tt = tc_now();
            const int NBk = cb ? 8 : 7, NF = cb ? 7 : 6;
            int16_t *ctx = (int16_t *)malloc(n * NBk * 64 * 2); uint8_t *fl = (uint8_t *)malloc(n * NF);
            int32_t *q = (int32_t *)malloc(n * 64 * 4), *qa = (int32_t *)malloc(n * 128 * 4);
            ctx_job cj = {P, it, nit, ci, k, band, cb, par, ctx, fl, q, qa}; tc_parallel_for(nit, 1, ctx_range, &cj);
            tc_trace("cpu_contexts", tt, tc_now(), step, -1, n); tt = tc_now();
            int cdim = P[it[0].pi].side_len / 2; int32_t *cond = NULL;
            for (int t = 0; t < nit; t++) if (P[it[t].pi].side_len / 2 != cdim) rc = -21;
            if (cdim > 0 && !rc) {
                cond = (int32_t *)malloc(sizeof(int32_t) * n * cdim);
                for (int t = 0; t < nit; t++) { const uint8_t *sd = P[it[t].pi].side;
                    for (int c = 0; c < it[t].w; c++) for (int d = 0; d < cdim; d++) cond[(it[t].off + c) * cdim + d] = (int16_t)(sd[2 * d] | sd[2 * d + 1] << 8); }
            }
            if (!rc) rc = be->trunk(be->self, n, ctx, fl, ci, q, qa, cond, cdim);
            tc_trace("cpu_trunk_submit", tt, tc_now(), step, -1, n);
            free(cond);
            free(ctx); free(fl); free(qa);
            int16_t *cur = (int16_t *)calloc(n * 64, 2);
            int64_t *ts = (int64_t *)malloc(sizeof(int64_t) * (nit + 1));
            for (int g = 0; g < TC_NG && !rc; g++) {
                int npos = TC_NPOS[g]; int64_t m = n * npos;
                uint16_t *f1 = (uint16_t *)malloc(m * (K1 + 1) * 2); int64_t *vals = (int64_t *)calloc(m, 8); int32_t *slot = (int32_t *)malloc(m * 4);
                tt = tc_now(); rc = be->stage1(be->self, g, cur, f1); tc_trace("cpu_stage1_call", tt, tc_now(), step, g, m); tt = tc_now();
                sym_job sj = {P, it, ci, g, npos, band, enc, S, f1, NULL, vals, slot, ts, NULL};
                if (enc) tc_parallel_for(nit, 1, enc_vals_range, &sj);
                else tc_parallel_for(nit, 1, dec_s1_range, &sj);
                tc_trace(enc ? "cpu_values" : "cpu_rc_stage1", tt, tc_now(), step, g, m); tt = tc_now();
                int64_t ntail = 0;                                    /* tail rows, in order; each item's first tail index */
                for (int t = 0; t < nit; t++) {
                    ts[t] = ntail; int64_t b0 = it[t].off * npos, b1 = b0 + (int64_t)it[t].w * npos;
                    for (int64_t i = b0; i < b1; i++) ntail += enc ? slot[i] >= K1 : slot[i] == K1;
                }
                int64_t *rows = (int64_t *)malloc(sizeof(int64_t) * (ntail + 1)); int64_t o = 0;
                for (int64_t i = 0; i < m; i++) if (enc ? slot[i] >= K1 : slot[i] == K1) rows[o++] = i;
                uint16_t *ft = (uint16_t *)malloc((ntail + 1) * NT * 2);
                tc_trace("cpu_tail_list", tt, tc_now(), step, g, ntail); tt = tc_now();
                if (ntail && !rc) rc = be->tail(be->self, g, ntail, rows, ft);
                tc_trace("cpu_tail_call", tt, tc_now(), step, g, ntail); tt = tc_now();
                sj.ft = ft;
                if (enc) tc_parallel_for(nit, 1, enc_code_range, &sj);
                else tc_parallel_for(nit, 1, dec_vals_range, &sj);
                if (enc && g == 0) { /* encode: dcg already holds the truth */ }
                tc_trace(enc ? "cpu_rc_encode" : "cpu_rc_tail_values", tt, tc_now(), step, g, m); tt = tc_now();
                put_job pj = {P, it, ci, g, npos, band, enc, vals, cur}; tc_parallel_for(nit, 1, put_range, &pj);
                tc_trace("cpu_put", tt, tc_now(), step, g, m);
                free(f1); free(vals); free(slot); free(rows); free(ft);
            }
            free(ts); free(cur); free(q); free(it);
        }
    return rc;
}

/* Several photo groups, each a wavefront of its own on its own backend instance, run in parallel threads, so one
   group's CPU work (contexts, range coding) overlaps another's GPU work. Groups are consecutive photos and own
   disjoint streams, so the bytes are the same as with one group. */
#include <pthread.h>
typedef struct { tc_backend *be; int band; photo_t *P; int np, enc; streams_t *S; int sid0, rc; } grp_job;
static void *grp_run(void *p) { grp_job *g = (grp_job *)p; g->rc = lockstep(g->be, g->band, g->P, g->np, g->enc, g->S, g->sid0); return NULL; }
static int lockstep_groups(tc_backend **be, int nbe, int band, photo_t *P, int np, int enc, streams_t *S) {
    init_tables();
    if (nbe <= 1 || np < 2) return lockstep(be[0], band, P, np, enc, S, 0);
    int G = nbe < np ? nbe : np; int64_t tot = 0, *w = (int64_t *)malloc(8 * np);
    for (int p = 0; p < np; p++) { w[p] = 0; for (int c = 0; c < P[p].ncomp; c++) w[p] += (int64_t)P[p].rows[c] * P[p].cols[c]; tot += w[p]; }
    grp_job J[64]; pthread_t th[64]; int start = 0, sid = 0; int64_t acc = 0;
    for (int g = 0; g < G; g++) {
        int end = start + 1;                                         /* at least one photo per group */
        if (g == G - 1) end = np;
        else { acc += w[start]; while (end < np - (G - 1 - g) && acc + w[end] <= tot * (g + 1) / G) { acc += w[end]; end++; } }
        J[g] = (grp_job){be[g], band, P + start, end - start, enc, S, sid, 0};
        for (int p = start; p < end; p++) for (int c = 0; c < P[p].ncomp; c++) sid += (P[p].rows[c] + band - 1) / band;
        start = end;
    }
    for (int g = 1; g < G; g++) pthread_create(&th[g], NULL, grp_run, &J[g]);
    grp_run(&J[0]);
    int rc = J[0].rc;
    for (int g = 1; g < G; g++) { pthread_join(th[g], NULL); if (J[g].rc) rc = J[g].rc; }
    free(w); return rc;
}

/* ------------------------------------------------------------------------------------------- JSON (index) */
static void json_str(bytes_t *o, const char *s) {           /* json.dumps(str), ensure_ascii=True */
    bpush(o, '"');
    const unsigned char *p = (const unsigned char *)s;
    while (*p) {
        uint32_t cp; int len = 1;
        if (*p < 0x80) cp = *p;
        else if ((*p >> 5) == 6) { cp = (*p & 31) << 6 | (p[1] & 63); len = 2; }
        else if ((*p >> 4) == 14) { cp = (*p & 15) << 12 | (p[1] & 63) << 6 | (p[2] & 63); len = 3; }
        else { cp = (*p & 7) << 18 | (p[1] & 63) << 12 | (p[2] & 63) << 6 | (p[3] & 63); len = 4; }
        p += len; char tmp[16];
        if (cp == '"') bappend(o, "\\\"", 2);
        else if (cp == '\\') bappend(o, "\\\\", 2);
        else if (cp == '\n') bappend(o, "\\n", 2);
        else if (cp == '\r') bappend(o, "\\r", 2);
        else if (cp == '\t') bappend(o, "\\t", 2);
        else if (cp == '\b') bappend(o, "\\b", 2);
        else if (cp == '\f') bappend(o, "\\f", 2);
        else if (cp < 0x20 || (cp >= 0x7F && cp < 0x10000)) { if (cp == 0x7F) bpush(o, 0x7F); else { snprintf(tmp, 16, "\\u%04x", cp); bappend(o, tmp, 6); } }
        else if (cp >= 0x10000) { uint32_t v = cp - 0x10000; snprintf(tmp, 16, "\\u%04x\\u%04x", 0xD800 + (v >> 10), 0xDC00 + (v & 0x3FF)); bappend(o, tmp, 12); }
        else bpush(o, (uint8_t)cp);
    }
    bpush(o, '"');
}
static void json_ints(bytes_t *o, const char *key, const int64_t *v, int n) {
    char tmp[32]; bpush(o, '"'); bappend(o, key, strlen(key)); bappend(o, "\": [", 4);
    for (int i = 0; i < n; i++) { int l = snprintf(tmp, 32, "%s%lld", i ? ", " : "", (long long)v[i]); bappend(o, tmp, l); }
    bpush(o, ']');
}

/* minimal parser for the index object */
typedef struct { const char *p, *e; } jp;
static void jws(jp *j) { while (j->p < j->e && (*j->p == ' ' || *j->p == '\n' || *j->p == '\t' || *j->p == '\r')) j->p++; }
static int jlit(jp *j, char c) { jws(j); if (j->p < j->e && *j->p == c) { j->p++; return 1; } return 0; }
static void utf8_put(bytes_t *o, uint32_t cp) {
    if (cp < 0x80) bpush(o, (uint8_t)cp);
    else if (cp < 0x800) { bpush(o, 0xC0 | (cp >> 6)); bpush(o, 0x80 | (cp & 63)); }
    else if (cp < 0x10000) { bpush(o, 0xE0 | (cp >> 12)); bpush(o, 0x80 | ((cp >> 6) & 63)); bpush(o, 0x80 | (cp & 63)); }
    else { bpush(o, 0xF0 | (cp >> 18)); bpush(o, 0x80 | ((cp >> 12) & 63)); bpush(o, 0x80 | ((cp >> 6) & 63)); bpush(o, 0x80 | (cp & 63)); }
}
static char *jstring(jp *j) {
    if (!jlit(j, '"')) return NULL;
    bytes_t o = {0};
    while (j->p < j->e && *j->p != '"') {
        if (*j->p == '\\') {
            j->p++; char c = *j->p++;
            if (c == 'u') {
                uint32_t cp = (uint32_t)strtol((char[5]){j->p[0], j->p[1], j->p[2], j->p[3], 0}, NULL, 16); j->p += 4;
                if (cp >= 0xD800 && cp < 0xDC00 && j->p + 6 <= j->e && j->p[0] == '\\' && j->p[1] == 'u') {
                    uint32_t lo = (uint32_t)strtol((char[5]){j->p[2], j->p[3], j->p[4], j->p[5], 0}, NULL, 16); j->p += 6;
                    cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                }
                utf8_put(&o, cp);
            } else bpush(&o, c == 'n' ? '\n' : c == 'r' ? '\r' : c == 't' ? '\t' : c == 'b' ? '\b' : c == 'f' ? '\f' : (uint8_t)c);
        } else bpush(&o, (uint8_t)*j->p++);
    }
    j->p++; bpush(&o, 0); return (char *)o.b;
}
static int jskip(jp *j) {                                       /* skip any JSON value (unknown keys) */
    jws(j); if (j->p >= j->e) return -1;
    char c = *j->p;
    if (c == '"') { free(jstring(j)); return 0; }
    if (c == '[' || c == '{') {
        char close = c == '[' ? ']' : '}'; j->p++;
        if (jlit(j, close)) return 0;
        do { if (c == '{') { free(jstring(j)); if (!jlit(j, ':')) return -1; } if (jskip(j)) return -1; } while (jlit(j, ','));
        return jlit(j, close) ? 0 : -1;
    }
    while (j->p < j->e && *j->p != ',' && *j->p != '}' && *j->p != ']') j->p++;   /* number, true, false, null */
    return 0;
}

static int64_t *jints(jp *j, int *n) {
    *n = 0; if (!jlit(j, '[')) return NULL;
    int64_t *v = NULL; int cap = 0;
    if (jlit(j, ']')) return (int64_t *)calloc(1, 8);
    do { jws(j); char *end; long long x = strtoll(j->p, &end, 10); j->p = end; if (*n == cap) { cap = cap ? 2 * cap : 64; v = (int64_t *)realloc(v, cap * 8); } v[(*n)++] = x; } while (jlit(j, ','));
    jlit(j, ']'); return v;
}

/* ------------------------------------------------------------------------------------------- container */
static const char *base_name(const char *p) { const char *s = strrchr(p, '/'); return s ? s + 1 : p; }
static int read_file(const char *path, uint8_t **b, int64_t *n) {
    FILE *f = fopen(path, "rb"); if (!f) return -1;
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    *b = (uint8_t *)malloc(*n > 0 ? *n : 1);
    int ok = fread(*b, 1, *n, f) == (size_t)*n; fclose(f); return ok ? 0 : -1;
}

int tc_encode_chunk(tc_backend *be, int band, int nfiles, const char *const *paths, uint8_t **blob, int64_t *bloblen, tc_encstats *st) {
    return tc_encode_chunk_groups(&be, 1, band, nfiles, paths, blob, bloblen, st);
}
int tc_encode_chunk_groups(tc_backend **bes, int nbe, int band, int nfiles, const char *const *paths, uint8_t **blob, int64_t *bloblen, tc_encstats *st) {
    return tc_encode_chunk_stats(bes, nbe, band, nfiles, paths, blob, bloblen, st, NULL);
}
/* stats_dir: if set, writes <dir>/<name>.bits per coded photo: u32 ncomp, then per component u32 rows, u32 cols and
   rows * cols * NG float32 = the ideal code length (bits) of each block's symbols per coefficient group, incl. raw bits */
int tc_encode_chunk_stats(tc_backend **bes, int nbe, int band, int nfiles, const char *const *paths, uint8_t **blob, int64_t *bloblen, tc_encstats *st,
                          const char *stats_dir) {
    memset(st, 0, sizeof *st);
    photo_t *P = (photo_t *)calloc(nfiles, sizeof(photo_t)); tc_prep *prep = (tc_prep *)calloc(nfiles, sizeof(tc_prep));
    st->names = (char **)calloc(nfiles, sizeof(char *)); st->skipped = (char **)calloc(nfiles, sizeof(char *)); st->why = (char **)calloc(nfiles, sizeof(char *));
    bytes_t *metas = (bytes_t *)calloc(nfiles, sizeof(bytes_t)); char *kinds = (char *)calloc(nfiles + 1, 1); int np = 0;
    for (int f = 0; f < nfiles; f++) {
        uint8_t *b; int64_t n;
        if (read_file(paths[f], &b, &n)) { st->skipped[st->nskipped] = strdup(base_name(paths[f])); st->why[st->nskipped++] = strdup("unreadable"); continue; }
        tc_prep *pr = &prep[np]; tc_prepare(b, n, pr); free(b);
        if (!pr->kind) { st->skipped[st->nskipped] = strdup(base_name(paths[f])); st->why[st->nskipped++] = strdup(pr->why); tc_prep_free(pr); continue; }
        photo_t *ph = &P[np]; ph->ncomp = pr->ncomp; memcpy(ph->qt, pr->qt, sizeof ph->qt); memcpy(ph->qidx, pr->qidx, sizeof ph->qidx);
        for (int c = 0; c < pr->ncomp; c++) {
            ph->rows[c] = pr->rows[c]; ph->cols[c] = pr->cols[c]; int64_t m = (int64_t)pr->rows[c] * pr->cols[c];
            ph->truth[c] = pr->grid[c]; ph->dec[c] = (int16_t *)calloc(m * 64, 2); ph->dcg[c] = (int64_t *)malloc(m * 8);
            for (int64_t i = 0; i < m; i++) ph->dcg[c][i] = pr->grid[c][i * 64];      /* encode: DC truth */
            if (stats_dir) ph->bits[c] = (float *)calloc(m * TC_NG, sizeof(float));
        }
        uint8_t *x; int64_t xl;
        if (tc_xz_compress(pr->meta, pr->metalen, &x, &xl)) return -2;
        metas[np].b = x; metas[np].n = xl; kinds[np] = (char)pr->kind; st->names[np] = strdup(base_name(paths[f])); np++;
    }
    st->nfiles = np;
    int nsid = 0; for (int p = 0; p < np; p++) for (int c = 0; c < P[p].ncomp; c++) nsid += (P[p].rows[c] + band - 1) / band;
    streams_t S = {0}; S.A = (rcenc *)calloc(nsid + 1, sizeof(rcenc)); S.B = (rcenc *)calloc(nsid + 1, sizeof(rcenc)); S.R = (bits_t *)calloc(nsid + 1, sizeof(bits_t));
    for (int s = 0; s < nsid; s++) { rc_init(&S.A[s]); rc_init(&S.B[s]); }
    int rc = lockstep_groups(bes, nbe, band, P, np, 1, &S);
    if (rc) return rc;
    int64_t *la = (int64_t *)malloc(8 * (nsid + 1)), *lb = (int64_t *)malloc(8 * (nsid + 1)), *lr = (int64_t *)malloc(8 * (nsid + 1)), *lm = (int64_t *)malloc(8 * (np + 1));
    for (int s = 0; s < nsid; s++) { rc_flush(&S.A[s]); rc_flush(&S.B[s]); bitfinish(&S.R[s]); la[s] = S.A[s].out.n; lb[s] = S.B[s].out.n; lr[s] = S.R[s].bytes.n; }
    for (int p = 0; p < np; p++) lm[p] = metas[p].n;
    bytes_t ib = {0}; char tmp[64];
    bappend(&ib, "{\"names\": [", 11);
    for (int p = 0; p < np; p++) { if (p) bappend(&ib, ", ", 2); json_str(&ib, st->names[p]); }
    bappend(&ib, "], \"kinds\": [", 13);
    for (int p = 0; p < np; p++) { if (p) bappend(&ib, ", ", 2); char kk[2] = {kinds[p], 0}; json_str(&ib, kk); }
    int l = snprintf(tmp, 64, "], \"band\": %d, \"n\": %d, ", band, nsid); bappend(&ib, tmp, l);
    json_ints(&ib, "a", la, nsid); bappend(&ib, ", ", 2); json_ints(&ib, "b", lb, nsid); bappend(&ib, ", ", 2);
    json_ints(&ib, "r", lr, nsid); bappend(&ib, ", ", 2); json_ints(&ib, "m", lm, np);
    if (bes[0]->checker) { const char *o = ", \"v\": 3, \"order\": \"checker\""; bappend(&ib, o, strlen(o)); }   /* v3: the decode-order field */
    bpush(&ib, '}');
    bytes_t out = {0}; bappend(&out, "NJF2", 4); uint8_t be4[4] = {(uint8_t)(ib.n >> 24), (uint8_t)(ib.n >> 16), (uint8_t)(ib.n >> 8), (uint8_t)ib.n};
    bappend(&out, be4, 4); bappend(&out, ib.b, ib.n);
    for (int p = 0; p < np; p++) bappend(&out, metas[p].b, metas[p].n);
    for (int s = 0; s < nsid; s++) bappend(&out, S.A[s].out.b, S.A[s].out.n);
    for (int s = 0; s < nsid; s++) bappend(&out, S.B[s].out.b, S.B[s].out.n);
    for (int s = 0; s < nsid; s++) bappend(&out, S.R[s].bytes.b, S.R[s].bytes.n);
    st->index_bytes = ib.n + 8; st->attributed = (int64_t *)calloc(np + 1, 8);
    for (int p = 0; stats_dir && p < np; p++) {
        char fn[4096]; snprintf(fn, sizeof fn, "%s/%s.bits", stats_dir, st->names[p]);
        FILE *f = fopen(fn, "wb");
        if (f) {
            uint32_t nc = (uint32_t)P[p].ncomp; fwrite(&nc, 4, 1, f);
            for (int c = 0; c < P[p].ncomp; c++) {
                uint32_t rc2[2] = {(uint32_t)P[p].rows[c], (uint32_t)P[p].cols[c]}; fwrite(rc2, 4, 2, f);
                fwrite(P[p].bits[c], sizeof(float), (size_t)P[p].rows[c] * P[p].cols[c] * TC_NG, f);
            }
            fclose(f);
        }
        for (int c = 0; c < P[p].ncomp; c++) free(P[p].bits[c]);
    }
    for (int p = 0; p < np; p++) {
        st->attributed[p] = metas[p].n;
        for (int c = 0; c < P[p].ncomp; c++) for (int b = 0; b * band < P[p].rows[c]; b++) { int s = P[p].sid0[c] + b; st->attributed[p] += la[s] + lb[s] + lr[s]; }
    }
    for (int s = 0; s < nsid; s++) { free(S.A[s].out.b); free(S.B[s].out.b); free(S.R[s].bytes.b); }
    free(S.A); free(S.B); free(S.R); free(la); free(lb); free(lr); free(lm); free(ib.b);
    for (int p = 0; p < np; p++) { free(metas[p].b); for (int c = 0; c < P[p].ncomp; c++) { free(P[p].dec[c]); free(P[p].dcg[c]); } tc_prep_free(&prep[p]); }
    free(metas); free(kinds); free(P); free(prep);
    *blob = out.b; *bloblen = out.n; return 0;
}

void tc_encstats_free(tc_encstats *st) {
    for (int i = 0; i < st->nfiles; i++) free(st->names[i]);
    for (int i = 0; i < st->nskipped; i++) { free(st->skipped[i]); free(st->why[i]); }
    free(st->names); free(st->skipped); free(st->why); free(st->attributed); memset(st, 0, sizeof *st);
}

int tc_decode_chunk(tc_backend *be, const uint8_t *blob, int64_t bl, tc_decoded *out) { return tc_decode_chunk_groups(&be, 1, blob, bl, out); }
int tc_decode_chunk_groups(tc_backend **bes, int nbe, const uint8_t *blob, int64_t bl, tc_decoded *out) {
    memset(out, 0, sizeof *out);
    if (bl < 8 || memcmp(blob, "NJF2", 4)) return -1;
    int64_t L = (int64_t)blob[4] << 24 | blob[5] << 16 | blob[6] << 8 | blob[7]; if (8 + L > bl) return -1;
    jp j = {(const char *)blob + 8, (const char *)blob + 8 + L};
    char **names = NULL, *kinds = NULL; int nn = 0, nk = 0, band = 0, nsid = 0, na = 0, nb = 0, nr = 0, nm = 0, ns = 0, ver = 1, order = 0;
    int64_t *la = NULL, *lb = NULL, *lr = NULL, *lm = NULL, *lside = NULL;
    if (!jlit(&j, '{')) return -2;
    do {
        char *key = jstring(&j); if (!key || !jlit(&j, ':')) { free(key); return -2; }
        if (!strcmp(key, "names") || !strcmp(key, "kinds")) {
            int is_n = key[0] == 'n'; jlit(&j, '[');
            if (!jlit(&j, ']')) {
                do {
                    char *s = jstring(&j);
                    if (is_n) { names = (char **)realloc(names, sizeof(char *) * (nn + 1)); names[nn++] = s; }
                    else { kinds = (char *)realloc(kinds, nk + 1); kinds[nk++] = s ? s[0] : 0; free(s); }
                } while (jlit(&j, ','));
                jlit(&j, ']');
            }
        } else if (!strcmp(key, "band")) { jws(&j); band = (int)strtol(j.p, (char **)&j.p, 10); }
        else if (!strcmp(key, "n")) { jws(&j); nsid = (int)strtol(j.p, (char **)&j.p, 10); }
        else if (!strcmp(key, "a")) la = jints(&j, &na);
        else if (!strcmp(key, "b")) lb = jints(&j, &nb);
        else if (!strcmp(key, "r")) lr = jints(&j, &nr);
        else if (!strcmp(key, "m")) lm = jints(&j, &nm);
        else if (!strcmp(key, "v")) { jws(&j); ver = (int)strtol(j.p, (char **)&j.p, 10); }
        else if (!strcmp(key, "side")) lside = jints(&j, &ns);           /* v2: side-information bytes per photo */
        else if (!strcmp(key, "order")) {                               /* v3: decode order; absent = row-parallel */
            char *o = jstring(&j); if (!o) { free(key); return -2; }
            order = !strcmp(o, "row") ? 0 : (!strcmp(o, "checker") ? 1 : -1); free(o);
        }
        else if (jskip(&j)) { free(key); return -2; }
        free(key);
    } while (jlit(&j, ','));
    if (!kinds) { kinds = (char *)malloc(nn + 1); for (int i = 0; i < nn; i++) kinds[i] = 'B'; nk = nn; }
    if (ver > 3 || order < 0) return -7;                            /* written by a newer tabcodec */
    for (int g = 0; g < nbe; g++) if (bes[g]->checker != order) return -9;   /* the model must match the archive's decode order */
    if (nk != nn || nm != nn || na != nsid || nb != nsid || nr != nsid || band <= 0 || (lside && ns != nn)) return -3;
    int64_t p = 8 + L; photo_t *P = (photo_t *)calloc(nn + 1, sizeof(photo_t)); uint8_t **meta = (uint8_t **)calloc(nn + 1, sizeof(uint8_t *)); int64_t *mlen = (int64_t *)calloc(nn + 1, 8);
    for (int i = 0; i < nn; i++) {
        if (p + lm[i] > bl || tc_xz_decompress(blob + p, lm[i], &meta[i], &mlen[i])) return -4;
        p += lm[i];
        tc_prep info; if (tc_meta_info(kinds[i], meta[i], mlen[i], &info)) return -5;
        photo_t *ph = &P[i]; ph->ncomp = info.ncomp; memcpy(ph->qt, info.qt, sizeof ph->qt); memcpy(ph->qidx, info.qidx, sizeof ph->qidx);
        for (int c = 0; c < info.ncomp; c++) {
            ph->rows[c] = info.rows[c]; ph->cols[c] = info.cols[c]; int64_t m = (int64_t)info.rows[c] * info.cols[c];
            ph->dec[c] = (int16_t *)calloc(m * 64, 2); ph->dcg[c] = (int64_t *)calloc(m, 8);
        }
    }
    /* stream buffers exactly as codec_fast._streams: all A streams concatenated + 16 zero bytes (and B), raw bits */
    int64_t ta = 0, tb = 0, tr = 0; for (int s = 0; s < nsid; s++) { ta += la[s]; tb += lb[s]; tr += lr[s]; }
    if (p + ta + tb + tr > bl) return -6;
    uint8_t *Ad = (uint8_t *)calloc(ta + 16, 1), *Bd = (uint8_t *)calloc(tb + 16, 1); memcpy(Ad, blob + p, ta); memcpy(Bd, blob + p + ta, tb);
    uint8_t *raw = (uint8_t *)calloc(tr * 8 + 8, 1);
    for (int64_t i = 0; i < tr; i++) for (int k = 0; k < 8; k++) raw[i * 8 + k] = (blob[p + ta + tb + i] >> (7 - k)) & 1;
    streams_t S = {0}; S.dA = (rcdec *)calloc(nsid + 1, sizeof(rcdec)); S.dB = (rcdec *)calloc(nsid + 1, sizeof(rcdec));
    S.raw = raw; S.raw_off = (int64_t *)calloc(nsid + 1, 8); S.raw_pos = (int64_t *)calloc(nsid + 1, 8);
    int64_t oa = 0, ob = 0, orr = 0;
    for (int s = 0; s < nsid; s++) {
        rcdec *d = &S.dA[s]; d->data = Ad; d->base = oa; d->pos = 5; d->rng = 0xFFFFFFFFu; d->code = 0;
        for (int k = 0; k < 5; k++) d->code = (d->code << 8) | Ad[oa + k];
        d = &S.dB[s]; d->data = Bd; d->base = ob; d->pos = 5; d->rng = 0xFFFFFFFFu; d->code = 0;
        for (int k = 0; k < 5; k++) d->code = (d->code << 8) | Bd[ob + k];
        S.raw_off[s] = orr; oa += la[s]; ob += lb[s]; orr += lr[s] * 8;
    }
    int64_t ps = p + ta + tb + tr;                                  /* side information follows the raw streams */
    for (int i = 0; lside && i < nn; i++) {
        if (ps + lside[i] > bl) return -8;
        P[i].side = blob + ps; P[i].side_len = lside[i]; ps += lside[i];
    }
    int rc = lockstep_groups(bes, nbe, band, P, nn, 0, &S);
    if (!rc) {
        out->nfiles = nn; out->names = names; out->data = (uint8_t **)calloc(nn + 1, sizeof(uint8_t *)); out->len = (int64_t *)calloc(nn + 1, 8);
        for (int i = 0; i < nn && !rc; i++) rc = tc_rebuild(kinds[i], meta[i], mlen[i], P[i].dec, &out->data[i], &out->len[i]);
    }
    for (int i = 0; i < nn; i++) { free(meta[i]); for (int c = 0; c < P[i].ncomp; c++) { free(P[i].dec[c]); free(P[i].dcg[c]); } }
    free(meta); free(mlen); free(P); free(Ad); free(Bd); free(raw); free(S.dA); free(S.dB); free(S.raw_off); free(S.raw_pos);
    free(kinds); free(la); free(lb); free(lr); free(lm); free(lside);
    if (rc) { tc_decoded_free(out); }
    return rc;
}

void tc_decoded_free(tc_decoded *d) {
    for (int i = 0; i < d->nfiles; i++) { if (d->names) free(d->names[i]); if (d->data) free(d->data[i]); }
    free(d->names); free(d->data); free(d->len); memset(d, 0, sizeof *d);
}

/* ------------------------------------------------------------------------------------------- CPU backend */
typedef struct { const tc_model *m; int64_t n; int32_t *h, *z, *q; } cpu_be;
static int cpu_trunk(void *s, int64_t n, const int16_t *ctx, const uint8_t *fl, int ci, const int32_t *q, const int32_t *qa,
                     const int32_t *cond, int cdim) {
    cpu_be *b = (cpu_be *)s; b->n = n;
    if (cdim != b->m->cond_dim || cdim != 0) return -20;           /* conditioned models: not implemented yet */
    free(b->h); free(b->z); free(b->q);
    b->h = (int32_t *)malloc(sizeof(int32_t) * n * b->m->trunk); b->z = (int32_t *)malloc(sizeof(int32_t) * n * b->m->head);
    b->q = (int32_t *)malloc(sizeof(int32_t) * n * 64); memcpy(b->q, q, sizeof(int32_t) * n * 64);
    tc_trunk(b->m, n, ctx, fl, ci, q, qa, b->h); return 0;
}
static int cpu_stage1(void *s, int g, const int16_t *cur, uint16_t *f1) {
    cpu_be *b = (cpu_be *)s; int64_t n = b->n, m = n * TC_NPOS[g];
    tc_head(b->m, n, b->h, cur, b->q, g, b->z);
    int32_t *lg = (int32_t *)malloc(sizeof(int32_t) * m * (K1 + 1));
    tc_stage1(b->m, n, b->z, g, lg); tc_freqs(b->m, m, K1 + 1, lg, f1); free(lg); return 0;
}
static int cpu_tail(void *s, int g, int64_t len, const int64_t *rows, uint16_t *ft) {
    cpu_be *b = (cpu_be *)s; int32_t *lg = (int32_t *)malloc(sizeof(int32_t) * len * NT);
    tc_tail(b->m, len, b->z, rows, g, lg); tc_freqs(b->m, len, NT, lg, ft); free(lg); return 0;
}
static void cpu_destroy(void *s) { cpu_be *b = (cpu_be *)s; free(b->h); free(b->z); free(b->q); free(b); }
tc_backend *tc_backend_cpu(const tc_model *m) {
    tc_backend *be = (tc_backend *)calloc(1, sizeof *be); cpu_be *b = (cpu_be *)calloc(1, sizeof *b); b->m = m;
    be->self = b; be->trunk = cpu_trunk; be->stage1 = cpu_stage1; be->tail = cpu_tail; be->destroy = cpu_destroy; be->checker = m->checker; return be;
}
void tc_backend_free(tc_backend *b) { if (b) { b->destroy(b->self); free(b); } }
