#include "tc_jpeg.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

/* ------------------------------------------------------------------------------------------- parsing */
typedef struct { int present, ncounts, nsyms; uint8_t counts[16]; uint8_t syms[256]; } hspec;   /* raw DHT */
typedef struct {
    int ncomp; int cid[TC_MAXC], td[TC_MAXC], ta[TC_MAXC];
    int Ss, Se, Ah, Al, dri;
    hspec dht[2][16];                 /* tables in force at this SOS (parse_prog) */
    int64_t start, end;
} scan_t;
typedef struct {
    int sof, H, W, ncomp, frame; int id[TC_MAXC], h[TC_MAXC], v[TC_MAXC], tq[TC_MAXC];
    int nscans, cap; scan_t *scans;
    hspec dht[2][16]; int dri;        /* state at the end of the walk (jpegcodec.parse semantics) */
    int npieces; int64_t poff[130], plen[130];
} jinfo;

static void jfree(jinfo *J) { free(J->scans); J->scans = NULL; }
static int be16(const uint8_t *p) { return p[0] << 8 | p[1]; }

/* mode 0 = jpegcodec.parse, mode 1 = jpegprog.parse_prog. Returns 0, or < 0 where the Python would raise. */
static int parse(const uint8_t *b, int64_t n, int mode, jinfo *J) {
    memset(J, 0, sizeof *J);
    if (n < 2 || b[0] != 0xFF || b[1] != 0xD8) return -1;
    int64_t i = 2, piece_start = 0;
    while (i < n) {
        if (b[i] != 0xFF) return -2;
        while (i < n && b[i] == 0xFF) i++;
        if (i >= n) return -3;
        int m = b[i]; i++;
        if (m == 0xD9) break;
        if (m == 0x01 || (m >= 0xD0 && m <= 0xD7)) continue;
        if (i + 2 > n) return -4;
        int64_t L = be16(b + i); const uint8_t *seg = b + i + 2; int64_t sl = L - 2;
        if (i + L > n) sl = n - (i + 2);                         /* Python slices short */
        if (sl < 0) sl = 0;
        int is_sof_full = mode == 0 ? (m == 0xC0 || m == 0xC1 || m == 0xC2 || m == 0xC3 || m == 0xC5 || m == 0xC6 || m == 0xC7 ||
                                       m == 0xC9 || m == 0xCA || m == 0xCB || m == 0xCD || m == 0xCE || m == 0xCF)
                                    : (m == 0xC0 || m == 0xC1 || m == 0xC2);
        int is_sof_other = mode == 1 && (m == 0xC3 || m == 0xC5 || m == 0xC6 || m == 0xC7 || m == 0xC9 || m == 0xCA || m == 0xCB ||
                                         m == 0xCD || m == 0xCE || m == 0xCF);
        if (is_sof_full) {
            if (sl < 6) return -5;
            J->sof = m; J->H = be16(seg + 1); J->W = be16(seg + 3); int nc = seg[5];
            if (nc > TC_MAXC || nc < 1 || 6 + 3 * nc > sl) return -6;
            J->ncomp = nc; J->frame = 1;
            for (int k = 0; k < nc; k++) { J->id[k] = seg[6 + 3 * k]; J->h[k] = seg[7 + 3 * k] >> 4; J->v[k] = seg[7 + 3 * k] & 15; J->tq[k] = seg[8 + 3 * k]; }
        } else if (is_sof_other) {
            J->sof = m;
        } else if (m == 0xC4) {
            int64_t j = 0;
            while (j < sl) {
                int tc = seg[j] >> 4, th = seg[j] & 15; hspec hs; memset(&hs, 0, sizeof hs); hs.present = 1;
                int nc = (int)(sl - (j + 1) < 16 ? sl - (j + 1) : 16); if (nc < 0) nc = 0;
                hs.ncounts = nc; int tot = 0;
                for (int k = 0; k < nc; k++) { hs.counts[k] = seg[j + 1 + k]; tot += hs.counts[k]; }
                int64_t avail = sl - (j + 17); if (avail < 0) avail = 0;
                hs.nsyms = (int)(tot < avail ? tot : avail); if (hs.nsyms > 256) return -7;
                memcpy(hs.syms, seg + j + 17, hs.nsyms);
                if (tc < 2) J->dht[tc][th] = hs;
                j += 17 + tot;
            }
        } else if (m == 0xDD) {
            if (sl < 2) return -8;
            J->dri = be16(seg);
        } else if (m == 0xDA) {
            if (sl < 1) return -9;
            int ns = seg[0];
            if (ns > TC_MAXC || 4 + 2 * ns > sl) return -10;
            if (J->nscans == J->cap) { J->cap = J->cap ? 2 * J->cap : 16; J->scans = (scan_t *)realloc(J->scans, J->cap * sizeof(scan_t)); }
            scan_t *S = &J->scans[J->nscans]; memset(S, 0, sizeof *S);
            S->ncomp = ns;
            for (int k = 0; k < ns; k++) { S->cid[k] = seg[1 + 2 * k]; S->td[k] = seg[2 + 2 * k] >> 4; S->ta[k] = seg[2 + 2 * k] & 15; }
            S->Ss = seg[1 + 2 * ns]; S->Se = seg[2 + 2 * ns]; S->Ah = seg[3 + 2 * ns] >> 4; S->Al = seg[3 + 2 * ns] & 15; S->dri = J->dri;
            memcpy(S->dht, J->dht, sizeof J->dht);
            int64_t start = i + L, j = start;
            for (;;) {
                while (j < n && b[j] != 0xFF) j++;
                if (j >= n) return -11;                            /* bytes.index raises */
                if (j + 1 >= n) return -12;
                if (b[j + 1] == 0x00 || (b[j + 1] >= 0xD0 && b[j + 1] <= 0xD7)) { j += 2; continue; }
                break;
            }
            S->start = start; S->end = j; J->nscans++;
            if (mode == 1) {
                if (J->npieces >= 128) return -13;
                J->poff[J->npieces] = piece_start; J->plen[J->npieces] = start - piece_start; J->npieces++; piece_start = j;
            }
            i = j; continue;
        }
        i += L;
    }
    if (mode == 1) { J->poff[J->npieces] = piece_start; J->plen[J->npieces] = n - piece_start; J->npieces++; }
    return 0;
}

/* ------------------------------------------------------------------------------------------- Huffman tables */
typedef struct { int32_t ehuf[256]; int32_t elen[256]; int32_t mincode[17], maxcode[17], valptr[17]; int32_t hv[257]; } htab;

static int canon(const hspec *s, htab *t) {                       /* jpegcodec.canon */
    memset(t, 0, sizeof *t);
    for (int l = 0; l < 17; l++) t->maxcode[l] = -1;
    if (!s->present || s->ncounts < 16) return -1;
    int code = 0, k = 0;
    for (int l = 1; l <= 16; l++) {
        t->valptr[l] = k; t->mincode[l] = code;
        for (int c = 0; c < s->counts[l - 1]; c++) {
            if (k >= s->nsyms) return -2;
            int sym = s->syms[k]; t->ehuf[sym] = code; t->elen[sym] = l; code++; k++;
        }
        t->maxcode[l] = s->counts[l - 1] ? code - 1 : -1;
        code <<= 1;
    }
    for (int q = 0; q < s->nsyms; q++) t->hv[q] = s->syms[q];
    return 0;
}
static const hspec EMPTY_SPEC = {1, 16, 0, {0}, {0}};

/* ------------------------------------------------------------------------------------------- bit I/O */
typedef struct { const uint8_t *d; int64_t n, pos; uint64_t acc; int nbits; } breader;
/* returns bit, or -1 on a marker / end of data (where the Python decoders return an error) */
static inline int getbit(breader *r) {
    if (r->nbits == 0) {
        if (r->pos >= r->n) return -1;
        int byte = r->d[r->pos++];
        if (byte == 0xFF) {
            if (r->pos >= r->n) return -1;
            if (r->d[r->pos] == 0) r->pos++; else return -1;
        }
        r->acc = (r->acc << 8) | (uint64_t)byte; r->nbits = 8;
    }
    r->nbits--; return (int)((r->acc >> r->nbits) & 1);
}
static inline int huffdec(breader *r, const htab *t) {
    int code = 0;
    for (int l = 1; l <= 16; l++) {
        int bit = getbit(r); if (bit < 0) return -2;
        code = (code << 1) | bit;
        if (code <= t->maxcode[l]) { int ix = t->valptr[l] + code - t->mincode[l]; return (ix >= 0 && ix < 257) ? t->hv[ix] : -3; }
    }
    return -3;
}
static inline int64_t getbits(breader *r, int s, int *err) {
    int64_t v = 0;
    for (int k = 0; k < s; k++) { int bit = getbit(r); if (bit < 0) { *err = 1; return 0; } v = (v << 1) | bit; }
    return v;
}
static inline int64_t extend(int64_t v, int s) { return (s > 0 && v < ((int64_t)1 << (s - 1))) ? v - ((int64_t)1 << s) + 1 : v; }

typedef struct { uint8_t *buf; int64_t n, cap; uint64_t acc; int nb; } bwriter;
static inline void bw_byte(bwriter *w, int byte) {
    if (w->n + 2 > w->cap) { w->cap = w->cap ? 2 * w->cap : 1 << 16; w->buf = (uint8_t *)realloc(w->buf, w->cap); }
    w->buf[w->n++] = (uint8_t)byte;
}
static inline void put(bwriter *w, int64_t code, int length) {     /* jpegprog._put (masked; no-op for length 0) */
    if (length <= 0) return;
    w->acc = (w->acc << length) | ((uint64_t)code & (((uint64_t)1 << length) - 1)); w->nb += length;
    while (w->nb >= 8) {
        w->nb -= 8; int byte = (int)((w->acc >> w->nb) & 0xFF); bw_byte(w, byte);
        if (byte == 0xFF) bw_byte(w, 0);
    }
    w->acc = w->nb > 0 ? (w->acc & (((uint64_t)1 << w->nb) - 1)) : 0;
}
static inline void flush1(bwriter *w) { if (w->nb > 0) put(w, ((int64_t)1 << (8 - w->nb)) - 1, 8 - w->nb); }
static inline void rst(bwriter *w, int *k) { bw_byte(w, 0xFF); bw_byte(w, 0xD0 + (*k & 7)); (*k)++; }
static inline int bitlen(int64_t x) { int n = 0; while (x > 0) { n++; x >>= 1; } return n; }

/* ------------------------------------------------------------------------------------------- layout */
static int frame_index(const jinfo *J, int cid) { for (int k = 0; k < J->ncomp; k++) if (J->id[k] == cid) return k; return -1; }
static void maxsamp(const jinfo *J, int *Hm, int *Vm) {
    *Hm = 1; *Vm = 1;
    for (int k = 0; k < J->ncomp; k++) { if (J->h[k] > *Hm) *Hm = J->h[k]; if (J->v[k] > *Vm) *Vm = J->v[k]; }
}
static int64_t cdiv(int64_t a, int64_t b) { return (a + b - 1) / b; }
/* per frame component: real blocks bh x bw, padded ph x pw (comp_layout) */
static void comp_layout(const jinfo *J, int k, int *bh, int *bw, int *ph, int *pw) {
    int Hm, Vm; maxsamp(J, &Hm, &Vm);
    int64_t mx = cdiv(J->W, 8 * Hm), my = cdiv(J->H, 8 * Vm);
    *bw = (int)cdiv(cdiv((int64_t)J->W * J->h[k], Hm), 8); *bh = (int)cdiv(cdiv((int64_t)J->H * J->v[k], Vm), 8);
    *pw = (int)(mx * J->h[k]); *ph = (int)(my * J->v[k]);
}

/* ------------------------------------------------------------------------------------------- baseline */
typedef struct { int n, inter, nmy, nmx; int fk[TC_MAXC], hs[TC_MAXC], vs[TC_MAXC], rows[TC_MAXC], cols[TC_MAXC]; } blay;
static int base_layout(const jinfo *J, const scan_t *S, blay *L) {   /* jpegcodec.layout */
    int Hm, Vm; maxsamp(J, &Hm, &Vm); memset(L, 0, sizeof *L); L->n = S->ncomp;
    for (int k = 0; k < S->ncomp; k++) { L->fk[k] = frame_index(J, S->cid[k]); if (L->fk[k] < 0) return -1; }
    if (S->ncomp == 1) {
        int f = L->fk[0];
        L->cols[0] = (int)cdiv(cdiv((int64_t)J->W * J->h[f], Hm), 8); L->rows[0] = (int)cdiv(cdiv((int64_t)J->H * J->v[f], Vm), 8);
        L->hs[0] = L->vs[0] = 1; L->inter = 0; L->nmy = L->rows[0]; L->nmx = L->cols[0];
        return 0;
    }
    int mx = (int)cdiv(J->W, 8 * Hm), my = (int)cdiv(J->H, 8 * Vm);
    for (int k = 0; k < S->ncomp; k++) { int f = L->fk[k]; L->hs[k] = J->h[f]; L->vs[k] = J->v[f]; L->rows[k] = my * J->v[f]; L->cols[k] = mx * J->h[f]; }
    L->inter = 1; L->nmy = my; L->nmx = mx; return 0;
}

static int base_decode(const uint8_t *b, int64_t n, const jinfo *J, const scan_t *S, const blay *L, int32_t **g, int64_t *endpos, int *bad) {
    htab dt[TC_MAXC], at[TC_MAXC];
    for (int k = 0; k < L->n; k++) if (canon(&J->dht[0][S->td[k]], &dt[k]) || canon(&J->dht[1][S->ta[k]], &at[k])) return -1;
    breader r = {b, n, S->start, 0, 0}; int64_t pred[TC_MAXC] = {0}; *bad = 0; int err = 0;
    int64_t total = (int64_t)L->nmy * L->nmx, dri = J->dri;
    for (int64_t mcu = 0; mcu < total; mcu++) {
        if (dri > 0 && mcu > 0 && mcu % dri == 0) {
            if (r.nbits > 0 && (r.acc & ((1ULL << r.nbits) - 1)) != (1ULL << r.nbits) - 1) (*bad)++;
            r.acc = 0; r.nbits = 0;
            if (r.pos + 1 < n && b[r.pos] == 0xFF && b[r.pos + 1] >= 0xD0 && b[r.pos + 1] <= 0xD7) r.pos += 2; else return -2;
            for (int k = 0; k < L->n; k++) pred[k] = 0;
        }
        int64_t my = mcu / L->nmx, mx = mcu % L->nmx;
        for (int k = 0; k < L->n; k++)
            for (int by = 0; by < L->vs[k]; by++)
                for (int bx = 0; bx < L->hs[k]; bx++) {
                    int64_t rr = my * L->vs[k] + by, cc = mx * L->hs[k] + bx;
                    int32_t *blk = g[k] + (rr * L->cols[k] + cc) * 64;
                    int s = huffdec(&r, &dt[k]); if (s < 0) return -3;
                    int64_t v = extend(getbits(&r, s, &err), s); if (err) return -4;
                    pred[k] += v; blk[0] = (int32_t)pred[k];
                    int i = 1;
                    while (i < 64) {
                        int rs = huffdec(&r, &at[k]); if (rs < 0) return -5;
                        int run = rs >> 4; s = rs & 15;
                        if (s == 0) { if (run == 15) { i += 16; continue; } break; }
                        i += run;
                        v = getbits(&r, s, &err); if (err) return -4;
                        if (v < ((int64_t)1 << (s - 1))) v = v - ((int64_t)1 << s) + 1;
                        if (i < 64) blk[i] = (int32_t)v;
                        i++;
                    }
                }
    }
    if (r.nbits > 0 && (r.acc & ((1ULL << r.nbits) - 1)) != (1ULL << r.nbits) - 1) (*bad)++;
    *endpos = r.pos; return 0;
}

static void base_encode(const jinfo *J, const scan_t *S, const blay *L, int32_t *const *g, const htab *dt, const htab *at, bwriter *w) {
    int64_t pred[TC_MAXC] = {0}; int rk = 0; int64_t total = (int64_t)L->nmy * L->nmx, dri = J->dri;
    for (int64_t mcu = 0; mcu < total; mcu++) {
        if (dri > 0 && mcu > 0 && mcu % dri == 0) { flush1(w); rst(w, &rk); for (int k = 0; k < L->n; k++) pred[k] = 0; }
        int64_t my = mcu / L->nmx, mx = mcu % L->nmx;
        for (int k = 0; k < L->n; k++)
            for (int by = 0; by < L->vs[k]; by++)
                for (int bx = 0; bx < L->hs[k]; bx++) {
                    int64_t rr = my * L->vs[k] + by, cc = mx * L->hs[k] + bx;
                    const int32_t *blk = g[k] + (rr * L->cols[k] + cc) * 64;
                    int64_t d = blk[0] - pred[k]; pred[k] = blk[0];
                    int s = bitlen(d < 0 ? -d : d);
                    put(w, dt[k].ehuf[s], dt[k].elen[s]);
                    if (s > 0) put(w, d >= 0 ? d : d + ((int64_t)1 << s) - 1, s);
                    int run = 0;
                    for (int i = 1; i < 64; i++) {
                        int64_t v = blk[i];
                        if (v == 0) { run++; continue; }
                        while (run > 15) { put(w, at[k].ehuf[0xF0], at[k].elen[0xF0]); run -= 16; }
                        int s2 = bitlen(v < 0 ? -v : v); int rs = (run << 4) | s2;
                        put(w, at[k].ehuf[rs & 255], at[k].elen[rs & 255]);
                        put(w, v >= 0 ? v : v + ((int64_t)1 << s2) - 1, s2); run = 0;
                    }
                    if (run > 0) put(w, at[k].ehuf[0], at[k].elen[0]);
                }
    }
    flush1(w);
}

static int base_supported(const jinfo *J) {
    return (J->sof == 0xC0 || J->sof == 0xC1) && J->nscans == 1 && J->scans[0].Ss == 0 && J->scans[0].Se == 63;
}

/* ------------------------------------------------------------------------------------------- progressive */
/* DC scans over the MCU-padded grids (interleaved) or the real blocks (single component); first pass sets v << Al,
   refinement ORs in bit Al (jpegprog._decode_dc). */
typedef struct { int n, inter, nmy, nmx; int fk[TC_MAXC], hs[TC_MAXC], vs[TC_MAXC], stride[TC_MAXC]; } play;
static void dc_layout(const jinfo *J, const scan_t *S, play *P) {
    memset(P, 0, sizeof *P); P->n = S->ncomp; P->inter = S->ncomp > 1;
    for (int k = 0; k < S->ncomp; k++) P->fk[k] = frame_index(J, S->cid[k]);
    int Hm, Vm; maxsamp(J, &Hm, &Vm);
    if (P->inter) {
        P->nmy = (int)cdiv(J->H, 8 * Vm); P->nmx = (int)cdiv(J->W, 8 * Hm);
        for (int k = 0; k < P->n; k++) { int bh, bw, ph, pw; comp_layout(J, P->fk[k], &bh, &bw, &ph, &pw); P->hs[k] = J->h[P->fk[k]]; P->vs[k] = J->v[P->fk[k]]; P->stride[k] = pw; }
    } else {
        int bh, bw, ph, pw; comp_layout(J, P->fk[0], &bh, &bw, &ph, &pw);
        P->nmy = bh; P->nmx = bw; P->hs[0] = P->vs[0] = 1; P->stride[0] = pw;
    }
}

static int prog_decode_dc(const uint8_t *b, int64_t n, const scan_t *S, const play *P, int32_t **G) {
    htab t[TC_MAXC];
    for (int k = 0; k < P->n; k++) if (canon(S->Ah == 0 ? &S->dht[0][S->td[k]] : &EMPTY_SPEC, &t[k])) return -1;
    breader r = {b, n, S->start, 0, 0}; int64_t last[TC_MAXC] = {0}; int err = 0;
    int64_t total = (int64_t)P->nmy * P->nmx;
    for (int64_t mcu = 0; mcu < total; mcu++) {
        if (S->dri > 0 && mcu > 0 && mcu % S->dri == 0) {
            r.acc = 0; r.nbits = 0;
            if (r.pos + 1 < n && b[r.pos] == 0xFF && b[r.pos + 1] >= 0xD0 && b[r.pos + 1] <= 0xD7) r.pos += 2; else return -2;
            for (int k = 0; k < P->n; k++) last[k] = 0;
        }
        int64_t my = mcu / P->nmx, mx = mcu % P->nmx;
        for (int k = 0; k < P->n; k++)
            for (int by = 0; by < (P->inter ? P->vs[k] : 1); by++)
                for (int bx = 0; bx < (P->inter ? P->hs[k] : 1); bx++) {
                    int64_t rr = P->inter ? my * P->vs[k] + by : my, cc = P->inter ? mx * P->hs[k] + bx : mx;
                    int32_t *v0 = G[P->fk[k]] + (rr * P->stride[k] + cc) * 64;
                    if (S->Ah == 0) {
                        int s = huffdec(&r, &t[k]); if (s < 0) return -3;
                        int64_t v = extend(getbits(&r, s, &err), s); if (err) return -4;
                        last[k] += v; *v0 = (int32_t)(last[k] * ((int64_t)1 << S->Al));
                    } else {
                        int bit = getbit(&r); if (bit < 0) return -4;
                        *v0 |= bit << S->Al;
                    }
                }
    }
    return 0;
}

/* AC scans (single component, real blocks only), after libjpeg jdphuff.c decode_mcu_AC_first / AC_refine */
static int prog_decode_ac(const uint8_t *b, int64_t n, const scan_t *S, int bh, int bw, int stride, int32_t *G) {
    htab t; if (canon(&S->dht[1][S->ta[0]], &t)) return -1;
    breader r = {b, n, S->start, 0, 0}; int err = 0; int64_t eobrun = 0;
    int Ss = S->Ss, Se = S->Se, Al = S->Al; int64_t total = (int64_t)bh * bw;
    if (Ss < 1 || Se > 63 || Ss > Se) return -6;
    int64_t p1 = (int64_t)1 << Al, m1 = -p1;
    for (int64_t blk = 0; blk < total; blk++) {
        if (S->dri > 0 && blk > 0 && blk % S->dri == 0) {
            r.acc = 0; r.nbits = 0; eobrun = 0;
            if (r.pos + 1 < n && b[r.pos] == 0xFF && b[r.pos + 1] >= 0xD0 && b[r.pos + 1] <= 0xD7) r.pos += 2; else return -2;
        }
        int32_t *c = G + ((blk / bw) * stride + blk % bw) * 64;
        if (S->Ah == 0) {
            if (eobrun > 0) { eobrun--; continue; }
            for (int k = Ss; k <= Se; k++) {
                int rs = huffdec(&r, &t); if (rs < 0) return -3;
                int rr = rs >> 4, s = rs & 15;
                if (s) {
                    k += rr; if (k > 63) return -7;
                    int64_t v = extend(getbits(&r, s, &err), s); if (err) return -4;
                    c[k] = (int32_t)(v * p1);
                } else {
                    if (rr == 15) { k += 15; }
                    else { eobrun = (int64_t)1 << rr; if (rr) { eobrun += getbits(&r, rr, &err); if (err) return -4; } eobrun--; break; }
                }
            }
        } else {
            int k = Ss;
            if (eobrun == 0) {
                for (; k <= Se; k++) {
                    int rs = huffdec(&r, &t); if (rs < 0) return -3;
                    int rr = rs >> 4, s = rs & 15; int64_t sval = 0;
                    if (s) {
                        if (s != 1) return -8;
                        int bit = getbit(&r); if (bit < 0) return -4;
                        sval = bit ? p1 : m1;
                    } else if (rr != 15) {
                        eobrun = (int64_t)1 << rr;
                        if (rr) { eobrun += getbits(&r, rr, &err); if (err) return -4; }
                        break;
                    }
                    do {
                        int32_t *th = &c[k];
                        if (*th != 0) {
                            int bit = getbit(&r); if (bit < 0) return -4;
                            if (bit && (*th & p1) == 0) *th += (int32_t)(*th >= 0 ? p1 : m1);
                        } else {
                            if (--rr < 0) break;
                        }
                        k++;
                    } while (k <= Se);
                    if (sval) { if (k > 63) return -7; c[k] = (int32_t)sval; }
                }
            }
            if (eobrun > 0) {
                for (; k <= Se; k++) {
                    int32_t *th = &c[k];
                    if (*th != 0) {
                        int bit = getbit(&r); if (bit < 0) return -4;
                        if (bit && (*th & p1) == 0) *th += (int32_t)(*th >= 0 ? p1 : m1);
                    }
                }
                eobrun--;
            }
        }
    }
    return 0;
}

/* encoders (jpegprog._scan_dc / _scan_ac) */
static void prog_encode_dc(const scan_t *S, const play *P, int32_t *const *G, const int *bwv, bwriter *w) {
    htab t[TC_MAXC];
    for (int k = 0; k < P->n; k++) canon(S->Ah == 0 ? &S->dht[0][S->td[k]] : &EMPTY_SPEC, &t[k]);
    int64_t last[TC_MAXC] = {0}; int rk = 0; int64_t total = (int64_t)P->nmy * P->nmx;
    for (int64_t mcu = 0; mcu < total; mcu++) {
        if (S->dri > 0 && mcu > 0 && mcu % S->dri == 0) { flush1(w); rst(w, &rk); for (int k = 0; k < P->n; k++) last[k] = 0; }
        int64_t my = mcu / P->nmx, mx = mcu % P->nmx;
        for (int k = 0; k < P->n; k++)
            for (int by = 0; by < (P->inter ? P->vs[k] : 1); by++)
                for (int bx = 0; bx < (P->inter ? P->hs[k] : 1); bx++) {
                    int64_t rr = P->inter ? my * P->vs[k] + by : my, cc = P->inter ? mx * P->hs[k] + bx : mx;
                    int64_t v = G[P->fk[k]][(rr * P->stride[k] + cc) * 64];
                    if (S->Ah == 0) {
                        int64_t tt = v >= 0 ? (v >> S->Al) : -((-(v + 1) >> S->Al) + 1);   /* arithmetic shift */
                        int64_t d = tt - last[k]; last[k] = tt;
                        int s = bitlen(d < 0 ? -d : d);
                        put(w, t[k].ehuf[s], t[k].elen[s]);
                        if (s) put(w, d >= 0 ? d : d - 1, s);
                    } else {
                        int64_t sh = v >= 0 ? (v >> S->Al) : -((-(v + 1) >> S->Al) + 1);
                        put(w, sh & 1, 1);
                    }
                }
    }
    (void)bwv;
    flush1(w);
}

typedef struct { int64_t eob, nbe; int32_t corr[1100]; } eobst;
static void emit_eobrun(bwriter *w, eobst *E, const htab *t) {
    if (E->eob > 0) {
        int nbits = bitlen(E->eob) - 1;
        put(w, t->ehuf[(nbits << 4) & 255], t->elen[(nbits << 4) & 255]);
        if (nbits) put(w, E->eob, nbits);
        E->eob = 0;
        for (int64_t q = 0; q < E->nbe; q++) put(w, E->corr[q], 1);
        E->nbe = 0;
    }
}
static void prog_encode_ac(const scan_t *S, int bh, int bw, int stride, const int32_t *G, bwriter *w) {
    htab t; canon(&S->dht[1][S->ta[0]], &t);
    eobst E; memset(&E, 0, sizeof E); int rk = 0; int64_t total = (int64_t)bh * bw; int64_t absv[64]; int32_t blkcorr[64];
    int Ss = S->Ss, Se = S->Se, Al = S->Al;
    for (int64_t blk = 0; blk < total; blk++) {
        if (S->dri > 0 && blk > 0 && blk % S->dri == 0) { emit_eobrun(w, &E, &t); flush1(w); rst(w, &rk); }
        const int32_t *c = G + ((blk / bw) * stride + blk % bw) * 64;
        if (S->Ah == 0) {
            int r = 0;
            for (int k = Ss; k <= Se; k++) {
                int64_t temp = c[k], temp2;
                if (temp == 0) { r++; continue; }
                if (temp < 0) { temp = -temp; temp >>= Al; temp2 = ~temp; } else { temp >>= Al; temp2 = temp; }
                if (temp == 0) { r++; continue; }
                if (E.eob > 0) emit_eobrun(w, &E, &t);
                while (r > 15) { put(w, t.ehuf[0xF0], t.elen[0xF0]); r -= 16; }
                int nb = bitlen(temp);
                put(w, t.ehuf[((r << 4) + nb) & 255], t.elen[((r << 4) + nb) & 255]); put(w, temp2, nb); r = 0;
            }
            if (r > 0) { E.eob++; if (E.eob == 0x7FFF) emit_eobrun(w, &E, &t); }
        } else {
            int EOB = 0;
            for (int k = Ss; k <= Se; k++) { int64_t tv = c[k]; tv = tv < 0 ? -tv : tv; tv >>= Al; absv[k] = tv; if (tv == 1) EOB = k; }
            int r = 0, br = 0;
            for (int k = Ss; k <= Se; k++) {
                int64_t temp = absv[k];
                if (temp == 0) { r++; continue; }
                while (r > 15 && k <= EOB) {
                    emit_eobrun(w, &E, &t);
                    put(w, t.ehuf[0xF0], t.elen[0xF0]); r -= 16;
                    for (int q = 0; q < br; q++) put(w, blkcorr[q], 1);
                    br = 0;
                }
                if (temp > 1) { blkcorr[br++] = (int32_t)(temp & 1); continue; }
                emit_eobrun(w, &E, &t);
                put(w, t.ehuf[((r << 4) + 1) & 255], t.elen[((r << 4) + 1) & 255]);
                put(w, c[k] < 0 ? 0 : 1, 1);
                for (int q = 0; q < br; q++) put(w, blkcorr[q], 1);
                br = 0; r = 0;
            }
            if (r > 0 || br > 0) {
                E.eob++;
                for (int q = 0; q < br; q++) E.corr[E.nbe + q] = blkcorr[q];
                E.nbe += br;
                if (E.eob == 0x7FFF || E.nbe > (1000 - 64 + 1)) emit_eobrun(w, &E, &t);
            }
        }
    }
    emit_eobrun(w, &E, &t);
    flush1(w);
}

/* encode every scan of a progressive file from its MCU-padded grids; output = pieces interleaved with scans */
static int prog_rebuild(const uint8_t *pb, int64_t pn, const jinfo *J, int32_t *const *G, bwriter *out) {
    for (int s = 0; s < J->nscans; s++) {
        const uint8_t *pc = pb + J->poff[s]; for (int64_t q = 0; q < J->plen[s]; q++) bw_byte(out, pc[q]);
        const scan_t *S = &J->scans[s]; bwriter w = {0};
        if (S->Ss == 0) {
            play P; dc_layout(J, S, &P);
            for (int k = 0; k < P.n; k++) if (P.fk[k] < 0) { free(w.buf); return -1; }
            prog_encode_dc(S, &P, G, NULL, &w);
        } else {
            int f = frame_index(J, S->cid[0]); if (f < 0) { free(w.buf); return -1; }
            int bh, bw, ph, pw; comp_layout(J, f, &bh, &bw, &ph, &pw);
            prog_encode_ac(S, bh, bw, pw, G[f], &w);
        }
        for (int64_t q = 0; q < w.n; q++) bw_byte(out, w.buf[q]);
        free(w.buf);
    }
    const uint8_t *pc = pb + J->poff[J->nscans]; for (int64_t q = 0; q < J->plen[J->nscans]; q++) bw_byte(out, pc[q]);
    (void)pn; return 0;
}

/* ------------------------------------------------------------------------------------------- quant tables */
static int parse_dqt(const uint8_t *b, int64_t n, int32_t dq[16][64], int have[16]) {
    memset(have, 0, 16 * sizeof(int)); int64_t i = 2;
    while (i < n - 1) {
        if (b[i] != 0xFF) break;
        int m = b[i + 1];
        if (m == 0xDA) break;
        if (i + 4 > n) return -1;
        int64_t L = be16(b + i + 2);
        if (m == 0xDB) {
            int64_t j = i + 4;
            while (j < i + 2 + L) {
                if (j >= n) return -1;
                int pq = b[j] >> 4, tq = b[j] & 15; int64_t nb = 64 * (pq ? 2 : 1);
                if (j + 1 + nb > n) return -1;
                for (int k = 0; k < 64; k++) dq[tq][k] = pq ? be16(b + j + 1 + 2 * k) : b[j + 1 + k];
                have[tq] = 1; j += 1 + nb;
            }
        }
        i += 2 + L;
    }
    return 0;
}
static int setup_qt(const jinfo *J, const uint8_t *hdr, int64_t hn, tc_prep *P) {   /* codec2.setup */
    int32_t dq[16][64]; int have[16];
    if (parse_dqt(hdr, hn, dq, have)) return -1;
    int used[16] = {0};
    for (int k = 0; k < J->ncomp; k++) { if (J->tq[k] > 15 || !have[J->tq[k]]) return -2; used[J->tq[k]] = 1; }
    int order[16], no = 0;
    for (int t = 0; t < 16; t++) if (used[t]) order[no++] = t;
    if (no > TC_MAXC) return -3;
    P->nqt = no;
    for (int q = 0; q < no; q++) memcpy(P->qt[q], dq[order[q]], sizeof dq[0]);
    for (int k = 0; k < J->ncomp; k++) for (int q = 0; q < no; q++) if (order[q] == J->tq[k]) P->qidx[k] = q;
    return 0;
}

/* ------------------------------------------------------------------------------------------- public */
void tc_prep_free(tc_prep *p) { for (int k = 0; k < TC_MAXC; k++) free(p->grid[k]); free(p->meta); memset(p, 0, sizeof *p); }

static void put_u32be(uint8_t *p, uint32_t v) { p[0] = v >> 24; p[1] = v >> 16; p[2] = v >> 8; p[3] = v; }
static uint32_t get_u32be(const uint8_t *p) { return (uint32_t)p[0] << 24 | (uint32_t)p[1] << 16 | (uint32_t)p[2] << 8 | p[3]; }

static int try_baseline(const uint8_t *b, int64_t n, tc_prep *P) {
    jinfo J; int rc = parse(b, n, 0, &J);
    if (rc) { jfree(&J); snprintf(P->why, 96, "parse error %d", rc); return -1; }   /* JC.parse raises: not codable */
    if (!J.frame || !base_supported(&J)) { jfree(&J); return 1; }                   /* not baseline: try progressive */
    const scan_t *S = &J.scans[0]; blay L;
    if (base_layout(&J, S, &L)) { jfree(&J); snprintf(P->why, 96, "baseline layout"); return -1; }
    int32_t *g[TC_MAXC] = {0};
    for (int k = 0; k < L.n; k++) g[k] = (int32_t *)calloc((int64_t)L.rows[k] * L.cols[k] * 64, sizeof(int32_t));
    int64_t pos = 0; int bad = 0;
    rc = base_decode(b, n, &J, S, &L, g, &pos, &bad);
    int ok = rc == 0 && pos == S->end && bad == 0;
    if (ok) {
        htab dt[TC_MAXC], at[TC_MAXC];
        for (int k = 0; k < L.n; k++) { canon(&J.dht[0][S->td[k]], &dt[k]); canon(&J.dht[1][S->ta[k]], &at[k]); }
        bwriter w = {0}; base_encode(&J, S, &L, g, dt, at, &w);
        ok = w.n == S->end - S->start && memcmp(w.buf, b + S->start, w.n) == 0;
        free(w.buf);
    }
    if (ok) ok = setup_qt(&J, b, S->start, P) == 0;
    if (!ok) { for (int k = 0; k < L.n; k++) free(g[k]); jfree(&J); snprintf(P->why, 96, "baseline re-encode mismatch"); return -1; }
    P->kind = 'B'; P->ncomp = L.n;
    for (int k = 0; k < L.n; k++) {
        P->rows[k] = L.rows[k]; P->cols[k] = L.cols[k]; int64_t m = (int64_t)L.rows[k] * L.cols[k] * 64;
        P->grid[k] = (int16_t *)malloc(m * 2); for (int64_t q = 0; q < m; q++) P->grid[k][q] = (int16_t)g[k][q];
        free(g[k]);
    }
    int64_t hl = S->start, tl = n - S->end;
    P->metalen = 4 + hl + tl; P->meta = (uint8_t *)malloc(P->metalen);
    put_u32be(P->meta, (uint32_t)hl); memcpy(P->meta + 4, b, hl); memcpy(P->meta + 4 + hl, b + S->end, tl);
    jfree(&J); return 0;
}

static int decode_prog_grids(const uint8_t *b, int64_t n, const jinfo *J, int32_t **G) {
    for (int k = 0; k < J->ncomp; k++) { int bh, bw, ph, pw; comp_layout(J, k, &bh, &bw, &ph, &pw); G[k] = (int32_t *)calloc((int64_t)ph * pw * 64, sizeof(int32_t)); }
    for (int s = 0; s < J->nscans; s++) {
        const scan_t *S = &J->scans[s];
        if (S->Ss == 0) {
            play P; dc_layout(J, S, &P);
            for (int k = 0; k < P.n; k++) if (P.fk[k] < 0) return -1;
            if (prog_decode_dc(b, n, S, &P, G)) return -2;
        } else {
            if (S->ncomp != 1) return -3;
            int f = frame_index(J, S->cid[0]); if (f < 0) return -1;
            int bh, bw, ph, pw; comp_layout(J, f, &bh, &bw, &ph, &pw);
            if (prog_decode_ac(b, n, S, bh, bw, pw, G[f])) return -4;
        }
    }
    return 0;
}

static int try_progressive(const uint8_t *b, int64_t n, tc_prep *P) {
    jinfo J; int rc = parse(b, n, 1, &J);
    if (rc) { jfree(&J); snprintf(P->why, 96, "parse error %d", rc); return -1; }
    if (J.sof != 0xC2 || !J.frame) { jfree(&J); snprintf(P->why, 96, "unsupported JPEG type"); return -1; }
    int32_t *G[TC_MAXC] = {0};
    int ok = decode_prog_grids(b, n, &J, G) == 0;
    if (ok) {
        bwriter w = {0}; ok = prog_rebuild(b, n, &J, G, &w) == 0 && w.n == n && memcmp(w.buf, b, n) == 0; free(w.buf);
    }
    if (ok) ok = setup_qt(&J, b + J.poff[0], J.plen[0], P) == 0;
    if (!ok) { for (int k = 0; k < J.ncomp; k++) free(G[k]); jfree(&J); snprintf(P->why, 96, "progressive re-encode mismatch"); return -1; }
    P->kind = 'P'; P->ncomp = J.ncomp;
    for (int k = 0; k < J.ncomp; k++) {
        int bh, bw, ph, pw; comp_layout(&J, k, &bh, &bw, &ph, &pw); P->rows[k] = ph; P->cols[k] = pw;
        int64_t m = (int64_t)ph * pw * 64; P->grid[k] = (int16_t *)malloc(m * 2);
        for (int64_t q = 0; q < m; q++) P->grid[k][q] = (int16_t)G[k][q];
        free(G[k]);
    }
    int64_t tot = 4 + 4 * (int64_t)J.npieces; for (int q = 0; q < J.npieces; q++) tot += J.plen[q];
    P->metalen = tot; P->meta = (uint8_t *)malloc(tot); put_u32be(P->meta, J.npieces); int64_t o = 4 + 4 * (int64_t)J.npieces;
    for (int q = 0; q < J.npieces; q++) { put_u32be(P->meta + 4 + 4 * q, (uint32_t)J.plen[q]); memcpy(P->meta + o, b + J.poff[q], J.plen[q]); o += J.plen[q]; }
    jfree(&J); return 0;
}

int tc_prepare(const uint8_t *b, int64_t n, tc_prep *P) {
    memset(P, 0, sizeof *P);
    int rc = try_baseline(b, n, P);
    if (rc == 0) return 0;
    if (rc < 0) return 0;                       /* baseline that doesn't re-encode: not codable (as prepare) */
    try_progressive(b, n, P);
    return 0;
}

/* decoder side: rebuild the parse from metadata alone */
static int meta_parse(int kind, const uint8_t *meta, int64_t ml, uint8_t **joined, int64_t *jn, jinfo *J) {
    if (ml < 4) return -1;
    if (kind == 'B') {
        uint32_t hl = get_u32be(meta); if (4 + (int64_t)hl > ml) return -1;
        *jn = hl + 2; *joined = (uint8_t *)malloc(*jn); memcpy(*joined, meta + 4, hl); (*joined)[hl] = 0xFF; (*joined)[hl + 1] = 0xD9;
        if (parse(*joined, *jn, 0, J)) return -2;
        return J->nscans == 1 && J->frame ? 0 : -3;
    }
    uint32_t np = get_u32be(meta); if (4 + 4 * (int64_t)np > ml) return -1;
    int64_t tot = 0; for (uint32_t q = 0; q < np; q++) tot += get_u32be(meta + 4 + 4 * q);
    if (4 + 4 * (int64_t)np + tot > ml) return -1;
    *jn = tot; *joined = (uint8_t *)malloc(tot > 0 ? tot : 1); memcpy(*joined, meta + 4 + 4 * np, tot);
    if (parse(*joined, *jn, 1, J)) return -2;
    return J->sof == 0xC2 && J->frame && J->npieces == (int)np ? 0 : -3;
}

int tc_meta_info(int kind, const uint8_t *meta, int64_t ml, tc_prep *P) {
    memset(P, 0, sizeof *P); uint8_t *jb = NULL; int64_t jn = 0; jinfo J;
    int rc = meta_parse(kind, meta, ml, &jb, &jn, &J);
    if (rc) { free(jb); jfree(&J); return rc; }
    P->kind = kind;
    if (kind == 'B') {
        blay L; if (base_layout(&J, &J.scans[0], &L)) { free(jb); jfree(&J); return -4; }
        P->ncomp = L.n; for (int k = 0; k < L.n; k++) { P->rows[k] = L.rows[k]; P->cols[k] = L.cols[k]; }
        rc = setup_qt(&J, jb, J.scans[0].start, P);
    } else {
        P->ncomp = J.ncomp;
        for (int k = 0; k < J.ncomp; k++) { int bh, bw, ph, pw; comp_layout(&J, k, &bh, &bw, &ph, &pw); P->rows[k] = ph; P->cols[k] = pw; }
        rc = setup_qt(&J, jb + J.poff[0], J.plen[0], P);
    }
    free(jb); jfree(&J); return rc;
}

int tc_rebuild(int kind, const uint8_t *meta, int64_t ml, int16_t *const *grids, uint8_t **out, int64_t *outlen) {
    uint8_t *jb = NULL; int64_t jn = 0; jinfo J; *out = NULL; *outlen = 0;
    int rc = meta_parse(kind, meta, ml, &jb, &jn, &J);
    if (rc) { free(jb); jfree(&J); return rc; }
    bwriter w = {0};
    if (kind == 'B') {
        const scan_t *S = &J.scans[0]; blay L; if (base_layout(&J, S, &L)) { free(jb); jfree(&J); return -4; }
        int32_t *g[TC_MAXC] = {0};
        for (int k = 0; k < L.n; k++) { int64_t m = (int64_t)L.rows[k] * L.cols[k] * 64; g[k] = (int32_t *)malloc(m * 4); for (int64_t q = 0; q < m; q++) g[k][q] = grids[k][q]; }
        htab dt[TC_MAXC], at[TC_MAXC];
        for (int k = 0; k < L.n; k++) { canon(&J.dht[0][S->td[k]], &dt[k]); canon(&J.dht[1][S->ta[k]], &at[k]); }
        uint32_t hl = get_u32be(meta);
        for (uint32_t q = 0; q < hl; q++) bw_byte(&w, meta[4 + q]);
        base_encode(&J, S, &L, g, dt, at, &w);
        for (int64_t q = 4 + hl; q < ml; q++) bw_byte(&w, meta[q]);
        for (int k = 0; k < L.n; k++) free(g[k]);
    } else {
        int32_t *G[TC_MAXC] = {0};
        for (int k = 0; k < J.ncomp; k++) { int bh, bw, ph, pw; comp_layout(&J, k, &bh, &bw, &ph, &pw); int64_t m = (int64_t)ph * pw * 64;
            G[k] = (int32_t *)malloc(m * 4); for (int64_t q = 0; q < m; q++) G[k][q] = grids[k][q]; }
        rc = prog_rebuild(jb, jn, &J, G, &w);
        for (int k = 0; k < J.ncomp; k++) free(G[k]);
    }
    free(jb); jfree(&J);
    if (rc) { free(w.buf); return rc; }
    *out = w.buf; *outlen = w.n; return 0;
}
