#include "tc_model.h"
#include "tc_util.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define QMAX 32767

const int TC_GROUP[64] = {0, 1,1,1,1,1, 2,2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3,3,3,3,3,3,
                          4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4};
const int TC_NPOS[TC_NG] = {1, 5, 9, 13, 36};
const int TC_POS[TC_NG][64] = {
    {0}, {1,2,3,4,5}, {6,7,8,9,10,11,12,13,14}, {15,16,17,18,19,20,21,22,23,24,25,26,27},
    {28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63}};

/* ------------------------------------------------------------------------------------------------ loading */
typedef struct { char name[64]; int code, ndim; uint32_t dims[4]; const uint8_t *data; int64_t count; } entry_t;

static int64_t rd_u32(const uint8_t *p) { return (int64_t)p[0] | (int64_t)p[1] << 8 | (int64_t)p[2] << 16 | (int64_t)p[3] << 24; }

static int json_int(const char *js, const char *key, int *out) {
    char pat[64]; snprintf(pat, sizeof pat, "\"%s\": ", key);
    const char *p = strstr(js, pat); if (!p) return -1;
    *out = atoi(p + strlen(pat)); return 0;
}
/* string value of "key" (json.dumps format: "key": "value"); -1 if absent */
static int json_str(const char *js, const char *key, char *out, int n) {
    char pat[64]; snprintf(pat, sizeof pat, "\"%s\": \"", key);
    const char *p = strstr(js, pat); if (!p) return -1;
    p += strlen(pat); int i = 0;
    while (*p && *p != '"' && i < n - 1) out[i++] = *p++;
    out[i] = 0; return 0;
}
static int esize(int code) { return code == 1 ? 2 : (code == 3 ? 1 : 4); }   /* dtype 1 int16, 2 int32, 3 int8 (w8a16 weights) */

int tc_model_load(tc_model *m, const char *path, char *err, int errlen) {
    memset(m, 0, sizeof *m);
    FILE *f = fopen(path, "rb"); if (!f) { snprintf(err, errlen, "cannot open %s", path); return -1; }
    fseek(f, 0, SEEK_END); long len = ftell(f); fseek(f, 0, SEEK_SET);
    uint8_t *buf = (uint8_t *)malloc(len);
    if (fread(buf, 1, len, f) != (size_t)len) { fclose(f); free(buf); snprintf(err, errlen, "short read"); return -1; }
    fclose(f);
    uint8_t h[32]; tc_sha256(buf, len - 32, h);
    int v2 = len >= 48 && !memcmp(buf, "TCMODEL2", 8);          /* TCMODEL2: format "w8a16", int8 weight tensors */
    if (len < 48 || (memcmp(buf, "TCMODEL1", 8) && !v2) || memcmp(h, buf + len - 32, 32)) { free(buf); snprintf(err, errlen, "%s: bad magic or checksum", path); return -1; }
    memcpy(m->src_sha256, buf + 8, 32);
    const uint8_t *p = buf + 40; int64_t cl = rd_u32(p); p += 4;
    char *cfg = (char *)calloc(cl + 1, 1); memcpy(cfg, p, cl); p += cl;
    if (json_int(cfg, "trunk", &m->trunk) || json_int(cfg, "tdepth", &m->tdepth) || json_int(cfg, "head", &m->head) || json_int(cfg, "hdepth", &m->hdepth)
        || m->tdepth > 4 || m->hdepth > 5) {
        free(cfg); free(buf); snprintf(err, errlen, "bad cfg"); return -1;
    }
    if (json_int(cfg, "cond_dim", &m->cond_dim)) m->cond_dim = 0;
    int cfg_checker = 0; if (json_int(cfg, "checker", &cfg_checker)) cfg_checker = 0;
    char fmt[32] = "int16"; json_str(cfg, "format", fmt, sizeof fmt);
    free(cfg);
    if (strcmp(fmt, "int16") && strcmp(fmt, "w8a16")) { free(buf); snprintf(err, errlen, "unknown model format \"%s\"", fmt); return -1; }
    m->w8 = !strcmp(fmt, "w8a16");
    if (m->w8 != v2) { free(buf); snprintf(err, errlen, "model format \"%s\" disagrees with the file magic", fmt); return -1; }
    int64_t cnt = rd_u32(p); p += 4;
    entry_t *E = (entry_t *)calloc(cnt, sizeof(entry_t)); int64_t total = 0;
    for (int64_t i = 0; i < cnt; i++) {
        int nl = p[0] | p[1] << 8; p += 2;
        if (nl >= 64) { free(E); free(buf); snprintf(err, errlen, "name too long"); return -1; }
        memcpy(E[i].name, p, nl); p += nl; E[i].code = p[0]; E[i].ndim = p[1]; p += 2;
        E[i].count = 1;
        for (int d = 0; d < E[i].ndim; d++) { E[i].dims[d] = (uint32_t)rd_u32(p); p += 4; E[i].count *= E[i].dims[d]; }
        if (E[i].code < 1 || E[i].code > 3 || (E[i].code == 3 && !v2)) { free(E); free(buf); snprintf(err, errlen, "bad tensor dtype"); return -1; }
        E[i].data = p; p += E[i].count * esize(E[i].code); total += E[i].count;
    }
    /* everything stored widened: int16 for weights, int32 for the rest */
    uint8_t *mem = (uint8_t *)malloc(total * 4 + 64); int64_t off = 0; m->mem = mem;
    #define FIND(nm, need_code) ({ entry_t *e_ = NULL; for (int64_t k_ = 0; k_ < cnt; k_++) if (!strcmp(E[k_].name, nm)) e_ = &E[k_]; \
        if (!e_) { snprintf(err, errlen, "missing tensor %s", nm); free(E); free(buf); return -1; } e_; })
    #define AS_I32(e) ({ int32_t *o_ = (int32_t *)(mem + off); off += (e)->count * 4; \
        for (int64_t k_ = 0; k_ < (e)->count; k_++) { const uint8_t *s_ = (e)->data + k_ * esize((e)->code); \
            o_[k_] = (e)->code == 1 ? (int32_t)(int16_t)(s_[0] | s_[1] << 8) : (e)->code == 3 ? (int32_t)(int8_t)s_[0] \
                   : (int32_t)(uint32_t)(s_[0] | s_[1] << 8 | s_[2] << 16 | (uint32_t)s_[3] << 24); } o_; })
    /* weights: int16 tensors for "int16"; int8 tensors (all within [-127, 127]) for "w8a16"; held as int16 either way */
    #define AS_I16(e) ({ int16_t *o_ = (int16_t *)(mem + off); off += ((e)->count * 2 + 3) / 4 * 4; \
        if ((e)->code != (m->w8 ? 3 : 1)) { snprintf(err, errlen, m->w8 ? "w8a16 weights not int8" : "weights not int16"); free(E); free(buf); return -1; } \
        for (int64_t k_ = 0; k_ < (e)->count; k_++) { \
            o_[k_] = m->w8 ? (int16_t)(int8_t)(e)->data[k_] : (int16_t)((e)->data[2 * k_] | (e)->data[2 * k_ + 1] << 8); \
            if (m->w8 && (o_[k_] < -127 || o_[k_] > 127)) { snprintf(err, errlen, "w8a16 weight outside [-127, 127]"); free(E); free(buf); return -1; } } o_; })
    #define LIN(dst, base) do { char nm_[64]; entry_t *e_; \
        snprintf(nm_, 64, "%s.W", base); e_ = FIND(nm_, 1); (dst).out = e_->dims[0]; (dst).in = e_->dims[1]; (dst).W = AS_I16(e_); \
        snprintf(nm_, 64, "%s.M", base); e_ = FIND(nm_, 2); (dst).M = AS_I32(e_); \
        snprintf(nm_, 64, "%s.b", base); e_ = FIND(nm_, 2); (dst).b = AS_I32(e_); \
        (dst).Wd = (double *)malloc(sizeof(double) * (dst).out * (dst).in); \
        for (int64_t k_ = 0; k_ < (int64_t)(dst).out * (dst).in; k_++) (dst).Wd[k_] = (double)(dst).W[k_]; } while (0)
    char nm[64];
    for (int i = 0; i < m->tdepth; i++) {
        snprintf(nm, 64, "t.%d", i); LIN(m->t[i], nm);
        snprintf(nm, 64, "tn.%d.g", i); m->tn_g[i] = AS_I32(FIND(nm, 2));
        snprintf(nm, 64, "tn.%d.beta", i); m->tn_beta[i] = AS_I32(FIND(nm, 2));
    }
    for (int g = 0; g < TC_NG; g++) {
        snprintf(nm, 64, "h_in.%d", g); LIN(m->h_in[g], nm);
        for (int j = 0; j < m->hdepth - 1; j++) { snprintf(nm, 64, "h_mid.%d.%d", g, j); LIN(m->h_mid[g][j], nm); }
        snprintf(nm, 64, "h_out.%d", g); LIN(m->h_out[g], nm);
    }
    LIN(m->t1, "t1"); LIN(m->t2, "t2");
    { entry_t *e = FIND("pos_emb", 2); m->pe_dim = e->dims[1]; m->pos_emb = AS_I32(e); }
    { entry_t *e = FIND("T_gelu", 2); m->n_gelu = (int)e->count; m->T_gelu = AS_I32(e); }
    { entry_t *e = FIND("T_log1p", 2); m->n_log1p = (int)e->count; m->T_log1p = AS_I32(e); }
    { entry_t *e = FIND("T_log2", 2); m->n_log2 = (int)e->count; m->T_log2 = AS_I32(e); }
    { entry_t *e = FIND("T_exp", 2); m->n_exp = (int)e->count; m->T_exp = AS_I32(e); }
    free(E); free(buf);
    m->checker = m->t[0].in == TC_TRUNK_IN + TC_CB_EXTRA;
    if (m->checker != (cfg_checker != 0)) { snprintf(err, errlen, "cfg \"checker\" disagrees with the trunk's input width"); tc_model_free(m); return -1; }
    if (m->n_gelu != 2 * QMAX + 1 || m->n_log1p != (1 << 20) || m->n_log2 != 65536 || (m->t[0].in != TC_TRUNK_IN && !m->checker) ||
        m->h_in[0].in != m->trunk + 197 || m->t1.in != m->head + m->pe_dim || m->t2.out != TC_NT) {
        snprintf(err, errlen, "unexpected model shapes"); tc_model_free(m); return -1;
    }
    return 0;
}

static void lin_free(tc_lin *L) { free(L->Wd); L->Wd = NULL; }
void tc_model_free(tc_model *m) {
    for (int i = 0; i < 4; i++) lin_free(&m->t[i]);
    for (int g = 0; g < TC_NG; g++) { lin_free(&m->h_in[g]); lin_free(&m->h_out[g]); for (int j = 0; j < 4; j++) lin_free(&m->h_mid[g][j]); }
    lin_free(&m->t1); lin_free(&m->t2);
    free(m->mem); memset(m, 0, sizeof *m);
}

/* ------------------------------------------------------------------------------------------------ layers */
/* Exact integer GEMM: acc[i][o] = sum_k X[i][k] * W[o][k]. |W| <= 32767, |X| < 2^21, k <= 1024, so every product and
   every partial sum is an integer < 2^53: double arithmetic is exact in ANY order, which makes a BLAS dgemm (Apple
   Accelerate) produce exactly the int64 reference sums. TC_NO_BLAS=1 (or a non-Apple build) uses the portable loop. */
#if defined(__APPLE__) && !defined(TC_PORTABLE)
#include <Accelerate/Accelerate.h>
#define HAVE_BLAS 1
#endif

static int use_blas(void) {
#ifdef HAVE_BLAS
    static int v = -1;
    if (v < 0) { const char *e = getenv("TC_NO_BLAS"); v = !(e && *e && *e != '0'); }
    return v;
#else
    return 0;
#endif
}

typedef struct { const int32_t *X; const int16_t *W; int64_t *acc; int in, out; } gemm_ctx;
static void gemm_range(void *p, int64_t lo, int64_t hi) {
    gemm_ctx *c = (gemm_ctx *)p;
    for (int64_t i = lo; i < hi; i++) {
        const int32_t *x = c->X + i * c->in;
        for (int o = 0; o < c->out; o++) {
            const int16_t *w = c->W + (int64_t)o * c->in; int64_t s = 0;
            for (int k = 0; k < c->in; k++) s += (int64_t)w[k] * (int64_t)x[k];
            c->acc[i * c->out + o] = s;
        }
    }
}

typedef struct { const tc_model *m; const tc_lin *L; int64_t *acc; int32_t *Y; int sat, gelu; } rq_ctx;
static inline int32_t requant(const tc_model *m, const tc_lin *L, int o, int64_t acc, int saturate, int gelu) {
    int64_t a = acc * (int64_t)L->M[o];                          /* |2 a| < 2^62: checked at export (|acc| <= K max|W_o| 32767; M < 2^31) */
    int64_t y = tc_floorshr(2 * a + ((int64_t)1 << 32), 33) + L->b[o];
    if (saturate) y = tc_sat(y, QMAX);
    if (gelu) y = m->T_gelu[y + QMAX];
    return (int32_t)y;
}
static void rq_range(void *p, int64_t lo, int64_t hi) {
    rq_ctx *c = (rq_ctx *)p; int out = c->L->out;
    for (int64_t i = lo; i < hi; i++)
        for (int o = 0; o < out; o++) c->Y[i * out + o] = requant(c->m, c->L, o, c->acc[i * out + o], c->sat, c->gelu);
}

typedef struct { const int32_t *X; double *Xd; int64_t n; } cvt_ctx;
static void cvt_range(void *p, int64_t lo, int64_t hi) { cvt_ctx *c = (cvt_ctx *)p; for (int64_t i = lo; i < hi; i++) c->Xd[i] = (double)c->X[i]; }
typedef struct { const double *A; int64_t *acc; } back_ctx;
static void back_range(void *p, int64_t lo, int64_t hi) { back_ctx *c = (back_ctx *)p; for (int64_t i = lo; i < hi; i++) c->acc[i] = (int64_t)c->A[i]; }

#define TILE 8192
/* Y (n, out) = [gelu](sat(requant(X (n, in) @ W^T))) */
static void lin_batch(const tc_model *m, const tc_lin *L, int64_t n, const int32_t *X, int32_t *Y, int sat, int gelu) {
    int64_t *acc = (int64_t *)malloc(sizeof(int64_t) * TILE * L->out);
    double *Xd = NULL, *Ad = NULL;
    if (use_blas()) { Xd = (double *)malloc(sizeof(double) * TILE * L->in); Ad = (double *)malloc(sizeof(double) * TILE * L->out); }
    for (int64_t t0 = 0; t0 < n; t0 += TILE) {
        int64_t tn = n - t0 < TILE ? n - t0 : TILE; const int32_t *Xt = X + t0 * L->in;
#ifdef HAVE_BLAS
        if (use_blas()) {
            cvt_ctx cc = {Xt, Xd, tn * L->in}; tc_parallel_for(tn * L->in, 1 << 15, cvt_range, &cc);
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)tn, L->out, L->in, 1.0, Xd, L->in, L->Wd, L->in, 0.0, Ad, L->out);
            back_ctx bc = {Ad, acc}; tc_parallel_for(tn * L->out, 1 << 15, back_range, &bc);
        } else
#endif
        { gemm_ctx gc = {Xt, L->W, acc, L->in, L->out}; tc_parallel_for(tn, 16, gemm_range, &gc); }
        rq_ctx rc = {m, L, acc, Y + t0 * L->out, sat, gelu}; tc_parallel_for(tn, 64, rq_range, &rc);
    }
    free(acc); free(Xd); free(Ad);
}

/* integer LayerNorm + GELU over rows (intnet._ln_gelu) */
typedef struct { const tc_model *m; int layer, width; int32_t *Y; } ln_ctx;
static void ln_range(void *p, int64_t lo, int64_t hi) {
    ln_ctx *c = (ln_ctx *)p; const tc_model *m = c->m; int n = c->width;
    const int32_t *g = m->tn_g[c->layer], *beta = m->tn_beta[c->layer];
    for (int64_t i = lo; i < hi; i++) {
        int32_t *y = c->Y + i * n;
        int64_t s = 0;
        for (int j = 0; j < n; j++) s += y[j];
        int64_t mu = tc_floordiv(2 * s + n, 2 * (int64_t)n);
        int64_t v = 0;
        for (int j = 0; j < n; j++) { int64_t d = y[j] - mu; v += d * d; }
        int64_t var = tc_floordiv(2 * v + n, 2 * (int64_t)n) + 1;
        int64_t sd = tc_isqrt(var); if (sd < 1) sd = 1;
        for (int j = 0; j < n; j++) {
            int64_t num = (y[j] - mu) * (int64_t)g[j];
            int64_t z = tc_floordiv(2 * num + sd, 2 * sd) + beta[j];
            z = tc_sat(z, QMAX);
            y[j] = m->T_gelu[z + QMAX];
        }
    }
}

/* feature pair of a dequantised coefficient: Q8.8 linear (saturated) and sign * log1p(|d|/4) */
static inline void feat(const tc_model *m, int64_t d, int32_t *lin, int32_t *slog) {
    *lin = (int32_t)tc_sat(d, QMAX);
    int64_t a = d < 0 ? -d : d; if (a > (1 << 20) - 1) a = (1 << 20) - 1;
    int32_t t = m->T_log1p[a];
    *slog = d > 0 ? t : (d < 0 ? -t : 0);
}

/* ------------------------------------------------------------------------------------------------ trunk */
typedef struct { const tc_model *m; const int16_t *ctx; const uint8_t *fl; int ci; const int32_t *q, *qa; int32_t *X; } tin_ctx;
static void tin_range(void *p, int64_t lo, int64_t hi) {
    tin_ctx *c = (tin_ctx *)p; const tc_model *m = c->m;
    static const int chan[5] = {0, 1, 2, 5, 6}, flc[5] = {0, 1, 2, 4, 5};
    const int NBk = TC_CTX_BLOCKS(m), NF = TC_CTX_FLAGS(m), K = m->t[0].in;
    for (int64_t i = lo; i < hi; i++) {
        const int16_t *cx = c->ctx + i * NBk * 64; const int32_t *q = c->q + i * 64, *qa = c->qa + i * 128; int32_t *x = c->X + i * K;
        for (int blk = 0; blk < 5; blk++)
            for (int j = 0; j < 64; j++) {
                int64_t qs = blk < 3 ? q[j] : qa[(blk - 3) * 64 + j];
                feat(m, (int64_t)cx[chan[blk] * 64 + j] * qs, &x[blk * 128 + j], &x[blk * 128 + 64 + j]);
            }
        for (int j = 0; j < 64; j++) x[640 + j] = m->T_log2[q[j] & 0xFFFF];
        for (int f = 0; f < 5; f++) x[704 + f] = (int32_t)c->fl[i * NF + flc[f]] * 256;
        x[709] = 0;
        for (int k = 0; k < 3; k++) x[710 + k] = (k == c->ci) ? 256 : 0;
        if (m->checker) {                                        /* feat(L * q), feat(R * q), flag L, flag R */
            for (int blk = 0; blk < 2; blk++)
                for (int j = 0; j < 64; j++)
                    feat(m, (int64_t)cx[(blk ? 7 : 3) * 64 + j] * q[j], &x[713 + blk * 128 + j], &x[713 + blk * 128 + 64 + j]);
            x[969] = (int32_t)c->fl[i * NF + 3] * 256; x[970] = (int32_t)c->fl[i * NF + 6] * 256;
        }
    }
}
void tc_trunk(const tc_model *m, int64_t n, const int16_t *ctx, const uint8_t *fl, int ci, const int32_t *q, const int32_t *qa, int32_t *h) {
    int T = m->trunk;
    int32_t *X = (int32_t *)malloc(sizeof(int32_t) * n * (m->t[0].in > T ? m->t[0].in : T)), *Y = (int32_t *)malloc(sizeof(int32_t) * n * T);
    tin_ctx tc = {m, ctx, fl, ci, q, qa, X}; tc_parallel_for(n, 64, tin_range, &tc);
    const int32_t *in = X;
    for (int l = 0; l < m->tdepth; l++) {
        int32_t *out = (l == m->tdepth - 1) ? h : Y;
        if (l > 0 && out == in) { memcpy(X, in, sizeof(int32_t) * n * T); in = X; }
        lin_batch(m, &m->t[l], n, in, out, 1, 0);
        ln_ctx lc = {m, l, T, out}; tc_parallel_for(n, 64, ln_range, &lc);
        in = out;
    }
    free(X); free(Y);
}

/* ------------------------------------------------------------------------------------------------ heads */
typedef struct { const tc_model *m; const int32_t *h; const int16_t *cur; const int32_t *q; int g; int32_t *X; } hin_ctx;
static void hin_range(void *p, int64_t lo, int64_t hi) {
    hin_ctx *c = (hin_ctx *)p; const tc_model *m = c->m; int T = m->trunk, g = c->g, K = T + 197;
    for (int64_t i = lo; i < hi; i++) {
        int32_t *x = c->X + i * K;
        memcpy(x, c->h + i * T, T * sizeof(int32_t));
        int32_t *hf = x + T;
        for (int j = 0; j < 64; j++) {
            int known = TC_GROUP[j] < g;
            int64_t d = known ? (int64_t)c->cur[i * 64 + j] * c->q[i * 64 + j] : 0;
            feat(m, d, &hf[j], &hf[64 + j]);
            hf[128 + j] = known ? 256 : 0;
        }
        for (int k = 0; k < TC_NG; k++) hf[192 + k] = k == g ? 256 : 0;
    }
}
void tc_head(const tc_model *m, int64_t n, const int32_t *h, const int16_t *cur, const int32_t *q, int g, int32_t *z) {
    int K = m->trunk + 197, H = m->head;
    int32_t *X = (int32_t *)malloc(sizeof(int32_t) * n * K), *Y = (int32_t *)malloc(sizeof(int32_t) * n * H);
    hin_ctx hc = {m, h, cur, q, g, X}; tc_parallel_for(n, 64, hin_range, &hc);
    int32_t *cur_out = m->hdepth - 1 == 0 ? z : Y;
    lin_batch(m, &m->h_in[g], n, X, cur_out, 1, 1);
    for (int j = 0; j < m->hdepth - 1; j++) {
        int32_t *dst = (j == m->hdepth - 2) ? z : (cur_out == Y ? X : Y);
        lin_batch(m, &m->h_mid[g][j], n, cur_out, dst, 1, 1);
        cur_out = dst;
    }
    free(X); free(Y);
}

void tc_stage1(const tc_model *m, int64_t n, const int32_t *z, int g, int32_t *logits) {
    lin_batch(m, &m->h_out[g], n, z, logits, 0, 0);
}

typedef struct { const tc_model *m; const int32_t *z; const int64_t *rows; int g; int32_t *X; } tx_ctx;
static void tx_range(void *p, int64_t lo, int64_t hi) {
    tx_ctx *c = (tx_ctx *)p; const tc_model *m = c->m; int H = m->head, npos = TC_NPOS[c->g], K = H + m->pe_dim;
    for (int64_t i = lo; i < hi; i++) {
        int64_t r = c->rows[i], row = r / npos; int pos = TC_POS[c->g][r % npos];
        memcpy(c->X + i * K, c->z + row * H, H * sizeof(int32_t));
        memcpy(c->X + i * K + H, m->pos_emb + pos * m->pe_dim, m->pe_dim * sizeof(int32_t));
    }
}
void tc_tail(const tc_model *m, int64_t len, const int32_t *z, const int64_t *rows, int g, int32_t *logits) {
    if (len <= 0) return;
    int K = m->head + m->pe_dim;
    int32_t *X = (int32_t *)malloc(sizeof(int32_t) * len * K), *A = (int32_t *)malloc(sizeof(int32_t) * len * m->t1.out);
    tx_ctx tc = {m, z, rows, g, X}; tc_parallel_for(len, 256, tx_range, &tc);
    lin_batch(m, &m->t1, len, X, A, 1, 1);
    lin_batch(m, &m->t2, len, A, logits, 0, 0);
    free(X); free(A);
}

/* ------------------------------------------------------------------------------------------------ softmax */
typedef struct { const tc_model *m; int k; const int32_t *lg; uint16_t *f; } fq_ctx;
static void fq_range(void *p, int64_t lo, int64_t hi) {
    fq_ctx *c = (fq_ctx *)p; int k = c->k, L = c->m->n_exp;
    int64_t e[128];
    for (int64_t i = lo; i < hi; i++) {
        const int32_t *lg = c->lg + i * k;
        int64_t mx = lg[0];
        for (int j = 1; j < k; j++) if (lg[j] > mx) mx = lg[j];
        int64_t tot = 0;
        for (int j = 0; j < k; j++) { int64_t d = mx - lg[j]; if (d > L - 1) d = L - 1; e[j] = c->m->T_exp[d]; tot += e[j]; }
        int64_t fs = 0, best = -1; int am = 0;
        for (int j = 0; j < k; j++) {
            int64_t f = 1 + tc_floordiv(e[j] * (TC_TOT - k), tot);
            e[j] = f; fs += f;
            if (f > best) { best = f; am = j; }
        }
        e[am] += TC_TOT - fs;
        for (int j = 0; j < k; j++) c->f[i * k + j] = (uint16_t)e[j];
    }
}
void tc_freqs(const tc_model *m, int64_t rows, int k, const int32_t *logits, uint16_t *f) {
    fq_ctx c = {m, k, logits, f};
    tc_parallel_for(rows, 1024, fq_range, &c);
}
