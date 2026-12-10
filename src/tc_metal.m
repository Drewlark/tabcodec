/* Metal backend for the integer network: same tables as the C reference, bit for bit (see tc_metal_kernels.h). */
#import <Metal/Metal.h>
#include "tc_codec.h"
#include "tc_metal_kernels.h"
#include "tc_util.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#define PAD(x, m) (((x) + (m) - 1) / (m) * (m))

typedef struct { id<MTLBuffer> Wh, Wl, M, b, cs; int in, out, Kp, outp, w8; } mlin;   /* w8: Wh = the one limb w + 128, Wl unused */
typedef struct {
    const tc_model *m;
    id<MTLDevice> dev; id<MTLCommandQueue> q;
    id<MTLComputePipelineState> p_lin, p_ln, p_tin, p_hin, p_tail, p_fq, p_rs, p_zero, p_tinr, p_hinr, p_tailr, p_lin8;
    mlin t[4], h_in[TC_NG], h_mid[TC_NG][4], h_out[TC_NG], t1, t2, hT, hF[TC_NG];   /* hT: trunk part of all h_in, hF: feature part */
    id<MTLBuffer> tn_g[4], tn_b[4], Tg, Tl, T2, Te, pe, posg[TC_NG];
    /* per-step buffers (grow only) */
    int64_t n, cap, tcap;
    id<MTLBuffer> ctx, fl, qb, qa, cur, X1h, X1l, X2h, X2l, Y, Hh, Hl, Zh, Zl, lg, f1, rs, rs2, rows, tX1h, tX1l, tX2h, tX2l, tlg, ft, trs, trs2, Pt;
    id<MTLCommandBuffer> pending; id<MTLBuffer> zrs;
    int prof; double gpu_s[3], wall_s[3]; int64_t calls[3];   /* TC_METAL_PROFILE=1: GPU time per call kind */
} mtl_be;
#include <time.h>
static double now_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static void gpu_trace(id<MTLCommandBuffer> cb, const char *kind, int g, int64_t n) {
    if (!tc_tracing()) return;
    [cb addCompletedHandler:^(id<MTLCommandBuffer> c) { tc_trace(kind, c.GPUStartTime, c.GPUEndTime, -1, g, n); }];
}
static void prof_add(mtl_be *B, int k, id<MTLCommandBuffer> cb, double t0) {
    if (!B->prof) return;
    B->gpu_s[k] += cb.GPUEndTime - cb.GPUStartTime; B->wall_s[k] += now_s() - t0; B->calls[k]++;
}

static id<MTLBuffer> buf(mtl_be *B, const void *src, size_t bytes) {
    id<MTLBuffer> x = [B->dev newBufferWithLength:(bytes ? bytes : 16) options:MTLResourceStorageModeShared];
    if (src && bytes) memcpy(x.contents, src, bytes);
    return x;
}
static int load_lin(mtl_be *B, mlin *L, const tc_lin *s) {
    L->in = s->in; L->out = s->out; L->Kp = PAD(s->in, 16); L->outp = PAD(s->out, 32); L->w8 = B->m->w8;
    if (s->in > 32768) return -1;                                /* int32 limb sums: K * 255 * 255 < 2^31 */
    size_t sz = (size_t)L->outp * L->Kp;
    if (L->w8) {                                                 /* one limb w + 128 in [1, 255]; padding 0 */
        uint8_t *h = calloc(1, sz); int32_t *cs = calloc(L->outp, 4); int bad = 0;
        for (int o = 0; o < s->out; o++) for (int k = 0; k < s->in; k++) {
            int w = s->W[(int64_t)o * s->in + k]; if (w < -127 || w > 127) bad = 1;
            h[(int64_t)k * L->outp + o] = (uint8_t)(w + 128); cs[o] += w;
        }
        L->Wh = buf(B, h, sz); L->Wl = L->Wh; L->cs = buf(B, cs, L->outp * 4); free(h); free(cs);
        L->M = buf(B, s->M, s->out * 4); L->b = buf(B, s->b, s->out * 4);
        return bad ? -5 : 0;
    }
    uint8_t *h = calloc(1, sz), *l = calloc(1, sz); int32_t *cs = calloc(L->outp, 4);
    for (int o = 0; o < s->out; o++) for (int k = 0; k < s->in; k++) {
        int w = s->W[(int64_t)o * s->in + k]; uint32_t u = (uint32_t)(w + 32768);
        h[(int64_t)k * L->outp + o] = (uint8_t)(u >> 8); l[(int64_t)k * L->outp + o] = (uint8_t)(u & 255); cs[o] += w;
    }
    L->Wh = buf(B, h, sz); L->Wl = buf(B, l, sz); L->cs = buf(B, cs, L->outp * 4); free(h); free(l); free(cs);
    L->M = buf(B, s->M, s->out * 4); L->b = buf(B, s->b, s->out * 4);
    return 0;
}

typedef struct { int n, Kp, K, out, outp, ostride, mode, pstride, poff; } LinArgs;
/* rowsum of the input (unless its producer already wrote it: do_rs = 0), then the fused matmul + integer epilogue.
   P / pstride / poff: the exact pre-requantise sums, written (mode 8) or added (mode 16) */
static void enc_lin_p(mtl_be *B, id<MTLComputeCommandEncoder> e, const mlin *L, int64_t n, id<MTLBuffer> Xh, id<MTLBuffer> Xl,
                      id<MTLBuffer> Oh, id<MTLBuffer> Ol, id<MTLBuffer> Oi, int mode, int ostride, id<MTLBuffer> rs, int do_rs,
                      id<MTLBuffer> P, int pstride, int poff, id<MTLBuffer> Ors) {
    if (Ors) {                                                   /* the next layer's rowsum, accumulated by this epilogue */
        int nn = (int)n; [e setComputePipelineState:B->p_zero]; [e setBuffer:Ors offset:0 atIndex:0]; [e setBytes:&nn length:4 atIndex:1];
        [e dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        mode |= 32;
    }
    if (do_rs) {
        int ra[4] = {(int)n, L->Kp, L->in, 0};
        [e setComputePipelineState:B->p_rs]; [e setBuffer:Xh offset:0 atIndex:0]; [e setBuffer:Xl offset:0 atIndex:1]; [e setBuffer:rs offset:0 atIndex:2];
        [e setBytes:ra length:sizeof ra atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake((n + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    LinArgs a = {(int)n, L->Kp, L->in, L->out, L->outp, ostride, mode, pstride, poff};
    id<MTLComputePipelineState> pl = L->w8 ? B->p_lin8 : B->p_lin;   /* w8: two limb products; buffer 3 unused */
    [e setComputePipelineState:pl];
    [e setBuffer:Xh offset:0 atIndex:0]; [e setBuffer:Xl offset:0 atIndex:1]; [e setBuffer:L->Wh offset:0 atIndex:2]; [e setBuffer:L->Wl offset:0 atIndex:3];
    [e setBuffer:rs offset:0 atIndex:4]; [e setBuffer:L->cs offset:0 atIndex:5];
    [e setBuffer:L->M offset:0 atIndex:6]; [e setBuffer:L->b offset:0 atIndex:7]; [e setBuffer:B->Tg offset:0 atIndex:8];
    [e setBuffer:(Oh ? Oh : B->Y) offset:0 atIndex:9]; [e setBuffer:(Ol ? Ol : B->Y) offset:0 atIndex:10]; [e setBuffer:(Oi ? Oi : B->Y) offset:0 atIndex:11];
    [e setBytes:&a length:sizeof a atIndex:12]; [e setBuffer:(P ? P : B->Y) offset:0 atIndex:13]; [e setBuffer:(Ors ? Ors : B->Y) offset:0 atIndex:14];
    [e dispatchThreadgroups:MTLSizeMake(L->outp / 32, (n + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(pl.threadExecutionWidth * 4, 1, 1)];
}
static __attribute__((unused)) void enc_lin(mtl_be *B, id<MTLComputeCommandEncoder> e, const mlin *L, int64_t n, id<MTLBuffer> Xh, id<MTLBuffer> Xl,
                    id<MTLBuffer> Oh, id<MTLBuffer> Ol, id<MTLBuffer> Oi, int mode, int ostride, id<MTLBuffer> rs) {
    enc_lin_p(B, e, L, n, Xh, Xl, Oh, Ol, Oi, mode, ostride, rs, 1, nil, 0, 0, nil);
}
static void enc_fq(mtl_be *B, id<MTLComputeCommandEncoder> e, id<MTLBuffer> lg, id<MTLBuffer> out, int64_t rows, int k) {
    int a[4] = {(int)rows, k, B->m->n_exp, 0};
    [e setComputePipelineState:B->p_fq]; [e setBuffer:lg offset:0 atIndex:0]; [e setBuffer:B->Te offset:0 atIndex:1];
    [e setBuffer:out offset:0 atIndex:2]; [e setBytes:a length:sizeof a atIndex:3];
    [e dispatchThreads:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
}

static void ensure(mtl_be *B, int64_t n) {
    if (n <= B->cap) return;
    int64_t c = PAD(n + n / 4, 64); const tc_model *m = B->m;
    int kmax = PAD(m->t[0].in, 16); int hk = PAD(m->trunk + 197, 16); if (hk > kmax) kmax = hk; if (m->trunk > kmax) kmax = m->trunk;
    B->ctx = buf(B, NULL, c * TC_CTX_BLOCKS(m) * 64 * 2); B->fl = buf(B, NULL, c * TC_CTX_FLAGS(m)); B->qb = buf(B, NULL, c * 64 * 4); B->qa = buf(B, NULL, c * 128 * 4);
    B->cur = buf(B, NULL, c * 64 * 2);
    B->X1h = buf(B, NULL, c * kmax); B->X1l = buf(B, NULL, c * kmax); B->X2h = buf(B, NULL, c * kmax); B->X2l = buf(B, NULL, c * kmax);
    B->Y = buf(B, NULL, c * (m->trunk > 512 ? m->trunk : 512) * 4); B->rs = buf(B, NULL, c * 4);
    B->Hh = buf(B, NULL, c * m->trunk); B->Hl = buf(B, NULL, c * m->trunk); B->Zh = buf(B, NULL, c * m->head); B->Zl = buf(B, NULL, c * m->head);
    int maxo = 0; for (int g = 0; g < TC_NG; g++) if (m->h_out[g].out > maxo) maxo = m->h_out[g].out;
    B->lg = buf(B, NULL, c * maxo * 4); B->f1 = buf(B, NULL, c * maxo * 2);
    B->Pt = buf(B, NULL, c * TC_NG * m->head * 8); B->rs2 = buf(B, NULL, c * 4);
    B->cap = c;
}
static void ensure_tail(mtl_be *B, int64_t len) {
    if (len <= B->tcap) return;
    int64_t c = PAD(len + len / 4, 64); const tc_model *m = B->m; int K = PAD(m->head + m->pe_dim, 16);
    B->rows = buf(B, NULL, c * 8); B->tX1h = buf(B, NULL, c * K); B->tX1l = buf(B, NULL, c * K);
    B->tX2h = buf(B, NULL, c * m->t1.out); B->tX2l = buf(B, NULL, c * m->t1.out);
    B->tlg = buf(B, NULL, c * TC_NT * 4); B->ft = buf(B, NULL, c * TC_NT * 2); B->trs = buf(B, NULL, c * 4); B->trs2 = buf(B, NULL, c * 4); B->tcap = c;
}

static int m_trunk(void *self, int64_t n, const int16_t *ctx, const uint8_t *fl, int ci, const int32_t *q, const int32_t *qa,
                   const int32_t *cond, int cdim) {
    mtl_be *B = (mtl_be *)self; const tc_model *m = B->m;
    if (cdim != m->cond_dim || cdim != 0) return -20;               /* conditioned models: not implemented yet */
    ensure(B, n); B->n = n;
    memcpy(B->ctx.contents, ctx, n * TC_CTX_BLOCKS(m) * 64 * 2); memcpy(B->fl.contents, fl, n * TC_CTX_FLAGS(m)); memcpy(B->qb.contents, q, n * 256); memcpy(B->qa.contents, qa, n * 512);
    id<MTLCommandBuffer> cb = [B->q commandBuffer]; id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    int a[4] = {(int)n, B->t[0].Kp, ci, m->checker};
    [e setComputePipelineState:B->p_tinr];
    [e setBuffer:B->ctx offset:0 atIndex:0]; [e setBuffer:B->fl offset:0 atIndex:1]; [e setBuffer:B->qb offset:0 atIndex:2]; [e setBuffer:B->qa offset:0 atIndex:3];
    [e setBuffer:B->Tl offset:0 atIndex:4]; [e setBuffer:B->T2 offset:0 atIndex:5]; [e setBuffer:B->X1h offset:0 atIndex:6]; [e setBuffer:B->X1l offset:0 atIndex:7];
    [e setBuffer:B->rs offset:0 atIndex:8]; [e setBytes:a length:sizeof a atIndex:9];
    [e dispatchThreadgroups:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];   /* one row per threadgroup, + its row sum */
    id<MTLBuffer> inh = B->X1h, inl = B->X1l;
    for (int l = 0; l < m->tdepth; l++) {
        enc_lin_p(B, e, &B->t[l], n, inh, inl, nil, nil, B->Y, 1, m->trunk, B->rs, 0, nil, 0, 0, nil);   /* rs: trunk_in_rs (l = 0) or LN */
        id<MTLBuffer> oh = (l == m->tdepth - 1) ? B->Hh : (inh == B->X1h ? B->X2h : B->X1h), ol = (l == m->tdepth - 1) ? B->Hl : (inl == B->X1l ? B->X2l : B->X1l);
        int nm[2] = {(int)n, m->trunk};
        [e setComputePipelineState:B->p_ln];
        [e setBuffer:B->Y offset:0 atIndex:0]; [e setBuffer:B->tn_g[l] offset:0 atIndex:1]; [e setBuffer:B->tn_b[l] offset:0 atIndex:2]; [e setBuffer:B->Tg offset:0 atIndex:3];
        [e setBuffer:oh offset:0 atIndex:4]; [e setBuffer:ol offset:0 atIndex:5]; [e setBuffer:B->rs offset:0 atIndex:6]; [e setBytes:nm length:sizeof nm atIndex:7];
        [e dispatchThreadgroups:MTLSizeMake((n + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        inh = oh; inl = ol;
    }
    enc_lin_p(B, e, &B->hT, n, B->Hh, B->Hl, nil, nil, nil, 8, 0, B->rs, 0, B->Pt, TC_NG * m->head, 0, nil);   /* rs: from the last LN */
    [e endEncoding]; gpu_trace(cb, "gpu_trunk", -1, n); [cb commit]; B->pending = cb;
    if (B->prof) { double t0 = now_s(); [cb waitUntilCompleted]; prof_add(B, 0, cb, t0); B->pending = nil; }
    return 0;
}

static int m_stage1(void *self, int g, const int16_t *cur, uint16_t *f1) {
    mtl_be *B = (mtl_be *)self; const tc_model *m = B->m; int64_t n = B->n;
    if (B->pending) { [B->pending waitUntilCompleted]; B->pending = nil; }       /* cur buffer may still be read */
    memcpy(B->cur.contents, cur, n * 128);
    id<MTLCommandBuffer> cb = [B->q commandBuffer]; id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    int Kp = B->hF[g].Kp; int a[4] = {(int)n, Kp, 0, g};            /* the 197 feature columns, + the row sum */
    [e setComputePipelineState:B->p_hinr];
    [e setBuffer:B->cur offset:0 atIndex:0]; [e setBuffer:B->qb offset:0 atIndex:1]; [e setBuffer:B->Tl offset:0 atIndex:2];
    [e setBuffer:B->X1h offset:0 atIndex:3]; [e setBuffer:B->X1l offset:0 atIndex:4]; [e setBuffer:B->rs offset:0 atIndex:5]; [e setBytes:a length:sizeof a atIndex:6];
    [e dispatchThreadgroups:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    id<MTLBuffer> oh = (m->hdepth == 1) ? B->Zh : B->X2h, ol = (m->hdepth == 1) ? B->Zl : B->X2l;
    id<MTLBuffer> rin = B->rs2, rout = B->rs;                    /* rowsum ping-pong: each epilogue writes the next input's */
    enc_lin_p(B, e, &B->hF[g], n, B->X1h, B->X1l, oh, ol, nil, 1 | 2 | 4 | 16, m->head, B->rs, 0, B->Pt, TC_NG * m->head, g * m->head, rin);
    id<MTLBuffer> ih = oh, il = ol;
    for (int j = 0; j < m->hdepth - 1; j++) {
        id<MTLBuffer> th = (j == m->hdepth - 2) ? B->Zh : (ih == B->X2h ? B->X1h : B->X2h), tl = (j == m->hdepth - 2) ? B->Zl : (il == B->X2l ? B->X1l : B->X2l);
        enc_lin_p(B, e, &B->h_mid[g][j], n, ih, il, th, tl, nil, 1 | 2 | 4, m->head, rin, 0, nil, 0, 0, rout); ih = th; il = tl;
        id<MTLBuffer> tmp = rin; rin = rout; rout = tmp;
    }
    enc_lin_p(B, e, &B->h_out[g], n, B->Zh, B->Zl, nil, nil, B->lg, 0, B->h_out[g].out, rin, 0, nil, 0, 0, nil);
    B->zrs = rin;                                                /* z's rowsums: the tail needs them? no: tail_in adds pos_emb columns */
    enc_fq(B, e, B->lg, B->f1, n * TC_NPOS[g], TC_K1 + 1);
    double t0 = now_s();
    [e endEncoding]; gpu_trace(cb, "gpu_stage1", g, n); [cb commit]; [cb waitUntilCompleted]; prof_add(B, 1, cb, t0);
    if (cb.status != MTLCommandBufferStatusCompleted) return -1;
    memcpy(f1, B->f1.contents, n * TC_NPOS[g] * (TC_K1 + 1) * 2);
    return 0;
}

static int m_tail(void *self, int g, int64_t len, const int64_t *rows, uint16_t *ft) {
    mtl_be *B = (mtl_be *)self; const tc_model *m = B->m; ensure_tail(B, len);
    memcpy(B->rows.contents, rows, len * 8);
    id<MTLCommandBuffer> cb = [B->q commandBuffer]; id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    int a[4] = {(int)len, m->head, m->pe_dim, TC_NPOS[g]};
    [e setComputePipelineState:B->p_tailr];
    [e setBuffer:B->Zh offset:0 atIndex:0]; [e setBuffer:B->Zl offset:0 atIndex:1]; [e setBuffer:B->rows offset:0 atIndex:2]; [e setBuffer:B->posg[g] offset:0 atIndex:3];
    [e setBuffer:B->pe offset:0 atIndex:4]; [e setBuffer:B->tX1h offset:0 atIndex:5]; [e setBuffer:B->tX1l offset:0 atIndex:6]; [e setBuffer:B->trs offset:0 atIndex:7];
    [e setBytes:a length:sizeof a atIndex:8];
    [e dispatchThreadgroups:MTLSizeMake(len, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    enc_lin_p(B, e, &B->t1, len, B->tX1h, B->tX1l, B->tX2h, B->tX2l, nil, 1 | 2 | 4, m->t1.out, B->trs, 0, nil, 0, 0, B->trs2);
    enc_lin_p(B, e, &B->t2, len, B->tX2h, B->tX2l, nil, nil, B->tlg, 0, TC_NT, B->trs2, 0, nil, 0, 0, nil);
    enc_fq(B, e, B->tlg, B->ft, len, TC_NT);
    double t0 = now_s();
    [e endEncoding]; gpu_trace(cb, "gpu_tail", g, len); [cb commit]; [cb waitUntilCompleted]; prof_add(B, 2, cb, t0);
    if (cb.status != MTLCommandBufferStatusCompleted) return -1;
    memcpy(ft, B->ft.contents, len * TC_NT * 2);
    return 0;
}

static void m_destroy(void *self) {
    mtl_be *B = (mtl_be *)self; if (B->pending) [B->pending waitUntilCompleted];
    if (B->prof) { const char *k[3] = {"trunk", "stage1", "tail"};
        for (int i = 0; i < 3; i++) fprintf(stderr, "metal %-6s %6lld calls  GPU %7.2f s  wait %7.2f s\n", k[i], (long long)B->calls[i], B->gpu_s[i], B->wall_s[i]); }
    free(B);
}

tc_backend *tc_backend_metal(const tc_model *m, char *err, int errlen) {
    @autoreleasepool {
        mtl_be *B = (mtl_be *)calloc(1, sizeof *B); B->m = m;
        { const char *pe = getenv("TC_METAL_PROFILE"); B->prof = pe && *pe == '1'; }
        B->dev = MTLCreateSystemDefaultDevice(); if (!B->dev) { snprintf(err, errlen, "no Metal device"); free(B); return NULL; }
        B->q = [B->dev newCommandQueue];
        NSError *e = nil; MTLCompileOptions *o = [MTLCompileOptions new]; o.languageVersion = MTLLanguageVersion4_0;
        id<MTLLibrary> lib = [B->dev newLibraryWithSource:[NSString stringWithUTF8String:TC_METAL_SRC] options:o error:&e];
        if (!lib) { snprintf(err, errlen, "shader compile: %s", e.localizedDescription.UTF8String); free(B); return NULL; }
        id<MTLComputePipelineState> __strong *ps[12] = {&B->p_lin, &B->p_ln, &B->p_tin, &B->p_hin, &B->p_tail, &B->p_fq, &B->p_rs, &B->p_zero,
                                                         &B->p_tinr, &B->p_hinr, &B->p_tailr, &B->p_lin8};
        const char *names[12] = {"lin", "ln_gelu", "trunk_in", "head_in", "tail_in", "freqs", "rowsum", "zero_i", "trunk_in_rs", "head_in_rs", "tail_in_rs", "lin8"};
        for (int i = 0; i < 12; i++) {
            *ps[i] = [B->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:[NSString stringWithUTF8String:names[i]]] error:&e];
            if (!*ps[i]) { snprintf(err, errlen, "pipeline %s: %s", names[i], e.localizedDescription.UTF8String); free(B); return NULL; }
        }
        if (m->t[0].in != TC_TRUNK_IN + (m->checker ? TC_CB_EXTRA : 0) || m->trunk % 32 || m->trunk > 1024 || m->head % 16) { snprintf(err, errlen, "model shape not supported by the Metal kernels"); free(B); return NULL; }
        int rc = 0;
        for (int l = 0; l < m->tdepth; l++) {
            rc |= load_lin(B, &B->t[l], &m->t[l]); B->tn_g[l] = buf(B, m->tn_g[l], m->trunk * 4); B->tn_b[l] = buf(B, m->tn_beta[l], m->trunk * 4);
            for (int j = 0; j < m->trunk; j++) if ((int64_t)abs(m->tn_g[l][j]) * 2 * 65534 + 65536 >= ((int64_t)1 << 31)) rc = -2;   /* LN int32 bound */
        }
        for (int g = 0; g < TC_NG; g++) {
            rc |= load_lin(B, &B->h_in[g], &m->h_in[g]); rc |= load_lin(B, &B->h_out[g], &m->h_out[g]);
            for (int j = 0; j < m->hdepth - 1; j++) rc |= load_lin(B, &B->h_mid[g][j], &m->h_mid[g][j]);
            B->posg[g] = buf(B, TC_POS[g], TC_NPOS[g] * 4);
        }
        rc |= load_lin(B, &B->t1, &m->t1); rc |= load_lin(B, &B->t2, &m->t2);
        {   /* split h_in: trunk columns of all five heads in one matrix, feature columns per head (with h_in's M, b) */
            int T = m->trunk, H = m->head, F = m->h_in[0].in - T;
            tc_lin lt = {TC_NG * H, T, (int16_t *)malloc(2 * (size_t)TC_NG * H * T), (int32_t *)calloc(TC_NG * H, 4), (int32_t *)calloc(TC_NG * H, 4), NULL};
            for (int g = 0; g < TC_NG; g++) for (int o = 0; o < H; o++) memcpy(lt.W + ((int64_t)g * H + o) * T, m->h_in[g].W + (int64_t)o * m->h_in[g].in, 2 * T);
            rc |= load_lin(B, &B->hT, &lt); free(lt.W); free(lt.M); free(lt.b);
            for (int g = 0; g < TC_NG; g++) {
                tc_lin lf = {H, F, (int16_t *)malloc(2 * (size_t)H * F), m->h_in[g].M, m->h_in[g].b, NULL};
                for (int o = 0; o < H; o++) memcpy(lf.W + (int64_t)o * F, m->h_in[g].W + (int64_t)o * m->h_in[g].in + T, 2 * F);
                rc |= load_lin(B, &B->hF[g], &lf); free(lf.W);
                if (m->h_in[g].out != H || m->h_in[g].in != T + 197) rc = -4;
            }
        }
        if (B->t[0].Kp != PAD(m->t[0].in, 16) || PAD(m->head + m->pe_dim, 16) != m->head + m->pe_dim || m->trunk % 16 || m->head % 16) rc = -3;
        if (rc) { snprintf(err, errlen, "model outside the Metal kernels' exactness bounds (%d)", rc); free(B); return NULL; }
        B->Tg = buf(B, m->T_gelu, m->n_gelu * 4); B->Tl = buf(B, m->T_log1p, m->n_log1p * 4); B->T2 = buf(B, m->T_log2, m->n_log2 * 4);
        B->Te = buf(B, m->T_exp, m->n_exp * 4); B->pe = buf(B, m->pos_emb, 64 * m->pe_dim * 4);
        tc_backend *be = (tc_backend *)calloc(1, sizeof *be);
        be->self = B; be->trunk = m_trunk; be->stage1 = m_stage1; be->tail = m_tail; be->destroy = m_destroy; be->checker = m->checker;
        return be;
    }
}
