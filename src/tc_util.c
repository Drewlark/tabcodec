#include "tc_util.h"
#include <pthread.h>
#include <string.h>
#include <unistd.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#ifdef __APPLE__
#include <mach/mach_time.h>
#endif

double tc_now(void) {
#ifdef __APPLE__
    static mach_timebase_info_data_t tb; if (!tb.denom) mach_timebase_info(&tb);
    return (double)mach_absolute_time() * tb.numer / tb.denom / 1e9;          /* = CACurrentMediaTime, Metal's clock */
#else
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec;
#endif
}
static FILE *g_trace; static int g_trace_init; static pthread_mutex_t g_trace_mu = PTHREAD_MUTEX_INITIALIZER;
int tc_tracing(void) {
    if (!g_trace_init) { g_trace_init = 1; const char *p = getenv("TC_TRACE"); if (p && *p) g_trace = fopen(p, "w"); }
    return g_trace != NULL;
}
void tc_trace(const char *kind, double t0, double t1, int step, int g, int64_t n) {
    if (!tc_tracing()) return;
    pthread_mutex_lock(&g_trace_mu);
    fprintf(g_trace, "{\"k\": \"%s\", \"t0\": %.7f, \"t1\": %.7f, \"step\": %d, \"g\": %d, \"n\": %lld, \"th\": %lu}\n",
            kind, t0, t1, step, g, (long long)n, (unsigned long)(uintptr_t)pthread_self());
    pthread_mutex_unlock(&g_trace_mu);
}

static int g_threads = 0;
int tc_nthreads(void) {
    if (g_threads > 0) return g_threads;
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return n > 0 ? (int)n : 1;
}
void tc_set_nthreads(int n) { g_threads = n; }

typedef struct { tc_range_fn fn; void *ctx; int64_t lo, hi; } job_t;
static void *run_job(void *p) { job_t *j = (job_t *)p; j->fn(j->ctx, j->lo, j->hi); return NULL; }

void tc_parallel_for(int64_t n, int64_t min_per_thread, tc_range_fn fn, void *ctx) {
    if (n <= 0) return;
    int nt = tc_nthreads();
    if (min_per_thread < 1) min_per_thread = 1;
    if (n / min_per_thread < nt) nt = (int)(n / min_per_thread);
    if (nt <= 1) { fn(ctx, 0, n); return; }
    if (nt > 64) nt = 64;
    pthread_t th[64]; job_t jobs[64];
    for (int t = 0; t < nt; t++) {
        jobs[t].fn = fn; jobs[t].ctx = ctx; jobs[t].lo = n * t / nt; jobs[t].hi = n * (t + 1) / nt;
        if (t > 0) pthread_create(&th[t], NULL, run_job, &jobs[t]);
    }
    run_job(&jobs[0]);
    for (int t = 1; t < nt; t++) pthread_join(th[t], NULL);
}

/* ---- sha256 (FIPS 180-4), public-domain style implementation ---- */
static const uint32_t K256[64] = {
    0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,
    0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
    0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,
    0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
    0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,
    0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
#define ROR(x, n) (((x) >> (n)) | ((x) << (32 - (n))))
static void sha_block(uint32_t h[8], const uint8_t *p) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) w[i] = (uint32_t)p[4*i] << 24 | (uint32_t)p[4*i+1] << 16 | (uint32_t)p[4*i+2] << 8 | p[4*i+3];
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = ROR(w[i-15], 7) ^ ROR(w[i-15], 18) ^ (w[i-15] >> 3), s1 = ROR(w[i-2], 17) ^ ROR(w[i-2], 19) ^ (w[i-2] >> 10);
        w[i] = w[i-16] + s0 + w[i-7] + s1;
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = ROR(e, 6) ^ ROR(e, 11) ^ ROR(e, 25), ch = (e & f) ^ (~e & g), t1 = hh + S1 + ch + K256[i] + w[i];
        uint32_t S0 = ROR(a, 2) ^ ROR(a, 13) ^ ROR(a, 22), mj = (a & b) ^ (a & c) ^ (b & c), t2 = S0 + mj;
        hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
}
void tc_sha256(const void *data, size_t len, uint8_t out[32]) {
    uint32_t h[8] = {0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
    const uint8_t *p = (const uint8_t *)data; size_t n = len;
    while (n >= 64) { sha_block(h, p); p += 64; n -= 64; }
    uint8_t buf[128]; memset(buf, 0, sizeof buf); memcpy(buf, p, n); buf[n] = 0x80;
    size_t tot = n + 1 + 8 <= 64 ? 64 : 128; uint64_t bits = (uint64_t)len * 8;
    for (int i = 0; i < 8; i++) buf[tot - 1 - i] = (uint8_t)(bits >> (8 * i));
    sha_block(h, buf); if (tot == 128) sha_block(h, buf + 64);
    for (int i = 0; i < 8; i++) { out[4*i] = h[i] >> 24; out[4*i+1] = h[i] >> 16; out[4*i+2] = h[i] >> 8; out[4*i+3] = h[i]; }
}
