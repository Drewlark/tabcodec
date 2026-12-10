/* small portable helpers: exact integer division / shifts, sha256, a pthread parallel-for */
#ifndef TC_UTIL_H
#define TC_UTIL_H
#include <stdint.h>
#include <stddef.h>
#include <math.h>

/* floor(a / b) for b > 0, any sign of a (C's / truncates toward zero) */
static inline int64_t tc_floordiv(int64_t a, int64_t b) {
    int64_t q = a / b;
    if ((a % b) != 0 && a < 0) q -= 1;
    return q;
}
/* floor(a / 2^k), independent of how the compiler shifts negative numbers */
static inline int64_t tc_floorshr(int64_t a, int k) {
    return a >= 0 ? (a >> k) : -(((-(a + 1)) >> k) + 1);
}
static inline int64_t tc_sat(int64_t v, int64_t lim) { return v > lim ? lim : (v < -lim ? -lim : v); }

/* exact floor(sqrt(v)) for v >= 0: float estimate, then exact integer correction (as intnet.isqrt) */
static inline int64_t tc_isqrt(int64_t v) {
    if (v <= 0) return 0;
    int64_t r = (int64_t)sqrt((double)v);
    while (r > 0 && r * r > v) r--;
    while ((r + 1) * (r + 1) <= v) r++;
    return r;
}

typedef void (*tc_range_fn)(void *ctx, int64_t lo, int64_t hi);
/* run fn over [0, n) split into contiguous ranges on up to nthreads threads (0 = all cores) */
void tc_parallel_for(int64_t n, int64_t min_per_thread, tc_range_fn fn, void *ctx);
int tc_nthreads(void);
void tc_set_nthreads(int n);

void tc_sha256(const void *data, size_t len, uint8_t out[32]);

/* timeline tracing (TC_TRACE=<file>): seconds on the same clock as Metal's GPUStartTime / GPUEndTime */
double tc_now(void);
int tc_tracing(void);
void tc_trace(const char *kind, double t0, double t1, int step, int g, int64_t n);
#endif
