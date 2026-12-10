/* Metal source for the integer network (compiled at run time, Metal 4 + MetalPerformancePrimitives). Exactness:
   - every matmul input value v (|v| <= 32767) is stored offset, v' = v + 32768 in [1, 65535], as two uint8 limbs
     H = v' >> 8, L = v' & 255; weights likewise. The four limb products accumulate in int32 on the matrix units
     (each <= 255 * 255, K <= 32768 terms, so < 2^31: exact in any order);
   - they combine once, in 64-bit integers: sum v'w' = HH 2^16 + (HL + LH) 2^8 + LL, and
     sum v w = sum v'w' - 32768 (sum v + sum w) - K 2^30, with sum v per row (rowsum kernel) and sum w per column (host);
   - padding columns hold limbs 0 / 0, so they add nothing to any sum;
   - W8A16 models (format "w8a16", |w| <= 127): ONE weight limb w' = w + 128 in [1, 255] (kernel lin8), so TWO limb
     products, XH W' and XL W' (each <= 255 * 255 per term, K <= 32768 terms: < 2^31, exact in int32 in any order), and
     sum v'w' = (XH W') 2^8 + XL W'; the offsets: sum v w = sum v'w' - 128 sum v - 32768 sum w - K 2^22
     (v' = v + 32768, w' = w + 128); rowsum and colsum are the same real-value sums as for int16;
   - every float estimate (sqrt, the softmax division) is followed by an exact integer correction loop. */
static const char *TC_METAL_SRC = R"MSL(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
constant int QMAX = 32767;
constant long OFS = 32768;

inline long floordiv_l(long a, long b) { long q = a / b; if ((a % b != 0) && (a < 0)) q -= 1; return q; }   // b > 0
inline int floordiv_i(int a, int b) { int q = a / b; if ((a % b != 0) && (a < 0)) q -= 1; return q; }      // b > 0
inline long floorshr(long a, int k) { return a >= 0 ? (a >> k) : -(((-(a + 1)) >> k) + 1); }
inline void put_limbs(device uchar *H, device uchar *L, uint idx, int v) { uint u = uint(v + 32768); H[idx] = uchar(u >> 8); L[idx] = uchar(u & 255); }
inline int satq(long v) { return (int)(v > QMAX ? QMAX : (v < -QMAX ? -QMAX : v)); }
inline void feat(long d, device const int *Tl, thread int &lin, thread int &slog) {
    lin = satq(d);
    long a = d < 0 ? -d : d; if (a > (1 << 20) - 1) a = (1 << 20) - 1;
    int t = Tl[a]; slog = d > 0 ? t : (d < 0 ? -t : 0);
}

struct LinArgs { int n, Kp, K, out, outp, ostride, mode, pstride, poff; };
// mode: 1 saturate, 2 gelu, 4 limb output (else int32), 8 write the exact pre-requantise sum to P, 16 add P[.., poff + col] first,
//       32 also add each output row's sum into Ors (zeroed beforehand), the next layer's rowsum

// the epilogue of one exact sum s = (X W^T)[row, col]: P (mode 8 / 16), requantise, saturate / GELU, store, row sums
inline void lin_store(long s, int row, int col, int trow, device const int *M, device const int *bias, device const int *Tg,
                      device uchar *OH, device uchar *OL, device int *Oi, constant LinArgs &a, device long *P, threadgroup atomic_int *trs) {
    if (a.mode & 16) s += P[uint(row) * uint(a.pstride) + uint(a.poff) + uint(col)];
    if (a.mode & 8) { P[uint(row) * uint(a.pstride) + uint(col)] = s; return; }
    long y = floorshr(2 * s * (long)M[col] + (1L << 32), 33) + (long)bias[col];
    int v = (a.mode & 1) ? satq(y) : (int)y;
    if (a.mode & 2) v = Tg[v + QMAX];
    uint idx = uint(row) * uint(a.ostride) + uint(col);
    if (a.mode & 4) put_limbs(OH, OL, idx, v); else Oi[idx] = v;
    if (a.mode & 32) atomic_fetch_add_explicit(&trs[trow], v, memory_order_relaxed);
}
inline void lin_rowsums(device atomic_int *Ors, threadgroup atomic_int *trs, constant LinArgs &a, uint2 tgid, uint tid) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int row = int(tgid.y) * 64 + int(tid);
    if (tid < 64 && row < a.n) atomic_fetch_add_explicit(&Ors[row], atomic_load_explicit(&trs[tid], memory_order_relaxed), memory_order_relaxed);
}

// Y = requant(X W^T): X limbs (n, Kp) row-major, W limbs (Kp, outp) row-major. Threadgroup = 4 simdgroups, 64 x 32 tile.
kernel void lin(device uchar *XH [[buffer(0)]], device uchar *XL [[buffer(1)]], device uchar *WH [[buffer(2)]], device uchar *WL [[buffer(3)]],
                device const int *rowsum [[buffer(4)]], device const int *colsum [[buffer(5)]],
                device const int *M [[buffer(6)]], device const int *bias [[buffer(7)]], device const int *Tg [[buffer(8)]],
                device uchar *OH [[buffer(9)]], device uchar *OL [[buffer(10)]], device int *Oi [[buffer(11)]],
                constant LinArgs &a [[buffer(12)]], device long *P [[buffer(13)]], device atomic_int *Ors [[buffer(14)]],
                uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_int trs[64];
    if (a.mode & 32) { if (tid < 64) atomic_store_explicit(&trs[tid], 0, memory_order_relaxed); threadgroup_barrier(mem_flags::mem_threadgroup); }
    auto tXH = tensor<device uchar, dextents<int32_t, 2>, tensor_inline>(XH, dextents<int32_t, 2>(a.Kp, a.n));
    auto tXL = tensor<device uchar, dextents<int32_t, 2>, tensor_inline>(XL, dextents<int32_t, 2>(a.Kp, a.n));
    auto tWH = tensor<device uchar, dextents<int32_t, 2>, tensor_inline>(WH, dextents<int32_t, 2>(a.outp, a.Kp));
    auto tWL = tensor<device uchar, dextents<int32_t, 2>, tensor_inline>(WL, dextents<int32_t, 2>(a.outp, a.Kp));
    constexpr auto desc = matmul2d_descriptor(64, 32, static_cast<int>(dynamic_extent));
    matmul2d<desc, execution_simdgroups<4>> op;
    auto xh = tXH.slice(0, tgid.y * 64); auto xl = tXL.slice(0, tgid.y * 64);
    auto wh = tWH.slice(tgid.x * 32, 0); auto wl = tWL.slice(tgid.x * 32, 0);
    auto cHH = op.get_destination_cooperative_tensor<decltype(xh), decltype(wh), int>();
    auto cHL = op.get_destination_cooperative_tensor<decltype(xh), decltype(wh), int>();
    auto cLH = op.get_destination_cooperative_tensor<decltype(xh), decltype(wh), int>();
    auto cLL = op.get_destination_cooperative_tensor<decltype(xh), decltype(wh), int>();
    op.run(xh, wh, cHH); op.run(xh, wl, cHL); op.run(xl, wh, cLH); op.run(xl, wl, cLL);
    long K2 = (long)a.K << 30;
    for (uint16_t i = 0; i < cHH.get_capacity(); ++i) {
        if (!cHH.is_valid_element(i)) continue;
        auto ix = cHH.get_multidimensional_index(i);
        int col = int(tgid.x) * 32 + int(ix[0]), row = int(tgid.y) * 64 + int(ix[1]);
        if (row >= a.n || col >= a.out) continue;
        long sp = (long)cHH[i] * 65536 + ((long)cHL[i] + (long)cLH[i]) * 256 + (long)cLL[i];
        long s = sp - OFS * ((long)rowsum[row] + (long)colsum[col]) - K2;
        lin_store(s, row, col, int(ix[1]), M, bias, Tg, OH, OL, Oi, a, P, trs);
    }
    if (a.mode & 32) lin_rowsums(Ors, trs, a, tgid, tid);
}

// the same with 8-bit weights (format "w8a16"): W holds ONE limb w + 128 (Kp, outp); two limb products
kernel void lin8(device uchar *XH [[buffer(0)]], device uchar *XL [[buffer(1)]], device uchar *W [[buffer(2)]],
                 device const int *rowsum [[buffer(4)]], device const int *colsum [[buffer(5)]],
                 device const int *M [[buffer(6)]], device const int *bias [[buffer(7)]], device const int *Tg [[buffer(8)]],
                 device uchar *OH [[buffer(9)]], device uchar *OL [[buffer(10)]], device int *Oi [[buffer(11)]],
                 constant LinArgs &a [[buffer(12)]], device long *P [[buffer(13)]], device atomic_int *Ors [[buffer(14)]],
                 uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_int trs[64];
    if (a.mode & 32) { if (tid < 64) atomic_store_explicit(&trs[tid], 0, memory_order_relaxed); threadgroup_barrier(mem_flags::mem_threadgroup); }
    auto tXH = tensor<device uchar, dextents<int32_t, 2>, tensor_inline>(XH, dextents<int32_t, 2>(a.Kp, a.n));
    auto tXL = tensor<device uchar, dextents<int32_t, 2>, tensor_inline>(XL, dextents<int32_t, 2>(a.Kp, a.n));
    auto tW = tensor<device uchar, dextents<int32_t, 2>, tensor_inline>(W, dextents<int32_t, 2>(a.outp, a.Kp));
    constexpr auto desc = matmul2d_descriptor(64, 32, static_cast<int>(dynamic_extent));
    matmul2d<desc, execution_simdgroups<4>> op;
    auto xh = tXH.slice(0, tgid.y * 64); auto xl = tXL.slice(0, tgid.y * 64); auto w = tW.slice(tgid.x * 32, 0);
    auto cH = op.get_destination_cooperative_tensor<decltype(xh), decltype(w), int>();
    auto cL = op.get_destination_cooperative_tensor<decltype(xh), decltype(w), int>();
    op.run(xh, w, cH); op.run(xl, w, cL);
    long K2 = (long)a.K << 22;
    for (uint16_t i = 0; i < cH.get_capacity(); ++i) {
        if (!cH.is_valid_element(i)) continue;
        auto ix = cH.get_multidimensional_index(i);
        int col = int(tgid.x) * 32 + int(ix[0]), row = int(tgid.y) * 64 + int(ix[1]);
        if (row >= a.n || col >= a.out) continue;
        long sp = (long)cH[i] * 256 + (long)cL[i];
        long s = sp - 128 * (long)rowsum[row] - OFS * (long)colsum[col] - K2;
        lin_store(s, row, col, int(ix[1]), M, bias, Tg, OH, OL, Oi, a, P, trs);
    }
    if (a.mode & 32) lin_rowsums(Ors, trs, a, tgid, tid);
}

kernel void zero_i(device int *x [[buffer(0)]], constant int &n [[buffer(1)]], uint i [[thread_position_in_grid]]) { if (int(i) < n) x[i] = 0; }

// sum of the real values of each row of a limb matrix (first K of Kp columns): one simdgroup per row
kernel void rowsum(device const uchar *XH [[buffer(0)]], device const uchar *XL [[buffer(1)]], device int *out [[buffer(2)]],
                   constant int4 &a [[buffer(3)]], uint tg [[threadgroup_position_in_grid]], uint sid [[simdgroup_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]]) {
    uint row = tg * 8 + sid;
    int n = a.x, Kp = a.y, K = a.z; if (int(row) >= n) return;
    int s = 0; uint b = row * uint(Kp);
    for (int k = int(lane); k < K; k += 32) s += int(XH[b + k]) * 256 + int(XL[b + k]) - 32768;
    s = simd_sum(s);
    if (lane == 0) out[row] = s;
}

// integer LayerNorm + GELU over rows of width m (multiple of 32): one simdgroup per row -> limbs (+ the row's sum)
kernel void ln_gelu(device const int *y [[buffer(0)]], device const int *g [[buffer(1)]], device const int *beta [[buffer(2)]],
                    device const int *Tg [[buffer(3)]], device uchar *OH [[buffer(4)]], device uchar *OL [[buffer(5)]],
                    device int *rs [[buffer(6)]], constant int2 &nm [[buffer(7)]], uint tg [[threadgroup_position_in_grid]],
                    uint sid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint row = tg * 8 + sid;                                      // 8 rows per 256-thread threadgroup, one simdgroup each
    int n = nm.x, m = nm.y; if (int(row) >= n) return;
    device const int *yr = y + ulong(row) * ulong(m);
    long s = 0; for (int j = int(lane); j < m; j += 32) s += yr[j];
    s = (long)simd_sum((int)s);
    long mu = floordiv_l(2 * s + m, 2 * (long)m);
    long v = 0; for (int j = int(lane); j < m; j += 32) { long d = yr[j] - mu; v += d * d; }
    uint lo = uint(v & 0xFFFF), hi = uint(v >> 16);
    ulong vs = (ulong)simd_sum(lo) + ((ulong)simd_sum(hi) << 16);
    long var = floordiv_l(2 * (long)vs + m, 2 * (long)m) + 1;
    long sd = (long)sqrt((float)var);
    while (sd > 0 && sd * sd > var) sd -= 1;
    while ((sd + 1) * (sd + 1) <= var) sd += 1;
    if (sd < 1) sd = 1;
    int tot = 0;
    for (int j = int(lane); j < m; j += 32) {
        int d = yr[j] - (int)mu;
        int z = floordiv_i(2 * d * g[j] + (int)sd, 2 * (int)sd) + beta[j];
        int o = Tg[satq(z) + QMAX]; tot += o;
        put_limbs(OH, OL, uint(row) * uint(m) + uint(j), o);
    }
    tot = simd_sum(tot); if (lane == 0) rs[row] = tot;
}

// trunk input column c of row i (tc_model.c tin_range). cb = 0: ctx (n, 7, 64), fl (n, 6), 713 columns; cb = 1
// (checkerboard): ctx (n, 8, 64) [.., R], fl (n, 7) [.., flag R], + feat(L*q) 713-840, feat(R*q) 841-968, flag L 969, flag R 970
inline int trunk_col(device const short *ctx, device const uchar *fl, device const int *q, device const int *qa,
                     device const int *Tl, device const int *T2, uint i, int c, int ci, int cb) {
    uint CS = cb ? 512 : 448, FS = cb ? 7 : 6;
    if (c < 640) {
        int blk = c / 128, j = c % 128, jj = j % 64; int chan = blk < 3 ? blk : blk + 2;
        long d = (long)ctx[i * CS + chan * 64 + jj] * (long)(blk < 3 ? q[i * 64 + jj] : qa[i * 128 + (blk - 3) * 64 + jj]);
        int lin, slog; feat(d, Tl, lin, slog); return j < 64 ? lin : slog;
    }
    if (c < 704) return T2[q[i * 64 + (c - 640)] & 0xFFFF];
    if (c < 709) { int f = c - 704; int col = f < 3 ? f : f + 1; return (int)fl[i * FS + col] * 256; }
    if (c < 713) return (c - 710) == ci ? 256 : 0;
    if (c < 969) {
        int blk = (c - 713) / 128, j = (c - 713) % 128, jj = j % 64; int chan = blk ? 7 : 3;
        long d = (long)ctx[i * CS + chan * 64 + jj] * (long)q[i * 64 + jj];
        int lin, slog; feat(d, Tl, lin, slog); return j < 64 ? lin : slog;
    }
    return (int)fl[i * FS + (c == 969 ? 3 : 6)] * 256;
}
// trunk input features (713 real columns of Kp; 971 for a checkerboard model) -> limbs; padding columns 0 / 0
kernel void trunk_in(device const short *ctx [[buffer(0)]], device const uchar *fl [[buffer(1)]], device const int *q [[buffer(2)]],
                     device const int *qa [[buffer(3)]], device const int *Tl [[buffer(4)]], device const int *T2 [[buffer(5)]],
                     device uchar *XH [[buffer(6)]], device uchar *XL [[buffer(7)]], constant int4 &a [[buffer(8)]],   // n, Kp, ci
                     uint e [[thread_position_in_grid]]) {
    int n = a.x, Kp = a.y, ci = a.z; uint i = e / uint(Kp); int c = int(e % uint(Kp)); if (int(i) >= n) return;
    if (c >= (a.w ? 971 : 713)) { XH[e] = 0; XL[e] = 0; return; }
    put_limbs(XH, XL, e, trunk_col(ctx, fl, q, qa, Tl, T2, i, c, ci, a.w));
}

// head input: trunk output limbs (T cols) + 197 feature columns, zero-limb padding to Kp, for group G
kernel void head_in(device const uchar *HH [[buffer(0)]], device const uchar *HL [[buffer(1)]], device const short *cur [[buffer(2)]],
                    device const int *q [[buffer(3)]], device const int *Tl [[buffer(4)]], device uchar *XH [[buffer(5)]],
                    device uchar *XL [[buffer(6)]], constant int4 &a [[buffer(7)]],     // n, Kp, T, G
                    uint e [[thread_position_in_grid]]) {
    int n = a.x, Kp = a.y, T = a.z, G = a.w; uint i = e / uint(Kp); int c = int(e % uint(Kp)); if (int(i) >= n) return;
    if (c < T) { XH[e] = HH[i * uint(T) + uint(c)]; XL[e] = HL[i * uint(T) + uint(c)]; return; }
    c -= T; int v = 0;
    if (c >= 197) { XH[e] = 0; XL[e] = 0; return; }
    if (c < 128) {
        int j = c % 64; int grp = j == 0 ? 0 : (j < 6 ? 1 : (j < 15 ? 2 : (j < 28 ? 3 : 4)));
        long d = grp < G ? (long)cur[i * 64 + j] * (long)q[i * 64 + j] : 0;
        int lin, slog; feat(d, Tl, lin, slog); v = c < 64 ? lin : slog;
    } else if (c < 192) { int j = c - 128; int grp = j == 0 ? 0 : (j < 6 ? 1 : (j < 15 ? 2 : (j < 28 ? 3 : 4))); v = grp < G ? 256 : 0; }
    else v = (c - 192) == G ? 256 : 0;
    put_limbs(XH, XL, e, v);
}

// tail input: z limbs of row r / NPOS + pos_emb of the coefficient position (K = H + PD columns)
kernel void tail_in(device const uchar *ZH [[buffer(0)]], device const uchar *ZL [[buffer(1)]], device const long *rows [[buffer(2)]],
                    device const int *posg [[buffer(3)]], device const int *pe [[buffer(4)]], device uchar *XH [[buffer(5)]],
                    device uchar *XL [[buffer(6)]], constant int4 &a [[buffer(7)]],     // len, H, PD, NPOS
                    uint e [[thread_position_in_grid]]) {
    int len = a.x, H = a.y, PD = a.z, NPOS = a.w, K = H + PD; uint i = e / uint(K); int c = int(e % uint(K)); if (int(i) >= len) return;
    long r = rows[i]; long row = r / NPOS; int pos = posg[r % NPOS];
    if (c < H) { XH[e] = ZH[ulong(row) * ulong(H) + ulong(c)]; XL[e] = ZL[ulong(row) * ulong(H) + ulong(c)]; }
    else put_limbs(XH, XL, e, pe[pos * PD + (c - H)]);
}

// ---- per-row feature producers that also write the row's sum (one threadgroup of 256 threads per row)
inline void row_sum_store(int s, uint tid, uint sid, uint lane, threadgroup int *part, device int *rs, uint row) {
    s = simd_sum(s); if (lane == 0) part[sid] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) { int t = 0; for (int i = 0; i < 8; i++) t += part[i]; rs[row] = t; }
}
kernel void trunk_in_rs(device const short *ctx [[buffer(0)]], device const uchar *fl [[buffer(1)]], device const int *q [[buffer(2)]],
                        device const int *qa [[buffer(3)]], device const int *Tl [[buffer(4)]], device const int *T2 [[buffer(5)]],
                        device uchar *XH [[buffer(6)]], device uchar *XL [[buffer(7)]], device int *rs [[buffer(8)]], constant int4 &a [[buffer(9)]],
                        uint i [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint sid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup int part[8];
    int Kp = a.y, ci = a.z, KR = a.w ? 971 : 713; int s = 0;
    for (int c = int(tid); c < Kp; c += 256) {
        uint e = i * uint(Kp) + uint(c);
        if (c >= KR) { XH[e] = 0; XL[e] = 0; continue; }
        int v = trunk_col(ctx, fl, q, qa, Tl, T2, i, c, ci, a.w);
        put_limbs(XH, XL, e, v); s += v;
    }
    row_sum_store(s, tid, sid, lane, part, rs, i);
}
kernel void head_in_rs(device const short *cur [[buffer(0)]], device const int *q [[buffer(1)]], device const int *Tl [[buffer(2)]],
                       device uchar *XH [[buffer(3)]], device uchar *XL [[buffer(4)]], device int *rs [[buffer(5)]], constant int4 &a [[buffer(6)]],   // n, Kp, -, G
                       uint i [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint sid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup int part[8];
    int Kp = a.y, G = a.w; int s = 0;
    for (int c = int(tid); c < Kp; c += 256) {
        uint e = i * uint(Kp) + uint(c);
        if (c >= 197) { XH[e] = 0; XL[e] = 0; continue; }
        int v;
        if (c < 128) {
            int j = c % 64; int grp = j == 0 ? 0 : (j < 6 ? 1 : (j < 15 ? 2 : (j < 28 ? 3 : 4)));
            long d = grp < G ? (long)cur[i * 64 + j] * (long)q[i * 64 + j] : 0;
            int lin, slog; feat(d, Tl, lin, slog); v = c < 64 ? lin : slog;
        } else if (c < 192) { int j = c - 128; int grp = j == 0 ? 0 : (j < 6 ? 1 : (j < 15 ? 2 : (j < 28 ? 3 : 4))); v = grp < G ? 256 : 0; }
        else v = (c - 192) == G ? 256 : 0;
        put_limbs(XH, XL, e, v); s += v;
    }
    row_sum_store(s, tid, sid, lane, part, rs, i);
}
kernel void tail_in_rs(device const uchar *ZH [[buffer(0)]], device const uchar *ZL [[buffer(1)]], device const long *rows [[buffer(2)]],
                       device const int *posg [[buffer(3)]], device const int *pe [[buffer(4)]], device uchar *XH [[buffer(5)]],
                       device uchar *XL [[buffer(6)]], device int *rs [[buffer(7)]], constant int4 &a [[buffer(8)]],     // len, H, PD, NPOS
                       uint i [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint sid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup int part[8];
    int H = a.y, PD = a.z, NPOS = a.w, K = H + PD; long r = rows[i]; long row = r / NPOS; int pos = posg[r % NPOS]; int s = 0;
    for (int c = int(tid); c < K; c += 256) {
        uint e = i * uint(K) + uint(c);
        if (c < H) { uchar h = ZH[ulong(row) * ulong(H) + ulong(c)], l = ZL[ulong(row) * ulong(H) + ulong(c)]; XH[e] = h; XL[e] = l; s += int(h) * 256 + int(l) - 32768; }
        else { int v = pe[pos * PD + (c - H)]; put_limbs(XH, XL, e, v); s += v; }
    }
    row_sum_store(s, tid, sid, lane, part, rs, i);
}

// integer softmax -> 16-bit tables: one thread per row of k logits
kernel void freqs(device const int *lg [[buffer(0)]], device const int *Te [[buffer(1)]], device ushort *out [[buffer(2)]],
                  constant int4 &a [[buffer(3)]], uint i [[thread_position_in_grid]]) {      // rows, k, L
    int rows = a.x, k = a.y, L = a.z; if (int(i) >= rows) return;
    device const int *x = lg + ulong(i) * ulong(k);
    int mx = x[0]; for (int j = 1; j < k; j++) mx = max(mx, x[j]);
    long tot = 0; for (int j = 0; j < k; j++) { long d = (long)mx - x[j]; if (d > L - 1) d = L - 1; tot += Te[d]; }
    long fs = 0; int am = 0; long best = -1; float ftot = (float)tot; long c = 65536 - k;
    for (int j = 0; j < k; j++) {
        long d = (long)mx - x[j]; if (d > L - 1) d = L - 1; long e = Te[d]; long num = e * c;
        long q = (long)((float)e * (float)c / ftot);
        while (q > 0 && q * tot > num) q -= 1;
        while ((q + 1) * tot <= num) q += 1;
        long f = 1 + q; fs += f; if (f > best) { best = f; am = j; }
        out[ulong(i) * ulong(k) + ulong(j)] = (ushort)f;
    }
    out[ulong(i) * ulong(k) + ulong(am)] += (ushort)(65536 - fs);
}
)MSL";
