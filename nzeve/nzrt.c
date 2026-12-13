/* nzrt 16x8 kernels. Mirrors nzc/quant16.py. SPDX-License-Identifier: Apache-2.0 */
#include "nzrt.h"
#include <math.h>
#include <string.h>

#define Q16 32767

static inline int64_t clampi(int64_t v, int64_t lo, int64_t hi) { return v < lo ? lo : (v > hi ? hi : v); }

int64_t nz_rdbpot(int64_t x, int e) {
    if (e <= 0) return x;
    if (e > 62) return 0;   /* callers keep e <= 62; this keeps 1LL << e defined regardless */
    int64_t mask = (1LL << e) - 1, rem = x & mask, thr = (mask >> 1) + (x < 0 ? 1 : 0);
    return (x >> e) + (rem > thr ? 1 : 0);
}

/* Arithmetic right shift of negative values is implementation-defined in C99; gcc and qcc shift arithmetically. */
typedef char nz_require_arith_shift[((-8LL) >> 1) == -4LL ? 1 : -1];

#define NZ_X_LIM ((1LL << 32) - 1)

/* Single-rounding 64-bit requantisation: round(x * m0 * 2^(sh - 31)), half away from zero.
 * x is saturated to +-(2^32 - 1), so x * m0 (m0 < 2^31) always fits int64. Mirrors quant16.mbqm. */
int32_t nz_mbqm(int64_t x, nz_mult m) {
    if (x > NZ_X_LIM) x = NZ_X_LIM;
    if (x < -NZ_X_LIM) x = -NZ_X_LIM;
    const int64_t p = x * (int64_t)m.m0;   /* |x| < 2^32, |m0| < 2^31: fits int64 */
    const int e = 31 - m.sh;               /* emit.py guarantees e >= 1 */
    int64_t r;
    if (e >= 64) r = 0;
    else if (e == 63) r = p >= (1LL << 62) ? 1 : (p <= -(1LL << 62) ? -1 : 0);
    else r = nz_rdbpot(p, e);
    if (r > INT32_MAX) r = INT32_MAX;
    if (r < INT32_MIN) r = INT32_MIN;
    return (int32_t)r;
}

int16_t nz_q16(float v, float s) {
    double q = (double)v / (double)s;
    if (q != q) q = 0.0;                       /* NaN */
    if (q > Q16 + 1.0) q = Q16 + 1.0;          /* clamp before any integer cast */
    if (q < -Q16 - 1.0) q = -Q16 - 1.0;
    double r = q >= 0 ? floor(q + 0.5) : -floor(-q + 0.5);
    return (int16_t)clampi((int64_t)r, -Q16, Q16);
}

static void finish(const nz_conv *p, int o, const int64_t *acc, int16_t *y, int n) {
    const nz_mult m = p->m[o];
    if (p->act == 2) {
        for (int i = 0; i < n; i++) {
            int64_t pre = clampi(nz_mbqm(acc[i], m), -Q16, Q16);
            int64_t t = clampi(pre + p->three, 0, p->six);
            int64_t prod = nz_rdbpot(pre * t, p->kshift);
            y[i] = (int16_t)clampi(nz_mbqm(prod, p->mh), -Q16, Q16);
        }
    } else {
        for (int i = 0; i < n; i++) y[i] = (int16_t)clampi(nz_mbqm(acc[i], m), p->lo, Q16);
    }
}

void nz_conv16(const nz_conv *p, const int16_t *x, int16_t *y, int64_t *acc) {
    const int C = p->C, H = p->H, W = p->W, O = p->O, Ho = p->Ho, Wo = p->Wo;
    const int K = p->K, S = p->stride, P = p->pad, G = p->group;
    const int Cg = C / G, Og = O / G, HWo = Ho * Wo, HW = H * W;

    if (K == 1 && G == 1 && S == 1 && P == 0) {          /* pointwise */
        for (int o = 0; o < O; o++) {
            const int8_t *wo = p->w + (size_t)o * C;
            for (int i = 0; i < HW; i++) acc[i] = p->b[o];
            for (int c = 0; c < C; c++) {
                const int32_t wv = wo[c];
                if (!wv) continue;
                const int16_t *xc = x + (size_t)c * HW;
                for (int i = 0; i < HW; i++) acc[i] += (int32_t)(wv * xc[i]);
            }
            finish(p, o, acc, y + (size_t)o * HW, HW);
        }
        return;
    }
    if (G == C && Og == 1) {                              /* depthwise */
        for (int c = 0; c < C; c++) {
            const int8_t *wc = p->w + (size_t)c * K * K;
            const int16_t *xc = x + (size_t)c * HW;
            for (int oy = 0; oy < Ho; oy++) {
                const int iy0 = oy * S - P;
                const int ky0 = iy0 < 0 ? -iy0 : 0, ky1 = (iy0 + K > H) ? H - iy0 : K;
                for (int ox = 0; ox < Wo; ox++) {
                    const int ix0 = ox * S - P;
                    const int kx0 = ix0 < 0 ? -ix0 : 0, kx1 = (ix0 + K > W) ? W - ix0 : K;
                    int64_t a = p->b[c];
                    for (int ky = ky0; ky < ky1; ky++) {
                        const long row = (long)(iy0 + ky) * W + ix0;   /* index math only: no out-of-range pointer */
                        const int8_t *wr = wc + ky * K;
                        for (int kx = kx0; kx < kx1; kx++) a += (int32_t)wr[kx] * xc[row + kx];
                    }
                    acc[oy * Wo + ox] = a;
                }
            }
            finish(p, c, acc, y + (size_t)c * HWo, HWo);
        }
        return;
    }
    for (int g = 0; g < G; g++) {                         /* general grouped */
        for (int oo = 0; oo < Og; oo++) {
            const int o = g * Og + oo;
            const int8_t *wo = p->w + (size_t)o * Cg * K * K;
            for (int oy = 0; oy < Ho; oy++) {
                for (int ox = 0; ox < Wo; ox++) {
                    int64_t a = p->b[o];
                    const int iy0 = oy * S - P, ix0 = ox * S - P;
                    for (int c = 0; c < Cg; c++) {
                        const int16_t *xc = x + (size_t)(g * Cg + c) * HW;
                        const int8_t *wc = wo + c * K * K;
                        for (int ky = 0; ky < K; ky++) {
                            const int iy = iy0 + ky;
                            if (iy < 0 || iy >= H) continue;
                            for (int kx = 0; kx < K; kx++) {
                                const int ix = ix0 + kx;
                                if (ix < 0 || ix >= W) continue;
                                a += (int32_t)wc[ky * K + kx] * xc[iy * W + ix];
                            }
                        }
                    }
                    acc[oy * Wo + ox] = a;
                }
            }
            finish(p, o, acc, y + (size_t)o * HWo, HWo);
        }
    }
}

void nz_se16(const nz_se *p, const int16_t *x, int16_t *y) {
    int32_t qm[NZ_MAXC], h[NZ_MAXC], g[NZ_MAXC];
    const int C = p->C, HW = p->HW, R = p->R;
    if (C > NZ_MAXC || R > NZ_MAXC) return;   /* emitter guarantees this; never trust it silently */
    for (int c = 0; c < C; c++) {
        int64_t s = 0;
        const int16_t *xc = x + (size_t)c * HW;
        for (int i = 0; i < HW; i++) s += xc[i];
        qm[c] = (int32_t)clampi((int64_t)nz_mbqm(s, p->mmean) + p->zm, -128, 127);
    }
    for (int r = 0; r < R; r++) {
        int64_t a = p->b1[r];
        for (int c = 0; c < C; c++) a += (int32_t)p->w1[r * C + c] * (qm[c] - p->zm);
        h[r] = (int32_t)clampi((int64_t)nz_mbqm(a, p->m1[r]) + p->zh, p->zh, 127);
    }
    for (int c = 0; c < C; c++) {
        int64_t a = p->b2[c];
        for (int r = 0; r < R; r++) a += (int32_t)p->w2[c * R + r] * (h[r] - p->zh);
        int32_t lg = (int32_t)clampi((int64_t)nz_mbqm(a, p->m2[c]) + p->zl, -128, 127);
        g[c] = p->gate[lg + 128];
    }
    for (int c = 0; c < C; c++) {
        const int16_t *xc = x + (size_t)c * HW;
        int16_t *yc = y + (size_t)c * HW;
        for (int i = 0; i < HW; i++)
            yc[i] = (int16_t)clampi(nz_mbqm((int64_t)xc[i] * g[c], p->mo), -Q16, Q16);
    }
}

void nz_add16(const nz_add *p, const int16_t *a, const int16_t *b, int16_t *y) {
    for (int i = 0; i < p->n; i++) {
        int64_t ta = nz_mbqm((int64_t)a[i] * 32768, p->ma);   /* multiply, not <<: a[i] may be negative */
        int64_t tb = nz_mbqm((int64_t)b[i] * 32768, p->mb);
        y[i] = (int16_t)clampi(nz_rdbpot(ta + tb, 15), -Q16, Q16);
    }
}

void nz_gap_l2(int C, int HW, float sx, const int16_t *x, float *emb) {
    double v[NZ_MAXC], norm = 0.0;
    if (C > NZ_MAXC) return;
    for (int c = 0; c < C; c++) {
        int64_t s = 0;
        for (int i = 0; i < HW; i++) s += x[(size_t)c * HW + i];
        v[c] = (double)s / HW * sx;
        norm += v[c] * v[c];
    }
    norm = sqrt(norm);
    if (norm < 1e-12) norm = 1e-12;
    for (int c = 0; c < C; c++) emb[c] = (float)(v[c] / norm);
}
