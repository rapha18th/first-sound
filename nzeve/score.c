/* kNN part mirrors injini/src/anomaly.py: Whitener.transform, KnnScorer (k=2, cosine), _NormMixin.
 * Residual part mirrors nzc/nz_scorer.py: Residual (energy outside the PCA subspace, mean/sd on the enrolled set).
 * SPDX-License-Identifier: Apache-2.0 */
#include "score.h"
#include "nz_whiten.h"
#include <math.h>
#include <string.h>

void nz_whiten(const float *emb, double *z) {
    double xc[384], nrm = 0.0;
    for (int i = 0; i < 384; i++) xc[i] = (double)emb[i] - nz_wmean[i];
    for (int j = 0; j < NZ_WDIM; j++) {
        double a = 0.0;
        for (int i = 0; i < 384; i++) a += xc[i] * nz_wmat[i * NZ_WDIM + j];
        z[j] = a;
        nrm += a * a;
    }
    nrm = sqrt(nrm) + 1e-12;
    for (int j = 0; j < NZ_WDIM; j++) z[j] /= nrm;
}

double nz_raw(const nz_machine *m, const double *z, int skip) {
    /* KnnScorer re-normalises both sides; whitened vectors are already unit norm up to 1e-12 */
    double zn = 0.0;
    for (int j = 0; j < NZ_WDIM; j++) zn += z[j] * z[j];
    zn = sqrt(zn) + 1e-12;
    double top[NZ_K];
    int have = 0;
    for (int b = 0; b < m->n; b++) {
        if (b == skip) continue;
        double s = 0.0, bn = 0.0;
        for (int j = 0; j < NZ_WDIM; j++) { s += z[j] * m->bank[b][j]; bn += m->bank[b][j] * m->bank[b][j]; }
        s /= zn * (sqrt(bn) + 1e-12);
        if (have < NZ_K) { top[have++] = s; continue; }
        int lo = 0;
        for (int k = 1; k < NZ_K; k++) if (top[k] < top[lo]) lo = k;
        if (s > top[lo]) top[lo] = s;
    }
    if (!have) return 1.0;
    double mean = 0.0;
    for (int k = 0; k < have; k++) mean += top[k];
    return 1.0 - mean / have;
}

/* Orthonormal PCA basis = whitening columns scaled to unit length; the norms are computed once. */
static double g_cn[NZ_WDIM];
static int g_cn_ready;

double nz_residual(const float *emb) {
    if (!g_cn_ready) {
        for (int j = 0; j < NZ_WDIM; j++) {
            double a = 0.0;
            for (int i = 0; i < 384; i++) a += nz_wmat[i * NZ_WDIM + j] * nz_wmat[i * NZ_WDIM + j];
            g_cn[j] = sqrt(a);
        }
        g_cn_ready = 1;
    }
    double en = 0.0, x[384], tot = 0.0, in = 0.0;
    for (int i = 0; i < 384; i++) en += (double)emb[i] * emb[i];
    en = sqrt(en) + 1e-12;                             /* finite for a zero embedding (very large, never NaN) */
    for (int i = 0; i < 384; i++) { x[i] = ((double)emb[i] - nz_wmean[i]) / en; tot += x[i] * x[i]; }
    for (int j = 0; j < NZ_WDIM; j++) {
        double a = 0.0;
        for (int i = 0; i < 384; i++) a += x[i] * nz_wmat[i * NZ_WDIM + j];
        a /= g_cn[j];
        in += a * a;
    }
    return tot - in;
}

int nz_enrol(nz_machine *m, const float *emb) {
    if (m->n >= NZ_BANK_MAX) return -1;
    nz_whiten(emb, m->bank[m->n]);
    m->res[m->n] = nz_residual(emb);
    m->n++;
    {   /* residual stats: population mean and sd, as numpy */
        double rm = 0.0, rv = 0.0;
        for (int b = 0; b < m->n; b++) rm += m->res[b];
        rm /= m->n;
        for (int b = 0; b < m->n; b++) rv += (m->res[b] - rm) * (m->res[b] - rm);
        m->rmu = rm;
        m->rsd = sqrt(rv / m->n) + 1e-12;
    }
    m->mu = 0.0;
    m->sd = 1.0;
    if (m->n < 2) return m->n;
    double s[NZ_BANK_MAX], mu = 0.0, var = 0.0;
    for (int b = 0; b < m->n; b++) { s[b] = nz_raw(m, m->bank[b], b); mu += s[b]; }
    mu /= m->n;
    for (int b = 0; b < m->n; b++) var += (s[b] - mu) * (s[b] - mu);
    m->mu = mu;
    m->sd = sqrt(var / m->n) + 1e-8;
    return m->n;
}

double nz_score_knn(const nz_machine *m, const float *emb) {
    double z[NZ_WDIM];
    nz_whiten(emb, z);
    return (nz_raw(m, z, -1) - m->mu) / m->sd;
}

double nz_score_res(const nz_machine *m, const float *emb) {
    return (nz_residual(emb) - m->rmu) / m->rsd;
}

double nz_score(const nz_machine *m, const float *emb) {
    double a = nz_score_knn(m, emb), r = nz_score_res(m, emb);
    return a > r ? a : r;
}

/* Live-chain calibration (Gate 4, 2026-12-13): held-out normals peaked at 5.4 over every live run, the whine at
 * 24 to 33. Thresholds 2 and 4 came from per-clip file scoring and flagged healthy machines live. */
const char *nz_state(double s) { return s < 4.0 ? "healthy" : (s < 8.0 ? "watch" : "abnormal"); }
