/* Nzeve scorer: whitened kNN (Injini) plus the residual energy outside the whitener's 128-d subspace; the score is
 * the larger of the two standardised values. The kNN alone misses gross new faults (a whine, knocks, a dead mic),
 * because the PCA to 128 dims drops exactly the directions they land in. SPDX-License-Identifier: Apache-2.0 */
#ifndef NZ_SCORE_H
#define NZ_SCORE_H
#define NZ_BANK_MAX 64
#define NZ_K 2

typedef struct {
    char name[32];
    int n;                              /* enrolled healthy clips */
    double bank[NZ_BANK_MAX][128];      /* whitened, unit-norm */
    double mu, sd;                      /* leave-one-out healthy kNN score stats */
    double res[NZ_BANK_MAX];            /* residual energy of each enrolled clip */
    double rmu, rsd;                    /* residual energy stats over the enrolled clips */
} nz_machine;

void   nz_whiten(const float *emb, double *z);                 /* 384 -> 128, unit norm */
int    nz_enrol(nz_machine *m, const float *emb);              /* add one healthy clip, recalibrate */
double nz_raw(const nz_machine *m, const double *z, int skip); /* 1 - mean top-k cosine */
double nz_residual(const float *emb);                          /* energy outside the 128-d subspace */
double nz_score_knn(const nz_machine *m, const float *emb);    /* standardised kNN score (Injini) */
double nz_score_res(const nz_machine *m, const float *emb);    /* standardised residual score */
double nz_score(const nz_machine *m, const float *emb);        /* max of the two: the anomaly score */
const char *nz_state(double score);                            /* healthy / watch / abnormal */
#endif
