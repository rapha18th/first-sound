/* nzrt: the Nzeve 16x8 integer runtime (int16 activations, int8 weights).
 * Every function mirrors nzc/quant16.py bit for bit. C99, no allocation.
 * SPDX-License-Identifier: Apache-2.0 */
#ifndef NZRT_H
#define NZRT_H
#include <stdint.h>
#include <stddef.h>

typedef struct { int32_t m0; int32_t sh; } nz_mult;

#define NZ_MAXC 512   /* widest channel count the SE and head buffers hold; emit.py asserts the model fits */

typedef struct {
    int C, H, W, O, Ho, Wo, K, stride, pad, group;
    int act;                 /* 0 none, 1 relu, 2 hswish */
    int32_t lo;              /* clamp floor: 0 for relu, -32767 otherwise */
    const int8_t *w;         /* O x (C/group) x K x K */
    const int32_t *b;        /* O */
    const nz_mult *m;        /* O: acc -> output (or -> hswish pre-activation) */
    int32_t three, six, kshift;
    nz_mult mh;              /* hswish product -> output */
} nz_conv;

typedef struct {
    int C, HW, R;
    int32_t zm, zh, zl;
    nz_mult mmean, mo;
    const int8_t *w1; const int32_t *b1; const nz_mult *m1;  /* R x C */
    const int8_t *w2; const int32_t *b2; const nz_mult *m2;  /* C x R */
    const int16_t *gate;     /* 256 Q15 entries indexed by logit + 128 */
} nz_se;

typedef struct { int n; nz_mult ma, mb; } nz_add;

int64_t nz_rdbpot(int64_t x, int e);
int32_t nz_mbqm(int64_t x, nz_mult m);
int16_t nz_q16(float v, float s);

void nz_conv16(const nz_conv *p, const int16_t *x, int16_t *y, int64_t *acc);
void nz_se16(const nz_se *p, const int16_t *x, int16_t *y);
void nz_add16(const nz_add *p, const int16_t *a, const int16_t *b, int16_t *y);
void nz_gap_l2(int C, int HW, float sx, const int16_t *x, float *emb);

#endif
