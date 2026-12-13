/* SPDX-License-Identifier: Apache-2.0 */
#ifndef NZ_LOGMEL_H
#define NZ_LOGMEL_H
#define NZ_SR 32000
#define NZ_CLIP_SAMPLES 320000
int nz_logmel(const float *x, int n, float *out);
void nz_quant_input(const float *mel);
#endif
