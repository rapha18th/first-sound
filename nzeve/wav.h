/* SPDX-License-Identifier: Apache-2.0 */
#ifndef NZ_WAV_H
#define NZ_WAV_H
#include <stdint.h>
float *wav_read(const char *path, int *n, int *sr);
float *resample_linear(const float *y, int n, int sr, int target, int *n_out);
#endif
