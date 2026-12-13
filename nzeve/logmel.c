/* Nzeve front end: EfficientAT log-mel in C, matching injini/src/features.py.
 * 32 kHz, pre-emphasis 0.97, STFT n_fft 1024 / hop 320 / symmetric Hann 800 centred in 1024,
 * reflect padding, 128 Kaldi mel bands (sparse), log(mel + 1e-5), (x + 4.5) / 5, 1001 frames.
 * SPDX-License-Identifier: Apache-2.0 */
#include "logmel.h"
#include "nz_mel.h"
#include "nz_model.h"
#include "nzrt.h"
#include <math.h>
#include <string.h>

#define NFFT 1024
#define HOP 320
#define WINLEN 800

static double win[NFFT];
static double twr[NFFT / 2], twi[NFFT / 2];
static int rev[NFFT];
static int ready;

static void init(void) {
    const double pi = 3.14159265358979323846;
    memset(win, 0, sizeof win);
    const int pad = (NFFT - WINLEN) / 2;
    for (int i = 0; i < WINLEN; i++) win[pad + i] = 0.5 - 0.5 * cos(2.0 * pi * i / (WINLEN - 1));
    for (int i = 0; i < NFFT / 2; i++) { twr[i] = cos(-2.0 * pi * i / NFFT); twi[i] = sin(-2.0 * pi * i / NFFT); }
    for (int i = 0, j = 0; i < NFFT; i++) {
        rev[i] = j;
        int bit = NFFT >> 1;
        while (j & bit) { j ^= bit; bit >>= 1; }
        j |= bit;
    }
    ready = 1;
}

static void fft(double *re, double *im) {
    for (int i = 0; i < NFFT; i++) {
        int j = rev[i];
        if (i < j) { double t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; }
    }
    for (int len = 2; len <= NFFT; len <<= 1) {
        const int half = len >> 1, step = NFFT / len;
        for (int i = 0; i < NFFT; i += len) {
            for (int k = 0; k < half; k++) {
                const double wr = twr[k * step], wi = twi[k * step];
                double *ar = re + i + k, *ai = im + i + k, *br = re + i + k + half, *bi = im + i + k + half;
                const double tr = *br * wr - *bi * wi, ti = *br * wi + *bi * wr;
                *br = *ar - tr; *bi = *ai - ti;
                *ar += tr; *ai += ti;
            }
        }
    }
}

/* x: n samples at 32 kHz. Pre-emphasis gives n-1 samples; frames are centred with reflect padding. */
int nz_logmel(const float *x, int n, float *out /* NZ_MELS x NZ_FRAMES, row-major */) {
    if (!ready) init();
    static double y[NZ_CLIP_SAMPLES];
    if (n > NZ_CLIP_SAMPLES) n = NZ_CLIP_SAMPLES;
    /* fixed_length: zero pad to the clip length, then pre-emphasis over the full clip */
    const int N = NZ_CLIP_SAMPLES;
    for (int i = 0; i < N - 1; i++) {
        double a = i < n ? x[i] : 0.0, b = i + 1 < n ? x[i + 1] : 0.0;
        y[i] = b - 0.97 * a;
    }
    const int L = N - 1, pad = NFFT / 2;
    const int frames = 1 + (L + 2 * pad - NFFT) / HOP;
    static double re[NFFT], im[NFFT], pw[NFFT / 2 + 1];
    for (int f = 0; f < NZ_FRAMES; f++) {
        if (f < frames) {
            for (int i = 0; i < NFFT; i++) {
                int t = f * HOP + i - pad;                 /* reflect without repeating the edge */
                if (t < 0) t = -t;
                if (t >= L) t = 2 * (L - 1) - t;
                re[i] = y[t] * win[i];
                im[i] = 0.0;
            }
            fft(re, im);
            for (int k = 0; k <= NFFT / 2; k++) pw[k] = re[k] * re[k] + im[k] * im[k];
        }
        /* frames beyond the last real one repeat it ("edge" padding) */
        for (int m = 0; m < NZ_MELS; m++) {
            double acc = 0.0;
            const int s = nz_mel_start[m], e = nz_mel_end[m];
            const float *w = nz_mel_w + nz_mel_off[m];
            for (int k = s; k < e; k++) acc += (double)w[k - s] * pw[k];
            out[(size_t)m * NZ_FRAMES + f] = (float)((log(acc + 1e-5) + 4.5) / 5.0);
        }
    }
    return frames < NZ_FRAMES ? frames : NZ_FRAMES;
}

void nz_quant_input(const float *mel) {
    int16_t *q = nz_input();
    for (int i = 0; i < NZ_MELS * NZ_FRAMES; i++) q[i] = nz_q16(mel[i], NZ_IN_SCALE);
}
