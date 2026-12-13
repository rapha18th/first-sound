/* Minimal WAV reader (PCM 16-bit or float32, any rate, mono or stereo) and the linear resampler
 * that mirrors injini features.resample_linear (np.interp on endpoint-free grids).
 * SPDX-License-Identifier: Apache-2.0 */
#include "wav.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

float *wav_read(const char *path, int *n_out, int *sr_out) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    char id[4];
    uint32_t sz;
    uint16_t fmt = 0, ch = 0, bits = 0;
    uint32_t sr = 0;
    float *out = NULL;
    if (fread(id, 1, 4, f) != 4 || memcmp(id, "RIFF", 4)) goto done;
    fseek(f, 12, SEEK_SET); /* skip "RIFF", size, "WAVE" */
    while (fread(id, 1, 4, f) == 4 && fread(&sz, 4, 1, f) == 1) {
        if (!memcmp(id, "fmt ", 4)) {
            uint8_t b[40] = {0};
            if (fread(b, 1, sz < 40 ? sz : 40, f) < 16) goto done;
            if (sz > 40) fseek(f, sz - 40, SEEK_CUR);
            memcpy(&fmt, b, 2); memcpy(&ch, b + 2, 2); memcpy(&sr, b + 4, 4); memcpy(&bits, b + 14, 2);
            if (fmt == 0xFFFE) memcpy(&fmt, b + 24, 2);
        } else if (!memcmp(id, "data", 4)) {
            int bps = bits / 8, frames = (int)(sz / (bps * ch));
            uint8_t *raw = malloc(sz);
            if (fread(raw, 1, sz, f) != sz) { free(raw); goto done; }
            out = malloc(sizeof(float) * (size_t)frames);
            for (int i = 0; i < frames; i++) {
                double acc = 0;
                for (int c = 0; c < ch; c++) {
                    const uint8_t *p = raw + ((size_t)i * ch + c) * bps;
                    if (fmt == 3 && bits == 32) { float v; memcpy(&v, p, 4); acc += v; }
                    else if (bits == 16) { int16_t v; memcpy(&v, p, 2); acc += v / 32768.0; }
                    else if (bits == 32) { int32_t v; memcpy(&v, p, 4); acc += v / 2147483648.0; }
                }
                out[i] = (float)(acc / ch);
            }
            free(raw);
            *n_out = frames;
            *sr_out = (int)sr;
            break;
        } else {
            fseek(f, sz + (sz & 1), SEEK_CUR);
        }
    }
done:
    fclose(f);
    return out;
}

float *resample_linear(const float *y, int n, int sr, int target, int *n_out) {
    if (sr == target) {
        float *o = malloc(sizeof(float) * (size_t)n);
        memcpy(o, y, sizeof(float) * (size_t)n);
        *n_out = n;
        return o;
    }
    double dur = (double)n / sr;
    long double t = (long double)dur * target;
    int m = (int)(t + 0.5L);
    if (m < 1) m = 1;
    float *o = malloc(sizeof(float) * (size_t)m);
    /* x_orig[i] = i*dur/n, x_tgt[k] = k*dur/m ; np.interp clamps to the end value beyond the last point */
    for (int k = 0; k < m; k++) {
        double xt = k * (dur / m);
        double pos = xt / (dur / n);
        int i = (int)pos;
        if (i >= n - 1) { o[k] = y[n - 1]; continue; }
        double xi = i * (dur / n), xi1 = (i + 1) * (dur / n);
        double fr = (xt - xi) / (xi1 - xi);
        o[k] = (float)(y[i] + (y[i + 1] - y[i]) * fr);
    }
    *n_out = m;
    return o;
}
