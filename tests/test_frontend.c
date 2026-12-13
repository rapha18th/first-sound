/* Front-end parity: C log-mel against the NumPy reference, and the full WAV -> embedding path.
 * Usage: ./frontend clip.wav ref.mel.f32 ref.emb.f32
 * SPDX-License-Identifier: Apache-2.0 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "logmel.h"
#include "nz_model.h"
#include "wav.h"

int main(int argc, char **argv) {
    int n, sr, m;
    float *y = wav_read(argv[1], &n, &sr);
    if (!y) { fprintf(stderr, "cannot read %s\n", argv[1]); return 2; }
    float *x = resample_linear(y, n, sr, NZ_SR, &m);
    static float mel[NZ_MELS * NZ_FRAMES], ref[NZ_MELS * NZ_FRAMES];
    nz_logmel(x, m, mel);
    FILE *f = fopen(argv[2], "rb");
    if (!f || fread(ref, sizeof ref, 1, f) != 1) return 2;
    fclose(f);
    double dmax = 0;
    for (int i = 0; i < NZ_MELS * NZ_FRAMES; i++) { double d = fabs(mel[i] - ref[i]); if (d > dmax) dmax = d; }
    nz_quant_input(mel);
    float emb[NZ_EMB], remb[NZ_EMB];
    nz_embed(emb);
    f = fopen(argv[3], "rb");
    if (!f || fread(remb, sizeof remb, 1, f) != 1) return 2;
    fclose(f);
    double dot = 0, na = 0, nb = 0;
    for (int i = 0; i < NZ_EMB; i++) { dot += emb[i] * remb[i]; na += emb[i] * emb[i]; nb += remb[i] * remb[i]; }
    printf("%s: %d Hz -> %d samples | log-mel max |C - NumPy| %.2e | embedding cos vs ORT fp32 %.5f\n",
           argv[1], sr, m, dmax, dot / sqrt(na * nb));
    return dmax < 1e-3 ? 0 : 1;
}
