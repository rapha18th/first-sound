/* End-to-end host test: WAV -> resample_linear -> nz_logmel -> nz_quant_input -> nz_embed -> nz_enrol / nz_score.
 * Usage: ./e2e E a.wav b.wav ...   (first E files enrol, the rest are scored; prints one score per scored file)
 * SPDX-License-Identifier: Apache-2.0 */
#include <stdio.h>
#include <stdlib.h>
#include "logmel.h"
#include "nz_model.h"
#include "score.h"
#include "wav.h"

static nz_machine mach;
static float mel[NZ_MELS * NZ_FRAMES];

static int embed_wav(const char *path, float *emb) {
    int n, sr, m;
    float *y = wav_read(path, &n, &sr);
    if (!y) return -1;
    float *x = resample_linear(y, n, sr, NZ_SR, &m);
    free(y);
    nz_logmel(x, m, mel);
    free(x);
    nz_quant_input(mel);
    nz_embed(emb);
    return 0;
}

int main(int argc, char **argv) {
    int E = atoi(argv[1]);
    float emb[NZ_EMB];
    for (int i = 2; i < argc; i++) {
        if (embed_wav(argv[i], emb)) { fprintf(stderr, "cannot read %s\n", argv[i]); return 2; }
        if (i - 2 < E) nz_enrol(&mach, emb);
        else printf("%s %.9f\n", argv[i], nz_score(&mach, emb));
    }
    return 0;
}
