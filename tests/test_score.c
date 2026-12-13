/* Scorer parity: enrol M healthy embeddings, score T test embeddings, print scores for Python to compare.
 * Usage: ./score enrol.f32 M test.f32 T   SPDX-License-Identifier: Apache-2.0 */
#include <stdio.h>
#include <stdlib.h>
#include "score.h"

static nz_machine mach;

int main(int argc, char **argv) {
    int M = atoi(argv[2]), T = atoi(argv[4]);
    float e[384];
    FILE *f = fopen(argv[1], "rb");
    for (int i = 0; i < M; i++) { if (fread(e, sizeof e, 1, f) != 1) return 2; nz_enrol(&mach, e); }
    fclose(f);
    f = fopen(argv[3], "rb");
    for (int i = 0; i < T; i++) { if (fread(e, sizeof e, 1, f) != 1) return 2; printf("%.12f\n", nz_score(&mach, e)); }
    fclose(f);
    return 0;
}
