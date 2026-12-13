/* Bit-exact parity: the generated C network against the NumPy integer golden model, layer by layer.
 * Build: cc -O2 -DNZ_TRACE_ON -Inzeve tests/test_parity.c nzeve/nz_model.c nzeve/nzrt.c -lm
 * Run:   ./parity tests/vectors/clip0 [clip1 ...]
 * SPDX-License-Identifier: Apache-2.0 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "nz_model.h"

static FILE *g_gold;
static long g_layers, g_bad_layers, g_elems, g_bad_elems;

void nz_trace(int op, const int16_t *t, int n) {
    int hdr[2];
    if (fread(hdr, sizeof hdr, 1, g_gold) != 1 || hdr[0] != op || hdr[1] != n) {
        fprintf(stderr, "golden stream out of step at op %d\n", op);
        exit(2);
    }
    int16_t *g = malloc((size_t)n * 2);
    if (fread(g, 2, (size_t)n, g_gold) != (size_t)n) exit(2);
    long bad = 0;
    for (int i = 0; i < n; i++) bad += (g[i] != t[i]);
    g_layers++;
    g_elems += n;
    g_bad_elems += bad;
    if (bad) {
        g_bad_layers++;
        fprintf(stderr, "  op %d: %ld of %d differ\n", op, bad, n);
    }
    free(g);
}

static int readf(const char *path, void *buf, size_t bytes) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    size_t r = fread(buf, 1, bytes, f);
    fclose(f);
    return r == bytes ? 0 : -1;
}

int main(int argc, char **argv) {
    int fails = 0;
    if (argc < 2) { fprintf(stderr, "no parity vectors given\n"); return 2; }
    for (int a = 1; a < argc; a++) {
        char p[512];
        snprintf(p, sizeof p, "%s.in", argv[a]);
        if (readf(p, nz_input(), (size_t)NZ_MELS * NZ_FRAMES * 2)) { fprintf(stderr, "no %s\n", p); return 2; }
        snprintf(p, sizeof p, "%s.golden", argv[a]);
        g_gold = fopen(p, "rb");
        g_layers = g_bad_layers = g_elems = g_bad_elems = 0;
        float emb[NZ_EMB], gemb[NZ_EMB], oemb[NZ_EMB];
        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        nz_embed(emb);
        clock_gettime(CLOCK_MONOTONIC, &t1);
        fclose(g_gold);
        snprintf(p, sizeof p, "%s.emb", argv[a]);
        readf(p, gemb, sizeof gemb);
        snprintf(p, sizeof p, "%s.ort", argv[a]);
        readf(p, oemb, sizeof oemb);
        double dmax = 0, dot = 0, na = 0, nb = 0;
        for (int i = 0; i < NZ_EMB; i++) {
            double d = fabs((double)emb[i] - gemb[i]);
            if (d > dmax) dmax = d;
            dot += (double)emb[i] * oemb[i]; na += (double)emb[i] * emb[i]; nb += (double)oemb[i] * oemb[i];
        }
        double ms = (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) / 1e6;
        printf("%s: layers %ld, bit-exact %ld, elements %ld, differing %ld | emb vs golden max %.2e | cos vs ORT fp32 %.5f | %.1f ms\n",
               argv[a], g_layers, g_layers - g_bad_layers, g_elems, g_bad_elems, dmax, dot / sqrt(na * nb), ms);
        if (g_bad_elems || dmax > 1e-6) fails++;
    }
    printf(fails ? "PARITY FAIL\n" : "PARITY PASS\n");
    return fails ? 1 : 0;
}
