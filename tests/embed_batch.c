/* Batch embedder for evaluation: reads N log-mels (float32, 128 x 1001 each) from stdin-named file,
 * writes N x 384 float32 embeddings. Usage: ./embed_batch mels.f32 out.f32 start count
 * SPDX-License-Identifier: Apache-2.0 */
#include <stdio.h>
#include <stdlib.h>
#include "logmel.h"
#include "nz_model.h"

int main(int argc, char **argv) {
    FILE *in = fopen(argv[1], "rb"), *out = fopen(argv[2], "wb");
    long start = atol(argv[3]), count = atol(argv[4]);
    static float mel[NZ_MELS * NZ_FRAMES];
    float emb[NZ_EMB];
    fseek(in, start * (long)sizeof mel, SEEK_SET);
    for (long i = 0; i < count; i++) {
        if (fread(mel, sizeof mel, 1, in) != 1) break;
        nz_quant_input(mel);
        nz_embed(emb);
        fwrite(emb, sizeof emb, 1, out);
    }
    fclose(in);
    fclose(out);
    return 0;
}
