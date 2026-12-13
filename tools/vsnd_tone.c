/* vsnd-tone: play a sine tone or a WAV through /dev/vsnd/pcm0p, then print the driver's own counters.
 * Usage: vsnd-tone [-f hz] [-s seconds] [-r rate] [-w file.wav] [-o sent.raw] [-c chunk_bytes] [-g stall_ms] [-i]
 *   -i: catch SIGINT (no SA_RESTART) and report what the interrupted write() returned, then stop.
 * SPDX-License-Identifier: Apache-2.0 */
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include "wav.h"

static volatile sig_atomic_t got_sigint;
static void on_sigint(int sig) { (void)sig; got_sigint = 1; }

int main(int argc, char **argv) {
    double hz = 440.0, secs = 2.0;
    int rate = 48000, opt;
    const char *wav = NULL, *out = NULL;
    size_t chunk = 8192;
    int gap_ms = 0, catch_int = 0;
    while ((opt = getopt(argc, argv, "f:s:r:w:o:c:g:i")) != -1) {
        if (opt == 'f') hz = atof(optarg);
        else if (opt == 's') secs = atof(optarg);
        else if (opt == 'r') rate = atoi(optarg);
        else if (opt == 'w') wav = optarg;
        else if (opt == 'o') out = optarg;
        else if (opt == 'c') chunk = (size_t)atol(optarg);
        else if (opt == 'g') gap_ms = atoi(optarg);
        else if (opt == 'i') catch_int = 1;
    }
    if (chunk == 0) chunk = 8192;
    int n;
    int16_t *pcm;
    if (wav) {
        int wn, sr, m;
        float *y = wav_read(wav, &wn, &sr);
        if (!y) { perror(wav); return 1; }
        float *x = resample_linear(y, wn, sr, rate, &m);
        n = m;
        pcm = malloc(sizeof(int16_t) * (size_t)n);
        for (int i = 0; i < n; i++) pcm[i] = (int16_t)(fmaxf(-1.f, fminf(1.f, x[i])) * 32767.f);
    } else {
        n = (int)(secs * rate);
        pcm = malloc(sizeof(int16_t) * (size_t)n);
        for (int i = 0; i < n; i++) {
            double env = fmin(1.0, fmin(i, n - i) / (0.01 * rate));      /* 10 ms fade in and out */
            pcm[i] = (int16_t)(0.3 * env * sin(2 * M_PI * hz * i / rate) * 32767);
        }
    }
    if (out) {   /* the exact PCM handed to the driver, for a sample-exact check on the host */
        FILE *f = fopen(out, "wb");
        if (!f || fwrite(pcm, sizeof(int16_t), (size_t)n, f) != (size_t)n) { perror(out); return 1; }
        fclose(f);
    }
    if (catch_int) {
        struct sigaction sa;
        memset(&sa, 0, sizeof sa);
        sa.sa_handler = on_sigint;   /* no SA_RESTART: a blocked write must come back to us */
        sigaction(SIGINT, &sa, NULL);
    }
    int fd = open("/dev/vsnd/pcm0p", O_WRONLY);
    if (fd < 0) { perror("/dev/vsnd/pcm0p"); return 1; }
    struct timespec t0, t1, t2;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    size_t total = sizeof(int16_t) * (size_t)n, off = 0;
    long w = 0;
    int stalled = 0;
    while (off < total) {   /* odd chunk sizes exercise the driver's period accumulator */
        if (gap_ms > 0 && !stalled && off >= total / 2) {   /* deliberate writer stall: a positive control for underruns */
            struct timespec g = {gap_ms / 1000, (long)(gap_ms % 1000) * 1000000L};
            nanosleep(&g, NULL);
            stalled = 1;
            printf("stalled the writer %d ms at byte %zu\n", gap_ms, off);
        }
        size_t c = total - off < chunk ? total - off : chunk;
        ssize_t r = write(fd, (const char *)pcm + off, c);
        int e = errno;
        if (got_sigint) {
            printf("SIGINT: write(%zu) returned %zd%s%s\n", c, r, r < 0 ? ", errno " : "", r < 0 ? strerror(e) : "");
            if (r > 0) off += (size_t)r;
            break;
        }
        if (r <= 0) { perror("write"); break; }
        off += (size_t)r;
    }
    w = (long)off;
    clock_gettime(CLOCK_MONOTONIC, &t1);
    close(fd);   /* flushes the tail and waits for it to play out */
    clock_gettime(CLOCK_MONOTONIC, &t2);
    double tw = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;
    double tc = (t2.tv_sec - t1.tv_sec) + (t2.tv_nsec - t1.tv_nsec) / 1e9;
    printf("wrote %ld bytes (%d samples at %d Hz, %.3f s of audio) in chunks of %zu\n", w, n, rate, (double)n / rate, chunk);
    printf("wall: write %.3f s, close (tail plays out) %.3f s, total %.3f s\n", tw, tc, tw + tc);
    char buf[2048];
    int sfd = open("/dev/vsnd/stats", O_RDONLY);
    long r = sfd >= 0 ? read(sfd, buf, sizeof buf - 1) : 0;
    if (r > 0) { buf[r] = 0; fputs(buf, stdout); }
    return w == (long)(sizeof(int16_t) * (size_t)n) ? 0 : 1;
}
